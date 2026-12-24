//! Optimized fused `Q4Block` dequantize + FP32 SIMT GEMM PTX generator and launcher
//! targeting NVIDIA Pascal (`sm_61`) and Maxwell (`sm_52`).
//!
//! Computes `C = epilogue(op(A_f32) @ op(B_q4))` where `B_q4` uses canonical [`xla_ir::q4_layout`]
//! (`[packed_nibbles][16B-aligned f32 scales]`):
//! - Never materializes full-precision weights in global VRAM
//! - Default `128x128x16` (`BK=16`) with double-buffered shared memory (`33,792 B <= 48 KB/block`,
//!   `2 * SMEM <= 96 KB/SM` for `2 CTAs/SM = 25.0%` occupancy)
//! - 2D L2 CTA snake swizzle (`SWIZZLE_GROUP_M = 8`) + `4x2` warp-level 2D register tiling
//! - Cooperative zero-shift `lop3.b32` IEEE-754 magic-float-bias dequantization on SMEM store
//!   (`8` weights/thread per `16`-step K-tile = `16x` fewer dequant ops, `0` slow `cvt.rn.f32.u32`
//!   XU instructions, `100%` bit-exact `(q - 8) * scale`)
//! - Pure FP32 double-buffered `fragA[2][8]` + `fragB[2][8]` rolled-by-2 inner K-loop interleaved
//!   with `ld.shared.v4.f32`, keeping `<= 128` regs and `0` spills inside Pascal's 8 KB L1 I-cache
//! - Exact scalar-guarded fallback path for arbitrary non-power-of-two `(M, N, K)`,
//!   unaligned pointers, tail tiles, tiny/non-power-of-two even `group_size >= 2`,
//!   all 4 transpose modes (`NN`, `NT`, `TN`, `TT`), batched 3D GEMM, and all 8 fused epilogues.

use std::ffi::c_void;
use std::fmt::Write;

use xla_ir::{align_up, q4_layout};
use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, VramArena};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::epilogue::{emit_epilogue_store, EpilogueKind};
use crate::error::{CodegenError, Result};

/// CTA super-tile group height along `M` for 2D L2 cache swizzling.
const SWIZZLE_GROUP_M: u32 = 8;

/// Configuration for generating and compiling a `gemm_q4_f32` PTX kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GemmQ4Config {
    /// Block tile height along `M` (default: `128`).
    pub bm: u32,
    /// Block tile width along `N` (default: `128`).
    pub bn: u32,
    /// Block tile depth along `K` (default: `16`, must be a multiple of 8).
    pub bk: u32,
    /// Register thread tile height along `M` (default: `8`).
    pub tm: u32,
    /// Register thread tile width along `N` (default: `8`).
    pub tn: u32,
    /// Q4 quantization group size (must be `>= 2` and even, e.g. `32`, `64`, `128`).
    pub group_size: u32,
    /// If `true`, `A` is stored `[..., K, M]` (transposed); else `[..., M, K]`.
    pub transpose_lhs: bool,
    /// If `true`, `B` is stored `[..., N, K]` (K-contiguous, `X @ W^T`);
    /// if `false`, `B` is stored `[..., K, N]` (N-contiguous).
    pub transpose_rhs: bool,
    /// Fused epilogue applied before writing `C`.
    pub epilogue: EpilogueKind,
    /// Target PTX architecture (`sm_61` or `sm_52`).
    pub target: TargetArch,
    /// Optional `CU_JIT_MAX_REGISTERS` cap passed to `PtxModule::load`.
    pub max_registers: Option<u32>,
}

impl Default for GemmQ4Config {
    fn default() -> Self {
        Self {
            bm: 128,
            bn: 128,
            bk: 16,
            tm: 8,
            tn: 8,
            group_size: 32,
            transpose_lhs: false,
            transpose_rhs: true,
            epilogue: EpilogueKind::None,
            target: TargetArch::Sm61,
            max_registers: None,
        }
    }
}

impl GemmQ4Config {
    /// Returns a tuned Q4 GEMM config (`128x128x16`) with the requested `group_size`,
    /// `transpose_rhs`, `epilogue`, and target architecture.
    pub fn baseline(
        group_size: u32,
        transpose_rhs: bool,
        epilogue: EpilogueKind,
        target: TargetArch,
    ) -> Self {
        Self {
            bk: 16,
            group_size,
            transpose_rhs,
            epilogue,
            target,
            ..Self::default()
        }
    }

    #[inline]
    pub const fn threads_m(&self) -> u32 {
        self.bm / self.tm
    }

    #[inline]
    pub const fn threads_n(&self) -> u32 {
        self.bn / self.tn
    }

    #[inline]
    pub const fn num_threads(&self) -> u32 {
        self.threads_m() * self.threads_n()
    }

    #[inline]
    pub const fn as_stride(&self) -> u32 {
        self.bm + 4
    }

    #[inline]
    pub const fn as_stage_bytes(&self) -> u32 {
        self.bk * self.as_stride() * 4
    }

    /// Padded float stride for dequantized fast-path `Bs[BK][bs_f32_stride]` (`BN + 4 = 132`,
    /// 16-byte aligned and bank-conflict-free for both `st.shared` and `ld.shared.v4.f32`).
    #[inline]
    pub const fn bs_f32_stride(&self) -> u32 {
        self.bn + 4
    }

    /// Shared memory bytes for one stage of dequantized fast-path `Bs[BK][bs_f32_stride]`.
    #[inline]
    pub const fn bs_f32_stage_bytes(&self) -> u32 {
        self.bk * self.bs_f32_stride() * 4
    }

    /// Total bytes for one fast-path double-buffer stage (`As + Bs_f32`).
    #[inline]
    pub const fn fast_stage_bytes(&self) -> u32 {
        self.as_stage_bytes() + self.bs_f32_stage_bytes()
    }

    /// Stride in `u32` words for fallback NT `Bs_q[BK/8][bsq_nt_stride]`.
    #[inline]
    pub const fn bsq_nt_stride(&self) -> u32 {
        self.bn + 4
    }

    /// Row byte stride for fallback NN `Bs_q[BK][bsq_nn_row_bytes]` (16-byte aligned).
    #[inline]
    pub const fn bsq_nn_row_bytes(&self) -> u32 {
        align_up((self.bn / 2) as usize, 16) as u32
    }

    /// Shared memory bytes for fallback packed nibbles `Bs_q` in one stage.
    #[inline]
    pub const fn bsq_stage_bytes(&self) -> u32 {
        if self.transpose_rhs {
            (self.bk / 8) * self.bsq_nt_stride() * 4
        } else {
            self.bk * self.bsq_nn_row_bytes()
        }
    }

    /// Maximum distinct scale blocks touched per row inside a single fallback tile.
    #[inline]
    pub const fn scales_per_row(&self) -> u32 {
        if self.transpose_rhs {
            (self.bk - 1) / self.group_size + 2
        } else {
            (self.bn - 1) / self.group_size + 2
        }
    }

    /// Stride in floats for fallback NT `Bs_s[s_per_row][bss_nt_stride]` (16-byte aligned).
    #[inline]
    pub const fn bss_nt_stride(&self) -> u32 {
        self.bn + 4
    }

    /// Shared memory bytes for fallback scales `Bs_s` in one stage (rounded up to 16B).
    #[inline]
    pub const fn bss_stage_bytes(&self) -> u32 {
        let raw = if self.transpose_rhs {
            self.scales_per_row() * self.bss_nt_stride() * 4
        } else {
            self.bk * self.scales_per_row() * 4
        };
        align_up(raw as usize, 16) as u32
    }

    /// Shared memory bytes for fallback `Bs_rem0` in one stage (rounded up to 16B).
    #[inline]
    pub const fn brem_stage_bytes(&self) -> u32 {
        let raw = if self.transpose_rhs {
            self.bn * 4
        } else {
            self.bk * 4
        };
        align_up(raw as usize, 16) as u32
    }

    /// Total bytes for one fallback stage (`As + Bs_q + Bs_s + Bs_rem0`).
    #[inline]
    pub const fn fallback_stage_bytes(&self) -> u32 {
        self.as_stage_bytes()
            + self.bsq_stage_bytes()
            + self.bss_stage_bytes()
            + self.brem_stage_bytes()
    }

    /// Total shared memory bytes required by this kernel (double-buffered fast path when
    /// supported, or single-buffered fallback stage otherwise).
    #[inline]
    pub const fn smem_bytes(&self) -> u32 {
        if self.supports_fast_path() {
            let fast = 2 * self.fast_stage_bytes();
            let fb = self.fallback_stage_bytes();
            if fast >= fb {
                fast
            } else {
                fb
            }
        } else {
            self.fallback_stage_bytes()
        }
    }

    /// Whether this config uses `4x2` warp-level 2D register tiling (`BM=128, BN=128, TM=8, TN=8`).
    #[inline]
    const fn uses_warp_tile(&self) -> bool {
        self.bm == 128 && self.bn == 128 && self.tm == 8 && self.tn == 8
    }

    /// True if NT can use the cooperative `lop3.b32` dequant-to-SMEM double-buffered fast path
    /// (`128x128x16`, 8 nibbles/thread, `group_size >= 16` and multiple of 16).
    #[inline]
    const fn supports_nt_fast_path(&self) -> bool {
        self.uses_warp_tile()
            && self.transpose_rhs
            && self.bk == 16
            && self.group_size >= 16
            && self.group_size.is_multiple_of(16)
    }

    /// True if NN can use the cooperative `lop3.b32` dequant-to-SMEM double-buffered fast path
    /// (`128x128x16`, 8 nibbles/thread, power-of-two `group_size >= 8`).
    #[inline]
    const fn supports_nn_fast_path(&self) -> bool {
        self.uses_warp_tile()
            && !self.transpose_rhs
            && self.bk == 16
            && self.group_size >= 8
            && self.group_size.is_power_of_two()
    }

    /// True if either NT or NN cooperative dequant-to-SMEM fast path is enabled.
    #[inline]
    const fn supports_fast_path(&self) -> bool {
        self.supports_nt_fast_path() || self.supports_nn_fast_path()
    }

    /// Deterministic PTX entry-point symbol name.
    pub fn kernel_name(&self) -> String {
        let trans_a = if self.transpose_lhs { "t" } else { "n" };
        let trans_b = if self.transpose_rhs { "t" } else { "n" };
        format!(
            "gemm_q4_f32_{trans_a}{trans_b}_g{}_{}x{}x{}_{}x{}_{}_{}",
            self.group_size,
            self.bm,
            self.bn,
            self.bk,
            self.tm,
            self.tn,
            self.epilogue.symbol_suffix(),
            self.target.ptx_target()
        )
    }

    /// Validates tile dimensions, `group_size`, thread counts, and SMEM budget (`<= 48 KB`).
    pub fn validate(&self) -> Result<()> {
        if self.bm == 0 || self.bn == 0 || self.bk == 0 || self.tm == 0 || self.tn == 0 {
            return Err(CodegenError::InvalidConfig(
                "all tile dimensions (bm, bn, bk, tm, tn) must be non-zero".into(),
            ));
        }
        if !self.bm.is_multiple_of(self.tm) || !self.bn.is_multiple_of(self.tn) {
            return Err(CodegenError::InvalidConfig(format!(
                "bm ({}) must be divisible by tm ({}) and bn ({}) by tn ({})",
                self.bm, self.tm, self.bn, self.tn
            )));
        }
        if !self.bm.is_multiple_of(4) || !self.bn.is_multiple_of(8) || !self.bk.is_multiple_of(8) {
            return Err(CodegenError::InvalidConfig(format!(
                "bm ({}) must be a multiple of 4, bn ({}) and bk ({}) must be multiples of 8",
                self.bm, self.bn, self.bk
            )));
        }
        if self.group_size < 2 || !self.group_size.is_multiple_of(2) {
            return Err(CodegenError::InvalidConfig(format!(
                "group_size ({}) must be >= 2 and even",
                self.group_size
            )));
        }
        let threads = self.num_threads();
        if !(32..=1024).contains(&threads) || !threads.is_multiple_of(32) {
            return Err(CodegenError::InvalidConfig(format!(
                "num_threads ({threads}) must be a multiple of 32 in [32, 1024]"
            )));
        }
        let smem = self.smem_bytes();
        let max_smem = self.target.max_smem_per_block();
        if smem > max_smem {
            return Err(CodegenError::InvalidConfig(format!(
                "double-buffered SMEM ({smem} B) exceeds {} per-block limit ({max_smem} B)",
                self.target
            )));
        }
        Ok(())
    }

    #[inline]
    const fn col_group_stride(&self) -> u32 {
        self.threads_n() * 4
    }
}

/// Runtime launch parameters for [`GemmQ4Kernel::launch`].
#[derive(Debug, Clone, Copy)]
pub struct GemmQ4LaunchArgs {
    /// LHS matrix `A` buffer slice (`F32`).
    pub a: BufferSlice,
    /// RHS matrix `B` buffer slice in canonical [`xla_ir::q4_layout`] format (`[nibbles][scales]`).
    pub b_q4: BufferSlice,
    /// Output matrix `C` buffer slice (`F32`, `F16`, or `I8` per epilogue).
    pub c: BufferSlice,
    /// Optional 1-D broadcast bias `[N]` (`F32`), required iff `epilogue.has_bias()`.
    pub bias: Option<BufferSlice>,
    /// Logical `M` dimension (rows of `C`).
    pub m: u32,
    /// Logical `N` dimension (cols of `C`).
    pub n: u32,
    /// Logical inner `K` dimension.
    pub k: u32,
    /// Batch count launched on `grid.z` (`1` for standard 2D GEMM).
    pub batch: u32,
    /// Byte stride between consecutive batches in `A`.
    pub batch_stride_a_bytes: u64,
    /// Byte stride between consecutive batches in `B` (`0` shares weights across batches).
    pub batch_stride_b_bytes: u64,
    /// Byte stride between consecutive batches in `C`.
    pub batch_stride_c_bytes: u64,
}

impl GemmQ4LaunchArgs {
    /// Convenience constructor for 2D Q4 GEMM (`batch = 1`, zero batch strides).
    pub fn gemm_2d(
        a: BufferSlice,
        b_q4: BufferSlice,
        c: BufferSlice,
        bias: Option<BufferSlice>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Self {
        Self {
            a,
            b_q4,
            c,
            bias,
            m,
            n,
            k,
            batch: 1,
            batch_stride_a_bytes: 0,
            batch_stride_b_bytes: 0,
            batch_stride_c_bytes: 0,
        }
    }
}

/// Compiled `gemm_q4_f32` PTX kernel ready for zero-allocation launches.
#[derive(Debug, Clone)]
pub struct GemmQ4Kernel {
    config: GemmQ4Config,
    kernel: PtxKernel,
    ptx_source: String,
}

impl GemmQ4Kernel {
    /// Generates PTX for `config`, JIT-compiles it on `ctx`, and looks up the entry kernel.
    pub fn compile(ctx: &DeviceContext, config: GemmQ4Config) -> Result<Self> {
        config.validate()?;
        let ptx_source = emit_gemm_q4_f32_ptx(&config)?;
        let module = PtxModule::load(ctx, &ptx_source, config.max_registers)?;
        let name = config.kernel_name();
        let kernel = module.kernel(&name)?;
        Ok(Self {
            config,
            kernel,
            ptx_source,
        })
    }

    #[inline]
    pub fn config(&self) -> GemmQ4Config {
        self.config
    }

    #[inline]
    pub fn target(&self) -> TargetArch {
        self.config.target
    }

    #[inline]
    pub fn ptx_source(&self) -> &str {
        &self.ptx_source
    }

    #[inline]
    pub fn ptx_kernel(&self) -> &PtxKernel {
        &self.kernel
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(
            self.config.target,
            self.config.num_threads(),
            self.jit_stats(),
            self.config.smem_bytes(),
        )
    }

    #[inline]
    pub fn launch_dims(&self, m: u32, n: u32, batch: u32) -> ([u32; 3], [u32; 3]) {
        let grid = [
            n.div_ceil(self.config.bn),
            m.div_ceil(self.config.bm),
            batch,
        ];
        let block = [self.config.num_threads(), 1, 1];
        (grid, block)
    }

    /// Launches the fused Q4 GEMM asynchronously on `stream` using buffers residing in `arena`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &GemmQ4LaunchArgs,
    ) -> Result<()> {
        if args.batch == 0 || args.m == 0 || args.n == 0 {
            return Ok(());
        }

        let b_elems = (args.k as usize) * (args.n as usize);
        let b_layout = q4_layout(b_elems, self.config.group_size as usize)?;

        let mat_a_bytes = (args.m as usize) * (args.k as usize) * 4;
        let mat_c_bytes =
            (args.m as usize) * (args.n as usize) * self.config.epilogue.output_elem_bytes();
        let last_b = (args.batch - 1) as usize;
        let req_a = last_b * (args.batch_stride_a_bytes as usize) + mat_a_bytes;
        let req_b = last_b * (args.batch_stride_b_bytes as usize) + b_layout.total_bytes;
        let req_c = last_b * (args.batch_stride_c_bytes as usize) + mat_c_bytes;

        if args.a.len < req_a {
            return Err(CodegenError::InvalidLaunch(format!(
                "A buffer too small: len {} < required {req_a}",
                args.a.len
            )));
        }
        if args.b_q4.len < req_b {
            return Err(CodegenError::InvalidLaunch(format!(
                "B Q4 buffer too small: len {} < required {req_b}",
                args.b_q4.len
            )));
        }
        if args.c.len < req_c {
            return Err(CodegenError::InvalidLaunch(format!(
                "C buffer too small: len {} < required {req_c}",
                args.c.len
            )));
        }

        let mut ptr_a = arena.device_ptr(args.a)?;
        let mut ptr_b_nibbles = arena.device_ptr(args.b_q4)?;
        let mut ptr_b_scales = ptr_b_nibbles + b_layout.scales_offset as u64;
        let mut num_b_blocks = b_layout.num_blocks as u32;
        let mut ptr_c = arena.device_ptr(args.c)?;
        let mut ptr_bias: u64 = 0;

        if self.config.epilogue.has_bias() {
            let bias_slice = args.bias.ok_or_else(|| {
                CodegenError::InvalidLaunch("epilogue requires bias buffer, got None".into())
            })?;
            let req_bias = (args.n as usize) * 4;
            if bias_slice.len < req_bias {
                return Err(CodegenError::InvalidLaunch(format!(
                    "bias buffer too small: len {} < required {req_bias}",
                    bias_slice.len
                )));
            }
            ptr_bias = arena.device_ptr(bias_slice)?;
        }

        let mut m = args.m;
        let mut n = args.n;
        let mut k = args.k;
        let mut bs_a = args.batch_stride_a_bytes;
        let mut bs_b = args.batch_stride_b_bytes;
        let mut bs_c = args.batch_stride_c_bytes;

        let (grid, block) = self.launch_dims(args.m, args.n, args.batch);

        if self.config.epilogue.has_bias() {
            let mut params: [*mut c_void; 12] = [
                (&mut ptr_a as *mut u64).cast(),
                (&mut ptr_b_nibbles as *mut u64).cast(),
                (&mut ptr_b_scales as *mut u64).cast(),
                (&mut ptr_c as *mut u64).cast(),
                (&mut ptr_bias as *mut u64).cast(),
                (&mut m as *mut u32).cast(),
                (&mut n as *mut u32).cast(),
                (&mut k as *mut u32).cast(),
                (&mut num_b_blocks as *mut u32).cast(),
                (&mut bs_a as *mut u64).cast(),
                (&mut bs_b as *mut u64).cast(),
                (&mut bs_c as *mut u64).cast(),
            ];
            unsafe {
                self.kernel.launch(stream, grid, block, 0, &mut params)?;
            }
        } else {
            let mut params: [*mut c_void; 11] = [
                (&mut ptr_a as *mut u64).cast(),
                (&mut ptr_b_nibbles as *mut u64).cast(),
                (&mut ptr_b_scales as *mut u64).cast(),
                (&mut ptr_c as *mut u64).cast(),
                (&mut m as *mut u32).cast(),
                (&mut n as *mut u32).cast(),
                (&mut k as *mut u32).cast(),
                (&mut num_b_blocks as *mut u32).cast(),
                (&mut bs_a as *mut u64).cast(),
                (&mut bs_b as *mut u64).cast(),
                (&mut bs_c as *mut u64).cast(),
            ];
            unsafe {
                self.kernel.launch(stream, grid, block, 0, &mut params)?;
            }
        }

        Ok(())
    }
}

/// Emits complete PTX `.version 7.8` source for `gemm_q4_f32` according to `config`.
pub fn emit_gemm_q4_f32_ptx(config: &GemmQ4Config) -> Result<String> {
    config.validate()?;

    let tm = config.tm;
    let tn = config.tn;
    let num_threads = config.num_threads();
    let total_smem_bytes = config.smem_bytes();
    let use_warp_tile = config.uses_warp_tile();
    let has_fast = config.supports_fast_path();
    let has_bias = config.epilogue.has_bias();
    let kernel_name = config.kernel_name();

    let mut out = String::with_capacity(64 * 1024);

    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", config.target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64\n").unwrap();

    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 param_a,").unwrap();
    writeln!(out, "    .param .u64 param_b_nibbles,").unwrap();
    writeln!(out, "    .param .u64 param_b_scales,").unwrap();
    writeln!(out, "    .param .u64 param_c,").unwrap();
    if has_bias {
        writeln!(out, "    .param .u64 param_bias,").unwrap();
    }
    writeln!(out, "    .param .u32 param_m,").unwrap();
    writeln!(out, "    .param .u32 param_n,").unwrap();
    writeln!(out, "    .param .u32 param_k,").unwrap();
    writeln!(out, "    .param .u32 param_num_b_blocks,").unwrap();
    writeln!(out, "    .param .u64 param_bs_a,").unwrap();
    writeln!(out, "    .param .u64 param_bs_b,").unwrap();
    writeln!(out, "    .param .u64 param_bs_c").unwrap();
    writeln!(out, ")").unwrap();
    writeln!(out, ".maxntid {num_threads}, 1, 1").unwrap();
    writeln!(out, "{{").unwrap();

    writeln!(out, "    .shared .align 16 .b8 smem[{total_smem_bytes}];").unwrap();

    // Predicates
    writeln!(
        out,
        "    .reg .pred %p_has_next, %p0, %p1, %p_ep0, %p_a0, %p_a1, %p_b0;"
    )
    .unwrap();

    // Scalar integer registers (32-bit SMEM pointers + loop counters + scratch)
    writeln!(
        out,
        "    .reg .u32 %r_m, %r_n, %r_k, %r_nblk, %r_tid, %r_bx, %r_by, %r_bz, %r_bm, %r_bn;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_t0, %r_t1, %r_t2, %r_t3, %r_t4, %r_t5;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_row, %r_col, %r_col_c, %r_kbase, %r_kt_rem, %r_kc, %r_pair;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_q, %r_byte, %r_sh, %r_rem0;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_smem_base, %r_cur_a, %r_cur_bq, %r_cur_bs, %r_wr_a, %r_wr_b, %r_wr_bs, %r_sw_addr;"
    )
    .unwrap();
    writeln!(out, "    .reg .s32 %r_stage_delta;").unwrap();
    if use_warp_tile {
        writeln!(out, "    .reg .u32 %r_wm, %r_wn, %r_lm, %r_ln;").unwrap();
    } else {
        writeln!(out, "    .reg .u32 %r_tx, %r_ty;").unwrap();
    }

    // 64-bit pointers (epilogue params are reloaded in EPILOGUE to avoid live-range bloat)
    writeln!(
        out,
        "    .reg .u64 %rd_a, %rd_bq, %rd_bs, %rd_c, %rd_bz, %rd_ga, %rd_gb, %rd_gbs;"
    )
    .unwrap();
    if has_bias {
        writeln!(out, "    .reg .u64 %rd_bias;").unwrap();
    }
    writeln!(
        out,
        "    .reg .u64 %rd_addr, %rd_elem, %rd_tmp, %rd_row_base, %rd_sbase;"
    )
    .unwrap();

    // Staging registers:
    // - 8 floats for A prefetch (%fpa0..3 step 0, %fpa4..7 step 1) in fast path; 4 in fallback
    // - ONLY 1 u32 (%r_pb0 = 8 nibbles) + 1 f32 (%f_pbs = 1 scale) for B prefetch!
    if has_fast {
        writeln!(
            out,
            "    .reg .f32 %fpa0, %fpa1, %fpa2, %fpa3, %fpa4, %fpa5, %fpa6, %fpa7;"
        )
        .unwrap();
    } else {
        writeln!(out, "    .reg .f32 %fpa0, %fpa1, %fpa2, %fpa3;").unwrap();
    }
    writeln!(out, "    .reg .b32 %r_pb0;").unwrap();
    writeln!(out, "    .reg .f32 %f_pbs;").unwrap();

    // Inner-loop fragment registers:
    // - Double-buffered A & B fragments: fragA[2][8] (16 regs) and fragB[2][8] (16 regs) in fast
    //   path; tm / (4 or tn) in fallback.
    let frag_a_count = if has_fast { 2 * tm } else { tm };
    let frag_b_count = if has_fast {
        2 * tn
    } else if use_warp_tile {
        4
    } else {
        tn
    };
    writeln!(out, "    .reg .f32 %fa<{frag_a_count}>;").unwrap();
    writeln!(out, "    .reg .f32 %fb<{frag_b_count}>;").unwrap();
    writeln!(out, "    .reg .f32 %f_q;").unwrap();
    writeln!(out, "    .reg .f32 %fs0;").unwrap();
    if config.transpose_rhs && use_warp_tile {
        writeln!(out, "    .reg .u32 %rq<4>;").unwrap();
    } else {
        writeln!(out, "    .reg .u32 %rq0;").unwrap();
    }

    // Accumulators (64 regs for 8x8)
    let acc_count = tm * tn;
    writeln!(out, "    .reg .f32 %fc<{acc_count}>;").unwrap();

    // Epilogue registers
    if has_bias {
        writeln!(out, "    .reg .f32 %fbias<{tn}>;").unwrap();
    }
    writeln!(out, "    .reg .f32 %f_ep0, %f_ep1, %f_ep2;").unwrap();
    if matches!(
        config.epilogue,
        EpilogueKind::CastF16 | EpilogueKind::BiasCastF16
    ) {
        writeln!(out, "    .reg .b16 %h_ep0;").unwrap();
    }
    if matches!(
        config.epilogue,
        EpilogueKind::CastI8 | EpilogueKind::BiasCastI8
    ) {
        writeln!(out, "    .reg .s32 %r_ep0;").unwrap();
    }

    // === ZERO ACCUMULATORS & CHECK K == 0 ===
    writeln!(out, "\n    // Zero accumulators").unwrap();
    for idx in 0..acc_count {
        writeln!(out, "    mov.f32 %fc{idx}, 0f00000000;").unwrap();
    }
    writeln!(out, "\n    ld.param.u32 %r_k, [param_k];").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_k, 0;").unwrap();
    writeln!(out, "    @%p0 bra EPILOGUE;").unwrap();

    // === FAST PIPELINED PATH (cooperative lop3.b32 dequant-to-SMEM, 128x128x16) ===
    if has_fast {
        emit_fast_path(&mut out, config);
    } else {
        writeln!(out, "    mov.u32 %r_kbase, 0;").unwrap();
        writeln!(out, "    bra FALLBACK_ENTRY;").unwrap();
    }

    // === GENERAL / TAIL / UNALIGNED FALLBACK PATH ===
    emit_fallback_path(&mut out, config);

    // === EPILOGUE ===
    emit_epilogue(&mut out, config);

    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();

    Ok(out)
}

/// Emits 2D L2 CTA tile swizzling (`GROUP_M = 8` super-tile snake order) into `%r_bm` and `%r_bn`.
fn emit_cta_swizzle(out: &mut String, bm: u32, bn: u32) {
    writeln!(out, "    // 2D L2 CTA swizzle (GROUP_M = {SWIZZLE_GROUP_M})").unwrap();
    writeln!(out, "    mov.u32 %r_t0, %nctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_t1, %nctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_bx, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_by, %ctaid.y;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_t2, %r_by, %r_t0, %r_bx;").unwrap();
    writeln!(
        out,
        "    shl.b32 %r_t3, %r_t0, {};",
        SWIZZLE_GROUP_M.trailing_zeros()
    )
    .unwrap();
    writeln!(out, "    div.u32 %r_t4, %r_t2, %r_t3;").unwrap();
    writeln!(out, "    rem.u32 %r_t5, %r_t2, %r_t3;").unwrap();
    writeln!(
        out,
        "    shl.b32 %r_t2, %r_t4, {};",
        SWIZZLE_GROUP_M.trailing_zeros()
    )
    .unwrap();
    writeln!(out, "    sub.u32 %r_t3, %r_t1, %r_t2;").unwrap();
    writeln!(out, "    min.u32 %r_t3, %r_t3, {SWIZZLE_GROUP_M};").unwrap();
    writeln!(out, "    rem.u32 %r_by, %r_t5, %r_t3;").unwrap();
    writeln!(out, "    add.u32 %r_by, %r_t2, %r_by;").unwrap();
    writeln!(out, "    div.u32 %r_bx, %r_t5, %r_t3;").unwrap();
    writeln!(out, "    and.b32 %r_t4, %r_t4, 1;").unwrap();
    writeln!(out, "    setp.ne.u32 %p0, %r_t4, 0;").unwrap();
    writeln!(out, "    sub.u32 %r_t1, %r_t0, 1;").unwrap();
    writeln!(out, "    sub.u32 %r_t1, %r_t1, %r_bx;").unwrap();
    writeln!(out, "    selp.u32 %r_bx, %r_t1, %r_bx, %p0;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_bm, %r_by, {bm};").unwrap();
    writeln!(out, "    mul.lo.u32 %r_bn, %r_bx, {bn};").unwrap();
}

/// Emits thread-level read coordinates inside the block tile (`4x2` warp tile or generic `tx/ty`).
fn emit_thread_tile_coords(out: &mut String, config: &GemmQ4Config) {
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    if config.uses_warp_tile() {
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 5;").unwrap();
        writeln!(out, "    and.b32 %r_t1, %r_tid, 31;").unwrap();
        writeln!(out, "    shr.u32 %r_wm, %r_t0, 1;").unwrap();
        writeln!(out, "    and.b32 %r_wn, %r_t0, 1;").unwrap();
        writeln!(out, "    shr.u32 %r_lm, %r_t1, 3;").unwrap();
        writeln!(out, "    and.b32 %r_ln, %r_t1, 7;").unwrap();
    } else {
        emit_div_rem(out, "%r_tid", config.threads_n(), "%r_ty", "%r_tx");
    }
}

/// Emits one `ld.shared.v4.f32` for A fragment half `group in {0, 1}` into double-buffer `buf`.
fn emit_warp_lds_a(
    out: &mut String,
    base_reg: &str,
    buf: u32,
    group: u32,
    k_off: u32,
    as_stride: u32,
) {
    let off = k_off * as_stride * 4 + group * 16 * 4;
    let base = buf * 8 + group * 4;
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%fa{}, %fa{}, %fa{}, %fa{}}}, [{base_reg} + {off}];",
        base,
        base + 1,
        base + 2,
        base + 3
    )
    .unwrap();
}

/// Emits one `ld.shared.v4.f32` for dequantized B fragment half `group in {0, 1}` into `buf`.
fn emit_warp_lds_b(
    out: &mut String,
    base_reg: &str,
    buf: u32,
    group: u32,
    k_off: u32,
    bs_stride: u32,
) {
    let off = k_off * bs_stride * 4 + group * 32 * 4;
    let base = buf * 8 + group * 4;
    writeln!(
        out,
        "    ld.shared.v4.f32 {{%fb{}, %fb{}, %fb{}, %fb{}}}, [{base_reg} + {off}];",
        base,
        base + 1,
        base + 2,
        base + 3
    )
    .unwrap();
}

/// Emits 64 FMAs with double-buffered `LDS.128` preloads for `next_k_off` (pure FP32 core loop).
#[allow(clippy::too_many_arguments)]
fn emit_k_step_interleaved(
    out: &mut String,
    base_a: &str,
    base_b: &str,
    cur: u32,
    nxt: u32,
    next_k_off: Option<u32>,
    as_stride: u32,
    bs_stride: u32,
) {
    let fa_off = cur * 8;
    let fb_off = cur * 8;
    for chunk in 0..4u32 {
        if let Some(k_off) = next_k_off {
            match chunk {
                0 => emit_warp_lds_a(out, base_a, nxt, 0, k_off, as_stride),
                1 => emit_warp_lds_b(out, base_b, nxt, 0, k_off, bs_stride),
                2 => emit_warp_lds_a(out, base_a, nxt, 1, k_off, as_stride),
                _ => emit_warp_lds_b(out, base_b, nxt, 1, k_off, bs_stride),
            }
        }
        for di in 0..2u32 {
            let i = chunk * 2 + di;
            for j in 0..8u32 {
                let c_idx = i * 8 + j;
                writeln!(
                    out,
                    "    fma.rn.f32 %fc{c_idx}, %fa{}, %fb{}, %fc{c_idx};",
                    fa_off + i,
                    fb_off + j
                )
                .unwrap();
            }
        }
    }
}

/// Emits the final `k = 15` step (`cur = 1`, `next_k = None`), overlapping next-tile A SMEM stores
/// and cooperative `lop3.b32` B dequantization + SMEM stores across the 4 chunks (64 FMAs) using
/// dead `%fb0..7` and the otherwise-idle LSU pipe.
fn emit_k_step_final_with_commit(out: &mut String, config: &GemmQ4Config) {
    let as_stride = config.as_stride();
    let bs_stride = config.bs_f32_stride();
    let fa_off = 8u32;
    let fb_off = 8u32;

    for chunk in 0..4u32 {
        match chunk {
            0 => {
                // Store A step 0 + lop3 low 4 nibbles -> %fb0..3
                if !config.transpose_lhs {
                    for c in 0..4u32 {
                        writeln!(
                            out,
                            "    @%p_has_next st.shared.f32 [%r_wr_a + {}], %fpa{c};",
                            c * as_stride * 4
                        )
                        .unwrap();
                    }
                } else {
                    writeln!(
                        out,
                        "    @%p_has_next st.shared.v4.f32 [%r_wr_a], {{%fpa0, %fpa1, %fpa2, %fpa3}};"
                    )
                    .unwrap();
                }
                writeln!(
                    out,
                    "    lop3.b32 %r_t1, %r_pb0, 0x0000000F, 0x4B000000, 0xEA;"
                )
                .unwrap();
                writeln!(
                    out,
                    "    lop3.b32 %r_t2, %r_pb0, 0x000000F0, 0x49000000, 0xEA;"
                )
                .unwrap();
                writeln!(
                    out,
                    "    lop3.b32 %r_t3, %r_pb0, 0x00000F00, 0x47000000, 0xEA;"
                )
                .unwrap();
                writeln!(
                    out,
                    "    lop3.b32 %r_t4, %r_pb0, 0x0000F000, 0x45000000, 0xEA;"
                )
                .unwrap();
                writeln!(out, "    mov.b32 %fb0, %r_t1;").unwrap();
                writeln!(out, "    mov.b32 %fb1, %r_t2;").unwrap();
                writeln!(out, "    mov.b32 %fb2, %r_t3;").unwrap();
                writeln!(out, "    mov.b32 %fb3, %r_t4;").unwrap();
            }
            1 => {
                // Bias-sub + scale-mul B low 4 + store A step 1
                writeln!(out, "    add.rn.f32 %fb0, %fb0, 0fCB000008;").unwrap();
                writeln!(out, "    add.rn.f32 %fb1, %fb1, 0fC9000080;").unwrap();
                writeln!(out, "    add.rn.f32 %fb2, %fb2, 0fC7000800;").unwrap();
                writeln!(out, "    add.rn.f32 %fb3, %fb3, 0fC5008000;").unwrap();
                writeln!(out, "    mul.rn.f32 %fb0, %fb0, %f_pbs;").unwrap();
                writeln!(out, "    mul.rn.f32 %fb1, %fb1, %f_pbs;").unwrap();
                writeln!(out, "    mul.rn.f32 %fb2, %fb2, %f_pbs;").unwrap();
                writeln!(out, "    mul.rn.f32 %fb3, %fb3, %f_pbs;").unwrap();
                if !config.transpose_lhs {
                    for c in 0..4u32 {
                        writeln!(
                            out,
                            "    @%p_has_next st.shared.f32 [%r_wr_a + {}], %fpa{};",
                            (c * as_stride + 64) * 4,
                            4 + c
                        )
                        .unwrap();
                    }
                } else {
                    writeln!(
                        out,
                        "    @%p_has_next st.shared.v4.f32 [%r_wr_a + {}], {{%fpa4, %fpa5, %fpa6, %fpa7}};",
                        8 * as_stride * 4
                    )
                    .unwrap();
                }
            }
            2 => {
                // Store B low 4 + shift & lop3 high 4 nibbles -> %fb4..7
                if config.transpose_rhs {
                    for j in 0..4u32 {
                        writeln!(
                            out,
                            "    @%p_has_next st.shared.f32 [%r_wr_b + {}], %fb{j};",
                            j * bs_stride * 4
                        )
                        .unwrap();
                    }
                } else {
                    writeln!(
                        out,
                        "    @%p_has_next st.shared.v4.f32 [%r_wr_b], {{%fb0, %fb1, %fb2, %fb3}};"
                    )
                    .unwrap();
                }
                writeln!(out, "    shr.b32 %r_t0, %r_pb0, 16;").unwrap();
                writeln!(
                    out,
                    "    lop3.b32 %r_t1, %r_t0, 0x0000000F, 0x4B000000, 0xEA;"
                )
                .unwrap();
                writeln!(
                    out,
                    "    lop3.b32 %r_t2, %r_t0, 0x000000F0, 0x49000000, 0xEA;"
                )
                .unwrap();
                writeln!(
                    out,
                    "    lop3.b32 %r_t3, %r_t0, 0x00000F00, 0x47000000, 0xEA;"
                )
                .unwrap();
                writeln!(
                    out,
                    "    lop3.b32 %r_t4, %r_t0, 0x0000F000, 0x45000000, 0xEA;"
                )
                .unwrap();
                writeln!(out, "    mov.b32 %fb4, %r_t1;").unwrap();
                writeln!(out, "    mov.b32 %fb5, %r_t2;").unwrap();
                writeln!(out, "    mov.b32 %fb6, %r_t3;").unwrap();
                writeln!(out, "    mov.b32 %fb7, %r_t4;").unwrap();
            }
            _ => {
                // Bias-sub + scale-mul B high 4
                writeln!(out, "    add.rn.f32 %fb4, %fb4, 0fCB000008;").unwrap();
                writeln!(out, "    add.rn.f32 %fb5, %fb5, 0fC9000080;").unwrap();
                writeln!(out, "    add.rn.f32 %fb6, %fb6, 0fC7000800;").unwrap();
                writeln!(out, "    add.rn.f32 %fb7, %fb7, 0fC5008000;").unwrap();
                writeln!(out, "    mul.rn.f32 %fb4, %fb4, %f_pbs;").unwrap();
                writeln!(out, "    mul.rn.f32 %fb5, %fb5, %f_pbs;").unwrap();
                writeln!(out, "    mul.rn.f32 %fb6, %fb6, %f_pbs;").unwrap();
                writeln!(out, "    mul.rn.f32 %fb7, %fb7, %f_pbs;").unwrap();
            }
        }
        for di in 0..2u32 {
            let i = chunk * 2 + di;
            for j in 0..8u32 {
                let c_idx = i * 8 + j;
                writeln!(
                    out,
                    "    fma.rn.f32 %fc{c_idx}, %fa{}, %fb{}, %fc{c_idx};",
                    fa_off + i,
                    fb_off + j
                )
                .unwrap();
            }
        }
    }

    // Store B high 4 (all 16 FMAs of chunk 3 hid mul latency)
    if config.transpose_rhs {
        for j in 0..4u32 {
            writeln!(
                out,
                "    @%p_has_next st.shared.f32 [%r_wr_b + {}], %fb{};",
                (4 + j) * bs_stride * 4,
                4 + j
            )
            .unwrap();
        }
    } else {
        writeln!(
            out,
            "    @%p_has_next st.shared.v4.f32 [%r_wr_b + 16], {{%fb4, %fb5, %fb6, %fb7}};"
        )
        .unwrap();
    }
}

/// Emits bit-exact zero-shift `lop3.b32` IEEE-754 magic-float-bias dequantization of the 4 low
/// nibbles (bits `0..15`) of `src_reg` with `scale_reg` into `%fb{dst_base..dst_base+4}`:
/// - `j=0 (bits  0..3 )`: `(w & 0x000F) | 0x4B000000` (`2^23 + q0`) + `-8388616.0` (`0fCB000008`)
/// - `j=1 (bits  4..7 )`: `(w & 0x00F0) | 0x49000000` (`2^19 + q1`) + ` -524296.0` (`0fC9000080`)
/// - `j=2 (bits  8..11)`: `(w & 0x0F00) | 0x47000000` (`2^15 + q2`) + `  -32776.0` (`0fC7000800`)
/// - `j=3 (bits 12..15)`: `(w & 0xF000) | 0x45000000` (`2^11 + q3`) + `   -2056.0` (`0fC5008000`)
///
/// Zero `bfe`, zero `shr`, zero 1/4-rate XU `cvt.rn.f32.u32`, 100% bit-exact on `sm_52` & `sm_61`.
fn emit_lop3_dequant_4(out: &mut String, src_reg: &str, scale_reg: &str, dst_base: u32) {
    let d0 = dst_base;
    let d1 = dst_base + 1;
    let d2 = dst_base + 2;
    let d3 = dst_base + 3;
    writeln!(
        out,
        "    lop3.b32 %r_t1, {src_reg}, 0x0000000F, 0x4B000000, 0xEA;"
    )
    .unwrap();
    writeln!(
        out,
        "    lop3.b32 %r_t2, {src_reg}, 0x000000F0, 0x49000000, 0xEA;"
    )
    .unwrap();
    writeln!(
        out,
        "    lop3.b32 %r_t3, {src_reg}, 0x00000F00, 0x47000000, 0xEA;"
    )
    .unwrap();
    writeln!(
        out,
        "    lop3.b32 %r_t4, {src_reg}, 0x0000F000, 0x45000000, 0xEA;"
    )
    .unwrap();
    writeln!(out, "    mov.b32 %fb{d0}, %r_t1;").unwrap();
    writeln!(out, "    mov.b32 %fb{d1}, %r_t2;").unwrap();
    writeln!(out, "    mov.b32 %fb{d2}, %r_t3;").unwrap();
    writeln!(out, "    mov.b32 %fb{d3}, %r_t4;").unwrap();
    writeln!(out, "    add.rn.f32 %fb{d0}, %fb{d0}, 0fCB000008;").unwrap();
    writeln!(out, "    add.rn.f32 %fb{d1}, %fb{d1}, 0fC9000080;").unwrap();
    writeln!(out, "    add.rn.f32 %fb{d2}, %fb{d2}, 0fC7000800;").unwrap();
    writeln!(out, "    add.rn.f32 %fb{d3}, %fb{d3}, 0fC5008000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fb{d0}, %fb{d0}, {scale_reg};").unwrap();
    writeln!(out, "    mul.rn.f32 %fb{d1}, %fb{d1}, {scale_reg};").unwrap();
    writeln!(out, "    mul.rn.f32 %fb{d2}, %fb{d2}, {scale_reg};").unwrap();
    writeln!(out, "    mul.rn.f32 %fb{d3}, %fb{d3}, {scale_reg};").unwrap();
}

/// Emits global loads for A (`2 x ld.global.nc.v4.f32`) and advances `%rd_ga` by one `BK=16` tile.
fn emit_fast_load_a(out: &mut String, config: &GemmQ4Config) {
    if !config.transpose_lhs {
        writeln!(
            out,
            "    @%p_a0 ld.global.nc.v4.f32 {{%fpa0, %fpa1, %fpa2, %fpa3}}, [%rd_ga];"
        )
        .unwrap();
        writeln!(out, "    mad.wide.u32 %rd_tmp, %r_k, 256, %rd_ga;").unwrap();
        writeln!(
            out,
            "    @%p_a1 ld.global.nc.v4.f32 {{%fpa4, %fpa5, %fpa6, %fpa7}}, [%rd_tmp];"
        )
        .unwrap();
        writeln!(out, "    add.u64 %rd_ga, %rd_ga, 64;").unwrap();
    } else {
        writeln!(
            out,
            "    @%p_a0 ld.global.nc.v4.f32 {{%fpa0, %fpa1, %fpa2, %fpa3}}, [%rd_ga];"
        )
        .unwrap();
        writeln!(out, "    mad.wide.u32 %rd_tmp, %r_m, 32, %rd_ga;").unwrap();
        writeln!(
            out,
            "    @%p_a0 ld.global.nc.v4.f32 {{%fpa4, %fpa5, %fpa6, %fpa7}}, [%rd_tmp];"
        )
        .unwrap();
        writeln!(out, "    mad.wide.u32 %rd_ga, %r_m, 64, %rd_ga;").unwrap();
    }
}

/// Emits global loads for B (`1 x u32` = 8 nibbles + `1 x f32` scale) and advances pointers.
fn emit_fast_load_b(out: &mut String, config: &GemmQ4Config, advance: bool) {
    let gs = config.group_size;
    if config.transpose_rhs {
        let gs_ratio = gs / config.bk;
        if advance {
            writeln!(out, "    add.u64 %rd_gb, %rd_gb, 8;").unwrap();
            writeln!(out, "    @%p_b0 ld.global.nc.b32 %r_pb0, [%rd_gb];").unwrap();
            if gs_ratio == 1 {
                writeln!(out, "    add.u64 %rd_gbs, %rd_gbs, 4;").unwrap();
                writeln!(out, "    @%p_b0 ld.global.nc.f32 %f_pbs, [%rd_gbs];").unwrap();
            } else {
                emit_rem_u32(out, "%r_kt_rem", gs_ratio, "%r_t0");
                writeln!(out, "    setp.eq.u32 %p0, %r_t0, 0;").unwrap();
                writeln!(out, "    @%p0 add.u64 %rd_gbs, %rd_gbs, 4;").unwrap();
                writeln!(out, "    and.pred %p0, %p0, %p_b0;").unwrap();
                writeln!(out, "    @%p0 ld.global.nc.f32 %f_pbs, [%rd_gbs];").unwrap();
            }
        } else {
            writeln!(out, "    @%p_b0 ld.global.nc.b32 %r_pb0, [%rd_gb];").unwrap();
            writeln!(out, "    @%p_b0 ld.global.nc.f32 %f_pbs, [%rd_gbs];").unwrap();
        }
    } else {
        let gs_shift = gs.trailing_zeros();
        writeln!(out, "    @%p_b0 ld.global.nc.b32 %r_pb0, [%rd_gb];").unwrap();
        writeln!(out, "    @%p_b0 ld.global.nc.f32 %f_pbs, [%rd_gbs];").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_gb, %r_n, 8, %rd_gb;").unwrap();
        writeln!(out, "    shr.u32 %r_t0, %r_n, {gs_shift};").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_gbs, %r_t0, 64, %rd_gbs;").unwrap();
    }
}

/// Commits prefetched A (`%fpa0..7`) and cooperatively dequantizes & stores B (`%r_pb0`, `%f_pbs`)
/// into the next double-buffer SMEM stage, reusing dead `%fb0..7` and interleaving SMEM stores
/// with `lop3.b32` + `add` + `mul` dequantization.
fn emit_fast_commit_ab(out: &mut String, config: &GemmQ4Config) {
    let as_stride = config.as_stride();
    let bs_stride = config.bs_f32_stride();

    // 1. Store A step 0 while dequantizing low 4 nibbles of B -> %fb0..3
    if !config.transpose_lhs {
        for c in 0..4u32 {
            writeln!(
                out,
                "    st.shared.f32 [%r_wr_a + {}], %fpa{c};",
                c * as_stride * 4
            )
            .unwrap();
        }
    } else {
        writeln!(
            out,
            "    st.shared.v4.f32 [%r_wr_a], {{%fpa0, %fpa1, %fpa2, %fpa3}};"
        )
        .unwrap();
    }
    emit_lop3_dequant_4(out, "%r_pb0", "%f_pbs", 0);

    // 2. Store B low 4 + shift upper 4 nibbles + store A step 1
    if config.transpose_rhs {
        for j in 0..4u32 {
            writeln!(
                out,
                "    st.shared.f32 [%r_wr_b + {}], %fb{j};",
                j * bs_stride * 4
            )
            .unwrap();
        }
    } else {
        writeln!(
            out,
            "    st.shared.v4.f32 [%r_wr_b], {{%fb0, %fb1, %fb2, %fb3}};"
        )
        .unwrap();
    }
    writeln!(out, "    shr.b32 %r_t0, %r_pb0, 16;").unwrap();
    if !config.transpose_lhs {
        for c in 0..4u32 {
            writeln!(
                out,
                "    st.shared.f32 [%r_wr_a + {}], %fpa{};",
                (c * as_stride + 64) * 4,
                4 + c
            )
            .unwrap();
        }
    } else {
        writeln!(
            out,
            "    st.shared.v4.f32 [%r_wr_a + {}], {{%fpa4, %fpa5, %fpa6, %fpa7}};",
            8 * as_stride * 4
        )
        .unwrap();
    }

    // 3. Dequantize upper 4 nibbles of B -> %fb4..7 and store B high 4
    emit_lop3_dequant_4(out, "%r_t0", "%f_pbs", 4);
    if config.transpose_rhs {
        for j in 0..4u32 {
            writeln!(
                out,
                "    st.shared.f32 [%r_wr_b + {}], %fb{};",
                (4 + j) * bs_stride * 4,
                4 + j
            )
            .unwrap();
        }
    } else {
        writeln!(
            out,
            "    st.shared.v4.f32 [%r_wr_b + 16], {{%fb4, %fb5, %fb6, %fb7}};"
        )
        .unwrap();
    }
}

/// Emits the unified cooperative `lop3.b32` dequant-to-SMEM fast path (`128x128x16`,
/// `33,792 B` double-buffered SMEM, `<= 128` regs, `0` spills, `2 CTAs/SM = 25%` occ)
/// supporting both NT (`group_size >= 16`, multiple of 16) and NN (pow2 `group_size >= 8`).
fn emit_fast_path(out: &mut String, config: &GemmQ4Config) {
    let bm = config.bm;
    let bn = config.bn;
    let bk = config.bk;
    let gs = config.group_size;
    let as_stride = config.as_stride();
    let bs_stride = config.bs_f32_stride();
    let as_stage_bytes = config.as_stage_bytes();
    let stage_bytes = config.fast_stage_bytes();
    let inner_pairs = (bk / 2) - 1; // 7 pairs for BK=16

    writeln!(
        out,
        "\n    // === Fast path setup & alignment check (cooperative lop3 dequant-to-SMEM) ==="
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [param_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bq, [param_b_nibbles];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs, [param_b_scales];").unwrap();
    writeln!(out, "    ld.param.u32 %r_m, [param_m];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_a];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_a, %rd_bz, %rd_tmp, %rd_a;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_b];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bq, %rd_bz, %rd_tmp, %rd_bq;").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bs, %rd_bz, %rd_tmp, %rd_bs;").unwrap();

    // Check alignment: ptr_a % 16 == 0, ld_a % 4 == 0, ptr_bq % 4 == 0, K >= BK,
    // and (NT: K % gs == 0) or (NN: N % gs == 0, where gs >= 8 is pow2).
    let ld_a_reg = if config.transpose_lhs { "%r_m" } else { "%r_k" };
    writeln!(out, "    and.b64 %rd_tmp, %rd_a, 15;").unwrap();
    writeln!(out, "    setp.eq.u64 %p0, %rd_tmp, 0;").unwrap();
    writeln!(out, "    and.b32 %r_t0, {ld_a_reg}, 3;").unwrap();
    writeln!(out, "    setp.eq.and.u32 %p0, %r_t0, 0, %p0;").unwrap();
    writeln!(out, "    and.b64 %rd_tmp, %rd_bq, 3;").unwrap();
    writeln!(out, "    setp.eq.and.u64 %p0, %rd_tmp, 0, %p0;").unwrap();
    if config.transpose_rhs {
        emit_rem_u32(out, "%r_k", gs, "%r_t0");
    } else {
        writeln!(out, "    and.b32 %r_t0, %r_n, {};", gs - 1).unwrap();
    }
    writeln!(out, "    setp.eq.and.u32 %p0, %r_t0, 0, %p0;").unwrap();
    writeln!(out, "    setp.ge.and.u32 %p0, %r_k, {bk}, %p0;").unwrap();
    writeln!(out, "    @%p0 bra FAST_ENTER;").unwrap();
    writeln!(out, "    mov.u32 %r_kbase, 0;").unwrap();
    writeln!(out, "    bra FALLBACK_ENTRY;").unwrap();

    writeln!(out, "\nFAST_ENTER:").unwrap();
    emit_cta_swizzle(out, bm, bn);
    emit_thread_tile_coords(out, config);

    // 32-bit SMEM base and per-thread warp-tiled read pointers (%r_cur_a, %r_cur_bq = Bs_f32)
    writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_smem_base, %rd_tmp;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_wm, 7;").unwrap();
    writeln!(out, "    shl.b32 %r_t1, %r_lm, 4;").unwrap();
    writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t1;").unwrap();
    writeln!(out, "    add.u32 %r_cur_a, %r_smem_base, %r_t0;").unwrap();

    writeln!(out, "    shl.b32 %r_t0, %r_wn, 8;").unwrap();
    writeln!(out, "    shl.b32 %r_t1, %r_ln, 4;").unwrap();
    writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t1;").unwrap();
    writeln!(out, "    add.u32 %r_t0, %r_t0, {as_stage_bytes};").unwrap();
    writeln!(out, "    add.u32 %r_cur_bq, %r_smem_base, %r_t0;").unwrap();

    // Setup A hoisted global & SMEM write pointers (2 steps of v4.f32 per thread)
    if !config.transpose_lhs {
        // A[M, K]: vpr = 4 threads/row, 64 rows/step, 2 steps
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 2;").unwrap(); // row0_local (0..63)
        writeln!(out, "    and.b32 %r_t1, %r_tid, 3;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap(); // k_local (0,4,8,12)
        writeln!(out, "    mad.lo.u32 %r_t2, %r_t1, {as_stride}, %r_t0;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    add.u32 %r_wr_a, %r_smem_base, %r_t2;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_bm, %r_t0;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_a0, %r_t0, %r_m;").unwrap();
        writeln!(out, "    add.u32 %r_t2, %r_t0, 64;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_a1, %r_t2, %r_m;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_k, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_ga, %rd_a, %rd_elem;").unwrap();
    } else {
        // A[K, M]: vpr = 32 threads/row, 8 rows/step, 2 steps
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 5;").unwrap(); // k0_local (0..7)
        writeln!(out, "    and.b32 %r_t1, %r_tid, 31;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap(); // m_local (0..124)
        writeln!(out, "    mad.lo.u32 %r_t2, %r_t0, {as_stride}, %r_t1;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    add.u32 %r_wr_a, %r_smem_base, %r_t2;").unwrap();
        writeln!(out, "    add.u32 %r_t1, %r_bm, %r_t1;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_a0, %r_t1, %r_m;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_m, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_ga, %rd_a, %rd_elem;").unwrap();
    }

    // Setup B hoisted global & SMEM write pointers (1 u32 = 8 nibbles + 1 f32 scale per thread)
    if config.transpose_rhs {
        // NT B[N, K]: n_local = tid & 127 (0..127), k_half = tid >> 7 (0..1)
        // Zero bank conflicts on st.shared.f32: each warp has fixed k_half and 32 consecutive n_local!
        writeln!(out, "    and.b32 %r_t0, %r_tid, 127;").unwrap(); // n_local
        writeln!(out, "    shr.u32 %r_t1, %r_tid, 7;").unwrap(); // k_half
        writeln!(out, "    shl.b32 %r_t2, %r_t1, 3;").unwrap(); // k_base = k_half * 8
        writeln!(out, "    mad.lo.u32 %r_t3, %r_t2, {bs_stride}, %r_t0;").unwrap();
        writeln!(out, "    shl.b32 %r_t3, %r_t3, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t3, %r_t3, {as_stage_bytes};").unwrap();
        writeln!(out, "    add.u32 %r_wr_b, %r_smem_base, %r_t3;").unwrap();

        writeln!(out, "    add.u32 %r_t0, %r_bn, %r_t0;").unwrap(); // global row_n
        writeln!(out, "    setp.lt.u32 %p_b0, %r_t0, %r_n;").unwrap();
        writeln!(out, "    shr.u32 %r_t2, %r_k, 1;").unwrap(); // K / 2 bytes per row
        writeln!(out, "    shl.b32 %r_t3, %r_t1, 2;").unwrap(); // k_half * 4 bytes
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t3;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_t2, %rd_tmp;").unwrap();
        writeln!(out, "    add.u64 %rd_gb, %rd_bq, %rd_elem;").unwrap();

        emit_div_u32(out, "%r_k", gs, "%r_t2"); // blocks_per_row = K / gs
        writeln!(out, "    mul.wide.u32 %rd_elem, %r_t0, %r_t2;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_gbs, %rd_bs, %rd_elem;").unwrap();
    } else {
        // NN B[K, N]: k_local = tid >> 4 (0..15), n_local = (tid & 15) * 8 (0..120)
        let gs_shift = gs.trailing_zeros();
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 4;").unwrap(); // k_local
        writeln!(out, "    and.b32 %r_t1, %r_tid, 15;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 3;").unwrap(); // n_local = n_vec8 * 8
        writeln!(out, "    mad.lo.u32 %r_t2, %r_t0, {bs_stride}, %r_t1;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t2, %r_t2, {as_stage_bytes};").unwrap();
        writeln!(out, "    add.u32 %r_wr_b, %r_smem_base, %r_t2;").unwrap();

        writeln!(out, "    add.u32 %r_t1, %r_bn, %r_t1;").unwrap(); // global col_n
        writeln!(out, "    setp.lt.u32 %p_b0, %r_t1, %r_n;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_n, %rd_tmp;").unwrap();
        writeln!(out, "    shr.u64 %rd_elem, %rd_elem, 1;").unwrap();
        writeln!(out, "    add.u64 %rd_gb, %rd_bq, %rd_elem;").unwrap();

        writeln!(out, "    shr.u32 %r_t2, %r_n, {gs_shift};").unwrap(); // n_blocks = N / gs
        writeln!(out, "    shr.u32 %r_t3, %r_t1, {gs_shift};").unwrap(); // s_col
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t3;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_t2, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_gbs, %rd_bs, %rd_elem;").unwrap();
    }

    // === PROLOGUE: Load tile 0 -> dequantize -> SMEM stage 0 ===
    writeln!(out, "\n    // Fast prologue: tile 0 -> cooperative lop3 dequant -> SMEM stage 0")
        .unwrap();
    for c in 0..8u32 {
        writeln!(out, "    mov.f32 %fpa{c}, 0f00000000;").unwrap();
    }
    writeln!(out, "    mov.b32 %r_pb0, 0x88888888;").unwrap();
    writeln!(out, "    mov.f32 %f_pbs, 0f00000000;").unwrap();

    emit_fast_load_a(out, config);
    emit_fast_load_b(out, config, false);
    emit_fast_commit_ab(out, config);

    writeln!(out, "    add.u32 %r_wr_a, %r_wr_a, {stage_bytes};").unwrap();
    writeln!(out, "    add.u32 %r_wr_b, %r_wr_b, {stage_bytes};").unwrap();
    writeln!(out, "    mov.s32 %r_stage_delta, {stage_bytes};").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    // Preload kk = 0 fragments from SMEM stage 0 into register buffer 0
    emit_warp_lds_a(out, "%r_cur_a", 0, 0, 0, as_stride);
    emit_warp_lds_a(out, "%r_cur_a", 0, 1, 0, as_stride);
    emit_warp_lds_b(out, "%r_cur_bq", 0, 0, 0, bs_stride);
    emit_warp_lds_b(out, "%r_cur_bq", 0, 1, 0, bs_stride);

    // Remaining full tiles after tile 0: kt_rem = (K / 16) - 1
    writeln!(out, "    shr.u32 %r_kt_rem, %r_k, 4;").unwrap();
    writeln!(out, "    sub.u32 %r_kt_rem, %r_kt_rem, 1;").unwrap();

    // === MAIN DOUBLE-BUFFERED K-LOOP ===
    // Rolled-by-2 pure FP32 inner loop (7 pairs + 1 peeled pair = 16 K-steps = 1,024 FMAs)
    // fits inside Pascal 8 KB L1 I-cache with 0 in-loop dequant ops!
    let rewind_a = inner_pairs * 2 * as_stride * 4;
    let rewind_b = inner_pairs * 2 * bs_stride * 4;
    writeln!(out, "\nFAST_K_LOOP:").unwrap();
    writeln!(out, "    setp.gt.u32 %p_has_next, %r_kt_rem, 0;").unwrap();
    writeln!(out, "    @!%p_has_next bra FAST_SKIP_PREFETCH;").unwrap();
    emit_fast_load_a(out, config);
    emit_fast_load_b(out, config, true);
    writeln!(out, "FAST_SKIP_PREFETCH:").unwrap();

    writeln!(out, "    add.u32 %r_kc, %r_cur_a, {rewind_a};").unwrap();
    writeln!(out, "FAST_INNER_PAIR:").unwrap();
    emit_k_step_interleaved(
        out,
        "%r_cur_a",
        "%r_cur_bq",
        0,
        1,
        Some(1),
        as_stride,
        bs_stride,
    );
    emit_k_step_interleaved(
        out,
        "%r_cur_a",
        "%r_cur_bq",
        1,
        0,
        Some(2),
        as_stride,
        bs_stride,
    );
    writeln!(
        out,
        "    add.u32 %r_cur_a, %r_cur_a, {};",
        2 * as_stride * 4
    )
    .unwrap();
    writeln!(
        out,
        "    add.u32 %r_cur_bq, %r_cur_bq, {};",
        2 * bs_stride * 4
    )
    .unwrap();
    writeln!(out, "    setp.ne.u32 %p0, %r_cur_a, %r_kc;").unwrap();
    writeln!(out, "    @%p0 bra FAST_INNER_PAIR;").unwrap();

    // Final pair: k = 14 (preload k = 15) and k = 15 (overlaps next-tile A/B commit & lop3 dequant)
    emit_k_step_interleaved(
        out,
        "%r_cur_a",
        "%r_cur_bq",
        0,
        1,
        Some(1),
        as_stride,
        bs_stride,
    );
    emit_k_step_final_with_commit(out, config);

    // End of K-tile: sync, rewind & flip stages, preload kk=0
    writeln!(out, "    @!%p_has_next bra FAST_LOOP_DONE;").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "    sub.u32 %r_cur_a, %r_cur_a, {rewind_a};").unwrap();
    writeln!(out, "    add.s32 %r_cur_a, %r_cur_a, %r_stage_delta;").unwrap();
    writeln!(out, "    sub.u32 %r_cur_bq, %r_cur_bq, {rewind_b};").unwrap();
    writeln!(out, "    add.s32 %r_cur_bq, %r_cur_bq, %r_stage_delta;").unwrap();
    writeln!(out, "    sub.s32 %r_wr_a, %r_wr_a, %r_stage_delta;").unwrap();
    writeln!(out, "    sub.s32 %r_wr_b, %r_wr_b, %r_stage_delta;").unwrap();
    writeln!(out, "    neg.s32 %r_stage_delta, %r_stage_delta;").unwrap();

    emit_warp_lds_a(out, "%r_cur_a", 0, 0, 0, as_stride);
    emit_warp_lds_a(out, "%r_cur_a", 0, 1, 0, as_stride);
    emit_warp_lds_b(out, "%r_cur_bq", 0, 0, 0, bs_stride);
    emit_warp_lds_b(out, "%r_cur_bq", 0, 1, 0, bs_stride);

    writeln!(out, "    sub.u32 %r_kt_rem, %r_kt_rem, 1;").unwrap();
    writeln!(out, "    bra FAST_K_LOOP;").unwrap();

    writeln!(out, "\nFAST_LOOP_DONE:").unwrap();
    if config.transpose_rhs {
        // K % gs == 0 and gs % 16 == 0 => K % 16 == 0 always
        writeln!(out, "    bra EPILOGUE;").unwrap();
    } else {
        // Check if K % 16 != 0 requires a single tail tile in the fallback path
        writeln!(out, "    and.b32 %r_t0, %r_k, 15;").unwrap();
        writeln!(out, "    setp.eq.u32 %p0, %r_t0, 0;").unwrap();
        writeln!(out, "    @%p0 bra EPILOGUE;").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    sub.u32 %r_kbase, %r_k, %r_t0;").unwrap();
    }
}

/// Emits the compact, exact scalar-guarded fallback path for odd/unaligned shapes,
/// arbitrary even `group_size >= 2`, and `K % BK != 0` tails.
fn emit_fallback_path(out: &mut String, config: &GemmQ4Config) {
    let bm = config.bm;
    let bn = config.bn;
    let bk = config.bk;
    let tm = config.tm;
    let tn = config.tn;
    let gs = config.group_size;
    let num_threads = config.num_threads();
    let as_stride = config.as_stride();
    let as_stage_bytes = config.as_stage_bytes();
    let bsq_off = as_stage_bytes;
    let bss_off = bsq_off + config.bsq_stage_bytes();
    let brem_off = bss_off + config.bss_stage_bytes();
    let s_per_row = config.scales_per_row();
    let use_warp_tile = config.uses_warp_tile();
    let vec_cols = tn.is_multiple_of(4);
    let col_group_stride = config.col_group_stride();

    let total_a_vec4 = (bm * bk) / 4;
    let total_bq_u32 = (bn * bk) / 8;

    writeln!(out, "\nFALLBACK_ENTRY:").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [param_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bq, [param_b_nibbles];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs, [param_b_scales];").unwrap();
    writeln!(out, "    ld.param.u32 %r_m, [param_m];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nblk, [param_num_b_blocks];").unwrap();
    writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_a];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_a, %rd_bz, %rd_tmp, %rd_a;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_b];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bq, %rd_bz, %rd_tmp, %rd_bq;").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bs, %rd_bz, %rd_tmp, %rd_bs;").unwrap();

    emit_cta_swizzle(out, bm, bn);
    emit_thread_tile_coords(out, config);

    writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_smem_base, %rd_tmp;").unwrap();

    // Base SMEM read pointers in stage 0
    if use_warp_tile {
        writeln!(out, "    shl.b32 %r_t0, %r_wm, 7;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_lm, 4;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t1;").unwrap();
        writeln!(out, "    add.u32 %r_wr_a, %r_smem_base, %r_t0;").unwrap(); // base rd_a
        if config.transpose_rhs {
            writeln!(out, "    shl.b32 %r_t0, %r_wn, 8;").unwrap();
            writeln!(out, "    shl.b32 %r_t1, %r_ln, 4;").unwrap();
            writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t1;").unwrap();
            writeln!(out, "    add.u32 %r_t1, %r_t0, {bsq_off};").unwrap();
            writeln!(out, "    add.u32 %r_wr_b, %r_smem_base, %r_t1;").unwrap(); // base rd_bq
            writeln!(out, "    add.u32 %r_t1, %r_t0, {bss_off};").unwrap();
            writeln!(out, "    add.u32 %r_wr_bs, %r_smem_base, %r_t1;").unwrap(); // base rd_bs
        } else {
            writeln!(out, "    shl.b32 %r_t0, %r_wn, 5;").unwrap();
            writeln!(out, "    shl.b32 %r_t1, %r_ln, 1;").unwrap();
            writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t1;").unwrap();
            writeln!(out, "    add.u32 %r_t0, %r_t0, {bsq_off};").unwrap();
            writeln!(out, "    add.u32 %r_wr_b, %r_smem_base, %r_t0;").unwrap(); // base rd_bq
            writeln!(out, "    add.u32 %r_wr_bs, %r_smem_base, {bss_off};").unwrap(); // base rd_bs
        }
    } else {
        writeln!(out, "    mul.lo.u32 %r_t0, %r_ty, {};", tm * 4).unwrap();
        writeln!(out, "    add.u32 %r_wr_a, %r_smem_base, %r_t0;").unwrap();
        if config.transpose_rhs {
            let n_read_mul = if vec_cols { 16 } else { tn * 4 };
            writeln!(out, "    mul.lo.u32 %r_t0, %r_tx, {n_read_mul};").unwrap();
            writeln!(out, "    add.u32 %r_t1, %r_t0, {bsq_off};").unwrap();
            writeln!(out, "    add.u32 %r_wr_b, %r_smem_base, %r_t1;").unwrap();
            writeln!(out, "    add.u32 %r_t1, %r_t0, {bss_off};").unwrap();
            writeln!(out, "    add.u32 %r_wr_bs, %r_smem_base, %r_t1;").unwrap();
        } else {
            if vec_cols {
                writeln!(out, "    shl.b32 %r_t0, %r_tx, 1;").unwrap();
            } else {
                writeln!(out, "    mov.u32 %r_t0, 0;").unwrap();
            }
            writeln!(out, "    add.u32 %r_t0, %r_t0, {bsq_off};").unwrap();
            writeln!(out, "    add.u32 %r_wr_b, %r_smem_base, %r_t0;").unwrap();
            writeln!(out, "    add.u32 %r_wr_bs, %r_smem_base, {bss_off};").unwrap();
        }
    }

    writeln!(out, "\nFALLBACK_K_LOOP:").unwrap();

    // 1. Rolled A load into SMEM stage 0 (scalar bounds-checked, zero-padded OOB)
    writeln!(out, "    mov.u32 %r_kc, %r_tid;").unwrap();
    writeln!(out, "FB_LA_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_kc, {total_a_vec4};").unwrap();
    writeln!(out, "    @%p0 bra FB_LA_DONE;").unwrap();
    writeln!(out, "    mov.f32 %fpa0, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %fpa1, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %fpa2, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %fpa3, 0f00000000;").unwrap();

    let (a_outer, a_ld) = if !config.transpose_lhs {
        emit_div_rem(out, "%r_kc", bk / 4, "%r_t1", "%r_t2"); // t1=m_local, t2=k_vec
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    mad.lo.u32 %r_sw_addr, %r_t2, {as_stride}, %r_t1;").unwrap();
        writeln!(out, "    shl.b32 %r_sw_addr, %r_sw_addr, 2;").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_sw_addr;").unwrap();
        writeln!(out, "    add.u32 %r_row, %r_bm, %r_t1;").unwrap();
        writeln!(out, "    add.u32 %r_col, %r_kbase, %r_t2;").unwrap();
        ("%r_m", "%r_k")
    } else {
        emit_div_rem(out, "%r_kc", bm / 4, "%r_t1", "%r_t2"); // t1=k_local, t2=m_vec
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    mad.lo.u32 %r_sw_addr, %r_t1, {as_stride}, %r_t2;").unwrap();
        writeln!(out, "    shl.b32 %r_sw_addr, %r_sw_addr, 2;").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_sw_addr;").unwrap();
        writeln!(out, "    add.u32 %r_row, %r_kbase, %r_t1;").unwrap();
        writeln!(out, "    add.u32 %r_col, %r_bm, %r_t2;").unwrap();
        ("%r_k", "%r_m")
    };
    writeln!(out, "    setp.ge.u32 %p0, %r_row, {a_outer};").unwrap();
    writeln!(out, "    @%p0 bra FB_LA_STORE;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, {a_ld}, %rd_tmp;").unwrap();
    writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_a, %rd_elem;").unwrap();
    for c in 0..4u32 {
        if c == 0 {
            writeln!(out, "    setp.lt.u32 %p0, %r_col, {a_ld};").unwrap();
            writeln!(out, "    @%p0 ld.global.f32 %fpa0, [%rd_addr];").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_col_c, %r_col, {c};").unwrap();
            writeln!(out, "    setp.lt.u32 %p0, %r_col_c, {a_ld};").unwrap();
            writeln!(out, "    @%p0 ld.global.f32 %fpa{c}, [%rd_addr + {}];", c * 4).unwrap();
        }
    }
    writeln!(out, "FB_LA_STORE:").unwrap();
    if !config.transpose_lhs {
        for c in 0..4u32 {
            writeln!(
                out,
                "    st.shared.f32 [%r_sw_addr + {}], %fpa{c};",
                c * as_stride * 4
            )
            .unwrap();
        }
    } else {
        writeln!(
            out,
            "    st.shared.v4.f32 [%r_sw_addr], {{%fpa0, %fpa1, %fpa2, %fpa3}};"
        )
        .unwrap();
    }
    writeln!(out, "    add.u32 %r_kc, %r_kc, {num_threads};").unwrap();
    writeln!(out, "    bra FB_LA_LOOP;").unwrap();
    writeln!(out, "FB_LA_DONE:").unwrap();

    // 2. Rolled B_q load into SMEM stage 0 (scalar nibble-by-nibble bounds-checked, 0x88888888 OOB)
    writeln!(out, "    mov.u32 %r_kc, %r_tid;").unwrap();
    writeln!(out, "FB_LBQ_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_kc, {total_bq_u32};").unwrap();
    writeln!(out, "    @%p0 bra FB_LBQ_DONE;").unwrap();
    writeln!(out, "    mov.b32 %r_pb0, 0x88888888;").unwrap();

    let (b_outer, b_ld) = if config.transpose_rhs {
        let bsq_stride = config.bsq_nt_stride();
        emit_div_rem(out, "%r_kc", bk / 8, "%r_t1", "%r_t2"); // t1=n_local, t2=k_chunk
        writeln!(out, "    mad.lo.u32 %r_sw_addr, %r_t2, {bsq_stride}, %r_t1;").unwrap();
        writeln!(out, "    shl.b32 %r_sw_addr, %r_sw_addr, 2;").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_sw_addr, {bsq_off};").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_sw_addr;").unwrap();
        writeln!(out, "    add.u32 %r_row, %r_bn, %r_t1;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 3;").unwrap();
        writeln!(out, "    add.u32 %r_col, %r_kbase, %r_t2;").unwrap();
        ("%r_n", "%r_k")
    } else {
        let bsq_row_bytes = config.bsq_nn_row_bytes();
        emit_div_rem(out, "%r_kc", bn / 8, "%r_t1", "%r_t2"); // t1=kk, t2=u32_col
        writeln!(out, "    shl.b32 %r_sw_addr, %r_t2, 2;").unwrap();
        writeln!(
            out,
            "    mad.lo.u32 %r_sw_addr, %r_t1, {bsq_row_bytes}, %r_sw_addr;"
        )
        .unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_sw_addr, {bsq_off};").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_sw_addr;").unwrap();
        writeln!(out, "    add.u32 %r_row, %r_kbase, %r_t1;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 3;").unwrap();
        writeln!(out, "    add.u32 %r_col, %r_bn, %r_t2;").unwrap();
        ("%r_k", "%r_n")
    };
    writeln!(out, "    setp.ge.u32 %p0, %r_row, {b_outer};").unwrap();
    writeln!(out, "    @%p0 bra FB_LBQ_STORE;").unwrap();
    writeln!(out, "    mov.b32 %r_pb0, 0;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, {b_ld}, %rd_tmp;").unwrap();
    writeln!(out, "    mov.u32 %r_pair, 0;").unwrap();
    writeln!(out, "FB_LBQ_NIB:").unwrap();
    writeln!(out, "    add.u32 %r_col_c, %r_col, %r_pair;").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_col_c, {b_ld};").unwrap();
    writeln!(out, "    mov.u32 %r_q, 8;").unwrap();
    writeln!(out, "    @!%p0 bra FB_LBQ_NIB_SKIP;").unwrap();
    writeln!(out, "    shr.u64 %rd_tmp, %rd_elem, 1;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_bq, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.u8 %r_byte, [%rd_addr];").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_sh, %rd_elem;").unwrap();
    writeln!(out, "    and.b32 %r_sh, %r_sh, 1;").unwrap();
    writeln!(out, "    shl.b32 %r_sh, %r_sh, 2;").unwrap();
    writeln!(out, "    shr.u32 %r_q, %r_byte, %r_sh;").unwrap();
    writeln!(out, "    and.b32 %r_q, %r_q, 15;").unwrap();
    writeln!(out, "FB_LBQ_NIB_SKIP:").unwrap();
    writeln!(out, "    shl.b32 %r_sh, %r_pair, 2;").unwrap();
    writeln!(out, "    shl.b32 %r_q, %r_q, %r_sh;").unwrap();
    writeln!(out, "    or.b32 %r_pb0, %r_pb0, %r_q;").unwrap();
    writeln!(out, "    add.u64 %rd_elem, %rd_elem, 1;").unwrap();
    writeln!(out, "    add.u32 %r_pair, %r_pair, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_pair, 8;").unwrap();
    writeln!(out, "    @%p0 bra FB_LBQ_NIB;").unwrap();
    writeln!(out, "FB_LBQ_STORE:").unwrap();
    writeln!(out, "    st.shared.b32 [%r_sw_addr], %r_pb0;").unwrap();
    writeln!(out, "    add.u32 %r_kc, %r_kc, {num_threads};").unwrap();
    writeln!(out, "    bra FB_LBQ_LOOP;").unwrap();
    writeln!(out, "FB_LBQ_DONE:").unwrap();

    // 3. Rolled Scales + rem0 load into SMEM stage 0
    if config.transpose_rhs {
        let bss_stride = config.bss_nt_stride();
        writeln!(out, "    mov.u32 %r_kc, %r_tid;").unwrap();
        writeln!(out, "FB_NTS_LOOP:").unwrap();
        writeln!(out, "    setp.ge.u32 %p0, %r_kc, {bn};").unwrap();
        writeln!(out, "    @%p0 bra FB_NTS_DONE;").unwrap();
        writeln!(out, "    add.u32 %r_row, %r_bn, %r_kc;").unwrap();
        writeln!(out, "    mov.u32 %r_rem0, 0;").unwrap();
        writeln!(out, "    setp.lt.u32 %p1, %r_row, %r_n;").unwrap();
        writeln!(out, "    setp.lt.and.u32 %p1, %r_kbase, %r_k, %p1;").unwrap();
        writeln!(out, "    mov.u64 %rd_sbase, 0;").unwrap();
        writeln!(out, "    @!%p1 bra FB_NTS_REM;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_kbase;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, %r_k, %rd_tmp;").unwrap();
        emit_div_rem_u64(out, "%rd_elem", gs, "%rd_sbase", "%r_rem0");
        writeln!(out, "FB_NTS_REM:").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_kc, 2;").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_t1, {brem_off};").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_sw_addr;").unwrap();
        writeln!(out, "    st.shared.u32 [%r_sw_addr], %r_rem0;").unwrap();

        // Rolled loop over s_i = 0..s_per_row
        writeln!(out, "    mov.u32 %r_pair, 0;").unwrap();
        writeln!(out, "FB_NTS_S_LOOP:").unwrap();
        writeln!(out, "    mov.f32 %f_q, 0f00000000;").unwrap();
        writeln!(out, "    @!%p1 bra FB_NTS_S_ST;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_pair;").unwrap();
        writeln!(out, "    add.u64 %rd_elem, %rd_sbase, %rd_tmp;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_nblk;").unwrap();
        writeln!(out, "    setp.lt.u64 %p0, %rd_elem, %rd_tmp;").unwrap();
        writeln!(out, "    @!%p0 bra FB_NTS_S_ST;").unwrap();
        writeln!(out, "    shl.b64 %rd_tmp, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_bs, %rd_tmp;").unwrap();
        writeln!(out, "    ld.global.f32 %f_q, [%rd_addr];").unwrap();
        writeln!(out, "FB_NTS_S_ST:").unwrap();
        writeln!(
            out,
            "    mad.lo.u32 %r_sw_addr, %r_pair, {bss_stride}, %r_kc;"
        )
        .unwrap();
        writeln!(out, "    shl.b32 %r_sw_addr, %r_sw_addr, 2;").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_sw_addr, {bss_off};").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_sw_addr;").unwrap();
        writeln!(out, "    st.shared.f32 [%r_sw_addr], %f_q;").unwrap();
        writeln!(out, "    add.u32 %r_pair, %r_pair, 1;").unwrap();
        writeln!(out, "    setp.lt.u32 %p0, %r_pair, {s_per_row};").unwrap();
        writeln!(out, "    @%p0 bra FB_NTS_S_LOOP;").unwrap();

        writeln!(out, "    add.u32 %r_kc, %r_kc, {num_threads};").unwrap();
        writeln!(out, "    bra FB_NTS_LOOP;").unwrap();
        writeln!(out, "FB_NTS_DONE:").unwrap();
    } else {
        let total_s = bk * s_per_row;
        writeln!(out, "    mov.u32 %r_kc, %r_tid;").unwrap();
        writeln!(out, "FB_NNS_LOOP:").unwrap();
        writeln!(out, "    setp.ge.u32 %p0, %r_kc, {total_s};").unwrap();
        writeln!(out, "    @%p0 bra FB_NNS_DONE;").unwrap();
        emit_div_rem(out, "%r_kc", s_per_row, "%r_t0", "%r_t1"); // t0=kk, t1=s_i
        writeln!(out, "    add.u32 %r_row, %r_kbase, %r_t0;").unwrap();
        writeln!(out, "    mov.f32 %f_q, 0f00000000;").unwrap();
        writeln!(out, "    mov.u32 %r_rem0, 0;").unwrap();
        writeln!(out, "    setp.ge.u32 %p0, %r_row, %r_k;").unwrap();
        writeln!(out, "    @%p0 bra FB_NNS_ST;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_bn;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, %r_n, %rd_tmp;").unwrap();
        emit_div_rem_u64(out, "%rd_elem", gs, "%rd_sbase", "%r_rem0");
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    add.u64 %rd_sbase, %rd_sbase, %rd_tmp;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_nblk;").unwrap();
        writeln!(out, "    setp.lt.u64 %p0, %rd_sbase, %rd_tmp;").unwrap();
        writeln!(out, "    @!%p0 bra FB_NNS_ST;").unwrap();
        writeln!(out, "    shl.b64 %rd_tmp, %rd_sbase, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_bs, %rd_tmp;").unwrap();
        writeln!(out, "    ld.global.f32 %f_q, [%rd_addr];").unwrap();
        writeln!(out, "FB_NNS_ST:").unwrap();
        writeln!(out, "    shl.b32 %r_sw_addr, %r_kc, 2;").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_sw_addr, {bss_off};").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_sw_addr;").unwrap();
        writeln!(out, "    st.shared.f32 [%r_sw_addr], %f_q;").unwrap();
        writeln!(out, "    setp.ne.u32 %p0, %r_t1, 0;").unwrap();
        writeln!(out, "    @%p0 bra FB_NNS_NEXT;").unwrap();
        writeln!(out, "    shl.b32 %r_sw_addr, %r_t0, 2;").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_sw_addr, {brem_off};").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_sw_addr;").unwrap();
        writeln!(out, "    st.shared.u32 [%r_sw_addr], %r_rem0;").unwrap();
        writeln!(out, "FB_NNS_NEXT:").unwrap();
        writeln!(out, "    add.u32 %r_kc, %r_kc, {num_threads};").unwrap();
        writeln!(out, "    bra FB_NNS_LOOP;").unwrap();
        writeln!(out, "FB_NNS_DONE:").unwrap();
    }

    writeln!(out, "    bar.sync 0;").unwrap();

    // 4. Compact rolled inner compute loop over kk = 0..BK
    writeln!(out, "    mov.u32 %r_kc, 0;").unwrap(); // kk = 0..BK
    writeln!(out, "    mov.u32 %r_cur_a, %r_wr_a;").unwrap();
    writeln!(out, "FB_COMP_LOOP:").unwrap();

    // Load A fragment into %fa0..tm-1
    if use_warp_tile {
        writeln!(
            out,
            "    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%r_cur_a];"
        )
        .unwrap();
        writeln!(
            out,
            "    ld.shared.v4.f32 {{%fa4, %fa5, %fa6, %fa7}}, [%r_cur_a + 64];"
        )
        .unwrap();
    } else if tm.is_multiple_of(4) {
        for g in 0..(tm / 4) {
            let i0 = g * 4;
            writeln!(
                out,
                "    ld.shared.v4.f32 {{%fa{}, %fa{}, %fa{}, %fa{}}}, [%r_cur_a + {}];",
                i0,
                i0 + 1,
                i0 + 2,
                i0 + 3,
                g * 16
            )
            .unwrap();
        }
    } else {
        for i in 0..tm {
            writeln!(out, "    ld.shared.f32 %fa{i}, [%r_cur_a + {}];", i * 4).unwrap();
        }
    }

    if config.transpose_rhs {
        let bsq_stride = config.bsq_nt_stride();
        let bss_stride = config.bss_nt_stride();
        // k_chunk = kk >> 3, bit_pos = (kk & 7) << 2
        writeln!(out, "    shr.u32 %r_t0, %r_kc, 3;").unwrap();
        writeln!(out, "    mad.lo.u32 %r_cur_bq, %r_t0, {}, %r_wr_b;", bsq_stride * 4).unwrap();
        writeln!(out, "    and.b32 %r_sh, %r_kc, 7;").unwrap();
        writeln!(out, "    shl.b32 %r_sh, %r_sh, 2;").unwrap();

        if use_warp_tile {
            // Two 4-column halves reusing %fb0..3
            for half in 0..2u32 {
                let n_byte_off = half * 128; // +32 elements
                writeln!(
                    out,
                    "    ld.shared.v4.u32 {{%rq0, %rq1, %rq2, %rq3}}, [%r_cur_bq + {n_byte_off}];"
                )
                .unwrap();
                for c in 0..4u32 {
                    let elem_off = half * 32 + c;
                    // rem0 at smem_base + brem_off + (warp_n*64 + lane_n*4 + elem_off)*4
                    writeln!(out, "    shl.b32 %r_t0, %r_wn, 6;").unwrap();
                    writeln!(out, "    shl.b32 %r_t1, %r_ln, 2;").unwrap();
                    writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t1;").unwrap();
                    if elem_off > 0 {
                        writeln!(out, "    add.u32 %r_t0, %r_t0, {elem_off};").unwrap();
                    }
                    writeln!(out, "    shl.b32 %r_t1, %r_t0, 2;").unwrap();
                    writeln!(out, "    add.u32 %r_t1, %r_t1, {brem_off};").unwrap();
                    writeln!(out, "    add.u32 %r_t1, %r_smem_base, %r_t1;").unwrap();
                    writeln!(out, "    ld.shared.u32 %r_rem0, [%r_t1];").unwrap();
                    writeln!(out, "    add.u32 %r_t1, %r_rem0, %r_kc;").unwrap();
                    emit_div_u32(out, "%r_t1", gs, "%r_t2");
                    writeln!(
                        out,
                        "    mad.lo.u32 %r_t2, %r_t2, {}, %r_wr_bs;",
                        bss_stride * 4
                    )
                    .unwrap();
                    writeln!(
                        out,
                        "    ld.shared.f32 %fs0, [%r_t2 + {}];",
                        n_byte_off + c * 4
                    )
                    .unwrap();
                    writeln!(out, "    shr.u32 %r_q, %rq{c}, %r_sh;").unwrap();
                    writeln!(
                        out,
                        "    lop3.b32 %r_q, %r_q, 0x0000000F, 0x4B000000, 0xEA;"
                    )
                    .unwrap();
                    writeln!(out, "    mov.b32 %f_q, %r_q;").unwrap();
                    writeln!(out, "    add.rn.f32 %f_q, %f_q, 0fCB000008;").unwrap();
                    writeln!(out, "    mul.rn.f32 %fb{c}, %f_q, %fs0;").unwrap();
                }
                for i in 0..8u32 {
                    for c in 0..4u32 {
                        let c_idx = i * 8 + half * 4 + c;
                        writeln!(
                            out,
                            "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{c}, %fc{c_idx};"
                        )
                        .unwrap();
                    }
                }
            }
        } else {
            for j in 0..tn {
                let col_elem_off = if vec_cols {
                    (j / 4) * col_group_stride + (j % 4)
                } else {
                    j
                };
                let col_byte_off = col_elem_off * 4;
                writeln!(out, "    ld.shared.u32 %rq0, [%r_cur_bq + {col_byte_off}];").unwrap();
                if vec_cols {
                    writeln!(out, "    shl.b32 %r_t0, %r_tx, 2;").unwrap();
                } else {
                    writeln!(out, "    mul.lo.u32 %r_t0, %r_tx, {tn};").unwrap();
                }
                if col_elem_off > 0 {
                    writeln!(out, "    add.u32 %r_t0, %r_t0, {col_elem_off};").unwrap();
                }
                writeln!(out, "    shl.b32 %r_t1, %r_t0, 2;").unwrap();
                writeln!(out, "    add.u32 %r_t1, %r_t1, {brem_off};").unwrap();
                writeln!(out, "    add.u32 %r_t1, %r_smem_base, %r_t1;").unwrap();
                writeln!(out, "    ld.shared.u32 %r_rem0, [%r_t1];").unwrap();
                writeln!(out, "    add.u32 %r_t1, %r_rem0, %r_kc;").unwrap();
                emit_div_u32(out, "%r_t1", gs, "%r_t2");
                writeln!(
                    out,
                    "    mad.lo.u32 %r_t2, %r_t2, {}, %r_wr_bs;",
                    bss_stride * 4
                )
                .unwrap();
                writeln!(out, "    ld.shared.f32 %fs0, [%r_t2 + {col_byte_off}];").unwrap();
                writeln!(out, "    shr.u32 %r_q, %rq0, %r_sh;").unwrap();
                writeln!(
                    out,
                    "    lop3.b32 %r_q, %r_q, 0x0000000F, 0x4B000000, 0xEA;"
                )
                .unwrap();
                writeln!(out, "    mov.b32 %f_q, %r_q;").unwrap();
                writeln!(out, "    add.rn.f32 %f_q, %f_q, 0fCB000008;").unwrap();
                writeln!(out, "    mul.rn.f32 %fb{j}, %f_q, %fs0;").unwrap();
            }
            for i in 0..tm {
                for j in 0..tn {
                    let c_idx = i * tn + j;
                    writeln!(
                        out,
                        "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{j}, %fc{c_idx};"
                    )
                    .unwrap();
                }
            }
        }
    } else {
        let bsq_row_bytes = config.bsq_nn_row_bytes();
        // Load rem0[kk]
        writeln!(out, "    shl.b32 %r_t0, %r_kc, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, {brem_off};").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_smem_base, %r_t0;").unwrap();
        writeln!(out, "    ld.shared.u32 %r_rem0, [%r_t0];").unwrap();
        writeln!(
            out,
            "    mad.lo.u32 %r_cur_bq, %r_kc, {bsq_row_bytes}, %r_wr_b;"
        )
        .unwrap();
        writeln!(
            out,
            "    mad.lo.u32 %r_cur_bs, %r_kc, {}, %r_wr_bs;",
            s_per_row * 4
        )
        .unwrap();

        if use_warp_tile {
            for half in 0..2u32 {
                let q_byte_off = half * 16; // +32 nibbles
                writeln!(out, "    ld.shared.u16 %rq0, [%r_cur_bq + {q_byte_off}];").unwrap();
                for c in 0..4u32 {
                    let elem_off = half * 32 + c;
                    writeln!(out, "    shl.b32 %r_t0, %r_wn, 6;").unwrap();
                    writeln!(out, "    shl.b32 %r_t1, %r_ln, 2;").unwrap();
                    writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t1;").unwrap();
                    if elem_off > 0 {
                        writeln!(out, "    add.u32 %r_t0, %r_t0, {elem_off};").unwrap();
                    }
                    writeln!(out, "    add.u32 %r_t0, %r_t0, %r_rem0;").unwrap();
                    emit_div_u32(out, "%r_t0", gs, "%r_t1");
                    writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap();
                    writeln!(out, "    add.u32 %r_t1, %r_cur_bs, %r_t1;").unwrap();
                    writeln!(out, "    ld.shared.f32 %fs0, [%r_t1];").unwrap();
                    const MASKS: [u32; 4] = [0x0000_000F, 0x0000_00F0, 0x0000_0F00, 0x0000_F000];
                    const MAGICS: [u32; 4] = [0x4B00_0000, 0x4900_0000, 0x4700_0000, 0x4500_0000];
                    const BIASES: [&str; 4] =
                        ["0fCB000008", "0fC9000080", "0fC7000800", "0fC5008000"];
                    let ci = c as usize;
                    writeln!(
                        out,
                        "    lop3.b32 %r_q, %rq0, 0x{:08X}, 0x{:08X}, 0xEA;",
                        MASKS[ci], MAGICS[ci]
                    )
                    .unwrap();
                    writeln!(out, "    mov.b32 %f_q, %r_q;").unwrap();
                    writeln!(out, "    add.rn.f32 %f_q, %f_q, {};", BIASES[ci]).unwrap();
                    writeln!(out, "    mul.rn.f32 %fb{c}, %f_q, %fs0;").unwrap();
                }
                for i in 0..8u32 {
                    for c in 0..4u32 {
                        let c_idx = i * 8 + half * 4 + c;
                        writeln!(
                            out,
                            "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{c}, %fc{c_idx};"
                        )
                        .unwrap();
                    }
                }
            }
        } else {
            for j in 0..tn {
                let col_elem_off = if vec_cols {
                    (j / 4) * col_group_stride + (j % 4)
                } else {
                    j
                };
                if vec_cols {
                    writeln!(out, "    shl.b32 %r_t0, %r_tx, 2;").unwrap();
                } else {
                    writeln!(out, "    mul.lo.u32 %r_t0, %r_tx, {tn};").unwrap();
                }
                if col_elem_off > 0 {
                    writeln!(out, "    add.u32 %r_t0, %r_t0, {col_elem_off};").unwrap();
                }
                // Load nibble from stage-0 Bs_q[kk][n_local / 2]
                writeln!(out, "    shr.u32 %r_t1, %r_t0, 1;").unwrap();
                writeln!(
                    out,
                    "    mad.lo.u32 %r_t2, %r_kc, {bsq_row_bytes}, %r_t1;"
                )
                .unwrap();
                writeln!(out, "    add.u32 %r_t2, %r_t2, {bsq_off};").unwrap();
                writeln!(out, "    add.u32 %r_t2, %r_smem_base, %r_t2;").unwrap();
                writeln!(out, "    ld.shared.u8 %r_byte, [%r_t2];").unwrap();
                writeln!(out, "    and.b32 %r_sh, %r_t0, 1;").unwrap();
                writeln!(out, "    shl.b32 %r_sh, %r_sh, 2;").unwrap();
                writeln!(out, "    shr.u32 %r_q, %r_byte, %r_sh;").unwrap();
                writeln!(out, "    and.b32 %r_q, %r_q, 15;").unwrap();
                // Load scale
                writeln!(out, "    add.u32 %r_t0, %r_t0, %r_rem0;").unwrap();
                emit_div_u32(out, "%r_t0", gs, "%r_t1");
                writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap();
                writeln!(out, "    add.u32 %r_t1, %r_cur_bs, %r_t1;").unwrap();
                writeln!(out, "    ld.shared.f32 %fs0, [%r_t1];").unwrap();
                writeln!(
                    out,
                    "    lop3.b32 %r_q, %r_q, 0x0000000F, 0x4B000000, 0xEA;"
                )
                .unwrap();
                writeln!(out, "    mov.b32 %f_q, %r_q;").unwrap();
                writeln!(out, "    add.rn.f32 %f_q, %f_q, 0fCB000008;").unwrap();
                writeln!(out, "    mul.rn.f32 %fb{j}, %f_q, %fs0;").unwrap();
            }
            for i in 0..tm {
                for j in 0..tn {
                    let c_idx = i * tn + j;
                    writeln!(
                        out,
                        "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{j}, %fc{c_idx};"
                    )
                    .unwrap();
                }
            }
        }
    }

    writeln!(out, "    add.u32 %r_cur_a, %r_cur_a, {};", as_stride * 4).unwrap();
    writeln!(out, "    add.u32 %r_kc, %r_kc, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_kc, {bk};").unwrap();
    writeln!(out, "    @%p0 bra FB_COMP_LOOP;").unwrap();

    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    add.u32 %r_kbase, %r_kbase, {bk};").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_kbase, %r_k;").unwrap();
    writeln!(out, "    @%p0 bra FALLBACK_K_LOOP;").unwrap();
}

/// Emits the fused scalar epilogue, reloading output parameters so they are not live across K-loop.
fn emit_epilogue(out: &mut String, config: &GemmQ4Config) {
    let bm = config.bm;
    let bn = config.bn;
    let tm = config.tm;
    let tn = config.tn;
    let has_bias = config.epilogue.has_bias();
    let use_warp_tile = config.uses_warp_tile();
    let vec_cols = tn.is_multiple_of(4);
    let col_group_stride = config.col_group_stride();
    let out_elem_bytes = config.epilogue.output_elem_bytes() as u32;

    writeln!(out, "\nEPILOGUE:").unwrap();
    writeln!(out, "    ld.param.u64 %rd_c, [param_c];").unwrap();
    if has_bias {
        writeln!(out, "    ld.param.u64 %rd_bias, [param_bias];").unwrap();
    }
    writeln!(out, "    ld.param.u32 %r_m, [param_m];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_c];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_c, %rd_bz, %rd_tmp, %rd_c;").unwrap();

    emit_cta_swizzle(out, bm, bn);
    emit_thread_tile_coords(out, config);

    if use_warp_tile {
        // base_m = bm + warp_m * 32 + lane_m * 4
        writeln!(out, "    shl.b32 %r_t0, %r_wm, 5;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_lm, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t4, %r_bm, %r_t0;").unwrap();
        writeln!(out, "    add.u32 %r_t4, %r_t4, %r_t1;").unwrap();
        // base_n = bn + warp_n * 64 + lane_n * 4
        writeln!(out, "    shl.b32 %r_t0, %r_wn, 6;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_ln, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t5, %r_bn, %r_t0;").unwrap();
        writeln!(out, "    add.u32 %r_t5, %r_t5, %r_t1;").unwrap();
    } else {
        writeln!(out, "    mad.lo.u32 %r_t4, %r_ty, {tm}, %r_bm;").unwrap();
        if vec_cols {
            writeln!(out, "    mad.lo.u32 %r_t5, %r_tx, 4, %r_bn;").unwrap();
        } else {
            writeln!(out, "    mad.lo.u32 %r_t5, %r_tx, {tn}, %r_bn;").unwrap();
        }
    }

    if has_bias {
        for j in 0..tn {
            emit_epilogue_col(out, use_warp_tile, vec_cols, col_group_stride, j, "%r_col");
            writeln!(out, "    mov.f32 %fbias{j}, 0f00000000;").unwrap();
            writeln!(out, "    setp.lt.u32 %p0, %r_col, %r_n;").unwrap();
            writeln!(out, "    @!%p0 bra BIAS_SKIP_{j};").unwrap();
            writeln!(out, "    mul.wide.u32 %rd_tmp, %r_col, 4;").unwrap();
            writeln!(out, "    add.u64 %rd_addr, %rd_bias, %rd_tmp;").unwrap();
            writeln!(out, "    ld.global.f32 %fbias{j}, [%rd_addr];").unwrap();
            writeln!(out, "BIAS_SKIP_{j}:").unwrap();
        }
    }

    for i in 0..tm {
        let row_off = if use_warp_tile {
            (i / 4) * 16 + (i % 4)
        } else {
            i
        };
        if row_off == 0 {
            writeln!(out, "    mov.u32 %r_row, %r_t4;").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_row, %r_t4, {row_off};").unwrap();
        }
        writeln!(out, "    setp.ge.u32 %p0, %r_row, %r_m;").unwrap();
        writeln!(out, "    @%p0 bra EP_ROW_DONE_{i};").unwrap();
        writeln!(out, "    mul.wide.u32 %rd_elem, %r_row, %r_n;").unwrap();
        emit_scale_u64(out, "%rd_elem", out_elem_bytes);
        writeln!(out, "    add.u64 %rd_row_base, %rd_c, %rd_elem;").unwrap();

        for j in 0..tn {
            emit_epilogue_col(out, use_warp_tile, vec_cols, col_group_stride, j, "%r_col");
            writeln!(out, "    setp.ge.u32 %p1, %r_col, %r_n;").unwrap();
            writeln!(out, "    @%p1 bra EP_SKIP_{i}_{j};").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
            emit_scale_u64(out, "%rd_tmp", out_elem_bytes);
            writeln!(out, "    add.u64 %rd_addr, %rd_row_base, %rd_tmp;").unwrap();
            let c_idx = i * tn + j;
            let val_reg = format!("%fc{c_idx}");
            let bias_reg = has_bias.then(|| format!("%fbias{j}"));
            emit_epilogue_store(
                out,
                config.epilogue,
                &val_reg,
                bias_reg.as_deref(),
                "%rd_addr",
            );
            writeln!(out, "EP_SKIP_{i}_{j}:").unwrap();
        }
        writeln!(out, "EP_ROW_DONE_{i}:").unwrap();
    }
}

fn emit_epilogue_col(
    out: &mut String,
    use_warp_tile: bool,
    vec_cols: bool,
    col_group_stride: u32,
    j: u32,
    dst: &str,
) {
    let off = if use_warp_tile {
        (j / 4) * 32 + (j % 4)
    } else if vec_cols {
        (j / 4) * col_group_stride + (j % 4)
    } else {
        j
    };
    if off == 0 {
        writeln!(out, "    mov.u32 {dst}, %r_t5;").unwrap();
    } else {
        writeln!(out, "    add.u32 {dst}, %r_t5, {off};").unwrap();
    }
}

fn emit_div_rem(out: &mut String, src: &str, divisor: u32, q_reg: &str, r_reg: &str) {
    if divisor == 1 {
        writeln!(out, "    mov.u32 {q_reg}, {src};").unwrap();
        writeln!(out, "    mov.u32 {r_reg}, 0;").unwrap();
    } else if divisor.is_power_of_two() {
        let shift = divisor.trailing_zeros();
        let mask = divisor - 1;
        writeln!(out, "    shr.u32 {q_reg}, {src}, {shift};").unwrap();
        writeln!(out, "    and.b32 {r_reg}, {src}, {mask};").unwrap();
    } else {
        writeln!(out, "    div.u32 {q_reg}, {src}, {divisor};").unwrap();
        writeln!(out, "    rem.u32 {r_reg}, {src}, {divisor};").unwrap();
    }
}

fn emit_rem_u32(out: &mut String, src: &str, divisor: u32, dst: &str) {
    if divisor.is_power_of_two() {
        writeln!(out, "    and.b32 {dst}, {src}, {};", divisor - 1).unwrap();
    } else {
        writeln!(out, "    rem.u32 {dst}, {src}, {divisor};").unwrap();
    }
}

fn emit_div_u32(out: &mut String, src: &str, divisor: u32, dst: &str) {
    if divisor.is_power_of_two() {
        writeln!(
            out,
            "    shr.u32 {dst}, {src}, {};",
            divisor.trailing_zeros()
        )
        .unwrap();
    } else {
        writeln!(out, "    div.u32 {dst}, {src}, {divisor};").unwrap();
    }
}

fn emit_div_rem_u64(out: &mut String, src: &str, divisor: u32, q_reg: &str, r_u32_reg: &str) {
    if divisor.is_power_of_two() {
        let shift = divisor.trailing_zeros();
        let mask = divisor - 1;
        writeln!(out, "    shr.u64 {q_reg}, {src}, {shift};").unwrap();
        writeln!(out, "    cvt.u32.u64 {r_u32_reg}, {src};").unwrap();
        writeln!(out, "    and.b32 {r_u32_reg}, {r_u32_reg}, {mask};").unwrap();
    } else {
        writeln!(out, "    div.u64 {q_reg}, {src}, {divisor};").unwrap();
        writeln!(out, "    rem.u64 %rd_tmp, {src}, {divisor};").unwrap();
        writeln!(out, "    cvt.u32.u64 {r_u32_reg}, %rd_tmp;").unwrap();
    }
}

fn emit_scale_u64(out: &mut String, reg: &str, elem_bytes: u32) {
    match elem_bytes {
        1 => {}
        2 => writeln!(out, "    shl.b64 {reg}, {reg}, 1;").unwrap(),
        4 => writeln!(out, "    shl.b64 {reg}, {reg}, 2;").unwrap(),
        other => writeln!(out, "    mul.lo.u64 {reg}, {reg}, {other};").unwrap(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_uses_bk16_and_fits_two_ctas_per_sm() {
        let cfg = GemmQ4Config::default();
        assert_eq!(cfg.bm, 128);
        assert_eq!(cfg.bn, 128);
        assert_eq!(cfg.bk, 16);
        assert_eq!(cfg.tm, 8);
        assert_eq!(cfg.tn, 8);
        assert_eq!(cfg.num_threads(), 256);
        assert_eq!(cfg.smem_bytes(), 33_792);
        assert!(cfg.smem_bytes() <= cfg.target.max_smem_per_block());
        assert!(2 * cfg.smem_bytes() <= cfg.target.max_smem_per_sm());

        for gs in [2u32, 6, 32, 64, 128] {
            for t_rhs in [true, false] {
                let small = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
                assert_eq!(small.bk, 16);
                assert!(small.smem_bytes() <= small.target.max_smem_per_block());
                assert!(2 * small.smem_bytes() <= small.target.max_smem_per_sm());
            }
        }
    }

    #[test]
    fn jit_stats_keep_128_regs_zero_spills_25pct_occ_nt_and_nn() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        for (t_rhs, mode) in [(true, "NT"), (false, "NN")] {
            for gs in [32u32, 64, 128] {
                for ep in [EpilogueKind::None, EpilogueKind::BiasSiLU] {
                    for target in [TargetArch::Sm61, TargetArch::Sm52] {
                        let cfg = GemmQ4Config::baseline(gs, t_rhs, ep, target);
                        let kernel =
                            GemmQ4Kernel::compile(&ctx, cfg).expect("compile gemm_q4_f32");
                        let stats = kernel.jit_stats();
                        let regs = stats.registers.expect("regs reported");
                        let spills = stats.spill_stores_bytes.unwrap_or(0)
                            + stats.spill_loads_bytes.unwrap_or(0);
                        let stack = stats.stack_frame_bytes.unwrap_or(0);
                        let occ = kernel.occupancy().expect("occupancy");
                        eprintln!(
                            "[JIT] gemm_q4_f32 {mode} g{gs} {ep:?} {target}: regs={regs} spills={spills} stack={stack} smem={} occ={:.1}%",
                            cfg.smem_bytes(),
                            occ.percent()
                        );
                        assert!(
                            regs <= 128,
                            "{mode} g{gs} {ep:?} {target} exceeded 128 regs: {regs}"
                        );
                        assert_eq!(spills, 0, "{mode} g{gs} {ep:?} {target} spilled: {spills}");
                        assert_eq!(stack, 0, "{mode} g{gs} {ep:?} {target} stack: {stack}");
                        assert_eq!(
                            occ.active_blocks_per_sm, 2,
                            "{mode} g{gs} {ep:?} {target} lost 2 CTAs/SM occupancy"
                        );
                    }
                }
            }
        }
    }
}
