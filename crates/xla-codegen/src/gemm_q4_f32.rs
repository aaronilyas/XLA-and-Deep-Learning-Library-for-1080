//! Baseline fused `Q4Block` dequantize + FP32 SIMT GEMM PTX generator and launcher
//! targeting NVIDIA Pascal (`sm_61`) and Maxwell (`sm_52`).
//!
//! Computes `C = epilogue(op(A_f32) @ op(B_q4))` where `B_q4` uses canonical [`xla_ir::q4_layout`]
//! (`[packed_nibbles][16B-aligned f32 scales]`):
//! - Never materializes full-precision weights in global VRAM
//! - Loads packed 4-bit nibbles + per-group scales into double-buffered shared memory (`<= 48 KB/block`)
//! - Unpacks nibbles to `f32` in registers right before `fma.rn.f32` using standard baseline
//!   integer-to-float dequantization: `(cvt.rn.f32.u32(q) - 8.0) * scale`
//! - Supports both `transpose_rhs = true` (`B` stored `[N, K]`, K-contiguous) and
//!   `transpose_rhs = false` (`B` stored `[K, N]`, N-contiguous), optional `transpose_lhs`,
//!   batched 3D GEMM, arbitrary even `group_size >= 2`, arbitrary non-power-of-two `(M, N, K)`,
//!   and all fused epilogues.

use std::ffi::c_void;
use std::fmt::Write;

use xla_ir::{align_up, q4_layout};
use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, VramArena};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::epilogue::{emit_epilogue_store, EpilogueKind};
use crate::error::{CodegenError, Result};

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
    /// Returns a baseline Q4 GEMM config with the requested `group_size`, `transpose_rhs`,
    /// `epilogue`, and target architecture.
    pub fn baseline(
        group_size: u32,
        transpose_rhs: bool,
        epilogue: EpilogueKind,
        target: TargetArch,
    ) -> Self {
        Self {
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

    /// Stride in `u32` words for NT `Bs_q[BK/8][bsq_nt_stride]`.
    /// Adding 16 words gives `bsq_nt_stride % 32 == 16` (for BN=128 -> 144) so
    /// 2-row scatter writes and `ld.shared.v4.u32` reads are bank-conflict-free.
    #[inline]
    pub const fn bsq_nt_stride(&self) -> u32 {
        self.bn + 16
    }

    /// Row byte stride for NN `Bs_q[BK][bsq_nn_row_bytes]` (16-byte aligned).
    #[inline]
    pub const fn bsq_nn_row_bytes(&self) -> u32 {
        align_up((self.bn / 2) as usize, 16) as u32
    }

    /// Shared memory bytes for packed nibbles `Bs_q` in one stage.
    #[inline]
    pub const fn bsq_stage_bytes(&self) -> u32 {
        if self.transpose_rhs {
            (self.bk / 8) * self.bsq_nt_stride() * 4
        } else {
            self.bk * self.bsq_nn_row_bytes()
        }
    }

    /// Maximum distinct scale blocks touched per row inside a single tile.
    #[inline]
    pub const fn scales_per_row(&self) -> u32 {
        if self.transpose_rhs {
            (self.bk - 1) / self.group_size + 2
        } else {
            (self.bn - 1) / self.group_size + 2
        }
    }

    /// Stride in floats for NT `Bs_s[s_per_row][bss_nt_stride]` (16-byte aligned).
    #[inline]
    pub const fn bss_nt_stride(&self) -> u32 {
        self.bn + 4
    }

    /// Shared memory bytes for scales `Bs_s` in one stage (rounded up to 16B).
    #[inline]
    pub const fn bss_stage_bytes(&self) -> u32 {
        let raw = if self.transpose_rhs {
            self.scales_per_row() * self.bss_nt_stride() * 4
        } else {
            self.bk * self.scales_per_row() * 4
        };
        align_up(raw as usize, 16) as u32
    }

    /// Shared memory bytes for `Bs_rem0` in one stage (rounded up to 16B).
    #[inline]
    pub const fn brem_stage_bytes(&self) -> u32 {
        let raw = if self.transpose_rhs {
            self.bn * 4
        } else {
            self.bk * 4
        };
        align_up(raw as usize, 16) as u32
    }

    /// Total bytes for one double-buffer stage (`As + Bs_q + Bs_s + Bs_rem0`).
    #[inline]
    pub const fn stage_bytes(&self) -> u32 {
        self.as_stage_bytes()
            + self.bsq_stage_bytes()
            + self.bss_stage_bytes()
            + self.brem_stage_bytes()
    }

    /// Total shared memory bytes for double-buffered SMEM.
    #[inline]
    pub const fn smem_bytes(&self) -> u32 {
        2 * self.stage_bytes()
    }

    /// True if NT can use the fast single-scale-per-row-per-tile path when `K % group_size == 0`.
    #[inline]
    const fn nt_supports_single_scale(&self) -> bool {
        self.transpose_rhs && self.group_size >= self.bk && self.group_size.is_multiple_of(self.bk)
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
    fn col_group_stride(&self) -> u32 {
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

    let bm = config.bm;
    let bn = config.bn;
    let bk = config.bk;
    let tm = config.tm;
    let tn = config.tn;
    let gs = config.group_size;
    let threads_n = config.threads_n();
    let num_threads = config.num_threads();
    let as_stride = config.as_stride();
    let as_stage_bytes = config.as_stage_bytes();
    let bsq_stage_bytes = config.bsq_stage_bytes();
    let bss_stage_bytes = config.bss_stage_bytes();
    let stage_bytes = config.stage_bytes();
    let total_smem_bytes = config.smem_bytes();

    let bsq_off = as_stage_bytes;
    let bss_off = bsq_off + bsq_stage_bytes;
    let brem_off = bss_off + bss_stage_bytes;

    let total_a_vec4 = (bm * bk) / 4;
    let a_steps = total_a_vec4.div_ceil(num_threads);
    let a_exact = total_a_vec4.is_multiple_of(num_threads);

    let total_bq_u32 = (bn * bk) / 8;
    let bq_steps = total_bq_u32.div_ceil(num_threads);
    let bq_exact = total_bq_u32.is_multiple_of(num_threads);

    let s_per_row = config.scales_per_row();
    let vec_cols = tn.is_multiple_of(4);
    let col_group_stride = config.col_group_stride();
    let has_bias = config.epilogue.has_bias();
    let kernel_name = config.kernel_name();

    // Fast scale-prefetch eligibility:
    // - NT fast path: group_size >= BK && group_size % BK == 0 && BN <= num_threads
    // - NN fast path: BK * s_per_row <= num_threads
    let nt_fast_cap = config.nt_supports_single_scale();
    let nt_scale_steps = bn.div_ceil(num_threads);
    let nn_total_scales = bk * s_per_row;
    let nn_prefetch_scales = !config.transpose_rhs && nn_total_scales <= num_threads;

    let mut out = String::with_capacity(96 * 1024);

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

    // Registers
    writeln!(
        out,
        "    .reg .pred %p_a_vec, %p_bq_vec, %p_single_scale, %p_has_next, %p0, %p1, %p_ep0;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_m, %r_n, %r_k, %r_nblk, %r_tid, %r_tx, %r_ty, %r_bx, %r_by, %r_bz;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_bm, %r_bn, %r_kt, %r_kt_next, %r_num_kt, %r_kbase;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_t0, %r_t1, %r_t2, %r_row, %r_col, %r_col_c, %r_q, %r_byte, %r_sh, %r_rem0;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_a, %rd_bq, %rd_bs, %rd_c, %rd_bs_a, %rd_bs_b, %rd_bs_c, %rd_bz;"
    )
    .unwrap();
    if has_bias {
        writeln!(out, "    .reg .u64 %rd_bias;").unwrap();
    }
    writeln!(
        out,
        "    .reg .u64 %rd_stage_cur, %rd_stage_nxt, %rd_ar_off, %rd_bqr_off, %rd_bsr_off;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_ar, %rd_bqr, %rd_bsr, %rd_bremr, %rd_addr, %rd_elem, %rd_tmp, %rd_row_base, %rd_sbase;"
    )
    .unwrap();

    // A staging registers
    for s in 0..a_steps {
        writeln!(out, "    .reg .u64 %rd_aw_off_{s};").unwrap();
        writeln!(out, "    .reg .u32 %r_arow_{s}, %r_ak_{s};").unwrap();
        if !a_exact {
            writeln!(out, "    .reg .pred %p_a_act_{s};").unwrap();
        }
        writeln!(
            out,
            "    .reg .f32 %f_pa_{s}_0, %f_pa_{s}_1, %f_pa_{s}_2, %f_pa_{s}_3;"
        )
        .unwrap();
    }

    // B_q staging registers (packed u32 = 8 nibbles)
    for s in 0..bq_steps {
        writeln!(out, "    .reg .u64 %rd_bqw_off_{s};").unwrap();
        writeln!(out, "    .reg .u32 %r_bq_row_{s}, %r_bq_col_{s}, %r_pbq_{s};").unwrap();
        if !bq_exact {
            writeln!(out, "    .reg .pred %p_bq_act_{s};").unwrap();
        }
    }

    // Scale prefetch staging registers
    if nt_fast_cap {
        for s in 0..nt_scale_steps {
            writeln!(out, "    .reg .f32 %f_ps_{s};").unwrap();
        }
    }
    if nn_prefetch_scales {
        writeln!(out, "    .reg .f32 %f_ps_nn;").unwrap();
        writeln!(out, "    .reg .u32 %r_prem_nn;").unwrap();
    }

    // Inner-loop fragment and accumulator registers
    writeln!(out, "    .reg .f32 %fa<{tm}>;").unwrap();
    writeln!(out, "    .reg .f32 %fb<{tn}>;").unwrap();
    writeln!(out, "    .reg .f32 %fs<{tn}>;").unwrap();
    writeln!(out, "    .reg .f32 %f_q;").unwrap();
    if config.transpose_rhs {
        writeln!(out, "    .reg .u32 %rq<{tn}>;").unwrap();
        writeln!(out, "    .reg .u32 %rrem<{tn}>;").unwrap();
    } else {
        let num_u16 = if vec_cols { tn / 4 } else { tn };
        writeln!(out, "    .reg .u32 %rq<{num_u16}>;").unwrap();
    }
    let acc_count = tm * tn;
    writeln!(out, "    .reg .f32 %fc<{acc_count}>;").unwrap();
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

    // Load parameters
    writeln!(out, "\n    ld.param.u64 %rd_a, [param_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bq, [param_b_nibbles];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs, [param_b_scales];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_c, [param_c];").unwrap();
    if has_bias {
        writeln!(out, "    ld.param.u64 %rd_bias, [param_bias];").unwrap();
    }
    writeln!(out, "    ld.param.u32 %r_m, [param_m];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nblk, [param_num_b_blocks];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs_a, [param_bs_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs_b, [param_bs_b];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs_c, [param_bs_c];").unwrap();

    // Coordinates & batch pointers
    writeln!(out, "\n    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bx, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_by, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_a, %rd_bz, %rd_bs_a, %rd_a;").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bq, %rd_bz, %rd_bs_b, %rd_bq;").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bs, %rd_bz, %rd_bs_b, %rd_bs;").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_c, %rd_bz, %rd_bs_c, %rd_c;").unwrap();

    writeln!(out, "    mul.lo.u32 %r_bm, %r_by, {bm};").unwrap();
    writeln!(out, "    mul.lo.u32 %r_bn, %r_bx, {bn};").unwrap();
    if threads_n.is_power_of_two() {
        let shift = threads_n.trailing_zeros();
        let mask = threads_n - 1;
        writeln!(out, "    and.b32 %r_tx, %r_tid, {mask};").unwrap();
        writeln!(out, "    shr.u32 %r_ty, %r_tid, {shift};").unwrap();
    } else {
        writeln!(out, "    rem.u32 %r_tx, %r_tid, {threads_n};").unwrap();
        writeln!(out, "    div.u32 %r_ty, %r_tid, {threads_n};").unwrap();
    }

    // Alignment predicates for A (vec4 f32) and B_q (u32 = 8 nibbles)
    let ld_a_reg = if config.transpose_lhs { "%r_m" } else { "%r_k" };
    writeln!(out, "\n    and.b64 %rd_tmp, %rd_a, 15;").unwrap();
    writeln!(out, "    setp.eq.u64 %p_a_vec, %rd_tmp, 0;").unwrap();
    writeln!(out, "    and.b32 %r_t0, {ld_a_reg}, 3;").unwrap();
    writeln!(out, "    setp.eq.and.u32 %p_a_vec, %r_t0, 0, %p_a_vec;").unwrap();

    let ld_b_reg = if config.transpose_rhs { "%r_k" } else { "%r_n" };
    writeln!(out, "    and.b64 %rd_tmp, %rd_bq, 3;").unwrap();
    writeln!(out, "    setp.eq.u64 %p_bq_vec, %rd_tmp, 0;").unwrap();
    writeln!(out, "    and.b32 %r_t0, {ld_b_reg}, 7;").unwrap();
    writeln!(out, "    setp.eq.and.u32 %p_bq_vec, %r_t0, 0, %p_bq_vec;").unwrap();

    // Uniform single-scale predicate
    if nt_fast_cap {
        emit_rem_u32(&mut out, "%r_k", gs, "%r_t0");
        writeln!(out, "    setp.eq.u32 %p_single_scale, %r_t0, 0;").unwrap();
    } else if !config.transpose_rhs && gs >= 4 && gs.is_power_of_two() && bn.is_multiple_of(gs) {
        emit_rem_u32(&mut out, "%r_n", gs, "%r_t0");
        writeln!(out, "    setp.eq.u32 %p_single_scale, %r_t0, 0;").unwrap();
    } else {
        writeln!(out, "    setp.eq.u32 %p_single_scale, 0, 1;").unwrap();
    }

    // Zero accumulators
    writeln!(out, "\n    // Zero accumulators").unwrap();
    for idx in 0..acc_count {
        writeln!(out, "    mov.f32 %fc{idx}, 0f00000000;").unwrap();
    }

    writeln!(out, "\n    setp.eq.u32 %p0, %r_k, 0;").unwrap();
    writeln!(out, "    @%p0 bra EPILOGUE;").unwrap();

    // num_k_tiles = ceil(K / BK)
    writeln!(out, "    add.u32 %r_num_kt, %r_k, {};", bk - 1).unwrap();
    if bk.is_power_of_two() {
        writeln!(
            out,
            "    shr.u32 %r_num_kt, %r_num_kt, {};",
            bk.trailing_zeros()
        )
        .unwrap();
    } else {
        writeln!(out, "    div.u32 %r_num_kt, %r_num_kt, {bk};").unwrap();
    }

    // SMEM stage base pointers and thread read offsets
    writeln!(out, "\n    mov.u64 %rd_stage_cur, smem;").unwrap();
    writeln!(out, "    add.u64 %rd_stage_nxt, %rd_stage_cur, {stage_bytes};").unwrap();

    writeln!(out, "    mul.lo.u32 %r_t0, %r_ty, {};", tm * 4).unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_ar_off, %r_t0;").unwrap();

    if config.transpose_rhs {
        // NT: Bs_q[k_chunk][n] (u32), Bs_s[s_i][n] (f32)
        let n_read_mul = if vec_cols { 16 } else { tn * 4 };
        writeln!(out, "    mul.lo.u32 %r_t0, %r_tx, {n_read_mul};").unwrap();
        writeln!(out, "    add.u32 %r_t1, %r_t0, {bsq_off};").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_bqr_off, %r_t1;").unwrap();
        writeln!(out, "    add.u32 %r_t1, %r_t0, {bss_off};").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_bsr_off, %r_t1;").unwrap();
    } else {
        // NN: Bs_q[kk][n/2] bytes; for vec_cols, thread reads u16 at tx * 2
        if vec_cols {
            writeln!(out, "    shl.b32 %r_t0, %r_tx, 1;").unwrap();
        } else {
            writeln!(out, "    mov.u32 %r_t0, 0;").unwrap();
        }
        writeln!(out, "    add.u32 %r_t0, %r_t0, {bsq_off};").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_bqr_off, %r_t0;").unwrap();
        writeln!(out, "    mov.u64 %rd_bsr_off, {bss_off};").unwrap();
    }

    // Precompute A load coordinates & SMEM write offsets
    for s in 0..a_steps {
        let step_off = s * num_threads;
        if step_off == 0 {
            writeln!(out, "    mov.u32 %r_t0, %r_tid;").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_t0, %r_tid, {step_off};").unwrap();
        }
        if !a_exact {
            writeln!(out, "    setp.lt.u32 %p_a_act_{s}, %r_t0, {total_a_vec4};").unwrap();
        }
        if !config.transpose_lhs {
            let vpr = bk / 4;
            emit_div_rem(&mut out, "%r_t0", vpr, &format!("%r_arow_{s}"), "%r_t1");
            writeln!(out, "    shl.b32 %r_ak_{s}, %r_t1, 2;").unwrap();
            writeln!(
                out,
                "    mad.lo.u32 %r_t2, %r_ak_{s}, {as_stride}, %r_arow_{s};"
            )
            .unwrap();
            writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_aw_off_{s}, %r_t2;").unwrap();
            writeln!(out, "    add.u32 %r_arow_{s}, %r_bm, %r_arow_{s};").unwrap();
        } else {
            let vpr = bm / 4;
            emit_div_rem(&mut out, "%r_t0", vpr, &format!("%r_ak_{s}"), "%r_t1");
            writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap();
            writeln!(
                out,
                "    mad.lo.u32 %r_t2, %r_ak_{s}, {as_stride}, %r_t1;"
            )
            .unwrap();
            writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_aw_off_{s}, %r_t2;").unwrap();
            writeln!(out, "    add.u32 %r_arow_{s}, %r_bm, %r_t1;").unwrap();
        }
    }

    // Precompute B_q load coordinates & SMEM write offsets
    for s in 0..bq_steps {
        let step_off = s * num_threads;
        if step_off == 0 {
            writeln!(out, "    mov.u32 %r_t0, %r_tid;").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_t0, %r_tid, {step_off};").unwrap();
        }
        if !bq_exact {
            writeln!(out, "    setp.lt.u32 %p_bq_act_{s}, %r_t0, {total_bq_u32};").unwrap();
        }
        if config.transpose_rhs {
            // NT: B is [N, K]; chunks_per_row = BK / 8
            let cpr = bk / 8;
            let bsq_stride = config.bsq_nt_stride();
            emit_div_rem(&mut out, "%r_t0", cpr, &format!("%r_bq_row_{s}"), "%r_t1");
            // SMEM: bsq_off + (k_chunk * bsq_stride + n_local) * 4
            writeln!(
                out,
                "    mad.lo.u32 %r_t2, %r_t1, {bsq_stride}, %r_bq_row_{s};"
            )
            .unwrap();
            writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
            writeln!(out, "    add.u32 %r_t2, %r_t2, {bsq_off};").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_bqw_off_{s}, %r_t2;").unwrap();
            // Store global row_n in %r_bq_row_{s} and local k offset (k_chunk * 8) in %r_bq_col_{s}
            writeln!(out, "    add.u32 %r_bq_row_{s}, %r_bn, %r_bq_row_{s};").unwrap();
            writeln!(out, "    shl.b32 %r_bq_col_{s}, %r_t1, 3;").unwrap();
        } else {
            // NN: B is [K, N]; chunks_per_row = BN / 8
            let cpr = bn / 8;
            let bsq_row_bytes = config.bsq_nn_row_bytes();
            emit_div_rem(&mut out, "%r_t0", cpr, &format!("%r_bq_row_{s}"), "%r_t1");
            // SMEM: bsq_off + kk * bsq_row_bytes + u32_col * 4
            writeln!(out, "    shl.b32 %r_t2, %r_t1, 2;").unwrap();
            writeln!(
                out,
                "    mad.lo.u32 %r_t2, %r_bq_row_{s}, {bsq_row_bytes}, %r_t2;"
            )
            .unwrap();
            writeln!(out, "    add.u32 %r_t2, %r_t2, {bsq_off};").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_bqw_off_{s}, %r_t2;").unwrap();
            // Store local kk in %r_bq_row_{s} and global n_base (block_n + u32_col * 8) in %r_bq_col_{s}
            writeln!(out, "    shl.b32 %r_t1, %r_t1, 3;").unwrap();
            writeln!(out, "    add.u32 %r_bq_col_{s}, %r_bn, %r_t1;").unwrap();
        }
    }

    // === PROLOGUE: Load tile 0 into stage_cur ===
    writeln!(out, "\n    // Prologue: load K-tile 0 into SMEM stage 0").unwrap();
    writeln!(out, "    mov.u32 %r_kbase, 0;").unwrap();
    emit_q4_load_a(&mut out, config, a_steps, a_exact, "PRO");
    emit_q4_load_bq(&mut out, config, bq_steps, bq_exact, "PRO");
    emit_q4_store_a(&mut out, config, a_steps, a_exact, "%rd_stage_cur", "PRO");
    emit_q4_store_bq(&mut out, config, bq_steps, bq_exact, "%rd_stage_cur", "PRO");
    emit_q4_load_store_scales(
        &mut out,
        config,
        bss_off,
        brem_off,
        "%rd_stage_cur",
        "PRO",
    );
    writeln!(out, "    bar.sync 0;").unwrap();

    // === MAIN DOUBLE-BUFFERED K-LOOP ===
    writeln!(out, "\n    mov.u32 %r_kt, 0;").unwrap();
    writeln!(out, "K_LOOP:").unwrap();
    writeln!(out, "    add.u32 %r_kt_next, %r_kt, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_has_next, %r_kt_next, %r_num_kt;").unwrap();
    writeln!(out, "    @!%p_has_next bra SKIP_PREFETCH;").unwrap();

    // 1. Prefetch next tile of A, B_q (and fast-path scales) into staging registers
    writeln!(out, "    mul.lo.u32 %r_kbase, %r_kt_next, {bk};").unwrap();
    emit_q4_load_a(&mut out, config, a_steps, a_exact, "MAIN");
    emit_q4_load_bq(&mut out, config, bq_steps, bq_exact, "MAIN");
    if nt_fast_cap {
        emit_nt_prefetch_single_scale(&mut out, config, nt_scale_steps, "MAIN");
    } else if nn_prefetch_scales {
        emit_nn_prefetch_scales(&mut out, config, "MAIN");
    }

    writeln!(out, "SKIP_PREFETCH:").unwrap();

    // 2. Compute current tile from SMEM stage_cur (dequantize nibbles in registers -> FMA)
    if config.transpose_rhs {
        emit_nt_compute(&mut out, config, brem_off);
    } else {
        emit_nn_compute(&mut out, config, brem_off);
    }

    // 3. Commit prefetched next tile to SMEM stage_nxt, sync, and swap stages
    writeln!(out, "    @!%p_has_next bra EPILOGUE;").unwrap();
    emit_q4_store_a(&mut out, config, a_steps, a_exact, "%rd_stage_nxt", "MAIN");
    emit_q4_store_bq(&mut out, config, bq_steps, bq_exact, "%rd_stage_nxt", "MAIN");
    if nt_fast_cap {
        emit_nt_commit_or_general_scales(
            &mut out,
            config,
            nt_scale_steps,
            bss_off,
            brem_off,
            "%rd_stage_nxt",
            "MAIN",
        );
    } else if nn_prefetch_scales {
        emit_nn_commit_scales(&mut out, config, bss_off, brem_off, "%rd_stage_nxt", "MAIN");
    } else {
        emit_q4_load_store_scales(
            &mut out,
            config,
            bss_off,
            brem_off,
            "%rd_stage_nxt",
            "MAIN",
        );
    }
    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    mov.u64 %rd_tmp, %rd_stage_cur;").unwrap();
    writeln!(out, "    mov.u64 %rd_stage_cur, %rd_stage_nxt;").unwrap();
    writeln!(out, "    mov.u64 %rd_stage_nxt, %rd_tmp;").unwrap();
    writeln!(out, "    mov.u32 %r_kt, %r_kt_next;").unwrap();
    writeln!(out, "    bra K_LOOP;").unwrap();

    // === EPILOGUE ===
    writeln!(out, "\nEPILOGUE:").unwrap();
    if has_bias {
        for j in 0..tn {
            emit_thread_col(&mut out, vec_cols, col_group_stride, tn, j, "%r_col");
            writeln!(out, "    mov.f32 %fbias{j}, 0f00000000;").unwrap();
            writeln!(out, "    setp.lt.u32 %p0, %r_col, %r_n;").unwrap();
            writeln!(out, "    @!%p0 bra BIAS_SKIP_{j};").unwrap();
            writeln!(out, "    mul.wide.u32 %rd_tmp, %r_col, 4;").unwrap();
            writeln!(out, "    add.u64 %rd_addr, %rd_bias, %rd_tmp;").unwrap();
            writeln!(out, "    ld.global.f32 %fbias{j}, [%rd_addr];").unwrap();
            writeln!(out, "BIAS_SKIP_{j}:").unwrap();
        }
    }

    let out_elem_bytes = config.epilogue.output_elem_bytes() as u32;
    writeln!(out, "    mad.lo.u32 %r_t1, %r_ty, {tm}, %r_bm;").unwrap();
    for i in 0..tm {
        if i == 0 {
            writeln!(out, "    mov.u32 %r_row, %r_t1;").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_row, %r_t1, {i};").unwrap();
        }
        writeln!(out, "    setp.ge.u32 %p0, %r_row, %r_m;").unwrap();
        writeln!(out, "    @%p0 bra EP_ROW_DONE_{i};").unwrap();
        writeln!(out, "    mul.wide.u32 %rd_elem, %r_row, %r_n;").unwrap();
        emit_scale_u64(&mut out, "%rd_elem", out_elem_bytes);
        writeln!(out, "    add.u64 %rd_row_base, %rd_c, %rd_elem;").unwrap();

        for j in 0..tn {
            emit_thread_col(&mut out, vec_cols, col_group_stride, tn, j, "%r_col");
            writeln!(out, "    setp.ge.u32 %p1, %r_col, %r_n;").unwrap();
            writeln!(out, "    @%p1 bra EP_SKIP_{i}_{j};").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
            emit_scale_u64(&mut out, "%rd_tmp", out_elem_bytes);
            writeln!(out, "    add.u64 %rd_addr, %rd_row_base, %rd_tmp;").unwrap();
            let c_idx = i * tn + j;
            let val_reg = format!("%fc{c_idx}");
            let bias_reg = has_bias.then(|| format!("%fbias{j}"));
            emit_epilogue_store(
                &mut out,
                config.epilogue,
                &val_reg,
                bias_reg.as_deref(),
                "%rd_addr",
            );
            writeln!(out, "EP_SKIP_{i}_{j}:").unwrap();
        }
        writeln!(out, "EP_ROW_DONE_{i}:").unwrap();
    }

    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();

    Ok(out)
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

fn emit_thread_col(
    out: &mut String,
    vec_cols: bool,
    col_group_stride: u32,
    tn: u32,
    j: u32,
    dst: &str,
) {
    if vec_cols {
        let off = (j / 4) * col_group_stride + (j % 4);
        writeln!(out, "    mad.lo.u32 {dst}, %r_tx, 4, %r_bn;").unwrap();
        if off > 0 {
            writeln!(out, "    add.u32 {dst}, {dst}, {off};").unwrap();
        }
    } else {
        writeln!(out, "    mad.lo.u32 {dst}, %r_tx, {tn}, %r_bn;").unwrap();
        if j > 0 {
            writeln!(out, "    add.u32 {dst}, {dst}, {j};").unwrap();
        }
    }
}

fn emit_q4_load_a(
    out: &mut String,
    config: &GemmQ4Config,
    a_steps: u32,
    a_exact: bool,
    tag: &str,
) {
    for s in 0..a_steps {
        if !a_exact {
            writeln!(out, "    @!%p_a_act_{s} bra {tag}_LA_DONE_{s};").unwrap();
        }
        writeln!(out, "    mov.f32 %f_pa_{s}_0, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %f_pa_{s}_1, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %f_pa_{s}_2, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %f_pa_{s}_3, 0f00000000;").unwrap();

        let (outer_reg, ld_reg) = if !config.transpose_lhs {
            writeln!(out, "    mov.u32 %r_row, %r_arow_{s};").unwrap();
            writeln!(out, "    add.u32 %r_col, %r_kbase, %r_ak_{s};").unwrap();
            ("%r_m", "%r_k")
        } else {
            writeln!(out, "    add.u32 %r_row, %r_kbase, %r_ak_{s};").unwrap();
            writeln!(out, "    mov.u32 %r_col, %r_arow_{s};").unwrap();
            ("%r_k", "%r_m")
        };

        writeln!(out, "    setp.ge.u32 %p0, %r_row, {outer_reg};").unwrap();
        writeln!(out, "    @%p0 bra {tag}_LA_DONE_{s};").unwrap();
        writeln!(out, "    @!%p_a_vec bra {tag}_LA_SCALAR_{s};").unwrap();

        writeln!(out, "    setp.ge.u32 %p0, %r_col, {ld_reg};").unwrap();
        writeln!(out, "    @%p0 bra {tag}_LA_DONE_{s};").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, {ld_reg}, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_a, %rd_elem;").unwrap();
        writeln!(
            out,
            "    ld.global.v4.f32 {{%f_pa_{s}_0, %f_pa_{s}_1, %f_pa_{s}_2, %f_pa_{s}_3}}, [%rd_addr];"
        )
        .unwrap();
        writeln!(out, "    bra {tag}_LA_DONE_{s};").unwrap();

        writeln!(out, "{tag}_LA_SCALAR_{s}:").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, {ld_reg}, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_a, %rd_elem;").unwrap();
        for c in 0..4u32 {
            if c == 0 {
                writeln!(out, "    setp.lt.u32 %p0, %r_col, {ld_reg};").unwrap();
                writeln!(out, "    @%p0 ld.global.f32 %f_pa_{s}_0, [%rd_addr];").unwrap();
            } else {
                writeln!(out, "    add.u32 %r_col_c, %r_col, {c};").unwrap();
                writeln!(out, "    setp.lt.u32 %p0, %r_col_c, {ld_reg};").unwrap();
                writeln!(
                    out,
                    "    @%p0 ld.global.f32 %f_pa_{s}_{c}, [%rd_addr + {}];",
                    c * 4
                )
                .unwrap();
            }
        }
        writeln!(out, "{tag}_LA_DONE_{s}:").unwrap();
    }
}

fn emit_q4_store_a(
    out: &mut String,
    config: &GemmQ4Config,
    a_steps: u32,
    a_exact: bool,
    stage_reg: &str,
    tag: &str,
) {
    let as_stride_bytes = config.as_stride() * 4;
    for s in 0..a_steps {
        if !a_exact {
            writeln!(out, "    @!%p_a_act_{s} bra {tag}_SA_DONE_{s};").unwrap();
        }
        writeln!(out, "    add.u64 %rd_addr, {stage_reg}, %rd_aw_off_{s};").unwrap();
        if !config.transpose_lhs {
            for c in 0..4u32 {
                let off = c * as_stride_bytes;
                writeln!(out, "    st.shared.f32 [%rd_addr + {off}], %f_pa_{s}_{c};").unwrap();
            }
        } else {
            writeln!(
                out,
                "    st.shared.v4.f32 [%rd_addr], {{%f_pa_{s}_0, %f_pa_{s}_1, %f_pa_{s}_2, %f_pa_{s}_3}};"
            )
            .unwrap();
        }
        if !a_exact {
            writeln!(out, "{tag}_SA_DONE_{s}:").unwrap();
        }
    }
}

fn emit_q4_load_bq(
    out: &mut String,
    config: &GemmQ4Config,
    bq_steps: u32,
    bq_exact: bool,
    tag: &str,
) {
    for s in 0..bq_steps {
        if !bq_exact {
            writeln!(out, "    @!%p_bq_act_{s} bra {tag}_LBQ_DONE_{s};").unwrap();
        }
        // Default 0x88888888 => all 8 nibbles are q=8 => (8.0 - 8.0) = 0.0
        writeln!(out, "    mov.u32 %r_pbq_{s}, 0x88888888;").unwrap();

        let (outer_reg, ld_reg) = if config.transpose_rhs {
            // NT: B is [N, K]; row = %r_bq_row_s (N), col = kbase + %r_bq_col_s (K)
            writeln!(out, "    mov.u32 %r_row, %r_bq_row_{s};").unwrap();
            writeln!(out, "    add.u32 %r_col, %r_kbase, %r_bq_col_{s};").unwrap();
            ("%r_n", "%r_k")
        } else {
            // NN: B is [K, N]; row = kbase + %r_bq_row_s (K), col = %r_bq_col_s (N)
            writeln!(out, "    add.u32 %r_row, %r_kbase, %r_bq_row_{s};").unwrap();
            writeln!(out, "    mov.u32 %r_col, %r_bq_col_{s};").unwrap();
            ("%r_k", "%r_n")
        };

        writeln!(out, "    setp.ge.u32 %p0, %r_row, {outer_reg};").unwrap();
        writeln!(out, "    @%p0 bra {tag}_LBQ_DONE_{s};").unwrap();
        writeln!(out, "    @!%p_bq_vec bra {tag}_LBQ_SCALAR_{s};").unwrap();

        // Fast aligned 32-bit load of 8 contiguous nibbles
        writeln!(out, "    setp.ge.u32 %p0, %r_col, {ld_reg};").unwrap();
        writeln!(out, "    @%p0 bra {tag}_LBQ_DONE_{s};").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, {ld_reg}, %rd_tmp;").unwrap();
        writeln!(out, "    shr.u64 %rd_elem, %rd_elem, 1;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_bq, %rd_elem;").unwrap();
        writeln!(out, "    ld.global.u32 %r_pbq_{s}, [%rd_addr];").unwrap();
        writeln!(out, "    bra {tag}_LBQ_DONE_{s};").unwrap();

        // Safe scalar nibble-by-nibble fallback (handles arbitrary odd N/K & odd row nibble offsets)
        writeln!(out, "{tag}_LBQ_SCALAR_{s}:").unwrap();
        writeln!(out, "    mov.u32 %r_pbq_{s}, 0;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, {ld_reg}, %rd_tmp;").unwrap();
        for c in 0..8u32 {
            if c == 0 {
                writeln!(out, "    setp.lt.u32 %p0, %r_col, {ld_reg};").unwrap();
            } else {
                writeln!(out, "    add.u32 %r_col_c, %r_col, {c};").unwrap();
                writeln!(out, "    setp.lt.u32 %p0, %r_col_c, {ld_reg};").unwrap();
                writeln!(out, "    add.u64 %rd_elem, %rd_elem, 1;").unwrap();
            }
            writeln!(out, "    mov.u32 %r_q, 8;").unwrap();
            writeln!(out, "    @!%p0 bra {tag}_LBQ_S_{s}_{c};").unwrap();
            writeln!(out, "    shr.u64 %rd_tmp, %rd_elem, 1;").unwrap();
            writeln!(out, "    add.u64 %rd_addr, %rd_bq, %rd_tmp;").unwrap();
            writeln!(out, "    ld.global.u8 %r_byte, [%rd_addr];").unwrap();
            writeln!(out, "    cvt.u32.u64 %r_sh, %rd_elem;").unwrap();
            writeln!(out, "    and.b32 %r_sh, %r_sh, 1;").unwrap();
            writeln!(out, "    shl.b32 %r_sh, %r_sh, 2;").unwrap();
            writeln!(out, "    shr.u32 %r_q, %r_byte, %r_sh;").unwrap();
            writeln!(out, "    and.b32 %r_q, %r_q, 15;").unwrap();
            writeln!(out, "{tag}_LBQ_S_{s}_{c}:").unwrap();
            if c > 0 {
                writeln!(out, "    shl.b32 %r_q, %r_q, {};", c * 4).unwrap();
            }
            writeln!(out, "    or.b32 %r_pbq_{s}, %r_pbq_{s}, %r_q;").unwrap();
        }
        writeln!(out, "{tag}_LBQ_DONE_{s}:").unwrap();
    }
}

fn emit_q4_store_bq(
    out: &mut String,
    _config: &GemmQ4Config,
    bq_steps: u32,
    bq_exact: bool,
    stage_reg: &str,
    tag: &str,
) {
    for s in 0..bq_steps {
        if !bq_exact {
            writeln!(out, "    @!%p_bq_act_{s} bra {tag}_SBQ_DONE_{s};").unwrap();
        }
        writeln!(out, "    add.u64 %rd_addr, {stage_reg}, %rd_bqw_off_{s};").unwrap();
        writeln!(out, "    st.shared.u32 [%rd_addr], %r_pbq_{s};").unwrap();
        if !bq_exact {
            writeln!(out, "{tag}_SBQ_DONE_{s}:").unwrap();
        }
    }
}

/// Prefetches the single scale per row for NT fast path (`%p_single_scale == true`).
fn emit_nt_prefetch_single_scale(
    out: &mut String,
    config: &GemmQ4Config,
    nt_scale_steps: u32,
    tag: &str,
) {
    let bn = config.bn;
    let gs = config.group_size;
    let num_threads = config.num_threads();

    writeln!(out, "    @!%p_single_scale bra {tag}_NT_PRE_S_SKIP;").unwrap();
    for s in 0..nt_scale_steps {
        let off = s * num_threads;
        if off == 0 {
            writeln!(out, "    mov.u32 %r_t0, %r_tid;").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_t0, %r_tid, {off};").unwrap();
        }
        writeln!(out, "    mov.f32 %f_ps_{s}, 0f00000000;").unwrap();
        writeln!(out, "    setp.ge.u32 %p0, %r_t0, {bn};").unwrap();
        writeln!(out, "    @%p0 bra {tag}_NT_PS_DONE_{s};").unwrap();
        writeln!(out, "    add.u32 %r_row, %r_bn, %r_t0;").unwrap();
        writeln!(out, "    setp.ge.u32 %p0, %r_row, %r_n;").unwrap();
        writeln!(out, "    setp.ge.or.u32 %p0, %r_kbase, %r_k, %p0;").unwrap();
        writeln!(out, "    @%p0 bra {tag}_NT_PS_DONE_{s};").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_kbase;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, %r_k, %rd_tmp;").unwrap();
        emit_div_rem_u64(out, "%rd_elem", gs, "%rd_sbase", "%r_t1");
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_nblk;").unwrap();
        writeln!(out, "    setp.lt.u64 %p0, %rd_sbase, %rd_tmp;").unwrap();
        writeln!(out, "    @!%p0 bra {tag}_NT_PS_DONE_{s};").unwrap();
        writeln!(out, "    shl.b64 %rd_tmp, %rd_sbase, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_bs, %rd_tmp;").unwrap();
        writeln!(out, "    ld.global.f32 %f_ps_{s}, [%rd_addr];").unwrap();
        writeln!(out, "{tag}_NT_PS_DONE_{s}:").unwrap();
    }
    writeln!(out, "{tag}_NT_PRE_S_SKIP:").unwrap();
}

/// Commits prefetched single NT scales when `%p_single_scale` is true, or falls back to
/// general multi-scale load/store when `%p_single_scale` is false.
fn emit_nt_commit_or_general_scales(
    out: &mut String,
    config: &GemmQ4Config,
    nt_scale_steps: u32,
    bss_off: u32,
    brem_off: u32,
    stage_reg: &str,
    tag: &str,
) {
    let bn = config.bn;
    let num_threads = config.num_threads();

    writeln!(out, "    @!%p_single_scale bra {tag}_NT_GEN_S;").unwrap();
    for s in 0..nt_scale_steps {
        let off = s * num_threads;
        if off == 0 {
            writeln!(out, "    mov.u32 %r_t0, %r_tid;").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_t0, %r_tid, {off};").unwrap();
        }
        writeln!(out, "    setp.ge.u32 %p0, %r_t0, {bn};").unwrap();
        writeln!(out, "    @%p0 bra {tag}_NT_CS_DONE_{s};").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_t0, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t1, %r_t1, {bss_off};").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, {stage_reg}, %rd_tmp;").unwrap();
        writeln!(out, "    st.shared.f32 [%rd_addr], %f_ps_{s};").unwrap();
        writeln!(out, "{tag}_NT_CS_DONE_{s}:").unwrap();
    }
    writeln!(out, "    bra {tag}_NT_S_ALL_DONE;").unwrap();

    writeln!(out, "{tag}_NT_GEN_S:").unwrap();
    emit_q4_load_store_scales(out, config, bss_off, brem_off, stage_reg, &format!("{tag}_G"));
    writeln!(out, "{tag}_NT_S_ALL_DONE:").unwrap();
}

/// Prefetches NN scales + rem0 into 2 registers when `BK * s_per_row <= num_threads`.
fn emit_nn_prefetch_scales(out: &mut String, config: &GemmQ4Config, tag: &str) {
    let bk = config.bk;
    let gs = config.group_size;
    let s_per_row = config.scales_per_row();
    let total = bk * s_per_row;

    writeln!(out, "    mov.f32 %f_ps_nn, 0f00000000;").unwrap();
    writeln!(out, "    mov.u32 %r_prem_nn, 0;").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_tid, {total};").unwrap();
    writeln!(out, "    @%p0 bra {tag}_NN_PS_DONE;").unwrap();
    emit_div_rem(out, "%r_tid", s_per_row, "%r_t0", "%r_t1"); // t0 = kk, t1 = s_i
    writeln!(out, "    add.u32 %r_row, %r_kbase, %r_t0;").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_row, %r_k;").unwrap();
    writeln!(out, "    @%p0 bra {tag}_NN_PS_DONE;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_bn;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, %r_n, %rd_tmp;").unwrap();
    emit_div_rem_u64(out, "%rd_elem", gs, "%rd_sbase", "%r_prem_nn");
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
    writeln!(out, "    add.u64 %rd_sbase, %rd_sbase, %rd_tmp;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_nblk;").unwrap();
    writeln!(out, "    setp.lt.u64 %p0, %rd_sbase, %rd_tmp;").unwrap();
    writeln!(out, "    @!%p0 bra {tag}_NN_PS_DONE;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp, %rd_sbase, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_bs, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.f32 %f_ps_nn, [%rd_addr];").unwrap();
    writeln!(out, "{tag}_NN_PS_DONE:").unwrap();
}

/// Commits prefetched NN scales + rem0 into `stage_reg`.
fn emit_nn_commit_scales(
    out: &mut String,
    config: &GemmQ4Config,
    bss_off: u32,
    brem_off: u32,
    stage_reg: &str,
    tag: &str,
) {
    let bk = config.bk;
    let s_per_row = config.scales_per_row();
    let total = bk * s_per_row;

    writeln!(out, "    setp.ge.u32 %p0, %r_tid, {total};").unwrap();
    writeln!(out, "    @%p0 bra {tag}_NN_CS_DONE;").unwrap();
    writeln!(out, "    shl.b32 %r_t2, %r_tid, 2;").unwrap();
    writeln!(out, "    add.u32 %r_t2, %r_t2, {bss_off};").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t2;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, {stage_reg}, %rd_tmp;").unwrap();
    writeln!(out, "    st.shared.f32 [%rd_addr], %f_ps_nn;").unwrap();

    emit_div_rem(out, "%r_tid", s_per_row, "%r_t0", "%r_t1"); // t0 = kk, t1 = s_i
    writeln!(out, "    setp.ne.u32 %p0, %r_t1, 0;").unwrap();
    writeln!(out, "    @%p0 bra {tag}_NN_CS_DONE;").unwrap();
    writeln!(out, "    shl.b32 %r_t2, %r_t0, 2;").unwrap();
    writeln!(out, "    add.u32 %r_t2, %r_t2, {brem_off};").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t2;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, {stage_reg}, %rd_tmp;").unwrap();
    writeln!(out, "    st.shared.u32 [%rd_addr], %r_prem_nn;").unwrap();
    writeln!(out, "{tag}_NN_CS_DONE:").unwrap();
}

/// General scale + rem0 loader directly into `stage_reg` (handles arbitrary `N, K, group_size`).
fn emit_q4_load_store_scales(
    out: &mut String,
    config: &GemmQ4Config,
    bss_off: u32,
    brem_off: u32,
    stage_reg: &str,
    tag: &str,
) {
    let gs = config.group_size;
    let num_threads = config.num_threads();
    let s_per_row = config.scales_per_row();

    if config.transpose_rhs {
        let bn = config.bn;
        let bss_stride = config.bss_nt_stride();
        let steps = bn.div_ceil(num_threads);
        for s in 0..steps {
            let off = s * num_threads;
            if off == 0 {
                writeln!(out, "    mov.u32 %r_t0, %r_tid;").unwrap();
            } else {
                writeln!(out, "    add.u32 %r_t0, %r_tid, {off};").unwrap();
            }
            writeln!(out, "    setp.ge.u32 %p0, %r_t0, {bn};").unwrap();
            writeln!(out, "    @%p0 bra {tag}_NTS_DONE_{s};").unwrap();
            writeln!(out, "    add.u32 %r_row, %r_bn, %r_t0;").unwrap();

            // Write default rem0 = 0, then overwrite if in-bounds
            writeln!(out, "    mov.u32 %r_rem0, 0;").unwrap();
            writeln!(out, "    setp.lt.u32 %p0, %r_row, %r_n;").unwrap();
            writeln!(out, "    setp.lt.and.u32 %p0, %r_kbase, %r_k, %p0;").unwrap();
            writeln!(out, "    @!%p0 bra {tag}_NTS_OOB_{s};").unwrap();

            writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_kbase;").unwrap();
            writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, %r_k, %rd_tmp;").unwrap();
            emit_div_rem_u64(out, "%rd_elem", gs, "%rd_sbase", "%r_rem0");

            // Store rem0 into Bs_rem0[n_off]
            writeln!(out, "    shl.b32 %r_t1, %r_t0, 2;").unwrap();
            writeln!(out, "    add.u32 %r_t1, %r_t1, {brem_off};").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
            writeln!(out, "    add.u64 %rd_addr, {stage_reg}, %rd_tmp;").unwrap();
            writeln!(out, "    st.shared.u32 [%rd_addr], %r_rem0;").unwrap();

            // Load and store scales Bs_s[0..s_per_row][n_off]
            // When %p_single_scale is true, only s_i == 0 is read; load s_i == 0 first then skip rest.
            for s_i in 0..s_per_row {
                if s_i == 1 && config.nt_supports_single_scale() {
                    writeln!(out, "    @%p_single_scale bra {tag}_NTS_DONE_{s};").unwrap();
                }
                writeln!(out, "    mov.f32 %f_q, 0f00000000;").unwrap();
                if s_i == 0 {
                    writeln!(out, "    mov.u64 %rd_elem, %rd_sbase;").unwrap();
                } else {
                    writeln!(out, "    add.u64 %rd_elem, %rd_sbase, {s_i};").unwrap();
                }
                writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_nblk;").unwrap();
                writeln!(out, "    setp.lt.u64 %p1, %rd_elem, %rd_tmp;").unwrap();
                writeln!(out, "    @!%p1 bra {tag}_NTS_LD_{s}_{s_i};").unwrap();
                writeln!(out, "    shl.b64 %rd_tmp, %rd_elem, 2;").unwrap();
                writeln!(out, "    add.u64 %rd_addr, %rd_bs, %rd_tmp;").unwrap();
                writeln!(out, "    ld.global.f32 %f_q, [%rd_addr];").unwrap();
                writeln!(out, "{tag}_NTS_LD_{s}_{s_i}:").unwrap();
                let row_byte_off = bss_off + s_i * bss_stride * 4;
                writeln!(out, "    shl.b32 %r_t1, %r_t0, 2;").unwrap();
                writeln!(out, "    add.u32 %r_t1, %r_t1, {row_byte_off};").unwrap();
                writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
                writeln!(out, "    add.u64 %rd_addr, {stage_reg}, %rd_tmp;").unwrap();
                writeln!(out, "    st.shared.f32 [%rd_addr], %f_q;").unwrap();
            }
            writeln!(out, "    bra {tag}_NTS_DONE_{s};").unwrap();

            // OOB row: zero rem0 and scales
            writeln!(out, "{tag}_NTS_OOB_{s}:").unwrap();
            writeln!(out, "    shl.b32 %r_t1, %r_t0, 2;").unwrap();
            writeln!(out, "    add.u32 %r_t1, %r_t1, {brem_off};").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
            writeln!(out, "    add.u64 %rd_addr, {stage_reg}, %rd_tmp;").unwrap();
            writeln!(out, "    st.shared.u32 [%rd_addr], 0;").unwrap();
            for s_i in 0..s_per_row {
                if s_i == 1 && config.nt_supports_single_scale() {
                    writeln!(out, "    @%p_single_scale bra {tag}_NTS_DONE_{s};").unwrap();
                }
                let row_byte_off = bss_off + s_i * bss_stride * 4;
                writeln!(out, "    shl.b32 %r_t1, %r_t0, 2;").unwrap();
                writeln!(out, "    add.u32 %r_t1, %r_t1, {row_byte_off};").unwrap();
                writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
                writeln!(out, "    add.u64 %rd_addr, {stage_reg}, %rd_tmp;").unwrap();
                writeln!(out, "    st.shared.f32 [%rd_addr], 0f00000000;").unwrap();
            }
            writeln!(out, "{tag}_NTS_DONE_{s}:").unwrap();
        }
    } else {
        // NN: load BK * s_per_row scales and BK rem0 values
        let bk = config.bk;
        let total = bk * s_per_row;
        let steps = total.div_ceil(num_threads);
        for s in 0..steps {
            let off = s * num_threads;
            if off == 0 {
                writeln!(out, "    mov.u32 %r_t2, %r_tid;").unwrap();
            } else {
                writeln!(out, "    add.u32 %r_t2, %r_tid, {off};").unwrap();
            }
            writeln!(out, "    setp.ge.u32 %p0, %r_t2, {total};").unwrap();
            writeln!(out, "    @%p0 bra {tag}_NNS_DONE_{s};").unwrap();

            emit_div_rem(out, "%r_t2", s_per_row, "%r_t0", "%r_t1"); // t0 = kk, t1 = s_i
            writeln!(out, "    add.u32 %r_row, %r_kbase, %r_t0;").unwrap();
            writeln!(out, "    mov.f32 %f_q, 0f00000000;").unwrap();
            writeln!(out, "    mov.u32 %r_rem0, 0;").unwrap();

            writeln!(out, "    setp.ge.u32 %p0, %r_row, %r_k;").unwrap();
            writeln!(out, "    @%p0 bra {tag}_NNS_ST_{s};").unwrap();

            writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_bn;").unwrap();
            writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, %r_n, %rd_tmp;").unwrap();
            emit_div_rem_u64(out, "%rd_elem", gs, "%rd_sbase", "%r_rem0");
            writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
            writeln!(out, "    add.u64 %rd_sbase, %rd_sbase, %rd_tmp;").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_nblk;").unwrap();
            writeln!(out, "    setp.lt.u64 %p0, %rd_sbase, %rd_tmp;").unwrap();
            writeln!(out, "    @!%p0 bra {tag}_NNS_ST_{s};").unwrap();
            writeln!(out, "    shl.b64 %rd_tmp, %rd_sbase, 2;").unwrap();
            writeln!(out, "    add.u64 %rd_addr, %rd_bs, %rd_tmp;").unwrap();
            writeln!(out, "    ld.global.f32 %f_q, [%rd_addr];").unwrap();

            writeln!(out, "{tag}_NNS_ST_{s}:").unwrap();
            writeln!(out, "    shl.b32 %r_col, %r_t2, 2;").unwrap();
            writeln!(out, "    add.u32 %r_col, %r_col, {bss_off};").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
            writeln!(out, "    add.u64 %rd_addr, {stage_reg}, %rd_tmp;").unwrap();
            writeln!(out, "    st.shared.f32 [%rd_addr], %f_q;").unwrap();

            writeln!(out, "    setp.ne.u32 %p0, %r_t1, 0;").unwrap();
            writeln!(out, "    @%p0 bra {tag}_NNS_DONE_{s};").unwrap();
            writeln!(out, "    shl.b32 %r_col, %r_t0, 2;").unwrap();
            writeln!(out, "    add.u32 %r_col, %r_col, {brem_off};").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
            writeln!(out, "    add.u64 %rd_addr, {stage_reg}, %rd_tmp;").unwrap();
            writeln!(out, "    st.shared.u32 [%rd_addr], %r_rem0;").unwrap();

            writeln!(out, "{tag}_NNS_DONE_{s}:").unwrap();
        }
    }
}

/// Emits the NT inner compute loop: loads packed 8-nibble `u32`s and scales from SMEM,
/// unpacks nibbles in registers via `(cvt.rn.f32.u32(q) - 8.0) * scale`, and runs TM x TN FMAs.
fn emit_nt_compute(out: &mut String, config: &GemmQ4Config, brem_off: u32) {
    let bk = config.bk;
    let tm = config.tm;
    let tn = config.tn;
    let gs = config.group_size;
    let as_stride = config.as_stride();
    let bsq_stride = config.bsq_nt_stride();
    let bss_stride = config.bss_nt_stride();
    let vec_cols = tn.is_multiple_of(4);
    let col_group_stride = config.col_group_stride();
    let k_chunks = bk / 8;

    writeln!(out, "    add.u64 %rd_ar, %rd_stage_cur, %rd_ar_off;").unwrap();
    writeln!(out, "    add.u64 %rd_bqr, %rd_stage_cur, %rd_bqr_off;").unwrap();
    writeln!(out, "    add.u64 %rd_bsr, %rd_stage_cur, %rd_bsr_off;").unwrap();

    if config.nt_supports_single_scale() {
        // Fast path vs general path separated cleanly on uniform CTA predicate %p_single_scale
        writeln!(out, "    @!%p_single_scale bra NT_COMP_GEN;").unwrap();

        // === NT FAST PATH: Load scales ONCE for the entire BK tile ===
        if vec_cols {
            for g in 0..(tn / 4) {
                let off = g * col_group_stride * 4;
                let j0 = g * 4;
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%fs{}, %fs{}, %fs{}, %fs{}}}, [%rd_bsr + {off}];",
                    j0,
                    j0 + 1,
                    j0 + 2,
                    j0 + 3
                )
                .unwrap();
            }
        } else {
            for j in 0..tn {
                writeln!(out, "    ld.shared.f32 %fs{j}, [%rd_bsr + {}];", j * 4).unwrap();
            }
        }

        for kc in 0..k_chunks {
            let bq_chunk_off = kc * bsq_stride * 4;
            if vec_cols {
                for g in 0..(tn / 4) {
                    let off = bq_chunk_off + g * col_group_stride * 4;
                    let j0 = g * 4;
                    writeln!(
                        out,
                        "    ld.shared.v4.u32 {{%rq{}, %rq{}, %rq{}, %rq{}}}, [%rd_bqr + {off}];",
                        j0,
                        j0 + 1,
                        j0 + 2,
                        j0 + 3
                    )
                    .unwrap();
                }
            } else {
                for j in 0..tn {
                    let off = bq_chunk_off + j * 4;
                    writeln!(out, "    ld.shared.u32 %rq{j}, [%rd_bqr + {off}];").unwrap();
                }
            }

            for sub_k in 0..8u32 {
                let kk = kc * 8 + sub_k;
                emit_load_a_frag(out, tm, kk * as_stride * 4);
                let bit_pos = sub_k * 4;
                for j in 0..tn {
                    // Baseline integer-to-float unpack: (cvt.rn.f32.u32(q) - 8.0) * scale
                    writeln!(out, "    bfe.u32 %r_q, %rq{j}, {bit_pos}, 4;").unwrap();
                    writeln!(out, "    cvt.rn.f32.u32 %f_q, %r_q;").unwrap();
                    writeln!(out, "    add.rn.f32 %f_q, %f_q, 0fC1000000;").unwrap();
                    writeln!(out, "    mul.rn.f32 %fb{j}, %f_q, %fs{j};").unwrap();
                }
                emit_outer_fma(out, tm, tn);
            }
        }
        writeln!(out, "    bra NT_COMP_DONE;").unwrap();
        writeln!(out, "NT_COMP_GEN:").unwrap();
    }

    // === NT GENERAL PATH: Exact scale lookup via Bs_s[(rem0 + kk) / group_size][n_j] ===
    let n_read_mul = if vec_cols { 16 } else { tn * 4 };
    writeln!(out, "    mul.lo.u32 %r_t0, %r_tx, {n_read_mul};").unwrap();
    writeln!(out, "    add.u32 %r_t0, %r_t0, {brem_off};").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t0;").unwrap();
    writeln!(out, "    add.u64 %rd_bremr, %rd_stage_cur, %rd_tmp;").unwrap();

    if vec_cols {
        for g in 0..(tn / 4) {
            let off = g * col_group_stride * 4;
            let j0 = g * 4;
            writeln!(
                out,
                "    ld.shared.v4.u32 {{%rrem{}, %rrem{}, %rrem{}, %rrem{}}}, [%rd_bremr + {off}];",
                j0,
                j0 + 1,
                j0 + 2,
                j0 + 3
            )
            .unwrap();
        }
    } else {
        for j in 0..tn {
            writeln!(out, "    ld.shared.u32 %rrem{j}, [%rd_bremr + {}];", j * 4).unwrap();
        }
    }

    let bss_row_bytes = bss_stride * 4;
    for kc in 0..k_chunks {
        let bq_chunk_off = kc * bsq_stride * 4;
        if vec_cols {
            for g in 0..(tn / 4) {
                let off = bq_chunk_off + g * col_group_stride * 4;
                let j0 = g * 4;
                writeln!(
                    out,
                    "    ld.shared.v4.u32 {{%rq{}, %rq{}, %rq{}, %rq{}}}, [%rd_bqr + {off}];",
                    j0,
                    j0 + 1,
                    j0 + 2,
                    j0 + 3
                )
                .unwrap();
            }
        } else {
            for j in 0..tn {
                let off = bq_chunk_off + j * 4;
                writeln!(out, "    ld.shared.u32 %rq{j}, [%rd_bqr + {off}];").unwrap();
            }
        }

        for sub_k in 0..8u32 {
            let kk = kc * 8 + sub_k;
            emit_load_a_frag(out, tm, kk * as_stride * 4);
            let bit_pos = sub_k * 4;
            for j in 0..tn {
                if kk == 0 {
                    writeln!(out, "    mov.u32 %r_t0, %rrem{j};").unwrap();
                } else {
                    writeln!(out, "    add.u32 %r_t0, %rrem{j}, {kk};").unwrap();
                }
                emit_div_u32(out, "%r_t0", gs, "%r_t1");
                let col_byte_off = if vec_cols {
                    ((j / 4) * col_group_stride + (j % 4)) * 4
                } else {
                    j * 4
                };
                writeln!(out, "    mul.lo.u32 %r_t1, %r_t1, {bss_row_bytes};").unwrap();
                if col_byte_off > 0 {
                    writeln!(out, "    add.u32 %r_t1, %r_t1, {col_byte_off};").unwrap();
                }
                writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
                writeln!(out, "    add.u64 %rd_addr, %rd_bsr, %rd_tmp;").unwrap();
                writeln!(out, "    ld.shared.f32 %fs{j}, [%rd_addr];").unwrap();

                writeln!(out, "    bfe.u32 %r_q, %rq{j}, {bit_pos}, 4;").unwrap();
                writeln!(out, "    cvt.rn.f32.u32 %f_q, %r_q;").unwrap();
                writeln!(out, "    add.rn.f32 %f_q, %f_q, 0fC1000000;").unwrap();
                writeln!(out, "    mul.rn.f32 %fb{j}, %f_q, %fs{j};").unwrap();
            }
            emit_outer_fma(out, tm, tn);
        }
    }

    if config.nt_supports_single_scale() {
        writeln!(out, "NT_COMP_DONE:").unwrap();
    }
}

/// Emits the NN inner compute loop (`B` stored `[K, N]`, N-contiguous).
fn emit_nn_compute(out: &mut String, config: &GemmQ4Config, brem_off: u32) {
    let bk = config.bk;
    let tm = config.tm;
    let tn = config.tn;
    let gs = config.group_size;
    let as_stride = config.as_stride();
    let bsq_row_bytes = config.bsq_nn_row_bytes();
    let s_per_row = config.scales_per_row();
    let vec_cols = tn.is_multiple_of(4);
    let col_group_stride = config.col_group_stride();
    let nn_aligned_cap = vec_cols && gs >= 4 && gs.is_power_of_two() && config.bn.is_multiple_of(gs);

    writeln!(out, "    add.u64 %rd_ar, %rd_stage_cur, %rd_ar_off;").unwrap();
    writeln!(out, "    add.u64 %rd_bqr, %rd_stage_cur, %rd_bqr_off;").unwrap();
    writeln!(out, "    add.u64 %rd_bsr, %rd_stage_cur, %rd_bsr_off;").unwrap();
    writeln!(out, "    add.u64 %rd_bremr, %rd_stage_cur, {brem_off};").unwrap();

    if nn_aligned_cap {
        let gs_shift = gs.trailing_zeros();
        writeln!(out, "    @!%p_single_scale bra NN_COMP_GEN;").unwrap();

        // === NN FAST PATH (N % group_size == 0 => rem0 == 0, all 4 cols in a group share 1 scale) ===
        for kk in 0..bk {
            emit_load_a_frag(out, tm, kk * as_stride * 4);
            let bq_row_off = kk * bsq_row_bytes;
            let bs_row_off = kk * s_per_row * 4;

            for g in 0..(tn / 4) {
                let q_off = bq_row_off + (g * col_group_stride) / 2;
                writeln!(out, "    ld.shared.u16 %rq{g}, [%rd_bqr + {q_off}];").unwrap();

                // Scale index for this 4-column group: (tx * 4 + g * col_group_stride) >> gs_shift
                writeln!(out, "    shl.b32 %r_t0, %r_tx, 2;").unwrap();
                let g_col_off = g * col_group_stride;
                if g_col_off > 0 {
                    writeln!(out, "    add.u32 %r_t0, %r_t0, {g_col_off};").unwrap();
                }
                writeln!(out, "    shr.u32 %r_t0, %r_t0, {gs_shift};").unwrap();
                writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
                if bs_row_off > 0 {
                    writeln!(out, "    add.u32 %r_t0, %r_t0, {bs_row_off};").unwrap();
                }
                writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t0;").unwrap();
                writeln!(out, "    add.u64 %rd_addr, %rd_bsr, %rd_tmp;").unwrap();
                let s_reg = g * 4;
                writeln!(out, "    ld.shared.f32 %fs{s_reg}, [%rd_addr];").unwrap();

                for c in 0..4u32 {
                    let j = g * 4 + c;
                    writeln!(out, "    bfe.u32 %r_q, %rq{g}, {}, 4;", c * 4).unwrap();
                    writeln!(out, "    cvt.rn.f32.u32 %f_q, %r_q;").unwrap();
                    writeln!(out, "    add.rn.f32 %f_q, %f_q, 0fC1000000;").unwrap();
                    writeln!(out, "    mul.rn.f32 %fb{j}, %f_q, %fs{s_reg};").unwrap();
                }
            }
            emit_outer_fma(out, tm, tn);
        }
        writeln!(out, "    bra NN_COMP_DONE;").unwrap();
        writeln!(out, "NN_COMP_GEN:").unwrap();
    }

    // === NN GENERAL PATH (exact for any odd N / arbitrary even group_size) ===
    for kk in 0..bk {
        emit_load_a_frag(out, tm, kk * as_stride * 4);
        writeln!(out, "    ld.shared.u32 %r_rem0, [%rd_bremr + {}];", kk * 4).unwrap();
        let bq_row_off = kk * bsq_row_bytes;
        let bs_row_off = kk * s_per_row * 4;

        if vec_cols {
            for g in 0..(tn / 4) {
                let q_off = bq_row_off + (g * col_group_stride) / 2;
                writeln!(out, "    ld.shared.u16 %rq{g}, [%rd_bqr + {q_off}];").unwrap();
                for c in 0..4u32 {
                    let j = g * 4 + c;
                    let col_off = g * col_group_stride + c;
                    writeln!(out, "    shl.b32 %r_t0, %r_tx, 2;").unwrap();
                    if col_off > 0 {
                        writeln!(out, "    add.u32 %r_t0, %r_t0, {col_off};").unwrap();
                    }
                    writeln!(out, "    add.u32 %r_t0, %r_t0, %r_rem0;").unwrap();
                    emit_div_u32(out, "%r_t0", gs, "%r_t1");
                    writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap();
                    if bs_row_off > 0 {
                        writeln!(out, "    add.u32 %r_t1, %r_t1, {bs_row_off};").unwrap();
                    }
                    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
                    writeln!(out, "    add.u64 %rd_addr, %rd_bsr, %rd_tmp;").unwrap();
                    writeln!(out, "    ld.shared.f32 %fs{j}, [%rd_addr];").unwrap();

                    writeln!(out, "    bfe.u32 %r_q, %rq{g}, {}, 4;", c * 4).unwrap();
                    writeln!(out, "    cvt.rn.f32.u32 %f_q, %r_q;").unwrap();
                    writeln!(out, "    add.rn.f32 %f_q, %f_q, 0fC1000000;").unwrap();
                    writeln!(out, "    mul.rn.f32 %fb{j}, %f_q, %fs{j};").unwrap();
                }
            }
        } else {
            for j in 0..tn {
                writeln!(out, "    mul.lo.u32 %r_t0, %r_tx, {tn};").unwrap();
                if j > 0 {
                    writeln!(out, "    add.u32 %r_t0, %r_t0, {j};").unwrap();
                }
                // Load nibble from Bs_q[kk][n_local / 2]
                writeln!(out, "    shr.u32 %r_t1, %r_t0, 1;").unwrap();
                if bq_row_off > 0 {
                    writeln!(out, "    add.u32 %r_t1, %r_t1, {bq_row_off};").unwrap();
                }
                writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
                writeln!(out, "    add.u64 %rd_addr, %rd_bqr, %rd_tmp;").unwrap();
                writeln!(out, "    ld.shared.u8 %r_byte, [%rd_addr];").unwrap();
                writeln!(out, "    and.b32 %r_sh, %r_t0, 1;").unwrap();
                writeln!(out, "    shl.b32 %r_sh, %r_sh, 2;").unwrap();
                writeln!(out, "    shr.u32 %r_q, %r_byte, %r_sh;").unwrap();
                writeln!(out, "    and.b32 %r_q, %r_q, 15;").unwrap();

                // Load scale from Bs_s[kk][(rem0 + n_local) / group_size]
                writeln!(out, "    add.u32 %r_t0, %r_t0, %r_rem0;").unwrap();
                emit_div_u32(out, "%r_t0", gs, "%r_t1");
                writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap();
                if bs_row_off > 0 {
                    writeln!(out, "    add.u32 %r_t1, %r_t1, {bs_row_off};").unwrap();
                }
                writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
                writeln!(out, "    add.u64 %rd_addr, %rd_bsr, %rd_tmp;").unwrap();
                writeln!(out, "    ld.shared.f32 %fs{j}, [%rd_addr];").unwrap();

                writeln!(out, "    cvt.rn.f32.u32 %f_q, %r_q;").unwrap();
                writeln!(out, "    add.rn.f32 %f_q, %f_q, 0fC1000000;").unwrap();
                writeln!(out, "    mul.rn.f32 %fb{j}, %f_q, %fs{j};").unwrap();
            }
        }
        emit_outer_fma(out, tm, tn);
    }

    if nn_aligned_cap {
        writeln!(out, "NN_COMP_DONE:").unwrap();
    }
}

fn emit_load_a_frag(out: &mut String, tm: u32, row_byte_off: u32) {
    if tm.is_multiple_of(4) {
        for g in 0..(tm / 4) {
            let off = row_byte_off + g * 16;
            let i0 = g * 4;
            writeln!(
                out,
                "    ld.shared.v4.f32 {{%fa{}, %fa{}, %fa{}, %fa{}}}, [%rd_ar + {off}];",
                i0,
                i0 + 1,
                i0 + 2,
                i0 + 3
            )
            .unwrap();
        }
    } else {
        for i in 0..tm {
            let off = row_byte_off + i * 4;
            writeln!(out, "    ld.shared.f32 %fa{i}, [%rd_ar + {off}];").unwrap();
        }
    }
}

fn emit_outer_fma(out: &mut String, tm: u32, tn: u32) {
    for i in 0..tm {
        for j in 0..tn {
            let c_idx = i * tn + j;
            writeln!(out, "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{j}, %fc{c_idx};").unwrap();
        }
    }
}
