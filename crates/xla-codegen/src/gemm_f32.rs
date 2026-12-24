//! Baseline 2D register-blocked FP32 SIMT GEMM PTX generator and launcher
//! targeting NVIDIA Pascal (`sm_61`) and Maxwell (`sm_52`).
//!
//! Computes `C = epilogue(op(A) @ op(B))` in FP32 with:
//! - Configurable 2D block/thread tile (`BM=128, BN=128, BK=8, TM=8, TN=8`, 256 threads/block default)
//! - Double-buffered shared memory with bank-conflict-free padding (`<= 48 KB/block`)
//! - Vectorized `ld.global.v4.f32` when 16B-aligned and in-bounds, with safe scalar fallback
//!   for arbitrary non-power-of-two `(M, N, K)`
//! - All 4 transpose modes (`NN`, `NT`, `TN`, `TT`) and batched 3D GEMM via `grid.z`
//! - All fused epilogues (`None`, `Bias`, `SiLU`, `BiasSiLU`, `CastF16`, `CastI8`, `BiasCastF16`, `BiasCastI8`)

use std::ffi::c_void;
use std::fmt::Write;

use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, VramArena};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::epilogue::{emit_epilogue_store, EpilogueKind};
use crate::error::{CodegenError, Result};

/// Configuration for generating and compiling a `gemm_f32` PTX kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GemmF32Config {
    /// Block tile height along `M` (default: `128`).
    pub bm: u32,
    /// Block tile width along `N` (default: `128`).
    pub bn: u32,
    /// Block tile depth along `K` (default: `8`).
    pub bk: u32,
    /// Register thread tile height along `M` (default: `8`).
    pub tm: u32,
    /// Register thread tile width along `N` (default: `8`).
    pub tn: u32,
    /// If `true`, `A` is stored `[..., K, M]` (transposed); else `[..., M, K]`.
    pub transpose_lhs: bool,
    /// If `true`, `B` is stored `[..., N, K]` (transposed); else `[..., K, N]`.
    pub transpose_rhs: bool,
    /// Fused epilogue applied before writing `C`.
    pub epilogue: EpilogueKind,
    /// Target PTX architecture (`sm_61` or `sm_52`).
    pub target: TargetArch,
    /// Optional `CU_JIT_MAX_REGISTERS` cap passed to `PtxModule::load`.
    pub max_registers: Option<u32>,
}

impl Default for GemmF32Config {
    fn default() -> Self {
        Self {
            bm: 128,
            bn: 128,
            bk: 8,
            tm: 8,
            tn: 8,
            transpose_lhs: false,
            transpose_rhs: false,
            epilogue: EpilogueKind::None,
            target: TargetArch::Sm61,
            max_registers: None,
        }
    }
}

impl GemmF32Config {
    /// Returns a baseline config with the requested transpose flags, epilogue, and target arch.
    pub fn baseline(
        transpose_lhs: bool,
        transpose_rhs: bool,
        epilogue: EpilogueKind,
        target: TargetArch,
    ) -> Self {
        Self {
            transpose_lhs,
            transpose_rhs,
            epilogue,
            target,
            ..Self::default()
        }
    }

    /// Number of threads along M (`BM / TM`).
    #[inline]
    pub const fn threads_m(&self) -> u32 {
        self.bm / self.tm
    }

    /// Number of threads along N (`BN / TN`).
    #[inline]
    pub const fn threads_n(&self) -> u32 {
        self.bn / self.tn
    }

    /// Total threads per block (`(BM / TM) * (BN / TN)`).
    #[inline]
    pub const fn num_threads(&self) -> u32 {
        self.threads_m() * self.threads_n()
    }

    /// Padded float stride for `As[BK][AS_STRIDE]` (16-byte aligned and bank-conflict-free).
    #[inline]
    pub const fn as_stride(&self) -> u32 {
        self.bm + 4
    }

    /// Padded float stride for `Bs[BK][BS_STRIDE]` (16-byte aligned and bank-conflict-free).
    #[inline]
    pub const fn bs_stride(&self) -> u32 {
        self.bn + 4
    }

    /// Shared memory bytes for one stage of `As`.
    #[inline]
    pub const fn as_stage_bytes(&self) -> u32 {
        self.bk * self.as_stride() * 4
    }

    /// Shared memory bytes for one stage of `Bs`.
    #[inline]
    pub const fn bs_stage_bytes(&self) -> u32 {
        self.bk * self.bs_stride() * 4
    }

    /// Total shared memory bytes for double-buffered `As` + `Bs`.
    #[inline]
    pub const fn smem_bytes(&self) -> u32 {
        2 * (self.as_stage_bytes() + self.bs_stage_bytes())
    }

    /// Deterministic PTX entry-point symbol name for this configuration.
    pub fn kernel_name(&self) -> String {
        let trans_a = if self.transpose_lhs { "t" } else { "n" };
        let trans_b = if self.transpose_rhs { "t" } else { "n" };
        format!(
            "gemm_f32_{trans_a}{trans_b}_{}x{}x{}_{}x{}_{}_{}",
            self.bm,
            self.bn,
            self.bk,
            self.tm,
            self.tn,
            self.epilogue.symbol_suffix(),
            self.target.ptx_target()
        )
    }

    /// Validates tile dimensions, thread counts, and SMEM budget (`<= 48 KB`).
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
        if !self.bm.is_multiple_of(4) || !self.bn.is_multiple_of(4) || !self.bk.is_multiple_of(4) {
            return Err(CodegenError::InvalidConfig(format!(
                "bm ({}), bn ({}), and bk ({}) must be multiples of 4",
                self.bm, self.bn, self.bk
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

    /// Column offset inside block tile for thread-local column `j in 0..tn`.
    /// When `tn` is a multiple of 4, groups of 4 columns are striped across `threads_n`
    /// so `ld.shared.v4.f32` from `Bs` is bank-conflict-free and global stores are coalesced.
    #[inline]
    fn col_group_stride(&self) -> u32 {
        self.threads_n() * 4
    }
}

/// Runtime launch parameters for [`GemmF32Kernel::launch`].
#[derive(Debug, Clone, Copy)]
pub struct GemmF32LaunchArgs {
    /// LHS matrix `A` buffer slice (`F32`).
    pub a: BufferSlice,
    /// RHS matrix `B` buffer slice (`F32`).
    pub b: BufferSlice,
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
    /// Byte stride between consecutive batches in `A` (`0` broadcasts a single matrix across batches).
    pub batch_stride_a_bytes: u64,
    /// Byte stride between consecutive batches in `B` (`0` broadcasts a single matrix across batches).
    pub batch_stride_b_bytes: u64,
    /// Byte stride between consecutive batches in `C`.
    pub batch_stride_c_bytes: u64,
}

impl GemmF32LaunchArgs {
    /// Convenience constructor for 2D GEMM (`batch = 1`, zero batch strides).
    pub fn gemm_2d(
        a: BufferSlice,
        b: BufferSlice,
        c: BufferSlice,
        bias: Option<BufferSlice>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Self {
        Self {
            a,
            b,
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

    /// Convenience constructor for contiguous 3D batched GEMM (`[B, M, K] x [B, K, N] -> [B, M, N]`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_batched(
        a: BufferSlice,
        b: BufferSlice,
        c: BufferSlice,
        bias: Option<BufferSlice>,
        batch: u32,
        m: u32,
        n: u32,
        k: u32,
        epilogue: EpilogueKind,
    ) -> Self {
        let out_bytes = epilogue.output_elem_bytes() as u64;
        Self {
            a,
            b,
            c,
            bias,
            m,
            n,
            k,
            batch,
            batch_stride_a_bytes: u64::from(m) * u64::from(k) * 4,
            batch_stride_b_bytes: u64::from(k) * u64::from(n) * 4,
            batch_stride_c_bytes: u64::from(m) * u64::from(n) * out_bytes,
        }
    }
}

/// Compiled `gemm_f32` PTX kernel ready for zero-allocation launches.
#[derive(Debug, Clone)]
pub struct GemmF32Kernel {
    config: GemmF32Config,
    kernel: PtxKernel,
    ptx_source: String,
}

impl GemmF32Kernel {
    /// Generates PTX for `config`, JIT-compiles it on `ctx`, and looks up the entry kernel.
    pub fn compile(ctx: &DeviceContext, config: GemmF32Config) -> Result<Self> {
        config.validate()?;
        let ptx_source = emit_gemm_f32_ptx(&config)?;
        let module = PtxModule::load(ctx, &ptx_source, config.max_registers)?;
        let name = config.kernel_name();
        let kernel = module.kernel(&name)?;
        Ok(Self {
            config,
            kernel,
            ptx_source,
        })
    }

    /// Kernel configuration.
    #[inline]
    pub fn config(&self) -> GemmF32Config {
        self.config
    }

    /// Target architecture (`sm_61` or `sm_52`).
    #[inline]
    pub fn target(&self) -> TargetArch {
        self.config.target
    }

    /// Generated PTX source string.
    #[inline]
    pub fn ptx_source(&self) -> &str {
        &self.ptx_source
    }

    /// Underlying compiled [`PtxKernel`].
    #[inline]
    pub fn ptx_kernel(&self) -> &PtxKernel {
        &self.kernel
    }

    /// Parsed CUDA driver JIT statistics (registers, spills, stack, smem).
    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    /// Theoretical SM occupancy on `self.config.target` based on reported `JitStats`.
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(
            self.config.target,
            self.config.num_threads(),
            self.jit_stats(),
            self.config.smem_bytes(),
        )
    }

    /// Computes launch grid `[ceil(N/BN), ceil(M/BM), batch]` and block `[NUM_THREADS, 1, 1]`.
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

    /// Launches the GEMM asynchronously on `stream` using buffers residing in `arena`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &GemmF32LaunchArgs,
    ) -> Result<()> {
        if args.batch == 0 || args.m == 0 || args.n == 0 {
            return Ok(());
        }

        // Validate minimum required buffer extents
        let mat_a_bytes = (args.m as usize) * (args.k as usize) * 4;
        let mat_b_bytes = (args.k as usize) * (args.n as usize) * 4;
        let mat_c_bytes =
            (args.m as usize) * (args.n as usize) * self.config.epilogue.output_elem_bytes();
        let last_b = (args.batch - 1) as usize;
        let req_a = last_b * (args.batch_stride_a_bytes as usize) + mat_a_bytes;
        let req_b = last_b * (args.batch_stride_b_bytes as usize) + mat_b_bytes;
        let req_c = last_b * (args.batch_stride_c_bytes as usize) + mat_c_bytes;

        if args.a.len < req_a {
            return Err(CodegenError::InvalidLaunch(format!(
                "A buffer too small: len {} < required {req_a}",
                args.a.len
            )));
        }
        if args.b.len < req_b {
            return Err(CodegenError::InvalidLaunch(format!(
                "B buffer too small: len {} < required {req_b}",
                args.b.len
            )));
        }
        if args.c.len < req_c {
            return Err(CodegenError::InvalidLaunch(format!(
                "C buffer too small: len {} < required {req_c}",
                args.c.len
            )));
        }

        let mut ptr_a = arena.device_ptr(args.a)?;
        let mut ptr_b = arena.device_ptr(args.b)?;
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
            let mut params: [*mut c_void; 10] = [
                (&mut ptr_a as *mut u64).cast(),
                (&mut ptr_b as *mut u64).cast(),
                (&mut ptr_c as *mut u64).cast(),
                (&mut ptr_bias as *mut u64).cast(),
                (&mut m as *mut u32).cast(),
                (&mut n as *mut u32).cast(),
                (&mut k as *mut u32).cast(),
                (&mut bs_a as *mut u64).cast(),
                (&mut bs_b as *mut u64).cast(),
                (&mut bs_c as *mut u64).cast(),
            ];
            unsafe {
                self.kernel.launch(stream, grid, block, 0, &mut params)?;
            }
        } else {
            let mut params: [*mut c_void; 9] = [
                (&mut ptr_a as *mut u64).cast(),
                (&mut ptr_b as *mut u64).cast(),
                (&mut ptr_c as *mut u64).cast(),
                (&mut m as *mut u32).cast(),
                (&mut n as *mut u32).cast(),
                (&mut k as *mut u32).cast(),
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

/// Emits complete PTX `.version 7.8` source for `gemm_f32` according to `config`.
pub fn emit_gemm_f32_ptx(config: &GemmF32Config) -> Result<String> {
    config.validate()?;

    let bm = config.bm;
    let bn = config.bn;
    let bk = config.bk;
    let tm = config.tm;
    let tn = config.tn;
    let threads_n = config.threads_n();
    let num_threads = config.num_threads();
    let as_stride = config.as_stride();
    let bs_stride = config.bs_stride();
    let as_stage_bytes = config.as_stage_bytes();
    let stage_bytes = as_stage_bytes + config.bs_stage_bytes();
    let total_smem_bytes = config.smem_bytes();

    let total_a_vec4 = (bm * bk) / 4;
    let total_b_vec4 = (bn * bk) / 4;
    let a_steps = total_a_vec4.div_ceil(num_threads);
    let b_steps = total_b_vec4.div_ceil(num_threads);
    let a_exact = total_a_vec4.is_multiple_of(num_threads);
    let b_exact = total_b_vec4.is_multiple_of(num_threads);

    let vec_cols = tn.is_multiple_of(4);
    let col_group_stride = config.col_group_stride();
    let has_bias = config.epilogue.has_bias();
    let kernel_name = config.kernel_name();

    let mut out = String::with_capacity(64 * 1024);

    // Header
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", config.target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64\n").unwrap();

    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 param_a,").unwrap();
    writeln!(out, "    .param .u64 param_b,").unwrap();
    writeln!(out, "    .param .u64 param_c,").unwrap();
    if has_bias {
        writeln!(out, "    .param .u64 param_bias,").unwrap();
    }
    writeln!(out, "    .param .u32 param_m,").unwrap();
    writeln!(out, "    .param .u32 param_n,").unwrap();
    writeln!(out, "    .param .u32 param_k,").unwrap();
    writeln!(out, "    .param .u64 param_bs_a,").unwrap();
    writeln!(out, "    .param .u64 param_bs_b,").unwrap();
    writeln!(out, "    .param .u64 param_bs_c").unwrap();
    writeln!(out, ")").unwrap();
    writeln!(out, ".maxntid {num_threads}, 1, 1").unwrap();
    writeln!(out, "{{").unwrap();

    // Shared memory declaration (double-buffered As + Bs)
    writeln!(out, "    .shared .align 16 .b8 smem[{total_smem_bytes}];").unwrap();

    // Register declarations
    writeln!(out, "    .reg .pred %p_a_vec, %p_b_vec, %p_has_next, %p0, %p1, %p_ep0;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_m, %r_n, %r_k, %r_tid, %r_tx, %r_ty, %r_bx, %r_by, %r_bz;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_bm, %r_bn, %r_kt, %r_kt_next, %r_num_kt, %r_kbase;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_t0, %r_t1, %r_t2, %r_row, %r_col, %r_col_c;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_a, %rd_b, %rd_c, %rd_bs_a, %rd_bs_b, %rd_bs_c, %rd_bz;"
    )
    .unwrap();
    if has_bias {
        writeln!(out, "    .reg .u64 %rd_bias;").unwrap();
    }
    writeln!(
        out,
        "    .reg .u64 %rd_stage_cur, %rd_stage_nxt, %rd_ar_off, %rd_br_off;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_ar, %rd_br, %rd_addr, %rd_elem, %rd_tmp, %rd_row_base;"
    )
    .unwrap();

    // Per-step SMEM write offsets for A and B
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
    for s in 0..b_steps {
        writeln!(out, "    .reg .u64 %rd_bw_off_{s};").unwrap();
        writeln!(out, "    .reg .u32 %r_brow_{s}, %r_bk_{s};").unwrap();
        if !b_exact {
            writeln!(out, "    .reg .pred %p_b_act_{s};").unwrap();
        }
        writeln!(
            out,
            "    .reg .f32 %f_pb_{s}_0, %f_pb_{s}_1, %f_pb_{s}_2, %f_pb_{s}_3;"
        )
        .unwrap();
    }

    // Fragment registers and accumulators
    writeln!(out, "    .reg .f32 %fa<{tm}>;").unwrap();
    writeln!(out, "    .reg .f32 %fb<{tn}>;").unwrap();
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
    writeln!(out, "    ld.param.u64 %rd_b, [param_b];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_c, [param_c];").unwrap();
    if has_bias {
        writeln!(out, "    ld.param.u64 %rd_bias, [param_bias];").unwrap();
    }
    writeln!(out, "    ld.param.u32 %r_m, [param_m];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs_a, [param_bs_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs_b, [param_bs_b];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs_c, [param_bs_c];").unwrap();

    // Thread / block coordinates & batch pointer adjustments
    writeln!(out, "\n    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bx, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_by, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_a, %rd_bz, %rd_bs_a, %rd_a;").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_b, %rd_bz, %rd_bs_b, %rd_b;").unwrap();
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

    // Alignment predicates for safe 16B vectorized global loads
    let ld_a_reg = if config.transpose_lhs { "%r_m" } else { "%r_k" };
    let ld_b_reg = if config.transpose_rhs { "%r_k" } else { "%r_n" };
    writeln!(out, "\n    and.b64 %rd_tmp, %rd_a, 15;").unwrap();
    writeln!(out, "    setp.eq.u64 %p_a_vec, %rd_tmp, 0;").unwrap();
    writeln!(out, "    and.b32 %r_t0, {ld_a_reg}, 3;").unwrap();
    writeln!(out, "    setp.eq.and.u32 %p_a_vec, %r_t0, 0, %p_a_vec;").unwrap();

    writeln!(out, "    and.b64 %rd_tmp, %rd_b, 15;").unwrap();
    writeln!(out, "    setp.eq.u64 %p_b_vec, %rd_tmp, 0;").unwrap();
    writeln!(out, "    and.b32 %r_t0, {ld_b_reg}, 3;").unwrap();
    writeln!(out, "    setp.eq.and.u32 %p_b_vec, %r_t0, 0, %p_b_vec;").unwrap();

    // Initialize accumulators to 0.0
    writeln!(out, "\n    // Zero accumulators").unwrap();
    for idx in 0..acc_count {
        writeln!(out, "    mov.f32 %fc{idx}, 0f00000000;").unwrap();
    }

    // Check K == 0 fast skip to epilogue
    writeln!(out, "\n    setp.eq.u32 %p0, %r_k, 0;").unwrap();
    writeln!(out, "    @%p0 bra EPILOGUE;").unwrap();

    // num_k_tiles = (K + BK - 1) / BK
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

    // Precompute SMEM stage pointers and per-thread read/write offsets
    writeln!(out, "\n    mov.u64 %rd_stage_cur, smem;").unwrap();
    writeln!(out, "    add.u64 %rd_stage_nxt, %rd_stage_cur, {stage_bytes};").unwrap();

    // As read offset: (ty * TM) * 4
    writeln!(out, "    mul.lo.u32 %r_t0, %r_ty, {};", tm * 4).unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_ar_off, %r_t0;").unwrap();

    // Bs read offset: AS_STAGE_BYTES + (tx * 4 or tx * TN) * 4
    let b_read_mul = if vec_cols { 16 } else { tn * 4 };
    writeln!(out, "    mul.lo.u32 %r_t0, %r_tx, {b_read_mul};").unwrap();
    writeln!(out, "    add.u32 %r_t0, %r_t0, {as_stage_bytes};").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_br_off, %r_t0;").unwrap();

    // Precompute A load coordinates and SMEM write offsets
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
            // A is [M, K]: vec_per_row = BK / 4
            let vpr = bk / 4;
            emit_div_rem(&mut out, "%r_t0", vpr, &format!("%r_arow_{s}"), "%r_t1");
            writeln!(out, "    shl.b32 %r_ak_{s}, %r_t1, 2;").unwrap();
            // SMEM offset: (a_k_local * as_stride + a_row_local) * 4
            writeln!(
                out,
                "    mad.lo.u32 %r_t2, %r_ak_{s}, {as_stride}, %r_arow_{s};"
            )
            .unwrap();
            writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_aw_off_{s}, %r_t2;").unwrap();
            // Convert a_row_local -> global M row
            writeln!(out, "    add.u32 %r_arow_{s}, %r_bm, %r_arow_{s};").unwrap();
        } else {
            // A is [K, M]: vec_per_row = BM / 4
            let vpr = bm / 4;
            emit_div_rem(&mut out, "%r_t0", vpr, &format!("%r_ak_{s}"), "%r_t1");
            writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap();
            // SMEM offset: (a_k_local * as_stride + a_m_local) * 4
            writeln!(
                out,
                "    mad.lo.u32 %r_t2, %r_ak_{s}, {as_stride}, %r_t1;"
            )
            .unwrap();
            writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_aw_off_{s}, %r_t2;").unwrap();
            // Store global M col in %r_arow_{s}
            writeln!(out, "    add.u32 %r_arow_{s}, %r_bm, %r_t1;").unwrap();
        }
    }

    // Precompute B load coordinates and SMEM write offsets
    for s in 0..b_steps {
        let step_off = s * num_threads;
        if step_off == 0 {
            writeln!(out, "    mov.u32 %r_t0, %r_tid;").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_t0, %r_tid, {step_off};").unwrap();
        }
        if !b_exact {
            writeln!(out, "    setp.lt.u32 %p_b_act_{s}, %r_t0, {total_b_vec4};").unwrap();
        }
        if !config.transpose_rhs {
            // B is [K, N]: vec_per_row = BN / 4
            let vpr = bn / 4;
            emit_div_rem(&mut out, "%r_t0", vpr, &format!("%r_bk_{s}"), "%r_t1");
            writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap();
            // SMEM offset: AS_STAGE_BYTES + (b_k_local * bs_stride + b_n_local) * 4
            writeln!(
                out,
                "    mad.lo.u32 %r_t2, %r_bk_{s}, {bs_stride}, %r_t1;"
            )
            .unwrap();
            writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
            writeln!(out, "    add.u32 %r_t2, %r_t2, {as_stage_bytes};").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_bw_off_{s}, %r_t2;").unwrap();
            // Store global N col in %r_brow_{s}
            writeln!(out, "    add.u32 %r_brow_{s}, %r_bn, %r_t1;").unwrap();
        } else {
            // B is [N, K]: vec_per_row = BK / 4
            let vpr = bk / 4;
            emit_div_rem(&mut out, "%r_t0", vpr, &format!("%r_brow_{s}"), "%r_t1");
            writeln!(out, "    shl.b32 %r_bk_{s}, %r_t1, 2;").unwrap();
            // SMEM offset: AS_STAGE_BYTES + (b_k_local * bs_stride + b_n_local) * 4
            writeln!(
                out,
                "    mad.lo.u32 %r_t2, %r_bk_{s}, {bs_stride}, %r_brow_{s};"
            )
            .unwrap();
            writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
            writeln!(out, "    add.u32 %r_t2, %r_t2, {as_stage_bytes};").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_bw_off_{s}, %r_t2;").unwrap();
            // Convert b_n_local -> global N row
            writeln!(out, "    add.u32 %r_brow_{s}, %r_bn, %r_brow_{s};").unwrap();
        }
    }

    // === PROLOGUE: Load tile 0 -> stage_cur ===
    writeln!(out, "\n    // Prologue: load K-tile 0 into SMEM stage 0").unwrap();
    writeln!(out, "    mov.u32 %r_kbase, 0;").unwrap();
    emit_global_load_a(&mut out, config, a_steps, a_exact, "PRO");
    emit_global_load_b(&mut out, config, b_steps, b_exact, "PRO");
    emit_smem_store_a(&mut out, config, a_steps, a_exact, "%rd_stage_cur", "PRO");
    emit_smem_store_b(&mut out, config, b_steps, b_exact, "%rd_stage_cur", "PRO");
    writeln!(out, "    bar.sync 0;").unwrap();

    // === MAIN DOUBLE-BUFFERED K-LOOP ===
    writeln!(out, "\n    mov.u32 %r_kt, 0;").unwrap();
    writeln!(out, "K_LOOP:").unwrap();
    writeln!(out, "    add.u32 %r_kt_next, %r_kt, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_has_next, %r_kt_next, %r_num_kt;").unwrap();
    writeln!(out, "    @!%p_has_next bra SKIP_PREFETCH;").unwrap();

    // 1. Prefetch next K-tile from global memory into staging registers
    writeln!(out, "    mul.lo.u32 %r_kbase, %r_kt_next, {bk};").unwrap();
    emit_global_load_a(&mut out, config, a_steps, a_exact, "MAIN");
    emit_global_load_b(&mut out, config, b_steps, b_exact, "MAIN");

    writeln!(out, "SKIP_PREFETCH:").unwrap();

    // 2. Compute current K-tile from SMEM stage_cur (fully unrolled over BK)
    writeln!(out, "    add.u64 %rd_ar, %rd_stage_cur, %rd_ar_off;").unwrap();
    writeln!(out, "    add.u64 %rd_br, %rd_stage_cur, %rd_br_off;").unwrap();
    for kk in 0..bk {
        let a_row_off = kk * as_stride * 4;
        let b_row_off = kk * bs_stride * 4;

        // Load A fragment (TM floats)
        if tm.is_multiple_of(4) {
            for g in 0..(tm / 4) {
                let off = a_row_off + g * 16;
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
                let off = a_row_off + i * 4;
                writeln!(out, "    ld.shared.f32 %fa{i}, [%rd_ar + {off}];").unwrap();
            }
        }

        // Load B fragment (TN floats)
        if vec_cols {
            for g in 0..(tn / 4) {
                let off = b_row_off + g * col_group_stride * 4;
                let j0 = g * 4;
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%fb{}, %fb{}, %fb{}, %fb{}}}, [%rd_br + {off}];",
                    j0,
                    j0 + 1,
                    j0 + 2,
                    j0 + 3
                )
                .unwrap();
            }
        } else {
            for j in 0..tn {
                let off = b_row_off + j * 4;
                writeln!(out, "    ld.shared.f32 %fb{j}, [%rd_br + {off}];").unwrap();
            }
        }

        // Outer-product FMAs (TM x TN)
        for i in 0..tm {
            for j in 0..tn {
                let c_idx = i * tn + j;
                writeln!(out, "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{j}, %fc{c_idx};").unwrap();
            }
        }
    }

    // 3. Commit prefetched next tile to SMEM stage_nxt, sync, and swap stages
    writeln!(out, "    @!%p_has_next bra EPILOGUE;").unwrap();
    emit_smem_store_a(&mut out, config, a_steps, a_exact, "%rd_stage_nxt", "MAIN");
    emit_smem_store_b(&mut out, config, b_steps, b_exact, "%rd_stage_nxt", "MAIN");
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

fn emit_global_load_a(
    out: &mut String,
    config: &GemmF32Config,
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
            // A is [M, K]: row = %r_arow_s (M), col = kbase + %r_ak_s (K)
            writeln!(out, "    mov.u32 %r_row, %r_arow_{s};").unwrap();
            writeln!(out, "    add.u32 %r_col, %r_kbase, %r_ak_{s};").unwrap();
            ("%r_m", "%r_k")
        } else {
            // A is [K, M]: row = kbase + %r_ak_s (K), col = %r_arow_s (M)
            writeln!(out, "    add.u32 %r_row, %r_kbase, %r_ak_{s};").unwrap();
            writeln!(out, "    mov.u32 %r_col, %r_arow_{s};").unwrap();
            ("%r_k", "%r_m")
        };

        writeln!(out, "    setp.ge.u32 %p0, %r_row, {outer_reg};").unwrap();
        writeln!(out, "    @%p0 bra {tag}_LA_DONE_{s};").unwrap();
        writeln!(out, "    @!%p_a_vec bra {tag}_LA_SCALAR_{s};").unwrap();

        // Fast 16B-aligned vectorized load path (col % 4 == 0 and ld % 4 == 0 => col < ld implies col+4 <= ld)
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

        // Safe scalar predicated fallback for arbitrary non-multiple-of-4 dimensions/alignment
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

fn emit_global_load_b(
    out: &mut String,
    config: &GemmF32Config,
    b_steps: u32,
    b_exact: bool,
    tag: &str,
) {
    for s in 0..b_steps {
        if !b_exact {
            writeln!(out, "    @!%p_b_act_{s} bra {tag}_LB_DONE_{s};").unwrap();
        }
        writeln!(out, "    mov.f32 %f_pb_{s}_0, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %f_pb_{s}_1, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %f_pb_{s}_2, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %f_pb_{s}_3, 0f00000000;").unwrap();

        let (outer_reg, ld_reg) = if !config.transpose_rhs {
            // B is [K, N]: row = kbase + %r_bk_s (K), col = %r_brow_s (N)
            writeln!(out, "    add.u32 %r_row, %r_kbase, %r_bk_{s};").unwrap();
            writeln!(out, "    mov.u32 %r_col, %r_brow_{s};").unwrap();
            ("%r_k", "%r_n")
        } else {
            // B is [N, K]: row = %r_brow_s (N), col = kbase + %r_bk_s (K)
            writeln!(out, "    mov.u32 %r_row, %r_brow_{s};").unwrap();
            writeln!(out, "    add.u32 %r_col, %r_kbase, %r_bk_{s};").unwrap();
            ("%r_n", "%r_k")
        };

        writeln!(out, "    setp.ge.u32 %p0, %r_row, {outer_reg};").unwrap();
        writeln!(out, "    @%p0 bra {tag}_LB_DONE_{s};").unwrap();
        writeln!(out, "    @!%p_b_vec bra {tag}_LB_SCALAR_{s};").unwrap();

        writeln!(out, "    setp.ge.u32 %p0, %r_col, {ld_reg};").unwrap();
        writeln!(out, "    @%p0 bra {tag}_LB_DONE_{s};").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, {ld_reg}, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_b, %rd_elem;").unwrap();
        writeln!(
            out,
            "    ld.global.v4.f32 {{%f_pb_{s}_0, %f_pb_{s}_1, %f_pb_{s}_2, %f_pb_{s}_3}}, [%rd_addr];"
        )
        .unwrap();
        writeln!(out, "    bra {tag}_LB_DONE_{s};").unwrap();

        writeln!(out, "{tag}_LB_SCALAR_{s}:").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, {ld_reg}, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_b, %rd_elem;").unwrap();
        for c in 0..4u32 {
            if c == 0 {
                writeln!(out, "    setp.lt.u32 %p0, %r_col, {ld_reg};").unwrap();
                writeln!(out, "    @%p0 ld.global.f32 %f_pb_{s}_0, [%rd_addr];").unwrap();
            } else {
                writeln!(out, "    add.u32 %r_col_c, %r_col, {c};").unwrap();
                writeln!(out, "    setp.lt.u32 %p0, %r_col_c, {ld_reg};").unwrap();
                writeln!(
                    out,
                    "    @%p0 ld.global.f32 %f_pb_{s}_{c}, [%rd_addr + {}];",
                    c * 4
                )
                .unwrap();
            }
        }
        writeln!(out, "{tag}_LB_DONE_{s}:").unwrap();
    }
}

fn emit_smem_store_a(
    out: &mut String,
    config: &GemmF32Config,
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
            // Scatter 4 K-consecutive floats into As[k + 0..4][m]
            for c in 0..4u32 {
                let off = c * as_stride_bytes;
                writeln!(out, "    st.shared.f32 [%rd_addr + {off}], %f_pa_{s}_{c};").unwrap();
            }
        } else {
            // Direct 16B store into As[k][m + 0..4]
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

fn emit_smem_store_b(
    out: &mut String,
    config: &GemmF32Config,
    b_steps: u32,
    b_exact: bool,
    stage_reg: &str,
    tag: &str,
) {
    let bs_stride_bytes = config.bs_stride() * 4;
    for s in 0..b_steps {
        if !b_exact {
            writeln!(out, "    @!%p_b_act_{s} bra {tag}_SB_DONE_{s};").unwrap();
        }
        writeln!(out, "    add.u64 %rd_addr, {stage_reg}, %rd_bw_off_{s};").unwrap();
        if !config.transpose_rhs {
            // Direct 16B store into Bs[k][n + 0..4]
            writeln!(
                out,
                "    st.shared.v4.f32 [%rd_addr], {{%f_pb_{s}_0, %f_pb_{s}_1, %f_pb_{s}_2, %f_pb_{s}_3}};"
            )
            .unwrap();
        } else {
            // Scatter 4 K-consecutive floats into Bs[k + 0..4][n]
            for c in 0..4u32 {
                let off = c * bs_stride_bytes;
                writeln!(out, "    st.shared.f32 [%rd_addr + {off}], %f_pb_{s}_{c};").unwrap();
            }
        }
        if !b_exact {
            writeln!(out, "{tag}_SB_DONE_{s}:").unwrap();
        }
    }
}
