//! Optimized 2D warp/register-blocked FP32 SIMT GEMM PTX generator and launcher
//! targeting NVIDIA Pascal (`sm_61`) and Maxwell (`sm_52`).
//!
//! Computes `C = epilogue(op(A) @ op(B))` in FP32 with:
//! - Configurable 2D block/thread tile (`BM=128, BN=128, BK=16, TM=8, TN=8`, 256 threads/block default)
//! - Double-buffered shared memory with bank-conflict-free padding (`33,792 B <= 48 KB/block`,
//!   `<= 96 KB/SM` for 2 CTAs/SM occupancy)
//! - 2D L2 CTA tile swizzling (`GROUP_M = 8` super-tile snake rasterization)
//! - `4x2` warp-level 2D register tiling (`32x64` per warp, two `4x4` sub-tiles per thread),
//!   double-buffered register fragments (`fragA[2][8]`, `fragB[2][8]`), `ld.shared.v4.f32`,
//!   interleaved FMA/LDS scheduling, and staggered A/B global prefetching (`<= 128` regs, 0 spills)
//! - Hoisted global pointers and `ld.global.nc.v4.f32` fast path for aligned full K-tiles, with
//!   exact bounds-checked scalar fallback for arbitrary non-power-of-two `(M, N, K)`
//! - All 4 transpose modes (`NN`, `NT`, `TN`, `TT`) and batched 3D GEMM via `grid.z`
//! - All fused epilogues (`None`, `Bias`, `SiLU`, `BiasSiLU`, `CastF16`, `CastI8`, `BiasCastF16`, `BiasCastI8`)

use std::ffi::c_void;
use std::fmt::Write;

use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, VramArena};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::epilogue::{emit_epilogue_store, EpilogueKind};
use crate::error::{CodegenError, Result};
use crate::splitk::{
    emit_splitk_chunk_bounds, emit_streamk_loop_header, memset_c_for_atomic_splitk,
    splitk_workspace_bytes, SplitKReduceKernel, StreamKPlan, StreamKZeroSplitsKernel,
    STREAMK_SMEM_TAIL_BYTES,
};

/// CTA super-tile group height along `M` for 2D L2 cache swizzling.
const SWIZZLE_GROUP_M: u32 = 8;

/// Maximum `M` routed to the `Skinny16` (`16x128x32`) bandwidth-oriented kernel.
const SKINNY16_MAX_M: u32 = 16;

/// Maximum `M` routed to the `Skinny32` (`32x64x32`) bandwidth-oriented kernel.
const SKINNY32_MAX_M: u32 = 32;

/// Minimum `B` matrix footprint (bytes) above which low-CTA NT/TT shapes suffer L2/TLB thrashing
/// with `BK=16` (64B/row) and benefit from `LargeBk32` (`128x128x32`, 128B/row).
const LARGE_BK32_MIN_B_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum `128x128` CTA count (strictly below 2 waves on 20 SMs = 40) for `LargeBk32` dispatch.
const LARGE_BK32_MAX_CTAS: u64 = 40;

/// Runtime dispatch variant selected by [`GemmF32Kernel::launch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmF32Variant {
    /// Skinny-M (`M <= 16`) bandwidth-oriented `16x128x32` (`TM=4, TN=4`, 128 threads, single-buffered SMEM).
    Skinny16,
    /// Skinny-M (`17 <= M <= 32`) bandwidth-oriented `32x64x32` (`TM=4, TN=4`, 128 threads, single-buffered SMEM).
    Skinny32,
    /// Large-B NT/TT `SplitStageBk32` (`128x128`, 128B/row `BK=32` B-loads over double-buffered `BK=16` SMEM, `TM=8, TN=8`, 256 threads).
    LargeBk32,
    /// Main high-throughput `128x128x16` (`TM=8, TN=8`, 256 threads, double-buffered SMEM).
    Large,
}

/// Configuration for generating and compiling a `gemm_f32` PTX kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GemmF32Config {
    /// Block tile height along `M` (default: `128`).
    pub bm: u32,
    /// Block tile width along `N` (default: `128`).
    pub bn: u32,
    /// Block tile depth along `K` (default: `16`).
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
            bk: 16,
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

    /// Total shared memory bytes for 3-stage `Bs` ring-buffer + 2-stage `As` `SplitStageBk32`:
    /// `2 * As(8,448 B) + 3 * Bs(8,448 B) = 42,240 B` (`+64 B` Stream-K tail = `42,304 B <= 48 KB`,
    /// `2 CTAs/SM = 25%` occ on both `sm_61` and `sm_52`).
    #[inline]
    pub const fn split_stage_bk32_smem_bytes(&self) -> u32 {
        2 * self.as_stage_bytes() + 3 * self.bs_stage_bytes()
    }

    /// Whether this config uses `4x2` warp-level 2D register tiling (`BM=128, BN=128, TM=8, TN=8`).
    #[inline]
    const fn uses_warp_tile(&self) -> bool {
        self.bm == 128 && self.bn == 128 && self.tm == 8 && self.tn == 8
    }

    /// Whether this config supports the generalized pipelined hoisted-pointer fast K-loop.
    #[inline]
    const fn supports_general_fast_path(&self) -> bool {
        let num_threads = self.num_threads();
        if num_threads == 0 || self.bk < 4 || !self.bk.is_multiple_of(4) {
            return false;
        }
        let total_a_vec4 = (self.bm * self.bk) / 4;
        let total_b_vec4 = (self.bn * self.bk) / 4;
        if total_a_vec4 == 0
            || total_b_vec4 == 0
            || !total_a_vec4.is_multiple_of(num_threads)
            || !total_b_vec4.is_multiple_of(num_threads)
        {
            return false;
        }
        let vpr_a = if self.transpose_lhs {
            self.bm / 4
        } else {
            self.bk / 4
        };
        let vpr_b = if self.transpose_rhs {
            self.bk / 4
        } else {
            self.bn / 4
        };
        vpr_a > 0
            && vpr_b > 0
            && num_threads.is_multiple_of(vpr_a)
            && num_threads.is_multiple_of(vpr_b)
    }

    /// Whether this config supports the pipelined hoisted-pointer fast K-loop.
    #[inline]
    const fn supports_fast_path(&self) -> bool {
        (self.uses_warp_tile() && self.bk >= 8 && self.bk.is_multiple_of(8))
            || (!self.uses_warp_tile() && self.supports_general_fast_path())
    }

    /// Returns the `Skinny16` (`16x128x32`, `TM=4, TN=4`, 128 threads) companion config for `M <= 16`.
    #[inline]
    pub const fn skinny16_config(&self) -> Self {
        Self {
            bm: 16,
            bn: 128,
            bk: 32,
            tm: 4,
            tn: 4,
            transpose_lhs: self.transpose_lhs,
            transpose_rhs: self.transpose_rhs,
            epilogue: self.epilogue,
            target: self.target,
            max_registers: self.max_registers,
        }
    }

    /// Returns the `Skinny32` (`32x64x32`, `TM=4, TN=4`, 128 threads) companion config for `17 <= M <= 32`.
    #[inline]
    pub const fn skinny32_config(&self) -> Self {
        Self {
            bm: 32,
            bn: 64,
            bk: 32,
            tm: 4,
            tn: 4,
            transpose_lhs: self.transpose_lhs,
            transpose_rhs: self.transpose_rhs,
            epilogue: self.epilogue,
            target: self.target,
            max_registers: self.max_registers,
        }
    }

    /// Returns the `LargeBk32` (`128x128x32`, `TM=8, TN=8`, 256 threads) companion config for
    /// low-CTA large-B NT/TT shapes.
    #[inline]
    pub const fn large_bk32_config(&self) -> Self {
        Self {
            bm: 128,
            bn: 128,
            bk: 32,
            tm: 8,
            tn: 8,
            transpose_lhs: self.transpose_lhs,
            transpose_rhs: self.transpose_rhs,
            epilogue: self.epilogue,
            target: self.target,
            max_registers: self.max_registers,
        }
    }

    /// Deterministic PTX entry-point symbol name for this configuration.
    pub fn kernel_name(&self) -> String {
        self.kernel_name_with_mode(false, false, false, false)
    }

    /// Deterministic PTX entry-point symbol name including internal SMEM/SplitStageBk32/Split-K/Stream-K
    /// suffix so distinct variants never collide in the CUDA driver JIT cache.
    fn kernel_name_with_mode(
        &self,
        single_buf_smem: bool,
        split_stage_bk32: bool,
        split_k: bool,
        stream_k: bool,
    ) -> String {
        let trans_a = if self.transpose_lhs { "t" } else { "n" };
        let trans_b = if self.transpose_rhs { "t" } else { "n" };
        let mode_suffix = match (single_buf_smem, split_stage_bk32) {
            (false, false) => "",
            (true, false) => "_sb",
            (false, true) => "_ssbk32",
            (true, true) => "_sb_ssbk32",
        };
        let sk_suffix = if stream_k {
            "_streamk"
        } else if split_k {
            "_sk"
        } else {
            ""
        };
        format!(
            "gemm_f32_{trans_a}{trans_b}_{}x{}x{}_{}x{}{mode_suffix}{sk_suffix}_{}_{}",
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

    /// Column offset stride for generic (non-warp-tiled) configs.
    #[inline]
    const fn col_group_stride(&self) -> u32 {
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

#[derive(Debug, Clone)]
struct CompiledSubKernel {
    kernel: PtxKernel,
    num_threads: u32,
    smem_bytes: u32,
    bm: u32,
    bn: u32,
}

/// Computes the Split-K factor for a `gemm_f32` launch on 20-SM Pascal (`sm_61`) / Maxwell (`sm_52`).
///
/// Only activates on low-CTA tall-K / skinny-M shapes (`m <= 128`, `base_ctas <= 64`, `k >= 1024`,
/// `k_per_split >= 512`, input bytes `>= 8x` output bytes) so compute-bound large shapes stay at
/// `split_k == 1` with zero regression.
#[inline]
#[allow(clippy::too_many_arguments)]
const fn compute_f32_split_k(
    epilogue: EpilogueKind,
    has_workspace: bool,
    transpose_rhs: bool,
    bm: u32,
    bn: u32,
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
) -> u32 {
    if (!has_workspace && !matches!(epilogue, EpilogueKind::None))
        || m == 0
        || n == 0
        || k < 1024
        || batch == 0
        || m > 128
    {
        return 1;
    }
    let ctas_m = m.div_ceil(bm);
    let ctas_n = n.div_ceil(bn);
    let base_ctas = ctas_m.saturating_mul(ctas_n).saturating_mul(batch);
    if base_ctas == 0 || base_ctas > 64 {
        return 1;
    }
    // Skinny16 (16x128x32) is DRAM-bandwidth saturated at >= 20 CTAs (e.g. 16x4096^2 at 245 GB/s);
    // only use Split-K on Skinny16 when base_ctas < 20 (idle SMs) and K is deep.
    if bm <= 16 && (base_ctas >= 20 || k < 2048) {
        return 1;
    }
    // Skinny32 (32x64x32): NN is bandwidth-saturated at >= 20 CTAs, while NT benefits from sk=2 at 64 CTAs.
    if bm == 32 && base_ctas >= 20 {
        if transpose_rhs && k >= 2048 && base_ctas <= 64 && !base_ctas.is_multiple_of(20) {
            return 2;
        }
        return 1;
    }
    // Already an exact multiple of 20 SMs with >= 2 CTAs/SM: no wave tail to fix.
    if base_ctas >= 40 && base_ctas.is_multiple_of(20) {
        return 1;
    }
    // Guard against output atomic/workspace traffic dominating input memory traffic.
    let out_elems = (m as u64) * (n as u64);
    let in_elems = (m as u64) * (k as u64) + (k as u64) * (n as u64);
    if in_elems < 8 * out_elems {
        return 1;
    }
    let max_sk_by_k = k / 512;
    let max_sk = if max_sk_by_k > 8 { 8 } else { max_sk_by_k };
    if max_sk < 2 {
        return 1;
    }
    // Prefer exact multiple of 40 CTAs (2 full waves on 20 SMs) with >= 80 total CTAs.
    let mut best_sk = 1u32;
    let mut best_eff = 0u64;
    let mut sk = 2u32;
    while sk <= max_sk {
        let total = (base_ctas as u64) * (sk as u64);
        let wave = if total >= 80 { 40u64 } else { 20u64 };
        let waves = total.div_ceil(wave);
        let eff = (total * 1000) / (waves * wave);
        let bonus = if total >= 80 && total.is_multiple_of(40) {
            200
        } else if total.is_multiple_of(20) {
            100
        } else {
            0
        };
        let score = eff + bonus;
        if score > best_eff {
            best_eff = score;
            best_sk = sk;
        }
        sk += 1;
    }
    let base_waves = (base_ctas as u64).div_ceil(20);
    let base_eff = ((base_ctas as u64) * 1000) / (base_waves * 20);
    if best_sk > 1 && (base_ctas < 40 || best_eff > base_eff + 50) {
        best_sk
    } else {
        1
    }
}

/// Decides whether Hybrid DP + Persistent Stream-K (`grid = (num_ctas, 1, batch)`)
/// should run for `gemm_f32` `Large` (`128x128x16`) / `LargeBk32` (`SplitStageBk32`).
///
/// Only activates when `epilogue == None && !has_workspace` on wave-tail-limited `Large` shapes
/// where Stream-K eliminates partial-wave SM idle time without L2 drift:
/// - `transpose_rhs`: `total_tiles <= 128` (e.g. `128x4096x11008`, `512x4096^2`; `2048^2x5504 NT`
///   and `4096^3 NT` measure faster on `Large` DP `sk=1` due to persistent-CTA L2 drift).
/// - `!transpose_rhs`: `total_tiles <= 128`, or `total_tiles <= 256 && k >= 4096` (e.g. `2048^2x5504 NN`).
#[inline]
#[allow(clippy::too_many_arguments)]
const fn should_use_f32_stream_k(
    epilogue: EpilogueKind,
    has_workspace: bool,
    transpose_rhs: bool,
    sm_count: u32,
    bm: u32,
    bn: u32,
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
) -> bool {
    if has_workspace
        || !matches!(epilogue, EpilogueKind::None)
        || m <= SKINNY32_MAX_M
        || n == 0
        || k < 1024
        || batch == 0
    {
        return false;
    }
    let grid_m = m.div_ceil(bm);
    let grid_n = n.div_ceil(bn);
    let total_tiles = (grid_m as u64) * (grid_n as u64);
    let wave_ctas = (sm_count as u64) * 2;
    if total_tiles == 0 || wave_ctas == 0 {
        return false;
    }
    if transpose_rhs {
        if total_tiles > 128 {
            return false;
        }
    } else if total_tiles > 256 || (total_tiles > 128 && k < 4096) {
        return false;
    }
    if total_tiles >= wave_ctas && total_tiles.is_multiple_of(wave_ctas) {
        return false;
    }
    // Ensure enough K-work per persistent CTA to amortize split-tile zeroing + boundary atomics
    let k_chunks = k.div_ceil(16) as u64;
    total_tiles * k_chunks >= wave_ctas * 32
}

/// Selects an L2-lockstep Split-K factor (`2..=8`) for Launch 2's `tail_tiles` when a small
/// number of lockstep K-slices achieves >= 90% wave fill on `wave_ctas` (e.g., `16 * 5 = 80`
/// for `2048^2x5504 NT`, `24 * 5 = 120` for `4096^3 NT`). Lockstep Split-K shares `B` across
/// all `tail_tiles` CTAs in each K-slice inside L2 (`1.6-1.7x` faster than unaligned Stream-K
/// on deep-K NT tails); returns `None` to fall back to `40`-CTA Tail-Stream-K otherwise.
#[inline]
const fn select_tail_lockstep_split_k(tail_tiles: u32, k: u32, wave_ctas: u32) -> Option<u32> {
    if tail_tiles < 8 || k < 1024 || wave_ctas == 0 {
        return None;
    }
    let max_sk_by_k = k / 512;
    let max_sk = if max_sk_by_k > 8 { 8 } else { max_sk_by_k };
    if max_sk < 2 {
        return None;
    }
    let mut best_sk = 0u32;
    let mut best_eff = 0u64;
    let mut sk = 2u32;
    while sk <= max_sk {
        let total = (tail_tiles as u64) * (sk as u64);
        let waves = total.div_ceil(wave_ctas as u64);
        let eff = (total * 1000) / (waves * (wave_ctas as u64));
        // Prefer highest wave efficiency; ties keep smaller `sk` (fewer K-slices / atomics).
        if eff >= 900 && eff > best_eff {
            best_eff = eff;
            best_sk = sk;
            if eff == 1000 {
                break;
            }
        }
        sk += 1;
    }
    if best_sk >= 2 {
        Some(best_sk)
    } else {
        None
    }
}

/// Decides whether 2-Launch Split-DP + Tail-Lockstep-SK/Stream-K should run for `gemm_f32` NT `Large`.
///
/// For `transpose_rhs && epilogue == None && total_tiles > 128 && !total_tiles.is_multiple_of(wave_ctas)`
/// (e.g., `2048^2x5504 NT` with `256 = 240 + 16` tiles):
/// - Launch 1 runs the first `dp_tiles` (`240`) full-wave tiles via non-persistent 1D-swizzled DP
///   (`grid = [dp_tiles, 1, batch]`: 100% L2 lockstep, zero persistent drift, zero atomics).
/// - Launch 2 runs `StreamKZeroSplitsKernel` (zeroing ONLY the `<= wave_ctas - 1` split tail tiles)
///   plus `wave_ctas`-CTA Stream-K (or Lockstep Tail-Split-K) on ONLY the `tail_tiles` (`16`) tiles
///   (`tile_offset = dp_tiles`, `dp_tiles = 0`).
#[inline]
#[allow(clippy::too_many_arguments)]
const fn should_use_f32_split_dp_stream_k(
    epilogue: EpilogueKind,
    has_workspace: bool,
    transpose_rhs: bool,
    sm_count: u32,
    bm: u32,
    bn: u32,
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
) -> bool {
    if has_workspace
        || !matches!(epilogue, EpilogueKind::None)
        || !transpose_rhs
        || m <= SKINNY32_MAX_M
        || n == 0
        || k < 4096
        || batch == 0
    {
        return false;
    }
    let grid_m = m.div_ceil(bm);
    let grid_n = n.div_ceil(bn);
    let total_tiles = (grid_m as u64) * (grid_n as u64);
    let wave_ctas = (sm_count as u64) * 2;
    if total_tiles <= 128 || wave_ctas == 0 || total_tiles.is_multiple_of(wave_ctas) {
        return false;
    }
    let tail_tiles = total_tiles % wave_ctas;
    let k_chunks = k.div_ceil(16) as u64;
    tail_tiles * k_chunks >= wave_ctas * 4
}

/// Compiled `gemm_f32` PTX kernel suite ready for zero-allocation launches, with automatic
/// multi-variant dispatch (`Skinny16` / `Skinny32` / `LargeBk32` / `Large`), Persistent Stream-K,
/// and unified Split-K.
#[derive(Debug, Clone)]
pub struct GemmF32Kernel {
    config: GemmF32Config,
    sm_count: u32,
    kernel: PtxKernel,
    ptx_source: String,
    skinny16: Option<CompiledSubKernel>,
    skinny32: Option<CompiledSubKernel>,
    large_bk32: Option<CompiledSubKernel>,
    large_sk: CompiledSubKernel,
    large_streamk: Option<CompiledSubKernel>,
    large_bk32_streamk: Option<CompiledSubKernel>,
    streamk_zero: Option<StreamKZeroSplitsKernel>,
    skinny16_sk: Option<CompiledSubKernel>,
    skinny32_sk: Option<CompiledSubKernel>,
    large_bk32_sk: Option<CompiledSubKernel>,
    splitk_reduce: SplitKReduceKernel,
}

impl GemmF32Kernel {
    /// Generates PTX for `config` (plus companion small-M, low-CTA `BK=32`, Persistent Stream-K,
    /// and Split-K variants for standard `128x128x16` configs), JIT-compiles them on `ctx`, and
    /// looks up entry points.
    pub fn compile(ctx: &DeviceContext, config: GemmF32Config) -> Result<Self> {
        config.validate()?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        let ptx_source = emit_gemm_f32_ptx(&config)?;
        let module = PtxModule::load(ctx, &ptx_source, config.max_registers)?;
        let name = config.kernel_name();
        let kernel = module.kernel(&name)?;

        let sk_base_cfg = GemmF32Config {
            epilogue: EpilogueKind::None,
            ..config
        };
        let large_sk = compile_sub_kernel(ctx, sk_base_cfg, false, false, true, false)?;
        let splitk_reduce = SplitKReduceKernel::compile(ctx, config.epilogue, config.target)?;

        let (large_streamk, large_bk32_streamk, streamk_zero) =
            if config.epilogue == EpilogueKind::None && config.uses_warp_tile() {
                let sk_sub = compile_sub_kernel(ctx, sk_base_cfg, false, false, false, true)?;
                let bk32_st = if config.bk == 16 && config.transpose_rhs {
                    Some(compile_sub_kernel(
                        ctx,
                        sk_base_cfg,
                        false,
                        true,
                        false,
                        true,
                    )?)
                } else {
                    None
                };
                let sk_zero =
                    StreamKZeroSplitsKernel::compile(ctx, config.bm, config.bn, config.target)?;
                (Some(sk_sub), bk32_st, Some(sk_zero))
            } else {
                (None, None, None)
            };

        let (skinny16, skinny32, large_bk32, skinny16_sk, skinny32_sk, large_bk32_sk) =
            if config.uses_warp_tile() && config.bk == 16 {
                let s16 =
                    compile_sub_kernel(ctx, config.skinny16_config(), true, false, false, false)?;
                let s32 =
                    compile_sub_kernel(ctx, config.skinny32_config(), true, false, false, false)?;
                let s16_sk = compile_sub_kernel(
                    ctx,
                    sk_base_cfg.skinny16_config(),
                    true,
                    false,
                    true,
                    false,
                )?;
                let s32_sk = compile_sub_kernel(
                    ctx,
                    sk_base_cfg.skinny32_config(),
                    true,
                    false,
                    true,
                    false,
                )?;
                let (bk32, bk32_sk) = if config.transpose_rhs {
                    (
                        Some(compile_sub_kernel(
                            ctx,
                            config,
                            false,
                            true,
                            false,
                            false,
                        )?),
                        Some(compile_sub_kernel(
                            ctx,
                            sk_base_cfg,
                            false,
                            true,
                            true,
                            false,
                        )?),
                    )
                } else {
                    (None, None)
                };
                (
                    Some(s16),
                    Some(s32),
                    bk32,
                    Some(s16_sk),
                    Some(s32_sk),
                    bk32_sk,
                )
            } else {
                (None, None, None, None, None, None)
            };

        Ok(Self {
            config,
            sm_count,
            kernel,
            ptx_source,
            skinny16,
            skinny32,
            large_bk32,
            large_sk,
            large_streamk,
            large_bk32_streamk,
            streamk_zero,
            skinny16_sk,
            skinny32_sk,
            large_bk32_sk,
            splitk_reduce,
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

    /// Parsed CUDA driver JIT statistics (registers, spills, stack, smem) for the primary kernel.
    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    /// Selects which compiled variant (`Skinny16`, `Skinny32`, `LargeBk32`, or `Large`) will
    /// execute for `(m, n, k, batch)`.
    #[inline]
    pub fn select_variant(&self, m: u32, n: u32, k: u32, batch: u32) -> GemmF32Variant {
        if self.skinny16.is_some() && m <= SKINNY16_MAX_M {
            GemmF32Variant::Skinny16
        } else if self.skinny32.is_some() && m <= SKINNY32_MAX_M {
            GemmF32Variant::Skinny32
        } else if self.large_bk32.is_some() && k >= 32 {
            let ctas =
                u64::from(m.div_ceil(128)) * u64::from(n.div_ceil(128)) * u64::from(batch);
            let b_bytes = u64::from(n) * u64::from(k) * 4;
            if ctas < LARGE_BK32_MAX_CTAS && b_bytes >= LARGE_BK32_MIN_B_BYTES {
                GemmF32Variant::LargeBk32
            } else {
                GemmF32Variant::Large
            }
        } else {
            GemmF32Variant::Large
        }
    }

    /// Returns `(&JitStats, threads_per_block, smem_bytes)` for a specific variant (falling back
    /// to `Large` if the requested variant is not compiled for this config).
    #[inline]
    pub fn variant_jit_stats(&self, variant: GemmF32Variant) -> (&JitStats, u32, u32) {
        let sub = match variant {
            GemmF32Variant::Skinny16 => self.skinny16.as_ref(),
            GemmF32Variant::Skinny32 => self.skinny32.as_ref(),
            GemmF32Variant::LargeBk32 => self.large_bk32.as_ref(),
            GemmF32Variant::Large => None,
        };
        if let Some(sub) = sub {
            (sub.kernel.jit_stats(), sub.num_threads, sub.smem_bytes)
        } else {
            (
                self.kernel.jit_stats(),
                self.config.num_threads(),
                self.config.smem_bytes(),
            )
        }
    }

    /// Returns `(&JitStats, threads_per_block, smem_bytes)` for a specific Split-K Pass-1 variant.
    #[inline]
    pub fn variant_splitk_jit_stats(&self, variant: GemmF32Variant) -> (&JitStats, u32, u32) {
        let sub = match variant {
            GemmF32Variant::Skinny16 => self.skinny16_sk.as_ref().unwrap_or(&self.large_sk),
            GemmF32Variant::Skinny32 => self.skinny32_sk.as_ref().unwrap_or(&self.large_sk),
            GemmF32Variant::LargeBk32 => self.large_bk32_sk.as_ref().unwrap_or(&self.large_sk),
            GemmF32Variant::Large => &self.large_sk,
        };
        (sub.kernel.jit_stats(), sub.num_threads, sub.smem_bytes)
    }

    /// Returns JIT statistics for the compiled Pass-2 `splitk_reduce` kernel.
    #[inline]
    pub fn splitk_reduce_jit_stats(&self) -> &JitStats {
        self.splitk_reduce.jit_stats()
    }

    /// Returns `(&JitStats, threads_per_block, smem_bytes)` for the compiled Persistent Stream-K
    /// `Large` kernel (present when `epilogue == EpilogueKind::None` and `128x128` warp-tiled).
    #[inline]
    pub fn streamk_jit_stats(&self) -> Option<(&JitStats, u32, u32)> {
        self.large_streamk
            .as_ref()
            .map(|sub| (sub.kernel.jit_stats(), sub.num_threads, sub.smem_bytes))
    }

    /// Returns `(&JitStats, threads_per_block, smem_bytes)` for the compiled Persistent Stream-K
    /// `LargeBk32` kernel (present when `epilogue == EpilogueKind::None`, `bk == 16`, and `transpose_rhs`).
    #[inline]
    pub fn streamk_bk32_jit_stats(&self) -> Option<(&JitStats, u32, u32)> {
        self.large_bk32_streamk
            .as_ref()
            .map(|sub| (sub.kernel.jit_stats(), sub.num_threads, sub.smem_bytes))
    }

    /// Returns JIT statistics for the companion Stream-K split-tile zeroing kernel.
    #[inline]
    pub fn streamk_zero_jit_stats(&self) -> Option<&JitStats> {
        self.streamk_zero.as_ref().map(|z| z.jit_stats())
    }

    /// Returns `true` if [`Self::launch`] / [`Self::launch_with_workspace`] will dispatch
    /// Persistent Stream-K (`Large` `128x128x16` or `LargeBk32` `128x128x32`) for `(m, n, k, batch)`.
    #[inline]
    pub fn uses_stream_k(&self, m: u32, n: u32, k: u32, batch: u32, has_workspace: bool) -> bool {
        self.large_streamk.is_some()
            && should_use_f32_stream_k(
                self.config.epilogue,
                has_workspace,
                self.config.transpose_rhs,
                self.sm_count,
                self.config.bm,
                self.config.bn,
                m,
                n,
                k,
                batch,
            )
    }

    /// Returns `true` if [`Self::launch`] / [`Self::launch_with_workspace`] will dispatch
    /// 2-Launch Split-DP + Tail-Stream-K (`Large` 1D-swizzled DP for `[0, dp_tiles)` +
    /// `40`-CTA Tail-Stream-K for `[dp_tiles, total_tiles)`) for `(m, n, k, batch)`.
    #[inline]
    pub fn uses_split_dp_stream_k(
        &self,
        m: u32,
        n: u32,
        k: u32,
        batch: u32,
        has_workspace: bool,
    ) -> bool {
        self.large_streamk.is_some()
            && self.streamk_zero.is_some()
            && self.select_variant(m, n, k, batch) == GemmF32Variant::Large
            && should_use_f32_split_dp_stream_k(
                self.config.epilogue,
                has_workspace,
                self.config.transpose_rhs,
                self.sm_count,
                self.config.bm,
                self.config.bn,
                m,
                n,
                k,
                batch,
            )
    }

    /// Selects the Split-K factor (`1` disables Split-K) for `(m, n, k, batch)`.
    #[inline]
    pub fn select_split_k(&self, m: u32, n: u32, k: u32, batch: u32, has_workspace: bool) -> u32 {
        let variant = self.select_variant(m, n, k, batch);
        let (bm, bn) = match variant {
            GemmF32Variant::Skinny16 => self
                .skinny16
                .as_ref()
                .map_or((self.config.bm, self.config.bn), |s| (s.bm, s.bn)),
            GemmF32Variant::Skinny32 => self
                .skinny32
                .as_ref()
                .map_or((self.config.bm, self.config.bn), |s| (s.bm, s.bn)),
            GemmF32Variant::LargeBk32 => self
                .large_bk32
                .as_ref()
                .map_or((self.config.bm, self.config.bn), |s| (s.bm, s.bn)),
            GemmF32Variant::Large => (self.config.bm, self.config.bn),
        };
        compute_f32_split_k(
            self.config.epilogue,
            has_workspace,
            self.config.transpose_rhs,
            bm,
            bn,
            m,
            n,
            k,
            batch,
        )
    }

    /// Returns the workspace size in bytes needed to run 2-pass Split-K reduction for `(m, n, k, batch)`
    /// (returns `0` if the heuristic selects `split_k == 1`).
    #[inline]
    pub fn splitk_workspace_bytes(&self, m: u32, n: u32, k: u32, batch: u32) -> usize {
        let sk = self.select_split_k(m, n, k, batch, true);
        splitk_workspace_bytes(batch, m, n, sk)
    }

    /// Returns `(&JitStats, threads_per_block, smem_bytes, variant)` for the variant dispatched
    /// for `(m, n, k, batch)` (without workspace).
    #[inline]
    pub fn jit_stats_for(
        &self,
        m: u32,
        n: u32,
        k: u32,
        batch: u32,
    ) -> (&JitStats, u32, u32, GemmF32Variant) {
        if self.uses_stream_k(m, n, k, batch, false) {
            let v = self.select_variant(m, n, k, batch);
            if v == GemmF32Variant::LargeBk32 {
                if let Some(ref sub) = self.large_bk32_streamk {
                    return (sub.kernel.jit_stats(), sub.num_threads, sub.smem_bytes, v);
                }
            }
            if let Some((stats, threads, smem)) = self.streamk_jit_stats() {
                return (stats, threads, smem, GemmF32Variant::Large);
            }
        }
        let v = self.select_variant(m, n, k, batch);
        let sk = self.select_split_k(m, n, k, batch, false);
        let (stats, threads, smem) = if sk > 1 {
            self.variant_splitk_jit_stats(v)
        } else {
            self.variant_jit_stats(v)
        };
        (stats, threads, smem, v)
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

    /// Computes launch grid `[ceil(N/BN), ceil(M/BM), batch]` and block `[NUM_THREADS, 1, 1]`
    /// for the primary kernel configuration.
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
    ///
    /// Automatically uses zero-VRAM atomic Split-K when `epilogue == EpilogueKind::None` and
    /// [`Self::select_split_k`] selects `split_k > 1`; falls back to `split_k == 1` for
    /// non-`None` epilogues (use [`Self::launch_with_workspace`] for 2-pass Split-K with any epilogue).
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &GemmF32LaunchArgs,
    ) -> Result<()> {
        self.launch_with_workspace(arena, stream, args, None)
    }

    /// Launches the GEMM asynchronously with an optional FP32 Split-K reduction workspace.
    ///
    /// - When `splitk_workspace` is `None` and [`Self::uses_stream_k`] is `true`, executes
    ///   Persistent Stream-K (`grid = [min(sm_count*2, total_work), 1, batch]`) with zero
    ///   extra VRAM, direct stores on full tiles, and split-tile-only zeroing.
    /// - When `splitk_workspace` is `Some(ws)` and `select_split_k(...) > 1`, executes Pass-1
    ///   Split-K into `ws` followed by Pass-2 `splitk_reduce` applying any of the 8 epilogues.
    /// - When `splitk_workspace` is `None` and `select_split_k(...) > 1`, uses zero-VRAM atomic
    ///   Split-K for `EpilogueKind::None` (or falls back to `split_k == 1` for other epilogues).
    pub fn launch_with_workspace(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &GemmF32LaunchArgs,
        splitk_workspace: Option<BufferSlice>,
    ) -> Result<()> {
        if self.uses_split_dp_stream_k(
            args.m,
            args.n,
            args.k,
            args.batch,
            splitk_workspace.is_some(),
        ) {
            return self.launch_with_split_dp_stream_k(arena, stream, args);
        }
        if self.uses_stream_k(
            args.m,
            args.n,
            args.k,
            args.batch,
            splitk_workspace.is_some(),
        ) {
            return self.launch_with_stream_k(arena, stream, args);
        }
        let sk = self.select_split_k(
            args.m,
            args.n,
            args.k,
            args.batch,
            splitk_workspace.is_some(),
        );
        self.launch_with_split_k(arena, stream, args, sk, splitk_workspace)
    }

    /// Launches 2-Launch Split-DP + Tail-Stream-K explicitly (for `Large` `128x128x16`,
    /// `EpilogueKind::None`):
    /// - Launch 1: Non-persistent 1D-swizzled `Large` DP kernel running tiles `[0, dp_tiles)`
    ///   (`grid = [dp_tiles, 1, batch]`, 100% L2 lockstep, zero persistent drift, zero atomics).
    /// - Launch 2: `StreamKZeroSplitsKernel` (zeroing ONLY split boundary tiles in `[dp_tiles, total_tiles)`)
    ///   plus `num_ctas`-CTA Stream-K (or Lockstep Tail-Split-K) running ONLY `[dp_tiles, total_tiles)`
    ///   (`dp_tiles = 0`, `tile_offset = dp_tiles`).
    pub fn launch_with_split_dp_stream_k(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &GemmF32LaunchArgs,
    ) -> Result<()> {
        if self.config.epilogue != EpilogueKind::None {
            return Err(CodegenError::InvalidLaunch(
                "Split-DP + Tail-Stream-K only supports EpilogueKind::None".into(),
            ));
        }
        let (sub, zero_kern) = match (self.large_streamk.as_ref(), self.streamk_zero.as_ref()) {
            (Some(s), Some(z)) => (s, z),
            _ => {
                return Err(CodegenError::InvalidLaunch(
                    "Stream-K kernel not compiled for this GemmF32Config".into(),
                ));
            }
        };
        if args.batch == 0 || args.m == 0 || args.n == 0 {
            return Ok(());
        }

        let mat_a_bytes = (args.m as usize) * (args.k as usize) * 4;
        let mat_b_bytes = (args.k as usize) * (args.n as usize) * 4;
        let mat_c_bytes = (args.m as usize) * (args.n as usize) * 4;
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

        if args.k == 0 {
            return memset_c_for_atomic_splitk(
                arena,
                stream,
                args.c,
                args.batch,
                mat_c_bytes,
                args.batch_stride_c_bytes,
            );
        }

        let (launch1_dp_tiles, tail_plan) = StreamKPlan::compute_split_dp_tail(
            args.m,
            args.n,
            args.k,
            sub.bm,
            sub.bn,
            self.config.bk,
            self.sm_count,
            2,
        )
        .ok_or_else(|| {
            CodegenError::InvalidLaunch("Split-DP + Tail-Stream-K total_work overflowed u32".into())
        })?;

        let mut ptr_a = arena.device_ptr(args.a)?;
        let mut ptr_b = arena.device_ptr(args.b)?;
        let mut ptr_c = arena.device_ptr(args.c)?;
        let mut m = args.m;
        let mut n = args.n;
        let mut k = args.k;
        let mut bs_a = args.batch_stride_a_bytes;
        let mut bs_b = args.batch_stride_b_bytes;
        let mut bs_c = args.batch_stride_c_bytes;

        // Launch 1: Non-persistent 1D-swizzled DP covering tile_id in [0, launch1_dp_tiles)
        if launch1_dp_tiles > 0 {
            let dp_grid = [launch1_dp_tiles, 1, args.batch];
            let dp_block = [self.config.num_threads(), 1, 1];
            let mut dp_params: [*mut c_void; 9] = [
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
                self.kernel
                    .launch(stream, dp_grid, dp_block, 0, &mut dp_params)?;
            }
        }

        // Launch 2: Zero ONLY tail tiles [launch1_dp_tiles, total_tiles) + either:
        //   (a) Lockstep Tail-Split-K (grid = [tail_tiles, 1, batch * tail_sk]) when a small
        //       number of L2-lockstep K-slices hits >= 90% wave fill (1.6x faster on deep-K NT!),
        //   (b) 40-CTA Tail-Stream-K (grid = [tail_plan.num_ctas, 1, batch]) otherwise.
        if tail_plan.sk_total_work > 0 {
            let total_tiles =
                args.m.div_ceil(sub.bm).saturating_mul(args.n.div_ceil(sub.bn));
            let tail_tiles = total_tiles.saturating_sub(launch1_dp_tiles);
            let wave_ctas = self.sm_count.max(1).saturating_mul(2);
            if let Some(tail_sk) = select_tail_lockstep_split_k(tail_tiles, args.k, wave_ctas) {
                let grid_z = args.batch.checked_mul(tail_sk).ok_or_else(|| {
                    CodegenError::InvalidLaunch("batch * tail_sk overflowed u32".into())
                })?;
                // Zero ONLY the `tail_tiles` tiles in [launch1_dp_tiles, total_tiles) using
                // StreamKZeroSplitsKernel (k_chunks=2, num_ctas=2*tail_tiles -> even cids zero
                // each tail tile exactly once; OOB & inter-batch canaries strictly preserved!).
                let zero_plan = StreamKPlan {
                    dp_tiles: 0,
                    tile_offset: launch1_dp_tiles,
                    k_chunks: 2,
                    sk_total_work: tail_tiles * 2,
                    num_ctas: tail_tiles * 2,
                    has_split_tiles: true,
                };
                zero_kern.launch(
                    stream,
                    ptr_c,
                    args.m,
                    args.n,
                    args.batch,
                    args.batch_stride_c_bytes,
                    zero_plan,
                )?;
                let mut sk_param = tail_sk;
                let mut use_atomic: u32 = 1;
                let mut tile_offset = launch1_dp_tiles;
                let sk_grid = [tail_tiles, 1, grid_z];
                let sk_block = [self.large_sk.num_threads, 1, 1];
                let mut sk_params: [*mut c_void; 12] = [
                    (&mut ptr_a as *mut u64).cast(),
                    (&mut ptr_b as *mut u64).cast(),
                    (&mut ptr_c as *mut u64).cast(),
                    (&mut m as *mut u32).cast(),
                    (&mut n as *mut u32).cast(),
                    (&mut k as *mut u32).cast(),
                    (&mut bs_a as *mut u64).cast(),
                    (&mut bs_b as *mut u64).cast(),
                    (&mut bs_c as *mut u64).cast(),
                    (&mut sk_param as *mut u32).cast(),
                    (&mut use_atomic as *mut u32).cast(),
                    (&mut tile_offset as *mut u32).cast(),
                ];
                unsafe {
                    self.large_sk
                        .kernel
                        .launch(stream, sk_grid, sk_block, 0, &mut sk_params)?;
                }
            } else {
                if tail_plan.has_split_tiles {
                    zero_kern.launch(
                        stream,
                        ptr_c,
                        args.m,
                        args.n,
                        args.batch,
                        args.batch_stride_c_bytes,
                        tail_plan,
                    )?;
                }
                let mut dp_tiles = tail_plan.dp_tiles; // 0
                let mut tile_offset = tail_plan.tile_offset; // launch1_dp_tiles
                let mut k_chunks = tail_plan.k_chunks;
                let mut total_work = tail_plan.sk_total_work;
                let sk_grid = [tail_plan.num_ctas, 1, args.batch];
                let sk_block = [sub.num_threads, 1, 1];
                let mut sk_params: [*mut c_void; 13] = [
                    (&mut ptr_a as *mut u64).cast(),
                    (&mut ptr_b as *mut u64).cast(),
                    (&mut ptr_c as *mut u64).cast(),
                    (&mut m as *mut u32).cast(),
                    (&mut n as *mut u32).cast(),
                    (&mut k as *mut u32).cast(),
                    (&mut bs_a as *mut u64).cast(),
                    (&mut bs_b as *mut u64).cast(),
                    (&mut bs_c as *mut u64).cast(),
                    (&mut dp_tiles as *mut u32).cast(),
                    (&mut tile_offset as *mut u32).cast(),
                    (&mut k_chunks as *mut u32).cast(),
                    (&mut total_work as *mut u32).cast(),
                ];
                unsafe {
                    sub.kernel
                        .launch(stream, sk_grid, sk_block, 0, &mut sk_params)?;
                }
            }
        }

        Ok(())
    }

    /// Launches the `Large` (`128x128x16`) Persistent Stream-K kernel explicitly (for `EpilogueKind::None`).
    ///
    /// Zeroes only the `<= num_ctas - 1` split boundary tiles via [`StreamKZeroSplitsKernel`]
    /// (or zeroes `C` directly when `K == 0`), then launches `min(sm_count * 2, total_work)`
    /// persistent CTAs per batch on `grid.x`.
    pub fn launch_with_stream_k(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &GemmF32LaunchArgs,
    ) -> Result<()> {
        if self.config.epilogue != EpilogueKind::None {
            return Err(CodegenError::InvalidLaunch(
                "Stream-K only supports EpilogueKind::None".into(),
            ));
        }
        let use_bk32 = self.large_bk32_streamk.is_some()
            && self.select_variant(args.m, args.n, args.k, args.batch) == GemmF32Variant::LargeBk32;
        let (sub, chunk_k, zero_kern) = match (
            if use_bk32 {
                self.large_bk32_streamk.as_ref()
            } else {
                self.large_streamk.as_ref()
            },
            self.streamk_zero.as_ref(),
        ) {
            (Some(s), Some(z)) => (s, if use_bk32 { 32 } else { self.config.bk }, z),
            _ => {
                return Err(CodegenError::InvalidLaunch(
                    "Stream-K kernel not compiled for this GemmF32Config".into(),
                ));
            }
        };
        if args.batch == 0 || args.m == 0 || args.n == 0 {
            return Ok(());
        }

        let mat_a_bytes = (args.m as usize) * (args.k as usize) * 4;
        let mat_b_bytes = (args.k as usize) * (args.n as usize) * 4;
        let mat_c_bytes = (args.m as usize) * (args.n as usize) * 4;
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

        if args.k == 0 {
            return memset_c_for_atomic_splitk(
                arena,
                stream,
                args.c,
                args.batch,
                mat_c_bytes,
                args.batch_stride_c_bytes,
            );
        }

        let mut ptr_a = arena.device_ptr(args.a)?;
        let mut ptr_b = arena.device_ptr(args.b)?;
        let mut ptr_c = arena.device_ptr(args.c)?;
        let mut m = args.m;
        let mut n = args.n;
        let mut k = args.k;
        let mut bs_a = args.batch_stride_a_bytes;
        let mut bs_b = args.batch_stride_b_bytes;
        let mut bs_c = args.batch_stride_c_bytes;
        let block = [sub.num_threads, 1, 1];

        let mut launch_plan = |plan: StreamKPlan| -> Result<()> {
            if plan.has_split_tiles {
                zero_kern.launch(
                    stream,
                    ptr_c,
                    args.m,
                    args.n,
                    args.batch,
                    args.batch_stride_c_bytes,
                    plan,
                )?;
            }
            let mut dp_tiles = plan.dp_tiles;
            let mut tile_offset = plan.tile_offset;
            let mut k_chunks = plan.k_chunks;
            let mut total_work = plan.sk_total_work;
            let grid = [plan.num_ctas, 1, args.batch];
            let mut params: [*mut c_void; 13] = [
                (&mut ptr_a as *mut u64).cast(),
                (&mut ptr_b as *mut u64).cast(),
                (&mut ptr_c as *mut u64).cast(),
                (&mut m as *mut u32).cast(),
                (&mut n as *mut u32).cast(),
                (&mut k as *mut u32).cast(),
                (&mut bs_a as *mut u64).cast(),
                (&mut bs_b as *mut u64).cast(),
                (&mut bs_c as *mut u64).cast(),
                (&mut dp_tiles as *mut u32).cast(),
                (&mut tile_offset as *mut u32).cast(),
                (&mut k_chunks as *mut u32).cast(),
                (&mut total_work as *mut u32).cast(),
            ];
            unsafe {
                sub.kernel.launch(stream, grid, block, 0, &mut params)?;
            }
            Ok(())
        };

        let plan = StreamKPlan::compute(
            args.m,
            args.n,
            args.k,
            sub.bm,
            sub.bn,
            chunk_k,
            self.sm_count,
            2,
        )
        .ok_or_else(|| {
            CodegenError::InvalidLaunch("Stream-K total_work overflowed u32".into())
        })?;
        launch_plan(plan)
    }

    /// Launches the GEMM asynchronously with an explicit `split_k >= 1` factor and optional
    /// workspace (if `split_k > 1 && epilogue != None && splitk_workspace.is_none()`, cleanly
    /// falls back to `split_k == 1`).
    pub fn launch_with_split_k(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &GemmF32LaunchArgs,
        split_k: u32,
        splitk_workspace: Option<BufferSlice>,
    ) -> Result<()> {
        if split_k == 0 {
            return Err(CodegenError::InvalidLaunch(
                "split_k must be >= 1".into(),
            ));
        }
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

        let eff_split_k = if split_k > 1
            && (splitk_workspace.is_some() || self.config.epilogue == EpilogueKind::None)
        {
            split_k
        } else {
            1
        };

        let mut m = args.m;
        let mut n = args.n;
        let mut k = args.k;
        let mut bs_a = args.batch_stride_a_bytes;
        let mut bs_b = args.batch_stride_b_bytes;
        let mut bs_c = args.batch_stride_c_bytes;

        let variant = self.select_variant(args.m, args.n, args.k, args.batch);

        if eff_split_k > 1 {
            let sub = match variant {
                GemmF32Variant::Skinny16 => self.skinny16_sk.as_ref().unwrap_or(&self.large_sk),
                GemmF32Variant::Skinny32 => self.skinny32_sk.as_ref().unwrap_or(&self.large_sk),
                GemmF32Variant::LargeBk32 => self.large_bk32_sk.as_ref().unwrap_or(&self.large_sk),
                GemmF32Variant::Large => &self.large_sk,
            };
            let grid_z = args.batch.checked_mul(eff_split_k).ok_or_else(|| {
                CodegenError::InvalidLaunch("batch * split_k overflowed u32".into())
            })?;
            let grid = [args.n.div_ceil(sub.bn), args.m.div_ceil(sub.bm), grid_z];
            let block = [sub.num_threads, 1, 1];
            let mut sk_param = eff_split_k;

            if let Some(ws_slice) = splitk_workspace {
                let req_ws = splitk_workspace_bytes(args.batch, args.m, args.n, eff_split_k);
                if ws_slice.len < req_ws {
                    return Err(CodegenError::InvalidLaunch(format!(
                        "Split-K workspace too small: len {} < required {req_ws}",
                        ws_slice.len
                    )));
                }
                let mut ptr_ws = arena.device_ptr(ws_slice)?;
                let mut ws_slice_stride = (args.m as u64) * (args.n as u64) * 4;
                let mut use_atomic: u32 = 0;
                let mut tile_offset: u32 = 0;
                let mut params: [*mut c_void; 12] = [
                    (&mut ptr_a as *mut u64).cast(),
                    (&mut ptr_b as *mut u64).cast(),
                    (&mut ptr_ws as *mut u64).cast(),
                    (&mut m as *mut u32).cast(),
                    (&mut n as *mut u32).cast(),
                    (&mut k as *mut u32).cast(),
                    (&mut bs_a as *mut u64).cast(),
                    (&mut bs_b as *mut u64).cast(),
                    (&mut ws_slice_stride as *mut u64).cast(),
                    (&mut sk_param as *mut u32).cast(),
                    (&mut use_atomic as *mut u32).cast(),
                    (&mut tile_offset as *mut u32).cast(),
                ];
                unsafe {
                    sub.kernel.launch(stream, grid, block, 0, &mut params)?;
                }
                self.splitk_reduce.launch(
                    stream,
                    ptr_ws,
                    ptr_c,
                    ptr_bias,
                    args.batch,
                    args.m,
                    args.n,
                    eff_split_k,
                    args.batch_stride_c_bytes,
                )?;
            } else {
                debug_assert_eq!(self.config.epilogue, EpilogueKind::None);
                memset_c_for_atomic_splitk(
                    arena,
                    stream,
                    args.c,
                    args.batch,
                    mat_c_bytes,
                    args.batch_stride_c_bytes,
                )?;
                let mut use_atomic: u32 = 1;
                let mut tile_offset: u32 = 0;
                let mut params: [*mut c_void; 12] = [
                    (&mut ptr_a as *mut u64).cast(),
                    (&mut ptr_b as *mut u64).cast(),
                    (&mut ptr_c as *mut u64).cast(),
                    (&mut m as *mut u32).cast(),
                    (&mut n as *mut u32).cast(),
                    (&mut k as *mut u32).cast(),
                    (&mut bs_a as *mut u64).cast(),
                    (&mut bs_b as *mut u64).cast(),
                    (&mut bs_c as *mut u64).cast(),
                    (&mut sk_param as *mut u32).cast(),
                    (&mut use_atomic as *mut u32).cast(),
                    (&mut tile_offset as *mut u32).cast(),
                ];
                unsafe {
                    sub.kernel.launch(stream, grid, block, 0, &mut params)?;
                }
            }
            return Ok(());
        }

        let (target_kernel, grid, block) = match variant {
            GemmF32Variant::Skinny16 => {
                let sub = self.skinny16.as_ref().expect("skinny16 compiled");
                (
                    &sub.kernel,
                    [args.n.div_ceil(sub.bn), args.m.div_ceil(sub.bm), args.batch],
                    [sub.num_threads, 1, 1],
                )
            }
            GemmF32Variant::Skinny32 => {
                let sub = self.skinny32.as_ref().expect("skinny32 compiled");
                (
                    &sub.kernel,
                    [args.n.div_ceil(sub.bn), args.m.div_ceil(sub.bm), args.batch],
                    [sub.num_threads, 1, 1],
                )
            }
            GemmF32Variant::LargeBk32 => {
                let sub = self.large_bk32.as_ref().expect("large_bk32 compiled");
                (
                    &sub.kernel,
                    [args.n.div_ceil(sub.bn), args.m.div_ceil(sub.bm), args.batch],
                    [sub.num_threads, 1, 1],
                )
            }
            GemmF32Variant::Large => {
                let (g, b) = self.launch_dims(args.m, args.n, args.batch);
                (&self.kernel, g, b)
            }
        };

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
                target_kernel.launch(stream, grid, block, 0, &mut params)?;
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
                target_kernel.launch(stream, grid, block, 0, &mut params)?;
            }
        }

        Ok(())
    }
}

fn compile_sub_kernel(
    ctx: &DeviceContext,
    cfg: GemmF32Config,
    single_buf_smem: bool,
    split_stage_bk32: bool,
    split_k: bool,
    stream_k: bool,
) -> Result<CompiledSubKernel> {
    let ptx =
        emit_gemm_f32_ptx_impl(&cfg, single_buf_smem, split_stage_bk32, split_k, stream_k)?;
    let module = PtxModule::load(ctx, &ptx, cfg.max_registers)?;
    let name = cfg.kernel_name_with_mode(single_buf_smem, split_stage_bk32, split_k, stream_k);
    let kernel = module.kernel(&name)?;
    let base_smem = if single_buf_smem {
        cfg.as_stage_bytes() + cfg.bs_stage_bytes()
    } else if split_stage_bk32 {
        cfg.split_stage_bk32_smem_bytes()
    } else {
        cfg.smem_bytes()
    };
    let smem_bytes = if stream_k {
        base_smem + STREAMK_SMEM_TAIL_BYTES
    } else {
        base_smem
    };
    Ok(CompiledSubKernel {
        kernel,
        num_threads: cfg.num_threads(),
        smem_bytes,
        bm: cfg.bm,
        bn: cfg.bn,
    })
}

/// Emits complete PTX `.version 7.8` source for `gemm_f32` according to `config`.
pub fn emit_gemm_f32_ptx(config: &GemmF32Config) -> Result<String> {
    emit_gemm_f32_ptx_impl(config, false, false, false, false)
}

fn emit_gemm_f32_ptx_impl(
    config: &GemmF32Config,
    single_buf_smem: bool,
    split_stage_bk32: bool,
    split_k: bool,
    stream_k: bool,
) -> Result<String> {
    debug_assert!(!(split_k && stream_k));
    debug_assert!(!split_stage_bk32 || (config.uses_warp_tile() && config.bk == 16 && config.transpose_rhs && !single_buf_smem));
    if !single_buf_smem {
        config.validate()?;
    }

    let bm = config.bm;
    let bn = config.bn;
    let bk = config.bk;
    let chunk_k = if split_stage_bk32 { 32 } else { bk };
    let tm = config.tm;
    let tn = config.tn;
    let num_threads = config.num_threads();
    let as_stage_bytes = config.as_stage_bytes();
    let stage_bytes = as_stage_bytes + config.bs_stage_bytes();
    let base_smem_bytes = if single_buf_smem {
        stage_bytes
    } else if split_stage_bk32 {
        config.split_stage_bk32_smem_bytes()
    } else {
        config.smem_bytes()
    };
    let smem_tail_off = base_smem_bytes;
    let total_smem_bytes = if stream_k {
        smem_tail_off + STREAMK_SMEM_TAIL_BYTES
    } else {
        base_smem_bytes
    };

    let total_a_vec4 = (bm * bk) / 4;
    let total_b_vec4 = (bn * bk) / 4;
    let a_steps = total_a_vec4.div_ceil(num_threads);
    let b_steps = total_b_vec4.div_ceil(num_threads);

    let use_warp_tile = config.uses_warp_tile();
    let can_fast_path = config.supports_fast_path();
    let has_bias = !split_k && !stream_k && config.epilogue.has_bias();
    let kernel_name =
        config.kernel_name_with_mode(single_buf_smem, split_stage_bk32, split_k, stream_k);

    let mut out = String::with_capacity(96 * 1024);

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
    if split_k {
        writeln!(out, "    .param .u64 param_bs_c,").unwrap();
        writeln!(out, "    .param .u32 param_split_k,").unwrap();
        writeln!(out, "    .param .u32 param_use_atomic,").unwrap();
        writeln!(out, "    .param .u32 param_tile_offset").unwrap();
    } else if stream_k {
        writeln!(out, "    .param .u64 param_bs_c,").unwrap();
        writeln!(out, "    .param .u32 param_dp_tiles,").unwrap();
        writeln!(out, "    .param .u32 param_tile_offset,").unwrap();
        writeln!(out, "    .param .u32 param_k_chunks,").unwrap();
        writeln!(out, "    .param .u32 param_total_work").unwrap();
    } else {
        writeln!(out, "    .param .u64 param_bs_c").unwrap();
    }
    writeln!(out, ")").unwrap();
    writeln!(out, ".maxntid {num_threads}, 1, 1").unwrap();
    if split_stage_bk32 {
        writeln!(out, ".minnctapersm 2").unwrap();
    }
    writeln!(out, "{{").unwrap();

    // Shared memory declaration (128B-aligned for XOR bank-conflict-free swizzle, plus +64B tail for Stream-K)
    writeln!(out, "    .shared .align 128 .b8 smem[{total_smem_bytes}];").unwrap();

    // Register declarations
    writeln!(
        out,
        "    .reg .pred %p_a_vec, %p_b_vec, %p_has_next, %p0, %p1, %p_ep0;"
    )
    .unwrap();
    if split_stage_bk32 {
        // SplitStageBk32 derives sub-tile parity directly from (%r_kt_rem & 1) == 0 (0 extra predicates!)
    }
    if split_k || stream_k {
        writeln!(out, "    .reg .pred %p_atomic;").unwrap();
    }
    if can_fast_path {
        let a_pred_count = if config.transpose_lhs { 1 } else { a_steps };
        let b_pred_count = if split_stage_bk32 {
            4
        } else if config.transpose_rhs {
            b_steps
        } else {
            1
        };
        for s in 0..a_pred_count {
            writeln!(out, "    .reg .pred %p_a_{s};").unwrap();
        }
        for s in 0..b_pred_count {
            writeln!(out, "    .reg .pred %p_b_{s};").unwrap();
        }
    }

    writeln!(
        out,
        "    .reg .u32 %r_m, %r_n, %r_k, %r_tid, %r_bx, %r_by, %r_bz, %r_bm, %r_bn;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_t0, %r_t1, %r_t2, %r_t3, %r_t4, %r_t5;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_row, %r_col, %r_col_c, %r_kbase, %r_kt_rem, %r_kk;"
    )
    .unwrap();
    if split_k || stream_k {
        writeln!(out, "    .reg .u32 %r_kstart, %r_kend;").unwrap();
    }
    writeln!(
        out,
        "    .reg .u32 %r_smem_base, %r_rd_a, %r_rd_b, %r_wr_a, %r_wr_b, %r_cur_a, %r_cur_b, %r_sw_addr;"
    )
    .unwrap();
    writeln!(out, "    .reg .s32 %r_stage_delta;").unwrap();
    if use_warp_tile {
        writeln!(out, "    .reg .u32 %r_wm, %r_wn, %r_lm, %r_ln;").unwrap();
    } else {
        writeln!(out, "    .reg .u32 %r_tx, %r_ty;").unwrap();
    }

    writeln!(
        out,
        "    .reg .u64 %rd_a, %rd_b, %rd_c, %rd_bs, %rd_bz, %rd_ga, %rd_gb;"
    )
    .unwrap();
    if has_bias {
        writeln!(out, "    .reg .u64 %rd_bias;").unwrap();
    }
    writeln!(
        out,
        "    .reg .u64 %rd_addr, %rd_elem, %rd_tmp, %rd_row_base;"
    )
    .unwrap();

    // Prefetch staging registers for A and B
    for s in 0..a_steps {
        writeln!(
            out,
            "    .reg .f32 %fpa_{s}_0, %fpa_{s}_1, %fpa_{s}_2, %fpa_{s}_3;"
        )
        .unwrap();
    }
    let b_reg_slots = if split_stage_bk32 { 4 } else { b_steps };
    for s in 0..b_reg_slots {
        writeln!(
            out,
            "    .reg .f32 %fpb_{s}_0, %fpb_{s}_1, %fpb_{s}_2, %fpb_{s}_3;"
        )
        .unwrap();
    }

    // Fragment registers: half-pingpong fragA[8] for SplitStageBk32 (-8r), double-buffered in
    // standard fast path, single-buffered in generic fallback.
    let frag_a_count = if can_fast_path && !split_stage_bk32 {
        2 * tm
    } else {
        tm
    };
    let frag_b_count = if can_fast_path { 2 * tn } else { tn };
    writeln!(out, "    .reg .f32 %fa<{frag_a_count}>;").unwrap();
    writeln!(out, "    .reg .f32 %fb<{frag_b_count}>;").unwrap();

    // Accumulators
    let acc_count = tm * tn;
    writeln!(out, "    .reg .f32 %fc<{acc_count}>;").unwrap();

    // Epilogue scratch registers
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

    if stream_k {
        emit_streamk_loop_header(&mut out, bm, bn, chunk_k, acc_count, smem_tail_off);
    } else {
        // === ZERO ACCUMULATORS & CHECK K == 0 ===
        writeln!(out, "\n    // Zero accumulators").unwrap();
        for idx in 0..acc_count {
            writeln!(out, "    mov.f32 %fc{idx}, 0f00000000;").unwrap();
        }
        writeln!(out, "\n    ld.param.u32 %r_k, [param_k];").unwrap();
        if split_k {
            writeln!(out, "    setp.eq.u32 %p0, %r_k, 0;").unwrap();
            writeln!(out, "    @%p0 bra SK_EMPTY_SLICE;").unwrap();
            writeln!(out, "    mov.u32 %r_t0, %ctaid.z;").unwrap();
            writeln!(out, "    ld.param.u32 %r_t1, [param_split_k];").unwrap();
            writeln!(out, "    rem.u32 %r_t5, %r_t0, %r_t1;").unwrap();
            emit_splitk_chunk_bounds(
                &mut out,
                "%r_k",
                "%r_t1",
                "%r_t5",
                chunk_k,
                "%r_kstart",
                "%r_kend",
                "%r_t0",
                "%r_t2",
                "%r_t3",
                "%r_t4",
                "%p0",
            );
            writeln!(out, "    setp.lt.u32 %p0, %r_kstart, %r_kend;").unwrap();
            writeln!(out, "    @%p0 bra SK_NONEMPTY;").unwrap();
            writeln!(out, "SK_EMPTY_SLICE:").unwrap();
            writeln!(out, "    ld.param.u32 %r_t0, [param_use_atomic];").unwrap();
            writeln!(out, "    setp.ne.u32 %p_atomic, %r_t0, 0;").unwrap();
            writeln!(out, "    @%p_atomic bra SK_EARLY_RET;").unwrap();
            writeln!(out, "    bra EPILOGUE;").unwrap();
            writeln!(out, "SK_NONEMPTY:").unwrap();
        } else {
            writeln!(out, "    setp.eq.u32 %p0, %r_k, 0;").unwrap();
            writeln!(out, "    @%p0 bra EPILOGUE;").unwrap();
        }
    }

    // === FAST PIPELINED PATH (aligned full K-tiles) ===
    if split_stage_bk32 {
        emit_split_stage_bk32_fast_path(
            &mut out,
            config,
            split_k,
            stream_k,
            smem_tail_off,
        );
    } else if can_fast_path {
        emit_fast_path(
            &mut out,
            config,
            a_steps,
            b_steps,
            stage_bytes,
            single_buf_smem,
            split_k,
            stream_k,
            smem_tail_off,
        );
    } else if split_k || stream_k {
        writeln!(out, "    mov.u32 %r_kbase, %r_kstart;").unwrap();
        writeln!(out, "    bra FALLBACK_ENTRY;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_kbase, 0;").unwrap();
        writeln!(out, "    bra FALLBACK_ENTRY;").unwrap();
    }

    // === GENERAL / TAIL / UNALIGNED FALLBACK PATH ===
    emit_fallback_path(
        &mut out,
        config,
        a_steps,
        b_steps,
        chunk_k,
        split_k,
        stream_k,
        smem_tail_off,
    );

    // === EPILOGUE ===
    emit_epilogue(&mut out, config, split_k, stream_k, smem_tail_off);

    if split_k || stream_k {
        writeln!(out, "SK_EARLY_RET:").unwrap();
    }
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();

    Ok(out)
}

/// Emits 2D L2 CTA tile swizzling (`GROUP_M = 8` super-tile snake order) into `%r_bm` and `%r_bn`.
///
/// Derives `grid_n = ceil(%r_n / bn)` and `grid_m = ceil(%r_m / bm)` from `%r_m`/`%r_n` so both
/// standard 2D launches (`grid = [grid_n, grid_m, batch]`) and 1D-swizzled Split-DP Launch 1
/// (`grid = [dp_tiles, 1, batch]`) map `tile_id = ctaid.y * grid_n + ctaid.x` identically to
/// [`crate::splitk::emit_tile_id_swizzle`].
fn emit_cta_swizzle(out: &mut String, bm: u32, bn: u32, split_k: bool) {
    writeln!(out, "    // 2D L2 CTA swizzle (GROUP_M = {SWIZZLE_GROUP_M})").unwrap();
    writeln!(out, "    add.u32 %r_t0, %r_n, {};", bn - 1).unwrap();
    if bn.is_power_of_two() {
        writeln!(out, "    shr.u32 %r_t0, %r_t0, {};", bn.trailing_zeros()).unwrap();
    } else {
        writeln!(out, "    div.u32 %r_t0, %r_t0, {bn};").unwrap();
    }
    writeln!(out, "    add.u32 %r_t1, %r_m, {};", bm - 1).unwrap();
    if bm.is_power_of_two() {
        writeln!(out, "    shr.u32 %r_t1, %r_t1, {};", bm.trailing_zeros()).unwrap();
    } else {
        writeln!(out, "    div.u32 %r_t1, %r_t1, {bm};").unwrap();
    }
    writeln!(out, "    mov.u32 %r_bx, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_by, %ctaid.y;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_t2, %r_by, %r_t0, %r_bx;").unwrap(); // pid
    if split_k {
        writeln!(out, "    ld.param.u32 %r_t3, [param_tile_offset];").unwrap();
        writeln!(out, "    add.u32 %r_t2, %r_t2, %r_t3;").unwrap();
    }
    writeln!(
        out,
        "    shl.b32 %r_t3, %r_t0, {};",
        SWIZZLE_GROUP_M.trailing_zeros()
    )
    .unwrap(); // num_pid_in_group = GROUP_M * grid_n
    writeln!(out, "    div.u32 %r_t4, %r_t2, %r_t3;").unwrap(); // group_id
    writeln!(out, "    rem.u32 %r_t5, %r_t2, %r_t3;").unwrap(); // rem_in_group
    writeln!(
        out,
        "    shl.b32 %r_t2, %r_t4, {};",
        SWIZZLE_GROUP_M.trailing_zeros()
    )
    .unwrap(); // first_pid_m
    writeln!(out, "    sub.u32 %r_t3, %r_t1, %r_t2;").unwrap(); // rem_m
    writeln!(out, "    min.u32 %r_t3, %r_t3, {SWIZZLE_GROUP_M};").unwrap(); // group_size_m
    writeln!(out, "    rem.u32 %r_by, %r_t5, %r_t3;").unwrap();
    writeln!(out, "    add.u32 %r_by, %r_t2, %r_by;").unwrap(); // cta_m
    writeln!(out, "    div.u32 %r_bx, %r_t5, %r_t3;").unwrap(); // cta_n
    // Serpentine flip on odd groups for L2 B-tile reuse across super-tile rows
    writeln!(out, "    and.b32 %r_t4, %r_t4, 1;").unwrap();
    writeln!(out, "    setp.ne.u32 %p0, %r_t4, 0;").unwrap();
    writeln!(out, "    sub.u32 %r_t1, %r_t0, 1;").unwrap();
    writeln!(out, "    sub.u32 %r_t1, %r_t1, %r_bx;").unwrap();
    writeln!(out, "    selp.u32 %r_bx, %r_t1, %r_bx, %p0;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_bm, %r_by, {bm};").unwrap();
    writeln!(out, "    mul.lo.u32 %r_bn, %r_bx, {bn};").unwrap();
}

/// Emits thread-level read coordinates inside the block tile (`4x2` warp tile or generic `tx/ty`).
fn emit_thread_tile_coords(out: &mut String, config: &GemmF32Config) {
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    if config.uses_warp_tile() {
        // 8 warps arranged 4x2 (4 along M, 2 along N); 32 lanes arranged 4x8 (4 along M, 8 along N)
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 5;").unwrap(); // warp_id (0..7)
        writeln!(out, "    and.b32 %r_t1, %r_tid, 31;").unwrap(); // lane_id (0..31)
        writeln!(out, "    shr.u32 %r_wm, %r_t0, 1;").unwrap(); // warp_m (0..3)
        writeln!(out, "    and.b32 %r_wn, %r_t0, 1;").unwrap(); // warp_n (0..1)
        writeln!(out, "    shr.u32 %r_lm, %r_t1, 3;").unwrap(); // lane_m (0..3)
        writeln!(out, "    and.b32 %r_ln, %r_t1, 7;").unwrap(); // lane_n (0..7)
    } else {
        let threads_n = config.threads_n();
        emit_div_rem(out, "%r_tid", threads_n, "%r_ty", "%r_tx");
    }
}

/// Computes stage-0 32-bit SMEM base and per-thread `%r_rd_a`, `%r_rd_b` read addresses.
fn emit_smem_read_ptrs(out: &mut String, config: &GemmF32Config) {
    let as_stage_bytes = config.as_stage_bytes();
    writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_smem_base, %rd_tmp;").unwrap();
    if config.uses_warp_tile() {
        // ar_off = (warp_m * 32 + lane_m * 4) * 4 = warp_m * 128 + lane_m * 16
        writeln!(out, "    shl.b32 %r_t0, %r_wm, 7;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_lm, 4;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t1;").unwrap();
        writeln!(out, "    add.u32 %r_rd_a, %r_smem_base, %r_t0;").unwrap();

        // br_off = as_stage_bytes + (warp_n * 64 + lane_n * 4) * 4 = as_stage_bytes + warp_n * 256 + lane_n * 16
        writeln!(out, "    shl.b32 %r_t0, %r_wn, 8;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_ln, 4;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t1;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, {as_stage_bytes};").unwrap();
        writeln!(out, "    add.u32 %r_rd_b, %r_smem_base, %r_t0;").unwrap();
    } else {
        let tm = config.tm;
        let tn = config.tn;
        let b_read_mul = if tn.is_multiple_of(4) { 16 } else { tn * 4 };
        writeln!(out, "    mul.lo.u32 %r_t0, %r_ty, {};", tm * 4).unwrap();
        writeln!(out, "    add.u32 %r_rd_a, %r_smem_base, %r_t0;").unwrap();
        writeln!(out, "    mul.lo.u32 %r_t0, %r_tx, {b_read_mul};").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, {as_stage_bytes};").unwrap();
        writeln!(out, "    add.u32 %r_rd_b, %r_smem_base, %r_t0;").unwrap();
    }
}

/// Emits the 3-Stage `Bs` Ring-Buffer `SplitStageBk32` fast K-loop for NT/TT `128x128`:
/// - SMEM layout (128B-aligned, `42,240 B` + `64 B` Stream-K tail = `42,304 B <= 48 KB`, 2 CTAs/SM):
///   - `As[0..2]`: 2 stages x `8,448 B` (`0..16,896`)
///   - `Bs[0..3]`: 3 stages x `8,448 B` (`16,896..42,240`), ring-buffered (`rd = (rd+1)%3`, `wr = (wr+2)%3`)
/// - `B` load: `4x ld.global.cs.v4.f32` (`128 B/row`, `vpr=8`) with `row = (tid>>5)*16 + ((tid>>3)&3) + s*4`
///   (16 warp-contiguous rows = 1 TLB page/warp), issued immediately at top of Sub-tile 0 (0 STS ahead ->
///   full ~2048-FMA latency hiding!).
/// - All 256 threads commit `B` in parallel (`k_vec < 4` -> `Bs[wr]`, `k_vec >= 4` -> `Bs[(wr+1)%3]`) via
///   16 `st.shared.f32` interleaved across `k=14..15` of Sub-tile 1 (eliminates `%p_hi_k` & Sub-tile 0 `B`-STS).
/// - Zero-bank-conflict SMEM swizzle (1.0x conflict-free on ALL writes & `LDS.128` reads):
///   - `As`: `m ^ 8` for `k >= 8` (undone via single `xor.b32 %r_cur_a, 32` at `k=8`).
///   - `Bs`: `n ^ ((k_vec & 6) << 1)` (`^0` for `k_vec 0..1`, `^4` for `2..3`, `^8` for `4..5`, `^12` for `6..7`),
///     undone via `xor.b32 %r_cur_b, 16` at `k=8` and `xor.b32 %r_cur_b, 48` on sub-tile flip.
#[allow(clippy::too_many_arguments)]
fn emit_split_stage_bk32_fast_path(
    out: &mut String,
    config: &GemmF32Config,
    split_k: bool,
    stream_k: bool,
    smem_tail_off: u32,
) {
    let bm = config.bm;
    let bn = config.bn;
    let as_stride = config.as_stride();
    let bs_stride = config.bs_stride();
    let as_stage_bytes = config.as_stage_bytes(); // 8,448 B (multiple of 128 B)
    let bs_stage_bytes = config.bs_stage_bytes(); // 8,448 B (multiple of 128 B)
    let bs_base_off = 2 * as_stage_bytes; // 16,896 B
    let bs_ring_bytes = 3 * bs_stage_bytes; // 25,344 B
    let bs_end_off = bs_base_off + bs_ring_bytes; // 42,240 B
    let use_k_slice = split_k || stream_k;

    writeln!(
        out,
        "\n    // === 3-Stage Bs SplitStageBk32 fast path setup & alignment check ==="
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [param_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_b, [param_b];").unwrap();
    writeln!(out, "    ld.param.u32 %r_m, [param_m];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    if split_k {
        writeln!(out, "    mov.u32 %r_t0, %ctaid.z;").unwrap();
        writeln!(out, "    ld.param.u32 %r_t1, [param_split_k];").unwrap();
        writeln!(out, "    div.u32 %r_bz, %r_t0, %r_t1;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    }
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs, [param_bs_a];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_a, %rd_bz, %rd_bs, %rd_a;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs, [param_bs_b];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_b, %rd_bz, %rd_bs, %rd_b;").unwrap();

    // Check 16B pointer alignment, ld % 4 == 0, and klen >= 32
    let ld_a_reg = if config.transpose_lhs { "%r_m" } else { "%r_k" };
    writeln!(out, "    and.b64 %rd_tmp, %rd_a, 15;").unwrap();
    writeln!(out, "    setp.eq.u64 %p_a_vec, %rd_tmp, 0;").unwrap();
    writeln!(out, "    and.b32 %r_t0, {ld_a_reg}, 3;").unwrap();
    writeln!(out, "    setp.eq.and.u32 %p_a_vec, %r_t0, 0, %p_a_vec;").unwrap();

    writeln!(out, "    and.b64 %rd_tmp, %rd_b, 15;").unwrap();
    writeln!(out, "    setp.eq.u64 %p_b_vec, %rd_tmp, 0;").unwrap();
    writeln!(out, "    and.b32 %r_t0, %r_k, 3;").unwrap();
    writeln!(out, "    setp.eq.and.u32 %p_b_vec, %r_t0, 0, %p_b_vec;").unwrap();

    if use_k_slice {
        writeln!(out, "    sub.u32 %r_t1, %r_kend, %r_kstart;").unwrap();
        writeln!(out, "    setp.ge.and.u32 %p0, %r_t1, 32, %p_a_vec;").unwrap();
    } else {
        writeln!(out, "    setp.ge.and.u32 %p0, %r_k, 32, %p_a_vec;").unwrap();
    }
    writeln!(out, "    and.pred %p0, %p0, %p_b_vec;").unwrap();
    writeln!(out, "    @%p0 bra FAST_ENTER;").unwrap();
    if use_k_slice {
        writeln!(out, "    mov.u32 %r_kbase, %r_kstart;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_kbase, 0;").unwrap();
    }
    writeln!(out, "    bra FALLBACK_ENTRY;").unwrap();

    writeln!(out, "\nFAST_ENTER:").unwrap();
    if stream_k {
        writeln!(
            out,
            "    ld.shared.u32 %r_bm, [smem + {}];",
            smem_tail_off + 12
        )
        .unwrap();
        writeln!(
            out,
            "    ld.shared.u32 %r_bn, [smem + {}];",
            smem_tail_off + 16
        )
        .unwrap();
    } else {
        emit_cta_swizzle(out, bm, bn, split_k);
    }
    emit_thread_tile_coords(out, config);

    // Stage-0 SMEM base and per-thread read addresses in %r_cur_a (As[0]) and %r_cur_b (Bs[0])
    writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_smem_base, %rd_tmp;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_wm, 7;").unwrap();
    writeln!(out, "    shl.b32 %r_t1, %r_lm, 4;").unwrap();
    writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t1;").unwrap();
    writeln!(out, "    add.u32 %r_cur_a, %r_smem_base, %r_t0;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_wn, 8;").unwrap();
    writeln!(out, "    shl.b32 %r_t1, %r_ln, 4;").unwrap();
    writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t1;").unwrap();
    writeln!(out, "    add.u32 %r_t0, %r_t0, {bs_base_off};").unwrap();
    writeln!(out, "    add.u32 %r_cur_b, %r_smem_base, %r_t0;").unwrap();

    // Setup A (BK=16, 2x v4.f32/thread) with zero-bank-conflict m ^ 8 swizzle for k >= 8
    if !config.transpose_lhs {
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 2;").unwrap(); // row0_local (0..63)
        writeln!(out, "    and.b32 %r_t1, %r_tid, 3;").unwrap(); // k_vec (0..3)
        writeln!(out, "    and.b32 %r_t3, %r_t1, 2;").unwrap();
        writeln!(out, "    shl.b32 %r_t3, %r_t3, 2;").unwrap(); // 8 iff k_vec >= 2 else 0
        writeln!(out, "    xor.b32 %r_t3, %r_t0, %r_t3;").unwrap(); // m_swiz = row0_local ^ (k>=8 ? 8 : 0)
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap(); // k_local (0,4,8,12)
        writeln!(out, "    mad.lo.u32 %r_t2, %r_t1, {as_stride}, %r_t3;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    add.u32 %r_wr_a, %r_smem_base, %r_t2;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_bm, %r_t0;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_a_0, %r_t0, %r_m;").unwrap();
        writeln!(out, "    add.u32 %r_t2, %r_t0, 64;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_a_1, %r_t2, %r_m;").unwrap();
        if use_k_slice {
            writeln!(out, "    add.u32 %r_t1, %r_t1, %r_kstart;").unwrap();
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_k, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_ga, %rd_a, %rd_elem;").unwrap();
    } else {
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 5;").unwrap(); // k0_local (0..7)
        writeln!(out, "    and.b32 %r_t1, %r_tid, 31;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap(); // m_local (0..124)
        writeln!(out, "    mad.lo.u32 %r_t2, %r_t0, {as_stride}, %r_t1;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    add.u32 %r_wr_a, %r_smem_base, %r_t2;").unwrap();
        writeln!(out, "    add.u32 %r_t1, %r_bm, %r_t1;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_a_0, %r_t1, %r_m;").unwrap();
        if use_k_slice {
            writeln!(out, "    add.u32 %r_t0, %r_t0, %r_kstart;").unwrap();
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_m, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_ga, %rd_a, %rd_elem;").unwrap();
    }

    // Setup B (BK=32, vpr=8 -> 128B/row coalesced, 4x v4.f32/thread):
    //   warp = tid >> 5 (0..7), r0 = (tid >> 3) & 3 (0..3), k_vec = tid & 7 (0..7)
    //   row_s = warp * 16 + r0 + s * 4 (16 warp-contiguous rows = 1 TLB page/warp!)
    //   mask = (k_vec & 6) << 1 (0, 4, 8, 12) -> 1.0x bank-conflict-free across all 32 lanes & all 3 ring stages!
    //   k_vec < 4 writes Bs[0] (+16,896), k_vec >= 4 writes Bs[1] (+25,344)
    writeln!(out, "    shr.u32 %r_t0, %r_tid, 5;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_t0, 4;").unwrap(); // warp * 16
    writeln!(out, "    shr.u32 %r_t2, %r_tid, 3;").unwrap();
    writeln!(out, "    and.b32 %r_t2, %r_t2, 3;").unwrap(); // r0 (0..3)
    writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t2;").unwrap(); // row0_local = warp * 16 + r0
    writeln!(out, "    and.b32 %r_t1, %r_tid, 7;").unwrap(); // k_vec (0..7)
    writeln!(out, "    and.b32 %r_t3, %r_t1, 6;").unwrap();
    writeln!(out, "    shl.b32 %r_t3, %r_t3, 1;").unwrap(); // mask = (k_vec & 6) << 1 (0,4,8,12)
    writeln!(out, "    xor.b32 %r_t3, %r_t0, %r_t3;").unwrap(); // swizzled col for s=0
    writeln!(out, "    and.b32 %r_t2, %r_t1, 3;").unwrap();
    writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap(); // k_in_stage (0,4,8,12)
    writeln!(out, "    mad.lo.u32 %r_t3, %r_t2, {bs_stride}, %r_t3;").unwrap();
    writeln!(out, "    shl.b32 %r_t3, %r_t3, 2;").unwrap();
    // Initial Bs stage offset: Bs[0] for k_vec < 4, Bs[1] for k_vec >= 4
    writeln!(out, "    setp.ge.u32 %p0, %r_t1, 4;").unwrap();
    writeln!(
        out,
        "    selp.u32 %r_t4, {}, {bs_base_off}, %p0;",
        bs_base_off + bs_stage_bytes
    )
    .unwrap();
    writeln!(out, "    add.u32 %r_t3, %r_t3, %r_t4;").unwrap();
    writeln!(out, "    add.u32 %r_wr_b, %r_smem_base, %r_t3;").unwrap();

    writeln!(out, "    add.u32 %r_t0, %r_bn, %r_t0;").unwrap(); // global row0
    for s in 0..4u32 {
        if s == 0 {
            writeln!(out, "    setp.lt.u32 %p_b_0, %r_t0, %r_n;").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_t2, %r_t0, {};", s * 4).unwrap();
            writeln!(out, "    setp.lt.u32 %p_b_{s}, %r_t2, %r_n;").unwrap();
        }
    }
    writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap(); // k_local (0,4,8,12,16,20,24,28)
    if use_k_slice {
        writeln!(out, "    add.u32 %r_t1, %r_t1, %r_kstart;").unwrap();
    }
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_k, %rd_tmp;").unwrap();
    writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_gb, %rd_b, %rd_elem;").unwrap();

    // === FAST PROLOGUE: A[0..15] -> As[0], B[0..31] -> Bs[0] & Bs[1] in parallel ===
    writeln!(
        out,
        "\n    // SplitStageBk32 prologue: A[0..15]->As[0], B[0..31]->Bs[0..1]"
    )
    .unwrap();
    for s in 0..2u32 {
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %fpa_{s}_{c}, 0f00000000;").unwrap();
        }
    }
    for s in 0..4u32 {
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %fpb_{s}_{c}, 0f00000000;").unwrap();
        }
    }
    emit_split_stage_bk32_load_a(out, config);
    emit_split_stage_bk32_load_b(out, true);
    emit_split_stage_bk32_store_a(out, config, as_stride, None);
    emit_split_stage_bk32_store_b_all(out, bs_stride, None);
    // Advance wr_a -> As[1] (+8,448) and wr_b -> (wr+2)%3 (= -1 mod 3: Bs[0]->Bs[2], Bs[1]->Bs[0])
    writeln!(out, "    add.u32 %r_wr_a, %r_wr_a, {as_stage_bytes};").unwrap();
    writeln!(out, "    sub.u32 %r_t0, %r_wr_b, {bs_stage_bytes};").unwrap();
    writeln!(out, "    add.u32 %r_t1, %r_smem_base, {bs_base_off};").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_t0, %r_t1;").unwrap();
    writeln!(out, "    add.u32 %r_t1, %r_t0, {bs_ring_bytes};").unwrap();
    writeln!(out, "    selp.u32 %r_wr_b, %r_t1, %r_t0, %p0;").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    // Preload kk = 0 fragments from As[0] & Bs[0] into %fa0..3, %fb0..7
    emit_warp_lds_a(out, "%r_cur_a", 0, 0, 0, as_stride, None);
    emit_warp_lds_b(out, "%r_cur_b", 0, 0, 0, bs_stride, None);
    emit_warp_lds_b(out, "%r_cur_b", 0, 1, 0, bs_stride, None);

    // Remaining BK=16 sub-tiles after sub-tile 0: kt_rem = ((klen / 32) * 2) - 1
    // Parity: (kt_rem & 1) == 1 => Sub-tile 0 (even); (kt_rem & 1) == 0 => Sub-tile 1 (odd)
    if use_k_slice {
        writeln!(out, "    sub.u32 %r_t0, %r_kend, %r_kstart;").unwrap();
        writeln!(out, "    shr.u32 %r_kt_rem, %r_t0, 5;").unwrap();
    } else {
        writeln!(out, "    shr.u32 %r_kt_rem, %r_k, 5;").unwrap();
    }
    writeln!(out, "    shl.b32 %r_kt_rem, %r_kt_rem, 1;").unwrap();
    writeln!(out, "    sub.u32 %r_kt_rem, %r_kt_rem, 1;").unwrap();

    // === 3-STAGE Bs RING-BUFFER SPLIT-STAGE K-LOOP ===
    let inner_pairs = 7u32; // (16 / 2) - 1
    let rewind_a = inner_pairs * 2 * as_stride * 4; // 7,392 B
    let rewind_b = inner_pairs * 2 * bs_stride * 4; // 7,392 B

    writeln!(out, "\nFAST_K_LOOP:").unwrap();
    writeln!(out, "    setp.gt.u32 %p_has_next, %r_kt_rem, 0;").unwrap();
    writeln!(out, "    @!%p_has_next bra FAST_SKIP_PREFETCH;").unwrap();
    // Issue all 4x LDG.128 B immediately at top of Sub-tile 0 (kt_rem odd && kt_rem >= 2;
    // 0 STS ahead -> full ~2048-FMA latency hiding across Sub-tiles 0 & 1!)
    writeln!(out, "    and.b32 %r_t0, %r_kt_rem, 1;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_t0, 0;").unwrap();
    writeln!(out, "    @%p0 bra FAST_LOAD_A_ONLY;").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_kt_rem, 2;").unwrap();
    writeln!(out, "    @%p0 bra FAST_LOAD_A_ONLY;").unwrap();
    emit_split_stage_bk32_load_b(out, true);
    writeln!(out, "FAST_LOAD_A_ONLY:").unwrap();
    emit_split_stage_bk32_load_a(out, config);
    writeln!(out, "FAST_SKIP_PREFETCH:").unwrap();

    // Rolled-by-2 inner loop (k = 0..13, countdown 7->0) with single-instruction XOR swizzle flip at k = 8 (kk == 3)
    writeln!(out, "    mov.u32 %r_kk, {inner_pairs};").unwrap();
    writeln!(out, "FAST_INNER_PAIR:").unwrap();
    emit_warp_k_step_half_a(
        out,
        "%r_cur_a",
        "%r_cur_b",
        0,
        1,
        0,
        Some(1),
        as_stride,
        bs_stride,
    );
    emit_warp_k_step_half_a_odd_swiz(out, as_stride, bs_stride);
    writeln!(out, "    setp.ne.u32 %p0, %r_kk, 0;").unwrap();
    writeln!(out, "    @%p0 bra FAST_INNER_PAIR;").unwrap();

    // Final pair: k = 14 (preload k = 15) and k = 15 (commits B steps 0..3 + A steps 0..1 while %fb0..7 is dead!)
    // %p0 = %p_has_next && ((%r_kt_rem & 1) == 0) (true iff Sub-tile 1 commits B[next_bk32] -> Bs[wr] & Bs[(wr+1)%3])
    emit_warp_k_step_half_a(
        out,
        "%r_cur_a",
        "%r_cur_b",
        0,
        1,
        0,
        Some(1),
        as_stride,
        bs_stride,
    );
    writeln!(out, "    and.b32 %r_t0, %r_kt_rem, 1;").unwrap();
    writeln!(out, "    setp.eq.and.u32 %p0, %r_t0, 0, %p_has_next;").unwrap();
    emit_warp_k_step_half_a_k15_commit_ab(out, config, as_stride, bs_stride);

    // End of sub-tile: exit check, sync, rewind & advance As (mod 2) + Bs rd (+1 mod 3) + Bs wr (+2 mod 3)
    writeln!(out, "    @!%p_has_next bra FAST_LOOP_DONE;").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    // %p1 = ((%r_kt_rem & 1) == 0) (true iff we just finished Sub-tile 1)
    writeln!(out, "    and.b32 %r_t0, %r_kt_rem, 1;").unwrap();
    writeln!(out, "    setp.eq.u32 %p1, %r_t0, 0;").unwrap();
    let neg_as_stage = -(as_stage_bytes as i32);
    writeln!(
        out,
        "    selp.s32 %r_t0, {neg_as_stage}, {as_stage_bytes}, %p1;"
    )
    .unwrap();
    writeln!(out, "    sub.u32 %r_cur_a, %r_cur_a, {rewind_a};").unwrap();
    writeln!(out, "    xor.b32 %r_cur_a, %r_cur_a, 32;").unwrap();
    writeln!(out, "    add.s32 %r_cur_a, %r_cur_a, %r_t0;").unwrap();
    writeln!(out, "    sub.s32 %r_wr_a, %r_wr_a, %r_t0;").unwrap();

    // Rewind Bs, flip sub-tile swizzle (^ 48: 4^12=8, 12^12=0), advance rd = (rd + 1) % 3
    writeln!(out, "    sub.u32 %r_cur_b, %r_cur_b, {rewind_b};").unwrap();
    writeln!(out, "    xor.b32 %r_cur_b, %r_cur_b, 48;").unwrap();
    writeln!(out, "    add.u32 %r_cur_b, %r_cur_b, {bs_stage_bytes};").unwrap();
    writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_t0, %rd_tmp;").unwrap();
    writeln!(out, "    add.u32 %r_t1, %r_t0, {bs_end_off};").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_cur_b, %r_t1;").unwrap();
    writeln!(out, "    sub.u32 %r_t1, %r_cur_b, {bs_ring_bytes};").unwrap();
    writeln!(out, "    selp.u32 %r_cur_b, %r_t1, %r_cur_b, %p0;").unwrap();

    // Advance wr_b = (wr_b + 2) % 3 (= -1 mod 3) ONLY when %p1 (Sub-tile 1 just committed B)
    writeln!(out, "    add.u32 %r_t1, %r_t0, {bs_base_off};").unwrap();
    writeln!(out, "    sub.u32 %r_t0, %r_wr_b, {bs_stage_bytes};").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_t0, %r_t1;").unwrap();
    writeln!(out, "    add.u32 %r_t1, %r_t0, {bs_ring_bytes};").unwrap();
    writeln!(out, "    selp.u32 %r_t0, %r_t1, %r_t0, %p0;").unwrap();
    writeln!(out, "    selp.u32 %r_wr_b, %r_t0, %r_wr_b, %p1;").unwrap();

    emit_warp_lds_a(out, "%r_cur_a", 0, 0, 0, as_stride, None);
    emit_warp_lds_b(out, "%r_cur_b", 0, 0, 0, bs_stride, None);
    emit_warp_lds_b(out, "%r_cur_b", 0, 1, 0, bs_stride, None);

    writeln!(out, "    sub.u32 %r_kt_rem, %r_kt_rem, 1;").unwrap();
    writeln!(out, "    bra FAST_K_LOOP;").unwrap();

    // Check if klen % 32 != 0 requires 1..2 tail BK=16 tiles in fallback
    writeln!(out, "\nFAST_LOOP_DONE:").unwrap();
    if stream_k {
        writeln!(
            out,
            "    ld.shared.u32 %r_kstart, [smem + {}];",
            smem_tail_off + 20
        )
        .unwrap();
        writeln!(
            out,
            "    ld.shared.u32 %r_kend, [smem + {}];",
            smem_tail_off + 24
        )
        .unwrap();
        writeln!(out, "    sub.u32 %r_t1, %r_kend, %r_kstart;").unwrap();
        writeln!(out, "    and.b32 %r_t0, %r_t1, 31;").unwrap();
        writeln!(out, "    setp.eq.u32 %p0, %r_t0, 0;").unwrap();
        writeln!(out, "    @%p0 bra EPILOGUE;").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    sub.u32 %r_kbase, %r_kend, %r_t0;").unwrap();
    } else if split_k {
        writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
        writeln!(out, "    mov.u32 %r_t0, %ctaid.z;").unwrap();
        writeln!(out, "    ld.param.u32 %r_t1, [param_split_k];").unwrap();
        writeln!(out, "    rem.u32 %r_t5, %r_t0, %r_t1;").unwrap();
        emit_splitk_chunk_bounds(
            out,
            "%r_k",
            "%r_t1",
            "%r_t5",
            32,
            "%r_kstart",
            "%r_kend",
            "%r_t0",
            "%r_t2",
            "%r_t3",
            "%r_t4",
            "%p0",
        );
        writeln!(out, "    sub.u32 %r_t1, %r_kend, %r_kstart;").unwrap();
        writeln!(out, "    and.b32 %r_t0, %r_t1, 31;").unwrap();
        writeln!(out, "    setp.eq.u32 %p0, %r_t0, 0;").unwrap();
        writeln!(out, "    @%p0 bra EPILOGUE;").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    sub.u32 %r_kbase, %r_kend, %r_t0;").unwrap();
    } else {
        writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
        writeln!(out, "    and.b32 %r_t0, %r_k, 31;").unwrap();
        writeln!(out, "    setp.eq.u32 %p0, %r_t0, 0;").unwrap();
        writeln!(out, "    @%p0 bra EPILOGUE;").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    sub.u32 %r_kbase, %r_k, %r_t0;").unwrap();
    }
}

/// Loads `A` (`128x16`, `2x ld.global.nc.v4.f32`) reloading `param_k`/`param_m` from constant
/// cache so `ptxas` does not hoist 64-bit step pointers across `FAST_INNER_PAIR`.
fn emit_split_stage_bk32_load_a(out: &mut String, config: &GemmF32Config) {
    if !config.transpose_lhs {
        writeln!(out, "    ld.param.u32 %r_t0, [param_k];").unwrap();
        writeln!(
            out,
            "    @%p_a_0 ld.global.nc.v4.f32 {{%fpa_0_0, %fpa_0_1, %fpa_0_2, %fpa_0_3}}, [%rd_ga];"
        )
        .unwrap();
        writeln!(out, "    mad.wide.u32 %rd_tmp, %r_t0, 256, %rd_ga;").unwrap();
        writeln!(
            out,
            "    @%p_a_1 ld.global.nc.v4.f32 {{%fpa_1_0, %fpa_1_1, %fpa_1_2, %fpa_1_3}}, [%rd_tmp];"
        )
        .unwrap();
        writeln!(out, "    add.u64 %rd_ga, %rd_ga, 64;").unwrap();
    } else {
        writeln!(out, "    ld.param.u32 %r_t0, [param_m];").unwrap();
        writeln!(
            out,
            "    @%p_a_0 ld.global.nc.v4.f32 {{%fpa_0_0, %fpa_0_1, %fpa_0_2, %fpa_0_3}}, [%rd_ga];"
        )
        .unwrap();
        writeln!(out, "    mad.wide.u32 %rd_tmp, %r_t0, 32, %rd_ga;").unwrap();
        writeln!(
            out,
            "    @%p_a_0 ld.global.nc.v4.f32 {{%fpa_1_0, %fpa_1_1, %fpa_1_2, %fpa_1_3}}, [%rd_tmp];"
        )
        .unwrap();
        writeln!(out, "    mad.wide.u32 %rd_ga, %r_t0, 64, %rd_ga;").unwrap();
    }
}

/// Loads `B[N, K]` (`128x32`, `vpr=8` -> `128 B/row`, `4x v4.f32/thread`), stepping by `4 * K * 4`
/// bytes across `s = 0..4` (`row = (tid>>5)*16 + ((tid>>3)&3) + s*4`), advancing `%rd_gb += 128`.
fn emit_split_stage_bk32_load_b(out: &mut String, streaming_b: bool) {
    let ld_op = if streaming_b {
        "ld.global.cs.v4.f32"
    } else {
        "ld.global.nc.v4.f32"
    };
    writeln!(out, "    ld.param.u32 %r_t1, [param_k];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_addr, %r_t1;").unwrap();
    writeln!(out, "    shl.b64 %rd_addr, %rd_addr, 4;").unwrap(); // 4 * K * 4 = 16 * K bytes
    writeln!(out, "    mov.u64 %rd_tmp, %rd_gb;").unwrap();
    for s in 0..4u32 {
        if s > 0 {
            writeln!(out, "    add.u64 %rd_tmp, %rd_tmp, %rd_addr;").unwrap();
        }
        writeln!(
            out,
            "    @%p_b_{s} {ld_op} {{%fpb_{s}_0, %fpb_{s}_1, %fpb_{s}_2, %fpb_{s}_3}}, [%rd_tmp];"
        )
        .unwrap();
    }
    writeln!(out, "    add.u64 %rd_gb, %rd_gb, 128;").unwrap();
}

/// Emits zero-bank-conflict SMEM stores for `A` (`SplitStageBk32` `m ^ 8` swizzle for `k >= 8`),
/// step `0` or `1`, optionally predicated by `pred`. Uses `%p1` scratch for `transpose_lhs` step 1.
fn emit_split_stage_bk32_store_a_step(
    out: &mut String,
    config: &GemmF32Config,
    as_stride: u32,
    step: u32,
    pred: Option<&str>,
) {
    let p = pred.map(|r| format!("@{r} ")).unwrap_or_default();
    if !config.transpose_lhs {
        let m_off = step * 64;
        for c in 0..4u32 {
            let off = (c * as_stride + m_off) * 4;
            writeln!(out, "    {p}st.shared.f32 [%r_wr_a + {off}], %fpa_{step}_{c};").unwrap();
        }
    } else if step == 0 {
        writeln!(
            out,
            "    {p}st.shared.v4.f32 [%r_wr_a], {{%fpa_0_0, %fpa_0_1, %fpa_0_2, %fpa_0_3}};"
        )
        .unwrap();
    } else {
        // k = k0_local + 8 >= 8 -> m_local ^ 8: +32 B if (tid & 2) == 0 else -32 B
        let k8_bytes = 8 * as_stride * 4; // 4,224 B
        writeln!(out, "    mov.u32 %r_t0, %tid.x;").unwrap();
        writeln!(out, "    and.b32 %r_t0, %r_t0, 2;").unwrap();
        writeln!(out, "    setp.ne.u32 %p1, %r_t0, 0;").unwrap();
        writeln!(
            out,
            "    selp.s32 %r_t0, {}, {}, %p1;",
            k8_bytes - 32,
            k8_bytes + 32
        )
        .unwrap();
        writeln!(out, "    add.s32 %r_t0, %r_wr_a, %r_t0;").unwrap();
        writeln!(
            out,
            "    {p}st.shared.v4.f32 [%r_t0], {{%fpa_1_0, %fpa_1_1, %fpa_1_2, %fpa_1_3}};"
        )
        .unwrap();
    }
}

/// Emits both steps of zero-bank-conflict `A` SMEM store for `SplitStageBk32` prologue.
fn emit_split_stage_bk32_store_a(
    out: &mut String,
    config: &GemmF32Config,
    as_stride: u32,
    pred: Option<&str>,
) {
    emit_split_stage_bk32_store_a_step(out, config, as_stride, 0, pred);
    emit_split_stage_bk32_store_a_step(out, config, as_stride, 1, pred);
}

/// Emits 1 step (`s in 0..4`, 4 scalar `st.shared.f32`) of zero-bank-conflict `Bs` write by
/// mutating `%r_wr_b` in-place via Gray-like XOR transitions (`0 -> ^16 -> ^48(=32) -> ^16(=48)`),
/// requiring ZERO extra address registers. Caller restores `%r_wr_b ^= 48` after step 3.
fn emit_split_stage_bk32_store_b_step_inplace(
    out: &mut String,
    bs_stride: u32,
    s: u32,
    pred: Option<&str>,
) {
    match s {
        0 => {}
        1 => writeln!(out, "    xor.b32 %r_wr_b, %r_wr_b, 16;").unwrap(),
        2 => writeln!(out, "    xor.b32 %r_wr_b, %r_wr_b, 48;").unwrap(),
        _ => writeln!(out, "    xor.b32 %r_wr_b, %r_wr_b, 16;").unwrap(),
    }
    let p = pred.map(|r| format!("@{r} ")).unwrap_or_default();
    for c in 0..4u32 {
        let off = c * bs_stride * 4;
        writeln!(out, "    {p}st.shared.f32 [%r_wr_b + {off}], %fpb_{s}_{c};").unwrap();
    }
}

/// Emits all 4 steps (16 `st.shared.f32`) of zero-bank-conflict `Bs` write for prologue.
fn emit_split_stage_bk32_store_b_all(out: &mut String, bs_stride: u32, pred: Option<&str>) {
    for s in 0..4u32 {
        emit_split_stage_bk32_store_b_step_inplace(out, bs_stride, s, pred);
    }
    writeln!(out, "    xor.b32 %r_wr_b, %r_wr_b, 48;").unwrap();
}

/// Emits odd k-step (`cur_b = 1, nxt_b = 0, cur_k = 1`) inside `FAST_INNER_PAIR` for `SplitStageBk32`:
/// issues Chunk 0's `LDS %fa4..7 (cur_k = 1)`, advances `%r_cur_a/%r_cur_b += 2*stride*4`, decrements
/// `%r_kk`, flips the `k >= 8` XOR swizzle (`%r_cur_a ^= 32`, `%r_cur_b ^= 16`) iff `%r_kk == 3`,
/// then preloads `next_k` at offset `0` across Chunks 1..3!
fn emit_warp_k_step_half_a_odd_swiz(out: &mut String, as_stride: u32, bs_stride: u32) {
    let fb_off = 8u32;
    // Chunk 0 (i = 0, 1): LDS %fa4..7 for current odd k (= 1), then advance & conditionally XOR at k = 8
    emit_warp_lds_a(out, "%r_cur_a", 0, 1, 1, as_stride, None);
    writeln!(
        out,
        "    add.u32 %r_cur_a, %r_cur_a, {};",
        2 * as_stride * 4
    )
    .unwrap();
    writeln!(
        out,
        "    add.u32 %r_cur_b, %r_cur_b, {};",
        2 * bs_stride * 4
    )
    .unwrap();
    writeln!(out, "    sub.u32 %r_kk, %r_kk, 1;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_kk, 3;").unwrap();
    writeln!(out, "    @%p0 xor.b32 %r_cur_a, %r_cur_a, 32;").unwrap();
    writeln!(out, "    @%p0 xor.b32 %r_cur_b, %r_cur_b, 16;").unwrap();
    for i in 0..2u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{}, %fc{c_idx};",
                fb_off + j
            )
            .unwrap();
        }
    }
    // Chunk 1 (i = 2, 3): preload next B[0..3] at offset 0 of advanced %r_cur_b
    emit_warp_lds_b(out, "%r_cur_b", 0, 0, 0, bs_stride, None);
    for i in 2..4u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{}, %fc{c_idx};",
                fb_off + j
            )
            .unwrap();
        }
    }
    // Chunk 2 (i = 4, 5): preload next A[0..3] at offset 0 of advanced %r_cur_a
    emit_warp_lds_a(out, "%r_cur_a", 0, 0, 0, as_stride, None);
    for i in 4..6u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{}, %fc{c_idx};",
                fb_off + j
            )
            .unwrap();
        }
    }
    // Chunk 3 (i = 6, 7): preload next B[4..7] at offset 0 of advanced %r_cur_b
    emit_warp_lds_b(out, "%r_cur_b", 0, 1, 0, bs_stride, None);
    for i in 6..8u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{}, %fc{c_idx};",
                fb_off + j
            )
            .unwrap();
        }
    }
}

/// Emits `k = 15` (`cur_b = 1`) for 3-stage `SplitStageBk32`, interleaving ALL 4 `B` steps (`@%p0`,
/// 16 conflict-free `STS.32`) and both `A` steps (`@%p_has_next`) across the 4 FMA chunks (64 FMAs)
/// while `%fb0..7` (8 regs) is dead!
fn emit_warp_k_step_half_a_k15_commit_ab(
    out: &mut String,
    config: &GemmF32Config,
    as_stride: u32,
    bs_stride: u32,
) {
    // Chunk 0 (i = 0, 1): LDS %fa4..7 (k=15) + B step 0 (4 STS) + 16 FMAs
    emit_warp_lds_a(out, "%r_cur_a", 0, 1, 1, as_stride, None);
    emit_split_stage_bk32_store_b_step_inplace(out, bs_stride, 0, Some("%p0"));
    for i in 0..2u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{}, %fc{c_idx};",
                8 + j
            )
            .unwrap();
        }
    }
    // Chunk 1 (i = 2, 3): A step 0 + B step 1 (4 STS) + 16 FMAs
    emit_split_stage_bk32_store_a_step(out, config, as_stride, 0, Some("%p_has_next"));
    emit_split_stage_bk32_store_b_step_inplace(out, bs_stride, 1, Some("%p0"));
    for i in 2..4u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{}, %fc{c_idx};",
                8 + j
            )
            .unwrap();
        }
    }
    // Chunk 2 (i = 4, 5): A step 1 + B step 2 (4 STS) + 16 FMAs
    emit_split_stage_bk32_store_a_step(out, config, as_stride, 1, Some("%p_has_next"));
    emit_split_stage_bk32_store_b_step_inplace(out, bs_stride, 2, Some("%p0"));
    for i in 4..6u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{}, %fc{c_idx};",
                8 + j
            )
            .unwrap();
        }
    }
    // Chunk 3 (i = 6, 7): B step 3 (4 STS) + restore %r_wr_b + 16 FMAs
    emit_split_stage_bk32_store_b_step_inplace(out, bs_stride, 3, Some("%p0"));
    writeln!(out, "    xor.b32 %r_wr_b, %r_wr_b, 48;").unwrap();
    for i in 6..8u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{}, %fc{c_idx};",
                8 + j
            )
            .unwrap();
        }
    }
}

/// Emits 64 FMAs with 1-LDS-per-chunk half-pingpong `fragA[8]` (`%fa0..7`) and double-buffered
/// `fragB[2][8]` (`%fb0..15`), matching `Large`'s exact 4x(1 LDS.128 + 16 FFMA) schedule:
/// - Chunk 0 (`i=0..1`): `LDS %fa4..7 (cur_k)`  (32 FMAs before Chunk 2!)
/// - Chunk 1 (`i=2..3`): `LDS %fb[nxt][0..3] (next_k)` (48 FMAs before `next_k` Chunk 0!)
/// - Chunk 2 (`i=4..5`): `LDS %fa0..3 (next_k)` (32 FMAs before `next_k` Chunk 0!)
/// - Chunk 3 (`i=6..7`): `LDS %fb[nxt][4..7] (next_k)` (20 FMAs before `next_k` Chunk 0 `j=4..7`!)
#[allow(clippy::too_many_arguments)]
fn emit_warp_k_step_half_a(
    out: &mut String,
    base_a: &str,
    base_b: &str,
    cur_b: u32,
    nxt_b: u32,
    cur_k: u32,
    next_k: Option<u32>,
    as_stride: u32,
    bs_stride: u32,
) {
    let fb_off = cur_b * 8;
    // Chunk 0 (i = 0, 1): load %fa4..7 for CURRENT k (hidden behind 32 FMAs of chunks 0 & 1!)
    emit_warp_lds_a(out, base_a, 0, 1, cur_k, as_stride, None);
    for i in 0..2u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{}, %fc{c_idx};",
                fb_off + j
            )
            .unwrap();
        }
    }
    // Chunk 1 (i = 2, 3): preload next B[0..3]
    if let Some(k_off) = next_k {
        emit_warp_lds_b(out, base_b, nxt_b, 0, k_off, bs_stride, None);
    }
    for i in 2..4u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{}, %fc{c_idx};",
                fb_off + j
            )
            .unwrap();
        }
    }
    // Chunk 2 (i = 4, 5): %fa0..3 dead -> preload next A[0..3]
    if let Some(k_off) = next_k {
        emit_warp_lds_a(out, base_a, 0, 0, k_off, as_stride, None);
    }
    for i in 4..6u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{}, %fc{c_idx};",
                fb_off + j
            )
            .unwrap();
        }
    }
    // Chunk 3 (i = 6, 7): preload next B[4..7]
    if let Some(k_off) = next_k {
        emit_warp_lds_b(out, base_b, nxt_b, 1, k_off, bs_stride, None);
    }
    for i in 6..8u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{}, %fc{c_idx};",
                fb_off + j
            )
            .unwrap();
        }
    }
}

/// Emits the hoisted-pointer, double-buffered, fragment-pipelined fast K-loop for `128x128x{8,16}`.
#[allow(clippy::too_many_arguments)]
fn emit_fast_path(
    out: &mut String,
    config: &GemmF32Config,
    a_steps: u32,
    b_steps: u32,
    stage_bytes: u32,
    single_buf_smem: bool,
    split_k: bool,
    stream_k: bool,
    smem_tail_off: u32,
) {
    let bm = config.bm;
    let bn = config.bn;
    let bk = config.bk;
    let num_threads = config.num_threads();
    let as_stride = config.as_stride();
    let bs_stride = config.bs_stride();
    let as_stage_bytes = config.as_stage_bytes();
    let use_k_slice = split_k || stream_k;

    writeln!(out, "\n    // === Fast path setup & alignment check ===").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [param_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_b, [param_b];").unwrap();
    writeln!(out, "    ld.param.u32 %r_m, [param_m];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    if split_k {
        writeln!(out, "    mov.u32 %r_t0, %ctaid.z;").unwrap();
        writeln!(out, "    ld.param.u32 %r_t1, [param_split_k];").unwrap();
        writeln!(out, "    div.u32 %r_bz, %r_t0, %r_t1;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    }
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs, [param_bs_a];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_a, %rd_bz, %rd_bs, %rd_a;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs, [param_bs_b];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_b, %rd_bz, %rd_bs, %rd_b;").unwrap();

    // Check 16B pointer alignment, ld % 4 == 0, and K (or klen for Split-K/Stream-K) >= BK
    let ld_a_reg = if config.transpose_lhs { "%r_m" } else { "%r_k" };
    let ld_b_reg = if config.transpose_rhs { "%r_k" } else { "%r_n" };
    writeln!(out, "    and.b64 %rd_tmp, %rd_a, 15;").unwrap();
    writeln!(out, "    setp.eq.u64 %p_a_vec, %rd_tmp, 0;").unwrap();
    writeln!(out, "    and.b32 %r_t0, {ld_a_reg}, 3;").unwrap();
    writeln!(out, "    setp.eq.and.u32 %p_a_vec, %r_t0, 0, %p_a_vec;").unwrap();

    writeln!(out, "    and.b64 %rd_tmp, %rd_b, 15;").unwrap();
    writeln!(out, "    setp.eq.u64 %p_b_vec, %rd_tmp, 0;").unwrap();
    writeln!(out, "    and.b32 %r_t0, {ld_b_reg}, 3;").unwrap();
    writeln!(out, "    setp.eq.and.u32 %p_b_vec, %r_t0, 0, %p_b_vec;").unwrap();

    if use_k_slice {
        writeln!(out, "    sub.u32 %r_t1, %r_kend, %r_kstart;").unwrap();
        writeln!(out, "    setp.ge.and.u32 %p0, %r_t1, {bk}, %p_a_vec;").unwrap();
    } else {
        writeln!(out, "    setp.ge.and.u32 %p0, %r_k, {bk}, %p_a_vec;").unwrap();
    }
    writeln!(out, "    and.pred %p0, %p0, %p_b_vec;").unwrap();
    writeln!(out, "    @%p0 bra FAST_ENTER;").unwrap();
    if use_k_slice {
        writeln!(out, "    mov.u32 %r_kbase, %r_kstart;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_kbase, 0;").unwrap();
    }
    writeln!(out, "    bra FALLBACK_ENTRY;").unwrap();

    writeln!(out, "\nFAST_ENTER:").unwrap();
    if stream_k {
        writeln!(out, "    ld.shared.u32 %r_bm, [smem + {}];", smem_tail_off + 12).unwrap();
        writeln!(out, "    ld.shared.u32 %r_bn, [smem + {}];", smem_tail_off + 16).unwrap();
    } else {
        emit_cta_swizzle(out, bm, bn, split_k);
    }
    emit_thread_tile_coords(out, config);
    emit_smem_read_ptrs(out, config);

    // Precompute hoisted global pointer %rd_ga, loop-invariant predicates %p_a_*, and stage-0 %r_wr_a
    if !config.transpose_lhs {
        // A is [M, K] (K-contiguous): vpr = BK / 4 threads per row
        let vpr = bk / 4;
        let rows_per_step = num_threads / vpr;
        emit_div_rem(out, "%r_tid", vpr, "%r_t0", "%r_t1"); // t0 = row0_local, t1 = k_vec
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap(); // k_local = k_vec * 4
        // SMEM write offset for stage 0: (k_local * as_stride + row0_local) * 4
        writeln!(out, "    mad.lo.u32 %r_t2, %r_t1, {as_stride}, %r_t0;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    add.u32 %r_wr_a, %r_smem_base, %r_t2;").unwrap();
        // Global row0 = bm + row0_local
        writeln!(out, "    add.u32 %r_t0, %r_bm, %r_t0;").unwrap();
        for s in 0..a_steps {
            if s == 0 {
                writeln!(out, "    setp.lt.u32 %p_a_0, %r_t0, %r_m;").unwrap();
            } else {
                writeln!(out, "    add.u32 %r_t2, %r_t0, {};", s * rows_per_step).unwrap();
                writeln!(out, "    setp.lt.u32 %p_a_{s}, %r_t2, %r_m;").unwrap();
            }
        }
        // %rd_ga = %rd_a + (row0 * K + kstart + k_local) * 4
        if use_k_slice {
            writeln!(out, "    add.u32 %r_t1, %r_t1, %r_kstart;").unwrap();
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_k, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_ga, %rd_a, %rd_elem;").unwrap();
    } else {
        // A is [K, M] (M-contiguous): vpr = BM / 4 = 32 threads per row
        let vpr = bm / 4;
        emit_div_rem(out, "%r_tid", vpr, "%r_t0", "%r_t1"); // t0 = k0_local, t1 = m_vec
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap(); // m_local
        // SMEM write offset for stage 0: (k0_local * as_stride + m_local) * 4
        writeln!(out, "    mad.lo.u32 %r_t2, %r_t0, {as_stride}, %r_t1;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    add.u32 %r_wr_a, %r_smem_base, %r_t2;").unwrap();
        // Global col = bm + m_local
        writeln!(out, "    add.u32 %r_t1, %r_bm, %r_t1;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_a_0, %r_t1, %r_m;").unwrap();
        // %rd_ga = %rd_a + ((kstart + k0_local) * M + col) * 4
        if use_k_slice {
            writeln!(out, "    add.u32 %r_t0, %r_t0, %r_kstart;").unwrap();
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_m, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_ga, %rd_a, %rd_elem;").unwrap();
    }

    // Precompute hoisted global pointer %rd_gb, loop-invariant predicates %p_b_*, and stage-0 %r_wr_b
    if !config.transpose_rhs {
        // B is [K, N] (N-contiguous): vpr = BN / 4 = 32 threads per row
        let vpr = bn / 4;
        emit_div_rem(out, "%r_tid", vpr, "%r_t0", "%r_t1"); // t0 = k0_local, t1 = n_vec
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap(); // n_local
        // SMEM write offset for stage 0: as_stage_bytes + (k0_local * bs_stride + n_local) * 4
        writeln!(out, "    mad.lo.u32 %r_t2, %r_t0, {bs_stride}, %r_t1;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t2, %r_t2, {as_stage_bytes};").unwrap();
        writeln!(out, "    add.u32 %r_wr_b, %r_smem_base, %r_t2;").unwrap();
        // Global col = bn + n_local
        writeln!(out, "    add.u32 %r_t1, %r_bn, %r_t1;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_b_0, %r_t1, %r_n;").unwrap();
        // %rd_gb = %rd_b + ((kstart + k0_local) * N + col) * 4
        if use_k_slice {
            writeln!(out, "    add.u32 %r_t0, %r_t0, %r_kstart;").unwrap();
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_n, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_gb, %rd_b, %rd_elem;").unwrap();
    } else {
        // B is [N, K] (K-contiguous): vpr = BK / 4 threads per row
        let vpr = bk / 4;
        let rows_per_step = num_threads / vpr;
        emit_div_rem(out, "%r_tid", vpr, "%r_t0", "%r_t1"); // t0 = row0_local, t1 = k_vec
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap(); // k_local
        // SMEM write offset for stage 0: as_stage_bytes + (k_local * bs_stride + row0_local) * 4
        writeln!(out, "    mad.lo.u32 %r_t2, %r_t1, {bs_stride}, %r_t0;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t2, %r_t2, {as_stage_bytes};").unwrap();
        writeln!(out, "    add.u32 %r_wr_b, %r_smem_base, %r_t2;").unwrap();
        // Global row0 = bn + row0_local
        writeln!(out, "    add.u32 %r_t0, %r_bn, %r_t0;").unwrap();
        for s in 0..b_steps {
            if s == 0 {
                writeln!(out, "    setp.lt.u32 %p_b_0, %r_t0, %r_n;").unwrap();
            } else {
                writeln!(out, "    add.u32 %r_t2, %r_t0, {};", s * rows_per_step).unwrap();
                writeln!(out, "    setp.lt.u32 %p_b_{s}, %r_t2, %r_n;").unwrap();
            }
        }
        // %rd_gb = %rd_b + (row0 * K + kstart + k_local) * 4
        if use_k_slice {
            writeln!(out, "    add.u32 %r_t1, %r_t1, %r_kstart;").unwrap();
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_k, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_gb, %rd_b, %rd_elem;").unwrap();
    }

    // === FAST PROLOGUE: load tile 0 into SMEM stage 0 ===
    writeln!(out, "\n    // Fast prologue: tile 0 -> SMEM stage 0").unwrap();
    for s in 0..a_steps {
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %fpa_{s}_{c}, 0f00000000;").unwrap();
        }
    }
    emit_fast_global_load_a(out, config, a_steps);
    emit_fast_smem_store_a(out, config, a_steps);
    for s in 0..b_steps {
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %fpb_{s}_{c}, 0f00000000;").unwrap();
        }
    }
    emit_fast_global_load_b(out, config, b_steps, false);
    emit_fast_smem_store_b(out, config, b_steps);
    if !single_buf_smem {
        writeln!(out, "    add.u32 %r_wr_a, %r_wr_a, {stage_bytes};").unwrap();
        writeln!(out, "    add.u32 %r_wr_b, %r_wr_b, {stage_bytes};").unwrap();
        writeln!(out, "    mov.s32 %r_stage_delta, {stage_bytes};").unwrap();
    }
    writeln!(out, "    bar.sync 0;").unwrap();

    // Preload kk = 0 fragments from SMEM stage 0 into register buffer 0
    if config.uses_warp_tile() {
        emit_warp_lds_a(out, "%r_rd_a", 0, 0, 0, as_stride, None);
        emit_warp_lds_a(out, "%r_rd_a", 0, 1, 0, as_stride, None);
        emit_warp_lds_b(out, "%r_rd_b", 0, 0, 0, bs_stride, None);
        emit_warp_lds_b(out, "%r_rd_b", 0, 1, 0, bs_stride, None);
    } else {
        emit_general_lds_a(out, config, "%r_rd_a", 0, 0);
        emit_general_lds_b(out, config, "%r_rd_b", 0, 0);
    }

    // Remaining full tiles after tile 0: kt_rem = (klen / BK) - 1
    if use_k_slice {
        writeln!(out, "    sub.u32 %r_t0, %r_kend, %r_kstart;").unwrap();
        if bk.is_power_of_two() {
            writeln!(
                out,
                "    shr.u32 %r_kt_rem, %r_t0, {};",
                bk.trailing_zeros()
            )
            .unwrap();
        } else {
            writeln!(out, "    div.u32 %r_kt_rem, %r_t0, {bk};").unwrap();
        }
    } else if bk.is_power_of_two() {
        writeln!(
            out,
            "    shr.u32 %r_kt_rem, %r_k, {};",
            bk.trailing_zeros()
        )
        .unwrap();
    } else {
        writeln!(out, "    div.u32 %r_kt_rem, %r_k, {bk};").unwrap();
    }
    writeln!(out, "    sub.u32 %r_kt_rem, %r_kt_rem, 1;").unwrap();

    // === FAST DOUBLE-BUFFERED K-LOOP ===
    writeln!(out, "\nFAST_K_LOOP:").unwrap();
    writeln!(out, "    setp.gt.u32 %p_has_next, %r_kt_rem, 0;").unwrap();
    writeln!(out, "    @!%p_has_next bra FAST_SKIP_PREFETCH;").unwrap();
    emit_fast_global_load_a(out, config, a_steps);
    emit_fast_global_load_b(out, config, b_steps, false);
    writeln!(out, "FAST_SKIP_PREFETCH:").unwrap();

    let overlap_large_sts =
        config.uses_warp_tile() && !single_buf_smem && a_steps == 2 && b_steps == 2;
    if config.uses_warp_tile() {
        // Rolled-by-2 inner loop (BK/2 - 1 iterations + 1 peeled final pair):
        // 4 k-steps total (~2.9 KB) fits inside Pascal's 8 KB L1 I-cache, maintains double-buffered
        // register fragments (fragA[2][8], fragB[2][8]) with interleaved LDS.128, and keeps
        // register usage <= 128 with 0 spills (2 CTAs/SM = 25% occupancy).
        let inner_pairs = (bk / 2) - 1;
        let end_a_off = inner_pairs * 2 * as_stride * 4;
        writeln!(out, "    mov.u32 %r_cur_a, %r_rd_a;").unwrap();
        writeln!(out, "    mov.u32 %r_cur_b, %r_rd_b;").unwrap();
        writeln!(out, "    add.u32 %r_kk, %r_rd_a, {end_a_off};").unwrap();
        writeln!(out, "FAST_INNER_PAIR:").unwrap();
        emit_k_step_interleaved(
            out,
            "%r_cur_a",
            "%r_cur_b",
            0,
            1,
            Some((1, None)),
            as_stride,
            bs_stride,
        );
        emit_k_step_interleaved(
            out,
            "%r_cur_a",
            "%r_cur_b",
            1,
            0,
            Some((2, None)),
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
            "    add.u32 %r_cur_b, %r_cur_b, {};",
            2 * bs_stride * 4
        )
        .unwrap();
        writeln!(out, "    setp.ne.u32 %p0, %r_cur_a, %r_kk;").unwrap();
        writeln!(out, "    @%p0 bra FAST_INNER_PAIR;").unwrap();

        // Final pair: k = BK - 2 (preload k = BK - 1) and k = BK - 1 (no further SMEM load).
        // For double-buffered 128x128x16, overlap next-stage A/B STS (@%p_has_next) into k=14..15!
        if overlap_large_sts {
            emit_k_step_interleaved_with_sts(
                out,
                config,
                "%r_cur_a",
                "%r_cur_b",
                0,
                1,
                Some((1, None)),
                as_stride,
                bs_stride,
                true,
            );
            emit_k_step_interleaved_with_sts(
                out,
                config,
                "%r_cur_a",
                "%r_cur_b",
                1,
                0,
                None,
                as_stride,
                bs_stride,
                false,
            );
        } else {
            emit_k_step_interleaved(
                out,
                "%r_cur_a",
                "%r_cur_b",
                0,
                1,
                Some((1, None)),
                as_stride,
                bs_stride,
            );
            emit_k_step_interleaved(
                out,
                "%r_cur_a",
                "%r_cur_b",
                1,
                0,
                None,
                as_stride,
                bs_stride,
            );
        }
    } else if config.tm * config.tn <= 8 && bk <= 32 {
        // Fully unrolled inner K-loop for compact skinny tiles (<= 2.5 KB I-cache, zero loop overhead)
        for k_step in 0..bk {
            let cur = k_step & 1;
            let nxt = 1 - cur;
            let next_k = if k_step + 1 < bk {
                Some(k_step + 1)
            } else {
                None
            };
            emit_general_k_step_interleaved(
                out, config, "%r_rd_a", "%r_rd_b", cur, nxt, next_k,
            );
        }
    } else {
        // Rolled-by-2 inner K-loop for general compute tiles (e.g. 64x64x16 / 64x64x32)
        let inner_pairs = (bk / 2) - 1;
        let end_a_off = inner_pairs * 2 * as_stride * 4;
        writeln!(out, "    mov.u32 %r_cur_a, %r_rd_a;").unwrap();
        writeln!(out, "    mov.u32 %r_cur_b, %r_rd_b;").unwrap();
        writeln!(out, "    add.u32 %r_kk, %r_rd_a, {end_a_off};").unwrap();
        writeln!(out, "FAST_INNER_PAIR:").unwrap();
        emit_general_k_step_interleaved(out, config, "%r_cur_a", "%r_cur_b", 0, 1, Some(1));
        emit_general_k_step_interleaved(out, config, "%r_cur_a", "%r_cur_b", 1, 0, Some(2));
        writeln!(
            out,
            "    add.u32 %r_cur_a, %r_cur_a, {};",
            2 * as_stride * 4
        )
        .unwrap();
        writeln!(
            out,
            "    add.u32 %r_cur_b, %r_cur_b, {};",
            2 * bs_stride * 4
        )
        .unwrap();
        writeln!(out, "    setp.ne.u32 %p0, %r_cur_a, %r_kk;").unwrap();
        writeln!(out, "    @%p0 bra FAST_INNER_PAIR;").unwrap();

        emit_general_k_step_interleaved(out, config, "%r_cur_a", "%r_cur_b", 0, 1, Some(1));
        emit_general_k_step_interleaved(out, config, "%r_cur_a", "%r_cur_b", 1, 0, None);
    }

    // End of K-tile: if another full tile remains, commit A & B (if not already overlapped), sync, flip stages, preload kk=0
    writeln!(out, "    @!%p_has_next bra FAST_LOOP_DONE;").unwrap();
    if single_buf_smem {
        writeln!(out, "    bar.sync 0;").unwrap();
    }
    if !overlap_large_sts {
        emit_fast_smem_store_a(out, config, a_steps);
        emit_fast_smem_store_b(out, config, b_steps);
    }
    writeln!(out, "    bar.sync 0;").unwrap();
    if !single_buf_smem {
        writeln!(out, "    add.s32 %r_rd_a, %r_rd_a, %r_stage_delta;").unwrap();
        writeln!(out, "    add.s32 %r_rd_b, %r_rd_b, %r_stage_delta;").unwrap();
        writeln!(out, "    sub.s32 %r_wr_a, %r_wr_a, %r_stage_delta;").unwrap();
        writeln!(out, "    sub.s32 %r_wr_b, %r_wr_b, %r_stage_delta;").unwrap();
        writeln!(out, "    neg.s32 %r_stage_delta, %r_stage_delta;").unwrap();
    }
    if config.uses_warp_tile() {
        emit_warp_lds_a(out, "%r_rd_a", 0, 0, 0, as_stride, None);
        emit_warp_lds_a(out, "%r_rd_a", 0, 1, 0, as_stride, None);
        emit_warp_lds_b(out, "%r_rd_b", 0, 0, 0, bs_stride, None);
        emit_warp_lds_b(out, "%r_rd_b", 0, 1, 0, bs_stride, None);
    } else {
        emit_general_lds_a(out, config, "%r_rd_a", 0, 0);
        emit_general_lds_b(out, config, "%r_rd_b", 0, 0);
    }
    writeln!(out, "    sub.u32 %r_kt_rem, %r_kt_rem, 1;").unwrap();
    writeln!(out, "    bra FAST_K_LOOP;").unwrap();

    // Check if K % BK != 0 (or klen % BK != 0 for Split-K/Stream-K) requires a single tail tile in fallback
    writeln!(out, "\nFAST_LOOP_DONE:").unwrap();
    if stream_k {
        // Reload kstart/kend from SMEM tail so neither was live inside FAST_K_LOOP.
        writeln!(
            out,
            "    ld.shared.u32 %r_kstart, [smem + {}];",
            smem_tail_off + 20
        )
        .unwrap();
        writeln!(
            out,
            "    ld.shared.u32 %r_kend, [smem + {}];",
            smem_tail_off + 24
        )
        .unwrap();
        writeln!(out, "    sub.u32 %r_t1, %r_kend, %r_kstart;").unwrap();
        if bk.is_power_of_two() {
            writeln!(out, "    and.b32 %r_t0, %r_t1, {};", bk - 1).unwrap();
        } else {
            writeln!(out, "    rem.u32 %r_t0, %r_t1, {bk};").unwrap();
        }
        writeln!(out, "    setp.eq.u32 %p0, %r_t0, 0;").unwrap();
        writeln!(out, "    @%p0 bra EPILOGUE;").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    sub.u32 %r_kbase, %r_kend, %r_t0;").unwrap();
    } else if split_k {
        writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
        // Recompute kstart/kend after FAST_K_LOOP so neither was live inside the hot K-loop.
        writeln!(out, "    mov.u32 %r_t0, %ctaid.z;").unwrap();
        writeln!(out, "    ld.param.u32 %r_t1, [param_split_k];").unwrap();
        writeln!(out, "    rem.u32 %r_t5, %r_t0, %r_t1;").unwrap();
        emit_splitk_chunk_bounds(
            out,
            "%r_k",
            "%r_t1",
            "%r_t5",
            bk,
            "%r_kstart",
            "%r_kend",
            "%r_t0",
            "%r_t2",
            "%r_t3",
            "%r_t4",
            "%p0",
        );
        writeln!(out, "    sub.u32 %r_t1, %r_kend, %r_kstart;").unwrap();
        if bk.is_power_of_two() {
            writeln!(out, "    and.b32 %r_t0, %r_t1, {};", bk - 1).unwrap();
        } else {
            writeln!(out, "    rem.u32 %r_t0, %r_t1, {bk};").unwrap();
        }
        writeln!(out, "    setp.eq.u32 %p0, %r_t0, 0;").unwrap();
        writeln!(out, "    @%p0 bra EPILOGUE;").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    sub.u32 %r_kbase, %r_kend, %r_t0;").unwrap();
    } else {
        writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
        if bk.is_power_of_two() {
            writeln!(out, "    and.b32 %r_t0, %r_k, {};", bk - 1).unwrap();
        } else {
            writeln!(out, "    rem.u32 %r_t0, %r_k, {bk};").unwrap();
        }
        writeln!(out, "    setp.eq.u32 %p0, %r_t0, 0;").unwrap();
        writeln!(out, "    @%p0 bra EPILOGUE;").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    sub.u32 %r_kbase, %r_k, %r_t0;").unwrap();
    }
}

/// Emits hoisted-pointer predicated `ld.global.nc.v4.f32` for A and advances `%rd_ga` by one K-tile.
fn emit_fast_global_load_a(out: &mut String, config: &GemmF32Config, a_steps: u32) {
    let bk = config.bk;
    let num_threads = config.num_threads();
    if !config.transpose_lhs {
        let rows_per_step = num_threads / (bk / 4);
        for s in 0..a_steps {
            let addr_reg = if s == 0 {
                "%rd_ga"
            } else {
                writeln!(
                    out,
                    "    mad.wide.u32 %rd_tmp, %r_k, {}, %rd_ga;",
                    s * rows_per_step * 4
                )
                .unwrap();
                "%rd_tmp"
            };
            writeln!(
                out,
                "    @%p_a_{s} ld.global.nc.v4.f32 {{%fpa_{s}_0, %fpa_{s}_1, %fpa_{s}_2, %fpa_{s}_3}}, [{addr_reg}];"
            )
            .unwrap();
        }
        writeln!(out, "    add.u64 %rd_ga, %rd_ga, {};", bk * 4).unwrap();
    } else {
        let k_per_step = num_threads / (config.bm / 4);
        for s in 0..a_steps {
            let addr_reg = if s == 0 {
                "%rd_ga"
            } else {
                writeln!(
                    out,
                    "    mad.wide.u32 %rd_tmp, %r_m, {}, %rd_ga;",
                    s * k_per_step * 4
                )
                .unwrap();
                "%rd_tmp"
            };
            writeln!(
                out,
                "    @%p_a_0 ld.global.nc.v4.f32 {{%fpa_{s}_0, %fpa_{s}_1, %fpa_{s}_2, %fpa_{s}_3}}, [{addr_reg}];"
            )
            .unwrap();
        }
        writeln!(out, "    mad.wide.u32 %rd_ga, %r_m, {}, %rd_ga;", bk * 4).unwrap();
    }
}

/// Emits hoisted-pointer predicated `ld.global.{nc|cs}.v4.f32` for B and advances `%rd_gb` by one K-tile.
fn emit_fast_global_load_b(out: &mut String, config: &GemmF32Config, b_steps: u32, streaming_b: bool) {
    let bk = config.bk;
    let num_threads = config.num_threads();
    let ld_op = if streaming_b {
        "ld.global.cs.v4.f32"
    } else {
        "ld.global.nc.v4.f32"
    };
    if !config.transpose_rhs {
        let k_per_step = num_threads / (config.bn / 4);
        for s in 0..b_steps {
            let addr_reg = if s == 0 {
                "%rd_gb"
            } else {
                writeln!(
                    out,
                    "    mad.wide.u32 %rd_tmp, %r_n, {}, %rd_gb;",
                    s * k_per_step * 4
                )
                .unwrap();
                "%rd_tmp"
            };
            writeln!(
                out,
                "    @%p_b_0 {ld_op} {{%fpb_{s}_0, %fpb_{s}_1, %fpb_{s}_2, %fpb_{s}_3}}, [{addr_reg}];"
            )
            .unwrap();
        }
        writeln!(out, "    mad.wide.u32 %rd_gb, %r_n, {}, %rd_gb;", bk * 4).unwrap();
    } else {
        let rows_per_step = num_threads / (bk / 4);
        for s in 0..b_steps {
            let addr_reg = if s == 0 {
                "%rd_gb"
            } else {
                writeln!(
                    out,
                    "    mad.wide.u32 %rd_tmp, %r_k, {}, %rd_gb;",
                    s * rows_per_step * 4
                )
                .unwrap();
                "%rd_tmp"
            };
            writeln!(
                out,
                "    @%p_b_{s} {ld_op} {{%fpb_{s}_0, %fpb_{s}_1, %fpb_{s}_2, %fpb_{s}_3}}, [{addr_reg}];"
            )
            .unwrap();
        }
        writeln!(out, "    add.u64 %rd_gb, %rd_gb, {};", bk * 4).unwrap();
    }
}

/// Emits 1 step of SMEM stores for A from `%fpa_{s}_*` (optionally predicated).
fn emit_fast_smem_store_a_step(
    out: &mut String,
    config: &GemmF32Config,
    s: u32,
    pred: Option<&str>,
) {
    let as_stride = config.as_stride();
    let num_threads = config.num_threads();
    let p = pred.map(|r| format!("@{r} ")).unwrap_or_default();
    if !config.transpose_lhs {
        let rows_per_step = num_threads / (config.bk / 4);
        for c in 0..4u32 {
            let off = (c * as_stride + s * rows_per_step) * 4;
            writeln!(out, "    {p}st.shared.f32 [%r_wr_a + {off}], %fpa_{s}_{c};").unwrap();
        }
    } else {
        let k_per_step = num_threads / (config.bm / 4);
        let off = s * k_per_step * as_stride * 4;
        writeln!(
            out,
            "    {p}st.shared.v4.f32 [%r_wr_a + {off}], {{%fpa_{s}_0, %fpa_{s}_1, %fpa_{s}_2, %fpa_{s}_3}};"
        )
        .unwrap();
    }
}

/// Emits SMEM stores for A from `%fpa_*` using 32-bit `%r_wr_a` and constant immediate offsets.
fn emit_fast_smem_store_a(out: &mut String, config: &GemmF32Config, a_steps: u32) {
    for s in 0..a_steps {
        emit_fast_smem_store_a_step(out, config, s, None);
    }
}

/// Emits 1 step of SMEM stores for B from `%fpb_{s}_*` (optionally predicated).
fn emit_fast_smem_store_b_step(
    out: &mut String,
    config: &GemmF32Config,
    s: u32,
    pred: Option<&str>,
) {
    let bs_stride = config.bs_stride();
    let num_threads = config.num_threads();
    let p = pred.map(|r| format!("@{r} ")).unwrap_or_default();
    if !config.transpose_rhs {
        let k_per_step = num_threads / (config.bn / 4);
        let off = s * k_per_step * bs_stride * 4;
        writeln!(
            out,
            "    {p}st.shared.v4.f32 [%r_wr_b + {off}], {{%fpb_{s}_0, %fpb_{s}_1, %fpb_{s}_2, %fpb_{s}_3}};"
        )
        .unwrap();
    } else {
        let rows_per_step = num_threads / (config.bk / 4);
        for c in 0..4u32 {
            let off = (c * bs_stride + s * rows_per_step) * 4;
            writeln!(out, "    {p}st.shared.f32 [%r_wr_b + {off}], %fpb_{s}_{c};").unwrap();
        }
    }
}

/// Emits SMEM stores for B from `%fpb_*` using 32-bit `%r_wr_b` and constant immediate offsets.
fn emit_fast_smem_store_b(out: &mut String, config: &GemmF32Config, b_steps: u32) {
    for s in 0..b_steps {
        emit_fast_smem_store_b_step(out, config, s, None);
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
    pred: Option<&str>,
) {
    let off = k_off * as_stride * 4 + group * 16 * 4;
    let base = buf * 8 + group * 4;
    let p = pred.map(|r| format!("@{r} ")).unwrap_or_default();
    writeln!(
        out,
        "    {p}ld.shared.v4.f32 {{%fa{}, %fa{}, %fa{}, %fa{}}}, [{base_reg} + {off}];",
        base,
        base + 1,
        base + 2,
        base + 3
    )
    .unwrap();
}

/// Emits one `ld.shared.v4.f32` for B fragment half `group in {0, 1}` into double-buffer `buf`.
fn emit_warp_lds_b(
    out: &mut String,
    base_reg: &str,
    buf: u32,
    group: u32,
    k_off: u32,
    bs_stride: u32,
    pred: Option<&str>,
) {
    let off = k_off * bs_stride * 4 + group * 32 * 4;
    let base = buf * 8 + group * 4;
    let p = pred.map(|r| format!("@{r} ")).unwrap_or_default();
    writeln!(
        out,
        "    {p}ld.shared.v4.f32 {{%fb{}, %fb{}, %fb{}, %fb{}}}, [{base_reg} + {off}];",
        base,
        base + 1,
        base + 2,
        base + 3
    )
    .unwrap();
}

/// Emits general-tile `ld.shared` for A fragment into double-buffer `buf` at `k_off`.
fn emit_general_lds_a(
    out: &mut String,
    config: &GemmF32Config,
    base_reg: &str,
    buf: u32,
    k_off: u32,
) {
    let tm = config.tm;
    let row_off = k_off * config.as_stride() * 4;
    let base = buf * tm;
    if tm.is_multiple_of(4) {
        for g in 0..(tm / 4) {
            let off = row_off + g * 16;
            let r = base + g * 4;
            writeln!(
                out,
                "    ld.shared.v4.f32 {{%fa{}, %fa{}, %fa{}, %fa{}}}, [{base_reg} + {off}];",
                r,
                r + 1,
                r + 2,
                r + 3
            )
            .unwrap();
        }
    } else if tm.is_multiple_of(2) {
        for g in 0..(tm / 2) {
            let off = row_off + g * 8;
            let r = base + g * 2;
            writeln!(
                out,
                "    ld.shared.v2.f32 {{%fa{}, %fa{}}}, [{base_reg} + {off}];",
                r,
                r + 1
            )
            .unwrap();
        }
    } else {
        for i in 0..tm {
            let off = row_off + i * 4;
            writeln!(
                out,
                "    ld.shared.f32 %fa{}, [{base_reg} + {off}];",
                base + i
            )
            .unwrap();
        }
    }
}

/// Emits general-tile `ld.shared` for B fragment into double-buffer `buf` at `k_off`.
fn emit_general_lds_b(
    out: &mut String,
    config: &GemmF32Config,
    base_reg: &str,
    buf: u32,
    k_off: u32,
) {
    let tn = config.tn;
    let row_off = k_off * config.bs_stride() * 4;
    let base = buf * tn;
    let col_group_stride = config.col_group_stride();
    if tn.is_multiple_of(4) {
        for g in 0..(tn / 4) {
            let off = row_off + g * col_group_stride * 4;
            let r = base + g * 4;
            writeln!(
                out,
                "    ld.shared.v4.f32 {{%fb{}, %fb{}, %fb{}, %fb{}}}, [{base_reg} + {off}];",
                r,
                r + 1,
                r + 2,
                r + 3
            )
            .unwrap();
        }
    } else if tn.is_multiple_of(2) {
        for g in 0..(tn / 2) {
            let off = row_off + g * 8;
            let r = base + g * 2;
            writeln!(
                out,
                "    ld.shared.v2.f32 {{%fb{}, %fb{}}}, [{base_reg} + {off}];",
                r,
                r + 1
            )
            .unwrap();
        }
    } else {
        for j in 0..tn {
            let off = row_off + j * 4;
            writeln!(
                out,
                "    ld.shared.f32 %fb{}, [{base_reg} + {off}];",
                base + j
            )
            .unwrap();
        }
    }
}

/// Emits `TM * TN` FMAs with double-buffered SMEM preloads for `next_k` on general configs.
fn emit_general_k_step_interleaved(
    out: &mut String,
    config: &GemmF32Config,
    base_a: &str,
    base_b: &str,
    cur: u32,
    nxt: u32,
    next_k: Option<u32>,
) {
    let tm = config.tm;
    let tn = config.tn;
    let fa_off = cur * tm;
    let fb_off = cur * tn;
    let b_load_row = tm / 2;
    for i in 0..tm {
        if let Some(k_off) = next_k {
            if i == 0 {
                emit_general_lds_a(out, config, base_a, nxt, k_off);
                if tm == 1 {
                    emit_general_lds_b(out, config, base_b, nxt, k_off);
                }
            } else if i == b_load_row {
                emit_general_lds_b(out, config, base_b, nxt, k_off);
            }
        }
        for j in 0..tn {
            let c_idx = i * tn + j;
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

/// Emits 64 FMAs with double-buffered `LDS.128` preloads for `next_k`, overlapping predicated
/// next-stage `A` (`commit_a = true`, at `k = 14`) or `B` (`commit_a = false`, at `k = 15`)
/// SMEM stores across Chunks 0 and 2.
#[allow(clippy::too_many_arguments)]
fn emit_k_step_interleaved_with_sts(
    out: &mut String,
    config: &GemmF32Config,
    base_a: &str,
    base_b: &str,
    cur: u32,
    nxt: u32,
    next_k: Option<(u32, Option<&str>)>,
    as_stride: u32,
    bs_stride: u32,
    commit_a: bool,
) {
    let fa_off = cur * 8;
    let fb_off = cur * 8;
    for chunk in 0..4u32 {
        if let Some((k_off, pred)) = next_k {
            match chunk {
                0 => emit_warp_lds_a(out, base_a, nxt, 0, k_off, as_stride, pred),
                1 => emit_warp_lds_b(out, base_b, nxt, 0, k_off, bs_stride, pred),
                2 => emit_warp_lds_a(out, base_a, nxt, 1, k_off, as_stride, pred),
                _ => emit_warp_lds_b(out, base_b, nxt, 1, k_off, bs_stride, pred),
            }
        }
        if chunk == 0 || chunk == 2 {
            let step = chunk / 2;
            if commit_a {
                emit_fast_smem_store_a_step(out, config, step, Some("%p_has_next"));
            } else {
                emit_fast_smem_store_b_step(out, config, step, Some("%p_has_next"));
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

/// Emits 64 FMAs with double-buffered `LDS.128` preloads for `next_k`.
#[allow(clippy::too_many_arguments)]
fn emit_k_step_interleaved(
    out: &mut String,
    base_a: &str,
    base_b: &str,
    cur: u32,
    nxt: u32,
    next_k: Option<(u32, Option<&str>)>,
    as_stride: u32,
    bs_stride: u32,
) {
    let fa_off = cur * 8;
    let fb_off = cur * 8;
    for chunk in 0..4u32 {
        if let Some((k_off, pred)) = next_k {
            match chunk {
                0 => emit_warp_lds_a(out, base_a, nxt, 0, k_off, as_stride, pred),
                1 => emit_warp_lds_b(out, base_b, nxt, 0, k_off, bs_stride, pred),
                2 => emit_warp_lds_a(out, base_a, nxt, 1, k_off, as_stride, pred),
                _ => emit_warp_lds_b(out, base_b, nxt, 1, k_off, bs_stride, pred),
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

/// Emits the compact, exact scalar-guarded fallback loop for odd/unaligned shapes and `K % BK != 0` tails.
#[allow(clippy::too_many_arguments)]
fn emit_fallback_path(
    out: &mut String,
    config: &GemmF32Config,
    a_steps: u32,
    b_steps: u32,
    chunk_k: u32,
    split_k: bool,
    stream_k: bool,
    smem_tail_off: u32,
) {
    let bm = config.bm;
    let bn = config.bn;
    let bk = config.bk;
    let tm = config.tm;
    let tn = config.tn;
    let num_threads = config.num_threads();
    let as_stride = config.as_stride();
    let bs_stride = config.bs_stride();
    let as_stage_bytes = config.as_stage_bytes();
    let total_a_vec4 = (bm * bk) / 4;
    let total_b_vec4 = (bn * bk) / 4;
    let a_exact = total_a_vec4.is_multiple_of(num_threads);
    let b_exact = total_b_vec4.is_multiple_of(num_threads);
    let use_warp_tile = config.uses_warp_tile();
    let vec_cols = tn.is_multiple_of(4);
    let col_group_stride = config.col_group_stride();
    let k_end_reg = if split_k || stream_k {
        "%r_kend"
    } else {
        "%r_k"
    };

    writeln!(out, "\nFALLBACK_ENTRY:").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [param_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_b, [param_b];").unwrap();
    writeln!(out, "    ld.param.u32 %r_m, [param_m];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
    if split_k {
        writeln!(out, "    mov.u32 %r_t0, %ctaid.z;").unwrap();
        writeln!(out, "    ld.param.u32 %r_t1, [param_split_k];").unwrap();
        writeln!(out, "    div.u32 %r_bz, %r_t0, %r_t1;").unwrap();
        writeln!(out, "    rem.u32 %r_t5, %r_t0, %r_t1;").unwrap();
        emit_splitk_chunk_bounds(
            out,
            "%r_k",
            "%r_t1",
            "%r_t5",
            chunk_k,
            "%r_kstart",
            "%r_kend",
            "%r_t0",
            "%r_t2",
            "%r_t3",
            "%r_t4",
            "%p0",
        );
    } else if stream_k {
        writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
        writeln!(
            out,
            "    ld.shared.u32 %r_kend, [smem + {}];",
            smem_tail_off + 24
        )
        .unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    }
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs, [param_bs_a];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_a, %rd_bz, %rd_bs, %rd_a;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs, [param_bs_b];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_b, %rd_bz, %rd_bs, %rd_b;").unwrap();

    if stream_k {
        writeln!(
            out,
            "    ld.shared.u32 %r_bm, [smem + {}];",
            smem_tail_off + 12
        )
        .unwrap();
        writeln!(
            out,
            "    ld.shared.u32 %r_bn, [smem + {}];",
            smem_tail_off + 16
        )
        .unwrap();
    } else {
        emit_cta_swizzle(out, bm, bn, split_k);
    }
    emit_thread_tile_coords(out, config);
    emit_smem_read_ptrs(out, config);

    writeln!(out, "\nFALLBACK_K_LOOP:").unwrap();
    // Load A into SMEM stage 0 (scalar bounds-checked, zero-padded OOB)
    for s in 0..a_steps {
        let step_off = s * num_threads;
        if step_off == 0 {
            writeln!(out, "    mov.u32 %r_t0, %r_tid;").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_t0, %r_tid, {step_off};").unwrap();
        }
        if !a_exact {
            writeln!(out, "    setp.ge.u32 %p0, %r_t0, {total_a_vec4};").unwrap();
            writeln!(out, "    @%p0 bra FB_LA_DONE_{s};").unwrap();
        }
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %fpa_0_{c}, 0f00000000;").unwrap();
        }
        let (outer_reg, ld_reg, col_bound_reg) = if !config.transpose_lhs {
            let vpr = bk / 4;
            emit_div_rem(out, "%r_t0", vpr, "%r_t1", "%r_t2"); // t1=m_local, t2=k_vec
            writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap(); // k_local
            writeln!(out, "    mad.lo.u32 %r_sw_addr, %r_t2, {as_stride}, %r_t1;").unwrap();
            writeln!(out, "    shl.b32 %r_sw_addr, %r_sw_addr, 2;").unwrap();
            writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_sw_addr;").unwrap();
            writeln!(out, "    add.u32 %r_row, %r_bm, %r_t1;").unwrap();
            writeln!(out, "    add.u32 %r_col, %r_kbase, %r_t2;").unwrap();
            ("%r_m", "%r_k", k_end_reg)
        } else {
            let vpr = bm / 4;
            emit_div_rem(out, "%r_t0", vpr, "%r_t1", "%r_t2"); // t1=k_local, t2=m_vec
            writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap(); // m_local
            writeln!(out, "    mad.lo.u32 %r_sw_addr, %r_t1, {as_stride}, %r_t2;").unwrap();
            writeln!(out, "    shl.b32 %r_sw_addr, %r_sw_addr, 2;").unwrap();
            writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_sw_addr;").unwrap();
            writeln!(out, "    add.u32 %r_row, %r_kbase, %r_t1;").unwrap();
            writeln!(out, "    add.u32 %r_col, %r_bm, %r_t2;").unwrap();
            (k_end_reg, "%r_m", "%r_m")
        };

        writeln!(out, "    setp.ge.u32 %p0, %r_row, {outer_reg};").unwrap();
        writeln!(out, "    @%p0 bra FB_LA_STORE_{s};").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, {ld_reg}, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_a, %rd_elem;").unwrap();
        for c in 0..4u32 {
            if c == 0 {
                writeln!(out, "    setp.lt.u32 %p0, %r_col, {col_bound_reg};").unwrap();
                writeln!(out, "    @%p0 ld.global.f32 %fpa_0_0, [%rd_addr];").unwrap();
            } else {
                writeln!(out, "    add.u32 %r_col_c, %r_col, {c};").unwrap();
                writeln!(out, "    setp.lt.u32 %p0, %r_col_c, {col_bound_reg};").unwrap();
                writeln!(
                    out,
                    "    @%p0 ld.global.f32 %fpa_0_{c}, [%rd_addr + {}];",
                    c * 4
                )
                .unwrap();
            }
        }
        writeln!(out, "FB_LA_STORE_{s}:").unwrap();
        if !config.transpose_lhs {
            for c in 0..4u32 {
                let off = c * as_stride * 4;
                writeln!(out, "    st.shared.f32 [%r_sw_addr + {off}], %fpa_0_{c};").unwrap();
            }
        } else {
            writeln!(
                out,
                "    st.shared.v4.f32 [%r_sw_addr], {{%fpa_0_0, %fpa_0_1, %fpa_0_2, %fpa_0_3}};"
            )
            .unwrap();
        }
        if !a_exact {
            writeln!(out, "FB_LA_DONE_{s}:").unwrap();
        }
    }

    // Load B into SMEM stage 0 (scalar bounds-checked, zero-padded OOB)
    for s in 0..b_steps {
        let step_off = s * num_threads;
        if step_off == 0 {
            writeln!(out, "    mov.u32 %r_t0, %r_tid;").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_t0, %r_tid, {step_off};").unwrap();
        }
        if !b_exact {
            writeln!(out, "    setp.ge.u32 %p0, %r_t0, {total_b_vec4};").unwrap();
            writeln!(out, "    @%p0 bra FB_LB_DONE_{s};").unwrap();
        }
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %fpb_0_{c}, 0f00000000;").unwrap();
        }
        let (outer_reg, ld_reg, col_bound_reg) = if !config.transpose_rhs {
            let vpr = bn / 4;
            emit_div_rem(out, "%r_t0", vpr, "%r_t1", "%r_t2"); // t1=k_local, t2=n_vec
            writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap(); // n_local
            writeln!(out, "    mad.lo.u32 %r_sw_addr, %r_t1, {bs_stride}, %r_t2;").unwrap();
            writeln!(out, "    shl.b32 %r_sw_addr, %r_sw_addr, 2;").unwrap();
            writeln!(out, "    add.u32 %r_sw_addr, %r_sw_addr, {as_stage_bytes};").unwrap();
            writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_sw_addr;").unwrap();
            writeln!(out, "    add.u32 %r_row, %r_kbase, %r_t1;").unwrap();
            writeln!(out, "    add.u32 %r_col, %r_bn, %r_t2;").unwrap();
            (k_end_reg, "%r_n", "%r_n")
        } else {
            let vpr = bk / 4;
            emit_div_rem(out, "%r_t0", vpr, "%r_t1", "%r_t2"); // t1=n_local, t2=k_vec
            writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap(); // k_local
            writeln!(out, "    mad.lo.u32 %r_sw_addr, %r_t2, {bs_stride}, %r_t1;").unwrap();
            writeln!(out, "    shl.b32 %r_sw_addr, %r_sw_addr, 2;").unwrap();
            writeln!(out, "    add.u32 %r_sw_addr, %r_sw_addr, {as_stage_bytes};").unwrap();
            writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_sw_addr;").unwrap();
            writeln!(out, "    add.u32 %r_row, %r_bn, %r_t1;").unwrap();
            writeln!(out, "    add.u32 %r_col, %r_kbase, %r_t2;").unwrap();
            ("%r_n", "%r_k", k_end_reg)
        };

        writeln!(out, "    setp.ge.u32 %p0, %r_row, {outer_reg};").unwrap();
        writeln!(out, "    @%p0 bra FB_LB_STORE_{s};").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, {ld_reg}, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_b, %rd_elem;").unwrap();
        for c in 0..4u32 {
            if c == 0 {
                writeln!(out, "    setp.lt.u32 %p0, %r_col, {col_bound_reg};").unwrap();
                writeln!(out, "    @%p0 ld.global.f32 %fpb_0_0, [%rd_addr];").unwrap();
            } else {
                writeln!(out, "    add.u32 %r_col_c, %r_col, {c};").unwrap();
                writeln!(out, "    setp.lt.u32 %p0, %r_col_c, {col_bound_reg};").unwrap();
                writeln!(
                    out,
                    "    @%p0 ld.global.f32 %fpb_0_{c}, [%rd_addr + {}];",
                    c * 4
                )
                .unwrap();
            }
        }
        writeln!(out, "FB_LB_STORE_{s}:").unwrap();
        if !config.transpose_rhs {
            writeln!(
                out,
                "    st.shared.v4.f32 [%r_sw_addr], {{%fpb_0_0, %fpb_0_1, %fpb_0_2, %fpb_0_3}};"
            )
            .unwrap();
        } else {
            for c in 0..4u32 {
                let off = c * bs_stride * 4;
                writeln!(out, "    st.shared.f32 [%r_sw_addr + {off}], %fpb_0_{c};").unwrap();
            }
        }
        if !b_exact {
            writeln!(out, "FB_LB_DONE_{s}:").unwrap();
        }
    }

    writeln!(out, "    bar.sync 0;").unwrap();

    // Compact rolled inner K-loop over 0..BK
    writeln!(out, "    mov.u32 %r_kk, 0;").unwrap();
    writeln!(out, "    mov.u32 %r_wr_a, %r_rd_a;").unwrap();
    writeln!(out, "    mov.u32 %r_wr_b, %r_rd_b;").unwrap();
    writeln!(out, "FB_INNER_LOOP:").unwrap();
    if use_warp_tile {
        writeln!(
            out,
            "    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%r_wr_a];"
        )
        .unwrap();
        writeln!(
            out,
            "    ld.shared.v4.f32 {{%fa4, %fa5, %fa6, %fa7}}, [%r_wr_a + 64];"
        )
        .unwrap();
        writeln!(
            out,
            "    ld.shared.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%r_wr_b];"
        )
        .unwrap();
        writeln!(
            out,
            "    ld.shared.v4.f32 {{%fb4, %fb5, %fb6, %fb7}}, [%r_wr_b + 128];"
        )
        .unwrap();
    } else {
        if tm.is_multiple_of(4) {
            for g in 0..(tm / 4) {
                let off = g * 16;
                let i0 = g * 4;
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%fa{}, %fa{}, %fa{}, %fa{}}}, [%r_wr_a + {off}];",
                    i0,
                    i0 + 1,
                    i0 + 2,
                    i0 + 3
                )
                .unwrap();
            }
        } else {
            for i in 0..tm {
                writeln!(out, "    ld.shared.f32 %fa{i}, [%r_wr_a + {}];", i * 4).unwrap();
            }
        }
        if vec_cols {
            for g in 0..(tn / 4) {
                let off = g * col_group_stride * 4;
                let j0 = g * 4;
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%fb{}, %fb{}, %fb{}, %fb{}}}, [%r_wr_b + {off}];",
                    j0,
                    j0 + 1,
                    j0 + 2,
                    j0 + 3
                )
                .unwrap();
            }
        } else {
            for j in 0..tn {
                writeln!(out, "    ld.shared.f32 %fb{j}, [%r_wr_b + {}];", j * 4).unwrap();
            }
        }
    }
    for i in 0..tm {
        for j in 0..tn {
            let c_idx = i * tn + j;
            writeln!(out, "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{j}, %fc{c_idx};").unwrap();
        }
    }
    writeln!(out, "    add.u32 %r_wr_a, %r_wr_a, {};", as_stride * 4).unwrap();
    writeln!(out, "    add.u32 %r_wr_b, %r_wr_b, {};", bs_stride * 4).unwrap();
    writeln!(out, "    add.u32 %r_kk, %r_kk, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_kk, {bk};").unwrap();
    writeln!(out, "    @%p0 bra FB_INNER_LOOP;").unwrap();

    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    add.u32 %r_kbase, %r_kbase, {bk};").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_kbase, {k_end_reg};").unwrap();
    writeln!(out, "    @%p0 bra FALLBACK_K_LOOP;").unwrap();
}

/// Emits the fused epilogue, reloading output parameters so they are not live across the K-loop.
fn emit_epilogue(
    out: &mut String,
    config: &GemmF32Config,
    split_k: bool,
    stream_k: bool,
    smem_tail_off: u32,
) {
    let bm = config.bm;
    let bn = config.bn;
    let tm = config.tm;
    let tn = config.tn;
    let has_bias = !split_k && !stream_k && config.epilogue.has_bias();
    let use_warp_tile = config.uses_warp_tile();
    let vec_cols = tn.is_multiple_of(4);
    let col_group_stride = config.col_group_stride();
    let out_elem_bytes = if split_k || stream_k {
        4u32
    } else {
        config.epilogue.output_elem_bytes() as u32
    };

    writeln!(out, "\nEPILOGUE:").unwrap();
    writeln!(out, "    ld.param.u64 %rd_c, [param_c];").unwrap();
    if has_bias {
        writeln!(out, "    ld.param.u64 %rd_bias, [param_bias];").unwrap();
    }
    writeln!(out, "    ld.param.u32 %r_m, [param_m];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    if split_k {
        writeln!(out, "    mov.u32 %r_t0, %ctaid.z;").unwrap();
        writeln!(out, "    ld.param.u32 %r_t1, [param_split_k];").unwrap();
        writeln!(out, "    div.u32 %r_t2, %r_t0, %r_t1;").unwrap();
        writeln!(out, "    ld.param.u32 %r_t1, [param_use_atomic];").unwrap();
        writeln!(out, "    setp.ne.u32 %p_atomic, %r_t1, 0;").unwrap();
        writeln!(out, "    selp.u32 %r_bz, %r_t2, %r_t0, %p_atomic;").unwrap();
    } else if stream_k {
        writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
        writeln!(
            out,
            "    ld.shared.u32 %r_t0, [smem + {}];",
            smem_tail_off + 8
        )
        .unwrap();
        writeln!(out, "    setp.eq.u32 %p_atomic, %r_t0, 0;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    }
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs, [param_bs_c];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_c, %rd_bz, %rd_bs, %rd_c;").unwrap();

    if stream_k {
        writeln!(
            out,
            "    ld.shared.u32 %r_bm, [smem + {}];",
            smem_tail_off + 12
        )
        .unwrap();
        writeln!(
            out,
            "    ld.shared.u32 %r_bn, [smem + {}];",
            smem_tail_off + 16
        )
        .unwrap();
    } else {
        emit_cta_swizzle(out, bm, bn, split_k);
    }
    emit_thread_tile_coords(out, config);

    // Precompute base M row (%r_t4) and base N col (%r_t5) for this thread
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

    // Load bias vector if required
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

    // Scalar bounds-checked epilogue store (all 8 epilogues and arbitrary shapes/alignment).
    // Intentionally avoids st.global.v4.f32 on %fc[i*8 + 0..3]: vector stores force ptxas to
    // pin accumulators into 4-aligned register tuples that collide with 4-aligned ld.shared.v4
    // %fb[0..3] register banks on every FFMA on Maxwell/Pascal (~0.7 TFLOPS penalty).
    for i in 0..tm {
        let row_off = epilogue_row_offset(use_warp_tile, i);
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
            if split_k || stream_k {
                writeln!(out, "    @%p_atomic red.global.add.f32 [%rd_addr], {val_reg};").unwrap();
                writeln!(out, "    @!%p_atomic st.global.f32 [%rd_addr], {val_reg};").unwrap();
            } else {
                let bias_reg = has_bias.then(|| format!("%fbias{j}"));
                emit_epilogue_store(
                    out,
                    config.epilogue,
                    &val_reg,
                    bias_reg.as_deref(),
                    "%rd_addr",
                );
            }
            writeln!(out, "EP_SKIP_{i}_{j}:").unwrap();
        }
        writeln!(out, "EP_ROW_DONE_{i}:").unwrap();
    }
    if stream_k {
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    bra SK_TILE_LOOP;").unwrap();
    }
}

#[inline]
const fn epilogue_row_offset(use_warp_tile: bool, i: u32) -> u32 {
    if use_warp_tile {
        (i / 4) * 16 + (i % 4)
    } else {
        i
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
        let cfg = GemmF32Config::default();
        assert_eq!(cfg.bm, 128);
        assert_eq!(cfg.bn, 128);
        assert_eq!(cfg.bk, 16);
        assert_eq!(cfg.tm, 8);
        assert_eq!(cfg.tn, 8);
        assert_eq!(cfg.num_threads(), 256);
        assert_eq!(cfg.smem_bytes(), 33_792);
        assert!(cfg.smem_bytes() <= cfg.target.max_smem_per_block());
        assert!(2 * cfg.smem_bytes() <= cfg.target.max_smem_per_sm());
    }

    #[test]
    fn jit_stats_keep_128_regs_zero_spills_25pct_occ_across_transposes() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        for (t_lhs, t_rhs, mode) in [
            (false, false, "NN"),
            (false, true, "NT"),
            (true, false, "TN"),
            (true, true, "TT"),
        ] {
            for ep in [EpilogueKind::None, EpilogueKind::BiasSiLU] {
                for target in [TargetArch::Sm61, TargetArch::Sm52] {
                    let cfg = GemmF32Config::baseline(t_lhs, t_rhs, ep, target);
                    let kernel = GemmF32Kernel::compile(&ctx, cfg).expect("compile gemm_f32");
                    let stats = kernel.jit_stats();
                    let regs = stats.registers.expect("regs reported");
                    let spills = stats.spill_stores_bytes.unwrap_or(0)
                        + stats.spill_loads_bytes.unwrap_or(0);
                    let occ = kernel.occupancy().expect("occupancy");
                    eprintln!(
                        "[JIT] gemm_f32 {mode} {ep:?} {target}: regs={regs} spills={spills} smem={} occ={:.1}%",
                        cfg.smem_bytes(),
                        occ.percent()
                    );
                    assert!(
                        regs <= 128,
                        "{mode} {ep:?} {target} exceeded 128 regs: {regs}"
                    );
                    assert_eq!(spills, 0, "{mode} {ep:?} {target} spilled: {spills}");
                    assert_eq!(
                        occ.active_blocks_per_sm, 2,
                        "{mode} {ep:?} {target} lost 2 CTAs/SM occupancy"
                    );

                    // Verify Persistent Stream-K Large (& LargeBk32 for NT/TT) + ZeroSplits when ep == None
                    if ep == EpilogueKind::None {
                        let (sk_st, sk_t, sk_sm) =
                            kernel.streamk_jit_stats().expect("streamk compiled");
                        let sk_regs = sk_st.registers.expect("streamk regs");
                        let sk_spills = sk_st.spill_stores_bytes.unwrap_or(0)
                            + sk_st.spill_loads_bytes.unwrap_or(0);
                        let sk_stack = sk_st.stack_frame_bytes.unwrap_or(0);
                        let sk_occ = crate::arch::compute_occupancy(target, sk_t, sk_regs, sk_sm);
                        eprintln!(
                            "[JIT] gemm_f32 StreamK {mode} {target}: regs={sk_regs} spills={sk_spills} stack={sk_stack} smem={sk_sm} occ={:.1}%",
                            sk_occ.percent()
                        );
                        assert!(
                            sk_regs <= 128,
                            "StreamK {mode} {target} exceeded 128 regs: {sk_regs}"
                        );
                        assert_eq!(sk_spills, 0, "StreamK {mode} {target} spilled: {sk_spills}");
                        assert_eq!(sk_stack, 0, "StreamK {mode} {target} used stack: {sk_stack}");
                        assert_eq!(sk_sm, 33_856);
                        assert_eq!(
                            sk_occ.active_blocks_per_sm, 2,
                            "StreamK {mode} {target} lost 2 CTAs/SM occupancy"
                        );

                        if t_rhs {
                            let (b32_st, b32_t, b32_sm) =
                                kernel.streamk_bk32_jit_stats().expect("bk32 streamk");
                            let b32_regs = b32_st.registers.expect("bk32 streamk regs");
                            let b32_spills = b32_st.spill_stores_bytes.unwrap_or(0)
                                + b32_st.spill_loads_bytes.unwrap_or(0);
                            let b32_stack = b32_st.stack_frame_bytes.unwrap_or(0);
                            let b32_occ =
                                crate::arch::compute_occupancy(target, b32_t, b32_regs, b32_sm);
                            eprintln!(
                                "[JIT] gemm_f32 StreamK-Bk32 {mode} {target}: regs={b32_regs} spills={b32_spills} stack={b32_stack} smem={b32_sm} occ={:.1}%",
                                b32_occ.percent()
                            );
                            let (dp_st, dp_t, dp_sm) =
                                kernel.variant_jit_stats(GemmF32Variant::LargeBk32);
                            let (skp_st, skp_t, skp_sm) =
                                kernel.variant_splitk_jit_stats(GemmF32Variant::LargeBk32);
                            eprintln!(
                                "[JIT] gemm_f32 DP-Bk32 {mode} {target}: regs={:?} spills={} stack={} smem={dp_sm} occ={:.1}%",
                                dp_st.registers,
                                dp_st.spill_stores_bytes.unwrap_or(0) + dp_st.spill_loads_bytes.unwrap_or(0),
                                dp_st.stack_frame_bytes.unwrap_or(0),
                                crate::arch::compute_occupancy(target, dp_t, dp_st.registers.unwrap_or(0), dp_sm).percent()
                            );
                            eprintln!(
                                "[JIT] gemm_f32 SplitK-Bk32 {mode} {target}: regs={:?} spills={} stack={} smem={skp_sm} occ={:.1}%",
                                skp_st.registers,
                                skp_st.spill_stores_bytes.unwrap_or(0) + skp_st.spill_loads_bytes.unwrap_or(0),
                                skp_st.stack_frame_bytes.unwrap_or(0),
                                crate::arch::compute_occupancy(target, skp_t, skp_st.registers.unwrap_or(0), skp_sm).percent()
                            );
                            assert!(
                                b32_regs <= 128,
                                "StreamK-Bk32 {mode} {target} exceeded 128 regs: {b32_regs}"
                            );
                            assert_eq!(b32_spills, 0, "StreamK-Bk32 {mode} {target} spilled: {b32_spills}");
                            assert_eq!(b32_stack, 0, "StreamK-Bk32 {mode} {target} stack: {b32_stack}");
                            assert_eq!(b32_sm, 42_304);
                            assert_eq!(b32_occ.active_blocks_per_sm, 2);
                        }

                        let z_st = kernel.streamk_zero_jit_stats().expect("streamk zero");
                        assert_eq!(
                            z_st.spill_stores_bytes.unwrap_or(0)
                                + z_st.spill_loads_bytes.unwrap_or(0),
                            0
                        );
                        assert_eq!(z_st.stack_frame_bytes.unwrap_or(0), 0);
                    }

                    // Verify companion Skinny16, Skinny32, and (for NT/TT) LargeBk32 variants
                    for variant in [
                        GemmF32Variant::Skinny16,
                        GemmF32Variant::Skinny32,
                        GemmF32Variant::LargeBk32,
                    ] {
                        if variant == GemmF32Variant::LargeBk32 && !t_rhs {
                            continue;
                        }
                        let (vst, vthreads, vsmem) = kernel.variant_jit_stats(variant);
                        let vregs = vst.registers.expect("variant regs reported");
                        let vspills = vst.spill_stores_bytes.unwrap_or(0)
                            + vst.spill_loads_bytes.unwrap_or(0);
                        let vocc = crate::arch::compute_occupancy(target, vthreads, vregs, vsmem);
                        eprintln!(
                            "[JIT] gemm_f32 {variant:?} {mode} {ep:?} {target}: regs={vregs} spills={vspills} smem={vsmem} occ={:.1}%",
                            vocc.percent()
                        );
                        assert!(
                            vregs <= 128,
                            "{variant:?} {mode} {ep:?} {target} exceeded 128 regs: {vregs}"
                        );
                        assert_eq!(
                            vspills, 0,
                            "{variant:?} {mode} {ep:?} {target} spilled: {vspills}"
                        );
                        assert!(
                            vocc.active_blocks_per_sm >= 2,
                            "{variant:?} {mode} {ep:?} {target} occupancy < 2 CTAs/SM"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn variant_dispatch_rules_match_expected_regimes() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let k_nn = GemmF32Kernel::compile(
            &ctx,
            GemmF32Config::baseline(false, false, EpilogueKind::None, TargetArch::Sm61),
        )
        .expect("compile NN");
        let k_nt = GemmF32Kernel::compile(
            &ctx,
            GemmF32Config::baseline(false, true, EpilogueKind::None, TargetArch::Sm61),
        )
        .expect("compile NT");

        assert_eq!(k_nn.select_variant(1, 4096, 4096, 1), GemmF32Variant::Skinny16);
        assert_eq!(k_nn.select_variant(16, 4096, 4096, 1), GemmF32Variant::Skinny16);
        assert_eq!(k_nt.select_variant(16, 4096, 4096, 1), GemmF32Variant::Skinny16);
        assert_eq!(k_nn.select_variant(17, 4096, 4096, 1), GemmF32Variant::Skinny32);
        assert_eq!(k_nn.select_variant(32, 4096, 4096, 1), GemmF32Variant::Skinny32);
        assert_eq!(k_nt.select_variant(32, 4096, 4096, 1), GemmF32Variant::Skinny32);

        // Low-CTA large-B NT (>= 64 MB) dispatches to LargeBk32; NN stays on Large
        assert_eq!(k_nt.select_variant(128, 4096, 11008, 1), GemmF32Variant::LargeBk32);
        assert_eq!(k_nt.select_variant(128, 4096, 6144, 1), GemmF32Variant::LargeBk32);
        assert_eq!(k_nt.select_variant(128, 4096, 4096, 1), GemmF32Variant::LargeBk32);
        assert_eq!(k_nn.select_variant(128, 4096, 11008, 1), GemmF32Variant::Large);

        // Smaller-B or well-balanced shapes stay on Large (zero regression)
        assert_eq!(k_nt.select_variant(128, 2048, 4096, 1), GemmF32Variant::Large);
        assert_eq!(k_nt.select_variant(256, 4096, 11008, 1), GemmF32Variant::Large);
        assert_eq!(k_nt.select_variant(512, 4096, 4096, 1), GemmF32Variant::Large);
        assert_eq!(k_nt.select_variant(2048, 2048, 5504, 1), GemmF32Variant::Large);
        assert_eq!(k_nt.select_variant(4096, 4096, 4096, 1), GemmF32Variant::Large);
    }

    #[test]
    fn large_bk32_matches_cpu_ref_across_aligned_tail_and_odd_shapes() {
        use xla_runtime::StreamKind;

        let ctx = DeviceContext::new(0).expect("CUDA init");
        let stream = ctx.stream(StreamKind::Compute);
        let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");

        for (t_lhs, t_rhs) in [(false, true), (true, true)] {
            for ep in [EpilogueKind::None, EpilogueKind::BiasSiLU] {
                let base_cfg = GemmF32Config::baseline(t_lhs, t_rhs, ep, TargetArch::Sm61);
                let sub = compile_sub_kernel(&ctx, base_cfg, false, true, false, false)
                    .expect("compile split_stage_bk32");

                for &(m, n, k) in &[
                    (128u32, 128u32, 64u32),
                    (128, 128, 48),
                    (131, 129, 67),
                    (37, 53, 35),
                    (64, 64, 17),
                ] {
                    let a_f32: Vec<f32> = (0..(m * k) as usize)
                        .map(|i| ((i * 37 + 11) % 97) as f32 * 0.02 - 1.0)
                        .collect();
                    let b_f32: Vec<f32> = (0..(k * n) as usize)
                        .map(|i| ((i * 53 + 7) % 89) as f32 * 0.02 - 0.9)
                        .collect();
                    let bias_f32: Vec<f32> = (0..n as usize)
                        .map(|i| ((i * 19 + 3) % 41) as f32 * 0.05 - 1.0)
                        .collect();

                    arena.reset();
                    let a_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(a_f32.as_ptr().cast(), a_f32.len() * 4)
                    };
                    let b_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(b_f32.as_ptr().cast(), b_f32.len() * 4)
                    };
                    let bias_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(bias_f32.as_ptr().cast(), bias_f32.len() * 4)
                    };
                    let da = arena.alloc_aligned(a_bytes.len()).unwrap();
                    let db = arena.alloc_aligned(b_bytes.len()).unwrap();
                    let dc = arena.alloc_aligned((m * n) as usize * 4).unwrap();
                    let dbias = arena.alloc_aligned(bias_bytes.len()).unwrap();
                    unsafe {
                        arena.copy_htod_async(da, a_bytes, stream).unwrap();
                        arena.copy_htod_async(db, b_bytes, stream).unwrap();
                        arena.copy_htod_async(dbias, bias_bytes, stream).unwrap();
                    }
                    arena.memset_zero_async(dc, stream).unwrap();

                    let mut pa = arena.device_ptr(da).unwrap();
                    let mut pb = arena.device_ptr(db).unwrap();
                    let mut pc = arena.device_ptr(dc).unwrap();
                    let mut pbias = arena.device_ptr(dbias).unwrap();
                    let mut mm = m;
                    let mut nn = n;
                    let mut kk = k;
                    let mut bsa = 0u64;
                    let mut bsb = 0u64;
                    let mut bsc = 0u64;
                    let grid = [n.div_ceil(sub.bn), m.div_ceil(sub.bm), 1];
                    let block = [sub.num_threads, 1, 1];
                    if ep.has_bias() {
                        let mut params: [*mut c_void; 10] = [
                            (&mut pa as *mut u64).cast(),
                            (&mut pb as *mut u64).cast(),
                            (&mut pc as *mut u64).cast(),
                            (&mut pbias as *mut u64).cast(),
                            (&mut mm as *mut u32).cast(),
                            (&mut nn as *mut u32).cast(),
                            (&mut kk as *mut u32).cast(),
                            (&mut bsa as *mut u64).cast(),
                            (&mut bsb as *mut u64).cast(),
                            (&mut bsc as *mut u64).cast(),
                        ];
                        unsafe { sub.kernel.launch(stream, grid, block, 0, &mut params).unwrap() };
                    } else {
                        let mut params: [*mut c_void; 9] = [
                            (&mut pa as *mut u64).cast(),
                            (&mut pb as *mut u64).cast(),
                            (&mut pc as *mut u64).cast(),
                            (&mut mm as *mut u32).cast(),
                            (&mut nn as *mut u32).cast(),
                            (&mut kk as *mut u32).cast(),
                            (&mut bsa as *mut u64).cast(),
                            (&mut bsb as *mut u64).cast(),
                            (&mut bsc as *mut u64).cast(),
                        ];
                        unsafe { sub.kernel.launch(stream, grid, block, 0, &mut params).unwrap() };
                    }
                    let mut out_bytes = vec![0u8; (m * n) as usize * 4];
                    unsafe { arena.copy_dtoh_async(&mut out_bytes, dc, stream).unwrap() };
                    stream.synchronize().unwrap();
                    let gpu: Vec<f32> = out_bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f32::from_le_bytes(c))
                        .collect();

                    for r in 0..m as usize {
                        for c in 0..n as usize {
                            let mut acc = 0.0f64;
                            for p in 0..k as usize {
                                let av = if t_lhs {
                                    a_f32[p * (m as usize) + r]
                                } else {
                                    a_f32[r * (k as usize) + p]
                                };
                                let bv = if t_rhs {
                                    b_f32[c * (k as usize) + p]
                                } else {
                                    b_f32[p * (n as usize) + c]
                                };
                                acc += f64::from(av) * f64::from(bv);
                            }
                            let mut expected = acc as f32;
                            if ep == EpilogueKind::BiasSiLU {
                                let x = expected + bias_f32[c];
                                expected = x / (1.0 + (-x).exp());
                            }
                            let got = gpu[r * (n as usize) + c];
                            let err = (got - expected).abs();
                            assert!(
                                err <= 1e-3 + 1e-3 * expected.abs(),
                                "LargeBk32 mismatch t_lhs={t_lhs} t_rhs={t_rhs} ep={ep:?} {m}x{n}x{k} ({r},{c}): got={got} expected={expected} err={err}"
                            );
                        }
                    }
                }
            }
        }
    }
}
