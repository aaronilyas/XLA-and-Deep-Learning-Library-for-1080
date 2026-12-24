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
use crate::splitk::{
    emit_splitk_chunk_bounds, emit_streamk_loop_header, lcm_u32, memset_c_for_atomic_splitk,
    splitk_workspace_bytes, SplitKReduceKernel, StreamKPlan, StreamKZeroSplitsKernel,
    STREAMK_SMEM_TAIL_BYTES,
};

/// CTA super-tile group height along `M` for 2D L2 cache swizzling.
const SWIZZLE_GROUP_M: u32 = 8;

/// Maximum `M` dispatched to the dedicated NT/NN small-batch kernel (`2 <= M <= 8`).
const GEMV_BATCH_MAX_M: u32 = 8;
/// Maximum `M` dispatched to the skinny-M `32x256x16` tiled Q4 GEMM kernel.
const SKINNY_MAX_M: u32 = 64;

/// Dedicated `M == 1` NT Q4 GEMV (`8` warps = `256` threads, `1` col/warp = `8` cols/CTA,
/// `512` CTAs at `N = 4096`, double-buffered XOR-swizzled bank-conflict-free SMEM `As[2][1024]`
/// = `8,192 B`, 3-stage asynchronous `ld.global.cs.v4.u32` weight ring (`1,536 B/warp` in ring,
/// `1,024 B/warp` always in flight ahead of compute, `0` register `mov`s, `0` `mul.wide` in K-loop),
/// L1-bypass `.cg` scales so `A` (`nc.v4.f32`) owns Pascal's 24 KB L1/Tex without eviction while
/// `g64+` scales stay L2-resident, `<= 60` regs (`0` spills) = `50.0%` occ on `sm_61` & `sm_52`).
const GEMV1_NT_WARPS_PER_CTA: u32 = 8;
const GEMV1_NT_COLS_PER_WARP: u32 = 1;
const GEMV1_NT_BN: u32 = GEMV1_NT_WARPS_PER_CTA * GEMV1_NT_COLS_PER_WARP;
const GEMV1_NT_THREADS: u32 = GEMV1_NT_WARPS_PER_CTA * 32;
const GEMV1_NT_SMEM_BYTES: u32 = 2 * 1024 * 4;

/// Dedicated `M == 1` NN Q4 GEMV (`BN = 256`, `16` N-lanes x `64` K-threads = `1024` threads,
/// `ld.global.cs.v2.u32` = `8 B = 16` nibbles/thread -> `16 * 8 B = 128 B` FULL cache line
/// contiguous per row `k` + `32 B` FULL scale sector for g32, 3-stage ring software-pipelined
/// K-prefetch with hoisted strides = `512 B/warp` (`16 KB/SM`) in flight, `cg` L1-bypass scales
/// for `g32`, 1-step in-warp `shfl.sync.down` + 4-acc SMEM reduction, `<= 64` regs (`56` regs) =
/// `50%` occ with zero Split-K memset/atomic overhead at `N >= 4096`, plus Split-K along `grid.y`
/// for narrow `N <= 3072` when `epilogue == None`).
const GEMV1_NN_BN: u32 = 256;
const GEMV1_NN_THREADS: u32 = 1024;
const GEMV1_NN_WPT: u32 = 16;
const GEMV1_NN_WARPS: u32 = GEMV1_NN_THREADS / 32;
const GEMV1_NN_SMEM_STRIDE: u32 = GEMV1_NN_BN + 4;
const GEMV1_NN_SMEM_BYTES: u32 = GEMV1_NN_WARPS * GEMV1_NN_SMEM_STRIDE * 4;

/// Batched `2 <= M <= 8` NT Q4 GEMV (`4` warps = `128` threads, `8` K-lanes (`lane & 7`) x
/// `v4.u32` (`16 B = 32` nibbles/col -> `128 B` exact cache line/col + `32 B` `g32` scale sector)
/// Batched `2 <= M <= 8` NT Q4 GEMV (`4` warps = `128` threads: `16` K-lanes x `v2.u32` = `128 B`
/// exact cache line/col + `32 B` `g32` scale sector x `8` N-subwarps x `C_t = 4` cols/thread =
/// `BN = 32` cols/CTA, `K_step = 256`). Hoists `%rd_a`/`%r_wr_a`/`%r_kbase`/`%r_smem_base`,
/// overlaps `W(next)` + `S(next)` directly into freed `%rq0..7`/`%f_s0..3` at `k_j == 15` (zero
/// extra prefetch regs, zero `mov`), overlaps `A(next)` row_half 0 behind Barrier 1, uses fast
/// `k + 256 <= kend` path, 4-const zero-shift `lop3`, XOR-swizzled `As[8 KB]` (`32` `LDS.128`/tile
/// = `16` FMAs/`LDS.128`), and 4-step `shfl.sync.down` (`8, 4, 2, 1`). Fits in `<= 72` regs, `0`
/// spills, `0` stack, `8,192 / 8,256 B` SMEM -> `7 CTAs/SM = 43.75%` occ on `sm_61` & `sm_52`.
const GEMVB_NT_WARPS_PER_CTA: u32 = 4;
const GEMVB_NT_COLS_PER_THREAD: u32 = 4;
const GEMVB_NT_BN: u32 = 32;
const GEMVB_NT_THREADS: u32 = GEMVB_NT_WARPS_PER_CTA * 32;
const GEMVB_NT_K_STEP: u32 = 256;
const GEMVB_NT_SMEM_BYTES: u32 = 8 * GEMVB_NT_K_STEP * 4;
const GEMVB_NT_STREAMK_SMEM_BYTES: u32 = GEMVB_NT_SMEM_BYTES + STREAMK_SMEM_TAIL_BYTES;
const GEMVB_NT_STREAMK_CTAS_PER_SM: u32 = 7;
const GEMVB_STREAMK_CTAS_PER_SM: u32 = 5;

/// Batched `2 <= M <= 8` NN Q4 GEMV (`4` warps = `128` threads, `32` N-lanes x `8` cols/thread
/// via `ld.global.cs.b32` = `128 B` full cache line/warp + `32 B` `g32` scale sector ->
/// `BN = 256`, 4-K-row ping-pong = `512 B/warp` in flight, zero-SHFL double-buffered
/// `As[2][64][8]` (`4,096 B`, `1 bar.sync / 64 K`) read via `2x ld.shared.v4.f32` 32-way uniform
/// broadcast with pre-scaled `A[0..M-1] * s_r`, reused as `16,640 B` (`4 x 4 x 260 x 4`) 2-step
/// reduction SMEM + `64 B` Stream-K tail = `16,704 B`, `<= 96` regs, `0` spills ->
/// `5 CTAs/SM = 20 warps/SM = 31.25%` occ on `sm_61` & `sm_52`, 100-CTA Stream-K when
/// `epilogue == None && N/256 < 80`).
const GEMVB_NN_BN: u32 = 256;
const GEMVB_NN_THREADS: u32 = 128;
const GEMVB_NN_WARPS: u32 = GEMVB_NN_THREADS / 32;
const GEMVB_NN_K_STEP: u32 = 64;
const GEMVB_NN_AS_STAGE_BYTES: u32 = GEMVB_NN_K_STEP * 8 * 4;
const GEMVB_NN_SMEM_STRIDE: u32 = 260;
/// 4 rows x 4 warps x 260 floats x 4 B = 16,640 B (+ 64 B Stream-K tail = 16,704 B -> 5 CTAs/SM).
const GEMVB_NN_SMEM_BYTES: u32 = 4 * GEMVB_NN_WARPS * GEMVB_NN_SMEM_STRIDE * 4;
const GEMVB_NN_STREAMK_SMEM_BYTES: u32 = GEMVB_NN_SMEM_BYTES + STREAMK_SMEM_TAIL_BYTES;

/// Dynamic Split-K factor for `BN = 256` NN decode kernels (`M = 1` and `2 <= M <= 8`) so narrow-N
/// shapes saturate all 20 SMs on GTX 1080 when `epilogue == EpilogueKind::None`.
/// - For `M == 1` (`BN = 256`, `1024` threads/CTA, `<= 64` regs -> `1 CTA/SM`): `N >= 4096`
///   (`>= 16` CTAs) already saturates all 8 GDDR5X memory channels at `220-235 GB/s` without
///   memset/atomic overhead, so Split-K activates for narrow `N <= 3072`
///   (`base_ctas <= 12 && k >= 1024`) targeting `20` CTAs.
#[inline]
const fn compute_nn_split_k(
    epilogue: EpilogueKind,
    ctas_n: u32,
    k: u32,
    batch: u32,
    group_size: u32,
    is_m1: bool,
) -> u32 {
    if !matches!(epilogue, EpilogueKind::None) || k < 1024 || ctas_n == 0 {
        return 1;
    }
    let eff_batch = if batch == 0 { 1 } else { batch };
    let base_ctas = ctas_n.saturating_mul(eff_batch);
    let (max_base, target_ctas) = if is_m1 { (12u32, 20u32) } else { (64u32, 128u32) };
    if base_ctas > max_base {
        return 1;
    }
    let min_k_per_split = if group_size > 256 { group_size } else { 256 };
    let raw_max = k / min_k_per_split;
    let max_splits = if raw_max < 1 {
        1
    } else if raw_max > 16 {
        16
    } else {
        raw_max
    };
    let target_splits = target_ctas.div_ceil(base_ctas);
    if target_splits < max_splits {
        if target_splits < 1 {
            1
        } else {
            target_splits
        }
    } else {
        max_splits
    }
}

/// Computes the Split-K factor for tiled `gemm_q4_f32` (`Large` / `Skinny`) on 20-SM Pascal / Maxwell.
///
/// Only activates on low-CTA shapes (`m <= 128`, `base_ctas <= 64`, `k >= 1024`,
/// `k_per_split >= max(512, 4 * chunk_k)`) so compute-bound large shapes (`512x4096^2`,
/// `2048^3`, `4096^3`) stay at `split_k == 1` with zero regression.
#[inline]
#[allow(clippy::too_many_arguments)]
const fn compute_q4_tiled_split_k(
    epilogue: EpilogueKind,
    has_workspace: bool,
    bm: u32,
    bn: u32,
    bk: u32,
    group_size: u32,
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
    if base_ctas >= 40 && base_ctas.is_multiple_of(20) {
        return 1;
    }
    let chunk_k = lcm_u32(bk, group_size);
    let min_k_split = if 512 > 4 * chunk_k { 512 } else { 4 * chunk_k };
    let max_sk_by_k = k / min_k_split;
    let max_sk = if max_sk_by_k > 8 { 8 } else { max_sk_by_k };
    if max_sk < 2 {
        return 1;
    }
    // Prefer exact multiple of 40 CTAs (>= 160 total CTAs for Skinny / >= 80 for Large)
    let min_target_ctas = if bm <= 32 { 160u64 } else { 80u64 };
    let mut best_sk = 1u32;
    let mut best_score = 0u64;
    let mut sk = 2u32;
    while sk <= max_sk {
        let total = (base_ctas as u64) * (sk as u64);
        let wave = if total >= 80 { 40u64 } else { 20u64 };
        let waves = total.div_ceil(wave);
        let eff = (total * 1000) / (waves * wave);
        let bonus = if total >= min_target_ctas && total.is_multiple_of(40) {
            250
        } else if total >= 80 && total.is_multiple_of(40) {
            200
        } else if total.is_multiple_of(20) {
            100
        } else {
            0
        };
        let score = eff + bonus;
        if score > best_score {
            best_score = score;
            best_sk = sk;
        }
        sk += 1;
    }
    best_sk
}

/// Decides whether Persistent Stream-K (`grid = (min(sm_count*2, total_work), 1, batch)`)
/// should run for `gemm_q4_f32` `Large` (`128x128x16`).
#[inline]
#[allow(clippy::too_many_arguments)]
const fn should_use_q4_stream_k(
    epilogue: EpilogueKind,
    has_workspace: bool,
    sm_count: u32,
    bm: u32,
    bn: u32,
    chunk_k: u32,
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
) -> bool {
    if has_workspace
        || !matches!(epilogue, EpilogueKind::None)
        || m <= SKINNY_MAX_M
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
    if total_tiles == 0 || wave_ctas == 0 || total_tiles > 256 {
        return false;
    }
    if total_tiles >= wave_ctas && total_tiles.is_multiple_of(wave_ctas) {
        return false;
    }
    let k_chunks = k.div_ceil(chunk_k) as u64;
    total_tiles * k_chunks >= wave_ctas * 16
}

/// Decides whether Persistent Stream-K (`grid = (min(sm_count*ctas_per_sm, total_work), 1, batch)`)
/// should run for `gemm_q4_f32` `Skinny` (`32x128x8`, 2-warp double-buf `TM=8,TN=8`, 8 CTAs/SM = 25% occ).
#[inline]
#[allow(clippy::too_many_arguments)]
const fn should_use_q4_skinny_stream_k(
    epilogue: EpilogueKind,
    has_workspace: bool,
    sm_count: u32,
    ctas_per_sm: u32,
    bm: u32,
    bn: u32,
    chunk_k: u32,
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
) -> bool {
    if has_workspace
        || !matches!(epilogue, EpilogueKind::None)
        || m <= GEMV_BATCH_MAX_M
        || m > SKINNY_MAX_M
        || n < bn
        || k < 1024
        || batch == 0
    {
        return false;
    }
    let grid_m = m.div_ceil(bm);
    let grid_n = n.div_ceil(bn);
    let total_tiles = (grid_m as u64) * (grid_n as u64);
    let wave_ctas = (sm_count as u64) * (ctas_per_sm as u64);
    if total_tiles == 0 || wave_ctas == 0 || total_tiles > 256 {
        return false;
    }
    if total_tiles >= wave_ctas && total_tiles.is_multiple_of(wave_ctas) {
        return false;
    }
    let k_chunks = k.div_ceil(chunk_k) as u64;
    total_tiles * k_chunks >= wave_ctas * 4
}

/// Decides whether 100-CTA Hybrid DP + Persistent Stream-K (`ctas_per_sm = 5`) should run for
/// `gemm_q4_f32` `GemvBatch` (`2 <= M <= 8`, NT `BN=32` or NN `BN=256`).
#[inline]
#[allow(clippy::too_many_arguments)]
const fn should_use_q4_gemvb_stream_k(
    epilogue: EpilogueKind,
    has_workspace: bool,
    transpose_rhs: bool,
    group_size: u32,
    sm_count: u32,
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
) -> bool {
    if has_workspace
        || !matches!(epilogue, EpilogueKind::None)
        || m < 2
        || m > GEMV_BATCH_MAX_M
        || n == 0
        || k == 0
        || batch == 0
    {
        return false;
    }
    let wave_ctas = (sm_count as u64) * (GEMVB_STREAMK_CTAS_PER_SM as u64);
    if wave_ctas == 0 {
        return false;
    }
    if transpose_rhs {
        let nt_wave_ctas = (sm_count as u64) * (GEMVB_NT_STREAMK_CTAS_PER_SM as u64);
        let total_tiles = n.div_ceil(GEMVB_NT_BN) as u64;
        if total_tiles == 0 || nt_wave_ctas == 0 {
            return false;
        }
        // Single-wave DP (`total_tiles <= nt_wave_ctas` and >= 75% wave fill, e.g. N=4096 -> 128/140)
        // beats 140-CTA Stream-K by +5-6% on 8x4096^2 (avoids ~4 us zero-kernel + atomic overhead);
        // activate Stream-K when underfilled (`total_tiles < 105`, e.g. narrow N <= 3072) or
        // multi-wave with a partial tail wave.
        if total_tiles <= nt_wave_ctas {
            if total_tiles * 4 >= nt_wave_ctas * 3 {
                return false;
            }
        } else if total_tiles.is_multiple_of(nt_wave_ctas) {
            return false;
        }
        let chunk_k = lcm_u32(GEMVB_NT_K_STEP, group_size);
        let k_chunks = k.div_ceil(chunk_k) as u64;
        k_chunks >= 4
    } else {
        let total_tiles = n.div_ceil(GEMVB_NN_BN) as u64;
        let k_chunks = k.div_ceil(GEMVB_NN_K_STEP) as u64;
        total_tiles > 0 && total_tiles < 80 && k_chunks >= 4
    }
}

/// Active internal kernel variant dispatched by [`GemmQ4Kernel::launch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmQ4Variant {
    /// Dedicated `M == 1` bandwidth-bound Q4 GEMV kernel (single-token LLM decode).
    Gemv,
    /// Dedicated `2 <= M <= 8` batched Q4 GEMV kernel (small-batch decode / speculative decode).
    GemvBatch,
    /// Skinny-M tiled `32x256x16` (`8x8` 4-warp single-buffered cooperative `lop3` dequant,
    /// `128` threads, `18,944 B` / `19,968 B` SMEM -> `4 CTAs/SM = 25%` occ) kernel for `M = 9..=64`.
    Skinny,
    /// Full compute-bound `128x128x16` (`8x8` warp-tiled, `256` threads) kernel for large `M`.
    Large,
}

impl GemmQ4Variant {
    /// Short human-readable label for benchmark tables and diagnostics.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            GemmQ4Variant::Gemv => "gemv",
            GemmQ4Variant::GemvBatch => "gemv_b",
            GemmQ4Variant::Skinny => "skinny",
            GemmQ4Variant::Large => "large",
        }
    }
}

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
        self.skinny_k_groups() * self.threads_m() * self.threads_n()
    }

    #[inline]
    pub const fn as_stride(&self) -> u32 {
        self.bm + 4
    }

    #[inline]
    pub const fn as_stage_bytes(&self) -> u32 {
        self.bk * self.as_stride() * 4
    }

    /// Padded float stride for dequantized fast-path `Bs[BK][bs_f32_stride]` (`BN + 4`).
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

    /// Total shared memory bytes required by this kernel (double-buffered `21,504 B` for 4-warp
    /// 2-way Split-K-in-CTA `32x128x16` NN Skinny -> `4 CTAs/SM = 25%` occ, double-buffered
    /// `43,008 B` for 8-warp 4-way Split-K-in-CTA `32x128x32` NT Skinny -> `2 CTAs/SM = 25%` occ,
    /// double-buffered `33,792 B` for `128x128x16` Large -> `2 CTAs/SM = 25%` occ, or
    /// single-buffered fallback stage, clamped to `>= 32,768 B` / `>= 16,384 B` for Skinny
    /// epilogue tree reduction).
    #[inline]
    pub const fn smem_bytes(&self) -> u32 {
        let base = if self.supports_fast_path() {
            let fast = 2 * self.fast_stage_bytes();
            let fb = self.fallback_stage_bytes();
            if fast >= fb {
                fast
            } else {
                fb
            }
        } else {
            self.fallback_stage_bytes()
        };
        let min_ep = if self.uses_skinny_nt_4k_cta() {
            32_768
        } else if self.uses_skinny_nn_2k_cta() {
            16_384
        } else {
            0
        };
        if base < min_ep {
            min_ep
        } else {
            base
        }
    }

    /// Whether this config uses `4x2` warp-level 2D register tiling (`BM=128, BN=128, TM=8, TN=8`).
    #[inline]
    const fn uses_warp_tile(&self) -> bool {
        self.bm == 128 && self.bn == 128 && self.tm == 8 && self.tn == 8
    }

    /// True for 4-warp 2-way Split-K-in-CTA `32x128x16` NN Skinny (`128` threads, `4 CTAs/SM = 25%` occ).
    #[inline]
    const fn uses_skinny_nn_2k_cta(&self) -> bool {
        self.bm == 32
            && self.bn == 128
            && self.bk == 16
            && self.tm == 8
            && self.tn == 8
            && !self.transpose_lhs
            && !self.transpose_rhs
    }

    /// True for 8-warp 4-way Split-K-in-CTA `32x128x32` NT Skinny (`256` threads, `2 CTAs/SM = 25%` occ).
    #[inline]
    const fn uses_skinny_nt_4k_cta(&self) -> bool {
        self.bm == 32
            && self.bn == 128
            && self.bk == 32
            && self.tm == 8
            && self.tn == 8
            && !self.transpose_lhs
            && self.transpose_rhs
    }

    /// Whether this config is a skinny-M `32x128` Split-K-in-CTA tile (4-warp NN or 8-warp NT).
    #[inline]
    const fn uses_skinny_tile(&self) -> bool {
        self.uses_skinny_nn_2k_cta() || self.uses_skinny_nt_4k_cta()
    }

    /// True for any Split-K-in-CTA Skinny tile (`2`-way NN `32x128x16` or `4`-way NT `32x128x32`).
    #[inline]
    const fn uses_skinny_splitk_cta(&self) -> bool {
        self.uses_skinny_tile()
    }

    /// Number of K-warp-groups per CTA (`4` for Skinny NT, `2` for Skinny NN, `1` otherwise).
    #[inline]
    const fn skinny_k_groups(&self) -> u32 {
        if self.uses_skinny_nt_4k_cta() {
            4
        } else if self.uses_skinny_nn_2k_cta() {
            2
        } else {
            1
        }
    }

    /// Whether this config uses the `8x8` warp-tiled thread layout (`128x128` or `32x128`).
    #[inline]
    const fn uses_8x8_warp_layout(&self) -> bool {
        self.uses_warp_tile() || self.uses_skinny_tile()
    }

    /// Whether this config is the tiny-M `8x64x16` (`TM=1, TN=4`, `128` threads) decode-batch tile.
    #[inline]
    const fn uses_tiny_m_tile(&self) -> bool {
        self.bm == 8
            && self.bn == 64
            && self.bk == 16
            && self.tm == 1
            && self.tn == 4
            && !self.transpose_lhs
    }

    /// True if NT can use the cooperative `lop3.b32` dequant-to-SMEM fast path.
    #[inline]
    const fn supports_nt_fast_path(&self) -> bool {
        if !self.transpose_rhs {
            return false;
        }
        if self.uses_skinny_nt_4k_cta() {
            self.group_size >= 32 && self.group_size.is_multiple_of(32)
        } else {
            self.bk == 16
                && self.group_size >= 16
                && self.group_size.is_multiple_of(16)
                && (self.uses_warp_tile() || self.uses_tiny_m_tile())
        }
    }

    /// True if NN can use the cooperative `lop3.b32` dequant-to-SMEM fast path
    /// (`128x128x16`, 4-warp `32x128x16` Skinny, or tiny-M `8x64x16` with pow2 `gs >= 8`).
    #[inline]
    const fn supports_nn_fast_path(&self) -> bool {
        !self.transpose_rhs
            && self.bk == 16
            && self.group_size >= 8
            && self.group_size.is_power_of_two()
            && (self.uses_warp_tile() || self.uses_skinny_nn_2k_cta() || self.uses_tiny_m_tile())
    }

    /// True if either NT or NN cooperative dequant-to-SMEM fast path is enabled.
    #[inline]
    const fn supports_fast_path(&self) -> bool {
        self.supports_nt_fast_path() || self.supports_nn_fast_path()
    }

    /// Split-K K-chunk alignment granularity for this kernel config.
    #[inline]
    const fn splitk_chunk_k(&self) -> u32 {
        lcm_u32(self.bk, self.group_size)
    }

    /// Persistent Stream-K K-chunk granularity (`BK=16` for Skinny NN, `BK=32` for Skinny NT,
    /// `lcm(BK, gs)` for Large).
    #[inline]
    const fn streamk_chunk_k(&self) -> u32 {
        if self.uses_skinny_splitk_cta() {
            self.bk
        } else {
            self.splitk_chunk_k()
        }
    }

    /// True if this config can compile a dedicated `M == 1` GEMV kernel.
    #[inline]
    const fn supports_gemv(&self) -> bool {
        if self.transpose_lhs || !self.uses_warp_tile() {
            return false;
        }
        if self.transpose_rhs {
            self.group_size >= 32 && self.group_size.is_multiple_of(32)
        } else {
            self.group_size >= 32 && self.group_size.is_power_of_two()
        }
    }

    /// Returns the tiny-M `8x64x16` (`1x4`, `128` threads) companion config for `2 <= M <= 8`.
    #[inline]
    pub const fn tiny_m_config(&self) -> Self {
        Self {
            bm: 8,
            bn: 64,
            bk: 16,
            tm: 1,
            tn: 4,
            group_size: self.group_size,
            transpose_lhs: self.transpose_lhs,
            transpose_rhs: self.transpose_rhs,
            epilogue: self.epilogue,
            target: self.target,
            max_registers: self.max_registers,
        }
    }

    /// Returns the Split-K-in-CTA skinny-M companion config:
    /// - NN: 4-warp 2-way `32x128x16` (`128` threads, `21,504 B` SMEM -> `4 CTAs/SM = 25%` occ)
    /// - NT: 8-warp 4-way `32x128x32` (`256` threads, `43,008 B` SMEM -> `2 CTAs/SM = 25%` occ)
    #[inline]
    pub const fn skinny_config(&self) -> Self {
        Self {
            bm: 32,
            bn: 128,
            bk: if self.transpose_rhs { 32 } else { 16 },
            tm: 8,
            tn: 8,
            group_size: self.group_size,
            transpose_lhs: self.transpose_lhs,
            transpose_rhs: self.transpose_rhs,
            epilogue: self.epilogue,
            target: self.target,
            max_registers: self.max_registers,
        }
    }

    /// Persistent Stream-K CTAs/SM for `Skinny` (`2 CTAs/SM = 40` CTAs for 8-warp NT,
    /// `4 CTAs/SM = 80` CTAs for 4-warp NN; both `25.0%` occ).
    #[inline]
    const fn skinny_streamk_ctas_per_sm(&self) -> u32 {
        if self.uses_skinny_nt_4k_cta() {
            2
        } else {
            4
        }
    }

    /// Deterministic PTX entry-point symbol name.
    pub fn kernel_name(&self) -> String {
        self.kernel_name_with_mode(false, false)
    }

    fn kernel_name_with_mode(&self, split_k: bool, stream_k: bool) -> String {
        let trans_a = if self.transpose_lhs { "t" } else { "n" };
        let trans_b = if self.transpose_rhs { "t" } else { "n" };
        let sk_suffix = if stream_k {
            "_streamk"
        } else if split_k {
            "_sk"
        } else {
            ""
        };
        format!(
            "gemm_q4_f32_{trans_a}{trans_b}_g{}_{}x{}x{}_{}x{}{sk_suffix}_{}_{}",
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

#[derive(Debug, Clone)]
struct CompiledSubKernel {
    kernel: PtxKernel,
    num_threads: u32,
    smem_bytes: u32,
    bm: u32,
    bn: u32,
}

/// Compiled `gemm_q4_f32` PTX kernel suite ready for zero-allocation launches, with automatic
/// small-M dispatch (`Gemv` / `GemvBatch` / `Skinny` / `Large`), Persistent Stream-K, and
/// unified Split-K.
#[derive(Debug, Clone)]
pub struct GemmQ4Kernel {
    config: GemmQ4Config,
    sm_count: u32,
    kernel: PtxKernel,
    ptx_source: String,
    skinny: Option<CompiledSubKernel>,
    tiny_m: Option<CompiledSubKernel>,
    gemv: Option<CompiledSubKernel>,
    gemv_batch: Option<CompiledSubKernel>,
    gemv_batch_streamk: Option<CompiledSubKernel>,
    gemv_batch_streamk_zero: Option<StreamKZeroSplitsKernel>,
    large_sk: CompiledSubKernel,
    large_streamk: Option<CompiledSubKernel>,
    streamk_zero: Option<StreamKZeroSplitsKernel>,
    skinny_sk: Option<CompiledSubKernel>,
    skinny_streamk: Option<CompiledSubKernel>,
    skinny_streamk_zero: Option<StreamKZeroSplitsKernel>,
    splitk_reduce: SplitKReduceKernel,
}

impl GemmQ4Kernel {
    /// Generates PTX for `config` (plus companion small-M GEMV, tiny-M, skinny-M, Persistent
    /// Stream-K, and Split-K kernels for standard non-transposed LHS baseline configs),
    /// JIT-compiles them on `ctx`, and looks up entry points.
    pub fn compile(ctx: &DeviceContext, config: GemmQ4Config) -> Result<Self> {
        config.validate()?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        let ptx_source = emit_gemm_q4_f32_ptx(&config)?;
        let module = PtxModule::load(ctx, &ptx_source, config.max_registers)?;
        let name = config.kernel_name();
        let kernel = module.kernel(&name)?;

        let sk_base_cfg = GemmQ4Config {
            epilogue: EpilogueKind::None,
            ..config
        };
        let sk_ptx = emit_gemm_q4_f32_ptx_impl(&sk_base_cfg, true, false)?;
        let sk_mod = PtxModule::load(ctx, &sk_ptx, sk_base_cfg.max_registers)?;
        let sk_kern = sk_mod.kernel(&sk_base_cfg.kernel_name_with_mode(true, false))?;
        let large_sk = CompiledSubKernel {
            kernel: sk_kern,
            num_threads: sk_base_cfg.num_threads(),
            smem_bytes: sk_base_cfg.smem_bytes(),
            bm: sk_base_cfg.bm,
            bn: sk_base_cfg.bn,
        };
        let splitk_reduce = SplitKReduceKernel::compile(ctx, config.epilogue, config.target)?;

        let (large_streamk, streamk_zero) =
            if config.epilogue == EpilogueKind::None && config.uses_warp_tile() {
                let st_ptx = emit_gemm_q4_f32_ptx_impl(&sk_base_cfg, false, true)?;
                let st_mod = PtxModule::load(ctx, &st_ptx, sk_base_cfg.max_registers)?;
                let st_kern = st_mod.kernel(&sk_base_cfg.kernel_name_with_mode(false, true))?;
                let st_sub = CompiledSubKernel {
                    kernel: st_kern,
                    num_threads: sk_base_cfg.num_threads(),
                    smem_bytes: align_up(sk_base_cfg.smem_bytes() as usize, 16) as u32
                        + STREAMK_SMEM_TAIL_BYTES,
                    bm: sk_base_cfg.bm,
                    bn: sk_base_cfg.bn,
                };
                let st_zero =
                    StreamKZeroSplitsKernel::compile(ctx, config.bm, config.bn, config.target)?;
                (Some(st_sub), Some(st_zero))
            } else {
                (None, None)
            };

        let (skinny, skinny_sk, skinny_streamk, skinny_streamk_zero) =
            if !config.transpose_lhs && config.uses_warp_tile() {
                let s_cfg = config.skinny_config();
                if s_cfg.validate().is_ok() {
                    let s_ptx = emit_gemm_q4_f32_ptx(&s_cfg)?;
                    let s_mod = PtxModule::load(ctx, &s_ptx, s_cfg.max_registers)?;
                    let s_kern = s_mod.kernel(&s_cfg.kernel_name())?;
                    let s_sub = CompiledSubKernel {
                        kernel: s_kern,
                        num_threads: s_cfg.num_threads(),
                        smem_bytes: s_cfg.smem_bytes(),
                        bm: s_cfg.bm,
                        bn: s_cfg.bn,
                    };
                    let s_sk_cfg = sk_base_cfg.skinny_config();
                    let s_sk_ptx = emit_gemm_q4_f32_ptx_impl(&s_sk_cfg, true, false)?;
                    let s_sk_mod = PtxModule::load(ctx, &s_sk_ptx, s_sk_cfg.max_registers)?;
                    let s_sk_kern = s_sk_mod.kernel(&s_sk_cfg.kernel_name_with_mode(true, false))?;
                    let s_sk_sub = CompiledSubKernel {
                        kernel: s_sk_kern,
                        num_threads: s_sk_cfg.num_threads(),
                        smem_bytes: s_sk_cfg.smem_bytes(),
                        bm: s_sk_cfg.bm,
                        bn: s_sk_cfg.bn,
                    };
                    let (s_st, s_zero) = if config.epilogue == EpilogueKind::None {
                        let s_st_ptx = emit_gemm_q4_f32_ptx_impl(&s_sk_cfg, false, true)?;
                        let s_st_mod = PtxModule::load(ctx, &s_st_ptx, s_sk_cfg.max_registers)?;
                        let s_st_kern =
                            s_st_mod.kernel(&s_sk_cfg.kernel_name_with_mode(false, true))?;
                        let s_st_sub = CompiledSubKernel {
                            kernel: s_st_kern,
                            num_threads: s_sk_cfg.num_threads(),
                            smem_bytes: align_up(s_sk_cfg.smem_bytes() as usize, 16) as u32
                                + STREAMK_SMEM_TAIL_BYTES,
                            bm: s_sk_cfg.bm,
                            bn: s_sk_cfg.bn,
                        };
                        let z = StreamKZeroSplitsKernel::compile(
                            ctx,
                            s_sk_cfg.bm,
                            s_sk_cfg.bn,
                            config.target,
                        )?;
                        (Some(s_st_sub), Some(z))
                    } else {
                        (None, None)
                    };
                    (Some(s_sub), Some(s_sk_sub), s_st, s_zero)
                } else {
                    (None, None, None, None)
                }
            } else {
                (None, None, None, None)
            };

        let tiny_m = if !config.transpose_lhs && config.uses_warp_tile() {
            let t_cfg = config.tiny_m_config();
            if t_cfg.validate().is_ok() {
                let t_ptx = emit_gemm_q4_f32_ptx(&t_cfg)?;
                let t_mod = PtxModule::load(ctx, &t_ptx, t_cfg.max_registers)?;
                let t_kern = t_mod.kernel(&t_cfg.kernel_name())?;
                Some(CompiledSubKernel {
                    kernel: t_kern,
                    num_threads: t_cfg.num_threads(),
                    smem_bytes: t_cfg.smem_bytes(),
                    bm: t_cfg.bm,
                    bn: t_cfg.bn,
                })
            } else {
                None
            }
        } else {
            None
        };

        let (gemv, gemv_batch, gemv_batch_streamk, gemv_batch_streamk_zero) = if config
            .supports_gemv()
        {
            let (g1_ptx, g1_name, g1_threads, g1_smem, g1_bn, g1_max_regs) =
                if config.transpose_rhs {
                    (
                        emit_gemv1_q4_nt_ptx(&config),
                        gemv_kernel_name(&config, "m1"),
                        GEMV1_NT_THREADS,
                        GEMV1_NT_SMEM_BYTES,
                        GEMV1_NT_BN,
                        config.max_registers.or(Some(56)),
                    )
                } else {
                    (
                        emit_gemv1_q4_nn_ptx(&config),
                        gemv_kernel_name(&config, "m1"),
                        GEMV1_NN_THREADS,
                        GEMV1_NN_SMEM_BYTES,
                        GEMV1_NN_BN,
                        config.max_registers.or(Some(64)),
                    )
                };
            let g1_mod = PtxModule::load(ctx, &g1_ptx, g1_max_regs)?;
            let g1_kern = g1_mod.kernel(&g1_name)?;
            let g1 = CompiledSubKernel {
                kernel: g1_kern,
                num_threads: g1_threads,
                smem_bytes: g1_smem,
                bm: 1,
                bn: g1_bn,
            };

            let (gb_ptx, gb_name, gb_threads, gb_smem, gb_bn, gb_max_regs) =
                if config.transpose_rhs {
                    (
                        emit_gemv_batch_q4_nt_ptx(&config),
                        gemv_kernel_name(&config, "mb"),
                        GEMVB_NT_THREADS,
                        GEMVB_NT_SMEM_BYTES,
                        GEMVB_NT_BN,
                        config.max_registers.or(Some(72)),
                    )
                } else {
                    (
                        emit_gemv_batch_q4_nn_ptx(&config),
                        gemv_kernel_name(&config, "mb"),
                        GEMVB_NN_THREADS,
                        GEMVB_NN_SMEM_BYTES,
                        GEMVB_NN_BN,
                        config.max_registers.or(Some(96)),
                    )
                };
            let gb_mod = PtxModule::load(ctx, &gb_ptx, gb_max_regs)?;
            let gb_kern = gb_mod.kernel(&gb_name)?;
            let gb = CompiledSubKernel {
                kernel: gb_kern,
                num_threads: gb_threads,
                smem_bytes: gb_smem,
                bm: GEMV_BATCH_MAX_M,
                bn: gb_bn,
            };

            let (gb_st, gb_zero) = if config.epilogue == EpilogueKind::None {
                let (st_ptx, st_name, st_threads, st_smem, st_bn, st_max_regs) =
                    if config.transpose_rhs {
                        (
                            emit_gemv_batch_q4_nt_ptx_impl(&config, true),
                            gemv_kernel_name(&config, "mb_streamk"),
                            GEMVB_NT_THREADS,
                            GEMVB_NT_STREAMK_SMEM_BYTES,
                            GEMVB_NT_BN,
                            config.max_registers.or(Some(72)),
                        )
                    } else {
                        (
                            emit_gemv_batch_q4_nn_ptx_impl(&config, true),
                            gemv_kernel_name(&config, "mb_streamk"),
                            GEMVB_NN_THREADS,
                            GEMVB_NN_STREAMK_SMEM_BYTES,
                            GEMVB_NN_BN,
                            config.max_registers.or(Some(96)),
                        )
                    };
                let st_mod = PtxModule::load(ctx, &st_ptx, st_max_regs)?;
                let st_kern = st_mod.kernel(&st_name)?;
                let st_sub = CompiledSubKernel {
                    kernel: st_kern,
                    num_threads: st_threads,
                    smem_bytes: st_smem,
                    bm: GEMV_BATCH_MAX_M,
                    bn: st_bn,
                };
                let st_zero = StreamKZeroSplitsKernel::compile(
                    ctx,
                    GEMV_BATCH_MAX_M,
                    st_bn,
                    config.target,
                )?;
                (Some(st_sub), Some(st_zero))
            } else {
                (None, None)
            };

            (Some(g1), Some(gb), gb_st, gb_zero)
        } else {
            (None, None, None, None)
        };

        Ok(Self {
            config,
            sm_count,
            kernel,
            ptx_source,
            skinny,
            tiny_m,
            gemv,
            gemv_batch,
            gemv_batch_streamk,
            gemv_batch_streamk_zero,
            large_sk,
            large_streamk,
            streamk_zero,
            skinny_sk,
            skinny_streamk,
            skinny_streamk_zero,
            splitk_reduce,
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

    /// Selects which compiled variant (`Gemv`, `GemvBatch`, `Skinny`, or `Large`) will execute
    /// for `(m, n, k)` assuming standard 16-byte aligned arena buffers.
    #[inline]
    pub fn select_variant(&self, m: u32, n: u32, k: u32) -> GemmQ4Variant {
        if self.can_use_gemv_shape(m, n, k) {
            GemmQ4Variant::Gemv
        } else if self.can_use_gemv_batch_shape(m, n, k)
            || (self.tiny_m.is_some() && m <= GEMV_BATCH_MAX_M)
        {
            GemmQ4Variant::GemvBatch
        } else if self.skinny.is_some() && m <= SKINNY_MAX_M {
            GemmQ4Variant::Skinny
        } else {
            GemmQ4Variant::Large
        }
    }

    #[inline]
    fn can_use_gemv_shape(&self, m: u32, n: u32, k: u32) -> bool {
        if self.gemv.is_none() || m != 1 || n == 0 || k == 0 {
            return false;
        }
        let gs = self.config.group_size;
        if self.config.transpose_rhs {
            k.is_multiple_of(gs)
        } else {
            // Only use the BN=64 NN GEMV when N and K are large enough to amortize K-reduction.
            n >= 256 && k >= 256 && n.is_multiple_of(gs)
        }
    }

    #[inline]
    fn can_use_gemv_batch_shape(&self, m: u32, n: u32, k: u32) -> bool {
        if self.gemv_batch.is_none() || !(2..=GEMV_BATCH_MAX_M).contains(&m) || n == 0 || k == 0 {
            return false;
        }
        let gs = self.config.group_size;
        if self.config.transpose_rhs {
            k.is_multiple_of(gs)
        } else {
            n >= GEMVB_NN_BN && n.is_multiple_of(gs) && k.is_multiple_of(4)
        }
    }

    /// Returns `(&JitStats, threads_per_block, smem_bytes)` for a specific variant (falling back
    /// to `Large` if the requested variant is not compiled for this config).
    #[inline]
    pub fn variant_jit_stats(&self, variant: GemmQ4Variant) -> (&JitStats, u32, u32) {
        match variant {
            GemmQ4Variant::Gemv => {
                if let Some(ref sub) = self.gemv {
                    return (sub.kernel.jit_stats(), sub.num_threads, sub.smem_bytes);
                }
            }
            GemmQ4Variant::GemvBatch => {
                if let Some(ref sub) = self.gemv_batch {
                    return (sub.kernel.jit_stats(), sub.num_threads, sub.smem_bytes);
                }
                if let Some(ref sub) = self.tiny_m {
                    return (sub.kernel.jit_stats(), sub.num_threads, sub.smem_bytes);
                }
            }
            GemmQ4Variant::Skinny => {
                if let Some(ref sub) = self.skinny {
                    return (sub.kernel.jit_stats(), sub.num_threads, sub.smem_bytes);
                }
            }
            GemmQ4Variant::Large => {}
        }
        (
            self.kernel.jit_stats(),
            self.config.num_threads(),
            self.config.smem_bytes(),
        )
    }

    /// Returns occupancy metrics for a specific variant.
    pub fn variant_occupancy(&self, variant: GemmQ4Variant) -> Option<OccupancyInfo> {
        let (stats, threads, smem) = self.variant_jit_stats(variant);
        occupancy_from_jit_stats(self.config.target, threads, stats, smem)
    }

    /// Returns `(&JitStats, threads_per_block, smem_bytes)` for the tiled Split-K Pass-1 variant
    /// (`Skinny` or `Large`).
    #[inline]
    pub fn variant_splitk_jit_stats(&self, variant: GemmQ4Variant) -> (&JitStats, u32, u32) {
        let sub = match variant {
            GemmQ4Variant::Skinny => self.skinny_sk.as_ref().unwrap_or(&self.large_sk),
            _ => &self.large_sk,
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
    /// `Skinny` (`32x256x16`) kernel (present when `epilogue == EpilogueKind::None` and `!transpose_lhs`).
    #[inline]
    pub fn skinny_streamk_jit_stats(&self) -> Option<(&JitStats, u32, u32)> {
        self.skinny_streamk
            .as_ref()
            .map(|sub| (sub.kernel.jit_stats(), sub.num_threads, sub.smem_bytes))
    }

    /// Returns JIT statistics for the companion Stream-K split-tile zeroing kernel.
    #[inline]
    pub fn streamk_zero_jit_stats(&self) -> Option<&JitStats> {
        self.streamk_zero.as_ref().map(|z| z.jit_stats())
    }

    /// Returns JIT statistics for the companion `Skinny` (`32x256`) Stream-K split-tile zeroing kernel.
    #[inline]
    pub fn skinny_streamk_zero_jit_stats(&self) -> Option<&JitStats> {
        self.skinny_streamk_zero.as_ref().map(|z| z.jit_stats())
    }

    /// Returns `(&JitStats, threads_per_block, smem_bytes)` for the compiled Persistent Stream-K
    /// `GemvBatch` (`2 <= M <= 8`, NT `BN=32` / NN `BN=256`) kernel (present when
    /// `epilogue == EpilogueKind::None` and `supports_gemv()`).
    #[inline]
    pub fn gemv_batch_streamk_jit_stats(&self) -> Option<(&JitStats, u32, u32)> {
        self.gemv_batch_streamk
            .as_ref()
            .map(|sub| (sub.kernel.jit_stats(), sub.num_threads, sub.smem_bytes))
    }

    /// Returns JIT statistics for the companion `GemvBatch` Stream-K split-tile zeroing kernel.
    #[inline]
    pub fn gemv_batch_streamk_zero_jit_stats(&self) -> Option<&JitStats> {
        self.gemv_batch_streamk_zero
            .as_ref()
            .map(|z| z.jit_stats())
    }

    /// Returns `true` if [`Self::launch`] / [`Self::launch_with_workspace`] will dispatch
    /// Persistent Stream-K (`GemvBatch` `M=2..8`, `Skinny` `32x128x16`, or `Large` `128x128x16`)
    /// for `(m, n, k, batch)`.
    #[inline]
    pub fn uses_stream_k(&self, m: u32, n: u32, k: u32, batch: u32, has_workspace: bool) -> bool {
        if m <= GEMV_BATCH_MAX_M {
            return self.gemv_batch_streamk.is_some()
                && self.can_use_gemv_batch_shape(m, n, k)
                && should_use_q4_gemvb_stream_k(
                    self.config.epilogue,
                    has_workspace,
                    self.config.transpose_rhs,
                    self.config.group_size,
                    self.sm_count,
                    m,
                    n,
                    k,
                    batch,
                );
        }
        if m <= SKINNY_MAX_M {
            // Auto-dispatch Hybrid DP + Persistent Stream-K for BOTH Split-K-in-CTA Skinny tiles:
            // - NN (`32x128x16`, 4 warps, 4 CTAs/SM = 80 CTAs, chunk_k = 16)
            // - NT (`32x128x32`, 8 warps, 2 CTAs/SM = 40 CTAs, chunk_k = 32; falls back to
            //   DP/Split-K for batched, non-fast-path gs/K, non-None epilogues, or K < 32)
            if let Some(ref sub) = self.skinny_streamk {
                let s_cfg = self.config.skinny_config();
                if self.config.transpose_rhs
                    && (batch != 1
                        || !s_cfg.supports_nt_fast_path()
                        || !k.is_multiple_of(self.config.group_size))
                {
                    return false;
                }
                return should_use_q4_skinny_stream_k(
                    self.config.epilogue,
                    has_workspace,
                    self.sm_count,
                    s_cfg.skinny_streamk_ctas_per_sm(),
                    sub.bm,
                    sub.bn,
                    s_cfg.streamk_chunk_k(),
                    m,
                    n,
                    k,
                    batch,
                );
            }
            return false;
        }
        self.large_streamk.is_some()
            && should_use_q4_stream_k(
                self.config.epilogue,
                has_workspace,
                self.sm_count,
                self.config.bm,
                self.config.bn,
                self.config.splitk_chunk_k(),
                m,
                n,
                k,
                batch,
            )
    }

    /// Selects the Split-K factor (`1` disables Split-K) for `(m, n, k, batch)`.
    #[inline]
    pub fn select_split_k(&self, m: u32, n: u32, k: u32, batch: u32, has_workspace: bool) -> u32 {
        match self.select_variant(m, n, k) {
            GemmQ4Variant::Gemv => {
                if !self.config.transpose_rhs && !has_workspace {
                    let bn = self.gemv.as_ref().map_or(GEMV1_NN_BN, |s| s.bn);
                    compute_nn_split_k(
                        self.config.epilogue,
                        n.div_ceil(bn),
                        k,
                        batch,
                        self.config.group_size,
                        true,
                    )
                } else {
                    1
                }
            }
            GemmQ4Variant::GemvBatch => 1,
            GemmQ4Variant::Skinny => {
                let s_cfg = self.config.skinny_config();
                let (bm, bn, bk) = self
                    .skinny
                    .as_ref()
                    .map_or((self.config.bm, self.config.bn, self.config.bk), |s| {
                        (s.bm, s.bn, s_cfg.bk)
                    });
                compute_q4_tiled_split_k(
                    self.config.epilogue,
                    has_workspace,
                    bm,
                    bn,
                    bk,
                    self.config.group_size,
                    m,
                    n,
                    k,
                    batch,
                )
            }
            GemmQ4Variant::Large => compute_q4_tiled_split_k(
                self.config.epilogue,
                has_workspace,
                self.config.bm,
                self.config.bn,
                self.config.bk,
                self.config.group_size,
                m,
                n,
                k,
                batch,
            ),
        }
    }

    /// Returns the workspace size in bytes needed to run 2-pass Split-K reduction for `(m, n, k, batch)`
    /// (`0` if the heuristic selects `split_k == 1` or the shape uses dedicated GEMV).
    #[inline]
    pub fn splitk_workspace_bytes(&self, m: u32, n: u32, k: u32, batch: u32) -> usize {
        let sk = self.select_split_k(m, n, k, batch, true);
        splitk_workspace_bytes(batch, m, n, sk)
    }

    /// Returns `(&JitStats, threads_per_block, smem_bytes, variant)` for the kernel variant that
    /// `launch` dispatches for shape `(m, n, k)`.
    #[inline]
    pub fn jit_stats_for(&self, m: u32, n: u32, k: u32) -> (&JitStats, u32, u32, GemmQ4Variant) {
        if self.uses_stream_k(m, n, k, 1, false) {
            if m <= GEMV_BATCH_MAX_M {
                if let Some((stats, threads, smem)) = self.gemv_batch_streamk_jit_stats() {
                    return (stats, threads, smem, GemmQ4Variant::GemvBatch);
                }
            } else if m <= SKINNY_MAX_M {
                if let Some((stats, threads, smem)) = self.skinny_streamk_jit_stats() {
                    return (stats, threads, smem, GemmQ4Variant::Skinny);
                }
            } else if let Some((stats, threads, smem)) = self.streamk_jit_stats() {
                return (stats, threads, smem, GemmQ4Variant::Large);
            }
        }
        let variant = self.select_variant(m, n, k);
        if variant == GemmQ4Variant::GemvBatch && !self.can_use_gemv_batch_shape(m, n, k) {
            if let Some(ref sub) = self.tiny_m {
                return (
                    sub.kernel.jit_stats(),
                    sub.num_threads,
                    sub.smem_bytes,
                    variant,
                );
            }
        }
        if matches!(variant, GemmQ4Variant::Skinny | GemmQ4Variant::Large)
            && self.select_split_k(m, n, k, 1, false) > 1
        {
            let (stats, threads, smem) = self.variant_splitk_jit_stats(variant);
            return (stats, threads, smem, variant);
        }
        let (stats, threads, smem) = self.variant_jit_stats(variant);
        (stats, threads, smem, variant)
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
    ///
    /// Automatically uses zero-VRAM atomic Split-K when `epilogue == EpilogueKind::None` and
    /// [`Self::select_split_k`] selects `split_k > 1`; falls back to `split_k == 1` for
    /// non-`None` epilogues (use [`Self::launch_with_workspace`] for 2-pass Split-K with any epilogue).
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &GemmQ4LaunchArgs,
    ) -> Result<()> {
        self.launch_with_workspace(arena, stream, args, None)
    }

    /// Launches the fused Q4 GEMM asynchronously with an optional FP32 Split-K reduction workspace.
    pub fn launch_with_workspace(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &GemmQ4LaunchArgs,
        splitk_workspace: Option<BufferSlice>,
    ) -> Result<()> {
        if self.uses_stream_k(
            args.m,
            args.n,
            args.k,
            args.batch,
            splitk_workspace.is_some(),
        ) {
            let can_dispatch_sk = if args.m <= GEMV_BATCH_MAX_M {
                let ptr_a = arena.device_ptr(args.a)?;
                let ptr_b = arena.device_ptr(args.b_q4)?;
                ptr_a.is_multiple_of(16)
                    && ptr_b.is_multiple_of(16)
                    && (args.batch == 1
                        || (args.batch_stride_a_bytes.is_multiple_of(16)
                            && args.batch_stride_b_bytes.is_multiple_of(16)))
            } else {
                true
            };
            if can_dispatch_sk {
                return self.launch_with_stream_k(arena, stream, args);
            }
        }
        let sk = self.select_split_k(
            args.m,
            args.n,
            args.k,
            args.batch,
            splitk_workspace.is_some(),
        );
        self.launch_internal(arena, stream, args, Some(sk), splitk_workspace, false)
    }

    /// Launches the Persistent Stream-K Q4 GEMM kernel explicitly (`GemvBatch` with `5 CTAs/SM`
    /// when `2 <= m <= 8` on aligned eligible shapes, `Skinny` `32x128x16` with `4 CTAs/SM` when
    /// `m <= 64`, or `Large` `128x128x16` with `2 CTAs/SM` when `m > 64`; for `EpilogueKind::None`).
    pub fn launch_with_stream_k(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &GemmQ4LaunchArgs,
    ) -> Result<()> {
        if self.config.epilogue != EpilogueKind::None {
            return Err(CodegenError::InvalidLaunch(
                "Stream-K only supports EpilogueKind::None".into(),
            ));
        }
        if args.batch == 0 || args.m == 0 || args.n == 0 {
            return Ok(());
        }
        let ptr_a_chk = arena.device_ptr(args.a)?;
        let ptr_b_chk = arena.device_ptr(args.b_q4)?;
        let gemv_aligned = ptr_a_chk.is_multiple_of(16)
            && ptr_b_chk.is_multiple_of(16)
            && (args.batch == 1
                || (args.batch_stride_a_bytes.is_multiple_of(16)
                    && args.batch_stride_b_bytes.is_multiple_of(16)));
        let use_gemvb = gemv_aligned
            && self.can_use_gemv_batch_shape(args.m, args.n, args.k)
            && self.gemv_batch_streamk.is_some()
            && self.gemv_batch_streamk_zero.is_some();
        let use_skinny = !use_gemvb
            && args.m <= SKINNY_MAX_M
            && self.skinny_streamk.is_some()
            && self.skinny_streamk_zero.is_some();
        let (sub, zero_kern, chunk_k, ctas_per_sm) = if use_gemvb {
            let (chunk, ctas) = if self.config.transpose_rhs {
                (
                    lcm_u32(GEMVB_NT_K_STEP, self.config.group_size),
                    GEMVB_NT_STREAMK_CTAS_PER_SM,
                )
            } else {
                (GEMVB_NN_K_STEP, GEMVB_STREAMK_CTAS_PER_SM)
            };
            (
                self.gemv_batch_streamk
                    .as_ref()
                    .expect("gemv_batch_streamk"),
                self.gemv_batch_streamk_zero
                    .as_ref()
                    .expect("gemv_batch_streamk_zero"),
                chunk,
                ctas,
            )
        } else if use_skinny {
            let s_cfg = self.config.skinny_config();
            (
                self.skinny_streamk.as_ref().expect("skinny_streamk"),
                self.skinny_streamk_zero
                    .as_ref()
                    .expect("skinny_streamk_zero"),
                s_cfg.streamk_chunk_k(),
                s_cfg.skinny_streamk_ctas_per_sm(),
            )
        } else {
            match (self.large_streamk.as_ref(), self.streamk_zero.as_ref()) {
                (Some(s), Some(z)) => (s, z, self.config.splitk_chunk_k(), 2u32),
                _ => {
                    return Err(CodegenError::InvalidLaunch(
                        "Stream-K kernel not compiled for this GemmQ4Config".into(),
                    ));
                }
            }
        };

        let b_elems = (args.k as usize) * (args.n as usize);
        let b_layout = q4_layout(b_elems, self.config.group_size as usize)?;
        let mat_a_bytes = (args.m as usize) * (args.k as usize) * 4;
        let mat_c_bytes = (args.m as usize) * (args.n as usize) * 4;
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

        let plan = StreamKPlan::compute(
            args.m,
            args.n,
            args.k,
            sub.bm,
            sub.bn,
            chunk_k,
            self.sm_count,
            ctas_per_sm,
        )
        .ok_or_else(|| {
            CodegenError::InvalidLaunch("Stream-K total_work overflowed u32".into())
        })?;

        let mut ptr_a = arena.device_ptr(args.a)?;
        let mut ptr_b_nibbles = arena.device_ptr(args.b_q4)?;
        let mut ptr_b_scales = ptr_b_nibbles + b_layout.scales_offset as u64;
        let mut num_b_blocks = b_layout.num_blocks as u32;
        let mut ptr_c = arena.device_ptr(args.c)?;
        let mut m = args.m;
        let mut n = args.n;
        let mut k = args.k;
        let mut bs_a = args.batch_stride_a_bytes;
        let mut bs_b = args.batch_stride_b_bytes;
        let mut bs_c = args.batch_stride_c_bytes;
        let mut dp_tiles = plan.dp_tiles;
        let mut tile_offset = plan.tile_offset;
        let mut k_chunks = plan.k_chunks;
        let mut total_work = plan.sk_total_work;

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

        let grid = [plan.num_ctas, 1, args.batch];
        let block = [sub.num_threads, 1, 1];
        if use_gemvb && !self.config.transpose_rhs {
            let gs_shift = self.config.group_size.trailing_zeros();
            let mut stride_w: u64 = (args.n as u64) * 2;
            let mut stride_ws: u64 = ((args.n >> gs_shift) as u64) * 16;
            let mut params: [*mut c_void; 17] = [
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
                (&mut dp_tiles as *mut u32).cast(),
                (&mut tile_offset as *mut u32).cast(),
                (&mut k_chunks as *mut u32).cast(),
                (&mut total_work as *mut u32).cast(),
                (&mut stride_w as *mut u64).cast(),
                (&mut stride_ws as *mut u64).cast(),
            ];
            unsafe {
                sub.kernel.launch(stream, grid, block, 0, &mut params)?;
            }
        } else {
            let mut params: [*mut c_void; 15] = [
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
                (&mut dp_tiles as *mut u32).cast(),
                (&mut tile_offset as *mut u32).cast(),
                (&mut k_chunks as *mut u32).cast(),
                (&mut total_work as *mut u32).cast(),
            ];
            unsafe {
                sub.kernel.launch(stream, grid, block, 0, &mut params)?;
            }
        }
        Ok(())
    }

    /// Launches the tiled Q4 GEMM (`Skinny` / `Large`) with an explicit `split_k >= 1` factor
    /// and optional workspace (bypassing GEMV dispatch when `split_k > 1` so arbitrary shapes
    /// including small `M` can be tested or forced through unified tiled Split-K).
    pub fn launch_with_split_k(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &GemmQ4LaunchArgs,
        split_k: u32,
        splitk_workspace: Option<BufferSlice>,
    ) -> Result<()> {
        if split_k == 0 {
            return Err(CodegenError::InvalidLaunch(
                "split_k must be >= 1".into(),
            ));
        }
        self.launch_internal(arena, stream, args, Some(split_k), splitk_workspace, true)
    }

    fn launch_internal(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &GemmQ4LaunchArgs,
        split_k_opt: Option<u32>,
        splitk_workspace: Option<BufferSlice>,
        force_tiled_split_k: bool,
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

        let requested_sk = split_k_opt.unwrap_or(1);
        let tiled_sk_allowed = requested_sk > 1
            && (splitk_workspace.is_some() || self.config.epilogue == EpilogueKind::None);

        let gemv_aligned = ptr_a.is_multiple_of(16)
            && ptr_b_nibbles.is_multiple_of(16)
            && (args.batch == 1 || (bs_a.is_multiple_of(16) && bs_b.is_multiple_of(16)));

        // Unified tiled Split-K path (`Skinny` or `Large`, or any shape when `force_tiled_split_k`)
        let use_tiled_sk = tiled_sk_allowed
            && (force_tiled_split_k
                || (!gemv_aligned
                    || (!self.can_use_gemv_shape(args.m, args.n, args.k)
                        && !self.can_use_gemv_batch_shape(args.m, args.n, args.k)))
                    && args.m > GEMV_BATCH_MAX_M);

        if use_tiled_sk {
            let sub = if args.m <= SKINNY_MAX_M {
                self.skinny_sk.as_ref().unwrap_or(&self.large_sk)
            } else {
                &self.large_sk
            };
            let grid_z = args.batch.checked_mul(requested_sk).ok_or_else(|| {
                CodegenError::InvalidLaunch("batch * split_k overflowed u32".into())
            })?;
            let grid = [args.n.div_ceil(sub.bn), args.m.div_ceil(sub.bm), grid_z];
            let block = [sub.num_threads, 1, 1];
            let mut sk_param = requested_sk;

            if let Some(ws_slice) = splitk_workspace {
                let req_ws = splitk_workspace_bytes(args.batch, args.m, args.n, requested_sk);
                if ws_slice.len < req_ws {
                    return Err(CodegenError::InvalidLaunch(format!(
                        "Split-K workspace too small: len {} < required {req_ws}",
                        ws_slice.len
                    )));
                }
                let mut ptr_ws = arena.device_ptr(ws_slice)?;
                let mut ws_slice_stride = (args.m as u64) * (args.n as u64) * 4;
                let mut use_atomic: u32 = 0;
                let mut params: [*mut c_void; 13] = [
                    (&mut ptr_a as *mut u64).cast(),
                    (&mut ptr_b_nibbles as *mut u64).cast(),
                    (&mut ptr_b_scales as *mut u64).cast(),
                    (&mut ptr_ws as *mut u64).cast(),
                    (&mut m as *mut u32).cast(),
                    (&mut n as *mut u32).cast(),
                    (&mut k as *mut u32).cast(),
                    (&mut num_b_blocks as *mut u32).cast(),
                    (&mut bs_a as *mut u64).cast(),
                    (&mut bs_b as *mut u64).cast(),
                    (&mut ws_slice_stride as *mut u64).cast(),
                    (&mut sk_param as *mut u32).cast(),
                    (&mut use_atomic as *mut u32).cast(),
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
                    requested_sk,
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
                let mut params: [*mut c_void; 13] = [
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
                    (&mut sk_param as *mut u32).cast(),
                    (&mut use_atomic as *mut u32).cast(),
                ];
                unsafe {
                    sub.kernel.launch(stream, grid, block, 0, &mut params)?;
                }
            }
            return Ok(());
        }

        let mut is_nn_gemv_batch = false;
        let (selected_kernel, grid, block, split_k) =
            if gemv_aligned && self.can_use_gemv_shape(args.m, args.n, args.k) {
                let sub = self.gemv.as_ref().expect("gemv present");
                let ctas_n = args.n.div_ceil(sub.bn);
                let sk = if !self.config.transpose_rhs {
                    compute_nn_split_k(
                        self.config.epilogue,
                        ctas_n,
                        args.k,
                        args.batch,
                        self.config.group_size,
                        true,
                    )
                } else {
                    1
                };
                (
                    &sub.kernel,
                    [ctas_n, sk, args.batch],
                    [sub.num_threads, 1, 1],
                    sk,
                )
            } else if gemv_aligned && self.can_use_gemv_batch_shape(args.m, args.n, args.k) {
                let sub = self.gemv_batch.as_ref().expect("gemv_batch present");
                let ctas_n = args.n.div_ceil(sub.bn);
                is_nn_gemv_batch = !self.config.transpose_rhs;
                (
                    &sub.kernel,
                    [ctas_n, 1, args.batch],
                    [sub.num_threads, 1, 1],
                    1,
                )
            } else if args.m <= GEMV_BATCH_MAX_M {
                if let Some(ref sub) = self.tiny_m {
                    (
                        &sub.kernel,
                        [
                            args.n.div_ceil(sub.bn),
                            args.m.div_ceil(sub.bm),
                            args.batch,
                        ],
                        [sub.num_threads, 1, 1],
                        1,
                    )
                } else {
                    let (g, b) = self.launch_dims(args.m, args.n, args.batch);
                    (&self.kernel, g, b, 1)
                }
            } else if args.m <= SKINNY_MAX_M {
                if let Some(ref sub) = self.skinny {
                    (
                        &sub.kernel,
                        [
                            args.n.div_ceil(sub.bn),
                            args.m.div_ceil(sub.bm),
                            args.batch,
                        ],
                        [sub.num_threads, 1, 1],
                        1,
                    )
                } else {
                    let (g, b) = self.launch_dims(args.m, args.n, args.batch);
                    (&self.kernel, g, b, 1)
                }
            } else {
                let (g, b) = self.launch_dims(args.m, args.n, args.batch);
                (&self.kernel, g, b, 1)
            };

        if split_k > 1 {
            debug_assert_eq!(self.config.epilogue, EpilogueKind::None);
            memset_c_for_atomic_splitk(
                arena,
                stream,
                args.c,
                args.batch,
                mat_c_bytes,
                args.batch_stride_c_bytes,
            )?;
        }

        if is_nn_gemv_batch {
            let gs_shift = self.config.group_size.trailing_zeros();
            let mut stride_w: u64 = (args.n as u64) * 2;
            let mut stride_ws: u64 = ((args.n >> gs_shift) as u64) * 16;
            if self.config.epilogue.has_bias() {
                let mut params: [*mut c_void; 14] = [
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
                    (&mut stride_w as *mut u64).cast(),
                    (&mut stride_ws as *mut u64).cast(),
                ];
                unsafe {
                    selected_kernel.launch(stream, grid, block, 0, &mut params)?;
                }
            } else {
                let mut params: [*mut c_void; 13] = [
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
                    (&mut stride_w as *mut u64).cast(),
                    (&mut stride_ws as *mut u64).cast(),
                ];
                unsafe {
                    selected_kernel.launch(stream, grid, block, 0, &mut params)?;
                }
            }
        } else if self.config.epilogue.has_bias() {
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
                selected_kernel.launch(stream, grid, block, 0, &mut params)?;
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
                selected_kernel.launch(stream, grid, block, 0, &mut params)?;
            }
        }

        Ok(())
    }
}

/// Emits complete PTX `.version 7.8` source for `gemm_q4_f32` according to `config`.
pub fn emit_gemm_q4_f32_ptx(config: &GemmQ4Config) -> Result<String> {
    emit_gemm_q4_f32_ptx_impl(config, false, false)
}

fn emit_gemm_q4_f32_ptx_impl(
    config: &GemmQ4Config,
    split_k: bool,
    stream_k: bool,
) -> Result<String> {
    debug_assert!(!(split_k && stream_k));
    config.validate()?;

    let bm = config.bm;
    let bn = config.bn;
    let tm = config.tm;
    let tn = config.tn;
    let num_threads = config.num_threads();
    let base_smem_bytes = config.smem_bytes();
    let smem_tail_off = align_up(base_smem_bytes as usize, 16) as u32;
    let total_smem_bytes = if stream_k {
        smem_tail_off + STREAMK_SMEM_TAIL_BYTES
    } else {
        base_smem_bytes
    };
    let use_warp_tile = config.uses_warp_tile();
    let use_warp_layout = config.uses_8x8_warp_layout();
    let has_fast = config.supports_fast_path();
    let has_bias = !split_k && !stream_k && config.epilogue.has_bias();
    let kernel_name = config.kernel_name_with_mode(split_k, stream_k);
    let chunk_k = if stream_k {
        config.streamk_chunk_k()
    } else {
        config.splitk_chunk_k()
    };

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
    if split_k {
        writeln!(out, "    .param .u64 param_bs_c,").unwrap();
        writeln!(out, "    .param .u32 param_split_k,").unwrap();
        writeln!(out, "    .param .u32 param_use_atomic").unwrap();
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
    if config.uses_skinny_nt_4k_cta() {
        writeln!(out, ".minnctapersm 2").unwrap();
    } else if config.uses_skinny_nn_2k_cta() {
        writeln!(out, ".minnctapersm 4").unwrap();
    }
    writeln!(out, "{{").unwrap();

    let smem_align = if config.uses_skinny_nt_4k_cta() {
        128u32
    } else {
        16u32
    };
    writeln!(
        out,
        "    .shared .align {smem_align} .b8 smem[{total_smem_bytes}];"
    )
    .unwrap();

    // Predicates
    writeln!(
        out,
        "    .reg .pred %p_has_next, %p0, %p1, %p_ep0, %p_a0, %p_a1, %p_b0;"
    )
    .unwrap();
    if has_fast && config.uses_skinny_nt_4k_cta() {
        if config.group_size == 32 || config.group_size == 64 {
            writeln!(out, "    .reg .pred %p_b1, %p_b_cached, %p_bs_vec;").unwrap();
        } else {
            writeln!(out, "    .reg .pred %p_b1, %p_b_cached;").unwrap();
        }
    }
    if split_k || stream_k {
        writeln!(out, "    .reg .pred %p_atomic;").unwrap();
    }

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
    if split_k || stream_k {
        writeln!(out, "    .reg .u32 %r_kstart, %r_kend;").unwrap();
    }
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
    if has_fast && config.uses_skinny_nt_4k_cta() {
        writeln!(out, "    .reg .s32 %r_s_rem;").unwrap();
    }
    if use_warp_layout {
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
    // - 8 floats for A prefetch (%fpa0..7) in Large 128x128;
    //   4 floats (%fpa0..3 only, -4r!) in Skinny (both NN & NT), tiny_m, and fallback.
    if has_fast && use_warp_tile {
        writeln!(
            out,
            "    .reg .f32 %fpa0, %fpa1, %fpa2, %fpa3, %fpa4, %fpa5, %fpa6, %fpa7;"
        )
        .unwrap();
    } else {
        writeln!(out, "    .reg .f32 %fpa0, %fpa1, %fpa2, %fpa3;").unwrap();
    }
    if has_fast && config.uses_skinny_nn_2k_cta() {
        writeln!(out, "    .reg .b32 %r_pb0, %r_pb1;").unwrap();
        writeln!(out, "    .reg .f32 %f_pbs, %f_pbs1;").unwrap();
    } else if has_fast && config.uses_skinny_nt_4k_cta() {
        writeln!(out, "    .reg .b32 %r_pb0, %r_pb1, %r_pb2, %r_pb3;").unwrap();
        if config.group_size == 32 {
            writeln!(out, "    .reg .f32 %f_pbs, %f_pbs1, %f_pbs2, %f_pbs3;").unwrap();
        } else if config.group_size == 64 {
            writeln!(out, "    .reg .f32 %f_pbs, %f_pbs1;").unwrap();
        } else {
            writeln!(out, "    .reg .f32 %f_pbs;").unwrap();
        }
    } else {
        writeln!(out, "    .reg .b32 %r_pb0;").unwrap();
        writeln!(out, "    .reg .f32 %f_pbs;").unwrap();
    }

    // Inner-loop fragment registers:
    // - Double-buffered fragA[2][tm] + fragB[2][tn] in all fast paths; tm / (4 or tn) in fallback.
    let frag_a_count = if has_fast { 2 * tm } else { tm };
    let frag_b_count = if has_fast {
        2 * tn
    } else if use_warp_layout {
        4
    } else {
        tn
    };
    writeln!(out, "    .reg .f32 %fa<{frag_a_count}>;").unwrap();
    writeln!(out, "    .reg .f32 %fb<{frag_b_count}>;").unwrap();
    writeln!(out, "    .reg .f32 %f_q;").unwrap();
    writeln!(out, "    .reg .f32 %fs0;").unwrap();
    if config.transpose_rhs && use_warp_layout {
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

    // === FAST PIPELINED PATH (cooperative lop3.b32 dequant-to-SMEM, 128x128x16) ===
    if has_fast {
        emit_fast_path(&mut out, config, split_k, stream_k, smem_tail_off);
    } else if split_k || stream_k {
        writeln!(out, "    mov.u32 %r_kbase, %r_kstart;").unwrap();
        writeln!(out, "    bra FALLBACK_ENTRY;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_kbase, 0;").unwrap();
        writeln!(out, "    bra FALLBACK_ENTRY;").unwrap();
    }

    // === GENERAL / TAIL / UNALIGNED FALLBACK PATH ===
    emit_fallback_path(&mut out, config, split_k, stream_k, smem_tail_off);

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

/// Emits thread-level read coordinates inside the block tile (`4x2` / `1x2x2` warp tile or generic `tx/ty`).
fn emit_thread_tile_coords(out: &mut String, config: &GemmQ4Config) {
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    if config.uses_skinny_tile() {
        // 4 warps arranged 1M x 2N x 2K (warps 0..1 = K[0..7], warps 2..3 = K[8..15]); lanes 4x8
        writeln!(out, "    mov.u32 %r_wm, 0;").unwrap();
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 5;").unwrap();
        writeln!(out, "    and.b32 %r_wn, %r_t0, 1;").unwrap();
        writeln!(out, "    and.b32 %r_t1, %r_tid, 31;").unwrap();
        writeln!(out, "    shr.u32 %r_lm, %r_t1, 3;").unwrap();
        writeln!(out, "    and.b32 %r_ln, %r_t1, 7;").unwrap();
    } else if config.uses_8x8_warp_layout() {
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
fn emit_lop3_dequant_4_to(out: &mut String, src_reg: &str, scale_reg: &str, dst: [&str; 4]) {
    let [d0, d1, d2, d3] = dst;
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
    writeln!(out, "    mov.b32 {d0}, %r_t1;").unwrap();
    writeln!(out, "    mov.b32 {d1}, %r_t2;").unwrap();
    writeln!(out, "    mov.b32 {d2}, %r_t3;").unwrap();
    writeln!(out, "    mov.b32 {d3}, %r_t4;").unwrap();
    writeln!(out, "    add.rn.f32 {d0}, {d0}, 0fCB000008;").unwrap();
    writeln!(out, "    add.rn.f32 {d1}, {d1}, 0fC9000080;").unwrap();
    writeln!(out, "    add.rn.f32 {d2}, {d2}, 0fC7000800;").unwrap();
    writeln!(out, "    add.rn.f32 {d3}, {d3}, 0fC5008000;").unwrap();
    writeln!(out, "    mul.rn.f32 {d0}, {d0}, {scale_reg};").unwrap();
    writeln!(out, "    mul.rn.f32 {d1}, {d1}, {scale_reg};").unwrap();
    writeln!(out, "    mul.rn.f32 {d2}, {d2}, {scale_reg};").unwrap();
    writeln!(out, "    mul.rn.f32 {d3}, {d3}, {scale_reg};").unwrap();
}

fn emit_lop3_dequant_4(out: &mut String, src_reg: &str, scale_reg: &str, dst_base: u32) {
    let s0 = format!("%fb{dst_base}");
    let s1 = format!("%fb{}", dst_base + 1);
    let s2 = format!("%fb{}", dst_base + 2);
    let s3 = format!("%fb{}", dst_base + 3);
    emit_lop3_dequant_4_to(out, src_reg, scale_reg, [&s0, &s1, &s2, &s3]);
}

/// Emits one `ld.shared.v4.f32` for tiny-M dequantized B fragment (`TN=4`) into `buf`.
fn emit_tiny_lds_b(out: &mut String, base_reg: &str, buf: u32, k_off: u32, bs_stride: u32) {
    let off = k_off * bs_stride * 4;
    let base = buf * 4;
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

/// Emits SMEM stores of 4 dequantized floats (`regs[0..4]`) for half `half in 0..2` of word
/// `word_idx in 0..2` of 8-warp 4-way Split-K-in-CTA NT skinny `32x128x32`.
fn emit_skinny_nt_4k_store_b_half4(
    out: &mut String,
    config: &GemmQ4Config,
    word_idx: u32,
    half: u32,
    regs: [&str; 4],
    guarded: bool,
) {
    let bs_stride = config.bs_f32_stride();
    let pred = if guarded { "@%p_has_next " } else { "" };
    let k_base = word_idx * 8 + half * 4;
    for j in 0..4u32 {
        writeln!(
            out,
            "    {pred}st.shared.f32 [%r_wr_b + {}], {};",
            (k_base + j) * bs_stride * 4,
            regs[j as usize]
        )
        .unwrap();
    }
}

/// Emits SMEM stores of 2 dequantized floats (`pair in 0..2`) for half `half in 0..2` of word
/// `word_idx in 0..2` of 8-warp 4-way Split-K-in-CTA NT skinny `32x128x32`.
fn emit_skinny_nt_4k_store_b_pair(
    out: &mut String,
    config: &GemmQ4Config,
    word_idx: u32,
    half: u32,
    pair: u32,
    regs: [&str; 4],
    guarded: bool,
) {
    let bs_stride = config.bs_f32_stride();
    let pred = if guarded { "@%p_has_next " } else { "" };
    let k_base = word_idx * 8 + half * 4 + pair * 2;
    for j in 0..2u32 {
        writeln!(
            out,
            "    {pred}st.shared.f32 [%r_wr_b + {}], {};",
            (k_base + j) * bs_stride * 4,
            regs[(pair * 2 + j) as usize]
        )
        .unwrap();
    }
}

/// Transposes 2-tile (`64K`) B nibble words between adjacent lanes `kh=0` (even) and `kh=1` (odd):
/// - Before: `kh=0` holds `{A0, A1, A2, A3}` (sub-tile 0), `kh=1` holds `{B0, B1, B2, B3}` (sub-tile 1)
/// - After:  `kh=0` holds `{A0, A1, B0, B1}`, `kh=1` holds `{A2, A3, B2, B3}`
///
/// Also handles the single-tile tail (`kh=0` loaded `{A0..A3}`, `kh=1` skipped load): `kh=1`
/// receives `{A2, A3}` into `(%r_pb0, %r_pb1)`. Requires `kh1_pred` to equal `(tid & 1) != 0`.
fn emit_skinny_nt_4k_b_transpose(out: &mut String, kh1_pred: &str) {
    writeln!(out, "    selp.b32 %r_t1, %r_pb0, %r_pb2, {kh1_pred};").unwrap();
    writeln!(out, "    selp.b32 %r_t2, %r_pb1, %r_pb3, {kh1_pred};").unwrap();
    writeln!(
        out,
        "    shfl.sync.bfly.b32 %r_t3, %r_t1, 1, 0x1f, 0xffffffff;"
    )
    .unwrap();
    writeln!(
        out,
        "    shfl.sync.bfly.b32 %r_t4, %r_t2, 1, 0x1f, 0xffffffff;"
    )
    .unwrap();
    writeln!(out, "    @!{kh1_pred} mov.b32 %r_pb2, %r_t3;").unwrap();
    writeln!(out, "    @{kh1_pred} mov.b32 %r_pb0, %r_t3;").unwrap();
    writeln!(out, "    @!{kh1_pred} mov.b32 %r_pb3, %r_t4;").unwrap();
    writeln!(out, "    @{kh1_pred} mov.b32 %r_pb1, %r_t4;").unwrap();
}

/// Emits all 8 unrolled K-steps (`k = 0..7`, `512` FMAs) for 8-warp 4-way Split-K-in-CTA NT
/// skinny `32x128x32`, spreading the `4` `A` `STS` + scale/B `shfl.sync.bfly.b32` + `16` `lop3`
/// dequants + `16` `B` `STS` evenly across `k = 1..7` (`<= 18` LSU cyc per `k=1..6`, `8` LSU cyc
/// in `k=7`, `44 <= 48` LSU cyc across `k=5..7`, `0` extra regs via dead `%fpa0..3`).
fn emit_skinny_nt_4k_k0_k7_with_commit(out: &mut String, config: &GemmQ4Config) {
    let as_stride = config.as_stride();
    let bs_stride = config.bs_f32_stride();
    let fpa = ["%fpa0", "%fpa1", "%fpa2", "%fpa3"];

    let emit_fmas = |out: &mut String, cur: u32, i_start: u32, i_end: u32| {
        let base = cur * 8;
        for i in i_start..i_end {
            for j in 0..8u32 {
                let c_idx = i * 8 + j;
                writeln!(
                    out,
                    "    fma.rn.f32 %fc{c_idx}, %fa{}, %fb{}, %fc{c_idx};",
                    base + i,
                    base + j
                )
                .unwrap();
            }
        }
    };

    // === k = 0 (cur = 0, preload k = 1): pure FMA + 4 LDS.128 (16 LSU cyc, 256 SM cyc after LDGs) ===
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

    // === k = 1 (cur = 1, preload k = 2): pure FMA + 4 LDS.128 (16 LSU cyc, 512 SM cyc after LDGs) ===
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

    // === k = 2 (cur = 0, preload k = 3): 4 LDS.128 + 2 A STS in c0 (18 LSU cyc, 512 SM cyc after LDG A) ===
    emit_warp_lds_a(out, "%r_cur_a", 1, 0, 3, as_stride);
    for c in 0..2u32 {
        writeln!(
            out,
            "    @%p_has_next st.shared.f32 [%r_wr_a + {}], %fpa{c};",
            c * as_stride * 4
        )
        .unwrap();
    }
    emit_fmas(out, 0, 0, 2);
    emit_warp_lds_b(out, "%r_cur_bq", 1, 0, 3, bs_stride);
    emit_fmas(out, 0, 2, 4);
    emit_warp_lds_a(out, "%r_cur_a", 1, 1, 3, as_stride);
    emit_fmas(out, 0, 4, 6);
    emit_warp_lds_b(out, "%r_cur_bq", 1, 1, 3, bs_stride);
    emit_fmas(out, 0, 6, 8);

    // === k = 3 (cur = 1, preload k = 4): 4 LDS.128 + 2 A STS in c0 (18 LSU cyc -> %fpa0..3 dead!) ===
    emit_warp_lds_a(out, "%r_cur_a", 0, 0, 4, as_stride);
    for c in 2..4u32 {
        writeln!(
            out,
            "    @%p_has_next st.shared.f32 [%r_wr_a + {}], %fpa{c};",
            c * as_stride * 4
        )
        .unwrap();
    }
    emit_fmas(out, 1, 0, 2);
    emit_warp_lds_b(out, "%r_cur_bq", 0, 0, 4, bs_stride);
    emit_fmas(out, 1, 2, 4);
    emit_warp_lds_a(out, "%r_cur_a", 0, 1, 4, as_stride);
    emit_fmas(out, 1, 4, 6);
    emit_warp_lds_b(out, "%r_cur_bq", 0, 1, 4, bs_stride);
    emit_fmas(out, 1, 6, 8);

    // === k = 4 (cur = 0, preload k = 5): scale/B shfl (1024 SM cyc after LDG B!) + dequant w0.lo + 2 B STS (18 LSU cyc) ===
    emit_warp_lds_a(out, "%r_cur_a", 1, 0, 5, as_stride);
    writeln!(out, "    mov.u32 %r_t0, %tid.x;").unwrap();
    writeln!(out, "    and.b32 %r_t0, %r_t0, 1;").unwrap();
    writeln!(out, "    setp.ne.u32 %p0, %r_t0, 0;").unwrap();
    writeln!(out, "    mov.b32 %r_t1, %f_pbs;").unwrap();
    writeln!(
        out,
        "    shfl.sync.bfly.b32 %r_t2, %r_t1, 1, 0x1f, 0xffffffff;"
    )
    .unwrap();
    writeln!(out, "    @%p0 mov.b32 %f_pbs, %r_t2;").unwrap();
    writeln!(out, "    and.pred %p1, %p_has_next, %p_b_cached;").unwrap();
    writeln!(out, "    @!%p1 bra SKNT_SKIP_B_TRANSPOSE;").unwrap();
    emit_skinny_nt_4k_b_transpose(out, "%p0");
    writeln!(out, "SKNT_SKIP_B_TRANSPOSE:").unwrap();
    emit_fmas(out, 0, 0, 2);

    emit_warp_lds_b(out, "%r_cur_bq", 1, 0, 5, bs_stride);
    emit_lop3_dequant_4_to(out, "%r_pb0", "%f_pbs", fpa);
    emit_fmas(out, 0, 2, 4);

    emit_warp_lds_a(out, "%r_cur_a", 1, 1, 5, as_stride);
    emit_skinny_nt_4k_store_b_pair(out, config, 0, 0, 0, fpa, true);
    emit_fmas(out, 0, 4, 6);

    emit_warp_lds_b(out, "%r_cur_bq", 1, 1, 5, bs_stride);
    emit_fmas(out, 0, 6, 8);

    // === k = 5 (cur = 1, preload k = 6): 4 LDS.128 + 2 B STS w0.lo[2..3] + dequant w0.hi (18 LSU cyc) ===
    emit_warp_lds_a(out, "%r_cur_a", 0, 0, 6, as_stride);
    emit_skinny_nt_4k_store_b_pair(out, config, 0, 0, 1, fpa, true);
    emit_fmas(out, 1, 0, 2);
    emit_warp_lds_b(out, "%r_cur_bq", 0, 0, 6, bs_stride);
    writeln!(out, "    shr.b32 %r_t0, %r_pb0, 16;").unwrap();
    emit_lop3_dequant_4_to(out, "%r_t0", "%f_pbs", fpa);
    emit_fmas(out, 1, 2, 4);
    emit_warp_lds_a(out, "%r_cur_a", 0, 1, 6, as_stride);
    emit_fmas(out, 1, 4, 6);
    emit_warp_lds_b(out, "%r_cur_bq", 0, 1, 6, bs_stride);
    emit_fmas(out, 1, 6, 8);

    // === k = 6 (cur = 0, preload k = 7): 4 LDS.128 + 4 B STS w0.hi + dequant w1.lo (20 LSU cyc) ===
    emit_warp_lds_a(out, "%r_cur_a", 1, 0, 7, as_stride);
    emit_skinny_nt_4k_store_b_pair(out, config, 0, 1, 0, fpa, true);
    emit_fmas(out, 0, 0, 2);
    emit_warp_lds_b(out, "%r_cur_bq", 1, 0, 7, bs_stride);
    emit_skinny_nt_4k_store_b_pair(out, config, 0, 1, 1, fpa, true);
    emit_fmas(out, 0, 2, 4);
    emit_warp_lds_a(out, "%r_cur_a", 1, 1, 7, as_stride);
    emit_lop3_dequant_4_to(out, "%r_pb1", "%f_pbs", fpa);
    emit_fmas(out, 0, 4, 6);
    emit_warp_lds_b(out, "%r_cur_bq", 1, 1, 7, bs_stride);
    emit_fmas(out, 0, 6, 8);

    // === k = 7 (cur = 1, 0 LDS.128!): 4 B STS w1.lo + dequant w1.hi + 4 B STS w1.hi (8 LSU cyc) ===
    // k=5..7 total: 18 + 20 + 8 = 46 <= 48 LSU cyc; 48 FMAs (192 SM cyc) remain before bar.sync 0!
    emit_skinny_nt_4k_store_b_half4(out, config, 1, 0, fpa, true);
    writeln!(out, "    shr.b32 %r_t0, %r_pb1, 16;").unwrap();
    emit_lop3_dequant_4_to(out, "%r_t0", "%f_pbs", fpa);
    emit_fmas(out, 1, 0, 2);

    emit_skinny_nt_4k_store_b_half4(out, config, 1, 1, fpa, true);
    emit_fmas(out, 1, 2, 8);
}

/// Emits SMEM stores of 4 dequantized floats (`regs[0..4]`) for half `half in 0..2` of word
/// `word_idx in 0..2` of 4-warp Split-K-in-CTA NN skinny `32x128x16`, optionally predicated.
fn emit_skinny_bk8_store_b_half4_regs(
    out: &mut String,
    config: &GemmQ4Config,
    word_idx: u32,
    half: u32,
    regs: [&str; 4],
    pred: &str,
) {
    let bs_stride = config.bs_f32_stride();
    // 2-step b32 NN (16 threads/row = 2 rows/warp): word 0 = rows 0..7, word 1 = rows 8..15
    let byte_off = word_idx * 8 * bs_stride * 4 + half * 16;
    writeln!(
        out,
        "    {pred}st.shared.v4.f32 [%r_wr_b + {byte_off}], {{{}, {}, {}, {}}};",
        regs[0], regs[1], regs[2], regs[3]
    )
    .unwrap();
}

/// Emits 8-nibble `lop3.b32` dequantization + SMEM stores for word `word_idx in 0..2` of 4-warp
/// Split-K-in-CTA NN skinny `32x128x16` using `%fb{dst_base..dst_base+4}`.
fn emit_skinny_bk8_dequant_store_b_word(
    out: &mut String,
    config: &GemmQ4Config,
    src_reg: &str,
    scale_reg: &str,
    word_idx: u32,
    dst_base: u32,
) {
    let r0 = format!("%fb{dst_base}");
    let r1 = format!("%fb{}", dst_base + 1);
    let r2 = format!("%fb{}", dst_base + 2);
    let r3 = format!("%fb{}", dst_base + 3);
    let regs = [r0.as_str(), r1.as_str(), r2.as_str(), r3.as_str()];
    emit_lop3_dequant_4(out, src_reg, scale_reg, dst_base);
    emit_skinny_bk8_store_b_half4_regs(out, config, word_idx, 0, regs, "");
    writeln!(out, "    shr.b32 %r_t0, {src_reg}, 16;").unwrap();
    emit_lop3_dequant_4(out, "%r_t0", scale_reg, dst_base);
    emit_skinny_bk8_store_b_half4_regs(out, config, word_idx, 1, regs, "");
}

/// Emits `k = 6` (`cur = 0`, preloading `k = 7` into `nxt = 1`, 64 FMAs) + `k = 7` (`cur = 1`,
/// 64 FMAs) for double-buffered 4-warp Split-K-in-CTA NN `32x128x16`, spreading A SMEM stores +
/// Word 0 dequant/store into `k = 6` (reusing dead `%fpa0..3`) and Word 1 dequant/store into
/// `k = 7` (reusing dead `%fb0..3`): 128 FMAs of overlap with ZERO extra registers!
fn emit_skinny_bk8_k6_k7_with_both_words(out: &mut String, config: &GemmQ4Config) {
    let as_stride = config.as_stride();
    let bs_stride = config.bs_f32_stride();
    let fpa = ["%fpa0", "%fpa1", "%fpa2", "%fpa3"];
    let fb03 = ["%fb0", "%fb1", "%fb2", "%fb3"];
    let b_pred = "@%p_has_next ";

    // === k = 6 (cur = 0, fa_off = 0, fb_off = 0; preload k = 7 into nxt = 1) ===
    emit_warp_lds_a(out, "%r_cur_a", 1, 0, 7, as_stride);
    for c in 0..4u32 {
        writeln!(
            out,
            "    @%p_has_next st.shared.f32 [%r_wr_a + {}], %fpa{c};",
            c * as_stride * 4
        )
        .unwrap();
    }
    emit_lop3_dequant_4_to(out, "%r_pb0", "%f_pbs", fpa);
    for i in 0..2u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{j}, %fc{c_idx};"
            )
            .unwrap();
        }
    }

    emit_warp_lds_b(out, "%r_cur_bq", 1, 0, 7, bs_stride);
    emit_skinny_bk8_store_b_half4_regs(out, config, 0, 0, fpa, b_pred);
    for i in 2..4u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{j}, %fc{c_idx};"
            )
            .unwrap();
        }
    }

    emit_warp_lds_a(out, "%r_cur_a", 1, 1, 7, as_stride);
    writeln!(out, "    shr.b32 %r_t0, %r_pb0, 16;").unwrap();
    emit_lop3_dequant_4_to(out, "%r_t0", "%f_pbs", fpa);
    for i in 4..6u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{j}, %fc{c_idx};"
            )
            .unwrap();
        }
    }

    emit_warp_lds_b(out, "%r_cur_bq", 1, 1, 7, bs_stride);
    emit_skinny_bk8_store_b_half4_regs(out, config, 0, 1, fpa, b_pred);
    for i in 6..8u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{i}, %fb{j}, %fc{c_idx};"
            )
            .unwrap();
        }
    }

    // === k = 7 (cur = 1, fa_off = 8, fb_off = 8; zero LDS, %fb0..3 dead) ===
    emit_lop3_dequant_4_to(out, "%r_pb1", "%f_pbs1", fb03);
    for i in 0..2u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{}, %fb{}, %fc{c_idx};",
                8 + i,
                8 + j
            )
            .unwrap();
        }
    }

    emit_skinny_bk8_store_b_half4_regs(out, config, 1, 0, fb03, b_pred);
    for i in 2..4u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{}, %fb{}, %fc{c_idx};",
                8 + i,
                8 + j
            )
            .unwrap();
        }
    }

    writeln!(out, "    shr.b32 %r_t0, %r_pb1, 16;").unwrap();
    emit_lop3_dequant_4_to(out, "%r_t0", "%f_pbs1", fb03);
    for i in 4..6u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{}, %fb{}, %fc{c_idx};",
                8 + i,
                8 + j
            )
            .unwrap();
        }
    }

    emit_skinny_bk8_store_b_half4_regs(out, config, 1, 1, fb03, b_pred);
    for i in 6..8u32 {
        for j in 0..8u32 {
            let c_idx = i * 8 + j;
            writeln!(
                out,
                "    fma.rn.f32 %fc{c_idx}, %fa{}, %fb{}, %fc{c_idx};",
                8 + i,
                8 + j
            )
            .unwrap();
        }
    }
}

/// Emits one `ld.shared.f32` for tiny-M A fragment (`TM=1`) into double-buffer `buf`.
fn emit_tiny_lds_a(out: &mut String, base_reg: &str, buf: u32, k_off: u32, as_stride: u32) {
    let off = k_off * as_stride * 4;
    writeln!(out, "    ld.shared.f32 %fa{buf}, [{base_reg} + {off}];").unwrap();
}

/// Emits 4 FMAs for tiny-M (`1x4`) with double-buffered `LDS` preloads for `next_k_off`.
#[allow(clippy::too_many_arguments)]
fn emit_tiny_k_step_interleaved(
    out: &mut String,
    base_a: &str,
    base_b: &str,
    cur: u32,
    nxt: u32,
    next_k_off: Option<u32>,
    as_stride: u32,
    bs_stride: u32,
) {
    let fb_off = cur * 4;
    if let Some(k_off) = next_k_off {
        emit_tiny_lds_a(out, base_a, nxt, k_off, as_stride);
        emit_tiny_lds_b(out, base_b, nxt, k_off, bs_stride);
    }
    for j in 0..4u32 {
        writeln!(
            out,
            "    fma.rn.f32 %fc{j}, %fa{cur}, %fb{}, %fc{j};",
            fb_off + j
        )
        .unwrap();
    }
}

/// Emits the final `k = 15` step for tiny-M (`8x64x16`, `cur = 1`), overlapping next-tile A SMEM
/// stores (guarded by `%p_a1` = `tid < 32`) and cooperative `lop3.b32` B dequantization + SMEM
/// stores using dead `%fb0..3`.
fn emit_tiny_k_step_final_with_commit(out: &mut String, config: &GemmQ4Config) {
    let as_stride = config.as_stride();
    let bs_stride = config.bs_f32_stride();
    let fb_off = 4u32;

    writeln!(out, "    and.pred %p0, %p_has_next, %p_a1;").unwrap();
    for c in 0..4u32 {
        writeln!(
            out,
            "    @%p0 st.shared.f32 [%r_wr_a + {}], %fpa{c};",
            c * as_stride * 4
        )
        .unwrap();
    }
    emit_lop3_dequant_4(out, "%r_pb0", "%f_pbs", 0);
    writeln!(out, "    fma.rn.f32 %fc0, %fa1, %fb{}, %fc0;", fb_off).unwrap();
    writeln!(out, "    fma.rn.f32 %fc1, %fa1, %fb{}, %fc1;", fb_off + 1).unwrap();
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
    emit_lop3_dequant_4(out, "%r_t0", "%f_pbs", 0);
    writeln!(out, "    fma.rn.f32 %fc2, %fa1, %fb{}, %fc2;", fb_off + 2).unwrap();
    writeln!(out, "    fma.rn.f32 %fc3, %fa1, %fb{}, %fc3;", fb_off + 3).unwrap();
    if config.transpose_rhs {
        for j in 0..4u32 {
            writeln!(
                out,
                "    @%p_has_next st.shared.f32 [%r_wr_b + {}], %fb{j};",
                (4 + j) * bs_stride * 4
            )
            .unwrap();
        }
    } else {
        writeln!(
            out,
            "    @%p_has_next st.shared.v4.f32 [%r_wr_b + 16], {{%fb0, %fb1, %fb2, %fb3}};"
        )
        .unwrap();
    }
}

/// Emits global loads for A (`2 x v4.f32` for 128x128, `1 x v4.f32` for Skinny NT `32x128x32`,
/// Skinny NN `32x128x16`, and tiny `8x64x16`) and advances `%rd_ga` by one K-tile.
fn emit_fast_load_a(out: &mut String, config: &GemmQ4Config) {
    if config.uses_skinny_nt_4k_cta() {
        // Skinny NT 32x128x32: 128B/row coalesced L1-bypass ld.global.v4.f32 (preserves 24KB L1/Tex for B/scales)
        writeln!(
            out,
            "    @%p_a0 ld.global.v4.f32 {{%fpa0, %fpa1, %fpa2, %fpa3}}, [%rd_ga];"
        )
        .unwrap();
        writeln!(out, "    add.u64 %rd_ga, %rd_ga, 128;").unwrap();
    } else if config.uses_skinny_nn_2k_cta() || config.uses_tiny_m_tile() {
        writeln!(
            out,
            "    @%p_a0 ld.global.nc.v4.f32 {{%fpa0, %fpa1, %fpa2, %fpa3}}, [%rd_ga];"
        )
        .unwrap();
        writeln!(out, "    add.u64 %rd_ga, %rd_ga, 64;").unwrap();
    } else if !config.transpose_lhs {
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

/// Emits global loads for B and scales and advances pointers.
fn emit_fast_load_b(
    out: &mut String,
    config: &GemmQ4Config,
    advance: bool,
    use_k_slice: bool,
) {
    let gs = config.group_size;
    if config.uses_skinny_nt_4k_cta() {
        // 8-warp Skinny NT 32x128x32:
        // 1) 2-tile (64K = 32B/row) L1-bypass ld.global.cs.v4.u32 pair fetch (0 L1/Tex tags, 2x fewer B LDGs!)
        //    with exact single-tile tail load (kh==0 only -> 0 OOB) when an odd BK=32 tile remains.
        // 2) Vectorized scale prefetch: 4-tile ld.global.nc.v4.f32 for g32, 2-scale (4-tile) ld.global.nc.v2.f32
        //    for g64, and phase-tracked scalar ld.global.nc.f32 for gs >= 128 & unaligned boundaries.
        let gs_ratio = gs / 32;
        if !advance {
            // Prologue B nibble load: pair if kt_rem >= 1 (>= 2 tiles), else single-tile kh==0 load
            writeln!(out, "    setp.gt.u32 %p_b_cached, %r_kt_rem, 0;").unwrap();
            writeln!(out, "    @!%p_b_cached bra SKNT_PRO_B_SINGLE;").unwrap();
            writeln!(
                out,
                "    @%p_b0 ld.global.cs.v4.u32 {{%r_pb0, %r_pb1, %r_pb2, %r_pb3}}, [%rd_gb];"
            )
            .unwrap();
            writeln!(out, "    add.u64 %rd_gb, %rd_gb, 32;").unwrap();
            writeln!(out, "    bra SKNT_PRO_B_DONE;").unwrap();
            writeln!(out, "SKNT_PRO_B_SINGLE:").unwrap();
            writeln!(
                out,
                "    @%p_b1 ld.global.cs.v4.u32 {{%r_pb0, %r_pb1, %r_pb2, %r_pb3}}, [%rd_gb];"
            )
            .unwrap();
            writeln!(out, "SKNT_PRO_B_DONE:").unwrap();

            // Prologue scale load
            if gs == 32 {
                if use_k_slice {
                    writeln!(out, "    shr.u32 %r_t0, %r_kstart, 5;").unwrap();
                    writeln!(out, "    and.b32 %r_t0, %r_t0, 3;").unwrap();
                    writeln!(out, "    setp.eq.u32 %p0, %r_t0, 0;").unwrap();
                    writeln!(out, "    sub.s32 %r_s_rem, %r_t0, 4;").unwrap();
                    writeln!(out, "    @%p0 mov.s32 %r_s_rem, 0;").unwrap();
                } else {
                    writeln!(out, "    mov.s32 %r_s_rem, 0;").unwrap();
                }
                writeln!(out, "    setp.eq.and.s32 %p0, %r_s_rem, 0, %p_bs_vec;").unwrap();
                writeln!(out, "    @!%p0 bra SKNT_PRO_S32_SCALAR;").unwrap();
                writeln!(
                    out,
                    "    @%p_b1 ld.global.nc.v4.f32 {{%f_pbs, %f_pbs1, %f_pbs2, %f_pbs3}}, [%rd_gbs];"
                )
                .unwrap();
                writeln!(out, "    add.u64 %rd_gbs, %rd_gbs, 16;").unwrap();
                writeln!(out, "    mov.s32 %r_s_rem, 3;").unwrap();
                writeln!(out, "    bra SKNT_PRO_S_DONE;").unwrap();
                writeln!(out, "SKNT_PRO_S32_SCALAR:").unwrap();
                writeln!(out, "    @%p_b1 ld.global.nc.f32 %f_pbs, [%rd_gbs];").unwrap();
                writeln!(out, "    add.u64 %rd_gbs, %rd_gbs, 4;").unwrap();
                writeln!(out, "    @%p_bs_vec add.s32 %r_s_rem, %r_s_rem, 1;").unwrap();
                writeln!(out, "SKNT_PRO_S_DONE:").unwrap();
            } else if gs == 64 {
                if use_k_slice {
                    writeln!(out, "    shr.u32 %r_t0, %r_kstart, 5;").unwrap();
                    writeln!(out, "    and.b32 %r_t0, %r_t0, 3;").unwrap();
                    writeln!(out, "    and.b32 %r_t1, %r_t0, 2;").unwrap();
                    writeln!(out, "    setp.eq.and.u32 %p0, %r_t1, 0, %p_bs_vec;").unwrap();
                    writeln!(out, "    @!%p0 bra SKNT_PRO_S64_SCALAR;").unwrap();
                    writeln!(
                        out,
                        "    @%p_b1 ld.global.nc.v2.f32 {{%f_pbs, %f_pbs1}}, [%rd_gbs];"
                    )
                    .unwrap();
                    writeln!(out, "    add.u64 %rd_gbs, %rd_gbs, 8;").unwrap();
                    writeln!(out, "    mov.s32 %r_s_rem, 3;").unwrap();
                    writeln!(out, "    sub.s32 %r_s_rem, %r_s_rem, %r_t0;").unwrap();
                    writeln!(out, "    bra SKNT_PRO_S_DONE;").unwrap();
                    writeln!(out, "SKNT_PRO_S64_SCALAR:").unwrap();
                    writeln!(out, "    @%p_b1 ld.global.nc.f32 %f_pbs, [%rd_gbs];").unwrap();
                    writeln!(out, "    add.u64 %rd_gbs, %rd_gbs, 4;").unwrap();
                    writeln!(out, "    and.b32 %r_t1, %r_t0, 1;").unwrap();
                    writeln!(out, "    mov.s32 %r_s_rem, 1;").unwrap();
                    writeln!(out, "    sub.s32 %r_s_rem, %r_s_rem, %r_t1;").unwrap();
                    writeln!(out, "SKNT_PRO_S_DONE:").unwrap();
                } else {
                    writeln!(out, "    @!%p_bs_vec bra SKNT_PRO_S64_SCALAR;").unwrap();
                    writeln!(
                        out,
                        "    @%p_b1 ld.global.nc.v2.f32 {{%f_pbs, %f_pbs1}}, [%rd_gbs];"
                    )
                    .unwrap();
                    writeln!(out, "    add.u64 %rd_gbs, %rd_gbs, 8;").unwrap();
                    writeln!(out, "    mov.s32 %r_s_rem, 3;").unwrap();
                    writeln!(out, "    bra SKNT_PRO_S_DONE;").unwrap();
                    writeln!(out, "SKNT_PRO_S64_SCALAR:").unwrap();
                    writeln!(out, "    @%p_b1 ld.global.nc.f32 %f_pbs, [%rd_gbs];").unwrap();
                    writeln!(out, "    add.u64 %rd_gbs, %rd_gbs, 4;").unwrap();
                    writeln!(out, "    mov.s32 %r_s_rem, 1;").unwrap();
                    writeln!(out, "SKNT_PRO_S_DONE:").unwrap();
                }
            } else {
                writeln!(out, "    @%p_b1 ld.global.nc.f32 %f_pbs, [%rd_gbs];").unwrap();
                writeln!(out, "    add.u64 %rd_gbs, %rd_gbs, 4;").unwrap();
                if use_k_slice {
                    writeln!(out, "    shr.u32 %r_t0, %r_kstart, 5;").unwrap();
                    emit_rem_u32(out, "%r_t0", gs_ratio, "%r_t0");
                    writeln!(out, "    mov.s32 %r_s_rem, {};", gs_ratio - 1).unwrap();
                    writeln!(out, "    sub.s32 %r_s_rem, %r_s_rem, %r_t0;").unwrap();
                } else {
                    writeln!(out, "    mov.s32 %r_s_rem, {};", gs_ratio - 1).unwrap();
                }
            }
        } else {
            // Main-loop B nibble prefetch: consume cached sub-tile 1 or issue next 2-tile pair / 1-tile tail
            writeln!(out, "    @!%p_b_cached bra SKNT_B_LOAD;").unwrap();
            writeln!(out, "    mov.b32 %r_pb0, %r_pb2;").unwrap();
            writeln!(out, "    mov.b32 %r_pb1, %r_pb3;").unwrap();
            writeln!(out, "    setp.eq.u32 %p_b_cached, %r_kt_rem, 0;").unwrap();
            writeln!(out, "    bra SKNT_B_DONE;").unwrap();
            writeln!(out, "SKNT_B_LOAD:").unwrap();
            writeln!(out, "    setp.ge.u32 %p0, %r_kt_rem, 2;").unwrap();
            writeln!(out, "    @!%p0 bra SKNT_B_SINGLE;").unwrap();
            writeln!(
                out,
                "    @%p_b0 ld.global.cs.v4.u32 {{%r_pb0, %r_pb1, %r_pb2, %r_pb3}}, [%rd_gb];"
            )
            .unwrap();
            writeln!(out, "    add.u64 %rd_gb, %rd_gb, 32;").unwrap();
            writeln!(out, "    bra SKNT_B_MARK_SHFL;").unwrap();
            writeln!(out, "SKNT_B_SINGLE:").unwrap();
            writeln!(
                out,
                "    @%p_b1 ld.global.cs.v4.u32 {{%r_pb0, %r_pb1, %r_pb2, %r_pb3}}, [%rd_gb];"
            )
            .unwrap();
            writeln!(out, "SKNT_B_MARK_SHFL:").unwrap();
            writeln!(out, "    setp.gt.u32 %p_b_cached, %r_kt_rem, 0;").unwrap();
            writeln!(out, "SKNT_B_DONE:").unwrap();

            // Main-loop scale prefetch
            if gs == 32 {
                writeln!(out, "    setp.gt.s32 %p0, %r_s_rem, 0;").unwrap();
                writeln!(out, "    @!%p0 bra SKNT_S32_LOAD;").unwrap();
                writeln!(out, "    mov.f32 %f_pbs, %f_pbs1;").unwrap();
                writeln!(out, "    mov.f32 %f_pbs1, %f_pbs2;").unwrap();
                writeln!(out, "    mov.f32 %f_pbs2, %f_pbs3;").unwrap();
                writeln!(out, "    sub.s32 %r_s_rem, %r_s_rem, 1;").unwrap();
                writeln!(out, "    bra SKNT_S_DONE;").unwrap();
                writeln!(out, "SKNT_S32_LOAD:").unwrap();
                writeln!(out, "    setp.eq.and.s32 %p0, %r_s_rem, 0, %p_bs_vec;").unwrap();
                writeln!(out, "    @!%p0 bra SKNT_S32_SCALAR;").unwrap();
                writeln!(
                    out,
                    "    @%p_b1 ld.global.nc.v4.f32 {{%f_pbs, %f_pbs1, %f_pbs2, %f_pbs3}}, [%rd_gbs];"
                )
                .unwrap();
                writeln!(out, "    add.u64 %rd_gbs, %rd_gbs, 16;").unwrap();
                writeln!(out, "    mov.s32 %r_s_rem, 3;").unwrap();
                writeln!(out, "    bra SKNT_S_DONE;").unwrap();
                writeln!(out, "SKNT_S32_SCALAR:").unwrap();
                writeln!(out, "    @%p_b1 ld.global.nc.f32 %f_pbs, [%rd_gbs];").unwrap();
                writeln!(out, "    add.u64 %rd_gbs, %rd_gbs, 4;").unwrap();
                writeln!(out, "    @%p_bs_vec add.s32 %r_s_rem, %r_s_rem, 1;").unwrap();
                writeln!(out, "SKNT_S_DONE:").unwrap();
            } else if gs == 64 {
                writeln!(out, "    setp.gt.s32 %p0, %r_s_rem, 0;").unwrap();
                writeln!(out, "    @!%p0 bra SKNT_S64_LOAD;").unwrap();
                writeln!(out, "    setp.eq.s32 %p0, %r_s_rem, 2;").unwrap();
                writeln!(out, "    @%p0 mov.f32 %f_pbs, %f_pbs1;").unwrap();
                writeln!(out, "    sub.s32 %r_s_rem, %r_s_rem, 1;").unwrap();
                writeln!(out, "    bra SKNT_S_DONE;").unwrap();
                writeln!(out, "SKNT_S64_LOAD:").unwrap();
                writeln!(out, "    @!%p_bs_vec bra SKNT_S64_SCALAR;").unwrap();
                writeln!(
                    out,
                    "    @%p_b1 ld.global.nc.v2.f32 {{%f_pbs, %f_pbs1}}, [%rd_gbs];"
                )
                .unwrap();
                writeln!(out, "    add.u64 %rd_gbs, %rd_gbs, 8;").unwrap();
                writeln!(out, "    mov.s32 %r_s_rem, 3;").unwrap();
                writeln!(out, "    bra SKNT_S_DONE;").unwrap();
                writeln!(out, "SKNT_S64_SCALAR:").unwrap();
                writeln!(out, "    @%p_b1 ld.global.nc.f32 %f_pbs, [%rd_gbs];").unwrap();
                writeln!(out, "    add.u64 %rd_gbs, %rd_gbs, 4;").unwrap();
                writeln!(out, "    mov.s32 %r_s_rem, 1;").unwrap();
                writeln!(out, "SKNT_S_DONE:").unwrap();
            } else {
                writeln!(out, "    setp.eq.s32 %p0, %r_s_rem, 0;").unwrap();
                writeln!(out, "    @!%p0 sub.s32 %r_s_rem, %r_s_rem, 1;").unwrap();
                writeln!(out, "    @!%p0 bra SKNT_S_DONE;").unwrap();
                writeln!(out, "    @%p_b1 ld.global.nc.f32 %f_pbs, [%rd_gbs];").unwrap();
                writeln!(out, "    add.u64 %rd_gbs, %rd_gbs, 4;").unwrap();
                writeln!(out, "    mov.s32 %r_s_rem, {};", gs_ratio - 1).unwrap();
                writeln!(out, "SKNT_S_DONE:").unwrap();
            }
        }
    } else if config.transpose_rhs {
        let gs_ratio = gs / config.bk;
        let load_b = "    @%p_b0 ld.global.nc.b32 %r_pb0, [%rd_gb];";
        if advance {
            writeln!(out, "    add.u64 %rd_gb, %rd_gb, 8;").unwrap();
            writeln!(out, "{load_b}").unwrap();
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
            writeln!(out, "{load_b}").unwrap();
            writeln!(out, "    @%p_b0 ld.global.nc.f32 %f_pbs, [%rd_gbs];").unwrap();
        }
    } else if config.uses_skinny_nn_2k_cta() {
        // 4-warp Split-K-in-CTA skinny 32x128x16 NN: 2-step b32 (16 threads/row x 8 rows/step = 2 rows/warp -> 6.6+ TF!)
        let gs_shift = gs.trailing_zeros();
        writeln!(out, "    ld.param.u32 %r_t1, [param_n];").unwrap();
        writeln!(out, "    shr.u32 %r_t0, %r_t1, {gs_shift};").unwrap();
        writeln!(out, "    @%p_b0 ld.global.nc.b32 %r_pb0, [%rd_gb];").unwrap();
        writeln!(out, "    @%p_b0 ld.global.nc.f32 %f_pbs, [%rd_gbs];").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_gb, %r_t1, 4, %rd_gb;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_gbs, %r_t0, 32, %rd_gbs;").unwrap();
        writeln!(out, "    @%p_b0 ld.global.nc.b32 %r_pb1, [%rd_gb];").unwrap();
        writeln!(out, "    @%p_b0 ld.global.nc.f32 %f_pbs1, [%rd_gbs];").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_gb, %r_t1, 4, %rd_gb;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_gbs, %r_t0, 32, %rd_gbs;").unwrap();
    } else {
        let gs_shift = gs.trailing_zeros();
        writeln!(out, "    @%p_b0 ld.global.nc.b32 %r_pb0, [%rd_gb];").unwrap();
        writeln!(out, "    @%p_b0 ld.global.nc.f32 %f_pbs, [%rd_gbs];").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_gb, %r_n, 8, %rd_gb;").unwrap();
        writeln!(out, "    shr.u32 %r_t0, %r_n, {gs_shift};").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_gbs, %r_t0, 64, %rd_gbs;").unwrap();
    }
}

/// Commits prefetched A and cooperatively dequantizes & stores B into SMEM stage 0 (prologue).
fn emit_fast_commit_ab(out: &mut String, config: &GemmQ4Config) {
    let as_stride = config.as_stride();
    let bs_stride = config.bs_f32_stride();

    if config.uses_skinny_nt_4k_cta() {
        // 8-warp Skinny NT 32x128x32 prologue commit: store A (%fpa0..3), shfl scale & B nibbles, dequant 2 B words
        let fb03 = ["%fb0", "%fb1", "%fb2", "%fb3"];
        for c in 0..4u32 {
            writeln!(
                out,
                "    st.shared.f32 [%r_wr_a + {}], %fpa{c};",
                c * as_stride * 4
            )
            .unwrap();
        }
        writeln!(out, "    mov.u32 %r_t0, %tid.x;").unwrap();
        writeln!(out, "    and.b32 %r_t0, %r_t0, 1;").unwrap();
        writeln!(out, "    setp.ne.u32 %p0, %r_t0, 0;").unwrap();
        writeln!(out, "    mov.b32 %r_t1, %f_pbs;").unwrap();
        writeln!(
            out,
            "    shfl.sync.bfly.b32 %r_t2, %r_t1, 1, 0x1f, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    @%p0 mov.b32 %f_pbs, %r_t2;").unwrap();
        emit_skinny_nt_4k_b_transpose(out, "%p0");

        emit_lop3_dequant_4_to(out, "%r_pb0", "%f_pbs", fb03);
        emit_skinny_nt_4k_store_b_half4(out, config, 0, 0, fb03, false);
        writeln!(out, "    shr.b32 %r_t0, %r_pb0, 16;").unwrap();
        emit_lop3_dequant_4_to(out, "%r_t0", "%f_pbs", fb03);
        emit_skinny_nt_4k_store_b_half4(out, config, 0, 1, fb03, false);

        emit_lop3_dequant_4_to(out, "%r_pb1", "%f_pbs", fb03);
        emit_skinny_nt_4k_store_b_half4(out, config, 1, 0, fb03, false);
        writeln!(out, "    shr.b32 %r_t0, %r_pb1, 16;").unwrap();
        emit_lop3_dequant_4_to(out, "%r_t0", "%f_pbs", fb03);
        emit_skinny_nt_4k_store_b_half4(out, config, 1, 1, fb03, false);
        return;
    }

    if config.uses_skinny_nn_2k_cta() {
        // 4-warp Split-K-in-CTA NN skinny 32x128x16 prologue commit: store A (%fpa0..3) + 2 B words
        for c in 0..4u32 {
            writeln!(
                out,
                "    st.shared.f32 [%r_wr_a + {}], %fpa{c};",
                c * as_stride * 4
            )
            .unwrap();
        }
        emit_skinny_bk8_dequant_store_b_word(out, config, "%r_pb0", "%f_pbs", 0, 0);
        emit_skinny_bk8_dequant_store_b_word(out, config, "%r_pb1", "%f_pbs1", 1, 0);
        return;
    }

    // 1. Store A step 0 while dequantizing low 4 nibbles of B -> %fb0..3
    if config.uses_tiny_m_tile() {
        for c in 0..4u32 {
            writeln!(
                out,
                "    @%p_a1 st.shared.f32 [%r_wr_a + {}], %fpa{c};",
                c * as_stride * 4
            )
            .unwrap();
        }
    } else if !config.transpose_lhs {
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
    if !config.uses_tiny_m_tile() {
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
fn emit_fast_path(
    out: &mut String,
    config: &GemmQ4Config,
    split_k: bool,
    stream_k: bool,
    smem_tail_off: u32,
) {
    let bm = config.bm;
    let bn = config.bn;
    let bk = config.bk;
    let gs = config.group_size;
    let chunk_k = config.splitk_chunk_k();
    let as_stride = config.as_stride();
    let bs_stride = config.bs_f32_stride();
    let as_stage_bytes = config.as_stage_bytes();
    let stage_bytes = config.fast_stage_bytes();
    let skinny_nn2k = config.uses_skinny_nn_2k_cta();
    let skinny_nt4k = config.uses_skinny_nt_4k_cta();
    let skinny_splitk = config.uses_skinny_splitk_cta();
    let tiny = config.uses_tiny_m_tile();
    let inner_pairs = if skinny_splitk {
        3u32
    } else {
        (bk / 2) - 1 // 7 pairs (k = 0..13) + final pair (k = 14..15)
    };
    let use_k_slice = split_k || stream_k;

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
    if split_k {
        writeln!(out, "    mov.u32 %r_t0, %ctaid.z;").unwrap();
        writeln!(out, "    ld.param.u32 %r_t1, [param_split_k];").unwrap();
        writeln!(out, "    div.u32 %r_bz, %r_t0, %r_t1;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    }
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_a];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_a, %rd_bz, %rd_tmp, %rd_a;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_b];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bq, %rd_bz, %rd_tmp, %rd_bq;").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bs, %rd_bz, %rd_tmp, %rd_bs;").unwrap();

    // Check alignment: ptr_a % 16 == 0, ld_a % 4 == 0, ptr_bq % (16 for Skinny NT v4.u32 else 4) == 0,
    // K (or klen) >= BK, and (NT: K % gs == 0) or (NN: N % gs == 0, where gs >= 8 is pow2).
    let ld_a_reg = if config.transpose_lhs { "%r_m" } else { "%r_k" };
    writeln!(out, "    and.b64 %rd_tmp, %rd_a, 15;").unwrap();
    writeln!(out, "    setp.eq.u64 %p0, %rd_tmp, 0;").unwrap();
    writeln!(out, "    and.b32 %r_t0, {ld_a_reg}, 3;").unwrap();
    writeln!(out, "    setp.eq.and.u32 %p0, %r_t0, 0, %p0;").unwrap();
    let bq_align_mask = if skinny_nt4k { 15u32 } else { 3u32 };
    writeln!(out, "    and.b64 %rd_tmp, %rd_bq, {bq_align_mask};").unwrap();
    writeln!(out, "    setp.eq.and.u64 %p0, %rd_tmp, 0, %p0;").unwrap();
    if config.transpose_rhs {
        emit_rem_u32(out, "%r_k", gs, "%r_t0");
    } else {
        writeln!(out, "    and.b32 %r_t0, %r_n, {};", gs - 1).unwrap();
    }
    writeln!(out, "    setp.eq.and.u32 %p0, %r_t0, 0, %p0;").unwrap();
    if use_k_slice {
        writeln!(out, "    sub.u32 %r_t0, %r_kend, %r_kstart;").unwrap();
        writeln!(out, "    setp.ge.and.u32 %p0, %r_t0, {bk}, %p0;").unwrap();
    } else {
        writeln!(out, "    setp.ge.and.u32 %p0, %r_k, {bk}, %p0;").unwrap();
    }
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
        emit_cta_swizzle(out, bm, bn);
    }
    emit_thread_tile_coords(out, config);

    // 32-bit SMEM base and per-thread read pointers (%r_cur_a, %r_cur_bq = Bs_f32, NN %r_cur_b_g1)
    writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_smem_base, %rd_tmp;").unwrap();
    if tiny {
        writeln!(out, "    shl.b32 %r_t0, %r_ty, 2;").unwrap();
        writeln!(out, "    add.u32 %r_cur_a, %r_smem_base, %r_t0;").unwrap();
        writeln!(out, "    shl.b32 %r_t0, %r_tx, 4;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, {as_stage_bytes};").unwrap();
        writeln!(out, "    add.u32 %r_cur_bq, %r_smem_base, %r_t0;").unwrap();
    } else if skinny_nt4k {
        // Skinny NT 32x128x32 loop-invariant swizzle:
        // - As: wk = tid >> 6 (0..3), lm_swiz = lm ^ wk -> 0 inner-loop XORs!
        // - Bs: ln_swiz = ln ^ ((wk & 2) << 1) (n ^ 16 for wk >= 2) -> 0 inner-loop XORs!
        writeln!(out, "    shr.u32 %r_t2, %r_tid, 6;").unwrap(); // wk in 0..3
        writeln!(out, "    xor.b32 %r_t1, %r_lm, %r_t2;").unwrap(); // lm_swiz = lm ^ wk
        writeln!(out, "    shl.b32 %r_t0, %r_t1, 4;").unwrap(); // (lm_swiz * 4) * 4 bytes
        writeln!(
            out,
            "    mad.lo.u32 %r_t0, %r_t2, {}, %r_t0;",
            8 * as_stride * 4
        )
        .unwrap();
        writeln!(out, "    add.u32 %r_cur_a, %r_smem_base, %r_t0;").unwrap();

        writeln!(out, "    and.b32 %r_t3, %r_t2, 2;").unwrap();
        writeln!(out, "    shl.b32 %r_t3, %r_t3, 1;").unwrap(); // 4 iff wk >= 2 else 0
        writeln!(out, "    xor.b32 %r_t1, %r_ln, %r_t3;").unwrap(); // ln_swiz = ln ^ (wk>=2 ? 4 : 0)
        writeln!(out, "    shl.b32 %r_t0, %r_wn, 8;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 4;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t1;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, {as_stage_bytes};").unwrap();
        writeln!(
            out,
            "    mad.lo.u32 %r_t0, %r_t2, {}, %r_t0;",
            8 * bs_stride * 4
        )
        .unwrap();
        writeln!(out, "    add.u32 %r_cur_bq, %r_smem_base, %r_t0;").unwrap();
    } else {
        writeln!(out, "    shl.b32 %r_t0, %r_wm, 7;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_lm, 4;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t1;").unwrap();
        if skinny_nn2k {
            // Split-K-in-CTA (NN): warp-group wk = tid >> 6 offsets into k = 8..15
            writeln!(out, "    shr.u32 %r_t2, %r_tid, 6;").unwrap();
            writeln!(
                out,
                "    mad.lo.u32 %r_t0, %r_t2, {}, %r_t0;",
                8 * as_stride * 4
            )
            .unwrap();
        }
        writeln!(out, "    add.u32 %r_cur_a, %r_smem_base, %r_t0;").unwrap();

        writeln!(out, "    shl.b32 %r_t0, %r_wn, 8;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_ln, 4;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t1;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, {as_stage_bytes};").unwrap();
        if skinny_nn2k {
            writeln!(out, "    shr.u32 %r_t2, %r_tid, 6;").unwrap();
            writeln!(
                out,
                "    mad.lo.u32 %r_t0, %r_t2, {}, %r_t0;",
                8 * bs_stride * 4
            )
            .unwrap();
        }
        writeln!(out, "    add.u32 %r_cur_bq, %r_smem_base, %r_t0;").unwrap();
    }

    // Setup A hoisted global & SMEM write pointers
    if tiny {
        // A[M, K] (8x16, 128 threads): only warp 0 (tid < 32) loads 8 rows x 4 vec4
        writeln!(out, "    setp.lt.u32 %p_a1, %r_tid, 32;").unwrap();
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 2;").unwrap();
        writeln!(out, "    and.b32 %r_t0, %r_t0, 7;").unwrap(); // row_local (0..7)
        writeln!(out, "    and.b32 %r_t1, %r_tid, 3;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap(); // k_local (0,4,8,12)
        writeln!(out, "    mad.lo.u32 %r_t2, %r_t1, {as_stride}, %r_t0;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    add.u32 %r_wr_a, %r_smem_base, %r_t2;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_bm, %r_t0;").unwrap();
        writeln!(out, "    setp.lt.and.u32 %p_a0, %r_t0, %r_m, %p_a1;").unwrap();
        if use_k_slice {
            writeln!(out, "    add.u32 %r_t1, %r_t1, %r_kstart;").unwrap();
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_k, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_ga, %rd_a, %rd_elem;").unwrap();
    } else if skinny_nt4k {
        // A[M, K] (32x32, 256 threads): 8 threads/row (128B/row coalesced!), swizzle m ^ (wk << 2)
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 3;").unwrap(); // row_local (0..31)
        writeln!(out, "    and.b32 %r_t1, %r_tid, 7;").unwrap(); // k_vec (0..7)
        writeln!(out, "    and.b32 %r_t3, %r_t1, 6;").unwrap();
        writeln!(out, "    shl.b32 %r_t3, %r_t3, 1;").unwrap(); // (k_vec >> 1) << 2 = wk << 2
        writeln!(out, "    xor.b32 %r_t3, %r_t0, %r_t3;").unwrap(); // m_swiz = row_local ^ (wk << 2)
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap(); // k_local (0,4,...,28)
        writeln!(out, "    mad.lo.u32 %r_t2, %r_t1, {as_stride}, %r_t3;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    add.u32 %r_wr_a, %r_smem_base, %r_t2;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_bm, %r_t0;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_a0, %r_t0, %r_m;").unwrap();
        if use_k_slice {
            writeln!(out, "    add.u32 %r_t1, %r_t1, %r_kstart;").unwrap();
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_k, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_ga, %rd_a, %rd_elem;").unwrap();
    } else if skinny_nn2k {
        // A[M, K] (32x16, 128 threads): 4 threads/row (k_local = 0,4,8,12 -> 64B/row), 32 rows in 1 step!
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 2;").unwrap(); // row_local (0..31)
        writeln!(out, "    and.b32 %r_t1, %r_tid, 3;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap(); // k_local (0,4,8,12)
        writeln!(out, "    mad.lo.u32 %r_t2, %r_t1, {as_stride}, %r_t0;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    add.u32 %r_wr_a, %r_smem_base, %r_t2;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_bm, %r_t0;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_a0, %r_t0, %r_m;").unwrap();
        if use_k_slice {
            writeln!(out, "    add.u32 %r_t1, %r_t1, %r_kstart;").unwrap();
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_k, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_ga, %rd_a, %rd_elem;").unwrap();
    } else if !config.transpose_lhs {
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
        if use_k_slice {
            writeln!(out, "    add.u32 %r_t1, %r_t1, %r_kstart;").unwrap();
        }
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
        if use_k_slice {
            writeln!(out, "    add.u32 %r_t0, %r_t0, %r_kstart;").unwrap();
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_m, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_ga, %rd_a, %rd_elem;").unwrap();
    }

    // Setup B hoisted global & SMEM write pointers
    if skinny_nt4k {
        // 2 lanes/col x v4.u32 (32B/row = 2 BK=32 tiles, 16 rows/warp), kh==0 scale (%p_b1), swizzle n ^ 16 for kh==1
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 1;").unwrap(); // n_local (0..127)
        writeln!(out, "    and.b32 %r_t1, %r_tid, 1;").unwrap(); // kh (0..1)
        writeln!(out, "    shl.b32 %r_t4, %r_t1, 4;").unwrap(); // 16 iff kh==1 else 0
        writeln!(out, "    xor.b32 %r_t4, %r_t0, %r_t4;").unwrap(); // n_swiz = n_local ^ (kh ? 16 : 0)
        writeln!(out, "    shl.b32 %r_t2, %r_t1, 4;").unwrap(); // k_base = kh * 16
        writeln!(out, "    mad.lo.u32 %r_t3, %r_t2, {bs_stride}, %r_t4;").unwrap();
        writeln!(out, "    shl.b32 %r_t3, %r_t3, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t3, %r_t3, {as_stage_bytes};").unwrap();
        writeln!(out, "    add.u32 %r_wr_b, %r_smem_base, %r_t3;").unwrap();

        writeln!(out, "    add.u32 %r_t0, %r_bn, %r_t0;").unwrap(); // global row_n
        writeln!(out, "    setp.lt.u32 %p_b0, %r_t0, %r_n;").unwrap();
        writeln!(out, "    setp.eq.and.u32 %p_b1, %r_t1, 0, %p_b0;").unwrap(); // kh == 0 && col < N
        writeln!(out, "    shr.u32 %r_t2, %r_k, 1;").unwrap(); // K / 2 bytes per row
        writeln!(out, "    shl.b32 %r_t3, %r_t1, 4;").unwrap(); // kh * 16 bytes (sub-tile 0 / sub-tile 1)
        if use_k_slice {
            writeln!(out, "    shr.u32 %r_t4, %r_kstart, 1;").unwrap();
            writeln!(out, "    add.u32 %r_t3, %r_t3, %r_t4;").unwrap();
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t3;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_t2, %rd_tmp;").unwrap();
        writeln!(out, "    add.u64 %rd_gb, %rd_bq, %rd_elem;").unwrap();

        emit_div_u32(out, "%r_k", gs, "%r_t2"); // blocks_per_row = K / gs
        if use_k_slice {
            emit_div_u32(out, "%r_kstart", gs, "%r_t3");
            writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t3;").unwrap();
            writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_t2, %rd_tmp;").unwrap();
        } else {
            writeln!(out, "    mul.wide.u32 %rd_elem, %r_t0, %r_t2;").unwrap();
        }
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_gbs, %rd_bs, %rd_elem;").unwrap();

        if gs == 32 || gs == 64 {
            let bs_align_mask = if gs == 32 { 15u32 } else { 7u32 };
            writeln!(out, "    and.b64 %rd_tmp, %rd_bs, {bs_align_mask};").unwrap();
            writeln!(out, "    setp.eq.u64 %p_bs_vec, %rd_tmp, 0;").unwrap();
            writeln!(out, "    and.b32 %r_t0, %r_k, 127;").unwrap();
            writeln!(out, "    setp.eq.and.u32 %p_bs_vec, %r_t0, 0, %p_bs_vec;").unwrap();
        }
    } else if config.transpose_rhs {
        // NT B[N, K]: n_local = tid & (BN-1), k_half = tid >> log2(BN) (0..1)
        let n_mask = bn - 1;
        let k_shift = bn.trailing_zeros();
        writeln!(out, "    and.b32 %r_t0, %r_tid, {n_mask};").unwrap(); // n_local
        writeln!(out, "    shr.u32 %r_t1, %r_tid, {k_shift};").unwrap(); // k_half
        writeln!(out, "    shl.b32 %r_t2, %r_t1, 3;").unwrap(); // k_base = k_half * 8
        writeln!(out, "    mad.lo.u32 %r_t3, %r_t2, {bs_stride}, %r_t0;").unwrap();
        writeln!(out, "    shl.b32 %r_t3, %r_t3, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t3, %r_t3, {as_stage_bytes};").unwrap();
        writeln!(out, "    add.u32 %r_wr_b, %r_smem_base, %r_t3;").unwrap();

        writeln!(out, "    add.u32 %r_t0, %r_bn, %r_t0;").unwrap(); // global row_n
        writeln!(out, "    setp.lt.u32 %p_b0, %r_t0, %r_n;").unwrap();
        writeln!(out, "    shr.u32 %r_t2, %r_k, 1;").unwrap(); // K / 2 bytes per row
        writeln!(out, "    shl.b32 %r_t3, %r_t1, 2;").unwrap(); // k_half * 4 bytes
        if use_k_slice {
            writeln!(out, "    shr.u32 %r_t4, %r_kstart, 1;").unwrap();
            writeln!(out, "    add.u32 %r_t3, %r_t3, %r_t4;").unwrap();
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t3;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_t2, %rd_tmp;").unwrap();
        writeln!(out, "    add.u64 %rd_gb, %rd_bq, %rd_elem;").unwrap();

        emit_div_u32(out, "%r_k", gs, "%r_t2"); // blocks_per_row = K / gs
        if use_k_slice {
            emit_div_u32(out, "%r_kstart", gs, "%r_t3");
            writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t3;").unwrap();
            writeln!(out, "    mad.wide.u32 %rd_elem, %r_t0, %r_t2, %rd_tmp;").unwrap();
        } else {
            writeln!(out, "    mul.wide.u32 %rd_elem, %r_t0, %r_t2;").unwrap();
        }
        writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_gbs, %rd_bs, %rd_elem;").unwrap();
    } else {
        // NN B[K, N] (Skinny NN / BK=16 fallback gs == 8 / tiny_m)
        let gs_shift = gs.trailing_zeros();
        let n_vecs = bn / 8;
        let k_shift = n_vecs.trailing_zeros();
        let n_mask = n_vecs - 1;
        writeln!(out, "    shr.u32 %r_t0, %r_tid, {k_shift};").unwrap(); // k_local
        writeln!(out, "    and.b32 %r_t1, %r_tid, {n_mask};").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 3;").unwrap(); // n_local = n_vec8 * 8
        writeln!(out, "    mad.lo.u32 %r_t2, %r_t0, {bs_stride}, %r_t1;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t2, %r_t2, {as_stage_bytes};").unwrap();
        writeln!(out, "    add.u32 %r_wr_b, %r_smem_base, %r_t2;").unwrap();

        if use_k_slice {
            writeln!(out, "    add.u32 %r_t0, %r_t0, %r_kstart;").unwrap();
        }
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
    let bk_shift = bk.trailing_zeros();
    if skinny_nt4k {
        // Compute remaining tiles before prologue so 2-tile B prefetch knows if total_tiles >= 2
        if use_k_slice {
            writeln!(out, "    sub.u32 %r_t0, %r_kend, %r_kstart;").unwrap();
            writeln!(out, "    shr.u32 %r_kt_rem, %r_t0, {bk_shift};").unwrap();
        } else {
            writeln!(out, "    shr.u32 %r_kt_rem, %r_k, {bk_shift};").unwrap();
        }
        writeln!(out, "    sub.u32 %r_kt_rem, %r_kt_rem, 1;").unwrap();
    }
    let fpa_count = if tiny || skinny_splitk { 4u32 } else { 8u32 };
    for c in 0..fpa_count {
        writeln!(out, "    mov.f32 %fpa{c}, 0f00000000;").unwrap();
    }
    writeln!(out, "    mov.b32 %r_pb0, 0x88888888;").unwrap();
    writeln!(out, "    mov.f32 %f_pbs, 0f00000000;").unwrap();
    if skinny_splitk {
        writeln!(out, "    mov.b32 %r_pb1, 0x88888888;").unwrap();
    }
    if skinny_nt4k {
        writeln!(out, "    mov.b32 %r_pb2, 0x88888888;").unwrap();
        writeln!(out, "    mov.b32 %r_pb3, 0x88888888;").unwrap();
        if gs == 32 {
            writeln!(out, "    mov.f32 %f_pbs1, 0f00000000;").unwrap();
            writeln!(out, "    mov.f32 %f_pbs2, 0f00000000;").unwrap();
            writeln!(out, "    mov.f32 %f_pbs3, 0f00000000;").unwrap();
        } else if gs == 64 {
            writeln!(out, "    mov.f32 %f_pbs1, 0f00000000;").unwrap();
        }
    }
    if skinny_nn2k {
        writeln!(out, "    mov.f32 %f_pbs1, 0f00000000;").unwrap();
    }

    emit_fast_load_a(out, config);
    emit_fast_load_b(out, config, false, use_k_slice);
    emit_fast_commit_ab(out, config);

    writeln!(out, "    add.u32 %r_wr_a, %r_wr_a, {stage_bytes};").unwrap();
    writeln!(out, "    add.u32 %r_wr_b, %r_wr_b, {stage_bytes};").unwrap();
    writeln!(out, "    mov.s32 %r_stage_delta, {stage_bytes};").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    // Preload kk = 0 fragments from SMEM stage 0 into register buffer 0
    if tiny {
        emit_tiny_lds_a(out, "%r_cur_a", 0, 0, as_stride);
        emit_tiny_lds_b(out, "%r_cur_bq", 0, 0, bs_stride);
    } else {
        emit_warp_lds_a(out, "%r_cur_a", 0, 0, 0, as_stride);
        emit_warp_lds_a(out, "%r_cur_a", 0, 1, 0, as_stride);
        emit_warp_lds_b(out, "%r_cur_bq", 0, 0, 0, bs_stride);
        emit_warp_lds_b(out, "%r_cur_bq", 0, 1, 0, bs_stride);
    }

    // Remaining full tiles after tile 0: kt_rem = (klen / BK) - 1
    if !skinny_nt4k {
        if use_k_slice {
            writeln!(out, "    sub.u32 %r_t0, %r_kend, %r_kstart;").unwrap();
            writeln!(out, "    shr.u32 %r_kt_rem, %r_t0, {bk_shift};").unwrap();
        } else {
            writeln!(out, "    shr.u32 %r_kt_rem, %r_k, {bk_shift};").unwrap();
        }
        writeln!(out, "    sub.u32 %r_kt_rem, %r_kt_rem, 1;").unwrap();
    }

    // === MAIN K-LOOP ===
    let rewind_a = inner_pairs * 2 * as_stride * 4;
    let rewind_b = inner_pairs * 2 * bs_stride * 4;
    writeln!(out, "\nFAST_K_LOOP:").unwrap();
    writeln!(out, "    setp.gt.u32 %p_has_next, %r_kt_rem, 0;").unwrap();
    writeln!(out, "    @!%p_has_next bra FAST_SKIP_PREFETCH;").unwrap();
    emit_fast_load_a(out, config);
    emit_fast_load_b(out, config, true, use_k_slice);
    writeln!(out, "FAST_SKIP_PREFETCH:").unwrap();

    if skinny_nt4k {
        // Fully unrolled 8 K-steps (k_rel = 0..7 = 512 FMAs) for 8-warp Skinny NT 32x128x32:
        // Spreads 4 A STS + scale/B shfl + 16 lop3 + 16 B STS evenly across k=1..7 (<= 18 LSU cyc/step, 44 <= 48 in k=5..7).
        emit_skinny_nt_4k_k0_k7_with_commit(out, config);
    } else if skinny_nn2k {
        // Fully unrolled 8 K-steps (k_rel = 0..7) for 4-warp Split-K-in-CTA NN 32x128x16:
        // k = 0..5 pure FMA+LDS; k = 6 overlaps A + Word 0 commit (%fpa0..3); k = 7 overlaps Word 1 (%fb0..3)!
        for k_step in 0..6u32 {
            let cur = k_step & 1;
            let nxt = cur ^ 1;
            emit_k_step_interleaved(
                out,
                "%r_cur_a",
                "%r_cur_bq",
                cur,
                nxt,
                Some(k_step + 1),
                as_stride,
                bs_stride,
            );
        }
        emit_skinny_bk8_k6_k7_with_both_words(out, config);
    } else {
        writeln!(out, "    add.u32 %r_kc, %r_cur_a, {rewind_a};").unwrap();
        writeln!(out, "FAST_INNER_PAIR:").unwrap();
        if tiny {
            emit_tiny_k_step_interleaved(
                out,
                "%r_cur_a",
                "%r_cur_bq",
                0,
                1,
                Some(1),
                as_stride,
                bs_stride,
            );
            emit_tiny_k_step_interleaved(
                out,
                "%r_cur_a",
                "%r_cur_bq",
                1,
                0,
                Some(2),
                as_stride,
                bs_stride,
            );
        } else {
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
        }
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

        // Final pair: k = BK-2 (preload k = BK-1) and k = BK-1
        if tiny {
            emit_tiny_k_step_interleaved(
                out,
                "%r_cur_a",
                "%r_cur_bq",
                0,
                1,
                Some(1),
                as_stride,
                bs_stride,
            );
            emit_tiny_k_step_final_with_commit(out, config);
        } else {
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
        }
    }

    // End of K-tile: sync (1 barrier!), rewind (if rolled), flip double-buffer stages, preload kk=0
    writeln!(out, "    @!%p_has_next bra FAST_LOOP_DONE;").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();
    if !skinny_splitk {
        writeln!(out, "    sub.u32 %r_cur_a, %r_cur_a, {rewind_a};").unwrap();
        writeln!(out, "    sub.u32 %r_cur_bq, %r_cur_bq, {rewind_b};").unwrap();
    }
    writeln!(out, "    add.s32 %r_cur_a, %r_cur_a, %r_stage_delta;").unwrap();
    writeln!(out, "    add.s32 %r_cur_bq, %r_cur_bq, %r_stage_delta;").unwrap();
    writeln!(out, "    sub.s32 %r_wr_a, %r_wr_a, %r_stage_delta;").unwrap();
    writeln!(out, "    sub.s32 %r_wr_b, %r_wr_b, %r_stage_delta;").unwrap();
    writeln!(out, "    neg.s32 %r_stage_delta, %r_stage_delta;").unwrap();

    if tiny {
        emit_tiny_lds_a(out, "%r_cur_a", 0, 0, as_stride);
        emit_tiny_lds_b(out, "%r_cur_bq", 0, 0, bs_stride);
    } else {
        emit_warp_lds_a(out, "%r_cur_a", 0, 0, 0, as_stride);
        emit_warp_lds_a(out, "%r_cur_a", 0, 1, 0, as_stride);
        emit_warp_lds_b(out, "%r_cur_bq", 0, 0, 0, bs_stride);
        emit_warp_lds_b(out, "%r_cur_bq", 0, 1, 0, bs_stride);
    }

    writeln!(out, "    sub.u32 %r_kt_rem, %r_kt_rem, 1;").unwrap();
    writeln!(out, "    bra FAST_K_LOOP;").unwrap();

    writeln!(out, "\nFAST_LOOP_DONE:").unwrap();
    if config.transpose_rhs {
        // K % gs == 0 and gs % 16 == 0 => klen % 16 == 0 always
        writeln!(out, "    bra EPILOGUE;").unwrap();
    } else if stream_k {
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
        writeln!(out, "    and.b32 %r_t0, %r_t1, {};", bk - 1).unwrap();
        writeln!(out, "    setp.eq.u32 %p0, %r_t0, 0;").unwrap();
        writeln!(out, "    @%p0 bra EPILOGUE;").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    sub.u32 %r_kbase, %r_kend, %r_t0;").unwrap();
    } else if split_k {
        // Recompute kstart/kend so neither was live inside FAST_K_LOOP.
        writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
        writeln!(out, "    mov.u32 %r_t0, %ctaid.z;").unwrap();
        writeln!(out, "    ld.param.u32 %r_t1, [param_split_k];").unwrap();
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
        writeln!(out, "    sub.u32 %r_t1, %r_kend, %r_kstart;").unwrap();
        writeln!(out, "    and.b32 %r_t0, %r_t1, {};", bk - 1).unwrap();
        writeln!(out, "    setp.eq.u32 %p0, %r_t0, 0;").unwrap();
        writeln!(out, "    @%p0 bra EPILOGUE;").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    sub.u32 %r_kbase, %r_kend, %r_t0;").unwrap();
    } else {
        // Check if K % BK != 0 requires a single tail tile in the fallback path
        writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
        writeln!(out, "    and.b32 %r_t0, %r_k, {};", bk - 1).unwrap();
        writeln!(out, "    setp.eq.u32 %p0, %r_t0, 0;").unwrap();
        writeln!(out, "    @%p0 bra EPILOGUE;").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    sub.u32 %r_kbase, %r_k, %r_t0;").unwrap();
    }
}

/// Emits the compact, exact scalar-guarded fallback path for odd/unaligned shapes,
/// arbitrary even `group_size >= 2`, and `K % BK != 0` tails.
fn emit_fallback_path(
    out: &mut String,
    config: &GemmQ4Config,
    split_k: bool,
    stream_k: bool,
    smem_tail_off: u32,
) {
    let bm = config.bm;
    let bn = config.bn;
    let bk = config.bk;
    let tm = config.tm;
    let tn = config.tn;
    let gs = config.group_size;
    let chunk_k = config.splitk_chunk_k();
    let num_threads = config.num_threads();
    let as_stride = config.as_stride();
    let as_stage_bytes = config.as_stage_bytes();
    let bsq_off = as_stage_bytes;
    let bss_off = bsq_off + config.bsq_stage_bytes();
    let brem_off = bss_off + config.bss_stage_bytes();
    let s_per_row = config.scales_per_row();
    let use_warp_tile = config.uses_8x8_warp_layout();
    let vec_cols = tn.is_multiple_of(4);
    let col_group_stride = config.col_group_stride();
    let k_end_reg = if split_k || stream_k {
        "%r_kend"
    } else {
        "%r_k"
    };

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
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_a];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_a, %rd_bz, %rd_tmp, %rd_a;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_b];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bq, %rd_bz, %rd_tmp, %rd_bq;").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bs, %rd_bz, %rd_tmp, %rd_bs;").unwrap();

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
        emit_cta_swizzle(out, bm, bn);
    }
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

    let (a_outer, a_ld, a_col_bound) = if !config.transpose_lhs {
        emit_div_rem(out, "%r_kc", bk / 4, "%r_t1", "%r_t2"); // t1=m_local, t2=k_vec
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    mad.lo.u32 %r_sw_addr, %r_t2, {as_stride}, %r_t1;").unwrap();
        writeln!(out, "    shl.b32 %r_sw_addr, %r_sw_addr, 2;").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_sw_addr;").unwrap();
        writeln!(out, "    add.u32 %r_row, %r_bm, %r_t1;").unwrap();
        writeln!(out, "    add.u32 %r_col, %r_kbase, %r_t2;").unwrap();
        ("%r_m", "%r_k", k_end_reg)
    } else {
        emit_div_rem(out, "%r_kc", bm / 4, "%r_t1", "%r_t2"); // t1=k_local, t2=m_vec
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    mad.lo.u32 %r_sw_addr, %r_t1, {as_stride}, %r_t2;").unwrap();
        writeln!(out, "    shl.b32 %r_sw_addr, %r_sw_addr, 2;").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_sw_addr;").unwrap();
        writeln!(out, "    add.u32 %r_row, %r_kbase, %r_t1;").unwrap();
        writeln!(out, "    add.u32 %r_col, %r_bm, %r_t2;").unwrap();
        (k_end_reg, "%r_m", "%r_m")
    };
    writeln!(out, "    setp.ge.u32 %p0, %r_row, {a_outer};").unwrap();
    writeln!(out, "    @%p0 bra FB_LA_STORE;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, {a_ld}, %rd_tmp;").unwrap();
    writeln!(out, "    shl.b64 %rd_elem, %rd_elem, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_a, %rd_elem;").unwrap();
    for c in 0..4u32 {
        if c == 0 {
            writeln!(out, "    setp.lt.u32 %p0, %r_col, {a_col_bound};").unwrap();
            writeln!(out, "    @%p0 ld.global.f32 %fpa0, [%rd_addr];").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_col_c, %r_col, {c};").unwrap();
            writeln!(out, "    setp.lt.u32 %p0, %r_col_c, {a_col_bound};").unwrap();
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

    let (b_outer, b_ld, b_col_bound) = if config.transpose_rhs {
        let bsq_stride = config.bsq_nt_stride();
        emit_div_rem(out, "%r_kc", bk / 8, "%r_t1", "%r_t2"); // t1=n_local, t2=k_chunk
        writeln!(out, "    mad.lo.u32 %r_sw_addr, %r_t2, {bsq_stride}, %r_t1;").unwrap();
        writeln!(out, "    shl.b32 %r_sw_addr, %r_sw_addr, 2;").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_sw_addr, {bsq_off};").unwrap();
        writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_sw_addr;").unwrap();
        writeln!(out, "    add.u32 %r_row, %r_bn, %r_t1;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 3;").unwrap();
        writeln!(out, "    add.u32 %r_col, %r_kbase, %r_t2;").unwrap();
        ("%r_n", "%r_k", k_end_reg)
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
        (k_end_reg, "%r_n", "%r_n")
    };
    writeln!(out, "    setp.ge.u32 %p0, %r_row, {b_outer};").unwrap();
    writeln!(out, "    @%p0 bra FB_LBQ_STORE;").unwrap();
    writeln!(out, "    mov.b32 %r_pb0, 0;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_elem, %r_row, {b_ld}, %rd_tmp;").unwrap();
    writeln!(out, "    mov.u32 %r_pair, 0;").unwrap();
    writeln!(out, "FB_LBQ_NIB:").unwrap();
    writeln!(out, "    add.u32 %r_col_c, %r_col, %r_pair;").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_col_c, {b_col_bound};").unwrap();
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
        writeln!(out, "    setp.lt.and.u32 %p1, %r_kbase, {k_end_reg}, %p1;").unwrap();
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
        writeln!(out, "    setp.ge.u32 %p0, %r_row, {k_end_reg};").unwrap();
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

    // 4. Compact rolled inner compute loop over kk (split across 2 K-warp-groups for NN skinny)
    if config.uses_skinny_splitk_cta() {
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 6;").unwrap(); // wk in {0, 1}
        writeln!(out, "    shl.b32 %r_kc, %r_t0, 3;").unwrap(); // 0 or 8
        writeln!(
            out,
            "    mad.lo.u32 %r_cur_a, %r_kc, {}, %r_wr_a;",
            as_stride * 4
        )
        .unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_kc, 0;").unwrap(); // kk = 0..BK
        writeln!(out, "    mov.u32 %r_cur_a, %r_wr_a;").unwrap();
    }
    writeln!(out, "FB_COMP_LOOP:").unwrap();

    // Load A fragment into %fa0..tm-1
    if use_warp_tile {
        writeln!(
            out,
            "    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%r_cur_a];"
        )
        .unwrap();
        if tm == 8 {
            writeln!(
                out,
                "    ld.shared.v4.f32 {{%fa4, %fa5, %fa6, %fa7}}, [%r_cur_a + 64];"
            )
            .unwrap();
        }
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
                for i in 0..tm {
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
                for i in 0..tm {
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
    if config.uses_skinny_splitk_cta() {
        writeln!(out, "    and.b32 %r_t0, %r_kc, 7;").unwrap();
        writeln!(out, "    setp.ne.u32 %p0, %r_t0, 0;").unwrap();
    } else {
        writeln!(out, "    setp.lt.u32 %p0, %r_kc, {bk};").unwrap();
    }
    writeln!(out, "    @%p0 bra FB_COMP_LOOP;").unwrap();

    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    add.u32 %r_kbase, %r_kbase, {bk};").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_kbase, {k_end_reg};").unwrap();
    writeln!(out, "    @%p0 bra FALLBACK_K_LOOP;").unwrap();
}

/// Emits the fused scalar epilogue, reloading output parameters so they are not live across K-loop.
fn emit_epilogue(
    out: &mut String,
    config: &GemmQ4Config,
    split_k: bool,
    stream_k: bool,
    smem_tail_off: u32,
) {
    let bm = config.bm;
    let bn = config.bn;
    let tm = config.tm;
    let tn = config.tn;
    let has_bias = !split_k && !stream_k && config.epilogue.has_bias();
    let use_warp_tile = config.uses_8x8_warp_layout();
    let vec_cols = tn.is_multiple_of(4);
    let col_group_stride = config.col_group_stride();
    let out_elem_bytes = if split_k || stream_k {
        4u32
    } else {
        config.epilogue.output_elem_bytes() as u32
    };

    writeln!(out, "\nEPILOGUE:").unwrap();
    if config.uses_skinny_nt_4k_cta() {
        // 4-way Split-K-in-CTA reduce-scatter across ALL 256 threads inside smem[0..32768)
        // (strictly below 43,008 B Stream-K tail, 0 bank conflicts, 3 barriers):
        //   Step 1: wk in {0,1} stores hi half (%fc32..63) -> slot(wk), wk in {2,3} stores lo half
        //           (%fc0..31) -> slot(wk); each wk reads exclusive slot(wk^2) into %fc0..31.
        //   Step 2: even wk stores %fc16..31 -> exclusive slot(wk^2)[0..15] (0 extra barrier!);
        //           odd wk stores %fc0..15 -> slot(wk^2)[0..15] & shifts %fc16..31 -> %fc0..15;
        //           each wk reads slot(wk^3)[0..15] -> 16 final reduced outputs in %fc0..15!
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    mov.u32 %r_t0, %tid.x;").unwrap();
        writeln!(out, "    shr.u32 %r_t1, %r_t0, 6;").unwrap(); // wk in 0..3
        writeln!(out, "    and.b32 %r_t2, %r_t0, 63;").unwrap(); // local_t in 0..63
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
        writeln!(out, "    cvt.u32.u64 %r_smem_base, %rd_tmp;").unwrap();
        writeln!(out, "    add.u32 %r_t2, %r_smem_base, %r_t2;").unwrap();

        writeln!(out, "    shl.b32 %r_t3, %r_t1, 13;").unwrap(); // wk * 8192
        writeln!(out, "    add.u32 %r_sw_addr, %r_t2, %r_t3;").unwrap();
        writeln!(out, "    setp.ge.u32 %p0, %r_t1, 2;").unwrap();
        writeln!(out, "    @%p0 bra SK_WG4_S1W_HI;").unwrap();
        for c in 0..32u32 {
            writeln!(
                out,
                "    st.shared.f32 [%r_sw_addr + {}], %fc{};",
                c * 256,
                32 + c
            )
            .unwrap();
        }
        writeln!(out, "    bra SK_WG4_S1_SYNC;").unwrap();
        writeln!(out, "SK_WG4_S1W_HI:").unwrap();
        for c in 0..32u32 {
            writeln!(
                out,
                "    st.shared.f32 [%r_sw_addr + {}], %fc{c};",
                c * 256
            )
            .unwrap();
        }
        writeln!(out, "SK_WG4_S1_SYNC:").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();

        writeln!(out, "    xor.b32 %r_t3, %r_t1, 2;").unwrap();
        writeln!(out, "    shl.b32 %r_t3, %r_t3, 13;").unwrap(); // (wk ^ 2) * 8192
        writeln!(out, "    add.u32 %r_sw_addr, %r_t2, %r_t3;").unwrap();
        writeln!(out, "    @%p0 bra SK_WG4_S1R_HI;").unwrap();
        for c in 0..32u32 {
            writeln!(
                out,
                "    ld.shared.f32 %f_ep0, [%r_sw_addr + {}];",
                c * 256
            )
            .unwrap();
            writeln!(out, "    add.rn.f32 %fc{c}, %fc{c}, %f_ep0;").unwrap();
        }
        writeln!(out, "    bra SK_WG4_S2W;").unwrap();
        writeln!(out, "SK_WG4_S1R_HI:").unwrap();
        for c in 0..32u32 {
            writeln!(
                out,
                "    ld.shared.f32 %f_ep0, [%r_sw_addr + {}];",
                c * 256
            )
            .unwrap();
            writeln!(out, "    add.rn.f32 %fc{c}, %fc{}, %f_ep0;", 32 + c).unwrap();
        }
        writeln!(out, "SK_WG4_S2W:").unwrap();
        writeln!(out, "    and.b32 %r_t3, %r_t1, 1;").unwrap();
        writeln!(out, "    setp.ne.u32 %p1, %r_t3, 0;").unwrap();
        writeln!(out, "    @%p1 bra SK_WG4_S2W_ODD;").unwrap();
        for c in 0..16u32 {
            writeln!(
                out,
                "    st.shared.f32 [%r_sw_addr + {}], %fc{};",
                c * 256,
                16 + c
            )
            .unwrap();
        }
        writeln!(out, "    bra SK_WG4_S2_SYNC;").unwrap();
        writeln!(out, "SK_WG4_S2W_ODD:").unwrap();
        for c in 0..16u32 {
            writeln!(
                out,
                "    st.shared.f32 [%r_sw_addr + {}], %fc{c};",
                c * 256
            )
            .unwrap();
            writeln!(out, "    mov.f32 %fc{c}, %fc{};", 16 + c).unwrap();
        }
        writeln!(out, "SK_WG4_S2_SYNC:").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();

        writeln!(out, "    xor.b32 %r_t3, %r_t1, 3;").unwrap();
        writeln!(out, "    shl.b32 %r_t3, %r_t3, 13;").unwrap(); // (wk ^ 3) * 8192
        writeln!(out, "    add.u32 %r_sw_addr, %r_t2, %r_t3;").unwrap();
        for c in 0..16u32 {
            writeln!(
                out,
                "    ld.shared.f32 %f_ep0, [%r_sw_addr + {}];",
                c * 256
            )
            .unwrap();
            writeln!(out, "    add.rn.f32 %fc{c}, %fc{c}, %f_ep0;").unwrap();
        }
    } else if config.uses_skinny_nn_2k_cta() {
        // 2-way Split-K-in-CTA reduce-scatter across ALL 128 threads inside smem[0..16384)
        // (strictly below 21,504 B Stream-K tail, 0 bank conflicts, 2 barriers):
        //   wk=0 stores %fc32..63 -> slot(0), wk=1 stores %fc0..31 -> slot(1);
        //   each wk reads slot(wk^1) -> 32 final reduced outputs in %fc0..31!
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    mov.u32 %r_t0, %tid.x;").unwrap();
        writeln!(out, "    shr.u32 %r_t1, %r_t0, 6;").unwrap(); // wk in 0..1
        writeln!(out, "    and.b32 %r_t2, %r_t0, 63;").unwrap(); // local_t in 0..63
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
        writeln!(out, "    cvt.u32.u64 %r_smem_base, %rd_tmp;").unwrap();
        writeln!(out, "    add.u32 %r_t2, %r_smem_base, %r_t2;").unwrap();

        writeln!(out, "    shl.b32 %r_t3, %r_t1, 13;").unwrap(); // wk * 8192
        writeln!(out, "    add.u32 %r_sw_addr, %r_t2, %r_t3;").unwrap();
        writeln!(out, "    setp.ne.u32 %p0, %r_t1, 0;").unwrap();
        writeln!(out, "    @%p0 bra SK_WG2_W_HI;").unwrap();
        for c in 0..32u32 {
            writeln!(
                out,
                "    st.shared.f32 [%r_sw_addr + {}], %fc{};",
                c * 256,
                32 + c
            )
            .unwrap();
        }
        writeln!(out, "    bra SK_WG2_SYNC;").unwrap();
        writeln!(out, "SK_WG2_W_HI:").unwrap();
        for c in 0..32u32 {
            writeln!(
                out,
                "    st.shared.f32 [%r_sw_addr + {}], %fc{c};",
                c * 256
            )
            .unwrap();
        }
        writeln!(out, "SK_WG2_SYNC:").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();

        writeln!(out, "    xor.b32 %r_t3, %r_t1, 1;").unwrap();
        writeln!(out, "    shl.b32 %r_t3, %r_t3, 13;").unwrap(); // (wk ^ 1) * 8192
        writeln!(out, "    add.u32 %r_sw_addr, %r_t2, %r_t3;").unwrap();
        writeln!(out, "    @%p0 bra SK_WG2_R_HI;").unwrap();
        for c in 0..32u32 {
            writeln!(
                out,
                "    ld.shared.f32 %f_ep0, [%r_sw_addr + {}];",
                c * 256
            )
            .unwrap();
            writeln!(out, "    add.rn.f32 %fc{c}, %fc{c}, %f_ep0;").unwrap();
        }
        writeln!(out, "    bra SK_WG2_DONE;").unwrap();
        writeln!(out, "SK_WG2_R_HI:").unwrap();
        for c in 0..32u32 {
            writeln!(
                out,
                "    ld.shared.f32 %f_ep0, [%r_sw_addr + {}];",
                c * 256
            )
            .unwrap();
            writeln!(out, "    add.rn.f32 %fc{c}, %fc{}, %f_ep0;", 32 + c).unwrap();
        }
        writeln!(out, "SK_WG2_DONE:").unwrap();
    }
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
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_c];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_c, %rd_bz, %rd_tmp, %rd_c;").unwrap();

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
        emit_cta_swizzle(out, bm, bn);
    }
    emit_thread_tile_coords(out, config);

    if config.uses_skinny_nt_4k_cta() {
        // 4-way reduce-scatter: base_m = bm + lm * 4 + (wk >> 1) * 16 + (wk & 1) * 2 (2 rows/thread)
        writeln!(out, "    shr.u32 %r_t2, %r_tid, 6;").unwrap();
        writeln!(out, "    shr.u32 %r_t0, %r_t2, 1;").unwrap();
        writeln!(out, "    shl.b32 %r_t0, %r_t0, 4;").unwrap();
        writeln!(out, "    and.b32 %r_t3, %r_t2, 1;").unwrap();
        writeln!(out, "    shl.b32 %r_t3, %r_t3, 1;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t3;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_lm, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t4, %r_bm, %r_t0;").unwrap();
        writeln!(out, "    add.u32 %r_t4, %r_t4, %r_t1;").unwrap();
        // base_n = bn + warp_n * 64 + lane_n * 4
        writeln!(out, "    shl.b32 %r_t0, %r_wn, 6;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_ln, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t5, %r_bn, %r_t0;").unwrap();
        writeln!(out, "    add.u32 %r_t5, %r_t5, %r_t1;").unwrap();
    } else if config.uses_skinny_nn_2k_cta() {
        // 2-way reduce-scatter: base_m = bm + lm * 4 + wk * 16 (4 rows/thread)
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 6;").unwrap();
        writeln!(out, "    shl.b32 %r_t0, %r_t0, 4;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_lm, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t4, %r_bm, %r_t0;").unwrap();
        writeln!(out, "    add.u32 %r_t4, %r_t4, %r_t1;").unwrap();
        // base_n = bn + warp_n * 64 + lane_n * 4
        writeln!(out, "    shl.b32 %r_t0, %r_wn, 6;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_ln, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t5, %r_bn, %r_t0;").unwrap();
        writeln!(out, "    add.u32 %r_t5, %r_t5, %r_t1;").unwrap();
    } else if use_warp_tile {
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

    let ep_rows = if config.uses_skinny_nt_4k_cta() {
        2u32
    } else if config.uses_skinny_nn_2k_cta() {
        4u32
    } else {
        tm
    };
    for i in 0..ep_rows {
        let row_off = if config.uses_skinny_splitk_cta() {
            i
        } else if use_warp_tile {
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

/// Deterministic PTX entry-point symbol name for the companion Q4 GEMV kernels.
fn gemv_kernel_name(config: &GemmQ4Config, kind: &str) -> String {
    let trans_b = if config.transpose_rhs { "nt" } else { "nn" };
    format!(
        "gemv_q4_f32_{trans_b}_{kind}_g{}_{}_{}",
        config.group_size,
        config.epilogue.symbol_suffix(),
        config.target.ptx_target()
    )
}

/// Emits zero-shift `lop3.b32` + magic-bias subtraction for the low 4 nibbles of `src_reg`
/// into `%fw{base..base+3}` (producing exact signed integers `q_j - 8` in `[-8.0, +7.0]`, without scale).
fn emit_lop3_unpack_4_f32_at(out: &mut String, src_reg: &str, base: u32) {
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
    writeln!(out, "    mov.b32 %fw{}, %r_t1;", base).unwrap();
    writeln!(out, "    mov.b32 %fw{}, %r_t2;", base + 1).unwrap();
    writeln!(out, "    mov.b32 %fw{}, %r_t3;", base + 2).unwrap();
    writeln!(out, "    mov.b32 %fw{}, %r_t4;", base + 3).unwrap();
    writeln!(out, "    add.rn.f32 %fw{}, %fw{}, 0fCB000008;", base, base).unwrap();
    writeln!(
        out,
        "    add.rn.f32 %fw{}, %fw{}, 0fC9000080;",
        base + 1,
        base + 1
    )
    .unwrap();
    writeln!(
        out,
        "    add.rn.f32 %fw{}, %fw{}, 0fC7000800;",
        base + 2,
        base + 2
    )
    .unwrap();
    writeln!(
        out,
        "    add.rn.f32 %fw{}, %fw{}, 0fC5008000;",
        base + 3,
        base + 3
    )
    .unwrap();
}

/// Emits zero-shift `lop3.b32` + magic-bias subtraction for the low 4 nibbles of `src_reg`
/// into `%fw0..3`.
fn emit_lop3_unpack_4_f32(out: &mut String, src_reg: &str) {
    emit_lop3_unpack_4_f32_at(out, src_reg, 0);
}

/// Emits dedicated `M == 1` NT Q4 GEMV PTX (`W[N, K]`, K-contiguous, single-token LLM decode).
///
/// - `8` warps/CTA (`256` threads), `1` output col/warp (`BN = 8`, `512` CTAs at `N = 4096`).
/// - Double-buffered XOR-swizzled bank-conflict-free SMEM `As[2][1024]` (`8,192 B`, `.align 128`,
///   `0` bank conflicts, `8x` L2/Tex reuse of `A`).
/// - True 3-stage asynchronous ring pipeline for weights (`%rq`, `%rp`, `%rr` via L1-bypass
///   `ld.global.cs.v4.u32` = `1,536 B/warp` in ring, `1,024 B/warp` always in flight ahead of
///   compute, `0` register `mov`s, `0` `mul.wide` in K-loop) so `A` (`nc.v4.f32`) owns Pascal's
///   24 KB L1/Tex and stays L2-resident without weight or single-use scale eviction.
/// - Scale cache policy: `.cg.f32` (L1-bypass, L2-cached) so `A` (`nc.v4.f32`) owns Pascal's
///   24 KB L1/Tex without scale or weight eviction while `g64+` scale lines hit in 2 MB L2 across
///   consecutive K-tiles.
/// - Fits in `<= 60` regs (`0` spills, `0` stack, `8,192 B` SMEM) -> `50.0%` occ (`4 CTAs/SM`)
///   on BOTH `sm_61` AND `sm_52`.
fn emit_gemv1_q4_nt_ptx(config: &GemmQ4Config) -> String {
    let gs = config.group_size;
    let has_bias = config.epilogue.has_bias();
    let out_elem_bytes = config.epilogue.output_elem_bytes() as u32;
    let kernel_name = gemv_kernel_name(config, "m1");
    let const_scale_step = gs.is_power_of_two() && gs <= 1024;
    let gs_shift = gs.trailing_zeros();
    let s_cache = "cg";

    let mut out = String::with_capacity(28 * 1024);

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
    writeln!(out, ".maxntid {GEMV1_NT_THREADS}, 1, 1").unwrap();
    writeln!(out, "{{").unwrap();

    writeln!(
        out,
        "    .shared .align 128 .b8 smem[{GEMV1_NT_SMEM_BYTES}];"
    )
    .unwrap();

    writeln!(
        out,
        "    .reg .pred %p_next, %p_a, %p_col, %p_w0, %p_w1, %p_w2, %p_lane0, %p_ep0;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_warp, %r_lane, %r_bx, %r_bz, %r_n, %r_k, %r_col;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_smem_base, %r_wr_a, %r_rd_a, %r_kcur, %r_ak, %r_klane;"
    )
    .unwrap();
    writeln!(out, "    .reg .s32 %r_stage_delta;").unwrap();
    writeln!(out, "    .reg .u32 %r_t0, %r_t1, %r_t2, %r_t3, %r_t4;").unwrap();
    writeln!(out, "    .reg .u32 %rq<4>, %rp<4>, %rr<4>;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_a, %rd_bq, %rd_bs, %rd_c, %rd_bz, %rd_ga, %rd_w, %rd_ws, %rd_tmp, %rd_addr;"
    )
    .unwrap();
    if has_bias {
        writeln!(out, "    .reg .u64 %rd_bias;").unwrap();
        writeln!(out, "    .reg .f32 %fbias0;").unwrap();
    }
    writeln!(out, "    .reg .f32 %fa0, %fa1, %fa2, %fa3;").unwrap();
    writeln!(out, "    .reg .f32 %fp0, %fp1, %fp2, %fp3;").unwrap();
    writeln!(out, "    .reg .f32 %fw0, %fw1, %fw2, %fw3;").unwrap();
    writeln!(
        out,
        "    .reg .f32 %f_s0, %f_s1, %f_s2, %f_d0, %f_d1, %fc0;"
    )
    .unwrap();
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

    writeln!(out, "\n    ld.param.u64 %rd_a, [param_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bq, [param_b_nibbles];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs, [param_b_scales];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
    writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_a];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_a, %rd_bz, %rd_tmp, %rd_a;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_b];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bq, %rd_bz, %rd_tmp, %rd_bq;").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bs, %rd_bz, %rd_tmp, %rd_bs;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    mov.u32 %r_bx, %ctaid.x;").unwrap();
    writeln!(
        out,
        "    mad.lo.u32 %r_col, %r_bx, {GEMV1_NT_BN}, %r_warp;"
    )
    .unwrap();
    writeln!(out, "    setp.lt.u32 %p_col, %r_col, %r_n;").unwrap();
    writeln!(out, "    mov.f32 %fc0, 0f00000000;").unwrap();

    // Double-buffered XOR-swizzled bank-conflict-free SMEM As[2][1024] = 8,192 B (.align 128)
    writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_smem_base, %rd_tmp;").unwrap();
    writeln!(out, "    shr.u32 %r_t0, %r_tid, 3;").unwrap();
    writeln!(out, "    and.b32 %r_t1, %r_tid, 7;").unwrap();
    writeln!(out, "    and.b32 %r_t2, %r_t0, 7;").unwrap();
    writeln!(out, "    xor.b32 %r_t1, %r_t1, %r_t2;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_t0, 7;").unwrap();
    writeln!(out, "    shl.b32 %r_t1, %r_t1, 4;").unwrap();
    writeln!(out, "    or.b32 %r_t0, %r_t0, %r_t1;").unwrap();
    writeln!(out, "    add.u32 %r_wr_a, %r_smem_base, %r_t0;").unwrap();

    writeln!(out, "    shl.b32 %r_t0, %r_lane, 7;").unwrap();
    writeln!(out, "    and.b32 %r_t1, %r_lane, 7;").unwrap();
    writeln!(out, "    shl.b32 %r_t1, %r_t1, 4;").unwrap();
    writeln!(out, "    or.b32 %r_t0, %r_t0, %r_t1;").unwrap();
    writeln!(out, "    add.u32 %r_rd_a, %r_smem_base, %r_t0;").unwrap();
    writeln!(out, "    mov.s32 %r_stage_delta, 4096;").unwrap();

    // Hoisted global A, W, and scale base pointers (0 mul.wide in K-loop!)
    writeln!(out, "    shl.b32 %r_ak, %r_tid, 2;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_ak, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_ga, %rd_a, %rd_tmp;").unwrap();

    writeln!(out, "    shl.b32 %r_klane, %r_lane, 5;").unwrap();
    writeln!(out, "    shr.u32 %r_t0, %r_k, 1;").unwrap();
    writeln!(out, "    shl.b32 %r_t1, %r_lane, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_tmp, %r_col, %r_t0, %rd_tmp;").unwrap();
    writeln!(out, "    add.u64 %rd_w, %rd_bq, %rd_tmp;").unwrap();

    if const_scale_step {
        writeln!(out, "    shr.u32 %r_t0, %r_k, {gs_shift};").unwrap();
        writeln!(out, "    shr.u32 %r_t1, %r_klane, {gs_shift};").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_tmp, %r_col, %r_t0, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_tmp, %rd_tmp, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_ws, %rd_bs, %rd_tmp;").unwrap();
    } else {
        emit_div_u32(&mut out, "%r_k", gs, "%r_t0");
        writeln!(out, "    mul.wide.u32 %rd_tmp, %r_col, %r_t0;").unwrap();
        writeln!(out, "    shl.b64 %rd_tmp, %rd_tmp, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_ws, %rd_bs, %rd_tmp;").unwrap();
    }

    let emit_load_w = |out: &mut String, slot: u32, pfx: &str| {
        writeln!(out, "    setp.lt.and.u32 %p_w{slot}, %r_klane, %r_k, %p_col;").unwrap();
        writeln!(
            out,
            "    @%p_w{slot} ld.global.cs.v4.u32 {{{pfx}0, {pfx}1, {pfx}2, {pfx}3}}, [%rd_w];"
        )
        .unwrap();
        if const_scale_step {
            writeln!(
                out,
                "    @%p_w{slot} ld.global.{s_cache}.f32 %f_s{slot}, [%rd_ws];"
            )
            .unwrap();
        } else {
            emit_div_u32(out, "%r_klane", gs, "%r_t1");
            writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
            writeln!(out, "    add.u64 %rd_addr, %rd_ws, %rd_tmp;").unwrap();
            writeln!(
                out,
                "    @%p_w{slot} ld.global.nc.f32 %f_s{slot}, [%rd_addr];"
            )
            .unwrap();
        }
    };

    let emit_load_a = |out: &mut String| {
        writeln!(out, "    setp.lt.u32 %p_a, %r_ak, %r_k;").unwrap();
        writeln!(out, "    mov.f32 %fp0, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %fp1, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %fp2, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %fp3, 0f00000000;").unwrap();
        writeln!(
            out,
            "    @%p_a ld.global.nc.v4.f32 {{%fp0, %fp1, %fp2, %fp3}}, [%rd_ga];"
        )
        .unwrap();
    };

    let emit_advance_all = |out: &mut String| {
        writeln!(out, "    add.u32 %r_kcur, %r_kcur, 1024;").unwrap();
        writeln!(out, "    add.u32 %r_ak, %r_ak, 1024;").unwrap();
        writeln!(out, "    add.u32 %r_klane, %r_klane, 1024;").unwrap();
        writeln!(out, "    add.u64 %rd_ga, %rd_ga, 4096;").unwrap();
        writeln!(out, "    add.u64 %rd_w, %rd_w, 512;").unwrap();
        if const_scale_step {
            writeln!(out, "    add.u64 %rd_ws, %rd_ws, {};", (1024 / gs) * 4).unwrap();
        }
    };

    let emit_compute = |out: &mut String, slot: u32, pfx: &str| {
        writeln!(out, "    mov.f32 %f_d0, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %f_d1, 0f00000000;").unwrap();
        for w_idx in 0..4u32 {
            let v4_lo = w_idx * 2;
            let v4_hi = v4_lo + 1;
            if v4_lo == 0 {
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%r_rd_a];"
                )
                .unwrap();
            } else {
                writeln!(out, "    xor.b32 %r_t0, %r_rd_a, {};", v4_lo * 16).unwrap();
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%r_t0];"
                )
                .unwrap();
            }
            emit_lop3_unpack_4_f32(out, &format!("{pfx}{w_idx}"));
            writeln!(out, "    fma.rn.f32 %f_d0, %fw0, %fa0, %f_d0;").unwrap();
            writeln!(out, "    fma.rn.f32 %f_d1, %fw1, %fa1, %f_d1;").unwrap();
            writeln!(out, "    fma.rn.f32 %f_d0, %fw2, %fa2, %f_d0;").unwrap();
            writeln!(out, "    fma.rn.f32 %f_d1, %fw3, %fa3, %f_d1;").unwrap();

            writeln!(out, "    shr.b32 %r_t0, {pfx}{w_idx}, 16;").unwrap();
            writeln!(out, "    xor.b32 %r_t1, %r_rd_a, {};", v4_hi * 16).unwrap();
            writeln!(
                out,
                "    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%r_t1];"
            )
            .unwrap();
            emit_lop3_unpack_4_f32(out, "%r_t0");
            writeln!(out, "    fma.rn.f32 %f_d0, %fw0, %fa0, %f_d0;").unwrap();
            writeln!(out, "    fma.rn.f32 %f_d1, %fw1, %fa1, %f_d1;").unwrap();
            writeln!(out, "    fma.rn.f32 %f_d0, %fw2, %fa2, %f_d0;").unwrap();
            writeln!(out, "    fma.rn.f32 %f_d1, %fw3, %fa3, %f_d1;").unwrap();
        }
        writeln!(out, "    add.rn.f32 %f_d0, %f_d0, %f_d1;").unwrap();
        writeln!(
            out,
            "    @%p_w{slot} fma.rn.f32 %fc0, %f_d0, %f_s{slot}, %fc0;"
        )
        .unwrap();
    };

    // === PROLOGUE: Issue W(0)+S(0)+A(0), then W(1)+S(1)+A(1) BEFORE bar.sync 0 ===
    writeln!(out, "\n    mov.u32 %r_kcur, 0;").unwrap();
    emit_load_w(&mut out, 0, "%rq");
    emit_load_a(&mut out);
    emit_advance_all(&mut out);

    writeln!(out, "    setp.lt.u32 %p_next, %r_kcur, %r_k;").unwrap();
    writeln!(out, "    @!%p_next bra GEMV1_NT_PRO_1TILE;").unwrap();
    emit_load_w(&mut out, 1, "%rp");
    writeln!(
        out,
        "    st.shared.v4.f32 [%r_wr_a], {{%fp0, %fp1, %fp2, %fp3}};"
    )
    .unwrap();
    writeln!(out, "    add.s32 %r_wr_a, %r_wr_a, %r_stage_delta;").unwrap();
    emit_load_a(&mut out);
    emit_advance_all(&mut out);
    writeln!(out, "    bar.sync 0;").unwrap();

    // === 3-STAGE ASYNC RING LOOP (2 W loads ALWAYS in flight ahead of compute = 1,024 B/warp!) ===
    writeln!(out, "\nGEMV1_NT_LOOP:").unwrap();
    let stages: [(u32, &str, u32, &str, &str); 3] = [
        (2, "%rr", 0, "%rq", "GEMV1_NT_DRAIN_1"),
        (0, "%rq", 1, "%rp", "GEMV1_NT_DRAIN_2"),
        (1, "%rp", 2, "%rr", "GEMV1_NT_DRAIN_0"),
    ];
    for &(ld_slot, ld_pfx, cmp_slot, cmp_pfx, drain_lbl) in &stages {
        writeln!(out, "    setp.lt.u32 %p_next, %r_kcur, %r_k;").unwrap();
        writeln!(out, "    @!%p_next bra GEMV1_NT_SKIP_W_{cmp_slot};").unwrap();
        emit_load_w(&mut out, ld_slot, ld_pfx);
        writeln!(out, "GEMV1_NT_SKIP_W_{cmp_slot}:").unwrap();

        emit_compute(&mut out, cmp_slot, cmp_pfx);

        writeln!(
            out,
            "    st.shared.v4.f32 [%r_wr_a], {{%fp0, %fp1, %fp2, %fp3}};"
        )
        .unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    add.s32 %r_rd_a, %r_rd_a, %r_stage_delta;").unwrap();
        writeln!(out, "    sub.s32 %r_wr_a, %r_wr_a, %r_stage_delta;").unwrap();
        writeln!(out, "    neg.s32 %r_stage_delta, %r_stage_delta;").unwrap();
        writeln!(out, "    @!%p_next bra {drain_lbl};").unwrap();
        emit_load_a(&mut out);
        emit_advance_all(&mut out);
    }
    writeln!(out, "    bra GEMV1_NT_LOOP;").unwrap();

    writeln!(out, "\nGEMV1_NT_PRO_1TILE:").unwrap();
    writeln!(
        out,
        "    st.shared.v4.f32 [%r_wr_a], {{%fp0, %fp1, %fp2, %fp3}};"
    )
    .unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "\nGEMV1_NT_DRAIN_0:").unwrap();
    emit_compute(&mut out, 0, "%rq");
    writeln!(out, "    bra GEMV1_NT_REDUCE;").unwrap();

    writeln!(out, "\nGEMV1_NT_DRAIN_1:").unwrap();
    emit_compute(&mut out, 1, "%rp");
    writeln!(out, "    bra GEMV1_NT_REDUCE;").unwrap();

    writeln!(out, "\nGEMV1_NT_DRAIN_2:").unwrap();
    emit_compute(&mut out, 2, "%rr");

    // Warp shuffle reduction + fused epilogue
    writeln!(out, "\nGEMV1_NT_REDUCE:").unwrap();
    writeln!(out, "    @!%p_col bra GEMV1_NT_EXIT;").unwrap();
    for delta in [16u32, 8, 4, 2, 1] {
        writeln!(out, "    mov.b32 %r_t0, %fc0;").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_t1, %r_t0, {delta}, 31, 0xFFFFFFFF;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_d0, %r_t1;").unwrap();
        writeln!(out, "    add.rn.f32 %fc0, %fc0, %f_d0;").unwrap();
    }
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    setp.eq.u32 %p_lane0, %r_lane, 0;").unwrap();
    writeln!(out, "    @!%p_lane0 bra GEMV1_NT_EXIT;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_bx, %ctaid.x;").unwrap();
    writeln!(
        out,
        "    mad.lo.u32 %r_col, %r_bx, {GEMV1_NT_BN}, %r_warp;"
    )
    .unwrap();
    writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_c, [param_c];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_c];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_c, %rd_bz, %rd_tmp, %rd_c;").unwrap();
    if has_bias {
        writeln!(out, "    ld.param.u64 %rd_bias, [param_bias];").unwrap();
        writeln!(out, "    mul.wide.u32 %rd_tmp, %r_col, 4;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_bias, %rd_tmp;").unwrap();
        writeln!(out, "    ld.global.f32 %fbias0, [%rd_addr];").unwrap();
    }
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
    emit_scale_u64(&mut out, "%rd_tmp", out_elem_bytes);
    writeln!(out, "    add.u64 %rd_addr, %rd_c, %rd_tmp;").unwrap();
    emit_epilogue_store(
        &mut out,
        config.epilogue,
        "%fc0",
        has_bias.then_some("%fbias0"),
        "%rd_addr",
    );

    writeln!(out, "\nGEMV1_NT_EXIT:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();

    out
}

/// Emits batched `2 <= M <= 8` NT Q4 GEMV PTX (`W[N, K]`, K-contiguous):
///
/// - `4` warps = `128` threads (`l_k = tid & 15` = 16 K-lanes x `v2.u32` = `8 B = 16` nibbles/col ->
///   `128 B` exact cache line/col + `32 B` `g32` scale sector; `l_n = tid >> 4` = 8 N-subwarps x
///   `C_t = 4` cols/thread -> `BN = 32` cols/CTA, `K_step = 256`).
/// - Hoisted `%rd_a`, `%r_wr_a`, `%r_smem_base`, `%r_kbase` (zero per-tile address recomputation).
/// - Zero-extra-reg 2-stage prefetch: issues `W(next)` + `S(next)` directly into freed `%rq0..7` /
///   `%f_s0..3` at `k_j == 15` (before final 32 FMAs + `A(next)` + 2 barriers), and overlaps
///   `A(next)` row_half 0 (`%fa0..3` + `%fw0..3`) before Barrier 1.
/// - Fast `k + 256 <= kend` inner path, 4-const zero-shift `lop3`, 0-bank-conflict XOR-swizzled
///   `As[8 KB]` (`32` `LDS.128`/tile = `16` FMAs/`LDS.128`), `M <= 4` row-skip, and 4-step
///   `shfl.sync.down` (`8, 4, 2, 1`).
/// - Fits in `<= 72` regs, `0` spills, `0` stack, `8,192 / 8,256 B` SMEM -> `7 CTAs/SM = 28 warps/SM
///   = 43.75%` occupancy (`140` CTAs/wave) on BOTH `sm_61` AND `sm_52`.
fn emit_gemv_batch_q4_nt_ptx(config: &GemmQ4Config) -> String {
    emit_gemv_batch_q4_nt_ptx_impl(config, false)
}

fn emit_gemv_batch_q4_nt_ptx_impl(config: &GemmQ4Config, stream_k: bool) -> String {
    let gs = config.group_size;
    let has_bias = !stream_k && config.epilogue.has_bias();
    let out_elem_bytes = if stream_k {
        4u32
    } else {
        config.epilogue.output_elem_bytes() as u32
    };
    let kernel_name = if stream_k {
        gemv_kernel_name(config, "mb_streamk")
    } else {
        gemv_kernel_name(config, "mb")
    };
    let const_scale_step = gs.is_power_of_two() && gs <= GEMVB_NT_K_STEP;
    let acc_count = GEMV_BATCH_MAX_M * GEMVB_NT_COLS_PER_THREAD; // 32
    let smem_bytes = if stream_k {
        GEMVB_NT_STREAMK_SMEM_BYTES
    } else {
        GEMVB_NT_SMEM_BYTES
    };
    let chunk_k = lcm_u32(GEMVB_NT_K_STEP, gs);
    let done_lbl = if stream_k {
        "NT_MB_TILE_DONE"
    } else {
        "NT_MB_EXIT"
    };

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
    if stream_k {
        writeln!(out, "    .param .u64 param_bs_c,").unwrap();
        writeln!(out, "    .param .u32 param_dp_tiles,").unwrap();
        writeln!(out, "    .param .u32 param_tile_offset,").unwrap();
        writeln!(out, "    .param .u32 param_k_chunks,").unwrap();
        writeln!(out, "    .param .u32 param_total_work").unwrap();
    } else {
        writeln!(out, "    .param .u64 param_bs_c").unwrap();
    }
    writeln!(out, ")").unwrap();
    writeln!(out, ".maxntid {GEMVB_NT_THREADS}, 1, 1").unwrap();
    writeln!(out, ".minnctapersm {GEMVB_NT_STREAMK_CTAS_PER_SM}").unwrap();
    writeln!(out, "{{").unwrap();

    writeln!(out, "    .shared .align 256 .b8 smem[{smem_bytes}];").unwrap();

    writeln!(
        out,
        "    .reg .pred %p0, %p1, %p_next, %p_fast, %p_c0, %p_c1, %p_c2, %p_c3, %p_w0, %p_lk0, %p_ep0;"
    )
    .unwrap();
    if stream_k {
        writeln!(out, "    .reg .pred %p_full;").unwrap();
    }
    writeln!(out, "    .reg .pred %p_ar0, %p_ar1, %p_m4;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_lk, %r_bx, %r_by, %r_bm, %r_bn, %r_bz, %r_m, %r_n, %r_k, %r_kstart, %r_kend, %r_col0;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_smem_base, %r_wr_a, %r_rd, %r_kbase;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_t0, %r_t1, %r_t2, %r_t3, %r_t4, %r_t5;"
    )
    .unwrap();
    writeln!(out, "    .reg .u32 %rq<8>;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_a, %rd_bq, %rd_bs, %rd_c, %rd_bz, %rd_w0, %rd_ws0, %rd_tmp, %rd_addr;"
    )
    .unwrap();
    if !const_scale_step {
        writeln!(out, "    .reg .u64 %rd_ws_row0;").unwrap();
    }
    if has_bias {
        writeln!(out, "    .reg .u64 %rd_bias;").unwrap();
        writeln!(out, "    .reg .f32 %fbias0, %fbias1, %fbias2, %fbias3;").unwrap();
    }
    writeln!(out, "    .reg .f32 %fa<4>;").unwrap();
    writeln!(out, "    .reg .f32 %fw<4>;").unwrap();
    writeln!(out, "    .reg .f32 %f_s0, %f_s1, %f_s2, %f_s3, %f_d0;").unwrap();
    writeln!(out, "    .reg .f32 %fc<{acc_count}>;").unwrap();
    writeln!(out, "    .reg .f32 %f_ep0, %f_ep1, %f_ep2;").unwrap();
    if !stream_k
        && matches!(
            config.epilogue,
            EpilogueKind::CastF16 | EpilogueKind::BiasCastF16
        )
    {
        writeln!(out, "    .reg .b16 %h_ep0;").unwrap();
    }
    if !stream_k
        && matches!(
            config.epilogue,
            EpilogueKind::CastI8 | EpilogueKind::BiasCastI8
        )
    {
        writeln!(out, "    .reg .s32 %r_ep0;").unwrap();
    }

    if stream_k {
        emit_streamk_loop_header(
            &mut out,
            GEMV_BATCH_MAX_M,
            GEMVB_NT_BN,
            chunk_k,
            acc_count,
            GEMVB_NT_SMEM_BYTES,
        );
        writeln!(
            out,
            "    ld.shared.u32 %r_bn, [smem + {}];",
            GEMVB_NT_SMEM_BYTES + 16
        )
        .unwrap();
        writeln!(out, "    setp.ge.u32 %p0, %r_kstart, %r_kend;").unwrap();
        writeln!(out, "    @%p0 bra NT_MB_TILE_DONE;").unwrap();
    } else {
        writeln!(out, "\n    mov.u32 %r_tid, %tid.x;").unwrap();
        writeln!(out, "    mov.u32 %r_bx, %ctaid.x;").unwrap();
        writeln!(out, "    shl.b32 %r_bn, %r_bx, 5;").unwrap(); // ctaid.x * 32
        writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
        writeln!(out, "    mov.u32 %r_kstart, 0;").unwrap();
        writeln!(out, "    mov.u32 %r_kend, %r_k;").unwrap();
        for idx in 0..acc_count {
            writeln!(out, "    mov.f32 %fc{idx}, 0f00000000;").unwrap();
        }
    }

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

    // Thread mapping: l_k = tid & 15 (16 K-lanes x 16 nibbles = 8 B v2.u32 -> 128 B full line/col!),
    // subwarp = tid >> 4 (8 N-subwarps x 4 cols = 32 = BN cols/CTA!)
    writeln!(out, "    and.b32 %r_lk, %r_tid, 15;").unwrap();
    writeln!(out, "    shr.u32 %r_t0, %r_tid, 4;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
    writeln!(out, "    add.u32 %r_col0, %r_bn, %r_t0;").unwrap();
    for c in 0..4u32 {
        if c == 0 {
            writeln!(out, "    setp.lt.u32 %p_c0, %r_col0, %r_n;").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_t0, %r_col0, {c};").unwrap();
            writeln!(out, "    setp.lt.u32 %p_c{c}, %r_t0, %r_n;").unwrap();
        }
    }
    writeln!(out, "    setp.le.u32 %p_m4, %r_m, 4;").unwrap();

    // Single-buffered transposed XOR-swizzled SMEM: As[2 row_halves][16 k_j][16 swiz_lk][4 rows] = 8,192 B
    // Writer (128t): arow = tid & 3, k_vec = tid >> 2 (0..31), lk_w = k_vec >> 2 (0..7),
    // ch_w = k_vec & 3 (0..3), swiz_lk = lk_w ^ (ch_w << 1) -> ZERO STS & LDS bank conflicts!
    writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_smem_base, %rd_tmp;").unwrap();
    writeln!(out, "    and.b32 %r_t5, %r_tid, 31;").unwrap(); // lane (0..31)
    writeln!(out, "    and.b32 %r_t0, %r_t5, 3;").unwrap(); // arow (0..3)
    writeln!(out, "    shr.u32 %r_t1, %r_t5, 2;").unwrap(); // k_sub (0..7)
    writeln!(out, "    shr.u32 %r_t2, %r_tid, 5;").unwrap(); // warp (0..3)
    writeln!(out, "    shl.b32 %r_t2, %r_t2, 3;").unwrap(); // warp * 8
    writeln!(out, "    or.b32 %r_t1, %r_t2, %r_t1;").unwrap(); // k_vec (0..31)
    writeln!(out, "    shr.u32 %r_t2, %r_t1, 2;").unwrap(); // lk_w (0..7)
    writeln!(out, "    and.b32 %r_t3, %r_t1, 3;").unwrap(); // ch_w (0..3)
    writeln!(out, "    shl.b32 %r_t4, %r_t3, 1;").unwrap(); // ch_w << 1
    writeln!(out, "    xor.b32 %r_t2, %r_t2, %r_t4;").unwrap(); // swiz_lk (0..7)
    writeln!(out, "    shl.b32 %r_t3, %r_t3, 10;").unwrap(); // ch_w * 1024
    writeln!(out, "    shl.b32 %r_t2, %r_t2, 4;").unwrap(); // swiz_lk * 16
    writeln!(out, "    shl.b32 %r_t4, %r_t0, 2;").unwrap(); // arow * 4
    writeln!(out, "    or.b32 %r_t3, %r_t3, %r_t2;").unwrap();
    writeln!(out, "    or.b32 %r_t3, %r_t3, %r_t4;").unwrap();
    writeln!(out, "    add.u32 %r_wr_a, %r_smem_base, %r_t3;").unwrap();

    writeln!(out, "    setp.lt.u32 %p_ar0, %r_t0, %r_m;").unwrap();
    writeln!(out, "    add.u32 %r_t2, %r_t0, 4;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_ar1, %r_t2, %r_m;").unwrap();
    writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap(); // k_vec * 4 (0..124)
    writeln!(out, "    add.u32 %r_t1, %r_kstart, %r_t1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_tmp, %r_t0, %r_k, %rd_tmp;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp, %rd_tmp, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();

    // Hoisted B nibble & scale pointers (each K-lane owns 16 nibbles = 8 B -> 128 B full line/col!)
    writeln!(out, "    shr.u32 %r_t0, %r_k, 1;").unwrap();
    writeln!(out, "    shr.u32 %r_t3, %r_kstart, 1;").unwrap();
    writeln!(out, "    shl.b32 %r_t4, %r_lk, 3;").unwrap(); // l_k * 8 B
    writeln!(out, "    add.u32 %r_t3, %r_t3, %r_t4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t3;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_tmp, %r_col0, %r_t0, %rd_tmp;").unwrap();
    writeln!(out, "    add.u64 %rd_w0, %rd_bq, %rd_tmp;").unwrap();

    let gs_shift = gs.trailing_zeros();
    if const_scale_step {
        writeln!(out, "    shr.u32 %r_t0, %r_k, {gs_shift};").unwrap();
    } else {
        emit_div_u32(&mut out, "%r_k", gs, "%r_t0");
    }
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_col0, %r_t0;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp, %rd_tmp, 2;").unwrap();
    if const_scale_step {
        writeln!(out, "    add.u64 %rd_ws0, %rd_bs, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b32 %r_t3, %r_lk, 4;").unwrap(); // l_k * 16
        writeln!(out, "    add.u32 %r_t3, %r_kstart, %r_t3;").unwrap();
        writeln!(out, "    shr.u32 %r_t3, %r_t3, {gs_shift};").unwrap();
        writeln!(out, "    shl.b32 %r_t3, %r_t3, 2;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t3;").unwrap();
        writeln!(out, "    add.u64 %rd_ws0, %rd_ws0, %rd_tmp;").unwrap();
    } else {
        writeln!(out, "    add.u64 %rd_ws_row0, %rd_bs, %rd_tmp;").unwrap();
    }
    writeln!(out, "    mov.u32 %r_kbase, %r_kstart;").unwrap();

    // === PROLOGUE: Load tile 0 (W0 -> %rq0..7, S0 -> %f_s0..3, A0 -> As) & advance pointers ===
    writeln!(out, "    shl.b32 %r_t0, %r_lk, 4;").unwrap();
    writeln!(out, "    add.u32 %r_t0, %r_t0, %r_kstart;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_w0, %r_t0, %r_kend;").unwrap();
    if !const_scale_step {
        emit_div_u32(&mut out, "%r_t0", gs, "%r_t2");
        writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t2;").unwrap();
        writeln!(out, "    add.u64 %rd_ws0, %rd_ws_row0, %rd_tmp;").unwrap();
    }
    for i in 0..8u32 {
        writeln!(out, "    mov.u32 %rq{i}, 0x88888888;").unwrap();
    }
    for c in 0..4u32 {
        writeln!(out, "    mov.f32 %f_s{c}, 0f00000000;").unwrap();
    }
    writeln!(out, "    shr.u32 %r_t2, %r_k, 1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t2;").unwrap();
    writeln!(out, "    mov.u64 %rd_addr, %rd_w0;").unwrap();
    for c in 0..4u32 {
        if c > 0 {
            writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp;").unwrap();
        }
        writeln!(out, "    and.pred %p0, %p_w0, %p_c{c};").unwrap();
        writeln!(
            out,
            "    @%p0 ld.global.cs.v2.u32 {{%rq{}, %rq{}}}, [%rd_addr];",
            c * 2,
            c * 2 + 1
        )
        .unwrap();
    }
    if const_scale_step {
        writeln!(out, "    shr.u32 %r_t0, %r_k, {gs_shift};").unwrap();
    } else {
        emit_div_u32(&mut out, "%r_k", gs, "%r_t0");
    }
    writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t0;").unwrap();
    writeln!(out, "    mov.u64 %rd_addr, %rd_ws0;").unwrap();
    for c in 0..4u32 {
        if c > 0 {
            writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp;").unwrap();
        }
        writeln!(out, "    and.pred %p0, %p_w0, %p_c{c};").unwrap();
        writeln!(out, "    @%p0 ld.global.nc.f32 %f_s{c}, [%rd_addr];").unwrap();
    }

    // Load A(0) -> As
    writeln!(out, "    setp.lt.u32 %p0, %r_t1, %r_kend;").unwrap();
    writeln!(out, "    add.u32 %r_t2, %r_t1, 128;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_w0, %r_t2, %r_kend;").unwrap();
    for j in 0..4u32 {
        writeln!(out, "    mov.f32 %fa{j}, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %fw{j}, 0f00000000;").unwrap();
    }
    writeln!(out, "    and.pred %p1, %p0, %p_ar0;").unwrap();
    writeln!(
        out,
        "    @%p1 ld.global.nc.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    and.pred %p1, %p_w0, %p_ar0;").unwrap();
    writeln!(
        out,
        "    @%p1 ld.global.nc.v4.f32 {{%fw0, %fw1, %fw2, %fw3}}, [%rd_a + 512];"
    )
    .unwrap();
    for j in 0..4u32 {
        writeln!(out, "    st.shared.f32 [%r_wr_a + {}], %fa{j};", j * 256).unwrap();
    }
    for j in 0..4u32 {
        writeln!(
            out,
            "    st.shared.f32 [%r_wr_a + {}], %fw{j};",
            128 + j * 256
        )
        .unwrap();
    }
    writeln!(out, "    @%p_m4 bra NT_MB_PRO_A1_SKIP;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_addr, %r_k, 16, %rd_a;").unwrap();
    for j in 0..4u32 {
        writeln!(out, "    mov.f32 %fa{j}, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %fw{j}, 0f00000000;").unwrap();
    }
    writeln!(out, "    and.pred %p1, %p0, %p_ar1;").unwrap();
    writeln!(
        out,
        "    @%p1 ld.global.nc.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd_addr];"
    )
    .unwrap();
    writeln!(out, "    and.pred %p1, %p_w0, %p_ar1;").unwrap();
    writeln!(
        out,
        "    @%p1 ld.global.nc.v4.f32 {{%fw0, %fw1, %fw2, %fw3}}, [%rd_addr + 512];"
    )
    .unwrap();
    for j in 0..4u32 {
        writeln!(
            out,
            "    st.shared.f32 [%r_wr_a + {}], %fa{j};",
            4096 + j * 256
        )
        .unwrap();
    }
    for j in 0..4u32 {
        writeln!(
            out,
            "    st.shared.f32 [%r_wr_a + {}], %fw{j};",
            4096 + 128 + j * 256
        )
        .unwrap();
    }
    writeln!(out, "NT_MB_PRO_A1_SKIP:").unwrap();

    writeln!(out, "    add.u32 %r_kbase, %r_kbase, {GEMVB_NT_K_STEP};").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, 1024;").unwrap();
    writeln!(out, "    add.u64 %rd_w0, %rd_w0, 128;").unwrap();
    if const_scale_step {
        writeln!(
            out,
            "    add.u64 %rd_ws0, %rd_ws0, {};",
            (GEMVB_NT_K_STEP / gs) * 4
        )
        .unwrap();
    }
    writeln!(out, "    bar.sync 0;").unwrap();

    // === MAIN OVERLAPPED K-LOOP (zero-extra-reg W+S+A prefetch, fast k+256<=kend path, <= 72r!) ===
    writeln!(out, "    @%p_m4 bra NT_MB_LOOP_M4;").unwrap();

    for (rows, suffix) in [(8u32, "M8"), (4u32, "M4")] {
        writeln!(out, "\nNT_MB_LOOP_{suffix}:").unwrap();
        if stream_k {
            writeln!(
                out,
                "    ld.shared.u32 %r_t1, [smem + {}];",
                GEMVB_NT_SMEM_BYTES + 24
            )
            .unwrap();
        } else {
            writeln!(out, "    ld.param.u32 %r_t1, [param_k];").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p_next, %r_kbase, %r_t1;").unwrap();
        writeln!(out, "    add.u32 %r_t2, %r_kbase, {GEMVB_NT_K_STEP};").unwrap();
        writeln!(out, "    setp.le.u32 %p_fast, %r_t2, %r_t1;").unwrap();

        // 1. Straight-line 16 k_j steps (512 FMAs, 16 FMAs/LDS.128, zero-shift 4-const lop3!)
        writeln!(out, "    shl.b32 %r_t0, %r_lk, 4;").unwrap();
        writeln!(out, "    add.u32 %r_rd, %r_smem_base, %r_t0;").unwrap();
        for k_j in 0..16u32 {
            let word = k_j / 8;
            let in_word = k_j & 7;
            let k_off = k_j * 256;
            if k_j > 0 && (k_j & 3) == 0 {
                let xor_imm = if k_j == 8 { 96u32 } else { 32u32 };
                writeln!(out, "    xor.b32 %r_rd, %r_rd, {xor_imm};").unwrap();
            }
            writeln!(
                out,
                "    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%r_rd + {k_off}];"
            )
            .unwrap();

            // Zero-shift 4-const lop3 (ONLY 1 shr per 8 nibbles -> -24 shifts/tile!)
            let (mask, magic, bias) = match in_word & 3 {
                0 => ("0x0000000F", "0x4B000000", "0fCB000008"),
                1 => ("0x000000F0", "0x49000000", "0fC9000080"),
                2 => ("0x00000F00", "0x47000000", "0fC7000800"),
                _ => ("0x0000F000", "0x45000000", "0fC5008000"),
            };
            for c in 0..4u32 {
                let q_reg = format!("%rq{}", c * 2 + word);
                writeln!(
                    out,
                    "    lop3.b32 %r_t0, {q_reg}, {mask}, {magic}, 0xEA;"
                )
                .unwrap();
                writeln!(out, "    mov.b32 %fw{c}, %r_t0;").unwrap();
            }
            for c in 0..4u32 {
                writeln!(out, "    add.rn.f32 %fw{c}, %fw{c}, {bias};").unwrap();
            }
            for c in 0..4u32 {
                writeln!(out, "    mul.rn.f32 %fw{c}, %fw{c}, %f_s{c};").unwrap();
            }
            if in_word == 3 {
                for c in 0..4u32 {
                    let q_reg = format!("%rq{}", c * 2 + word);
                    writeln!(out, "    shr.b32 {q_reg}, {q_reg}, 16;").unwrap();
                }
            }

            // At k_j == 15 right after mul %fw, %f_s: BOTH %rq0..7 AND %f_s0..3 are 100% DEAD!
            // Issue W(next) & S(next) directly into %rq0..7 / %f_s0..3 on fast path BEFORE the
            // final 32 FMAs + A(next) + 2 barriers -> ZERO extra prefetch regs, ZERO movs!
            if k_j == 15 {
                writeln!(out, "    @!%p_fast bra NT_MB_PF_SKIP_{suffix};").unwrap();
                writeln!(out, "    ld.param.u32 %r_t2, [param_k];").unwrap();
                writeln!(out, "    shr.u32 %r_t0, %r_t2, 1;").unwrap();
                writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t0;").unwrap();
                writeln!(out, "    mov.u64 %rd_addr, %rd_w0;").unwrap();
                for c in 0..4u32 {
                    if c > 0 {
                        writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp;").unwrap();
                    }
                    writeln!(
                        out,
                        "    @%p_c{c} ld.global.cs.v2.u32 {{%rq{}, %rq{}}}, [%rd_addr];",
                        c * 2,
                        c * 2 + 1
                    )
                    .unwrap();
                }
                if const_scale_step {
                    writeln!(out, "    shr.u32 %r_t0, %r_t2, {gs_shift};").unwrap();
                } else {
                    writeln!(out, "    shl.b32 %r_t0, %r_lk, 4;").unwrap();
                    writeln!(out, "    add.u32 %r_t0, %r_t0, %r_kbase;").unwrap();
                    emit_div_u32(&mut out, "%r_t0", gs, "%r_t0");
                    writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
                    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t0;").unwrap();
                    writeln!(out, "    add.u64 %rd_ws0, %rd_ws_row0, %rd_tmp;").unwrap();
                    emit_div_u32(&mut out, "%r_t2", gs, "%r_t0");
                }
                writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
                writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t0;").unwrap();
                writeln!(out, "    mov.u64 %rd_addr, %rd_ws0;").unwrap();
                for c in 0..4u32 {
                    if c > 0 {
                        writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp;").unwrap();
                    }
                    writeln!(out, "    @%p_c{c} ld.global.nc.f32 %f_s{c}, [%rd_addr];").unwrap();
                }
                writeln!(out, "NT_MB_PF_SKIP_{suffix}:").unwrap();
            }

            for m in 0..4u32 {
                let c_base = m * 4;
                for c in 0..4u32 {
                    let dst = c_base + c;
                    writeln!(out, "    fma.rn.f32 %fc{dst}, %fw{c}, %fa{m}, %fc{dst};").unwrap();
                }
            }
            if rows > 4 {
                writeln!(
                    out,
                    "    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%r_rd + {}];",
                    4096 + k_off
                )
                .unwrap();
                for m in 4..8u32 {
                    let c_base = m * 4;
                    for c in 0..4u32 {
                        let dst = c_base + c;
                        writeln!(
                            out,
                            "    fma.rn.f32 %fc{dst}, %fw{c}, %fa{}, %fc{dst};",
                            m - 4
                        )
                        .unwrap();
                    }
                }
            }
        }

        // Exit immediately on final tile (skips trailing barriers & next-tile loads!)
        writeln!(out, "    @!%p_next bra NT_MB_REDUCE;").unwrap();

        // 2. Overlap A(next) row_half 0 BEFORE Barrier 1!
        writeln!(out, "    @!%p_fast bra NT_MB_TAIL_{suffix};").unwrap();
        writeln!(out, "    @!%p_ar0 bra NT_MB_AN0_ZERO_{suffix};").unwrap();
        writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd_a];"
        )
        .unwrap();
        writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fw0, %fw1, %fw2, %fw3}}, [%rd_a + 512];"
        )
        .unwrap();
        writeln!(out, "    bra NT_MB_AN0_BAR_{suffix};").unwrap();
        writeln!(out, "NT_MB_AN0_ZERO_{suffix}:").unwrap();
        for j in 0..4u32 {
            writeln!(out, "    mov.f32 %fa{j}, 0f00000000;").unwrap();
            writeln!(out, "    mov.f32 %fw{j}, 0f00000000;").unwrap();
        }
        writeln!(out, "NT_MB_AN0_BAR_{suffix}:").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        for j in 0..4u32 {
            writeln!(out, "    st.shared.f32 [%r_wr_a + {}], %fa{j};", j * 256).unwrap();
        }
        for j in 0..4u32 {
            writeln!(
                out,
                "    st.shared.f32 [%r_wr_a + {}], %fw{j};",
                128 + j * 256
            )
            .unwrap();
        }
        if rows > 4 {
            writeln!(out, "    @!%p_ar1 bra NT_MB_AN1_ZERO_{suffix};").unwrap();
            writeln!(out, "    ld.param.u32 %r_t2, [param_k];").unwrap();
            writeln!(out, "    mad.wide.u32 %rd_addr, %r_t2, 16, %rd_a;").unwrap();
            writeln!(
                out,
                "    ld.global.nc.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd_addr];"
            )
            .unwrap();
            writeln!(
                out,
                "    ld.global.nc.v4.f32 {{%fw0, %fw1, %fw2, %fw3}}, [%rd_addr + 512];"
            )
            .unwrap();
            writeln!(out, "    bra NT_MB_AN1_ST_{suffix};").unwrap();
            writeln!(out, "NT_MB_AN1_ZERO_{suffix}:").unwrap();
            for j in 0..4u32 {
                writeln!(out, "    mov.f32 %fa{j}, 0f00000000;").unwrap();
                writeln!(out, "    mov.f32 %fw{j}, 0f00000000;").unwrap();
            }
            writeln!(out, "NT_MB_AN1_ST_{suffix}:").unwrap();
            for j in 0..4u32 {
                writeln!(
                    out,
                    "    st.shared.f32 [%r_wr_a + {}], %fa{j};",
                    4096 + j * 256
                )
                .unwrap();
            }
            for j in 0..4u32 {
                writeln!(
                    out,
                    "    st.shared.f32 [%r_wr_a + {}], %fw{j};",
                    4096 + 128 + j * 256
                )
                .unwrap();
            }
        }
        writeln!(out, "    bra NT_MB_ADV_{suffix};").unwrap();

        // Rare partial tail tile (kbase < kend < kbase + 256): guarded W + S + A
        writeln!(out, "NT_MB_TAIL_{suffix}:").unwrap();
        if stream_k {
            writeln!(
                out,
                "    ld.shared.u32 %r_t1, [smem + {}];",
                GEMVB_NT_SMEM_BYTES + 24
            )
            .unwrap();
        } else {
            writeln!(out, "    ld.param.u32 %r_t1, [param_k];").unwrap();
        }
        writeln!(out, "    shl.b32 %r_t0, %r_lk, 4;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, %r_kbase;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_w0, %r_t0, %r_t1;").unwrap();
        if !const_scale_step {
            emit_div_u32(&mut out, "%r_t0", gs, "%r_t2");
            writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t2;").unwrap();
            writeln!(out, "    add.u64 %rd_ws0, %rd_ws_row0, %rd_tmp;").unwrap();
        }
        for i in 0..8u32 {
            writeln!(out, "    mov.u32 %rq{i}, 0x88888888;").unwrap();
        }
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %f_s{c}, 0f00000000;").unwrap();
        }
        writeln!(out, "    ld.param.u32 %r_t2, [param_k];").unwrap();
        writeln!(out, "    shr.u32 %r_t0, %r_t2, 1;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t0;").unwrap();
        writeln!(out, "    mov.u64 %rd_addr, %rd_w0;").unwrap();
        for c in 0..4u32 {
            if c > 0 {
                writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp;").unwrap();
            }
            writeln!(out, "    and.pred %p0, %p_w0, %p_c{c};").unwrap();
            writeln!(
                out,
                "    @%p0 ld.global.cs.v2.u32 {{%rq{}, %rq{}}}, [%rd_addr];",
                c * 2,
                c * 2 + 1
            )
            .unwrap();
        }
        if const_scale_step {
            writeln!(out, "    shr.u32 %r_t0, %r_t2, {gs_shift};").unwrap();
        } else {
            emit_div_u32(&mut out, "%r_t2", gs, "%r_t0");
        }
        writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t0;").unwrap();
        writeln!(out, "    mov.u64 %rd_addr, %rd_ws0;").unwrap();
        for c in 0..4u32 {
            if c > 0 {
                writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp;").unwrap();
            }
            writeln!(out, "    and.pred %p0, %p_w0, %p_c{c};").unwrap();
            writeln!(out, "    @%p0 ld.global.nc.f32 %f_s{c}, [%rd_addr];").unwrap();
        }
        writeln!(out, "    mov.u32 %r_t0, %tid.x;").unwrap();
        writeln!(out, "    and.b32 %r_t0, %r_t0, 0x7C;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, %r_kbase;").unwrap();
        writeln!(out, "    setp.lt.u32 %p0, %r_t0, %r_t1;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_t0, 128;").unwrap();
        writeln!(out, "    setp.lt.u32 %p_w0, %r_t0, %r_t1;").unwrap();
        for j in 0..4u32 {
            writeln!(out, "    mov.f32 %fa{j}, 0f00000000;").unwrap();
            writeln!(out, "    mov.f32 %fw{j}, 0f00000000;").unwrap();
        }
        writeln!(out, "    and.pred %p1, %p0, %p_ar0;").unwrap();
        writeln!(
            out,
            "    @%p1 ld.global.nc.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd_a];"
        )
        .unwrap();
        writeln!(out, "    and.pred %p1, %p_w0, %p_ar0;").unwrap();
        writeln!(
            out,
            "    @%p1 ld.global.nc.v4.f32 {{%fw0, %fw1, %fw2, %fw3}}, [%rd_a + 512];"
        )
        .unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        for j in 0..4u32 {
            writeln!(out, "    st.shared.f32 [%r_wr_a + {}], %fa{j};", j * 256).unwrap();
        }
        for j in 0..4u32 {
            writeln!(
                out,
                "    st.shared.f32 [%r_wr_a + {}], %fw{j};",
                128 + j * 256
            )
            .unwrap();
        }
        if rows > 4 {
            writeln!(out, "    mad.wide.u32 %rd_addr, %r_t2, 16, %rd_a;").unwrap();
            for j in 0..4u32 {
                writeln!(out, "    mov.f32 %fa{j}, 0f00000000;").unwrap();
                writeln!(out, "    mov.f32 %fw{j}, 0f00000000;").unwrap();
            }
            writeln!(out, "    and.pred %p1, %p0, %p_ar1;").unwrap();
            writeln!(
                out,
                "    @%p1 ld.global.nc.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd_addr];"
            )
            .unwrap();
            writeln!(out, "    and.pred %p1, %p_w0, %p_ar1;").unwrap();
            writeln!(
                out,
                "    @%p1 ld.global.nc.v4.f32 {{%fw0, %fw1, %fw2, %fw3}}, [%rd_addr + 512];"
            )
            .unwrap();
            for j in 0..4u32 {
                writeln!(
                    out,
                    "    st.shared.f32 [%r_wr_a + {}], %fa{j};",
                    4096 + j * 256
                )
                .unwrap();
            }
            for j in 0..4u32 {
                writeln!(
                    out,
                    "    st.shared.f32 [%r_wr_a + {}], %fw{j};",
                    4096 + 128 + j * 256
                )
                .unwrap();
            }
        }

        writeln!(out, "NT_MB_ADV_{suffix}:").unwrap();
        writeln!(out, "    add.u32 %r_kbase, %r_kbase, {GEMVB_NT_K_STEP};").unwrap();
        writeln!(out, "    add.u64 %rd_a, %rd_a, 1024;").unwrap();
        writeln!(out, "    add.u64 %rd_w0, %rd_w0, 128;").unwrap();
        if const_scale_step {
            writeln!(
                out,
                "    add.u64 %rd_ws0, %rd_ws0, {};",
                (GEMVB_NT_K_STEP / gs) * 4
            )
            .unwrap();
        }
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    bra NT_MB_LOOP_{suffix};").unwrap();
    }

    // === FAST 4-STEP SHFL EPILOGUE (8, 4, 2, 1 across 16 K-lanes) ===
    writeln!(out, "\nNT_MB_REDUCE:").unwrap();
    writeln!(out, "    ld.param.u32 %r_m, [param_m];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lk, %r_tid, 15;").unwrap();
    writeln!(out, "    setp.eq.u32 %p_lk0, %r_lk, 0;").unwrap();
    if stream_k {
        writeln!(
            out,
            "    ld.shared.u32 %r_bn, [smem + {}];",
            GEMVB_NT_SMEM_BYTES + 16
        )
        .unwrap();
        writeln!(
            out,
            "    ld.shared.u32 %r_t0, [smem + {}];",
            GEMVB_NT_SMEM_BYTES + 8
        )
        .unwrap();
        writeln!(out, "    setp.eq.u32 %p_full, %r_t0, 1;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_bx, %ctaid.x;").unwrap();
        writeln!(out, "    shl.b32 %r_bn, %r_bx, 5;").unwrap();
    }
    writeln!(out, "    shr.u32 %r_t0, %r_tid, 4;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
    writeln!(out, "    add.u32 %r_col0, %r_bn, %r_t0;").unwrap();
    for c in 0..4u32 {
        if c == 0 {
            writeln!(out, "    setp.lt.u32 %p_c0, %r_col0, %r_n;").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_t0, %r_col0, {c};").unwrap();
            writeln!(out, "    setp.lt.u32 %p_c{c}, %r_t0, %r_n;").unwrap();
        }
    }

    writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_c, [param_c];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_c];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_c, %rd_bz, %rd_tmp, %rd_c;").unwrap();
    if has_bias {
        for c in 0..4u32 {
            writeln!(out, "    mov.f32 %fbias{c}, 0f00000000;").unwrap();
        }
        writeln!(out, "    and.pred %p0, %p_lk0, %p_c0;").unwrap();
        writeln!(out, "    @!%p0 bra NT_MB_SKIP_BIAS;").unwrap();
        writeln!(out, "    ld.param.u64 %rd_bias, [param_bias];").unwrap();
        writeln!(out, "    mul.wide.u32 %rd_tmp, %r_col0, 4;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_bias, %rd_tmp;").unwrap();
        writeln!(out, "    ld.global.f32 %fbias0, [%rd_addr];").unwrap();
        for c in 1..4u32 {
            writeln!(
                out,
                "    @%p_c{c} ld.global.f32 %fbias{c}, [%rd_addr + {}];",
                c * 4
            )
            .unwrap();
        }
        writeln!(out, "NT_MB_SKIP_BIAS:").unwrap();
    }

    for m in 0..GEMV_BATCH_MAX_M {
        if m >= 2 {
            writeln!(out, "    setp.le.u32 %p0, %r_m, {m};").unwrap();
            writeln!(out, "    @%p0 bra {done_lbl};").unwrap();
        }
        let c_base = m * 4;
        for c in 0..4u32 {
            let acc = c_base + c;
            for delta in [8u32, 4, 2, 1] {
                writeln!(out, "    mov.b32 %r_t0, %fc{acc};").unwrap();
                writeln!(
                    out,
                    "    shfl.sync.down.b32 %r_t1, %r_t0, {delta}, 31, 0xFFFFFFFF;"
                )
                .unwrap();
                writeln!(out, "    mov.b32 %f_d0, %r_t1;").unwrap();
                writeln!(out, "    add.rn.f32 %fc{acc}, %fc{acc}, %f_d0;").unwrap();
            }
        }
        writeln!(out, "    and.pred %p0, %p_lk0, %p_c0;").unwrap();
        writeln!(out, "    @!%p0 bra NT_MB_ST_SKIP_{m};").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col0;").unwrap();
        if m > 0 {
            writeln!(out, "    mad.wide.u32 %rd_tmp, %r_n, {m}, %rd_tmp;").unwrap();
        }
        emit_scale_u64(&mut out, "%rd_tmp", out_elem_bytes);
        writeln!(out, "    add.u64 %rd_addr, %rd_c, %rd_tmp;").unwrap();
        for c in 0..4u32 {
            if c > 0 {
                writeln!(out, "    @!%p_c{c} bra NT_MB_ST_SKIP_{m};").unwrap();
                writeln!(out, "    add.u64 %rd_addr, %rd_addr, {out_elem_bytes};").unwrap();
            }
            let val_reg = format!("%fc{}", c_base + c);
            if stream_k {
                writeln!(out, "    @%p_full bra NT_MB_ST_DIR_{m}_{c};").unwrap();
                writeln!(out, "    red.global.add.f32 [%rd_addr], {val_reg};").unwrap();
                writeln!(out, "    bra NT_MB_ST_DONE_{m}_{c};").unwrap();
                writeln!(out, "NT_MB_ST_DIR_{m}_{c}:").unwrap();
                writeln!(out, "    st.global.f32 [%rd_addr], {val_reg};").unwrap();
                writeln!(out, "NT_MB_ST_DONE_{m}_{c}:").unwrap();
            } else {
                let bias_reg = has_bias.then(|| format!("%fbias{c}"));
                emit_epilogue_store(
                    &mut out,
                    config.epilogue,
                    &val_reg,
                    bias_reg.as_deref(),
                    "%rd_addr",
                );
            }
        }
        writeln!(out, "NT_MB_ST_SKIP_{m}:").unwrap();
    }

    if stream_k {
        writeln!(out, "\nNT_MB_TILE_DONE:").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    bra SK_TILE_LOOP;").unwrap();
        writeln!(out, "\nSK_EARLY_RET:").unwrap();
    }
    writeln!(out, "\nNT_MB_EXIT:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();

    out
}

/// Emits Split-K range `[%r_kstart, %r_kend)` from `%ctaid.y` / `%nctaid.y` using even-by-1
/// group partitioning aligned to `gs`. Exits via `bra {exit_lbl}` when `kstart >= kend` (CTA-uniform).
fn emit_nn_split_k_bounds(out: &mut String, gs: u32, prefix: &str, exit_lbl: &str) {
    writeln!(out, "    mov.u32 %r_kstart, 0;").unwrap();
    writeln!(out, "    mov.u32 %r_kend, %r_k;").unwrap();
    writeln!(out, "    mov.u32 %r_bn, %nctaid.y;").unwrap();
    writeln!(out, "    setp.gt.u32 %p0, %r_bn, 1;").unwrap();
    writeln!(out, "    @!%p0 bra {prefix}_SK_DONE;").unwrap();
    writeln!(out, "    mov.u32 %r_col, %ctaid.y;").unwrap();
    emit_splitk_chunk_bounds(
        out,
        "%r_k",
        "%r_bn",
        "%r_col",
        gs,
        "%r_kstart",
        "%r_kend",
        "%r_t0",
        "%r_t1",
        "%r_t2",
        "%r_t3",
        "%p0",
    );
    writeln!(out, "    setp.ge.u32 %p0, %r_kstart, %r_kend;").unwrap();
    writeln!(out, "    @%p0 bra {exit_lbl};").unwrap();
    writeln!(out, "{prefix}_SK_DONE:").unwrap();
}

/// Emits dedicated `M == 1` NN Q4 GEMV PTX (`B[K, N]`, N-contiguous, single-token LLM decode).
///
/// - CTA owns `BN = 256` columns (`128 B` = 1 full 128B L2 cache line / 2 contiguous 64B GDDR5X
///   bursts per K-row): `16` N-lanes (`tx = tid & 15`, `ld.global.cs.v2.u32` = `8 B = 16` nibbles)
///   x `64` K-threads (`tk = tid >> 4`, `1024` threads = `32` warps).
/// - 3-stage ring software-pipelined K-prefetch (`2` `v2.u32` loads = `512 B/warp` = `16 KB/SM`
///   always in flight) with hoisted `B_nibbles`/`B_scales` strides (zero `mul.wide`, zero `mov`
///   in hot loop), `cg` L1-bypass scales for `g32` (`nc` for `g64+`), `nc` on `A`, and zero-shift
///   `lop3` magic-float dequantization.
/// - Two-stage reduction: single-step `shfl.sync.down.b32` (`16`) reduces `2` K-rows/warp in
///   registers (`16` SHFLs vs `64` for `wpt=32`), then `32` warps reduce through `33,280 B`
///   bank-conflict-free SMEM with 4 independent accumulators (`<= 64` regs, `0` spills, `0` stack).
fn emit_gemv1_q4_nn_ptx(config: &GemmQ4Config) -> String {
    let name = gemv_kernel_name(config, "m1");
    emit_gemv1_q4_nn_ptx_with(config, GEMV1_NN_BN, GEMV1_NN_THREADS, GEMV1_NN_WPT, &name)
}

fn emit_gemv1_q4_nn_ptx_with(
    config: &GemmQ4Config,
    bn: u32,
    threads: u32,
    wpt: u32,
    kernel_name: &str,
) -> String {
    debug_assert!(matches!(bn, 64 | 128 | 256));
    debug_assert_eq!(wpt, 16);
    debug_assert!(threads >= bn && threads.is_multiple_of(32));
    let gs = config.group_size;
    let gs_shift = gs.trailing_zeros();
    let has_bias = config.epilogue.has_bias();
    let is_none_ep = config.epilogue == EpilogueKind::None;
    let out_elem_bytes = config.epilogue.output_elem_bytes() as u32;
    let n_threads = bn / wpt; // 16 for BN=256
    let n_mask = n_threads - 1;
    let n_shift = n_threads.trailing_zeros();
    let wpt_shift = wpt.trailing_zeros(); // 4
    let bn_shift = bn.trailing_zeros();
    let k_step = threads / n_threads; // 64 for (1024t, BN=256)
    let warps = threads / 32; // 32
    let smem_stride = bn + 4;
    let smem_bytes = warps * smem_stride * 4;
    let s_cache = if gs == 32 { "cg" } else { "nc" };

    let mut out = String::with_capacity(28 * 1024);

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
    writeln!(out, ".maxntid {threads}, 1, 1").unwrap();
    writeln!(out, ".minnctapersm {}", (1024 / threads).max(1)).unwrap();
    writeln!(out, "{{").unwrap();

    writeln!(out, "    .shared .align 256 .b8 smem[{smem_bytes}];").unwrap();

    writeln!(
        out,
        "    .reg .pred %p0, %p_col, %p_next, %p_ld, %p_out, %p_ep0;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_tx, %r_tk, %r_warp, %r_lane, %r_bn, %r_bz, %r_n, %r_k, %r_kstart, %r_kend, %r_kcur, %r_col;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_smem_base, %r_sw_addr, %r_sr_addr, %r_t0, %r_t1, %r_t2, %r_t3, %r_t4;"
    )
    .unwrap();
    writeln!(out, "    .reg .u32 %rq<2>, %rp<2>, %rr<2>;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_a, %rd_bq, %rd_bs, %rd_c, %rd_bz, %rd_acur, %rd_w, %rd_ws, %rd_w_step, %rd_ws_step, %rd_tmp, %rd_addr;"
    )
    .unwrap();
    if has_bias {
        writeln!(out, "    .reg .u64 %rd_bias;").unwrap();
        writeln!(out, "    .reg .f32 %fbias0;").unwrap();
    }
    writeln!(
        out,
        "    .reg .f32 %fa0, %fa1, %fa2, %f_s0, %f_s1, %f_s2, %fw0, %fw1, %fw2, %fw3, %f_as, %f_sum0, %f_sum1, %f_sum2, %f_sum3;"
    )
    .unwrap();
    writeln!(out, "    .reg .f32 %fc<16>;").unwrap();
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

    writeln!(out, "\n    ld.param.u32 %r_k, [param_k];").unwrap();
    emit_nn_split_k_bounds(&mut out, gs, "NN1", "NN1_EXIT");

    writeln!(out, "    ld.param.u64 %rd_a, [param_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bq, [param_b_nibbles];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs, [param_b_scales];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_a];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_a, %rd_bz, %rd_tmp, %rd_a;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_b];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bq, %rd_bz, %rd_tmp, %rd_bq;").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bs, %rd_bz, %rd_tmp, %rd_bs;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    and.b32 %r_tx, %r_tid, {n_mask};").unwrap();
    writeln!(out, "    shr.u32 %r_tk, %r_tid, {n_shift};").unwrap();
    writeln!(out, "    mov.u32 %r_t0, %ctaid.x;").unwrap();
    writeln!(out, "    shl.b32 %r_bn, %r_t0, {bn_shift};").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_tx, {wpt_shift};").unwrap();
    writeln!(out, "    add.u32 %r_col, %r_bn, %r_t0;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_col, %r_col, %r_n;").unwrap();

    for idx in 0..16u32 {
        writeln!(out, "    mov.f32 %fc{idx}, 0f00000000;").unwrap();
    }

    writeln!(out, "    add.u32 %r_kcur, %r_kstart, %r_tk;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_next, %r_kcur, %r_kend;").unwrap();
    writeln!(out, "    @!%p_next bra NN1_REDUCE;").unwrap();

    writeln!(out, "    shr.u32 %r_t0, %r_n, 1;").unwrap();
    writeln!(out, "    shr.u32 %r_t1, %r_col, 1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_tmp, %r_kcur, %r_t0, %rd_tmp;").unwrap();
    writeln!(out, "    add.u64 %rd_w, %rd_bq, %rd_tmp;").unwrap();

    writeln!(out, "    shr.u32 %r_t0, %r_n, {gs_shift};").unwrap();
    writeln!(out, "    shr.u32 %r_t1, %r_col, {gs_shift};").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_tmp, %r_kcur, %r_t0, %rd_tmp;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp, %rd_tmp, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_ws, %rd_bs, %rd_tmp;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_kcur, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_acur, %rd_a, %rd_tmp;").unwrap();

    let a_step = k_step * 4;
    let w_step_n_mul = k_step / 2;
    let ws_step_nb_mul = k_step * 4;
    writeln!(out, "    mul.wide.u32 %rd_w_step, %r_n, {w_step_n_mul};").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_ws_step, %r_t0, {ws_step_nb_mul};").unwrap();

    for pfx in ["%rq", "%rp", "%rr"] {
        writeln!(out, "    mov.u32 {pfx}0, 0x88888888;").unwrap();
        writeln!(out, "    mov.u32 {pfx}1, 0x88888888;").unwrap();
    }
    writeln!(out, "    mov.f32 %f_s0, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %f_s1, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %f_s2, 0f00000000;").unwrap();

    let emit_advance = |out: &mut String| {
        writeln!(out, "    add.u32 %r_kcur, %r_kcur, {k_step};").unwrap();
        writeln!(out, "    add.u64 %rd_acur, %rd_acur, {a_step};").unwrap();
        writeln!(out, "    add.u64 %rd_w, %rd_w, %rd_w_step;").unwrap();
        writeln!(out, "    add.u64 %rd_ws, %rd_ws, %rd_ws_step;").unwrap();
    };

    let emit_compute = |out: &mut String, pfx: &str, a_reg: &str, s_reg: &str| {
        writeln!(out, "    mul.rn.f32 %f_as, {a_reg}, {s_reg};").unwrap();
        for w_idx in 0..2u32 {
            let base = w_idx * 8;
            emit_lop3_unpack_4_f32(out, &format!("{pfx}{w_idx}"));
            for c in 0..4u32 {
                let idx = base + c;
                writeln!(out, "    fma.rn.f32 %fc{idx}, %fw{c}, %f_as, %fc{idx};").unwrap();
            }
            writeln!(out, "    shr.b32 %r_t0, {pfx}{w_idx}, 16;").unwrap();
            emit_lop3_unpack_4_f32(out, "%r_t0");
            for c in 0..4u32 {
                let idx = base + 4 + c;
                writeln!(out, "    fma.rn.f32 %fc{idx}, %fw{c}, %f_as, %fc{idx};").unwrap();
            }
        }
    };

    // Prologue: issue stage 0 (%rq, %f_s0, %fa0)
    writeln!(
        out,
        "    @%p_col ld.global.cs.v2.u32 {{%rq0, %rq1}}, [%rd_w];"
    )
    .unwrap();
    writeln!(out, "    @%p_col ld.global.{s_cache}.f32 %f_s0, [%rd_ws];").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fa0, [%rd_acur];").unwrap();
    emit_advance(&mut out);

    // Check stage 1 exists; if not, compute stage 0 and reduce
    writeln!(out, "    setp.lt.u32 %p_next, %r_kcur, %r_kend;").unwrap();
    writeln!(out, "    @!%p_next bra NN1_DRAIN_0;").unwrap();
    // Issue stage 1 (%rp, %f_s1, %fa1) -> now 2 full v2.u32 loads (512 B/warp) in flight!
    writeln!(
        out,
        "    @%p_col ld.global.cs.v2.u32 {{%rp0, %rp1}}, [%rd_w];"
    )
    .unwrap();
    writeln!(out, "    @%p_col ld.global.{s_cache}.f32 %f_s1, [%rd_ws];").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fa1, [%rd_acur];").unwrap();
    emit_advance(&mut out);

    // 3-stage ring software pipeline (2 loads ALWAYS in flight ahead of compute = 512 B/warp!)
    writeln!(out, "\nNN1_LOOP:").unwrap();
    let stages: [(&str, &str, &str, &str, &str, &str, &str); 3] = [
        ("%rr", "%f_s2", "%fa2", "%rq", "%fa0", "%f_s0", "NN1_DRAIN_1"),
        ("%rq", "%f_s0", "%fa0", "%rp", "%fa1", "%f_s1", "NN1_DRAIN_2"),
        ("%rp", "%f_s1", "%fa1", "%rr", "%fa2", "%f_s2", "NN1_DRAIN_0"),
    ];
    for &(ld_w, ld_s, ld_a, cmp_w, cmp_a, cmp_s, drain_lbl) in &stages {
        writeln!(out, "    setp.lt.u32 %p_next, %r_kcur, %r_kend;").unwrap();
        writeln!(
            out,
            "    setp.lt.and.u32 %p_ld, %r_kcur, %r_kend, %p_col;"
        )
        .unwrap();
        writeln!(
            out,
            "    @%p_ld ld.global.cs.v2.u32 {{{ld_w}0, {ld_w}1}}, [%rd_w];"
        )
        .unwrap();
        writeln!(out, "    @%p_ld ld.global.{s_cache}.f32 {ld_s}, [%rd_ws];").unwrap();
        writeln!(out, "    @%p_next ld.global.nc.f32 {ld_a}, [%rd_acur];").unwrap();
        emit_compute(&mut out, cmp_w, cmp_a, cmp_s);
        writeln!(out, "    @!%p_next bra {drain_lbl};").unwrap();
        emit_advance(&mut out);
    }
    writeln!(out, "    bra NN1_LOOP;").unwrap();

    writeln!(out, "\nNN1_DRAIN_0:").unwrap();
    emit_compute(&mut out, "%rq", "%fa0", "%f_s0");
    writeln!(out, "    bra NN1_REDUCE;").unwrap();

    writeln!(out, "\nNN1_DRAIN_1:").unwrap();
    emit_compute(&mut out, "%rp", "%fa1", "%f_s1");
    writeln!(out, "    bra NN1_REDUCE;").unwrap();

    writeln!(out, "\nNN1_DRAIN_2:").unwrap();
    emit_compute(&mut out, "%rr", "%fa2", "%f_s2");

    // Stage 1: In-warp reduction across (32 / n_threads) K-rows preserving tx = lane & n_mask
    writeln!(out, "\nNN1_REDUCE:").unwrap();
    for idx in 0..wpt {
        let mut delta = 16u32;
        while delta >= n_threads {
            writeln!(out, "    mov.b32 %r_t0, %fc{idx};").unwrap();
            writeln!(
                out,
                "    shfl.sync.down.b32 %r_t1, %r_t0, {delta}, 31, 0xFFFFFFFF;"
            )
            .unwrap();
            writeln!(out, "    mov.b32 %f_sum0, %r_t1;").unwrap();
            writeln!(out, "    add.rn.f32 %fc{idx}, %fc{idx}, %f_sum0;").unwrap();
            delta /= 2;
        }
    }

    // Stage 2: Lanes 0..n_threads-1 of each warp write `wpt` floats to smem[warp][tx*wpt..+wpt-1]
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    and.b32 %r_tx, %r_tid, {n_mask};").unwrap();
    writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_smem_base, %rd_tmp;").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_lane, {n_threads};").unwrap();
    writeln!(out, "    @!%p0 bra NN1_SKIP_ST;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_tx, {wpt_shift};").unwrap();
    writeln!(
        out,
        "    mad.lo.u32 %r_t0, %r_warp, {smem_stride}, %r_t0;"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
    writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_t0;").unwrap();
    for g in 0..(wpt / 4) {
        let b = g * 4;
        writeln!(
            out,
            "    st.shared.v4.f32 [%r_sw_addr + {}], {{%fc{}, %fc{}, %fc{}, %fc{}}};",
            g * 16,
            b,
            b + 1,
            b + 2,
            b + 3
        )
        .unwrap();
    }
    writeln!(out, "NN1_SKIP_ST:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    // First `bn` threads each reduce 1 of the `bn` columns across `warps` warps using 4 accumulators
    writeln!(out, "    setp.lt.u32 %p0, %r_tid, {bn};").unwrap();
    writeln!(out, "    @!%p0 bra NN1_EXIT;").unwrap();
    writeln!(out, "    mov.u32 %r_t0, %ctaid.x;").unwrap();
    writeln!(out, "    shl.b32 %r_bn, %r_t0, {bn_shift};").unwrap();
    writeln!(out, "    add.u32 %r_col, %r_bn, %r_tid;").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    writeln!(out, "    setp.lt.u32 %p_out, %r_col, %r_n;").unwrap();
    writeln!(out, "    @!%p_out bra NN1_EXIT;").unwrap();

    writeln!(out, "    shl.b32 %r_t0, %r_tid, 2;").unwrap();
    writeln!(out, "    add.u32 %r_sr_addr, %r_smem_base, %r_t0;").unwrap();
    writeln!(out, "    mov.f32 %f_sum0, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %f_sum1, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %f_sum2, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %f_sum3, 0f00000000;").unwrap();
    for kt in 0..(warps / 4) {
        let off0 = (kt * 4) * smem_stride * 4;
        let off1 = (kt * 4 + 1) * smem_stride * 4;
        let off2 = (kt * 4 + 2) * smem_stride * 4;
        let off3 = (kt * 4 + 3) * smem_stride * 4;
        writeln!(out, "    ld.shared.f32 %fw0, [%r_sr_addr + {off0}];").unwrap();
        writeln!(out, "    ld.shared.f32 %fw1, [%r_sr_addr + {off1}];").unwrap();
        writeln!(out, "    ld.shared.f32 %fw2, [%r_sr_addr + {off2}];").unwrap();
        writeln!(out, "    ld.shared.f32 %fw3, [%r_sr_addr + {off3}];").unwrap();
        writeln!(out, "    add.rn.f32 %f_sum0, %f_sum0, %fw0;").unwrap();
        writeln!(out, "    add.rn.f32 %f_sum1, %f_sum1, %fw1;").unwrap();
        writeln!(out, "    add.rn.f32 %f_sum2, %f_sum2, %fw2;").unwrap();
        writeln!(out, "    add.rn.f32 %f_sum3, %f_sum3, %fw3;").unwrap();
    }
    writeln!(out, "    add.rn.f32 %f_sum0, %f_sum0, %f_sum1;").unwrap();
    writeln!(out, "    add.rn.f32 %f_sum2, %f_sum2, %f_sum3;").unwrap();
    writeln!(out, "    add.rn.f32 %f_sum0, %f_sum0, %f_sum2;").unwrap();

    writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_c, [param_c];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_c];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_c, %rd_bz, %rd_tmp, %rd_c;").unwrap();
    if has_bias {
        writeln!(out, "    ld.param.u64 %rd_bias, [param_bias];").unwrap();
        writeln!(out, "    mul.wide.u32 %rd_tmp, %r_col, 4;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_bias, %rd_tmp;").unwrap();
        writeln!(out, "    ld.global.f32 %fbias0, [%rd_addr];").unwrap();
    }
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_col;").unwrap();
    emit_scale_u64(&mut out, "%rd_tmp", out_elem_bytes);
    writeln!(out, "    add.u64 %rd_addr, %rd_c, %rd_tmp;").unwrap();
    if is_none_ep {
        writeln!(out, "    mov.u32 %r_t0, %nctaid.y;").unwrap();
        writeln!(out, "    setp.gt.u32 %p0, %r_t0, 1;").unwrap();
        writeln!(out, "    @%p0 bra NN1_USE_RED;").unwrap();
        writeln!(out, "    st.global.f32 [%rd_addr], %f_sum0;").unwrap();
        writeln!(out, "    bra NN1_EXIT;").unwrap();
        writeln!(out, "NN1_USE_RED:").unwrap();
        writeln!(out, "    red.global.add.f32 [%rd_addr], %f_sum0;").unwrap();
    } else {
        let bias_reg = has_bias.then_some("%fbias0");
        emit_epilogue_store(&mut out, config.epilogue, "%f_sum0", bias_reg, "%rd_addr");
    }

    writeln!(out, "\nNN1_EXIT:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();

    out
}

/// Emits batched `2 <= M <= 8` NN Q4 GEMV PTX (`B[K, N]`, N-contiguous):
///
/// - `4` warps = `128` threads, `32` N-lanes x `8` cols/thread via `ld.global.cs.b32` = `128 B`
///   full cache line/warp + `32 B` `g32` scale sector -> `BN = 256`.
/// - 4-K-row ping-pong (`512 B/warp` in flight) + zero-SHFL double-buffered `As[2][64][8]`
///   (`4,096 B`, `1 bar.sync / 64 K`, 0 STS bank conflicts, 32-way uniform `ld.shared.v4.f32`
///   broadcast with pre-scaled `A[0..M-1] * s_r` and `M <= 4` row-skip).
/// - Reuses K-loop SMEM as `16,640 B` (`4 x 4 x 260 x 4`) 2-step reduction SMEM (`+ 64 B`
///   Stream-K tail = `16,704 B`), `<= 96` regs, `0` spills, `0` stack -> `5 CTAs/SM = 20 warps/SM
///   = 31.25%` occ on BOTH `sm_61` AND `sm_52`, with optional 100-CTA Persistent Stream-K.
fn emit_gemv_batch_q4_nn_ptx(config: &GemmQ4Config) -> String {
    emit_gemv_batch_q4_nn_ptx_impl(config, false)
}

fn emit_gemv_batch_q4_nn_ptx_impl(config: &GemmQ4Config, stream_k: bool) -> String {
    if config.group_size >= 128 {
        return emit_gemv_batch_q4_nn_prescaled_ptx_impl(config, stream_k);
    }
    let gs = config.group_size;
    let gs_shift = gs.trailing_zeros();
    let has_bias = !stream_k && config.epilogue.has_bias();
    let out_elem_bytes = if stream_k {
        4u32
    } else {
        config.epilogue.output_elem_bytes() as u32
    };
    let kernel_name = if stream_k {
        gemv_kernel_name(config, "mb_streamk")
    } else {
        gemv_kernel_name(config, "mb")
    };
    let smem_bytes = if stream_k {
        GEMVB_NN_STREAMK_SMEM_BYTES
    } else {
        GEMVB_NN_SMEM_BYTES
    };
    let done_lbl = if stream_k {
        "NN_MB_TILE_DONE"
    } else {
        "NN_MB_EXIT"
    };

    let mut out = String::with_capacity(48 * 1024);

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
    if stream_k {
        writeln!(out, "    .param .u64 param_bs_c,").unwrap();
        writeln!(out, "    .param .u32 param_dp_tiles,").unwrap();
        writeln!(out, "    .param .u32 param_tile_offset,").unwrap();
        writeln!(out, "    .param .u32 param_k_chunks,").unwrap();
        writeln!(out, "    .param .u32 param_total_work,").unwrap();
        writeln!(out, "    .param .u64 param_stride_w,").unwrap();
        writeln!(out, "    .param .u64 param_stride_ws").unwrap();
    } else {
        writeln!(out, "    .param .u64 param_bs_c,").unwrap();
        writeln!(out, "    .param .u64 param_stride_w,").unwrap();
        writeln!(out, "    .param .u64 param_stride_ws").unwrap();
    }
    writeln!(out, ")").unwrap();
    writeln!(out, ".maxntid {GEMVB_NN_THREADS}, 1, 1").unwrap();
    writeln!(out, ".minnctapersm {GEMVB_STREAMK_CTAS_PER_SM}").unwrap();
    writeln!(out, "{{").unwrap();

    writeln!(out, "    .shared .align 256 .b8 smem[{smem_bytes}];").unwrap();

    writeln!(
        out,
        "    .reg .pred %p0, %p1, %p_next_st, %p_ld, %p_col, %p_am, %p_m4, %p_c0, %p_c1, %p_s_vec, %p_ep0;"
    )
    .unwrap();
    if stream_k {
        writeln!(out, "    .reg .pred %p_full;").unwrap();
    }
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_warp, %r_lane, %r_bx, %r_by, %r_bm, %r_bn, %r_bz, %r_m, %r_n, %r_k, %r_kstart, %r_kend, %r_kcur;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_col, %r_col1, %r_smem_base, %r_rd_a, %r_rd_s, %r_wr_a, %r_sw, %r_sw_addr, %r_sr_addr;"
    )
    .unwrap();
    writeln!(out, "    .reg .s32 %r_krem;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_t0, %r_t1, %r_t2, %r_t3, %r_t4, %r_t5;"
    )
    .unwrap();
    writeln!(out, "    .reg .u32 %rq0, %rq1, %rq2, %rq3;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_a, %rd_bq, %rd_bs, %rd_c, %rd_bz, %rd_w, %rd_tmp, %rd_addr;"
    )
    .unwrap();
    if has_bias {
        writeln!(out, "    .reg .u64 %rd_bias;").unwrap();
        writeln!(out, "    .reg .f32 %fbias0, %fbias1;").unwrap();
    }
    writeln!(out, "    .reg .f32 %fa<8>, %f_s0, %f_sum0, %f_sum1;").unwrap();
    writeln!(out, "    .reg .f32 %fw<4>, %fs_p<4>;").unwrap();
    writeln!(out, "    .reg .f32 %fc<64>;").unwrap();
    writeln!(out, "    .reg .f32 %f_ep0, %f_ep1, %f_ep2;").unwrap();
    if !stream_k
        && matches!(
            config.epilogue,
            EpilogueKind::CastF16 | EpilogueKind::BiasCastF16
        )
    {
        writeln!(out, "    .reg .b16 %h_ep0;").unwrap();
    }
    if !stream_k
        && matches!(
            config.epilogue,
            EpilogueKind::CastI8 | EpilogueKind::BiasCastI8
        )
    {
        writeln!(out, "    .reg .s32 %r_ep0;").unwrap();
    }

    if stream_k {
        emit_streamk_loop_header(
            &mut out,
            GEMV_BATCH_MAX_M,
            GEMVB_NN_BN,
            GEMVB_NN_K_STEP,
            64,
            GEMVB_NN_SMEM_BYTES,
        );
        writeln!(
            out,
            "    ld.shared.u32 %r_bn, [smem + {}];",
            GEMVB_NN_SMEM_BYTES + 16
        )
        .unwrap();
        writeln!(out, "    setp.ge.u32 %p0, %r_kstart, %r_kend;").unwrap();
        writeln!(out, "    @%p0 bra NN_MB_TILE_DONE;").unwrap();
    } else {
        writeln!(out, "\n    mov.u32 %r_tid, %tid.x;").unwrap();
        writeln!(out, "    mov.u32 %r_bx, %ctaid.x;").unwrap();
        writeln!(out, "    shl.b32 %r_bn, %r_bx, 8;").unwrap(); // ctaid.x * 256
        writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
        writeln!(out, "    mov.u32 %r_kstart, 0;").unwrap();
        writeln!(out, "    mov.u32 %r_kend, %r_k;").unwrap();
        for idx in 0..64u32 {
            writeln!(out, "    mov.f32 %fc{idx}, 0f00000000;").unwrap();
        }
    }

    writeln!(out, "    ld.param.u64 %rd_bq, [param_b_nibbles];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs, [param_b_scales];").unwrap();
    writeln!(out, "    ld.param.u32 %r_m, [param_m];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_b];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bq, %rd_bz, %rd_tmp, %rd_bq;").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_bs, %rd_bz, %rd_tmp, %rd_bs;").unwrap();

    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_lane, 3;").unwrap(); // lane * 8 cols
    writeln!(out, "    add.u32 %r_col, %r_bn, %r_t0;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_col, %r_col, %r_n;").unwrap();
    writeln!(out, "    setp.le.u32 %p_m4, %r_m, 4;").unwrap();

    // Writer thread mapping for As[2][64][8] (0..4096) & double-buffered Ss[2][64][8] (8192..12288),
    // all inside existing 16,640 B reduction SMEM -> 0 extra SMEM!
    writeln!(out, "    shr.u32 %r_t0, %r_lane, 2;").unwrap(); // am (0..7)
    writeln!(out, "    setp.lt.u32 %p_am, %r_t0, %r_m;").unwrap();
    writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_smem_base, %rd_tmp;").unwrap();

    let off_kstage = 2 * GEMVB_NN_AS_STAGE_BYTES; // 4096
    let off_stage_idx = off_kstage + 4; // 4100
    let off_kend = off_kstage + 8; // 4104
    let off_s_base = off_kstage + 12; // 4108: CTA starting scale idx (bn >> gs_shift)
    let off_n_scales = off_kstage + 16; // 4112: scales per K-row (N >> gs_shift)
    let off_pt_rda = 4608u32;
    let off_pt_wra = 5632u32;
    let off_pt_kst = 6144u32;
    let off_ss_base = 8192u32; // Ss[0]: [8192..10240), Ss[1]: [10240..12288)
    let off_pt_rdws = 12288u32;
    let off_pt_wrs = 13312u32;
    let off_pt_kss = 13824u32;

    // Precompute per-thread A-loader state once in prologue and park in SMEM [4608..6656)
    writeln!(out, "    shl.b32 %r_t1, %r_warp, 7;").unwrap(); // w_wr * 128
    writeln!(out, "    and.b32 %r_t2, %r_lane, 3;").unwrap(); // k_sub (0..3)
    writeln!(out, "    shl.b32 %r_t3, %r_t2, 5;").unwrap(); // k_sub * 32
    writeln!(out, "    or.b32 %r_t1, %r_t1, %r_t3;").unwrap();
    writeln!(out, "    shl.b32 %r_t3, %r_t0, 2;").unwrap(); // am * 4
    writeln!(out, "    or.b32 %r_wr_a, %r_t1, %r_t3;").unwrap(); // stage-0 offset relative to smem
    writeln!(out, "    shl.b32 %r_t4, %r_tid, 2;").unwrap();
    writeln!(out, "    add.u32 %r_t4, %r_smem_base, %r_t4;").unwrap();
    writeln!(out, "    st.shared.u32 [%r_t4 + {off_pt_wra}], %r_wr_a;").unwrap();

    writeln!(out, "    shl.b32 %r_t1, %r_warp, 4;").unwrap(); // w_wr * 16
    writeln!(out, "    shl.b32 %r_t2, %r_t2, 2;").unwrap(); // k_sub * 4
    writeln!(out, "    or.b32 %r_t1, %r_t1, %r_t2;").unwrap(); // ak_off (0..60)
    writeln!(out, "    add.u32 %r_t1, %r_kstart, %r_t1;").unwrap(); // kstage_t
    writeln!(out, "    st.shared.u32 [%r_t4 + {off_pt_kst}], %r_t1;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_a, [param_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_a];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_a, %rd_bz, %rd_tmp, %rd_a;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_tmp, %r_t0, %r_k, %rd_tmp;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp, %rd_tmp, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    shl.b32 %r_t4, %r_tid, 3;").unwrap();
    writeln!(out, "    add.u32 %r_t4, %r_smem_base, %r_t4;").unwrap();
    writeln!(out, "    st.shared.u64 [%r_t4 + {off_pt_rda}], %rd_a;").unwrap();

    // Precompute per-thread Ss[2][64][8] scale-loader state & park in SMEM [12288..14336)
    // Scale vectorization predicate %p_s_vec (CTA-uniform):
    //   g32: (N & 127) == 0 && (bn + 256) <= N  -> 128t x ld.global.cs.v4.f32 (32 B/row!)
    //   g64: (N & 255) == 0                     ->  64t x ld.global.cs.v4.f32 (16 B/row!)
    //  g128: (N & 255) == 0                     ->  64t x ld.global.cs.v2.f32 ( 8 B/row!)
    // >=256: always scalar                      ->  64t x ld.global.cs.f32    ( 4 B/row!)
    if gs == 32 {
        writeln!(out, "    and.b32 %r_t0, %r_n, 127;").unwrap();
        writeln!(out, "    setp.eq.u32 %p_s_vec, %r_t0, 0;").unwrap();
        writeln!(out, "    add.u32 %r_t0, %r_bn, 256;").unwrap();
        writeln!(out, "    setp.le.and.u32 %p_s_vec, %r_t0, %r_n, %p_s_vec;").unwrap();
        writeln!(out, "    shr.u32 %r_t0, %r_tid, 1;").unwrap(); // k_loc (0..63)
        writeln!(out, "    and.b32 %r_t1, %r_tid, 1;").unwrap(); // s_half (0..1)
    } else if gs == 64 || gs == 128 {
        writeln!(out, "    and.b32 %r_t0, %r_n, 255;").unwrap();
        writeln!(out, "    setp.eq.u32 %p_s_vec, %r_t0, 0;").unwrap();
        writeln!(out, "    mov.u32 %r_t0, %r_tid;").unwrap(); // k_loc (0..63 for tid < 64)
        writeln!(out, "    mov.u32 %r_t1, 0;").unwrap();
    } else {
        writeln!(out, "    setp.eq.u32 %p_s_vec, 0, 1;").unwrap();
        writeln!(out, "    mov.u32 %r_t0, %r_tid;").unwrap();
        writeln!(out, "    mov.u32 %r_t1, 0;").unwrap();
    }
    // Warp-interleaved slot = (k_loc & 3) * 16 + (k_loc >> 2), wr_s = 8192 + slot * 32 + s_half * 16
    writeln!(out, "    and.b32 %r_t2, %r_t0, 3;").unwrap();
    writeln!(out, "    shl.b32 %r_t2, %r_t2, 9;").unwrap(); // (k_loc & 3) * 512
    writeln!(out, "    shr.u32 %r_t3, %r_t0, 2;").unwrap();
    writeln!(out, "    shl.b32 %r_t3, %r_t3, 5;").unwrap(); // (k_loc >> 2) * 32
    writeln!(out, "    or.b32 %r_t2, %r_t2, %r_t3;").unwrap();
    writeln!(out, "    shl.b32 %r_t3, %r_t1, 4;").unwrap(); // s_half * 16
    writeln!(out, "    or.b32 %r_t2, %r_t2, %r_t3;").unwrap();
    writeln!(out, "    add.u32 %r_t2, %r_t2, {off_ss_base};").unwrap();
    writeln!(out, "    shl.b32 %r_t4, %r_tid, 2;").unwrap();
    writeln!(out, "    add.u32 %r_t4, %r_smem_base, %r_t4;").unwrap();
    writeln!(out, "    st.shared.u32 [%r_t4 + {off_pt_wrs}], %r_t2;").unwrap();

    // kss = kstart + k_loc; rd_ws = rd_bs + (kss * n_scales + s_base + s_half * 4) * 4
    writeln!(out, "    add.u32 %r_t0, %r_kstart, %r_t0;").unwrap();
    writeln!(out, "    st.shared.u32 [%r_t4 + {off_pt_kss}], %r_t0;").unwrap();
    writeln!(out, "    shr.u32 %r_t2, %r_n, {gs_shift};").unwrap(); // n_scales
    writeln!(out, "    shr.u32 %r_t3, %r_bn, {gs_shift};").unwrap(); // s_base
    writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap(); // s_half * 4
    writeln!(out, "    add.u32 %r_t1, %r_t3, %r_t1;").unwrap(); // s_base + s_off
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_tmp, %r_t0, %r_t2, %rd_tmp;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp, %rd_tmp, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_bs, %rd_tmp;").unwrap();
    writeln!(out, "    shl.b32 %r_t4, %r_tid, 3;").unwrap();
    writeln!(out, "    add.u32 %r_t4, %r_smem_base, %r_t4;").unwrap();
    writeln!(out, "    st.shared.u64 [%r_t4 + {off_pt_rdws}], %rd_addr;").unwrap();

    // Reader bases for warp w:
    //   %r_rd_a = smem + warp * 512
    //   %r_rd_s = %r_rd_a + 8192 + lane_s_off (4/8/16/32-way broadcast, 0 bank conflicts!)
    writeln!(out, "    shl.b32 %r_t1, %r_warp, 9;").unwrap();
    writeln!(out, "    add.u32 %r_rd_a, %r_smem_base, %r_t1;").unwrap();
    writeln!(out, "    add.u32 %r_rd_s, %r_rd_a, {off_ss_base};").unwrap();
    if gs == 32 {
        writeln!(out, "    shr.u32 %r_t0, %r_lane, 2;").unwrap();
        writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
        writeln!(out, "    add.u32 %r_rd_s, %r_rd_s, %r_t0;").unwrap();
    } else if gs == 64 {
        writeln!(out, "    shr.u32 %r_t0, %r_lane, 3;").unwrap();
        writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
        writeln!(out, "    add.u32 %r_rd_s, %r_rd_s, %r_t0;").unwrap();
    } else if gs == 128 {
        writeln!(out, "    shr.u32 %r_t0, %r_lane, 4;").unwrap();
        writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
        writeln!(out, "    add.u32 %r_rd_s, %r_rd_s, %r_t0;").unwrap();
    }

    // Warp w owns interleaved K-rows kcur = kstart + w, striding by constant +4 ALWAYS!
    writeln!(out, "    add.u32 %r_kcur, %r_kstart, %r_warp;").unwrap();

    // W nibble pointer for (kcur, col) (NO %rd_ws reg in inner loop -> -2 freed regs!)
    writeln!(out, "    shr.u32 %r_t0, %r_n, 1;").unwrap(); // N / 2 bytes per K-row
    writeln!(out, "    shr.u32 %r_t1, %r_col, 1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_tmp, %r_kcur, %r_t0, %rd_tmp;").unwrap();
    writeln!(out, "    add.u64 %rd_w, %rd_bq, %rd_tmp;").unwrap();

    // Helper: cooperatively load A(next) -> As[next] AND issue S(next) LDG -> %fs_p0..3.
    // When `commit_s` is false (main loop), S(next) is kept in flight across all 1,024 FMAs of
    // NN_MB_U_LOOP and committed to Ss[next] right before bar.sync 0 -> 100% hidden scale latency!
    let s_cache = "nc";
    let emit_load_as_stage = |out: &mut String, tag: &str, commit_s: bool| {
        writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
        writeln!(out, "    cvt.u32.u64 %r_t0, %rd_tmp;").unwrap();
        writeln!(out, "    mov.u32 %r_t1, %tid.x;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t1, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t2, %r_t0, %r_t2;").unwrap();
        writeln!(out, "    shl.b32 %r_t5, %r_t1, 3;").unwrap();
        writeln!(out, "    add.u32 %r_t5, %r_t0, %r_t5;").unwrap();

        // 1. Load & store A(next) -> As[next]
        writeln!(out, "    ld.shared.u32 %r_t3, [%r_t2 + {off_pt_kst}];").unwrap();
        writeln!(out, "    ld.shared.u32 %r_t4, [smem + {off_kend}];").unwrap();
        writeln!(out, "    setp.lt.u32 %p0, %r_t3, %r_t4;").unwrap();
        writeln!(out, "    and.pred %p0, %p0, %p_am;").unwrap();
        writeln!(out, "    add.u32 %r_t3, %r_t3, {GEMVB_NN_K_STEP};").unwrap();
        writeln!(out, "    st.shared.u32 [%r_t2 + {off_pt_kst}], %r_t3;").unwrap();
        writeln!(out, "    ld.shared.u64 %rd_addr, [%r_t5 + {off_pt_rda}];").unwrap();
        for j in 0..4u32 {
            writeln!(out, "    mov.f32 %fa{j}, 0f00000000;").unwrap();
        }
        writeln!(
            out,
            "    @%p0 ld.global.nc.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd_addr];"
        )
        .unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_addr, 256;").unwrap();
        writeln!(out, "    st.shared.u64 [%r_t5 + {off_pt_rda}], %rd_addr;").unwrap();
        writeln!(out, "    ld.shared.u32 %r_t3, [%r_t2 + {off_pt_wra}];").unwrap();
        writeln!(out, "    add.u32 %r_t3, %r_t0, %r_t3;").unwrap();
        for j in 0..4u32 {
            writeln!(out, "    st.shared.f32 [%r_t3 + {}], %fa{j};", j * 512).unwrap();
        }
        writeln!(out, "    sub.u32 %r_t3, %r_t3, %r_t0;").unwrap();
        writeln!(out, "    xor.b32 %r_t3, %r_t3, {GEMVB_NN_AS_STAGE_BYTES};").unwrap();
        writeln!(out, "    st.shared.u32 [%r_t2 + {off_pt_wra}], %r_t3;").unwrap();

        // 2. Issue S(next) LDG -> %fs_p0..3 (or %fw0..3 if committing immediately in prologue)
        let sreg = if commit_s { "%fw" } else { "%fs_p" };
        if gs > 32 {
            writeln!(out, "    setp.lt.u32 %p0, %r_t1, 64;").unwrap();
            writeln!(out, "    @!%p0 bra NN_MB_LS_DONE_{tag};").unwrap();
        }
        writeln!(out, "    ld.shared.u32 %r_t3, [%r_t2 + {off_pt_kss}];").unwrap();
        writeln!(out, "    setp.lt.u32 %p0, %r_t3, %r_t4;").unwrap();
        writeln!(out, "    add.u32 %r_t3, %r_t3, {GEMVB_NN_K_STEP};").unwrap();
        writeln!(out, "    st.shared.u32 [%r_t2 + {off_pt_kss}], %r_t3;").unwrap();
        writeln!(out, "    ld.shared.u64 %rd_addr, [%r_t5 + {off_pt_rdws}];").unwrap();
        writeln!(out, "    ld.param.u64 %rd_tmp, [param_stride_ws];").unwrap();
        writeln!(out, "    shl.b64 %rd_tmp, %rd_tmp, 4;").unwrap();
        writeln!(out, "    add.u64 %rd_tmp, %rd_addr, %rd_tmp;").unwrap();
        writeln!(out, "    st.shared.u64 [%r_t5 + {off_pt_rdws}], %rd_tmp;").unwrap();
        if commit_s {
            writeln!(out, "    ld.shared.u32 %r_t3, [%r_t2 + {off_pt_wrs}];").unwrap();
            writeln!(out, "    add.u32 %r_t5, %r_t0, %r_t3;").unwrap();
            writeln!(out, "    xor.b32 %r_t3, %r_t3, {GEMVB_NN_AS_STAGE_BYTES};").unwrap();
            writeln!(out, "    st.shared.u32 [%r_t2 + {off_pt_wrs}], %r_t3;").unwrap();
        }
        if gs == 32 || gs == 64 {
            for j in 0..4u32 {
                writeln!(out, "    mov.f32 {sreg}{j}, 0f00000000;").unwrap();
            }
            writeln!(out, "    @!%p_s_vec bra NN_MB_LS_SCALAR_{tag};").unwrap();
            writeln!(
                out,
                "    @%p0 ld.global.{s_cache}.v4.f32 {{{sreg}0, {sreg}1, {sreg}2, {sreg}3}}, [%rd_addr];"
            )
            .unwrap();
            writeln!(out, "    bra NN_MB_LS_STORE_{tag};").unwrap();
            writeln!(out, "NN_MB_LS_SCALAR_{tag}:").unwrap();
            writeln!(out, "    ld.shared.u32 %r_t3, [smem + {off_s_base}];").unwrap();
            if gs == 32 {
                writeln!(out, "    and.b32 %r_t4, %r_t1, 1;").unwrap();
                writeln!(out, "    shl.b32 %r_t4, %r_t4, 2;").unwrap();
                writeln!(out, "    add.u32 %r_t3, %r_t3, %r_t4;").unwrap();
            }
            writeln!(out, "    ld.shared.u32 %r_t4, [smem + {off_n_scales}];").unwrap();
            for j in 0..4u32 {
                if j > 0 {
                    writeln!(out, "    add.u32 %r_t3, %r_t3, 1;").unwrap();
                }
                writeln!(out, "    setp.lt.and.u32 %p1, %r_t3, %r_t4, %p0;").unwrap();
                writeln!(
                    out,
                    "    @%p1 ld.global.{s_cache}.f32 {sreg}{j}, [%rd_addr + {}];",
                    j * 4
                )
                .unwrap();
            }
            writeln!(out, "NN_MB_LS_STORE_{tag}:").unwrap();
            if commit_s {
                writeln!(
                    out,
                    "    st.shared.v4.f32 [%r_t5], {{{sreg}0, {sreg}1, {sreg}2, {sreg}3}};"
                )
                .unwrap();
            }
        } else if gs == 128 {
            writeln!(out, "    mov.f32 {sreg}0, 0f00000000;").unwrap();
            writeln!(out, "    mov.f32 {sreg}1, 0f00000000;").unwrap();
            writeln!(out, "    @!%p_s_vec bra NN_MB_LS_SCALAR_{tag};").unwrap();
            writeln!(
                out,
                "    @%p0 ld.global.{s_cache}.v2.f32 {{{sreg}0, {sreg}1}}, [%rd_addr];"
            )
            .unwrap();
            writeln!(out, "    bra NN_MB_LS_STORE_{tag};").unwrap();
            writeln!(out, "NN_MB_LS_SCALAR_{tag}:").unwrap();
            writeln!(out, "    ld.shared.u32 %r_t3, [smem + {off_s_base}];").unwrap();
            writeln!(out, "    ld.shared.u32 %r_t4, [smem + {off_n_scales}];").unwrap();
            writeln!(out, "    setp.lt.and.u32 %p1, %r_t3, %r_t4, %p0;").unwrap();
            writeln!(out, "    @%p1 ld.global.{s_cache}.f32 {sreg}0, [%rd_addr];").unwrap();
            writeln!(out, "    add.u32 %r_t3, %r_t3, 1;").unwrap();
            writeln!(out, "    setp.lt.and.u32 %p1, %r_t3, %r_t4, %p0;").unwrap();
            writeln!(
                out,
                "    @%p1 ld.global.{s_cache}.f32 {sreg}1, [%rd_addr + 4];"
            )
            .unwrap();
            writeln!(out, "NN_MB_LS_STORE_{tag}:").unwrap();
            if commit_s {
                writeln!(out, "    st.shared.v2.f32 [%r_t5], {{{sreg}0, {sreg}1}};").unwrap();
            }
        } else {
            writeln!(out, "    mov.f32 {sreg}0, 0f00000000;").unwrap();
            writeln!(out, "    @%p0 ld.global.{s_cache}.f32 {sreg}0, [%rd_addr];").unwrap();
            if commit_s {
                writeln!(out, "    st.shared.f32 [%r_t5], {sreg}0;").unwrap();
            }
        }
        writeln!(out, "NN_MB_LS_DONE_{tag}:").unwrap();
    };

    // Prologue: write SMEM outer-stage state, fill 4-row W shift ring, load As[0] & Ss[0], bar.sync 0
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    mov.u32 %r_t0, 0;").unwrap();
    writeln!(out, "    add.u32 %r_t1, %r_kstart, {GEMVB_NN_K_STEP};").unwrap();
    writeln!(out, "    shr.u32 %r_t2, %r_bn, {gs_shift};").unwrap();
    writeln!(out, "    shr.u32 %r_t3, %r_n, {gs_shift};").unwrap();
    writeln!(out, "    @%p0 st.shared.u32 [smem + {off_kstage}], %r_t1;").unwrap();
    writeln!(out, "    @%p0 st.shared.u32 [smem + {off_stage_idx}], %r_t0;").unwrap();
    writeln!(out, "    @%p0 st.shared.u32 [smem + {off_kend}], %r_kend;").unwrap();
    writeln!(out, "    @%p0 st.shared.u32 [smem + {off_s_base}], %r_t2;").unwrap();
    writeln!(out, "    @%p0 st.shared.u32 [smem + {off_n_scales}], %r_t3;").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "    sub.s32 %r_krem, %r_kend, %r_kcur;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_stride_w];").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_sw, %rd_tmp;").unwrap();
    for r in 0..4u32 {
        writeln!(out, "    mov.u32 %rq{r}, 0x88888888;").unwrap();
        writeln!(out, "    setp.gt.s32 %p_ld, %r_krem, 0;").unwrap();
        writeln!(out, "    and.pred %p_ld, %p_ld, %p_col;").unwrap();
        writeln!(out, "    @%p_ld ld.global.cs.b32 %rq{r}, [%rd_w];").unwrap();
        writeln!(out, "    add.u64 %rd_w, %rd_w, %rd_tmp;").unwrap();
        writeln!(out, "    sub.s32 %r_krem, %r_krem, 4;").unwrap();
    }

    emit_load_as_stage(&mut out, "PRO", true);
    writeln!(out, "    bar.sync 0;").unwrap();

    // Helper: 4-const zero-shift lop3 unpack of 4 nibbles into %fw0..3 (-6 shr/row, single %r_t1 -> -3 regs!)
    let emit_fast_4c_lop3_4 = |out: &mut String, src: &str| {
        for (j, (mask, magic)) in [
            ("0x0000000F", "0x4B000000"),
            ("0x000000F0", "0x49000000"),
            ("0x00000F00", "0x47000000"),
            ("0x0000F000", "0x45000000"),
        ]
        .iter()
        .enumerate()
        {
            writeln!(out, "    lop3.b32 %r_t1, {src}, {mask}, {magic}, 0xEA;").unwrap();
            writeln!(out, "    mov.b32 %fw{j}, %r_t1;").unwrap();
        }
        writeln!(out, "    add.rn.f32 %fw0, %fw0, 0fCB000008;").unwrap();
        writeln!(out, "    add.rn.f32 %fw1, %fw1, 0fC9000080;").unwrap();
        writeln!(out, "    add.rn.f32 %fw2, %fw2, 0fC7000800;").unwrap();
        writeln!(out, "    add.rn.f32 %fw3, %fw3, 0fC5008000;").unwrap();
    };

    // === MAIN 64-K STAGE LOOP (1 bar.sync / 64 K, Ss[2][64][8] + 4-const lop3!) ===
    // For g32 (2 MB streaming .cs scales -> ~250 cyc DRAM latency), keep S(next) in flight in
    // %fs_p0..3 across all 1,024 FMAs and commit to Ss[next] right before bar.sync 0 (+11%!).
    // For g64/g128 (0.5-1 MB L2-resident .nc scales), commit immediately to avoid extra live regs
    // across the inner loop and keep 0 spills under both fresh JIT and cuLinkAddData_v2!
    let overlap_s_loop = gs == 32;
    writeln!(out, "\nNN_MB_STAGE_LOOP:").unwrap();
    writeln!(out, "    ld.shared.u32 %r_t0, [smem + {off_kstage}];").unwrap();
    writeln!(out, "    ld.shared.u32 %r_t1, [smem + {off_kend}];").unwrap();
    writeln!(out, "    setp.lt.u32 %p_next_st, %r_t0, %r_t1;").unwrap();
    writeln!(out, "    @!%p_next_st bra NN_MB_SKIP_NEXT_AS;").unwrap();
    emit_load_as_stage(&mut out, "LOOP", !overlap_s_loop);
    writeln!(out, "NN_MB_SKIP_NEXT_AS:").unwrap();

    writeln!(out, "    @%p_m4 bra NN_MB_U_LOOP_M4;").unwrap();

    // --- True unrolled 4-row ping-pong M = 5..8 loop (Ss 4-way bcast + 4-const zero-shift lop3!) ---
    writeln!(out, "NN_MB_U_LOOP_M8:").unwrap();
    for r in 0..4u32 {
        let rq = format!("%rq{r}");
        let a_off = r * 32;

        // 1. Issue 2x ld.shared.v4.f32 (As) + 1x ld.shared.f32 (Ss) FIRST, then unpack cols 0..3 &
        //    re-issue W(next) to hide the 25-cycle LDS latency before mul A * s_r!
        writeln!(
            out,
            "    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%r_rd_a + {a_off}];"
        )
        .unwrap();
        writeln!(
            out,
            "    ld.shared.v4.f32 {{%fa4, %fa5, %fa6, %fa7}}, [%r_rd_a + {}];",
            a_off + 16
        )
        .unwrap();
        writeln!(out, "    ld.shared.f32 %f_s0, [%r_rd_s + {a_off}];").unwrap();
        writeln!(out, "    setp.gt.s32 %p_ld, %r_krem, 0;").unwrap();
        writeln!(out, "    and.pred %p_ld, %p_ld, %p_col;").unwrap();

        // 2. 4-const zero-shift lop3 cols 0..3 -> extract hi 16b & re-issue nibble load (256 FMAs hiding!)
        emit_fast_4c_lop3_4(&mut out, &rq);
        writeln!(out, "    shr.b32 %r_t0, {rq}, 16;").unwrap();
        writeln!(out, "    @%p_ld ld.global.cs.b32 {rq}, [%rd_w];").unwrap();
        for m in 0..8u32 {
            writeln!(out, "    mul.rn.f32 %fa{m}, %fa{m}, %f_s0;").unwrap();
        }
        for m in 0..8u32 {
            let base = m * 8;
            for c in 0..4u32 {
                let idx = base + c;
                writeln!(out, "    fma.rn.f32 %fc{idx}, %fw{c}, %fa{m}, %fc{idx};").unwrap();
            }
        }

        // 3. 4-const zero-shift lop3 cols 4..7 -> 32 FMAs (8 rows x 4 cols)
        emit_fast_4c_lop3_4(&mut out, "%r_t0");
        for m in 0..8u32 {
            let base = m * 8 + 4;
            for c in 0..4u32 {
                let idx = base + c;
                writeln!(out, "    fma.rn.f32 %fc{idx}, %fw{c}, %fa{m}, %fc{idx};").unwrap();
            }
        }

        // 4. Advance W pointer ONLY using hoisted %r_sw (scales come from Ss!)
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_sw;").unwrap();
        writeln!(out, "    add.u64 %rd_w, %rd_w, %rd_tmp;").unwrap();
        writeln!(out, "    sub.s32 %r_krem, %r_krem, 4;").unwrap();
    }
    writeln!(out, "    add.u32 %r_rd_a, %r_rd_a, 128;").unwrap();
    writeln!(out, "    add.u32 %r_rd_s, %r_rd_s, 128;").unwrap();
    writeln!(out, "    and.b32 %r_t0, %r_rd_a, 511;").unwrap();
    writeln!(out, "    setp.ne.u32 %p0, %r_t0, 0;").unwrap();
    writeln!(out, "    @%p0 bra NN_MB_U_LOOP_M8;").unwrap();
    writeln!(out, "    bra NN_MB_U_DONE;").unwrap();

    // --- True unrolled 4-row ping-pong M = 2..4 loop ---
    writeln!(out, "NN_MB_U_LOOP_M4:").unwrap();
    for r in 0..4u32 {
        let rq = format!("%rq{r}");
        let a_off = r * 32;

        writeln!(
            out,
            "    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%r_rd_a + {a_off}];"
        )
        .unwrap();
        writeln!(out, "    ld.shared.f32 %f_s0, [%r_rd_s + {a_off}];").unwrap();
        writeln!(out, "    setp.gt.s32 %p_ld, %r_krem, 0;").unwrap();
        writeln!(out, "    and.pred %p_ld, %p_ld, %p_col;").unwrap();

        emit_fast_4c_lop3_4(&mut out, &rq);
        writeln!(out, "    shr.b32 %r_t0, {rq}, 16;").unwrap();
        writeln!(out, "    @%p_ld ld.global.cs.b32 {rq}, [%rd_w];").unwrap();
        for m in 0..4u32 {
            writeln!(out, "    mul.rn.f32 %fa{m}, %fa{m}, %f_s0;").unwrap();
        }
        for m in 0..4u32 {
            let base = m * 8;
            for c in 0..4u32 {
                let idx = base + c;
                writeln!(out, "    fma.rn.f32 %fc{idx}, %fw{c}, %fa{m}, %fc{idx};").unwrap();
            }
        }

        emit_fast_4c_lop3_4(&mut out, "%r_t0");
        for m in 0..4u32 {
            let base = m * 8 + 4;
            for c in 0..4u32 {
                let idx = base + c;
                writeln!(out, "    fma.rn.f32 %fc{idx}, %fw{c}, %fa{m}, %fc{idx};").unwrap();
            }
        }

        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_sw;").unwrap();
        writeln!(out, "    add.u64 %rd_w, %rd_w, %rd_tmp;").unwrap();
        writeln!(out, "    sub.s32 %r_krem, %r_krem, 4;").unwrap();
    }
    writeln!(out, "    add.u32 %r_rd_a, %r_rd_a, 128;").unwrap();
    writeln!(out, "    add.u32 %r_rd_s, %r_rd_s, 128;").unwrap();
    writeln!(out, "    and.b32 %r_t0, %r_rd_a, 511;").unwrap();
    writeln!(out, "    setp.ne.u32 %p0, %r_t0, 0;").unwrap();
    writeln!(out, "    @%p0 bra NN_MB_U_LOOP_M4;").unwrap();

    writeln!(out, "NN_MB_U_DONE:").unwrap();
    writeln!(out, "    @!%p_next_st bra NN_MB_REDUCE;").unwrap();
    writeln!(out, "    mov.u32 %r_t0, %tid.x;").unwrap();
    if overlap_s_loop {
        // Commit overlapped g32 S(next) -> Ss[next] right before bar.sync 0 (1,024 FMAs hid DRAM latency!)
        writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
        writeln!(out, "    cvt.u32.u64 %r_t1, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b32 %r_t2, %r_t0, 2;").unwrap();
        writeln!(out, "    add.u32 %r_t2, %r_t1, %r_t2;").unwrap();
        writeln!(out, "    ld.shared.u32 %r_t3, [%r_t2 + {off_pt_wrs}];").unwrap();
        writeln!(out, "    add.u32 %r_t4, %r_t1, %r_t3;").unwrap();
        writeln!(out, "    xor.b32 %r_t3, %r_t3, {GEMVB_NN_AS_STAGE_BYTES};").unwrap();
        writeln!(out, "    st.shared.u32 [%r_t2 + {off_pt_wrs}], %r_t3;").unwrap();
        writeln!(
            out,
            "    st.shared.v4.f32 [%r_t4], {{%fs_p0, %fs_p1, %fs_p2, %fs_p3}};"
        )
        .unwrap();
    }
    writeln!(out, "    setp.eq.u32 %p0, %r_t0, 0;").unwrap();
    writeln!(out, "    @!%p0 bra NN_MB_ST_SYNC;").unwrap();
    writeln!(out, "    ld.shared.u32 %r_t1, [smem + {off_kstage}];").unwrap();
    writeln!(out, "    add.u32 %r_t1, %r_t1, {GEMVB_NN_K_STEP};").unwrap();
    writeln!(out, "    st.shared.u32 [smem + {off_kstage}], %r_t1;").unwrap();
    writeln!(out, "    ld.shared.u32 %r_t2, [smem + {off_stage_idx}];").unwrap();
    writeln!(out, "    xor.b32 %r_t2, %r_t2, 1;").unwrap();
    writeln!(out, "    st.shared.u32 [smem + {off_stage_idx}], %r_t2;").unwrap();
    writeln!(out, "NN_MB_ST_SYNC:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();
    // Recompute %r_rd_a = smem + stage_idx * 2048 + warp * 512, %r_rd_s = %r_rd_a + 8192 + lane_s_off
    writeln!(out, "    ld.shared.u32 %r_t0, [smem + {off_stage_idx}];").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_t0, 11;").unwrap();
    writeln!(out, "    mov.u32 %r_t1, %tid.x;").unwrap();
    writeln!(out, "    shr.u32 %r_t2, %r_t1, 5;").unwrap();
    writeln!(out, "    shl.b32 %r_t2, %r_t2, 9;").unwrap();
    writeln!(out, "    or.b32 %r_t0, %r_t0, %r_t2;").unwrap();
    writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_t2, %rd_tmp;").unwrap();
    writeln!(out, "    add.u32 %r_rd_a, %r_t2, %r_t0;").unwrap();
    writeln!(out, "    add.u32 %r_rd_s, %r_rd_a, {off_ss_base};").unwrap();
    if gs == 32 {
        writeln!(out, "    and.b32 %r_t1, %r_t1, 31;").unwrap();
        writeln!(out, "    shr.u32 %r_t1, %r_t1, 2;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap();
        writeln!(out, "    add.u32 %r_rd_s, %r_rd_s, %r_t1;").unwrap();
    } else if gs == 64 {
        writeln!(out, "    and.b32 %r_t1, %r_t1, 31;").unwrap();
        writeln!(out, "    shr.u32 %r_t1, %r_t1, 3;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap();
        writeln!(out, "    add.u32 %r_rd_s, %r_rd_s, %r_t1;").unwrap();
    } else if gs == 128 {
        writeln!(out, "    and.b32 %r_t1, %r_t1, 31;").unwrap();
        writeln!(out, "    shr.u32 %r_t1, %r_t1, 4;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 2;").unwrap();
        writeln!(out, "    add.u32 %r_rd_s, %r_rd_s, %r_t1;").unwrap();
    }
    writeln!(out, "    bra NN_MB_STAGE_LOOP;").unwrap();

    // === 2-STEP SMEM REDUCTION REUSING 16,640 B (4 rows x 4 warps x 260 floats x 4 B) ===
    writeln!(out, "\nNN_MB_REDUCE:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    if stream_k {
        writeln!(
            out,
            "    ld.shared.u32 %r_bn, [smem + {}];",
            GEMVB_NN_SMEM_BYTES + 16
        )
        .unwrap();
        writeln!(
            out,
            "    ld.shared.u32 %r_t0, [smem + {}];",
            GEMVB_NN_SMEM_BYTES + 8
        )
        .unwrap();
        writeln!(out, "    setp.eq.u32 %p_full, %r_t0, 1;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_bx, %ctaid.x;").unwrap();
        writeln!(out, "    shl.b32 %r_bn, %r_bx, 8;").unwrap();
    }
    writeln!(out, "    ld.param.u32 %r_m, [param_m];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_c, [param_c];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_c];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_c, %rd_bz, %rd_tmp, %rd_c;").unwrap();

    writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_smem_base, %rd_tmp;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_lane, 3;").unwrap(); // lane * 8 cols
    writeln!(
        out,
        "    mad.lo.u32 %r_t0, %r_warp, {GEMVB_NN_SMEM_STRIDE}, %r_t0;"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
    writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_t0;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_tid, 2;").unwrap();
    writeln!(out, "    add.u32 %r_sr_addr, %r_smem_base, %r_t0;").unwrap();

    writeln!(out, "    add.u32 %r_col, %r_bn, %r_tid;").unwrap();
    writeln!(out, "    add.u32 %r_col1, %r_col, 128;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_c0, %r_col, %r_n;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_c1, %r_col1, %r_n;").unwrap();
    if has_bias {
        writeln!(out, "    ld.param.u64 %rd_bias, [param_bias];").unwrap();
        writeln!(out, "    mov.f32 %fbias0, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %fbias1, 0f00000000;").unwrap();
        writeln!(out, "    mul.wide.u32 %rd_tmp, %r_col, 4;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_bias, %rd_tmp;").unwrap();
        writeln!(out, "    @%p_c0 ld.global.f32 %fbias0, [%rd_addr];").unwrap();
        writeln!(out, "    @%p_c1 ld.global.f32 %fbias1, [%rd_addr + 512];").unwrap();
    }

    let warp_stride_bytes = GEMVB_NN_SMEM_STRIDE * 4; // 1,040 B
    let row_plane_bytes = GEMVB_NN_WARPS * warp_stride_bytes; // 4,160 B per M-row
    for half in 0..2u32 {
        let m_base = half * 4;
        if half == 1 {
            writeln!(out, "    setp.le.u32 %p0, %r_m, 4;").unwrap();
            writeln!(out, "    @%p0 bra {done_lbl};").unwrap();
            writeln!(out, "    bar.sync 0;").unwrap();
        }
        // Store 4 rows x 8 cols/thread into SMEM planes 0..3 (scalar stores avoid rigid
        // 4-register tuple alignment constraints on all 64 accumulators %fc0..63!)
        for loc in 0..4u32 {
            let b = (m_base + loc) * 8;
            let plane_off = loc * row_plane_bytes;
            for c in 0..8u32 {
                writeln!(
                    out,
                    "    st.shared.f32 [%r_sw_addr + {}], %fc{};",
                    plane_off + c * 4,
                    b + c
                )
                .unwrap();
            }
        }
        writeln!(out, "    bar.sync 0;").unwrap();

        // Reduce & store all 4 rows x 2 cols/thread (col0 = bn + tid, col1 = bn + tid + 128)
        for loc in 0..4u32 {
            let m = m_base + loc;
            let plane_off = loc * row_plane_bytes;
            if m >= 2 {
                writeln!(out, "    setp.ge.u32 %p0, {m}, %r_m;").unwrap();
                writeln!(out, "    @%p0 bra NN_MB_M{m}_DONE;").unwrap();
            }
            for (ci, (col_reg, p_col, smem_col_off, bias_reg)) in [
                ("%r_col", "%p_c0", 0u32, "%fbias0"),
                ("%r_col1", "%p_c1", 512u32, "%fbias1"),
            ]
            .iter()
            .enumerate()
            {
                let base_off = plane_off + smem_col_off;
                writeln!(out, "    @!{p_col} bra NN_MB_M{m}_C{ci}_SKIP;").unwrap();
                writeln!(out, "    ld.shared.f32 %f_sum0, [%r_sr_addr + {base_off}];").unwrap();
                writeln!(
                    out,
                    "    ld.shared.f32 %f_sum1, [%r_sr_addr + {}];",
                    base_off + warp_stride_bytes
                )
                .unwrap();
                writeln!(out, "    add.rn.f32 %f_sum0, %f_sum0, %f_sum1;").unwrap();
                writeln!(
                    out,
                    "    ld.shared.f32 %f_sum1, [%r_sr_addr + {}];",
                    base_off + warp_stride_bytes * 2
                )
                .unwrap();
                writeln!(out, "    add.rn.f32 %f_sum0, %f_sum0, %f_sum1;").unwrap();
                writeln!(
                    out,
                    "    ld.shared.f32 %f_sum1, [%r_sr_addr + {}];",
                    base_off + warp_stride_bytes * 3
                )
                .unwrap();
                writeln!(out, "    add.rn.f32 %f_sum0, %f_sum0, %f_sum1;").unwrap();
                writeln!(out, "    cvt.u64.u32 %rd_tmp, {col_reg};").unwrap();
                if m > 0 {
                    writeln!(out, "    mad.wide.u32 %rd_tmp, %r_n, {m}, %rd_tmp;").unwrap();
                }
                emit_scale_u64(&mut out, "%rd_tmp", out_elem_bytes);
                writeln!(out, "    add.u64 %rd_addr, %rd_c, %rd_tmp;").unwrap();
                if stream_k {
                    writeln!(out, "    @%p_full bra NN_MB_M{m}_C{ci}_DIR;").unwrap();
                    writeln!(out, "    red.global.add.f32 [%rd_addr], %f_sum0;").unwrap();
                    writeln!(out, "    bra NN_MB_M{m}_C{ci}_SKIP;").unwrap();
                    writeln!(out, "NN_MB_M{m}_C{ci}_DIR:").unwrap();
                    writeln!(out, "    st.global.f32 [%rd_addr], %f_sum0;").unwrap();
                } else {
                    emit_epilogue_store(
                        &mut out,
                        config.epilogue,
                        "%f_sum0",
                        has_bias.then_some(*bias_reg),
                        "%rd_addr",
                    );
                }
                writeln!(out, "NN_MB_M{m}_C{ci}_SKIP:").unwrap();
            }
            if m >= 2 {
                writeln!(out, "NN_MB_M{m}_DONE:").unwrap();
            }
        }
    }

    if stream_k {
        writeln!(out, "\nNN_MB_TILE_DONE:").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    bra SK_TILE_LOOP;").unwrap();
        writeln!(out, "\nSK_EARLY_RET:").unwrap();
    }
    writeln!(out, "\nNN_MB_EXIT:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();

    out
}

/// Cooperative pre-scaled `As_scaled[2][64][n_grp][8]` NN `GemvBatch` (`2 <= M <= 8`, `BN = 256`,
/// `K_step = 64`) for `group_size >= 128` (`n_grp = 2` for `g128` -> `8,192 B`; `n_grp = 1` for
/// `g >= 256` -> `4,096 B`, fitting inside existing `16,640 B` SMEM). Eliminates inner-loop
/// `ld.shared %f_s0`, `8x mul`, and `ld.param` via hoisted 32-bit `%r_sw`, keeping `<= 96` regs,
/// `0` spills, `0` stack (`5 CTAs/SM = 31.25%` occ) on BOTH `sm_61` and `sm_52`.
fn emit_gemv_batch_q4_nn_prescaled_ptx_impl(config: &GemmQ4Config, stream_k: bool) -> String {
    let gs = config.group_size;
    debug_assert!(gs >= 128);
    let gs_shift = gs.trailing_zeros();
    let k_step = GEMVB_NN_K_STEP; // 64
    let n_grp = (GEMVB_NN_BN / gs).max(1); // 2 (g128) or 1 (g>=256)
    let row_bytes = n_grp * 32; // 64 (g128) or 32 (g>=256)
    let rows_per_warp = k_step / GEMVB_NN_WARPS; // 16
    let warp_bytes = rows_per_warp * row_bytes; // 1024 (g128) or 512 (g>=256)
    let stage_bytes = GEMVB_NN_WARPS * warp_bytes; // 4096 (g128) or 2048 (g>=256)
    let step_4rows = 4 * row_bytes; // 256 (g128) or 128 (g>=256)
    let loop_mask = warp_bytes - step_4rows; // 768 (g128) or 384 (g>=256)

    let has_bias = !stream_k && config.epilogue.has_bias();
    let out_elem_bytes = if stream_k {
        4u32
    } else {
        config.epilogue.output_elem_bytes() as u32
    };
    let kernel_name = if stream_k {
        gemv_kernel_name(config, "mb_streamk")
    } else {
        gemv_kernel_name(config, "mb")
    };
    let smem_bytes = if stream_k {
        GEMVB_NN_STREAMK_SMEM_BYTES
    } else {
        GEMVB_NN_SMEM_BYTES
    };
    let done_lbl = if stream_k {
        "NN_MB_TILE_DONE"
    } else {
        "NN_MB_EXIT"
    };

    // Read-only CTA-uniform metadata parked in [16384..16420) (strictly inside 16,640 B,
    // zero overlap with As_scaled[2] <= 8,192 B and Stream-K tail at [16640..16704)).
    let off_kend = 16_384u32;
    let off_s_base = 16_388u32;
    let off_n_scales = 16_392u32;
    let off_k_val = 16_396u32;
    let off_a_base = 16_400u32;
    let off_bs_base = 16_408u32;
    let off_m_val = 16_416u32;

    let mut out = String::with_capacity(48 * 1024);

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
    if stream_k {
        writeln!(out, "    .param .u64 param_bs_c,").unwrap();
        writeln!(out, "    .param .u32 param_dp_tiles,").unwrap();
        writeln!(out, "    .param .u32 param_tile_offset,").unwrap();
        writeln!(out, "    .param .u32 param_k_chunks,").unwrap();
        writeln!(out, "    .param .u32 param_total_work,").unwrap();
        writeln!(out, "    .param .u64 param_stride_w,").unwrap();
        writeln!(out, "    .param .u64 param_stride_ws").unwrap();
    } else {
        writeln!(out, "    .param .u64 param_bs_c,").unwrap();
        writeln!(out, "    .param .u64 param_stride_w,").unwrap();
        writeln!(out, "    .param .u64 param_stride_ws").unwrap();
    }
    writeln!(out, ")").unwrap();
    writeln!(out, ".maxntid {GEMVB_NN_THREADS}, 1, 1").unwrap();
    writeln!(out, ".minnctapersm {GEMVB_STREAMK_CTAS_PER_SM}").unwrap();
    writeln!(out, "{{").unwrap();

    writeln!(out, "    .shared .align 256 .b8 smem[{smem_bytes}];").unwrap();

    writeln!(
        out,
        "    .reg .pred %p0, %p1, %p_next_st, %p_ld, %p_col, %p_m4, %p_c0, %p_c1, %p_ep0;"
    )
    .unwrap();
    if stream_k {
        writeln!(out, "    .reg .pred %p_full;").unwrap();
    }
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_warp, %r_lane, %r_bx, %r_by, %r_bm, %r_bn, %r_bz, %r_m, %r_n, %r_k, %r_kstart, %r_kend, %r_kcur;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_col, %r_col1, %r_smem_base, %r_rd_a, %r_sw, %r_sw_addr, %r_sr_addr;"
    )
    .unwrap();
    writeln!(out, "    .reg .s32 %r_krem;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_t0, %r_t1, %r_t2, %r_t3, %r_t4, %r_t5;"
    )
    .unwrap();
    writeln!(out, "    .reg .u32 %rq0, %rq1, %rq2, %rq3;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_a, %rd_bq, %rd_bs, %rd_c, %rd_bz, %rd_w, %rd_tmp, %rd_addr;"
    )
    .unwrap();
    if has_bias {
        writeln!(out, "    .reg .u64 %rd_bias;").unwrap();
        writeln!(out, "    .reg .f32 %fbias0, %fbias1;").unwrap();
    }
    writeln!(out, "    .reg .f32 %fa<2>, %f_sum0, %f_sum1;").unwrap();
    writeln!(out, "    .reg .f32 %fw<8>, %fs_p0;").unwrap();
    writeln!(out, "    .reg .f32 %fc<64>;").unwrap();
    writeln!(out, "    .reg .f32 %f_ep0, %f_ep1, %f_ep2;").unwrap();
    if !stream_k
        && matches!(
            config.epilogue,
            EpilogueKind::CastF16 | EpilogueKind::BiasCastF16
        )
    {
        writeln!(out, "    .reg .b16 %h_ep0;").unwrap();
    }
    if !stream_k
        && matches!(
            config.epilogue,
            EpilogueKind::CastI8 | EpilogueKind::BiasCastI8
        )
    {
        writeln!(out, "    .reg .s32 %r_ep0;").unwrap();
    }

    // Cooperative scale load into %fs_p0 for stage starting at %r_t4 (preserved!)
    let emit_load_s = |out: &mut String| {
        writeln!(out, "    mov.u32 %r_t0, %tid.x;").unwrap();
        writeln!(out, "    shr.u32 %r_t1, %r_t0, 1;").unwrap(); // k_loc (0..63)
        if gs == 128 {
            writeln!(out, "    and.b32 %r_t2, %r_t0, 1;").unwrap(); // grp (0..1)
        } else {
            writeln!(out, "    mov.u32 %r_t2, 0;").unwrap();
        }
        writeln!(out, "    add.u32 %r_t1, %r_t4, %r_t1;").unwrap(); // k_abs
        writeln!(out, "    ld.volatile.shared.u32 %r_t3, [smem + {off_kend}];").unwrap();
        writeln!(out, "    setp.lt.u32 %p0, %r_t1, %r_t3;").unwrap();
        writeln!(out, "    ld.volatile.shared.u32 %r_t3, [smem + {off_s_base}];").unwrap();
        writeln!(out, "    add.u32 %r_t2, %r_t3, %r_t2;").unwrap(); // s_idx
        writeln!(out, "    ld.volatile.shared.u32 %r_t3, [smem + {off_n_scales}];").unwrap();
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t2;").unwrap();
        writeln!(out, "    mad.wide.u32 %rd_tmp, %r_t1, %r_t3, %rd_tmp;").unwrap();
        writeln!(out, "    shl.b64 %rd_tmp, %rd_tmp, 2;").unwrap();
        writeln!(out, "    ld.volatile.shared.u64 %rd_addr, [smem + {off_bs_base}];").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp;").unwrap();
        writeln!(out, "    mov.f32 %fs_p0, 0f00000000;").unwrap();
        if gs == 128 {
            writeln!(out, "    setp.lt.and.u32 %p1, %r_t2, %r_t3, %p0;").unwrap();
            writeln!(out, "    @%p1 ld.global.nc.f32 %fs_p0, [%rd_addr];").unwrap();
        } else {
            writeln!(out, "    @%p0 ld.global.nc.f32 %fs_p0, [%rd_addr];").unwrap();
        }
    };

    // Cooperative load A + pre-multiply by %fs_p0 -> As_scaled[dst_stage_off (%r_t5)]
    let emit_load_a_and_store_scaled = |out: &mut String, tag: &str| {
        writeln!(out, "    mov.u32 %r_t0, %tid.x;").unwrap();
        writeln!(out, "    ld.volatile.shared.u32 %r_t3, [smem + {off_kend}];").unwrap();
        writeln!(out, "    ld.volatile.shared.u64 %rd_tmp, [smem + {off_a_base}];").unwrap();
        if gs == 128 {
            writeln!(out, "    shr.u32 %r_t1, %r_t0, 1;").unwrap(); // k_loc (0..63)
            writeln!(out, "    and.b32 %r_t2, %r_t1, 3;").unwrap(); // warp_k
            writeln!(out, "    shr.u32 %r_t1, %r_t1, 2;").unwrap(); // k_in_warp (0..15)
            writeln!(out, "    and.b32 %r_t0, %r_t0, 1;").unwrap(); // grp (0..1)
            writeln!(out, "    shl.b32 %r_t2, %r_t2, 10;").unwrap(); // warp_k * 1024
            writeln!(out, "    shl.b32 %r_t1, %r_t1, 6;").unwrap(); // k_in_warp * 64
            writeln!(out, "    shl.b32 %r_t0, %r_t0, 5;").unwrap(); // grp * 32
            writeln!(out, "    or.b32 %r_t1, %r_t1, %r_t2;").unwrap();
            writeln!(out, "    or.b32 %r_t1, %r_t1, %r_t0;").unwrap();
            writeln!(out, "    add.u32 %r_t5, %r_t5, %r_t1;").unwrap();

            writeln!(out, "    mov.u32 %r_t0, %tid.x;").unwrap();
            writeln!(out, "    shr.u32 %r_t1, %r_t0, 1;").unwrap(); // k_loc
            writeln!(out, "    add.u32 %r_t1, %r_t4, %r_t1;").unwrap(); // k_abs
            writeln!(out, "    setp.lt.u32 %p0, %r_t1, %r_t3;").unwrap();
            writeln!(out, "    and.b32 %r_t0, %r_t0, 1;").unwrap();
            writeln!(out, "    shl.b32 %r_t0, %r_t0, 1;").unwrap(); // row0 (0 or 2)
            writeln!(out, "    ld.volatile.shared.u32 %r_t2, [smem + {off_k_val}];").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_addr, %r_t1;").unwrap();
            writeln!(out, "    mad.wide.u32 %rd_addr, %r_t0, %r_t2, %rd_addr;").unwrap();
            writeln!(out, "    shl.b64 %rd_addr, %rd_addr, 2;").unwrap();
            writeln!(out, "    add.u64 %rd_addr, %rd_tmp, %rd_addr;").unwrap();

            writeln!(out, "    ld.volatile.shared.u32 %r_t3, [smem + {off_m_val}];").unwrap();
            writeln!(out, "    mov.f32 %fw0, 0f00000000;").unwrap();
            writeln!(out, "    mov.f32 %fw1, 0f00000000;").unwrap();
            writeln!(out, "    setp.lt.and.u32 %p1, %r_t0, %r_t3, %p0;").unwrap();
            writeln!(out, "    @%p1 ld.global.nc.f32 %fw0, [%rd_addr];").unwrap();
            writeln!(out, "    add.u32 %r_t1, %r_t0, 1;").unwrap();
            writeln!(out, "    setp.lt.and.u32 %p1, %r_t1, %r_t3, %p0;").unwrap();
            writeln!(out, "    mad.wide.u32 %rd_tmp, %r_t2, 4, %rd_addr;").unwrap();
            writeln!(out, "    @%p1 ld.global.nc.f32 %fw1, [%rd_tmp];").unwrap();

            for m in 0..4u32 {
                let row_lane = if m < 2 { 0 } else { 1 };
                let src_fw = if (m & 1) == 0 { "%fw0" } else { "%fw1" };
                writeln!(out, "    mov.b32 %r_t1, {src_fw};").unwrap();
                writeln!(
                    out,
                    "    shfl.sync.idx.b32 %r_t4, %r_t1, {row_lane}, 0x1E01, 0xFFFFFFFF;"
                )
                .unwrap();
                writeln!(out, "    mov.b32 %fa0, %r_t4;").unwrap();
                writeln!(out, "    mul.rn.f32 %fw2, %fa0, %fs_p0;").unwrap();
                writeln!(out, "    st.shared.f32 [%r_t5 + {}], %fw2;", m * 4).unwrap();
            }

            writeln!(out, "    @%p_m4 bra NN_MB_AS_DN_{tag};").unwrap();
            writeln!(out, "    mov.f32 %fw0, 0f00000000;").unwrap();
            writeln!(out, "    mov.f32 %fw1, 0f00000000;").unwrap();
            writeln!(out, "    add.u32 %r_t0, %r_t0, 4;").unwrap();
            writeln!(out, "    setp.lt.and.u32 %p1, %r_t0, %r_t3, %p0;").unwrap();
            writeln!(out, "    mad.wide.u32 %rd_addr, %r_t2, 16, %rd_addr;").unwrap();
            writeln!(out, "    @%p1 ld.global.nc.f32 %fw0, [%rd_addr];").unwrap();
            writeln!(out, "    add.u32 %r_t1, %r_t0, 1;").unwrap();
            writeln!(out, "    setp.lt.and.u32 %p1, %r_t1, %r_t3, %p0;").unwrap();
            writeln!(out, "    mad.wide.u32 %rd_tmp, %r_t2, 4, %rd_addr;").unwrap();
            writeln!(out, "    @%p1 ld.global.nc.f32 %fw1, [%rd_tmp];").unwrap();

            for m in 0..4u32 {
                let row_lane = if m < 2 { 0 } else { 1 };
                let src_fw = if (m & 1) == 0 { "%fw0" } else { "%fw1" };
                writeln!(out, "    mov.b32 %r_t1, {src_fw};").unwrap();
                writeln!(
                    out,
                    "    shfl.sync.idx.b32 %r_t4, %r_t1, {row_lane}, 0x1E01, 0xFFFFFFFF;"
                )
                .unwrap();
                writeln!(out, "    mov.b32 %fa0, %r_t4;").unwrap();
                writeln!(out, "    mul.rn.f32 %fw2, %fa0, %fs_p0;").unwrap();
                writeln!(out, "    st.shared.f32 [%r_t5 + {}], %fw2;", 16 + m * 4).unwrap();
            }
            writeln!(out, "NN_MB_AS_DN_{tag}:").unwrap();
        } else {
            // gs >= 256: k_loc = tid >> 1 (0..63), m_half = tid & 1 (0 -> m=0..3, 1 -> m=4..7)
            writeln!(out, "    and.b32 %r_t1, %r_t0, 1;").unwrap();
            writeln!(out, "    setp.ne.and.u32 %p1, %r_t1, 0, %p_m4;").unwrap();
            writeln!(out, "    @%p1 bra NN_MB_AS_DN_{tag};").unwrap();
            writeln!(out, "    shr.u32 %r_t1, %r_t0, 1;").unwrap();
            writeln!(out, "    add.u32 %r_t1, %r_t4, %r_t1;").unwrap();
            writeln!(out, "    setp.lt.u32 %p0, %r_t1, %r_t3;").unwrap();
            writeln!(out, "    and.b32 %r_t0, %r_t0, 1;").unwrap();
            writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
            writeln!(out, "    ld.volatile.shared.u32 %r_t2, [smem + {off_k_val}];").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_addr, %r_t1;").unwrap();
            writeln!(out, "    mad.wide.u32 %rd_addr, %r_t0, %r_t2, %rd_addr;").unwrap();
            writeln!(out, "    shl.b64 %rd_addr, %rd_addr, 2;").unwrap();
            writeln!(out, "    add.u64 %rd_addr, %rd_tmp, %rd_addr;").unwrap();
            writeln!(out, "    ld.volatile.shared.u32 %r_t3, [smem + {off_m_val}];").unwrap();
            writeln!(out, "    mul.wide.u32 %rd_tmp, %r_t2, 4;").unwrap();
            for j in 0..4u32 {
                if j > 0 {
                    writeln!(out, "    add.u32 %r_t0, %r_t0, 1;").unwrap();
                    writeln!(out, "    add.u64 %rd_addr, %rd_addr, %rd_tmp;").unwrap();
                }
                writeln!(out, "    mov.f32 %fw{j}, 0f00000000;").unwrap();
                writeln!(out, "    setp.lt.and.u32 %p1, %r_t0, %r_t3, %p0;").unwrap();
                writeln!(out, "    @%p1 ld.global.nc.f32 %fw{j}, [%rd_addr];").unwrap();
                writeln!(out, "    mul.rn.f32 %fw{j}, %fw{j}, %fs_p0;").unwrap();
            }
            writeln!(out, "    mov.u32 %r_t0, %tid.x;").unwrap();
            writeln!(out, "    shr.u32 %r_t1, %r_t0, 1;").unwrap();
            writeln!(out, "    and.b32 %r_t2, %r_t1, 3;").unwrap();
            writeln!(out, "    shl.b32 %r_t2, %r_t2, 9;").unwrap();
            writeln!(out, "    shr.u32 %r_t1, %r_t1, 2;").unwrap();
            writeln!(out, "    shl.b32 %r_t1, %r_t1, 5;").unwrap();
            writeln!(out, "    and.b32 %r_t0, %r_t0, 1;").unwrap();
            writeln!(out, "    shl.b32 %r_t0, %r_t0, 4;").unwrap();
            writeln!(out, "    or.b32 %r_t1, %r_t1, %r_t2;").unwrap();
            writeln!(out, "    or.b32 %r_t1, %r_t1, %r_t0;").unwrap();
            writeln!(out, "    add.u32 %r_t1, %r_t1, %r_t5;").unwrap();
            writeln!(
                out,
                "    st.shared.v4.f32 [%r_t1], {{%fw0, %fw1, %fw2, %fw3}};"
            )
            .unwrap();
            writeln!(out, "NN_MB_AS_DN_{tag}:").unwrap();
        }
    };

    if stream_k {
        emit_streamk_loop_header(
            &mut out,
            GEMV_BATCH_MAX_M,
            GEMVB_NN_BN,
            k_step,
            64,
            GEMVB_NN_SMEM_BYTES,
        );
        writeln!(
            out,
            "    ld.shared.u32 %r_bn, [smem + {}];",
            GEMVB_NN_SMEM_BYTES + 16
        )
        .unwrap();
        writeln!(out, "    setp.ge.u32 %p0, %r_kstart, %r_kend;").unwrap();
        writeln!(out, "    @%p0 bra NN_MB_TILE_DONE;").unwrap();
    } else {
        writeln!(out, "\n    mov.u32 %r_tid, %tid.x;").unwrap();
        writeln!(out, "    mov.u32 %r_bx, %ctaid.x;").unwrap();
        writeln!(out, "    shl.b32 %r_bn, %r_bx, 8;").unwrap();
        writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
        writeln!(out, "    mov.u32 %r_kstart, 0;").unwrap();
        writeln!(out, "    mov.u32 %r_kend, %r_k;").unwrap();
        for idx in 0..64u32 {
            writeln!(out, "    mov.f32 %fc{idx}, 0f00000000;").unwrap();
        }
    }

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

    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_lane, 3;").unwrap();
    writeln!(out, "    add.u32 %r_col, %r_bn, %r_t0;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_col, %r_col, %r_n;").unwrap();
    writeln!(out, "    setp.le.u32 %p_m4, %r_m, 4;").unwrap();

    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    shr.u32 %r_t2, %r_bn, {gs_shift};").unwrap();
    writeln!(out, "    shr.u32 %r_t3, %r_n, {gs_shift};").unwrap();
    writeln!(out, "    @%p0 st.shared.u32 [smem + {off_kend}], %r_kend;").unwrap();
    writeln!(out, "    @%p0 st.shared.u32 [smem + {off_s_base}], %r_t2;").unwrap();
    writeln!(out, "    @%p0 st.shared.u32 [smem + {off_n_scales}], %r_t3;").unwrap();
    writeln!(out, "    @%p0 st.shared.u32 [smem + {off_k_val}], %r_k;").unwrap();
    writeln!(out, "    @%p0 st.shared.u64 [smem + {off_a_base}], %rd_a;").unwrap();
    writeln!(out, "    @%p0 st.shared.u64 [smem + {off_bs_base}], %rd_bs;").unwrap();
    writeln!(out, "    @%p0 st.shared.u32 [smem + {off_m_val}], %r_m;").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_smem_base, %rd_tmp;").unwrap();
    let warp_shift = warp_bytes.trailing_zeros();
    writeln!(out, "    shl.b32 %r_t0, %r_warp, {warp_shift};").unwrap();
    if gs == 128 {
        writeln!(out, "    shr.u32 %r_t1, %r_lane, 4;").unwrap();
        writeln!(out, "    shl.b32 %r_t1, %r_t1, 5;").unwrap();
        writeln!(out, "    or.b32 %r_t0, %r_t0, %r_t1;").unwrap();
    }
    writeln!(out, "    add.u32 %r_rd_a, %r_smem_base, %r_t0;").unwrap();

    writeln!(out, "    add.u32 %r_kcur, %r_kstart, %r_warp;").unwrap();
    writeln!(out, "    shr.u32 %r_t0, %r_n, 1;").unwrap();
    writeln!(out, "    shr.u32 %r_t1, %r_col, 1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t1;").unwrap();
    writeln!(out, "    mad.wide.u32 %rd_tmp, %r_kcur, %r_t0, %rd_tmp;").unwrap();
    writeln!(out, "    add.u64 %rd_w, %rd_bq, %rd_tmp;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_stride_w];").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_sw, %rd_tmp;").unwrap();

    writeln!(out, "    sub.s32 %r_krem, %r_kend, %r_kcur;").unwrap();
    for r in 0..4u32 {
        writeln!(out, "    mov.u32 %rq{r}, 0x88888888;").unwrap();
        writeln!(out, "    setp.gt.s32 %p_ld, %r_krem, 0;").unwrap();
        writeln!(out, "    and.pred %p_ld, %p_ld, %p_col;").unwrap();
        writeln!(out, "    @%p_ld ld.global.cs.b32 %rq{r}, [%rd_w];").unwrap();
        writeln!(out, "    add.u64 %rd_w, %rd_w, %rd_tmp;").unwrap();
        writeln!(out, "    sub.s32 %r_krem, %r_krem, 4;").unwrap();
    }

    writeln!(out, "    mov.u32 %r_t4, %r_kstart;").unwrap();
    writeln!(out, "    mov.u32 %r_t5, 0;").unwrap();
    emit_load_s(&mut out);
    emit_load_a_and_store_scaled(&mut out, "PRO");
    writeln!(out, "    bar.sync 0;").unwrap();

    let emit_fast_4c_lop3_4 = |out: &mut String, src: &str, base: u32| {
        for (j, (mask, magic)) in [
            ("0x0000000F", "0x4B000000"),
            ("0x000000F0", "0x49000000"),
            ("0x00000F00", "0x47000000"),
            ("0x0000F000", "0x45000000"),
        ]
        .iter()
        .enumerate()
        {
            let dst = base + j as u32;
            writeln!(out, "    lop3.b32 %r_t1, {src}, {mask}, {magic}, 0xEA;").unwrap();
            writeln!(out, "    mov.b32 %fw{dst}, %r_t1;").unwrap();
        }
        writeln!(out, "    add.rn.f32 %fw{}, %fw{}, 0fCB000008;", base, base).unwrap();
        writeln!(
            out,
            "    add.rn.f32 %fw{}, %fw{}, 0fC9000080;",
            base + 1,
            base + 1
        )
        .unwrap();
        writeln!(
            out,
            "    add.rn.f32 %fw{}, %fw{}, 0fC7000800;",
            base + 2,
            base + 2
        )
        .unwrap();
        writeln!(
            out,
            "    add.rn.f32 %fw{}, %fw{}, 0fC5008000;",
            base + 3,
            base + 3
        )
        .unwrap();
    };

    writeln!(out, "\nNN_MB_STAGE_LOOP:").unwrap();
    writeln!(out, "    ld.volatile.shared.u32 %r_t3, [smem + {off_kend}];").unwrap();
    writeln!(out, "    sub.u32 %r_t4, %r_t3, %r_krem;").unwrap();
    writeln!(out, "    mov.u32 %r_t0, %tid.x;").unwrap();
    writeln!(out, "    shr.u32 %r_t0, %r_t0, 5;").unwrap();
    writeln!(out, "    sub.u32 %r_t4, %r_t4, %r_t0;").unwrap();
    writeln!(out, "    add.u32 %r_t4, %r_t4, {};", k_step - 16).unwrap();
    writeln!(out, "    setp.lt.u32 %p_next_st, %r_t4, %r_t3;").unwrap();
    writeln!(out, "    @!%p_next_st bra NN_MB_SKIP_NEXT_AS;").unwrap();
    writeln!(out, "    and.b32 %r_t5, %r_rd_a, {stage_bytes};").unwrap();
    writeln!(out, "    xor.b32 %r_t5, %r_t5, {stage_bytes};").unwrap();
    emit_load_s(&mut out);
    emit_load_a_and_store_scaled(&mut out, "LOOP");
    writeln!(out, "NN_MB_SKIP_NEXT_AS:").unwrap();

    writeln!(out, "    @%p_m4 bra NN_MB_U_LOOP_M4;").unwrap();

    writeln!(out, "NN_MB_U_LOOP_M8:").unwrap();
    for r in 0..4u32 {
        let rq = format!("%rq{r}");
        let a_off = r * row_bytes;
        writeln!(
            out,
            "    ld.shared.v2.f32 {{%fa0, %fa1}}, [%r_rd_a + {a_off}];"
        )
        .unwrap();
        writeln!(out, "    setp.gt.s32 %p_ld, %r_krem, 0;").unwrap();
        writeln!(out, "    and.pred %p_ld, %p_ld, %p_col;").unwrap();
        emit_fast_4c_lop3_4(&mut out, &rq, 0);
        writeln!(out, "    shr.b32 %r_t0, {rq}, 16;").unwrap();
        writeln!(out, "    @%p_ld ld.global.cs.b32 {rq}, [%rd_w];").unwrap();
        emit_fast_4c_lop3_4(&mut out, "%r_t0", 4);
        for pair in 0..4u32 {
            if pair > 0 {
                writeln!(
                    out,
                    "    ld.shared.v2.f32 {{%fa0, %fa1}}, [%r_rd_a + {}];",
                    a_off + pair * 8
                )
                .unwrap();
            }
            for sub in 0..2u32 {
                let m = pair * 2 + sub;
                let base = m * 8;
                for c in 0..8u32 {
                    let idx = base + c;
                    writeln!(
                        out,
                        "    fma.rn.f32 %fc{idx}, %fw{c}, %fa{sub}, %fc{idx};"
                    )
                    .unwrap();
                }
            }
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_sw;").unwrap();
        writeln!(out, "    add.u64 %rd_w, %rd_w, %rd_tmp;").unwrap();
        writeln!(out, "    sub.s32 %r_krem, %r_krem, 4;").unwrap();
    }
    writeln!(out, "    add.u32 %r_rd_a, %r_rd_a, {step_4rows};").unwrap();
    writeln!(out, "    and.b32 %r_t0, %r_rd_a, {loop_mask};").unwrap();
    writeln!(out, "    setp.ne.u32 %p0, %r_t0, 0;").unwrap();
    writeln!(out, "    @%p0 bra NN_MB_U_LOOP_M8;").unwrap();
    writeln!(out, "    bra NN_MB_U_DONE;").unwrap();

    writeln!(out, "NN_MB_U_LOOP_M4:").unwrap();
    for r in 0..4u32 {
        let rq = format!("%rq{r}");
        let a_off = r * row_bytes;
        writeln!(
            out,
            "    ld.shared.v2.f32 {{%fa0, %fa1}}, [%r_rd_a + {a_off}];"
        )
        .unwrap();
        writeln!(out, "    setp.gt.s32 %p_ld, %r_krem, 0;").unwrap();
        writeln!(out, "    and.pred %p_ld, %p_ld, %p_col;").unwrap();
        emit_fast_4c_lop3_4(&mut out, &rq, 0);
        writeln!(out, "    shr.b32 %r_t0, {rq}, 16;").unwrap();
        writeln!(out, "    @%p_ld ld.global.cs.b32 {rq}, [%rd_w];").unwrap();
        emit_fast_4c_lop3_4(&mut out, "%r_t0", 4);
        for pair in 0..2u32 {
            if pair > 0 {
                writeln!(
                    out,
                    "    ld.shared.v2.f32 {{%fa0, %fa1}}, [%r_rd_a + {}];",
                    a_off + pair * 8
                )
                .unwrap();
            }
            for sub in 0..2u32 {
                let m = pair * 2 + sub;
                let base = m * 8;
                for c in 0..8u32 {
                    let idx = base + c;
                    writeln!(
                        out,
                        "    fma.rn.f32 %fc{idx}, %fw{c}, %fa{sub}, %fc{idx};"
                    )
                    .unwrap();
                }
            }
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_sw;").unwrap();
        writeln!(out, "    add.u64 %rd_w, %rd_w, %rd_tmp;").unwrap();
        writeln!(out, "    sub.s32 %r_krem, %r_krem, 4;").unwrap();
    }
    writeln!(out, "    add.u32 %r_rd_a, %r_rd_a, {step_4rows};").unwrap();
    writeln!(out, "    and.b32 %r_t0, %r_rd_a, {loop_mask};").unwrap();
    writeln!(out, "    setp.ne.u32 %p0, %r_t0, 0;").unwrap();
    writeln!(out, "    @%p0 bra NN_MB_U_LOOP_M4;").unwrap();

    writeln!(out, "NN_MB_U_DONE:").unwrap();
    writeln!(out, "    @!%p_next_st bra NN_MB_REDUCE;").unwrap();
    writeln!(out, "    sub.u32 %r_rd_a, %r_rd_a, {warp_bytes};").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    xor.b32 %r_rd_a, %r_rd_a, {stage_bytes};").unwrap();
    writeln!(out, "    bra NN_MB_STAGE_LOOP;").unwrap();

    writeln!(out, "\nNN_MB_REDUCE:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    if stream_k {
        writeln!(
            out,
            "    ld.shared.u32 %r_bn, [smem + {}];",
            GEMVB_NN_SMEM_BYTES + 16
        )
        .unwrap();
        writeln!(
            out,
            "    ld.shared.u32 %r_t0, [smem + {}];",
            GEMVB_NN_SMEM_BYTES + 8
        )
        .unwrap();
        writeln!(out, "    setp.eq.u32 %p_full, %r_t0, 1;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_bx, %ctaid.x;").unwrap();
        writeln!(out, "    shl.b32 %r_bn, %r_bx, 8;").unwrap();
    }
    writeln!(out, "    ld.param.u32 %r_m, [param_m];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_bz;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_c, [param_c];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_c];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_c, %rd_bz, %rd_tmp, %rd_c;").unwrap();

    writeln!(out, "    mov.u64 %rd_tmp, smem;").unwrap();
    writeln!(out, "    cvt.u32.u64 %r_smem_base, %rd_tmp;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_lane, 3;").unwrap();
    writeln!(
        out,
        "    mad.lo.u32 %r_t0, %r_warp, {GEMVB_NN_SMEM_STRIDE}, %r_t0;"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
    writeln!(out, "    add.u32 %r_sw_addr, %r_smem_base, %r_t0;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_tid, 2;").unwrap();
    writeln!(out, "    add.u32 %r_sr_addr, %r_smem_base, %r_t0;").unwrap();

    writeln!(out, "    add.u32 %r_col, %r_bn, %r_tid;").unwrap();
    writeln!(out, "    add.u32 %r_col1, %r_col, 128;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_c0, %r_col, %r_n;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_c1, %r_col1, %r_n;").unwrap();
    if has_bias {
        writeln!(out, "    ld.param.u64 %rd_bias, [param_bias];").unwrap();
        writeln!(out, "    mov.f32 %fbias0, 0f00000000;").unwrap();
        writeln!(out, "    mov.f32 %fbias1, 0f00000000;").unwrap();
        writeln!(out, "    mul.wide.u32 %rd_tmp, %r_col, 4;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_bias, %rd_tmp;").unwrap();
        writeln!(out, "    @%p_c0 ld.global.f32 %fbias0, [%rd_addr];").unwrap();
        writeln!(out, "    @%p_c1 ld.global.f32 %fbias1, [%rd_addr + 512];").unwrap();
    }

    let warp_stride_bytes = GEMVB_NN_SMEM_STRIDE * 4;
    let row_plane_bytes = GEMVB_NN_WARPS * warp_stride_bytes;
    for half in 0..2u32 {
        let m_base = half * 4;
        if half == 1 {
            writeln!(out, "    setp.le.u32 %p0, %r_m, 4;").unwrap();
            writeln!(out, "    @%p0 bra {done_lbl};").unwrap();
            writeln!(out, "    bar.sync 0;").unwrap();
        }
        for loc in 0..4u32 {
            let b = (m_base + loc) * 8;
            let plane_off = loc * row_plane_bytes;
            for c in 0..8u32 {
                writeln!(
                    out,
                    "    st.shared.f32 [%r_sw_addr + {}], %fc{};",
                    plane_off + c * 4,
                    b + c
                )
                .unwrap();
            }
        }
        writeln!(out, "    bar.sync 0;").unwrap();

        for loc in 0..4u32 {
            let m = m_base + loc;
            let plane_off = loc * row_plane_bytes;
            if m >= 2 {
                writeln!(out, "    setp.ge.u32 %p0, {m}, %r_m;").unwrap();
                writeln!(out, "    @%p0 bra NN_MB_M{m}_DONE;").unwrap();
            }
            for (ci, (col_reg, p_col, smem_col_off, bias_reg)) in [
                ("%r_col", "%p_c0", 0u32, "%fbias0"),
                ("%r_col1", "%p_c1", 512u32, "%fbias1"),
            ]
            .iter()
            .enumerate()
            {
                let base_off = plane_off + smem_col_off;
                writeln!(out, "    @!{p_col} bra NN_MB_M{m}_C{ci}_SKIP;").unwrap();
                writeln!(out, "    ld.shared.f32 %f_sum0, [%r_sr_addr + {base_off}];").unwrap();
                writeln!(
                    out,
                    "    ld.shared.f32 %f_sum1, [%r_sr_addr + {}];",
                    base_off + warp_stride_bytes
                )
                .unwrap();
                writeln!(out, "    add.rn.f32 %f_sum0, %f_sum0, %f_sum1;").unwrap();
                writeln!(
                    out,
                    "    ld.shared.f32 %f_sum1, [%r_sr_addr + {}];",
                    base_off + warp_stride_bytes * 2
                )
                .unwrap();
                writeln!(out, "    add.rn.f32 %f_sum0, %f_sum0, %f_sum1;").unwrap();
                writeln!(
                    out,
                    "    ld.shared.f32 %f_sum1, [%r_sr_addr + {}];",
                    base_off + warp_stride_bytes * 3
                )
                .unwrap();
                writeln!(out, "    add.rn.f32 %f_sum0, %f_sum0, %f_sum1;").unwrap();
                writeln!(out, "    cvt.u64.u32 %rd_tmp, {col_reg};").unwrap();
                if m > 0 {
                    writeln!(out, "    mad.wide.u32 %rd_tmp, %r_n, {m}, %rd_tmp;").unwrap();
                }
                emit_scale_u64(&mut out, "%rd_tmp", out_elem_bytes);
                writeln!(out, "    add.u64 %rd_addr, %rd_c, %rd_tmp;").unwrap();
                if stream_k {
                    writeln!(out, "    @%p_full bra NN_MB_M{m}_C{ci}_DIR;").unwrap();
                    writeln!(out, "    red.global.add.f32 [%rd_addr], %f_sum0;").unwrap();
                    writeln!(out, "    bra NN_MB_M{m}_C{ci}_SKIP;").unwrap();
                    writeln!(out, "NN_MB_M{m}_C{ci}_DIR:").unwrap();
                    writeln!(out, "    st.global.f32 [%rd_addr], %f_sum0;").unwrap();
                } else {
                    emit_epilogue_store(
                        &mut out,
                        config.epilogue,
                        "%f_sum0",
                        has_bias.then_some(*bias_reg),
                        "%rd_addr",
                    );
                }
                writeln!(out, "NN_MB_M{m}_C{ci}_SKIP:").unwrap();
            }
            if m >= 2 {
                writeln!(out, "NN_MB_M{m}_DONE:").unwrap();
            }
        }
    }

    if stream_k {
        writeln!(out, "\nNN_MB_TILE_DONE:").unwrap();
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    bra SK_TILE_LOOP;").unwrap();
        writeln!(out, "\nSK_EARLY_RET:").unwrap();
    }
    writeln!(out, "\nNN_MB_EXIT:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_EPILOGUES: [EpilogueKind; 8] = [
        EpilogueKind::None,
        EpilogueKind::Bias,
        EpilogueKind::SiLU,
        EpilogueKind::BiasSiLU,
        EpilogueKind::CastF16,
        EpilogueKind::CastI8,
        EpilogueKind::BiasCastF16,
        EpilogueKind::BiasCastI8,
    ];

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
                for ep in ALL_EPILOGUES {
                    for target in [TargetArch::Sm61, TargetArch::Sm52] {
                        let cfg = GemmQ4Config::baseline(gs, t_rhs, ep, target);
                        let kernel =
                            GemmQ4Kernel::compile(&ctx, cfg).expect("compile gemm_q4_f32");

                        // 1. Large 128x128x16 kernel: <= 128 regs, 0 spills, 2 CTAs/SM (25% occ)
                        let stats = kernel.jit_stats();
                        let regs = stats.registers.expect("regs reported");
                        let spills = stats.spill_stores_bytes.unwrap_or(0)
                            + stats.spill_loads_bytes.unwrap_or(0);
                        let stack = stats.stack_frame_bytes.unwrap_or(0);
                        let occ = kernel.occupancy().expect("occupancy");
                        if gs == 32 && target == TargetArch::Sm61 {
                            eprintln!(
                                "[JIT] large  {mode} g{gs} {ep:?} {target}: regs={regs} spills={spills} stack={stack} smem={} occ={:.1}%",
                                cfg.smem_bytes(),
                                occ.percent()
                            );
                        }
                        assert!(
                            regs <= 128,
                            "large {mode} g{gs} {ep:?} {target} exceeded 128 regs: {regs}"
                        );
                        assert_eq!(spills, 0, "large {mode} g{gs} {ep:?} {target} spilled: {spills}");
                        assert_eq!(stack, 0, "large {mode} g{gs} {ep:?} {target} stack: {stack}");
                        assert_eq!(
                            occ.active_blocks_per_sm, 2,
                            "large {mode} g{gs} {ep:?} {target} lost 2 CTAs/SM occupancy"
                        );

                        // 2. Skinny Split-K-in-CTA:
                        //    - NT: 8-warp 32x128x32 (256t, 43,008 B SMEM -> 2 CTAs/SM = 25% occ)
                        //    - NN: 4-warp 32x128x16 (128t, 21,504 B SMEM -> 4 CTAs/SM = 25% occ)
                        //    <= 128 regs, 0 spills, 0 stack across ALL 8 epilogues, sm_61 & sm_52
                        let expected_skinny_ctas = if t_rhs { 2u32 } else { 4u32 };
                        let expected_skinny_smem = if t_rhs { 43_008u32 } else { 21_504u32 };
                        let (s_stats, _, s_smem) = kernel.variant_jit_stats(GemmQ4Variant::Skinny);
                        let s_regs = s_stats.registers.expect("skinny regs");
                        let s_spills = s_stats.spill_stores_bytes.unwrap_or(0)
                            + s_stats.spill_loads_bytes.unwrap_or(0);
                        let s_stack = s_stats.stack_frame_bytes.unwrap_or(0);
                        let s_occ = kernel
                            .variant_occupancy(GemmQ4Variant::Skinny)
                            .expect("skinny occ");
                        if (gs == 32 && target == TargetArch::Sm61)
                            || (t_rhs && ep == EpilogueKind::None)
                        {
                            eprintln!(
                                "[JIT] skinny {mode} g{gs} {ep:?} {target}: regs={s_regs} spills={s_spills} stack={s_stack} smem={s_smem} occ={:.1}%",
                                s_occ.percent()
                            );
                        }
                        assert!(
                            s_regs <= 128,
                            "skinny {mode} g{gs} {ep:?} {target} exceeded 128 regs: {s_regs}"
                        );
                        assert_eq!(
                            s_spills, 0,
                            "skinny {mode} g{gs} {ep:?} {target} spilled: {s_spills}"
                        );
                        assert_eq!(
                            s_stack, 0,
                            "skinny {mode} g{gs} {ep:?} {target} stack: {s_stack}"
                        );
                        assert_eq!(
                            s_smem, expected_skinny_smem,
                            "skinny {mode} g{gs} {ep:?} {target} smem={s_smem} != {expected_skinny_smem}"
                        );
                        assert_eq!(
                            s_occ.active_blocks_per_sm, expected_skinny_ctas,
                            "skinny {mode} g{gs} {ep:?} {target} lost {expected_skinny_ctas} CTAs/SM (25%) occupancy: {}",
                            s_occ.active_blocks_per_sm
                        );

                        // 2b. Split-K Pass-1 (Large & Skinny) + Pass-2 reduce: <= 128 regs, 0 spills, 0 stack
                        for (sk_var, reg_cap, min_ctas) in [
                            (GemmQ4Variant::Large, 128u32, 2u32),
                            (GemmQ4Variant::Skinny, 128u32, expected_skinny_ctas),
                        ] {
                            let (sk_st, sk_t, sk_sm) = kernel.variant_splitk_jit_stats(sk_var);
                            let sk_regs = sk_st.registers.expect("sk regs");
                            let sk_spills = sk_st.spill_stores_bytes.unwrap_or(0)
                                + sk_st.spill_loads_bytes.unwrap_or(0);
                            let sk_stack = sk_st.stack_frame_bytes.unwrap_or(0);
                            let sk_occ = crate::arch::compute_occupancy(target, sk_t, sk_regs, sk_sm);
                            assert!(
                                sk_regs <= reg_cap,
                                "splitk {sk_var:?} {mode} g{gs} {ep:?} {target} regs={sk_regs} > {reg_cap}"
                            );
                            assert_eq!(sk_spills, 0);
                            assert_eq!(sk_stack, 0);
                            assert!(sk_occ.active_blocks_per_sm >= min_ctas);
                        }
                        let red_st = kernel.splitk_reduce_jit_stats();
                        assert_eq!(
                            red_st.spill_stores_bytes.unwrap_or(0)
                                + red_st.spill_loads_bytes.unwrap_or(0),
                            0
                        );
                        assert_eq!(red_st.stack_frame_bytes.unwrap_or(0), 0);

                        // 2c. Persistent Stream-K Large & Skinny + ZeroSplits (when ep == None)
                        if ep == EpilogueKind::None {
                            let (st_st, st_t, st_sm) =
                                kernel.streamk_jit_stats().expect("q4 streamk compiled");
                            let st_regs = st_st.registers.expect("q4 streamk regs");
                            let st_spills = st_st.spill_stores_bytes.unwrap_or(0)
                                + st_st.spill_loads_bytes.unwrap_or(0);
                            let st_stack = st_st.stack_frame_bytes.unwrap_or(0);
                            let st_occ =
                                crate::arch::compute_occupancy(target, st_t, st_regs, st_sm);
                            if gs == 32 && target == TargetArch::Sm61 {
                                eprintln!(
                                    "[JIT] streamk {mode} g{gs} {target}: regs={st_regs} spills={st_spills} stack={st_stack} smem={st_sm} occ={:.1}%",
                                    st_occ.percent()
                                );
                            }
                            assert!(
                                st_regs <= 120,
                                "q4 streamk {mode} g{gs} {target} exceeded 120 regs: {st_regs}"
                            );
                            assert_eq!(st_spills, 0);
                            assert_eq!(st_stack, 0);
                            assert_eq!(st_sm, 33_856);
                            assert_eq!(st_occ.active_blocks_per_sm, 2);

                            let (sst_st, sst_t, sst_sm) = kernel
                                .skinny_streamk_jit_stats()
                                .expect("q4 skinny streamk compiled");
                            let sst_regs = sst_st.registers.expect("q4 skinny streamk regs");
                            let sst_spills = sst_st.spill_stores_bytes.unwrap_or(0)
                                + sst_st.spill_loads_bytes.unwrap_or(0);
                            let sst_stack = sst_st.stack_frame_bytes.unwrap_or(0);
                            let sst_occ =
                                crate::arch::compute_occupancy(target, sst_t, sst_regs, sst_sm);
                            if gs == 32 || gs == 64 || gs == 128 {
                                eprintln!(
                                    "[JIT] skinny_sk {mode} g{gs} {target}: regs={sst_regs} spills={sst_spills} stack={sst_stack} smem={sst_sm} occ={:.1}%",
                                    sst_occ.percent()
                                );
                            }
                            assert!(
                                sst_regs <= 128,
                                "q4 skinny streamk {mode} g{gs} {target} exceeded 128 regs: {sst_regs}"
                            );
                            assert_eq!(sst_spills, 0);
                            assert_eq!(sst_stack, 0);
                            let expected_sst_sm = expected_skinny_smem + STREAMK_SMEM_TAIL_BYTES;
                            assert_eq!(
                                sst_sm, expected_sst_sm,
                                "q4 skinny streamk {mode} g{gs} {target} smem={sst_sm} != {expected_sst_sm}"
                            );
                            assert_eq!(
                                sst_occ.active_blocks_per_sm, expected_skinny_ctas,
                                "q4 skinny streamk {mode} g{gs} {target} lost {expected_skinny_ctas} CTAs/SM (25%) occ"
                            );

                            let z_st = kernel.streamk_zero_jit_stats().expect("q4 streamk zero");
                            assert_eq!(
                                z_st.spill_stores_bytes.unwrap_or(0)
                                    + z_st.spill_loads_bytes.unwrap_or(0),
                                0
                            );
                            assert_eq!(z_st.stack_frame_bytes.unwrap_or(0), 0);

                            let sz_st = kernel
                                .skinny_streamk_zero_jit_stats()
                                .expect("q4 skinny streamk zero");
                            assert_eq!(
                                sz_st.spill_stores_bytes.unwrap_or(0)
                                    + sz_st.spill_loads_bytes.unwrap_or(0),
                                0
                            );
                            assert_eq!(sz_st.stack_frame_bytes.unwrap_or(0), 0);
                        }

                        // 3. M==1 GEMV kernel: <= 64 regs, 0 spills, >= 50% occ
                        let (g_stats, _, g_smem) = kernel.variant_jit_stats(GemmQ4Variant::Gemv);
                        let g_regs = g_stats.registers.expect("gemv regs");
                        let g_spills = g_stats.spill_stores_bytes.unwrap_or(0)
                            + g_stats.spill_loads_bytes.unwrap_or(0);
                        let g_occ = kernel
                            .variant_occupancy(GemmQ4Variant::Gemv)
                            .expect("gemv occ");
                        if gs == 32 && target == TargetArch::Sm61 {
                            eprintln!(
                                "[JIT] gemv1  {mode} g{gs} {ep:?} {target}: regs={g_regs} spills={g_spills} smem={g_smem} occ={:.1}%",
                                g_occ.percent()
                            );
                        }
                        assert!(
                            g_regs <= 64,
                            "gemv1 {mode} g{gs} {ep:?} {target} exceeded 64 regs: {g_regs}"
                        );
                        assert_eq!(
                            g_spills, 0,
                            "gemv1 {mode} g{gs} {ep:?} {target} spilled: {g_spills}"
                        );
                        assert!(
                            g_occ.percent() >= 50.0,
                            "gemv1 {mode} g{gs} {ep:?} {target} occ too low: {:.1}%",
                            g_occ.percent()
                        );

                        // 4. Batched M=2..=8 GEMV kernel: <= 96 regs, 0 spills
                        let (gb_stats, _, gb_smem) =
                            kernel.variant_jit_stats(GemmQ4Variant::GemvBatch);
                        let gb_regs = gb_stats.registers.expect("gemv_batch regs");
                        let gb_spills = gb_stats.spill_stores_bytes.unwrap_or(0)
                            + gb_stats.spill_loads_bytes.unwrap_or(0);
                        let gb_stack = gb_stats.stack_frame_bytes.unwrap_or(0);
                        let gb_occ = kernel
                            .variant_occupancy(GemmQ4Variant::GemvBatch)
                            .expect("gemv_batch occ");
                        if gs == 32 && target == TargetArch::Sm61 {
                            eprintln!(
                                "[JIT] gemvb  {mode} g{gs} {ep:?} {target}: regs={gb_regs} spills={gb_spills} stack={gb_stack} smem={gb_smem} occ={:.1}%",
                                gb_occ.percent()
                            );
                        }
                        assert!(
                            gb_regs <= 96,
                            "gemv_batch {mode} g{gs} {ep:?} {target} exceeded 96 regs: {gb_regs}"
                        );
                        assert_eq!(
                            gb_spills, 0,
                            "gemv_batch {mode} g{gs} {ep:?} {target} spilled: {gb_spills}"
                        );
                        assert_eq!(
                            gb_stack, 0,
                            "gemv_batch {mode} g{gs} {ep:?} {target} stack: {gb_stack}"
                        );
                        assert!(
                            gb_occ.active_blocks_per_sm >= 5,
                            "gemv_batch {mode} g{gs} {ep:?} {target} lost >= 5 CTAs/SM occ: {gb_occ:?}"
                        );

                        if ep == EpilogueKind::None {
                            let (gbst_st, gbst_t, gbst_sm) = kernel
                                .gemv_batch_streamk_jit_stats()
                                .expect("gemv_batch_streamk compiled");
                            let gbst_regs = gbst_st.registers.expect("gemvb_sk regs");
                            let gbst_spills = gbst_st.spill_stores_bytes.unwrap_or(0)
                                + gbst_st.spill_loads_bytes.unwrap_or(0);
                            let gbst_stack = gbst_st.stack_frame_bytes.unwrap_or(0);
                            let gbst_occ =
                                crate::arch::compute_occupancy(target, gbst_t, gbst_regs, gbst_sm);
                            if gs == 32 {
                                eprintln!(
                                    "[JIT] gemvb_sk {mode} g{gs} {target}: regs={gbst_regs} spills={gbst_spills} stack={gbst_stack} smem={gbst_sm} occ={:.2}% ({} CTAs/SM)",
                                    gbst_occ.percent(),
                                    gbst_occ.active_blocks_per_sm
                                );
                            }
                            assert!(
                                gbst_regs <= 96,
                                "gemv_batch_streamk {mode} g{gs} {target} regs={gbst_regs} > 96"
                            );
                            assert_eq!(
                                gbst_spills, 0,
                                "gemv_batch_streamk {mode} g{gs} {target} spilled: {gbst_spills}"
                            );
                            assert_eq!(
                                gbst_stack, 0,
                                "gemv_batch_streamk {mode} g{gs} {target} stack: {gbst_stack}"
                            );
                            assert!(
                                gbst_occ.active_blocks_per_sm >= 5,
                                "gemv_batch_streamk {mode} g{gs} {target} lost >= 5 CTAs/SM occ: {gbst_occ:?}"
                            );
                            let gbz_st = kernel
                                .gemv_batch_streamk_zero_jit_stats()
                                .expect("gemv_batch_streamk_zero compiled");
                            assert_eq!(
                                gbz_st.spill_stores_bytes.unwrap_or(0)
                                    + gbz_st.spill_loads_bytes.unwrap_or(0),
                                0
                            );
                            assert_eq!(gbz_st.stack_frame_bytes.unwrap_or(0), 0);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn verify_small_m_dispatch_variants_accuracy() {
        use std::collections::HashMap;
        use xla_cpu_ref::{compare_f32, CpuEvaluator, TensorData};
        use xla_ir::{DType, GemmEpilogue, GraphBuilder};

        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

        // Exercise every new dispatch variant:
        // - Gemv (M=1 NT & NN, including non-multiple-of-1024 K and non-multiple-of-256 N)
        // - GemvBatch (M=3, 8 NT & NN)
        // - Skinny (M=17, 32 NT & NN)
        let cases: &[(bool, u32, u32, u32, u32, GemmQ4Variant)] = &[
            (true, 32, 1, 37, 1056, GemmQ4Variant::Gemv),
            (true, 128, 1, 512, 1152, GemmQ4Variant::Gemv),
            (false, 32, 1, 288, 300, GemmQ4Variant::Gemv),
            (false, 128, 1, 512, 512, GemmQ4Variant::Gemv),
            (true, 32, 3, 259, 544, GemmQ4Variant::GemvBatch),
            (true, 128, 8, 512, 512, GemmQ4Variant::GemvBatch),
            (false, 32, 5, 257, 131, GemmQ4Variant::GemvBatch),
            (false, 128, 8, 512, 512, GemmQ4Variant::GemvBatch),
            (true, 32, 17, 257, 128, GemmQ4Variant::Skinny),
            (true, 128, 32, 512, 512, GemmQ4Variant::Skinny),
            (false, 32, 32, 512, 256, GemmQ4Variant::Skinny),
            (false, 128, 32, 512, 512, GemmQ4Variant::Skinny),
        ];

        for &(t_rhs, gs, m, n, k, expected_variant) in cases {
            for ep in [EpilogueKind::None, EpilogueKind::BiasSiLU, EpilogueKind::BiasCastF16] {
                let cfg = GemmQ4Config::baseline(gs, t_rhs, ep, TargetArch::Sm61);
                let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile");
                assert_eq!(
                    kernel.select_variant(m, n, k),
                    expected_variant,
                    "dispatch mismatch for tr={t_rhs} g={gs} {m}x{n}x{k}"
                );

                let a_vals: Vec<f32> = (0..(m * k) as usize)
                    .map(|i| (((i * 37 + 11) % 2003) as f32 / 1001.0) - 1.0)
                    .collect();
                let b_vals: Vec<f32> = (0..(k * n) as usize)
                    .map(|i| (((i * 53 + 17) % 2003) as f32 / 1001.0) - 1.0)
                    .collect();
                let bias_vals: Vec<f32> = (0..n as usize)
                    .map(|i| (((i * 29 + 7) % 1009) as f32 / 504.0) - 1.0)
                    .collect();
                let b_shape = if t_rhs {
                    vec![n as usize, k as usize]
                } else {
                    vec![k as usize, n as usize]
                };
                let b_td = TensorData::quantize_q4(b_shape.clone(), &b_vals, gs as usize).unwrap();

                let mut gb = GraphBuilder::new();
                let a_id = gb.input("a", vec![m as usize, k as usize], DType::F32).unwrap();
                let b_id = gb.input("b", b_shape, DType::q4(gs as usize).unwrap()).unwrap();
                let bias_id = ep
                    .has_bias()
                    .then(|| gb.input("bias", vec![n as usize], DType::F32).unwrap());
                let ir_ep = match ep {
                    EpilogueKind::None => GemmEpilogue::None,
                    EpilogueKind::BiasSiLU => GemmEpilogue::BiasSiLU {
                        bias: bias_id.unwrap(),
                    },
                    EpilogueKind::BiasCastF16 => GemmEpilogue::BiasCast {
                        bias: bias_id.unwrap(),
                        to: DType::F16,
                    },
                    _ => unreachable!(),
                };
                let c_id = gb.gemm(a_id, b_id, false, t_rhs, ir_ep).unwrap();
                let graph = gb.build(vec![c_id]).unwrap();
                let mut feeds = HashMap::new();
                feeds.insert(
                    a_id,
                    TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
                );
                feeds.insert(b_id, b_td.clone());
                if let Some(bid) = bias_id {
                    feeds.insert(
                        bid,
                        TensorData::from_f32(vec![n as usize], &bias_vals).unwrap(),
                    );
                }
                let expected = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();

                arena.reset();
                let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
                let b_dev = arena.alloc_aligned(b_td.as_bytes().len()).unwrap();
                let c_bytes = (m * n) as usize * ep.output_elem_bytes();
                let c_dev = arena.alloc_aligned(c_bytes).unwrap();
                let bias_dev = ep.has_bias().then(|| {
                    let s = arena.alloc_aligned(bias_vals.len() * 4).unwrap();
                    unsafe {
                        let bytes = std::slice::from_raw_parts(
                            bias_vals.as_ptr().cast::<u8>(),
                            bias_vals.len() * 4,
                        );
                        arena.copy_htod_async(s, bytes, ctx.compute_stream()).unwrap();
                    }
                    s
                });
                unsafe {
                    let a_bytes = std::slice::from_raw_parts(
                        a_vals.as_ptr().cast::<u8>(),
                        a_vals.len() * 4,
                    );
                    arena.copy_htod_async(a_dev, a_bytes, ctx.compute_stream()).unwrap();
                    arena
                        .copy_htod_async(b_dev, b_td.as_bytes(), ctx.compute_stream())
                        .unwrap();
                }
                let args = GemmQ4LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, bias_dev, m, n, k);
                kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();
                let mut host_c = vec![0u8; c_bytes];
                unsafe {
                    arena
                        .copy_dtoh_async(&mut host_c, c_dev, ctx.compute_stream())
                        .unwrap();
                }
                ctx.compute_stream().synchronize().unwrap();

                let actual = TensorData::from_raw(
                    xla_ir::TensorMeta::contiguous(vec![m as usize, n as usize], ep.output_dtype()),
                    host_c,
                )
                .unwrap()
                .to_f32_vec();
                let stats = compare_f32(&actual, &expected);
                assert!(!stats.has_nan_or_inf_mismatch);
                let max_abs_tol = match ep.output_dtype() {
                    DType::F32 => 5e-5,
                    DType::F16 => 2e-2,
                    _ => 1.0,
                };
                assert!(
                    stats.max_abs_err <= max_abs_tol,
                    "variant={expected_variant:?} tr={t_rhs} g={gs} ep={ep:?} {m}x{n}x{k}: {stats:?}"
                );
            }
        }
    }
}
