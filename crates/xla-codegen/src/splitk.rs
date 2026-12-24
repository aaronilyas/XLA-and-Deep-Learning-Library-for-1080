//! Shared Split-K helpers and Pass-2 FP32 partial reduction + fused epilogue PTX kernel.
//!
//! Used by both [`crate::GemmF32Kernel`] and [`crate::GemmQ4Kernel`] to support:
//! - Fast zero-VRAM Split-K (`epilogue == EpilogueKind::None`, no workspace): async zero-fill
//!   of exact `C` byte extents + `red.global.add.f32` directly from Pass-1 CTAs.
//! - Universal 2-pass workspace Split-K (all 8 epilogues when `splitk_workspace: Some(ws)`):
//!   Pass-1 writes raw FP32 partials into `[batch, split_k, M, N]` workspace, then
//!   [`SplitKReduceKernel`] reduces the `split_k` partials per element and applies
//!   [`crate::epilogue::emit_epilogue_store`].

use std::ffi::c_void;
use std::fmt::Write;

use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, VramArena};

use crate::arch::TargetArch;
use crate::epilogue::{emit_epilogue_store, EpilogueKind};
use crate::error::{CodegenError, Result};

/// Threads per block for the Pass-2 [`SplitKReduceKernel`].
pub(crate) const SPLITK_REDUCE_THREADS: u32 = 256;

/// CTA super-tile group height along `M` for 2D L2 cache snake swizzling (shared by Split-K & Stream-K).
pub(crate) const STREAMK_SWIZZLE_GROUP_M: u32 = 8;

/// Threads per block for [`StreamKZeroSplitsKernel`].
pub(crate) const STREAMK_ZERO_THREADS: u32 = 256;

/// Byte size of the SMEM tail used by Persistent Stream-K kernels to spill outer-loop scalar state
/// outside `FAST_K_LOOP` (7 `u32` words = 28 B, padded to 64 B for 16B alignment).
pub(crate) const STREAMK_SMEM_TAIL_BYTES: u32 = 64;

/// Returns the workspace size in bytes required for 2-pass Split-K reduction of
/// `[batch, split_k, m, n]` FP32 partials (`0` when `split_k <= 1`).
#[inline]
pub const fn splitk_workspace_bytes(batch: u32, m: u32, n: u32, split_k: u32) -> usize {
    if split_k <= 1 || batch == 0 || m == 0 || n == 0 {
        return 0;
    }
    (split_k as usize) * (batch as usize) * (m as usize) * (n as usize) * 4
}

/// Computes greatest common divisor of two `u32` values.
#[inline]
pub(crate) const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Computes least common multiple of two non-zero `u32` values.
#[inline]
pub(crate) const fn lcm_u32(a: u32, b: u32) -> u32 {
    (a / gcd_u32(a, b)) * b
}

/// Asynchronously zero-fills only the exact active matrix slices of `c` (respecting `batch`
/// and `batch_stride_c_bytes`, never touching surrounding OOB canaries or inter-batch gaps).
pub(crate) fn memset_c_for_atomic_splitk(
    arena: &VramArena,
    stream: &GpuStream,
    c: BufferSlice,
    batch: u32,
    mat_c_bytes: usize,
    batch_stride_c_bytes: u64,
) -> Result<()> {
    if batch == 0 || mat_c_bytes == 0 {
        return Ok(());
    }
    if batch == 1 || batch_stride_c_bytes as usize == mat_c_bytes {
        let zero_bytes = (batch as usize) * mat_c_bytes;
        arena.memset_zero_async(c.subslice(0, zero_bytes)?, stream)?;
    } else {
        for b in 0..(batch as usize) {
            let off = b * (batch_stride_c_bytes as usize);
            arena.memset_zero_async(c.subslice(off, mat_c_bytes)?, stream)?;
        }
    }
    Ok(())
}

/// Emits PTX to partition `[0, k_reg)` across `split_k_reg` slices using even-by-1 chunking
/// aligned to `chunk_k`:
/// ```text
/// n_chunks    = ceil(K / chunk_k)
/// base        = n_chunks / split_k
/// rem         = n_chunks % split_k
/// start_chunk = sk_idx * base + min(sk_idx, rem)
/// end_chunk   = start_chunk + base + (sk_idx < rem ? 1 : 0)
/// kstart      = min(start_chunk * chunk_k, K)
/// kend        = min(end_chunk * chunk_k, K)
/// ```
///
/// Uses scratch registers `t0`, `t1`, `t2`, `t3`, and predicate `pred`.
/// `kstart_reg` and `kend_reg` must be distinct from `k_reg`, `split_k_reg`, `sk_idx_reg`,
/// and `t0..t3`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_splitk_chunk_bounds(
    out: &mut String,
    k_reg: &str,
    split_k_reg: &str,
    sk_idx_reg: &str,
    chunk_k: u32,
    kstart_reg: &str,
    kend_reg: &str,
    t0: &str,
    t1: &str,
    t2: &str,
    t3: &str,
    pred: &str,
) {
    debug_assert!(chunk_k > 0);
    // t0 = n_chunks = ceil(K / chunk_k)
    if chunk_k == 1 {
        writeln!(out, "    mov.u32 {t0}, {k_reg};").unwrap();
    } else if chunk_k.is_power_of_two() {
        writeln!(out, "    add.u32 {t0}, {k_reg}, {};", chunk_k - 1).unwrap();
        writeln!(out, "    shr.u32 {t0}, {t0}, {};", chunk_k.trailing_zeros()).unwrap();
    } else {
        writeln!(out, "    add.u32 {t0}, {k_reg}, {};", chunk_k - 1).unwrap();
        writeln!(out, "    div.u32 {t0}, {t0}, {chunk_k};").unwrap();
    }
    // t1 = base = n_chunks / split_k, t2 = rem = n_chunks % split_k
    writeln!(out, "    div.u32 {t1}, {t0}, {split_k_reg};").unwrap();
    writeln!(out, "    rem.u32 {t2}, {t0}, {split_k_reg};").unwrap();
    // t3 = min(sk_idx, rem)
    writeln!(out, "    min.u32 {t3}, {sk_idx_reg}, {t2};").unwrap();
    // t0 = start_chunk = sk_idx * base + min(sk_idx, rem)
    writeln!(out, "    mad.lo.u32 {t0}, {sk_idx_reg}, {t1}, {t3};").unwrap();
    // t3 = (sk_idx < rem ? 1 : 0)
    writeln!(out, "    setp.lt.u32 {pred}, {sk_idx_reg}, {t2};").unwrap();
    writeln!(out, "    selp.u32 {t3}, 1, 0, {pred};").unwrap();
    // t1 = end_chunk = start_chunk + base + (sk_idx < rem ? 1 : 0)
    writeln!(out, "    add.u32 {t1}, {t0}, {t1};").unwrap();
    writeln!(out, "    add.u32 {t1}, {t1}, {t3};").unwrap();
    // kstart = min(start_chunk * chunk_k, K), kend = min(end_chunk * chunk_k, K)
    if chunk_k == 1 {
        writeln!(out, "    min.u32 {kstart_reg}, {t0}, {k_reg};").unwrap();
        writeln!(out, "    min.u32 {kend_reg}, {t1}, {k_reg};").unwrap();
    } else if chunk_k.is_power_of_two() {
        let sh = chunk_k.trailing_zeros();
        writeln!(out, "    shl.b32 {t0}, {t0}, {sh};").unwrap();
        writeln!(out, "    shl.b32 {t1}, {t1}, {sh};").unwrap();
        writeln!(out, "    min.u32 {kstart_reg}, {t0}, {k_reg};").unwrap();
        writeln!(out, "    min.u32 {kend_reg}, {t1}, {k_reg};").unwrap();
    } else {
        writeln!(out, "    mul.lo.u32 {t0}, {t0}, {chunk_k};").unwrap();
        writeln!(out, "    mul.lo.u32 {t1}, {t1}, {chunk_k};").unwrap();
        writeln!(out, "    min.u32 {kstart_reg}, {t0}, {k_reg};").unwrap();
        writeln!(out, "    min.u32 {kend_reg}, {t1}, {k_reg};").unwrap();
    }
}

/// Deterministic PTX entry-point symbol name for [`SplitKReduceKernel`].
pub fn splitk_reduce_kernel_name(epilogue: EpilogueKind, target: TargetArch) -> String {
    format!(
        "splitk_reduce_{}_{}",
        epilogue.symbol_suffix(),
        target.ptx_target()
    )
}

/// Emits PTX `.version 7.8` source for the Pass-2 Split-K reduction + fused epilogue kernel.
///
/// Reduces `split_k` contiguous `[M, N]` FP32 partial slices per batch from `param_ws`
/// (layout `[batch, split_k, M, N]`), applies `epilogue`, and stores into `param_c` with
/// per-batch byte stride `param_bs_c`.
pub fn emit_splitk_reduce_ptx(epilogue: EpilogueKind, target: TargetArch) -> String {
    let kernel_name = splitk_reduce_kernel_name(epilogue, target);
    let has_bias = epilogue.has_bias();
    let out_elem_bytes = epilogue.output_elem_bytes() as u32;

    let mut out = String::with_capacity(4096);

    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64\n").unwrap();

    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 param_ws,").unwrap();
    writeln!(out, "    .param .u64 param_c,").unwrap();
    if has_bias {
        writeln!(out, "    .param .u64 param_bias,").unwrap();
    }
    writeln!(out, "    .param .u32 param_total_elems,").unwrap();
    writeln!(out, "    .param .u32 param_n,").unwrap();
    writeln!(out, "    .param .u32 param_split_k,").unwrap();
    writeln!(out, "    .param .u64 param_bs_c").unwrap();
    writeln!(out, ")").unwrap();
    writeln!(out, ".maxntid {SPLITK_REDUCE_THREADS}, 1, 1").unwrap();
    writeln!(out, "{{").unwrap();

    writeln!(out, "    .reg .pred %p0, %p_ep0;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_idx, %r_total, %r_n, %r_sk, %r_s, %r_bx, %r_tid, %r_bz, %r_col;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_ws, %rd_c, %rd_slice_bytes, %rd_tmp, %rd_addr;"
    )
    .unwrap();
    if has_bias {
        writeln!(out, "    .reg .u64 %rd_bias;").unwrap();
        writeln!(out, "    .reg .f32 %f_bias;").unwrap();
    }
    writeln!(
        out,
        "    .reg .f32 %f_acc, %f_val, %f_ep0, %f_ep1, %f_ep2;"
    )
    .unwrap();
    if matches!(epilogue, EpilogueKind::CastF16 | EpilogueKind::BiasCastF16) {
        writeln!(out, "    .reg .b16 %h_ep0;").unwrap();
    }
    if matches!(epilogue, EpilogueKind::CastI8 | EpilogueKind::BiasCastI8) {
        writeln!(out, "    .reg .s32 %r_ep0;").unwrap();
    }

    writeln!(out, "\n    mov.u32 %r_bx, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(
        out,
        "    mad.lo.u32 %r_idx, %r_bx, {SPLITK_REDUCE_THREADS}, %r_tid;"
    )
    .unwrap();
    writeln!(out, "    ld.param.u32 %r_total, [param_total_elems];").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_idx, %r_total;").unwrap();
    writeln!(out, "    @%p0 bra RED_EXIT;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_ws, [param_ws];").unwrap();
    writeln!(out, "    ld.param.u32 %r_sk, [param_split_k];").unwrap();
    writeln!(out, "    mov.u32 %r_bz, %ctaid.z;").unwrap();

    // rd_slice_bytes = total_elems * 4
    writeln!(out, "    cvt.u64.u32 %rd_slice_bytes, %r_total;").unwrap();
    writeln!(out, "    shl.b64 %rd_slice_bytes, %rd_slice_bytes, 2;").unwrap();

    // rd_ws += (bz * split_k) * rd_slice_bytes + idx * 4
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_bz, %r_sk;").unwrap();
    writeln!(
        out,
        "    mad.lo.u64 %rd_ws, %rd_tmp, %rd_slice_bytes, %rd_ws;"
    )
    .unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_idx;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp, %rd_tmp, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_ws, %rd_ws, %rd_tmp;").unwrap();

    writeln!(out, "    mov.f32 %f_acc, 0f00000000;").unwrap();
    writeln!(out, "    mov.u32 %r_s, 0;").unwrap();
    writeln!(out, "RED_LOOP:").unwrap();
    writeln!(out, "    ld.global.f32 %f_val, [%rd_ws];").unwrap();
    writeln!(out, "    add.rn.f32 %f_acc, %f_acc, %f_val;").unwrap();
    writeln!(out, "    add.u64 %rd_ws, %rd_ws, %rd_slice_bytes;").unwrap();
    writeln!(out, "    add.u32 %r_s, %r_s, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_s, %r_sk;").unwrap();
    writeln!(out, "    @%p0 bra RED_LOOP;").unwrap();

    if has_bias {
        writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
        writeln!(out, "    rem.u32 %r_col, %r_idx, %r_n;").unwrap();
        writeln!(out, "    ld.param.u64 %rd_bias, [param_bias];").unwrap();
        writeln!(out, "    mul.wide.u32 %rd_tmp, %r_col, 4;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_bias, %rd_tmp;").unwrap();
        writeln!(out, "    ld.global.nc.f32 %f_bias, [%rd_addr];").unwrap();
    }

    writeln!(out, "    ld.param.u64 %rd_c, [param_c];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [param_bs_c];").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_addr, %r_bz;").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_c, %rd_addr, %rd_tmp, %rd_c;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_idx;").unwrap();
    match out_elem_bytes {
        1 => {}
        2 => writeln!(out, "    shl.b64 %rd_tmp, %rd_tmp, 1;").unwrap(),
        4 => writeln!(out, "    shl.b64 %rd_tmp, %rd_tmp, 2;").unwrap(),
        other => writeln!(out, "    mul.lo.u64 %rd_tmp, %rd_tmp, {other};").unwrap(),
    }
    writeln!(out, "    add.u64 %rd_addr, %rd_c, %rd_tmp;").unwrap();

    emit_epilogue_store(
        &mut out,
        epilogue,
        "%f_acc",
        has_bias.then_some("%f_bias"),
        "%rd_addr",
    );

    writeln!(out, "RED_EXIT:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();

    out
}

/// Compiled Pass-2 Split-K reduction + fused epilogue kernel.
#[derive(Debug, Clone)]
pub(crate) struct SplitKReduceKernel {
    kernel: PtxKernel,
    epilogue: EpilogueKind,
}

impl SplitKReduceKernel {
    pub fn compile(ctx: &DeviceContext, epilogue: EpilogueKind, target: TargetArch) -> Result<Self> {
        let ptx = emit_splitk_reduce_ptx(epilogue, target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let name = splitk_reduce_kernel_name(epilogue, target);
        let kernel = module.kernel(&name)?;
        Ok(Self { kernel, epilogue })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        stream: &GpuStream,
        mut ptr_ws: u64,
        mut ptr_c: u64,
        mut ptr_bias: u64,
        batch: u32,
        m: u32,
        n: u32,
        mut split_k: u32,
        mut batch_stride_c_bytes: u64,
    ) -> Result<()> {
        let total_elems_u64 = u64::from(m) * u64::from(n);
        let mut total_elems = u32::try_from(total_elems_u64).map_err(|_| {
            CodegenError::InvalidLaunch(format!(
                "splitk_reduce M*N ({total_elems_u64}) exceeds u32::MAX"
            ))
        })?;
        let mut n_val = n;
        let grid = [total_elems.div_ceil(SPLITK_REDUCE_THREADS), 1, batch];
        let block = [SPLITK_REDUCE_THREADS, 1, 1];

        if self.epilogue.has_bias() {
            let mut params: [*mut c_void; 7] = [
                (&mut ptr_ws as *mut u64).cast(),
                (&mut ptr_c as *mut u64).cast(),
                (&mut ptr_bias as *mut u64).cast(),
                (&mut total_elems as *mut u32).cast(),
                (&mut n_val as *mut u32).cast(),
                (&mut split_k as *mut u32).cast(),
                (&mut batch_stride_c_bytes as *mut u64).cast(),
            ];
            unsafe {
                self.kernel.launch(stream, grid, block, 0, &mut params)?;
            }
        } else {
            let mut params: [*mut c_void; 6] = [
                (&mut ptr_ws as *mut u64).cast(),
                (&mut ptr_c as *mut u64).cast(),
                (&mut total_elems as *mut u32).cast(),
                (&mut n_val as *mut u32).cast(),
                (&mut split_k as *mut u32).cast(),
                (&mut batch_stride_c_bytes as *mut u64).cast(),
            ];
            unsafe {
                self.kernel.launch(stream, grid, block, 0, &mut params)?;
            }
        }
        Ok(())
    }
}

/// Host-side Hybrid Data-Parallel + Persistent Stream-K work partitioning plan for a single launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StreamKPlan {
    /// Number of leading full-wave output tiles executed Data-Parallel in lockstep inside the
    /// persistent Stream-K kernel (0 atomics, full L2 super-tile reuse). Always a multiple of
    /// `num_ctas`, or `0` when `total_tiles < max_ctas` or when DP tiles ran in a separate Launch 1.
    pub dp_tiles: u32,
    /// Linear swizzled `tile_id` offset where Stream-K tail tiles start (`== dp_tiles` in 1-launch
    /// Hybrid Stream-K; `== skipped_dp_tiles` while `dp_tiles == 0` in 2-launch Split-DP+Tail-Stream-K).
    pub tile_offset: u32,
    /// Number of K-chunks per output tile (`ceil(K / chunk_k)`).
    pub k_chunks: u32,
    /// Total Stream-K tail work units (`sk_tiles * k_chunks`).
    pub sk_total_work: u32,
    /// Persistent CTA count launched on `grid.x`.
    pub num_ctas: u32,
    /// True if at least one CTA boundary falls strictly inside a Stream-K tail tile, requiring
    /// [`StreamKZeroSplitsKernel`] before the Stream-K GEMM launch.
    pub has_split_tiles: bool,
}

impl StreamKPlan {
    /// Computes the Hybrid DP + Stream-K launch plan for `(m, n, k)` with tile `(bm, bn)`,
    /// K-chunk granularity `chunk_k`, `sm_count` SMs, and `ctas_per_sm` resident persistent CTAs/SM.
    /// Returns `None` if `k == 0` or `sk_total_work` overflows `u32`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        m: u32,
        n: u32,
        k: u32,
        bm: u32,
        bn: u32,
        chunk_k: u32,
        sm_count: u32,
        ctas_per_sm: u32,
    ) -> Option<Self> {
        if m == 0 || n == 0 || k == 0 || bm == 0 || bn == 0 || chunk_k == 0 {
            return None;
        }
        let grid_m = m.div_ceil(bm);
        let grid_n = n.div_ceil(bn);
        let total_tiles = u32::try_from(u64::from(grid_m) * u64::from(grid_n)).ok()?;
        let k_chunks = k.div_ceil(chunk_k);
        let max_ctas = sm_count.max(1).saturating_mul(ctas_per_sm.max(1));

        let (dp_tiles, sk_tiles, num_ctas) = if total_tiles >= max_ctas {
            let dp = (total_tiles / max_ctas) * max_ctas;
            (dp, total_tiles - dp, max_ctas)
        } else {
            let sk_work_u64 = u64::from(total_tiles) * u64::from(k_chunks);
            let sk_work = u32::try_from(sk_work_u64).ok()?;
            (0, total_tiles, max_ctas.min(sk_work))
        };

        let sk_total_work = u32::try_from(u64::from(sk_tiles) * u64::from(k_chunks)).ok()?;
        let has_split_tiles = if sk_total_work == 0 || num_ctas <= 1 || k_chunks <= 1 {
            false
        } else {
            let base = sk_total_work / num_ctas;
            let rem = sk_total_work % num_ctas;
            !(rem == 0 && base.is_multiple_of(k_chunks))
        };

        Some(Self {
            dp_tiles,
            tile_offset: dp_tiles,
            k_chunks,
            sk_total_work,
            num_ctas,
            has_split_tiles,
        })
    }

    /// Computes a 2-launch Split-DP + Tail-Stream-K plan:
    /// - Launch 1 executes the first `dp_tiles = (total_tiles / max_ctas) * max_ctas` tiles via
    ///   non-persistent 1D-swizzled DP (`grid = [dp_tiles, 1, batch]`).
    /// - Launch 2 executes ONLY the remaining `tail_tiles = total_tiles - dp_tiles` tiles via
    ///   Stream-K (`dp_tiles = 0`, `tile_offset = dp_tiles`, `sk_total_work = tail_tiles * k_chunks`).
    ///
    /// Returns `Some((launch1_dp_tiles, launch2_plan))` (where `launch2_plan.sk_total_work == 0`
    /// if `tail_tiles == 0`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn compute_split_dp_tail(
        m: u32,
        n: u32,
        k: u32,
        bm: u32,
        bn: u32,
        chunk_k: u32,
        sm_count: u32,
        ctas_per_sm: u32,
    ) -> Option<(u32, Self)> {
        if m == 0 || n == 0 || k == 0 || bm == 0 || bn == 0 || chunk_k == 0 {
            return None;
        }
        let grid_m = m.div_ceil(bm);
        let grid_n = n.div_ceil(bn);
        let total_tiles = u32::try_from(u64::from(grid_m) * u64::from(grid_n)).ok()?;
        let k_chunks = k.div_ceil(chunk_k);
        let max_ctas = sm_count.max(1).saturating_mul(ctas_per_sm.max(1));

        let launch1_dp_tiles = (total_tiles / max_ctas) * max_ctas;
        let tail_tiles = total_tiles - launch1_dp_tiles;
        let sk_total_work = u32::try_from(u64::from(tail_tiles) * u64::from(k_chunks)).ok()?;
        let num_ctas = if sk_total_work == 0 {
            0
        } else {
            max_ctas.min(sk_total_work)
        };
        let has_split_tiles = if sk_total_work == 0 || num_ctas <= 1 || k_chunks <= 1 {
            false
        } else {
            let base = sk_total_work / num_ctas;
            let rem = sk_total_work % num_ctas;
            !(rem == 0 && base.is_multiple_of(k_chunks))
        };

        Some((
            launch1_dp_tiles,
            Self {
                dp_tiles: 0,
                tile_offset: launch1_dp_tiles,
                k_chunks,
                sk_total_work,
                num_ctas,
                has_split_tiles,
            },
        ))
    }
}

/// Emits PTX to compute persistent CTA `cid`'s contiguous work range `[work_start, work_end)`
/// partitioning `0..total_work` evenly across `num_ctas` CTAs (within `<= 1` work unit).
///
/// Uses scratch registers `t_base`, `t_rem`, `t_tmp`, and predicate `pred`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_streamk_cta_range(
    out: &mut String,
    cid_reg: &str,
    num_ctas_reg: &str,
    total_work_reg: &str,
    work_start_reg: &str,
    work_end_reg: &str,
    t_base: &str,
    t_rem: &str,
    t_tmp: &str,
    pred: &str,
) {
    writeln!(out, "    div.u32 {t_base}, {total_work_reg}, {num_ctas_reg};").unwrap();
    writeln!(out, "    rem.u32 {t_rem}, {total_work_reg}, {num_ctas_reg};").unwrap();
    writeln!(out, "    min.u32 {t_tmp}, {cid_reg}, {t_rem};").unwrap();
    writeln!(
        out,
        "    mad.lo.u32 {work_start_reg}, {cid_reg}, {t_base}, {t_tmp};"
    )
    .unwrap();
    writeln!(out, "    setp.lt.u32 {pred}, {cid_reg}, {t_rem};").unwrap();
    writeln!(out, "    selp.u32 {t_tmp}, 1, 0, {pred};").unwrap();
    writeln!(out, "    add.u32 {work_end_reg}, {work_start_reg}, {t_base};").unwrap();
    writeln!(out, "    add.u32 {work_end_reg}, {work_end_reg}, {t_tmp};").unwrap();
}

/// Emits 2D L2 snake swizzle (`GROUP_M = 8`) mapping linear `tile_id` (`0..grid_m*grid_n`) to
/// tile base coordinates `(%r_bm, %r_bn)` given `grid_n` (`grid_n_reg`) and `grid_m` (`grid_m_reg`).
///
/// Clobbers `t_a`, `t_b`, `t_c`, `t_d`, `cta_m_reg`, `cta_n_reg`, and `pred`.
/// `tile_id_reg` may alias `t_a`..`t_d` as long as `grid_n_reg` and `grid_m_reg` are distinct from
/// `t_a..t_d`, `cta_m_reg`, `cta_n_reg`, `bm_reg`, `bn_reg`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tile_id_swizzle(
    out: &mut String,
    tile_id_reg: &str,
    grid_n_reg: &str,
    grid_m_reg: &str,
    bm: u32,
    bn: u32,
    bm_reg: &str,
    bn_reg: &str,
    cta_m_reg: &str,
    cta_n_reg: &str,
    t_a: &str,
    t_b: &str,
    t_c: &str,
    t_d: &str,
    pred: &str,
) {
    let grp_shift = STREAMK_SWIZZLE_GROUP_M.trailing_zeros();
    // t_a = num_pid_in_group = GROUP_M * grid_n
    writeln!(out, "    shl.b32 {t_a}, {grid_n_reg}, {grp_shift};").unwrap();
    // t_b = group_id = tile_id / num_pid_in_group
    writeln!(out, "    div.u32 {t_b}, {tile_id_reg}, {t_a};").unwrap();
    // t_c = rem_in_group = tile_id % num_pid_in_group
    writeln!(out, "    rem.u32 {t_c}, {tile_id_reg}, {t_a};").unwrap();
    // t_d = first_pid_m = group_id * GROUP_M
    writeln!(out, "    shl.b32 {t_d}, {t_b}, {grp_shift};").unwrap();
    // t_a = group_size_m = min(grid_m - first_pid_m, GROUP_M)
    writeln!(out, "    sub.u32 {t_a}, {grid_m_reg}, {t_d};").unwrap();
    writeln!(
        out,
        "    min.u32 {t_a}, {t_a}, {STREAMK_SWIZZLE_GROUP_M};"
    )
    .unwrap();
    // cta_m = first_pid_m + (rem_in_group % group_size_m)
    writeln!(out, "    rem.u32 {cta_m_reg}, {t_c}, {t_a};").unwrap();
    writeln!(out, "    add.u32 {cta_m_reg}, {t_d}, {cta_m_reg};").unwrap();
    // cta_n = rem_in_group / group_size_m
    writeln!(out, "    div.u32 {cta_n_reg}, {t_c}, {t_a};").unwrap();
    // Serpentine flip on odd group_id
    writeln!(out, "    and.b32 {t_b}, {t_b}, 1;").unwrap();
    writeln!(out, "    setp.ne.u32 {pred}, {t_b}, 0;").unwrap();
    writeln!(out, "    sub.u32 {t_d}, {grid_n_reg}, 1;").unwrap();
    writeln!(out, "    sub.u32 {t_d}, {t_d}, {cta_n_reg};").unwrap();
    writeln!(
        out,
        "    selp.u32 {cta_n_reg}, {t_d}, {cta_n_reg}, {pred};"
    )
    .unwrap();
    writeln!(out, "    mul.lo.u32 {bm_reg}, {cta_m_reg}, {bm};").unwrap();
    writeln!(out, "    mul.lo.u32 {bn_reg}, {cta_n_reg}, {bn};").unwrap();
}

/// Emits the Hybrid DP + Persistent Stream-K entry setup and `SK_TILE_LOOP` scheduler header
/// using the `+64 B` SMEM tail at `smem + smem_tail_off` (zero extra live registers inside `FAST_K_LOOP`):
/// - `[tail + 0]`:  `work_idx` (owned & updated exclusively by `tid == 0`, in `0..sk_total_work`)
/// - `[tail + 4]`:  `work_end` (owned exclusively by `tid == 0`)
/// - `[tail + 8]`:  `tile_state` (`0` = split tile / atomic add, `1` = full tile / direct store, `2` = done)
/// - `[tail + 12]`: `bm` (swizzled tile row base)
/// - `[tail + 16]`: `bn` (swizzled tile col base)
/// - `[tail + 20]`: `kstart`
/// - `[tail + 24]`: `kend`
/// - `[tail + 28]`: `dp_tile_idx` (owned & updated exclusively by `tid == 0`)
///
/// Expects standard kernel register names (`%r_tid`, `%r_t0..5`, `%r_m`, `%r_n`, `%r_k`, `%r_bx`,
/// `%r_by`, `%r_bm`, `%r_bn`, `%r_kstart`, `%r_kend`, `%p0`) and params (`param_m`, `param_n`,
/// `param_k`, `param_dp_tiles`, `param_k_chunks`, `param_total_work`).
pub(crate) fn emit_streamk_loop_header(
    out: &mut String,
    bm: u32,
    bn: u32,
    chunk_k: u32,
    acc_count: u32,
    smem_tail_off: u32,
) {
    let off_widx = smem_tail_off;
    let off_wend = smem_tail_off + 4;
    let off_state = smem_tail_off + 8;
    let off_bm = smem_tail_off + 12;
    let off_bn = smem_tail_off + 16;
    let off_ks = smem_tail_off + 20;
    let off_ke = smem_tail_off + 24;
    let off_dp = smem_tail_off + 28;

    writeln!(out, "\n    // === Hybrid DP + Stream-K CTA range init (tid 0 -> SMEM tail) ===").unwrap();
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    setp.ne.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @%p0 bra SK_TILE_LOOP;").unwrap();
    writeln!(out, "    mov.u32 %r_t0, %ctaid.x;").unwrap();
    writeln!(out, "    st.shared.u32 [smem + {off_dp}], %r_t0;").unwrap();
    writeln!(out, "    mov.u32 %r_t1, %nctaid.x;").unwrap();
    writeln!(out, "    ld.param.u32 %r_t2, [param_total_work];").unwrap();
    emit_streamk_cta_range(
        out,
        "%r_t0",
        "%r_t1",
        "%r_t2",
        "%r_kstart",
        "%r_kend",
        "%r_t3",
        "%r_t4",
        "%r_t5",
        "%p0",
    );
    writeln!(out, "    st.shared.u32 [smem + {off_widx}], %r_kstart;").unwrap();
    writeln!(out, "    st.shared.u32 [smem + {off_wend}], %r_kend;").unwrap();

    writeln!(out, "\nSK_TILE_LOOP:").unwrap();
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    setp.ne.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @%p0 bra SK_SCHED_SYNC;").unwrap();

    // Phase 1: Data-Parallel full waves (lockstep L2 super-tile sharing, 0 atomics)
    writeln!(out, "    ld.shared.u32 %r_t0, [smem + {off_dp}];").unwrap();
    writeln!(out, "    ld.param.u32 %r_t1, [param_dp_tiles];").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_t0, %r_t1;").unwrap();
    writeln!(out, "    @!%p0 bra SK_SCHED_STREAMK;").unwrap();
    writeln!(out, "    mov.u32 %r_t2, %r_t0;").unwrap(); // tile_id = dp_tile_idx
    writeln!(out, "    mov.u32 %r_t3, %nctaid.x;").unwrap();
    writeln!(out, "    add.u32 %r_t0, %r_t0, %r_t3;").unwrap();
    writeln!(out, "    st.shared.u32 [smem + {off_dp}], %r_t0;").unwrap();
    writeln!(out, "    mov.u32 %r_t4, 1;").unwrap(); // is_full_tile = 1
    writeln!(out, "    st.shared.u32 [smem + {off_state}], %r_t4;").unwrap();
    writeln!(out, "    mov.u32 %r_kstart, 0;").unwrap();
    writeln!(out, "    ld.param.u32 %r_kend, [param_k];").unwrap();
    writeln!(out, "    st.shared.u32 [smem + {off_ks}], %r_kstart;").unwrap();
    writeln!(out, "    st.shared.u32 [smem + {off_ke}], %r_kend;").unwrap();
    writeln!(out, "    bra SK_SCHED_SWIZZLE;").unwrap();

    // Phase 2: Stream-K tail tiles (dp_tiles .. total_tiles)
    writeln!(out, "SK_SCHED_STREAMK:").unwrap();
    writeln!(out, "    ld.shared.u32 %r_t0, [smem + {off_widx}];").unwrap();
    writeln!(out, "    ld.shared.u32 %r_t1, [smem + {off_wend}];").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_t0, %r_t1;").unwrap();
    writeln!(out, "    @!%p0 bra SK_SCHED_NEXT;").unwrap();
    writeln!(out, "    mov.u32 %r_t2, 2;").unwrap();
    writeln!(out, "    st.shared.u32 [smem + {off_state}], %r_t2;").unwrap();
    writeln!(out, "    bra SK_SCHED_SYNC;").unwrap();

    writeln!(out, "SK_SCHED_NEXT:").unwrap();
    writeln!(out, "    ld.param.u32 %r_k, [param_k_chunks];").unwrap();
    // local_tile_id = work_idx / k_chunks, c_start = work_idx % k_chunks
    writeln!(out, "    div.u32 %r_t2, %r_t0, %r_k;").unwrap();
    writeln!(out, "    rem.u32 %r_t3, %r_t0, %r_k;").unwrap();
    // tile_work_end = (work_idx - c_start) + k_chunks
    writeln!(out, "    sub.u32 %r_t4, %r_t0, %r_t3;").unwrap();
    writeln!(out, "    add.u32 %r_t4, %r_t4, %r_k;").unwrap();
    // next_work_idx = min(work_end, tile_work_end)
    writeln!(out, "    min.u32 %r_t5, %r_t1, %r_t4;").unwrap();
    // is_full_tile = (c_start == 0) && (work_end >= tile_work_end)
    writeln!(out, "    setp.eq.u32 %p0, %r_t3, 0;").unwrap();
    writeln!(out, "    setp.ge.and.u32 %p0, %r_t1, %r_t4, %p0;").unwrap();
    writeln!(out, "    selp.u32 %r_t4, 1, 0, %p0;").unwrap();
    // c_end = c_start + (next_work_idx - work_idx)
    writeln!(out, "    sub.u32 %r_t0, %r_t5, %r_t0;").unwrap();
    writeln!(out, "    add.u32 %r_t0, %r_t3, %r_t0;").unwrap();
    // Store next_work_idx & tile_state
    writeln!(out, "    st.shared.u32 [smem + {off_widx}], %r_t5;").unwrap();
    writeln!(out, "    st.shared.u32 [smem + {off_state}], %r_t4;").unwrap();

    // kstart = min(c_start * chunk_k, K), kend = min(c_end * chunk_k, K)
    writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
    if chunk_k == 1 {
        writeln!(out, "    min.u32 %r_kstart, %r_t3, %r_k;").unwrap();
        writeln!(out, "    min.u32 %r_kend, %r_t0, %r_k;").unwrap();
    } else if chunk_k.is_power_of_two() {
        let sh = chunk_k.trailing_zeros();
        writeln!(out, "    shl.b32 %r_t3, %r_t3, {sh};").unwrap();
        writeln!(out, "    shl.b32 %r_t0, %r_t0, {sh};").unwrap();
        writeln!(out, "    min.u32 %r_kstart, %r_t3, %r_k;").unwrap();
        writeln!(out, "    min.u32 %r_kend, %r_t0, %r_k;").unwrap();
    } else {
        writeln!(out, "    mul.lo.u32 %r_t3, %r_t3, {chunk_k};").unwrap();
        writeln!(out, "    mul.lo.u32 %r_t0, %r_t0, {chunk_k};").unwrap();
        writeln!(out, "    min.u32 %r_kstart, %r_t3, %r_k;").unwrap();
        writeln!(out, "    min.u32 %r_kend, %r_t0, %r_k;").unwrap();
    }
    writeln!(out, "    st.shared.u32 [smem + {off_ks}], %r_kstart;").unwrap();
    writeln!(out, "    st.shared.u32 [smem + {off_ke}], %r_kend;").unwrap();
    writeln!(out, "    ld.param.u32 %r_t1, [param_tile_offset];").unwrap();
    writeln!(out, "    add.u32 %r_t2, %r_t2, %r_t1;").unwrap(); // tile_id = tile_offset + local_tile_id

    writeln!(out, "SK_SCHED_SWIZZLE:").unwrap();
    // Map tile_id (%r_t2) -> (bm, bn) via 2D L2 snake swizzle (GROUP_M = 8)
    writeln!(out, "    ld.param.u32 %r_m, [param_m];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    writeln!(out, "    add.u32 %r_m, %r_m, {};", bm - 1).unwrap();
    if bm.is_power_of_two() {
        writeln!(out, "    shr.u32 %r_m, %r_m, {};", bm.trailing_zeros()).unwrap();
    } else {
        writeln!(out, "    div.u32 %r_m, %r_m, {bm};").unwrap();
    }
    writeln!(out, "    add.u32 %r_n, %r_n, {};", bn - 1).unwrap();
    if bn.is_power_of_two() {
        writeln!(out, "    shr.u32 %r_n, %r_n, {};", bn.trailing_zeros()).unwrap();
    } else {
        writeln!(out, "    div.u32 %r_n, %r_n, {bn};").unwrap();
    }
    emit_tile_id_swizzle(
        out,
        "%r_t2",
        "%r_n",
        "%r_m",
        bm,
        bn,
        "%r_bm",
        "%r_bn",
        "%r_by",
        "%r_bx",
        "%r_t3",
        "%r_t4",
        "%r_t5",
        "%r_t0",
        "%p0",
    );
    writeln!(out, "    st.shared.u32 [smem + {off_bm}], %r_bm;").unwrap();
    writeln!(out, "    st.shared.u32 [smem + {off_bn}], %r_bn;").unwrap();

    writeln!(out, "SK_SCHED_SYNC:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    ld.shared.u32 %r_t0, [smem + {off_state}];").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_t0, 2;").unwrap();
    writeln!(out, "    @%p0 bra SK_EARLY_RET;").unwrap();

    // Re-zero accumulators for this tile iteration (breaks live range across persistent loop!)
    for idx in 0..acc_count {
        writeln!(out, "    mov.f32 %fc{idx}, 0f00000000;").unwrap();
    }
    writeln!(out, "    ld.param.u32 %r_k, [param_k];").unwrap();
    writeln!(out, "    ld.shared.u32 %r_kstart, [smem + {off_ks}];").unwrap();
    writeln!(out, "    ld.shared.u32 %r_kend, [smem + {off_ke}];").unwrap();
}

/// Deterministic PTX entry-point symbol name for [`StreamKZeroSplitsKernel`].
pub fn streamk_zero_splits_kernel_name(bm: u32, bn: u32, target: TargetArch) -> String {
    format!("streamk_zero_splits_{bm}x{bn}_{}", target.ptx_target())
}

/// Emits PTX `.version 7.8` source for the tiny Stream-K split-tile zeroing kernel.
///
/// Launched with `grid = [num_ctas - 1, 1, batch]`, `block = [256, 1, 1]`. Each CTA `cid`
/// inspects boundary `b = work_end(cid)`. Iff `b % k_chunks != 0` AND `work_start(cid) <= t * k_chunks`
/// (where `t = b / k_chunks`), CTA `cid` is the unique owner of split tile `t` and zero-fills
/// only the in-bounds `(row < M, col < N)` elements of tile `t` in `C` using 128B-coalesced warp
/// stores. Full tiles are never touched, and OOB / inter-batch gap canaries are strictly preserved.
pub fn emit_streamk_zero_splits_ptx(bm: u32, bn: u32, target: TargetArch) -> String {
    debug_assert!(bm.is_multiple_of(8) && (bn.is_multiple_of(32) || bn == 16));
    let kernel_name = streamk_zero_splits_kernel_name(bm, bn, target);
    let row_iters = bm / 8;
    let col_iters = bn.div_ceil(32);

    let mut out = String::with_capacity(4096);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64\n").unwrap();

    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 param_c,").unwrap();
    writeln!(out, "    .param .u32 param_m,").unwrap();
    writeln!(out, "    .param .u32 param_n,").unwrap();
    writeln!(out, "    .param .u64 param_bs_c,").unwrap();
    writeln!(out, "    .param .u32 param_dp_tiles,").unwrap();
    writeln!(out, "    .param .u32 param_num_ctas,").unwrap();
    writeln!(out, "    .param .u32 param_k_chunks,").unwrap();
    writeln!(out, "    .param .u32 param_total_work").unwrap();
    writeln!(out, ")").unwrap();
    writeln!(out, ".maxntid {STREAMK_ZERO_THREADS}, 1, 1").unwrap();
    writeln!(out, "{{").unwrap();

    writeln!(out, "    .reg .pred %p0, %p1;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_cid, %r_nctas, %r_tw, %r_kc, %r_ws, %r_we, %r_tid, %r_warp, %r_lane;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_m, %r_n, %r_gm, %r_gn, %r_bm, %r_bn, %r_row, %r_col, %r_r;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_t0, %r_t1, %r_t2, %r_t3, %r_t4, %r_t5, %r_by, %r_bx;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_c, %rd_bs, %rd_bz, %rd_row_base, %rd_tmp, %rd_addr;"
    )
    .unwrap();
    writeln!(out, "    .reg .f32 %f_zero;").unwrap();

    writeln!(out, "\n    mov.u32 %r_cid, %ctaid.x;").unwrap();
    writeln!(out, "    ld.param.u32 %r_nctas, [param_num_ctas];").unwrap();
    writeln!(out, "    ld.param.u32 %r_tw, [param_total_work];").unwrap();
    writeln!(out, "    ld.param.u32 %r_kc, [param_k_chunks];").unwrap();
    emit_streamk_cta_range(
        &mut out,
        "%r_cid",
        "%r_nctas",
        "%r_tw",
        "%r_ws",
        "%r_we",
        "%r_t0",
        "%r_t1",
        "%r_t2",
        "%p0",
    );
    // Split check: boundary = %r_we; split iff (boundary % k_chunks != 0) && (work_start <= tile_id * k_chunks)
    writeln!(out, "    rem.u32 %r_t0, %r_we, %r_kc;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_t0, 0;").unwrap();
    writeln!(out, "    @%p0 bra ZERO_EXIT;").unwrap();
    writeln!(out, "    div.u32 %r_t1, %r_we, %r_kc;").unwrap(); // local_tile_id
    writeln!(out, "    sub.u32 %r_t2, %r_we, %r_t0;").unwrap(); // local_tile_id * k_chunks
    writeln!(out, "    setp.gt.u32 %p0, %r_ws, %r_t2;").unwrap();
    writeln!(out, "    @%p0 bra ZERO_EXIT;").unwrap();
    writeln!(out, "    ld.param.u32 %r_t0, [param_dp_tiles];").unwrap();
    writeln!(out, "    add.u32 %r_t1, %r_t1, %r_t0;").unwrap(); // tile_id = dp_tiles + local_tile_id

    writeln!(out, "    ld.param.u32 %r_m, [param_m];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [param_n];").unwrap();
    writeln!(out, "    add.u32 %r_gm, %r_m, {};", bm - 1).unwrap();
    if bm.is_power_of_two() {
        writeln!(out, "    shr.u32 %r_gm, %r_gm, {};", bm.trailing_zeros()).unwrap();
    } else {
        writeln!(out, "    div.u32 %r_gm, %r_gm, {bm};").unwrap();
    }
    writeln!(out, "    add.u32 %r_gn, %r_n, {};", bn - 1).unwrap();
    if bn.is_power_of_two() {
        writeln!(out, "    shr.u32 %r_gn, %r_gn, {};", bn.trailing_zeros()).unwrap();
    } else {
        writeln!(out, "    div.u32 %r_gn, %r_gn, {bn};").unwrap();
    }
    emit_tile_id_swizzle(
        &mut out, "%r_t1", "%r_gn", "%r_gm", bm, bn, "%r_bm", "%r_bn", "%r_by", "%r_bx", "%r_t2",
        "%r_t3", "%r_t4", "%r_t5", "%p0",
    );

    writeln!(out, "    ld.param.u64 %rd_c, [param_c];").unwrap();
    writeln!(out, "    mov.u32 %r_t0, %ctaid.z;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_bz, %r_t0;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_bs, [param_bs_c];").unwrap();
    writeln!(out, "    mad.lo.u64 %rd_c, %rd_bz, %rd_bs, %rd_c;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    add.u32 %r_row, %r_bm, %r_warp;").unwrap();
    writeln!(out, "    add.u32 %r_col, %r_bn, %r_lane;").unwrap();

    writeln!(out, "    mov.f32 %f_zero, 0f00000000;").unwrap();
    writeln!(out, "    mov.u32 %r_r, 0;").unwrap();
    writeln!(out, "ZERO_ROW_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_row, %r_m;").unwrap();
    writeln!(out, "    @%p0 bra ZERO_EXIT;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_row, %r_n;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp, %rd_tmp, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_row_base, %rd_c, %rd_tmp;").unwrap();
    for c in 0..col_iters {
        let col_off = c * 32;
        if col_off == 0 {
            writeln!(out, "    mov.u32 %r_t0, %r_col;").unwrap();
        } else {
            writeln!(out, "    add.u32 %r_t0, %r_col, {col_off};").unwrap();
        }
        writeln!(out, "    setp.lt.u32 %p1, %r_t0, %r_n;").unwrap();
        if bn < 32 {
            writeln!(out, "    setp.lt.and.u32 %p1, %r_lane, {bn}, %p1;").unwrap();
        }
        writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_t0;").unwrap();
        writeln!(out, "    shl.b64 %rd_tmp, %rd_tmp, 2;").unwrap();
        writeln!(out, "    add.u64 %rd_addr, %rd_row_base, %rd_tmp;").unwrap();
        writeln!(out, "    @%p1 st.global.f32 [%rd_addr], %f_zero;").unwrap();
    }
    writeln!(out, "    add.u32 %r_row, %r_row, 8;").unwrap();
    writeln!(out, "    add.u32 %r_r, %r_r, 1;").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_r, {row_iters};").unwrap();
    writeln!(out, "    @%p0 bra ZERO_ROW_LOOP;").unwrap();

    writeln!(out, "ZERO_EXIT:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled Stream-K split-tile zeroing kernel.
#[derive(Debug, Clone)]
pub(crate) struct StreamKZeroSplitsKernel {
    kernel: PtxKernel,
}

impl StreamKZeroSplitsKernel {
    pub fn compile(ctx: &DeviceContext, bm: u32, bn: u32, target: TargetArch) -> Result<Self> {
        let ptx = emit_streamk_zero_splits_ptx(bm, bn, target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let name = streamk_zero_splits_kernel_name(bm, bn, target);
        let kernel = module.kernel(&name)?;
        Ok(Self { kernel })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        stream: &GpuStream,
        mut ptr_c: u64,
        mut m: u32,
        mut n: u32,
        batch: u32,
        mut batch_stride_c_bytes: u64,
        plan: StreamKPlan,
    ) -> Result<()> {
        if !plan.has_split_tiles || plan.num_ctas <= 1 {
            return Ok(());
        }
        let mut dp_tiles = plan.tile_offset;
        let mut num_ctas = plan.num_ctas;
        let mut k_chunks = plan.k_chunks;
        let mut total_work = plan.sk_total_work;
        let grid = [plan.num_ctas - 1, 1, batch];
        let block = [STREAMK_ZERO_THREADS, 1, 1];
        let mut params: [*mut c_void; 8] = [
            (&mut ptr_c as *mut u64).cast(),
            (&mut m as *mut u32).cast(),
            (&mut n as *mut u32).cast(),
            (&mut batch_stride_c_bytes as *mut u64).cast(),
            (&mut dp_tiles as *mut u32).cast(),
            (&mut num_ctas as *mut u32).cast(),
            (&mut k_chunks as *mut u32).cast(),
            (&mut total_work as *mut u32).cast(),
        ];
        unsafe {
            self.kernel.launch(stream, grid, block, 0, &mut params)?;
        }
        Ok(())
    }
}
