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
