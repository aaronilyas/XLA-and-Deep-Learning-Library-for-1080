//! Warp-shuffle reduction, normalization, softmax, and 1-pass online cross-entropy PTX kernels
//! targeting NVIDIA Pascal (`sm_61`, GTX 1080) and Maxwell (`sm_52`).
//!
//! All kernels use `256` threads/block (8 warps), `shfl.sync.down.b32` (`0xffffffff`),
//! `<= 128 B` shared memory for inter-warp reduction, `<= 64` registers (`>= 50%` occupancy),
//! and `0` local spills / `0` stack.
//!
//! Kernels provided:
//! - [`RmsNormKernel`]: single-pass register-cached fast path (`row_len <= 4096 && row_len % 4 == 0`)
//!   and streaming fallback, optional residual add prologue, affine weight (`ld.global.nc.v4.f32`),
//!   and fused `Cast`/`BoundaryExport` epilogue.
//! - [`SoftmaxKernel`]: single-pass register-cached fast path + 2-pass NaN-safe `-inf` online
//!   `(m, l)` streaming fallback; optional fused elementwise prologue & `Cast`/`BoundaryExport`.
//! - [`CrossEntropyKernel`]: true 1-pass shift-invariant online `(m, l, T, S)` streaming kernel
//!   computing `ln(l) * T - S` with zero `[rows, vocab]` VRAM allocation and `-inf`/`t==0` safety.
//! - [`LogSoftmaxKernel`]: single-pass register-cached fast path + 2-pass online streaming fallback.
//! - [`GeneralReductionKernel`]: `Sum` / `MaxReduce` with fused prologue & epilogue supporting
//!   both inner-contiguous `v4` warp-shuffle CTA path and arbitrary/non-inner axes.

use std::ffi::c_void;
use std::fmt::Write;

use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, VramArena};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::elementwise::{
    emit_byte_addr_from_u32, emit_coord_decomp, emit_load_scalar_f32, emit_load_v4_f32,
    emit_scalar_op, emit_store_epilogue_scalar, emit_store_epilogue_v4, emit_strided_elem_offset,
    f32_hex, fixed_elem_bytes, is_scalar_broadcast,
};
use crate::error::{CodegenError, Result};
use crate::fusion::{
    CrossEntropyStage, ExternalInput, GeneralReductionStage, LogSoftmaxStage, ReduceKind,
    RmsNormStage, ScalarDag, SoftmaxStage,
};

/// Threads per block for all warp-shuffle reduction kernels (8 warps).
pub const REDUCTION_THREADS: u32 = 256;
const WARPS_PER_BLOCK: u32 = REDUCTION_THREADS / 32; // 8

/// Maximum row length routed to single-pass register-cached fast path (`4 * 4 = 16` floats/thread).
const REG_CACHE_MAX_ROW_LEN: usize = 4096;

// ============================================================================
// Shared Warp-Shuffle & Online Merge PTX Helpers
// ============================================================================

/// Emit CTA-wide `Sum` or `Max` reduction across 256 threads (8 warps) using `32 B` SMEM.
///
/// Assumes registers `%r_lane`, `%r_warp`, `%r_shfl`, `%r_smem`, `%r_soff`, `%f_peer`, `%p_red0`,
/// `%p_red1` are declared and `smem` is `.shared .align 16 .b8 smem[>=32]`.
/// If `broadcast == true`, all 256 threads leave with the final reduced scalar in `val_reg`.
/// Otherwise, thread 0 holds the final result in `val_reg`.
fn emit_cta_reduce_scalar(
    out: &mut String,
    kind: ReduceKind,
    val_reg: &str,
    label_prefix: &str,
    broadcast: bool,
) {
    let emit_combine = |o: &mut String, dst: &str, peer: &str| match kind {
        ReduceKind::Sum => {
            writeln!(o, "    add.rn.f32 {dst}, {dst}, {peer};").unwrap();
        }
        ReduceKind::Max => {
            writeln!(o, "    setp.nan.f32 %p_red1, {dst}, {peer};").unwrap();
            writeln!(o, "    max.f32 {dst}, {dst}, {peer};").unwrap();
            writeln!(o, "    selp.f32 {dst}, 0f7FC00000, {dst}, %p_red1;").unwrap();
        }
    };

    // 1. Intra-warp shuffle reduction
    for delta in [16u32, 8, 4, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, {val_reg};").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_peer, %r_shfl;").unwrap();
        emit_combine(out, val_reg, "%f_peer");
    }

    // 2. Warp leader stores into smem[warp * 4]
    writeln!(out, "    setp.eq.u32 %p_red0, %r_lane, 0;").unwrap();
    writeln!(out, "    @!%p_red0 bra {label_prefix}_SKIP_ST;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_warp, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff], {val_reg};").unwrap();
    writeln!(out, "{label_prefix}_SKIP_ST:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    // 3. Warp 0 reduces the 8 warp partials
    writeln!(out, "    setp.ne.u32 %p_red0, %r_warp, 0;").unwrap();
    writeln!(out, "    @%p_red0 bra {label_prefix}_AFTER_W0;").unwrap();
    let ident_hex = match kind {
        ReduceKind::Sum => "0f00000000",
        ReduceKind::Max => "0fFF800000",
    };
    writeln!(out, "    mov.f32 {val_reg}, {ident_hex};").unwrap();
    writeln!(out, "    setp.lt.u32 %p_red0, %r_lane, {WARPS_PER_BLOCK};").unwrap();
    writeln!(out, "    @!%p_red0 bra {label_prefix}_W0_SHFL;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_lane, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    ld.shared.f32 {val_reg}, [%r_soff];").unwrap();
    writeln!(out, "{label_prefix}_W0_SHFL:").unwrap();
    for delta in [4u32, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, {val_reg};").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_peer, %r_shfl;").unwrap();
        emit_combine(out, val_reg, "%f_peer");
    }
    if broadcast {
        writeln!(out, "    setp.eq.u32 %p_red0, %r_lane, 0;").unwrap();
        writeln!(out, "    @%p_red0 st.shared.f32 [%r_smem], {val_reg};").unwrap();
    }
    writeln!(out, "{label_prefix}_AFTER_W0:").unwrap();

    if broadcast {
        writeln!(out, "    bar.sync 0;").unwrap();
        writeln!(out, "    ld.shared.f32 {val_reg}, [%r_smem];").unwrap();
    }
}

/// Emit NaN-safe `-inf` online Softmax merge: `(m_a, l_a) = merge((m_a, l_a), (m_b, l_b))`.
/// Uses scratch regs `%f_mhi, %f_mlo, %f_lhi, %f_llo, %f_diff, %f_sc, %p_mge, %p_meq`.
fn emit_online_merge_ml(out: &mut String, m_a: &str, l_a: &str, m_b: &str, l_b: &str) {
    writeln!(out, "    setp.ge.f32 %p_mge, {m_a}, {m_b};").unwrap();
    writeln!(out, "    selp.f32 %f_mhi, {m_a}, {m_b}, %p_mge;").unwrap();
    writeln!(out, "    selp.f32 %f_mlo, {m_b}, {m_a}, %p_mge;").unwrap();
    writeln!(out, "    selp.f32 %f_lhi, {l_a}, {l_b}, %p_mge;").unwrap();
    writeln!(out, "    selp.f32 %f_llo, {l_b}, {l_a}, %p_mge;").unwrap();
    writeln!(out, "    sub.rn.f32 %f_diff, %f_mlo, %f_mhi;").unwrap();
    writeln!(out, "    setp.eq.f32 %p_meq, %f_mlo, %f_mhi;").unwrap();
    writeln!(out, "    selp.f32 %f_diff, 0f00000000, %f_diff, %p_meq;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_sc, %f_diff, 0f3FB8AA3B;").unwrap();
    writeln!(out, "    ex2.approx.f32 %f_sc, %f_sc;").unwrap();
    writeln!(out, "    fma.rn.f32 {l_a}, %f_llo, %f_sc, %f_lhi;").unwrap();
    writeln!(out, "    mov.f32 {m_a}, %f_mhi;").unwrap();
}

/// Emit CTA-wide online `(m, l)` reduction across 256 threads using `64 B` SMEM (`smem[0..32]`
/// for `m`, `smem[32..64]` for `l`), broadcasting final `(m_reg, l_reg)` to all 256 threads.
fn emit_cta_reduce_online_ml(out: &mut String, m_reg: &str, l_reg: &str, label_prefix: &str) {
    for delta in [16u32, 8, 4, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, {m_reg};").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_pm, %r_shfl;").unwrap();
        writeln!(out, "    mov.b32 %r_shfl, {l_reg};").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_pl, %r_shfl;").unwrap();
        emit_online_merge_ml(out, m_reg, l_reg, "%f_pm", "%f_pl");
    }

    writeln!(out, "    setp.eq.u32 %p_red0, %r_lane, 0;").unwrap();
    writeln!(out, "    @!%p_red0 bra {label_prefix}_SKIP_ST;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_warp, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff], {m_reg};").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff+32], {l_reg};").unwrap();
    writeln!(out, "{label_prefix}_SKIP_ST:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "    setp.ne.u32 %p_red0, %r_warp, 0;").unwrap();
    writeln!(out, "    @%p_red0 bra {label_prefix}_AFTER_W0;").unwrap();
    writeln!(out, "    mov.f32 {m_reg}, 0fFF800000;").unwrap();
    writeln!(out, "    mov.f32 {l_reg}, 0f00000000;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_red0, %r_lane, {WARPS_PER_BLOCK};").unwrap();
    writeln!(out, "    @!%p_red0 bra {label_prefix}_W0_SHFL;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_lane, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    ld.shared.f32 {m_reg}, [%r_soff];").unwrap();
    writeln!(out, "    ld.shared.f32 {l_reg}, [%r_soff+32];").unwrap();
    writeln!(out, "{label_prefix}_W0_SHFL:").unwrap();
    for delta in [4u32, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, {m_reg};").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_pm, %r_shfl;").unwrap();
        writeln!(out, "    mov.b32 %r_shfl, {l_reg};").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_pl, %r_shfl;").unwrap();
        emit_online_merge_ml(out, m_reg, l_reg, "%f_pm", "%f_pl");
    }
    writeln!(out, "    setp.eq.u32 %p_red0, %r_lane, 0;").unwrap();
    writeln!(out, "    @%p_red0 st.shared.f32 [%r_smem], {m_reg};").unwrap();
    writeln!(out, "    @%p_red0 st.shared.f32 [%r_smem+32], {l_reg};").unwrap();
    writeln!(out, "{label_prefix}_AFTER_W0:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    ld.shared.f32 {m_reg}, [%r_smem];").unwrap();
    writeln!(out, "    ld.shared.f32 {l_reg}, [%r_smem+32];").unwrap();
}

/// Emit NaN-safe & `t==0`-safe online CrossEntropy merge of `(m, l, T, S)`.
#[allow(clippy::too_many_arguments)]
fn emit_online_merge_ce(
    out: &mut String,
    m_a: &str,
    l_a: &str,
    t_a: &str,
    s_a: &str,
    m_b: &str,
    l_b: &str,
    t_b: &str,
    s_b: &str,
) {
    writeln!(out, "    setp.ge.f32 %p_mge, {m_a}, {m_b};").unwrap();
    writeln!(out, "    selp.f32 %f_mhi, {m_a}, {m_b}, %p_mge;").unwrap();
    writeln!(out, "    selp.f32 %f_mlo, {m_b}, {m_a}, %p_mge;").unwrap();
    writeln!(out, "    selp.f32 %f_lhi, {l_a}, {l_b}, %p_mge;").unwrap();
    writeln!(out, "    selp.f32 %f_llo, {l_b}, {l_a}, %p_mge;").unwrap();
    writeln!(out, "    selp.f32 %f_thi, {t_a}, {t_b}, %p_mge;").unwrap();
    writeln!(out, "    selp.f32 %f_tlo, {t_b}, {t_a}, %p_mge;").unwrap();
    writeln!(out, "    selp.f32 %f_shi, {s_a}, {s_b}, %p_mge;").unwrap();
    writeln!(out, "    selp.f32 %f_slo, {s_b}, {s_a}, %p_mge;").unwrap();

    writeln!(out, "    sub.rn.f32 %f_diff, %f_mlo, %f_mhi;").unwrap();
    writeln!(out, "    setp.eq.f32 %p_meq, %f_mlo, %f_mhi;").unwrap();
    writeln!(out, "    selp.f32 %f_diff, 0f00000000, %f_diff, %p_meq;").unwrap();

    writeln!(out, "    mul.rn.f32 %f_sc, %f_diff, 0f3FB8AA3B;").unwrap();
    writeln!(out, "    ex2.approx.f32 %f_sc, %f_sc;").unwrap();
    writeln!(out, "    fma.rn.f32 {l_a}, %f_llo, %f_sc, %f_lhi;").unwrap();

    writeln!(out, "    setp.eq.f32 %p_tz, %f_tlo, 0f00000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_tsh, %f_tlo, %f_diff;").unwrap();
    writeln!(out, "    selp.f32 %f_tsh, 0f00000000, %f_tsh, %p_tz;").unwrap();
    writeln!(out, "    add.rn.f32 {s_a}, %f_shi, %f_slo;").unwrap();
    writeln!(out, "    add.rn.f32 {s_a}, {s_a}, %f_tsh;").unwrap();
    writeln!(out, "    add.rn.f32 {t_a}, %f_thi, %f_tlo;").unwrap();
    writeln!(out, "    mov.f32 {m_a}, %f_mhi;").unwrap();
}

// ============================================================================
// 1. RmsNormKernel
// ============================================================================

/// Emit PTX for [`RmsNormStage`]. Returns `(ptx, used_reg_cached_fast_path)`.
pub fn emit_rmsnorm_ptx(
    stage: &RmsNormStage,
    kernel_name: &str,
    target: TargetArch,
) -> (String, bool) {
    let use_fast = stage.row_len > 0
        && stage.row_len <= REG_CACHE_MAX_ROW_LEN
        && stage.row_len.is_multiple_of(4);
    if use_fast {
        (emit_rmsnorm_fast_ptx(stage, kernel_name, target), true)
    } else {
        (emit_rmsnorm_stream_ptx(stage, kernel_name, target), false)
    }
}

fn emit_rmsnorm_fast_ptx(
    stage: &RmsNormStage,
    kernel_name: &str,
    target: TargetArch,
) -> String {
    let mut out = String::with_capacity(4096);
    let k_iters = stage.row_len.div_ceil((REDUCTION_THREADS as usize) * 4);
    let out_eb = stage.epilogue.output_elem_bytes();

    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 p_x,").unwrap();
    if stage.residual.is_some() {
        writeln!(out, "    .param .u64 p_res,").unwrap();
    }
    if stage.residual_out.is_some() {
        writeln!(out, "    .param .u64 p_res_out,").unwrap();
    }
    if stage.weight.is_some() {
        writeln!(out, "    .param .u64 p_weight,").unwrap();
    }
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u32 p_row_len").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[32];").unwrap();

    writeln!(out, "    .reg .pred %p<4>, %p_red0, %p_red1;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_row, %r_lane, %r_warp, %r_row_len, %r_col;").unwrap();
    writeln!(out, "    .reg .u32 %r_shfl, %r_smem, %r_soff, %r_u0, %r_u1;").unwrap();
    writeln!(out, "    .reg .s32 %s0;").unwrap();
    writeln!(out, "    .reg .b16 %h0, %h1;").unwrap();
    writeln!(out, "    .reg .f32 %f_sum, %f_inv_rms, %f_peer, %ft0, %ft1, %ft2;").unwrap();
    writeln!(out, "    .reg .f32 %fr0, %fr1, %fr2, %fr3;").unwrap();
    for it in 0..k_iters {
        writeln!(out, "    .reg .f32 %fx{it}_0, %fx{it}_1, %fx{it}_2, %fx{it}_3;").unwrap();
    }
    writeln!(out, "    .reg .u64 %rd_x, %rd_out, %rd_row_off_f32, %rd_row_off_out, %rd_addr;").unwrap();
    if stage.residual.is_some() {
        writeln!(out, "    .reg .u64 %rd_res;").unwrap();
    }
    if stage.residual_out.is_some() {
        writeln!(out, "    .reg .u64 %rd_res_out;").unwrap();
    }
    if stage.weight.is_some() {
        writeln!(out, "    .reg .u64 %rd_w;").unwrap();
    }

    writeln!(out, "    ld.param.u64 %rd_x, [p_x];").unwrap();
    if stage.residual.is_some() {
        writeln!(out, "    ld.param.u64 %rd_res, [p_res];").unwrap();
    }
    if stage.residual_out.is_some() {
        writeln!(out, "    ld.param.u64 %rd_res_out, [p_res_out];").unwrap();
    }
    if stage.weight.is_some() {
        writeln!(out, "    ld.param.u64 %rd_w, [p_weight];").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();
    writeln!(out, "    ld.param.u32 %r_row_len, [p_row_len];").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_row, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    // Advance base pointers to this row
    writeln!(out, "    mul.wide.u32 %rd_row_off_f32, %r_row, %r_row_len;").unwrap();
    writeln!(out, "    shl.b64 %rd_row_off_f32, %rd_row_off_f32, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_x, %rd_x, %rd_row_off_f32;").unwrap();
    if stage.residual.is_some() {
        writeln!(out, "    add.u64 %rd_res, %rd_res, %rd_row_off_f32;").unwrap();
    }
    if stage.residual_out.is_some() {
        writeln!(out, "    add.u64 %rd_res_out, %rd_res_out, %rd_row_off_f32;").unwrap();
    }
    writeln!(out, "    mul.wide.u32 %rd_row_off_out, %r_row, %r_row_len;").unwrap();
    if out_eb == 4 {
        writeln!(out, "    shl.b64 %rd_row_off_out, %rd_row_off_out, 2;").unwrap();
    } else if out_eb == 2 {
        writeln!(out, "    shl.b64 %rd_row_off_out, %rd_row_off_out, 1;").unwrap();
    }
    writeln!(out, "    add.u64 %rd_out, %rd_out, %rd_row_off_out;").unwrap();

    // Pass 1: single global v4 read into registers + accumulate sum_sq
    writeln!(out, "    mov.f32 %f_sum, 0f00000000;").unwrap();
    for it in 0..k_iters {
        let base_elem = (it as u32) * REDUCTION_THREADS * 4;
        writeln!(out, "    shl.b32 %r_col, %r_tid, 2;").unwrap();
        if base_elem > 0 {
            writeln!(out, "    add.u32 %r_col, %r_col, {base_elem};").unwrap();
        }
        writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_row_len;").unwrap();
        writeln!(out, "    @%p0 bra LD_SKIP_{it};").unwrap();
        emit_byte_addr_from_u32(&mut out, "%rd_x", "%r_col", 4, "%rd_addr");
        writeln!(
            out,
            "    ld.global.v4.f32 {{%fx{it}_0, %fx{it}_1, %fx{it}_2, %fx{it}_3}}, [%rd_addr];"
        )
        .unwrap();
        if stage.residual.is_some() {
            emit_byte_addr_from_u32(&mut out, "%rd_res", "%r_col", 4, "%rd_addr");
            writeln!(out, "    ld.global.v4.f32 {{%fr0, %fr1, %fr2, %fr3}}, [%rd_addr];").unwrap();
            for lane in 0..4 {
                writeln!(out, "    add.rn.f32 %fx{it}_{lane}, %fx{it}_{lane}, %fr{lane};").unwrap();
            }
            if stage.residual_out.is_some() {
                emit_byte_addr_from_u32(&mut out, "%rd_res_out", "%r_col", 4, "%rd_addr");
                writeln!(
                    out,
                    "    st.global.v4.f32 [%rd_addr], {{%fx{it}_0, %fx{it}_1, %fx{it}_2, %fx{it}_3}};"
                )
                .unwrap();
            }
        }
        for lane in 0..4 {
            writeln!(
                out,
                "    fma.rn.f32 %f_sum, %fx{it}_{lane}, %fx{it}_{lane}, %f_sum;"
            )
            .unwrap();
        }
        writeln!(out, "LD_SKIP_{it}:").unwrap();
    }

    // CTA warp-shuffle Sum reduction -> broadcast
    emit_cta_reduce_scalar(&mut out, ReduceKind::Sum, "%f_sum", "RMS_SUM", true);

    // inv_rms = rsqrt(sum * inv_d + eps)
    writeln!(
        out,
        "    fma.rn.f32 %f_inv_rms, %f_sum, {}, {};",
        f32_hex(stage.inv_d),
        f32_hex(stage.eps)
    )
    .unwrap();
    writeln!(out, "    rsqrt.approx.f32 %f_inv_rms, %f_inv_rms;").unwrap();

    // Pass 2: scale cached registers + optional ld.global.nc.v4.f32 weight + v4 epilogue store
    for it in 0..k_iters {
        let base_elem = (it as u32) * REDUCTION_THREADS * 4;
        writeln!(out, "    shl.b32 %r_col, %r_tid, 2;").unwrap();
        if base_elem > 0 {
            writeln!(out, "    add.u32 %r_col, %r_col, {base_elem};").unwrap();
        }
        writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_row_len;").unwrap();
        writeln!(out, "    @%p0 bra ST_SKIP_{it};").unwrap();
        for lane in 0..4 {
            writeln!(out, "    mul.rn.f32 %fx{it}_{lane}, %fx{it}_{lane}, %f_inv_rms;").unwrap();
        }
        if stage.weight.is_some() {
            emit_byte_addr_from_u32(&mut out, "%rd_w", "%r_col", 4, "%rd_addr");
            writeln!(out, "    ld.global.nc.v4.f32 {{%fr0, %fr1, %fr2, %fr3}}, [%rd_addr];").unwrap();
            for lane in 0..4 {
                writeln!(out, "    mul.rn.f32 %fx{it}_{lane}, %fx{it}_{lane}, %fr{lane};").unwrap();
            }
        }
        emit_byte_addr_from_u32(&mut out, "%rd_out", "%r_col", out_eb, "%rd_addr");
        let vals = [
            format!("%fx{it}_0"),
            format!("%fx{it}_1"),
            format!("%fx{it}_2"),
            format!("%fx{it}_3"),
        ];
        emit_store_epilogue_v4(
            &mut out,
            stage.epilogue,
            [&vals[0], &vals[1], &vals[2], &vals[3]],
            "%rd_addr",
            "%ft0",
            "%ft1",
            "%ft2",
            "%h0",
            "%h1",
            "%r_u0",
            "%r_u1",
            "%s0",
            "%p1",
        );
        writeln!(out, "ST_SKIP_{it}:").unwrap();
    }

    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

fn emit_rmsnorm_stream_ptx(
    stage: &RmsNormStage,
    kernel_name: &str,
    target: TargetArch,
) -> String {
    let mut out = String::with_capacity(3072);
    let out_eb = stage.epilogue.output_elem_bytes();

    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 p_x,").unwrap();
    if stage.residual.is_some() {
        writeln!(out, "    .param .u64 p_res,").unwrap();
    }
    if stage.residual_out.is_some() {
        writeln!(out, "    .param .u64 p_res_out,").unwrap();
    }
    if stage.weight.is_some() {
        writeln!(out, "    .param .u64 p_weight,").unwrap();
    }
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u32 p_row_len").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[32];").unwrap();

    writeln!(out, "    .reg .pred %p<4>, %p_red0, %p_red1;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_row, %r_lane, %r_warp, %r_row_len, %r_col;").unwrap();
    writeln!(out, "    .reg .u32 %r_shfl, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    .reg .s32 %s0;").unwrap();
    writeln!(out, "    .reg .b16 %h0;").unwrap();
    writeln!(out, "    .reg .f32 %f_sum, %f_inv_rms, %f_x, %f_r, %f_w, %f_peer, %ft0, %ft1, %ft2;").unwrap();
    writeln!(out, "    .reg .u64 %rd_x, %rd_out, %rd_row_off_f32, %rd_row_off_out, %rd_addr;").unwrap();
    if stage.residual.is_some() {
        writeln!(out, "    .reg .u64 %rd_res;").unwrap();
    }
    if stage.residual_out.is_some() {
        writeln!(out, "    .reg .u64 %rd_res_out;").unwrap();
    }
    if stage.weight.is_some() {
        writeln!(out, "    .reg .u64 %rd_w;").unwrap();
    }

    writeln!(out, "    ld.param.u64 %rd_x, [p_x];").unwrap();
    if stage.residual.is_some() {
        writeln!(out, "    ld.param.u64 %rd_res, [p_res];").unwrap();
    }
    if stage.residual_out.is_some() {
        writeln!(out, "    ld.param.u64 %rd_res_out, [p_res_out];").unwrap();
    }
    if stage.weight.is_some() {
        writeln!(out, "    ld.param.u64 %rd_w, [p_weight];").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();
    writeln!(out, "    ld.param.u32 %r_row_len, [p_row_len];").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_row, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_row_off_f32, %r_row, %r_row_len;").unwrap();
    writeln!(out, "    shl.b64 %rd_row_off_f32, %rd_row_off_f32, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_x, %rd_x, %rd_row_off_f32;").unwrap();
    if stage.residual.is_some() {
        writeln!(out, "    add.u64 %rd_res, %rd_res, %rd_row_off_f32;").unwrap();
    }
    if stage.residual_out.is_some() {
        writeln!(out, "    add.u64 %rd_res_out, %rd_res_out, %rd_row_off_f32;").unwrap();
    }
    writeln!(out, "    mul.wide.u32 %rd_row_off_out, %r_row, %r_row_len;").unwrap();
    if out_eb == 4 {
        writeln!(out, "    shl.b64 %rd_row_off_out, %rd_row_off_out, 2;").unwrap();
    } else if out_eb == 2 {
        writeln!(out, "    shl.b64 %rd_row_off_out, %rd_row_off_out, 1;").unwrap();
    }
    writeln!(out, "    add.u64 %rd_out, %rd_out, %rd_row_off_out;").unwrap();

    // Pass 1: accumulate sum_sq
    writeln!(out, "    mov.f32 %f_sum, 0f00000000;").unwrap();
    writeln!(out, "    mov.u32 %r_col, %r_tid;").unwrap();
    writeln!(out, "P1_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_row_len;").unwrap();
    writeln!(out, "    @%p0 bra P1_DONE;").unwrap();
    emit_byte_addr_from_u32(&mut out, "%rd_x", "%r_col", 4, "%rd_addr");
    writeln!(out, "    ld.global.f32 %f_x, [%rd_addr];").unwrap();
    if stage.residual.is_some() {
        emit_byte_addr_from_u32(&mut out, "%rd_res", "%r_col", 4, "%rd_addr");
        writeln!(out, "    ld.global.f32 %f_r, [%rd_addr];").unwrap();
        writeln!(out, "    add.rn.f32 %f_x, %f_x, %f_r;").unwrap();
        if stage.residual_out.is_some() {
            emit_byte_addr_from_u32(&mut out, "%rd_res_out", "%r_col", 4, "%rd_addr");
            writeln!(out, "    st.global.f32 [%rd_addr], %f_x;").unwrap();
        }
    }
    writeln!(out, "    fma.rn.f32 %f_sum, %f_x, %f_x, %f_sum;").unwrap();
    writeln!(out, "    add.u32 %r_col, %r_col, {REDUCTION_THREADS};").unwrap();
    writeln!(out, "    bra P1_LOOP;").unwrap();
    writeln!(out, "P1_DONE:").unwrap();

    emit_cta_reduce_scalar(&mut out, ReduceKind::Sum, "%f_sum", "RMS_SUM", true);
    writeln!(
        out,
        "    fma.rn.f32 %f_inv_rms, %f_sum, {}, {};",
        f32_hex(stage.inv_d),
        f32_hex(stage.eps)
    )
    .unwrap();
    writeln!(out, "    rsqrt.approx.f32 %f_inv_rms, %f_inv_rms;").unwrap();

    // Pass 2: normalize + weight + store
    writeln!(out, "    mov.u32 %r_col, %r_tid;").unwrap();
    writeln!(out, "P2_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_row_len;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    emit_byte_addr_from_u32(&mut out, "%rd_x", "%r_col", 4, "%rd_addr");
    writeln!(out, "    ld.global.f32 %f_x, [%rd_addr];").unwrap();
    if stage.residual.is_some() {
        emit_byte_addr_from_u32(&mut out, "%rd_res", "%r_col", 4, "%rd_addr");
        writeln!(out, "    ld.global.f32 %f_r, [%rd_addr];").unwrap();
        writeln!(out, "    add.rn.f32 %f_x, %f_x, %f_r;").unwrap();
    }
    writeln!(out, "    mul.rn.f32 %f_x, %f_x, %f_inv_rms;").unwrap();
    if stage.weight.is_some() {
        emit_byte_addr_from_u32(&mut out, "%rd_w", "%r_col", 4, "%rd_addr");
        writeln!(out, "    ld.global.nc.f32 %f_w, [%rd_addr];").unwrap();
        writeln!(out, "    mul.rn.f32 %f_x, %f_x, %f_w;").unwrap();
    }
    emit_byte_addr_from_u32(&mut out, "%rd_out", "%r_col", out_eb, "%rd_addr");
    emit_store_epilogue_scalar(
        &mut out,
        stage.epilogue,
        "%f_x",
        "%rd_addr",
        "%ft0",
        "%ft1",
        "%ft2",
        "%h0",
        "%s0",
        "%p1",
    );
    writeln!(out, "    add.u32 %r_col, %r_col, {REDUCTION_THREADS};").unwrap();
    writeln!(out, "    bra P2_LOOP;").unwrap();
    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled fused `RMSNorm` PTX kernel.
#[derive(Debug, Clone)]
pub struct RmsNormKernel {
    kernel: PtxKernel,
    name: String,
    target: TargetArch,
    num_rows: u32,
    row_len: u32,
    has_residual: bool,
    has_residual_out: bool,
    has_weight: bool,
    reg_cached: bool,
}

impl RmsNormKernel {
    pub fn compile(
        ctx: &DeviceContext,
        stage: &RmsNormStage,
        name: &str,
        target: TargetArch,
    ) -> Result<Self> {
        let (ptx, reg_cached) = emit_rmsnorm_ptx(stage, name, target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(name)?;
        Ok(Self {
            kernel,
            name: name.to_string(),
            target,
            num_rows: stage.num_rows as u32,
            row_len: stage.row_len as u32,
            has_residual: stage.residual.is_some(),
            has_residual_out: stage.residual_out.is_some(),
            has_weight: stage.weight.is_some(),
            reg_cached,
        })
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn is_reg_cached(&self) -> bool {
        self.reg_cached
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, REDUCTION_THREADS, self.jit_stats(), 32)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        x: BufferSlice,
        residual: Option<BufferSlice>,
        residual_out: Option<BufferSlice>,
        weight: Option<BufferSlice>,
        output: BufferSlice,
    ) -> Result<()> {
        if self.num_rows == 0 || self.row_len == 0 {
            return Ok(());
        }
        let mut x_ptr = arena.device_ptr(x)?;
        let mut res_ptr = if self.has_residual {
            arena.device_ptr(residual.ok_or_else(|| {
                CodegenError::InvalidLaunch("RmsNormKernel missing residual buffer".into())
            })?)?
        } else {
            0
        };
        let mut res_out_ptr = if self.has_residual_out {
            arena.device_ptr(residual_out.ok_or_else(|| {
                CodegenError::InvalidLaunch("RmsNormKernel missing residual_out buffer".into())
            })?)?
        } else {
            0
        };
        let mut w_ptr = if self.has_weight {
            arena.device_ptr(weight.ok_or_else(|| {
                CodegenError::InvalidLaunch("RmsNormKernel missing weight buffer".into())
            })?)?
        } else {
            0
        };
        let mut out_ptr = arena.device_ptr(output)?;
        let mut row_len = self.row_len;

        let mut params: Vec<*mut c_void> = Vec::with_capacity(6);
        params.push(&mut x_ptr as *mut u64 as *mut c_void);
        if self.has_residual {
            params.push(&mut res_ptr as *mut u64 as *mut c_void);
        }
        if self.has_residual_out {
            params.push(&mut res_out_ptr as *mut u64 as *mut c_void);
        }
        if self.has_weight {
            params.push(&mut w_ptr as *mut u64 as *mut c_void);
        }
        params.push(&mut out_ptr as *mut u64 as *mut c_void);
        params.push(&mut row_len as *mut u32 as *mut c_void);

        unsafe {
            self.kernel.launch(
                stream,
                [self.num_rows, 1, 1],
                [REDUCTION_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 2. SoftmaxKernel
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrologueVecKind {
    Scalar,
    Contiguous,
    AlignedLastDim,
    BroadcastLastDim,
}

fn classify_prologue_v4(inp: &ExternalInput, shape: &[usize]) -> Option<PrologueVecKind> {
    let m = &inp.meta;
    if is_scalar_broadcast(m) {
        return Some(PrologueVecKind::Scalar);
    }
    if m.is_contiguous() && m.offset.is_multiple_of(4) {
        return Some(PrologueVecKind::Contiguous);
    }
    let rank = shape.len();
    if rank >= 1 && shape[rank - 1].is_multiple_of(4) {
        let last_s = m.strides[rank - 1];
        if last_s == 0 {
            return Some(PrologueVecKind::BroadcastLastDim);
        }
        if last_s == 1
            && m.offset.is_multiple_of(4)
            && m.strides[..rank - 1]
                .iter()
                .zip(shape[..rank - 1].iter())
                .all(|(&s, &d)| d <= 1 || s.is_multiple_of(4))
        {
            return Some(PrologueVecKind::AlignedLastDim);
        }
    }
    None
}

/// Emit PTX for [`SoftmaxStage`]. Returns `(ptx, used_reg_cached_fast_path)`.
pub fn emit_softmax_ptx(
    stage: &SoftmaxStage,
    kernel_name: &str,
    target: TargetArch,
) -> (String, bool) {
    let v4_kinds: Option<Vec<PrologueVecKind>> = if stage.row_len > 0
        && stage.row_len <= REG_CACHE_MAX_ROW_LEN
        && stage.row_len.is_multiple_of(4)
    {
        stage
            .prologue
            .inputs
            .iter()
            .map(|inp| classify_prologue_v4(inp, &stage.shape))
            .collect()
    } else {
        None
    };

    if let Some(kinds) = v4_kinds {
        (emit_softmax_fast_ptx(stage, &kinds, kernel_name, target), true)
    } else {
        (emit_softmax_online_ptx(stage, kernel_name, target), false)
    }
}

fn emit_softmax_fast_ptx(
    stage: &SoftmaxStage,
    kinds: &[PrologueVecKind],
    kernel_name: &str,
    target: TargetArch,
) -> String {
    let mut out = String::with_capacity(4096);
    let k_iters = stage.row_len.div_ceil((REDUCTION_THREADS as usize) * 4);
    let num_in = stage.prologue.inputs.len();
    let num_ops = stage.prologue.ops.len();
    let rank = stage.shape.len();
    let out_eb = stage.epilogue.output_elem_bytes();
    let needs_coords = kinds.iter().any(|k| {
        matches!(
            k,
            PrologueVecKind::AlignedLastDim | PrologueVecKind::BroadcastLastDim
        )
    });

    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    for i in 0..num_in {
        writeln!(out, "    .param .u64 p_in{i},").unwrap();
    }
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u32 p_row_len").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[32];").unwrap();

    writeln!(out, "    .reg .pred %p<4>, %p_red0, %p_red1;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_row, %r_lane, %r_warp, %r_row_len, %r_col;").unwrap();
    writeln!(out, "    .reg .u32 %r_row_base, %r_flat, %r_rem, %r_off, %r_shfl, %r_smem, %r_soff, %r_u0, %r_u1;").unwrap();
    writeln!(out, "    .reg .s32 %s0, %s1;").unwrap();
    writeln!(out, "    .reg .b16 %h0, %h1;").unwrap();
    writeln!(out, "    .reg .f32 %f_m, %f_l, %f_inv_l, %f_peer, %ft0, %ft1, %ft2;").unwrap();
    writeln!(out, "    .reg .u64 %rd_out, %rd_row_off_out, %rd_addr;").unwrap();
    for (i, &kind) in kinds.iter().enumerate() {
        writeln!(out, "    .reg .u64 %rd_in{i};").unwrap();
        match kind {
            PrologueVecKind::Scalar | PrologueVecKind::BroadcastLastDim => {
                writeln!(out, "    .reg .f32 %fin{i}_0;").unwrap();
            }
            PrologueVecKind::Contiguous | PrologueVecKind::AlignedLastDim => {
                writeln!(out, "    .reg .f32 %fin{i}_0, %fin{i}_1, %fin{i}_2, %fin{i}_3;").unwrap();
            }
        }
    }
    if num_ops > 0 {
        writeln!(out, "    .reg .f32 %fssa<{num_ops}>;").unwrap();
    }
    for it in 0..k_iters {
        writeln!(out, "    .reg .f32 %fx{it}_0, %fx{it}_1, %fx{it}_2, %fx{it}_3;").unwrap();
    }
    if needs_coords && rank > 0 {
        for d in 0..rank {
            writeln!(out, "    .reg .u32 %rc{d};").unwrap();
        }
    }

    for i in 0..num_in {
        writeln!(out, "    ld.param.u64 %rd_in{i}, [p_in{i}];").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();
    writeln!(out, "    ld.param.u32 %r_row_len, [p_row_len];").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_row, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_row_base, %r_row, %r_row_len;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_row_off_out, %r_row, %r_row_len;").unwrap();
    if out_eb == 4 {
        writeln!(out, "    shl.b64 %rd_row_off_out, %rd_row_off_out, 2;").unwrap();
    } else if out_eb == 2 {
        writeln!(out, "    shl.b64 %rd_row_off_out, %rd_row_off_out, 1;").unwrap();
    }
    writeln!(out, "    add.u64 %rd_out, %rd_out, %rd_row_off_out;").unwrap();

    // Hoist scalar broadcast prologue inputs
    for (i, inp) in stage.prologue.inputs.iter().enumerate() {
        if kinds[i] == PrologueVecKind::Scalar {
            let eb = fixed_elem_bytes(inp.meta.dtype);
            let off_b = (inp.meta.offset * eb) as u64;
            if off_b == 0 {
                writeln!(out, "    mov.u64 %rd_addr, %rd_in{i};").unwrap();
            } else {
                writeln!(out, "    add.u64 %rd_addr, %rd_in{i}, {off_b};").unwrap();
            }
            emit_load_scalar_f32(&mut out, inp.meta.dtype, "%rd_addr", &format!("%fin{i}_0"), "%h0", "%s0");
        }
    }

    // Pass 1: single global read + prologue + local max
    writeln!(out, "    mov.f32 %f_m, 0fFF800000;").unwrap();
    for it in 0..k_iters {
        let base_elem = (it as u32) * REDUCTION_THREADS * 4;
        writeln!(out, "    shl.b32 %r_col, %r_tid, 2;").unwrap();
        if base_elem > 0 {
            writeln!(out, "    add.u32 %r_col, %r_col, {base_elem};").unwrap();
        }
        writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_row_len;").unwrap();
        writeln!(out, "    @%p0 bra LD_SKIP_{it};").unwrap();
        writeln!(out, "    add.u32 %r_flat, %r_row_base, %r_col;").unwrap();
        if needs_coords {
            emit_coord_decomp(&mut out, &stage.shape, "%r_flat", "%rc", "%r_rem");
        }
        for (i, inp) in stage.prologue.inputs.iter().enumerate() {
            let eb = fixed_elem_bytes(inp.meta.dtype);
            match kinds[i] {
                PrologueVecKind::Scalar => {}
                PrologueVecKind::Contiguous => {
                    if inp.meta.offset == 0 {
                        emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_flat", eb, "%rd_addr");
                    } else {
                        writeln!(out, "    add.u32 %r_off, %r_flat, {};", inp.meta.offset as u32).unwrap();
                        emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
                    }
                    let d = [
                        format!("%fin{i}_0"),
                        format!("%fin{i}_1"),
                        format!("%fin{i}_2"),
                        format!("%fin{i}_3"),
                    ];
                    emit_load_v4_f32(
                        &mut out,
                        inp.meta.dtype,
                        "%rd_addr",
                        [&d[0], &d[1], &d[2], &d[3]],
                        "%r_u0",
                        "%r_u1",
                        "%h0",
                        "%h1",
                        "%s0",
                        "%s1",
                    );
                }
                PrologueVecKind::AlignedLastDim => {
                    emit_strided_elem_offset(&mut out, &inp.meta, "%rc", "%r_off");
                    emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
                    let d = [
                        format!("%fin{i}_0"),
                        format!("%fin{i}_1"),
                        format!("%fin{i}_2"),
                        format!("%fin{i}_3"),
                    ];
                    emit_load_v4_f32(
                        &mut out,
                        inp.meta.dtype,
                        "%rd_addr",
                        [&d[0], &d[1], &d[2], &d[3]],
                        "%r_u0",
                        "%r_u1",
                        "%h0",
                        "%h1",
                        "%s0",
                        "%s1",
                    );
                }
                PrologueVecKind::BroadcastLastDim => {
                    emit_strided_elem_offset(&mut out, &inp.meta, "%rc", "%r_off");
                    emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
                    emit_load_scalar_f32(&mut out, inp.meta.dtype, "%rd_addr", &format!("%fin{i}_0"), "%h0", "%s0");
                }
            }
        }
        for lane in 0..4 {
            for (op_idx, op) in stage.prologue.ops.iter().enumerate() {
                let dst = format!("%fssa{op_idx}");
                emit_scalar_op(
                    &mut out,
                    op,
                    &dst,
                    |k| format!("%fssa{k}"),
                    |inp_idx| match kinds[inp_idx] {
                        PrologueVecKind::Scalar | PrologueVecKind::BroadcastLastDim => {
                            format!("%fin{inp_idx}_0")
                        }
                        PrologueVecKind::Contiguous | PrologueVecKind::AlignedLastDim => {
                            format!("%fin{inp_idx}_{lane}")
                        }
                    },
                    None,
                    "%ft0",
                    "%ft1",
                    "%ft2",
                    "%h0",
                    "%s0",
                    "%p1",
                );
            }
            writeln!(out, "    mov.f32 %fx{it}_{lane}, %fssa{};", stage.prologue.root).unwrap();
            writeln!(out, "    max.f32 %f_m, %f_m, %fx{it}_{lane};").unwrap();
        }
        writeln!(out, "LD_SKIP_{it}:").unwrap();
    }

    // CTA max reduction -> broadcast %f_m
    emit_cta_reduce_scalar(&mut out, ReduceKind::Max, "%f_m", "SM_MAX", true);

    // Exp in registers + local sum
    writeln!(out, "    mov.f32 %f_l, 0f00000000;").unwrap();
    for it in 0..k_iters {
        let base_elem = (it as u32) * REDUCTION_THREADS * 4;
        writeln!(out, "    shl.b32 %r_col, %r_tid, 2;").unwrap();
        if base_elem > 0 {
            writeln!(out, "    add.u32 %r_col, %r_col, {base_elem};").unwrap();
        }
        writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_row_len;").unwrap();
        writeln!(out, "    @%p0 bra EXP_SKIP_{it};").unwrap();
        for lane in 0..4 {
            writeln!(out, "    sub.rn.f32 %ft0, %fx{it}_{lane}, %f_m;").unwrap();
            writeln!(out, "    mul.rn.f32 %ft0, %ft0, 0f3FB8AA3B;").unwrap();
            writeln!(out, "    ex2.approx.f32 %fx{it}_{lane}, %ft0;").unwrap();
            writeln!(out, "    add.rn.f32 %f_l, %f_l, %fx{it}_{lane};").unwrap();
        }
        writeln!(out, "EXP_SKIP_{it}:").unwrap();
    }

    // CTA sum reduction -> broadcast %f_l
    emit_cta_reduce_scalar(&mut out, ReduceKind::Sum, "%f_l", "SM_SUM", true);
    writeln!(out, "    rcp.rn.f32 %f_inv_l, %f_l;").unwrap();

    // Normalize + single v4 epilogue store
    for it in 0..k_iters {
        let base_elem = (it as u32) * REDUCTION_THREADS * 4;
        writeln!(out, "    shl.b32 %r_col, %r_tid, 2;").unwrap();
        if base_elem > 0 {
            writeln!(out, "    add.u32 %r_col, %r_col, {base_elem};").unwrap();
        }
        writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_row_len;").unwrap();
        writeln!(out, "    @%p0 bra ST_SKIP_{it};").unwrap();
        for lane in 0..4 {
            writeln!(out, "    mul.rn.f32 %fx{it}_{lane}, %fx{it}_{lane}, %f_inv_l;").unwrap();
        }
        emit_byte_addr_from_u32(&mut out, "%rd_out", "%r_col", out_eb, "%rd_addr");
        let vals = [
            format!("%fx{it}_0"),
            format!("%fx{it}_1"),
            format!("%fx{it}_2"),
            format!("%fx{it}_3"),
        ];
        emit_store_epilogue_v4(
            &mut out,
            stage.epilogue,
            [&vals[0], &vals[1], &vals[2], &vals[3]],
            "%rd_addr",
            "%ft0",
            "%ft1",
            "%ft2",
            "%h0",
            "%h1",
            "%r_u0",
            "%r_u1",
            "%s0",
            "%p1",
        );
        writeln!(out, "ST_SKIP_{it}:").unwrap();
    }

    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

fn emit_softmax_online_ptx(
    stage: &SoftmaxStage,
    kernel_name: &str,
    target: TargetArch,
) -> String {
    let mut out = String::with_capacity(4096);
    let num_in = stage.prologue.inputs.len();
    let num_ops = stage.prologue.ops.len();
    let rank = stage.shape.len();
    let out_eb = stage.epilogue.output_elem_bytes();

    let is_scalar: Vec<bool> = stage
        .prologue
        .inputs
        .iter()
        .map(|i| is_scalar_broadcast(&i.meta))
        .collect();
    let is_contig: Vec<bool> = stage
        .prologue
        .inputs
        .iter()
        .map(|i| i.meta.is_contiguous())
        .collect();
    let needs_coords = stage
        .prologue
        .inputs
        .iter()
        .enumerate()
        .any(|(i, _)| !is_scalar[i] && !is_contig[i]);

    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    for i in 0..num_in {
        writeln!(out, "    .param .u64 p_in{i},").unwrap();
    }
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u32 p_row_len").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[64];").unwrap();

    writeln!(out, "    .reg .pred %p<4>, %p_red0, %p_mge, %p_meq;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_row, %r_lane, %r_warp, %r_row_len, %r_col;").unwrap();
    writeln!(out, "    .reg .u32 %r_row_base, %r_flat, %r_rem, %r_off, %r_shfl, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    .reg .s32 %s0;").unwrap();
    writeln!(out, "    .reg .b16 %h0;").unwrap();
    writeln!(out, "    .reg .f32 %f_m, %f_l, %f_inv_l, %f_x, %f_one, %f_pm, %f_pl;").unwrap();
    writeln!(out, "    .reg .f32 %f_mhi, %f_mlo, %f_lhi, %f_llo, %f_diff, %f_sc, %ft0, %ft1, %ft2;").unwrap();
    writeln!(out, "    .reg .u64 %rd_out, %rd_row_off_out, %rd_addr;").unwrap();
    for i in 0..num_in {
        writeln!(out, "    .reg .u64 %rd_in{i};").unwrap();
        writeln!(out, "    .reg .f32 %fin{i};").unwrap();
    }
    if num_ops > 0 {
        writeln!(out, "    .reg .f32 %fssa<{num_ops}>;").unwrap();
    }
    if needs_coords && rank > 0 {
        for d in 0..rank {
            writeln!(out, "    .reg .u32 %rc{d};").unwrap();
        }
    }

    for i in 0..num_in {
        writeln!(out, "    ld.param.u64 %rd_in{i}, [p_in{i}];").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();
    writeln!(out, "    ld.param.u32 %r_row_len, [p_row_len];").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_row, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_row_base, %r_row, %r_row_len;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_row_off_out, %r_row, %r_row_len;").unwrap();
    if out_eb == 4 {
        writeln!(out, "    shl.b64 %rd_row_off_out, %rd_row_off_out, 2;").unwrap();
    } else if out_eb == 2 {
        writeln!(out, "    shl.b64 %rd_row_off_out, %rd_row_off_out, 1;").unwrap();
    }
    writeln!(out, "    add.u64 %rd_out, %rd_out, %rd_row_off_out;").unwrap();

    // Hoist scalar inputs
    for (i, inp) in stage.prologue.inputs.iter().enumerate() {
        if is_scalar[i] {
            let eb = fixed_elem_bytes(inp.meta.dtype);
            let off_b = (inp.meta.offset * eb) as u64;
            if off_b == 0 {
                writeln!(out, "    mov.u64 %rd_addr, %rd_in{i};").unwrap();
            } else {
                writeln!(out, "    add.u64 %rd_addr, %rd_in{i}, {off_b};").unwrap();
            }
            emit_load_scalar_f32(&mut out, inp.meta.dtype, "%rd_addr", &format!("%fin{i}"), "%h0", "%s0");
        }
    }

    let emit_eval_prologue = |o: &mut String| {
        writeln!(o, "    add.u32 %r_flat, %r_row_base, %r_col;").unwrap();
        if needs_coords {
            emit_coord_decomp(o, &stage.shape, "%r_flat", "%rc", "%r_rem");
        }
        for (i, inp) in stage.prologue.inputs.iter().enumerate() {
            if is_scalar[i] {
                continue;
            }
            let eb = fixed_elem_bytes(inp.meta.dtype);
            if is_contig[i] {
                if inp.meta.offset == 0 {
                    emit_byte_addr_from_u32(o, &format!("%rd_in{i}"), "%r_flat", eb, "%rd_addr");
                } else {
                    writeln!(o, "    add.u32 %r_off, %r_flat, {};", inp.meta.offset as u32).unwrap();
                    emit_byte_addr_from_u32(o, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
                }
            } else {
                emit_strided_elem_offset(o, &inp.meta, "%rc", "%r_off");
                emit_byte_addr_from_u32(o, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
            }
            emit_load_scalar_f32(o, inp.meta.dtype, "%rd_addr", &format!("%fin{i}"), "%h0", "%s0");
        }
        for (op_idx, op) in stage.prologue.ops.iter().enumerate() {
            let dst = format!("%fssa{op_idx}");
            emit_scalar_op(
                o,
                op,
                &dst,
                |k| format!("%fssa{k}"),
                |inp_idx| format!("%fin{inp_idx}"),
                None,
                "%ft0",
                "%ft1",
                "%ft2",
                "%h0",
                "%s0",
                "%p1",
            );
        }
        writeln!(o, "    mov.f32 %f_x, %fssa{};", stage.prologue.root).unwrap();
    };

    // Pass 1: online (m, l)
    writeln!(out, "    mov.f32 %f_m, 0fFF800000;").unwrap();
    writeln!(out, "    mov.f32 %f_l, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %f_one, 0f3F800000;").unwrap();
    writeln!(out, "    mov.u32 %r_col, %r_tid;").unwrap();
    writeln!(out, "P1_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_row_len;").unwrap();
    writeln!(out, "    @%p0 bra P1_DONE;").unwrap();
    emit_eval_prologue(&mut out);
    emit_online_merge_ml(&mut out, "%f_m", "%f_l", "%f_x", "%f_one");
    writeln!(out, "    add.u32 %r_col, %r_col, {REDUCTION_THREADS};").unwrap();
    writeln!(out, "    bra P1_LOOP;").unwrap();
    writeln!(out, "P1_DONE:").unwrap();

    // CTA NaN-safe online (m, l) reduction (64 B SMEM)
    emit_cta_reduce_online_ml(&mut out, "%f_m", "%f_l", "SM_ONL");
    writeln!(out, "    rcp.rn.f32 %f_inv_l, %f_l;").unwrap();

    // Pass 2: normalize + epilogue store
    writeln!(out, "    mov.u32 %r_col, %r_tid;").unwrap();
    writeln!(out, "P2_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_row_len;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    emit_eval_prologue(&mut out);
    writeln!(out, "    sub.rn.f32 %ft0, %f_x, %f_m;").unwrap();
    writeln!(out, "    mul.rn.f32 %ft0, %ft0, 0f3FB8AA3B;").unwrap();
    writeln!(out, "    ex2.approx.f32 %f_x, %ft0;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_x, %f_x, %f_inv_l;").unwrap();
    emit_byte_addr_from_u32(&mut out, "%rd_out", "%r_col", out_eb, "%rd_addr");
    emit_store_epilogue_scalar(
        &mut out,
        stage.epilogue,
        "%f_x",
        "%rd_addr",
        "%ft0",
        "%ft1",
        "%ft2",
        "%h0",
        "%s0",
        "%p1",
    );
    writeln!(out, "    add.u32 %r_col, %r_col, {REDUCTION_THREADS};").unwrap();
    writeln!(out, "    bra P2_LOOP;").unwrap();
    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled fused `Softmax` PTX kernel.
#[derive(Debug, Clone)]
pub struct SoftmaxKernel {
    kernel: PtxKernel,
    name: String,
    target: TargetArch,
    num_rows: u32,
    row_len: u32,
    num_inputs: usize,
    reg_cached: bool,
    smem_bytes: u32,
}

impl SoftmaxKernel {
    pub fn compile(
        ctx: &DeviceContext,
        stage: &SoftmaxStage,
        name: &str,
        target: TargetArch,
    ) -> Result<Self> {
        let (ptx, reg_cached) = emit_softmax_ptx(stage, name, target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(name)?;
        Ok(Self {
            kernel,
            name: name.to_string(),
            target,
            num_rows: stage.num_rows as u32,
            row_len: stage.row_len as u32,
            num_inputs: stage.prologue.inputs.len(),
            reg_cached,
            smem_bytes: if reg_cached { 32 } else { 64 },
        })
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn is_reg_cached(&self) -> bool {
        self.reg_cached
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, REDUCTION_THREADS, self.jit_stats(), self.smem_bytes)
    }

    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        inputs: &[BufferSlice],
        output: BufferSlice,
    ) -> Result<()> {
        if inputs.len() != self.num_inputs {
            return Err(CodegenError::InvalidLaunch(format!(
                "{}: expected {} prologue inputs, got {}",
                self.name,
                self.num_inputs,
                inputs.len()
            )));
        }
        if self.num_rows == 0 || self.row_len == 0 {
            return Ok(());
        }

        let mut in_ptrs: Vec<u64> = Vec::with_capacity(self.num_inputs);
        for &s in inputs {
            in_ptrs.push(arena.device_ptr(s)?);
        }
        let mut out_ptr = arena.device_ptr(output)?;
        let mut row_len = self.row_len;

        let mut params: Vec<*mut c_void> = Vec::with_capacity(self.num_inputs + 2);
        for p in &mut in_ptrs {
            params.push(p as *mut u64 as *mut c_void);
        }
        params.push(&mut out_ptr as *mut u64 as *mut c_void);
        params.push(&mut row_len as *mut u32 as *mut c_void);

        unsafe {
            self.kernel.launch(
                stream,
                [self.num_rows, 1, 1],
                [REDUCTION_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 3. CrossEntropyKernel (True 1-Pass Shift-Invariant Online)
// ============================================================================

/// Emit PTX for true 1-pass shift-invariant online [`CrossEntropyStage`].
pub fn emit_cross_entropy_ptx(
    stage: &CrossEntropyStage,
    kernel_name: &str,
    target: TargetArch,
) -> String {
    let mut out = String::with_capacity(4096);
    let use_v4 = stage.vocab_size > 0 && stage.vocab_size.is_multiple_of(4);
    let out_eb = stage.epilogue.output_elem_bytes();

    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 p_logits,").unwrap();
    writeln!(out, "    .param .u64 p_target,").unwrap();
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u32 p_vocab").unwrap();
    writeln!(out, ") {{").unwrap();
    // 4 arrays of 8 floats = 128 B SMEM (m[8], l[8], T[8], S[8])
    writeln!(out, "    .shared .align 16 .b8 smem[128];").unwrap();

    writeln!(out, "    .reg .pred %p<4>, %p_red0, %p_mge, %p_meq, %p_tz;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_row, %r_lane, %r_warp, %r_vocab, %r_col;").unwrap();
    writeln!(out, "    .reg .u32 %r_shfl, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    .reg .s32 %s0;").unwrap();
    writeln!(out, "    .reg .b16 %h0;").unwrap();
    writeln!(out, "    .reg .f32 %f_m, %f_l, %f_T, %f_S, %f_one, %f_zero;").unwrap();
    writeln!(out, "    .reg .f32 %f_pm, %f_pl, %f_pT, %f_pS;").unwrap();
    writeln!(out, "    .reg .f32 %f_mhi, %f_mlo, %f_lhi, %f_llo, %f_thi, %f_tlo, %f_shi, %f_slo;").unwrap();
    writeln!(out, "    .reg .f32 %f_diff, %f_sc, %f_tsh, %f_ce, %ft0, %ft1, %ft2;").unwrap();
    if use_v4 {
        writeln!(out, "    .reg .f32 %fx0, %fx1, %fx2, %fx3, %ftg0, %ftg1, %ftg2, %ftg3;").unwrap();
    } else {
        writeln!(out, "    .reg .f32 %fx0, %ftg0;").unwrap();
    }
    writeln!(out, "    .reg .u64 %rd_x, %rd_t, %rd_out, %rd_row_off, %rd_addr;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_x, [p_logits];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_t, [p_target];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();
    writeln!(out, "    ld.param.u32 %r_vocab, [p_vocab];").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_row, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_row_off, %r_row, %r_vocab;").unwrap();
    writeln!(out, "    shl.b64 %rd_row_off, %rd_row_off, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_x, %rd_x, %rd_row_off;").unwrap();
    writeln!(out, "    add.u64 %rd_t, %rd_t, %rd_row_off;").unwrap();

    writeln!(out, "    mov.f32 %f_m, 0fFF800000;").unwrap();
    writeln!(out, "    mov.f32 %f_l, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %f_T, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %f_S, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %f_one, 0f3F800000;").unwrap();
    writeln!(out, "    mov.f32 %f_zero, 0f00000000;").unwrap();

    // Single streaming pass over [0, vocab_size)
    if use_v4 {
        writeln!(out, "    shl.b32 %r_col, %r_tid, 2;").unwrap();
        writeln!(out, "CE_LOOP:").unwrap();
        writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_vocab;").unwrap();
        writeln!(out, "    @%p0 bra CE_REDUCE;").unwrap();
        emit_byte_addr_from_u32(&mut out, "%rd_x", "%r_col", 4, "%rd_addr");
        writeln!(out, "    ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_addr];").unwrap();
        emit_byte_addr_from_u32(&mut out, "%rd_t", "%r_col", 4, "%rd_addr");
        writeln!(out, "    ld.global.v4.f32 {{%ftg0, %ftg1, %ftg2, %ftg3}}, [%rd_addr];").unwrap();
        for lane in 0..4 {
            emit_online_merge_ce(
                &mut out,
                "%f_m",
                "%f_l",
                "%f_T",
                "%f_S",
                &format!("%fx{lane}"),
                "%f_one",
                &format!("%ftg{lane}"),
                "%f_zero",
            );
        }
        writeln!(out, "    add.u32 %r_col, %r_col, {};", REDUCTION_THREADS * 4).unwrap();
        writeln!(out, "    bra CE_LOOP;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_col, %r_tid;").unwrap();
        writeln!(out, "CE_LOOP:").unwrap();
        writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_vocab;").unwrap();
        writeln!(out, "    @%p0 bra CE_REDUCE;").unwrap();
        emit_byte_addr_from_u32(&mut out, "%rd_x", "%r_col", 4, "%rd_addr");
        writeln!(out, "    ld.global.f32 %fx0, [%rd_addr];").unwrap();
        emit_byte_addr_from_u32(&mut out, "%rd_t", "%r_col", 4, "%rd_addr");
        writeln!(out, "    ld.global.f32 %ftg0, [%rd_addr];").unwrap();
        emit_online_merge_ce(
            &mut out,
            "%f_m",
            "%f_l",
            "%f_T",
            "%f_S",
            "%fx0",
            "%f_one",
            "%ftg0",
            "%f_zero",
        );
        writeln!(out, "    add.u32 %r_col, %r_col, {REDUCTION_THREADS};").unwrap();
        writeln!(out, "    bra CE_LOOP;").unwrap();
    }

    // Intra-warp merge of (m, l, T, S)
    writeln!(out, "CE_REDUCE:").unwrap();
    for delta in [16u32, 8, 4, 2, 1] {
        for (src, peer) in [
            ("%f_m", "%f_pm"),
            ("%f_l", "%f_pl"),
            ("%f_T", "%f_pT"),
            ("%f_S", "%f_pS"),
        ] {
            writeln!(out, "    mov.b32 %r_shfl, {src};").unwrap();
            writeln!(
                out,
                "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
            )
            .unwrap();
            writeln!(out, "    mov.b32 {peer}, %r_shfl;").unwrap();
        }
        emit_online_merge_ce(
            &mut out, "%f_m", "%f_l", "%f_T", "%f_S", "%f_pm", "%f_pl", "%f_pT", "%f_pS",
        );
    }

    // Store warp leaders to 128 B SMEM
    writeln!(out, "    setp.eq.u32 %p_red0, %r_lane, 0;").unwrap();
    writeln!(out, "    @!%p_red0 bra CE_SKIP_ST;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_warp, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff], %f_m;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff+32], %f_l;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff+64], %f_T;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff+96], %f_S;").unwrap();
    writeln!(out, "CE_SKIP_ST:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    // Warp 0 merges 8 warps
    writeln!(out, "    setp.ne.u32 %p_red0, %r_warp, 0;").unwrap();
    writeln!(out, "    @%p_red0 bra DONE;").unwrap();
    writeln!(out, "    mov.f32 %f_m, 0fFF800000;").unwrap();
    writeln!(out, "    mov.f32 %f_l, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %f_T, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %f_S, 0f00000000;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_red0, %r_lane, {WARPS_PER_BLOCK};").unwrap();
    writeln!(out, "    @!%p_red0 bra CE_W0_SHFL;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_lane, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    ld.shared.f32 %f_m, [%r_soff];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_l, [%r_soff+32];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_T, [%r_soff+64];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_S, [%r_soff+96];").unwrap();
    writeln!(out, "CE_W0_SHFL:").unwrap();
    for delta in [4u32, 2, 1] {
        for (src, peer) in [
            ("%f_m", "%f_pm"),
            ("%f_l", "%f_pl"),
            ("%f_T", "%f_pT"),
            ("%f_S", "%f_pS"),
        ] {
            writeln!(out, "    mov.b32 %r_shfl, {src};").unwrap();
            writeln!(
                out,
                "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
            )
            .unwrap();
            writeln!(out, "    mov.b32 {peer}, %r_shfl;").unwrap();
        }
        emit_online_merge_ce(
            &mut out, "%f_m", "%f_l", "%f_T", "%f_S", "%f_pm", "%f_pl", "%f_pT", "%f_pS",
        );
    }

    // Thread 0 writes CE = (T == 0 ? 0 : ln(l) * T) - S, scaled & epilogued
    writeln!(out, "    setp.ne.u32 %p_red0, %r_lane, 0;").unwrap();
    writeln!(out, "    @%p_red0 bra DONE;").unwrap();
    writeln!(out, "    lg2.approx.f32 %ft0, %f_l;").unwrap();
    writeln!(out, "    mul.rn.f32 %ft0, %ft0, 0f3F317218;").unwrap();
    writeln!(out, "    mul.rn.f32 %ft0, %ft0, %f_T;").unwrap();
    writeln!(out, "    setp.eq.f32 %p_tz, %f_T, 0f00000000;").unwrap();
    writeln!(out, "    selp.f32 %ft0, 0f00000000, %ft0, %p_tz;").unwrap();
    writeln!(out, "    sub.rn.f32 %f_ce, %ft0, %f_S;").unwrap();
    if stage.scale != 1.0 {
        writeln!(out, "    mul.rn.f32 %f_ce, %f_ce, {};", f32_hex(stage.scale)).unwrap();
    }
    emit_byte_addr_from_u32(&mut out, "%rd_out", "%r_row", out_eb, "%rd_addr");
    emit_store_epilogue_scalar(
        &mut out,
        stage.epilogue,
        "%f_ce",
        "%rd_addr",
        "%ft0",
        "%ft1",
        "%ft2",
        "%h0",
        "%s0",
        "%p1",
    );

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled 1-pass shift-invariant online `CrossEntropy` PTX kernel.
#[derive(Debug, Clone)]
pub struct CrossEntropyKernel {
    kernel: PtxKernel,
    name: String,
    target: TargetArch,
    num_rows: u32,
    vocab_size: u32,
}

impl CrossEntropyKernel {
    pub fn compile(
        ctx: &DeviceContext,
        stage: &CrossEntropyStage,
        name: &str,
        target: TargetArch,
    ) -> Result<Self> {
        let ptx = emit_cross_entropy_ptx(stage, name, target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(name)?;
        Ok(Self {
            kernel,
            name: name.to_string(),
            target,
            num_rows: stage.num_rows as u32,
            vocab_size: stage.vocab_size as u32,
        })
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, REDUCTION_THREADS, self.jit_stats(), 128)
    }

    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        logits: BufferSlice,
        target: BufferSlice,
        output: BufferSlice,
    ) -> Result<()> {
        if self.num_rows == 0 || self.vocab_size == 0 {
            return Ok(());
        }
        let mut x_ptr = arena.device_ptr(logits)?;
        let mut t_ptr = arena.device_ptr(target)?;
        let mut out_ptr = arena.device_ptr(output)?;
        let mut vocab = self.vocab_size;

        let mut params = [
            &mut x_ptr as *mut u64 as *mut c_void,
            &mut t_ptr as *mut u64 as *mut c_void,
            &mut out_ptr as *mut u64 as *mut c_void,
            &mut vocab as *mut u32 as *mut c_void,
        ];

        unsafe {
            self.kernel.launch(
                stream,
                [self.num_rows, 1, 1],
                [REDUCTION_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 4. LogSoftmaxKernel
// ============================================================================

/// Emit PTX for [`LogSoftmaxStage`]. Returns `(ptx, used_reg_cached_fast_path)`.
pub fn emit_log_softmax_ptx(
    stage: &LogSoftmaxStage,
    kernel_name: &str,
    target: TargetArch,
) -> (String, bool) {
    let use_fast = stage.row_len > 0
        && stage.row_len <= REG_CACHE_MAX_ROW_LEN
        && stage.row_len.is_multiple_of(4);
    if use_fast {
        (emit_log_softmax_fast_ptx(stage, kernel_name, target), true)
    } else {
        (emit_log_softmax_online_ptx(stage, kernel_name, target), false)
    }
}

fn emit_log_softmax_fast_ptx(
    stage: &LogSoftmaxStage,
    kernel_name: &str,
    target: TargetArch,
) -> String {
    let mut out = String::with_capacity(4096);
    let k_iters = stage.row_len.div_ceil((REDUCTION_THREADS as usize) * 4);
    let out_eb = stage.epilogue.output_elem_bytes();

    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 p_in,").unwrap();
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u32 p_row_len").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[32];").unwrap();

    writeln!(out, "    .reg .pred %p<4>, %p_red0, %p_red1;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_row, %r_lane, %r_warp, %r_row_len, %r_col;").unwrap();
    writeln!(out, "    .reg .u32 %r_shfl, %r_smem, %r_soff, %r_u0, %r_u1;").unwrap();
    writeln!(out, "    .reg .s32 %s0;").unwrap();
    writeln!(out, "    .reg .b16 %h0, %h1;").unwrap();
    writeln!(out, "    .reg .f32 %f_m, %f_l, %f_lse, %f_peer, %ft0, %ft1, %ft2;").unwrap();
    for it in 0..k_iters {
        writeln!(out, "    .reg .f32 %fx{it}_0, %fx{it}_1, %fx{it}_2, %fx{it}_3;").unwrap();
    }
    writeln!(out, "    .reg .u64 %rd_in, %rd_out, %rd_row_off_f32, %rd_row_off_out, %rd_addr;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_in, [p_in];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();
    writeln!(out, "    ld.param.u32 %r_row_len, [p_row_len];").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_row, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_row_off_f32, %r_row, %r_row_len;").unwrap();
    writeln!(out, "    shl.b64 %rd_row_off_f32, %rd_row_off_f32, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_in, %rd_in, %rd_row_off_f32;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_row_off_out, %r_row, %r_row_len;").unwrap();
    if out_eb == 4 {
        writeln!(out, "    shl.b64 %rd_row_off_out, %rd_row_off_out, 2;").unwrap();
    } else if out_eb == 2 {
        writeln!(out, "    shl.b64 %rd_row_off_out, %rd_row_off_out, 1;").unwrap();
    }
    writeln!(out, "    add.u64 %rd_out, %rd_out, %rd_row_off_out;").unwrap();

    writeln!(out, "    mov.f32 %f_m, 0fFF800000;").unwrap();
    for it in 0..k_iters {
        let base_elem = (it as u32) * REDUCTION_THREADS * 4;
        writeln!(out, "    shl.b32 %r_col, %r_tid, 2;").unwrap();
        if base_elem > 0 {
            writeln!(out, "    add.u32 %r_col, %r_col, {base_elem};").unwrap();
        }
        writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_row_len;").unwrap();
        writeln!(out, "    @%p0 bra LD_SKIP_{it};").unwrap();
        emit_byte_addr_from_u32(&mut out, "%rd_in", "%r_col", 4, "%rd_addr");
        writeln!(
            out,
            "    ld.global.v4.f32 {{%fx{it}_0, %fx{it}_1, %fx{it}_2, %fx{it}_3}}, [%rd_addr];"
        )
        .unwrap();
        for lane in 0..4 {
            writeln!(out, "    max.f32 %f_m, %f_m, %fx{it}_{lane};").unwrap();
        }
        writeln!(out, "LD_SKIP_{it}:").unwrap();
    }

    emit_cta_reduce_scalar(&mut out, ReduceKind::Max, "%f_m", "LSM_MAX", true);

    writeln!(out, "    mov.f32 %f_l, 0f00000000;").unwrap();
    for it in 0..k_iters {
        let base_elem = (it as u32) * REDUCTION_THREADS * 4;
        writeln!(out, "    shl.b32 %r_col, %r_tid, 2;").unwrap();
        if base_elem > 0 {
            writeln!(out, "    add.u32 %r_col, %r_col, {base_elem};").unwrap();
        }
        writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_row_len;").unwrap();
        writeln!(out, "    @%p0 bra EXP_SKIP_{it};").unwrap();
        for lane in 0..4 {
            writeln!(out, "    sub.rn.f32 %ft0, %fx{it}_{lane}, %f_m;").unwrap();
            writeln!(out, "    mul.rn.f32 %ft0, %ft0, 0f3FB8AA3B;").unwrap();
            writeln!(out, "    ex2.approx.f32 %ft0, %ft0;").unwrap();
            writeln!(out, "    add.rn.f32 %f_l, %f_l, %ft0;").unwrap();
        }
        writeln!(out, "EXP_SKIP_{it}:").unwrap();
    }

    emit_cta_reduce_scalar(&mut out, ReduceKind::Sum, "%f_l", "LSM_SUM", true);
    // lse = m + ln(l)
    writeln!(out, "    lg2.approx.f32 %ft0, %f_l;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_lse, %ft0, 0f3F317218, %f_m;").unwrap();

    for it in 0..k_iters {
        let base_elem = (it as u32) * REDUCTION_THREADS * 4;
        writeln!(out, "    shl.b32 %r_col, %r_tid, 2;").unwrap();
        if base_elem > 0 {
            writeln!(out, "    add.u32 %r_col, %r_col, {base_elem};").unwrap();
        }
        writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_row_len;").unwrap();
        writeln!(out, "    @%p0 bra ST_SKIP_{it};").unwrap();
        for lane in 0..4 {
            writeln!(out, "    sub.rn.f32 %fx{it}_{lane}, %fx{it}_{lane}, %f_lse;").unwrap();
        }
        emit_byte_addr_from_u32(&mut out, "%rd_out", "%r_col", out_eb, "%rd_addr");
        let vals = [
            format!("%fx{it}_0"),
            format!("%fx{it}_1"),
            format!("%fx{it}_2"),
            format!("%fx{it}_3"),
        ];
        emit_store_epilogue_v4(
            &mut out,
            stage.epilogue,
            [&vals[0], &vals[1], &vals[2], &vals[3]],
            "%rd_addr",
            "%ft0",
            "%ft1",
            "%ft2",
            "%h0",
            "%h1",
            "%r_u0",
            "%r_u1",
            "%s0",
            "%p1",
        );
        writeln!(out, "ST_SKIP_{it}:").unwrap();
    }

    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

fn emit_log_softmax_online_ptx(
    stage: &LogSoftmaxStage,
    kernel_name: &str,
    target: TargetArch,
) -> String {
    let mut out = String::with_capacity(3072);
    let out_eb = stage.epilogue.output_elem_bytes();

    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    writeln!(out, "    .param .u64 p_in,").unwrap();
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u32 p_row_len").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[64];").unwrap();

    writeln!(out, "    .reg .pred %p<4>, %p_red0, %p_mge, %p_meq;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_row, %r_lane, %r_warp, %r_row_len, %r_col;").unwrap();
    writeln!(out, "    .reg .u32 %r_shfl, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    .reg .s32 %s0;").unwrap();
    writeln!(out, "    .reg .b16 %h0;").unwrap();
    writeln!(out, "    .reg .f32 %f_m, %f_l, %f_lse, %f_x, %f_one, %f_pm, %f_pl;").unwrap();
    writeln!(out, "    .reg .f32 %f_mhi, %f_mlo, %f_lhi, %f_llo, %f_diff, %f_sc, %ft0, %ft1, %ft2;").unwrap();
    writeln!(out, "    .reg .u64 %rd_in, %rd_out, %rd_row_off_f32, %rd_row_off_out, %rd_addr;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_in, [p_in];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();
    writeln!(out, "    ld.param.u32 %r_row_len, [p_row_len];").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_row, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_row_off_f32, %r_row, %r_row_len;").unwrap();
    writeln!(out, "    shl.b64 %rd_row_off_f32, %rd_row_off_f32, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_in, %rd_in, %rd_row_off_f32;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_row_off_out, %r_row, %r_row_len;").unwrap();
    if out_eb == 4 {
        writeln!(out, "    shl.b64 %rd_row_off_out, %rd_row_off_out, 2;").unwrap();
    } else if out_eb == 2 {
        writeln!(out, "    shl.b64 %rd_row_off_out, %rd_row_off_out, 1;").unwrap();
    }
    writeln!(out, "    add.u64 %rd_out, %rd_out, %rd_row_off_out;").unwrap();

    writeln!(out, "    mov.f32 %f_m, 0fFF800000;").unwrap();
    writeln!(out, "    mov.f32 %f_l, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %f_one, 0f3F800000;").unwrap();
    writeln!(out, "    mov.u32 %r_col, %r_tid;").unwrap();
    writeln!(out, "P1_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_row_len;").unwrap();
    writeln!(out, "    @%p0 bra P1_DONE;").unwrap();
    emit_byte_addr_from_u32(&mut out, "%rd_in", "%r_col", 4, "%rd_addr");
    writeln!(out, "    ld.global.f32 %f_x, [%rd_addr];").unwrap();
    emit_online_merge_ml(&mut out, "%f_m", "%f_l", "%f_x", "%f_one");
    writeln!(out, "    add.u32 %r_col, %r_col, {REDUCTION_THREADS};").unwrap();
    writeln!(out, "    bra P1_LOOP;").unwrap();
    writeln!(out, "P1_DONE:").unwrap();

    emit_cta_reduce_online_ml(&mut out, "%f_m", "%f_l", "LSM_ONL");
    writeln!(out, "    lg2.approx.f32 %ft0, %f_l;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_lse, %ft0, 0f3F317218, %f_m;").unwrap();

    writeln!(out, "    mov.u32 %r_col, %r_tid;").unwrap();
    writeln!(out, "P2_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_row_len;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    emit_byte_addr_from_u32(&mut out, "%rd_in", "%r_col", 4, "%rd_addr");
    writeln!(out, "    ld.global.f32 %f_x, [%rd_addr];").unwrap();
    writeln!(out, "    sub.rn.f32 %f_x, %f_x, %f_lse;").unwrap();
    emit_byte_addr_from_u32(&mut out, "%rd_out", "%r_col", out_eb, "%rd_addr");
    emit_store_epilogue_scalar(
        &mut out,
        stage.epilogue,
        "%f_x",
        "%rd_addr",
        "%ft0",
        "%ft1",
        "%ft2",
        "%h0",
        "%s0",
        "%p1",
    );
    writeln!(out, "    add.u32 %r_col, %r_col, {REDUCTION_THREADS};").unwrap();
    writeln!(out, "    bra P2_LOOP;").unwrap();
    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled fused `LogSoftmax` PTX kernel.
#[derive(Debug, Clone)]
pub struct LogSoftmaxKernel {
    kernel: PtxKernel,
    name: String,
    target: TargetArch,
    num_rows: u32,
    row_len: u32,
    reg_cached: bool,
    smem_bytes: u32,
}

impl LogSoftmaxKernel {
    pub fn compile(
        ctx: &DeviceContext,
        stage: &LogSoftmaxStage,
        name: &str,
        target: TargetArch,
    ) -> Result<Self> {
        let (ptx, reg_cached) = emit_log_softmax_ptx(stage, name, target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(name)?;
        Ok(Self {
            kernel,
            name: name.to_string(),
            target,
            num_rows: stage.num_rows as u32,
            row_len: stage.row_len as u32,
            reg_cached,
            smem_bytes: if reg_cached { 32 } else { 64 },
        })
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn is_reg_cached(&self) -> bool {
        self.reg_cached
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, REDUCTION_THREADS, self.jit_stats(), self.smem_bytes)
    }

    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        input: BufferSlice,
        output: BufferSlice,
    ) -> Result<()> {
        if self.num_rows == 0 || self.row_len == 0 {
            return Ok(());
        }
        let mut in_ptr = arena.device_ptr(input)?;
        let mut out_ptr = arena.device_ptr(output)?;
        let mut row_len = self.row_len;

        let mut params = [
            &mut in_ptr as *mut u64 as *mut c_void,
            &mut out_ptr as *mut u64 as *mut c_void,
            &mut row_len as *mut u32 as *mut c_void,
        ];

        unsafe {
            self.kernel.launch(
                stream,
                [self.num_rows, 1, 1],
                [REDUCTION_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 5. GeneralReductionKernel (Inner-Contiguous v4 CTA + Arbitrary Axes)
// ============================================================================

/// Execution strategy chosen for a [`GeneralReductionStage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneralReductionMode {
    /// Inner-contiguous suffix axes, 1 CTA per output element, `v4` loads.
    InnerContiguousV4,
    /// Inner-contiguous suffix axes, 1 CTA per output element, scalar coalesced loads.
    InnerContiguousScalar,
    /// Arbitrary axes, 1 thread per output element (grid-stride over `outer_size`).
    ArbitraryPerThread,
    /// Arbitrary axes, 1 CTA per output element (warp-shuffle over `reduce_size`).
    ArbitraryPerCta,
}

fn is_suffix_axes(rank: usize, axes: &[usize]) -> bool {
    let k = axes.len();
    if k == 0 || k > rank {
        return false;
    }
    let start = rank - k;
    axes.iter().enumerate().all(|(i, &ax)| ax == start + i)
}

fn select_general_reduction_mode(stage: &GeneralReductionStage) -> (GeneralReductionMode, usize, usize) {
    let rank = stage.in_shape.len();
    let mut is_red = vec![false; rank];
    for &ax in &stage.axes {
        is_red[ax] = true;
    }
    let outer_size: usize = stage
        .in_shape
        .iter()
        .enumerate()
        .filter(|(d, _)| !is_red[*d])
        .map(|(_, &dim)| dim)
        .product();
    let reduce_size: usize = stage
        .in_shape
        .iter()
        .enumerate()
        .filter(|(d, _)| is_red[*d])
        .map(|(_, &dim)| dim)
        .product();

    let suffix = is_suffix_axes(rank, &stage.axes);
    let prologue_contig = stage
        .prologue
        .inputs
        .iter()
        .all(|inp| is_scalar_broadcast(&inp.meta) || inp.meta.is_contiguous());

    if suffix && prologue_contig {
        let v4_ok = reduce_size > 0
            && reduce_size.is_multiple_of(4)
            && stage
                .prologue
                .inputs
                .iter()
                .all(|inp| is_scalar_broadcast(&inp.meta) || inp.meta.offset.is_multiple_of(4));
        let mode = if v4_ok {
            GeneralReductionMode::InnerContiguousV4
        } else {
            GeneralReductionMode::InnerContiguousScalar
        };
        (mode, outer_size, reduce_size)
    } else if outer_size >= 256 || reduce_size <= 32 {
        (GeneralReductionMode::ArbitraryPerThread, outer_size, reduce_size)
    } else {
        (GeneralReductionMode::ArbitraryPerCta, outer_size, reduce_size)
    }
}

/// Emit post-reduction epilogue (`epilogue_dag` + `output_epilogue`) storing 1 element at
/// `outer_idx_reg` into `%rd_out`.
fn emit_reduction_epilogue_store(
    out: &mut String,
    stage: &GeneralReductionStage,
    acc_reg: &str,
    outer_idx_reg: &str,
) {
    let out_eb = stage.output_epilogue.output_elem_bytes();
    if let Some(ep_dag) = &stage.epilogue_dag {
        // Load epilogue external inputs at `outer_idx_reg`
        let ep_needs_coords = ep_dag
            .inputs
            .iter()
            .any(|inp| !is_scalar_broadcast(&inp.meta) && !inp.meta.is_contiguous());
        if ep_needs_coords && !stage.out_shape.is_empty() {
            emit_coord_decomp(out, &stage.out_shape, outer_idx_reg, "%rec", "%r_rem");
        }
        for (i, inp) in ep_dag.inputs.iter().enumerate() {
            let eb = fixed_elem_bytes(inp.meta.dtype);
            if is_scalar_broadcast(&inp.meta) {
                let off_b = (inp.meta.offset * eb) as u64;
                if off_b == 0 {
                    writeln!(out, "    mov.u64 %rd_addr, %rd_epin{i};").unwrap();
                } else {
                    writeln!(out, "    add.u64 %rd_addr, %rd_epin{i}, {off_b};").unwrap();
                }
            } else if inp.meta.is_contiguous() {
                if inp.meta.offset == 0 {
                    emit_byte_addr_from_u32(out, &format!("%rd_epin{i}"), outer_idx_reg, eb, "%rd_addr");
                } else {
                    writeln!(
                        out,
                        "    add.u32 %r_off, {outer_idx_reg}, {};",
                        inp.meta.offset as u32
                    )
                    .unwrap();
                    emit_byte_addr_from_u32(out, &format!("%rd_epin{i}"), "%r_off", eb, "%rd_addr");
                }
            } else {
                emit_strided_elem_offset(out, &inp.meta, "%rec", "%r_off");
                emit_byte_addr_from_u32(out, &format!("%rd_epin{i}"), "%r_off", eb, "%rd_addr");
            }
            emit_load_scalar_f32(out, inp.meta.dtype, "%rd_addr", &format!("%fepin{i}"), "%h0", "%s0");
        }
        for (op_idx, op) in ep_dag.ops.iter().enumerate() {
            let dst = format!("%fepssa{op_idx}");
            emit_scalar_op(
                out,
                op,
                &dst,
                |k| format!("%fepssa{k}"),
                |inp_idx| format!("%fepin{inp_idx}"),
                Some(acc_reg),
                "%ft0",
                "%ft1",
                "%ft2",
                "%h0",
                "%s0",
                "%p1",
            );
        }
        writeln!(out, "    mov.f32 {acc_reg}, %fepssa{};", ep_dag.root).unwrap();
    }

    emit_byte_addr_from_u32(out, "%rd_out", outer_idx_reg, out_eb, "%rd_addr");
    emit_store_epilogue_scalar(
        out,
        stage.output_epilogue,
        acc_reg,
        "%rd_addr",
        "%ft0",
        "%ft1",
        "%ft2",
        "%h0",
        "%s0",
        "%p1",
    );
}

fn emit_epilogue_decls(out: &mut String, stage: &GeneralReductionStage, ep_dag: &ScalarDag) {
    for i in 0..ep_dag.inputs.len() {
        writeln!(out, "    .reg .u64 %rd_epin{i};").unwrap();
        writeln!(out, "    .reg .f32 %fepin{i};").unwrap();
    }
    if !ep_dag.ops.is_empty() {
        writeln!(out, "    .reg .f32 %fepssa<{}>;", ep_dag.ops.len()).unwrap();
    }
    let ep_needs_coords = ep_dag
        .inputs
        .iter()
        .any(|inp| !is_scalar_broadcast(&inp.meta) && !inp.meta.is_contiguous());
    if ep_needs_coords {
        for d in 0..stage.out_shape.len() {
            writeln!(out, "    .reg .u32 %rec{d};").unwrap();
        }
    }
}

/// Emit PTX for [`GeneralReductionStage`].
pub fn emit_general_reduction_ptx(
    stage: &GeneralReductionStage,
    kernel_name: &str,
    target: TargetArch,
) -> (String, GeneralReductionMode, usize, usize) {
    let (mode, outer_size, reduce_size) = select_general_reduction_mode(stage);
    let ptx = match mode {
        GeneralReductionMode::InnerContiguousV4 | GeneralReductionMode::InnerContiguousScalar => {
            emit_general_inner_ptx(
                stage,
                kernel_name,
                target,
                mode == GeneralReductionMode::InnerContiguousV4,
            )
        }
        GeneralReductionMode::ArbitraryPerThread | GeneralReductionMode::ArbitraryPerCta => {
            emit_general_arbitrary_ptx(
                stage,
                kernel_name,
                target,
                mode == GeneralReductionMode::ArbitraryPerCta,
                outer_size,
                reduce_size,
            )
        }
    };
    (ptx, mode, outer_size, reduce_size)
}

fn emit_general_inner_ptx(
    stage: &GeneralReductionStage,
    kernel_name: &str,
    target: TargetArch,
    use_v4: bool,
) -> String {
    let mut out = String::with_capacity(4096);
    let num_pin = stage.prologue.inputs.len();
    let num_ein = stage.epilogue_dag.as_ref().map_or(0, |d| d.inputs.len());
    let num_pops = stage.prologue.ops.len();
    let is_scalar: Vec<bool> = stage
        .prologue
        .inputs
        .iter()
        .map(|i| is_scalar_broadcast(&i.meta))
        .collect();

    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    for i in 0..num_pin {
        writeln!(out, "    .param .u64 p_in{i},").unwrap();
    }
    for i in 0..num_ein {
        writeln!(out, "    .param .u64 p_epin{i},").unwrap();
    }
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u32 p_reduce_size").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[32];").unwrap();

    writeln!(out, "    .reg .pred %p<4>, %p_red0, %p_red1;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_row, %r_lane, %r_warp, %r_rsize, %r_col;").unwrap();
    writeln!(out, "    .reg .u32 %r_base, %r_flat, %r_off, %r_rem, %r_shfl, %r_smem, %r_soff, %r_u0, %r_u1;").unwrap();
    writeln!(out, "    .reg .s32 %s0, %s1;").unwrap();
    writeln!(out, "    .reg .b16 %h0, %h1;").unwrap();
    writeln!(out, "    .reg .f32 %f_acc, %f_peer, %ft0, %ft1, %ft2;").unwrap();
    writeln!(out, "    .reg .u64 %rd_out, %rd_addr;").unwrap();

    for (i, &is_sc) in is_scalar.iter().enumerate() {
        writeln!(out, "    .reg .u64 %rd_in{i};").unwrap();
        if use_v4 && !is_sc {
            writeln!(out, "    .reg .f32 %fin{i}_0, %fin{i}_1, %fin{i}_2, %fin{i}_3;").unwrap();
        } else {
            writeln!(out, "    .reg .f32 %fin{i}_0;").unwrap();
        }
    }
    if num_pops > 0 {
        writeln!(out, "    .reg .f32 %fssa<{num_pops}>;").unwrap();
    }
    if let Some(ep) = &stage.epilogue_dag {
        emit_epilogue_decls(&mut out, stage, ep);
    }

    for i in 0..num_pin {
        writeln!(out, "    ld.param.u64 %rd_in{i}, [p_in{i}];").unwrap();
    }
    for i in 0..num_ein {
        writeln!(out, "    ld.param.u64 %rd_epin{i}, [p_epin{i}];").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();
    writeln!(out, "    ld.param.u32 %r_rsize, [p_reduce_size];").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_row, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_base, %r_row, %r_rsize;").unwrap();

    // Hoist scalar prologue inputs
    for (i, inp) in stage.prologue.inputs.iter().enumerate() {
        if is_scalar[i] {
            let eb = fixed_elem_bytes(inp.meta.dtype);
            let off_b = (inp.meta.offset * eb) as u64;
            if off_b == 0 {
                writeln!(out, "    mov.u64 %rd_addr, %rd_in{i};").unwrap();
            } else {
                writeln!(out, "    add.u64 %rd_addr, %rd_in{i}, {off_b};").unwrap();
            }
            emit_load_scalar_f32(&mut out, inp.meta.dtype, "%rd_addr", &format!("%fin{i}_0"), "%h0", "%s0");
        }
    }

    let ident = match stage.kind {
        ReduceKind::Sum => "0f00000000",
        ReduceKind::Max => "0fFF800000",
    };
    writeln!(out, "    mov.f32 %f_acc, {ident};").unwrap();

    let emit_accum = |o: &mut String, val: &str| match stage.kind {
        ReduceKind::Sum => {
            writeln!(o, "    add.rn.f32 %f_acc, %f_acc, {val};").unwrap();
        }
        ReduceKind::Max => {
            writeln!(o, "    setp.nan.f32 %p_red1, %f_acc, {val};").unwrap();
            writeln!(o, "    max.f32 %f_acc, %f_acc, {val};").unwrap();
            writeln!(o, "    selp.f32 %f_acc, 0f7FC00000, %f_acc, %p_red1;").unwrap();
        }
    };

    if use_v4 {
        writeln!(out, "    shl.b32 %r_col, %r_tid, 2;").unwrap();
        writeln!(out, "RED_LOOP:").unwrap();
        writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_rsize;").unwrap();
        writeln!(out, "    @%p0 bra RED_CTA;").unwrap();
        writeln!(out, "    add.u32 %r_flat, %r_base, %r_col;").unwrap();
        for (i, inp) in stage.prologue.inputs.iter().enumerate() {
            if is_scalar[i] {
                continue;
            }
            let eb = fixed_elem_bytes(inp.meta.dtype);
            if inp.meta.offset == 0 {
                emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_flat", eb, "%rd_addr");
            } else {
                writeln!(out, "    add.u32 %r_off, %r_flat, {};", inp.meta.offset as u32).unwrap();
                emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
            }
            let d = [
                format!("%fin{i}_0"),
                format!("%fin{i}_1"),
                format!("%fin{i}_2"),
                format!("%fin{i}_3"),
            ];
            emit_load_v4_f32(
                &mut out,
                inp.meta.dtype,
                "%rd_addr",
                [&d[0], &d[1], &d[2], &d[3]],
                "%r_u0",
                "%r_u1",
                "%h0",
                "%h1",
                "%s0",
                "%s1",
            );
        }
        for lane in 0..4 {
            for (op_idx, op) in stage.prologue.ops.iter().enumerate() {
                let dst = format!("%fssa{op_idx}");
                emit_scalar_op(
                    &mut out,
                    op,
                    &dst,
                    |k| format!("%fssa{k}"),
                    |inp_idx| {
                        if is_scalar[inp_idx] {
                            format!("%fin{inp_idx}_0")
                        } else {
                            format!("%fin{inp_idx}_{lane}")
                        }
                    },
                    None,
                    "%ft0",
                    "%ft1",
                    "%ft2",
                    "%h0",
                    "%s0",
                    "%p1",
                );
            }
            emit_accum(&mut out, &format!("%fssa{}", stage.prologue.root));
        }
        writeln!(out, "    add.u32 %r_col, %r_col, {};", REDUCTION_THREADS * 4).unwrap();
        writeln!(out, "    bra RED_LOOP;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_col, %r_tid;").unwrap();
        writeln!(out, "RED_LOOP:").unwrap();
        writeln!(out, "    setp.ge.u32 %p0, %r_col, %r_rsize;").unwrap();
        writeln!(out, "    @%p0 bra RED_CTA;").unwrap();
        writeln!(out, "    add.u32 %r_flat, %r_base, %r_col;").unwrap();
        for (i, inp) in stage.prologue.inputs.iter().enumerate() {
            if is_scalar[i] {
                continue;
            }
            let eb = fixed_elem_bytes(inp.meta.dtype);
            if inp.meta.offset == 0 {
                emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_flat", eb, "%rd_addr");
            } else {
                writeln!(out, "    add.u32 %r_off, %r_flat, {};", inp.meta.offset as u32).unwrap();
                emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
            }
            emit_load_scalar_f32(&mut out, inp.meta.dtype, "%rd_addr", &format!("%fin{i}_0"), "%h0", "%s0");
        }
        for (op_idx, op) in stage.prologue.ops.iter().enumerate() {
            let dst = format!("%fssa{op_idx}");
            emit_scalar_op(
                &mut out,
                op,
                &dst,
                |k| format!("%fssa{k}"),
                |inp_idx| format!("%fin{inp_idx}_0"),
                None,
                "%ft0",
                "%ft1",
                "%ft2",
                "%h0",
                "%s0",
                "%p1",
            );
        }
        emit_accum(&mut out, &format!("%fssa{}", stage.prologue.root));
        writeln!(out, "    add.u32 %r_col, %r_col, {REDUCTION_THREADS};").unwrap();
        writeln!(out, "    bra RED_LOOP;").unwrap();
    }

    writeln!(out, "RED_CTA:").unwrap();
    emit_cta_reduce_scalar(&mut out, stage.kind, "%f_acc", "GEN_RED", false);

    // Thread 0 applies epilogue and stores
    writeln!(out, "    setp.ne.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    emit_reduction_epilogue_store(&mut out, stage, "%f_acc", "%r_row");

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

fn emit_general_arbitrary_ptx(
    stage: &GeneralReductionStage,
    kernel_name: &str,
    target: TargetArch,
    per_cta: bool,
    outer_size: usize,
    reduce_size: usize,
) -> String {
    let mut out = String::with_capacity(4096);
    let rank = stage.in_shape.len();
    let mut is_red = vec![false; rank];
    for &ax in &stage.axes {
        is_red[ax] = true;
    }
    let outer_axes: Vec<usize> = (0..rank).filter(|&d| !is_red[d]).collect();
    let red_axes: Vec<usize> = (0..rank).filter(|&d| is_red[d]).collect();
    let outer_dims: Vec<usize> = outer_axes.iter().map(|&d| stage.in_shape[d]).collect();
    let red_dims: Vec<usize> = red_axes.iter().map(|&d| stage.in_shape[d]).collect();

    let num_pin = stage.prologue.inputs.len();
    let num_ein = stage.epilogue_dag.as_ref().map_or(0, |d| d.inputs.len());
    let num_pops = stage.prologue.ops.len();
    let is_scalar: Vec<bool> = stage
        .prologue
        .inputs
        .iter()
        .map(|i| is_scalar_broadcast(&i.meta))
        .collect();

    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    for i in 0..num_pin {
        writeln!(out, "    .param .u64 p_in{i},").unwrap();
    }
    for i in 0..num_ein {
        writeln!(out, "    .param .u64 p_epin{i},").unwrap();
    }
    writeln!(out, "    .param .u64 p_out").unwrap();
    writeln!(out, ") {{").unwrap();
    if per_cta {
        writeln!(out, "    .shared .align 16 .b8 smem[32];").unwrap();
    }

    writeln!(out, "    .reg .pred %p<4>, %p_red0, %p_red1;").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_bid, %r_gdim, %r_oidx, %r_ostride, %r_ridx;").unwrap();
    writeln!(out, "    .reg .u32 %r_rem, %r_off, %r_lane, %r_warp, %r_shfl, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    .reg .s32 %s0;").unwrap();
    writeln!(out, "    .reg .b16 %h0;").unwrap();
    writeln!(out, "    .reg .f32 %f_acc, %f_peer, %ft0, %ft1, %ft2;").unwrap();
    writeln!(out, "    .reg .u64 %rd_out, %rd_addr;").unwrap();

    for d in 0..rank {
        writeln!(out, "    .reg .u32 %rc{d};").unwrap();
    }
    for i in 0..outer_axes.len() {
        writeln!(out, "    .reg .u32 %roc{i};").unwrap();
    }
    for i in 0..red_axes.len() {
        writeln!(out, "    .reg .u32 %rrc{i};").unwrap();
    }
    for i in 0..num_pin {
        writeln!(out, "    .reg .u64 %rd_in{i};").unwrap();
        writeln!(out, "    .reg .f32 %fin{i};").unwrap();
    }
    if num_pops > 0 {
        writeln!(out, "    .reg .f32 %fssa<{num_pops}>;").unwrap();
    }
    if let Some(ep) = &stage.epilogue_dag {
        emit_epilogue_decls(&mut out, stage, ep);
    }

    for i in 0..num_pin {
        writeln!(out, "    ld.param.u64 %rd_in{i}, [p_in{i}];").unwrap();
    }
    for i in 0..num_ein {
        writeln!(out, "    ld.param.u64 %rd_epin{i}, [p_epin{i}];").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_gdim, %nctaid.x;").unwrap();

    // Hoist scalar prologue inputs
    for (i, inp) in stage.prologue.inputs.iter().enumerate() {
        if is_scalar[i] {
            let eb = fixed_elem_bytes(inp.meta.dtype);
            let off_b = (inp.meta.offset * eb) as u64;
            if off_b == 0 {
                writeln!(out, "    mov.u64 %rd_addr, %rd_in{i};").unwrap();
            } else {
                writeln!(out, "    add.u64 %rd_addr, %rd_in{i}, {off_b};").unwrap();
            }
            emit_load_scalar_f32(&mut out, inp.meta.dtype, "%rd_addr", &format!("%fin{i}"), "%h0", "%s0");
        }
    }

    let ident = match stage.kind {
        ReduceKind::Sum => "0f00000000",
        ReduceKind::Max => "0fFF800000",
    };

    if per_cta {
        writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
        writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
        writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();
        writeln!(out, "    mov.u32 %r_oidx, %r_bid;").unwrap();
    } else {
        writeln!(out, "    mad.lo.u32 %r_oidx, %r_bid, {REDUCTION_THREADS}, %r_tid;").unwrap();
        writeln!(out, "    mul.lo.u32 %r_ostride, %r_gdim, {REDUCTION_THREADS};").unwrap();
        writeln!(out, "OUTER_LOOP:").unwrap();
        writeln!(out, "    setp.ge.u32 %p0, %r_oidx, {};", outer_size as u32).unwrap();
        writeln!(out, "    @%p0 bra DONE;").unwrap();
    }

    // Decompose outer_idx into non-reduced coords `%rc{orig_d}`
    if !outer_dims.is_empty() {
        emit_coord_decomp(&mut out, &outer_dims, "%r_oidx", "%roc", "%r_rem");
        for (i, &orig_d) in outer_axes.iter().enumerate() {
            writeln!(out, "    mov.u32 %rc{orig_d}, %roc{i};").unwrap();
        }
    }

    writeln!(out, "    mov.f32 %f_acc, {ident};").unwrap();
    if per_cta {
        writeln!(out, "    mov.u32 %r_ridx, %r_tid;").unwrap();
    } else {
        writeln!(out, "    mov.u32 %r_ridx, 0;").unwrap();
    }
    writeln!(out, "RED_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_ridx, {};", reduce_size as u32).unwrap();
    writeln!(out, "    @%p0 bra RED_DONE;").unwrap();

    // Decompose reduce_idx into reduced coords `%rc{red_d}`
    emit_coord_decomp(&mut out, &red_dims, "%r_ridx", "%rrc", "%r_rem");
    for (i, &red_d) in red_axes.iter().enumerate() {
        writeln!(out, "    mov.u32 %rc{red_d}, %rrc{i};").unwrap();
    }

    // Load prologue inputs using full `%rc0..{rank}` coordinates
    for (i, inp) in stage.prologue.inputs.iter().enumerate() {
        if is_scalar[i] {
            continue;
        }
        let eb = fixed_elem_bytes(inp.meta.dtype);
        emit_strided_elem_offset(&mut out, &inp.meta, "%rc", "%r_off");
        emit_byte_addr_from_u32(&mut out, &format!("%rd_in{i}"), "%r_off", eb, "%rd_addr");
        emit_load_scalar_f32(&mut out, inp.meta.dtype, "%rd_addr", &format!("%fin{i}"), "%h0", "%s0");
    }

    for (op_idx, op) in stage.prologue.ops.iter().enumerate() {
        let dst = format!("%fssa{op_idx}");
        emit_scalar_op(
            &mut out,
            op,
            &dst,
            |k| format!("%fssa{k}"),
            |inp_idx| format!("%fin{inp_idx}"),
            None,
            "%ft0",
            "%ft1",
            "%ft2",
            "%h0",
            "%s0",
            "%p1",
        );
    }

    let root_reg = format!("%fssa{}", stage.prologue.root);
    match stage.kind {
        ReduceKind::Sum => {
            writeln!(out, "    add.rn.f32 %f_acc, %f_acc, {root_reg};").unwrap();
        }
        ReduceKind::Max => {
            writeln!(out, "    setp.nan.f32 %p_red1, %f_acc, {root_reg};").unwrap();
            writeln!(out, "    max.f32 %f_acc, %f_acc, {root_reg};").unwrap();
            writeln!(out, "    selp.f32 %f_acc, 0f7FC00000, %f_acc, %p_red1;").unwrap();
        }
    }

    if per_cta {
        writeln!(out, "    add.u32 %r_ridx, %r_ridx, {REDUCTION_THREADS};").unwrap();
    } else {
        writeln!(out, "    add.u32 %r_ridx, %r_ridx, 1;").unwrap();
    }
    writeln!(out, "    bra RED_LOOP;").unwrap();
    writeln!(out, "RED_DONE:").unwrap();

    if per_cta {
        emit_cta_reduce_scalar(&mut out, stage.kind, "%f_acc", "ARB_RED", false);
        writeln!(out, "    setp.ne.u32 %p0, %r_tid, 0;").unwrap();
        writeln!(out, "    @%p0 bra DONE;").unwrap();
        emit_reduction_epilogue_store(&mut out, stage, "%f_acc", "%r_oidx");
    } else {
        emit_reduction_epilogue_store(&mut out, stage, "%f_acc", "%r_oidx");
        writeln!(out, "    add.u32 %r_oidx, %r_oidx, %r_ostride;").unwrap();
        writeln!(out, "    bra OUTER_LOOP;").unwrap();
    }

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled general fused `Sum` / `MaxReduce` PTX kernel.
#[derive(Debug, Clone)]
pub struct GeneralReductionKernel {
    kernel: PtxKernel,
    name: String,
    target: TargetArch,
    mode: GeneralReductionMode,
    outer_size: u32,
    reduce_size: u32,
    num_prologue_inputs: usize,
    num_epilogue_inputs: usize,
    sm_count: u32,
    smem_bytes: u32,
}

impl GeneralReductionKernel {
    pub fn compile(
        ctx: &DeviceContext,
        stage: &GeneralReductionStage,
        name: &str,
        target: TargetArch,
    ) -> Result<Self> {
        let (ptx, mode, outer_size, reduce_size) = emit_general_reduction_ptx(stage, name, target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(name)?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        let smem_bytes = match mode {
            GeneralReductionMode::ArbitraryPerThread => 0,
            _ => 32,
        };
        Ok(Self {
            kernel,
            name: name.to_string(),
            target,
            mode,
            outer_size: outer_size as u32,
            reduce_size: reduce_size as u32,
            num_prologue_inputs: stage.prologue.inputs.len(),
            num_epilogue_inputs: stage.epilogue_dag.as_ref().map_or(0, |d| d.inputs.len()),
            sm_count,
            smem_bytes,
        })
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn mode(&self) -> GeneralReductionMode {
        self.mode
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, REDUCTION_THREADS, self.jit_stats(), self.smem_bytes)
    }

    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        prologue_inputs: &[BufferSlice],
        epilogue_inputs: &[BufferSlice],
        output: BufferSlice,
    ) -> Result<()> {
        if prologue_inputs.len() != self.num_prologue_inputs
            || epilogue_inputs.len() != self.num_epilogue_inputs
        {
            return Err(CodegenError::InvalidLaunch(format!(
                "{}: expected {}/{} inputs, got {}/{}",
                self.name,
                self.num_prologue_inputs,
                self.num_epilogue_inputs,
                prologue_inputs.len(),
                epilogue_inputs.len()
            )));
        }
        if self.outer_size == 0 {
            return Ok(());
        }

        let mut p_ptrs: Vec<u64> = Vec::with_capacity(self.num_prologue_inputs);
        for &s in prologue_inputs {
            p_ptrs.push(arena.device_ptr(s)?);
        }
        let mut e_ptrs: Vec<u64> = Vec::with_capacity(self.num_epilogue_inputs);
        for &s in epilogue_inputs {
            e_ptrs.push(arena.device_ptr(s)?);
        }
        let mut out_ptr = arena.device_ptr(output)?;
        let mut rsize = self.reduce_size;

        let is_inner = matches!(
            self.mode,
            GeneralReductionMode::InnerContiguousV4 | GeneralReductionMode::InnerContiguousScalar
        );
        let mut params: Vec<*mut c_void> =
            Vec::with_capacity(self.num_prologue_inputs + self.num_epilogue_inputs + 2);
        for p in &mut p_ptrs {
            params.push(p as *mut u64 as *mut c_void);
        }
        for p in &mut e_ptrs {
            params.push(p as *mut u64 as *mut c_void);
        }
        params.push(&mut out_ptr as *mut u64 as *mut c_void);
        if is_inner {
            params.push(&mut rsize as *mut u32 as *mut c_void);
        }

        let grid_x = match self.mode {
            GeneralReductionMode::InnerContiguousV4
            | GeneralReductionMode::InnerContiguousScalar
            | GeneralReductionMode::ArbitraryPerCta => self.outer_size,
            GeneralReductionMode::ArbitraryPerThread => self
                .outer_size
                .div_ceil(REDUCTION_THREADS)
                .min(self.sm_count * 16)
                .max(1),
        };

        unsafe {
            self.kernel.launch(
                stream,
                [grid_x, 1, 1],
                [REDUCTION_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}
