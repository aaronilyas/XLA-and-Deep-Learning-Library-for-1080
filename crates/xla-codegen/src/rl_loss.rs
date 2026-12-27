//! Fused Sparse Weighted Cross-Entropy / Policy-Gradient Forward + Backward PTX kernel
//! targeting NVIDIA Pascal (`sm_61`, GTX 1080) and Maxwell (`sm_52`).
//!
//! Unifies masked supervised fine-tuning (SFT) and reinforcement learning (Dr. GRPO, DAPO,
//! CISPO, SimPO, RLVR) in a single in-place `[chunk_tokens, vocab_size]` kernel with zero
//! extra `[T, V]` VRAM allocation:
//! - One CTA (`256` threads = `8` warps) per token `t = blockIdx.x`.
//! - Masked/ignored targets (`target == IGNORE_TARGET_ID`, or defensive `target >= vocab_size`)
//!   write `logprobs_out[t] = 0.0`, `entropy_out[t] = 0.0`, skip `loss_out`, and when
//!   `write_grad == true` zero `logits[t, 0..V]` so downstream `dX` and `dW_lm` receive exact
//!   `0.0`.
//! - Valid targets execute:
//!   - Pass 1: online `(m, l)` across `0..V` (vectorized `ld.global.v4.f32` when `V % 4 == 0`
//!     and 16B aligned, else scalar) + CTA-wide warp-shuffle reduction; thread 0 writes
//!     `logprobs_out[t] = (z[target] - m) - ln(l)` and, if `w_t != 0.0`, atomically
//!     accumulates `-w_t * logp_t` into `loss_out[0]` via `red.global.add.f32`.
//!   - Pass 2: computes `weighted_sum = sum_v exp(z_v - m) * (z_v - m)` across `0..V` for
//!     exact Shannon entropy `H_t = ln(l) - weighted_sum / l` written to `entropy_out[t]`,
//!     and when `write_grad == true` overwrites `logits[t, v]` IN-PLACE with
//!     `w_t * (softmax(z_t)_v - 1[v == target])` (or exact `+0.0` when `w_t == 0.0`).
//! - Uses `112 B` static shared memory (`<= 128 B`), `<= 32` registers, `0` spills, `0 B`
//!   stack, and `100%` theoretical occupancy on both `sm_61` and `sm_52`.

use std::ffi::c_void;
use std::fmt::Write;

use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, VramArena};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::error::{CodegenError, Result};

/// Sentinel target token ID marking masked/ignored tokens (e.g., prompt tokens or padding).
pub const IGNORE_TARGET_ID: u32 = u32::MAX;

/// Threads per block for [`SparseWeightedCeFwdBwdKernel`] (`8` warps = `256` threads).
pub const RL_LOSS_THREADS: u32 = 256;

const WARPS_PER_BLOCK: u32 = RL_LOSS_THREADS / 32;
const SPARSE_WEIGHTED_CE_NAME: &str = "rl_sparse_weighted_ce_fwd_bwd";

/// Emit NaN-safe `-inf` online `(m, l)` merge: `(m_a, l_a) = merge((m_a, l_a), (m_b, l_b))`.
/// Uses scratch regs `%f_mhi, %f_mlo, %f_lhi, %f_llo, %f_diff, %f_sc, %p_mge, %p_meq`.
fn emit_online_merge(out: &mut String, m_a: &str, l_a: &str, m_b: &str, l_b: &str) {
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

/// Emit direct PTX `.version 7.8` for [`SparseWeightedCeFwdBwdKernel`] targeting `sm_61` or
/// `sm_52`.
///
/// - Entry name: `rl_sparse_weighted_ce_fwd_bwd`.
/// - Grid: `[chunk_tokens, 1, 1]`, Block: `[256, 1, 1]`.
/// - Static SMEM: `112 B` (`<= 128 B`), `<= 32` registers, `0` spills, `0 B` stack,
///   `100%` occupancy on both `TargetArch::Sm61` and `TargetArch::Sm52`.
/// - Shared memory layout (`smem[112]`, 16-byte aligned, zero WAR/WAW aliasing):
///   - `smem[0..32]`  : Pass 1 warp partials for `m`; final broadcast `m` at `smem[0]`
///   - `smem[32..64]` : Pass 1 warp partials for `l`; final `inv_l = 1/l` at `smem[32]`
///   - `smem[64..68]` : `scale = w_t * inv_l` (`+0.0` if `w_t == 0.0`)
///   - `smem[68..72]` : `ln_l = ln(l)`
///   - `smem[72..76]` : normalized `w_t` (`+0.0` if `w_t == ±0.0`)
///   - `smem[80..112]`: Pass 2 warp partials for `weighted_sum` (disjoint from `smem[0..76]`)
pub fn emit_sparse_weighted_ce_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(8192);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {SPARSE_WEIGHTED_CE_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_logits,").unwrap();
    writeln!(out, "    .param .u64 p_targets,").unwrap();
    writeln!(out, "    .param .u64 p_token_weights,").unwrap();
    writeln!(out, "    .param .u64 p_logprobs_out,").unwrap();
    writeln!(out, "    .param .u64 p_entropy_out,").unwrap();
    writeln!(out, "    .param .u64 p_loss_out,").unwrap();
    writeln!(out, "    .param .u32 p_vocab,").unwrap();
    writeln!(out, "    .param .u32 p_write_grad,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[112];").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_tmp, %r_lane, %r_warp, %r_shfl, %r_smem, %r_soff, %r_v, %r_v4, %r_c, %r_tgt;"
    )
    .unwrap();
    writeln!(out, "    .reg .u64 %rd_row, %rd_off, %rd_tmp, %rd_a;").unwrap();
    writeln!(
        out,
        "    .reg .f32 %fv0, %fv1, %fv2, %fv3, %f_m, %f_l, %f_pm, %f_pl, %f_mhi, %f_mlo, %f_lhi, %f_llo, %f_diff, %f_sc, %f_scale, %f_wsum;"
    )
    .unwrap();
    writeln!(out, "    .reg .pred %p0, %p_mge, %p_meq, %p_red, %p_wg;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_tmp, %ctaid.x;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_row, [p_logits];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v, [p_vocab];").unwrap();

    // 64-bit safe row pointer: rd_row = p_logits + (u64)bid * ((u64)vocab * 4)
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_v, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_tmp;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_off, %rd_tmp;").unwrap();
    writeln!(out, "    add.u64 %rd_row, %rd_row, %rd_off;").unwrap();

    // Load target = targets[bid]; keep %rd_off = (u64)bid * 4 for TARGET_IGNORED
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tmp, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_targets];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.u32 %r_tgt, [%rd_a];").unwrap();

    // CTA-uniform guard for IGNORE_TARGET_ID (u32::MAX) and any out-of-bounds target >= vocab
    writeln!(out, "    setp.ge.u32 %p0, %r_tgt, %r_v;").unwrap();
    writeln!(out, "    @%p0 bra TARGET_IGNORED;").unwrap();

    // ------------------------------------------------------------------------
    // Pass 1: online (m, l) across 0..vocab_size
    // ------------------------------------------------------------------------
    writeln!(out, "    mov.f32 %f_m, 0fFF800000;").unwrap();
    writeln!(out, "    mov.f32 %f_l, 0f00000000;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp, [p_use_v4];").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tmp, 0;").unwrap();
    writeln!(out, "    @%p0 bra P1_SCALAR;").unwrap();

    writeln!(out, "    shr.u32 %r_v4, %r_v, 2;").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "P1_V4_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_v4;").unwrap();
    writeln!(out, "    @%p0 bra REDUCE_ML;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_row, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.v4.f32 {{%fv0, %fv1, %fv2, %fv3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    max.f32 %f_mhi, %fv0, %fv1;").unwrap();
    writeln!(out, "    max.f32 %f_mlo, %fv2, %fv3;").unwrap();
    writeln!(out, "    max.f32 %f_mhi, %f_mhi, %f_mlo;").unwrap();
    writeln!(out, "    setp.le.f32 %p0, %f_mhi, 0fFF800000;").unwrap();
    writeln!(out, "    @%p0 bra P1_V4_NEXT;").unwrap();
    writeln!(out, "    setp.gt.f32 %p0, %f_mhi, %f_m;").unwrap();
    writeln!(out, "    @!%p0 bra P1_V4_ACC;").unwrap();
    writeln!(out, "    sub.rn.f32 %f_diff, %f_m, %f_mhi;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_diff, %f_diff, 0f3FB8AA3B;").unwrap();
    writeln!(out, "    ex2.approx.f32 %f_sc, %f_diff;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_l, %f_l, %f_sc;").unwrap();
    writeln!(out, "    mov.f32 %f_m, %f_mhi;").unwrap();
    writeln!(out, "P1_V4_ACC:").unwrap();
    for i in 0..4 {
        writeln!(out, "    sub.rn.f32 %f_diff, %fv{i}, %f_m;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_diff, %f_diff, 0f3FB8AA3B;").unwrap();
        writeln!(out, "    ex2.approx.f32 %f_sc, %f_diff;").unwrap();
        writeln!(out, "    add.rn.f32 %f_l, %f_l, %f_sc;").unwrap();
    }
    writeln!(out, "P1_V4_NEXT:").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {RL_LOSS_THREADS};").unwrap();
    writeln!(out, "    bra P1_V4_LOOP;").unwrap();

    writeln!(out, "P1_SCALAR:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "P1_S_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_v;").unwrap();
    writeln!(out, "    @%p0 bra REDUCE_ML;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_row, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv0, [%rd_a];").unwrap();
    writeln!(out, "    setp.le.f32 %p0, %fv0, 0fFF800000;").unwrap();
    writeln!(out, "    @%p0 bra P1_S_NEXT;").unwrap();
    emit_online_merge(&mut out, "%f_m", "%f_l", "%fv0", "0f3F800000");
    writeln!(out, "P1_S_NEXT:").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {RL_LOSS_THREADS};").unwrap();
    writeln!(out, "    bra P1_S_LOOP;").unwrap();

    // ------------------------------------------------------------------------
    // CTA-wide online (m, l) reduction; thread 0 writes logprobs_out[t],
    // updates loss_out[0] if w_t != 0.0, and publishes scalars to smem[0..76]
    // BEFORE releasing Pass 2 at ML_AFTER_W0.
    // ------------------------------------------------------------------------
    writeln!(out, "REDUCE_ML:").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    for delta in [16u32, 8, 4, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, %f_m;").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_pm, %r_shfl;").unwrap();
        writeln!(out, "    mov.b32 %r_shfl, %f_l;").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_pl, %r_shfl;").unwrap();
        emit_online_merge(&mut out, "%f_m", "%f_l", "%f_pm", "%f_pl");
    }

    writeln!(out, "    setp.eq.u32 %p_red, %r_lane, 0;").unwrap();
    writeln!(out, "    @!%p_red bra ML_SKIP_ST;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_warp, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff], %f_m;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff+32], %f_l;").unwrap();
    writeln!(out, "ML_SKIP_ST:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "    setp.ne.u32 %p_red, %r_warp, 0;").unwrap();
    writeln!(out, "    @%p_red bra ML_AFTER_W0;").unwrap();
    writeln!(out, "    mov.f32 %f_m, 0fFF800000;").unwrap();
    writeln!(out, "    mov.f32 %f_l, 0f00000000;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_red, %r_lane, {WARPS_PER_BLOCK};").unwrap();
    writeln!(out, "    @!%p_red bra ML_W0_SHFL;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_lane, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    ld.shared.f32 %f_m, [%r_soff];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_l, [%r_soff+32];").unwrap();
    writeln!(out, "ML_W0_SHFL:").unwrap();
    for delta in [4u32, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, %f_m;").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_pm, %r_shfl;").unwrap();
        writeln!(out, "    mov.b32 %r_shfl, %f_l;").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_pl, %r_shfl;").unwrap();
        emit_online_merge(&mut out, "%f_m", "%f_l", "%f_pm", "%f_pl");
    }

    writeln!(out, "    setp.eq.u32 %p_red, %r_lane, 0;").unwrap();
    writeln!(out, "    @!%p_red bra ML_AFTER_W0;").unwrap();

    // Publish m, inv_l = 1/l, and ln_l = ln(l) to smem[0], smem[32], smem[68]
    writeln!(out, "    st.shared.f32 [%r_smem], %f_m;").unwrap();
    writeln!(out, "    rcp.rn.f32 %f_sc, %f_l;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_smem+32], %f_sc;").unwrap();
    writeln!(out, "    lg2.approx.f32 %f_lhi, %f_l;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_lhi, %f_lhi, 0f3F317218;").unwrap(); // * ln(2)
    writeln!(out, "    st.shared.f32 [%r_smem+68], %f_lhi;").unwrap();

    // Load original target logit BEFORE Pass 2 can modify logits (all other warps wait at bar.sync 0)
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tgt, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_row, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv0, [%rd_a];").unwrap();

    // logp_t = (tlogit - m) - ln(l)
    writeln!(out, "    sub.rn.f32 %f_diff, %fv0, %f_m;").unwrap();
    writeln!(out, "    sub.rn.f32 %f_diff, %f_diff, %f_lhi;").unwrap();

    // Write logprobs_out[bid] = logp_t
    writeln!(out, "    mov.u32 %r_tmp, %ctaid.x;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tmp, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_logprobs_out];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %f_diff;").unwrap();

    // Load w_t = token_weights[bid], normalize -0.0 -> +0.0, publish w_t and scale = w_t * inv_l
    writeln!(out, "    ld.param.u64 %rd_a, [p_token_weights];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_pm, [%rd_a];").unwrap();
    writeln!(out, "    setp.eq.f32 %p0, %f_pm, 0f00000000;").unwrap();
    writeln!(out, "    selp.f32 %f_pm, 0f00000000, %f_pm, %p0;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_smem+72], %f_pm;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_sc, %f_pm, %f_sc;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_smem+64], %f_sc;").unwrap();

    // If w_t != 0.0: loss_out[0] += -w_t * logp_t
    writeln!(out, "    @%p0 bra ML_AFTER_W0;").unwrap();
    writeln!(out, "    neg.f32 %f_sc, %f_pm;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_sc, %f_sc, %f_diff;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_loss_out];").unwrap();
    writeln!(out, "    red.global.add.f32 [%rd_a], %f_sc;").unwrap();

    writeln!(out, "ML_AFTER_W0:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    ld.shared.f32 %f_m, [%r_smem];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_scale, [%r_smem+64];").unwrap();

    // ------------------------------------------------------------------------
    // Pass 2: accumulate weighted_sum = sum_v exp(z_v - m) * (z_v - m) for
    // exact entropy, and when write_grad != 0 write d_logits in-place into
    // logits[t, 0..V].
    // ------------------------------------------------------------------------
    writeln!(out, "    mov.f32 %f_wsum, 0f00000000;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp, [p_write_grad];").unwrap();
    writeln!(out, "    setp.ne.u32 %p_wg, %r_tmp, 0;").unwrap();

    writeln!(out, "    ld.param.u32 %r_tmp, [p_use_v4];").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tmp, 0;").unwrap();
    writeln!(out, "    @%p0 bra P2_SCALAR;").unwrap();

    writeln!(out, "    shr.u32 %r_v4, %r_v, 2;").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "P2_V4_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_v4;").unwrap();
    writeln!(out, "    @%p0 bra PASS2_DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_row, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.v4.f32 {{%fv0, %fv1, %fv2, %fv3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    sub.rn.f32 %f_diff, %fv{i}, %f_m;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_sc, %f_diff, 0f3FB8AA3B;").unwrap();
        writeln!(out, "    ex2.approx.f32 %f_sc, %f_sc;").unwrap();
        writeln!(out, "    setp.eq.f32 %p0, %f_sc, 0f00000000;").unwrap();
        writeln!(out, "    @!%p0 fma.rn.f32 %f_wsum, %f_sc, %f_diff, %f_wsum;").unwrap();
        writeln!(out, "    mul.rn.f32 %fv{i}, %f_sc, %f_scale;").unwrap();
    }
    writeln!(
        out,
        "    @%p_wg st.global.v4.f32 [%rd_a], {{%fv0, %fv1, %fv2, %fv3}};"
    )
    .unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {RL_LOSS_THREADS};").unwrap();
    writeln!(out, "    bra P2_V4_LOOP;").unwrap();

    writeln!(out, "P2_SCALAR:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "P2_S_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_v;").unwrap();
    writeln!(out, "    @%p0 bra PASS2_DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_row, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv0, [%rd_a];").unwrap();
    writeln!(out, "    sub.rn.f32 %f_diff, %fv0, %f_m;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_sc, %f_diff, 0f3FB8AA3B;").unwrap();
    writeln!(out, "    ex2.approx.f32 %f_sc, %f_sc;").unwrap();
    writeln!(out, "    setp.eq.f32 %p0, %f_sc, 0f00000000;").unwrap();
    writeln!(out, "    @!%p0 fma.rn.f32 %f_wsum, %f_sc, %f_diff, %f_wsum;").unwrap();
    writeln!(out, "    mul.rn.f32 %fv0, %f_sc, %f_scale;").unwrap();
    writeln!(out, "    @%p_wg st.global.f32 [%rd_a], %fv0;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {RL_LOSS_THREADS};").unwrap();
    writeln!(out, "    bra P2_S_LOOP;").unwrap();

    // ------------------------------------------------------------------------
    // Entropy CTA sum reduction (using smem[80..112], disjoint from smem[0..76])
    // + membar.cta before bar.sync 0 so thread 0's target gradient fixup sees
    // all Pass 2 global stores with zero extra barrier.
    // ------------------------------------------------------------------------
    writeln!(out, "PASS2_DONE:").unwrap();
    writeln!(out, "    @!%p_wg bra ENT_SKIP_MEMBAR;").unwrap();
    writeln!(out, "    membar.cta;").unwrap();
    writeln!(out, "ENT_SKIP_MEMBAR:").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    for delta in [16u32, 8, 4, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, %f_wsum;").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_sc, %r_shfl;").unwrap();
        writeln!(out, "    add.rn.f32 %f_wsum, %f_wsum, %f_sc;").unwrap();
    }

    writeln!(out, "    setp.eq.u32 %p_red, %r_lane, 0;").unwrap();
    writeln!(out, "    @!%p_red bra ENT_SKIP_ST;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_warp, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff+80], %f_wsum;").unwrap();
    writeln!(out, "ENT_SKIP_ST:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "    setp.ne.u32 %p_red, %r_warp, 0;").unwrap();
    writeln!(out, "    @%p_red bra DONE;").unwrap();
    writeln!(out, "    mov.f32 %f_wsum, 0f00000000;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_red, %r_lane, {WARPS_PER_BLOCK};").unwrap();
    writeln!(out, "    @!%p_red bra ENT_W0_SHFL;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_lane, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    ld.shared.f32 %f_wsum, [%r_soff+80];").unwrap();
    writeln!(out, "ENT_W0_SHFL:").unwrap();
    for delta in [4u32, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, %f_wsum;").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_sc, %r_shfl;").unwrap();
        writeln!(out, "    add.rn.f32 %f_wsum, %f_wsum, %f_sc;").unwrap();
    }

    writeln!(out, "    setp.eq.u32 %p_red, %r_lane, 0;").unwrap();
    writeln!(out, "    @!%p_red bra DONE;").unwrap();

    // Thread 0: H_t = ln(l) - weighted_sum / l = ln_l + (-wsum) * inv_l
    writeln!(out, "    ld.shared.f32 %f_sc, [%r_smem+32];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_diff, [%r_smem+68];").unwrap();
    writeln!(out, "    neg.f32 %f_wsum, %f_wsum;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_wsum, %f_wsum, %f_sc, %f_diff;").unwrap();

    writeln!(out, "    mov.u32 %r_tmp, %ctaid.x;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tmp, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_entropy_out];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %f_wsum;").unwrap();

    // Target gradient fixup: subtract w_t once from logits[t, target] if write_grad && w_t != 0
    writeln!(out, "    @!%p_wg bra DONE;").unwrap();
    writeln!(out, "    ld.shared.f32 %f_sc, [%r_smem+72];").unwrap();
    writeln!(out, "    setp.eq.f32 %p0, %f_sc, 0f00000000;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tgt, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_row, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv0, [%rd_a];").unwrap();
    writeln!(out, "    sub.rn.f32 %fv0, %fv0, %f_sc;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fv0;").unwrap();
    writeln!(out, "    bra DONE;").unwrap();

    // ------------------------------------------------------------------------
    // Ignored / out-of-bounds target fast path: write 0.0 to logprobs_out[t]
    // and entropy_out[t], zero logits[t, 0..V] when write_grad != 0, return.
    // ------------------------------------------------------------------------
    writeln!(out, "TARGET_IGNORED:").unwrap();
    writeln!(out, "    mov.f32 %fv0, 0f00000000;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @!%p0 bra IGN_AFTER_T0;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_logprobs_out];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fv0;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_entropy_out];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fv0;").unwrap();
    writeln!(out, "IGN_AFTER_T0:").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp, [p_write_grad];").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tmp, 0;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp, [p_use_v4];").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tmp, 0;").unwrap();
    writeln!(out, "    @%p0 bra IGN_ZERO_SCALAR;").unwrap();
    writeln!(out, "    mov.f32 %fv1, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %fv2, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %fv3, 0f00000000;").unwrap();
    writeln!(out, "    shr.u32 %r_v4, %r_v, 2;").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "IGN_ZERO_V4_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_v4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_row, %rd_off;").unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_a], {{%fv0, %fv1, %fv2, %fv3}};"
    )
    .unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {RL_LOSS_THREADS};").unwrap();
    writeln!(out, "    bra IGN_ZERO_V4_LOOP;").unwrap();
    writeln!(out, "IGN_ZERO_SCALAR:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "IGN_ZERO_S_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_v;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_row, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fv0;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {RL_LOSS_THREADS};").unwrap();
    writeln!(out, "    bra IGN_ZERO_S_LOOP;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `SparseWeightedCeFwdBwdKernel` supporting masked SFT and arbitrary per-token
/// policy-gradient weights (Dr. GRPO / DAPO / CISPO / SimPO / RLVR) with exact per-token
/// log-probabilities, exact Shannon entropy, and optional in-place `d_logits` overwrite.
#[derive(Debug, Clone)]
pub struct SparseWeightedCeFwdBwdKernel {
    kernel: PtxKernel,
    target: TargetArch,
}

impl SparseWeightedCeFwdBwdKernel {
    /// Static shared memory usage per CTA in bytes (`112 B <= 128 B`).
    pub const SMEM_BYTES: u32 = 112;

    /// Compile the sparse weighted cross-entropy / policy-gradient kernel for `target`.
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_sparse_weighted_ce_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(SPARSE_WEIGHTED_CE_NAME)?;
        Ok(Self { kernel, target })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(
            self.target,
            RL_LOSS_THREADS,
            self.jit_stats(),
            Self::SMEM_BYTES,
        )
    }

    #[inline]
    pub fn target(&self) -> TargetArch {
        self.target
    }

    /// Launch the fused sparse weighted CE / policy-gradient kernel after validating buffer sizes
    /// and pointer alignment.
    ///
    /// - `logits`: `[chunk_tokens, vocab_size]` `F32`; overwritten IN-PLACE with `d_logits` ONLY
    ///   when `write_grad == true`.
    /// - `targets`: `[chunk_tokens]` `U32`; [`IGNORE_TARGET_ID`] marks masked/ignored tokens.
    /// - `token_weights`: `[chunk_tokens]` `F32`; scalar weight `w_t` per token.
    /// - `logprobs_out`: `[chunk_tokens]` `F32`; receives `log_softmax(z_t)[target_t]` for valid
    ///   targets and `0.0` for [`IGNORE_TARGET_ID`].
    /// - `entropy_out`: `[chunk_tokens]` `F32`; receives exact `-sum_v p_v * ln(p_v)` for valid
    ///   targets and `0.0` for [`IGNORE_TARGET_ID`].
    /// - `loss_out`: `[1]` `F32`; atomically accumulates `-w_t * logp_t` for valid targets with
    ///   `w_t != 0.0` (caller must zero-initialize before the first chunk).
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        logits: BufferSlice,
        targets: BufferSlice,
        token_weights: BufferSlice,
        logprobs_out: BufferSlice,
        entropy_out: BufferSlice,
        loss_out: BufferSlice,
        chunk_tokens: u32,
        vocab_size: u32,
        write_grad: bool,
    ) -> Result<()> {
        if chunk_tokens == 0 {
            return Ok(());
        }
        if vocab_size == 0 {
            return Err(CodegenError::InvalidLaunch(
                "vocab_size must be > 0 when chunk_tokens > 0".into(),
            ));
        }

        let t_usize = chunk_tokens as usize;
        let v_usize = vocab_size as usize;

        let logits_bytes = t_usize
            .checked_mul(v_usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                CodegenError::InvalidLaunch("chunk_tokens * vocab_size * 4 overflow".into())
            })?;
        if logits.len < logits_bytes {
            return Err(CodegenError::InvalidLaunch(format!(
                "logits buffer too small for chunk_tokens={chunk_tokens}, vocab_size={vocab_size}: need at least {logits_bytes} bytes, got {}",
                logits.len
            )));
        }

        let tok_bytes = t_usize
            .checked_mul(4)
            .ok_or_else(|| CodegenError::InvalidLaunch("chunk_tokens * 4 overflow".into()))?;
        for (name, slice) in [
            ("targets", targets),
            ("token_weights", token_weights),
            ("logprobs_out", logprobs_out),
            ("entropy_out", entropy_out),
        ] {
            if slice.len < tok_bytes {
                return Err(CodegenError::InvalidLaunch(format!(
                    "{name} buffer too small for chunk_tokens={chunk_tokens}: need at least {tok_bytes} bytes, got {}",
                    slice.len
                )));
            }
        }
        if loss_out.len < 4 {
            return Err(CodegenError::InvalidLaunch(format!(
                "loss_out buffer too small: need at least 4 bytes, got {}",
                loss_out.len
            )));
        }

        let mut p_logits = arena.device_ptr(logits)?;
        let mut p_targets = arena.device_ptr(targets)?;
        let mut p_token_weights = arena.device_ptr(token_weights)?;
        let mut p_logprobs_out = arena.device_ptr(logprobs_out)?;
        let mut p_entropy_out = arena.device_ptr(entropy_out)?;
        let mut p_loss_out = arena.device_ptr(loss_out)?;

        if ((p_logits
            | p_targets
            | p_token_weights
            | p_logprobs_out
            | p_entropy_out
            | p_loss_out)
            & 0x3)
            != 0
        {
            return Err(CodegenError::InvalidLaunch(
                "all SparseWeightedCeFwdBwdKernel buffers must be at least 4-byte aligned".into(),
            ));
        }

        let mut v = vocab_size;
        let mut write_grad_u32: u32 = u32::from(write_grad);
        let mut use_v4: u32 = u32::from(vocab_size.is_multiple_of(4) && (p_logits & 0xF) == 0);

        let mut params: [*mut c_void; 9] = [
            &mut p_logits as *mut u64 as *mut c_void,
            &mut p_targets as *mut u64 as *mut c_void,
            &mut p_token_weights as *mut u64 as *mut c_void,
            &mut p_logprobs_out as *mut u64 as *mut c_void,
            &mut p_entropy_out as *mut u64 as *mut c_void,
            &mut p_loss_out as *mut u64 as *mut c_void,
            &mut v as *mut u32 as *mut c_void,
            &mut write_grad_u32 as *mut u32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [chunk_tokens, 1, 1],
                [RL_LOSS_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

/// Pure-Rust FP64-accumulated CPU reference for [`SparseWeightedCeFwdBwdKernel`].
///
/// Returns `(loss, logprobs_out, entropy_out)` where:
/// - `loss = sum_{t valid, w_t != 0} (-w_t * log_softmax(z_t)[target_t])`
/// - `logprobs_out[t] = log_softmax(z_t)[target_t]` for valid targets, `0.0` for
///   [`IGNORE_TARGET_ID`]
/// - `entropy_out[t] = ln(l) - (sum_v exp(z_v - m) * (z_v - m)) / l` for valid targets,
///   `0.0` for [`IGNORE_TARGET_ID`]
///
/// When `write_grad == true`, `logits` is overwritten IN-PLACE with `d_logits`:
/// - `0.0` across `0..vocab_size` if `target == IGNORE_TARGET_ID` or `token_weights[t] == 0.0`
/// - `w_t * (softmax(z_t)[v] - 1[v == target_t])` otherwise.
///
/// When `write_grad == false`, `logits` is left completely unmodified.
///
/// # Panics
/// Panics if slice lengths are inconsistent or if any non-`IGNORE_TARGET_ID` target is
/// `>= vocab_size`.
pub fn sparse_weighted_ce_cpu_ref(
    logits: &mut [f32],
    targets: &[u32],
    token_weights: &[f32],
    vocab_size: usize,
    write_grad: bool,
) -> (f32, Vec<f32>, Vec<f32>) {
    let num_tokens = targets.len();
    assert_eq!(
        token_weights.len(),
        num_tokens,
        "token_weights.len() ({}) != targets.len() ({num_tokens})",
        token_weights.len()
    );
    if num_tokens == 0 {
        return (0.0, Vec::new(), Vec::new());
    }
    assert!(
        vocab_size > 0,
        "vocab_size must be > 0 when targets is non-empty"
    );
    let expected_logits = num_tokens
        .checked_mul(vocab_size)
        .expect("targets.len() * vocab_size overflow");
    assert_eq!(
        logits.len(),
        expected_logits,
        "logits.len() ({}) != targets.len() * vocab_size ({expected_logits})",
        logits.len()
    );

    let mut loss_acc = 0.0_f64;
    let mut logprobs_out = vec![0.0_f32; num_tokens];
    let mut entropy_out = vec![0.0_f32; num_tokens];

    for t in 0..num_tokens {
        let tgt = targets[t];
        let row = &mut logits[t * vocab_size..(t + 1) * vocab_size];

        if tgt == IGNORE_TARGET_ID {
            logprobs_out[t] = 0.0;
            entropy_out[t] = 0.0;
            if write_grad {
                row.fill(0.0);
            }
            continue;
        }

        let tgt_idx = tgt as usize;
        assert!(
            tgt_idx < vocab_size,
            "target token out of range at position {t}: target={tgt} >= vocab_size={vocab_size}"
        );

        let m = row
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, |acc, z| acc.max(f64::from(z)));

        let mut l = 0.0_f64;
        for &z_f32 in row.iter() {
            let z = f64::from(z_f32);
            if z > f64::NEG_INFINITY {
                l += (z - m).exp();
            }
        }

        let ln_l = l.ln();
        let tlogit = f64::from(row[tgt_idx]);
        let logp = (tlogit - m) - ln_l;
        logprobs_out[t] = logp as f32;

        let w_raw = token_weights[t];
        let w_is_zero = w_raw == 0.0;
        let w = if w_is_zero { 0.0_f64 } else { f64::from(w_raw) };
        if !w_is_zero {
            loss_acc += -w * logp;
        }

        let mut weighted_sum = 0.0_f64;
        let scale = w / l;
        for (v, slot) in row.iter_mut().enumerate() {
            let z = f64::from(*slot);
            let diff = z - m;
            let e = diff.exp();
            if e != 0.0 {
                weighted_sum += e * diff;
            }
            if write_grad {
                if w_is_zero {
                    *slot = 0.0_f32;
                } else {
                    let g = if v == tgt_idx {
                        e * scale - w
                    } else {
                        e * scale
                    };
                    *slot = g as f32;
                }
            }
        }

        entropy_out[t] = (ln_l - (weighted_sum / l)) as f32;
    }

    (loss_acc as f32, logprobs_out, entropy_out)
}

#[cfg(test)]
pub mod cpu_tests {
    use super::*;
    use crate::arch::compute_occupancy;
    use std::collections::HashSet;

    fn det_logits(num_tokens: usize, vocab_size: usize, seed: usize) -> Vec<f32> {
        (0..num_tokens * vocab_size)
            .map(|i| {
                let x = ((i.wrapping_mul(53).wrapping_add(seed * 97 + 19)) % 1009) as f32;
                (x / 504.0 - 1.0) * 3.5
            })
            .collect()
    }

    fn naive_softmax_f64(row: &[f32]) -> Vec<f64> {
        let m = row
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, |a, b| a.max(f64::from(b)));
        let exps: Vec<f64> = row.iter().map(|&z| (f64::from(z) - m).exp()).collect();
        let sum: f64 = exps.iter().sum();
        exps.into_iter().map(|e| e / sum).collect()
    }

    #[test]
    fn standard_ce_equivalence_and_finite_diff_grad() {
        for (idx, &(num_tokens, vocab_size)) in
            [(1usize, 1usize), (4, 3), (6, 17), (5, 64), (3, 257)]
                .iter()
                .enumerate()
        {
            let orig = det_logits(num_tokens, vocab_size, idx + 1);
            let targets: Vec<u32> = (0..num_tokens)
                .map(|t| ((t * 7 + idx * 3 + 1) % vocab_size) as u32)
                .collect();
            let inv_t = 1.0_f32 / (num_tokens as f32);
            let weights = vec![inv_t; num_tokens];

            // write_grad = false must leave logits bit-for-bit untouched
            let mut logits_ro = orig.clone();
            let (loss_ro, logp_ro, ent_ro) =
                sparse_weighted_ce_cpu_ref(&mut logits_ro, &targets, &weights, vocab_size, false);
            assert_eq!(logits_ro, orig, "write_grad=false mutated logits");

            // write_grad = true produces exact same outputs + in-place d_logits
            let mut grads = orig.clone();
            let (loss_wg, logp_wg, ent_wg) =
                sparse_weighted_ce_cpu_ref(&mut grads, &targets, &weights, vocab_size, true);
            assert_eq!(loss_ro.to_bits(), loss_wg.to_bits());
            assert_eq!(logp_ro, logp_wg);
            assert_eq!(ent_ro, ent_wg);

            // Compare against direct naive softmax cross-entropy
            let mut expected_loss = 0.0_f64;
            for t in 0..num_tokens {
                let row = &orig[t * vocab_size..(t + 1) * vocab_size];
                let probs = naive_softmax_f64(row);
                let tgt = targets[t] as usize;
                let expected_logp = probs[tgt].ln();
                expected_loss += -expected_logp * f64::from(inv_t);

                assert!(
                    (f64::from(logp_wg[t]) - expected_logp).abs() < 1e-5,
                    "logp mismatch at t={t}: got {}, expected {expected_logp}",
                    logp_wg[t]
                );

                let grad_row = &grads[t * vocab_size..(t + 1) * vocab_size];
                let grad_sum: f64 = grad_row.iter().map(|&g| f64::from(g)).sum();
                assert!(
                    grad_sum.abs() < 1e-5,
                    "gradient row must sum to 0, got {grad_sum}"
                );
                for (v, &p) in probs.iter().enumerate() {
                    let expected_g =
                        ((p - if v == tgt { 1.0 } else { 0.0 }) * f64::from(inv_t)) as f32;
                    assert!(
                        (grad_row[v] - expected_g).abs() < 1e-6,
                        "grad mismatch at t={t}, v={v}: got {}, expected {expected_g}",
                        grad_row[v]
                    );
                }
            }
            assert!(
                (f64::from(loss_wg) - expected_loss).abs() < 1e-5,
                "loss mismatch: got {loss_wg}, expected {expected_loss}"
            );
        }

        // Finite-difference gradient verification
        let num_tokens = 3;
        let vocab_size = 7;
        let orig = det_logits(num_tokens, vocab_size, 42);
        let targets = vec![0u32, 6, 3];
        let weights = vec![1.0 / 3.0; num_tokens];
        let mut analytic = orig.clone();
        sparse_weighted_ce_cpu_ref(&mut analytic, &targets, &weights, vocab_size, true);

        let eps = 1e-3_f32;
        for i in 0..orig.len() {
            let mut plus = orig.clone();
            plus[i] += eps;
            let (l_plus, _, _) =
                sparse_weighted_ce_cpu_ref(&mut plus, &targets, &weights, vocab_size, false);
            let mut minus = orig.clone();
            minus[i] -= eps;
            let (l_minus, _, _) =
                sparse_weighted_ce_cpu_ref(&mut minus, &targets, &weights, vocab_size, false);
            let fd = (l_plus - l_minus) / (2.0 * eps);
            assert!(
                (analytic[i] - fd).abs() < 5e-4,
                "finite-diff mismatch at i={i}: analytic={}, fd={fd}",
                analytic[i]
            );
        }
    }

    #[test]
    fn masked_ignore_target_id_zero_grads_and_loss() {
        let vocab_size = 12;
        let num_tokens = 5;
        let orig = det_logits(num_tokens, vocab_size, 11);
        let targets = vec![
            IGNORE_TARGET_ID,
            3,
            IGNORE_TARGET_ID,
            11,
            IGNORE_TARGET_ID,
        ];
        // Deliberately assign large non-zero weights on ignored positions to ensure masking
        // completely suppresses loss, logprobs, entropy, and gradients.
        let weights = vec![100.0_f32, 0.5, -50.0, 0.5, 999.0];

        // write_grad = false: ignored rows stay untouched, outputs are 0.0
        let mut ro = orig.clone();
        let (loss_ro, logp_ro, ent_ro) =
            sparse_weighted_ce_cpu_ref(&mut ro, &targets, &weights, vocab_size, false);
        assert_eq!(ro, orig);
        for &t in &[0usize, 2, 4] {
            assert_eq!(logp_ro[t].to_bits(), 0);
            assert_eq!(ent_ro[t].to_bits(), 0);
        }

        // write_grad = true: ignored rows become bit-exact +0.0
        let mut grads = orig.clone();
        let (loss_wg, logp_wg, ent_wg) =
            sparse_weighted_ce_cpu_ref(&mut grads, &targets, &weights, vocab_size, true);
        assert_eq!(loss_ro.to_bits(), loss_wg.to_bits());
        assert_eq!(logp_ro, logp_wg);
        assert_eq!(ent_ro, ent_wg);

        for &t in &[0usize, 2, 4] {
            for v in 0..vocab_size {
                assert_eq!(
                    grads[t * vocab_size + v].to_bits(),
                    0,
                    "ignored token {t} grad[{v}] must be exact +0.0"
                );
            }
        }

        // Valid subset must exactly match unmasked masked-SFT evaluation
        let mut valid_logits = Vec::with_capacity(2 * vocab_size);
        valid_logits.extend_from_slice(&orig[vocab_size..2 * vocab_size]);
        valid_logits.extend_from_slice(&orig[3 * vocab_size..4 * vocab_size]);
        let (loss_sub, logp_sub, ent_sub) = sparse_weighted_ce_cpu_ref(
            &mut valid_logits,
            &[3, 11],
            &[0.5, 0.5],
            vocab_size,
            true,
        );
        assert!((loss_wg - loss_sub).abs() < 1e-6);
        assert_eq!(logp_wg[1], logp_sub[0]);
        assert_eq!(logp_wg[3], logp_sub[1]);
        assert_eq!(ent_wg[1], ent_sub[0]);
        assert_eq!(ent_wg[3], ent_sub[1]);
        assert_eq!(&grads[vocab_size..2 * vocab_size], &valid_logits[..vocab_size]);
        assert_eq!(&grads[3 * vocab_size..4 * vocab_size], &valid_logits[vocab_size..]);

        // All-ignored batch
        let mut all_ign = det_logits(3, 8, 77);
        let (l_all, lp_all, e_all) = sparse_weighted_ce_cpu_ref(
            &mut all_ign,
            &[IGNORE_TARGET_ID; 3],
            &[1.0, -2.0, 3.0],
            8,
            true,
        );
        assert_eq!(l_all.to_bits(), 0);
        assert!(lp_all.iter().all(|x| x.to_bits() == 0));
        assert!(e_all.iter().all(|x| x.to_bits() == 0));
        assert!(all_ign.iter().all(|x| x.to_bits() == 0));
    }

    #[test]
    fn positive_negative_and_zero_rl_policy_gradient_weights() {
        let vocab_size = 9;
        let num_tokens = 5;
        let orig = det_logits(num_tokens, vocab_size, 103);
        let targets = vec![2u32, 7, 0, 4, 8];
        // Mix of positive advantage, negative advantage, +0.0 clipped, -0.0 clipped, negative large
        let weights = vec![1.5_f32, -0.75, 0.0, -0.0, -2.25];

        let mut grads = orig.clone();
        let (loss, logps, ents) =
            sparse_weighted_ce_cpu_ref(&mut grads, &targets, &weights, vocab_size, true);

        // Zero-weight tokens still produce valid logprobs and entropies, 0 loss contribution,
        // and exact +0.0 gradients when write_grad=true.
        for &t in &[2usize, 3] {
            let probs = naive_softmax_f64(&orig[t * vocab_size..(t + 1) * vocab_size]);
            let expected_lp = probs[targets[t] as usize].ln() as f32;
            let expected_h = (-probs.iter().map(|&p| p * p.ln()).sum::<f64>()) as f32;
            assert!((logps[t] - expected_lp).abs() < 1e-5);
            assert!((ents[t] - expected_h).abs() < 1e-5);
            for v in 0..vocab_size {
                assert_eq!(
                    grads[t * vocab_size + v].to_bits(),
                    0,
                    "zero-weight token {t} must produce exact +0.0 grad"
                );
            }
        }

        // Sign checks for positive vs negative policy-gradient weights
        // w > 0: dL/dz[tgt] = w * (p_tgt - 1) < 0; dL/dz[other] = w * p_other > 0
        assert!(grads[targets[0] as usize] < 0.0);
        assert!(grads[0] > 0.0);
        // w < 0: dL/dz[tgt] = w * (p_tgt - 1) > 0; dL/dz[other] = w * p_other < 0
        assert!(grads[vocab_size + targets[1] as usize] > 0.0);
        assert!(grads[vocab_size] < 0.0);
        assert!(grads[4 * vocab_size + targets[4] as usize] > 0.0);
        assert!(grads[4 * vocab_size] < 0.0);

        // Total loss check: sum_t (-w_t * logp_t)
        let expected_loss: f64 = (0..num_tokens)
            .filter(|&t| weights[t] != 0.0)
            .map(|t| -f64::from(weights[t]) * f64::from(logps[t]))
            .sum();
        assert!(
            (f64::from(loss) - expected_loss).abs() < 1e-5,
            "loss mismatch: got {loss}, expected {expected_loss}"
        );

        // Finite-difference check across ALL positive, negative, and zero-weight tokens
        let eps = 1e-3_f32;
        for i in 0..orig.len() {
            let mut plus = orig.clone();
            plus[i] += eps;
            let (l_plus, _, _) =
                sparse_weighted_ce_cpu_ref(&mut plus, &targets, &weights, vocab_size, false);
            let mut minus = orig.clone();
            minus[i] -= eps;
            let (l_minus, _, _) =
                sparse_weighted_ce_cpu_ref(&mut minus, &targets, &weights, vocab_size, false);
            let fd = (l_plus - l_minus) / (2.0 * eps);
            assert!(
                (grads[i] - fd).abs() < 2e-3,
                "RL finite-diff mismatch at i={i}: analytic={}, fd={fd}",
                grads[i]
            );
        }
    }

    #[test]
    fn exact_entropy_formula_and_edge_cases() {
        // 1. Uniform logits -> exact H = ln(V)
        for &v in &[1usize, 2, 7, 16, 100] {
            let mut logits = vec![4.25_f32; v];
            let (_, logps, ents) =
                sparse_weighted_ce_cpu_ref(&mut logits, &[0], &[1.0], v, false);
            let expected_h = (v as f64).ln() as f32;
            assert!(
                (ents[0] - expected_h).abs() < 1e-5,
                "uniform V={v}: got H={}, expected {expected_h}",
                ents[0]
            );
            assert!(
                (logps[0] + expected_h).abs() < 1e-5,
                "uniform V={v}: got logp={}, expected -ln(V)={}",
                logps[0],
                -expected_h
            );
        }

        // 2. Peaked (near one-hot) logits -> H ≈ 0.0
        let mut peaked = vec![-100.0_f32; 16];
        peaked[5] = 100.0;
        let (_, logps, ents) = sparse_weighted_ce_cpu_ref(&mut peaked, &[5], &[1.0], 16, false);
        assert!(ents[0].abs() < 1e-6, "peaked entropy should be ~0, got {}", ents[0]);
        assert!(logps[0].abs() < 1e-6, "peaked target logp should be ~0, got {}", logps[0]);

        // 3. Shift invariance + direct comparison with -sum_v p_v * ln(p_v)
        let base = det_logits(4, 33, 55);
        let shifted: Vec<f32> = base.iter().map(|&z| z + 1000.0).collect();
        let targets = vec![0u32, 15, 32, 7];
        let weights = vec![0.25; 4];

        let mut b_mut = base.clone();
        let mut s_mut = shifted;
        let (l_b, lp_b, e_b) =
            sparse_weighted_ce_cpu_ref(&mut b_mut, &targets, &weights, 33, true);
        let (l_s, lp_s, e_s) =
            sparse_weighted_ce_cpu_ref(&mut s_mut, &targets, &weights, 33, true);

        assert!((l_b - l_s).abs() < 1e-4);
        for t in 0..4 {
            assert!((lp_b[t] - lp_s[t]).abs() < 1e-4);
            assert!((e_b[t] - e_s[t]).abs() < 1e-4);

            let probs = naive_softmax_f64(&base[t * 33..(t + 1) * 33]);
            let direct_h: f64 = -probs
                .iter()
                .filter(|&&p| p > 0.0)
                .map(|&p| p * p.ln())
                .sum::<f64>();
            assert!(
                (f64::from(e_b[t]) - direct_h).abs() < 1e-5,
                "entropy mismatch at t={t}: got {}, direct {direct_h}",
                e_b[t]
            );
        }

        // 4. Forbidden vocab logits set to -inf must produce finite entropy (0 * -inf = 0)
        let mut masked_vocab = vec![f32::NEG_INFINITY, 1.0, 2.0, f32::NEG_INFINITY];
        let (loss, logps, ents) =
            sparse_weighted_ce_cpu_ref(&mut masked_vocab, &[2], &[1.0], 4, true);
        assert!(loss.is_finite());
        assert!(logps[0].is_finite());
        assert!(ents[0].is_finite());
        // Matches 2-element softmax over [1.0, 2.0]
        let mut two = vec![1.0_f32, 2.0];
        let (loss2, logps2, ents2) = sparse_weighted_ce_cpu_ref(&mut two, &[1], &[1.0], 2, true);
        assert!((loss - loss2).abs() < 1e-6);
        assert!((logps[0] - logps2[0]).abs() < 1e-6);
        assert!((ents[0] - ents2[0]).abs() < 1e-6);
        assert_eq!(masked_vocab[0].to_bits(), 0);
        assert_eq!(masked_vocab[3].to_bits(), 0);
        assert!((masked_vocab[1] - two[0]).abs() < 1e-6);
        assert!((masked_vocab[2] - two[1]).abs() < 1e-6);

        // 5. Empty input
        let mut empty = Vec::<f32>::new();
        let (l_e, lp_e, e_e) = sparse_weighted_ce_cpu_ref(&mut empty, &[], &[], 16, true);
        assert_eq!(l_e, 0.0);
        assert!(lp_e.is_empty());
        assert!(e_e.is_empty());
    }

    #[test]
    #[should_panic(expected = "target token out of range")]
    fn cpu_ref_rejects_out_of_range_target() {
        let mut logits = vec![0.0_f32; 8];
        let _ = sparse_weighted_ce_cpu_ref(&mut logits, &[8], &[1.0], 8, false);
    }

    #[test]
    fn ptx_emission_sm61_and_sm52() {
        assert_eq!(IGNORE_TARGET_ID, u32::MAX);
        assert_eq!(RL_LOSS_THREADS, 256);
        const { assert!(SparseWeightedCeFwdBwdKernel::SMEM_BYTES <= 128) };

        for target in [TargetArch::Sm61, TargetArch::Sm52] {
            let ptx = emit_sparse_weighted_ce_ptx(target);

            // Header & target
            assert!(ptx.contains(".version 7.8"));
            assert!(ptx.contains(&format!(".target {}", target.ptx_target())));
            assert!(ptx.contains(".address_size 64"));
            assert!(ptx.contains(&format!(".visible .entry {SPARSE_WEIGHTED_CE_NAME}(")));
            assert!(ptx.contains(".shared .align 16 .b8 smem[112];"));
            assert!(!ptx.contains(".local"), "kernel must use 0 B stack / local memory");

            // All 9 kernel parameters present
            for param in [
                "p_logits",
                "p_targets",
                "p_token_weights",
                "p_logprobs_out",
                "p_entropy_out",
                "p_loss_out",
                "p_vocab",
                "p_write_grad",
                "p_use_v4",
            ] {
                assert!(ptx.contains(param), "missing parameter {param} for {target}");
            }

            // Key instructions matching codebase conventions
            assert!(ptx.contains("setp.ge.u32 %p0, %r_tgt, %r_v;"));
            assert!(ptx.contains("shfl.sync.down.b32 %r_shfl, %r_shfl, 16, 31, 0xffffffff;"));
            assert!(ptx.contains("ld.global.v4.f32"));
            assert!(ptx.contains("st.global.v4.f32"));
            assert!(ptx.contains("red.global.add.f32 [%rd_a], %f_sc;"));
            assert!(ptx.contains("rcp.rn.f32 %f_sc, %f_l;"));
            assert!(ptx.contains("lg2.approx.f32 %f_lhi, %f_l;"));
            assert!(ptx.contains("ex2.approx.f32"));
            assert!(ptx.contains("@!%p0 fma.rn.f32 %f_wsum, %f_sc, %f_diff, %f_wsum;"));
            assert!(ptx.contains("membar.cta;"));
            assert!(ptx.contains("bar.sync 0;"));
            assert!(
                !ptx.contains("st.global.f32 [%rd_a], 0f"),
                "PTX st.global cannot take an immediate operand"
            );

            // Structural check: every referenced register is declared & every branch target exists
            let mut declared_regs = HashSet::new();
            let mut defined_labels = HashSet::new();
            let mut branch_targets = Vec::new();
            let special_regs: HashSet<&str> = ["%tid.x", "%ctaid.x"].into_iter().collect();

            for raw_line in ptx.lines() {
                let line = raw_line.trim();
                if line.starts_with(".reg ") {
                    for tok in line.split(|c: char| c.is_whitespace() || c == ',' || c == ';') {
                        if tok.starts_with('%') {
                            declared_regs.insert(tok.to_string());
                        }
                    }
                } else if let Some(lbl) = line.strip_suffix(':') {
                    assert!(
                        defined_labels.insert(lbl.to_string()),
                        "duplicate label {lbl} for {target}"
                    );
                } else {
                    if let Some(idx) = line.find("bra ") {
                        let rest = line[idx + 4..].trim().trim_end_matches(';');
                        branch_targets.push(rest.to_string());
                    }
                    if !line.starts_with('.') {
                        for tok in line.split(|c: char| {
                            c.is_whitespace()
                                || matches!(c, ',' | ';' | '[' | ']' | '{' | '}' | '+' | '@' | '!')
                        }) {
                            if tok.starts_with('%') && !special_regs.contains(tok) {
                                assert!(
                                    declared_regs.contains(tok),
                                    "undeclared PTX register {tok} in line: {line}"
                                );
                            }
                        }
                    }
                }
            }
            for target_lbl in branch_targets {
                assert!(
                    defined_labels.contains(&target_lbl),
                    "undefined PTX branch label {target_lbl} for {target}"
                );
            }

            // Theoretical 100% occupancy check at the 32-register budget ceiling
            let occ = compute_occupancy(
                target,
                RL_LOSS_THREADS,
                32,
                SparseWeightedCeFwdBwdKernel::SMEM_BYTES,
            );
            assert!(
                (occ.percent() - 100.0).abs() < 1e-6,
                "{target} occupancy at 32 regs / {} B SMEM expected 100%, got {:.1}%",
                SparseWeightedCeFwdBwdKernel::SMEM_BYTES,
                occ.percent()
            );
        }
    }
}
