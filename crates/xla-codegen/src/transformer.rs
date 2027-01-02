//! End-to-end 4-Bit Transformer Training Engine targeting NVIDIA Pascal (`sm_61`, GTX 1080)
//! and Maxwell (`sm_52`).
//!
//! Combines all Phase 1–7b components into a single zero-allocation `ThreeRegionArena` training
//! engine:
//! - Canonical planar `Q4Block` weights (`xla_ir::q4_layout`) for all linear projections (`QKV`,
//!   `O`, `Gate+Up`, `Down`, `LM Head`) with **zero FP32 weight materialization in VRAM**
//! - Fused `W_qkv` (`[D_q + 2*D_kv, D]`) and `W_gate_up` (`[2*H, D]`) collapsing 7 linear
//!   projections into 4 wide GEMMs per layer in Forward, Backward `dX`, and Backward `dW`
//! - Forward linear projections via [`GemmQ4Kernel`] (`NT`), backward `dX` via Q4-native
//!   [`GemmQ4Kernel`] (`NN`), backward `dW` via [`GemmF32Kernel`] (`TN`)
//! - Causal RoPE FlashAttention-2 forward & backward operating directly on zero-copy strided
//!   packed QKV [`FlashAttnLayout::Bnhd`] (`[B, N, D_q + 2*D_kv]`) with zero split/concat copies
//! - In-place 4-bit stochastic-rounding decoupled AdamW ([`AdamWQ4StochasticKernel`]) + FP32 AdamW
//!   ([`AdamWF32Kernel`]) for embeddings and RMSNorm weights
//! - 8 roofline-first fused PTX `.version 7.8` helper kernels (`256` threads, `<= 40` regs,
//!   `0` local spills, `0` stack on both `sm_61` and `sm_52`):
//!   - [`EmbeddingFwdKernel`], [`EmbeddingBwdKernel`]
//!   - [`RmsNormFwdInvKernel`], [`RmsNormBwdKernel`]
//!   - [`SwiGluFwdKernel`], [`SwiGluBwdKernel`] (interleaved-row `[T, 2*H]` fused SwiGLU)
//!   - [`AddInplaceKernel`]
//!   - [`SparseCrossEntropyFwdBwdKernel`] (in-place logits -> `d_logits`, zero extra `[T, V]` buffer)
//! - Optional full layer activation checkpointing (`checkpoint_layers: true`) reducing Region 2
//!   saved activations by ~11x so a 134.1M-parameter 4-bit Transformer trains in ~2.0 GB VRAM.

use std::ffi::c_void;
use std::fmt::Write;
use std::path::Path;

use xla_ir::q4_layout;
use xla_runtime::{
    BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, ThreeRegionArena,
    ThreeRegionSpec, TimingEvent, VramArena, DEFAULT_ALIGN,
};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::decode_kv::{
    kv_cache_bytes, ChunkedCausalAttnGqaF16KvKernel, ChunkedCausalAttnGqaF16KvLaunchArgs,
    DecodeAttnGqaF16KvKernel, DecodeAttnGqaF16KvLaunchArgs, PackedQkvQkNormKernel,
    PackedQkvQkNormLaunchArgs, RopeSplitKvAppendF16Kernel, RopeSplitKvAppendLaunchArgs,
    DECODE_ATTN_THREADS, DECODE_THREADS, QK_NORM_THREADS,
};
use crate::embedding_q4::{EmbeddingFwdQ4F16Kernel, EmbeddingFwdQ4Kernel, EMBEDDING_Q4_THREADS};
use crate::epilogue::EpilogueKind;
use crate::error::{CodegenError, Result};
use crate::flash_attention::{
    flash_attn_lse_bytes, flash_attn_packed_qkv_views, flash_attn_workspace_bytes,
    FlashAttnBwdKernel, FlashAttnBwdLaunchArgs, FlashAttnConfig, FlashAttnFwdKernel,
    FlashAttnFwdLaunchArgs, FlashAttnLayout, FLASH_ATTN_THREADS,
};
use crate::gemm_f32::{GemmF32Config, GemmF32Kernel, GemmF32LaunchArgs};
use crate::gemm_q4_f32::{GemmQ4Config, GemmQ4Kernel, GemmQ4LaunchArgs};
use crate::grad_accum::{HostFp16GradAccum, GRAD_ACCUM_THREADS};
use crate::offload::{
    offload_host_staging_bytes, offload_param_host_bytes, offload_vram_staging_bytes,
    CpuOffloadOptimizer, OFFLOAD_CHUNK_ELEMS,
};
use crate::optimizer::{
    AdamWF32Kernel, AdamWF32LaunchArgs, AdamWParams, AdamWQ4Config, AdamWQ4LaunchArgs,
    AdamWQ4StochasticKernel, OptimizerKind, OPTIMIZER_THREADS,
};
use crate::optimizer_adafactor::{
    adafactor_1d_state_bytes, adafactor_2d_layout, adafactor_scratch_bytes, Adafactor1DLaunchArgs,
    Adafactor2DF32LaunchArgs, Adafactor2DQ4LaunchArgs, AdafactorF32MatrixKernel,
    AdafactorF32VectorKernel, AdafactorFactors2DKernel, AdafactorFactors2DLaunchArgs,
    AdafactorQ4Kernel,
};
use crate::optimizer_quant::{
    quant4_layout, quant8_layout, AdamW4BitF32Kernel, AdamW4BitQ4Kernel, AdamW8BitF32Kernel,
    AdamW8BitQ4Kernel, AdamWQuantF32LaunchArgs, AdamWQuantQ4LaunchArgs, ADAMW_4BIT_BLOCK_SIZE,
    ADAMW_8BIT_BLOCK_SIZE,
};
use crate::rl_loss::{SparseWeightedCeFwdBwdKernel, IGNORE_TARGET_ID, RL_LOSS_THREADS};

/// Threads per block for all Transformer PTX helper kernels (`8` warps).
pub const TRANSFORMER_HELPER_THREADS: u32 = 256;
const WARPS_PER_BLOCK: u32 = TRANSFORMER_HELPER_THREADS / 32;

const EMB_FWD_NAME: &str = "transformer_embedding_fwd";
const EMB_FWD_F16_NAME: &str = "transformer_embedding_fwd_f16";
const EMB_BWD_NAME: &str = "transformer_embedding_bwd";
const RMS_FWD_NAME: &str = "transformer_rmsnorm_fwd_inv";
const RMS_FWD_F16_NAME: &str = "transformer_rmsnorm_fwd_inv_f16";
const RESIDUAL_RMS_FWD_NAME: &str = "transformer_residual_rmsnorm_fwd_inv";
const RESIDUAL_RMS_FWD_F16_NAME: &str = "transformer_residual_rmsnorm_fwd_inv_f16";
const RMS_BWD_NAME: &str = "transformer_rmsnorm_bwd";
const RMS_BWD_F16_NAME: &str = "transformer_rmsnorm_bwd_f16";
const SWIGLU_FWD_NAME: &str = "transformer_swiglu_fwd";
const SWIGLU_BWD_NAME: &str = "transformer_swiglu_bwd";
const SWIGLU_FWD_F16_NAME: &str = "transformer_swiglu_fwd_f16";
const SWIGLU_BWD_F16_NAME: &str = "transformer_swiglu_bwd_f16";
const ADD_INPLACE_NAME: &str = "transformer_add_inplace";
const SPARSE_CE_NAME: &str = "transformer_sparse_ce_fwd_bwd";

/// Golden-ratio odd constant used to decorrelate per-tensor Q4 stochastic rounding seeds.
const SEED_STRIDE: u32 = 0x9E37_79B9;

// ============================================================================
// Host Q4 Quantizer (bit-exact with `xla_cpu_ref::quantize_q4_bytes`)
// ============================================================================

/// Quantize a host `f32` slice into canonical planar [`xla_ir::q4_layout`] bytes.
///
/// Matches `xla_cpu_ref::quantize_q4_bytes` bit-for-bit:
/// `scale = max_abs / 7.0`, `q = round(clamp(val / scale, -8.0, 7.0)) + 8` (or `8` if `scale == 0`).
pub fn quantize_q4_host(values: &[f32], group_size: usize) -> Result<Vec<u8>> {
    let layout = q4_layout(values.len(), group_size)?;
    let mut buf = vec![0u8; layout.total_bytes];

    for b in 0..layout.num_blocks {
        let start = b * group_size;
        let end = (start + group_size).min(values.len());
        let max_abs = values[start..end]
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);
        let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };

        let scale_off = layout.scales_offset + b * 4;
        buf[scale_off..scale_off + 4].copy_from_slice(&scale.to_le_bytes());

        for (i, &val) in values[start..end]
            .iter()
            .enumerate()
            .map(|(o, v)| (start + o, v))
        {
            let q = if scale == 0.0 {
                8u8
            } else {
                ((val / scale).round().clamp(-8.0, 7.0) as i32 + 8) as u8
            };
            let byte_idx = i / 2;
            if i.is_multiple_of(2) {
                buf[byte_idx] = (buf[byte_idx] & 0xF0) | (q & 0x0F);
            } else {
                buf[byte_idx] = (buf[byte_idx] & 0x0F) | ((q & 0x0F) << 4);
            }
        }
    }

    Ok(buf)
}

/// Validates that `bytes` has exact canonical planar [`xla_ir::q4_layout`] size for
/// `(numel, group_size)` and that every per-block `f32` scale is finite and non-negative.
pub fn validate_q4_bytes(bytes: &[u8], numel: usize, group_size: usize) -> Result<()> {
    let layout = q4_layout(numel, group_size)?;
    if bytes.len() != layout.total_bytes {
        return Err(CodegenError::Checkpoint(format!(
            "Q4 buffer byte length mismatch for numel={numel}, group_size={group_size}: expected {}, got {}",
            layout.total_bytes,
            bytes.len()
        )));
    }
    for b in 0..layout.num_blocks {
        let scale_off = layout.scales_offset + b * 4;
        let scale = f32::from_le_bytes(
            bytes[scale_off..scale_off + 4]
                .try_into()
                .expect("4-byte scale slice"),
        );
        if !scale.is_finite() || scale < 0.0 {
            return Err(CodegenError::Checkpoint(format!(
                "invalid Q4 scale at block {b}: {scale} (must be finite and >= 0.0)"
            )));
        }
    }
    Ok(())
}

/// Dequantize a canonical planar [`xla_ir::q4_layout`] byte buffer back to host `f32` values.
///
/// Matches `xla_cpu_ref::dequantize_q4_bytes` bit-for-bit:
/// `val = (q as f32 - 8.0) * scale`, with low nibble = even index, high nibble = odd index,
/// and little-endian `f32` scales starting at `layout.scales_offset`.
pub fn dequantize_q4_host(bytes: &[u8], numel: usize, group_size: usize) -> Result<Vec<f32>> {
    let layout = q4_layout(numel, group_size)?;
    if bytes.len() != layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "Q4 buffer byte length mismatch for numel={numel}, group_size={group_size}: expected {}, got {}",
            layout.total_bytes,
            bytes.len()
        )));
    }

    let mut out = Vec::with_capacity(numel);
    for b in 0..layout.num_blocks {
        let scale_off = layout.scales_offset + b * 4;
        let scale = f32::from_le_bytes(
            bytes[scale_off..scale_off + 4]
                .try_into()
                .expect("4-byte scale slice"),
        );
        let start = b * group_size;
        let end = (start + group_size).min(numel);
        for i in start..end {
            let byte = bytes[i / 2];
            let q = if i.is_multiple_of(2) {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            out.push((f32::from(q) - 8.0) * scale);
        }
    }
    Ok(out)
}

// ============================================================================
// Shared PTX Emission Helpers
// ============================================================================

fn emit_ptx_header(out: &mut String, target: TargetArch) {
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
}

/// Emit CTA-wide FP32 sum reduction across 256 threads (8 warps) using `32 B` SMEM and broadcast
/// the result back to all 256 threads in `val_reg`.
///
/// Requires `%r_lane`, `%r_warp`, `%r_shfl`, `%r_smem`, `%r_soff`, `%f_peer`, `%p_red`.
fn emit_cta_sum_broadcast(out: &mut String, val_reg: &str, label: &str) {
    for delta in [16u32, 8, 4, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, {val_reg};").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_peer, %r_shfl;").unwrap();
        writeln!(out, "    add.rn.f32 {val_reg}, {val_reg}, %f_peer;").unwrap();
    }
    writeln!(out, "    setp.eq.u32 %p_red, %r_lane, 0;").unwrap();
    writeln!(out, "    @!%p_red bra {label}_SKIP_ST;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_warp, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff], {val_reg};").unwrap();
    writeln!(out, "{label}_SKIP_ST:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "    setp.ne.u32 %p_red, %r_warp, 0;").unwrap();
    writeln!(out, "    @%p_red bra {label}_AFTER_W0;").unwrap();
    writeln!(out, "    mov.f32 {val_reg}, 0f00000000;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_red, %r_lane, {WARPS_PER_BLOCK};").unwrap();
    writeln!(out, "    @!%p_red bra {label}_W0_SHFL;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_lane, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    ld.shared.f32 {val_reg}, [%r_soff];").unwrap();
    writeln!(out, "{label}_W0_SHFL:").unwrap();
    for delta in [4u32, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, {val_reg};").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_peer, %r_shfl;").unwrap();
        writeln!(out, "    add.rn.f32 {val_reg}, {val_reg}, %f_peer;").unwrap();
    }
    writeln!(out, "    setp.eq.u32 %p_red, %r_lane, 0;").unwrap();
    writeln!(out, "    @%p_red st.shared.f32 [%r_smem], {val_reg};").unwrap();
    writeln!(out, "{label}_AFTER_W0:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    ld.shared.f32 {val_reg}, [%r_smem];").unwrap();
}

/// Emit NaN-safe online `(m, l)` merge: `(m_a, l_a) = merge((m_a, l_a), (m_b, l_b))`.
/// Uses `%f_mhi, %f_mlo, %f_lhi, %f_llo, %f_diff, %f_sc, %p_mge, %p_meq`.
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

/// Emit CTA-wide online `(m, l)` reduction across 256 threads using `64 B` SMEM and broadcast
/// `(m_reg, l_reg)` to all 256 threads.
fn emit_cta_online_ml_broadcast(out: &mut String, m_reg: &str, l_reg: &str, label: &str) {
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
        emit_online_merge(out, m_reg, l_reg, "%f_pm", "%f_pl");
    }

    writeln!(out, "    setp.eq.u32 %p_red, %r_lane, 0;").unwrap();
    writeln!(out, "    @!%p_red bra {label}_SKIP_ST;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_warp, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff], {m_reg};").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff+32], {l_reg};").unwrap();
    writeln!(out, "{label}_SKIP_ST:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "    setp.ne.u32 %p_red, %r_warp, 0;").unwrap();
    writeln!(out, "    @%p_red bra {label}_AFTER_W0;").unwrap();
    writeln!(out, "    mov.f32 {m_reg}, 0fFF800000;").unwrap();
    writeln!(out, "    mov.f32 {l_reg}, 0f00000000;").unwrap();
    writeln!(out, "    setp.lt.u32 %p_red, %r_lane, {WARPS_PER_BLOCK};").unwrap();
    writeln!(out, "    @!%p_red bra {label}_W0_SHFL;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_lane, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    ld.shared.f32 {m_reg}, [%r_soff];").unwrap();
    writeln!(out, "    ld.shared.f32 {l_reg}, [%r_soff+32];").unwrap();
    writeln!(out, "{label}_W0_SHFL:").unwrap();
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
        emit_online_merge(out, m_reg, l_reg, "%f_pm", "%f_pl");
    }
    writeln!(out, "    setp.eq.u32 %p_red, %r_lane, 0;").unwrap();
    writeln!(out, "    @%p_red st.shared.f32 [%r_smem], {m_reg};").unwrap();
    writeln!(out, "    @%p_red st.shared.f32 [%r_smem+32], {l_reg};").unwrap();
    writeln!(out, "{label}_AFTER_W0:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    ld.shared.f32 {m_reg}, [%r_smem];").unwrap();
    writeln!(out, "    ld.shared.f32 {l_reg}, [%r_smem+32];").unwrap();
}

// ============================================================================
// 1. EmbeddingFwdKernel
// ============================================================================

/// Emit PTX for [`EmbeddingFwdKernel`] (`out[t, d] = emb[tok[t], d]`).
pub fn emit_embedding_fwd_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(2048);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {EMB_FWD_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_emb,").unwrap();
    writeln!(out, "    .param .u64 p_tok,").unwrap();
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u32 p_d_model,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_d, %r_d4, %r_tok, %r_c, %r_v4;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_emb, %rd_tok, %rd_out, %rd_db, %rd_tmp, %rd_src, %rd_dst, %rd_off;"
    )
    .unwrap();
    writeln!(out, "    .reg .f32 %f0, %f1, %f2, %f3;").unwrap();
    writeln!(out, "    .reg .pred %p0;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_emb, [p_emb];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tok, [p_tok];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();
    writeln!(out, "    ld.param.u32 %r_d, [p_d_model];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_tok, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.u32 %r_tok, [%rd_tmp];").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_db, %r_d, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_tok;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_tmp, %rd_db;").unwrap();
    writeln!(out, "    add.u64 %rd_emb, %rd_emb, %rd_off;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_bid;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_tmp, %rd_db;").unwrap();
    writeln!(out, "    add.u64 %rd_out, %rd_out, %rd_off;").unwrap();

    writeln!(out, "    setp.eq.u32 %p0, %r_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra SCALAR_PATH;").unwrap();

    writeln!(out, "    shr.u32 %r_d4, %r_d, 2;").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "LOOP_V4:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_src, %rd_emb, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_out, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd_src];"
    )
    .unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_dst], {{%f0, %f1, %f2, %f3}};"
    )
    .unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra LOOP_V4;").unwrap();

    writeln!(out, "SCALAR_PATH:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "LOOP_S:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_src, %rd_emb, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_out, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f0, [%rd_src];").unwrap();
    writeln!(out, "    st.global.f32 [%rd_dst], %f0;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra LOOP_S;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `EmbeddingFwdKernel` (`out[t, d] = emb[tok[t], d]`).
#[derive(Debug, Clone)]
pub struct EmbeddingFwdKernel {
    kernel: PtxKernel,
    target: TargetArch,
}

impl EmbeddingFwdKernel {
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_embedding_fwd_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(EMB_FWD_NAME)?;
        Ok(Self { kernel, target })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, TRANSFORMER_HELPER_THREADS, self.jit_stats(), 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        emb: BufferSlice,
        tokens: BufferSlice,
        out: BufferSlice,
        num_tokens: u32,
        d_model: u32,
    ) -> Result<()> {
        if num_tokens == 0 || d_model == 0 {
            return Ok(());
        }
        let mut p_emb = arena.device_ptr(emb)?;
        let mut p_tok = arena.device_ptr(tokens)?;
        let mut p_out = arena.device_ptr(out)?;
        let mut d = d_model;
        let mut use_v4: u32 = u32::from(d_model.is_multiple_of(4) && ((p_emb | p_out) & 0xF) == 0);

        let mut params: [*mut c_void; 5] = [
            &mut p_emb as *mut u64 as *mut c_void,
            &mut p_tok as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut d as *mut u32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [num_tokens, 1, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 1b. EmbeddingFwdF16Kernel (Fused FP32 Emb Lookup -> Packed F16 Residual Out)
// ============================================================================

/// Emit PTX for [`EmbeddingFwdF16Kernel`] (`out_f16[t, d] = f16(emb_f32[tok[t], d])`).
///
/// Vectorized path (`D % 4 == 0`, 16 B aligned `emb`, 8 B aligned `out`) reads 4xFP32 via
/// `ld.global.nc.v4.f32`, converts to IEEE 754 F16 via `cvt.rn.f16.f32` + `mov.b32`, and stores
/// 4xF16 coalesced via `st.global.v2.u32`. Scalar `.b16` fallback handles arbitrary `D`.
/// Targets `<= 32` regs, `0 B` SMEM, `100%` occ, `0` spills / `0` stack on `sm_61` & `sm_52`.
pub fn emit_embedding_fwd_f16_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(2560);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {EMB_FWD_F16_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_emb,").unwrap();
    writeln!(out, "    .param .u64 p_tok,").unwrap();
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u32 p_d_model,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_d, %r_d4, %r_tok, %r_c, %r_v4, %r_p0, %r_p1;"
    )
    .unwrap();
    writeln!(out, "    .reg .b16 %h0, %h1;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_emb, %rd_tok, %rd_out, %rd_db4, %rd_db2, %rd_tmp, %rd_src, %rd_dst, %rd_off;"
    )
    .unwrap();
    writeln!(out, "    .reg .f32 %f0, %f1, %f2, %f3;").unwrap();
    writeln!(out, "    .reg .pred %p0;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_emb, [p_emb];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tok, [p_tok];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();
    writeln!(out, "    ld.param.u32 %r_d, [p_d_model];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_tok, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.u32 %r_tok, [%rd_tmp];").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_db4, %r_d, 4;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_db2, %r_d, 2;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_tok;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_tmp, %rd_db4;").unwrap();
    writeln!(out, "    add.u64 %rd_emb, %rd_emb, %rd_off;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_bid;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_tmp, %rd_db2;").unwrap();
    writeln!(out, "    add.u64 %rd_out, %rd_out, %rd_off;").unwrap();

    writeln!(out, "    setp.eq.u32 %p0, %r_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra SCALAR_PATH;").unwrap();

    writeln!(out, "    shr.u32 %r_d4, %r_d, 2;").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "LOOP_V4:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_src, %rd_emb, %rd_off;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 8;").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_out, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd_src];"
    )
    .unwrap();
    writeln!(out, "    cvt.rn.f16.f32 %h0, %f0;").unwrap();
    writeln!(out, "    cvt.rn.f16.f32 %h1, %f1;").unwrap();
    writeln!(out, "    mov.b32 %r_p0, {{%h0, %h1}};").unwrap();
    writeln!(out, "    cvt.rn.f16.f32 %h0, %f2;").unwrap();
    writeln!(out, "    cvt.rn.f16.f32 %h1, %f3;").unwrap();
    writeln!(out, "    mov.b32 %r_p1, {{%h0, %h1}};").unwrap();
    writeln!(out, "    st.global.v2.u32 [%rd_dst], {{%r_p0, %r_p1}};").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra LOOP_V4;").unwrap();

    writeln!(out, "SCALAR_PATH:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "LOOP_S:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_src, %rd_emb, %rd_off;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_out, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f0, [%rd_src];").unwrap();
    writeln!(out, "    cvt.rn.f16.f32 %h0, %f0;").unwrap();
    writeln!(out, "    st.global.b16 [%rd_dst], %h0;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra LOOP_S;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `EmbeddingFwdF16Kernel` (`out_f16[t, d] = f16(emb_f32[tok[t], d])`).
#[derive(Debug, Clone)]
pub struct EmbeddingFwdF16Kernel {
    kernel: PtxKernel,
    target: TargetArch,
}

impl EmbeddingFwdF16Kernel {
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_embedding_fwd_f16_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(EMB_FWD_F16_NAME)?;
        Ok(Self { kernel, target })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, TRANSFORMER_HELPER_THREADS, self.jit_stats(), 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        emb_f32: BufferSlice,
        tokens: BufferSlice,
        out_f16: BufferSlice,
        num_tokens: u32,
        d_model: u32,
    ) -> Result<()> {
        if num_tokens == 0 || d_model == 0 {
            return Ok(());
        }
        let mut p_emb = arena.device_ptr(emb_f32)?;
        let mut p_tok = arena.device_ptr(tokens)?;
        let mut p_out = arena.device_ptr(out_f16)?;
        let mut d = d_model;
        let mut use_v4: u32 =
            u32::from(d_model.is_multiple_of(4) && (p_emb & 0xF) == 0 && (p_out & 0x7) == 0);

        let mut params: [*mut c_void; 5] = [
            &mut p_emb as *mut u64 as *mut c_void,
            &mut p_tok as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut d as *mut u32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [num_tokens, 1, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 2. EmbeddingBwdKernel
// ============================================================================

const STRIDED_COPY_2D_NAME: &str = "xla_strided_copy_2d_f32";

/// Emit PTX for [`EmbeddingBwdKernel`] (`d_emb[tok[t] - v_start, d] += d_out[t, d]` for
/// `v_start <= tok[t] < v_start + v_count`).
/// Uses coalesced `v4` loads from `d_out` when aligned and `d_model % 4 == 0`.
pub fn emit_embedding_bwd_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(2048);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {EMB_BWD_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_d_out,").unwrap();
    writeln!(out, "    .param .u64 p_tok,").unwrap();
    writeln!(out, "    .param .u64 p_d_emb,").unwrap();
    writeln!(out, "    .param .u32 p_d_model,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4,").unwrap();
    writeln!(out, "    .param .u32 p_v_start,").unwrap();
    writeln!(out, "    .param .u32 p_v_count").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_d, %r_d4, %r_tok, %r_c, %r_v4, %r_vs, %r_vc;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_dout, %rd_tok, %rd_demb, %rd_db, %rd_tmp, %rd_src, %rd_dst, %rd_off;"
    )
    .unwrap();
    writeln!(out, "    .reg .f32 %f0, %f1, %f2, %f3;").unwrap();
    writeln!(out, "    .reg .pred %p0;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dout, [p_d_out];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tok, [p_tok];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_demb, [p_d_emb];").unwrap();
    writeln!(out, "    ld.param.u32 %r_d, [p_d_model];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();
    writeln!(out, "    ld.param.u32 %r_vs, [p_v_start];").unwrap();
    writeln!(out, "    ld.param.u32 %r_vc, [p_v_count];").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_tok, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.u32 %r_tok, [%rd_tmp];").unwrap();

    // Range guard for vocab-tiled embedding updates: skip if tok < v_start or (tok - v_start) >= v_count.
    writeln!(out, "    setp.lt.u32 %p0, %r_tok, %r_vs;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    sub.u32 %r_tok, %r_tok, %r_vs;").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_tok, %r_vc;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_db, %r_d, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_bid;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_tmp, %rd_db;").unwrap();
    writeln!(out, "    add.u64 %rd_dout, %rd_dout, %rd_off;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_tok;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_tmp, %rd_db;").unwrap();
    writeln!(out, "    add.u64 %rd_demb, %rd_demb, %rd_off;").unwrap();

    writeln!(out, "    setp.eq.u32 %p0, %r_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra SCALAR_PATH;").unwrap();

    writeln!(out, "    shr.u32 %r_d4, %r_d, 2;").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "LOOP_V4:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_src, %rd_dout, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_demb, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd_src];"
    )
    .unwrap();
    writeln!(out, "    red.global.add.f32 [%rd_dst], %f0;").unwrap();
    writeln!(out, "    red.global.add.f32 [%rd_dst+4], %f1;").unwrap();
    writeln!(out, "    red.global.add.f32 [%rd_dst+8], %f2;").unwrap();
    writeln!(out, "    red.global.add.f32 [%rd_dst+12], %f3;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra LOOP_V4;").unwrap();

    writeln!(out, "SCALAR_PATH:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_src, %rd_dout, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_demb, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f0, [%rd_src];").unwrap();
    writeln!(out, "    red.global.add.f32 [%rd_dst], %f0;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra LOOP;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `EmbeddingBwdKernel` (`d_emb[tok[t], d] += d_out[t, d]` via `red.global.add.f32`).
#[derive(Debug, Clone)]
pub struct EmbeddingBwdKernel {
    kernel: PtxKernel,
    target: TargetArch,
}

impl EmbeddingBwdKernel {
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_embedding_bwd_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(EMB_BWD_NAME)?;
        Ok(Self { kernel, target })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, TRANSFORMER_HELPER_THREADS, self.jit_stats(), 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        d_out: BufferSlice,
        tokens: BufferSlice,
        d_emb: BufferSlice,
        num_tokens: u32,
        d_model: u32,
    ) -> Result<()> {
        self.launch_vocab_range(
            arena,
            stream,
            d_out,
            tokens,
            d_emb,
            num_tokens,
            d_model,
            0,
            u32::MAX,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_vocab_range(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        d_out: BufferSlice,
        tokens: BufferSlice,
        d_emb: BufferSlice,
        num_tokens: u32,
        d_model: u32,
        v_start: u32,
        v_count: u32,
    ) -> Result<()> {
        if num_tokens == 0 || d_model == 0 || v_count == 0 {
            return Ok(());
        }
        let mut p_dout = arena.device_ptr(d_out)?;
        let mut p_tok = arena.device_ptr(tokens)?;
        let mut p_demb = arena.device_ptr(d_emb)?;
        let mut d = d_model;
        let mut use_v4: u32 =
            u32::from(d_model.is_multiple_of(4) && ((p_dout | p_demb) & 0xF) == 0);
        let mut vs = v_start;
        let mut vc = v_count;

        let mut params: [*mut c_void; 7] = [
            &mut p_dout as *mut u64 as *mut c_void,
            &mut p_tok as *mut u64 as *mut c_void,
            &mut p_demb as *mut u64 as *mut c_void,
            &mut d as *mut u32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
            &mut vs as *mut u32 as *mut c_void,
            &mut vc as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [num_tokens, 1, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

/// Emit PTX for [`StridedCopy2DKernel`]: copies `dst[r, c] = src[r, col_offset + c]` for
/// `r in 0..rows`, `c in 0..dst_cols` (used to extract contiguous vocab tiles out of `d_logits`).
pub fn emit_strided_copy_2d_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(1536);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {STRIDED_COPY_2D_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_src,").unwrap();
    writeln!(out, "    .param .u64 p_dst,").unwrap();
    writeln!(out, "    .param .u32 p_src_cols,").unwrap();
    writeln!(out, "    .param .u32 p_dst_cols,").unwrap();
    writeln!(out, "    .param .u32 p_col_offset,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_sc, %r_dc, %r_co, %r_v4, %r_dc4, %r_c;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_src, %rd_dst, %rd_row, %rd_off, %rd_s, %rd_d;"
    )
    .unwrap();
    writeln!(out, "    .reg .f32 %f0, %f1, %f2, %f3;").unwrap();
    writeln!(out, "    .reg .pred %p0;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_src, [p_src];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dst, [p_dst];").unwrap();
    writeln!(out, "    ld.param.u32 %r_sc, [p_src_cols];").unwrap();
    writeln!(out, "    ld.param.u32 %r_dc, [p_dst_cols];").unwrap();
    writeln!(out, "    ld.param.u32 %r_co, [p_col_offset];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();

    // src row ptr = src + (bid * src_cols + col_offset) * 4
    writeln!(out, "    mul.wide.u32 %rd_row, %r_bid, %r_sc;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_co;").unwrap();
    writeln!(out, "    add.u64 %rd_row, %rd_row, %rd_off;").unwrap();
    writeln!(out, "    shl.b64 %rd_row, %rd_row, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_src, %rd_src, %rd_row;").unwrap();

    // dst row ptr = dst + (bid * dst_cols) * 4
    writeln!(out, "    mul.wide.u32 %rd_row, %r_bid, %r_dc;").unwrap();
    writeln!(out, "    shl.b64 %rd_row, %rd_row, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_dst, %rd_row;").unwrap();

    writeln!(out, "    setp.eq.u32 %p0, %r_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra SCALAR;").unwrap();

    writeln!(out, "    shr.u32 %r_dc4, %r_dc, 2;").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "V4_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_dc4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_s, %rd_src, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_d, %rd_dst, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd_s];"
    )
    .unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_d], {{%f0, %f1, %f2, %f3}};"
    )
    .unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra V4_LOOP;").unwrap();

    writeln!(out, "SCALAR:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "S_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_dc;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_s, %rd_src, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_d, %rd_dst, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f0, [%rd_s];").unwrap();
    writeln!(out, "    st.global.f32 [%rd_d], %f0;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra S_LOOP;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

#[derive(Debug, Clone)]
pub struct StridedCopy2DKernel {
    kernel: PtxKernel,
    target: TargetArch,
}

impl StridedCopy2DKernel {
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_strided_copy_2d_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(STRIDED_COPY_2D_NAME)?;
        Ok(Self { kernel, target })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, TRANSFORMER_HELPER_THREADS, self.jit_stats(), 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        src: BufferSlice,
        dst: BufferSlice,
        rows: u32,
        src_cols: u32,
        dst_cols: u32,
        col_offset: u32,
    ) -> Result<()> {
        if rows == 0 || dst_cols == 0 {
            return Ok(());
        }
        let mut p_src = arena.device_ptr(src)?;
        let mut p_dst = arena.device_ptr(dst)?;
        let mut sc = src_cols;
        let mut dc = dst_cols;
        let mut co = col_offset;
        let mut use_v4: u32 = u32::from(
            src_cols.is_multiple_of(4)
                && dst_cols.is_multiple_of(4)
                && col_offset.is_multiple_of(4)
                && ((p_src | p_dst) & 0xF) == 0,
        );
        let mut params: [*mut c_void; 6] = [
            &mut p_src as *mut u64 as *mut c_void,
            &mut p_dst as *mut u64 as *mut c_void,
            &mut sc as *mut u32 as *mut c_void,
            &mut dc as *mut u32 as *mut c_void,
            &mut co as *mut u32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [rows, 1, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 3. RmsNormFwdInvKernel
// ============================================================================

/// Emit PTX for [`RmsNormFwdInvKernel`]:
/// `inv_rms[t] = 1 / sqrt(mean(x[t]^2) + eps)` and `y[t, d] = x[t, d] * inv_rms[t] * gamma[d]`.
///
/// Uses a true 1-pass `v4` register-cached path for `d_model <= 1024 && d_model % 4 == 0`,
/// coalesced `v4` streaming path for `d_model > 1024 && d_model % 4 == 0`, and exact scalar
/// fallback otherwise. `32 B` SMEM, `<= 32` regs, `0` spills.
pub fn emit_rmsnorm_fwd_inv_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(4096);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {RMS_FWD_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_x,").unwrap();
    writeln!(out, "    .param .u64 p_gamma,").unwrap();
    writeln!(out, "    .param .u64 p_y,").unwrap();
    writeln!(out, "    .param .u64 p_inv_rms,").unwrap();
    writeln!(out, "    .param .u32 p_d_model,").unwrap();
    writeln!(out, "    .param .f32 p_inv_d,").unwrap();
    writeln!(out, "    .param .f32 p_eps,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[32];").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_lane, %r_warp, %r_shfl, %r_smem, %r_soff, %r_d, %r_d4, %r_c, %r_v4;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_x, %rd_g, %rd_y, %rd_inv, %rd_off, %rd_tmp, %rd_a, %rd_b;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %fx0, %fx1, %fx2, %fx3, %fg0, %fg1, %fg2, %fg3, %f_sum, %f_peer, %f_inv, %f_t;"
    )
    .unwrap();
    writeln!(out, "    .reg .pred %p0, %p_red;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_x, [p_x];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_g, [p_gamma];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_y, [p_y];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_inv, [p_inv_rms];").unwrap();
    writeln!(out, "    ld.param.u32 %r_d, [p_d_model];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();

    // Row base pointers (64-bit safe)
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_d, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bid;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_off, %rd_tmp;").unwrap();
    writeln!(out, "    add.u64 %rd_x, %rd_x, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_y, %rd_y, %rd_off;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_inv, %rd_inv, %rd_off;").unwrap();

    writeln!(out, "    mov.f32 %f_sum, 0f00000000;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra SCALAR_PATH;").unwrap();

    writeln!(out, "    shr.u32 %r_d4, %r_d, 2;").unwrap();
    writeln!(out, "    setp.gt.u32 %p0, %r_d4, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    @%p0 bra STREAM_V4;").unwrap();

    // ---- 1-Pass Register-Cached Fast Path (D <= 1024, D % 4 == 0) ----
    writeln!(out, "    setp.lt.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @!%p0 bra FAST_REDUCE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_x, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx0, %fx0, %f_sum;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx1, %fx1, %f_sum;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx2, %fx2, %f_sum;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx3, %fx3, %f_sum;").unwrap();

    writeln!(out, "FAST_REDUCE:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_sum", "RF");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    ld.param.f32 %f_inv, [p_eps];").unwrap();
    writeln!(out, "    fma.rn.f32 %f_t, %f_sum, %f_t, %f_inv;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %f_t, %f_t;").unwrap();
    writeln!(out, "    div.rn.f32 %f_inv, 0f3F800000, %f_t;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @%p0 st.global.f32 [%rd_inv], %f_inv;").unwrap();

    writeln!(out, "    setp.ge.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_g, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_y, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %f_inv;").unwrap();
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %fg{i};").unwrap();
    }
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_b], {{%fx0, %fx1, %fx2, %fx3}};"
    )
    .unwrap();
    writeln!(out, "    bra DONE;").unwrap();

    // ---- Streaming V4 Path (D > 1024, D % 4 == 0) ----
    writeln!(out, "STREAM_V4:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "SV4_P1:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra SV4_RED;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_x, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx0, %fx0, %f_sum;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx1, %fx1, %f_sum;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx2, %fx2, %f_sum;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx3, %fx3, %f_sum;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra SV4_P1;").unwrap();

    writeln!(out, "SV4_RED:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_sum", "RSV");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    ld.param.f32 %f_inv, [p_eps];").unwrap();
    writeln!(out, "    fma.rn.f32 %f_t, %f_sum, %f_t, %f_inv;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %f_t, %f_t;").unwrap();
    writeln!(out, "    div.rn.f32 %f_inv, 0f3F800000, %f_t;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @%p0 st.global.f32 [%rd_inv], %f_inv;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "SV4_P2:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_x, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_g, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %f_inv;").unwrap();
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %fg{i};").unwrap();
    }
    writeln!(out, "    add.u64 %rd_b, %rd_y, %rd_off;").unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_b], {{%fx0, %fx1, %fx2, %fx3}};"
    )
    .unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra SV4_P2;").unwrap();

    // ---- Scalar Fallback ----
    writeln!(out, "SCALAR_PATH:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "SC_P1:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra SC_RED;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_x, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fx0, [%rd_a];").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx0, %fx0, %f_sum;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra SC_P1;").unwrap();

    writeln!(out, "SC_RED:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_sum", "RSC");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    ld.param.f32 %f_inv, [p_eps];").unwrap();
    writeln!(out, "    fma.rn.f32 %f_t, %f_sum, %f_t, %f_inv;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %f_t, %f_t;").unwrap();
    writeln!(out, "    div.rn.f32 %f_inv, 0f3F800000, %f_t;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @%p0 st.global.f32 [%rd_inv], %f_inv;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "SC_P2:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_x, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fx0, [%rd_a];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_g, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_a];").unwrap();
    writeln!(out, "    mul.rn.f32 %fx0, %fx0, %f_inv;").unwrap();
    writeln!(out, "    mul.rn.f32 %fx0, %fx0, %fg0;").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_y, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_b], %fx0;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra SC_P2;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `RmsNormFwdInvKernel` saving `inv_rms[t]` for 1-pass backward.
#[derive(Debug, Clone)]
pub struct RmsNormFwdInvKernel {
    kernel: PtxKernel,
    target: TargetArch,
}

impl RmsNormFwdInvKernel {
    pub const SMEM_BYTES: u32 = 32;

    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_rmsnorm_fwd_inv_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(RMS_FWD_NAME)?;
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
            TRANSFORMER_HELPER_THREADS,
            self.jit_stats(),
            Self::SMEM_BYTES,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        x: BufferSlice,
        gamma: BufferSlice,
        y: BufferSlice,
        inv_rms: BufferSlice,
        num_tokens: u32,
        d_model: u32,
        eps: f32,
    ) -> Result<()> {
        if num_tokens == 0 || d_model == 0 {
            return Ok(());
        }
        let mut p_x = arena.device_ptr(x)?;
        let mut p_g = arena.device_ptr(gamma)?;
        let mut p_y = arena.device_ptr(y)?;
        let mut p_inv = arena.device_ptr(inv_rms)?;
        let mut d = d_model;
        let mut inv_d = 1.0f32 / (d_model as f32);
        let mut eps_val = eps;
        let mut use_v4: u32 =
            u32::from(d_model.is_multiple_of(4) && ((p_x | p_g | p_y) & 0xF) == 0);

        let mut params: [*mut c_void; 8] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_inv as *mut u64 as *mut c_void,
            &mut d as *mut u32 as *mut c_void,
            &mut inv_d as *mut f32 as *mut c_void,
            &mut eps_val as *mut f32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [num_tokens, 1, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 3a. RmsNormFwdInvF16Kernel (Packed F16 x -> FP32 y & inv_rms)
// ============================================================================

/// Emit PTX for [`RmsNormFwdInvF16Kernel`]:
/// reads IEEE 754 `F16` `x [T, D]` via coalesced `ld.global.nc.v2.u32` (or scalar `.b16`),
/// computes `inv_rms[t] = 1 / sqrt(mean(x[t]^2) + eps)` and `y[t, d] = x[t, d] * inv_rms[t] * gamma[d]`
/// in pure FP32, and writes FP32 `y` (`v4.f32`) & FP32 `inv_rms`.
/// `32 B` SMEM, `<= 32` regs, `100%` occ, `0` spills / `0` stack on `sm_61` & `sm_52`.
pub fn emit_rmsnorm_fwd_inv_f16_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(4608);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {RMS_FWD_F16_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_x,").unwrap();
    writeln!(out, "    .param .u64 p_gamma,").unwrap();
    writeln!(out, "    .param .u64 p_y,").unwrap();
    writeln!(out, "    .param .u64 p_inv_rms,").unwrap();
    writeln!(out, "    .param .u32 p_d_model,").unwrap();
    writeln!(out, "    .param .f32 p_inv_d,").unwrap();
    writeln!(out, "    .param .f32 p_eps,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[32];").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_lane, %r_warp, %r_shfl, %r_smem, %r_soff, %r_d, %r_d4, %r_c, %r_v4, %r_p0, %r_p1;"
    )
    .unwrap();
    writeln!(out, "    .reg .b16 %h0, %h1;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_x, %rd_g, %rd_y, %rd_inv, %rd_off, %rd_tmp, %rd_a, %rd_b;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %fx0, %fx1, %fx2, %fx3, %fg0, %fg1, %fg2, %fg3, %f_sum, %f_peer, %f_inv, %f_t;"
    )
    .unwrap();
    writeln!(out, "    .reg .pred %p0, %p_red;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_x, [p_x];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_g, [p_gamma];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_y, [p_y];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_inv, [p_inv_rms];").unwrap();
    writeln!(out, "    ld.param.u32 %r_d, [p_d_model];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();

    // Row base pointers (64-bit safe): y is FP32 (bid*d*4), x is F16 (bid*d*2)
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_d, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bid;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_off, %rd_tmp;").unwrap();
    writeln!(out, "    add.u64 %rd_y, %rd_y, %rd_off;").unwrap();
    writeln!(out, "    shr.u64 %rd_off, %rd_off, 1;").unwrap();
    writeln!(out, "    add.u64 %rd_x, %rd_x, %rd_off;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_inv, %rd_inv, %rd_off;").unwrap();

    writeln!(out, "    mov.f32 %f_sum, 0f00000000;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra SCALAR_PATH;").unwrap();

    writeln!(out, "    shr.u32 %r_d4, %r_d, 2;").unwrap();
    writeln!(out, "    setp.gt.u32 %p0, %r_d4, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    @%p0 bra STREAM_V4;").unwrap();

    // ---- 1-Pass Register-Cached Fast Path (D <= 1024, D % 4 == 0) ----
    writeln!(out, "    setp.lt.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @!%p0 bra FAST_REDUCE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 8;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_x, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.v2.u32 {{%r_p0, %r_p1}}, [%rd_a];").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx1, %h1;").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p1;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx2, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx3, %h1;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx0, %fx0, %f_sum;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx1, %fx1, %f_sum;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx2, %fx2, %f_sum;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx3, %fx3, %f_sum;").unwrap();

    writeln!(out, "FAST_REDUCE:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_sum", "RF16");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    ld.param.f32 %f_inv, [p_eps];").unwrap();
    writeln!(out, "    fma.rn.f32 %f_t, %f_sum, %f_t, %f_inv;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %f_t, %f_t;").unwrap();
    writeln!(out, "    div.rn.f32 %f_inv, 0f3F800000, %f_t;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @%p0 st.global.f32 [%rd_inv], %f_inv;").unwrap();

    writeln!(out, "    setp.ge.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_g, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_y, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %f_inv;").unwrap();
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %fg{i};").unwrap();
    }
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_b], {{%fx0, %fx1, %fx2, %fx3}};"
    )
    .unwrap();
    writeln!(out, "    bra DONE;").unwrap();

    // ---- Streaming V4 Path (D > 1024, D % 4 == 0) ----
    writeln!(out, "STREAM_V4:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "SV4_P1:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra SV4_RED;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 8;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_x, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.v2.u32 {{%r_p0, %r_p1}}, [%rd_a];").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx1, %h1;").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p1;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx2, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx3, %h1;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx0, %fx0, %f_sum;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx1, %fx1, %f_sum;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx2, %fx2, %f_sum;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx3, %fx3, %f_sum;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra SV4_P1;").unwrap();

    writeln!(out, "SV4_RED:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_sum", "RSV16");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    ld.param.f32 %f_inv, [p_eps];").unwrap();
    writeln!(out, "    fma.rn.f32 %f_t, %f_sum, %f_t, %f_inv;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %f_t, %f_t;").unwrap();
    writeln!(out, "    div.rn.f32 %f_inv, 0f3F800000, %f_t;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @%p0 st.global.f32 [%rd_inv], %f_inv;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "SV4_P2:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 8;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_x, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.v2.u32 {{%r_p0, %r_p1}}, [%rd_a];").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx1, %h1;").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p1;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx2, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx3, %h1;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_g, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %f_inv;").unwrap();
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %fg{i};").unwrap();
    }
    writeln!(out, "    add.u64 %rd_b, %rd_y, %rd_off;").unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_b], {{%fx0, %fx1, %fx2, %fx3}};"
    )
    .unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra SV4_P2;").unwrap();

    // ---- Scalar Fallback ----
    writeln!(out, "SCALAR_PATH:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "SC_P1:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra SC_RED;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_x, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.b16 %h0, [%rd_a];").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx0, %fx0, %f_sum;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra SC_P1;").unwrap();

    writeln!(out, "SC_RED:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_sum", "RSC16");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    ld.param.f32 %f_inv, [p_eps];").unwrap();
    writeln!(out, "    fma.rn.f32 %f_t, %f_sum, %f_t, %f_inv;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %f_t, %f_t;").unwrap();
    writeln!(out, "    div.rn.f32 %f_inv, 0f3F800000, %f_t;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @%p0 st.global.f32 [%rd_inv], %f_inv;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "SC_P2:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_x, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.b16 %h0, [%rd_a];").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_g, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_a];").unwrap();
    writeln!(out, "    mul.rn.f32 %fx0, %fx0, %f_inv;").unwrap();
    writeln!(out, "    mul.rn.f32 %fx0, %fx0, %fg0;").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_y, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_b], %fx0;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra SC_P2;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `RmsNormFwdInvF16Kernel` reading F16 `x` and writing FP32 `y` & `inv_rms`.
#[derive(Debug, Clone)]
pub struct RmsNormFwdInvF16Kernel {
    kernel: PtxKernel,
    target: TargetArch,
}

impl RmsNormFwdInvF16Kernel {
    pub const SMEM_BYTES: u32 = 32;

    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_rmsnorm_fwd_inv_f16_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(RMS_FWD_F16_NAME)?;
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
            TRANSFORMER_HELPER_THREADS,
            self.jit_stats(),
            Self::SMEM_BYTES,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        x_f16: BufferSlice,
        gamma_f32: BufferSlice,
        y_f32: BufferSlice,
        inv_rms_f32: BufferSlice,
        num_tokens: u32,
        d_model: u32,
        eps: f32,
    ) -> Result<()> {
        if num_tokens == 0 || d_model == 0 {
            return Ok(());
        }
        let mut p_x = arena.device_ptr(x_f16)?;
        let mut p_g = arena.device_ptr(gamma_f32)?;
        let mut p_y = arena.device_ptr(y_f32)?;
        let mut p_inv = arena.device_ptr(inv_rms_f32)?;
        let mut d = d_model;
        let mut inv_d = 1.0f32 / (d_model as f32);
        let mut eps_val = eps;
        let mut use_v4: u32 = u32::from(
            d_model.is_multiple_of(4) && (p_x & 0x7) == 0 && ((p_g | p_y) & 0xF) == 0,
        );

        let mut params: [*mut c_void; 8] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_inv as *mut u64 as *mut c_void,
            &mut d as *mut u32 as *mut c_void,
            &mut inv_d as *mut f32 as *mut c_void,
            &mut eps_val as *mut f32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [num_tokens, 1, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 3b. ResidualRmsNormFwdInvKernel (Fused y = x_res + delta; y_norm = rmsnorm(y))
// ============================================================================

/// Emit PTX for [`ResidualRmsNormFwdInvKernel`]:
/// - `y[t, d] = x_res[t, d] + delta[t, d]` (supports `y == delta` in-place or out-of-place)
/// - `inv_rms[t] = 1 / sqrt(mean_d(y[t, d]^2) + eps)`
/// - `y_norm[t, d] = y[t, d] * inv_rms[t] * gamma[d]`
///
/// Uses a true 1-pass `v4` register-cached path for `d_model <= 1024 && d_model % 4 == 0`,
/// coalesced `v4` streaming path for `d_model > 1024 && d_model % 4 == 0`, and exact scalar
/// fallback otherwise. `32 B` SMEM, `<= 32` regs, `100%` occ, `0` spills on `sm_61` & `sm_52`.
pub fn emit_residual_rmsnorm_fwd_inv_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(5120);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {RESIDUAL_RMS_FWD_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_x_res,").unwrap();
    writeln!(out, "    .param .u64 p_delta,").unwrap();
    writeln!(out, "    .param .u64 p_gamma,").unwrap();
    writeln!(out, "    .param .u64 p_y,").unwrap();
    writeln!(out, "    .param .u64 p_y_norm,").unwrap();
    writeln!(out, "    .param .u64 p_inv_rms,").unwrap();
    writeln!(out, "    .param .u32 p_d_model,").unwrap();
    writeln!(out, "    .param .f32 p_inv_d,").unwrap();
    writeln!(out, "    .param .f32 p_eps,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[32];").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_lane, %r_warp, %r_shfl, %r_smem, %r_soff, %r_d, %r_d4, %r_c, %r_v4;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_roff, %rd_off, %rd_tmp, %rd_a, %rd_b;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %fx0, %fx1, %fx2, %fx3, %fg0, %fg1, %fg2, %fg3, %f_sum, %f_peer, %f_inv, %f_t;"
    )
    .unwrap();
    writeln!(out, "    .reg .pred %p0, %p_red;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    writeln!(out, "    ld.param.u32 %r_d, [p_d_model];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();

    // Row byte offset (64-bit safe): bid * d * 4
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_d, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_roff, %r_bid;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_roff, %rd_roff, %rd_tmp;").unwrap();

    writeln!(out, "    mov.f32 %f_sum, 0f00000000;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra SCALAR_PATH;").unwrap();

    writeln!(out, "    shr.u32 %r_d4, %r_d, 2;").unwrap();
    writeln!(out, "    setp.gt.u32 %p0, %r_d4, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    @%p0 bra STREAM_V4;").unwrap();

    // ---- 1-Pass Register-Cached Fast Path (D <= 1024, D % 4 == 0) ----
    writeln!(out, "    setp.lt.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @!%p0 bra FAST_REDUCE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_x_res];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_delta];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    add.rn.f32 %fx{i}, %fx{i}, %fg{i};").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_b, [p_y];").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_b, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_b], {{%fx0, %fx1, %fx2, %fx3}};"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    fma.rn.f32 %f_sum, %fx{i}, %fx{i}, %f_sum;").unwrap();
    }

    writeln!(out, "FAST_REDUCE:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_sum", "RRF");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    ld.param.f32 %f_inv, [p_eps];").unwrap();
    writeln!(out, "    fma.rn.f32 %f_t, %f_sum, %f_t, %f_inv;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %f_t, %f_t;").unwrap();
    writeln!(out, "    div.rn.f32 %f_inv, 0f3F800000, %f_t;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @!%p0 bra FAST_NORM;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_inv_rms];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %f_inv;").unwrap();

    writeln!(out, "FAST_NORM:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 16;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %f_inv;").unwrap();
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %fg{i};").unwrap();
    }
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_b, [p_y_norm];").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_b, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_b], {{%fx0, %fx1, %fx2, %fx3}};"
    )
    .unwrap();
    writeln!(out, "    bra DONE;").unwrap();

    // ---- Streaming V4 Path (D > 1024, D % 4 == 0) ----
    writeln!(out, "STREAM_V4:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "RRSV4_P1:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra RRSV4_RED;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_x_res];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_delta];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    add.rn.f32 %fx{i}, %fx{i}, %fg{i};").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_b, [p_y];").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_b, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_b], {{%fx0, %fx1, %fx2, %fx3}};"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    fma.rn.f32 %f_sum, %fx{i}, %fx{i}, %f_sum;").unwrap();
    }
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra RRSV4_P1;").unwrap();

    writeln!(out, "RRSV4_RED:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_sum", "RRSV");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    ld.param.f32 %f_inv, [p_eps];").unwrap();
    writeln!(out, "    fma.rn.f32 %f_t, %f_sum, %f_t, %f_inv;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %f_t, %f_t;").unwrap();
    writeln!(out, "    div.rn.f32 %f_inv, 0f3F800000, %f_t;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @!%p0 bra RRSV4_P2_INIT;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_inv_rms];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %f_inv;").unwrap();

    writeln!(out, "RRSV4_P2_INIT:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "RRSV4_P2:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_y];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %f_inv;").unwrap();
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %fg{i};").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_b, [p_y_norm];").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_b, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_b], {{%fx0, %fx1, %fx2, %fx3}};"
    )
    .unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra RRSV4_P2;").unwrap();

    // ---- Scalar Fallback ----
    writeln!(out, "SCALAR_PATH:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "RRSC_P1:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra RRSC_RED;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_x_res];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fx0, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_delta];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.f32 %fg0, [%rd_a];").unwrap();
    writeln!(out, "    add.rn.f32 %fx0, %fx0, %fg0;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_b, [p_y];").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_b, %rd_tmp;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_b], %fx0;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx0, %fx0, %f_sum;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra RRSC_P1;").unwrap();

    writeln!(out, "RRSC_RED:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_sum", "RRSC");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    ld.param.f32 %f_inv, [p_eps];").unwrap();
    writeln!(out, "    fma.rn.f32 %f_t, %f_sum, %f_t, %f_inv;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %f_t, %f_t;").unwrap();
    writeln!(out, "    div.rn.f32 %f_inv, 0f3F800000, %f_t;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @!%p0 bra RRSC_P2_INIT;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_inv_rms];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %f_inv;").unwrap();

    writeln!(out, "RRSC_P2_INIT:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "RRSC_P2:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_y];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.f32 %fx0, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_a];").unwrap();
    writeln!(out, "    mul.rn.f32 %fx0, %fx0, %f_inv;").unwrap();
    writeln!(out, "    mul.rn.f32 %fx0, %fx0, %fg0;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_b, [p_y_norm];").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_b, %rd_tmp;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_b], %fx0;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra RRSC_P2;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `ResidualRmsNormFwdInvKernel` fusing `y = x_res + delta` and `y_norm = rmsnorm(y)`
/// into a single DRAM pass.
#[derive(Debug, Clone)]
pub struct ResidualRmsNormFwdInvKernel {
    kernel: PtxKernel,
    target: TargetArch,
}

impl ResidualRmsNormFwdInvKernel {
    pub const SMEM_BYTES: u32 = 32;

    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_residual_rmsnorm_fwd_inv_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(RESIDUAL_RMS_FWD_NAME)?;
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
            TRANSFORMER_HELPER_THREADS,
            self.jit_stats(),
            Self::SMEM_BYTES,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        x_res: BufferSlice,
        delta: BufferSlice,
        gamma: BufferSlice,
        y_out: BufferSlice,
        y_norm_out: BufferSlice,
        inv_rms_out: BufferSlice,
        num_tokens: u32,
        d_model: u32,
        eps: f32,
    ) -> Result<()> {
        if num_tokens == 0 || d_model == 0 {
            return Ok(());
        }
        let mut p_x_res = arena.device_ptr(x_res)?;
        let mut p_delta = arena.device_ptr(delta)?;
        let mut p_g = arena.device_ptr(gamma)?;
        let mut p_y = arena.device_ptr(y_out)?;
        let mut p_yn = arena.device_ptr(y_norm_out)?;
        let mut p_inv = arena.device_ptr(inv_rms_out)?;
        let mut d = d_model;
        let mut inv_d = 1.0f32 / (d_model as f32);
        let mut eps_val = eps;
        let mut use_v4: u32 = u32::from(
            d_model.is_multiple_of(4) && ((p_x_res | p_delta | p_g | p_y | p_yn) & 0xF) == 0,
        );

        let mut params: [*mut c_void; 10] = [
            &mut p_x_res as *mut u64 as *mut c_void,
            &mut p_delta as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_yn as *mut u64 as *mut c_void,
            &mut p_inv as *mut u64 as *mut c_void,
            &mut d as *mut u32 as *mut c_void,
            &mut inv_d as *mut f32 as *mut c_void,
            &mut eps_val as *mut f32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [num_tokens, 1, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 3c. ResidualRmsNormFwdInvF16Kernel (F16 x_res + F32 delta -> F16 y_out + F32 y_norm & inv_rms)
// ============================================================================

/// Emit PTX for [`ResidualRmsNormFwdInvF16Kernel`]:
/// - Reads F16 `x_res [T, D]` (`ld.global.v2.u32`) and FP32 `delta [T, D]` (`ld.global.nc.v4.f32`)
/// - Computes `y_f16 = f16(f32(x_res) + delta)` in FP32 and stores packed F16 `y_out` (`st.global.v2.u32`)
///   (supports `y_out == x_res` in-place or distinct; `delta` is FP32 and never aliases `y_out`)
/// - Computes `inv_rms[t]` and `y_norm[t, d]` in pure FP32 from the exact stored F16 `y_out`
///   values so `RematPolicy::{None, CheapRemat, EveryK, Full}` and `RmsNormBwdF16Kernel` are
///   100% consistent.
///
/// `32 B` SMEM, `<= 32` regs, `100%` occ, `0` spills / `0` stack on `sm_61` & `sm_52`.
pub fn emit_residual_rmsnorm_fwd_inv_f16_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(6144);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {RESIDUAL_RMS_FWD_F16_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_x_res,").unwrap();
    writeln!(out, "    .param .u64 p_delta,").unwrap();
    writeln!(out, "    .param .u64 p_gamma,").unwrap();
    writeln!(out, "    .param .u64 p_y,").unwrap();
    writeln!(out, "    .param .u64 p_y_norm,").unwrap();
    writeln!(out, "    .param .u64 p_inv_rms,").unwrap();
    writeln!(out, "    .param .u32 p_d_model,").unwrap();
    writeln!(out, "    .param .f32 p_inv_d,").unwrap();
    writeln!(out, "    .param .f32 p_eps,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[32];").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_lane, %r_warp, %r_shfl, %r_smem, %r_soff, %r_d, %r_d4, %r_c, %r_v4, %r_p0, %r_p1;"
    )
    .unwrap();
    writeln!(out, "    .reg .b16 %h0, %h1;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_roff, %rd_off, %rd_tmp, %rd_a, %rd_b;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %fx0, %fx1, %fx2, %fx3, %fg0, %fg1, %fg2, %fg3, %f_sum, %f_peer, %f_inv, %f_t;"
    )
    .unwrap();
    writeln!(out, "    .reg .pred %p0, %p_red;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    writeln!(out, "    ld.param.u32 %r_d, [p_d_model];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();

    // FP32 row byte offset (64-bit safe): bid * d * 4 (F16 row byte offset is %rd_roff >> 1)
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_d, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_roff, %r_bid;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_roff, %rd_roff, %rd_tmp;").unwrap();

    writeln!(out, "    mov.f32 %f_sum, 0f00000000;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra SCALAR_PATH;").unwrap();

    writeln!(out, "    shr.u32 %r_d4, %r_d, 2;").unwrap();
    writeln!(out, "    setp.gt.u32 %p0, %r_d4, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    @%p0 bra STREAM_V4;").unwrap();

    // ---- 1-Pass Register-Cached Fast Path (D <= 1024, D % 4 == 0) ----
    writeln!(out, "    setp.lt.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @!%p0 bra FAST_REDUCE;").unwrap();
    // Load F16 x_res
    writeln!(out, "    shr.u64 %rd_b, %rd_roff, 1;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 8;").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_b, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_x_res];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_b;").unwrap();
    writeln!(out, "    ld.global.v2.u32 {{%r_p0, %r_p1}}, [%rd_a];").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx1, %h1;").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p1;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx2, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx3, %h1;").unwrap();
    // Load FP32 delta
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_delta];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    add.rn.f32 %fx{i}, %fx{i}, %fg{i};").unwrap();
    }
    // Quantize residual sum to IEEE 754 F16, store packed v2.u32, and keep exact F16 value in FP32
    writeln!(out, "    cvt.rn.f16.f32 %h0, %fx0;").unwrap();
    writeln!(out, "    cvt.rn.f16.f32 %h1, %fx1;").unwrap();
    writeln!(out, "    mov.b32 %r_p0, {{%h0, %h1}};").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx1, %h1;").unwrap();
    writeln!(out, "    cvt.rn.f16.f32 %h0, %fx2;").unwrap();
    writeln!(out, "    cvt.rn.f16.f32 %h1, %fx3;").unwrap();
    writeln!(out, "    mov.b32 %r_p1, {{%h0, %h1}};").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx2, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx3, %h1;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_y];").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_a, %rd_b;").unwrap();
    writeln!(out, "    st.global.v2.u32 [%rd_b], {{%r_p0, %r_p1}};").unwrap();
    for i in 0..4 {
        writeln!(out, "    fma.rn.f32 %f_sum, %fx{i}, %fx{i}, %f_sum;").unwrap();
    }

    writeln!(out, "FAST_REDUCE:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_sum", "RRF16");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    ld.param.f32 %f_inv, [p_eps];").unwrap();
    writeln!(out, "    fma.rn.f32 %f_t, %f_sum, %f_t, %f_inv;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %f_t, %f_t;").unwrap();
    writeln!(out, "    div.rn.f32 %f_inv, 0f3F800000, %f_t;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @!%p0 bra FAST_NORM;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_inv_rms];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %f_inv;").unwrap();

    writeln!(out, "FAST_NORM:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 16;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %f_inv;").unwrap();
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %fg{i};").unwrap();
    }
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_b, [p_y_norm];").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_b, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_b], {{%fx0, %fx1, %fx2, %fx3}};"
    )
    .unwrap();
    writeln!(out, "    bra DONE;").unwrap();

    // ---- Streaming V4 Path (D > 1024, D % 4 == 0) ----
    writeln!(out, "STREAM_V4:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "RRSV4_P1:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra RRSV4_RED;").unwrap();
    writeln!(out, "    shr.u64 %rd_b, %rd_roff, 1;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 8;").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_b, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_x_res];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_b;").unwrap();
    writeln!(out, "    ld.global.v2.u32 {{%r_p0, %r_p1}}, [%rd_a];").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx1, %h1;").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p1;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx2, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx3, %h1;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_delta];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    add.rn.f32 %fx{i}, %fx{i}, %fg{i};").unwrap();
    }
    writeln!(out, "    cvt.rn.f16.f32 %h0, %fx0;").unwrap();
    writeln!(out, "    cvt.rn.f16.f32 %h1, %fx1;").unwrap();
    writeln!(out, "    mov.b32 %r_p0, {{%h0, %h1}};").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx1, %h1;").unwrap();
    writeln!(out, "    cvt.rn.f16.f32 %h0, %fx2;").unwrap();
    writeln!(out, "    cvt.rn.f16.f32 %h1, %fx3;").unwrap();
    writeln!(out, "    mov.b32 %r_p1, {{%h0, %h1}};").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx2, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx3, %h1;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_y];").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_a, %rd_b;").unwrap();
    writeln!(out, "    st.global.v2.u32 [%rd_b], {{%r_p0, %r_p1}};").unwrap();
    for i in 0..4 {
        writeln!(out, "    fma.rn.f32 %f_sum, %fx{i}, %fx{i}, %f_sum;").unwrap();
    }
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra RRSV4_P1;").unwrap();

    writeln!(out, "RRSV4_RED:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_sum", "RRSV16");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    ld.param.f32 %f_inv, [p_eps];").unwrap();
    writeln!(out, "    fma.rn.f32 %f_t, %f_sum, %f_t, %f_inv;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %f_t, %f_t;").unwrap();
    writeln!(out, "    div.rn.f32 %f_inv, 0f3F800000, %f_t;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @!%p0 bra RRSV4_P2_INIT;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_inv_rms];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %f_inv;").unwrap();

    writeln!(out, "RRSV4_P2_INIT:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "RRSV4_P2:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    shr.u64 %rd_b, %rd_roff, 1;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 8;").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_b, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_y];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_b;").unwrap();
    writeln!(out, "    ld.global.v2.u32 {{%r_p0, %r_p1}}, [%rd_a];").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx1, %h1;").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p1;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx2, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx3, %h1;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %f_inv;").unwrap();
        writeln!(out, "    mul.rn.f32 %fx{i}, %fx{i}, %fg{i};").unwrap();
    }
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_b, [p_y_norm];").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_b, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_b], {{%fx0, %fx1, %fx2, %fx3}};"
    )
    .unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra RRSV4_P2;").unwrap();

    // ---- Scalar Fallback ----
    writeln!(out, "SCALAR_PATH:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "RRSC_P1:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra RRSC_RED;").unwrap();
    writeln!(out, "    shr.u64 %rd_b, %rd_roff, 1;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_b, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_x_res];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_b;").unwrap();
    writeln!(out, "    ld.global.b16 %h0, [%rd_a];").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_delta];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_a];").unwrap();
    writeln!(out, "    add.rn.f32 %fx0, %fx0, %fg0;").unwrap();
    writeln!(out, "    cvt.rn.f16.f32 %h0, %fx0;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_y];").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_a, %rd_b;").unwrap();
    writeln!(out, "    st.global.b16 [%rd_b], %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %fx0, %fx0, %f_sum;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra RRSC_P1;").unwrap();

    writeln!(out, "RRSC_RED:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_sum", "RRSC16");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    ld.param.f32 %f_inv, [p_eps];").unwrap();
    writeln!(out, "    fma.rn.f32 %f_t, %f_sum, %f_t, %f_inv;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %f_t, %f_t;").unwrap();
    writeln!(out, "    div.rn.f32 %f_inv, 0f3F800000, %f_t;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @!%p0 bra RRSC_P2_INIT;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_inv_rms];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %f_inv;").unwrap();

    writeln!(out, "RRSC_P2_INIT:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "RRSC_P2:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    shr.u64 %rd_b, %rd_roff, 1;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_b, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_y];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_b;").unwrap();
    writeln!(out, "    ld.global.b16 %h0, [%rd_a];").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_a];").unwrap();
    writeln!(out, "    mul.rn.f32 %fx0, %fx0, %f_inv;").unwrap();
    writeln!(out, "    mul.rn.f32 %fx0, %fx0, %fg0;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_b, [p_y_norm];").unwrap();
    writeln!(out, "    add.u64 %rd_b, %rd_b, %rd_tmp;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_b], %fx0;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra RRSC_P2;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `ResidualRmsNormFwdInvF16Kernel` fusing F16 residual storage with FP32 addition &
/// RMSNorm (`y_f16 = f16(x_res_f16 + delta_f32); y_norm_f32 = rmsnorm(y_f16)`).
#[derive(Debug, Clone)]
pub struct ResidualRmsNormFwdInvF16Kernel {
    kernel: PtxKernel,
    target: TargetArch,
}

impl ResidualRmsNormFwdInvF16Kernel {
    pub const SMEM_BYTES: u32 = 32;

    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_residual_rmsnorm_fwd_inv_f16_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(RESIDUAL_RMS_FWD_F16_NAME)?;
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
            TRANSFORMER_HELPER_THREADS,
            self.jit_stats(),
            Self::SMEM_BYTES,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        x_res_f16: BufferSlice,
        delta_f32: BufferSlice,
        gamma_f32: BufferSlice,
        y_out_f16: BufferSlice,
        y_norm_out_f32: BufferSlice,
        inv_rms_out_f32: BufferSlice,
        num_tokens: u32,
        d_model: u32,
        eps: f32,
    ) -> Result<()> {
        if num_tokens == 0 || d_model == 0 {
            return Ok(());
        }
        let mut p_x_res = arena.device_ptr(x_res_f16)?;
        let mut p_delta = arena.device_ptr(delta_f32)?;
        let mut p_g = arena.device_ptr(gamma_f32)?;
        let mut p_y = arena.device_ptr(y_out_f16)?;
        let mut p_yn = arena.device_ptr(y_norm_out_f32)?;
        let mut p_inv = arena.device_ptr(inv_rms_out_f32)?;
        let mut d = d_model;
        let mut inv_d = 1.0f32 / (d_model as f32);
        let mut eps_val = eps;
        let mut use_v4: u32 = u32::from(
            d_model.is_multiple_of(4)
                && ((p_x_res | p_y) & 0x7) == 0
                && ((p_delta | p_g | p_yn) & 0xF) == 0,
        );

        let mut params: [*mut c_void; 10] = [
            &mut p_x_res as *mut u64 as *mut c_void,
            &mut p_delta as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_yn as *mut u64 as *mut c_void,
            &mut p_inv as *mut u64 as *mut c_void,
            &mut d as *mut u32 as *mut c_void,
            &mut inv_d as *mut f32 as *mut c_void,
            &mut eps_val as *mut f32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [num_tokens, 1, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 4. RmsNormBwdKernel
// ============================================================================

/// Emit PTX for [`RmsNormBwdKernel`]:
/// - `dot_row = sum_d(d_y[t, d] * gamma[d] * x[t, d])`
/// - `d_x[t, d] = (+=) inv_rms[t] * (d_y[t, d] * gamma[d] - x[t, d] * (inv_rms[t]^2 / D) * dot_row)`
/// - `d_gamma[d] += d_y[t, d] * x[t, d] * inv_rms[t]`
///
/// For `d_model <= 1024 && d_model % 4 == 0`, uses a persistent grid-stride loop over rows with
/// bank-conflict-free SMEM `d_gamma` accumulation (`4128 B` total SMEM, `<= 32` regs, `100%` occ,
/// `0` spills), reducing global `d_gamma` atomics by `13x–26x` compared to 1-CTA-per-row.
pub fn emit_rmsnorm_bwd_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(8192);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {RMS_BWD_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_x,").unwrap();
    writeln!(out, "    .param .u64 p_gamma,").unwrap();
    writeln!(out, "    .param .u64 p_inv_rms,").unwrap();
    writeln!(out, "    .param .u64 p_dy,").unwrap();
    writeln!(out, "    .param .u64 p_dx,").unwrap();
    writeln!(out, "    .param .u64 p_dgamma,").unwrap();
    writeln!(out, "    .param .u32 p_num_tokens,").unwrap();
    writeln!(out, "    .param .u32 p_d_model,").unwrap();
    writeln!(out, "    .param .f32 p_inv_d,").unwrap();
    writeln!(out, "    .param .u32 p_accum_dx,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    // smem[0..32): CTA reduction; smem[32..4128): 4 x 256 FP32 bank-conflict-free d_gamma acc
    writeln!(out, "    .shared .align 16 .b8 smem[4128];").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_lane, %r_warp, %r_shfl, %r_smem, %r_soff, %r_dg_soff, %r_t, %r_row, %r_step, %r_d, %r_d4, %r_c, %r_acc, %r_v4;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_roff, %rd_off, %rd_tmp, %rd_a;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %fx0, %fx1, %fx2, %fx3, %fd0, %fd1, %fd2, %fd3, %fg0, %fg1, %fg2, %fg3;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %f_inv, %f_dot, %f_peer, %f_coeff, %f_t;"
    )
    .unwrap();
    writeln!(out, "    .reg .pred %p0, %p_acc, %p_red;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    writeln!(out, "    ld.param.u32 %r_t, [p_num_tokens];").unwrap();
    writeln!(out, "    ld.param.u32 %r_d, [p_d_model];").unwrap();
    writeln!(out, "    ld.param.u32 %r_acc, [p_accum_dx];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();
    writeln!(out, "    setp.ne.u32 %p_acc, %r_acc, 0;").unwrap();

    writeln!(out, "    setp.eq.u32 %p0, %r_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra SCALAR_PATH;").unwrap();

    writeln!(out, "    shr.u32 %r_d4, %r_d, 2;").unwrap();
    writeln!(out, "    setp.gt.u32 %p0, %r_d4, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    @%p0 bra STREAM_V4;").unwrap();

    // ---- Persistent Grid-Stride 1-Pass Fast Path (D <= 1024, D % 4 == 0) ----
    writeln!(out, "    shl.b32 %r_dg_soff, %r_tid, 2;").unwrap();
    writeln!(out, "    add.u32 %r_dg_soff, %r_dg_soff, %r_smem;").unwrap();
    writeln!(out, "    add.u32 %r_dg_soff, %r_dg_soff, 32;").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @!%p0 bra FAST_LOOP_INIT;").unwrap();
    for i in 0..4 {
        let off = i * 1024;
        if off == 0 {
            writeln!(out, "    st.shared.f32 [%r_dg_soff], 0f00000000;").unwrap();
        } else {
            writeln!(out, "    st.shared.f32 [%r_dg_soff+{off}], 0f00000000;").unwrap();
        }
    }

    writeln!(out, "FAST_LOOP_INIT:").unwrap();
    writeln!(out, "    mov.u32 %r_row, %r_bid;").unwrap();
    writeln!(out, "    mov.u32 %r_step, %nctaid.x;").unwrap();

    writeln!(out, "FAST_ROW_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_row, %r_t;").unwrap();
    writeln!(out, "    @%p0 bra FAST_DG_FLUSH;").unwrap();

    // Row byte offset & inv_rms[row]
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_d, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_roff, %r_row;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_roff, %rd_roff, %rd_tmp;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_inv_rms];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_row, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_inv, [%rd_a];").unwrap();

    writeln!(out, "    mov.f32 %f_dot, 0f00000000;").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @!%p0 bra FAST_REDUCE;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_x];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dy];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();

    for i in 0..4 {
        let off = i * 1024;
        writeln!(out, "    mul.rn.f32 %f_t, %fd{i}, %fx{i};").unwrap();
        writeln!(out, "    mul.rn.f32 %f_t, %f_t, %f_inv;").unwrap();
        if off == 0 {
            writeln!(out, "    ld.shared.f32 %f_peer, [%r_dg_soff];").unwrap();
            writeln!(out, "    add.rn.f32 %f_peer, %f_peer, %f_t;").unwrap();
            writeln!(out, "    st.shared.f32 [%r_dg_soff], %f_peer;").unwrap();
        } else {
            writeln!(out, "    ld.shared.f32 %f_peer, [%r_dg_soff+{off}];").unwrap();
            writeln!(out, "    add.rn.f32 %f_peer, %f_peer, %f_t;").unwrap();
            writeln!(out, "    st.shared.f32 [%r_dg_soff+{off}], %f_peer;").unwrap();
        }
        writeln!(out, "    mul.rn.f32 %fd{i}, %fd{i}, %fg{i};").unwrap();
        writeln!(out, "    fma.rn.f32 %f_dot, %fd{i}, %fx{i}, %f_dot;").unwrap();
    }

    writeln!(out, "FAST_REDUCE:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_dot", "RBF");
    // coeff = -(inv_rms^2 * inv_d * dot_row)
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_inv, %f_inv;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_coeff, %f_t;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_coeff, %f_dot;").unwrap();
    writeln!(out, "    neg.f32 %f_coeff, %f_coeff;").unwrap();

    writeln!(out, "    setp.ge.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra FAST_ROW_NEXT;").unwrap();
    for i in 0..4 {
        writeln!(out, "    fma.rn.f32 %fd{i}, %fx{i}, %f_coeff, %fd{i};").unwrap();
        writeln!(out, "    mul.rn.f32 %fd{i}, %fd{i}, %f_inv;").unwrap();
    }
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dx];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    @!%p_acc bra FAST_ST;").unwrap();
    writeln!(
        out,
        "    ld.global.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    add.rn.f32 %fd{i}, %fd{i}, %fg{i};").unwrap();
    }
    writeln!(out, "FAST_ST:").unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_a], {{%fd0, %fd1, %fd2, %fd3}};"
    )
    .unwrap();

    writeln!(out, "FAST_ROW_NEXT:").unwrap();
    // Prevent Warp 0 from overwriting smem[0..32) before all warps read %f_dot from previous row
    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    add.u32 %r_row, %r_row, %r_step;").unwrap();
    writeln!(out, "    bra FAST_ROW_LOOP;").unwrap();

    // Flush CTA-accumulated d_gamma once via global atomic add
    writeln!(out, "FAST_DG_FLUSH:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 16;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dgamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    for i in 0..4 {
        let soff = i * 1024;
        let goff = i * 4;
        if soff == 0 {
            writeln!(out, "    ld.shared.f32 %f_t, [%r_dg_soff];").unwrap();
        } else {
            writeln!(out, "    ld.shared.f32 %f_t, [%r_dg_soff+{soff}];").unwrap();
        }
        if goff == 0 {
            writeln!(out, "    red.global.add.f32 [%rd_a], %f_t;").unwrap();
        } else {
            writeln!(out, "    red.global.add.f32 [%rd_a+{goff}], %f_t;").unwrap();
        }
    }
    writeln!(out, "    bra DONE;").unwrap();

    // ---- Streaming V4 Path (D > 1024, D % 4 == 0; 1 CTA per row) ----
    writeln!(out, "STREAM_V4:").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_d, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_roff, %r_bid;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_roff, %rd_roff, %rd_tmp;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_inv_rms];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_inv, [%rd_a];").unwrap();
    writeln!(out, "    mov.f32 %f_dot, 0f00000000;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "BSV4_P1:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra BSV4_RED;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_x];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dy];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dgamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    for i in 0..4 {
        let off = i * 4;
        writeln!(out, "    mul.rn.f32 %f_t, %fd{i}, %fx{i};").unwrap();
        writeln!(out, "    mul.rn.f32 %f_t, %f_t, %f_inv;").unwrap();
        if off == 0 {
            writeln!(out, "    red.global.add.f32 [%rd_a], %f_t;").unwrap();
        } else {
            writeln!(out, "    red.global.add.f32 [%rd_a+{off}], %f_t;").unwrap();
        }
        writeln!(out, "    mul.rn.f32 %fd{i}, %fd{i}, %fg{i};").unwrap();
        writeln!(out, "    fma.rn.f32 %f_dot, %fd{i}, %fx{i}, %f_dot;").unwrap();
    }
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra BSV4_P1;").unwrap();

    writeln!(out, "BSV4_RED:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_dot", "RBSV");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_inv, %f_inv;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_coeff, %f_t;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_coeff, %f_dot;").unwrap();
    writeln!(out, "    neg.f32 %f_coeff, %f_coeff;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "BSV4_P2:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_x];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dy];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    mul.rn.f32 %fd{i}, %fd{i}, %fg{i};").unwrap();
        writeln!(out, "    fma.rn.f32 %fd{i}, %fx{i}, %f_coeff, %fd{i};").unwrap();
        writeln!(out, "    mul.rn.f32 %fd{i}, %fd{i}, %f_inv;").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_a, [p_dx];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    @!%p_acc bra BSV4_ST;").unwrap();
    writeln!(
        out,
        "    ld.global.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    add.rn.f32 %fd{i}, %fd{i}, %fg{i};").unwrap();
    }
    writeln!(out, "BSV4_ST:").unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_a], {{%fd0, %fd1, %fd2, %fd3}};"
    )
    .unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra BSV4_P2;").unwrap();

    // ---- Scalar Fallback (1 CTA per row) ----
    writeln!(out, "SCALAR_PATH:").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_d, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_roff, %r_bid;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_roff, %rd_roff, %rd_tmp;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_inv_rms];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_inv, [%rd_a];").unwrap();
    writeln!(out, "    mov.f32 %f_dot, 0f00000000;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "BSC_P1:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra BSC_RED;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_x];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fx0, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dy];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fd0, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_a];").unwrap();
    writeln!(out, "    mul.rn.f32 %f_t, %fd0, %fx0;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_t, %f_t, %f_inv;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dgamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    red.global.add.f32 [%rd_a], %f_t;").unwrap();
    writeln!(out, "    mul.rn.f32 %fd0, %fd0, %fg0;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_dot, %fd0, %fx0, %f_dot;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra BSC_P1;").unwrap();

    writeln!(out, "BSC_RED:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_dot", "RBSC");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_inv, %f_inv;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_coeff, %f_t;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_coeff, %f_dot;").unwrap();
    writeln!(out, "    neg.f32 %f_coeff, %f_coeff;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "BSC_P2:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_x];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fx0, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dy];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fd0, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_a];").unwrap();
    writeln!(out, "    mul.rn.f32 %fd0, %fd0, %fg0;").unwrap();
    writeln!(out, "    fma.rn.f32 %fd0, %fx0, %f_coeff, %fd0;").unwrap();
    writeln!(out, "    mul.rn.f32 %fd0, %fd0, %f_inv;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dx];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    @!%p_acc bra BSC_ST;").unwrap();
    writeln!(out, "    ld.global.f32 %fg0, [%rd_a];").unwrap();
    writeln!(out, "    add.rn.f32 %fd0, %fd0, %fg0;").unwrap();
    writeln!(out, "BSC_ST:").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fd0;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra BSC_P2;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `RmsNormBwdKernel` computing `d_x` (overwrite or accumulate) and `d_gamma` in 1 pass
/// with persistent SMEM `d_gamma` accumulation (`13x–26x` fewer global atomics).
#[derive(Debug, Clone)]
pub struct RmsNormBwdKernel {
    kernel: PtxKernel,
    target: TargetArch,
    sm_count: u32,
    blocks_per_sm: u32,
}

impl RmsNormBwdKernel {
    pub const SMEM_BYTES: u32 = 4128;

    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_rmsnorm_bwd_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(RMS_BWD_NAME)?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        let blocks_per_sm = occupancy_from_jit_stats(
            target,
            TRANSFORMER_HELPER_THREADS,
            kernel.jit_stats(),
            Self::SMEM_BYTES,
        )
        .map(|o| o.active_blocks_per_sm.max(1))
        .unwrap_or(6);
        Ok(Self {
            kernel,
            target,
            sm_count,
            blocks_per_sm,
        })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(
            self.target,
            TRANSFORMER_HELPER_THREADS,
            self.jit_stats(),
            Self::SMEM_BYTES,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        x: BufferSlice,
        gamma: BufferSlice,
        inv_rms: BufferSlice,
        d_y: BufferSlice,
        d_x: BufferSlice,
        d_gamma: BufferSlice,
        num_tokens: u32,
        d_model: u32,
        accumulate_dx: bool,
    ) -> Result<()> {
        if num_tokens == 0 || d_model == 0 {
            return Ok(());
        }
        let mut p_x = arena.device_ptr(x)?;
        let mut p_g = arena.device_ptr(gamma)?;
        let mut p_inv = arena.device_ptr(inv_rms)?;
        let mut p_dy = arena.device_ptr(d_y)?;
        let mut p_dx = arena.device_ptr(d_x)?;
        let mut p_dg = arena.device_ptr(d_gamma)?;
        let mut t = num_tokens;
        let mut d = d_model;
        let mut inv_d = 1.0f32 / (d_model as f32);
        let mut acc: u32 = u32::from(accumulate_dx);
        let mut use_v4: u32 =
            u32::from(d_model.is_multiple_of(4) && ((p_x | p_g | p_dy | p_dx | p_dg) & 0xF) == 0);

        let grid_x = if use_v4 != 0 && d_model <= TRANSFORMER_HELPER_THREADS * 4 {
            num_tokens
                .min(self.sm_count.saturating_mul(self.blocks_per_sm))
                .max(1)
        } else {
            num_tokens
        };

        let mut params: [*mut c_void; 11] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_inv as *mut u64 as *mut c_void,
            &mut p_dy as *mut u64 as *mut c_void,
            &mut p_dx as *mut u64 as *mut c_void,
            &mut p_dg as *mut u64 as *mut c_void,
            &mut t as *mut u32 as *mut c_void,
            &mut d as *mut u32 as *mut c_void,
            &mut inv_d as *mut f32 as *mut c_void,
            &mut acc as *mut u32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [grid_x, 1, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 4b. RmsNormBwdF16Kernel (Packed F16 x + Pure FP32 Gradients & SMEM d_gamma)
// ============================================================================

/// Emit PTX for [`RmsNormBwdF16Kernel`]:
/// exact same persistent grid-stride bank-conflict-free SMEM `d_gamma` (`4128 B`) + `accumulate_dx`
/// design as [`RmsNormBwdKernel`], reading `x [T, D]` as packed IEEE 754 `F16`
/// (`ld.global.nc.v2.u32` + `cvt.f32.f16`, or scalar `.b16` fallback) while keeping `gamma`,
/// `inv_rms`, `d_y`, `d_x`, and `d_gamma` in pure FP32.
/// Targets `<= 32` regs, `100%` occ, `0` spills / `0` stack on `sm_61` & `sm_52`.
pub fn emit_rmsnorm_bwd_f16_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(8704);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {RMS_BWD_F16_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_x,").unwrap();
    writeln!(out, "    .param .u64 p_gamma,").unwrap();
    writeln!(out, "    .param .u64 p_inv_rms,").unwrap();
    writeln!(out, "    .param .u64 p_dy,").unwrap();
    writeln!(out, "    .param .u64 p_dx,").unwrap();
    writeln!(out, "    .param .u64 p_dgamma,").unwrap();
    writeln!(out, "    .param .u32 p_num_tokens,").unwrap();
    writeln!(out, "    .param .u32 p_d_model,").unwrap();
    writeln!(out, "    .param .f32 p_inv_d,").unwrap();
    writeln!(out, "    .param .u32 p_accum_dx,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[4128];").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_lane, %r_warp, %r_shfl, %r_smem, %r_soff, %r_dg_soff, %r_t, %r_row, %r_step, %r_d, %r_d4, %r_c, %r_acc, %r_v4, %r_p0, %r_p1;"
    )
    .unwrap();
    writeln!(out, "    .reg .b16 %h0, %h1;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_roff, %rd_off, %rd_tmp, %rd_a;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %fx0, %fx1, %fx2, %fx3, %fd0, %fd1, %fd2, %fd3, %fg0, %fg1, %fg2, %fg3;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %f_inv, %f_dot, %f_peer, %f_coeff, %f_t;"
    )
    .unwrap();
    writeln!(out, "    .reg .pred %p0, %p_acc, %p_red;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    writeln!(out, "    ld.param.u32 %r_t, [p_num_tokens];").unwrap();
    writeln!(out, "    ld.param.u32 %r_d, [p_d_model];").unwrap();
    writeln!(out, "    ld.param.u32 %r_acc, [p_accum_dx];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();
    writeln!(out, "    setp.ne.u32 %p_acc, %r_acc, 0;").unwrap();

    writeln!(out, "    setp.eq.u32 %p0, %r_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra SCALAR_PATH;").unwrap();

    writeln!(out, "    shr.u32 %r_d4, %r_d, 2;").unwrap();
    writeln!(out, "    setp.gt.u32 %p0, %r_d4, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    @%p0 bra STREAM_V4;").unwrap();

    // ---- Persistent Grid-Stride 1-Pass Fast Path (D <= 1024, D % 4 == 0) ----
    writeln!(out, "    shl.b32 %r_dg_soff, %r_tid, 2;").unwrap();
    writeln!(out, "    add.u32 %r_dg_soff, %r_dg_soff, %r_smem;").unwrap();
    writeln!(out, "    add.u32 %r_dg_soff, %r_dg_soff, 32;").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @!%p0 bra FAST_LOOP_INIT;").unwrap();
    for i in 0..4 {
        let off = i * 1024;
        if off == 0 {
            writeln!(out, "    st.shared.f32 [%r_dg_soff], 0f00000000;").unwrap();
        } else {
            writeln!(out, "    st.shared.f32 [%r_dg_soff+{off}], 0f00000000;").unwrap();
        }
    }

    writeln!(out, "FAST_LOOP_INIT:").unwrap();
    writeln!(out, "    mov.u32 %r_row, %r_bid;").unwrap();
    writeln!(out, "    mov.u32 %r_step, %nctaid.x;").unwrap();

    writeln!(out, "FAST_ROW_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_row, %r_t;").unwrap();
    writeln!(out, "    @%p0 bra FAST_DG_FLUSH;").unwrap();

    // FP32 row byte offset & inv_rms[row]
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_d, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_roff, %r_row;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_roff, %rd_roff, %rd_tmp;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_inv_rms];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_row, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_inv, [%rd_a];").unwrap();

    writeln!(out, "    mov.f32 %f_dot, 0f00000000;").unwrap();
    writeln!(out, "    setp.lt.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @!%p0 bra FAST_REDUCE;").unwrap();

    // Load packed F16 x FIRST so %r_p0/%r_p1/%h0/%h1 die before %fd/%fg become live
    writeln!(out, "    shr.u64 %rd_a, %rd_roff, 1;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 8;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [p_x];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.v2.u32 {{%r_p0, %r_p1}}, [%rd_a];").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx1, %h1;").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p1;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx2, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx3, %h1;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dy];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();

    for i in 0..4 {
        let off = i * 1024;
        writeln!(out, "    mul.rn.f32 %f_t, %fd{i}, %fx{i};").unwrap();
        writeln!(out, "    mul.rn.f32 %f_t, %f_t, %f_inv;").unwrap();
        if off == 0 {
            writeln!(out, "    ld.shared.f32 %f_peer, [%r_dg_soff];").unwrap();
            writeln!(out, "    add.rn.f32 %f_peer, %f_peer, %f_t;").unwrap();
            writeln!(out, "    st.shared.f32 [%r_dg_soff], %f_peer;").unwrap();
        } else {
            writeln!(out, "    ld.shared.f32 %f_peer, [%r_dg_soff+{off}];").unwrap();
            writeln!(out, "    add.rn.f32 %f_peer, %f_peer, %f_t;").unwrap();
            writeln!(out, "    st.shared.f32 [%r_dg_soff+{off}], %f_peer;").unwrap();
        }
        writeln!(out, "    mul.rn.f32 %fd{i}, %fd{i}, %fg{i};").unwrap();
        writeln!(out, "    fma.rn.f32 %f_dot, %fd{i}, %fx{i}, %f_dot;").unwrap();
    }

    writeln!(out, "FAST_REDUCE:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_dot", "RBF16");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_inv, %f_inv;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_coeff, %f_t;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_coeff, %f_dot;").unwrap();
    writeln!(out, "    neg.f32 %f_coeff, %f_coeff;").unwrap();

    writeln!(out, "    setp.ge.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra FAST_ROW_NEXT;").unwrap();
    for i in 0..4 {
        writeln!(out, "    fma.rn.f32 %fd{i}, %fx{i}, %f_coeff, %fd{i};").unwrap();
        writeln!(out, "    mul.rn.f32 %fd{i}, %fd{i}, %f_inv;").unwrap();
    }
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dx];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    @!%p_acc bra FAST_ST;").unwrap();
    writeln!(
        out,
        "    ld.global.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    add.rn.f32 %fd{i}, %fd{i}, %fg{i};").unwrap();
    }
    writeln!(out, "FAST_ST:").unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_a], {{%fd0, %fd1, %fd2, %fd3}};"
    )
    .unwrap();

    writeln!(out, "FAST_ROW_NEXT:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    add.u32 %r_row, %r_row, %r_step;").unwrap();
    writeln!(out, "    bra FAST_ROW_LOOP;").unwrap();

    writeln!(out, "FAST_DG_FLUSH:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 16;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dgamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    for i in 0..4 {
        let soff = i * 1024;
        let goff = i * 4;
        if soff == 0 {
            writeln!(out, "    ld.shared.f32 %f_t, [%r_dg_soff];").unwrap();
        } else {
            writeln!(out, "    ld.shared.f32 %f_t, [%r_dg_soff+{soff}];").unwrap();
        }
        if goff == 0 {
            writeln!(out, "    red.global.add.f32 [%rd_a], %f_t;").unwrap();
        } else {
            writeln!(out, "    red.global.add.f32 [%rd_a+{goff}], %f_t;").unwrap();
        }
    }
    writeln!(out, "    bra DONE;").unwrap();

    // ---- Streaming V4 Path (D > 1024, D % 4 == 0; 1 CTA per row) ----
    writeln!(out, "STREAM_V4:").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_d, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_roff, %r_bid;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_roff, %rd_roff, %rd_tmp;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_inv_rms];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_inv, [%rd_a];").unwrap();
    writeln!(out, "    mov.f32 %f_dot, 0f00000000;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "BSV4_P1:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra BSV4_RED;").unwrap();
    writeln!(out, "    shr.u64 %rd_a, %rd_roff, 1;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 8;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [p_x];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.v2.u32 {{%r_p0, %r_p1}}, [%rd_a];").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx1, %h1;").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p1;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx2, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx3, %h1;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dy];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dgamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    for i in 0..4 {
        let off = i * 4;
        writeln!(out, "    mul.rn.f32 %f_t, %fd{i}, %fx{i};").unwrap();
        writeln!(out, "    mul.rn.f32 %f_t, %f_t, %f_inv;").unwrap();
        if off == 0 {
            writeln!(out, "    red.global.add.f32 [%rd_a], %f_t;").unwrap();
        } else {
            writeln!(out, "    red.global.add.f32 [%rd_a+{off}], %f_t;").unwrap();
        }
        writeln!(out, "    mul.rn.f32 %fd{i}, %fd{i}, %fg{i};").unwrap();
        writeln!(out, "    fma.rn.f32 %f_dot, %fd{i}, %fx{i}, %f_dot;").unwrap();
    }
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra BSV4_P1;").unwrap();

    writeln!(out, "BSV4_RED:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_dot", "RBSV16");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_inv, %f_inv;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_coeff, %f_t;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_coeff, %f_dot;").unwrap();
    writeln!(out, "    neg.f32 %f_coeff, %f_coeff;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "BSV4_P2:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    shr.u64 %rd_a, %rd_roff, 1;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 8;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [p_x];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.v2.u32 {{%r_p0, %r_p1}}, [%rd_a];").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx1, %h1;").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p1;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx2, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx3, %h1;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dy];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    mul.rn.f32 %fd{i}, %fd{i}, %fg{i};").unwrap();
        writeln!(out, "    fma.rn.f32 %fd{i}, %fx{i}, %f_coeff, %fd{i};").unwrap();
        writeln!(out, "    mul.rn.f32 %fd{i}, %fd{i}, %f_inv;").unwrap();
    }
    writeln!(out, "    ld.param.u64 %rd_a, [p_dx];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    @!%p_acc bra BSV4_ST;").unwrap();
    writeln!(
        out,
        "    ld.global.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    add.rn.f32 %fd{i}, %fd{i}, %fg{i};").unwrap();
    }
    writeln!(out, "BSV4_ST:").unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_a], {{%fd0, %fd1, %fd2, %fd3}};"
    )
    .unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra BSV4_P2;").unwrap();

    // ---- Scalar Fallback (1 CTA per row) ----
    writeln!(out, "SCALAR_PATH:").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_d, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_roff, %r_bid;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_roff, %rd_roff, %rd_tmp;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_inv_rms];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_inv, [%rd_a];").unwrap();
    writeln!(out, "    mov.f32 %f_dot, 0f00000000;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "BSC_P1:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra BSC_RED;").unwrap();
    writeln!(out, "    shr.u64 %rd_a, %rd_roff, 1;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [p_x];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.b16 %h0, [%rd_a];").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dy];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fd0, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_a];").unwrap();
    writeln!(out, "    mul.rn.f32 %f_t, %fd0, %fx0;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_t, %f_t, %f_inv;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dgamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    red.global.add.f32 [%rd_a], %f_t;").unwrap();
    writeln!(out, "    mul.rn.f32 %fd0, %fd0, %fg0;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_dot, %fd0, %fx0, %f_dot;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra BSC_P1;").unwrap();

    writeln!(out, "BSC_RED:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_dot", "RBSC16");
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_inv, %f_inv;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_coeff, %f_t;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_coeff, %f_dot;").unwrap();
    writeln!(out, "    neg.f32 %f_coeff, %f_coeff;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "BSC_P2:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    shr.u64 %rd_a, %rd_roff, 1;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [p_x];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.b16 %h0, [%rd_a];").unwrap();
    writeln!(out, "    cvt.f32.f16 %fx0, %h0;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_roff, %rd_off;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dy];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fd0, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_gamma];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_a];").unwrap();
    writeln!(out, "    mul.rn.f32 %fd0, %fd0, %fg0;").unwrap();
    writeln!(out, "    fma.rn.f32 %fd0, %fx0, %f_coeff, %fd0;").unwrap();
    writeln!(out, "    mul.rn.f32 %fd0, %fd0, %f_inv;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_a, [p_dx];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_a, %rd_tmp;").unwrap();
    writeln!(out, "    @!%p_acc bra BSC_ST;").unwrap();
    writeln!(out, "    ld.global.f32 %fg0, [%rd_a];").unwrap();
    writeln!(out, "    add.rn.f32 %fd0, %fd0, %fg0;").unwrap();
    writeln!(out, "BSC_ST:").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fd0;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra BSC_P2;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `RmsNormBwdF16Kernel` reading F16 `x` and computing FP32 `d_x` & `d_gamma` in 1 pass.
#[derive(Debug, Clone)]
pub struct RmsNormBwdF16Kernel {
    kernel: PtxKernel,
    target: TargetArch,
    sm_count: u32,
    blocks_per_sm: u32,
}

impl RmsNormBwdF16Kernel {
    pub const SMEM_BYTES: u32 = 4128;

    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_rmsnorm_bwd_f16_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(RMS_BWD_F16_NAME)?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        let blocks_per_sm = occupancy_from_jit_stats(
            target,
            TRANSFORMER_HELPER_THREADS,
            kernel.jit_stats(),
            Self::SMEM_BYTES,
        )
        .map(|o| o.active_blocks_per_sm.max(1))
        .unwrap_or(6);
        Ok(Self {
            kernel,
            target,
            sm_count,
            blocks_per_sm,
        })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(
            self.target,
            TRANSFORMER_HELPER_THREADS,
            self.jit_stats(),
            Self::SMEM_BYTES,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        x_f16: BufferSlice,
        gamma_f32: BufferSlice,
        inv_rms_f32: BufferSlice,
        d_y_f32: BufferSlice,
        d_x_f32: BufferSlice,
        d_gamma_f32: BufferSlice,
        num_tokens: u32,
        d_model: u32,
        accumulate_dx: bool,
    ) -> Result<()> {
        if num_tokens == 0 || d_model == 0 {
            return Ok(());
        }
        let mut p_x = arena.device_ptr(x_f16)?;
        let mut p_g = arena.device_ptr(gamma_f32)?;
        let mut p_inv = arena.device_ptr(inv_rms_f32)?;
        let mut p_dy = arena.device_ptr(d_y_f32)?;
        let mut p_dx = arena.device_ptr(d_x_f32)?;
        let mut p_dg = arena.device_ptr(d_gamma_f32)?;
        let mut t = num_tokens;
        let mut d = d_model;
        let mut inv_d = 1.0f32 / (d_model as f32);
        let mut acc: u32 = u32::from(accumulate_dx);
        let mut use_v4: u32 = u32::from(
            d_model.is_multiple_of(4)
                && (p_x & 0x7) == 0
                && ((p_g | p_dy | p_dx | p_dg) & 0xF) == 0,
        );

        let grid_x = if use_v4 != 0 && d_model <= TRANSFORMER_HELPER_THREADS * 4 {
            num_tokens
                .min(self.sm_count.saturating_mul(self.blocks_per_sm))
                .max(1)
        } else {
            num_tokens
        };

        let mut params: [*mut c_void; 11] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_inv as *mut u64 as *mut c_void,
            &mut p_dy as *mut u64 as *mut c_void,
            &mut p_dx as *mut u64 as *mut c_void,
            &mut p_dg as *mut u64 as *mut c_void,
            &mut t as *mut u32 as *mut c_void,
            &mut d as *mut u32 as *mut c_void,
            &mut inv_d as *mut f32 as *mut c_void,
            &mut acc as *mut u32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [grid_x, 1, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 5. SwiGluFwdKernel (Fused Interleaved-Row `[T, 2*H]` -> `[T, H]`)
// ============================================================================

/// Emit PTX for [`SwiGluFwdKernel`] operating directly on fused interleaved-row `gate_up [T, 2*H]`
/// (`gate = gate_up[t, 0..H)`, `up = gate_up[t, H..2*H)`) -> `out[t, 0..H)`:
/// `out[t, c] = (gate[t, c] / (1 + exp(-gate[t, c]))) * up[t, c]`.
pub fn emit_swiglu_fwd_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(2048);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {SWIGLU_FWD_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_gate_up,").unwrap();
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u32 p_d_ffn,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_t, %r_bx, %r_c, %r_h, %r_h4, %r_v4;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_gu, %rd_o, %rd_hb, %rd_2hb, %rd_t64, %rd_off, %rd_g, %rd_u, %rd_dst;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %fg0, %fg1, %fg2, %fg3, %fu0, %fu1, %fu2, %fu3, %ft;"
    )
    .unwrap();
    writeln!(out, "    .reg .pred %p0;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_t, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bx, %ctaid.y;").unwrap();
    writeln!(
        out,
        "    mad.lo.u32 %r_c, %r_bx, {TRANSFORMER_HELPER_THREADS}, %r_tid;"
    )
    .unwrap();

    writeln!(out, "    ld.param.u64 %rd_gu, [p_gate_up];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_o, [p_out];").unwrap();
    writeln!(out, "    ld.param.u32 %r_h, [p_d_ffn];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();

    // Row base pointers (64-bit safe): gate_up[t, 0..H), gate_up[t, H..2H), out[t, 0..H)
    writeln!(out, "    mul.wide.u32 %rd_hb, %r_h, 4;").unwrap();
    writeln!(out, "    shl.b64 %rd_2hb, %rd_hb, 1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_t64, %r_t;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_t64, %rd_2hb;").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_gu, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_u, %rd_g, %rd_hb;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_t64, %rd_hb;").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_o, %rd_off;").unwrap();

    writeln!(out, "    setp.eq.u32 %p0, %r_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra SCALAR_PATH;").unwrap();

    writeln!(out, "    shr.u32 %r_h4, %r_h, 2;").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_h4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_g, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_u, %rd_u, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_dst, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_g];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fu0, %fu1, %fu2, %fu3}}, [%rd_u];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    mul.rn.f32 %ft, %fg{i}, 0fBFB8AA3B;").unwrap(); // -gate * log2(e)
        writeln!(out, "    ex2.approx.f32 %ft, %ft;").unwrap();
        writeln!(out, "    add.rn.f32 %ft, %ft, 0f3F800000;").unwrap();
        writeln!(out, "    rcp.approx.f32 %ft, %ft;").unwrap();
        writeln!(out, "    mul.rn.f32 %fg{i}, %fg{i}, %ft;").unwrap();
        writeln!(out, "    mul.rn.f32 %fg{i}, %fg{i}, %fu{i};").unwrap();
    }
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_dst], {{%fg0, %fg1, %fg2, %fg3}};"
    )
    .unwrap();
    writeln!(out, "    bra DONE;").unwrap();

    writeln!(out, "SCALAR_PATH:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_h;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_g, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_u, %rd_u, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_dst, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_g];").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fu0, [%rd_u];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft, %fg0, 0fBFB8AA3B;").unwrap();
    writeln!(out, "    ex2.approx.f32 %ft, %ft;").unwrap();
    writeln!(out, "    add.rn.f32 %ft, %ft, 0f3F800000;").unwrap();
    writeln!(out, "    rcp.approx.f32 %ft, %ft;").unwrap();
    writeln!(out, "    mul.rn.f32 %fg0, %fg0, %ft;").unwrap();
    writeln!(out, "    mul.rn.f32 %fg0, %fg0, %fu0;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_dst], %fg0;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `SwiGluFwdKernel` operating directly on interleaved-row `gate_up [T, 2*H]` -> `out [T, H]`.
#[derive(Debug, Clone)]
pub struct SwiGluFwdKernel {
    kernel: PtxKernel,
    target: TargetArch,
}

impl SwiGluFwdKernel {
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_swiglu_fwd_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(SWIGLU_FWD_NAME)?;
        Ok(Self { kernel, target })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, TRANSFORMER_HELPER_THREADS, self.jit_stats(), 0)
    }

    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        gate_up: BufferSlice,
        out: BufferSlice,
        num_tokens: u32,
        d_ffn: u32,
    ) -> Result<()> {
        if num_tokens == 0 || d_ffn == 0 {
            return Ok(());
        }
        let mut p_gu = arena.device_ptr(gate_up)?;
        let mut p_o = arena.device_ptr(out)?;
        let mut h = d_ffn;
        let mut use_v4: u32 = u32::from(d_ffn.is_multiple_of(4) && ((p_gu | p_o) & 0xF) == 0);
        let work_per_row = if use_v4 != 0 { d_ffn / 4 } else { d_ffn };
        let tiles_y = work_per_row.div_ceil(TRANSFORMER_HELPER_THREADS).max(1);

        let mut params: [*mut c_void; 4] = [
            &mut p_gu as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut h as *mut u32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [num_tokens, tiles_y, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 6. SwiGluBwdKernel (Fused Interleaved-Row `[T, H]` + `[T, 2*H]` -> `[T, 2*H]`)
// ============================================================================

/// Emit PTX for [`SwiGluBwdKernel`]: single-pass fused `d_gate_up [T, 2*H]` backward directly
/// from `d_out [T, H]` and interleaved-row `gate_up [T, 2*H]`.
pub fn emit_swiglu_bwd_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(3072);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {SWIGLU_BWD_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_dout,").unwrap();
    writeln!(out, "    .param .u64 p_gate_up,").unwrap();
    writeln!(out, "    .param .u64 p_d_gate_up,").unwrap();
    writeln!(out, "    .param .u32 p_d_ffn,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_t, %r_bx, %r_c, %r_h, %r_h4, %r_v4;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_do, %rd_gu, %rd_dgu, %rd_hb, %rd_2hb, %rd_t64, %rd_off, %rd_g, %rd_u, %rd_dg, %rd_du;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %fd0, %fd1, %fd2, %fd3, %fg0, %fg1, %fg2, %fg3, %fu0, %fu1, %fu2, %fu3, %fsig, %ft;"
    )
    .unwrap();
    writeln!(out, "    .reg .pred %p0;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_t, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bx, %ctaid.y;").unwrap();
    writeln!(
        out,
        "    mad.lo.u32 %r_c, %r_bx, {TRANSFORMER_HELPER_THREADS}, %r_tid;"
    )
    .unwrap();

    writeln!(out, "    ld.param.u64 %rd_do, [p_dout];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_gu, [p_gate_up];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dgu, [p_d_gate_up];").unwrap();
    writeln!(out, "    ld.param.u32 %r_h, [p_d_ffn];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();

    // Row base pointers (64-bit safe)
    writeln!(out, "    mul.wide.u32 %rd_hb, %r_h, 4;").unwrap();
    writeln!(out, "    shl.b64 %rd_2hb, %rd_hb, 1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_t64, %r_t;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_t64, %rd_hb;").unwrap();
    writeln!(out, "    add.u64 %rd_do, %rd_do, %rd_off;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_t64, %rd_2hb;").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_gu, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_u, %rd_g, %rd_hb;").unwrap();
    writeln!(out, "    add.u64 %rd_dg, %rd_dgu, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_du, %rd_dg, %rd_hb;").unwrap();

    writeln!(out, "    setp.eq.u32 %p0, %r_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra SCALAR_PATH;").unwrap();

    writeln!(out, "    shr.u32 %r_h4, %r_h, 2;").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_h4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_do, %rd_do, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_g, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_u, %rd_u, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_dg, %rd_dg, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_du, %rd_du, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [%rd_do];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_g];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fu0, %fu1, %fu2, %fu3}}, [%rd_u];"
    )
    .unwrap();
    for i in 0..4 {
        // sig = 1 / (1 + exp(-gate))
        writeln!(out, "    mul.rn.f32 %fsig, %fg{i}, 0fBFB8AA3B;").unwrap();
        writeln!(out, "    ex2.approx.f32 %fsig, %fsig;").unwrap();
        writeln!(out, "    add.rn.f32 %fsig, %fsig, 0f3F800000;").unwrap();
        writeln!(out, "    rcp.approx.f32 %fsig, %fsig;").unwrap();
        // d_gate = d_out * up * sig * (1 + gate * (1 - sig)) -> %fu{i}
        // d_up   = d_out * (gate * sig)                      -> %fd{i}
        writeln!(out, "    sub.rn.f32 %ft, 0f3F800000, %fsig;").unwrap();
        writeln!(out, "    fma.rn.f32 %ft, %fg{i}, %ft, 0f3F800000;").unwrap();
        writeln!(out, "    mul.rn.f32 %fu{i}, %fd{i}, %fu{i};").unwrap();
        writeln!(out, "    mul.rn.f32 %fu{i}, %fu{i}, %fsig;").unwrap();
        writeln!(out, "    mul.rn.f32 %fu{i}, %fu{i}, %ft;").unwrap();
        writeln!(out, "    mul.rn.f32 %fg{i}, %fg{i}, %fsig;").unwrap();
        writeln!(out, "    mul.rn.f32 %fd{i}, %fd{i}, %fg{i};").unwrap();
    }
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_dg], {{%fu0, %fu1, %fu2, %fu3}};"
    )
    .unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_du], {{%fd0, %fd1, %fd2, %fd3}};"
    )
    .unwrap();
    writeln!(out, "    bra DONE;").unwrap();

    writeln!(out, "SCALAR_PATH:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_h;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_do, %rd_do, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_g, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_u, %rd_u, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_dg, %rd_dg, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_du, %rd_du, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fd0, [%rd_do];").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_g];").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fu0, [%rd_u];").unwrap();
    writeln!(out, "    mul.rn.f32 %fsig, %fg0, 0fBFB8AA3B;").unwrap();
    writeln!(out, "    ex2.approx.f32 %fsig, %fsig;").unwrap();
    writeln!(out, "    add.rn.f32 %fsig, %fsig, 0f3F800000;").unwrap();
    writeln!(out, "    rcp.approx.f32 %fsig, %fsig;").unwrap();
    writeln!(out, "    sub.rn.f32 %ft, 0f3F800000, %fsig;").unwrap();
    writeln!(out, "    fma.rn.f32 %ft, %fg0, %ft, 0f3F800000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fu0, %fd0, %fu0;").unwrap();
    writeln!(out, "    mul.rn.f32 %fu0, %fu0, %fsig;").unwrap();
    writeln!(out, "    mul.rn.f32 %fu0, %fu0, %ft;").unwrap();
    writeln!(out, "    mul.rn.f32 %fg0, %fg0, %fsig;").unwrap();
    writeln!(out, "    mul.rn.f32 %fd0, %fd0, %fg0;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_dg], %fu0;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_du], %fd0;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `SwiGluBwdKernel` operating directly on interleaved-row `gate_up [T, 2*H]` ->
/// `d_gate_up [T, 2*H]`.
#[derive(Debug, Clone)]
pub struct SwiGluBwdKernel {
    kernel: PtxKernel,
    target: TargetArch,
}

impl SwiGluBwdKernel {
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_swiglu_bwd_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(SWIGLU_BWD_NAME)?;
        Ok(Self { kernel, target })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, TRANSFORMER_HELPER_THREADS, self.jit_stats(), 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        d_out: BufferSlice,
        gate_up: BufferSlice,
        d_gate_up: BufferSlice,
        num_tokens: u32,
        d_ffn: u32,
    ) -> Result<()> {
        if num_tokens == 0 || d_ffn == 0 {
            return Ok(());
        }
        let mut p_do = arena.device_ptr(d_out)?;
        let mut p_gu = arena.device_ptr(gate_up)?;
        let mut p_dgu = arena.device_ptr(d_gate_up)?;
        let mut h = d_ffn;
        let mut use_v4: u32 =
            u32::from(d_ffn.is_multiple_of(4) && ((p_do | p_gu | p_dgu) & 0xF) == 0);
        let work_per_row = if use_v4 != 0 { d_ffn / 4 } else { d_ffn };
        let tiles_y = work_per_row.div_ceil(TRANSFORMER_HELPER_THREADS).max(1);

        let mut params: [*mut c_void; 5] = [
            &mut p_do as *mut u64 as *mut c_void,
            &mut p_gu as *mut u64 as *mut c_void,
            &mut p_dgu as *mut u64 as *mut c_void,
            &mut h as *mut u32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [num_tokens, tiles_y, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 6b. SwiGluFwdF16Kernel & SwiGluBwdF16Kernel (Fused F16 `gate_up [T, 2*F]`)
// ============================================================================

/// Emit PTX for [`SwiGluFwdF16Kernel`] reading IEEE 754 `F16` interleaved-row
/// `gate_up [T, 2*F]` (`gate = [0..F)`, `up = [F..2*F)`) and writing FP32 `out [T, F]`:
/// `out[t, c] = (gate[t, c] / (1 + exp(-gate[t, c]))) * up[t, c]`.
///
/// Fast vectorized path (`F % 4 == 0`, 256 threads/CTA, row grid-stride) loads 4 F16 elements
/// (8 B/thread = 256 B/warp, 100% coalesced) via `ld.global.nc.v2.u32`, unpacks with
/// `mov.b32 {%h0, %h1}, %r` + `cvt.f32.f16`, computes SiLU in FP32 (`ex2.approx.f32` +
/// `rcp.approx.f32`), and stores via `st.global.v4.f32`. Scalar fallback handles arbitrary `F`.
/// Targets `<= 32` regs, `0 B` SMEM, `100%` occupancy, `0` spills / `0` stack on `sm_61` & `sm_52`.
pub fn emit_swiglu_fwd_f16_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(3072);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {SWIGLU_FWD_F16_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_gate_up,").unwrap();
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u32 p_num_tokens,").unwrap();
    writeln!(out, "    .param .u32 p_d_ffn,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_c, %r_row, %r_t, %r_step, %r_h, %r_v4, %r_p0, %r_p1;"
    )
    .unwrap();
    writeln!(out, "    .reg .b16 %h0, %h1;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_g, %rd_u, %rd_dst, %rd_hb2, %rd_step4, %rd_off;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %fg0, %fg1, %fg2, %fg3, %fu0, %fu1, %fu2, %fu3, %ft;"
    )
    .unwrap();
    writeln!(out, "    .reg .pred %p0;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_row, %tid.x;").unwrap();
    writeln!(
        out,
        "    mad.lo.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS}, %r_row;"
    )
    .unwrap();
    writeln!(out, "    mov.u32 %r_row, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_step, %nctaid.x;").unwrap();

    writeln!(out, "    ld.param.u32 %r_t, [p_num_tokens];").unwrap();
    writeln!(out, "    ld.param.u32 %r_h, [p_d_ffn];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();

    writeln!(out, "    setp.eq.u32 %p0, %r_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra SCALAR_PATH;").unwrap();

    // ---- Fast Vectorized Path (F % 4 == 0, 8 B/thread F16 load -> 16 B/thread F32 store) ----
    writeln!(out, "    shr.u32 %r_v4, %r_h, 2;").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_v4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();

    // Row stride for BOTH F16 gate_up (2*F*2 = 4*F B) and F32 out (F*4 = 4*F B) is 4*F B!
    writeln!(out, "    mul.wide.u32 %rd_hb2, %r_h, 2;").unwrap();
    writeln!(out, "    shl.b64 %rd_off, %rd_hb2, 1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_g, %r_row;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_g, %rd_g, %rd_off;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_step4, %r_step;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_step4, %rd_step4, %rd_off;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_dst, [p_out];").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_dst, %rd_g;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_dst, %rd_off;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_off, [p_gate_up];").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_off, %rd_g;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 8;").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_g, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_u, %rd_g, %rd_hb2;").unwrap();

    writeln!(out, "LOOP_V4:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_row, %r_t;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    ld.global.nc.v2.u32 {{%r_p0, %r_p1}}, [%rd_g];").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fg0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fg1, %h1;").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p1;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fg2, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fg3, %h1;").unwrap();
    // Issue up load before SiLU SFU math to hide latency while reusing %r_p0/%r_p1
    writeln!(out, "    ld.global.nc.v2.u32 {{%r_p0, %r_p1}}, [%rd_u];").unwrap();
    for i in 0..4 {
        writeln!(out, "    mul.rn.f32 %ft, %fg{i}, 0fBFB8AA3B;").unwrap();
        writeln!(out, "    ex2.approx.f32 %ft, %ft;").unwrap();
        writeln!(out, "    add.rn.f32 %ft, %ft, 0f3F800000;").unwrap();
        writeln!(out, "    rcp.approx.f32 %ft, %ft;").unwrap();
        writeln!(out, "    mul.rn.f32 %fg{i}, %fg{i}, %ft;").unwrap();
    }
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fu0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fu1, %h1;").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p1;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fu2, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fu3, %h1;").unwrap();
    for i in 0..4 {
        writeln!(out, "    mul.rn.f32 %fg{i}, %fg{i}, %fu{i};").unwrap();
    }
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_dst], {{%fg0, %fg1, %fg2, %fg3}};"
    )
    .unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_g, %rd_step4;").unwrap();
    writeln!(out, "    add.u64 %rd_u, %rd_u, %rd_step4;").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_dst, %rd_step4;").unwrap();
    writeln!(out, "    add.u32 %r_row, %r_row, %r_step;").unwrap();
    writeln!(out, "    bra LOOP_V4;").unwrap();

    // ---- Scalar Tail Fallback Path (F % 4 != 0 or unaligned) ----
    writeln!(out, "SCALAR_PATH:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_h;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_hb2, %r_h, 2;").unwrap();
    writeln!(out, "    shl.b64 %rd_off, %rd_hb2, 1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_g, %r_row;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_g, %rd_g, %rd_off;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_step4, %r_step;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_step4, %rd_step4, %rd_off;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_dst, [p_out];").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_dst, %rd_g;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_dst, %rd_off;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_off, [p_gate_up];").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_off, %rd_g;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_g, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_u, %rd_g, %rd_hb2;").unwrap();

    writeln!(out, "LOOP_SCALAR:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_row, %r_t;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    ld.global.nc.b16 %h0, [%rd_g];").unwrap();
    writeln!(out, "    cvt.f32.f16 %fg0, %h0;").unwrap();
    writeln!(out, "    ld.global.nc.b16 %h1, [%rd_u];").unwrap();
    writeln!(out, "    cvt.f32.f16 %fu0, %h1;").unwrap();
    writeln!(out, "    mul.rn.f32 %ft, %fg0, 0fBFB8AA3B;").unwrap();
    writeln!(out, "    ex2.approx.f32 %ft, %ft;").unwrap();
    writeln!(out, "    add.rn.f32 %ft, %ft, 0f3F800000;").unwrap();
    writeln!(out, "    rcp.approx.f32 %ft, %ft;").unwrap();
    writeln!(out, "    mul.rn.f32 %fg0, %fg0, %ft;").unwrap();
    writeln!(out, "    mul.rn.f32 %fg0, %fg0, %fu0;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_dst], %fg0;").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_g, %rd_step4;").unwrap();
    writeln!(out, "    add.u64 %rd_u, %rd_u, %rd_step4;").unwrap();
    writeln!(out, "    add.u64 %rd_dst, %rd_dst, %rd_step4;").unwrap();
    writeln!(out, "    add.u32 %r_row, %r_row, %r_step;").unwrap();
    writeln!(out, "    bra LOOP_SCALAR;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `SwiGluFwdF16Kernel` operating on F16 interleaved-row `gate_up [T, 2*F]` -> FP32 `out [T, F]`.
#[derive(Debug, Clone)]
pub struct SwiGluFwdF16Kernel {
    kernel: PtxKernel,
    target: TargetArch,
    sm_count: u32,
}

impl SwiGluFwdF16Kernel {
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_swiglu_fwd_f16_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(SWIGLU_FWD_F16_NAME)?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        Ok(Self {
            kernel,
            target,
            sm_count,
        })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, TRANSFORMER_HELPER_THREADS, self.jit_stats(), 0)
    }

    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        gate_up_f16: BufferSlice,
        out_f32: BufferSlice,
        num_tokens: u32,
        d_ffn: u32,
    ) -> Result<()> {
        if num_tokens == 0 || d_ffn == 0 {
            return Ok(());
        }
        let mut p_gu = arena.device_ptr(gate_up_f16)?;
        let mut p_o = arena.device_ptr(out_f32)?;
        let mut t = num_tokens;
        let mut h = d_ffn;
        // F16 gate_up uses ld.global.nc.v2.u32 (8-byte aligned); FP32 out uses v4.f32 (16-byte aligned).
        let mut use_v4: u32 =
            u32::from(d_ffn.is_multiple_of(4) && (p_gu & 0x7) == 0 && (p_o & 0xF) == 0);
        let work_per_row = if use_v4 != 0 { d_ffn / 4 } else { d_ffn };
        let tiles_y = work_per_row.div_ceil(TRANSFORMER_HELPER_THREADS).max(1);
        let grid_x = num_tokens.min(self.sm_count.saturating_mul(32)).max(1);

        let mut params: [*mut c_void; 5] = [
            &mut p_gu as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut t as *mut u32 as *mut c_void,
            &mut h as *mut u32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [grid_x, tiles_y, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

/// Emit PTX for [`SwiGluBwdF16Kernel`]: single-pass fused FP32 `d_gate_up [T, 2*F]` backward
/// directly from FP32 `d_out [T, F]` and IEEE 754 `F16` interleaved-row `gate_up [T, 2*F]`.
///
/// Targets `<= 32` regs, `0 B` SMEM, `100%` occupancy, `0` spills / `0` stack on `sm_61` & `sm_52`.
pub fn emit_swiglu_bwd_f16_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(4096);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {SWIGLU_BWD_F16_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_dout,").unwrap();
    writeln!(out, "    .param .u64 p_gate_up,").unwrap();
    writeln!(out, "    .param .u64 p_d_gate_up,").unwrap();
    writeln!(out, "    .param .u32 p_num_tokens,").unwrap();
    writeln!(out, "    .param .u32 p_d_ffn,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_c, %r_row, %r_t, %r_step, %r_h, %r_v4, %r_p0, %r_p1;"
    )
    .unwrap();
    writeln!(out, "    .reg .b16 %h0, %h1;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_do, %rd_g, %rd_dg, %rd_hb2, %rd_step4, %rd_tmp;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %fd0, %fd1, %fd2, %fd3, %fg0, %fg1, %fg2, %fg3, %fu0, %fu1, %fu2, %fu3, %fsig, %ft;"
    )
    .unwrap();
    writeln!(out, "    .reg .pred %p0;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_row, %tid.x;").unwrap();
    writeln!(
        out,
        "    mad.lo.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS}, %r_row;"
    )
    .unwrap();
    writeln!(out, "    mov.u32 %r_row, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_step, %nctaid.x;").unwrap();

    writeln!(out, "    ld.param.u32 %r_t, [p_num_tokens];").unwrap();
    writeln!(out, "    ld.param.u32 %r_h, [p_d_ffn];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();

    writeln!(out, "    setp.eq.u32 %p0, %r_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra SCALAR_PATH;").unwrap();

    // ---- Fast Vectorized Path (F % 4 == 0) ----
    writeln!(out, "    shr.u32 %r_v4, %r_h, 2;").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_v4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();

    // Row stride for d_out (F*4) and F16 gate_up (2*F*2) is 4*F B; d_gate_up (2*F*4) is 8*F B.
    writeln!(out, "    mul.wide.u32 %rd_hb2, %r_h, 2;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp, %rd_hb2, 1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_g, %r_row;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_g, %rd_g, %rd_tmp;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_step4, %r_step;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_step4, %rd_step4, %rd_tmp;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_do, [p_dout];").unwrap();
    writeln!(out, "    add.u64 %rd_do, %rd_do, %rd_g;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_do, %rd_do, %rd_tmp;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_dg, [p_d_gate_up];").unwrap();
    writeln!(out, "    add.u64 %rd_dg, %rd_dg, %rd_g;").unwrap();
    writeln!(out, "    add.u64 %rd_dg, %rd_dg, %rd_g;").unwrap();
    writeln!(out, "    add.u64 %rd_dg, %rd_dg, %rd_tmp;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_tmp, [p_gate_up];").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_tmp, %rd_g;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_c, 8;").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_g, %rd_tmp;").unwrap();

    writeln!(out, "LOOP_V4:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_row, %r_t;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    ld.global.nc.v2.u32 {{%r_p0, %r_p1}}, [%rd_g];").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [%rd_do];"
    )
    .unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fg0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fg1, %h1;").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p1;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fg2, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fg3, %h1;").unwrap();

    writeln!(out, "    add.u64 %rd_tmp, %rd_g, %rd_hb2;").unwrap();
    writeln!(out, "    ld.global.nc.v2.u32 {{%r_p0, %r_p1}}, [%rd_tmp];").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fu0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fu1, %h1;").unwrap();
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_p1;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fu2, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %fu3, %h1;").unwrap();

    for i in 0..4 {
        writeln!(out, "    mul.rn.f32 %fsig, %fg{i}, 0fBFB8AA3B;").unwrap();
        writeln!(out, "    ex2.approx.f32 %fsig, %fsig;").unwrap();
        writeln!(out, "    add.rn.f32 %fsig, %fsig, 0f3F800000;").unwrap();
        writeln!(out, "    rcp.approx.f32 %fsig, %fsig;").unwrap();
        writeln!(out, "    sub.rn.f32 %ft, 0f3F800000, %fsig;").unwrap();
        writeln!(out, "    fma.rn.f32 %ft, %fg{i}, %ft, 0f3F800000;").unwrap();
        writeln!(out, "    mul.rn.f32 %fu{i}, %fd{i}, %fu{i};").unwrap();
        writeln!(out, "    mul.rn.f32 %fu{i}, %fu{i}, %fsig;").unwrap();
        writeln!(out, "    mul.rn.f32 %fu{i}, %fu{i}, %ft;").unwrap();
        writeln!(out, "    mul.rn.f32 %fg{i}, %fg{i}, %fsig;").unwrap();
        writeln!(out, "    mul.rn.f32 %fd{i}, %fd{i}, %fg{i};").unwrap();
    }
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_dg], {{%fu0, %fu1, %fu2, %fu3}};"
    )
    .unwrap();
    writeln!(out, "    shl.b64 %rd_tmp, %rd_hb2, 1;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_dg, %rd_tmp;").unwrap();
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_tmp], {{%fd0, %fd1, %fd2, %fd3}};"
    )
    .unwrap();
    writeln!(out, "    add.u64 %rd_do, %rd_do, %rd_step4;").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_g, %rd_step4;").unwrap();
    writeln!(out, "    add.u64 %rd_dg, %rd_dg, %rd_step4;").unwrap();
    writeln!(out, "    add.u64 %rd_dg, %rd_dg, %rd_step4;").unwrap();
    writeln!(out, "    add.u32 %r_row, %r_row, %r_step;").unwrap();
    writeln!(out, "    bra LOOP_V4;").unwrap();

    // ---- Scalar Tail Fallback Path (F % 4 != 0 or unaligned) ----
    writeln!(out, "SCALAR_PATH:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_h;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_hb2, %r_h, 2;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp, %rd_hb2, 1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_g, %r_row;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_g, %rd_g, %rd_tmp;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_step4, %r_step;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_step4, %rd_step4, %rd_tmp;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_do, [p_dout];").unwrap();
    writeln!(out, "    add.u64 %rd_do, %rd_do, %rd_g;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_do, %rd_do, %rd_tmp;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_dg, [p_d_gate_up];").unwrap();
    writeln!(out, "    add.u64 %rd_dg, %rd_dg, %rd_g;").unwrap();
    writeln!(out, "    add.u64 %rd_dg, %rd_dg, %rd_g;").unwrap();
    writeln!(out, "    add.u64 %rd_dg, %rd_dg, %rd_tmp;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_tmp, [p_gate_up];").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_tmp, %rd_g;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_c, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_g, %rd_tmp;").unwrap();

    writeln!(out, "LOOP_SCALAR:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_row, %r_t;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fd0, [%rd_do];").unwrap();
    writeln!(out, "    ld.global.nc.b16 %h0, [%rd_g];").unwrap();
    writeln!(out, "    cvt.f32.f16 %fg0, %h0;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_g, %rd_hb2;").unwrap();
    writeln!(out, "    ld.global.nc.b16 %h1, [%rd_tmp];").unwrap();
    writeln!(out, "    cvt.f32.f16 %fu0, %h1;").unwrap();
    writeln!(out, "    mul.rn.f32 %fsig, %fg0, 0fBFB8AA3B;").unwrap();
    writeln!(out, "    ex2.approx.f32 %fsig, %fsig;").unwrap();
    writeln!(out, "    add.rn.f32 %fsig, %fsig, 0f3F800000;").unwrap();
    writeln!(out, "    rcp.approx.f32 %fsig, %fsig;").unwrap();
    writeln!(out, "    sub.rn.f32 %ft, 0f3F800000, %fsig;").unwrap();
    writeln!(out, "    fma.rn.f32 %ft, %fg0, %ft, 0f3F800000;").unwrap();
    writeln!(out, "    mul.rn.f32 %fu0, %fd0, %fu0;").unwrap();
    writeln!(out, "    mul.rn.f32 %fu0, %fu0, %fsig;").unwrap();
    writeln!(out, "    mul.rn.f32 %fu0, %fu0, %ft;").unwrap();
    writeln!(out, "    mul.rn.f32 %fg0, %fg0, %fsig;").unwrap();
    writeln!(out, "    mul.rn.f32 %fd0, %fd0, %fg0;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_dg], %fu0;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp, %rd_hb2, 1;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_dg, %rd_tmp;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_tmp], %fd0;").unwrap();
    writeln!(out, "    add.u64 %rd_do, %rd_do, %rd_step4;").unwrap();
    writeln!(out, "    add.u64 %rd_g, %rd_g, %rd_step4;").unwrap();
    writeln!(out, "    add.u64 %rd_dg, %rd_dg, %rd_step4;").unwrap();
    writeln!(out, "    add.u64 %rd_dg, %rd_dg, %rd_step4;").unwrap();
    writeln!(out, "    add.u32 %r_row, %r_row, %r_step;").unwrap();
    writeln!(out, "    bra LOOP_SCALAR;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `SwiGluBwdF16Kernel` operating on FP32 `d_out [T, F]` + F16 interleaved-row
/// `gate_up [T, 2*F]` -> FP32 `d_gate_up [T, 2*F]`.
#[derive(Debug, Clone)]
pub struct SwiGluBwdF16Kernel {
    kernel: PtxKernel,
    target: TargetArch,
    sm_count: u32,
}

impl SwiGluBwdF16Kernel {
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_swiglu_bwd_f16_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(SWIGLU_BWD_F16_NAME)?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        Ok(Self {
            kernel,
            target,
            sm_count,
        })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, TRANSFORMER_HELPER_THREADS, self.jit_stats(), 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        d_out_f32: BufferSlice,
        gate_up_f16: BufferSlice,
        d_gate_up_f32: BufferSlice,
        num_tokens: u32,
        d_ffn: u32,
    ) -> Result<()> {
        if num_tokens == 0 || d_ffn == 0 {
            return Ok(());
        }
        let mut p_do = arena.device_ptr(d_out_f32)?;
        let mut p_gu = arena.device_ptr(gate_up_f16)?;
        let mut p_dgu = arena.device_ptr(d_gate_up_f32)?;
        let mut t = num_tokens;
        let mut h = d_ffn;
        let mut use_v4: u32 = u32::from(
            d_ffn.is_multiple_of(4) && (p_gu & 0x7) == 0 && ((p_do | p_dgu) & 0xF) == 0,
        );
        let work_per_row = if use_v4 != 0 { d_ffn / 4 } else { d_ffn };
        let tiles_y = work_per_row.div_ceil(TRANSFORMER_HELPER_THREADS).max(1);
        let grid_x = num_tokens.min(self.sm_count.saturating_mul(32)).max(1);

        let mut params: [*mut c_void; 6] = [
            &mut p_do as *mut u64 as *mut c_void,
            &mut p_gu as *mut u64 as *mut c_void,
            &mut p_dgu as *mut u64 as *mut c_void,
            &mut t as *mut u32 as *mut c_void,
            &mut h as *mut u32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [grid_x, tiles_y, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 7. AddInplaceKernel
// ============================================================================

/// Emit PTX for [`AddInplaceKernel`]: `a[i] += b[i]`.
pub fn emit_add_inplace_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(1536);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {ADD_INPLACE_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_a,").unwrap();
    writeln!(out, "    .param .u64 p_b,").unwrap();
    writeln!(out, "    .param .u32 p_vec4_count,").unwrap();
    writeln!(out, "    .param .u32 p_numel").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_nt, %r_nb, %r_idx, %r_stride, %r_v4, %r_n;"
    )
    .unwrap();
    writeln!(out, "    .reg .u64 %rd_a, %rd_b, %rd_off, %rd_pa, %rd_pb;").unwrap();
    writeln!(out, "    .reg .f32 %fa0, %fa1, %fa2, %fa3, %fb0, %fb1, %fb2, %fb3;").unwrap();
    writeln!(out, "    .reg .pred %p0;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_nt, %ntid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_nb, %nctaid.x;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_idx, %r_bid, %r_nt, %r_tid;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_stride, %r_nb, %r_nt;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_a, [p_a];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_b, [p_b];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_vec4_count];").unwrap();
    writeln!(out, "    ld.param.u32 %r_n, [p_numel];").unwrap();

    writeln!(out, "LOOP_V4:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_idx, %r_v4;").unwrap();
    writeln!(out, "    @%p0 bra TAIL_INIT;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_pa, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_pb, %rd_b, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd_pa];"
    )
    .unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd_pb];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    add.rn.f32 %fa{i}, %fa{i}, %fb{i};").unwrap();
    }
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_pa], {{%fa0, %fa1, %fa2, %fa3}};"
    )
    .unwrap();
    writeln!(out, "    add.u32 %r_idx, %r_idx, %r_stride;").unwrap();
    writeln!(out, "    bra LOOP_V4;").unwrap();

    writeln!(out, "TAIL_INIT:").unwrap();
    writeln!(out, "    shl.b32 %r_v4, %r_v4, 2;").unwrap();
    writeln!(out, "    mad.lo.u32 %r_idx, %r_bid, %r_nt, %r_tid;").unwrap();
    writeln!(out, "    add.u32 %r_idx, %r_idx, %r_v4;").unwrap();
    writeln!(out, "LOOP_TAIL:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_idx, %r_n;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_idx, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_pa, %rd_a, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_pb, %rd_b, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fa0, [%rd_pa];").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fb0, [%rd_pb];").unwrap();
    writeln!(out, "    add.rn.f32 %fa0, %fa0, %fb0;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_pa], %fa0;").unwrap();
    writeln!(out, "    add.u32 %r_idx, %r_idx, %r_stride;").unwrap();
    writeln!(out, "    bra LOOP_TAIL;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `AddInplaceKernel` (`a[i] += b[i]`).
#[derive(Debug, Clone)]
pub struct AddInplaceKernel {
    kernel: PtxKernel,
    target: TargetArch,
    sm_count: u32,
}

impl AddInplaceKernel {
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_add_inplace_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(ADD_INPLACE_NAME)?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        Ok(Self {
            kernel,
            target,
            sm_count,
        })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, TRANSFORMER_HELPER_THREADS, self.jit_stats(), 0)
    }

    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        a: BufferSlice,
        b: BufferSlice,
        numel: u32,
    ) -> Result<()> {
        if numel == 0 {
            return Ok(());
        }
        let mut p_a = arena.device_ptr(a)?;
        let mut p_b = arena.device_ptr(b)?;
        let aligned16 = ((p_a | p_b) & 0xF) == 0;
        let mut vec4_count = if aligned16 { numel / 4 } else { 0 };
        let mut n = numel;

        let mut params: [*mut c_void; 4] = [
            &mut p_a as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut vec4_count as *mut u32 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
        ];
        let work = vec4_count.max(numel - vec4_count * 4).max(1);
        let grid_x = work
            .div_ceil(TRANSFORMER_HELPER_THREADS)
            .min(self.sm_count * 32)
            .max(1);
        unsafe {
            self.kernel.launch(
                stream,
                [grid_x, 1, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 8. SparseCrossEntropyFwdBwdKernel
// ============================================================================

/// Emit PTX for [`SparseCrossEntropyFwdBwdKernel`]:
/// - Pass 1: online `(max_v, sum_exp)` across `V` via warp shuffle + `64 B` SMEM; thread 0
///   accumulates `(ln(sum_exp) - (target_logit - max_v)) * inv_total_tokens` into `loss_out`.
/// - Pass 2: writes `d_logits = (softmax(logits) - one_hot(target)) * inv_total_tokens` **IN-PLACE**
///   back into `logits` (zero extra `[T, V]` buffer!).
pub fn emit_sparse_ce_fwd_bwd_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(5120);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {SPARSE_CE_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_logits,").unwrap();
    writeln!(out, "    .param .u64 p_targets,").unwrap();
    writeln!(out, "    .param .u64 p_loss_out,").unwrap();
    writeln!(out, "    .param .u32 p_vocab,").unwrap();
    writeln!(out, "    .param .f32 p_inv_total,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[64];").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_lane, %r_warp, %r_shfl, %r_smem, %r_soff, %r_v, %r_v4, %r_c, %r_tgt, %r_use_v4, %r_col;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_row, %rd_tgt, %rd_loss, %rd_off, %rd_tmp, %rd_a;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %fv0, %fv1, %fv2, %fv3, %f_m, %f_l, %f_pm, %f_pl, %f_mhi, %f_mlo, %f_lhi, %f_llo, %f_diff, %f_sc, %f_tlogit, %f_inv_tot, %f_scale, %f_sub;"
    )
    .unwrap();
    writeln!(out, "    .reg .pred %p0, %p_mge, %p_meq, %p_red;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_row, [p_logits];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tgt, [p_targets];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_loss, [p_loss_out];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v, [p_vocab];").unwrap();
    writeln!(out, "    ld.param.f32 %f_inv_tot, [p_inv_total];").unwrap();
    writeln!(out, "    ld.param.u32 %r_use_v4, [p_use_v4];").unwrap();

    // Row pointer (64-bit safe) and target token index
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_v, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bid;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_off, %rd_tmp;").unwrap();
    writeln!(out, "    add.u64 %rd_row, %rd_row, %rd_off;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_tgt, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.u32 %r_tgt, [%rd_a];").unwrap();

    // Thread 0 fetches original target logit BEFORE Pass 2 overwrites logits in-place
    writeln!(out, "    mov.f32 %f_tlogit, 0f00000000;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @!%p0 bra SKIP_TLOGIT;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tgt, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_row, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %f_tlogit, [%rd_a];").unwrap();
    writeln!(out, "SKIP_TLOGIT:").unwrap();

    // Pass 1: Online (m, l) across vocab
    writeln!(out, "    mov.f32 %f_m, 0fFF800000;").unwrap();
    writeln!(out, "    mov.f32 %f_l, 0f00000000;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_use_v4, 0;").unwrap();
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
    // Vectorized block-max check: rescale %f_l ONLY when v4 max exceeds current %f_m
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
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra P1_V4_LOOP;").unwrap();

    writeln!(out, "P1_SCALAR:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "P1_S_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_v;").unwrap();
    writeln!(out, "    @%p0 bra REDUCE_ML;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_row, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv0, [%rd_a];").unwrap();
    emit_online_merge(&mut out, "%f_m", "%f_l", "%fv0", "0f3F800000");
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra P1_S_LOOP;").unwrap();

    // CTA-wide online (m, l) reduction + broadcast
    writeln!(out, "REDUCE_ML:").unwrap();
    emit_cta_online_ml_broadcast(&mut out, "%f_m", "%f_l", "CE");

    // Thread 0 accumulates loss = (ln(l) - (tlogit - m)) * inv_total_tokens
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @!%p0 bra PASS2;").unwrap();
    writeln!(out, "    lg2.approx.f32 %f_sc, %f_l;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_sc, %f_sc, 0f3F317218;").unwrap(); // * ln(2)
    writeln!(out, "    sub.rn.f32 %f_diff, %f_tlogit, %f_m;").unwrap();
    writeln!(out, "    sub.rn.f32 %f_sc, %f_sc, %f_diff;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_sc, %f_sc, %f_inv_tot;").unwrap();
    writeln!(out, "    red.global.add.f32 [%rd_loss], %f_sc;").unwrap();

    // Pass 2: In-place d_logits = exp(logit - m) * (inv_total / l), then thread 0 subtracts
    // inv_total once from logits[tgt] after CTA barrier (zero branch/compare in 32K loop!)
    writeln!(out, "PASS2:").unwrap();
    writeln!(out, "    div.rn.f32 %f_scale, %f_inv_tot, %f_l;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_use_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra P2_SCALAR;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "P2_V4_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_v4;").unwrap();
    writeln!(out, "    @%p0 bra P2_TGT_FIX;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_row, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.v4.f32 {{%fv0, %fv1, %fv2, %fv3}}, [%rd_a];"
    )
    .unwrap();
    for i in 0..4 {
        writeln!(out, "    sub.rn.f32 %f_diff, %fv{i}, %f_m;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_diff, %f_diff, 0f3FB8AA3B;").unwrap();
        writeln!(out, "    ex2.approx.f32 %f_sc, %f_diff;").unwrap();
        writeln!(out, "    mul.rn.f32 %fv{i}, %f_sc, %f_scale;").unwrap();
    }
    writeln!(
        out,
        "    st.global.v4.f32 [%rd_a], {{%fv0, %fv1, %fv2, %fv3}};"
    )
    .unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra P2_V4_LOOP;").unwrap();

    writeln!(out, "P2_SCALAR:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "P2_S_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_v;").unwrap();
    writeln!(out, "    @%p0 bra P2_TGT_FIX;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_row, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv0, [%rd_a];").unwrap();
    writeln!(out, "    sub.rn.f32 %f_diff, %fv0, %f_m;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_diff, %f_diff, 0f3FB8AA3B;").unwrap();
    writeln!(out, "    ex2.approx.f32 %f_sc, %f_diff;").unwrap();
    writeln!(out, "    mul.rn.f32 %fv0, %f_sc, %f_scale;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fv0;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra P2_S_LOOP;").unwrap();

    writeln!(out, "P2_TGT_FIX:").unwrap();
    writeln!(out, "    membar.cta;").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_tid, 0;").unwrap();
    writeln!(out, "    @!%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tgt, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_row, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv0, [%rd_a];").unwrap();
    writeln!(out, "    sub.rn.f32 %fv0, %fv0, %f_inv_tot;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fv0;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Compiled `SparseCrossEntropyFwdBwdKernel` writing `d_logits` in-place into `logits`.
#[derive(Debug, Clone)]
pub struct SparseCrossEntropyFwdBwdKernel {
    kernel: PtxKernel,
    target: TargetArch,
}

impl SparseCrossEntropyFwdBwdKernel {
    pub const SMEM_BYTES: u32 = 64;

    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_sparse_ce_fwd_bwd_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(SPARSE_CE_NAME)?;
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
            TRANSFORMER_HELPER_THREADS,
            self.jit_stats(),
            Self::SMEM_BYTES,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        logits: BufferSlice,
        targets: BufferSlice,
        loss_out: BufferSlice,
        chunk_tokens: u32,
        vocab_size: u32,
        inv_total_tokens: f32,
    ) -> Result<()> {
        if chunk_tokens == 0 || vocab_size == 0 {
            return Ok(());
        }
        let mut p_logits = arena.device_ptr(logits)?;
        let mut p_targets = arena.device_ptr(targets)?;
        let mut p_loss = arena.device_ptr(loss_out)?;
        let mut v = vocab_size;
        let mut inv_tot = inv_total_tokens;
        let mut use_v4: u32 = u32::from(vocab_size.is_multiple_of(4) && (p_logits & 0xF) == 0);

        let mut params: [*mut c_void; 6] = [
            &mut p_logits as *mut u64 as *mut c_void,
            &mut p_targets as *mut u64 as *mut c_void,
            &mut p_loss as *mut u64 as *mut c_void,
            &mut v as *mut u32 as *mut c_void,
            &mut inv_tot as *mut f32 as *mut c_void,
            &mut use_v4 as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.kernel.launch(
                stream,
                [chunk_tokens, 1, 1],
                [TRANSFORMER_HELPER_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// Transformer Configuration & Statistics Types
// ============================================================================

/// Activation rematerialization / checkpointing policy for [`Transformer4BitEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RematPolicy {
    /// Save all layer activations including `x_norm1`, `x_norm2`, and `swiglu` (literally zero
    /// recompute in backward — maximum training speed).
    None,
    /// Save `inv_rms1`, `qkv`, `attn_o`, `attn_lse`, `x_mid`, `inv_rms2`, and `gate_up` per layer,
    /// discarding `x_norm1`, `x_norm2`, and `swiglu` (~31% less saved activation VRAM, zero
    /// GEMM/Attention recompute; recomputes only cheap 1-pass elementwise/norm ops in backward).
    CheapRemat,
    /// Save `CheapRemat` activations on every `k`-th layer (`layer_idx % k == 0`) and fully
    /// checkpoint the remaining layers (`k >= 1`; `k == 1` equals [`RematPolicy::CheapRemat`]).
    EveryK(usize),
    /// Full layer checkpointing: save only layer inputs `x_in` in Region 2 and recompute each
    /// layer into Region 3 during backward (minimum VRAM).
    Full,
    /// Automatically select the fastest policy (`None` -> `CheapRemat` -> `EveryK(2..=L)` ->
    /// `Full`, and also sizing `lm_head_chunk_tokens` up to `T` when budget allows) whose upfront
    /// [`ThreeRegionArena`] footprint fits strictly within `budget_bytes`.
    AutoBudget { budget_bytes: usize },
}

impl RematPolicy {
    /// Returns whether layer `layer_idx` saves its `LayerWorkBuffers` in Region 2 under a
    /// concrete (non-`AutoBudget`) policy.
    #[inline]
    pub fn saves_layer_work(self, layer_idx: usize) -> bool {
        match self {
            RematPolicy::None | RematPolicy::CheapRemat => true,
            RematPolicy::EveryK(k) => k > 0 && layer_idx.is_multiple_of(k),
            RematPolicy::Full => false,
            RematPolicy::AutoBudget { .. } => false,
        }
    }

    /// Returns whether saved layers also store `x_norm1`, `x_norm2`, and `swiglu` (zero recompute).
    #[inline]
    pub const fn saves_cheap_acts(self) -> bool {
        matches!(self, RematPolicy::None)
    }

    /// Short human-readable label for benchmark tables.
    pub fn label(self) -> String {
        match self {
            RematPolicy::None => "none".into(),
            RematPolicy::CheapRemat => "cheap".into(),
            RematPolicy::EveryK(k) => format!("ev{k}"),
            RematPolicy::Full => "full".into(),
            RematPolicy::AutoBudget { budget_bytes } => {
                format!("auto({:.1}G)", budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
            }
        }
    }
}

/// Architectural and execution configuration for [`Transformer4BitEngine`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transformer4BitConfig {
    pub vocab_size: usize,
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_ffn: usize,
    pub q4_group_size: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    /// Legacy boolean checkpointing flag (kept 100% backward-compatible).
    /// When `remat_policy` is `None`, `true` maps to [`RematPolicy::Full`] and `false` maps to
    /// [`RematPolicy::None`].
    pub checkpoint_layers: bool,
    /// Optional explicit rematerialization policy overriding `checkpoint_layers`.
    pub remat_policy: Option<RematPolicy>,
    /// When `true`, eliminates the entire Region 1 FP32 weight-gradient buffer (`R1_grad = 0`)
    /// by consuming each parameter's `dW` / `d_gamma` inline via `AdamW` immediately after it is
    /// computed (strictly after pre-update weights are no longer needed for `dX`), using a
    /// phase-disjoint Region 3 transient scratchpad overlay.
    pub streaming_optimizer: bool,
    /// When `true`, fuses `EpilogueKind::CastF16` into the `gate_up` projection GEMM and stores
    /// saved `gate_up [T, 2*F]` activations in IEEE 754 `F16` (2 B/elem instead of 4 B/elem),
    /// halving `gate_up` VRAM in both Region 2 and Region 3 `ckpt_work` while computing SwiGLU
    /// forward/backward in FP32 via [`SwiGluFwdF16Kernel`] / [`SwiGluBwdF16Kernel`].
    pub f16_gate_up: bool,
    /// When `true`, stores residual stream buffers (`layer_x_in[0..L]`, `x_mid`, `x_final_in`) in
    /// IEEE 754 `F16` (2 B/elem instead of 4 B/elem) while keeping all residual additions,
    /// RMSNorm outputs (`x_norm1`/`x_norm2`), `inv_rms`, and gradients (`d_x`, `d_branch`,
    /// `d_gamma`) in pure FP32 via [`EmbeddingFwdF16Kernel`], [`RmsNormFwdInvF16Kernel`],
    /// [`ResidualRmsNormFwdInvF16Kernel`], and [`RmsNormBwdF16Kernel`].
    pub f16_residual: bool,
    /// Optimizer state format and placement (defaults to [`OptimizerKind::AdamWFp32`]).
    pub optimizer_kind: OptimizerKind,
    /// When `true`, stores `w_emb` in canonical planar `Q4Block` instead of FP32.
    pub q4_embeddings: bool,
    /// When `true`, ties `w_emb` and `w_lm` to a single shared `Q4Block [V, D]` parameter
    /// (requires `q4_embeddings = true`).
    pub tie_embeddings: bool,
    /// Optional host DDR4 RAM budget cap (bytes) enforced before allocating CPU-offloaded
    /// optimizer states (`AdamW8BitCpuOffload` / `AdamW4BitCpuOffload`).
    pub max_host_ram_bytes: Option<usize>,
    /// Optional NoPE (No Positional Embedding) layer interval (e.g., `Some(4)` for SmolLM3-3B
    /// where every 4th layer `3, 7, 11, ...` skips RoPE). `None` applies RoPE to every layer.
    pub no_rope_layer_interval: Option<usize>,
    /// Optional vocab row-tile size for Region 3 `dw_lm` in streaming mode (`0` = untiled full
    /// `[V, D]`). Setting e.g. `32_768` on `V=128,256, D=2048` shrinks Region 3 `dw_lm` from
    /// `1,002 MiB` to `256 MiB` (`-746 MiB` VRAM).
    pub lm_head_vocab_tile: usize,
    pub lm_head_chunk_tokens: usize,
    pub num_slots: usize,
    pub arch: TargetArch,
    /// When `true`, allocates a true zero-optimizer inference engine (`R1_grad = 0`, `R1_opt = 0`,
    /// `host_opt = 0`, minimal ping-pong `R2`, compact forward/decode `R3`, and skips compiling
    /// backward and optimizer PTX kernels). Training methods return an error in this mode.
    pub inference_only: bool,
    /// When `true`, skips CPU RNG + Q4 weight initialization in [`Transformer4BitEngine::new`]
    /// (for fast engine reconstruction immediately followed by [`Transformer4BitEngine::import_raw_weights`]
    /// or [`Transformer4BitEngine::load_weights`]).
    pub skip_weight_init: bool,
    /// When `true`, enables per-head QK-RMSNorm (`q_norm` and `k_norm` of shape `[head_dim]` F32)
    /// applied to Q and K projections immediately after `w_qkv` and before RoPE / attention
    /// (e.g., Qwen3 architecture).
    pub qk_norm: bool,
}

impl Transformer4BitConfig {
    /// Standard 134.1M-parameter 4-bit Transformer preset (`L=12, D=768, H=12, D_head=64,
    /// D_ffn=2048, V=32000, g=32`).
    pub fn preset_100m(
        batch_size: usize,
        seq_len: usize,
        checkpoint_layers: bool,
        arch: TargetArch,
    ) -> Self {
        Self {
            vocab_size: 32_000,
            n_layers: 12,
            d_model: 768,
            n_heads: 12,
            n_kv_heads: 12,
            head_dim: 64,
            d_ffn: 2048,
            q4_group_size: 32,
            batch_size,
            seq_len,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
            checkpoint_layers,
            remat_policy: None,
            streaming_optimizer: false,
            f16_gate_up: true,
            f16_residual: true,
            optimizer_kind: OptimizerKind::AdamWFp32,
            q4_embeddings: false,
            tie_embeddings: false,
            max_host_ram_bytes: None,
            no_rope_layer_interval: None,
            lm_head_vocab_tile: 0,
            lm_head_chunk_tokens: 2048,
            num_slots: 1,
            arch,
            inference_only: false,
            skip_weight_init: false,
            qk_norm: false,
        }
    }

    /// Official `HuggingFaceTB/SmolLM3-3B-Base` architecture preset (`3.08B` unique params:
    /// `36L, D=2048, F=11008, 16Q/4KV GQA, head_dim=128, V=128256, tie_embeddings=true,
    /// no_rope_layer_interval=Some(4), rope_theta=5e6, rms_eps=1e-6`), configured for 8 GiB VRAM
    /// (`Q4Block g=32` matching lossless GGUF `Q4_0`, `AdamW4Bit`, `lm_head_vocab_tile=32768`,
    /// `Full` remat, streaming).
    pub fn preset_smollm3_3b(batch_size: usize, seq_len: usize, arch: TargetArch) -> Self {
        Self {
            vocab_size: 128_256,
            n_layers: 36,
            d_model: 2048,
            n_heads: 16,
            n_kv_heads: 4,
            head_dim: 128,
            d_ffn: 11_008,
            q4_group_size: 32,
            batch_size,
            seq_len,
            rope_theta: 5_000_000.0,
            rms_eps: 1e-6,
            checkpoint_layers: true,
            remat_policy: Some(RematPolicy::Full),
            streaming_optimizer: true,
            f16_gate_up: true,
            f16_residual: true,
            optimizer_kind: OptimizerKind::AdamW4Bit,
            q4_embeddings: true,
            tie_embeddings: true,
            max_host_ram_bytes: None,
            no_rope_layer_interval: Some(4),
            lm_head_vocab_tile: 32_768,
            lm_head_chunk_tokens: 256.min(batch_size * seq_len).max(1),
            num_slots: 1,
            arch,
            inference_only: false,
            skip_weight_init: false,
            qk_norm: false,
        }
    }

    /// Standard 134.1M-parameter 4-bit Transformer preset with an explicit [`RematPolicy`].
    pub fn preset_100m_with_policy(
        batch_size: usize,
        seq_len: usize,
        policy: RematPolicy,
        arch: TargetArch,
    ) -> Self {
        let mut cfg = Self::preset_100m(
            batch_size,
            seq_len,
            matches!(policy, RematPolicy::Full),
            arch,
        );
        cfg.remat_policy = Some(policy);
        cfg
    }

    /// Enables or disables the zero-grad-buffer inline streaming optimizer.
    #[inline]
    pub const fn with_streaming_optimizer(mut self, enabled: bool) -> Self {
        self.streaming_optimizer = enabled;
        self
    }

    /// Enables or disables fused F16 compression for saved `gate_up` activations.
    #[inline]
    pub const fn with_f16_gate_up(mut self, enabled: bool) -> Self {
        self.f16_gate_up = enabled;
        self
    }

    /// Enables or disables fused F16 storage for residual stream buffers (`layer_x_in`, `x_mid`,
    /// `x_final_in`).
    #[inline]
    pub const fn with_f16_residual(mut self, enabled: bool) -> Self {
        self.f16_residual = enabled;
        self
    }

    /// Selects the optimizer state format / placement ([`OptimizerKind`]).
    #[inline]
    pub const fn with_optimizer_kind(mut self, kind: OptimizerKind) -> Self {
        self.optimizer_kind = kind;
        self
    }

    /// Enables or disables planar `Q4Block` storage for `w_emb`.
    #[inline]
    pub const fn with_q4_embeddings(mut self, enabled: bool) -> Self {
        self.q4_embeddings = enabled;
        self
    }

    /// Enables or disables weight tying between `w_emb` and `w_lm` (also sets `q4_embeddings = true`
    /// when `enabled == true`).
    #[inline]
    pub const fn with_tie_embeddings(mut self, enabled: bool) -> Self {
        self.tie_embeddings = enabled;
        if enabled {
            self.q4_embeddings = true;
        }
        self
    }

    /// Sets an optional host DDR4 RAM ceiling (bytes) for CPU-offloaded optimizer modes.
    #[inline]
    pub const fn with_max_host_ram_bytes(mut self, max_bytes: Option<usize>) -> Self {
        self.max_host_ram_bytes = max_bytes;
        self
    }

    /// Sets the optional NoPE (No Positional Embedding) layer interval (`Some(4)` for SmolLM3).
    #[inline]
    pub const fn with_no_rope_layer_interval(mut self, interval: Option<usize>) -> Self {
        self.no_rope_layer_interval = interval;
        self
    }

    /// Sets the Region 3 vocab row-tile size for `dw_lm` in streaming mode (`0` = untiled).
    #[inline]
    pub const fn with_lm_head_vocab_tile(mut self, tile_rows: usize) -> Self {
        self.lm_head_vocab_tile = tile_rows;
        self
    }

    /// Enables or disables true zero-optimizer inference-only mode.
    #[inline]
    pub const fn with_inference_only(mut self, enabled: bool) -> Self {
        self.inference_only = enabled;
        self
    }

    /// Enables or disables skipping CPU RNG + Q4 weight initialization during engine construction.
    #[inline]
    pub const fn with_skip_weight_init(mut self, enabled: bool) -> Self {
        self.skip_weight_init = enabled;
        self
    }

    /// Enables or disables per-head QK-RMSNorm (Qwen3-style `q_norm` / `k_norm`).
    #[inline]
    pub const fn with_qk_norm(mut self, enabled: bool) -> Self {
        self.qk_norm = enabled;
        self
    }

    /// Returns `true` if layer `layer_idx` skips RoPE (NoPE layer).
    #[inline]
    pub const fn is_nope_layer(&self, layer_idx: usize) -> bool {
        match self.no_rope_layer_interval {
            Some(k) if k > 0 => (layer_idx + 1).is_multiple_of(k),
            _ => false,
        }
    }

    /// Effective vocab row-tile size (`Some(tile)` when tiling is active, `None` when untiled).
    #[inline]
    pub const fn effective_lm_head_vocab_tile(&self) -> Option<usize> {
        if !self.inference_only
            && self.streaming_optimizer
            && self.lm_head_vocab_tile > 0
            && self.lm_head_vocab_tile < self.vocab_size
        {
            Some(self.lm_head_vocab_tile)
        } else {
            None
        }
    }

    /// Returns the requested [`RematPolicy`], falling back to `checkpoint_layers` when
    /// `remat_policy` is `None`.
    #[inline]
    pub const fn requested_remat_policy(&self) -> RematPolicy {
        match self.remat_policy {
            Some(p) => p,
            None => {
                if self.checkpoint_layers {
                    RematPolicy::Full
                } else {
                    RematPolicy::None
                }
            }
        }
    }

    /// Validates all architectural invariants before allocation or compilation.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.n_layers == 0
            || self.d_model == 0
            || self.n_heads == 0
            || self.n_kv_heads == 0
            || self.d_ffn == 0
            || self.batch_size == 0
            || self.seq_len == 0
            || self.lm_head_chunk_tokens == 0
            || self.num_slots == 0
        {
            return Err(CodegenError::InvalidConfig(
                "all Transformer4BitConfig dimensions, chunk size, and num_slots must be > 0"
                    .into(),
            ));
        }
        match self.requested_remat_policy() {
            RematPolicy::EveryK(0) => {
                return Err(CodegenError::InvalidConfig(
                    "RematPolicy::EveryK stride must be >= 1".into(),
                ));
            }
            RematPolicy::AutoBudget { budget_bytes: 0 } => {
                return Err(CodegenError::InvalidConfig(
                    "RematPolicy::AutoBudget budget_bytes must be > 0".into(),
                ));
            }
            _ => {}
        }
        if self.head_dim != 64 && self.head_dim != 128 {
            return Err(CodegenError::InvalidConfig(format!(
                "FlashAttention requires head_dim 64 or 128, got {}",
                self.head_dim
            )));
        }
        if !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err(CodegenError::InvalidConfig(format!(
                "n_heads ({}) must be divisible by n_kv_heads ({})",
                self.n_heads, self.n_kv_heads
            )));
        }
        if self.q4_group_size < 2 || !self.q4_group_size.is_multiple_of(2) {
            return Err(CodegenError::InvalidConfig(format!(
                "q4_group_size ({}) must be >= 2 and even",
                self.q4_group_size
            )));
        }
        if !self.d_model.is_multiple_of(self.q4_group_size)
            || !self.d_q().is_multiple_of(self.q4_group_size)
            || !self.d_kv().is_multiple_of(self.q4_group_size)
            || !self.d_ffn.is_multiple_of(self.q4_group_size)
        {
            return Err(CodegenError::InvalidConfig(format!(
                "d_model ({}), d_q ({}), d_kv ({}), and d_ffn ({}) must all be divisible by q4_group_size ({})",
                self.d_model,
                self.d_q(),
                self.d_kv(),
                self.d_ffn,
                self.q4_group_size
            )));
        }
        if !self.inference_only
            && (self.optimizer_kind.is_8bit() || self.optimizer_kind.is_4bit())
            && (!self.q4_group_size.is_power_of_two() || self.q4_group_size > 128)
        {
            return Err(CodegenError::InvalidConfig(format!(
                "quantized optimizer {:?} requires power-of-two q4_group_size in 2..=128, got {}",
                self.optimizer_kind, self.q4_group_size
            )));
        }
        if self.tie_embeddings && !self.q4_embeddings {
            return Err(CodegenError::InvalidConfig(
                "tie_embeddings=true requires q4_embeddings=true (w_lm is stored in Q4Block)".into(),
            ));
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err(CodegenError::InvalidConfig(format!(
                "rms_eps ({}) must be finite and > 0",
                self.rms_eps
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(CodegenError::InvalidConfig(format!(
                "rope_theta ({}) must be finite and > 0",
                self.rope_theta
            )));
        }
        if let Some(0) = self.no_rope_layer_interval {
            return Err(CodegenError::InvalidConfig(
                "no_rope_layer_interval must be >= 1 when Some".into(),
            ));
        }
        if let Some(tile) = self.effective_lm_head_vocab_tile() {
            if !matches!(
                self.optimizer_kind,
                OptimizerKind::AdamW8Bit | OptimizerKind::AdamW4Bit
            ) {
                return Err(CodegenError::InvalidConfig(format!(
                    "lm_head_vocab_tile ({tile}) requires in-VRAM 8-bit or 4-bit quantized AdamW, got {:?}",
                    self.optimizer_kind
                )));
            }
            if !self.q4_embeddings {
                return Err(CodegenError::InvalidConfig(format!(
                    "lm_head_vocab_tile ({tile}) requires q4_embeddings=true"
                )));
            }
            let block_align = if self.optimizer_kind.is_8bit() {
                ADAMW_8BIT_BLOCK_SIZE
            } else {
                ADAMW_4BIT_BLOCK_SIZE
            };
            let tile_elems = tile * self.d_model;
            if !tile_elems.is_multiple_of(self.q4_group_size)
                || !tile_elems.is_multiple_of(block_align)
            {
                return Err(CodegenError::InvalidConfig(format!(
                    "lm_head_vocab_tile * d_model ({tile_elems}) must be divisible by q4_group_size ({}) and optimizer block_size ({block_align})",
                    self.q4_group_size
                )));
            }
        }
        Ok(())
    }

    /// Query projection width `n_heads * head_dim` (may differ from `d_model`, e.g., Qwen3-4B).
    #[inline]
    pub const fn d_q(&self) -> usize {
        self.n_heads * self.head_dim
    }

    #[inline]
    pub const fn d_kv(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Fused QKV output feature width `D_q + 2 * D_kv`.
    #[inline]
    pub const fn d_qkv(&self) -> usize {
        self.d_q() + 2 * self.d_kv()
    }

    #[inline]
    pub const fn num_tokens(&self) -> usize {
        self.batch_size * self.seq_len
    }

    /// Returns `(total_params, q4_params, f32_params)`.
    pub fn param_count(&self) -> (usize, usize, usize) {
        let d_q = self.d_q();
        let d_kv = self.d_kv();
        let per_layer_q4 = 2 * d_q * self.d_model
            + 2 * d_kv * self.d_model
            + 3 * self.d_ffn * self.d_model;
        let emb_params = self.vocab_size * self.d_model;
        let qk_norm_params = if self.qk_norm {
            self.n_layers * 2 * self.head_dim
        } else {
            0
        };
        let norm_params = (2 * self.n_layers + 1) * self.d_model + qk_norm_params;
        let (q4_params, f32_params) = if self.tie_embeddings {
            // Single shared Q4 [V, D] matrix for both w_emb and w_lm.
            (self.n_layers * per_layer_q4 + emb_params, norm_params)
        } else if self.q4_embeddings {
            // Untied Q4 w_emb + Q4 w_lm.
            (self.n_layers * per_layer_q4 + 2 * emb_params, norm_params)
        } else {
            // Untied FP32 w_emb + Q4 w_lm.
            (
                self.n_layers * per_layer_q4 + emb_params,
                emb_params + norm_params,
            )
        };
        (q4_params + f32_params, q4_params, f32_params)
    }

    /// Exact forward + backward mathematical model FLOPs per training step:
    /// `6 * T * linear_params` for all linear projections (`fwd + dX + dW`) plus causal
    /// FlashAttention FLOPs `n_layers * B * H_q * N^2 * D * (2 fwd + 5 bwd)`.
    pub fn estimated_flops_per_step(&self) -> f64 {
        let d_q = self.d_q();
        let d_kv = self.d_kv();
        let per_layer_q4 = 2 * d_q * self.d_model
            + 2 * d_kv * self.d_model
            + 3 * self.d_ffn * self.d_model;
        let linear_params = self.n_layers * per_layer_q4 + self.vocab_size * self.d_model;
        let t = self.num_tokens() as f64;
        let gemm_flops = 6.0 * t * (linear_params as f64);
        let n = self.seq_len as f64;
        let attn_flops = (self.n_layers as f64)
            * (self.batch_size as f64)
            * (self.n_heads as f64)
            * n
            * n
            * (self.head_dim as f64)
            * 7.0;
        gemm_flops + attn_flops
    }
}

/// Exact VRAM footprint breakdown of the single upfront [`ThreeRegionArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransformerVramStats {
    pub region1_weights_bytes: usize,
    pub region1_grad_bytes: usize,
    pub region1_opt_bytes: usize,
    pub region2_saved_bytes: usize,
    pub region3_transient_bytes: usize,
    pub total_vram_bytes: usize,
}

/// Combined GPU VRAM + Host DDR4 RAM footprint breakdown for [`Transformer4BitEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransformerMemoryStats {
    pub vram: TransformerVramStats,
    /// Total host RAM bytes backing CPU-offloaded optimizer states (`0` for all-in-VRAM modes).
    pub host_opt_bytes: usize,
    /// Total page-locked host staging bytes (`PinnedBufferPool` double-buffering) for offload.
    pub host_staging_bytes: usize,
    /// Total host bytes (`host_opt_bytes + host_staging_bytes`).
    pub total_host_bytes: usize,
}

/// GPU hardware timing breakdown returned by [`Transformer4BitEngine::train_step_profiled`].
#[derive(Debug, Clone, Copy, Default)]
pub struct StepProfile {
    pub loss: f32,
    pub total_ms: f32,
    pub fwd_gemm_ms: f32,
    pub fwd_attn_ms: f32,
    pub lm_head_ce_ms: f32,
    pub bwd_attn_ms: f32,
    pub bwd_dx_ms: f32,
    pub bwd_dw_ms: f32,
    pub norms_swiglu_ms: f32,
    pub optimizer_ms: f32,
}

/// Compiled JIT & occupancy resource statistics for a kernel owned by [`Transformer4BitEngine`].
#[derive(Debug, Clone)]
pub struct TransformerKernelStat {
    pub name: &'static str,
    pub jit_stats: JitStats,
    pub occupancy: Option<OccupancyInfo>,
    pub threads_per_block: u32,
    pub smem_bytes: u32,
}

/// Output of [`Transformer4BitEngine::train_step_weighted`] and
/// [`Transformer4BitEngine::accumulate_microbatch`].
#[derive(Debug, Clone)]
pub struct WeightedStepResult {
    /// Accumulated weighted scalar loss `sum_{t valid} (-w_t * logp_t)`.
    pub loss: f32,
    /// Per-token exact `log_softmax(z_t)[target_t]` (`0.0` for [`IGNORE_TARGET_ID`]), length `T`.
    pub logprobs: Vec<f32>,
    /// Per-token exact Shannon entropy `-sum_v p_v * ln(p_v)` (`0.0` for [`IGNORE_TARGET_ID`]), length `T`.
    pub entropies: Vec<f32>,
    /// Count of non-ignored target tokens (`target_id != IGNORE_TARGET_ID`).
    pub valid_tokens: usize,
}

/// Output of [`Transformer4BitEngine::eval_token_logprobs`].
#[derive(Debug, Clone)]
pub struct EvalLogprobsResult {
    /// Mean negative log-likelihood across valid targets (`0.0` if `valid_tokens == 0`).
    pub mean_loss: f32,
    /// Per-token exact `log_softmax(z_t)[target_t]` (`0.0` for [`IGNORE_TARGET_ID`]), length `T`.
    pub logprobs: Vec<f32>,
    /// Per-token exact Shannon entropy `-sum_v p_v * ln(p_v)` (`0.0` for [`IGNORE_TARGET_ID`]), length `T`.
    pub entropies: Vec<f32>,
    /// Count of non-ignored target tokens (`target_id != IGNORE_TARGET_ID`).
    pub valid_tokens: usize,
}

/// Summary returned by [`Transformer4BitEngine::apply_accumulated_grads`].
#[derive(Debug, Clone, Copy)]
pub struct ApplyGradsResult {
    /// Exact FP64 global L2 norm of accumulated gradients BEFORE `grad_scale` and clipping.
    pub raw_grad_norm: f64,
    /// Global L2 norm AFTER `grad_scale` (before clipping).
    pub scaled_grad_norm: f64,
    /// Final scale multiplier applied to uploaded gradients (`grad_scale * clip_factor`).
    pub effective_scale: f32,
    /// Whether global norm clipping reduced the gradient scale.
    pub clipped: bool,
    /// Number of microbatches accumulated prior to this step.
    pub microbatches: usize,
}

/// Sampling and KV-cache configuration for [`Transformer4BitEngine::generate_batch`].
#[derive(Debug, Clone)]
pub struct GenerateConfig {
    /// Maximum number of newly generated tokens per sequence.
    pub max_new_tokens: usize,
    /// Sampling temperature (`<= 0.0` means greedy argmax).
    pub temperature: f32,
    /// Top-k cutoff (`0` disables top-k filtering).
    pub top_k: usize,
    /// Nucleus top-p threshold in `(0.0, 1.0]` (`>= 1.0` disables top-p filtering).
    pub top_p: f32,
    /// Repetition penalty (`1.0` disables; `> 1.0` penalizes previously seen tokens).
    pub repetition_penalty: f32,
    /// Token IDs that terminate generation for a sequence once emitted.
    pub stop_token_ids: Vec<u32>,
    /// Deterministic PRNG seed for sampling.
    pub seed: u64,
    /// Optional explicit KV-cache sequence capacity (`0` = auto `max_prompt_len + max_new_tokens`).
    pub max_kv_len: usize,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            temperature: 0.8,
            top_k: 50,
            top_p: 0.95,
            repetition_penalty: 1.0,
            stop_token_ids: Vec::new(),
            seed: 42,
            max_kv_len: 0,
        }
    }
}

/// Output of [`Transformer4BitEngine::generate_batch`].
#[derive(Debug, Clone)]
pub struct GenerateBatchResult {
    /// Newly generated token IDs for each prompt (excluding the prompt itself).
    pub sequences: Vec<Vec<u32>>,
    /// Exact raw-logit (`T = 1.0`) `log_softmax(z_t)[tok]` for each generated token, matching
    /// [`Transformer4BitEngine::eval_token_logprobs`].
    pub token_logprobs: Vec<Vec<f32>>,
    /// Whether each sequence halted upon generating a token in `stop_token_ids`.
    pub stopped_by_eos: Vec<bool>,
    /// Bytes allocated for the ephemeral FP16 KV-cache arena (freed before returning).
    pub kv_cache_bytes: usize,
}

// ============================================================================
// Internal Static Buffer Descriptors (Region 1 / Region 2 / Region 3)
// ============================================================================

#[inline]
fn align_up_256(v: usize) -> usize {
    (v + (DEFAULT_ALIGN - 1)) & !(DEFAULT_ALIGN - 1)
}

/// Helper cursor for static 256B-aligned sub-allocation within a region.
struct BumpPlanner {
    cursor: usize,
}

impl BumpPlanner {
    fn new() -> Self {
        Self { cursor: 0 }
    }

    fn alloc(&mut self, bytes: usize) -> (usize, usize) {
        let off = align_up_256(self.cursor);
        self.cursor = off + bytes;
        (off, bytes)
    }

    fn total_aligned(&self) -> usize {
        align_up_256(self.cursor)
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ParamBuffers {
    pub(crate) w: BufferSlice,
    /// Persistent Region 1 FP32 gradient buffer (`Some` when `streaming_optimizer == false`,
    /// `None` when `streaming_optimizer == true` since gradients are consumed inline from R3).
    pub(crate) grad: Option<BufferSlice>,
    pub(crate) m: BufferSlice,
    pub(crate) v: BufferSlice,
    pub(crate) numel: usize,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) param_id: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct LayerParams {
    pub(crate) gamma1: ParamBuffers,
    /// Fused QKV weight `[D_q + 2*D_kv, D]` (rows: `[W_q; W_k; W_v]`).
    pub(crate) w_qkv: ParamBuffers,
    /// Optional per-head Q RMSNorm weight `[head_dim]` F32 (`Some` when `qk_norm == true`).
    pub(crate) q_norm: Option<ParamBuffers>,
    /// Optional per-head K RMSNorm weight `[head_dim]` F32 (`Some` when `qk_norm == true`).
    pub(crate) k_norm: Option<ParamBuffers>,
    /// Output projection weight `[D, D_q]`.
    pub(crate) w_o: ParamBuffers,
    pub(crate) gamma2: ParamBuffers,
    /// Fused Gate+Up weight `[2*F, D]` (rows: `[W_gate; W_up]`).
    pub(crate) w_gate_up: ParamBuffers,
    pub(crate) w_down: ParamBuffers,
}

#[derive(Debug, Clone, Copy)]
struct LayerWorkBuffers {
    inv_rms1: BufferSlice,
    /// Optional saved normalized input `x_norm1 [T, D]` (`Some` under [`RematPolicy::None`]).
    x_norm1: Option<BufferSlice>,
    /// Packed QKV activations `[T, D_q + 2*D_kv]`.
    qkv: BufferSlice,
    attn_o: BufferSlice,
    attn_lse: BufferSlice,
    x_mid: BufferSlice,
    inv_rms2: BufferSlice,
    /// Optional saved normalized mid activation `x_norm2 [T, D]` (`Some` under [`RematPolicy::None`]).
    x_norm2: Option<BufferSlice>,
    /// Interleaved-row Gate+Up activations `[T, 2*F]`.
    gate_up: BufferSlice,
    /// Optional saved SwiGLU output `[T, F]` (`Some` under [`RematPolicy::None`]).
    swiglu: Option<BufferSlice>,
}

/// Relative byte ranges inside a single Region 2 saved-activation slot.
#[derive(Debug, Clone)]
struct SlotOffsets {
    token_ids: (usize, usize),
    target_ids: (usize, usize),
    layer_x_in: Vec<(usize, usize)>,
    /// Optional second ping-pong residual buffer used in `inference_only` mode (replaces `L+1`
    /// saved `layer_x_in` + `x_mid` allocations with 2 compact ping-pong residual buffers).
    x_alt: Option<(usize, usize)>,
    /// Per-layer saved work offsets (`Some` if saved in Region 2, `None` if recomputed via `ckpt_work`).
    layer_work: Vec<Option<LayerWorkOffsets>>,
    x_final_in: (usize, usize),
    inv_rms_final: (usize, usize),
}

#[derive(Debug, Clone, Copy)]
struct LayerWorkOffsets {
    inv_rms1: (usize, usize),
    x_norm1: Option<(usize, usize)>,
    qkv: (usize, usize),
    attn_o: (usize, usize),
    attn_lse: (usize, usize),
    x_mid: (usize, usize),
    inv_rms2: (usize, usize),
    x_norm2: Option<(usize, usize)>,
    gate_up: (usize, usize),
    swiglu: Option<(usize, usize)>,
}

impl LayerWorkOffsets {
    fn plan(p: &mut BumpPlanner, cfg: &Transformer4BitConfig, save_cheap_acts: bool) -> Self {
        let t = cfg.num_tokens();
        let td = t * cfg.d_model * 4;
        let td_q = t * cfg.d_q() * 4;
        let resid_elem_bytes = if cfg.f16_residual { 2 } else { 4 };
        let td_resid = t * cfg.d_model * resid_elem_bytes;
        let tqkv = t * cfg.d_qkv() * 4;
        let tf = t * cfg.d_ffn * 4;
        let gate_up_elem_bytes = if cfg.f16_gate_up { 2 } else { 4 };
        let t2f = t * (2 * cfg.d_ffn) * gate_up_elem_bytes;
        let t_f32 = t * 4;
        let lse_b = flash_attn_lse_bytes(
            cfg.batch_size as u32,
            cfg.n_heads as u32,
            cfg.seq_len as u32,
        );
        Self {
            inv_rms1: p.alloc(t_f32),
            x_norm1: if save_cheap_acts {
                Some(p.alloc(td))
            } else {
                None
            },
            qkv: p.alloc(tqkv),
            attn_o: p.alloc(td_q),
            attn_lse: p.alloc(lse_b),
            x_mid: p.alloc(td_resid),
            inv_rms2: p.alloc(t_f32),
            x_norm2: if save_cheap_acts {
                Some(p.alloc(td))
            } else {
                None
            },
            gate_up: p.alloc(t2f),
            swiglu: if save_cheap_acts {
                Some(p.alloc(tf))
            } else {
                None
            },
        }
    }

    fn resolve_slot(
        &self,
        arena: &ThreeRegionArena,
        slot_idx: usize,
    ) -> Result<LayerWorkBuffers> {
        let sub = |r: (usize, usize)| -> Result<BufferSlice> {
            Ok(arena.layout().slot_subslice(slot_idx, r.0, r.1)?)
        };
        Ok(LayerWorkBuffers {
            inv_rms1: sub(self.inv_rms1)?,
            x_norm1: match self.x_norm1 {
                Some(r) => Some(sub(r)?),
                None => None,
            },
            qkv: sub(self.qkv)?,
            attn_o: sub(self.attn_o)?,
            attn_lse: sub(self.attn_lse)?,
            x_mid: sub(self.x_mid)?,
            inv_rms2: sub(self.inv_rms2)?,
            x_norm2: match self.x_norm2 {
                Some(r) => Some(sub(r)?),
                None => None,
            },
            gate_up: sub(self.gate_up)?,
            swiglu: match self.swiglu {
                Some(r) => Some(sub(r)?),
                None => None,
            },
        })
    }

    fn resolve_transient(&self, arena: &ThreeRegionArena) -> Result<LayerWorkBuffers> {
        let sub = |r: (usize, usize)| -> Result<BufferSlice> {
            Ok(arena.layout().transient_subslice(r.0, r.1)?)
        };
        Ok(LayerWorkBuffers {
            inv_rms1: sub(self.inv_rms1)?,
            x_norm1: None,
            qkv: sub(self.qkv)?,
            attn_o: sub(self.attn_o)?,
            attn_lse: sub(self.attn_lse)?,
            x_mid: sub(self.x_mid)?,
            inv_rms2: sub(self.inv_rms2)?,
            x_norm2: None,
            gate_up: sub(self.gate_up)?,
            swiglu: None,
        })
    }
}

/// Planned Region 2 + Region 3 offsets for a concrete `(policy, lm_chunk_tokens)` choice.
struct ActivationPlan {
    policy: RematPolicy,
    lm_chunk_tokens: usize,
    slot_offsets: SlotOffsets,
    slot_bytes: usize,
    // Persistent Region 3 base (live across Forward / Phase_LM / Phase_Layer / Phase_Emb)
    loss_scalar_r: (usize, usize),
    loss_dummy_r: Option<(usize, usize)>,
    dgamma_final_tied_r: Option<(usize, usize)>,
    x_norm_r: (usize, usize),
    d_x_r: (usize, usize),
    d_branch_r: (usize, usize),
    adafactor_scratch_r: Option<(usize, usize)>,
    offload_staging_r: Option<(usize, usize)>,
    // Phase_LM (disjoint from Phase_Layer & Phase_Emb)
    logits_r: (usize, usize),
    dw_lm_r: Option<(usize, usize)>,
    d_logits_tile_r: Option<(usize, usize)>,
    // Phase_Layer (disjoint from Phase_LM & Phase_Emb)
    dqkv_r: (usize, usize),
    d_vec_r: (usize, usize),
    swiglu_r: (usize, usize),
    d_gate_up_r: (usize, usize),
    ckpt_work_r: Option<LayerWorkOffsets>,
    dw_scratch_r: Option<(usize, usize)>,
    dgamma_scratch_r: Option<(usize, usize)>,
    // Phase_Emb (disjoint from Phase_LM & Phase_Layer)
    g_emb_r: Option<(usize, usize)>,
    region3_transient_bytes: usize,
}

impl ActivationPlan {
    fn build(
        cfg: &Transformer4BitConfig,
        policy: RematPolicy,
        lm_chunk_tokens: usize,
    ) -> Self {
        let t = cfg.num_tokens();
        let d = cfg.d_model;
        let d_q = cfg.d_q();
        let d_max = d.max(d_q);
        let d_qkv = cfg.d_qkv();
        let f = cfg.d_ffn;
        let two_f = 2 * f;
        let v = cfg.vocab_size;

        // Region 2: Saved Activations per slot
        let resid_elem_bytes = if cfg.f16_residual { 2 } else { 4 };
        let mut r2 = BumpPlanner::new();
        let token_ids_r = r2.alloc(t * 4);
        let target_ids_r = r2.alloc(t * 4);

        if cfg.inference_only {
            // Minimal Region 2 for true zero-optimizer inference:
            // Only token_ids, target_ids, inv_rms_final, and 2 ping-pong residual buffers
            // (x_cur / x_alt) — zero L+1 saved layer_x_in buffers and zero layer_work!
            let x_cur_r = r2.alloc(t * d * resid_elem_bytes);
            let x_alt_r = r2.alloc(t * d * resid_elem_bytes);
            let inv_rms_final_r = r2.alloc(t * 4);
            let slot_bytes = r2.total_aligned();
            let slot_offsets = SlotOffsets {
                token_ids: token_ids_r,
                target_ids: target_ids_r,
                layer_x_in: vec![x_cur_r; cfg.n_layers],
                x_alt: Some(x_alt_r),
                layer_work: vec![None; cfg.n_layers],
                x_final_in: x_cur_r,
                inv_rms_final: inv_rms_final_r,
            };

            // Compact Region 3: ONLY forward/eval/decode buffers (zero backward/optimizer scratch!)
            let mut r3_base = BumpPlanner::new();
            let loss_scalar_r = r3_base.alloc(4);
            let x_norm_r = r3_base.alloc(t * d_max * 4);
            let d_x_r = r3_base.alloc(t * d_max * 4);
            let d_branch_r = r3_base.alloc(t * d_max * 4);
            let phase_base = r3_base.total_aligned();

            let mut p_lm = BumpPlanner { cursor: phase_base };
            let chunk_t = lm_chunk_tokens.min(t).max(1);
            let logits_r = p_lm.alloc(chunk_t * v * 4);
            let phase_lm_end = p_lm.total_aligned();

            let mut p_layer = BumpPlanner { cursor: phase_base };
            let dqkv_r = p_layer.alloc(t * d_qkv.max(d) * 4);
            let d_vec_r = p_layer.alloc(flash_attn_workspace_bytes(
                cfg.batch_size as u32,
                cfg.n_heads as u32,
                cfg.seq_len as u32,
            ));
            let swiglu_r = p_layer.alloc(t * f * 4);
            let d_gate_up_r = p_layer.alloc(t * two_f * 4);
            let phase_layer_end = p_layer.total_aligned();

            let region3_transient_bytes = phase_lm_end.max(phase_layer_end);
            return Self {
                policy,
                lm_chunk_tokens: chunk_t,
                slot_offsets,
                slot_bytes,
                loss_scalar_r,
                loss_dummy_r: None,
                dgamma_final_tied_r: None,
                x_norm_r,
                d_x_r,
                d_branch_r,
                adafactor_scratch_r: None,
                offload_staging_r: None,
                logits_r,
                dw_lm_r: None,
                d_logits_tile_r: None,
                dqkv_r,
                d_vec_r,
                swiglu_r,
                d_gate_up_r,
                ckpt_work_r: None,
                dw_scratch_r: None,
                dgamma_scratch_r: None,
                g_emb_r: None,
                region3_transient_bytes,
            };
        }

        let mut layer_x_in_r = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layer_x_in_r.push(r2.alloc(t * d * resid_elem_bytes));
        }
        let save_cheap = policy.saves_cheap_acts();
        let mut layer_work_r = Vec::with_capacity(cfg.n_layers);
        let mut any_checkpointed = false;
        for l in 0..cfg.n_layers {
            if policy.saves_layer_work(l) {
                layer_work_r.push(Some(LayerWorkOffsets::plan(&mut r2, cfg, save_cheap)));
            } else {
                any_checkpointed = true;
                layer_work_r.push(None);
            }
        }
        let x_final_in_r = r2.alloc(t * d * resid_elem_bytes);
        let inv_rms_final_r = r2.alloc(t * 4);
        let slot_bytes = r2.total_aligned();
        let slot_offsets = SlotOffsets {
            token_ids: token_ids_r,
            target_ids: target_ids_r,
            layer_x_in: layer_x_in_r,
            x_alt: None,
            layer_work: layer_work_r,
            x_final_in: x_final_in_r,
            inv_rms_final: inv_rms_final_r,
        };

        // Region 3: Transient Scratchpad with Phase-Disjoint Overlay (all slices 256B-aligned).
        // Persistent base (live across phases):
        // - loss_scalar: written in Phase_LM, read at step end
        // - x_norm: written in Forward, read throughout Phase_LM, reused in Phase_Layer
        // - d_x: written by Final RMSNorm Bwd, carried across Phase_Layer, read in Phase_Emb
        // - d_branch: written in Phase_LM (dX_lm), read by Final RMSNorm Bwd, reused in Phase_Layer
        let mut r3_base = BumpPlanner::new();
        let loss_scalar_r = r3_base.alloc(4);
        let (loss_dummy_r, dgamma_final_tied_r) =
            if cfg.tie_embeddings && cfg.streaming_optimizer {
                (Some(r3_base.alloc(4)), Some(r3_base.alloc(d * 4)))
            } else {
                (None, None)
            };
        let x_norm_r = r3_base.alloc(t * d_max * 4);
        let d_x_r = r3_base.alloc(t * d_max * 4);
        let d_branch_r = r3_base.alloc(t * d_max * 4);
        let adafactor_scratch_r = if cfg.optimizer_kind.is_adafactor() {
            let max_rows = v.max(two_f).max(d_qkv).max(d);
            let max_cols = d.max(d_q).max(f);
            Some(r3_base.alloc(adafactor_scratch_bytes(max_rows, max_cols)))
        } else {
            None
        };
        let offload_staging_r = if cfg.optimizer_kind.is_cpu_offloaded() {
            let max_param_numel = (v * d)
                .max(two_f * d)
                .max(d_qkv * d)
                .max(d * d_q)
                .max(d * f)
                .max(d);
            let bytes = offload_vram_staging_bytes(cfg.optimizer_kind, max_param_numel)
                .expect("validated offloaded optimizer kind");
            Some(r3_base.alloc(bytes))
        } else {
            None
        };
        let phase_base = r3_base.total_aligned();

        // Phase_LM: active ONLY during chunked LM head Fwd/CE/dX/dW + inline optimizer(w_lm).
        // Chunked dW_lm accumulates directly in-place via EpilogueKind::Accumulate (zero duplicate
        // dw_lm_chunk allocation in Region 3!). When lm_head_vocab_tile > 0, dw_lm is tiled to
        // [v_tile, D] with a small [chunk_t, v_tile] contiguous slice buffer.
        let mut p_lm = BumpPlanner { cursor: phase_base };
        let chunk_t = lm_chunk_tokens.min(t).max(1);
        let logits_r = p_lm.alloc(chunk_t * v * 4);
        let v_tile_opt = cfg.effective_lm_head_vocab_tile();
        let dw_lm_rows = v_tile_opt.unwrap_or(v);
        let dw_lm_r = if cfg.streaming_optimizer {
            Some(p_lm.alloc(dw_lm_rows * d * 4))
        } else {
            None
        };
        let d_logits_tile_r = v_tile_opt.map(|vt| p_lm.alloc(chunk_t * vt * 4));
        let phase_lm_end = p_lm.total_aligned();

        // Phase_Layer: active during Forward layers (swiglu/ckpt_work), Final RMSNorm bwd
        // (dgamma_scratch, strictly after Phase_LM finishes), and Layer Backward l = L-1..=0.
        let mut p_layer = BumpPlanner { cursor: phase_base };
        let dqkv_r = p_layer.alloc(t * d_qkv.max(d) * 4);
        let d_vec_r = p_layer.alloc(flash_attn_workspace_bytes(
            cfg.batch_size as u32,
            cfg.n_heads as u32,
            cfg.seq_len as u32,
        ));
        let swiglu_r = p_layer.alloc(t * f * 4);
        let d_gate_up_r = p_layer.alloc(t * two_f * 4);
        let ckpt_work_r = if any_checkpointed {
            Some(LayerWorkOffsets::plan(&mut p_layer, cfg, false))
        } else {
            None
        };
        let (dw_scratch_r, dgamma_scratch_r) = if cfg.streaming_optimizer {
            let dw_numel = (d_qkv * d).max(d * d_q).max(two_f * d).max(d * f);
            (
                Some(p_layer.alloc(dw_numel * 4)),
                Some(p_layer.alloc(d * 4)),
            )
        } else {
            (None, None)
        };
        let phase_layer_end = p_layer.total_aligned();

        // Phase_Emb: active ONLY after layer 0 backward finishes (EmbeddingBwd + inline opt(w_emb)).
        // When tie_embeddings=true && streaming_optimizer=true, Phase_Emb reuses Phase_LM's
        // (logits, dw_lm) overlay directly so zero extra [V, D] allocation is needed!
        let mut p_emb = BumpPlanner { cursor: phase_base };
        let g_emb_r = if cfg.streaming_optimizer && !cfg.tie_embeddings {
            Some(p_emb.alloc(dw_lm_rows * d * 4))
        } else {
            None
        };
        let phase_emb_end = p_emb.total_aligned();

        let region3_transient_bytes = phase_lm_end.max(phase_layer_end).max(phase_emb_end);

        Self {
            policy,
            lm_chunk_tokens: chunk_t,
            slot_offsets,
            slot_bytes,
            loss_scalar_r,
            loss_dummy_r,
            dgamma_final_tied_r,
            x_norm_r,
            d_x_r,
            d_branch_r,
            adafactor_scratch_r,
            offload_staging_r,
            logits_r,
            dw_lm_r,
            d_logits_tile_r,
            dqkv_r,
            d_vec_r,
            swiglu_r,
            d_gate_up_r,
            ckpt_work_r,
            dw_scratch_r,
            dgamma_scratch_r,
            g_emb_r,
            region3_transient_bytes,
        }
    }

    fn total_arena_bytes(&self, cfg: &Transformer4BitConfig, region1_total_bytes: usize) -> Result<usize> {
        let spec = ThreeRegionSpec::new(
            region1_total_bytes,
            self.slot_bytes,
            cfg.num_slots,
            self.region3_transient_bytes,
        );
        Ok(spec.total_bytes()?)
    }
}

/// Resolves [`RematPolicy::AutoBudget`] (or a concrete policy) into the fastest
/// [`ActivationPlan`] fitting within the requested VRAM budget.
fn resolve_activation_plan(
    cfg: &Transformer4BitConfig,
    region1_total_bytes: usize,
) -> Result<ActivationPlan> {
    let t = cfg.num_tokens();
    let cfg_chunk = cfg.lm_head_chunk_tokens.min(t).max(1);
    if cfg.inference_only {
        if let RematPolicy::AutoBudget { budget_bytes } = cfg.requested_remat_policy() {
            let mut candidates = vec![cfg_chunk];
            for smaller in [1024usize, 512, 256, 128, 64, 32, 1] {
                if smaller < cfg_chunk {
                    candidates.push(smaller);
                }
            }
            let mut min_seen = usize::MAX;
            for chunk in candidates {
                let plan = ActivationPlan::build(cfg, RematPolicy::Full, chunk);
                let total = plan.total_arena_bytes(cfg, region1_total_bytes)?;
                min_seen = min_seen.min(total);
                if total <= budget_bytes {
                    return Ok(plan);
                }
            }
            return Err(CodegenError::InvalidConfig(format!(
                "AutoBudget VRAM budget ({budget_bytes} B) too small for inference_only engine; minimum required is {min_seen} B"
            )));
        }
        return Ok(ActivationPlan::build(cfg, RematPolicy::Full, cfg_chunk));
    }
    match cfg.requested_remat_policy() {
        RematPolicy::AutoBudget { budget_bytes } => {
            // Keep AutoBudget LM-head chunks inside Q4 Stream-K (`m_tiles * n_tiles <= 256`) so
            // deep-K LM Head Bwd dX (`[chunk_t, V] @ [V, D]`) never falls back to plain DP with
            // wave-tail loss and L2 thrashing over huge logits buffers.
            let lm_dx_n_tiles = cfg.d_model.div_ceil(128).max(1);
            let max_streamk_chunk = ((256 / lm_dx_n_tiles).max(1) * 128).min(t);
            let best_chunk = if t <= max_streamk_chunk {
                t
            } else {
                let pow2 = 1usize << (usize::BITS - 1 - max_streamk_chunk.leading_zeros());
                if pow2 >= cfg_chunk && t.is_multiple_of(pow2) {
                    pow2
                } else {
                    max_streamk_chunk.max(cfg_chunk)
                }
            };

            let mut candidates: Vec<(RematPolicy, usize)> = Vec::new();
            // 1. Zero recompute (None) with Stream-K-optimal LM-head chunk, then configured chunk
            if best_chunk > cfg_chunk {
                candidates.push((RematPolicy::None, best_chunk));
            }
            candidates.push((RematPolicy::None, cfg_chunk));
            // 2. CheapRemat (zero GEMM/Attn recompute) with Stream-K-optimal chunk, then configured chunk
            if best_chunk > cfg_chunk {
                candidates.push((RematPolicy::CheapRemat, best_chunk));
            }
            candidates.push((RematPolicy::CheapRemat, cfg_chunk));
            // 3. Selective EveryK(2..=n_layers)
            for k in 2..=cfg.n_layers {
                candidates.push((RematPolicy::EveryK(k), cfg_chunk));
            }
            // 4. Full checkpointing with configured chunk, then progressively smaller LM chunks
            candidates.push((RematPolicy::Full, cfg_chunk));
            for smaller in [1024usize, 512, 256, 128] {
                if smaller < cfg_chunk {
                    candidates.push((RematPolicy::Full, smaller));
                }
            }

            let mut min_seen = usize::MAX;
            for (policy, chunk) in candidates {
                let plan = ActivationPlan::build(cfg, policy, chunk);
                let total = plan.total_arena_bytes(cfg, region1_total_bytes)?;
                min_seen = min_seen.min(total);
                if total <= budget_bytes {
                    return Ok(plan);
                }
            }
            Err(CodegenError::InvalidConfig(format!(
                "AutoBudget VRAM budget ({budget_bytes} B) too small; minimum required with Full checkpointing is {min_seen} B"
            )))
        }
        concrete => Ok(ActivationPlan::build(cfg, concrete, cfg_chunk)),
    }
}

#[derive(Debug, Clone, Copy)]
struct TransientBuffers {
    // Persistent Region 3 base
    loss_scalar: BufferSlice,
    loss_dummy: Option<BufferSlice>,
    dgamma_final_tied: Option<BufferSlice>,
    x_norm: BufferSlice,
    d_x: BufferSlice,
    d_branch: BufferSlice,
    adafactor_scratch: Option<BufferSlice>,
    offload_staging: Option<BufferSlice>,
    // Phase_LM overlay
    logits: BufferSlice,
    dw_lm: Option<BufferSlice>,
    d_logits_tile: Option<BufferSlice>,
    // Phase_Layer overlay
    /// Packed `[dQ | dK | dV]` gradient buffer `[T, D_q + 2*D_kv]`.
    dqkv: BufferSlice,
    d_vec: BufferSlice,
    swiglu: BufferSlice,
    /// Interleaved-row `[dGate | dUp]` gradient buffer `[T, 2*F]`.
    d_gate_up: BufferSlice,
    ckpt_work: Option<LayerWorkBuffers>,
    dw_scratch: Option<BufferSlice>,
    dgamma_scratch: Option<BufferSlice>,
    // Phase_Emb overlay
    g_emb: Option<BufferSlice>,
}

// ============================================================================
// GPU Timing Profiler Helper (Zero-Overhead When Disabled)
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum ProfBucket {
    FwdGemm,
    FwdAttn,
    LmHeadCe,
    BwdAttn,
    BwdDx,
    BwdDw,
    NormsSwiglu,
    Optimizer,
}

struct StepProfiler<'a> {
    ctx: &'a DeviceContext,
    stream: &'a GpuStream,
    events: Vec<TimingEvent>,
    segments: Vec<ProfBucket>,
}

impl<'a> StepProfiler<'a> {
    fn new(ctx: &'a DeviceContext, stream: &'a GpuStream) -> Result<Self> {
        let start = TimingEvent::new(ctx)?;
        start.record(stream)?;
        Ok(Self {
            ctx,
            stream,
            events: vec![start],
            segments: Vec::with_capacity(384),
        })
    }

    fn mark(&mut self, bucket: ProfBucket) -> Result<()> {
        let ev = TimingEvent::new(self.ctx)?;
        ev.record(self.stream)?;
        self.events.push(ev);
        self.segments.push(bucket);
        Ok(())
    }

    fn finish(self, loss: f32) -> Result<StepProfile> {
        let mut prof = StepProfile {
            loss,
            ..StepProfile::default()
        };
        if self.events.len() >= 2 {
            prof.total_ms =
                TimingEvent::elapsed_ms(&self.events[0], self.events.last().unwrap())?;
            for (i, &bucket) in self.segments.iter().enumerate() {
                let dt = TimingEvent::elapsed_ms(&self.events[i], &self.events[i + 1])?;
                match bucket {
                    ProfBucket::FwdGemm => prof.fwd_gemm_ms += dt,
                    ProfBucket::FwdAttn => prof.fwd_attn_ms += dt,
                    ProfBucket::LmHeadCe => prof.lm_head_ce_ms += dt,
                    ProfBucket::BwdAttn => prof.bwd_attn_ms += dt,
                    ProfBucket::BwdDx => prof.bwd_dx_ms += dt,
                    ProfBucket::BwdDw => prof.bwd_dw_ms += dt,
                    ProfBucket::NormsSwiglu => prof.norms_swiglu_ms += dt,
                    ProfBucket::Optimizer => prof.optimizer_ms += dt,
                }
            }
        }
        Ok(prof)
    }
}

// ============================================================================
// Deterministic PRNG for Reproducible Weight Init
// ============================================================================

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[-bound, +bound]`.
    fn uniform_sym(&mut self, bound: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        (2.0 * u - 1.0) * bound
    }

    fn fill_vec(&mut self, len: usize, bound: f32) -> Vec<f32> {
        (0..len).map(|_| self.uniform_sym(bound)).collect()
    }
}

#[inline]
fn f32_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

#[inline]
fn u32_as_bytes(s: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

// ============================================================================
// Pure-CPU Memory Planner & Optimizer Dispatch Enum
// ============================================================================

/// Default element chunk size for CPU-offloaded 8-bit/4-bit AdamW staging (16M params:
/// ~32.5 MiB/slot for 8-bit, ~17.0 MiB/slot for 4-bit; multiple of 256).
pub const DEFAULT_OFFLOAD_CHUNK_ELEMS: usize = OFFLOAD_CHUNK_ELEMS;

#[inline]
fn opt_vram_state_sizes(
    kind: OptimizerKind,
    numel: usize,
    rows: usize,
    cols: usize,
    is_2d: bool,
) -> (usize, usize) {
    match kind {
        OptimizerKind::AdamWFp32 => (numel * 4, numel * 4),
        OptimizerKind::AdamW8Bit => {
            let b = quant8_layout(numel).total_bytes;
            (b, b)
        }
        OptimizerKind::AdamW4Bit => {
            let b = quant4_layout(numel).total_bytes;
            (b, b)
        }
        OptimizerKind::Adafactor => {
            if is_2d {
                let l = adafactor_2d_layout(rows, cols);
                (l.vr_bytes, l.vc_bytes)
            } else {
                (adafactor_1d_state_bytes(numel), 0)
            }
        }
        OptimizerKind::AdamW8BitCpuOffload | OptimizerKind::AdamW4BitCpuOffload => (0, 0),
    }
}

#[inline]
fn opt_host_state_bytes(kind: OptimizerKind, numel: usize) -> usize {
    if kind.is_cpu_offloaded() {
        offload_param_host_bytes(kind, numel).expect("validated cpu-offloaded kind")
    } else {
        0
    }
}

/// Computes exact byte-for-byte Region 1 / 2 / 3 GPU VRAM and Host DDR4 RAM requirements for
/// `cfg` purely on CPU (zero GPU or host tensor allocation).
pub fn plan_transformer_memory(cfg: &Transformer4BitConfig) -> Result<TransformerMemoryStats> {
    cfg.validate()?;
    let d = cfg.d_model;
    let d_q = cfg.d_q();
    let d_qkv = cfg.d_qkv();
    let hd = cfg.head_dim;
    let f = cfg.d_ffn;
    let two_f = 2 * f;
    let v = cfg.vocab_size;
    let gs = cfg.q4_group_size;

    let q4_bytes = |numel: usize| -> Result<usize> { Ok(q4_layout(numel, gs)?.total_bytes) };
    let f32_bytes = |numel: usize| -> usize { numel * 4 };

    // Region 1 weights
    let mut r1_w = BumpPlanner::new();
    if !cfg.tie_embeddings {
        let emb_b = if cfg.q4_embeddings {
            q4_bytes(v * d)?
        } else {
            f32_bytes(v * d)
        };
        let _ = r1_w.alloc(emb_b);
    }
    for _ in 0..cfg.n_layers {
        let _ = r1_w.alloc(f32_bytes(d));
        let _ = r1_w.alloc(q4_bytes(d_qkv * d)?);
        if cfg.qk_norm {
            let _ = r1_w.alloc(f32_bytes(hd));
            let _ = r1_w.alloc(f32_bytes(hd));
        }
        let _ = r1_w.alloc(q4_bytes(d * d_q)?);
        let _ = r1_w.alloc(f32_bytes(d));
        let _ = r1_w.alloc(q4_bytes(two_f * d)?);
        let _ = r1_w.alloc(q4_bytes(d * f)?);
    }
    let _ = r1_w.alloc(f32_bytes(d));
    let _ = r1_w.alloc(q4_bytes(v * d)?);
    let region1_weights_bytes = r1_w.total_aligned();

    if cfg.inference_only {
        let region1_total_bytes = region1_weights_bytes;
        let act_plan = resolve_activation_plan(cfg, region1_total_bytes)?;
        let spec = ThreeRegionSpec::new(
            region1_total_bytes,
            act_plan.slot_bytes,
            cfg.num_slots,
            act_plan.region3_transient_bytes,
        );
        let total_vram_bytes = spec.total_bytes()?;
        let region2_saved_bytes = act_plan.slot_bytes * cfg.num_slots;
        return Ok(TransformerMemoryStats {
            vram: TransformerVramStats {
                region1_weights_bytes,
                region1_grad_bytes: 0,
                region1_opt_bytes: 0,
                region2_saved_bytes,
                region3_transient_bytes: act_plan.region3_transient_bytes,
                total_vram_bytes,
            },
            host_opt_bytes: 0,
            host_staging_bytes: 0,
            total_host_bytes: 0,
        });
    }

    // Region 1 grads
    let (region1_grad_end, region1_grad_bytes) = if cfg.streaming_optimizer {
        (region1_weights_bytes, 0usize)
    } else {
        let mut r1_g = BumpPlanner {
            cursor: region1_weights_bytes,
        };
        if !cfg.tie_embeddings {
            let _ = r1_g.alloc(f32_bytes(v * d));
        }
        for _ in 0..cfg.n_layers {
            let _ = r1_g.alloc(f32_bytes(d));
            let _ = r1_g.alloc(f32_bytes(d_qkv * d));
            if cfg.qk_norm {
                let _ = r1_g.alloc(f32_bytes(hd));
                let _ = r1_g.alloc(f32_bytes(hd));
            }
            let _ = r1_g.alloc(f32_bytes(d * d_q));
            let _ = r1_g.alloc(f32_bytes(d));
            let _ = r1_g.alloc(f32_bytes(two_f * d));
            let _ = r1_g.alloc(f32_bytes(d * f));
        }
        let _ = r1_g.alloc(f32_bytes(d));
        let _ = r1_g.alloc(f32_bytes(v * d));
        let end = r1_g.total_aligned();
        (end, end - region1_weights_bytes)
    };

    // Region 1 optimizer states (VRAM) + Host optimizer states (DDR4)
    let mut r1_opt = BumpPlanner {
        cursor: region1_grad_end,
    };
    let mut host_opt_bytes = 0usize;
    let mut max_param_numel = 0usize;
    let mut add_opt = |numel: usize, rows: usize, cols: usize, is_2d: bool| {
        max_param_numel = max_param_numel.max(numel);
        let (mb, vb) = opt_vram_state_sizes(cfg.optimizer_kind, numel, rows, cols, is_2d);
        if mb > 0 {
            let _ = r1_opt.alloc(mb);
        }
        if vb > 0 {
            let _ = r1_opt.alloc(vb);
        }
        host_opt_bytes += opt_host_state_bytes(cfg.optimizer_kind, numel);
    };
    if !cfg.tie_embeddings {
        add_opt(v * d, v, d, true);
    }
    for _ in 0..cfg.n_layers {
        add_opt(d, 1, d, false);
        add_opt(d_qkv * d, d_qkv, d, true);
        if cfg.qk_norm {
            add_opt(hd, 1, hd, false);
            add_opt(hd, 1, hd, false);
        }
        add_opt(d * d_q, d, d_q, true);
        add_opt(d, 1, d, false);
        add_opt(two_f * d, two_f, d, true);
        add_opt(d * f, d, f, true);
    }
    add_opt(d, 1, d, false);
    add_opt(v * d, v, d, true);
    let region1_total_bytes = r1_opt.total_aligned();
    let region1_opt_bytes = region1_total_bytes - region1_grad_end;

    let act_plan = resolve_activation_plan(cfg, region1_total_bytes)?;
    let spec = ThreeRegionSpec::new(
        region1_total_bytes,
        act_plan.slot_bytes,
        cfg.num_slots,
        act_plan.region3_transient_bytes,
    );
    let total_vram_bytes = spec.total_bytes()?;
    let region2_saved_bytes = act_plan.slot_bytes * cfg.num_slots;

    // Pinned host staging for offload: 4 chunks (2 H2D + 2 D2H) of min(max_param_numel, chunk)
    let host_staging_bytes = if cfg.optimizer_kind.is_cpu_offloaded() {
        offload_host_staging_bytes(cfg.optimizer_kind, max_param_numel)?
    } else {
        0
    };

    Ok(TransformerMemoryStats {
        vram: TransformerVramStats {
            region1_weights_bytes,
            region1_grad_bytes,
            region1_opt_bytes,
            region2_saved_bytes,
            region3_transient_bytes: act_plan.region3_transient_bytes,
            total_vram_bytes,
        },
        host_opt_bytes,
        host_staging_bytes,
        total_host_bytes: host_opt_bytes + host_staging_bytes,
    })
}

enum EngineOptimizer {
    None,
    Fp32 {
        f32_k: AdamWF32Kernel,
        q4_k: AdamWQ4StochasticKernel,
    },
    Quant8 {
        f32_k: AdamW8BitF32Kernel,
        q4_k: AdamW8BitQ4Kernel,
    },
    Quant4 {
        f32_k: AdamW4BitF32Kernel,
        q4_k: AdamW4BitQ4Kernel,
    },
    Adafactor {
        vec_k: AdafactorF32VectorKernel,
        factors_k: AdafactorFactors2DKernel,
        f32_mat_k: AdafactorF32MatrixKernel,
        q4_mat_k: AdafactorQ4Kernel,
    },
    CpuOffload(Box<CpuOffloadOptimizer>),
}

// ============================================================================
// Transformer4BitEngine
// ============================================================================

/// Complete zero-allocation 4-bit Transformer training engine backed by a single upfront
/// [`ThreeRegionArena`].
pub struct Transformer4BitEngine {
    pub(crate) cfg: Transformer4BitConfig,
    effective_remat_policy: RematPolicy,
    effective_lm_head_chunk_tokens: usize,
    // Declared BEFORE `arena` so `HostFp16GradAccum` and `CpuOffloadOptimizer`
    // (GpuEvents + PinnedBuffers) always synchronize and drop cleanly before VRAM is freed.
    host_grad_accum: Option<Box<HostFp16GradAccum>>,
    optimizer: EngineOptimizer,
    pub(crate) arena: ThreeRegionArena,
    pub(crate) vram_stats: TransformerVramStats,
    pub(crate) memory_stats: TransformerMemoryStats,
    param_numels: Vec<usize>,

    // Region 1 parameter descriptors
    pub(crate) w_emb: ParamBuffers,
    pub(crate) layers: Vec<LayerParams>,
    pub(crate) gamma_final: ParamBuffers,
    pub(crate) w_lm: ParamBuffers,

    // Region 2 slot offsets & Region 3 transient slices
    slot_offsets: SlotOffsets,
    tmp: TransientBuffers,

    // Compiled kernels (backward & training-only kernels are `None` when `inference_only == true`)
    gemm_q4_nt: GemmQ4Kernel,
    gemm_q4_nt_f16: Option<GemmQ4Kernel>,
    gemm_q4_nn: Option<GemmQ4Kernel>,
    gemm_f32_tn: Option<GemmF32Kernel>,
    gemm_f32_tn_accum: Option<GemmF32Kernel>,
    flash_fwd: FlashAttnFwdKernel,
    flash_bwd: Option<FlashAttnBwdKernel>,
    flash_fwd_nope: Option<FlashAttnFwdKernel>,
    flash_bwd_nope: Option<FlashAttnBwdKernel>,
    emb_fwd: EmbeddingFwdKernel,
    emb_fwd_f16: Option<EmbeddingFwdF16Kernel>,
    emb_fwd_q4: Option<EmbeddingFwdQ4Kernel>,
    emb_fwd_q4_f16: Option<EmbeddingFwdQ4F16Kernel>,
    emb_bwd: Option<EmbeddingBwdKernel>,
    strided_copy_2d: Option<StridedCopy2DKernel>,
    rmsnorm_fwd: RmsNormFwdInvKernel,
    rmsnorm_fwd_f16: Option<RmsNormFwdInvF16Kernel>,
    residual_rmsnorm_fwd: ResidualRmsNormFwdInvKernel,
    residual_rmsnorm_fwd_f16: Option<ResidualRmsNormFwdInvF16Kernel>,
    rmsnorm_bwd: Option<RmsNormBwdKernel>,
    rmsnorm_bwd_f16: Option<RmsNormBwdF16Kernel>,
    swiglu_fwd: SwiGluFwdKernel,
    swiglu_bwd: Option<SwiGluBwdKernel>,
    swiglu_fwd_f16: Option<SwiGluFwdF16Kernel>,
    swiglu_bwd_f16: Option<SwiGluBwdF16Kernel>,
    add_inplace: Option<AddInplaceKernel>,
    sparse_ce: Option<SparseCrossEntropyFwdBwdKernel>,
    qk_norm_kernel: Option<PackedQkvQkNormKernel>,
    // Lazily compiled on first use so baseline engine creation pays zero extra JIT/VRAM cost.
    sparse_weighted_ce: Option<SparseWeightedCeFwdBwdKernel>,
    rope_kv_append: Option<RopeSplitKvAppendF16Kernel>,
    decode_attn: Option<DecodeAttnGqaF16KvKernel>,
    chunked_attn: Option<ChunkedCausalAttnGqaF16KvKernel>,
}

impl Transformer4BitEngine {
    /// Compiles all PTX kernels, allocates a single upfront [`ThreeRegionArena`], initializes
    /// deterministic Q4 & FP32 weights, and zeroes all gradient accumulators and optimizer states.
    pub fn new(ctx: &DeviceContext, cfg: Transformer4BitConfig) -> Result<Self> {
        cfg.validate()?;

        // Fail fast on host DDR4 RAM budget BEFORE allocating GPU VRAM or host buffers!
        let planned_mem = plan_transformer_memory(&cfg)?;
        if let Some(max_host) = cfg.max_host_ram_bytes {
            if planned_mem.total_host_bytes > max_host {
                return Err(CodegenError::InvalidConfig(format!(
                    "planned host memory ({} B = opt {} B + staging {} B) exceeds max_host_ram_bytes ({} B)",
                    planned_mem.total_host_bytes,
                    planned_mem.host_opt_bytes,
                    planned_mem.host_staging_bytes,
                    max_host
                )));
            }
        }

        // 1. Compile required kernels upfront (skip backward & optimizer kernels in inference_only mode)
        let gemm_q4_nt = GemmQ4Kernel::compile(
            ctx,
            GemmQ4Config::baseline(cfg.q4_group_size as u32, true, EpilogueKind::None, cfg.arch),
        )?;
        let gemm_q4_nt_f16 = if cfg.f16_gate_up {
            Some(GemmQ4Kernel::compile(
                ctx,
                GemmQ4Config::baseline(
                    cfg.q4_group_size as u32,
                    true,
                    EpilogueKind::CastF16,
                    cfg.arch,
                ),
            )?)
        } else {
            None
        };
        let (gemm_q4_nn, gemm_f32_tn) = if cfg.inference_only {
            (None, None)
        } else {
            (
                Some(GemmQ4Kernel::compile(
                    ctx,
                    GemmQ4Config::baseline(
                        cfg.q4_group_size as u32,
                        false,
                        EpilogueKind::None,
                        cfg.arch,
                    ),
                )?),
                Some(GemmF32Kernel::compile(
                    ctx,
                    GemmF32Config::baseline(true, false, EpilogueKind::None, cfg.arch),
                )?),
            )
        };
        let flash_cfg = FlashAttnConfig {
            head_dim: cfg.head_dim as u32,
            causal: true,
            apply_rope: true,
            layout: FlashAttnLayout::Bnhd,
            arch: cfg.arch,
        };
        let flash_fwd = FlashAttnFwdKernel::compile(ctx, flash_cfg)?;
        let flash_bwd = if cfg.inference_only {
            None
        } else {
            Some(FlashAttnBwdKernel::compile(ctx, flash_cfg)?)
        };
        let (flash_fwd_nope, flash_bwd_nope) = if cfg.no_rope_layer_interval.is_some() {
            let nope_cfg = FlashAttnConfig {
                apply_rope: false,
                ..flash_cfg
            };
            (
                Some(FlashAttnFwdKernel::compile(ctx, nope_cfg)?),
                if cfg.inference_only {
                    None
                } else {
                    Some(FlashAttnBwdKernel::compile(ctx, nope_cfg)?)
                },
            )
        } else {
            (None, None)
        };
        let q4_opt_cfg = AdamWQ4Config {
            group_size: cfg.q4_group_size,
            arch: cfg.arch,
        };
        let mut optimizer = if cfg.inference_only {
            Some(EngineOptimizer::None)
        } else {
            match cfg.optimizer_kind {
                OptimizerKind::AdamWFp32 => Some(EngineOptimizer::Fp32 {
                    f32_k: AdamWF32Kernel::compile(ctx, cfg.arch)?,
                    q4_k: AdamWQ4StochasticKernel::compile(ctx, q4_opt_cfg)?,
                }),
                OptimizerKind::AdamW8Bit => Some(EngineOptimizer::Quant8 {
                    f32_k: AdamW8BitF32Kernel::compile(ctx, cfg.arch)?,
                    q4_k: AdamW8BitQ4Kernel::compile(ctx, q4_opt_cfg)?,
                }),
                OptimizerKind::AdamW4Bit => Some(EngineOptimizer::Quant4 {
                    f32_k: AdamW4BitF32Kernel::compile(ctx, cfg.arch)?,
                    q4_k: AdamW4BitQ4Kernel::compile(ctx, q4_opt_cfg)?,
                }),
                OptimizerKind::Adafactor => Some(EngineOptimizer::Adafactor {
                    vec_k: AdafactorF32VectorKernel::compile(ctx, cfg.arch)?,
                    factors_k: AdafactorFactors2DKernel::compile(ctx, cfg.arch)?,
                    f32_mat_k: AdafactorF32MatrixKernel::compile(ctx, cfg.arch)?,
                    q4_mat_k: AdafactorQ4Kernel::compile(ctx, q4_opt_cfg)?,
                }),
                // Constructed after ThreeRegionArena provides Region 3 staging slice.
                OptimizerKind::AdamW8BitCpuOffload | OptimizerKind::AdamW4BitCpuOffload => None,
            }
        };
        let emb_fwd = EmbeddingFwdKernel::compile(ctx, cfg.arch)?;
        let (emb_fwd_q4, emb_fwd_q4_f16) = if cfg.q4_embeddings {
            (
                Some(EmbeddingFwdQ4Kernel::compile(
                    ctx,
                    cfg.q4_group_size,
                    cfg.arch,
                )?),
                if cfg.f16_residual {
                    Some(EmbeddingFwdQ4F16Kernel::compile(
                        ctx,
                        cfg.q4_group_size,
                        cfg.arch,
                    )?)
                } else {
                    None
                },
            )
        } else {
            (None, None)
        };
        let emb_bwd = if cfg.inference_only {
            None
        } else {
            Some(EmbeddingBwdKernel::compile(ctx, cfg.arch)?)
        };
        let strided_copy_2d = if !cfg.inference_only && cfg.effective_lm_head_vocab_tile().is_some()
        {
            Some(StridedCopy2DKernel::compile(ctx, cfg.arch)?)
        } else {
            None
        };
        let rmsnorm_fwd = RmsNormFwdInvKernel::compile(ctx, cfg.arch)?;
        let residual_rmsnorm_fwd = ResidualRmsNormFwdInvKernel::compile(ctx, cfg.arch)?;
        let rmsnorm_bwd = if cfg.inference_only {
            None
        } else {
            Some(RmsNormBwdKernel::compile(ctx, cfg.arch)?)
        };
        let (emb_fwd_f16, rmsnorm_fwd_f16, residual_rmsnorm_fwd_f16, rmsnorm_bwd_f16) =
            if cfg.f16_residual {
                (
                    Some(EmbeddingFwdF16Kernel::compile(ctx, cfg.arch)?),
                    Some(RmsNormFwdInvF16Kernel::compile(ctx, cfg.arch)?),
                    Some(ResidualRmsNormFwdInvF16Kernel::compile(ctx, cfg.arch)?),
                    if cfg.inference_only {
                        None
                    } else {
                        Some(RmsNormBwdF16Kernel::compile(ctx, cfg.arch)?)
                    },
                )
            } else {
                (None, None, None, None)
            };
        let swiglu_fwd = SwiGluFwdKernel::compile(ctx, cfg.arch)?;
        let swiglu_bwd = if cfg.inference_only {
            None
        } else {
            Some(SwiGluBwdKernel::compile(ctx, cfg.arch)?)
        };
        let (swiglu_fwd_f16, swiglu_bwd_f16) = if cfg.f16_gate_up {
            (
                Some(SwiGluFwdF16Kernel::compile(ctx, cfg.arch)?),
                if cfg.inference_only {
                    None
                } else {
                    Some(SwiGluBwdF16Kernel::compile(ctx, cfg.arch)?)
                },
            )
        } else {
            (None, None)
        };
        let add_inplace = if cfg.inference_only {
            None
        } else {
            Some(AddInplaceKernel::compile(ctx, cfg.arch)?)
        };
        let sparse_ce = if cfg.inference_only {
            None
        } else {
            Some(SparseCrossEntropyFwdBwdKernel::compile(ctx, cfg.arch)?)
        };
        let qk_norm_kernel = if cfg.qk_norm {
            Some(PackedQkvQkNormKernel::compile(
                ctx,
                cfg.arch,
                cfg.head_dim as u32,
            )?)
        } else {
            None
        };

        // 2. Plan Region 1 (Weights -> Grads -> Optimizer m & v)
        let mut r1_weights = BumpPlanner::new();
        let d = cfg.d_model;
        let d_q = cfg.d_q();
        let d_qkv = cfg.d_qkv();
        let hd = cfg.head_dim;
        let f = cfg.d_ffn;
        let two_f = 2 * f;
        let v = cfg.vocab_size;
        let gs = cfg.q4_group_size;

        let q4_bytes = |numel: usize| -> Result<usize> { Ok(q4_layout(numel, gs)?.total_bytes) };
        let f32_bytes = |numel: usize| -> usize { numel * 4 };

        // Weight ranges
        let w_emb_r = if cfg.tie_embeddings {
            None
        } else if cfg.q4_embeddings {
            Some(r1_weights.alloc(q4_bytes(v * d)?))
        } else {
            Some(r1_weights.alloc(f32_bytes(v * d)))
        };
        let mut layer_w_r = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            let g1 = r1_weights.alloc(f32_bytes(d));
            let wqkv = r1_weights.alloc(q4_bytes(d_qkv * d)?);
            let qn = cfg.qk_norm.then(|| r1_weights.alloc(f32_bytes(hd)));
            let kn = cfg.qk_norm.then(|| r1_weights.alloc(f32_bytes(hd)));
            let wo = r1_weights.alloc(q4_bytes(d * d_q)?);
            let g2 = r1_weights.alloc(f32_bytes(d));
            let wgu = r1_weights.alloc(q4_bytes(two_f * d)?);
            let wd = r1_weights.alloc(q4_bytes(d * f)?);
            layer_w_r.push((g1, wqkv, qn, kn, wo, g2, wgu, wd));
        }
        let gamma_final_w_r = r1_weights.alloc(f32_bytes(d));
        let w_lm_w_r = r1_weights.alloc(q4_bytes(v * d)?);
        let region1_weights_bytes = r1_weights.total_aligned();

        // Grad ranges (skipped completely when streaming_optimizer == true or inference_only == true -> R1_grad = 0!)
        let (g_emb_r, layer_g_r, gamma_final_g_r, w_lm_g_r, region1_grad_end, region1_grad_bytes) =
            if cfg.streaming_optimizer || cfg.inference_only {
                (
                    None,
                    vec![(None, None, None, None, None, None, None, None); cfg.n_layers],
                    None,
                    None,
                    region1_weights_bytes,
                    0usize,
                )
            } else {
                let mut r1_grad = BumpPlanner {
                    cursor: region1_weights_bytes,
                };
                let g_emb_r = if cfg.tie_embeddings {
                    None
                } else {
                    Some(r1_grad.alloc(f32_bytes(v * d)))
                };
                let mut layer_g_r = Vec::with_capacity(cfg.n_layers);
                for _ in 0..cfg.n_layers {
                    let g1 = Some(r1_grad.alloc(f32_bytes(d)));
                    let wqkv = Some(r1_grad.alloc(f32_bytes(d_qkv * d)));
                    let qn = cfg.qk_norm.then(|| r1_grad.alloc(f32_bytes(hd)));
                    let kn = cfg.qk_norm.then(|| r1_grad.alloc(f32_bytes(hd)));
                    let wo = Some(r1_grad.alloc(f32_bytes(d * d_q)));
                    let g2 = Some(r1_grad.alloc(f32_bytes(d)));
                    let wgu = Some(r1_grad.alloc(f32_bytes(two_f * d)));
                    let wd = Some(r1_grad.alloc(f32_bytes(d * f)));
                    layer_g_r.push((g1, wqkv, qn, kn, wo, g2, wgu, wd));
                }
                let gamma_final_g_r = Some(r1_grad.alloc(f32_bytes(d)));
                let w_lm_g_r = Some(r1_grad.alloc(f32_bytes(v * d)));
                let grad_end = r1_grad.total_aligned();
                let grad_bytes = grad_end - region1_weights_bytes;
                (
                    g_emb_r,
                    layer_g_r,
                    gamma_final_g_r,
                    w_lm_g_r,
                    grad_end,
                    grad_bytes,
                )
            };

        // Optimizer m & v (or factored v_r & v_c) ranges (skipped completely when inference_only == true)
        let mut r1_opt = BumpPlanner {
            cursor: region1_grad_end,
        };
        let alloc_mv = |p: &mut BumpPlanner,
                        numel: usize,
                        rows: usize,
                        cols: usize,
                        is_2d: bool|
         -> ((usize, usize), (usize, usize)) {
            if cfg.inference_only {
                return ((0, 0), (0, 0));
            }
            let (mb, vb) = opt_vram_state_sizes(cfg.optimizer_kind, numel, rows, cols, is_2d);
            let m = if mb > 0 { p.alloc(mb) } else { (0, 0) };
            let vv = if vb > 0 { p.alloc(vb) } else { (0, 0) };
            (m, vv)
        };
        let mv_emb_r = if cfg.tie_embeddings {
            None
        } else {
            Some(alloc_mv(&mut r1_opt, v * d, v, d, true))
        };
        let mut layer_mv_r = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            let g1 = alloc_mv(&mut r1_opt, d, 1, d, false);
            let wqkv = alloc_mv(&mut r1_opt, d_qkv * d, d_qkv, d, true);
            let qn = cfg
                .qk_norm
                .then(|| alloc_mv(&mut r1_opt, hd, 1, hd, false));
            let kn = cfg
                .qk_norm
                .then(|| alloc_mv(&mut r1_opt, hd, 1, hd, false));
            let wo = alloc_mv(&mut r1_opt, d * d_q, d, d_q, true);
            let g2 = alloc_mv(&mut r1_opt, d, 1, d, false);
            let wgu = alloc_mv(&mut r1_opt, two_f * d, two_f, d, true);
            let wd = alloc_mv(&mut r1_opt, d * f, d, f, true);
            layer_mv_r.push((g1, wqkv, qn, kn, wo, g2, wgu, wd));
        }
        let mv_gamma_final_r = alloc_mv(&mut r1_opt, d, 1, d, false);
        let mv_w_lm_r = alloc_mv(&mut r1_opt, v * d, v, d, true);
        let region1_total_bytes = r1_opt.total_aligned();
        let region1_opt_bytes = region1_total_bytes - region1_grad_end;

        // 3 & 4. Resolve RematPolicy / AutoBudget and plan Region 2 & Region 3
        let act_plan = resolve_activation_plan(&cfg, region1_total_bytes)?;
        let effective_remat_policy = act_plan.policy;
        let effective_lm_head_chunk_tokens = act_plan.lm_chunk_tokens;
        let slot_offsets = act_plan.slot_offsets;

        // Compile in-place beta=1 accumulating GEMM when chunked LM head or tied streaming needs it
        let needs_accum_gemm = !cfg.inference_only
            && (cfg.num_tokens() > effective_lm_head_chunk_tokens
                || (cfg.tie_embeddings && cfg.streaming_optimizer)
                || cfg.effective_lm_head_vocab_tile().is_some());
        let gemm_f32_tn_accum = if needs_accum_gemm {
            Some(GemmF32Kernel::compile(
                ctx,
                GemmF32Config::baseline(true, false, EpilogueKind::Accumulate, cfg.arch),
            )?)
        } else {
            None
        };

        // 5. Single upfront ThreeRegionArena allocation!
        let spec = ThreeRegionSpec::new(
            region1_total_bytes,
            act_plan.slot_bytes,
            cfg.num_slots,
            act_plan.region3_transient_bytes,
        );
        let arena = ThreeRegionArena::new(ctx, spec)?;
        let vram_stats = TransformerVramStats {
            region1_weights_bytes,
            region1_grad_bytes,
            region1_opt_bytes,
            region2_saved_bytes: arena.saved_region().len,
            region3_transient_bytes: arena.transient_region().len,
            total_vram_bytes: arena.total_bytes(),
        };
        // 6. Resolve Region 1 slices & assign canonical param_ids
        let mut param_numels: Vec<usize> = Vec::with_capacity(6 * cfg.n_layers + 3);
        let mut mk_param = |w: (usize, usize),
                            g: Option<(usize, usize)>,
                            mv: ((usize, usize), (usize, usize)),
                            numel: usize,
                            rows: usize,
                            cols: usize|
         -> Result<ParamBuffers> {
            let param_id = param_numels.len();
            param_numels.push(numel);
            Ok(ParamBuffers {
                w: arena.layout().weight_subslice(w.0, w.1)?,
                grad: match g {
                    Some(gr) => Some(arena.layout().weight_subslice(gr.0, gr.1)?),
                    None => None,
                },
                m: arena.layout().weight_subslice(mv.0 .0, mv.0 .1)?,
                v: arena.layout().weight_subslice(mv.1 .0, mv.1 .1)?,
                numel,
                rows,
                cols,
                param_id,
            })
        };

        let untied_w_emb = if cfg.tie_embeddings {
            None
        } else {
            Some(mk_param(
                w_emb_r.expect("untied w_emb weight"),
                g_emb_r,
                mv_emb_r.expect("untied w_emb opt"),
                v * d,
                v,
                d,
            )?)
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let lw = layer_w_r[l];
            let lg = layer_g_r[l];
            let lmv = layer_mv_r[l];
            let gamma1 = mk_param(lw.0, lg.0, lmv.0, d, 1, d)?;
            let w_qkv = mk_param(lw.1, lg.1, lmv.1, d_qkv * d, d_qkv, d)?;
            let q_norm = match (lw.2, lmv.2) {
                (Some(w), Some(mv)) => Some(mk_param(w, lg.2, mv, hd, 1, hd)?),
                _ => None,
            };
            let k_norm = match (lw.3, lmv.3) {
                (Some(w), Some(mv)) => Some(mk_param(w, lg.3, mv, hd, 1, hd)?),
                _ => None,
            };
            let w_o = mk_param(lw.4, lg.4, lmv.4, d * d_q, d, d_q)?;
            let gamma2 = mk_param(lw.5, lg.5, lmv.5, d, 1, d)?;
            let w_gate_up = mk_param(lw.6, lg.6, lmv.6, two_f * d, two_f, d)?;
            let w_down = mk_param(lw.7, lg.7, lmv.7, d * f, d, f)?;
            layers.push(LayerParams {
                gamma1,
                w_qkv,
                q_norm,
                k_norm,
                w_o,
                gamma2,
                w_gate_up,
                w_down,
            });
        }
        let gamma_final = mk_param(gamma_final_w_r, gamma_final_g_r, mv_gamma_final_r, d, 1, d)?;
        let w_lm = mk_param(w_lm_w_r, w_lm_g_r, mv_w_lm_r, v * d, v, d)?;
        let w_emb = untied_w_emb.unwrap_or(w_lm);

        // 7. Resolve Region 3 transient slices (base + 3 phase-disjoint overlays)
        let tsub = |r: (usize, usize)| -> Result<BufferSlice> {
            Ok(arena.layout().transient_subslice(r.0, r.1)?)
        };
        let tsub_opt = |r: Option<(usize, usize)>| -> Result<Option<BufferSlice>> {
            match r {
                Some(range) => Ok(Some(tsub(range)?)),
                None => Ok(None),
            }
        };
        let tmp = TransientBuffers {
            loss_scalar: tsub(act_plan.loss_scalar_r)?,
            loss_dummy: tsub_opt(act_plan.loss_dummy_r)?,
            dgamma_final_tied: tsub_opt(act_plan.dgamma_final_tied_r)?,
            x_norm: tsub(act_plan.x_norm_r)?,
            d_x: tsub(act_plan.d_x_r)?,
            d_branch: tsub(act_plan.d_branch_r)?,
            adafactor_scratch: tsub_opt(act_plan.adafactor_scratch_r)?,
            offload_staging: tsub_opt(act_plan.offload_staging_r)?,
            logits: tsub(act_plan.logits_r)?,
            dw_lm: tsub_opt(act_plan.dw_lm_r)?,
            d_logits_tile: tsub_opt(act_plan.d_logits_tile_r)?,
            dqkv: tsub(act_plan.dqkv_r)?,
            d_vec: tsub(act_plan.d_vec_r)?,
            swiglu: tsub(act_plan.swiglu_r)?,
            d_gate_up: tsub(act_plan.d_gate_up_r)?,
            ckpt_work: match act_plan.ckpt_work_r {
                Some(ref r) => Some(r.resolve_transient(&arena)?),
                None => None,
            },
            dw_scratch: tsub_opt(act_plan.dw_scratch_r)?,
            dgamma_scratch: tsub_opt(act_plan.dgamma_scratch_r)?,
            g_emb: tsub_opt(act_plan.g_emb_r)?,
        };

        let (optimizer, host_opt_bytes, host_staging_bytes) = match optimizer.take() {
            Some(opt_eng) => (opt_eng, 0usize, 0usize),
            None => {
                let staging_vram = tmp
                    .offload_staging
                    .expect("offload_staging allocated for CPU-offloaded optimizer");
                let offload = CpuOffloadOptimizer::new(
                    ctx,
                    cfg.optimizer_kind,
                    cfg.q4_group_size,
                    cfg.arch,
                    &param_numels,
                    staging_vram,
                    cfg.max_host_ram_bytes,
                )?;
                let ho = offload.host_opt_bytes();
                let hs = offload.host_staging_bytes();
                (EngineOptimizer::CpuOffload(Box::new(offload)), ho, hs)
            }
        };
        let memory_stats = TransformerMemoryStats {
            vram: vram_stats,
            host_opt_bytes,
            host_staging_bytes,
            total_host_bytes: host_opt_bytes + host_staging_bytes,
        };

        let engine = Self {
            cfg,
            effective_remat_policy,
            effective_lm_head_chunk_tokens,
            host_grad_accum: None,
            optimizer,
            arena,
            vram_stats,
            memory_stats,
            param_numels,
            w_emb,
            layers,
            gamma_final,
            w_lm,
            slot_offsets,
            tmp,
            gemm_q4_nt,
            gemm_q4_nt_f16,
            gemm_q4_nn,
            gemm_f32_tn,
            gemm_f32_tn_accum,
            flash_fwd,
            flash_bwd,
            flash_fwd_nope,
            flash_bwd_nope,
            emb_fwd,
            emb_fwd_f16,
            emb_fwd_q4,
            emb_fwd_q4_f16,
            emb_bwd,
            strided_copy_2d,
            rmsnorm_fwd,
            rmsnorm_fwd_f16,
            residual_rmsnorm_fwd,
            residual_rmsnorm_fwd_f16,
            rmsnorm_bwd,
            rmsnorm_bwd_f16,
            swiglu_fwd,
            swiglu_bwd,
            swiglu_fwd_f16,
            swiglu_bwd_f16,
            add_inplace,
            sparse_ce,
            qk_norm_kernel,
            sparse_weighted_ce: None,
            rope_kv_append: None,
            decode_attn: None,
            chunked_attn: None,
        };

        if cfg.skip_weight_init {
            engine.zero_grad_and_opt_region(ctx)?;
        } else {
            engine.init_weights_and_zero_state(ctx)?;
        }
        Ok(engine)
    }

    fn zero_grad_and_opt_region(&self, ctx: &DeviceContext) -> Result<()> {
        let stream = ctx.compute_stream();
        let a = self.arena.arena();
        let grad_opt_off = self.vram_stats.region1_weights_bytes;
        let grad_opt_len = self.arena.weights_region().len - grad_opt_off;
        if grad_opt_len > 0 {
            let slice = self
                .arena
                .layout()
                .weight_subslice(grad_opt_off, grad_opt_len)?;
            a.memset_zero_async(slice, stream)?;
            stream.synchronize()?;
        }
        Ok(())
    }

    fn init_weights_and_zero_state(&self, ctx: &DeviceContext) -> Result<()> {
        let stream = ctx.compute_stream();
        let a = self.arena.arena();

        // Zero entire Region 1 grads + optimizer m/v in one memset
        let grad_opt_off = self.vram_stats.region1_weights_bytes;
        let grad_opt_len = self.arena.weights_region().len - grad_opt_off;
        if grad_opt_len > 0 {
            let slice = self.arena.layout().weight_subslice(grad_opt_off, grad_opt_len)?;
            a.memset_zero_async(slice, stream)?;
        }

        // Deterministic well-conditioned Transformer weight init
        let mut rng = SplitMix64::new(0x584C_4131_3038_3042);
        let d = self.cfg.d_model;
        let d_q = self.cfg.d_q();
        let f = self.cfg.d_ffn;
        let resid_scale = 1.0 / ((2.0 * self.cfg.n_layers as f32).sqrt());
        let bound_d = (1.0 / (d as f32).sqrt()).min(0.08);
        let bound_dq = (1.0 / (d_q as f32).sqrt()).min(0.08);
        let bound_f = (1.0 / (f as f32).sqrt()).min(0.08);
        let gs = self.cfg.q4_group_size;

        let upload_f32 = |dst: BufferSlice, data: &[f32]| -> Result<()> {
            unsafe { a.copy_htod_async(dst, f32_as_bytes(data), stream)? };
            stream.synchronize()?;
            Ok(())
        };
        // Streaming block-by-block Q4 init: bit-for-bit identical to `quantize_q4_host(rng.fill_vec(...))`
        // without allocating an ephemeral multi-hundred-MiB FP32 Vec on large 2.5B-10B models!
        let upload_q4_rng =
            |rng: &mut SplitMix64, dst: BufferSlice, numel: usize, bound: f32| -> Result<()> {
                let layout = q4_layout(numel, gs)?;
                let mut buf = vec![0u8; layout.total_bytes];
                let mut block_vals = vec![0.0f32; gs];
                for b in 0..layout.num_blocks {
                    let start = b * gs;
                    let end = (start + gs).min(numel);
                    let len = end - start;
                    let mut max_abs = 0.0f32;
                    for val_slot in block_vals.iter_mut().take(len) {
                        let v = rng.uniform_sym(bound);
                        max_abs = max_abs.max(v.abs());
                        *val_slot = v;
                    }
                    let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
                    let scale_off = layout.scales_offset + b * 4;
                    buf[scale_off..scale_off + 4].copy_from_slice(&scale.to_le_bytes());
                    for (o, &val) in block_vals.iter().take(len).enumerate() {
                        let i = start + o;
                        let q = if scale == 0.0 {
                            8u8
                        } else {
                            ((val / scale).round().clamp(-8.0, 7.0) as i32 + 8) as u8
                        };
                        let byte_idx = i / 2;
                        if i.is_multiple_of(2) {
                            buf[byte_idx] = (buf[byte_idx] & 0xF0) | (q & 0x0F);
                        } else {
                            buf[byte_idx] = (buf[byte_idx] & 0x0F) | ((q & 0x0F) << 4);
                        }
                    }
                }
                unsafe { a.copy_htod_async(dst, &buf, stream)? };
                stream.synchronize()?;
                Ok(())
            };

        if !self.cfg.tie_embeddings {
            if self.cfg.q4_embeddings {
                upload_q4_rng(&mut rng, self.w_emb.w, self.w_emb.numel, 0.05)?;
            } else {
                let emb_vals = rng.fill_vec(self.w_emb.numel, 0.05);
                upload_f32(self.w_emb.w, &emb_vals)?;
                drop(emb_vals);
            }
        }

        let ones_d = vec![1.0f32; d];
        let ones_hd = vec![1.0f32; self.cfg.head_dim];
        for lp in &self.layers {
            upload_f32(lp.gamma1.w, &ones_d)?;
            upload_q4_rng(&mut rng, lp.w_qkv.w, lp.w_qkv.numel, bound_d)?;
            if let Some(qn) = lp.q_norm {
                upload_f32(qn.w, &ones_hd)?;
            }
            if let Some(kn) = lp.k_norm {
                upload_f32(kn.w, &ones_hd)?;
            }
            upload_q4_rng(&mut rng, lp.w_o.w, lp.w_o.numel, bound_dq * resid_scale)?;
            upload_f32(lp.gamma2.w, &ones_d)?;
            upload_q4_rng(&mut rng, lp.w_gate_up.w, lp.w_gate_up.numel, bound_d)?;
            upload_q4_rng(&mut rng, lp.w_down.w, lp.w_down.numel, bound_f * resid_scale)?;
        }
        upload_f32(self.gamma_final.w, &ones_d)?;
        upload_q4_rng(&mut rng, self.w_lm.w, self.w_lm.numel, bound_d)?;

        Ok(())
    }

    #[inline]
    pub fn config(&self) -> Transformer4BitConfig {
        self.cfg
    }

    /// Concrete [`RematPolicy`] resolved at engine creation (e.g. after `AutoBudget` selection).
    #[inline]
    pub fn effective_remat_policy(&self) -> RematPolicy {
        self.effective_remat_policy
    }

    /// Effective LM-head token chunk size selected for this engine.
    #[inline]
    pub fn effective_lm_head_chunk_tokens(&self) -> usize {
        self.effective_lm_head_chunk_tokens
    }

    #[inline]
    pub fn vram_stats(&self) -> TransformerVramStats {
        self.vram_stats
    }

    /// Combined GPU VRAM + Host DDR4 RAM statistics for this engine.
    #[inline]
    pub fn memory_stats(&self) -> TransformerMemoryStats {
        self.memory_stats
    }

    #[inline]
    pub fn arena(&self) -> &ThreeRegionArena {
        &self.arena
    }

    /// Exact byte size of the contiguous Region 1 model weights block (`[0..region1_weights_bytes)`).
    ///
    /// Identical between training and `inference_only` engines sharing the same architectural config,
    /// enabling single-DMA bulk weight transfer via [`Self::export_raw_weights`] and
    /// [`Self::import_raw_weights`].
    #[inline]
    pub fn region1_weights_bytes(&self) -> usize {
        self.vram_stats.region1_weights_bytes
    }

    /// Downloads the entire contiguous Region 1 weights block (`[0..region1_weights_bytes)`) in
    /// a single `copy_dtoh_async` + `stream.synchronize()` for zero-disk-thrashing freeze/unfreeze.
    pub fn export_raw_weights(&self, stream: &GpuStream) -> Result<Vec<u8>> {
        let len = self.vram_stats.region1_weights_bytes;
        let slice = self.arena.layout().weight_subslice(0, len)?;
        let mut buf = vec![0u8; len];
        // SAFETY: `stream.synchronize()` completes before `buf` is returned.
        unsafe {
            self.arena
                .arena()
                .copy_dtoh_async(&mut buf, slice, stream)?;
        }
        stream.synchronize()?;
        Ok(buf)
    }

    /// Uploads a contiguous Region 1 weights snapshot (produced by [`Self::export_raw_weights`])
    /// in a single `copy_htod_async` + `stream.synchronize()`, validating exact byte length and
    /// zeroing any optimizer states and persistent gradients on import.
    pub fn import_raw_weights(&mut self, bytes: &[u8], stream: &GpuStream) -> Result<()> {
        let expected = self.vram_stats.region1_weights_bytes;
        if bytes.len() != expected {
            return Err(CodegenError::InvalidLaunch(format!(
                "import_raw_weights byte length mismatch: expected {expected} bytes, got {}",
                bytes.len()
            )));
        }
        let slice = self.arena.layout().weight_subslice(0, expected)?;
        // SAFETY: `stream.synchronize()` completes before `bytes` borrow ends.
        unsafe {
            self.arena.arena().copy_htod_async(slice, bytes, stream)?;
        }
        stream.synchronize()?;
        self.zero_optimizer_states(stream)?;
        if self.has_persistent_grads() {
            self.zero_grads(stream)?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn offload(&self) -> Option<&CpuOffloadOptimizer> {
        match &self.optimizer {
            EngineOptimizer::CpuOffload(o) => Some(o),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn offload_mut(&mut self) -> Option<&mut CpuOffloadOptimizer> {
        match &mut self.optimizer {
            EngineOptimizer::CpuOffload(o) => Some(o),
            _ => None,
        }
    }

    #[inline]
    fn prefetch_param_if_offloaded(&mut self, ctx: &DeviceContext, param_id: usize) -> Result<()> {
        if let EngineOptimizer::CpuOffload(ref mut offload) = self.optimizer {
            offload.prefetch_param(ctx, self.arena.arena(), param_id)?;
        }
        Ok(())
    }

    #[inline]
    fn flush_offload_writebacks(&mut self) -> Result<()> {
        if let EngineOptimizer::CpuOffload(ref mut offload) = self.optimizer {
            offload.flush_writebacks()?;
        }
        Ok(())
    }

    /// Returns JIT & occupancy resource statistics for all compiled kernels in this engine.
    pub fn jit_kernel_stats(&self) -> Vec<TransformerKernelStat> {
        let mut stats = Vec::with_capacity(25);
        let mut push = |name: &'static str,
                        jit_stats: &JitStats,
                        occupancy: Option<OccupancyInfo>,
                        threads_per_block: u32,
                        smem_bytes: u32| {
            stats.push(TransformerKernelStat {
                name,
                jit_stats: jit_stats.clone(),
                occupancy,
                threads_per_block,
                smem_bytes,
            });
        };
        push(
            EMB_FWD_NAME,
            self.emb_fwd.jit_stats(),
            self.emb_fwd.occupancy(),
            TRANSFORMER_HELPER_THREADS,
            0,
        );
        if let Some(ref k) = self.emb_fwd_f16 {
            push(
                EMB_FWD_F16_NAME,
                k.jit_stats(),
                k.occupancy(),
                TRANSFORMER_HELPER_THREADS,
                0,
            );
        }
        if let Some(ref k) = self.emb_fwd_q4 {
            push(
                "embedding_fwd_q4",
                k.jit_stats(),
                k.occupancy(),
                EMBEDDING_Q4_THREADS,
                0,
            );
        }
        if let Some(ref k) = self.emb_fwd_q4_f16 {
            push(
                "embedding_fwd_q4_f16",
                k.jit_stats(),
                k.occupancy(),
                EMBEDDING_Q4_THREADS,
                0,
            );
        }
        if let Some(ref k) = self.emb_bwd {
            push(
                EMB_BWD_NAME,
                k.jit_stats(),
                k.occupancy(),
                TRANSFORMER_HELPER_THREADS,
                0,
            );
        }
        push(
            RMS_FWD_NAME,
            self.rmsnorm_fwd.jit_stats(),
            self.rmsnorm_fwd.occupancy(),
            TRANSFORMER_HELPER_THREADS,
            RmsNormFwdInvKernel::SMEM_BYTES,
        );
        if let Some(ref k) = self.rmsnorm_fwd_f16 {
            push(
                RMS_FWD_F16_NAME,
                k.jit_stats(),
                k.occupancy(),
                TRANSFORMER_HELPER_THREADS,
                RmsNormFwdInvF16Kernel::SMEM_BYTES,
            );
        }
        push(
            RESIDUAL_RMS_FWD_NAME,
            self.residual_rmsnorm_fwd.jit_stats(),
            self.residual_rmsnorm_fwd.occupancy(),
            TRANSFORMER_HELPER_THREADS,
            ResidualRmsNormFwdInvKernel::SMEM_BYTES,
        );
        if let Some(ref k) = self.residual_rmsnorm_fwd_f16 {
            push(
                RESIDUAL_RMS_FWD_F16_NAME,
                k.jit_stats(),
                k.occupancy(),
                TRANSFORMER_HELPER_THREADS,
                ResidualRmsNormFwdInvF16Kernel::SMEM_BYTES,
            );
        }
        if let Some(ref k) = self.rmsnorm_bwd {
            push(
                RMS_BWD_NAME,
                k.jit_stats(),
                k.occupancy(),
                TRANSFORMER_HELPER_THREADS,
                RmsNormBwdKernel::SMEM_BYTES,
            );
        }
        if let Some(ref k) = self.rmsnorm_bwd_f16 {
            push(
                RMS_BWD_F16_NAME,
                k.jit_stats(),
                k.occupancy(),
                TRANSFORMER_HELPER_THREADS,
                RmsNormBwdF16Kernel::SMEM_BYTES,
            );
        }
        push(
            SWIGLU_FWD_NAME,
            self.swiglu_fwd.jit_stats(),
            self.swiglu_fwd.occupancy(),
            TRANSFORMER_HELPER_THREADS,
            0,
        );
        if let Some(ref k) = self.swiglu_bwd {
            push(
                SWIGLU_BWD_NAME,
                k.jit_stats(),
                k.occupancy(),
                TRANSFORMER_HELPER_THREADS,
                0,
            );
        }
        if let Some(ref k) = self.swiglu_fwd_f16 {
            push(
                SWIGLU_FWD_F16_NAME,
                k.jit_stats(),
                k.occupancy(),
                TRANSFORMER_HELPER_THREADS,
                0,
            );
        }
        if let Some(ref k) = self.swiglu_bwd_f16 {
            push(
                SWIGLU_BWD_F16_NAME,
                k.jit_stats(),
                k.occupancy(),
                TRANSFORMER_HELPER_THREADS,
                0,
            );
        }
        if let Some(ref k) = self.add_inplace {
            push(
                ADD_INPLACE_NAME,
                k.jit_stats(),
                k.occupancy(),
                TRANSFORMER_HELPER_THREADS,
                0,
            );
        }
        if let Some(ref k) = self.sparse_ce {
            push(
                SPARSE_CE_NAME,
                k.jit_stats(),
                k.occupancy(),
                TRANSFORMER_HELPER_THREADS,
                SparseCrossEntropyFwdBwdKernel::SMEM_BYTES,
            );
        }
        push(
            "flash_attn_fwd",
            self.flash_fwd.jit_stats(),
            self.flash_fwd.occupancy(),
            FLASH_ATTN_THREADS,
            self.flash_fwd.smem_bytes(),
        );
        if let Some(ref k) = self.flash_bwd {
            push(
                "flash_attn_zero_dq",
                k.zero_dq_jit_stats(),
                k.zero_dq_occupancy(),
                FLASH_ATTN_THREADS,
                0,
            );
            push(
                "flash_attn_bwd_pre",
                k.preprocess_jit_stats(),
                occupancy_from_jit_stats(
                    self.cfg.arch,
                    FLASH_ATTN_THREADS,
                    k.preprocess_jit_stats(),
                    0,
                ),
                FLASH_ATTN_THREADS,
                0,
            );
            push(
                "flash_attn_bwd",
                k.jit_stats(),
                k.occupancy(),
                FLASH_ATTN_THREADS,
                k.smem_bytes(),
            );
        }
        if let Some(ref k) = self.flash_fwd_nope {
            push(
                "flash_attn_fwd_nope",
                k.jit_stats(),
                k.occupancy(),
                FLASH_ATTN_THREADS,
                k.smem_bytes(),
            );
        }
        if let Some(ref k) = self.flash_bwd_nope {
            push(
                "flash_attn_bwd_nope",
                k.jit_stats(),
                k.occupancy(),
                FLASH_ATTN_THREADS,
                k.smem_bytes(),
            );
        }
        if let Some(ref k) = self.strided_copy_2d {
            push(
                "strided_copy_2d",
                k.jit_stats(),
                k.occupancy(),
                TRANSFORMER_HELPER_THREADS,
                0,
            );
        }
        match &self.optimizer {
            EngineOptimizer::None => {}
            EngineOptimizer::Fp32 { f32_k, q4_k } => {
                push(
                    "adamw_f32",
                    f32_k.jit_stats(),
                    f32_k.occupancy(),
                    OPTIMIZER_THREADS,
                    0,
                );
                push(
                    "adamw_q4_stochastic",
                    q4_k.jit_stats(),
                    q4_k.occupancy(),
                    OPTIMIZER_THREADS,
                    0,
                );
            }
            EngineOptimizer::Quant8 { f32_k, q4_k } => {
                push(
                    "adamw_8bit_f32",
                    f32_k.jit_stats(),
                    f32_k.occupancy(),
                    OPTIMIZER_THREADS,
                    64,
                );
                let q4_smem = if self.cfg.q4_group_size > 32 { 96 } else { 64 };
                push(
                    "adamw_8bit_q4",
                    q4_k.jit_stats(),
                    q4_k.occupancy(),
                    OPTIMIZER_THREADS,
                    q4_smem,
                );
            }
            EngineOptimizer::Quant4 { f32_k, q4_k } => {
                push(
                    "adamw_4bit_f32",
                    f32_k.jit_stats(),
                    f32_k.occupancy(),
                    OPTIMIZER_THREADS,
                    64,
                );
                let q4_smem = if self.cfg.q4_group_size > 32 { 96 } else { 64 };
                push(
                    "adamw_4bit_q4",
                    q4_k.jit_stats(),
                    q4_k.occupancy(),
                    OPTIMIZER_THREADS,
                    q4_smem,
                );
            }
            EngineOptimizer::Adafactor {
                vec_k,
                factors_k,
                f32_mat_k,
                q4_mat_k,
            } => {
                push(
                    "adafactor_1d_f32",
                    vec_k.jit_stats(),
                    vec_k.occupancy(),
                    OPTIMIZER_THREADS,
                    0,
                );
                push(
                    "adafactor_reduce_2d",
                    factors_k.reduce_jit_stats(),
                    factors_k.reduce_occupancy(),
                    OPTIMIZER_THREADS,
                    1024,
                );
                push(
                    "adafactor_finalize_2d",
                    factors_k.finalize_jit_stats(),
                    factors_k.finalize_occupancy(),
                    OPTIMIZER_THREADS,
                    32,
                );
                push(
                    "adafactor_2d_f32",
                    f32_mat_k.jit_stats(),
                    f32_mat_k.occupancy(),
                    OPTIMIZER_THREADS,
                    0,
                );
                push(
                    "adafactor_2d_q4",
                    q4_mat_k.jit_stats(),
                    q4_mat_k.occupancy(),
                    OPTIMIZER_THREADS,
                    0,
                );
            }
            EngineOptimizer::CpuOffload(offload) => {
                for (name, st, occ, smem) in offload.kernel_jit_stats() {
                    push(name, st, occ, OPTIMIZER_THREADS, smem);
                }
            }
        }
        push(
            "gemm_q4_nt",
            self.gemm_q4_nt.jit_stats(),
            self.gemm_q4_nt.occupancy(),
            self.gemm_q4_nt.config().num_threads(),
            self.gemm_q4_nt.config().smem_bytes(),
        );
        if let Some(ref k) = self.gemm_q4_nt_f16 {
            push(
                "gemm_q4_nt_f16",
                k.jit_stats(),
                k.occupancy(),
                k.config().num_threads(),
                k.config().smem_bytes(),
            );
        }
        if let Some(ref k) = self.gemm_q4_nn {
            push(
                "gemm_q4_nn",
                k.jit_stats(),
                k.occupancy(),
                k.config().num_threads(),
                k.config().smem_bytes(),
            );
        }
        if let Some(ref k) = self.gemm_f32_tn {
            push(
                "gemm_f32_tn",
                k.jit_stats(),
                k.occupancy(),
                k.config().num_threads(),
                k.config().smem_bytes(),
            );
        }
        if let Some(ref k) = self.gemm_f32_tn_accum {
            push(
                "gemm_f32_tn_accum",
                k.jit_stats(),
                k.occupancy(),
                k.config().num_threads(),
                k.config().smem_bytes(),
            );
        }
        if let Some(ref k) = self.sparse_weighted_ce {
            push(
                "rl_sparse_weighted_ce_fwd_bwd",
                k.jit_stats(),
                k.occupancy(),
                RL_LOSS_THREADS,
                SparseWeightedCeFwdBwdKernel::SMEM_BYTES,
            );
        }
        if let Some(ref accum) = self.host_grad_accum {
            for (name, st, occ, smem) in accum.kernel_jit_stats() {
                push(name, st, occ, GRAD_ACCUM_THREADS, smem);
            }
        }
        if let Some(ref k) = self.rope_kv_append {
            push(
                "rope_split_kv_append_f16",
                k.jit_stats(),
                k.occupancy(),
                DECODE_THREADS,
                0,
            );
        }
        if let Some(ref k) = self.decode_attn {
            push(
                "decode_attn_gqa_f16kv",
                k.jit_stats(),
                k.occupancy(),
                DECODE_ATTN_THREADS,
                k.smem_bytes(),
            );
        }
        if let Some(ref k) = self.chunked_attn {
            push(
                "chunked_causal_attn_gqa_f16kv",
                k.jit_stats(),
                k.occupancy(),
                DECODE_ATTN_THREADS,
                k.smem_bytes(),
            );
        }
        if let Some(ref k) = self.qk_norm_kernel {
            push(
                "packed_qkv_qk_norm",
                k.jit_stats(),
                k.occupancy(),
                QK_NORM_THREADS,
                0,
            );
        }
        stats
    }

    fn validate_tokens(&self, token_ids: &[u32], target_ids: &[u32]) -> Result<()> {
        let t = self.cfg.num_tokens();
        if token_ids.len() != t || target_ids.len() != t {
            return Err(CodegenError::InvalidLaunch(format!(
                "expected {t} token_ids and target_ids (B={} * N={}), got {} and {}",
                self.cfg.batch_size,
                self.cfg.seq_len,
                token_ids.len(),
                target_ids.len()
            )));
        }
        let v = self.cfg.vocab_size as u32;
        if let Some(&bad) = token_ids.iter().find(|&&id| id >= v) {
            return Err(CodegenError::InvalidLaunch(format!(
                "token_id {bad} out of bounds for vocab_size {v}"
            )));
        }
        if let Some(&bad) = target_ids.iter().find(|&&id| id >= v) {
            return Err(CodegenError::InvalidLaunch(format!(
                "target_id {bad} out of bounds for vocab_size {v}"
            )));
        }
        Ok(())
    }

    fn validate_tokens_masked(&self, token_ids: &[u32], target_ids: &[u32]) -> Result<usize> {
        let t = self.cfg.num_tokens();
        if token_ids.len() != t || target_ids.len() != t {
            return Err(CodegenError::InvalidLaunch(format!(
                "expected {t} token_ids and target_ids (B={} * N={}), got {} and {}",
                self.cfg.batch_size,
                self.cfg.seq_len,
                token_ids.len(),
                target_ids.len()
            )));
        }
        let v = self.cfg.vocab_size as u32;
        if let Some(&bad) = token_ids.iter().find(|&&id| id >= v) {
            return Err(CodegenError::InvalidLaunch(format!(
                "token_id {bad} out of bounds for vocab_size {v}"
            )));
        }
        let mut valid_tokens = 0usize;
        for &id in target_ids {
            if id == IGNORE_TARGET_ID {
                continue;
            }
            if id >= v {
                return Err(CodegenError::InvalidLaunch(format!(
                    "target_id {id} out of bounds for vocab_size {v} (use IGNORE_TARGET_ID={} to mask)",
                    IGNORE_TARGET_ID
                )));
            }
            valid_tokens += 1;
        }
        Ok(valid_tokens)
    }

    fn ensure_sparse_ce(&mut self, ctx: &DeviceContext) -> Result<()> {
        if self.sparse_ce.is_none() {
            self.sparse_ce = Some(SparseCrossEntropyFwdBwdKernel::compile(ctx, self.cfg.arch)?);
        }
        Ok(())
    }

    fn ensure_sparse_weighted_ce(&mut self, ctx: &DeviceContext) -> Result<()> {
        if self.sparse_weighted_ce.is_none() {
            self.sparse_weighted_ce =
                Some(SparseWeightedCeFwdBwdKernel::compile(ctx, self.cfg.arch)?);
        }
        Ok(())
    }

    fn ensure_decode_kernels(&mut self, ctx: &DeviceContext) -> Result<()> {
        if self.rope_kv_append.is_none() {
            self.rope_kv_append = Some(RopeSplitKvAppendF16Kernel::compile(ctx, self.cfg.arch)?);
        }
        if self.decode_attn.is_none() {
            self.decode_attn = Some(DecodeAttnGqaF16KvKernel::compile(
                ctx,
                self.cfg.arch,
                self.cfg.head_dim as u32,
            )?);
        }
        Ok(())
    }

    fn ensure_chunked_attn_kernel(&mut self, ctx: &DeviceContext) -> Result<()> {
        if self.chunked_attn.is_none() {
            self.chunked_attn = Some(ChunkedCausalAttnGqaF16KvKernel::compile(
                ctx,
                self.cfg.arch,
                self.cfg.head_dim as u32,
            )?);
        }
        Ok(())
    }

    /// Allocates the host-resident (or sparse-disk-backed when `backing_path` is `Some`) FP16
    /// full-parameter gradient accumulator (`0 B` persistent VRAM) for multi-microbatch gradient
    /// accumulation and exact FP64 global L2 norm clipping.
    ///
    /// Returns the total host RAM bytes allocated by the accumulator:
    /// - RAM mode (`backing_path = None`): `sum(param_numel) * 2 + staging_bytes`.
    /// - Disk mode (`backing_path = Some(path)`): `staging_bytes + chunk_scratch_bytes`
    ///   (`<= 128 MiB`), while parameter gradients stream through the sparse file at `path`
    ///   (automatically unlinked on [`Self::drop_host_grad_accum`] or engine drop).
    pub fn init_host_grad_accum_with_backing(
        &mut self,
        ctx: &DeviceContext,
        max_host_bytes: Option<usize>,
        backing_path: Option<&Path>,
    ) -> Result<usize> {
        if self.cfg.inference_only {
            return Err(CodegenError::InvalidConfig(
                "init_host_grad_accum() is unavailable when inference_only=true".into(),
            ));
        }
        // Release any previously attached accumulator before allocating the new one so host RAM,
        // pinned buffers, and any prior backing file at the same path are cleaned up first.
        self.host_grad_accum = None;
        let accum = HostFp16GradAccum::new_with_backing(
            ctx,
            self.cfg.arch,
            &self.param_numels,
            max_host_bytes,
            backing_path,
        )?;
        let bytes = accum.total_host_bytes();
        self.host_grad_accum = Some(Box::new(accum));
        Ok(bytes)
    }

    /// Allocates the host-resident FP16 full-parameter gradient accumulator (`0 B` persistent VRAM)
    /// for multi-microbatch gradient accumulation and exact FP64 global L2 norm clipping.
    ///
    /// Returns the total host RAM bytes allocated (gradients + reusable pinned staging buffer).
    pub fn init_host_grad_accum(
        &mut self,
        ctx: &DeviceContext,
        max_host_bytes: Option<usize>,
    ) -> Result<usize> {
        self.init_host_grad_accum_with_backing(ctx, max_host_bytes, None)
    }

    /// Releases the host-resident FP16 gradient accumulator, freeing its host memory and unlinking
    /// any disk backing file immediately.
    pub fn drop_host_grad_accum(&mut self) {
        self.host_grad_accum = None;
    }

    /// Returns `true` if a [`HostFp16GradAccum`] is currently attached to this engine.
    #[inline]
    pub fn has_host_grad_accum(&self) -> bool {
        self.host_grad_accum.is_some()
    }

    /// Returns total host RAM bytes held by the attached [`HostFp16GradAccum`], or `0` if none.
    #[inline]
    pub fn host_grad_accum_bytes(&self) -> usize {
        self.host_grad_accum
            .as_ref()
            .map_or(0, |a| a.total_host_bytes())
    }

    /// Returns disk backing file size in bytes held by the attached [`HostFp16GradAccum`],
    /// or `0` if none or RAM-backed.
    #[inline]
    pub fn host_grad_accum_disk_bytes(&self) -> u64 {
        self.host_grad_accum
            .as_ref()
            .map_or(0, |a| a.disk_backing_bytes())
    }

    /// Number of microbatches currently accumulated in the attached [`HostFp16GradAccum`].
    #[inline]
    pub fn accumulated_microbatches(&self) -> usize {
        self.host_grad_accum
            .as_ref()
            .map_or(0, |a| a.microbatch_count())
    }

    /// Zeroes all accumulated host FP16 gradients without reallocating host memory.
    pub fn zero_accumulated_grads(&mut self) -> Result<()> {
        let accum = self.host_grad_accum.as_mut().ok_or_else(|| {
            CodegenError::InvalidLaunch(
                "host gradient accumulator not initialized; call init_host_grad_accum() first".into(),
            )
        })?;
        accum.try_zero_grads()
    }

    #[inline]
    fn layer_is_saved(&self, layer_idx: usize) -> bool {
        self.slot_offsets.layer_work[layer_idx].is_some()
    }

    fn resolve_layer_work(&self, slot_idx: usize, layer_idx: usize) -> Result<LayerWorkBuffers> {
        if self.cfg.inference_only {
            let x_alt_r = self
                .slot_offsets
                .x_alt
                .expect("x_alt allocated in inference_only mode");
            let x_alt = self
                .arena
                .layout()
                .slot_subslice(slot_idx, x_alt_r.0, x_alt_r.1)?;
            let inv_rms = self.arena.layout().slot_subslice(
                slot_idx,
                self.slot_offsets.inv_rms_final.0,
                self.slot_offsets.inv_rms_final.1,
            )?;
            let gate_up_bytes = self.cfg.num_tokens()
                * (2 * self.cfg.d_ffn)
                * if self.cfg.f16_gate_up { 2 } else { 4 };
            return Ok(LayerWorkBuffers {
                inv_rms1: inv_rms,
                x_norm1: None,
                qkv: self.tmp.dqkv,
                attn_o: self.tmp.d_x,
                attn_lse: self.tmp.d_vec,
                x_mid: x_alt,
                inv_rms2: inv_rms,
                x_norm2: None,
                gate_up: self.tmp.d_gate_up.subslice(0, gate_up_bytes)?,
                swiglu: None,
            });
        }
        if let Some(ref lw) = self.slot_offsets.layer_work[layer_idx] {
            lw.resolve_slot(&self.arena, slot_idx)
        } else {
            Ok(self
                .tmp
                .ckpt_work
                .expect("ckpt_work allocated when any layer is checkpointed"))
        }
    }

    fn resolve_layer_x_in(&self, slot_idx: usize, layer_idx: usize) -> Result<BufferSlice> {
        let r = self.slot_offsets.layer_x_in[layer_idx];
        Ok(self.arena.layout().slot_subslice(slot_idx, r.0, r.1)?)
    }

    /// Runs the full forward stack (`EmbeddingFwd` -> all `n_layers` -> `Final RMSNorm`), fusing
    /// ALL `2 * n_layers` residual-add + RMSNorm boundaries into single-pass
    /// [`ResidualRmsNormFwdInvKernel`] launches (zero `AddInplace` launches in forward!).
    ///
    /// Upon return, `self.tmp.x_norm` holds the final normalized hidden state `[T, D]` and
    /// `inv_rms_final` holds its `inv_rms [T]`.
    fn forward_all_layers(
        &self,
        stream: &GpuStream,
        slot_idx: usize,
        tok_slice: BufferSlice,
        x_final_in: BufferSlice,
        inv_rms_final: BufferSlice,
        mut prof: Option<&mut StepProfiler<'_>>,
    ) -> Result<()> {
        let a = self.arena.arena();
        let t = self.cfg.num_tokens() as u32;
        let d = self.cfg.d_model as u32;
        let d_q = self.cfg.d_q() as u32;
        let d_qkv = self.cfg.d_qkv() as u32;
        let f = self.cfg.d_ffn as u32;
        let two_f = 2 * f;

        // Embedding Forward -> layer 0 x_in (FP32 or F16, from FP32 or Q4 w_emb)
        let x0 = self.resolve_layer_x_in(slot_idx, 0)?;
        if let Some(ref k) = self.emb_fwd_q4_f16 {
            k.launch(
                a,
                stream,
                self.w_emb.w,
                tok_slice,
                x0,
                t,
                self.cfg.vocab_size as u32,
                d,
            )?;
        } else if let Some(ref k) = self.emb_fwd_q4 {
            k.launch(
                a,
                stream,
                self.w_emb.w,
                tok_slice,
                x0,
                t,
                self.cfg.vocab_size as u32,
                d,
            )?;
        } else if let Some(ref k) = self.emb_fwd_f16 {
            k.launch(a, stream, self.w_emb.w, tok_slice, x0, t, d)?;
        } else {
            self.emb_fwd
                .launch(a, stream, self.w_emb.w, tok_slice, x0, t, d)?;
        }

        // Initial RMSNorm 1 for layer 0 (layers 1..n_layers + final norm are fused into the
        // preceding layer's ResidualRmsNormFwdInvKernel!)
        let work0 = self.resolve_layer_work(slot_idx, 0)?;
        let x_norm1_0 = work0.x_norm1.unwrap_or(self.tmp.x_norm);
        if let Some(ref k) = self.rmsnorm_fwd_f16 {
            k.launch(
                a,
                stream,
                x0,
                self.layers[0].gamma1.w,
                x_norm1_0,
                work0.inv_rms1,
                t,
                d,
                self.cfg.rms_eps,
            )?;
        } else {
            self.rmsnorm_fwd.launch(
                a,
                stream,
                x0,
                self.layers[0].gamma1.w,
                x_norm1_0,
                work0.inv_rms1,
                t,
                d,
                self.cfg.rms_eps,
            )?;
        }
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::NormsSwiglu)?;
        }

        for l in 0..self.cfg.n_layers {
            let lp = &self.layers[l];
            let x_in = self.resolve_layer_x_in(slot_idx, l)?;
            let work = self.resolve_layer_work(slot_idx, l)?;
            let x_norm1 = work.x_norm1.unwrap_or(self.tmp.x_norm);

            // 1. Fused QKV projection (single wide Q4 NT GEMM -> [T, D_q + 2*D_kv])
            self.gemm_q4_nt.launch(
                a,
                stream,
                &GemmQ4LaunchArgs::gemm_2d(x_norm1, lp.w_qkv.w, work.qkv, None, t, d_qkv, d),
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::FwdGemm)?;
            }

            // 1b. Optional Qwen3 per-head QK-RMSNorm in-place on packed QKV before RoPE / attention
            if let Some(ref qk_k) = self.qk_norm_kernel {
                let qn = lp.q_norm.expect("q_norm allocated when qk_norm=true").w;
                let kn = lp.k_norm.expect("k_norm allocated when qk_norm=true").w;
                qk_k.launch(
                    a,
                    stream,
                    &PackedQkvQkNormLaunchArgs {
                        qkv: work.qkv,
                        q_norm: qn,
                        k_norm: kn,
                        num_tokens: t,
                        n_heads: self.cfg.n_heads as u32,
                        n_kv_heads: self.cfg.n_kv_heads as u32,
                        head_dim: self.cfg.head_dim as u32,
                        rms_eps: self.cfg.rms_eps,
                    },
                )?;
                if let Some(p) = prof.as_deref_mut() {
                    p.mark(ProfBucket::NormsSwiglu)?;
                }
            }

            // 2. Causal RoPE FlashAttention-2 Forward (zero-copy strided packed QKV Bnhd)
            let (q_v, k_v, v_v, qkv_strides) = flash_attn_packed_qkv_views(
                work.qkv,
                self.cfg.n_heads as u32,
                self.cfg.n_kv_heads as u32,
                self.cfg.head_dim as u32,
            )?;
            let mut attn_args = FlashAttnFwdLaunchArgs::new(
                q_v,
                k_v,
                v_v,
                work.attn_o,
                work.attn_lse,
                self.cfg.batch_size as u32,
                self.cfg.n_heads as u32,
                self.cfg.n_kv_heads as u32,
                self.cfg.seq_len as u32,
                self.cfg.head_dim as u32,
            );
            attn_args.rope_theta = self.cfg.rope_theta;
            let fa_fwd = if self.cfg.is_nope_layer(l) {
                self.flash_fwd_nope.as_ref().unwrap_or(&self.flash_fwd)
            } else {
                &self.flash_fwd
            };
            fa_fwd.launch_with_strides(a, stream, &attn_args, Some(qkv_strides))?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::FwdAttn)?;
            }

            // 3. O projection (Q4 NT: [T, D_q] @ [D, D_q]^T -> [T, D] in tmp.d_branch)
            self.gemm_q4_nt.launch(
                a,
                stream,
                &GemmQ4LaunchArgs::gemm_2d(
                    work.attn_o,
                    lp.w_o.w,
                    self.tmp.d_branch,
                    None,
                    t,
                    d,
                    d_q,
                ),
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::FwdGemm)?;
            }

            // 4. Fused Residual 1 + RMSNorm 2: work.x_mid = x_in + tmp.d_branch; x_norm2 = rmsnorm(x_mid)
            let x_norm2 = work.x_norm2.unwrap_or(self.tmp.x_norm);
            if let Some(ref k) = self.residual_rmsnorm_fwd_f16 {
                k.launch(
                    a,
                    stream,
                    x_in,
                    self.tmp.d_branch,
                    lp.gamma2.w,
                    work.x_mid,
                    x_norm2,
                    work.inv_rms2,
                    t,
                    d,
                    self.cfg.rms_eps,
                )?;
            } else {
                self.residual_rmsnorm_fwd.launch(
                    a,
                    stream,
                    x_in,
                    self.tmp.d_branch,
                    lp.gamma2.w,
                    work.x_mid,
                    x_norm2,
                    work.inv_rms2,
                    t,
                    d,
                    self.cfg.rms_eps,
                )?;
            }
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::NormsSwiglu)?;
            }

            // 5. Fused Gate+Up projection (single wide Q4 NT GEMM -> [T, 2*F] FP32 or F16)
            let gate_up_args =
                GemmQ4LaunchArgs::gemm_2d(x_norm2, lp.w_gate_up.w, work.gate_up, None, t, two_f, d);
            if let Some(ref gemm_f16) = self.gemm_q4_nt_f16 {
                gemm_f16.launch(a, stream, &gate_up_args)?;
            } else {
                self.gemm_q4_nt.launch(a, stream, &gate_up_args)?;
            }
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::FwdGemm)?;
            }

            // 6. Fused SwiGLU Forward on interleaved-row [T, 2*F] -> [T, F]
            let swiglu_dst = work.swiglu.unwrap_or(self.tmp.swiglu);
            if let Some(ref swi_f16) = self.swiglu_fwd_f16 {
                swi_f16.launch(a, stream, work.gate_up, swiglu_dst, t, f)?;
            } else {
                self.swiglu_fwd
                    .launch(a, stream, work.gate_up, swiglu_dst, t, f)?;
            }
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::NormsSwiglu)?;
            }

            // 7. Down projection (Q4 NT) -> tmp.d_branch ([T, D] FP32)
            let x_next = if l + 1 < self.cfg.n_layers {
                self.resolve_layer_x_in(slot_idx, l + 1)?
            } else {
                x_final_in
            };
            self.gemm_q4_nt.launch(
                a,
                stream,
                &GemmQ4LaunchArgs::gemm_2d(
                    swiglu_dst,
                    lp.w_down.w,
                    self.tmp.d_branch,
                    None,
                    t,
                    d,
                    f,
                ),
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::FwdGemm)?;
            }

            // 8. Fused Residual 2 + Next Layer RMSNorm 1 (or Final RMSNorm on last layer!)
            let (next_gamma, next_y_norm, next_inv_rms) = if l + 1 < self.cfg.n_layers {
                let next_work = self.resolve_layer_work(slot_idx, l + 1)?;
                (
                    self.layers[l + 1].gamma1.w,
                    next_work.x_norm1.unwrap_or(self.tmp.x_norm),
                    next_work.inv_rms1,
                )
            } else {
                (self.gamma_final.w, self.tmp.x_norm, inv_rms_final)
            };
            if let Some(ref k) = self.residual_rmsnorm_fwd_f16 {
                k.launch(
                    a,
                    stream,
                    work.x_mid,
                    self.tmp.d_branch,
                    next_gamma,
                    x_next,
                    next_y_norm,
                    next_inv_rms,
                    t,
                    d,
                    self.cfg.rms_eps,
                )?;
            } else {
                self.residual_rmsnorm_fwd.launch(
                    a,
                    stream,
                    work.x_mid,
                    self.tmp.d_branch,
                    next_gamma,
                    x_next,
                    next_y_norm,
                    next_inv_rms,
                    t,
                    d,
                    self.cfg.rms_eps,
                )?;
            }
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::NormsSwiglu)?;
            }
        }

        Ok(())
    }

    /// Recomputes a checkpointed layer's activations into transient `work` during backward,
    /// leaving `x_norm2` in `self.tmp.x_norm` and `swiglu` in `self.tmp.swiglu` (skips Down +
    /// Residual 2). Uses fused [`ResidualRmsNormFwdInvKernel`] for the mid-layer boundary.
    fn recompute_layer(
        &self,
        stream: &GpuStream,
        layer_idx: usize,
        x_in: BufferSlice,
        work: LayerWorkBuffers,
        mut prof: Option<&mut StepProfiler<'_>>,
    ) -> Result<()> {
        let a = self.arena.arena();
        let lp = &self.layers[layer_idx];
        let t = self.cfg.num_tokens() as u32;
        let d = self.cfg.d_model as u32;
        let d_q = self.cfg.d_q() as u32;
        let d_qkv = self.cfg.d_qkv() as u32;
        let f = self.cfg.d_ffn as u32;
        let two_f = 2 * f;

        // 1. RMSNorm 1 -> tmp.x_norm
        if let Some(ref k) = self.rmsnorm_fwd_f16 {
            k.launch(
                a,
                stream,
                x_in,
                lp.gamma1.w,
                self.tmp.x_norm,
                work.inv_rms1,
                t,
                d,
                self.cfg.rms_eps,
            )?;
        } else {
            self.rmsnorm_fwd.launch(
                a,
                stream,
                x_in,
                lp.gamma1.w,
                self.tmp.x_norm,
                work.inv_rms1,
                t,
                d,
                self.cfg.rms_eps,
            )?;
        }
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::NormsSwiglu)?;
        }

        // 2. Fused QKV projection
        self.gemm_q4_nt.launch(
            a,
            stream,
            &GemmQ4LaunchArgs::gemm_2d(self.tmp.x_norm, lp.w_qkv.w, work.qkv, None, t, d_qkv, d),
        )?;
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::FwdGemm)?;
        }

        // 2b. Optional Qwen3 per-head QK-RMSNorm in-place on packed QKV
        if let Some(ref qk_k) = self.qk_norm_kernel {
            let qn = lp.q_norm.expect("q_norm allocated when qk_norm=true").w;
            let kn = lp.k_norm.expect("k_norm allocated when qk_norm=true").w;
            qk_k.launch(
                a,
                stream,
                &PackedQkvQkNormLaunchArgs {
                    qkv: work.qkv,
                    q_norm: qn,
                    k_norm: kn,
                    num_tokens: t,
                    n_heads: self.cfg.n_heads as u32,
                    n_kv_heads: self.cfg.n_kv_heads as u32,
                    head_dim: self.cfg.head_dim as u32,
                    rms_eps: self.cfg.rms_eps,
                },
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::NormsSwiglu)?;
            }
        }

        // 3. Causal RoPE FlashAttention-2 Forward
        let (q_v, k_v, v_v, qkv_strides) = flash_attn_packed_qkv_views(
            work.qkv,
            self.cfg.n_heads as u32,
            self.cfg.n_kv_heads as u32,
            self.cfg.head_dim as u32,
        )?;
        let mut attn_args = FlashAttnFwdLaunchArgs::new(
            q_v,
            k_v,
            v_v,
            work.attn_o,
            work.attn_lse,
            self.cfg.batch_size as u32,
            self.cfg.n_heads as u32,
            self.cfg.n_kv_heads as u32,
            self.cfg.seq_len as u32,
            self.cfg.head_dim as u32,
        );
        attn_args.rope_theta = self.cfg.rope_theta;
        let fa_fwd = if self.cfg.is_nope_layer(layer_idx) {
            self.flash_fwd_nope.as_ref().unwrap_or(&self.flash_fwd)
        } else {
            &self.flash_fwd
        };
        fa_fwd.launch_with_strides(a, stream, &attn_args, Some(qkv_strides))?;
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::FwdAttn)?;
        }

        // 4. O projection ([T, D_q] @ [D, D_q]^T -> [T, D] in tmp.d_branch)
        self.gemm_q4_nt.launch(
            a,
            stream,
            &GemmQ4LaunchArgs::gemm_2d(
                work.attn_o,
                lp.w_o.w,
                self.tmp.d_branch,
                None,
                t,
                d,
                d_q,
            ),
        )?;
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::FwdGemm)?;
        }

        // 5. Fused Residual 1 + RMSNorm 2 -> work.x_mid (FP32 or F16) & tmp.x_norm (FP32)
        if let Some(ref k) = self.residual_rmsnorm_fwd_f16 {
            k.launch(
                a,
                stream,
                x_in,
                self.tmp.d_branch,
                lp.gamma2.w,
                work.x_mid,
                self.tmp.x_norm,
                work.inv_rms2,
                t,
                d,
                self.cfg.rms_eps,
            )?;
        } else {
            self.residual_rmsnorm_fwd.launch(
                a,
                stream,
                x_in,
                self.tmp.d_branch,
                lp.gamma2.w,
                work.x_mid,
                self.tmp.x_norm,
                work.inv_rms2,
                t,
                d,
                self.cfg.rms_eps,
            )?;
        }
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::NormsSwiglu)?;
        }

        // 6. Fused Gate+Up projection (FP32 or F16)
        let gate_up_args = GemmQ4LaunchArgs::gemm_2d(
            self.tmp.x_norm,
            lp.w_gate_up.w,
            work.gate_up,
            None,
            t,
            two_f,
            d,
        );
        if let Some(ref gemm_f16) = self.gemm_q4_nt_f16 {
            gemm_f16.launch(a, stream, &gate_up_args)?;
        } else {
            self.gemm_q4_nt.launch(a, stream, &gate_up_args)?;
        }
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::FwdGemm)?;
        }

        // 7. Fused SwiGLU Forward -> tmp.swiglu
        if let Some(ref swi_f16) = self.swiglu_fwd_f16 {
            swi_f16.launch(a, stream, work.gate_up, self.tmp.swiglu, t, f)?;
        } else {
            self.swiglu_fwd
                .launch(a, stream, work.gate_up, self.tmp.swiglu, t, f)?;
        }
        if let Some(p) = prof {
            p.mark(ProfBucket::NormsSwiglu)?;
        }

        Ok(())
    }

    /// Evaluates forward pass + mean cross-entropy loss without modifying weights, gradients,
    /// or optimizer state (used for evaluation and finite-difference gradient checks).
    pub fn eval_loss(
        &mut self,
        ctx: &DeviceContext,
        token_ids: &[u32],
        target_ids: &[u32],
    ) -> Result<f32> {
        self.validate_tokens(token_ids, target_ids)?;
        self.ensure_sparse_ce(ctx)?;
        let stream = ctx.compute_stream();
        let a = self.arena.arena();
        let slot_idx = 0usize;

        let tok_slice = self.arena.layout().slot_subslice(
            slot_idx,
            self.slot_offsets.token_ids.0,
            self.slot_offsets.token_ids.1,
        )?;
        let tgt_slice = self.arena.layout().slot_subslice(
            slot_idx,
            self.slot_offsets.target_ids.0,
            self.slot_offsets.target_ids.1,
        )?;
        let x_final_in = self.arena.layout().slot_subslice(
            slot_idx,
            self.slot_offsets.x_final_in.0,
            self.slot_offsets.x_final_in.1,
        )?;
        let inv_rms_final = self.arena.layout().slot_subslice(
            slot_idx,
            self.slot_offsets.inv_rms_final.0,
            self.slot_offsets.inv_rms_final.1,
        )?;

        a.memset_zero_async(self.tmp.loss_scalar, stream)?;
        unsafe {
            a.copy_htod_async(tok_slice, u32_as_bytes(token_ids), stream)?;
            a.copy_htod_async(tgt_slice, u32_as_bytes(target_ids), stream)?;
        }

        self.forward_all_layers(stream, slot_idx, tok_slice, x_final_in, inv_rms_final, None)?;

        let t = self.cfg.num_tokens();
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;

        let chunk_t = self.effective_lm_head_chunk_tokens;
        let inv_total = 1.0f32 / (t as f32);
        let mut chunk_start = 0usize;
        while chunk_start < t {
            let cur_t = (t - chunk_start).min(chunk_t);
            let x_chunk = self.tmp.x_norm.subslice(chunk_start * d * 4, cur_t * d * 4)?;
            let tgt_chunk = tgt_slice.subslice(chunk_start * 4, cur_t * 4)?;
            let logits_chunk = self.tmp.logits.subslice(0, cur_t * v * 4)?;

            self.gemm_q4_nt.launch(
                a,
                stream,
                &GemmQ4LaunchArgs::gemm_2d(
                    x_chunk,
                    self.w_lm.w,
                    logits_chunk,
                    None,
                    cur_t as u32,
                    v as u32,
                    d as u32,
                ),
            )?;
            self.sparse_ce
                .as_ref()
                .expect("sparse_ce compiled")
                .launch(
                    a,
                    stream,
                    logits_chunk,
                    tgt_chunk,
                    self.tmp.loss_scalar,
                    cur_t as u32,
                    v as u32,
                    inv_total,
                )?;
            chunk_start += cur_t;
        }

        let mut loss_bytes = [0u8; 4];
        unsafe {
            a.copy_dtoh_async(&mut loss_bytes, self.tmp.loss_scalar, stream)?;
        }
        stream.synchronize()?;
        Ok(f32::from_le_bytes(loss_bytes))
    }

    /// Evaluates forward pass and exact per-token `log_softmax(z_t)[target_t]` and Shannon entropy
    /// `-sum_v p_v * ln(p_v)` without mutating weights, gradients, or optimizer states.
    ///
    /// Targets equal to [`IGNORE_TARGET_ID`] (`u32::MAX`) are masked (`logprob = 0.0`,
    /// `entropy = 0.0`, excluded from `mean_loss`).
    pub fn eval_token_logprobs(
        &mut self,
        ctx: &DeviceContext,
        token_ids: &[u32],
        target_ids: &[u32],
    ) -> Result<EvalLogprobsResult> {
        let valid_tokens = self.validate_tokens_masked(token_ids, target_ids)?;
        self.ensure_sparse_weighted_ce(ctx)?;

        let stream = ctx.compute_stream();
        let a = self.arena.arena();
        let slot_idx = 0usize;
        let t = self.cfg.num_tokens();
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;

        let tok_slice = self.arena.layout().slot_subslice(
            slot_idx,
            self.slot_offsets.token_ids.0,
            self.slot_offsets.token_ids.1,
        )?;
        let tgt_slice = self.arena.layout().slot_subslice(
            slot_idx,
            self.slot_offsets.target_ids.0,
            self.slot_offsets.target_ids.1,
        )?;
        let x_final_in = self.arena.layout().slot_subslice(
            slot_idx,
            self.slot_offsets.x_final_in.0,
            self.slot_offsets.x_final_in.1,
        )?;
        let inv_rms_final = self.arena.layout().slot_subslice(
            slot_idx,
            self.slot_offsets.inv_rms_final.0,
            self.slot_offsets.inv_rms_final.1,
        )?;

        a.memset_zero_async(self.tmp.loss_scalar, stream)?;
        unsafe {
            a.copy_htod_async(tok_slice, u32_as_bytes(token_ids), stream)?;
            a.copy_htod_async(tgt_slice, u32_as_bytes(target_ids), stream)?;
        }

        self.forward_all_layers(stream, slot_idx, tok_slice, x_final_in, inv_rms_final, None)?;

        // Reuse dead `tmp.d_x` for `[T]` token_weights, logprobs_out, and entropy_out (0 B extra VRAM).
        // Uploaded strictly AFTER `forward_all_layers` so `inference_only` mode can safely use
        // `tmp.d_x` as its `attn_o` scratch buffer during layer forward!
        let stride = (t * 4).div_ceil(16) * 16;
        let w_slice = self.tmp.d_x.subslice(0, t * 4)?;
        let lp_slice = self.tmp.d_x.subslice(stride, t * 4)?;
        let ent_slice = self.tmp.d_x.subslice(2 * stride, t * 4)?;
        let inv_valid = if valid_tokens > 0 {
            1.0f32 / (valid_tokens as f32)
        } else {
            0.0f32
        };
        let uniform_weights = vec![inv_valid; t];
        unsafe {
            a.copy_htod_async(w_slice, f32_as_bytes(&uniform_weights), stream)?;
        }

        let chunk_t = self.effective_lm_head_chunk_tokens;
        let sw_ce = self
            .sparse_weighted_ce
            .as_ref()
            .expect("sparse_weighted_ce compiled");
        let mut chunk_start = 0usize;
        while chunk_start < t {
            let cur_t = (t - chunk_start).min(chunk_t);
            let x_chunk = self.tmp.x_norm.subslice(chunk_start * d * 4, cur_t * d * 4)?;
            let tgt_chunk = tgt_slice.subslice(chunk_start * 4, cur_t * 4)?;
            let w_chunk = w_slice.subslice(chunk_start * 4, cur_t * 4)?;
            let lp_chunk = lp_slice.subslice(chunk_start * 4, cur_t * 4)?;
            let ent_chunk = ent_slice.subslice(chunk_start * 4, cur_t * 4)?;
            let logits_chunk = self.tmp.logits.subslice(0, cur_t * v * 4)?;

            self.gemm_q4_nt.launch(
                a,
                stream,
                &GemmQ4LaunchArgs::gemm_2d(
                    x_chunk,
                    self.w_lm.w,
                    logits_chunk,
                    None,
                    cur_t as u32,
                    v as u32,
                    d as u32,
                ),
            )?;
            sw_ce.launch(
                a,
                stream,
                logits_chunk,
                tgt_chunk,
                w_chunk,
                lp_chunk,
                ent_chunk,
                self.tmp.loss_scalar,
                cur_t as u32,
                v as u32,
                false,
            )?;
            chunk_start += cur_t;
        }

        let mut loss_bytes = [0u8; 4];
        let mut lp_bytes = vec![0u8; t * 4];
        let mut ent_bytes = vec![0u8; t * 4];
        unsafe {
            a.copy_dtoh_async(&mut loss_bytes, self.tmp.loss_scalar, stream)?;
            a.copy_dtoh_async(&mut lp_bytes, lp_slice, stream)?;
            a.copy_dtoh_async(&mut ent_bytes, ent_slice, stream)?;
        }
        stream.synchronize()?;

        let logprobs = lp_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let entropies = ent_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        Ok(EvalLogprobsResult {
            mean_loss: f32::from_le_bytes(loss_bytes),
            logprobs,
            entropies,
            valid_tokens,
        })
    }

    /// Evaluates mean cross-entropy loss over non-ignored targets (`target_id != IGNORE_TARGET_ID`).
    pub fn eval_loss_masked(
        &mut self,
        ctx: &DeviceContext,
        token_ids: &[u32],
        target_ids: &[u32],
    ) -> Result<f32> {
        Ok(self.eval_token_logprobs(ctx, token_ids, target_ids)?.mean_loss)
    }

    /// Runs full forward + backward pass populating all Region 1 `grad_acc` buffers (without
    /// applying optimizer updates) and returns mean cross-entropy loss.
    ///
    /// Returns an error if `streaming_optimizer` is enabled (since weight gradients are consumed
    /// inline by `AdamW` and not retained in Region 1; use [`Self::train_step`] or
    /// [`Self::train_step_profiled`] instead).
    pub fn forward_backward(
        &mut self,
        ctx: &DeviceContext,
        token_ids: &[u32],
        target_ids: &[u32],
    ) -> Result<f32> {
        if self.cfg.inference_only {
            return Err(CodegenError::InvalidConfig(
                "forward_backward() is unavailable when inference_only=true".into(),
            ));
        }
        if self.cfg.streaming_optimizer {
            return Err(CodegenError::InvalidLaunch(
                "forward_backward() is unsupported when streaming_optimizer=true (gradients are consumed inline in Region 3; call train_step or train_step_profiled)".into(),
            ));
        }
        self.validate_tokens(token_ids, target_ids)?;
        self.forward_backward_async(ctx, token_ids, target_ids, None, None)?;
        let stream = ctx.compute_stream();
        let a = self.arena.arena();
        let mut loss_bytes = [0u8; 4];
        unsafe {
            a.copy_dtoh_async(&mut loss_bytes, self.tmp.loss_scalar, stream)?;
        }
        stream.synchronize()?;
        Ok(f32::from_le_bytes(loss_bytes))
    }

    #[inline]
    fn step_param_f32(
        &mut self,
        ctx: &DeviceContext,
        p: ParamBuffers,
        grad: BufferSlice,
        opt: AdamWParams,
        next_prefetch_param_id: Option<usize>,
    ) -> Result<()> {
        let stream = ctx.compute_stream();
        let arena = self.arena.arena();
        match &mut self.optimizer {
            EngineOptimizer::None => Err(CodegenError::InvalidConfig(
                "optimizer step is unavailable when inference_only=true".into(),
            )),
            EngineOptimizer::Fp32 { f32_k, .. } => f32_k.launch(
                arena,
                stream,
                &AdamWF32LaunchArgs {
                    w: p.w,
                    grad,
                    m: p.m,
                    v: p.v,
                    numel: p.numel as u32,
                    params: opt,
                },
            ),
            EngineOptimizer::Quant8 { f32_k, .. } => f32_k.launch(
                arena,
                stream,
                &AdamWQuantF32LaunchArgs::full(p.w, grad, p.m, p.v, p.numel as u32, opt),
            ),
            EngineOptimizer::Quant4 { f32_k, .. } => f32_k.launch(
                arena,
                stream,
                &AdamWQuantF32LaunchArgs::full(p.w, grad, p.m, p.v, p.numel as u32, opt),
            ),
            EngineOptimizer::Adafactor {
                vec_k,
                factors_k,
                f32_mat_k,
                ..
            } => {
                if p.v.len > 0 {
                    let scratch = self
                        .tmp
                        .adafactor_scratch
                        .expect("adafactor_scratch allocated for Adafactor");
                    factors_k.launch(
                        arena,
                        stream,
                        &AdafactorFactors2DLaunchArgs {
                            grad,
                            v_r: p.m,
                            v_c: p.v,
                            scratch,
                            rows: p.rows as u32,
                            cols: p.cols as u32,
                            params: opt,
                        },
                    )?;
                    let mean_vr = AdafactorFactors2DKernel::mean_vr_slice(scratch, p.rows, p.cols)?;
                    f32_mat_k.launch(
                        arena,
                        stream,
                        &Adafactor2DF32LaunchArgs {
                            w: p.w,
                            grad,
                            v_r: p.m,
                            v_c: p.v,
                            mean_vr,
                            rows: p.rows as u32,
                            cols: p.cols as u32,
                            params: opt,
                        },
                    )
                } else {
                    vec_k.launch(
                        arena,
                        stream,
                        &Adafactor1DLaunchArgs {
                            w: p.w,
                            grad,
                            v: p.m,
                            numel: p.numel as u32,
                            params: opt,
                        },
                    )
                }
            }
            EngineOptimizer::CpuOffload(offload) => offload.step_param(
                ctx,
                arena,
                p.param_id,
                p.w,
                grad,
                false,
                opt,
                next_prefetch_param_id,
            ),
        }
    }

    #[inline]
    fn step_param_q4(
        &mut self,
        ctx: &DeviceContext,
        p: ParamBuffers,
        grad: BufferSlice,
        opt: AdamWParams,
        tensor_idx: u32,
        next_prefetch_param_id: Option<usize>,
    ) -> Result<()> {
        let mut p_opt = opt;
        p_opt.rng_seed = opt
            .rng_seed
            .wrapping_add(tensor_idx.wrapping_mul(SEED_STRIDE));
        let stream = ctx.compute_stream();
        let arena = self.arena.arena();
        match &mut self.optimizer {
            EngineOptimizer::None => Err(CodegenError::InvalidConfig(
                "optimizer step is unavailable when inference_only=true".into(),
            )),
            EngineOptimizer::Fp32 { q4_k, .. } => q4_k.launch(
                arena,
                stream,
                &AdamWQ4LaunchArgs {
                    w_q4: p.w,
                    grad,
                    m: p.m,
                    v: p.v,
                    numel: p.numel as u32,
                    params: p_opt,
                },
            ),
            EngineOptimizer::Quant8 { q4_k, .. } => q4_k.launch(
                arena,
                stream,
                &AdamWQuantQ4LaunchArgs::full(p.w, grad, p.m, p.v, p.numel as u32, p_opt),
            ),
            EngineOptimizer::Quant4 { q4_k, .. } => q4_k.launch(
                arena,
                stream,
                &AdamWQuantQ4LaunchArgs::full(p.w, grad, p.m, p.v, p.numel as u32, p_opt),
            ),
            EngineOptimizer::Adafactor {
                factors_k,
                q4_mat_k,
                ..
            } => {
                let scratch = self
                    .tmp
                    .adafactor_scratch
                    .expect("adafactor_scratch allocated for Adafactor");
                factors_k.launch(
                    arena,
                    stream,
                    &AdafactorFactors2DLaunchArgs {
                        grad,
                        v_r: p.m,
                        v_c: p.v,
                        scratch,
                        rows: p.rows as u32,
                        cols: p.cols as u32,
                        params: p_opt,
                    },
                )?;
                let mean_vr = AdafactorFactors2DKernel::mean_vr_slice(scratch, p.rows, p.cols)?;
                q4_mat_k.launch(
                    arena,
                    stream,
                    &Adafactor2DQ4LaunchArgs {
                        w_q4: p.w,
                        grad,
                        v_r: p.m,
                        v_c: p.v,
                        mean_vr,
                        rows: p.rows as u32,
                        cols: p.cols as u32,
                        params: p_opt,
                    },
                )
            }
            EngineOptimizer::CpuOffload(offload) => offload.step_param(
                ctx,
                arena,
                p.param_id,
                p.w,
                grad,
                true,
                p_opt,
                next_prefetch_param_id,
            ),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn step_param_q4_tile(
        &mut self,
        ctx: &DeviceContext,
        p: ParamBuffers,
        grad_tile: BufferSlice,
        elem_offset: usize,
        tile_numel: usize,
        opt: AdamWParams,
        tensor_idx: u32,
    ) -> Result<()> {
        let mut p_opt = opt;
        p_opt.rng_seed = opt
            .rng_seed
            .wrapping_add(tensor_idx.wrapping_mul(SEED_STRIDE));
        let stream = ctx.compute_stream();
        let arena = self.arena.arena();
        let elem_offset_u32 = u32::try_from(elem_offset)
            .map_err(|_| CodegenError::InvalidLaunch("elem_offset exceeds u32".into()))?;
        let tile_numel_u32 = u32::try_from(tile_numel)
            .map_err(|_| CodegenError::InvalidLaunch("tile_numel exceeds u32".into()))?;
        let total_numel_u32 = u32::try_from(p.numel)
            .map_err(|_| CodegenError::InvalidLaunch("p.numel exceeds u32".into()))?;
        match &mut self.optimizer {
            EngineOptimizer::Quant8 { q4_k, .. } => q4_k.launch_tile_in_vram(
                arena,
                stream,
                p.w,
                grad_tile,
                p.m,
                p.v,
                elem_offset_u32,
                tile_numel_u32,
                total_numel_u32,
                p_opt,
            ),
            EngineOptimizer::Quant4 { q4_k, .. } => q4_k.launch_tile_in_vram(
                arena,
                stream,
                p.w,
                grad_tile,
                p.m,
                p.v,
                elem_offset_u32,
                tile_numel_u32,
                total_numel_u32,
                p_opt,
            ),
            other => Err(CodegenError::InvalidConfig(format!(
                "step_param_q4_tile requires in-VRAM AdamW8Bit or AdamW4Bit (got {:?})",
                std::mem::discriminant(other)
            ))),
        }
    }

    fn forward_backward_async(
        &mut self,
        ctx: &DeviceContext,
        token_ids: &[u32],
        target_ids: &[u32],
        inline_opt: Option<AdamWParams>,
        prof: Option<&mut StepProfiler<'_>>,
    ) -> Result<()> {
        let sink = match inline_opt {
            Some(opt) => GradSink::InlineOpt(opt),
            None => GradSink::None,
        };
        let _ = self.forward_backward_internal(ctx, token_ids, target_ids, None, sink, prof)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_backward_internal(
        &mut self,
        ctx: &DeviceContext,
        token_ids: &[u32],
        target_ids: &[u32],
        weighted_weights: Option<&[f32]>,
        sink: GradSink,
        mut prof: Option<&mut StepProfiler<'_>>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if self.cfg.inference_only {
            return Err(CodegenError::InvalidConfig(
                "backward/training is unavailable when inference_only=true".into(),
            ));
        }
        if self.cfg.qk_norm {
            return Err(CodegenError::InvalidConfig(
                "backward/training is not yet supported when qk_norm=true; use inference_only=true or eval/decode methods"
                    .into(),
            ));
        }
        let stream = ctx.compute_stream();
        let slot_idx = 0usize;
        let t = self.cfg.num_tokens();
        let d = self.cfg.d_model;
        let d_qkv = self.cfg.d_qkv();
        let f = self.cfg.d_ffn;
        let v = self.cfg.vocab_size;
        let chunk_t = self.effective_lm_head_chunk_tokens;
        let v_tile_opt = self.cfg.effective_lm_head_vocab_tile();

        let inline_opt = match sink {
            GradSink::InlineOpt(opt) => Some(opt),
            GradSink::None | GradSink::HostAccum => None,
        };
        let use_host_accum = matches!(sink, GradSink::HostAccum);
        if use_host_accum && self.host_grad_accum.is_none() {
            return Err(CodegenError::InvalidLaunch(
                "host gradient accumulator not initialized; call init_host_grad_accum() first"
                    .into(),
            ));
        }
        if let Some(v_tile) = v_tile_opt {
            if inline_opt.is_some() && t > chunk_t {
                return Err(CodegenError::InvalidLaunch(format!(
                    "single-step streaming train_step with lm_head_vocab_tile ({v_tile}) requires num_tokens ({t}) <= lm_head_chunk_tokens ({chunk_t}); use init_host_grad_accum() + accumulate_microbatch() + apply_accumulated_grads() for chunked tiled training"
                )));
            }
        }
        if weighted_weights.is_some() {
            self.ensure_sparse_weighted_ce(ctx)?;
        }

        let tok_slice = self.arena.layout().slot_subslice(
            slot_idx,
            self.slot_offsets.token_ids.0,
            self.slot_offsets.token_ids.1,
        )?;
        let tgt_slice = self.arena.layout().slot_subslice(
            slot_idx,
            self.slot_offsets.target_ids.0,
            self.slot_offsets.target_ids.1,
        )?;
        let x_final_in = self.arena.layout().slot_subslice(
            slot_idx,
            self.slot_offsets.x_final_in.0,
            self.slot_offsets.x_final_in.1,
        )?;
        let inv_rms_final = self.arena.layout().slot_subslice(
            slot_idx,
            self.slot_offsets.inv_rms_final.0,
            self.slot_offsets.inv_rms_final.1,
        )?;

        // Zero loss scalar; in non-streaming mode also zero Region 1 atomic-accumulated grads.
        self.arena
            .arena()
            .memset_zero_async(self.tmp.loss_scalar, stream)?;
        if !self.cfg.streaming_optimizer {
            let a = self.arena.arena();
            a.memset_zero_async(self.w_emb.grad.expect("R1 w_emb grad"), stream)?;
            a.memset_zero_async(self.gamma_final.grad.expect("R1 gamma_final grad"), stream)?;
            for lp in &self.layers {
                a.memset_zero_async(lp.gamma1.grad.expect("R1 gamma1 grad"), stream)?;
                a.memset_zero_async(lp.gamma2.grad.expect("R1 gamma2 grad"), stream)?;
            }
        }

        // H2D tokens & targets
        unsafe {
            self.arena
                .arena()
                .copy_htod_async(tok_slice, u32_as_bytes(token_ids), stream)?;
            self.arena
                .arena()
                .copy_htod_async(tgt_slice, u32_as_bytes(target_ids), stream)?;
        }

        // Full fused forward pass: Embedding -> all layers (fused Residual+RMSNorm) -> Final RMSNorm
        self.forward_all_layers(
            stream,
            slot_idx,
            tok_slice,
            x_final_in,
            inv_rms_final,
            prof.as_deref_mut(),
        )?;

        // ---- Phase_LM ----
        // In HostAccum mode, we accumulate dW_lm directly in Phase_LM and add dW_emb onto the
        // exact same host param_id in Phase_Emb, eliminating any LM-head recompute for tied weights!
        let defer_tied_dw = self.cfg.tie_embeddings && self.cfg.streaming_optimizer && !use_host_accum;
        if inline_opt.is_some() {
            let first_pid = if defer_tied_dw {
                self.layers[self.cfg.n_layers - 1].w_down.param_id
            } else {
                self.w_lm.param_id
            };
            self.prefetch_param_if_offloaded(ctx, first_pid)?;
        }
        let dw_lm_buf = if self.cfg.streaming_optimizer {
            self.tmp.dw_lm.expect("Phase_LM dw_lm allocated in streaming mode")
        } else {
            self.w_lm.grad.expect("R1 w_lm grad")
        };

        // Overlay `(token_weights, logprobs_out, entropy_out)` inside dead `tmp.d_x` during Phase_LM.
        let rl_stride = (t * 4).div_ceil(16) * 16;
        let (rl_w_slice, rl_lp_slice, rl_ent_slice, phase_lm_f16_scratch) =
            if let Some(weights) = weighted_weights {
                let w_s = self.tmp.d_x.subslice(0, t * 4)?;
                let lp_s = self.tmp.d_x.subslice(rl_stride, t * 4)?;
                let ent_s = self.tmp.d_x.subslice(2 * rl_stride, t * 4)?;
                unsafe {
                    self.arena
                        .arena()
                        .copy_htod_async(w_s, f32_as_bytes(weights), stream)?;
                }
                let scratch = self
                    .tmp
                    .d_x
                    .subslice(3 * rl_stride, self.tmp.d_x.len - 3 * rl_stride)?;
                (Some(w_s), Some(lp_s), Some(ent_s), scratch)
            } else {
                (None, None, None, self.tmp.d_x)
            };

        let inv_total = 1.0f32 / (t as f32);
        let mut chunk_start = 0usize;
        while chunk_start < t {
            let cur_t = (t - chunk_start).min(chunk_t);
            let x_chunk = self.tmp.x_norm.subslice(chunk_start * d * 4, cur_t * d * 4)?;
            let dx_chunk = self
                .tmp
                .d_branch
                .subslice(chunk_start * d * 4, cur_t * d * 4)?;
            let tgt_chunk = tgt_slice.subslice(chunk_start * 4, cur_t * 4)?;
            let logits_chunk = self.tmp.logits.subslice(0, cur_t * v * 4)?;
            let a = self.arena.arena();

            // LM Head Fwd (Q4 NT)
            self.gemm_q4_nt.launch(
                a,
                stream,
                &GemmQ4LaunchArgs::gemm_2d(
                    x_chunk,
                    self.w_lm.w,
                    logits_chunk,
                    None,
                    cur_t as u32,
                    v as u32,
                    d as u32,
                ),
            )?;
            // In-place CE / RL Policy-Gradient Fwd + Bwd (logits_chunk becomes d_logits!)
            if let (Some(w_s), Some(lp_s), Some(ent_s)) = (rl_w_slice, rl_lp_slice, rl_ent_slice) {
                let w_chunk = w_s.subslice(chunk_start * 4, cur_t * 4)?;
                let lp_chunk = lp_s.subslice(chunk_start * 4, cur_t * 4)?;
                let ent_chunk = ent_s.subslice(chunk_start * 4, cur_t * 4)?;
                self.sparse_weighted_ce
                    .as_ref()
                    .expect("sparse_weighted_ce compiled")
                    .launch(
                        a,
                        stream,
                        logits_chunk,
                        tgt_chunk,
                        w_chunk,
                        lp_chunk,
                        ent_chunk,
                        self.tmp.loss_scalar,
                        cur_t as u32,
                        v as u32,
                        true,
                    )?;
            } else {
                self.sparse_ce
                    .as_ref()
                    .expect("sparse_ce compiled in training mode")
                    .launch(
                        a,
                        stream,
                        logits_chunk,
                        tgt_chunk,
                        self.tmp.loss_scalar,
                        cur_t as u32,
                        v as u32,
                        inv_total,
                    )?;
            }
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::LmHeadCe)?;
            }

            // LM Head Bwd dX (Q4 NN): [cur_t, V] @ [V, D] -> [cur_t, D]
            self.gemm_q4_nn
                .as_ref()
                .expect("gemm_q4_nn compiled in training mode")
                .launch(
                    a,
                    stream,
                    &GemmQ4LaunchArgs::gemm_2d(
                        logits_chunk,
                        self.w_lm.w,
                        dx_chunk,
                        None,
                        cur_t as u32,
                        d as u32,
                        v as u32,
                    ),
                )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdDx)?;
            }

            if !defer_tied_dw {
                if let Some(v_tile) = v_tile_opt {
                    // Row-tiled dW_lm: extract [cur_t, cur_v] slice from logits_chunk, GEMM -> [cur_v, D]
                    let copy_k = self
                        .strided_copy_2d
                        .clone()
                        .expect("strided_copy_2d compiled for lm_head_vocab_tile");
                    let d_logits_tile_full = self
                        .tmp
                        .d_logits_tile
                        .expect("d_logits_tile allocated for lm_head_vocab_tile");
                    let w_lm = self.w_lm;
                    let mut v_start = 0usize;
                    while v_start < v {
                        let cur_v = (v - v_start).min(v_tile);
                        let tile_logits = d_logits_tile_full.subslice(0, cur_t * cur_v * 4)?;
                        let tile_dw = dw_lm_buf.subslice(0, cur_v * d * 4)?;
                        copy_k.launch(
                            self.arena.arena(),
                            stream,
                            logits_chunk,
                            tile_logits,
                            cur_t as u32,
                            v as u32,
                            cur_v as u32,
                            v_start as u32,
                        )?;
                        self.gemm_f32_tn
                            .as_ref()
                            .expect("gemm_f32_tn compiled in training mode")
                            .launch(
                                self.arena.arena(),
                                stream,
                                &GemmF32LaunchArgs::gemm_2d(
                                    tile_logits,
                                    x_chunk,
                                    tile_dw,
                                    None,
                                    cur_v as u32,
                                    d as u32,
                                    cur_t as u32,
                                ),
                            )?;
                        if use_host_accum {
                            self.host_grad_accum
                                .as_mut()
                                .expect("host_grad_accum")
                                .accumulate_gpu_f32_slice(
                                    self.arena.arena(),
                                    stream,
                                    w_lm.param_id,
                                    v_start * d,
                                    cur_v * d,
                                    tile_dw,
                                    phase_lm_f16_scratch,
                                )?;
                        } else if let Some(opt) = inline_opt {
                            // Safe because `t <= chunk_t` was validated above so all `d_logits`
                            // are already finalized from pre-update `w_lm`.
                            self.step_param_q4_tile(
                                ctx,
                                w_lm,
                                tile_dw,
                                v_start * d,
                                cur_v * d,
                                opt,
                                (4 * self.cfg.n_layers + 1) as u32,
                            )?;
                        }
                        v_start += cur_v;
                    }
                    if let Some(p) = prof.as_deref_mut() {
                        p.mark(ProfBucket::BwdDw)?;
                    }
                } else {
                    if chunk_start == 0 {
                        self.gemm_f32_tn
                            .as_ref()
                            .expect("gemm_f32_tn compiled in training mode")
                            .launch(
                                a,
                                stream,
                                &GemmF32LaunchArgs::gemm_2d(
                                    logits_chunk,
                                    x_chunk,
                                    dw_lm_buf,
                                    None,
                                    v as u32,
                                    d as u32,
                                    cur_t as u32,
                                ),
                            )?;
                    } else {
                        self.gemm_f32_tn_accum
                            .as_ref()
                            .expect("gemm_f32_tn_accum compiled when T > chunk_t")
                            .launch(
                                a,
                                stream,
                                &GemmF32LaunchArgs::gemm_2d(
                                    logits_chunk,
                                    x_chunk,
                                    dw_lm_buf,
                                    None,
                                    v as u32,
                                    d as u32,
                                    cur_t as u32,
                                ),
                            )?;
                    }
                    if let Some(p) = prof.as_deref_mut() {
                        p.mark(ProfBucket::BwdDw)?;
                    }
                }
            }

            chunk_start += cur_t;
        }

        // Read back per-token logprobs & entropies BEFORE Phase_Layer overwrites `tmp.d_x`!
        let (out_logprobs, out_entropies) = if let (Some(lp_s), Some(ent_s)) = (rl_lp_slice, rl_ent_slice) {
            let mut lp_bytes = vec![0u8; t * 4];
            let mut ent_bytes = vec![0u8; t * 4];
            unsafe {
                self.arena
                    .arena()
                    .copy_dtoh_async(&mut lp_bytes, lp_s, stream)?;
                self.arena
                    .arena()
                    .copy_dtoh_async(&mut ent_bytes, ent_s, stream)?;
            }
            stream.synchronize()?;
            let lps: Vec<f32> = lp_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            let ents: Vec<f32> = ent_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            (lps, ents)
        } else {
            (Vec::new(), Vec::new())
        };

        // Untiled Phase_LM grad consumption strictly AFTER all token chunks finish using pre-update w_lm!
        if !defer_tied_dw && v_tile_opt.is_none() {
            if use_host_accum {
                let w_lm = self.w_lm;
                self.host_grad_accum
                    .as_mut()
                    .expect("host_grad_accum")
                    .accumulate_gpu_f32_slice(
                        self.arena.arena(),
                        stream,
                        w_lm.param_id,
                        0,
                        w_lm.numel,
                        dw_lm_buf,
                        self.tmp.d_x,
                    )?;
            } else if let Some(opt) = inline_opt {
                let w_lm = self.w_lm;
                let next_pid = Some(self.gamma_final.param_id);
                self.step_param_q4(
                    ctx,
                    w_lm,
                    dw_lm_buf,
                    opt,
                    (4 * self.cfg.n_layers + 1) as u32,
                    next_pid,
                )?;
                if let Some(p) = prof.as_deref_mut() {
                    p.mark(ProfBucket::Optimizer)?;
                }
            }
        }

        // ---- Phase_Layer (Phase_LM is now dead) ----
        // Final RMSNorm Backward: d_y = tmp.d_branch -> d_x = tmp.d_x (overwrite)
        let d_gamma_final_buf = if defer_tied_dw {
            let dg = self
                .tmp
                .dgamma_final_tied
                .expect("dgamma_final_tied allocated for tied streaming");
            self.arena.arena().memset_zero_async(dg, stream)?;
            dg
        } else if let Some(dg) = self.tmp.dgamma_scratch {
            self.arena.arena().memset_zero_async(dg, stream)?;
            dg
        } else {
            self.gamma_final.grad.expect("R1 gamma_final grad")
        };
        if let Some(ref k) = self.rmsnorm_bwd_f16 {
            k.launch(
                self.arena.arena(),
                stream,
                x_final_in,
                self.gamma_final.w,
                inv_rms_final,
                self.tmp.d_branch,
                self.tmp.d_x,
                d_gamma_final_buf,
                t as u32,
                d as u32,
                false,
            )?;
        } else {
            self.rmsnorm_bwd
                .as_ref()
                .expect("rmsnorm_bwd compiled in training mode")
                .launch(
                    self.arena.arena(),
                    stream,
                    x_final_in,
                    self.gamma_final.w,
                    inv_rms_final,
                    self.tmp.d_branch,
                    self.tmp.d_x,
                    d_gamma_final_buf,
                    t as u32,
                    d as u32,
                    false,
                )?;
        }
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::NormsSwiglu)?;
        }
        if !defer_tied_dw {
            if use_host_accum {
                let gf = self.gamma_final;
                self.host_grad_accum
                    .as_mut()
                    .expect("host_grad_accum")
                    .accumulate_gpu_f32_slice(
                        self.arena.arena(),
                        stream,
                        gf.param_id,
                        0,
                        gf.numel,
                        d_gamma_final_buf,
                        self.tmp.d_branch,
                    )?;
            } else if let Some(opt) = inline_opt {
                let gf = self.gamma_final;
                let next_pid = Some(self.layers[self.cfg.n_layers - 1].w_down.param_id);
                self.step_param_f32(ctx, gf, d_gamma_final_buf, opt, next_pid)?;
                if let Some(p) = prof.as_deref_mut() {
                    p.mark(ProfBucket::Optimizer)?;
                }
            }
        }

        // Backward over layers (n_layers - 1)..=0
        let t_u32 = t as u32;
        let d_u32 = d as u32;
        let d_q_u32 = self.cfg.d_q() as u32;
        let d_qkv_u32 = d_qkv as u32;
        let f_u32 = f as u32;
        let two_f_u32 = 2 * f_u32;

        let dw_scratch_opt = self.tmp.dw_scratch;
        let dw_buf = |p: ParamBuffers| -> Result<BufferSlice> {
            if let Some(scratch) = dw_scratch_opt {
                Ok(scratch.subslice(0, p.numel * 4)?)
            } else {
                Ok(p.grad.expect("R1 param grad"))
            }
        };

        for l in (0..self.cfg.n_layers).rev() {
            let lp = self.layers[l];
            let x_in = self.resolve_layer_x_in(slot_idx, l)?;
            let work = self.resolve_layer_work(slot_idx, l)?;

            let (swiglu_src, x_norm2_src) = if !self.layer_is_saved(l) {
                self.recompute_layer(stream, l, x_in, work, prof.as_deref_mut())?;
                (self.tmp.swiglu, self.tmp.x_norm)
            } else if let (Some(sw), Some(xn2)) = (work.swiglu, work.x_norm2) {
                (sw, xn2)
            } else {
                let a = self.arena.arena();
                if let Some(ref swi_f16) = self.swiglu_fwd_f16 {
                    swi_f16.launch(a, stream, work.gate_up, self.tmp.swiglu, t_u32, f_u32)?;
                } else {
                    self.swiglu_fwd.launch(
                        a,
                        stream,
                        work.gate_up,
                        self.tmp.swiglu,
                        t_u32,
                        f_u32,
                    )?;
                }
                if let Some(ref k) = self.rmsnorm_fwd_f16 {
                    k.launch(
                        a,
                        stream,
                        work.x_mid,
                        lp.gamma2.w,
                        self.tmp.x_norm,
                        work.inv_rms2,
                        t_u32,
                        d_u32,
                        self.cfg.rms_eps,
                    )?;
                } else {
                    self.rmsnorm_fwd.launch(
                        a,
                        stream,
                        work.x_mid,
                        lp.gamma2.w,
                        self.tmp.x_norm,
                        work.inv_rms2,
                        t_u32,
                        d_u32,
                        self.cfg.rms_eps,
                    )?;
                }
                if let Some(p) = prof.as_deref_mut() {
                    p.mark(ProfBucket::NormsSwiglu)?;
                }
                (self.tmp.swiglu, self.tmp.x_norm)
            };

            // ---- FFN Backward ----
            let dw_down_buf = dw_buf(lp.w_down)?;
            self.gemm_f32_tn
                .as_ref()
                .expect("gemm_f32_tn compiled in training mode")
                .launch(
                    self.arena.arena(),
                    stream,
                    &GemmF32LaunchArgs::gemm_2d(
                        self.tmp.d_x,
                        swiglu_src,
                        dw_down_buf,
                        None,
                        d_u32,
                        f_u32,
                        t_u32,
                    ),
                )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdDw)?;
            }

            self.gemm_q4_nn
                .as_ref()
                .expect("gemm_q4_nn compiled in training mode")
                .launch(
                    self.arena.arena(),
                    stream,
                    &GemmQ4LaunchArgs::gemm_2d(
                        self.tmp.d_x,
                        lp.w_down.w,
                        self.tmp.swiglu,
                        None,
                        t_u32,
                        f_u32,
                        d_u32,
                    ),
                )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdDx)?;
            }
            if use_host_accum {
                self.host_grad_accum
                    .as_mut()
                    .expect("host_grad_accum")
                    .accumulate_gpu_f32_slice(
                        self.arena.arena(),
                        stream,
                        lp.w_down.param_id,
                        0,
                        lp.w_down.numel,
                        dw_down_buf,
                        self.tmp.d_branch,
                    )?;
            } else if let Some(opt) = inline_opt {
                self.step_param_q4(
                    ctx,
                    lp.w_down,
                    dw_down_buf,
                    opt,
                    (4 * l + 4) as u32,
                    Some(lp.w_gate_up.param_id),
                )?;
                if let Some(p) = prof.as_deref_mut() {
                    p.mark(ProfBucket::Optimizer)?;
                }
            }

            // Fused SwiGLU Backward -> tmp.d_gate_up [T, 2*F] (FP32)
            if let Some(ref swi_bwd_f16) = self.swiglu_bwd_f16 {
                swi_bwd_f16.launch(
                    self.arena.arena(),
                    stream,
                    self.tmp.swiglu,
                    work.gate_up,
                    self.tmp.d_gate_up,
                    t_u32,
                    f_u32,
                )?;
            } else {
                self.swiglu_bwd
                    .as_ref()
                    .expect("swiglu_bwd compiled in training mode")
                    .launch(
                        self.arena.arena(),
                        stream,
                        self.tmp.swiglu,
                        work.gate_up,
                        self.tmp.d_gate_up,
                        t_u32,
                        f_u32,
                    )?;
            }
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::NormsSwiglu)?;
            }

            // Fused dW_gate_up [2*F, D]
            let dw_gate_up_buf = dw_buf(lp.w_gate_up)?;
            self.gemm_f32_tn
                .as_ref()
                .expect("gemm_f32_tn compiled in training mode")
                .launch(
                    self.arena.arena(),
                    stream,
                    &GemmF32LaunchArgs::gemm_2d(
                        self.tmp.d_gate_up,
                        x_norm2_src,
                        dw_gate_up_buf,
                        None,
                        two_f_u32,
                        d_u32,
                        t_u32,
                    ),
                )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdDw)?;
            }

            self.gemm_q4_nn
                .as_ref()
                .expect("gemm_q4_nn compiled in training mode")
                .launch(
                    self.arena.arena(),
                    stream,
                    &GemmQ4LaunchArgs::gemm_2d(
                        self.tmp.d_gate_up,
                        lp.w_gate_up.w,
                        self.tmp.d_branch,
                        None,
                        t_u32,
                        d_u32,
                        two_f_u32,
                    ),
                )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdDx)?;
            }
            if use_host_accum {
                // `d_gate_up` is now dead after `gemm_q4_nn`!
                self.host_grad_accum
                    .as_mut()
                    .expect("host_grad_accum")
                    .accumulate_gpu_f32_slice(
                        self.arena.arena(),
                        stream,
                        lp.w_gate_up.param_id,
                        0,
                        lp.w_gate_up.numel,
                        dw_gate_up_buf,
                        self.tmp.d_gate_up,
                    )?;
            } else if let Some(opt) = inline_opt {
                self.step_param_q4(
                    ctx,
                    lp.w_gate_up,
                    dw_gate_up_buf,
                    opt,
                    (4 * l + 3) as u32,
                    Some(lp.gamma2.param_id),
                )?;
                if let Some(p) = prof.as_deref_mut() {
                    p.mark(ProfBucket::Optimizer)?;
                }
            }

            // RMSNorm 2 Backward
            let dg2_buf = if let Some(dg) = self.tmp.dgamma_scratch {
                self.arena.arena().memset_zero_async(dg, stream)?;
                dg
            } else {
                lp.gamma2.grad.expect("R1 gamma2 grad")
            };
            if let Some(ref k) = self.rmsnorm_bwd_f16 {
                k.launch(
                    self.arena.arena(),
                    stream,
                    work.x_mid,
                    lp.gamma2.w,
                    work.inv_rms2,
                    self.tmp.d_branch,
                    self.tmp.d_x,
                    dg2_buf,
                    t_u32,
                    d_u32,
                    true,
                )?;
            } else {
                self.rmsnorm_bwd
                    .as_ref()
                    .expect("rmsnorm_bwd compiled in training mode")
                    .launch(
                        self.arena.arena(),
                        stream,
                        work.x_mid,
                        lp.gamma2.w,
                        work.inv_rms2,
                        self.tmp.d_branch,
                        self.tmp.d_x,
                        dg2_buf,
                        t_u32,
                        d_u32,
                        true,
                    )?;
            }
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::NormsSwiglu)?;
            }
            if use_host_accum {
                self.host_grad_accum
                    .as_mut()
                    .expect("host_grad_accum")
                    .accumulate_gpu_f32_slice(
                        self.arena.arena(),
                        stream,
                        lp.gamma2.param_id,
                        0,
                        lp.gamma2.numel,
                        dg2_buf,
                        self.tmp.d_gate_up,
                    )?;
            } else if let Some(opt) = inline_opt {
                self.step_param_f32(ctx, lp.gamma2, dg2_buf, opt, Some(lp.w_o.param_id))?;
                if let Some(p) = prof.as_deref_mut() {
                    p.mark(ProfBucket::Optimizer)?;
                }
            }

            // ---- Attention Backward ----
            let dw_o_buf = dw_buf(lp.w_o)?;
            self.gemm_f32_tn
                .as_ref()
                .expect("gemm_f32_tn compiled in training mode")
                .launch(
                    self.arena.arena(),
                    stream,
                    &GemmF32LaunchArgs::gemm_2d(
                        self.tmp.d_x,
                        work.attn_o,
                        dw_o_buf,
                        None,
                        d_u32,
                        d_q_u32,
                        t_u32,
                    ),
                )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdDw)?;
            }

            self.gemm_q4_nn
                .as_ref()
                .expect("gemm_q4_nn compiled in training mode")
                .launch(
                    self.arena.arena(),
                    stream,
                    &GemmQ4LaunchArgs::gemm_2d(
                        self.tmp.d_x,
                        lp.w_o.w,
                        self.tmp.d_branch,
                        None,
                        t_u32,
                        d_q_u32,
                        d_u32,
                    ),
                )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdDx)?;
            }
            if use_host_accum {
                self.host_grad_accum
                    .as_mut()
                    .expect("host_grad_accum")
                    .accumulate_gpu_f32_slice(
                        self.arena.arena(),
                        stream,
                        lp.w_o.param_id,
                        0,
                        lp.w_o.numel,
                        dw_o_buf,
                        self.tmp.d_gate_up,
                    )?;
            } else if let Some(opt) = inline_opt {
                self.step_param_q4(
                    ctx,
                    lp.w_o,
                    dw_o_buf,
                    opt,
                    (4 * l + 2) as u32,
                    Some(lp.w_qkv.param_id),
                )?;
                if let Some(p) = prof.as_deref_mut() {
                    p.mark(ProfBucket::Optimizer)?;
                }
            }

            // FlashAttention-2 Backward
            let (q_v, k_v, v_v, qkv_strides) = flash_attn_packed_qkv_views(
                work.qkv,
                self.cfg.n_heads as u32,
                self.cfg.n_kv_heads as u32,
                self.cfg.head_dim as u32,
            )?;
            let (dq_v, dk_v, dv_v, _) = flash_attn_packed_qkv_views(
                self.tmp.dqkv,
                self.cfg.n_heads as u32,
                self.cfg.n_kv_heads as u32,
                self.cfg.head_dim as u32,
            )?;
            let bwd_args = FlashAttnBwdLaunchArgs {
                q: q_v,
                k: k_v,
                v: v_v,
                o: work.attn_o,
                d_o: self.tmp.d_branch,
                lse: work.attn_lse,
                d_vec: self.tmp.d_vec,
                dq: dq_v,
                dk: dk_v,
                dv: dv_v,
                batch: self.cfg.batch_size as u32,
                num_q_heads: self.cfg.n_heads as u32,
                num_kv_heads: self.cfg.n_kv_heads as u32,
                seq_len: self.cfg.seq_len as u32,
                scale: 1.0 / (self.cfg.head_dim as f32).sqrt(),
                rope_theta: self.cfg.rope_theta,
                pos_offset: 0,
            };
            let fa_bwd_default = self
                .flash_bwd
                .as_ref()
                .expect("flash_bwd compiled in training mode");
            let fa_bwd = if self.cfg.is_nope_layer(l) {
                self.flash_bwd_nope.as_ref().unwrap_or(fa_bwd_default)
            } else {
                fa_bwd_default
            };
            fa_bwd.launch_with_strides(
                self.arena.arena(),
                stream,
                &bwd_args,
                Some(qkv_strides),
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdAttn)?;
            }

            let x_norm1_src = if let Some(xn1) = work.x_norm1 {
                xn1
            } else {
                let a = self.arena.arena();
                if let Some(ref k) = self.rmsnorm_fwd_f16 {
                    k.launch(
                        a,
                        stream,
                        x_in,
                        lp.gamma1.w,
                        self.tmp.x_norm,
                        work.inv_rms1,
                        t_u32,
                        d_u32,
                        self.cfg.rms_eps,
                    )?;
                } else {
                    self.rmsnorm_fwd.launch(
                        a,
                        stream,
                        x_in,
                        lp.gamma1.w,
                        self.tmp.x_norm,
                        work.inv_rms1,
                        t_u32,
                        d_u32,
                        self.cfg.rms_eps,
                    )?;
                }
                if let Some(p) = prof.as_deref_mut() {
                    p.mark(ProfBucket::NormsSwiglu)?;
                }
                self.tmp.x_norm
            };

            let dw_qkv_buf = dw_buf(lp.w_qkv)?;
            self.gemm_f32_tn
                .as_ref()
                .expect("gemm_f32_tn compiled in training mode")
                .launch(
                    self.arena.arena(),
                    stream,
                    &GemmF32LaunchArgs::gemm_2d(
                        self.tmp.dqkv,
                        x_norm1_src,
                        dw_qkv_buf,
                        None,
                        d_qkv_u32,
                        d_u32,
                        t_u32,
                    ),
                )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdDw)?;
            }

            self.gemm_q4_nn
                .as_ref()
                .expect("gemm_q4_nn compiled in training mode")
                .launch(
                    self.arena.arena(),
                    stream,
                    &GemmQ4LaunchArgs::gemm_2d(
                        self.tmp.dqkv,
                        lp.w_qkv.w,
                        self.tmp.d_branch,
                        None,
                        t_u32,
                        d_u32,
                        d_qkv_u32,
                    ),
                )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdDx)?;
            }
            if use_host_accum {
                self.host_grad_accum
                    .as_mut()
                    .expect("host_grad_accum")
                    .accumulate_gpu_f32_slice(
                        self.arena.arena(),
                        stream,
                        lp.w_qkv.param_id,
                        0,
                        lp.w_qkv.numel,
                        dw_qkv_buf,
                        self.tmp.d_gate_up,
                    )?;
            } else if let Some(opt) = inline_opt {
                self.step_param_q4(
                    ctx,
                    lp.w_qkv,
                    dw_qkv_buf,
                    opt,
                    (4 * l + 1) as u32,
                    Some(lp.gamma1.param_id),
                )?;
                if let Some(p) = prof.as_deref_mut() {
                    p.mark(ProfBucket::Optimizer)?;
                }
            }

            // RMSNorm 1 Backward
            let dg1_buf = if let Some(dg) = self.tmp.dgamma_scratch {
                self.arena.arena().memset_zero_async(dg, stream)?;
                dg
            } else {
                lp.gamma1.grad.expect("R1 gamma1 grad")
            };
            if let Some(ref k) = self.rmsnorm_bwd_f16 {
                k.launch(
                    self.arena.arena(),
                    stream,
                    x_in,
                    lp.gamma1.w,
                    work.inv_rms1,
                    self.tmp.d_branch,
                    self.tmp.d_x,
                    dg1_buf,
                    t_u32,
                    d_u32,
                    true,
                )?;
            } else {
                self.rmsnorm_bwd
                    .as_ref()
                    .expect("rmsnorm_bwd compiled in training mode")
                    .launch(
                        self.arena.arena(),
                        stream,
                        x_in,
                        lp.gamma1.w,
                        work.inv_rms1,
                        self.tmp.d_branch,
                        self.tmp.d_x,
                        dg1_buf,
                        t_u32,
                        d_u32,
                        true,
                    )?;
            }
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::NormsSwiglu)?;
            }
            if use_host_accum {
                self.host_grad_accum
                    .as_mut()
                    .expect("host_grad_accum")
                    .accumulate_gpu_f32_slice(
                        self.arena.arena(),
                        stream,
                        lp.gamma1.param_id,
                        0,
                        lp.gamma1.numel,
                        dg1_buf,
                        self.tmp.d_gate_up,
                    )?;
            } else if let Some(opt) = inline_opt {
                let next_pid = if l > 0 {
                    Some(self.layers[l - 1].w_down.param_id)
                } else if defer_tied_dw {
                    Some(self.gamma_final.param_id)
                } else {
                    Some(self.w_emb.param_id)
                };
                self.step_param_f32(ctx, lp.gamma1, dg1_buf, opt, next_pid)?;
                if let Some(p) = prof.as_deref_mut() {
                    p.mark(ProfBucket::Optimizer)?;
                }
            }
        }

        // ---- Phase_Emb (Phase_Layer is now dead) ----
        if defer_tied_dw {
            // Single-step tied streaming mode: recompute final RMSNorm + LM-head d_logits once,
            // combine with emb_bwd, and step w_lm cleanly.
            if let Some(ref k) = self.rmsnorm_fwd_f16 {
                k.launch(
                    self.arena.arena(),
                    stream,
                    x_final_in,
                    self.gamma_final.w,
                    self.tmp.x_norm,
                    inv_rms_final,
                    t_u32,
                    d_u32,
                    self.cfg.rms_eps,
                )?;
            } else {
                self.rmsnorm_fwd.launch(
                    self.arena.arena(),
                    stream,
                    x_final_in,
                    self.gamma_final.w,
                    self.tmp.x_norm,
                    inv_rms_final,
                    t_u32,
                    d_u32,
                    self.cfg.rms_eps,
                )?;
            }
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::NormsSwiglu)?;
            }
            if let Some(opt) = inline_opt {
                let gf = self.gamma_final;
                let next_pid = Some(self.w_lm.param_id);
                self.step_param_f32(ctx, gf, d_gamma_final_buf, opt, next_pid)?;
                if let Some(p) = prof.as_deref_mut() {
                    p.mark(ProfBucket::Optimizer)?;
                }
            }
            let loss_dummy = self
                .tmp
                .loss_dummy
                .expect("loss_dummy allocated for tied streaming");
            // Re-upload weighted token weights into dead `tmp.d_branch` if weighted mode is active.
            let phase_emb_rl = if let Some(weights) = weighted_weights {
                let w_s = self.tmp.d_branch.subslice(0, t * 4)?;
                let lp_s = self.tmp.d_branch.subslice(rl_stride, t * 4)?;
                let ent_s = self.tmp.d_branch.subslice(2 * rl_stride, t * 4)?;
                unsafe {
                    self.arena
                        .arena()
                        .copy_htod_async(w_s, f32_as_bytes(weights), stream)?;
                }
                Some((w_s, lp_s, ent_s))
            } else {
                None
            };

            if let Some(v_tile) = v_tile_opt {
                // Validated `t <= chunk_t`: compute full `[T, V]` d_logits ONCE before updating tiles!
                let logits_full = self.tmp.logits.subslice(0, t * v * 4)?;
                let a = self.arena.arena();
                self.gemm_q4_nt.launch(
                    a,
                    stream,
                    &GemmQ4LaunchArgs::gemm_2d(
                        self.tmp.x_norm,
                        self.w_lm.w,
                        logits_full,
                        None,
                        t_u32,
                        v as u32,
                        d_u32,
                    ),
                )?;
                if let Some((w_s, lp_s, ent_s)) = phase_emb_rl {
                    self.sparse_weighted_ce
                        .as_ref()
                        .expect("sparse_weighted_ce compiled")
                        .launch(
                            a,
                            stream,
                            logits_full,
                            tgt_slice,
                            w_s,
                            lp_s,
                            ent_s,
                            loss_dummy,
                            t_u32,
                            v as u32,
                            true,
                        )?;
                } else {
                    self.sparse_ce
                        .as_ref()
                        .expect("sparse_ce compiled in training mode")
                        .launch(
                            a,
                            stream,
                            logits_full,
                            tgt_slice,
                            loss_dummy,
                            t_u32,
                            v as u32,
                            inv_total,
                        )?;
                }
                if let Some(p) = prof.as_deref_mut() {
                    p.mark(ProfBucket::LmHeadCe)?;
                }

                let copy_k = self
                    .strided_copy_2d
                    .clone()
                    .expect("strided_copy_2d compiled for lm_head_vocab_tile");
                let d_logits_tile_full = self
                    .tmp
                    .d_logits_tile
                    .expect("d_logits_tile allocated for lm_head_vocab_tile");
                let w_lm = self.w_lm;
                let mut v_start = 0usize;
                while v_start < v {
                    let cur_v = (v - v_start).min(v_tile);
                    let tile_dw = dw_lm_buf.subslice(0, cur_v * d * 4)?;
                    let tile_logits = d_logits_tile_full.subslice(0, t * cur_v * 4)?;
                    let a = self.arena.arena();
                    a.memset_zero_async(tile_dw, stream)?;
                    self.emb_bwd
                        .as_ref()
                        .expect("emb_bwd compiled in training mode")
                        .launch_vocab_range(
                            a,
                            stream,
                            self.tmp.d_x,
                            tok_slice,
                            tile_dw,
                            t_u32,
                            d_u32,
                            v_start as u32,
                            cur_v as u32,
                        )?;
                    copy_k.launch(
                        a,
                        stream,
                        logits_full,
                        tile_logits,
                        t_u32,
                        v as u32,
                        cur_v as u32,
                        v_start as u32,
                    )?;
                    self.gemm_f32_tn_accum
                        .as_ref()
                        .expect("gemm_f32_tn_accum compiled for tied streaming")
                        .launch(
                            a,
                            stream,
                            &GemmF32LaunchArgs::gemm_2d(
                                tile_logits,
                                self.tmp.x_norm,
                                tile_dw,
                                None,
                                cur_v as u32,
                                d_u32,
                                t_u32,
                            ),
                        )?;
                    if let Some(opt) = inline_opt {
                        self.step_param_q4_tile(
                            ctx,
                            w_lm,
                            tile_dw,
                            v_start * d,
                            cur_v * d,
                            opt,
                            (4 * self.cfg.n_layers + 1) as u32,
                        )?;
                    }
                    v_start += cur_v;
                }
                if let Some(p) = prof {
                    p.mark(ProfBucket::Optimizer)?;
                }
            } else {
                self.arena.arena().memset_zero_async(dw_lm_buf, stream)?;
                self.emb_bwd
                    .as_ref()
                    .expect("emb_bwd compiled in training mode")
                    .launch(
                        self.arena.arena(),
                        stream,
                        self.tmp.d_x,
                        tok_slice,
                        dw_lm_buf,
                        t_u32,
                        d_u32,
                    )?;
                let mut cs = 0usize;
                while cs < t {
                    let cur_t = (t - cs).min(chunk_t);
                    let x_chunk = self.tmp.x_norm.subslice(cs * d * 4, cur_t * d * 4)?;
                    let tgt_chunk = tgt_slice.subslice(cs * 4, cur_t * 4)?;
                    let logits_chunk = self.tmp.logits.subslice(0, cur_t * v * 4)?;
                    let a = self.arena.arena();
                    self.gemm_q4_nt.launch(
                        a,
                        stream,
                        &GemmQ4LaunchArgs::gemm_2d(
                            x_chunk,
                            self.w_lm.w,
                            logits_chunk,
                            None,
                            cur_t as u32,
                            v as u32,
                            d as u32,
                        ),
                    )?;
                    if let Some((w_s, lp_s, ent_s)) = phase_emb_rl {
                        let w_chunk = w_s.subslice(cs * 4, cur_t * 4)?;
                        let lp_chunk = lp_s.subslice(cs * 4, cur_t * 4)?;
                        let ent_chunk = ent_s.subslice(cs * 4, cur_t * 4)?;
                        self.sparse_weighted_ce
                            .as_ref()
                            .expect("sparse_weighted_ce compiled")
                            .launch(
                                a,
                                stream,
                                logits_chunk,
                                tgt_chunk,
                                w_chunk,
                                lp_chunk,
                                ent_chunk,
                                loss_dummy,
                                cur_t as u32,
                                v as u32,
                                true,
                            )?;
                    } else {
                        self.sparse_ce
                            .as_ref()
                            .expect("sparse_ce compiled in training mode")
                            .launch(
                                a,
                                stream,
                                logits_chunk,
                                tgt_chunk,
                                loss_dummy,
                                cur_t as u32,
                                v as u32,
                                inv_total,
                            )?;
                    }
                    if let Some(p) = prof.as_deref_mut() {
                        p.mark(ProfBucket::LmHeadCe)?;
                    }
                    self.gemm_f32_tn_accum
                        .as_ref()
                        .expect("gemm_f32_tn_accum compiled for tied streaming")
                        .launch(
                            a,
                            stream,
                            &GemmF32LaunchArgs::gemm_2d(
                                logits_chunk,
                                x_chunk,
                                dw_lm_buf,
                                None,
                                v as u32,
                                d_u32,
                                cur_t as u32,
                            ),
                        )?;
                    if let Some(p) = prof.as_deref_mut() {
                        p.mark(ProfBucket::BwdDw)?;
                    }
                    cs += cur_t;
                }
                if let Some(opt) = inline_opt {
                    let w_lm = self.w_lm;
                    self.step_param_q4(
                        ctx,
                        w_lm,
                        dw_lm_buf,
                        opt,
                        (4 * self.cfg.n_layers + 1) as u32,
                        None,
                    )?;
                    if let Some(p) = prof {
                        p.mark(ProfBucket::Optimizer)?;
                    }
                }
            }
        } else if let Some(v_tile) = v_tile_opt {
            // Tiled Phase_Emb (either HostAccum tied/untied, or InlineOpt untied).
            let g_emb_base = if self.cfg.tie_embeddings {
                dw_lm_buf
            } else {
                self.tmp
                    .g_emb
                    .unwrap_or_else(|| self.w_emb.grad.expect("R1 w_emb grad"))
            };
            let w_emb = self.w_emb;
            let mut v_start = 0usize;
            while v_start < v {
                let cur_v = (v - v_start).min(v_tile);
                let tile_g = g_emb_base.subslice(0, cur_v * d * 4)?;
                self.arena.arena().memset_zero_async(tile_g, stream)?;
                self.emb_bwd
                    .as_ref()
                    .expect("emb_bwd compiled in training mode")
                    .launch_vocab_range(
                        self.arena.arena(),
                        stream,
                        self.tmp.d_x,
                        tok_slice,
                        tile_g,
                        t_u32,
                        d_u32,
                        v_start as u32,
                        cur_v as u32,
                    )?;
                if use_host_accum {
                    self.host_grad_accum
                        .as_mut()
                        .expect("host_grad_accum")
                        .accumulate_gpu_f32_slice(
                            self.arena.arena(),
                            stream,
                            w_emb.param_id,
                            v_start * d,
                            cur_v * d,
                            tile_g,
                            self.tmp.d_branch,
                        )?;
                } else if let Some(opt) = inline_opt {
                    self.step_param_q4_tile(
                        ctx,
                        w_emb,
                        tile_g,
                        v_start * d,
                        cur_v * d,
                        opt,
                        0,
                    )?;
                }
                v_start += cur_v;
            }
            if let Some(p) = prof {
                p.mark(ProfBucket::Optimizer)?;
            }
        } else {
            let g_emb_buf = if use_host_accum {
                let buf = if self.cfg.tie_embeddings {
                    dw_lm_buf
                } else {
                    self.tmp
                        .g_emb
                        .unwrap_or_else(|| self.w_emb.grad.expect("R1 w_emb grad"))
                };
                // Always zero before emb_bwd so dW_lm (already streamed in Phase_LM) is not double-counted.
                self.arena.arena().memset_zero_async(buf, stream)?;
                buf
            } else if let Some(ge) = self.tmp.g_emb {
                self.arena.arena().memset_zero_async(ge, stream)?;
                ge
            } else {
                self.w_emb.grad.expect("R1 w_emb grad")
            };
            self.emb_bwd
                .as_ref()
                .expect("emb_bwd compiled in training mode")
                .launch(
                    self.arena.arena(),
                    stream,
                    self.tmp.d_x,
                    tok_slice,
                    g_emb_buf,
                    t_u32,
                    d_u32,
                )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::NormsSwiglu)?;
            }
            if use_host_accum {
                let w_emb = self.w_emb;
                self.host_grad_accum
                    .as_mut()
                    .expect("host_grad_accum")
                    .accumulate_gpu_f32_slice(
                        self.arena.arena(),
                        stream,
                        w_emb.param_id,
                        0,
                        w_emb.numel,
                        g_emb_buf,
                        self.tmp.d_branch,
                    )?;
            } else if let Some(opt) = inline_opt {
                let w_emb = self.w_emb;
                if self.cfg.q4_embeddings {
                    self.step_param_q4(ctx, w_emb, g_emb_buf, opt, 0, None)?;
                } else {
                    self.step_param_f32(ctx, w_emb, g_emb_buf, opt, None)?;
                }
                if let Some(p) = prof {
                    p.mark(ProfBucket::Optimizer)?;
                }
            }
        }

        Ok((out_logprobs, out_entropies))
    }

    fn optimizer_step_async(&mut self, ctx: &DeviceContext, opt: AdamWParams) -> Result<()> {
        opt.validate()?;
        let n_layers = self.cfg.n_layers;
        if !self.cfg.tie_embeddings {
            let w_emb = self.w_emb;
            let g_emb = w_emb.grad.expect("R1 w_emb grad");
            let next_pid = Some(self.layers[0].gamma1.param_id);
            if self.cfg.q4_embeddings {
                self.step_param_q4(ctx, w_emb, g_emb, opt, 0, next_pid)?;
            } else {
                self.step_param_f32(ctx, w_emb, g_emb, opt, next_pid)?;
            }
        }
        for l in 0..n_layers {
            let lp = self.layers[l];
            let next_after_layer = if l + 1 < n_layers {
                Some(self.layers[l + 1].gamma1.param_id)
            } else {
                Some(self.gamma_final.param_id)
            };
            self.step_param_f32(
                ctx,
                lp.gamma1,
                lp.gamma1.grad.expect("R1 gamma1 grad"),
                opt,
                Some(lp.w_qkv.param_id),
            )?;
            self.step_param_q4(
                ctx,
                lp.w_qkv,
                lp.w_qkv.grad.expect("R1 w_qkv grad"),
                opt,
                (4 * l + 1) as u32,
                Some(lp.w_o.param_id),
            )?;
            self.step_param_q4(
                ctx,
                lp.w_o,
                lp.w_o.grad.expect("R1 w_o grad"),
                opt,
                (4 * l + 2) as u32,
                Some(lp.gamma2.param_id),
            )?;
            self.step_param_f32(
                ctx,
                lp.gamma2,
                lp.gamma2.grad.expect("R1 gamma2 grad"),
                opt,
                Some(lp.w_gate_up.param_id),
            )?;
            self.step_param_q4(
                ctx,
                lp.w_gate_up,
                lp.w_gate_up.grad.expect("R1 w_gate_up grad"),
                opt,
                (4 * l + 3) as u32,
                Some(lp.w_down.param_id),
            )?;
            self.step_param_q4(
                ctx,
                lp.w_down,
                lp.w_down.grad.expect("R1 w_down grad"),
                opt,
                (4 * l + 4) as u32,
                next_after_layer,
            )?;
        }
        let gf = self.gamma_final;
        let w_lm = self.w_lm;
        self.step_param_f32(
            ctx,
            gf,
            gf.grad.expect("R1 gamma_final grad"),
            opt,
            Some(w_lm.param_id),
        )?;
        self.step_param_q4(
            ctx,
            w_lm,
            w_lm.grad.expect("R1 w_lm grad"),
            opt,
            (4 * n_layers + 1) as u32,
            None,
        )?;
        Ok(())
    }

    /// Executes one complete zero-allocation training step (forward + backward + in-place 4-bit
    /// stochastic-rounding AdamW + FP32 AdamW) with zero profiling overhead, returning mean
    /// cross-entropy loss.
    pub fn train_step(
        &mut self,
        ctx: &DeviceContext,
        token_ids: &[u32],
        target_ids: &[u32],
        opt: AdamWParams,
    ) -> Result<f32> {
        if self.cfg.inference_only {
            return Err(CodegenError::InvalidConfig(
                "train_step() is unavailable when inference_only=true".into(),
            ));
        }
        self.validate_tokens(token_ids, target_ids)?;
        opt.validate()?;

        if self.cfg.streaming_optimizer {
            self.forward_backward_async(ctx, token_ids, target_ids, Some(opt), None)?;
        } else {
            self.forward_backward_async(ctx, token_ids, target_ids, None, None)?;
            self.optimizer_step_async(ctx, opt)?;
        }

        let stream = ctx.compute_stream();
        let mut loss_bytes = [0u8; 4];
        unsafe {
            self.arena
                .arena()
                .copy_dtoh_async(&mut loss_bytes, self.tmp.loss_scalar, stream)?;
        }
        stream.synchronize()?;
        self.flush_offload_writebacks()?;
        Ok(f32::from_le_bytes(loss_bytes))
    }

    /// Executes one complete training step with GPU hardware [`TimingEvent`] profiling breakdown.
    pub fn train_step_profiled(
        &mut self,
        ctx: &DeviceContext,
        token_ids: &[u32],
        target_ids: &[u32],
        opt: AdamWParams,
    ) -> Result<StepProfile> {
        if self.cfg.inference_only {
            return Err(CodegenError::InvalidConfig(
                "train_step_profiled() is unavailable when inference_only=true".into(),
            ));
        }
        self.validate_tokens(token_ids, target_ids)?;
        opt.validate()?;
        let stream = ctx.compute_stream();

        let mut prof = StepProfiler::new(ctx, stream)?;
        if self.cfg.streaming_optimizer {
            self.forward_backward_async(ctx, token_ids, target_ids, Some(opt), Some(&mut prof))?;
        } else {
            self.forward_backward_async(ctx, token_ids, target_ids, None, Some(&mut prof))?;
            self.optimizer_step_async(ctx, opt)?;
            prof.mark(ProfBucket::Optimizer)?;
        }

        let mut loss_bytes = [0u8; 4];
        unsafe {
            self.arena
                .arena()
                .copy_dtoh_async(&mut loss_bytes, self.tmp.loss_scalar, stream)?;
        }
        stream.synchronize()?;
        self.flush_offload_writebacks()?;
        let loss = f32::from_le_bytes(loss_bytes);
        prof.finish(loss)
    }

    /// Executes one complete training step with masked targets (`IGNORE_TARGET_ID`) and arbitrary
    /// per-token loss/policy-gradient weights `token_weights[t]` (supporting Masked SFT, Dr. GRPO,
    /// DAPO, CISPO, and SimPO).
    pub fn train_step_weighted(
        &mut self,
        ctx: &DeviceContext,
        token_ids: &[u32],
        target_ids: &[u32],
        token_weights: &[f32],
        opt: AdamWParams,
    ) -> Result<WeightedStepResult> {
        if self.cfg.inference_only {
            return Err(CodegenError::InvalidConfig(
                "train_step_weighted() is unavailable when inference_only=true".into(),
            ));
        }
        let valid_tokens = self.validate_tokens_masked(token_ids, target_ids)?;
        if token_weights.len() != self.cfg.num_tokens() {
            return Err(CodegenError::InvalidLaunch(format!(
                "expected {} token_weights, got {}",
                self.cfg.num_tokens(),
                token_weights.len()
            )));
        }
        if let Some(&bad) = token_weights.iter().find(|&&w| !w.is_finite()) {
            return Err(CodegenError::InvalidLaunch(format!(
                "token_weights contains non-finite value {bad}"
            )));
        }
        opt.validate()?;

        let (logprobs, entropies) = if self.cfg.streaming_optimizer {
            self.forward_backward_internal(
                ctx,
                token_ids,
                target_ids,
                Some(token_weights),
                GradSink::InlineOpt(opt),
                None,
            )?
        } else {
            let res = self.forward_backward_internal(
                ctx,
                token_ids,
                target_ids,
                Some(token_weights),
                GradSink::None,
                None,
            )?;
            self.optimizer_step_async(ctx, opt)?;
            res
        };

        let stream = ctx.compute_stream();
        let mut loss_bytes = [0u8; 4];
        unsafe {
            self.arena
                .arena()
                .copy_dtoh_async(&mut loss_bytes, self.tmp.loss_scalar, stream)?;
        }
        stream.synchronize()?;
        self.flush_offload_writebacks()?;
        Ok(WeightedStepResult {
            loss: f32::from_le_bytes(loss_bytes),
            logprobs,
            entropies,
            valid_tokens,
        })
    }

    /// Runs forward + backward for one microbatch and accumulates all parameter gradients into
    /// the host-resident [`HostFp16GradAccum`] without mutating weights or optimizer states.
    ///
    /// - Targets equal to [`IGNORE_TARGET_ID`] (`u32::MAX`) are masked (`d_logits = 0`).
    /// - When `token_weights` is `None`, uniform weights `1.0 / valid_tokens` are applied to all
    ///   non-ignored targets (exact masked SFT / CPT mean cross-entropy).
    /// - When `token_weights` is `Some(w)`, exact per-token weights `w[t]` are applied (for
    ///   Dr. GRPO / DAPO / CISPO / RLVR policy gradients).
    pub fn accumulate_microbatch(
        &mut self,
        ctx: &DeviceContext,
        token_ids: &[u32],
        target_ids: &[u32],
        token_weights: Option<&[f32]>,
    ) -> Result<WeightedStepResult> {
        if self.cfg.inference_only {
            return Err(CodegenError::InvalidConfig(
                "accumulate_microbatch() is unavailable when inference_only=true".into(),
            ));
        }
        if self.host_grad_accum.is_none() {
            return Err(CodegenError::InvalidLaunch(
                "host gradient accumulator not initialized; call init_host_grad_accum() first"
                    .into(),
            ));
        }
        let valid_tokens = self.validate_tokens_masked(token_ids, target_ids)?;
        let owned_weights: Vec<f32>;
        let weights_slice: &[f32] = match token_weights {
            Some(w) => {
                if w.len() != self.cfg.num_tokens() {
                    return Err(CodegenError::InvalidLaunch(format!(
                        "expected {} token_weights, got {}",
                        self.cfg.num_tokens(),
                        w.len()
                    )));
                }
                if let Some(&bad) = w.iter().find(|&&x| !x.is_finite()) {
                    return Err(CodegenError::InvalidLaunch(format!(
                        "token_weights contains non-finite value {bad}"
                    )));
                }
                w
            }
            None => {
                let inv_valid = if valid_tokens > 0 {
                    1.0f32 / (valid_tokens as f32)
                } else {
                    0.0f32
                };
                owned_weights = vec![inv_valid; self.cfg.num_tokens()];
                &owned_weights
            }
        };

        let (logprobs, entropies) = self.forward_backward_internal(
            ctx,
            token_ids,
            target_ids,
            Some(weights_slice),
            GradSink::HostAccum,
            None,
        )?;

        let stream = ctx.compute_stream();
        let mut loss_bytes = [0u8; 4];
        unsafe {
            self.arena
                .arena()
                .copy_dtoh_async(&mut loss_bytes, self.tmp.loss_scalar, stream)?;
        }
        stream.synchronize()?;
        if let Some(ref mut accum) = self.host_grad_accum {
            accum.increment_microbatches();
        }
        Ok(WeightedStepResult {
            loss: f32::from_le_bytes(loss_bytes),
            logprobs,
            entropies,
            valid_tokens,
        })
    }

    /// Computes exact FP64 global L2 gradient norm across all accumulated host FP16 gradients,
    /// applies optional global norm clipping (`max_grad_norm`), streams scaled gradients H2D,
    /// steps all parameters with `opt`, and zeroes the host gradient accumulator.
    pub fn apply_accumulated_grads(
        &mut self,
        ctx: &DeviceContext,
        opt: AdamWParams,
        grad_scale: f32,
        max_grad_norm: Option<f32>,
    ) -> Result<ApplyGradsResult> {
        if self.cfg.inference_only {
            return Err(CodegenError::InvalidConfig(
                "apply_accumulated_grads() is unavailable when inference_only=true".into(),
            ));
        }
        opt.validate()?;
        if !grad_scale.is_finite() {
            return Err(CodegenError::InvalidLaunch(format!(
                "grad_scale must be finite, got {grad_scale}"
            )));
        }
        if let Some(max_norm) = max_grad_norm {
            if !max_norm.is_finite() || max_norm <= 0.0 {
                return Err(CodegenError::InvalidLaunch(format!(
                    "max_grad_norm must be finite and > 0, got {max_norm}"
                )));
            }
        }
        let mut accum = self.host_grad_accum.take().ok_or_else(|| {
            CodegenError::InvalidLaunch(
                "host gradient accumulator not initialized; call init_host_grad_accum() first"
                    .into(),
            )
        })?;

        let res = (|| -> Result<ApplyGradsResult> {
            let raw_grad_norm = accum.try_global_l2_norm()?;
            let microbatches = accum.microbatch_count();
            let scaled_grad_norm = raw_grad_norm * (grad_scale.abs() as f64);
            let (clip_factor, clipped) = match max_grad_norm {
                Some(max_norm) if scaled_grad_norm > (max_norm as f64) => {
                    ((max_norm as f64) / scaled_grad_norm, true)
                }
                _ => (1.0f64, false),
            };
            let effective_scale = (grad_scale as f64 * clip_factor) as f32;

            let stream = ctx.compute_stream();
            let f16_scratch = self.tmp.d_branch;
            let n_layers = self.cfg.n_layers;
            let d = self.cfg.d_model;
            let v = self.cfg.vocab_size;
            let v_tile_opt = self.cfg.effective_lm_head_vocab_tile();

            let first_pid = if !self.cfg.tie_embeddings {
                self.w_emb.param_id
            } else {
                self.layers[0].gamma1.param_id
            };
            self.prefetch_param_if_offloaded(ctx, first_pid)?;

            // 1. Untied w_emb
            if !self.cfg.tie_embeddings {
                let w_emb = self.w_emb;
                let next_pid = Some(self.layers[0].gamma1.param_id);
                if let Some(v_tile) = v_tile_opt {
                    let dst_base = self
                        .tmp
                        .g_emb
                        .unwrap_or_else(|| w_emb.grad.expect("R1 w_emb grad"));
                    let mut v_start = 0usize;
                    while v_start < v {
                        let cur_v = (v - v_start).min(v_tile);
                        let dst_tile = dst_base.subslice(0, cur_v * d * 4)?;
                        accum.upload_scaled_to_gpu_f32(
                            self.arena.arena(),
                            stream,
                            w_emb.param_id,
                            v_start * d,
                            cur_v * d,
                            effective_scale,
                            dst_tile,
                            f16_scratch,
                        )?;
                        self.step_param_q4_tile(
                            ctx,
                            w_emb,
                            dst_tile,
                            v_start * d,
                            cur_v * d,
                            opt,
                            0,
                        )?;
                        v_start += cur_v;
                    }
                } else {
                    let dst = self
                        .tmp
                        .g_emb
                        .unwrap_or_else(|| w_emb.grad.expect("R1 w_emb grad"));
                    accum.upload_scaled_to_gpu_f32(
                        self.arena.arena(),
                        stream,
                        w_emb.param_id,
                        0,
                        w_emb.numel,
                        effective_scale,
                        dst,
                        f16_scratch,
                    )?;
                    if self.cfg.q4_embeddings {
                        self.step_param_q4(ctx, w_emb, dst, opt, 0, next_pid)?;
                    } else {
                        self.step_param_f32(ctx, w_emb, dst, opt, next_pid)?;
                    }
                }
            }

            // 2. Layers 0..n_layers
            let dw_scratch_opt = self.tmp.dw_scratch;
            let dg_scratch_opt = self.tmp.dgamma_scratch;
            for l in 0..n_layers {
                let lp = self.layers[l];
                let next_after_layer = if l + 1 < n_layers {
                    Some(self.layers[l + 1].gamma1.param_id)
                } else {
                    Some(self.gamma_final.param_id)
                };

                // gamma1
                let dg1 = dg_scratch_opt.unwrap_or_else(|| lp.gamma1.grad.expect("R1 gamma1 grad"));
                accum.upload_scaled_to_gpu_f32(
                    self.arena.arena(),
                    stream,
                    lp.gamma1.param_id,
                    0,
                    lp.gamma1.numel,
                    effective_scale,
                    dg1,
                    f16_scratch,
                )?;
                self.step_param_f32(ctx, lp.gamma1, dg1, opt, Some(lp.w_qkv.param_id))?;

                // w_qkv
                let dw_qkv = match dw_scratch_opt {
                    Some(s) => s.subslice(0, lp.w_qkv.numel * 4)?,
                    None => lp.w_qkv.grad.expect("R1 w_qkv grad"),
                };
                accum.upload_scaled_to_gpu_f32(
                    self.arena.arena(),
                    stream,
                    lp.w_qkv.param_id,
                    0,
                    lp.w_qkv.numel,
                    effective_scale,
                    dw_qkv,
                    f16_scratch,
                )?;
                self.step_param_q4(
                    ctx,
                    lp.w_qkv,
                    dw_qkv,
                    opt,
                    (4 * l + 1) as u32,
                    Some(lp.w_o.param_id),
                )?;

                // w_o
                let dw_o = match dw_scratch_opt {
                    Some(s) => s.subslice(0, lp.w_o.numel * 4)?,
                    None => lp.w_o.grad.expect("R1 w_o grad"),
                };
                accum.upload_scaled_to_gpu_f32(
                    self.arena.arena(),
                    stream,
                    lp.w_o.param_id,
                    0,
                    lp.w_o.numel,
                    effective_scale,
                    dw_o,
                    f16_scratch,
                )?;
                self.step_param_q4(
                    ctx,
                    lp.w_o,
                    dw_o,
                    opt,
                    (4 * l + 2) as u32,
                    Some(lp.gamma2.param_id),
                )?;

                // gamma2
                let dg2 = dg_scratch_opt.unwrap_or_else(|| lp.gamma2.grad.expect("R1 gamma2 grad"));
                accum.upload_scaled_to_gpu_f32(
                    self.arena.arena(),
                    stream,
                    lp.gamma2.param_id,
                    0,
                    lp.gamma2.numel,
                    effective_scale,
                    dg2,
                    f16_scratch,
                )?;
                self.step_param_f32(ctx, lp.gamma2, dg2, opt, Some(lp.w_gate_up.param_id))?;

                // w_gate_up
                let dw_gu = match dw_scratch_opt {
                    Some(s) => s.subslice(0, lp.w_gate_up.numel * 4)?,
                    None => lp.w_gate_up.grad.expect("R1 w_gate_up grad"),
                };
                accum.upload_scaled_to_gpu_f32(
                    self.arena.arena(),
                    stream,
                    lp.w_gate_up.param_id,
                    0,
                    lp.w_gate_up.numel,
                    effective_scale,
                    dw_gu,
                    f16_scratch,
                )?;
                self.step_param_q4(
                    ctx,
                    lp.w_gate_up,
                    dw_gu,
                    opt,
                    (4 * l + 3) as u32,
                    Some(lp.w_down.param_id),
                )?;

                // w_down
                let dw_dn = match dw_scratch_opt {
                    Some(s) => s.subslice(0, lp.w_down.numel * 4)?,
                    None => lp.w_down.grad.expect("R1 w_down grad"),
                };
                accum.upload_scaled_to_gpu_f32(
                    self.arena.arena(),
                    stream,
                    lp.w_down.param_id,
                    0,
                    lp.w_down.numel,
                    effective_scale,
                    dw_dn,
                    f16_scratch,
                )?;
                self.step_param_q4(
                    ctx,
                    lp.w_down,
                    dw_dn,
                    opt,
                    (4 * l + 4) as u32,
                    next_after_layer,
                )?;
            }

            // 3. gamma_final
            let gf = self.gamma_final;
            let w_lm = self.w_lm;
            let dgf = dg_scratch_opt.unwrap_or_else(|| gf.grad.expect("R1 gamma_final grad"));
            accum.upload_scaled_to_gpu_f32(
                self.arena.arena(),
                stream,
                gf.param_id,
                0,
                gf.numel,
                effective_scale,
                dgf,
                f16_scratch,
            )?;
            self.step_param_f32(ctx, gf, dgf, opt, Some(w_lm.param_id))?;

            // 4. w_lm (full or row-tiled)
            if let Some(v_tile) = v_tile_opt {
                let dst_base = self
                    .tmp
                    .dw_lm
                    .unwrap_or_else(|| w_lm.grad.expect("R1 w_lm grad"));
                let mut v_start = 0usize;
                while v_start < v {
                    let cur_v = (v - v_start).min(v_tile);
                    let dst_tile = dst_base.subslice(0, cur_v * d * 4)?;
                    accum.upload_scaled_to_gpu_f32(
                        self.arena.arena(),
                        stream,
                        w_lm.param_id,
                        v_start * d,
                        cur_v * d,
                        effective_scale,
                        dst_tile,
                        f16_scratch,
                    )?;
                    self.step_param_q4_tile(
                        ctx,
                        w_lm,
                        dst_tile,
                        v_start * d,
                        cur_v * d,
                        opt,
                        (4 * n_layers + 1) as u32,
                    )?;
                    v_start += cur_v;
                }
            } else {
                let dst = self
                    .tmp
                    .dw_lm
                    .unwrap_or_else(|| w_lm.grad.expect("R1 w_lm grad"));
                accum.upload_scaled_to_gpu_f32(
                    self.arena.arena(),
                    stream,
                    w_lm.param_id,
                    0,
                    w_lm.numel,
                    effective_scale,
                    dst,
                    f16_scratch,
                )?;
                self.step_param_q4(
                    ctx,
                    w_lm,
                    dst,
                    opt,
                    (4 * n_layers + 1) as u32,
                    None,
                )?;
            }

            stream.synchronize()?;
            self.flush_offload_writebacks()?;
            accum.try_zero_grads()?;

            Ok(ApplyGradsResult {
                raw_grad_norm,
                scaled_grad_norm,
                effective_scale,
                clipped,
                microbatches,
            })
        })();

        self.host_grad_accum = Some(accum);
        res
    }

    /// Runs live on-policy batched autoregressive generation directly against this engine's
    /// in-VRAM Q4 weights using an ephemeral FP16 KV-cache arena (freed immediately on return).
    ///
    /// - Supports arbitrary `prompts.len() <= cfg.num_tokens()` (e.g., `G = 4..16` parallel
    ///   rollouts even when the training engine was initialized with `batch_size = 1`).
    /// - Supports prompts of varying lengths and lengths exceeding `cfg.seq_len` (prefilling
    ///   `[0..min(P, seq_len))` via FlashAttention-2 and any overflow tokens via KV-cache decode).
    /// - Returns generated token IDs alongside exact raw-logit (`T = 1.0`) per-token log-probs.
    pub fn generate_batch(
        &mut self,
        ctx: &DeviceContext,
        prompts: &[&[u32]],
        gen_cfg: &GenerateConfig,
    ) -> Result<GenerateBatchResult> {
        let b_gen = prompts.len();
        if b_gen == 0 {
            return Ok(GenerateBatchResult {
                sequences: Vec::new(),
                token_logprobs: Vec::new(),
                stopped_by_eos: Vec::new(),
                kv_cache_bytes: 0,
            });
        }
        let t_cap = self.cfg.num_tokens();
        if b_gen > t_cap {
            return Err(CodegenError::InvalidLaunch(format!(
                "generate_batch prompts.len() ({b_gen}) exceeds engine num_tokens capacity ({t_cap})"
            )));
        }
        let v = self.cfg.vocab_size;
        let mut max_prompt_len = 0usize;
        for (idx, p) in prompts.iter().enumerate() {
            if p.is_empty() {
                return Err(CodegenError::InvalidLaunch(format!(
                    "generate_batch prompt[{idx}] must be non-empty"
                )));
            }
            if let Some(&bad) = p.iter().find(|&&id| (id as usize) >= v) {
                return Err(CodegenError::InvalidLaunch(format!(
                    "generate_batch prompt[{idx}] contains token_id {bad} >= vocab_size {v}"
                )));
            }
            max_prompt_len = max_prompt_len.max(p.len());
        }
        if gen_cfg.max_new_tokens == 0 {
            return Ok(GenerateBatchResult {
                sequences: vec![Vec::new(); b_gen],
                token_logprobs: vec![Vec::new(); b_gen],
                stopped_by_eos: vec![false; b_gen],
                kv_cache_bytes: 0,
            });
        }
        if !gen_cfg.temperature.is_finite() || gen_cfg.temperature < 0.0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "generate_batch temperature must be finite and >= 0, got {}",
                gen_cfg.temperature
            )));
        }
        if !gen_cfg.top_p.is_finite() || gen_cfg.top_p <= 0.0 || gen_cfg.top_p > 1.0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "generate_batch top_p must be in (0.0, 1.0], got {}",
                gen_cfg.top_p
            )));
        }
        if !gen_cfg.repetition_penalty.is_finite() || gen_cfg.repetition_penalty <= 0.0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "generate_batch repetition_penalty must be finite and > 0, got {}",
                gen_cfg.repetition_penalty
            )));
        }

        let needed_seq = max_prompt_len
            .checked_add(gen_cfg.max_new_tokens)
            .ok_or_else(|| CodegenError::InvalidLaunch("generate_batch max_kv_len overflow".into()))?;
        let max_kv_len = if gen_cfg.max_kv_len == 0 {
            needed_seq
        } else {
            if gen_cfg.max_kv_len < needed_seq {
                return Err(CodegenError::InvalidLaunch(format!(
                    "generate_batch max_kv_len ({}) < max_prompt_len ({max_prompt_len}) + max_new_tokens ({})",
                    gen_cfg.max_kv_len, gen_cfg.max_new_tokens
                )));
            }
            gen_cfg.max_kv_len
        };

        self.ensure_decode_kernels(ctx)?;

        let n_layers = self.cfg.n_layers;
        let d = self.cfg.d_model;
        let d_q = self.cfg.d_q();
        let d_qkv = self.cfg.d_qkv();
        let f = self.cfg.d_ffn;
        let two_f = 2 * f;
        let n_heads = self.cfg.n_heads;
        let n_kv_heads = self.cfg.n_kv_heads;
        let head_dim = self.cfg.head_dim;

        // Allocate ephemeral FP16 KV-cache arena (dropped automatically when generate_batch returns).
        let per_seq_kv_bytes = max_kv_len
            .checked_mul(n_kv_heads)
            .and_then(|x| x.checked_mul(head_dim))
            .and_then(|x| x.checked_mul(2))
            .ok_or_else(|| CodegenError::InvalidLaunch("KV cache per-seq byte overflow".into()))?;
        let layer_kv_bytes = b_gen
            .checked_mul(per_seq_kv_bytes)
            .ok_or_else(|| CodegenError::InvalidLaunch("KV cache layer byte overflow".into()))?;
        let aligned_layer_kv = align_up_256(layer_kv_bytes);
        let total_kv_bytes = n_layers
            .checked_mul(2)
            .and_then(|x| x.checked_mul(aligned_layer_kv))
            .ok_or_else(|| CodegenError::InvalidLaunch("KV cache total byte overflow".into()))?;
        let _expected_min_kv = kv_cache_bytes(n_layers, b_gen, max_kv_len, n_kv_heads, head_dim);
        debug_assert!(total_kv_bytes >= _expected_min_kv);

        let mut kv_arena = VramArena::new(ctx, total_kv_bytes)?;
        let mut k_caches = Vec::with_capacity(n_layers);
        let mut v_caches = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            k_caches.push(kv_arena.alloc_aligned(layer_kv_bytes)?);
            v_caches.push(kv_arena.alloc_aligned(layer_kv_bytes)?);
        }

        let stream = ctx.compute_stream();
        let a = self.arena.arena();
        let slot_idx = 0usize;
        let tok_slice_full = self.arena.layout().slot_subslice(
            slot_idx,
            self.slot_offsets.token_ids.0,
            self.slot_offsets.token_ids.1,
        )?;
        let pos_slice_full = self.arena.layout().slot_subslice(
            slot_idx,
            self.slot_offsets.target_ids.0,
            self.slot_offsets.target_ids.1,
        )?;
        let kv_lens_slice_full = self.arena.layout().slot_subslice(
            slot_idx,
            self.slot_offsets.inv_rms_final.0,
            self.slot_offsets.inv_rms_final.1,
        )?;

        let rope_kv = self.rope_kv_append.as_ref().expect("rope_kv_append compiled");
        let dec_attn = self.decode_attn.as_ref().expect("decode_attn compiled");

        let mut sequences: Vec<Vec<u32>> = (0..b_gen)
            .map(|_| Vec::with_capacity(gen_cfg.max_new_tokens))
            .collect();
        let mut token_logprobs: Vec<Vec<f32>> = (0..b_gen)
            .map(|_| Vec::with_capacity(gen_cfg.max_new_tokens))
            .collect();
        let mut stopped_by_eos = vec![false; b_gen];
        let mut cur_pos: Vec<u32> = prompts.iter().map(|p| p.len() as u32).collect();
        let mut rng = SplitMix64::new(gen_cfg.seed ^ 0xA076_1D64_78BD_642F);

        let mut logits_host = vec![0.0f32; v];
        let mut logits_bytes_one = vec![0u8; v * 4];

        // ---- Phase 1: Prefill each prompt (FlashAttn for [0..p0), decode step for overflow) ----
        for (b, prompt) in prompts.iter().enumerate() {
            let p0 = prompt.len().min(self.cfg.seq_len);
            let p0_u32 = p0 as u32;
            let tok_s = tok_slice_full.subslice(0, p0 * 4)?;
            unsafe {
                a.copy_htod_async(tok_s, u32_as_bytes(&prompt[..p0]), stream)?;
            }

            let dx_p0 = self.tmp.d_x.subslice(0, p0 * d * 4)?;
            let xn_p0 = self.tmp.x_norm.subslice(0, p0 * d * 4)?;
            let q_out_p0 = self.tmp.x_norm.subslice(0, p0 * d_q * 4)?;
            let db_p0 = self.tmp.d_branch.subslice(0, p0 * d * 4)?;
            let attn_out_p0 = self.tmp.d_branch.subslice(0, p0 * d_q * 4)?;
            let dqkv_p0 = self.tmp.dqkv.subslice(0, p0 * d_qkv * 4)?;
            let oproj_p0 = self.tmp.dqkv.subslice(0, p0 * d * 4)?;
            let gu_p0 = self.tmp.d_gate_up.subslice(0, p0 * two_f * 4)?;
            let swi_p0 = self.tmp.swiglu.subslice(0, p0 * f * 4)?;
            let inv_tmp_p0 = self.tmp.d_vec.subslice(0, p0 * 4)?;
            let lse_p0 = self.tmp.d_vec.subslice(0, n_heads * p0 * 4)?;

            if let Some(ref k) = self.emb_fwd_q4 {
                k.launch(a, stream, self.w_emb.w, tok_s, dx_p0, p0_u32, v as u32, d as u32)?;
            } else {
                self.emb_fwd
                    .launch(a, stream, self.w_emb.w, tok_s, dx_p0, p0_u32, d as u32)?;
            }
            self.rmsnorm_fwd.launch(
                a,
                stream,
                dx_p0,
                self.layers[0].gamma1.w,
                xn_p0,
                inv_tmp_p0,
                p0_u32,
                d as u32,
                self.cfg.rms_eps,
            )?;

            for l in 0..n_layers {
                let lp = self.layers[l];
                let apply_rope_u32 = u32::from(!self.cfg.is_nope_layer(l));
                let seq_k = k_caches[l].subslice(b * per_seq_kv_bytes, per_seq_kv_bytes)?;
                let seq_v = v_caches[l].subslice(b * per_seq_kv_bytes, per_seq_kv_bytes)?;

                self.gemm_q4_nt.launch(
                    a,
                    stream,
                    &GemmQ4LaunchArgs::gemm_2d(
                        xn_p0,
                        lp.w_qkv.w,
                        dqkv_p0,
                        None,
                        p0_u32,
                        d_qkv as u32,
                        d as u32,
                    ),
                )?;

                if let Some(ref qk_k) = self.qk_norm_kernel {
                    let qn = lp.q_norm.expect("q_norm allocated when qk_norm=true").w;
                    let kn = lp.k_norm.expect("k_norm allocated when qk_norm=true").w;
                    qk_k.launch(
                        a,
                        stream,
                        &PackedQkvQkNormLaunchArgs {
                            qkv: dqkv_p0,
                            q_norm: qn,
                            k_norm: kn,
                            num_tokens: p0_u32,
                            n_heads: n_heads as u32,
                            n_kv_heads: n_kv_heads as u32,
                            head_dim: head_dim as u32,
                            rms_eps: self.cfg.rms_eps,
                        },
                    )?;
                }

                if p0 == 1 {
                    let mut kv_args = RopeSplitKvAppendLaunchArgs::new(
                        dqkv_p0,
                        q_out_p0,
                        seq_k,
                        seq_v,
                        1,
                        1,
                        0,
                        max_kv_len as u32,
                        n_heads as u32,
                        n_kv_heads as u32,
                        head_dim as u32,
                    );
                    kv_args.rope_theta = self.cfg.rope_theta;
                    kv_args.apply_rope = apply_rope_u32;
                    rope_kv.launch_split_arenas(a, &kv_arena, stream, &kv_args)?;

                    let da_args = DecodeAttnGqaF16KvLaunchArgs::new(
                        q_out_p0,
                        seq_k,
                        seq_v,
                        attn_out_p0,
                        1,
                        max_kv_len as u32,
                        n_heads as u32,
                        n_kv_heads as u32,
                        head_dim as u32,
                        1,
                    );
                    dec_attn.launch_split_arenas(a, &kv_arena, stream, &da_args)?;
                } else {
                    let (q_v, k_v, v_v, qkv_strides) = flash_attn_packed_qkv_views(
                        dqkv_p0,
                        n_heads as u32,
                        n_kv_heads as u32,
                        head_dim as u32,
                    )?;
                    let mut fwd_args = FlashAttnFwdLaunchArgs::new(
                        q_v,
                        k_v,
                        v_v,
                        attn_out_p0,
                        lse_p0,
                        1,
                        n_heads as u32,
                        n_kv_heads as u32,
                        p0_u32,
                        head_dim as u32,
                    );
                    fwd_args.rope_theta = self.cfg.rope_theta;
                    let fa_fwd = if self.cfg.is_nope_layer(l) {
                        self.flash_fwd_nope.as_ref().unwrap_or(&self.flash_fwd)
                    } else {
                        &self.flash_fwd
                    };
                    fa_fwd.launch_with_strides(a, stream, &fwd_args, Some(qkv_strides))?;

                    // Populate F16 KV cache for positions [0..p0) of sequence `b`.
                    let mut kv_args = RopeSplitKvAppendLaunchArgs::new(
                        dqkv_p0,
                        q_out_p0,
                        seq_k,
                        seq_v,
                        1,
                        p0_u32,
                        0,
                        max_kv_len as u32,
                        n_heads as u32,
                        n_kv_heads as u32,
                        head_dim as u32,
                    );
                    kv_args.rope_theta = self.cfg.rope_theta;
                    kv_args.apply_rope = apply_rope_u32;
                    rope_kv.launch_split_arenas(a, &kv_arena, stream, &kv_args)?;
                }

                self.gemm_q4_nt.launch(
                    a,
                    stream,
                    &GemmQ4LaunchArgs::gemm_2d(
                        attn_out_p0,
                        lp.w_o.w,
                        oproj_p0,
                        None,
                        p0_u32,
                        d as u32,
                        d_q as u32,
                    ),
                )?;
                self.residual_rmsnorm_fwd.launch(
                    a,
                    stream,
                    dx_p0,
                    oproj_p0,
                    lp.gamma2.w,
                    db_p0,
                    xn_p0,
                    inv_tmp_p0,
                    p0_u32,
                    d as u32,
                    self.cfg.rms_eps,
                )?;
                self.gemm_q4_nt.launch(
                    a,
                    stream,
                    &GemmQ4LaunchArgs::gemm_2d(
                        xn_p0,
                        lp.w_gate_up.w,
                        gu_p0,
                        None,
                        p0_u32,
                        two_f as u32,
                        d as u32,
                    ),
                )?;
                self.swiglu_fwd
                    .launch(a, stream, gu_p0, swi_p0, p0_u32, f as u32)?;
                self.gemm_q4_nt.launch(
                    a,
                    stream,
                    &GemmQ4LaunchArgs::gemm_2d(
                        swi_p0,
                        lp.w_down.w,
                        oproj_p0,
                        None,
                        p0_u32,
                        d as u32,
                        f as u32,
                    ),
                )?;
                let next_gamma = if l + 1 < n_layers {
                    self.layers[l + 1].gamma1.w
                } else {
                    self.gamma_final.w
                };
                self.residual_rmsnorm_fwd.launch(
                    a,
                    stream,
                    db_p0,
                    oproj_p0,
                    next_gamma,
                    dx_p0,
                    xn_p0,
                    inv_tmp_p0,
                    p0_u32,
                    d as u32,
                    self.cfg.rms_eps,
                )?;
            }

            // Overflow prefill tokens [p0..prompt.len()) via single-token decode steps.
            let last_hidden = if prompt.len() > p0 {
                let tok_1 = tok_slice_full.subslice(0, 4)?;
                let dx_1 = self.tmp.d_x.subslice(0, d * 4)?;
                let xn_1 = self.tmp.x_norm.subslice(0, d * 4)?;
                let q_out_1 = self.tmp.x_norm.subslice(0, d_q * 4)?;
                let db_1 = self.tmp.d_branch.subslice(0, d * 4)?;
                let attn_out_1 = self.tmp.d_branch.subslice(0, d_q * 4)?;
                let dqkv_1 = self.tmp.dqkv.subslice(0, d_qkv * 4)?;
                let oproj_1 = self.tmp.dqkv.subslice(0, d * 4)?;
                let gu_1 = self.tmp.d_gate_up.subslice(0, two_f * 4)?;
                let swi_1 = self.tmp.swiglu.subslice(0, f * 4)?;
                let inv_1 = self.tmp.d_vec.subslice(0, 4)?;

                for (pos, &tok) in prompt.iter().enumerate().skip(p0) {
                    let pos_u32 = pos as u32;
                    let tok_arr = [tok];
                    unsafe {
                        a.copy_htod_async(tok_1, u32_as_bytes(&tok_arr), stream)?;
                    }
                    if let Some(ref k) = self.emb_fwd_q4 {
                        k.launch(a, stream, self.w_emb.w, tok_1, dx_1, 1, v as u32, d as u32)?;
                    } else {
                        self.emb_fwd
                            .launch(a, stream, self.w_emb.w, tok_1, dx_1, 1, d as u32)?;
                    }
                    self.rmsnorm_fwd.launch(
                        a,
                        stream,
                        dx_1,
                        self.layers[0].gamma1.w,
                        xn_1,
                        inv_1,
                        1,
                        d as u32,
                        self.cfg.rms_eps,
                    )?;
                    for l in 0..n_layers {
                        let lp = self.layers[l];
                        let apply_rope_u32 = u32::from(!self.cfg.is_nope_layer(l));
                        let seq_k = k_caches[l].subslice(b * per_seq_kv_bytes, per_seq_kv_bytes)?;
                        let seq_v = v_caches[l].subslice(b * per_seq_kv_bytes, per_seq_kv_bytes)?;

                        self.gemm_q4_nt.launch(
                            a,
                            stream,
                            &GemmQ4LaunchArgs::gemm_2d(
                                xn_1,
                                lp.w_qkv.w,
                                dqkv_1,
                                None,
                                1,
                                d_qkv as u32,
                                d as u32,
                            ),
                        )?;
                        if let Some(ref qk_k) = self.qk_norm_kernel {
                            let qn = lp.q_norm.expect("q_norm allocated when qk_norm=true").w;
                            let kn = lp.k_norm.expect("k_norm allocated when qk_norm=true").w;
                            qk_k.launch(
                                a,
                                stream,
                                &PackedQkvQkNormLaunchArgs {
                                    qkv: dqkv_1,
                                    q_norm: qn,
                                    k_norm: kn,
                                    num_tokens: 1,
                                    n_heads: n_heads as u32,
                                    n_kv_heads: n_kv_heads as u32,
                                    head_dim: head_dim as u32,
                                    rms_eps: self.cfg.rms_eps,
                                },
                            )?;
                        }
                        let mut kv_args = RopeSplitKvAppendLaunchArgs::new(
                            dqkv_1,
                            q_out_1,
                            seq_k,
                            seq_v,
                            1,
                            1,
                            pos_u32,
                            max_kv_len as u32,
                            n_heads as u32,
                            n_kv_heads as u32,
                            head_dim as u32,
                        );
                        kv_args.rope_theta = self.cfg.rope_theta;
                        kv_args.apply_rope = apply_rope_u32;
                        rope_kv.launch_split_arenas(a, &kv_arena, stream, &kv_args)?;

                        let da_args = DecodeAttnGqaF16KvLaunchArgs::new(
                            q_out_1,
                            seq_k,
                            seq_v,
                            attn_out_1,
                            1,
                            max_kv_len as u32,
                            n_heads as u32,
                            n_kv_heads as u32,
                            head_dim as u32,
                            pos_u32 + 1,
                        );
                        dec_attn.launch_split_arenas(a, &kv_arena, stream, &da_args)?;

                        self.gemm_q4_nt.launch(
                            a,
                            stream,
                            &GemmQ4LaunchArgs::gemm_2d(
                                attn_out_1,
                                lp.w_o.w,
                                oproj_1,
                                None,
                                1,
                                d as u32,
                                d_q as u32,
                            ),
                        )?;
                        self.residual_rmsnorm_fwd.launch(
                            a,
                            stream,
                            dx_1,
                            oproj_1,
                            lp.gamma2.w,
                            db_1,
                            xn_1,
                            inv_1,
                            1,
                            d as u32,
                            self.cfg.rms_eps,
                        )?;
                        self.gemm_q4_nt.launch(
                            a,
                            stream,
                            &GemmQ4LaunchArgs::gemm_2d(
                                xn_1,
                                lp.w_gate_up.w,
                                gu_1,
                                None,
                                1,
                                two_f as u32,
                                d as u32,
                            ),
                        )?;
                        self.swiglu_fwd.launch(a, stream, gu_1, swi_1, 1, f as u32)?;
                        self.gemm_q4_nt.launch(
                            a,
                            stream,
                            &GemmQ4LaunchArgs::gemm_2d(
                                swi_1, lp.w_down.w, oproj_1, None, 1, d as u32, f as u32,
                            ),
                        )?;
                        let next_gamma = if l + 1 < n_layers {
                            self.layers[l + 1].gamma1.w
                        } else {
                            self.gamma_final.w
                        };
                        self.residual_rmsnorm_fwd.launch(
                            a,
                            stream,
                            db_1,
                            oproj_1,
                            next_gamma,
                            dx_1,
                            xn_1,
                            inv_1,
                            1,
                            d as u32,
                            self.cfg.rms_eps,
                        )?;
                    }
                }
                xn_1
            } else {
                self.tmp.x_norm.subslice((p0 - 1) * d * 4, d * 4)?
            };

            // Project last prompt token to logits [1, V] and sample generated token 0.
            let logits_1 = self.tmp.logits.subslice(0, v * 4)?;
            self.gemm_q4_nt.launch(
                a,
                stream,
                &GemmQ4LaunchArgs::gemm_2d(last_hidden, self.w_lm.w, logits_1, None, 1, v as u32, d as u32),
            )?;
            unsafe {
                a.copy_dtoh_async(&mut logits_bytes_one, logits_1, stream)?;
            }
            stream.synchronize()?;
            for (dst, chunk) in logits_host
                .iter_mut()
                .zip(logits_bytes_one.as_chunks::<4>().0.iter())
            {
                *dst = f32::from_le_bytes(*chunk);
            }

            let (tok, lp) = sample_next_token(&logits_host, prompt, &sequences[b], gen_cfg, &mut rng);
            sequences[b].push(tok);
            token_logprobs[b].push(lp);
            if gen_cfg.stop_token_ids.contains(&tok) {
                stopped_by_eos[b] = true;
            }
        }

        // ---- Phase 2: Batched Decode Loop (all B_gen sequences simultaneously!) ----
        let b_u32 = b_gen as u32;
        let tok_b = tok_slice_full.subslice(0, b_gen * 4)?;
        let pos_b = pos_slice_full.subslice(0, b_gen * 4)?;
        let kvl_b = kv_lens_slice_full.subslice(0, b_gen * 4)?;
        let dx_b = self.tmp.d_x.subslice(0, b_gen * d * 4)?;
        let xn_b = self.tmp.x_norm.subslice(0, b_gen * d * 4)?;
        let q_out_b = self.tmp.x_norm.subslice(0, b_gen * d_q * 4)?;
        let db_b = self.tmp.d_branch.subslice(0, b_gen * d * 4)?;
        let attn_out_b = self.tmp.d_branch.subslice(0, b_gen * d_q * 4)?;
        let dqkv_b = self.tmp.dqkv.subslice(0, b_gen * d_qkv * 4)?;
        let oproj_b = self.tmp.dqkv.subslice(0, b_gen * d * 4)?;
        let gu_b = self.tmp.d_gate_up.subslice(0, b_gen * two_f * 4)?;
        let swi_b = self.tmp.swiglu.subslice(0, b_gen * f * 4)?;
        let inv_b = self.tmp.d_vec.subslice(0, b_gen * 4)?;

        let mut step_tokens = vec![0u32; b_gen];
        let mut step_pos = vec![0u32; b_gen];
        let mut step_kvl = vec![1u32; b_gen];
        let chunk_b = self.effective_lm_head_chunk_tokens.min(b_gen).max(1);
        let mut logits_batch_bytes = vec![0u8; chunk_b * v * 4];

        for _step in 1..gen_cfg.max_new_tokens {
            if stopped_by_eos.iter().all(|&s| s) {
                break;
            }
            for b in 0..b_gen {
                if stopped_by_eos[b] {
                    step_tokens[b] = 0;
                    step_pos[b] = 0;
                    step_kvl[b] = 1;
                } else {
                    step_tokens[b] = *sequences[b].last().unwrap();
                    step_pos[b] = cur_pos[b];
                    step_kvl[b] = cur_pos[b] + 1;
                }
            }
            unsafe {
                a.copy_htod_async(tok_b, u32_as_bytes(&step_tokens), stream)?;
                a.copy_htod_async(pos_b, u32_as_bytes(&step_pos), stream)?;
                a.copy_htod_async(kvl_b, u32_as_bytes(&step_kvl), stream)?;
            }

            if let Some(ref k) = self.emb_fwd_q4 {
                k.launch(a, stream, self.w_emb.w, tok_b, dx_b, b_u32, v as u32, d as u32)?;
            } else {
                self.emb_fwd
                    .launch(a, stream, self.w_emb.w, tok_b, dx_b, b_u32, d as u32)?;
            }
            self.rmsnorm_fwd.launch(
                a,
                stream,
                dx_b,
                self.layers[0].gamma1.w,
                xn_b,
                inv_b,
                b_u32,
                d as u32,
                self.cfg.rms_eps,
            )?;

            for l in 0..n_layers {
                let lp = self.layers[l];
                let apply_rope_u32 = u32::from(!self.cfg.is_nope_layer(l));

                self.gemm_q4_nt.launch(
                    a,
                    stream,
                    &GemmQ4LaunchArgs::gemm_2d(
                        xn_b,
                        lp.w_qkv.w,
                        dqkv_b,
                        None,
                        b_u32,
                        d_qkv as u32,
                        d as u32,
                    ),
                )?;

                if let Some(ref qk_k) = self.qk_norm_kernel {
                    let qn = lp.q_norm.expect("q_norm allocated when qk_norm=true").w;
                    let kn = lp.k_norm.expect("k_norm allocated when qk_norm=true").w;
                    qk_k.launch(
                        a,
                        stream,
                        &PackedQkvQkNormLaunchArgs {
                            qkv: dqkv_b,
                            q_norm: qn,
                            k_norm: kn,
                            num_tokens: b_u32,
                            n_heads: n_heads as u32,
                            n_kv_heads: n_kv_heads as u32,
                            head_dim: head_dim as u32,
                            rms_eps: self.cfg.rms_eps,
                        },
                    )?;
                }

                let mut kv_args = RopeSplitKvAppendLaunchArgs::new(
                    dqkv_b,
                    q_out_b,
                    k_caches[l],
                    v_caches[l],
                    b_u32,
                    1,
                    0,
                    max_kv_len as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                );
                kv_args.per_batch_pos = Some(pos_b);
                kv_args.rope_theta = self.cfg.rope_theta;
                kv_args.apply_rope = apply_rope_u32;
                rope_kv.launch_split_arenas(a, &kv_arena, stream, &kv_args)?;

                let mut da_args = DecodeAttnGqaF16KvLaunchArgs::new(
                    q_out_b,
                    k_caches[l],
                    v_caches[l],
                    attn_out_b,
                    b_u32,
                    max_kv_len as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    1,
                );
                da_args.kv_lens = Some(kvl_b);
                dec_attn.launch_split_arenas(a, &kv_arena, stream, &da_args)?;

                self.gemm_q4_nt.launch(
                    a,
                    stream,
                    &GemmQ4LaunchArgs::gemm_2d(
                        attn_out_b,
                        lp.w_o.w,
                        oproj_b,
                        None,
                        b_u32,
                        d as u32,
                        d_q as u32,
                    ),
                )?;
                self.residual_rmsnorm_fwd.launch(
                    a,
                    stream,
                    dx_b,
                    oproj_b,
                    lp.gamma2.w,
                    db_b,
                    xn_b,
                    inv_b,
                    b_u32,
                    d as u32,
                    self.cfg.rms_eps,
                )?;
                self.gemm_q4_nt.launch(
                    a,
                    stream,
                    &GemmQ4LaunchArgs::gemm_2d(
                        xn_b,
                        lp.w_gate_up.w,
                        gu_b,
                        None,
                        b_u32,
                        two_f as u32,
                        d as u32,
                    ),
                )?;
                self.swiglu_fwd
                    .launch(a, stream, gu_b, swi_b, b_u32, f as u32)?;
                self.gemm_q4_nt.launch(
                    a,
                    stream,
                    &GemmQ4LaunchArgs::gemm_2d(
                        swi_b, lp.w_down.w, oproj_b, None, b_u32, d as u32, f as u32,
                    ),
                )?;
                let next_gamma = if l + 1 < n_layers {
                    self.layers[l + 1].gamma1.w
                } else {
                    self.gamma_final.w
                };
                self.residual_rmsnorm_fwd.launch(
                    a,
                    stream,
                    db_b,
                    oproj_b,
                    next_gamma,
                    dx_b,
                    xn_b,
                    inv_b,
                    b_u32,
                    d as u32,
                    self.cfg.rms_eps,
                )?;
            }

            // Chunked LM head across `b_gen` sequences + host sampling.
            let mut bs = 0usize;
            while bs < b_gen {
                let cur_b = (b_gen - bs).min(chunk_b);
                let x_chunk = xn_b.subslice(bs * d * 4, cur_b * d * 4)?;
                let logits_chunk = self.tmp.logits.subslice(0, cur_b * v * 4)?;
                self.gemm_q4_nt.launch(
                    a,
                    stream,
                    &GemmQ4LaunchArgs::gemm_2d(
                        x_chunk,
                        self.w_lm.w,
                        logits_chunk,
                        None,
                        cur_b as u32,
                        v as u32,
                        d as u32,
                    ),
                )?;
                let byte_len = cur_b * v * 4;
                unsafe {
                    a.copy_dtoh_async(&mut logits_batch_bytes[..byte_len], logits_chunk, stream)?;
                }
                stream.synchronize()?;

                for local_b in 0..cur_b {
                    let b = bs + local_b;
                    if stopped_by_eos[b] {
                        continue;
                    }
                    let row_off = local_b * v * 4;
                    let row_bytes = &logits_batch_bytes[row_off..row_off + v * 4];
                    for (dst, chunk) in logits_host
                        .iter_mut()
                        .zip(row_bytes.as_chunks::<4>().0.iter())
                    {
                        *dst = f32::from_le_bytes(*chunk);
                    }
                    let (tok, lp) = sample_next_token(
                        &logits_host,
                        prompts[b],
                        &sequences[b],
                        gen_cfg,
                        &mut rng,
                    );
                    cur_pos[b] += 1;
                    sequences[b].push(tok);
                    token_logprobs[b].push(lp);
                    if gen_cfg.stop_token_ids.contains(&tok) {
                        stopped_by_eos[b] = true;
                    }
                }
                bs += cur_b;
            }
        }

        // Ensure all GPU work referencing `kv_arena` completes before dropping `kv_arena`.
        stream.synchronize()?;
        drop(kv_arena);

        Ok(GenerateBatchResult {
            sequences,
            token_logprobs,
            stopped_by_eos,
            kv_cache_bytes: total_kv_bytes,
        })
    }

    /// Runs a batch-1 KV-cached forward chunk of length `tokens.len()` starting at `pos_offset`
    /// into an externally owned persistent FP16 `kv_arena` (used by [`crate::DecodeSession`]).
    ///
    /// - Uses `DecodeAttnGqaF16KvKernel` when `cur_t == 1` and `ChunkedCausalAttnGqaF16KvKernel`
    ///   when `cur_t > 1`, honoring `is_nope_layer(l)` and `rope_theta`.
    /// - When `compute_last_logits` is `Some(dst)`, runs the `1 x V` Q4 LM head on ONLY the final
    ///   token (`cur_t - 1`), copies the `[V]` FP32 logits into `dst`, and synchronizes `stream`.
    /// - Performs zero `cudaMalloc` / `cudaFree` calls.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_kv_forward_chunk(
        &mut self,
        ctx: &DeviceContext,
        kv_arena: &VramArena,
        k_caches: &[BufferSlice],
        v_caches: &[BufferSlice],
        tokens: &[u32],
        pos_offset: usize,
        max_kv_len: usize,
        compute_last_logits: Option<&mut [f32]>,
    ) -> Result<()> {
        let cur_t = tokens.len();
        if cur_t == 0 {
            return Ok(());
        }
        if cur_t > self.cfg.num_tokens() {
            return Err(CodegenError::InvalidLaunch(format!(
                "run_kv_forward_chunk cur_t ({cur_t}) exceeds engine num_tokens capacity ({})",
                self.cfg.num_tokens()
            )));
        }
        let end_pos = pos_offset.checked_add(cur_t).ok_or_else(|| {
            CodegenError::InvalidLaunch("run_kv_forward_chunk pos_offset + cur_t overflow".into())
        })?;
        if end_pos > max_kv_len {
            return Err(CodegenError::InvalidLaunch(format!(
                "run_kv_forward_chunk pos_offset ({pos_offset}) + cur_t ({cur_t}) = {end_pos} exceeds max_kv_len ({max_kv_len})"
            )));
        }
        let n_layers = self.cfg.n_layers;
        if k_caches.len() != n_layers || v_caches.len() != n_layers {
            return Err(CodegenError::InvalidLaunch(format!(
                "run_kv_forward_chunk expected {n_layers} KV cache layers, got ({}, {})",
                k_caches.len(),
                v_caches.len()
            )));
        }

        self.ensure_decode_kernels(ctx)?;
        if cur_t > 1 {
            self.ensure_chunked_attn_kernel(ctx)?;
        }

        let d = self.cfg.d_model;
        let d_q = self.cfg.d_q();
        let d_qkv = self.cfg.d_qkv();
        let f = self.cfg.d_ffn;
        let two_f = 2 * f;
        let v = self.cfg.vocab_size;
        let n_heads = self.cfg.n_heads;
        let n_kv_heads = self.cfg.n_kv_heads;
        let head_dim = self.cfg.head_dim;
        let cur_t_u32 = cur_t as u32;
        let pos_u32 = pos_offset as u32;
        let max_kv_u32 = max_kv_len as u32;

        let stream = ctx.compute_stream();
        let a = self.arena.arena();
        let tok_slice = self
            .arena
            .layout()
            .slot_subslice(0, self.slot_offsets.token_ids.0, self.slot_offsets.token_ids.1)?
            .subslice(0, cur_t * 4)?;
        unsafe {
            a.copy_htod_async(tok_slice, u32_as_bytes(tokens), stream)?;
        }

        let dx = self.tmp.d_x.subslice(0, cur_t * d * 4)?;
        let xn = self.tmp.x_norm.subslice(0, cur_t * d * 4)?;
        let q_out = self.tmp.x_norm.subslice(0, cur_t * d_q * 4)?;
        let db = self.tmp.d_branch.subslice(0, cur_t * d * 4)?;
        let attn_out = self.tmp.d_branch.subslice(0, cur_t * d_q * 4)?;
        let dqkv = self.tmp.dqkv.subslice(0, cur_t * d_qkv * 4)?;
        let oproj = self.tmp.dqkv.subslice(0, cur_t * d * 4)?;
        let gu = self.tmp.d_gate_up.subslice(0, cur_t * two_f * 4)?;
        let swi = self.tmp.swiglu.subslice(0, cur_t * f * 4)?;
        let inv_tmp = self.tmp.d_vec.subslice(0, cur_t * 4)?;

        if let Some(ref k) = self.emb_fwd_q4 {
            k.launch(
                a,
                stream,
                self.w_emb.w,
                tok_slice,
                dx,
                cur_t_u32,
                v as u32,
                d as u32,
            )?;
        } else {
            self.emb_fwd
                .launch(a, stream, self.w_emb.w, tok_slice, dx, cur_t_u32, d as u32)?;
        }
        self.rmsnorm_fwd.launch(
            a,
            stream,
            dx,
            self.layers[0].gamma1.w,
            xn,
            inv_tmp,
            cur_t_u32,
            d as u32,
            self.cfg.rms_eps,
        )?;

        let rope_kv = self.rope_kv_append.as_ref().expect("rope_kv_append compiled");
        let dec_attn = self.decode_attn.as_ref().expect("decode_attn compiled");
        let chunk_attn = self.chunked_attn.as_ref();

        for l in 0..n_layers {
            let lp = self.layers[l];
            let apply_rope_u32 = u32::from(!self.cfg.is_nope_layer(l));

            self.gemm_q4_nt.launch(
                a,
                stream,
                &GemmQ4LaunchArgs::gemm_2d(
                    xn,
                    lp.w_qkv.w,
                    dqkv,
                    None,
                    cur_t_u32,
                    d_qkv as u32,
                    d as u32,
                ),
            )?;

            if let Some(ref qk_k) = self.qk_norm_kernel {
                let qn = lp.q_norm.expect("q_norm allocated when qk_norm=true").w;
                let kn = lp.k_norm.expect("k_norm allocated when qk_norm=true").w;
                qk_k.launch(
                    a,
                    stream,
                    &PackedQkvQkNormLaunchArgs {
                        qkv: dqkv,
                        q_norm: qn,
                        k_norm: kn,
                        num_tokens: cur_t_u32,
                        n_heads: n_heads as u32,
                        n_kv_heads: n_kv_heads as u32,
                        head_dim: head_dim as u32,
                        rms_eps: self.cfg.rms_eps,
                    },
                )?;
            }

            let mut kv_args = RopeSplitKvAppendLaunchArgs::new(
                dqkv,
                q_out,
                k_caches[l],
                v_caches[l],
                1,
                cur_t_u32,
                pos_u32,
                max_kv_u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
            );
            kv_args.rope_theta = self.cfg.rope_theta;
            kv_args.apply_rope = apply_rope_u32;
            rope_kv.launch_split_arenas(a, kv_arena, stream, &kv_args)?;

            if cur_t == 1 {
                let da_args = DecodeAttnGqaF16KvLaunchArgs::new(
                    q_out,
                    k_caches[l],
                    v_caches[l],
                    attn_out,
                    1,
                    max_kv_u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    pos_u32 + 1,
                );
                dec_attn.launch_split_arenas(a, kv_arena, stream, &da_args)?;
            } else {
                let ca_args = ChunkedCausalAttnGqaF16KvLaunchArgs::new(
                    q_out,
                    k_caches[l],
                    v_caches[l],
                    attn_out,
                    cur_t_u32,
                    pos_u32,
                    max_kv_u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                );
                chunk_attn
                    .expect("chunked_attn compiled when cur_t > 1")
                    .launch_split_arenas(a, kv_arena, stream, &ca_args)?;
            }

            self.gemm_q4_nt.launch(
                a,
                stream,
                &GemmQ4LaunchArgs::gemm_2d(
                    attn_out,
                    lp.w_o.w,
                    oproj,
                    None,
                    cur_t_u32,
                    d as u32,
                    d_q as u32,
                ),
            )?;
            self.residual_rmsnorm_fwd.launch(
                a,
                stream,
                dx,
                oproj,
                lp.gamma2.w,
                db,
                xn,
                inv_tmp,
                cur_t_u32,
                d as u32,
                self.cfg.rms_eps,
            )?;
            self.gemm_q4_nt.launch(
                a,
                stream,
                &GemmQ4LaunchArgs::gemm_2d(
                    xn,
                    lp.w_gate_up.w,
                    gu,
                    None,
                    cur_t_u32,
                    two_f as u32,
                    d as u32,
                ),
            )?;
            self.swiglu_fwd
                .launch(a, stream, gu, swi, cur_t_u32, f as u32)?;
            self.gemm_q4_nt.launch(
                a,
                stream,
                &GemmQ4LaunchArgs::gemm_2d(
                    swi,
                    lp.w_down.w,
                    oproj,
                    None,
                    cur_t_u32,
                    d as u32,
                    f as u32,
                ),
            )?;
            let next_gamma = if l + 1 < n_layers {
                self.layers[l + 1].gamma1.w
            } else {
                self.gamma_final.w
            };
            self.residual_rmsnorm_fwd.launch(
                a,
                stream,
                db,
                oproj,
                next_gamma,
                dx,
                xn,
                inv_tmp,
                cur_t_u32,
                d as u32,
                self.cfg.rms_eps,
            )?;
        }

        if let Some(logits_dst) = compute_last_logits {
            if logits_dst.len() != v {
                return Err(CodegenError::InvalidLaunch(format!(
                    "run_kv_forward_chunk logits_dst len ({}) != vocab_size ({v})",
                    logits_dst.len()
                )));
            }
            let last_hidden = xn.subslice((cur_t - 1) * d * 4, d * 4)?;
            let logits_1 = self.tmp.logits.subslice(0, v * 4)?;
            self.gemm_q4_nt.launch(
                a,
                stream,
                &GemmQ4LaunchArgs::gemm_2d(
                    last_hidden,
                    self.w_lm.w,
                    logits_1,
                    None,
                    1,
                    v as u32,
                    d as u32,
                ),
            )?;
            let mut logits_bytes = vec![0u8; v * 4];
            unsafe {
                a.copy_dtoh_async(&mut logits_bytes, logits_1, stream)?;
            }
            stream.synchronize()?;
            for (dst, chunk) in logits_dst
                .iter_mut()
                .zip(logits_bytes.as_chunks::<4>().0.iter())
            {
                *dst = f32::from_le_bytes(*chunk);
            }
        }

        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
enum GradSink {
    None,
    InlineOpt(AdamWParams),
    HostAccum,
}

/// Samples the next token from `raw_logits` using repetition penalty, temperature, top-k, and
/// top-p filtering, returning `(token_id, exact_raw_log_softmax_prob)`.
fn sample_next_token(
    raw_logits: &[f32],
    prompt: &[u32],
    generated: &[u32],
    cfg: &GenerateConfig,
    rng: &mut SplitMix64,
) -> (u32, f32) {
    let v = raw_logits.len();
    debug_assert!(v > 0);

    // 1. Exact raw-logit log-normalizer (T = 1.0) in FP64 so returned logprobs match eval_token_logprobs.
    let mut raw_max = f64::NEG_INFINITY;
    for &z in raw_logits {
        let z64 = z as f64;
        if z64 > raw_max {
            raw_max = z64;
        }
    }
    let mut raw_sum_exp = 0.0f64;
    for &z in raw_logits {
        raw_sum_exp += ((z as f64) - raw_max).exp();
    }
    let raw_log_norm = raw_max + raw_sum_exp.ln();

    // 2. Apply optional repetition penalty onto a working buffer only if needed.
    let mut penalized: Vec<f32>;
    let work_logits: &[f32] = if (cfg.repetition_penalty - 1.0).abs() > 1e-6 {
        penalized = raw_logits.to_vec();
        let pen = cfg.repetition_penalty;
        // Deduplicate seen tokens by sorting a tiny temporary vector.
        let mut seen: Vec<u32> = Vec::with_capacity(prompt.len() + generated.len());
        seen.extend_from_slice(prompt);
        seen.extend_from_slice(generated);
        seen.sort_unstable();
        seen.dedup();
        for tok in seen {
            if let Some(slot) = penalized.get_mut(tok as usize) {
                if *slot > 0.0 {
                    *slot /= pen;
                } else {
                    *slot *= pen;
                }
            }
        }
        &penalized
    } else {
        raw_logits
    };

    // 3. Greedy path (`temperature == 0.0`)
    if cfg.temperature <= 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &z) in work_logits.iter().enumerate() {
            if z > best_val {
                best_val = z;
                best_idx = i;
            }
        }
        let lp = (raw_logits[best_idx] as f64 - raw_log_norm) as f32;
        return (best_idx as u32, lp);
    }

    // 4. Temperature + Top-K + Top-P sampling
    let inv_t = 1.0f64 / (cfg.temperature as f64);
    let mut max_scaled = f64::NEG_INFINITY;
    for &z in work_logits {
        let s = (z as f64) * inv_t;
        if s > max_scaled {
            max_scaled = s;
        }
    }

    let mut cands: Vec<(u32, f64)> = if cfg.top_k > 0 && cfg.top_k < v {
        // Fast O(V) top-k selection using threshold pre-filter when safe or direct select_nth.
        let mut all: Vec<(u32, f64)> = work_logits
            .iter()
            .enumerate()
            .map(|(i, &z)| (i as u32, (z as f64) * inv_t))
            .collect();
        let k = cfg.top_k;
        all.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        all.truncate(k);
        all
    } else {
        // Filter out negligible tail (< exp(-20) = 2e-9 relative mass) before sorting for top-p.
        let thresh = max_scaled - 20.0;
        let mut kept: Vec<(u32, f64)> = work_logits
            .iter()
            .enumerate()
            .filter_map(|(i, &z)| {
                let s = (z as f64) * inv_t;
                if s >= thresh {
                    Some((i as u32, s))
                } else {
                    None
                }
            })
            .collect();
        if kept.is_empty() {
            kept.push((0, max_scaled));
        }
        kept
    };

    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let top_s = cands[0].1;
    let mut probs: Vec<(u32, f64)> = Vec::with_capacity(cands.len());
    let mut sum_p = 0.0f64;
    for &(id, s) in &cands {
        let p = (s - top_s).exp();
        sum_p += p;
        probs.push((id, p));
    }

    if cfg.top_p < 1.0 {
        let cutoff = (cfg.top_p as f64) * sum_p;
        let mut cum = 0.0f64;
        let mut keep_n = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep_n += 1;
            if cum >= cutoff {
                break;
            }
        }
        probs.truncate(keep_n.max(1));
        sum_p = probs.iter().map(|&(_, p)| p).sum();
    }

    let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let target = u * sum_p;
    let mut acc = 0.0f64;
    let mut chosen = probs.last().unwrap().0;
    for &(id, p) in &probs {
        acc += p;
        if acc >= target {
            chosen = id;
            break;
        }
    }
    let lp = (raw_logits[chosen as usize] as f64 - raw_log_norm) as f32;
    (chosen, lp)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn read_f32_slice(
        arena: &VramArena,
        stream: &GpuStream,
        slice: BufferSlice,
    ) -> Vec<f32> {
        let mut bytes = vec![0u8; slice.len];
        unsafe {
            arena.copy_dtoh_async(&mut bytes, slice, stream).unwrap();
        }
        stream.synchronize().unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    fn write_f32_slice(
        arena: &VramArena,
        stream: &GpuStream,
        slice: BufferSlice,
        vals: &[f32],
    ) {
        unsafe {
            arena
                .copy_htod_async(slice, f32_as_bytes(vals), stream)
                .unwrap();
        }
        stream.synchronize().unwrap();
    }

    fn read_bytes_slice(
        arena: &VramArena,
        stream: &GpuStream,
        slice: BufferSlice,
    ) -> Vec<u8> {
        let mut bytes = vec![0u8; slice.len];
        unsafe {
            arena.copy_dtoh_async(&mut bytes, slice, stream).unwrap();
        }
        stream.synchronize().unwrap();
        bytes
    }

    fn write_bytes_slice(
        arena: &VramArena,
        stream: &GpuStream,
        slice: BufferSlice,
        bytes: &[u8],
    ) {
        unsafe {
            arena.copy_htod_async(slice, bytes, stream).unwrap();
        }
        stream.synchronize().unwrap();
    }

    fn tiny_cfg(checkpoint_layers: bool) -> Transformer4BitConfig {
        Transformer4BitConfig {
            vocab_size: 64,
            n_layers: 2,
            d_model: 64,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 64,
            d_ffn: 128,
            q4_group_size: 32,
            batch_size: 2,
            seq_len: 32,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
            checkpoint_layers,
            remat_policy: None,
            streaming_optimizer: false,
            f16_gate_up: false,
            f16_residual: false,
            optimizer_kind: OptimizerKind::AdamWFp32,
            q4_embeddings: false,
            tie_embeddings: false,
            max_host_ram_bytes: None,
            no_rope_layer_interval: None,
            lm_head_vocab_tile: 0,
            lm_head_chunk_tokens: 32,
            num_slots: 1,
            arch: TargetArch::Sm61,
            inference_only: false,
            skip_weight_init: false,
            qk_norm: false,
        }
    }

    fn tiny_cfg_with_policy(policy: RematPolicy) -> Transformer4BitConfig {
        let mut cfg = tiny_cfg(matches!(policy, RematPolicy::Full));
        cfg.remat_policy = Some(policy);
        cfg
    }

    fn make_structured_batch(
        batch_size: usize,
        seq_len: usize,
        vocab_size: usize,
    ) -> (Vec<u32>, Vec<u32>) {
        let mut tokens = Vec::with_capacity(batch_size * seq_len);
        let mut targets = Vec::with_capacity(batch_size * seq_len);
        for b in 0..batch_size {
            let period = 8 + (b % 4);
            for pos in 0..seq_len {
                let cur = ((b * 7 + pos) % period) % vocab_size;
                let nxt = ((b * 7 + pos + 1) % period) % vocab_size;
                tokens.push(cur as u32);
                targets.push(nxt as u32);
            }
        }
        (tokens, targets)
    }

    #[test]
    fn helper_kernels_jit_sm61_and_sm52_zero_spills() {
        let ctx = DeviceContext::new(0).expect("CUDA init");

        for arch in [TargetArch::Sm61, TargetArch::Sm52] {
            let k_emb_f = EmbeddingFwdKernel::compile(&ctx, arch).expect("emb_fwd");
            let k_emb_f16 = EmbeddingFwdF16Kernel::compile(&ctx, arch).expect("emb_fwd_f16");
            let k_emb_b = EmbeddingBwdKernel::compile(&ctx, arch).expect("emb_bwd");
            let k_rms_f = RmsNormFwdInvKernel::compile(&ctx, arch).expect("rms_fwd");
            let k_rms_f16 = RmsNormFwdInvF16Kernel::compile(&ctx, arch).expect("rms_fwd_f16");
            let k_rrms_f = ResidualRmsNormFwdInvKernel::compile(&ctx, arch).expect("res_rms_fwd");
            let k_rrms_f16 =
                ResidualRmsNormFwdInvF16Kernel::compile(&ctx, arch).expect("res_rms_fwd_f16");
            let k_rms_b = RmsNormBwdKernel::compile(&ctx, arch).expect("rms_bwd");
            let k_rms_b16 = RmsNormBwdF16Kernel::compile(&ctx, arch).expect("rms_bwd_f16");
            let k_swi_f = SwiGluFwdKernel::compile(&ctx, arch).expect("swiglu_fwd");
            let k_swi_b = SwiGluBwdKernel::compile(&ctx, arch).expect("swiglu_bwd");
            let k_swi_f16 = SwiGluFwdF16Kernel::compile(&ctx, arch).expect("swiglu_fwd_f16");
            let k_swi_b16 = SwiGluBwdF16Kernel::compile(&ctx, arch).expect("swiglu_bwd_f16");
            let k_add = AddInplaceKernel::compile(&ctx, arch).expect("add_inplace");
            let k_ce = SparseCrossEntropyFwdBwdKernel::compile(&ctx, arch).expect("sparse_ce");

            let entries: [(&str, &JitStats, Option<OccupancyInfo>); 15] = [
                ("emb_fwd", k_emb_f.jit_stats(), k_emb_f.occupancy()),
                ("emb_fwd_f16", k_emb_f16.jit_stats(), k_emb_f16.occupancy()),
                ("emb_bwd", k_emb_b.jit_stats(), k_emb_b.occupancy()),
                ("rms_fwd", k_rms_f.jit_stats(), k_rms_f.occupancy()),
                ("rms_fwd_f16", k_rms_f16.jit_stats(), k_rms_f16.occupancy()),
                ("res_rms_fwd", k_rrms_f.jit_stats(), k_rrms_f.occupancy()),
                ("res_rms_f16", k_rrms_f16.jit_stats(), k_rrms_f16.occupancy()),
                ("rms_bwd", k_rms_b.jit_stats(), k_rms_b.occupancy()),
                ("rms_bwd_f16", k_rms_b16.jit_stats(), k_rms_b16.occupancy()),
                ("swiglu_fwd", k_swi_f.jit_stats(), k_swi_f.occupancy()),
                ("swiglu_bwd", k_swi_b.jit_stats(), k_swi_b.occupancy()),
                ("swiglu_f16_f", k_swi_f16.jit_stats(), k_swi_f16.occupancy()),
                ("swiglu_f16_b", k_swi_b16.jit_stats(), k_swi_b16.occupancy()),
                ("add_inplace", k_add.jit_stats(), k_add.occupancy()),
                ("sparse_ce", k_ce.jit_stats(), k_ce.occupancy()),
            ];

            for (name, st, occ) in entries {
                let regs = st.registers.unwrap_or_else(|| {
                    panic!("{name} ({arch}) missing register count: {}", st.raw_log)
                });
                let stack = st.stack_frame_bytes.unwrap_or(0);
                let spill_st = st.spill_stores_bytes.unwrap_or(0);
                let spill_ld = st.spill_loads_bytes.unwrap_or(0);
                let occ_pct = occ.map(|o| o.percent()).unwrap_or(0.0);
                eprintln!(
                    "[JIT {arch}] {name:<12}: regs={regs:2}, smem={:4} B, stack={stack}, spills={spill_st}/{spill_ld}, occ={occ_pct:.1}%",
                    st.smem_bytes.unwrap_or(0)
                );
                assert_eq!(stack, 0, "{name} ({arch}) has non-zero stack: {stack}");
                assert_eq!(
                    spill_st, 0,
                    "{name} ({arch}) has spill stores: {spill_st}"
                );
                assert_eq!(
                    spill_ld, 0,
                    "{name} ({arch}) has spill loads: {spill_ld}"
                );
                assert!(
                    regs <= 32,
                    "{name} ({arch}) exceeded 32 register budget (100% occ): {regs}"
                );
                assert!(
                    occ_pct >= 99.9,
                    "{name} ({arch}) occupancy below 100%: {occ_pct:.1}%"
                );
            }
        }
    }

    #[test]
    fn tiny_transformer_checkpoint_vs_full_equivalence() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut eng_full =
            Transformer4BitEngine::new(&ctx, tiny_cfg(false)).expect("full engine");
        let mut eng_ckpt =
            Transformer4BitEngine::new(&ctx, tiny_cfg(true)).expect("ckpt engine");

        assert!(
            eng_ckpt.vram_stats().region2_saved_bytes < eng_full.vram_stats().region2_saved_bytes,
            "checkpointed Region 2 must be smaller than full"
        );

        let (tokens, targets) = make_structured_batch(2, 32, 64);
        let loss_full = eng_full
            .forward_backward(&ctx, &tokens, &targets)
            .expect("full fwd+bwd");
        let loss_ckpt = eng_ckpt
            .forward_backward(&ctx, &tokens, &targets)
            .expect("ckpt fwd+bwd");

        assert!(
            (loss_full - loss_ckpt).abs() < 1e-5,
            "loss mismatch: full={loss_full}, ckpt={loss_ckpt}"
        );

        let stream = ctx.compute_stream();
        let check_grad = |name: &str, s_full: BufferSlice, s_ckpt: BufferSlice| {
            let g_f = read_f32_slice(eng_full.arena.arena(), stream, s_full);
            let g_c = read_f32_slice(eng_ckpt.arena.arena(), stream, s_ckpt);
            let max_diff = g_f
                .iter()
                .zip(g_c.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "grad mismatch for {name}: max_diff={max_diff}"
            );
        };

        check_grad(
            "w_emb",
            eng_full.w_emb.grad.unwrap(),
            eng_ckpt.w_emb.grad.unwrap(),
        );
        check_grad(
            "gamma_final",
            eng_full.gamma_final.grad.unwrap(),
            eng_ckpt.gamma_final.grad.unwrap(),
        );
        check_grad(
            "w_lm",
            eng_full.w_lm.grad.unwrap(),
            eng_ckpt.w_lm.grad.unwrap(),
        );
        for l in 0..2 {
            let lf = &eng_full.layers[l];
            let lc = &eng_ckpt.layers[l];
            check_grad("gamma1", lf.gamma1.grad.unwrap(), lc.gamma1.grad.unwrap());
            check_grad("w_qkv", lf.w_qkv.grad.unwrap(), lc.w_qkv.grad.unwrap());
            check_grad("w_o", lf.w_o.grad.unwrap(), lc.w_o.grad.unwrap());
            check_grad("gamma2", lf.gamma2.grad.unwrap(), lc.gamma2.grad.unwrap());
            check_grad(
                "w_gate_up",
                lf.w_gate_up.grad.unwrap(),
                lc.w_gate_up.grad.unwrap(),
            );
            check_grad("w_down", lf.w_down.grad.unwrap(), lc.w_down.grad.unwrap());
        }
    }

    #[test]
    fn tiny_transformer_finite_difference_grad_check() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut eng = Transformer4BitEngine::new(&ctx, tiny_cfg(true)).expect("engine");
        let (tokens, targets) = make_structured_batch(2, 32, 64);

        let base_loss = eng
            .forward_backward(&ctx, &tokens, &targets)
            .expect("fwd+bwd");
        assert!(base_loss.is_finite());

        let stream = ctx.compute_stream();

        // Snapshot analytic gradients before eval_loss checks
        let g_emb = read_f32_slice(eng.arena.arena(), stream, eng.w_emb.grad.unwrap());
        let g_gamma1_0 =
            read_f32_slice(eng.arena.arena(), stream, eng.layers[0].gamma1.grad.unwrap());
        let g_gamma2_1 =
            read_f32_slice(eng.arena.arena(), stream, eng.layers[1].gamma2.grad.unwrap());
        let g_gamma_final =
            read_f32_slice(eng.arena.arena(), stream, eng.gamma_final.grad.unwrap());
        let g_w_down_1 =
            read_f32_slice(eng.arena.arena(), stream, eng.layers[1].w_down.grad.unwrap());
        let g_w_gate_up_1 = read_f32_slice(
            eng.arena.arena(),
            stream,
            eng.layers[1].w_gate_up.grad.unwrap(),
        );
        let g_w_qkv_0 =
            read_f32_slice(eng.arena.arena(), stream, eng.layers[0].w_qkv.grad.unwrap());

        // 1. Check FP32 parameter finite differences (w_emb, gamma1, gamma2, gamma_final)
        let eps = 2e-3f32;
        let check_fp32_param = |eng: &mut Transformer4BitEngine,
                                name: &str,
                                param_w: BufferSlice,
                                analytic: &[f32],
                                indices: &[usize]| {
            let mut orig = read_f32_slice(eng.arena.arena(), stream, param_w);
            for &idx in indices {
                let saved = orig[idx];
                orig[idx] = saved + eps;
                write_f32_slice(eng.arena.arena(), stream, param_w, &orig);
                let l_plus = eng.eval_loss(&ctx, &tokens, &targets).unwrap();

                orig[idx] = saved - eps;
                write_f32_slice(eng.arena.arena(), stream, param_w, &orig);
                let l_minus = eng.eval_loss(&ctx, &tokens, &targets).unwrap();

                orig[idx] = saved;
                write_f32_slice(eng.arena.arena(), stream, param_w, &orig);

                let fd = (l_plus - l_minus) / (2.0 * eps);
                let an = analytic[idx];
                let abs_err = (fd - an).abs();
                let scale = fd.abs().max(an.abs()).max(1e-3);
                let rel_err = abs_err / scale;
                assert!(
                    abs_err < 2e-3 || rel_err < 2e-2,
                    "FD mismatch for {name}[{idx}]: analytic={an:.6}, fd={fd:.6}, abs={abs_err:.6}, rel={rel_err:.4}"
                );
            }
        };

        // Pick indices of w_emb corresponding to tokens actually present in `tokens`
        let tok0 = tokens[0] as usize;
        let tok1 = tokens[1] as usize;
        let w_emb_slice = eng.w_emb.w;
        let l0_g1_slice = eng.layers[0].gamma1.w;
        let l1_g2_slice = eng.layers[1].gamma2.w;
        let gf_slice = eng.gamma_final.w;
        let l1_wd_slice = eng.layers[1].w_down.w;
        let l1_wd_numel = eng.layers[1].w_down.numel;
        let l1_wgu_slice = eng.layers[1].w_gate_up.w;
        let l1_wgu_numel = eng.layers[1].w_gate_up.numel;
        let l0_wqkv_slice = eng.layers[0].w_qkv.w;
        let l0_wqkv_numel = eng.layers[0].w_qkv.numel;

        check_fp32_param(
            &mut eng,
            "w_emb",
            w_emb_slice,
            &g_emb,
            &[tok0 * 64 + 3, tok0 * 64 + 27, tok1 * 64 + 11, tok1 * 64 + 55],
        );
        check_fp32_param(
            &mut eng,
            "layer0.gamma1",
            l0_g1_slice,
            &g_gamma1_0,
            &[0, 17, 42, 63],
        );
        check_fp32_param(
            &mut eng,
            "layer1.gamma2",
            l1_g2_slice,
            &g_gamma2_1,
            &[2, 19, 38, 61],
        );
        check_fp32_param(
            &mut eng,
            "gamma_final",
            gf_slice,
            &g_gamma_final,
            &[1, 15, 33, 60],
        );

        // 2. Check Q4 linear layer dW via exact +/-1 nibble perturbation (h = group scale!)
        let check_q4_range = |eng: &mut Transformer4BitEngine,
                              name: &str,
                              param_w: BufferSlice,
                              numel: usize,
                              start: usize,
                              end: usize,
                              analytic: &[f32]| {
            let gs = eng.cfg.q4_group_size;
            let layout = q4_layout(numel, gs).unwrap();
            let mut raw = read_bytes_slice(eng.arena.arena(), stream, param_w);
            let mut checked = 0usize;
            for idx in (start..end).step_by(37) {
                let grp = idx / gs;
                let s_off = layout.scales_offset + grp * 4;
                let s = f32::from_le_bytes(raw[s_off..s_off + 4].try_into().unwrap());
                if s <= 1e-6 {
                    continue;
                }
                let byte_idx = idx / 2;
                let orig_byte = raw[byte_idx];
                let q = if idx.is_multiple_of(2) {
                    orig_byte & 0x0F
                } else {
                    (orig_byte >> 4) & 0x0F
                };
                if !(1..=14).contains(&q) {
                    continue;
                }
                // Only check elements with non-trivial gradient signal above FP32 loss rounding noise
                if analytic[idx].abs() < 5e-3 {
                    continue;
                }

                let set_nibble = |buf: &mut [u8], new_q: u8| {
                    if idx.is_multiple_of(2) {
                        buf[byte_idx] = (orig_byte & 0xF0) | (new_q & 0x0F);
                    } else {
                        buf[byte_idx] = (orig_byte & 0x0F) | ((new_q & 0x0F) << 4);
                    }
                };

                set_nibble(&mut raw, q + 1);
                write_bytes_slice(eng.arena.arena(), stream, param_w, &raw);
                let l_plus = eng.eval_loss(&ctx, &tokens, &targets).unwrap();

                set_nibble(&mut raw, q - 1);
                write_bytes_slice(eng.arena.arena(), stream, param_w, &raw);
                let l_minus = eng.eval_loss(&ctx, &tokens, &targets).unwrap();

                raw[byte_idx] = orig_byte;
                write_bytes_slice(eng.arena.arena(), stream, param_w, &raw);

                let fd = (l_plus - l_minus) / (2.0 * s);
                let an = analytic[idx];
                let abs_err = (fd - an).abs();
                let rel_err = abs_err / fd.abs().max(an.abs()).max(1e-3);
                assert!(
                    abs_err < 3e-3 || rel_err < 3e-2,
                    "Q4 FD mismatch for {name}[{idx}] (s={s:.5}): analytic={an:.6}, fd={fd:.6}, abs={abs_err:.6}, rel={rel_err:.4}"
                );
                checked += 1;
                if checked >= 4 {
                    break;
                }
            }
            assert!(checked >= 2, "expected >= 2 checked elements for {name}");
        };

        check_q4_range(
            &mut eng,
            "layer1.w_down",
            l1_wd_slice,
            l1_wd_numel,
            0,
            l1_wd_numel,
            &g_w_down_1,
        );
        // Check BOTH Gate [0..F*D) and Up [F*D..2*F*D) regions of fused w_gate_up
        let half_gu = l1_wgu_numel / 2;
        check_q4_range(
            &mut eng,
            "layer1.w_gate_up[gate]",
            l1_wgu_slice,
            l1_wgu_numel,
            0,
            half_gu,
            &g_w_gate_up_1,
        );
        check_q4_range(
            &mut eng,
            "layer1.w_gate_up[up]",
            l1_wgu_slice,
            l1_wgu_numel,
            half_gu,
            l1_wgu_numel,
            &g_w_gate_up_1,
        );
        // Check ALL THREE Q, K, and V regions of fused w_qkv (MHA: thirds of w_qkv)
        let third_qkv = l0_wqkv_numel / 3;
        check_q4_range(
            &mut eng,
            "layer0.w_qkv[q]",
            l0_wqkv_slice,
            l0_wqkv_numel,
            0,
            third_qkv,
            &g_w_qkv_0,
        );
        check_q4_range(
            &mut eng,
            "layer0.w_qkv[k]",
            l0_wqkv_slice,
            l0_wqkv_numel,
            third_qkv,
            2 * third_qkv,
            &g_w_qkv_0,
        );
        check_q4_range(
            &mut eng,
            "layer0.w_qkv[v]",
            l0_wqkv_slice,
            l0_wqkv_numel,
            2 * third_qkv,
            l0_wqkv_numel,
            &g_w_qkv_0,
        );
    }

    #[test]
    fn swiglu_interleaved_fwd_bwd_matches_cpu_ref() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");
        let fwd = SwiGluFwdKernel::compile(&ctx, TargetArch::Sm61).expect("swiglu_fwd");
        let bwd = SwiGluBwdKernel::compile(&ctx, TargetArch::Sm61).expect("swiglu_bwd");

        // Test both v4-aligned (H=2048) and odd scalar fallback (H=131)
        for &(t, h) in &[(17usize, 2048usize), (13usize, 131usize)] {
            let mut rng = SplitMix64::new(0x517C_C1B7_2722_0A95 ^ ((t * h) as u64));
            let gate_up = rng.fill_vec(t * 2 * h, 2.5);
            let d_out = rng.fill_vec(t * h, 1.5);

            let mut out_ref = vec![0.0f32; t * h];
            let mut d_gu_ref = vec![0.0f32; t * 2 * h];
            for row in 0..t {
                for c in 0..h {
                    let g = gate_up[row * 2 * h + c] as f64;
                    let u = gate_up[row * 2 * h + h + c] as f64;
                    let dy = d_out[row * h + c] as f64;
                    let sig = 1.0 / (1.0 + (-g).exp());
                    let silu = g * sig;
                    out_ref[row * h + c] = (silu * u) as f32;
                    d_gu_ref[row * 2 * h + c] = (dy * u * sig * (1.0 + g * (1.0 - sig))) as f32;
                    d_gu_ref[row * 2 * h + h + c] = (dy * silu) as f32;
                }
            }

            arena.reset();
            let gu_dev = arena.alloc_aligned(gate_up.len() * 4).unwrap();
            let out_dev = arena.alloc_aligned(out_ref.len() * 4).unwrap();
            let do_dev = arena.alloc_aligned(d_out.len() * 4).unwrap();
            let dgu_dev = arena.alloc_aligned(d_gu_ref.len() * 4).unwrap();
            write_f32_slice(&arena, ctx.compute_stream(), gu_dev, &gate_up);
            write_f32_slice(&arena, ctx.compute_stream(), do_dev, &d_out);

            fwd.launch(&arena, ctx.compute_stream(), gu_dev, out_dev, t as u32, h as u32)
                .unwrap();
            bwd.launch(
                &arena,
                ctx.compute_stream(),
                do_dev,
                gu_dev,
                dgu_dev,
                t as u32,
                h as u32,
            )
            .unwrap();

            let out_gpu = read_f32_slice(&arena, ctx.compute_stream(), out_dev);
            let dgu_gpu = read_f32_slice(&arena, ctx.compute_stream(), dgu_dev);
            let fwd_err = out_gpu
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let bwd_err = dgu_gpu
                .iter()
                .zip(d_gu_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                fwd_err < 1e-5,
                "SwiGLU fwd mismatch (T={t}, H={h}): max_err={fwd_err}"
            );
            assert!(
                bwd_err < 1e-5,
                "SwiGLU bwd mismatch (T={t}, H={h}): max_err={bwd_err}"
            );
        }
    }

    #[test]
    fn tiny_transformer_4bit_loss_convergence() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut eng = Transformer4BitEngine::new(&ctx, tiny_cfg(true)).expect("engine");
        let (tokens, targets) = make_structured_batch(2, 32, 64);

        let mut initial_loss = 0.0f32;
        let mut final_loss = 0.0f32;
        for step in 1..=40u32 {
            let opt = AdamWParams {
                lr: 3e-3,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.0,
                step,
                grad_scale: 1.0,
                rng_seed: step.wrapping_mul(0x9E37_79B9),
            };
            let loss = eng
                .train_step(&ctx, &tokens, &targets, opt)
                .expect("train_step");
            assert!(loss.is_finite(), "non-finite loss at step {step}: {loss}");
            if step == 1 {
                initial_loss = loss;
            }
            final_loss = loss;
        }
        eprintln!(
            "[Tiny 4-bit Convergence] step 1 loss={initial_loss:.4} -> step 40 loss={final_loss:.4}"
        );
        assert!(
            final_loss < 0.5 * initial_loss,
            "expected final_loss ({final_loss:.4}) < 0.5 * initial_loss ({:.4})",
            0.5 * initial_loss
        );
    }

    #[test]
    fn preset_100m_vram_and_loss_drop_smoke() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let cfg = Transformer4BitConfig::preset_100m(2, 512, true, TargetArch::Sm61);
        let (total_p, q4_p, f32_p) = cfg.param_count();
        assert_eq!(total_p, 134_105_856);
        assert!(q4_p > 100_000_000 && f32_p > 24_000_000);
        assert!(cfg.estimated_flops_per_step() > 0.0);

        let mut eng = Transformer4BitEngine::new(&ctx, cfg).expect("100M engine");
        let vram = eng.vram_stats();
        eprintln!(
            "[134.1M 4-bit VRAM] weights={:.1} MB, grad={:.1} MB, opt={:.1} MB, saved={:.1} MB, tmp={:.1} MB, TOTAL={:.1} MB",
            vram.region1_weights_bytes as f64 / (1024.0 * 1024.0),
            vram.region1_grad_bytes as f64 / (1024.0 * 1024.0),
            vram.region1_opt_bytes as f64 / (1024.0 * 1024.0),
            vram.region2_saved_bytes as f64 / (1024.0 * 1024.0),
            vram.region3_transient_bytes as f64 / (1024.0 * 1024.0),
            vram.total_vram_bytes as f64 / (1024.0 * 1024.0),
        );
        assert!(
            vram.total_vram_bytes < 3_500_000_000,
            "100M 4-bit VRAM exceeded 3.5 GB: {} B",
            vram.total_vram_bytes
        );

        let (tokens, targets) = make_structured_batch(2, 512, cfg.vocab_size);
        let mut losses = Vec::with_capacity(5);
        for step in 1..=5u32 {
            let opt = AdamWParams {
                lr: 1e-3,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                step,
                grad_scale: 1.0,
                rng_seed: step.wrapping_mul(0x9E37_79B9),
            };
            let prof = eng
                .train_step_profiled(&ctx, &tokens, &targets, opt)
                .expect("100M train_step_profiled");
            assert!(
                prof.loss.is_finite(),
                "non-finite 100M loss at step {step}: {}",
                prof.loss
            );
            assert!(prof.total_ms > 0.0);
            if step == 5 {
                let tflops = (cfg.estimated_flops_per_step() / 1e12) / (prof.total_ms as f64 / 1e3);
                eprintln!(
                    "[134.1M Step 5 Profile] loss={:.4}, total={:.2} ms ({:.2} TFLOPS): fwd_gemm={:.2}, fwd_attn={:.2}, lm_ce={:.2}, bwd_attn={:.2}, bwd_dx={:.2}, bwd_dw={:.2}, norms={:.2}, opt={:.2}",
                    prof.loss,
                    prof.total_ms,
                    tflops,
                    prof.fwd_gemm_ms,
                    prof.fwd_attn_ms,
                    prof.lm_head_ce_ms,
                    prof.bwd_attn_ms,
                    prof.bwd_dx_ms,
                    prof.bwd_dw_ms,
                    prof.norms_swiglu_ms,
                    prof.optimizer_ms,
                );
            }
            losses.push(prof.loss);
        }
        eprintln!("[134.1M Losses] {losses:?}");
        assert!(
            losses[4] < losses[0],
            "expected 100M loss to decrease: {:?}",
            losses
        );
    }

    #[test]
    fn residual_rmsnorm_fwd_and_bwd_accum_matches_cpu_ref() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");
        let fwd = ResidualRmsNormFwdInvKernel::compile(&ctx, TargetArch::Sm61).expect("res_rms_fwd");
        let bwd = RmsNormBwdKernel::compile(&ctx, TargetArch::Sm61).expect("rms_bwd");
        let eps = 1e-5f32;

        // Exercise 1-pass v4 fast path (D=768, T=300 > persistent grid_x), streaming v4 (D=1536),
        // and odd scalar fallback (D=131), both out-of-place and in-place (y == delta) + accum_dx!
        for &(t, d, in_place) in &[
            (300usize, 768usize, true),
            (37usize, 768usize, false),
            (19usize, 1536usize, true),
            (23usize, 131usize, true),
        ] {
            let mut rng = SplitMix64::new(0xA5A5_1234_5678_9ABC ^ ((t * d) as u64));
            let x_res = rng.fill_vec(t * d, 1.5);
            let delta = rng.fill_vec(t * d, 1.5);
            let gamma = rng.fill_vec(d, 1.2);
            let d_y = rng.fill_vec(t * d, 1.0);
            let d_res_init = rng.fill_vec(t * d, 0.8);

            // CPU f64 reference
            let mut y_ref = vec![0.0f32; t * d];
            let mut y_norm_ref = vec![0.0f32; t * d];
            let mut inv_ref = vec![0.0f32; t];
            let mut dx_ow_ref = vec![0.0f32; t * d];
            let mut dx_acc_ref = vec![0.0f32; t * d];
            let mut dg_ref = vec![0.0f64; d];

            for row in 0..t {
                let mut sum_sq = 0.0f64;
                for c in 0..d {
                    let y = (x_res[row * d + c] as f64) + (delta[row * d + c] as f64);
                    y_ref[row * d + c] = y as f32;
                    sum_sq += y * y;
                }
                let inv = 1.0 / (sum_sq / (d as f64) + (eps as f64)).sqrt();
                inv_ref[row] = inv as f32;

                let mut dot = 0.0f64;
                for c in 0..d {
                    let y = y_ref[row * d + c] as f64;
                    let g = gamma[c] as f64;
                    let dy = d_y[row * d + c] as f64;
                    y_norm_ref[row * d + c] = (y * inv * g) as f32;
                    dg_ref[c] += dy * y * inv;
                    dot += dy * g * y;
                }
                let coeff = -(inv * inv / (d as f64)) * dot;
                for c in 0..d {
                    let y = y_ref[row * d + c] as f64;
                    let g = gamma[c] as f64;
                    let dy = d_y[row * d + c] as f64;
                    let dx = inv * (dy * g + y * coeff);
                    dx_ow_ref[row * d + c] = dx as f32;
                    dx_acc_ref[row * d + c] = (d_res_init[row * d + c] as f64 + dx) as f32;
                }
            }
            let dg_ref_f32: Vec<f32> = dg_ref.into_iter().map(|v| v as f32).collect();

            arena.reset();
            let x_res_dev = arena.alloc_aligned(x_res.len() * 4).unwrap();
            let delta_dev = arena.alloc_aligned(delta.len() * 4).unwrap();
            let gamma_dev = arena.alloc_aligned(gamma.len() * 4).unwrap();
            let y_dev = if in_place {
                delta_dev
            } else {
                arena.alloc_aligned(y_ref.len() * 4).unwrap()
            };
            let y_norm_dev = arena.alloc_aligned(y_norm_ref.len() * 4).unwrap();
            let inv_dev = arena.alloc_aligned(inv_ref.len() * 4).unwrap();
            let dy_dev = arena.alloc_aligned(d_y.len() * 4).unwrap();
            let dx_ow_dev = arena.alloc_aligned(dx_ow_ref.len() * 4).unwrap();
            let dx_acc_dev = arena.alloc_aligned(dx_acc_ref.len() * 4).unwrap();
            let dg_ow_dev = arena.alloc_aligned(d * 4).unwrap();
            let dg_acc_dev = arena.alloc_aligned(d * 4).unwrap();

            let s = ctx.compute_stream();
            write_f32_slice(&arena, s, x_res_dev, &x_res);
            write_f32_slice(&arena, s, delta_dev, &delta);
            write_f32_slice(&arena, s, gamma_dev, &gamma);
            write_f32_slice(&arena, s, dy_dev, &d_y);
            write_f32_slice(&arena, s, dx_acc_dev, &d_res_init);
            arena.memset_zero_async(dg_ow_dev, s).unwrap();
            arena.memset_zero_async(dg_acc_dev, s).unwrap();

            fwd.launch(
                &arena,
                s,
                x_res_dev,
                delta_dev,
                gamma_dev,
                y_dev,
                y_norm_dev,
                inv_dev,
                t as u32,
                d as u32,
                eps,
            )
            .unwrap();

            bwd.launch(
                &arena,
                s,
                y_dev,
                gamma_dev,
                inv_dev,
                dy_dev,
                dx_ow_dev,
                dg_ow_dev,
                t as u32,
                d as u32,
                false,
            )
            .unwrap();
            bwd.launch(
                &arena,
                s,
                y_dev,
                gamma_dev,
                inv_dev,
                dy_dev,
                dx_acc_dev,
                dg_acc_dev,
                t as u32,
                d as u32,
                true,
            )
            .unwrap();

            let max_abs = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max)
            };
            let y_err = max_abs(&read_f32_slice(&arena, s, y_dev), &y_ref);
            let yn_err = max_abs(&read_f32_slice(&arena, s, y_norm_dev), &y_norm_ref);
            let inv_err = max_abs(&read_f32_slice(&arena, s, inv_dev), &inv_ref);
            let dx_ow_err = max_abs(&read_f32_slice(&arena, s, dx_ow_dev), &dx_ow_ref);
            let dx_acc_err = max_abs(&read_f32_slice(&arena, s, dx_acc_dev), &dx_acc_ref);
            let dg_ow_err = max_abs(&read_f32_slice(&arena, s, dg_ow_dev), &dg_ref_f32);
            let dg_acc_err = max_abs(&read_f32_slice(&arena, s, dg_acc_dev), &dg_ref_f32);
            // d_gamma sums T=300 terms; allow relative-scaled tolerance ~1e-4 for 300-row atomic sum
            let dg_tol = if t > 100 { 1e-4 } else { 1e-5 };

            assert!(y_err < 1e-5, "T={t} D={d} in_place={in_place}: y_err={y_err}");
            assert!(yn_err < 1e-5, "T={t} D={d} in_place={in_place}: yn_err={yn_err}");
            assert!(inv_err < 1e-5, "T={t} D={d} in_place={in_place}: inv_err={inv_err}");
            assert!(dx_ow_err < 1e-5, "T={t} D={d} in_place={in_place}: dx_ow_err={dx_ow_err}");
            assert!(dx_acc_err < 1e-5, "T={t} D={d} in_place={in_place}: dx_acc_err={dx_acc_err}");
            assert!(dg_ow_err < dg_tol, "T={t} D={d} in_place={in_place}: dg_ow_err={dg_ow_err}");
            assert!(dg_acc_err < dg_tol, "T={t} D={d} in_place={in_place}: dg_acc_err={dg_acc_err}");
        }
    }

    #[test]
    fn remat_policies_and_autobudget_equivalence() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let (tokens, targets) = make_structured_batch(2, 32, 64);

        let mut eng_none =
            Transformer4BitEngine::new(&ctx, tiny_cfg_with_policy(RematPolicy::None))
                .expect("None");
        let mut eng_cheap =
            Transformer4BitEngine::new(&ctx, tiny_cfg_with_policy(RematPolicy::CheapRemat))
                .expect("CheapRemat");
        let mut eng_ev2 =
            Transformer4BitEngine::new(&ctx, tiny_cfg_with_policy(RematPolicy::EveryK(2)))
                .expect("EveryK(2)");
        let mut eng_full =
            Transformer4BitEngine::new(&ctx, tiny_cfg_with_policy(RematPolicy::Full))
                .expect("Full");

        let v_none = eng_none.vram_stats();
        let v_cheap = eng_cheap.vram_stats();
        let v_ev2 = eng_ev2.vram_stats();
        let v_full = eng_full.vram_stats();

        // Region 2 saved activation bytes must strictly decrease: None > CheapRemat > EveryK(2) > Full
        assert!(
            v_none.region2_saved_bytes > v_cheap.region2_saved_bytes
                && v_cheap.region2_saved_bytes > v_ev2.region2_saved_bytes
                && v_ev2.region2_saved_bytes > v_full.region2_saved_bytes,
            "expected strict Region 2 decrease: none={}, cheap={}, ev2={}, full={}",
            v_none.region2_saved_bytes,
            v_cheap.region2_saved_bytes,
            v_ev2.region2_saved_bytes,
            v_full.region2_saved_bytes,
        );

        // AutoBudget selects exact policy fitting each budget tier
        let eng_auto_hi = Transformer4BitEngine::new(
            &ctx,
            tiny_cfg_with_policy(RematPolicy::AutoBudget {
                budget_bytes: 64 * 1024 * 1024,
            }),
        )
        .expect("AutoBudget hi");
        assert_eq!(eng_auto_hi.effective_remat_policy(), RematPolicy::None);
        assert_eq!(eng_auto_hi.effective_lm_head_chunk_tokens(), 64);

        let mut eng_auto_cheap = Transformer4BitEngine::new(
            &ctx,
            tiny_cfg_with_policy(RematPolicy::AutoBudget {
                budget_bytes: v_cheap.total_vram_bytes,
            }),
        )
        .expect("AutoBudget cheap");
        assert_eq!(
            eng_auto_cheap.effective_remat_policy(),
            RematPolicy::CheapRemat
        );
        assert!(eng_auto_cheap.vram_stats().total_vram_bytes <= v_cheap.total_vram_bytes);

        let eng_auto_full = Transformer4BitEngine::new(
            &ctx,
            tiny_cfg_with_policy(RematPolicy::AutoBudget {
                budget_bytes: v_full.total_vram_bytes,
            }),
        )
        .expect("AutoBudget full");
        assert_eq!(eng_auto_full.effective_remat_policy(), RematPolicy::Full);
        assert!(eng_auto_full.vram_stats().total_vram_bytes <= v_full.total_vram_bytes);

        // Verify numerically identical loss & all gradients across None, CheapRemat, EveryK(2), Full, AutoBudget
        let loss_none = eng_none.forward_backward(&ctx, &tokens, &targets).unwrap();
        let stream = ctx.compute_stream();
        for (label, eng) in [
            ("CheapRemat", &mut eng_cheap),
            ("EveryK(2)", &mut eng_ev2),
            ("Full", &mut eng_full),
            ("AutoBudget(cheap)", &mut eng_auto_cheap),
        ] {
            let loss = eng.forward_backward(&ctx, &tokens, &targets).unwrap();
            assert!(
                (loss_none - loss).abs() < 1e-5,
                "{label} loss mismatch: none={loss_none}, {label}={loss}"
            );
            let check = |pname: &str, a: BufferSlice, b: BufferSlice| {
                let ga = read_f32_slice(eng_none.arena.arena(), stream, a);
                let gb = read_f32_slice(eng.arena.arena(), stream, b);
                let diff = ga
                    .iter()
                    .zip(gb.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    diff < 1e-4,
                    "{label} grad mismatch on {pname}: max_diff={diff}"
                );
            };
            check("w_emb", eng_none.w_emb.grad.unwrap(), eng.w_emb.grad.unwrap());
            check(
                "gamma_final",
                eng_none.gamma_final.grad.unwrap(),
                eng.gamma_final.grad.unwrap(),
            );
            check("w_lm", eng_none.w_lm.grad.unwrap(), eng.w_lm.grad.unwrap());
            for l in 0..2 {
                check(
                    "gamma1",
                    eng_none.layers[l].gamma1.grad.unwrap(),
                    eng.layers[l].gamma1.grad.unwrap(),
                );
                check(
                    "w_qkv",
                    eng_none.layers[l].w_qkv.grad.unwrap(),
                    eng.layers[l].w_qkv.grad.unwrap(),
                );
                check(
                    "w_o",
                    eng_none.layers[l].w_o.grad.unwrap(),
                    eng.layers[l].w_o.grad.unwrap(),
                );
                check(
                    "gamma2",
                    eng_none.layers[l].gamma2.grad.unwrap(),
                    eng.layers[l].gamma2.grad.unwrap(),
                );
                check(
                    "w_gate_up",
                    eng_none.layers[l].w_gate_up.grad.unwrap(),
                    eng.layers[l].w_gate_up.grad.unwrap(),
                );
                check(
                    "w_down",
                    eng_none.layers[l].w_down.grad.unwrap(),
                    eng.layers[l].w_down.grad.unwrap(),
                );
            }
        }
    }

    #[test]
    fn streaming_optimizer_10step_parity_and_r3_overlay_canaries() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let stream = ctx.compute_stream();
        let (tokens, targets) = make_structured_batch(2, 32, 64);

        // Verify 10-step loss + weight + optimizer-state parity between streaming_optimizer=false
        // and streaming_optimizer=true across None, CheapRemat, and Full (both chunked T>chunk_t
        // and unchunked T==chunk_t LM head!).
        let cases: [(&str, RematPolicy, usize); 4] = [
            ("None(chunk32)", RematPolicy::None, 32),
            ("None(chunk64)", RematPolicy::None, 64),
            ("CheapRemat(chunk32)", RematPolicy::CheapRemat, 32),
            ("Full(chunk32)", RematPolicy::Full, 32),
        ];

        for &(label, policy, lm_chunk) in &cases {
            let mut base_cfg = tiny_cfg_with_policy(policy);
            base_cfg.lm_head_chunk_tokens = lm_chunk;
            base_cfg.num_slots = 2; // Slot 1 sits immediately before Region 3 as an OOB canary guard!

            let stream_cfg = base_cfg.with_streaming_optimizer(true);

            let mut eng_ref = Transformer4BitEngine::new(&ctx, base_cfg).expect("ref engine");
            let mut eng_str = Transformer4BitEngine::new(&ctx, stream_cfg).expect("stream engine");

            // 1. Region 1 grad bytes must drop to exactly 0 in streaming mode
            assert!(eng_ref.vram_stats().region1_grad_bytes > 0);
            assert_eq!(
                eng_str.vram_stats().region1_grad_bytes,
                0,
                "{label}: expected region1_grad_bytes == 0"
            );
            assert_eq!(
                eng_str.vram_stats().region1_weights_bytes,
                eng_ref.vram_stats().region1_weights_bytes
            );
            assert_eq!(
                eng_str.vram_stats().region1_opt_bytes,
                eng_ref.vram_stats().region1_opt_bytes
            );

            // 2. forward_backward() must return Err when streaming_optimizer == true
            assert!(
                eng_str.forward_backward(&ctx, &tokens, &targets).is_err(),
                "{label}: forward_backward() must fail when streaming_optimizer=true"
            );

            // 3. Verify Phase-Disjoint Region 3 alignment & overlap invariants
            let r3 = eng_str.arena.transient_region();
            let r3_start = r3.offset;
            let r3_end = r3.offset + r3.len;
            let check_aligned_in_r3 = |name: &str, s: BufferSlice| {
                assert_eq!(
                    s.offset % DEFAULT_ALIGN,
                    0,
                    "{label}: {name} not 256B-aligned (off={})",
                    s.offset
                );
                assert!(
                    s.offset >= r3_start && s.offset + s.len <= r3_end,
                    "{label}: {name} [{}, {}) out of R3 [{r3_start}, {r3_end})",
                    s.offset,
                    s.offset + s.len
                );
            };
            let t = eng_str.tmp;
            check_aligned_in_r3("loss_scalar", t.loss_scalar);
            check_aligned_in_r3("x_norm", t.x_norm);
            check_aligned_in_r3("d_x", t.d_x);
            check_aligned_in_r3("d_branch", t.d_branch);
            check_aligned_in_r3("logits", t.logits);
            check_aligned_in_r3("dw_lm", t.dw_lm.unwrap());
            check_aligned_in_r3("dqkv", t.dqkv);
            check_aligned_in_r3("d_vec", t.d_vec);
            check_aligned_in_r3("swiglu", t.swiglu);
            check_aligned_in_r3("d_gate_up", t.d_gate_up);
            check_aligned_in_r3("dw_scratch", t.dw_scratch.unwrap());
            check_aligned_in_r3("dgamma_scratch", t.dgamma_scratch.unwrap());
            check_aligned_in_r3("g_emb", t.g_emb.unwrap());

            // All 3 phases must overlay at the exact same phase_base after persistent R3 base!
            let phase_base = t.logits.offset;
            assert!(phase_base >= t.d_branch.offset + t.d_branch.len);
            assert_eq!(t.dqkv.offset, phase_base, "{label}: Phase_Layer must start at phase_base");
            assert_eq!(
                t.g_emb.unwrap().offset,
                phase_base,
                "{label}: Phase_Emb must start at phase_base"
            );

            // Pairwise disjointness within Phase_LM and within Phase_Layer
            let assert_disjoint = |phase: &str, slices: &[(&str, BufferSlice)]| {
                for i in 0..slices.len() {
                    for j in (i + 1)..slices.len() {
                        let (na, a) = slices[i];
                        let (nb, b) = slices[j];
                        let disjoint = (a.offset + a.len <= b.offset) || (b.offset + b.len <= a.offset);
                        assert!(
                            disjoint,
                            "{label} ({phase}): {na} [{}, {}) aliases {nb} [{}, {})",
                            a.offset,
                            a.offset + a.len,
                            b.offset,
                            b.offset + b.len
                        );
                    }
                }
            };
            let lm_slices = vec![("logits", t.logits), ("dw_lm", t.dw_lm.unwrap())];
            assert_disjoint("Phase_LM", &lm_slices);

            let mut layer_slices = vec![
                ("dqkv", t.dqkv),
                ("d_vec", t.d_vec),
                ("swiglu", t.swiglu),
                ("d_gate_up", t.d_gate_up),
                ("dw_scratch", t.dw_scratch.unwrap()),
                ("dgamma_scratch", t.dgamma_scratch.unwrap()),
            ];
            if let Some(cw) = t.ckpt_work {
                layer_slices.push(("ckpt.inv_rms1", cw.inv_rms1));
                layer_slices.push(("ckpt.qkv", cw.qkv));
                layer_slices.push(("ckpt.attn_o", cw.attn_o));
                layer_slices.push(("ckpt.attn_lse", cw.attn_lse));
                layer_slices.push(("ckpt.x_mid", cw.x_mid));
                layer_slices.push(("ckpt.inv_rms2", cw.inv_rms2));
                layer_slices.push(("ckpt.gate_up", cw.gate_up));
            }
            assert_disjoint("Phase_Layer", &layer_slices);

            // 4. Plant 0xA5 OOB canaries in:
            //    (a) Region 2 Slot 1 (immediately precedes Region 3 in the unified arena)
            //    (b) Region 3 loss_scalar 256B alignment padding [4..256)
            let slot1 = eng_str.arena.slot(1).expect("slot 1");
            let slot1_canary = vec![0xA5u8; slot1.len];
            write_bytes_slice(eng_str.arena.arena(), stream, slot1, &slot1_canary);

            let loss_pad = eng_str
                .arena
                .layout()
                .transient_subslice(4, DEFAULT_ALIGN - 4)
                .expect("loss_scalar pad");
            let pad_canary = vec![0xA5u8; loss_pad.len];
            write_bytes_slice(eng_str.arena.arena(), stream, loss_pad, &pad_canary);

            // 5. Run 10 training steps (mix of train_step and train_step_profiled) and verify parity
            let mut max_loss_diff = 0.0f32;
            for step in 1..=10u32 {
                let opt = AdamWParams {
                    lr: 2e-3,
                    beta1: 0.9,
                    beta2: 0.999,
                    eps: 1e-8,
                    weight_decay: 0.01,
                    step,
                    grad_scale: 1.0,
                    rng_seed: step.wrapping_mul(0x9E37_79B9),
                };
                let (l_ref, l_str) = if step == 10 {
                    let p_ref = eng_ref
                        .train_step_profiled(&ctx, &tokens, &targets, opt)
                        .expect("ref profiled");
                    let p_str = eng_str
                        .train_step_profiled(&ctx, &tokens, &targets, opt)
                        .expect("str profiled");
                    assert!(p_str.optimizer_ms > 0.0, "{label}: inline optimizer_ms must be > 0");
                    (p_ref.loss, p_str.loss)
                } else {
                    (
                        eng_ref.train_step(&ctx, &tokens, &targets, opt).expect("ref step"),
                        eng_str.train_step(&ctx, &tokens, &targets, opt).expect("str step"),
                    )
                };
                let diff = (l_ref - l_str).abs();
                max_loss_diff = max_loss_diff.max(diff);
                assert!(
                    diff <= 1e-6,
                    "{label} step {step}: loss mismatch ref={l_ref:.8} str={l_str:.8} diff={diff:.3e}"
                );
                // On step 1, w_lm is updated strictly BEFORE any atomicAdd gradient (d_gamma/dQ/d_emb),
                // so w_lm Q4 bytes MUST be 100% bit-exact (proving exact tensor_idx PRNG seed & dW_lm)!
                if step == 1 {
                    let lm_ref = read_bytes_slice(eng_ref.arena.arena(), stream, eng_ref.w_lm.w);
                    let lm_str = read_bytes_slice(eng_str.arena.arena(), stream, eng_str.w_lm.w);
                    assert_eq!(
                        lm_ref, lm_str,
                        "{label}: step 1 w_lm must be 100% bit-exact!"
                    );
                }
            }

            // 6. Verify OOB canaries remain 100% intact after 10 steps
            let slot1_after = read_bytes_slice(eng_str.arena.arena(), stream, slot1);
            assert_eq!(slot1_after, slot1_canary, "{label}: Slot 1 canary corrupted!");
            let pad_after = read_bytes_slice(eng_str.arena.arena(), stream, loss_pad);
            assert_eq!(pad_after, pad_canary, "{label}: R3 loss_scalar padding canary corrupted!");

            // 7. Verify ALL weights (FP32 and Q4 nibbles + scales) match after 10 steps
            let mut max_f32_w_diff = 0.0f32;
            let mut max_q4_scale_diff = 0.0f32;
            let mut q4_nibble_mismatches = 0usize;
            let mut check_f32_w = |name: &str, a: BufferSlice, b: BufferSlice| {
                let va = read_f32_slice(eng_ref.arena.arena(), stream, a);
                let vb = read_f32_slice(eng_str.arena.arena(), stream, b);
                let d = va
                    .iter()
                    .zip(vb.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                max_f32_w_diff = max_f32_w_diff.max(d);
                assert!(
                    d <= 1e-6,
                    "{label}: FP32 weight {name} mismatch after 10 steps: max_diff={d:.3e}"
                );
            };
            let gs = base_cfg.q4_group_size;
            let mut check_q4_w = |name: &str, a: BufferSlice, b: BufferSlice, numel: usize| {
                let layout = q4_layout(numel, gs).unwrap();
                let ba = read_bytes_slice(eng_ref.arena.arena(), stream, a);
                let bb = read_bytes_slice(eng_str.arena.arena(), stream, b);
                let nib_diffs = ba[..layout.scales_offset]
                    .iter()
                    .zip(bb[..layout.scales_offset].iter())
                    .filter(|(x, y)| x != y)
                    .count();
                q4_nibble_mismatches += nib_diffs;
                let mut scale_diff = 0.0f32;
                for g in 0..layout.num_blocks {
                    let off = layout.scales_offset + g * 4;
                    let sa = f32::from_le_bytes(ba[off..off + 4].try_into().unwrap());
                    let sb = f32::from_le_bytes(bb[off..off + 4].try_into().unwrap());
                    scale_diff = scale_diff.max((sa - sb).abs());
                }
                max_q4_scale_diff = max_q4_scale_diff.max(scale_diff);
                assert_eq!(
                    nib_diffs, 0,
                    "{label}: Q4 weight {name} had {nib_diffs} nibble byte mismatches after 10 steps (scale_diff={scale_diff:.3e})!"
                );
                assert!(
                    scale_diff <= 1e-6,
                    "{label}: Q4 weight {name} scale mismatch after 10 steps: max_diff={scale_diff:.3e}"
                );
            };

            check_f32_w("w_emb", eng_ref.w_emb.w, eng_str.w_emb.w);
            check_f32_w("gamma_final", eng_ref.gamma_final.w, eng_str.gamma_final.w);
            check_q4_w("w_lm", eng_ref.w_lm.w, eng_str.w_lm.w, eng_ref.w_lm.numel);
            for l in 0..base_cfg.n_layers {
                let lr = &eng_ref.layers[l];
                let ls = &eng_str.layers[l];
                check_f32_w("gamma1", lr.gamma1.w, ls.gamma1.w);
                check_q4_w("w_qkv", lr.w_qkv.w, ls.w_qkv.w, lr.w_qkv.numel);
                check_q4_w("w_o", lr.w_o.w, ls.w_o.w, lr.w_o.numel);
                check_f32_w("gamma2", lr.gamma2.w, ls.gamma2.w);
                check_q4_w("w_gate_up", lr.w_gate_up.w, ls.w_gate_up.w, lr.w_gate_up.numel);
                check_q4_w("w_down", lr.w_down.w, ls.w_down.w, lr.w_down.numel);
            }

            // 8. eval_loss() also matches cleanly in streaming mode
            let eval_ref = eng_ref.eval_loss(&ctx, &tokens, &targets).expect("eval ref");
            let eval_str = eng_str.eval_loss(&ctx, &tokens, &targets).expect("eval str");
            assert!(
                (eval_ref - eval_str).abs() <= 1e-6,
                "{label}: eval_loss mismatch ref={eval_ref} str={eval_str}"
            );

            eprintln!(
                "[Streaming Opt Parity] {label:<20}: 10-step max_loss_diff={max_loss_diff:.3e}, max_f32_w_diff={max_f32_w_diff:.3e}, max_q4_scale_diff={max_q4_scale_diff:.3e}, q4_nibble_diffs={q4_nibble_mismatches}, R1_grad=0 B, canaries=OK"
            );
        }

        // Verify AutoBudget on 134M B=16 N=512 (T=8192) fits cleanly inside 6.8 GiB with streaming_optimizer=true
        let b16_cfg = Transformer4BitConfig::preset_100m_with_policy(
            16,
            512,
            RematPolicy::AutoBudget {
                budget_bytes: (68usize * 1024 * 1024 * 1024) / 10,
            },
            TargetArch::Sm61,
        )
        .with_streaming_optimizer(true);
        let gs = b16_cfg.q4_group_size;
        let q4_b = |n: usize| q4_layout(n, gs).unwrap().total_bytes;
        let d = b16_cfg.d_model;
        let d_qkv = b16_cfg.d_qkv();
        let f = b16_cfg.d_ffn;
        let v = b16_cfg.vocab_size;
        let mut r1 = BumpPlanner::new();
        r1.alloc(v * d * 4);
        for _ in 0..b16_cfg.n_layers {
            r1.alloc(d * 4);
            r1.alloc(q4_b(d_qkv * d));
            r1.alloc(q4_b(d * d));
            r1.alloc(d * 4);
            r1.alloc(q4_b(2 * f * d));
            r1.alloc(q4_b(d * f));
        }
        r1.alloc(d * 4);
        r1.alloc(q4_b(v * d));
        let mut r1_opt = BumpPlanner {
            cursor: r1.total_aligned(),
        };
        let mut mv = |n: usize| {
            r1_opt.alloc(n * 4);
            r1_opt.alloc(n * 4);
        };
        mv(v * d);
        for _ in 0..b16_cfg.n_layers {
            mv(d);
            mv(d_qkv * d);
            mv(d * d);
            mv(d);
            mv(2 * f * d);
            mv(d * f);
        }
        mv(d);
        mv(v * d);
        let plan = resolve_activation_plan(&b16_cfg, r1_opt.total_aligned())
            .expect("134M B16 N512 AutoBudget 6.8 GiB must fit with streaming_optimizer=true");
        assert!(
            matches!(plan.policy, RematPolicy::None | RematPolicy::CheapRemat),
            "expected zero GEMM/Attn recompute for 134M B16 N512 AutoBudget 6.8 GiB, got {:?}",
            plan.policy
        );
    }

    #[test]
    fn swiglu_f16_interleaved_fwd_bwd_matches_cpu_ref() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");

        // Verify JIT stats on both sm_61 & sm_52 for SwiGluFwdF16, SwiGluBwdF16, and gemm_q4_nt_f16
        for arch in [TargetArch::Sm61, TargetArch::Sm52] {
            let fwd = SwiGluFwdF16Kernel::compile(&ctx, arch).expect("swiglu_fwd_f16");
            let bwd = SwiGluBwdF16Kernel::compile(&ctx, arch).expect("swiglu_bwd_f16");
            let gemm_f16 = GemmQ4Kernel::compile(
                &ctx,
                GemmQ4Config::baseline(32, true, EpilogueKind::CastF16, arch),
            )
            .expect("gemm_q4_nt_f16");

            for (name, st, occ, reg_cap, min_occ) in [
                ("swiglu_fwd_f16", fwd.jit_stats(), fwd.occupancy(), 32u32, 99.9f64),
                ("swiglu_bwd_f16", bwd.jit_stats(), bwd.occupancy(), 32u32, 99.9f64),
                ("gemm_q4_nt_f16", gemm_f16.jit_stats(), gemm_f16.occupancy(), 128u32, 25.0f64),
            ] {
                let regs = st.registers.expect("regs");
                let stack = st.stack_frame_bytes.unwrap_or(0);
                let spills =
                    st.spill_stores_bytes.unwrap_or(0) + st.spill_loads_bytes.unwrap_or(0);
                let occ_pct = occ.map(|o| o.percent()).unwrap_or(0.0);
                eprintln!(
                    "[JIT {arch}] {name:<15}: regs={regs:3}, smem={:5} B, stack={stack}, spills={spills}, occ={occ_pct:.1}%",
                    st.smem_bytes.unwrap_or(0)
                );
                assert_eq!(stack, 0, "{name} ({arch}) non-zero stack: {stack}");
                assert_eq!(spills, 0, "{name} ({arch}) non-zero spills: {spills}");
                assert!(regs <= reg_cap, "{name} ({arch}) regs={regs} > {reg_cap}");
                assert!(
                    occ_pct >= min_occ,
                    "{name} ({arch}) occ={occ_pct:.1}% < {min_occ:.1}%"
                );
            }
        }

        let fwd = SwiGluFwdF16Kernel::compile(&ctx, TargetArch::Sm61).expect("swiglu_fwd_f16");
        let bwd = SwiGluBwdF16Kernel::compile(&ctx, TargetArch::Sm61).expect("swiglu_bwd_f16");

        // Cover large v4-aligned F=2048 (multi-tile + multi-row grid-stride T=700),
        // non-multiple-of-8 v4 F=12, even non-multiple-of-4 F=130, and odd F=131.
        for &(t, h) in &[
            (700usize, 2048usize),
            (17usize, 2048usize),
            (19usize, 12usize),
            (11usize, 130usize),
            (13usize, 131usize),
        ] {
            let mut rng = SplitMix64::new(0xF16F_16F1_6000_0001 ^ ((t * h) as u64));
            let gate_up_f32 = rng.fill_vec(t * 2 * h, 2.5);
            let d_out = rng.fill_vec(t * h, 1.5);

            // Convert gate_up to exact IEEE 754 F16 bytes and decode back to exact F16 values for CPU ref
            let mut gate_up_f16_bytes = Vec::with_capacity(gate_up_f32.len() * 2);
            let mut gate_up_exact = Vec::with_capacity(gate_up_f32.len());
            for &v in &gate_up_f32 {
                let bits = xla_cpu_ref::f32_to_f16(v);
                gate_up_f16_bytes.extend_from_slice(&bits.to_le_bytes());
                gate_up_exact.push(xla_cpu_ref::f16_to_f32(bits));
            }

            let mut out_ref = vec![0.0f32; t * h];
            let mut d_gu_ref = vec![0.0f32; t * 2 * h];
            for row in 0..t {
                for c in 0..h {
                    let g = gate_up_exact[row * 2 * h + c] as f64;
                    let u = gate_up_exact[row * 2 * h + h + c] as f64;
                    let dy = d_out[row * h + c] as f64;
                    let sig = 1.0 / (1.0 + (-g).exp());
                    let silu = g * sig;
                    out_ref[row * h + c] = (silu * u) as f32;
                    d_gu_ref[row * 2 * h + c] = (dy * u * sig * (1.0 + g * (1.0 - sig))) as f32;
                    d_gu_ref[row * 2 * h + h + c] = (dy * silu) as f32;
                }
            }

            arena.reset();
            let gu_dev = arena.alloc_aligned(gate_up_f16_bytes.len()).unwrap();
            let out_dev = arena.alloc_aligned(out_ref.len() * 4).unwrap();
            let do_dev = arena.alloc_aligned(d_out.len() * 4).unwrap();
            let dgu_dev = arena.alloc_aligned(d_gu_ref.len() * 4).unwrap();
            let s = ctx.compute_stream();
            write_bytes_slice(&arena, s, gu_dev, &gate_up_f16_bytes);
            write_f32_slice(&arena, s, do_dev, &d_out);

            fwd.launch(&arena, s, gu_dev, out_dev, t as u32, h as u32)
                .unwrap();
            bwd.launch(&arena, s, do_dev, gu_dev, dgu_dev, t as u32, h as u32)
                .unwrap();

            let out_gpu = read_f32_slice(&arena, s, out_dev);
            let dgu_gpu = read_f32_slice(&arena, s, dgu_dev);
            let fwd_err = out_gpu
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let bwd_err = dgu_gpu
                .iter()
                .zip(d_gu_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                fwd_err < 1e-5,
                "SwiGLU F16 fwd mismatch (T={t}, H={h}): max_err={fwd_err}"
            );
            assert!(
                bwd_err < 1e-5,
                "SwiGLU F16 bwd mismatch (T={t}, H={h}): max_err={bwd_err}"
            );
        }
    }

    #[test]
    fn f16_gate_up_end_to_end_accuracy_vram_and_streaming_parity() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let stream = ctx.compute_stream();
        let (tokens, targets) = make_structured_batch(2, 32, 64);

        // 1. Accuracy & R2/R3 VRAM reduction: f16_gate_up=true vs f16_gate_up=false across None, CheapRemat, Full
        for policy in [RematPolicy::None, RematPolicy::CheapRemat, RematPolicy::Full] {
            let cfg_fp32 = tiny_cfg_with_policy(policy).with_f16_gate_up(false);
            let cfg_f16 = tiny_cfg_with_policy(policy).with_f16_gate_up(true);
            let mut eng_fp32 = Transformer4BitEngine::new(&ctx, cfg_fp32).expect("fp32 eng");
            let mut eng_f16 = Transformer4BitEngine::new(&ctx, cfg_f16).expect("f16 eng");

            // Confirm active F16 kernels + zero_dq are reported in jit_kernel_stats()
            let k_names: Vec<&str> = eng_f16.jit_kernel_stats().iter().map(|k| k.name).collect();
            assert!(k_names.contains(&"gemm_q4_nt_f16"));
            assert!(k_names.contains(&SWIGLU_FWD_F16_NAME));
            assert!(k_names.contains(&SWIGLU_BWD_F16_NAME));
            assert!(k_names.contains(&"flash_attn_zero_dq"));

            // Verify VRAM savings on gate_up
            let t = cfg_f16.num_tokens();
            let two_f = 2 * cfg_f16.d_ffn;
            let expected_per_layer_saving = t * two_f * 2;
            match policy {
                RematPolicy::None | RematPolicy::CheapRemat => {
                    let r2_diff = eng_fp32.vram_stats().region2_saved_bytes
                        - eng_f16.vram_stats().region2_saved_bytes;
                    assert_eq!(
                        r2_diff,
                        cfg_f16.n_layers * expected_per_layer_saving,
                        "{policy:?}: expected exact R2 gate_up halving"
                    );
                }
                RematPolicy::Full => {
                    assert_eq!(
                        eng_f16.tmp.ckpt_work.unwrap().gate_up.len,
                        t * two_f * 2,
                        "Full ckpt: expected R3 ckpt_work.gate_up halved to F16"
                    );
                    assert_eq!(
                        eng_fp32.tmp.ckpt_work.unwrap().gate_up.len,
                        t * two_f * 4
                    );
                }
                _ => unreachable!(),
            }

            let loss_fp32 = eng_fp32.forward_backward(&ctx, &tokens, &targets).unwrap();
            let loss_f16 = eng_f16.forward_backward(&ctx, &tokens, &targets).unwrap();
            let loss_delta = (loss_fp32 - loss_f16).abs();
            assert!(
                loss_delta < 1e-3,
                "{policy:?}: f16_gate_up loss delta too large: fp32={loss_fp32} f16={loss_f16} delta={loss_delta}"
            );

            let check_grad_acc = |name: &str, a: BufferSlice, b: BufferSlice| -> (f64, f64) {
                let ga = read_f32_slice(eng_fp32.arena.arena(), stream, a);
                let gb = read_f32_slice(eng_f16.arena.arena(), stream, b);
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                let mut diff_sq = 0.0f64;
                for (&x, &y) in ga.iter().zip(gb.iter()) {
                    let xf = x as f64;
                    let yf = y as f64;
                    dot += xf * yf;
                    na += xf * xf;
                    nb += yf * yf;
                    let d = xf - yf;
                    diff_sq += d * d;
                }
                let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                let rel_l2 = diff_sq.sqrt() / na.sqrt().max(1e-12);
                assert!(
                    cos > 0.9999 && rel_l2 < 5e-3,
                    "{policy:?} {name}: grad accuracy too loose: cos={cos:.7} rel_l2={rel_l2:.5}"
                );
                (cos, rel_l2)
            };

            let mut min_cos = 1.0f64;
            let mut max_rel = 0.0f64;
            for (name, a, b) in [
                ("w_emb", eng_fp32.w_emb.grad.unwrap(), eng_f16.w_emb.grad.unwrap()),
                ("gamma_final", eng_fp32.gamma_final.grad.unwrap(), eng_f16.gamma_final.grad.unwrap()),
                ("w_lm", eng_fp32.w_lm.grad.unwrap(), eng_f16.w_lm.grad.unwrap()),
                ("l0.w_qkv", eng_fp32.layers[0].w_qkv.grad.unwrap(), eng_f16.layers[0].w_qkv.grad.unwrap()),
                ("l0.w_gate_up", eng_fp32.layers[0].w_gate_up.grad.unwrap(), eng_f16.layers[0].w_gate_up.grad.unwrap()),
                ("l0.w_down", eng_fp32.layers[0].w_down.grad.unwrap(), eng_f16.layers[0].w_down.grad.unwrap()),
                ("l1.w_gate_up", eng_fp32.layers[1].w_gate_up.grad.unwrap(), eng_f16.layers[1].w_gate_up.grad.unwrap()),
                ("l1.w_down", eng_fp32.layers[1].w_down.grad.unwrap(), eng_f16.layers[1].w_down.grad.unwrap()),
            ] {
                let (c, r) = check_grad_acc(name, a, b);
                min_cos = min_cos.min(c);
                max_rel = max_rel.max(r);
            }
            eprintln!(
                "[F16 gate_up {policy:?}] loss_delta={loss_delta:.3e}, min_grad_cos={min_cos:.7}, max_rel_l2={max_rel:.3e}"
            );
        }

        // 2. Streaming vs non-streaming parity with f16_gate_up=true:
        //    - Step 1 loss and all pre-dQ-atomic Q4 weights (w_lm, l1.w_down, l1.w_gate_up, l1.w_o)
        //      must be 100% bit-exact (proving zero R3 overlay aliasing & exact PRNG seeds).
        //    - Over 5 steps, atomicAdd non-determinism in dQ/d_gamma/d_emb can occasionally cross
        //      an F16 rounding tie or Q4 stochastic-rounding threshold (~1e-4 loss delta).
        for policy in [RematPolicy::None, RematPolicy::CheapRemat, RematPolicy::Full] {
            let base = tiny_cfg_with_policy(policy).with_f16_gate_up(true);
            let mut eng_ref = Transformer4BitEngine::new(&ctx, base).unwrap();
            let mut eng_str = Transformer4BitEngine::new(&ctx, base.with_streaming_optimizer(true)).unwrap();
            let mut max_step_loss_diff = 0.0f32;
            for step in 1..=5u32 {
                let opt = AdamWParams {
                    lr: 2e-3,
                    beta1: 0.9,
                    beta2: 0.999,
                    eps: 1e-8,
                    weight_decay: 0.01,
                    step,
                    grad_scale: 1.0,
                    rng_seed: step.wrapping_mul(0x9E37_79B9),
                };
                let l_ref = eng_ref.train_step(&ctx, &tokens, &targets, opt).unwrap();
                let l_str = eng_str.train_step(&ctx, &tokens, &targets, opt).unwrap();
                let diff = (l_ref - l_str).abs();
                max_step_loss_diff = max_step_loss_diff.max(diff);
                if step == 1 {
                    assert!(
                        diff <= 1e-6,
                        "f16_gate_up streaming parity {policy:?} step 1 loss mismatch: ref={l_ref} str={l_str} diff={diff:.3e}"
                    );
                    for (name, a, b) in [
                        ("w_lm", eng_ref.w_lm.w, eng_str.w_lm.w),
                        ("l1.w_down", eng_ref.layers[1].w_down.w, eng_str.layers[1].w_down.w),
                        ("l1.w_gate_up", eng_ref.layers[1].w_gate_up.w, eng_str.layers[1].w_gate_up.w),
                        ("l1.w_o", eng_ref.layers[1].w_o.w, eng_str.layers[1].w_o.w),
                    ] {
                        let ba = read_bytes_slice(eng_ref.arena.arena(), stream, a);
                        let bb = read_bytes_slice(eng_str.arena.arena(), stream, b);
                        assert_eq!(
                            ba, bb,
                            "f16_gate_up streaming parity {policy:?} step 1 {name} must be 100% bit-exact"
                        );
                    }
                } else {
                    assert!(
                        diff <= 1e-3,
                        "f16_gate_up streaming parity {policy:?} step {step}: ref={l_ref} str={l_str} diff={diff:.3e}"
                    );
                }
            }
            eprintln!(
                "[F16 gate_up Streaming {policy:?}] step1_bit_exact=OK, 5-step max_loss_diff={max_step_loss_diff:.3e}"
            );
        }

        // 3. Verify 134M B16_N512 AutoBudget 6.8 GiB selects RematPolicy::None with f16_gate_up=true
        //    and saves 768 MiB in Region 2 vs f16_gate_up=false.
        let cfg_b16_f16 = Transformer4BitConfig::preset_100m_with_policy(
            16,
            512,
            RematPolicy::AutoBudget {
                budget_bytes: (68usize * 1024 * 1024 * 1024) / 10,
            },
            TargetArch::Sm61,
        )
        .with_streaming_optimizer(true);
        assert!(cfg_b16_f16.f16_gate_up, "preset_100m must default f16_gate_up=true");
        let plan_f16 = ActivationPlan::build(&cfg_b16_f16, RematPolicy::None, 2048);
        let plan_fp32 = ActivationPlan::build(
            &cfg_b16_f16.with_f16_gate_up(false),
            RematPolicy::None,
            2048,
        );
        let r2_saved_mib = (plan_fp32.slot_bytes - plan_f16.slot_bytes) / (1024 * 1024);
        assert_eq!(
            r2_saved_mib, 768,
            "134M B16_N512 None must save exactly 768 MiB in Region 2"
        );
    }

    #[test]
    fn f16_residual_kernels_match_cpu_ref() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");
        let s = ctx.compute_stream();

        let emb_f16 = EmbeddingFwdF16Kernel::compile(&ctx, TargetArch::Sm61).expect("emb_fwd_f16");
        let rms_f16 = RmsNormFwdInvF16Kernel::compile(&ctx, TargetArch::Sm61).expect("rms_fwd_f16");
        let rrms_f16 =
            ResidualRmsNormFwdInvF16Kernel::compile(&ctx, TargetArch::Sm61).expect("res_rms_f16");
        let bwd_f16 = RmsNormBwdF16Kernel::compile(&ctx, TargetArch::Sm61).expect("rms_bwd_f16");
        let eps = 1e-5f32;

        // Exercise:
        // - D=768, T=300 (1-pass v2.u32 fast path + persistent multi-row RmsNormBwdF16)
        // - D=768, T=37 (in-place y_out == x_res)
        // - D=1536, T=19 (streaming v2.u32 path, D > 1024)
        // - D=131, T=23 (odd scalar .b16 fallback)
        // - D=130, T=11 (even non-div-4 scalar .b16 fallback)
        for &(t, d, in_place) in &[
            (300usize, 768usize, false),
            (37usize, 768usize, true),
            (19usize, 1536usize, false),
            (23usize, 131usize, false),
            (11usize, 130usize, true),
        ] {
            let vocab = 64usize;
            let mut rng = SplitMix64::new(0xF16E_51D0_0000_0001 ^ ((t * d) as u64));
            let emb_table = rng.fill_vec(vocab * d, 1.5);
            let tok_ids: Vec<u32> = (0..t).map(|i| ((i * 13 + 7) % vocab) as u32).collect();
            let delta = rng.fill_vec(t * d, 1.5);
            let gamma = rng.fill_vec(d, 1.2);
            let d_y = rng.fill_vec(t * d, 1.0);
            let d_res_init = rng.fill_vec(t * d, 0.8);

            // 1. CPU reference for EmbeddingFwdF16
            let mut x_emb_f16_ref = vec![0u16; t * d];
            let mut x_emb_f32_ref = vec![0.0f32; t * d];
            for row in 0..t {
                let tok = tok_ids[row] as usize;
                for c in 0..d {
                    let bits = xla_cpu_ref::f32_to_f16(emb_table[tok * d + c]);
                    x_emb_f16_ref[row * d + c] = bits;
                    x_emb_f32_ref[row * d + c] = xla_cpu_ref::f16_to_f32(bits);
                }
            }

            // 2. CPU reference for RmsNormFwdInvF16(x_emb_f16)
            let mut rms_y_ref = vec![0.0f32; t * d];
            let mut rms_inv_ref = vec![0.0f32; t];
            for row in 0..t {
                let mut sum_sq = 0.0f64;
                for c in 0..d {
                    let xv = x_emb_f32_ref[row * d + c] as f64;
                    sum_sq += xv * xv;
                }
                let inv = 1.0 / (sum_sq / (d as f64) + (eps as f64)).sqrt();
                rms_inv_ref[row] = inv as f32;
                for c in 0..d {
                    rms_y_ref[row * d + c] =
                        ((x_emb_f32_ref[row * d + c] as f64) * inv * (gamma[c] as f64)) as f32;
                }
            }

            // 3. CPU reference for ResidualRmsNormFwdInvF16 + RmsNormBwdF16
            let mut y_f16_ref = vec![0u16; t * d];
            let mut y_f32_ref = vec![0.0f32; t * d];
            let mut y_norm_ref = vec![0.0f32; t * d];
            let mut rrms_inv_ref = vec![0.0f32; t];
            let mut dx_ow_ref = vec![0.0f32; t * d];
            let mut dx_acc_ref = vec![0.0f32; t * d];
            let mut dg_ref = vec![0.0f64; d];
            for row in 0..t {
                let mut sum_sq = 0.0f64;
                for c in 0..d {
                    let sum_f32 = x_emb_f32_ref[row * d + c] + delta[row * d + c];
                    let bits = xla_cpu_ref::f32_to_f16(sum_f32);
                    y_f16_ref[row * d + c] = bits;
                    let yq = xla_cpu_ref::f16_to_f32(bits);
                    y_f32_ref[row * d + c] = yq;
                    sum_sq += (yq as f64) * (yq as f64);
                }
                let inv = 1.0 / (sum_sq / (d as f64) + (eps as f64)).sqrt();
                rrms_inv_ref[row] = inv as f32;

                let mut dot = 0.0f64;
                for c in 0..d {
                    let y = y_f32_ref[row * d + c] as f64;
                    let g = gamma[c] as f64;
                    let dy = d_y[row * d + c] as f64;
                    y_norm_ref[row * d + c] = (y * inv * g) as f32;
                    dg_ref[c] += dy * y * inv;
                    dot += dy * g * y;
                }
                let coeff = -(inv * inv / (d as f64)) * dot;
                for c in 0..d {
                    let y = y_f32_ref[row * d + c] as f64;
                    let g = gamma[c] as f64;
                    let dy = d_y[row * d + c] as f64;
                    let dx = inv * (dy * g + y * coeff);
                    dx_ow_ref[row * d + c] = dx as f32;
                    dx_acc_ref[row * d + c] = (d_res_init[row * d + c] as f64 + dx) as f32;
                }
            }
            let dg_ref_f32: Vec<f32> = dg_ref.into_iter().map(|v| v as f32).collect();

            arena.reset();
            let emb_dev = arena.alloc_aligned(emb_table.len() * 4).unwrap();
            let tok_dev = arena.alloc_aligned(tok_ids.len() * 4).unwrap();
            let x_f16_dev = arena.alloc_aligned(t * d * 2).unwrap();
            let y_f16_dev = if in_place {
                x_f16_dev
            } else {
                arena.alloc_aligned(t * d * 2).unwrap()
            };
            let delta_dev = arena.alloc_aligned(delta.len() * 4).unwrap();
            let gamma_dev = arena.alloc_aligned(gamma.len() * 4).unwrap();
            let rms_y_dev = arena.alloc_aligned(t * d * 4).unwrap();
            let rms_inv_dev = arena.alloc_aligned(t * 4).unwrap();
            let y_norm_dev = arena.alloc_aligned(t * d * 4).unwrap();
            let rrms_inv_dev = arena.alloc_aligned(t * 4).unwrap();
            let dy_dev = arena.alloc_aligned(d_y.len() * 4).unwrap();
            let dx_ow_dev = arena.alloc_aligned(t * d * 4).unwrap();
            let dx_acc_dev = arena.alloc_aligned(t * d * 4).unwrap();
            let dg_ow_dev = arena.alloc_aligned(d * 4).unwrap();
            let dg_acc_dev = arena.alloc_aligned(d * 4).unwrap();

            write_f32_slice(&arena, s, emb_dev, &emb_table);
            write_bytes_slice(&arena, s, tok_dev, u32_as_bytes(&tok_ids));
            write_f32_slice(&arena, s, delta_dev, &delta);
            write_f32_slice(&arena, s, gamma_dev, &gamma);
            write_f32_slice(&arena, s, dy_dev, &d_y);
            write_f32_slice(&arena, s, dx_acc_dev, &d_res_init);
            arena.memset_zero_async(dg_ow_dev, s).unwrap();
            arena.memset_zero_async(dg_acc_dev, s).unwrap();

            // Launch 1: EmbeddingFwdF16
            emb_f16
                .launch(&arena, s, emb_dev, tok_dev, x_f16_dev, t as u32, d as u32)
                .unwrap();
            let x_emb_gpu_bytes = read_bytes_slice(&arena, s, x_f16_dev);
            let x_emb_gpu_u16: Vec<u16> = x_emb_gpu_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            assert_eq!(
                x_emb_gpu_u16, x_emb_f16_ref,
                "EmbeddingFwdF16 bit-exact mismatch (T={t}, D={d})"
            );

            // Launch 2: RmsNormFwdInvF16
            rms_f16
                .launch(
                    &arena,
                    s,
                    x_f16_dev,
                    gamma_dev,
                    rms_y_dev,
                    rms_inv_dev,
                    t as u32,
                    d as u32,
                    eps,
                )
                .unwrap();

            // Launch 3: ResidualRmsNormFwdInvF16
            rrms_f16
                .launch(
                    &arena,
                    s,
                    x_f16_dev,
                    delta_dev,
                    gamma_dev,
                    y_f16_dev,
                    y_norm_dev,
                    rrms_inv_dev,
                    t as u32,
                    d as u32,
                    eps,
                )
                .unwrap();

            // Launch 4: RmsNormBwdF16 (overwrite + accumulate)
            bwd_f16
                .launch(
                    &arena,
                    s,
                    y_f16_dev,
                    gamma_dev,
                    rrms_inv_dev,
                    dy_dev,
                    dx_ow_dev,
                    dg_ow_dev,
                    t as u32,
                    d as u32,
                    false,
                )
                .unwrap();
            bwd_f16
                .launch(
                    &arena,
                    s,
                    y_f16_dev,
                    gamma_dev,
                    rrms_inv_dev,
                    dy_dev,
                    dx_acc_dev,
                    dg_acc_dev,
                    t as u32,
                    d as u32,
                    true,
                )
                .unwrap();

            let max_abs = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max)
            };
            let y_gpu_bytes = read_bytes_slice(&arena, s, y_f16_dev);
            let y_gpu_u16: Vec<u16> = y_gpu_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            assert_eq!(
                y_gpu_u16, y_f16_ref,
                "ResidualRmsNormFwdInvF16 F16 residual bit-exact mismatch (T={t}, D={d}, in_place={in_place})"
            );

            let rms_y_err = max_abs(&read_f32_slice(&arena, s, rms_y_dev), &rms_y_ref);
            let rms_inv_err = max_abs(&read_f32_slice(&arena, s, rms_inv_dev), &rms_inv_ref);
            let yn_err = max_abs(&read_f32_slice(&arena, s, y_norm_dev), &y_norm_ref);
            let rrms_inv_err = max_abs(&read_f32_slice(&arena, s, rrms_inv_dev), &rrms_inv_ref);
            let dx_ow_err = max_abs(&read_f32_slice(&arena, s, dx_ow_dev), &dx_ow_ref);
            let dx_acc_err = max_abs(&read_f32_slice(&arena, s, dx_acc_dev), &dx_acc_ref);
            let dg_ow_err = max_abs(&read_f32_slice(&arena, s, dg_ow_dev), &dg_ref_f32);
            let dg_acc_err = max_abs(&read_f32_slice(&arena, s, dg_acc_dev), &dg_ref_f32);
            let dg_tol = if t > 100 { 1e-4 } else { 1e-5 };

            assert!(rms_y_err < 1e-5, "T={t} D={d}: rms_y_err={rms_y_err}");
            assert!(rms_inv_err < 1e-5, "T={t} D={d}: rms_inv_err={rms_inv_err}");
            assert!(yn_err < 1e-5, "T={t} D={d} in_place={in_place}: yn_err={yn_err}");
            assert!(rrms_inv_err < 1e-5, "T={t} D={d} in_place={in_place}: rrms_inv_err={rrms_inv_err}");
            assert!(dx_ow_err < 1e-5, "T={t} D={d} in_place={in_place}: dx_ow_err={dx_ow_err}");
            assert!(dx_acc_err < 1e-5, "T={t} D={d} in_place={in_place}: dx_acc_err={dx_acc_err}");
            assert!(dg_ow_err < dg_tol, "T={t} D={d} in_place={in_place}: dg_ow_err={dg_ow_err}");
            assert!(dg_acc_err < dg_tol, "T={t} D={d} in_place={in_place}: dg_acc_err={dg_acc_err}");
        }
    }

    #[test]
    fn f16_residual_end_to_end_accuracy_vram_and_streaming_parity() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let stream = ctx.compute_stream();
        let (tokens, targets) = make_structured_batch(2, 32, 64);

        // 1. Accuracy & R2/R3 VRAM reduction:
        //    Compare pure FP32 (f16_residual=false, f16_gate_up=false) vs
        //    full F16 activations (f16_residual=true, f16_gate_up=true) AND
        //    f16_residual-only (f16_residual=true, f16_gate_up=false) across None/CheapRemat/Full.
        for &(label, f16_gu) in &[("f16_res_only", false), ("f16_res+gu", true)] {
            let mut loss_by_policy = Vec::new();
            for policy in [RematPolicy::None, RematPolicy::CheapRemat, RematPolicy::Full] {
                let cfg_fp32 = tiny_cfg_with_policy(policy)
                    .with_f16_gate_up(false)
                    .with_f16_residual(false);
                let cfg_f16 = tiny_cfg_with_policy(policy)
                    .with_f16_gate_up(f16_gu)
                    .with_f16_residual(true);
                let mut eng_fp32 = Transformer4BitEngine::new(&ctx, cfg_fp32).expect("fp32 eng");
                let mut eng_f16 = Transformer4BitEngine::new(&ctx, cfg_f16).expect("f16 eng");

                // Confirm all 4 active F16 residual kernels are reported in jit_kernel_stats()
                let k_names: Vec<&str> =
                    eng_f16.jit_kernel_stats().iter().map(|k| k.name).collect();
                assert!(k_names.contains(&EMB_FWD_F16_NAME));
                assert!(k_names.contains(&RMS_FWD_F16_NAME));
                assert!(k_names.contains(&RESIDUAL_RMS_FWD_F16_NAME));
                assert!(k_names.contains(&RMS_BWD_F16_NAME));

                // Verify exact residual VRAM savings on R2 & R3 ckpt_work.x_mid
                let t = cfg_f16.num_tokens();
                let d = cfg_f16.d_model;
                let per_res_saving = t * d * 2;
                let gu_saving = if f16_gu { t * (2 * cfg_f16.d_ffn) * 2 } else { 0 };
                match policy {
                    RematPolicy::None | RematPolicy::CheapRemat => {
                        let expected_r2_saving = (2 * cfg_f16.n_layers + 1) * per_res_saving
                            + cfg_f16.n_layers * gu_saving;
                        let r2_diff = eng_fp32.vram_stats().region2_saved_bytes
                            - eng_f16.vram_stats().region2_saved_bytes;
                        assert_eq!(
                            r2_diff, expected_r2_saving,
                            "{label} {policy:?}: expected exact R2 halving"
                        );
                    }
                    RematPolicy::Full => {
                        let expected_r2_saving = (cfg_f16.n_layers + 1) * per_res_saving;
                        let r2_diff = eng_fp32.vram_stats().region2_saved_bytes
                            - eng_f16.vram_stats().region2_saved_bytes;
                        assert_eq!(
                            r2_diff, expected_r2_saving,
                            "{label} Full: expected exact R2 layer_x_in + x_final_in halving"
                        );
                        assert_eq!(
                            eng_f16.tmp.ckpt_work.unwrap().x_mid.len,
                            t * d * 2,
                            "Full ckpt: expected R3 ckpt_work.x_mid halved to F16"
                        );
                        assert_eq!(eng_fp32.tmp.ckpt_work.unwrap().x_mid.len, t * d * 4);
                    }
                    _ => unreachable!(),
                }

                let loss_fp32 = eng_fp32.forward_backward(&ctx, &tokens, &targets).unwrap();
                let loss_f16 = eng_f16.forward_backward(&ctx, &tokens, &targets).unwrap();
                loss_by_policy.push((policy, loss_f16));
                let loss_delta = (loss_fp32 - loss_f16).abs();
                assert!(
                    loss_delta < 2e-3,
                    "{label} {policy:?}: loss delta too large: fp32={loss_fp32} f16={loss_f16} delta={loss_delta}"
                );

                let check_grad_acc = |name: &str, a: BufferSlice, b: BufferSlice| -> (f64, f64) {
                    let ga = read_f32_slice(eng_fp32.arena.arena(), stream, a);
                    let gb = read_f32_slice(eng_f16.arena.arena(), stream, b);
                    let mut dot = 0.0f64;
                    let mut na = 0.0f64;
                    let mut nb = 0.0f64;
                    let mut diff_sq = 0.0f64;
                    for (&x, &y) in ga.iter().zip(gb.iter()) {
                        let xf = x as f64;
                        let yf = y as f64;
                        dot += xf * yf;
                        na += xf * xf;
                        nb += yf * yf;
                        let diff = xf - yf;
                        diff_sq += diff * diff;
                    }
                    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                    let rel_l2 = diff_sq.sqrt() / na.sqrt().max(1e-12);
                    assert!(
                        cos > 0.999 && rel_l2 < 1e-2,
                        "{label} {policy:?} {name}: grad accuracy too loose: cos={cos:.7} rel_l2={rel_l2:.5}"
                    );
                    (cos, rel_l2)
                };

                let mut min_cos = 1.0f64;
                let mut max_rel = 0.0f64;
                for (name, a, b) in [
                    ("w_emb", eng_fp32.w_emb.grad.unwrap(), eng_f16.w_emb.grad.unwrap()),
                    (
                        "gamma_final",
                        eng_fp32.gamma_final.grad.unwrap(),
                        eng_f16.gamma_final.grad.unwrap(),
                    ),
                    ("w_lm", eng_fp32.w_lm.grad.unwrap(), eng_f16.w_lm.grad.unwrap()),
                    (
                        "l0.gamma1",
                        eng_fp32.layers[0].gamma1.grad.unwrap(),
                        eng_f16.layers[0].gamma1.grad.unwrap(),
                    ),
                    (
                        "l0.w_qkv",
                        eng_fp32.layers[0].w_qkv.grad.unwrap(),
                        eng_f16.layers[0].w_qkv.grad.unwrap(),
                    ),
                    (
                        "l0.w_o",
                        eng_fp32.layers[0].w_o.grad.unwrap(),
                        eng_f16.layers[0].w_o.grad.unwrap(),
                    ),
                    (
                        "l0.gamma2",
                        eng_fp32.layers[0].gamma2.grad.unwrap(),
                        eng_f16.layers[0].gamma2.grad.unwrap(),
                    ),
                    (
                        "l0.w_gate_up",
                        eng_fp32.layers[0].w_gate_up.grad.unwrap(),
                        eng_f16.layers[0].w_gate_up.grad.unwrap(),
                    ),
                    (
                        "l0.w_down",
                        eng_fp32.layers[0].w_down.grad.unwrap(),
                        eng_f16.layers[0].w_down.grad.unwrap(),
                    ),
                    (
                        "l1.w_qkv",
                        eng_fp32.layers[1].w_qkv.grad.unwrap(),
                        eng_f16.layers[1].w_qkv.grad.unwrap(),
                    ),
                    (
                        "l1.w_gate_up",
                        eng_fp32.layers[1].w_gate_up.grad.unwrap(),
                        eng_f16.layers[1].w_gate_up.grad.unwrap(),
                    ),
                    (
                        "l1.w_down",
                        eng_fp32.layers[1].w_down.grad.unwrap(),
                        eng_f16.layers[1].w_down.grad.unwrap(),
                    ),
                ] {
                    let (c, r) = check_grad_acc(name, a, b);
                    min_cos = min_cos.min(c);
                    max_rel = max_rel.max(r);
                }
                eprintln!(
                    "[{label} {policy:?}] loss_delta={loss_delta:.3e}, min_grad_cos={min_cos:.7}, max_rel_l2={max_rel:.3e}"
                );
            }

            // Confirm None, CheapRemat, and Full produce identical loss with f16_residual=true
            let l0 = loss_by_policy[0].1;
            for (pol, l) in &loss_by_policy[1..] {
                assert!(
                    (l0 - l).abs() < 1e-6,
                    "{label}: policy mismatch None={l0} vs {pol:?}={l}"
                );
            }
        }

        // 2. Streaming vs non-streaming parity with f16_residual=true + f16_gate_up=true
        for policy in [RematPolicy::None, RematPolicy::CheapRemat, RematPolicy::Full] {
            let base = tiny_cfg_with_policy(policy)
                .with_f16_gate_up(true)
                .with_f16_residual(true);
            let mut eng_ref = Transformer4BitEngine::new(&ctx, base).unwrap();
            let mut eng_str =
                Transformer4BitEngine::new(&ctx, base.with_streaming_optimizer(true)).unwrap();
            let mut max_step_loss_diff = 0.0f32;
            for step in 1..=5u32 {
                let opt = AdamWParams {
                    lr: 2e-3,
                    beta1: 0.9,
                    beta2: 0.999,
                    eps: 1e-8,
                    weight_decay: 0.01,
                    step,
                    grad_scale: 1.0,
                    rng_seed: step.wrapping_mul(0x9E37_79B9),
                };
                let l_ref = eng_ref.train_step(&ctx, &tokens, &targets, opt).unwrap();
                let l_str = eng_str.train_step(&ctx, &tokens, &targets, opt).unwrap();
                let diff = (l_ref - l_str).abs();
                max_step_loss_diff = max_step_loss_diff.max(diff);
                if step == 1 {
                    assert!(
                        diff <= 1e-6,
                        "f16_residual streaming parity {policy:?} step 1 loss mismatch: ref={l_ref} str={l_str} diff={diff:.3e}"
                    );
                    for (name, a, b) in [
                        ("w_lm", eng_ref.w_lm.w, eng_str.w_lm.w),
                        ("l1.w_down", eng_ref.layers[1].w_down.w, eng_str.layers[1].w_down.w),
                        (
                            "l1.w_gate_up",
                            eng_ref.layers[1].w_gate_up.w,
                            eng_str.layers[1].w_gate_up.w,
                        ),
                        ("l1.w_o", eng_ref.layers[1].w_o.w, eng_str.layers[1].w_o.w),
                    ] {
                        let ba = read_bytes_slice(eng_ref.arena.arena(), stream, a);
                        let bb = read_bytes_slice(eng_str.arena.arena(), stream, b);
                        assert_eq!(
                            ba, bb,
                            "f16_residual streaming parity {policy:?} step 1 {name} must be 100% bit-exact"
                        );
                    }
                } else {
                    assert!(
                        diff <= 1e-3,
                        "f16_residual streaming parity {policy:?} step {step}: ref={l_ref} str={l_str} diff={diff:.3e}"
                    );
                }
            }
            eprintln!(
                "[F16 res+gu Streaming {policy:?}] step1_bit_exact=OK, 5-step max_loss_diff={max_step_loss_diff:.3e}"
            );
        }

        // 3. Verify exact 134M Region 2 VRAM savings from f16_residual across all configs
        for &(label, b, n, policy, expected_mib) in &[
            ("B16_N512_none", 16usize, 512usize, RematPolicy::None, 300usize),
            ("B8_N512_none", 8, 512, RematPolicy::None, 150),
            ("B4_N1024_none", 4, 1024, RematPolicy::None, 150),
            ("B4_N512_none", 4, 512, RematPolicy::None, 75),
            ("B8_N512_full", 8, 512, RematPolicy::Full, 78),
            ("B4_N1024_full", 4, 1024, RematPolicy::Full, 78),
            ("B4_N512_full", 4, 512, RematPolicy::Full, 39),
        ] {
            let cfg_f16 = Transformer4BitConfig::preset_100m_with_policy(
                b,
                n,
                policy,
                TargetArch::Sm61,
            )
            .with_streaming_optimizer(true);
            assert!(
                cfg_f16.f16_residual,
                "preset_100m must default f16_residual=true"
            );
            let plan_f16 = ActivationPlan::build(&cfg_f16, policy, 2048);
            let plan_fp32 =
                ActivationPlan::build(&cfg_f16.with_f16_residual(false), policy, 2048);
            let saved_mib = (plan_fp32.slot_bytes - plan_f16.slot_bytes) / (1024 * 1024);
            assert_eq!(
                saved_mib, expected_mib,
                "{label}: expected {expected_mib} MiB R2 saving, got {saved_mib} MiB"
            );
        }
    }

    #[test]
    fn plan_transformer_memory_high_capacity_configs_cpu() {
        let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
        // 134M baseline vs quantized/factored/offloaded
        let c134 = Transformer4BitConfig::preset_100m_with_policy(
            4,
            512,
            RematPolicy::Full,
            TargetArch::Sm61,
        )
        .with_streaming_optimizer(true);
        let s_fp32 = plan_transformer_memory(&c134).unwrap();
        let s_8bit = plan_transformer_memory(&c134.with_optimizer_kind(OptimizerKind::AdamW8Bit)).unwrap();
        let s_4bit = plan_transformer_memory(&c134.with_optimizer_kind(OptimizerKind::AdamW4Bit)).unwrap();
        let s_ada = plan_transformer_memory(&c134.with_optimizer_kind(OptimizerKind::Adafactor)).unwrap();
        assert!(s_8bit.vram.region1_opt_bytes < s_fp32.vram.region1_opt_bytes / 3);
        assert!(s_4bit.vram.region1_opt_bytes < s_8bit.vram.region1_opt_bytes * 6 / 10);
        assert!(s_ada.vram.region1_opt_bytes < 4 * 1024 * 1024);

        // Large-scale configs (pure-CPU byte-exact planning — zero GPU allocation!)
        let make_large = |n_layers: usize,
                          d_model: usize,
                          n_heads: usize,
                          n_kv_heads: usize,
                          d_ffn: usize,
                          kind: OptimizerKind,
                          tie: bool| {
            Transformer4BitConfig {
                vocab_size: 32_000,
                n_layers,
                d_model,
                n_heads,
                n_kv_heads,
                head_dim: d_model / n_heads,
                d_ffn,
                q4_group_size: 128,
                batch_size: 1,
                seq_len: 512,
                rope_theta: 10_000.0,
                rms_eps: 1e-5,
                checkpoint_layers: true,
                remat_policy: Some(RematPolicy::Full),
                streaming_optimizer: true,
                f16_gate_up: true,
                f16_residual: true,
                optimizer_kind: kind,
                q4_embeddings: tie,
                tie_embeddings: tie,
                max_host_ram_bytes: None,
                no_rope_layer_interval: None,
                lm_head_vocab_tile: 0,
                lm_head_chunk_tokens: 512,
                num_slots: 1,
                arch: TargetArch::Sm61,
                inference_only: false,
                skip_weight_init: false,
                qk_norm: false,
            }
        };

        // ~2.45B AdamW8Bit all-VRAM (< 7.57 GiB headless)
        let c_2p5b = make_large(34, 2560, 20, 4, 6912, OptimizerKind::AdamW8Bit, true);
        let (p_2p5b, _, _) = c_2p5b.param_count();
        let m_2p5b = plan_transformer_memory(&c_2p5b).unwrap();
        assert!(p_2p5b >= 2_200_000_000, "2.5B config params={p_2p5b}");
        assert!(
            mib(m_2p5b.vram.total_vram_bytes) < 7570.0,
            "2.5B AdamW8Bit VRAM={:.1} MiB",
            mib(m_2p5b.vram.total_vram_bytes)
        );

        // ~4.0B AdamW4Bit all-VRAM (< 7.57 GiB headless)
        let c_4b = make_large(38, 3072, 24, 8, 8192, OptimizerKind::AdamW4Bit, true);
        let (p_4b, _, _) = c_4b.param_count();
        let m_4b = plan_transformer_memory(&c_4b).unwrap();
        assert!(p_4b >= 3_500_000_000, "4B config params={p_4b}");
        assert!(
            mib(m_4b.vram.total_vram_bytes) < 7570.0,
            "4B AdamW4Bit VRAM={:.1} MiB",
            mib(m_4b.vram.total_vram_bytes)
        );

        // ~5.0B AdamW8BitCpuOffload (< 10.5 GiB host RAM, < 4.5 GiB VRAM)
        let c_5b = make_large(28, 4096, 32, 8, 11008, OptimizerKind::AdamW8BitCpuOffload, true);
        let (p_5b, _, _) = c_5b.param_count();
        let m_5b = plan_transformer_memory(&c_5b).unwrap();
        assert!(p_5b >= 4_900_000_000, "5B config params={p_5b}");
        assert!(
            mib(m_5b.host_opt_bytes) < 10_500.0,
            "5B 8-bit offload host_opt={:.1} MiB",
            mib(m_5b.host_opt_bytes)
        );

        // ~10.0B Adafactor & AdamW4BitCpuOffload (< 6.2 GiB VRAM!)
        let c_10b = make_large(56, 4096, 32, 8, 11008, OptimizerKind::Adafactor, true);
        let (p_10b, _, _) = c_10b.param_count();
        let m_10b = plan_transformer_memory(&c_10b).unwrap();
        assert!(p_10b >= 9_800_000_000, "10B config params={p_10b}");
        assert!(
            mib(m_10b.vram.total_vram_bytes) < 6_300.0,
            "10B Adafactor VRAM={:.1} MiB",
            mib(m_10b.vram.total_vram_bytes)
        );
    }

    #[test]
    fn plan_transformer_memory_inference_only_cpu() {
        // 1. 134M preset: inference_only zeroes R1_grad, R1_opt, host_opt, host_staging,
        //    shrinks R2 to 2 ping-pong residual buffers, and compacts R3.
        let train_100m = Transformer4BitConfig::preset_100m_with_policy(
            1,
            512,
            RematPolicy::Full,
            TargetArch::Sm61,
        )
        .with_optimizer_kind(OptimizerKind::AdamW8BitCpuOffload);
        let inf_100m = train_100m.with_inference_only(true);
        let m_train = plan_transformer_memory(&train_100m).unwrap();
        let m_inf = plan_transformer_memory(&inf_100m).unwrap();

        assert_eq!(m_inf.vram.region1_weights_bytes, m_train.vram.region1_weights_bytes);
        assert_eq!(m_inf.vram.region1_grad_bytes, 0);
        assert_eq!(m_inf.vram.region1_opt_bytes, 0);
        assert_eq!(m_inf.host_opt_bytes, 0);
        assert_eq!(m_inf.host_staging_bytes, 0);
        assert_eq!(m_inf.total_host_bytes, 0);
        assert!(m_inf.vram.region2_saved_bytes < m_train.vram.region2_saved_bytes / 3);
        assert!(m_inf.vram.region3_transient_bytes < m_train.vram.region3_transient_bytes);

        // 2. SmolLM3-3B inference_only fits comfortably in ~2.1 GiB VRAM (leaving >5 GiB for KV cache!)
        let smol_train = Transformer4BitConfig::preset_smollm3_3b(1, 256, TargetArch::Sm61);
        let smol_inf = smol_train.with_inference_only(true);
        let sm_t = plan_transformer_memory(&smol_train).unwrap();
        let sm_i = plan_transformer_memory(&smol_inf).unwrap();
        assert_eq!(sm_i.vram.region1_weights_bytes, sm_t.vram.region1_weights_bytes);
        assert_eq!(sm_i.vram.region1_grad_bytes, 0);
        assert_eq!(sm_i.vram.region1_opt_bytes, 0);
        assert_eq!(sm_i.total_host_bytes, 0);
        assert!(
            sm_i.vram.region2_saved_bytes < 4 * 1024 * 1024,
            "SmolLM3-3B inference_only R2={} B should be < 4 MiB",
            sm_i.vram.region2_saved_bytes
        );
        assert!(
            sm_i.vram.total_vram_bytes < 2400 * 1024 * 1024,
            "SmolLM3-3B inference_only total VRAM={} MiB should be < 2400 MiB",
            sm_i.vram.total_vram_bytes / (1024 * 1024)
        );

        // 3. Qwen3-4B (decoupled d_q = 32*128 = 4096 != d_model = 2560, qk_norm = true,
        //    tie_embeddings = true, inference_only = true) fits comfortably in < 3.0 GiB VRAM!
        let qwen3_4b = Transformer4BitConfig {
            vocab_size: 151_936,
            n_layers: 36,
            d_model: 2560,
            n_heads: 32,
            n_kv_heads: 8,
            head_dim: 128,
            d_ffn: 9728,
            q4_group_size: 32,
            batch_size: 1,
            seq_len: 256,
            rope_theta: 1_000_000.0,
            rms_eps: 1e-6,
            checkpoint_layers: true,
            remat_policy: Some(RematPolicy::Full),
            streaming_optimizer: true,
            f16_gate_up: true,
            f16_residual: true,
            optimizer_kind: OptimizerKind::AdamW4Bit,
            q4_embeddings: true,
            tie_embeddings: true,
            max_host_ram_bytes: None,
            no_rope_layer_interval: None,
            lm_head_vocab_tile: 0,
            lm_head_chunk_tokens: 1,
            num_slots: 1,
            arch: TargetArch::Sm61,
            inference_only: true,
            skip_weight_init: false,
            qk_norm: true,
        };
        assert_eq!(qwen3_4b.d_q(), 4096);
        assert_eq!(qwen3_4b.d_kv(), 1024);
        assert_eq!(qwen3_4b.d_qkv(), 6144);
        let (qwen3_params, _, _) = qwen3_4b.param_count();
        assert!(
            qwen3_params > 4_000_000_000 && qwen3_params < 4_100_000_000,
            "Qwen3-4B param count={qwen3_params}"
        );
        let q3_mem = plan_transformer_memory(&qwen3_4b).unwrap();
        assert_eq!(q3_mem.vram.region1_grad_bytes, 0);
        assert_eq!(q3_mem.vram.region1_opt_bytes, 0);
        assert!(
            q3_mem.vram.total_vram_bytes < 3000 * 1024 * 1024,
            "Qwen3-4B inference_only total VRAM={} MiB should be < 3000 MiB",
            q3_mem.vram.total_vram_bytes / (1024 * 1024)
        );
    }

    #[test]
    fn transformer_50_step_convergence_quantized_and_adafactor() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let base_cfg = Transformer4BitConfig {
            vocab_size: 256,
            n_layers: 2,
            d_model: 128,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 64,
            d_ffn: 256,
            q4_group_size: 32,
            batch_size: 2,
            seq_len: 32,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
            checkpoint_layers: true,
            remat_policy: Some(RematPolicy::Full),
            streaming_optimizer: true,
            f16_gate_up: true,
            f16_residual: true,
            optimizer_kind: OptimizerKind::AdamWFp32,
            q4_embeddings: false,
            tie_embeddings: false,
            max_host_ram_bytes: None,
            no_rope_layer_interval: None,
            lm_head_vocab_tile: 0,
            lm_head_chunk_tokens: 64,
            num_slots: 1,
            arch: TargetArch::Sm61,
            inference_only: false,
            skip_weight_init: false,
            qk_norm: false,
        };
        let (tokens, targets) = make_structured_batch(
            base_cfg.batch_size,
            base_cfg.seq_len,
            base_cfg.vocab_size,
        );

        for kind in [
            OptimizerKind::AdamW8Bit,
            OptimizerKind::AdamW4Bit,
            OptimizerKind::Adafactor,
        ] {
            let cfg = base_cfg.with_optimizer_kind(kind);
            let planned = plan_transformer_memory(&cfg).unwrap();
            let mut engine = Transformer4BitEngine::new(&ctx, cfg).unwrap();
            assert_eq!(
                planned,
                engine.memory_stats(),
                "{kind:?}: plan_transformer_memory must match live engine.memory_stats() byte-for-byte"
            );

            // Audit zero spills & zero stack across all compiled kernels
            for ks in engine.jit_kernel_stats() {
                assert_eq!(
                    ks.jit_stats.spill_stores_bytes,
                    Some(0),
                    "{kind:?} kernel {} had spill stores",
                    ks.name
                );
                assert_eq!(
                    ks.jit_stats.spill_loads_bytes,
                    Some(0),
                    "{kind:?} kernel {} had spill loads",
                    ks.name
                );
                assert_eq!(
                    ks.jit_stats.stack_frame_bytes,
                    Some(0),
                    "{kind:?} kernel {} had stack frame",
                    ks.name
                );
            }

            let mut losses = Vec::with_capacity(50);
            for step in 1..=50u32 {
                let opt = AdamWParams {
                    lr: 3e-3,
                    beta1: 0.9,
                    beta2: 0.999,
                    eps: 1e-8,
                    weight_decay: 0.01,
                    step,
                    grad_scale: 1.0,
                    rng_seed: step.wrapping_mul(0x9E37_79B9),
                };
                let loss = engine.train_step(&ctx, &tokens, &targets, opt).unwrap();
                assert!(loss.is_finite(), "{kind:?} step {step} non-finite loss {loss}");
                losses.push(loss);
            }
            let first = losses[0];
            let last = *losses.last().unwrap();
            eprintln!(
                "[{kind:?} 50-step tiny-LM] loss: s1={first:.4} -> s10={:.4} -> s25={:.4} -> s50={last:.4} | R1_opt={} B",
                losses[9], losses[24], engine.vram_stats().region1_opt_bytes
            );
            assert!(
                last < first * 0.35,
                "{kind:?} failed to converge strongly over 50 steps: first={first:.4}, last={last:.4}"
            );
        }
    }
}
