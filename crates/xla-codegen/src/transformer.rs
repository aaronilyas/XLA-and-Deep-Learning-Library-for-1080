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

use xla_ir::q4_layout;
use xla_runtime::{
    BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, ThreeRegionArena,
    ThreeRegionSpec, TimingEvent, VramArena, DEFAULT_ALIGN,
};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::epilogue::EpilogueKind;
use crate::error::{CodegenError, Result};
use crate::flash_attention::{
    flash_attn_lse_bytes, flash_attn_packed_qkv_views, flash_attn_workspace_bytes,
    FlashAttnBwdKernel, FlashAttnBwdLaunchArgs, FlashAttnConfig, FlashAttnFwdKernel,
    FlashAttnFwdLaunchArgs, FlashAttnLayout, FLASH_ATTN_THREADS,
};
use crate::gemm_f32::{GemmF32Config, GemmF32Kernel, GemmF32LaunchArgs};
use crate::gemm_q4_f32::{GemmQ4Config, GemmQ4Kernel, GemmQ4LaunchArgs};
use crate::optimizer::{
    AdamWF32Kernel, AdamWF32LaunchArgs, AdamWParams, AdamWQ4Config, AdamWQ4LaunchArgs,
    AdamWQ4StochasticKernel, OPTIMIZER_THREADS,
};

/// Threads per block for all Transformer PTX helper kernels (`8` warps).
pub const TRANSFORMER_HELPER_THREADS: u32 = 256;
const WARPS_PER_BLOCK: u32 = TRANSFORMER_HELPER_THREADS / 32;

const EMB_FWD_NAME: &str = "transformer_embedding_fwd";
const EMB_BWD_NAME: &str = "transformer_embedding_bwd";
const RMS_FWD_NAME: &str = "transformer_rmsnorm_fwd_inv";
const RMS_BWD_NAME: &str = "transformer_rmsnorm_bwd";
const SWIGLU_FWD_NAME: &str = "transformer_swiglu_fwd";
const SWIGLU_BWD_NAME: &str = "transformer_swiglu_bwd";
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
// 2. EmbeddingBwdKernel
// ============================================================================

/// Emit PTX for [`EmbeddingBwdKernel`] (`d_emb[tok[t], d] += d_out[t, d]`).
pub fn emit_embedding_bwd_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(1536);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {EMB_BWD_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_d_out,").unwrap();
    writeln!(out, "    .param .u64 p_tok,").unwrap();
    writeln!(out, "    .param .u64 p_d_emb,").unwrap();
    writeln!(out, "    .param .u32 p_d_model").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .reg .u32 %r_tid, %r_bid, %r_d, %r_tok, %r_c;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_dout, %rd_tok, %rd_demb, %rd_db, %rd_tmp, %rd_src, %rd_dst, %rd_off;"
    )
    .unwrap();
    writeln!(out, "    .reg .f32 %f0;").unwrap();
    writeln!(out, "    .reg .pred %p0;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dout, [p_d_out];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tok, [p_tok];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_demb, [p_d_emb];").unwrap();
    writeln!(out, "    ld.param.u32 %r_d, [p_d_model];").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp, %rd_tok, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.u32 %r_tok, [%rd_tmp];").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_db, %r_d, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_bid;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_tmp, %rd_db;").unwrap();
    writeln!(out, "    add.u64 %rd_dout, %rd_dout, %rd_off;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_tok;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_tmp, %rd_db;").unwrap();
    writeln!(out, "    add.u64 %rd_demb, %rd_demb, %rd_off;").unwrap();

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
        if num_tokens == 0 || d_model == 0 {
            return Ok(());
        }
        let mut p_dout = arena.device_ptr(d_out)?;
        let mut p_tok = arena.device_ptr(tokens)?;
        let mut p_demb = arena.device_ptr(d_emb)?;
        let mut d = d_model;

        let mut params: [*mut c_void; 4] = [
            &mut p_dout as *mut u64 as *mut c_void,
            &mut p_tok as *mut u64 as *mut c_void,
            &mut p_demb as *mut u64 as *mut c_void,
            &mut d as *mut u32 as *mut c_void,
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
// 4. RmsNormBwdKernel
// ============================================================================

/// Emit PTX for [`RmsNormBwdKernel`]:
/// - `dot_row = sum_d(d_y[t, d] * gamma[d] * x[t, d])`
/// - `d_x[t, d] = (+=) inv_rms[t] * (d_y[t, d] * gamma[d] - x[t, d] * (inv_rms[t]^2 / D) * dot_row)`
/// - `d_gamma[d] += d_y[t, d] * x[t, d] * inv_rms[t]` via `red.global.add.f32`.
pub fn emit_rmsnorm_bwd_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(6144);
    emit_ptx_header(&mut out, target);
    writeln!(out, ".visible .entry {RMS_BWD_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_x,").unwrap();
    writeln!(out, "    .param .u64 p_gamma,").unwrap();
    writeln!(out, "    .param .u64 p_inv_rms,").unwrap();
    writeln!(out, "    .param .u64 p_dy,").unwrap();
    writeln!(out, "    .param .u64 p_dx,").unwrap();
    writeln!(out, "    .param .u64 p_dgamma,").unwrap();
    writeln!(out, "    .param .u32 p_d_model,").unwrap();
    writeln!(out, "    .param .f32 p_inv_d,").unwrap();
    writeln!(out, "    .param .u32 p_accum_dx,").unwrap();
    writeln!(out, "    .param .u32 p_use_v4").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[32];").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_lane, %r_warp, %r_shfl, %r_smem, %r_soff, %r_d, %r_d4, %r_c, %r_acc, %r_v4;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_x, %rd_g, %rd_dy, %rd_dx, %rd_dg, %rd_inv, %rd_off, %rd_tmp, %rd_a;"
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

    writeln!(out, "    ld.param.u64 %rd_x, [p_x];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_g, [p_gamma];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_inv, [p_inv_rms];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dy, [p_dy];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dx, [p_dx];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dg, [p_dgamma];").unwrap();
    writeln!(out, "    ld.param.u32 %r_d, [p_d_model];").unwrap();
    writeln!(out, "    ld.param.u32 %r_acc, [p_accum_dx];").unwrap();
    writeln!(out, "    ld.param.u32 %r_v4, [p_use_v4];").unwrap();
    writeln!(out, "    setp.ne.u32 %p_acc, %r_acc, 0;").unwrap();

    // Row base pointers (64-bit safe)
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_d, 4;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_bid;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_off, %rd_tmp;").unwrap();
    writeln!(out, "    add.u64 %rd_x, %rd_x, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_dy, %rd_dy, %rd_off;").unwrap();
    writeln!(out, "    add.u64 %rd_dx, %rd_dx, %rd_off;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_off, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_inv, %rd_inv, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_inv, [%rd_inv];").unwrap();

    writeln!(out, "    mov.f32 %f_dot, 0f00000000;").unwrap();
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
    writeln!(out, "    add.u64 %rd_a, %rd_dy, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_g, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_dg, %rd_off;").unwrap();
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

    writeln!(out, "FAST_REDUCE:").unwrap();
    emit_cta_sum_broadcast(&mut out, "%f_dot", "RBF");
    // coeff = -(inv_rms^2 * inv_d * dot_row)
    writeln!(out, "    ld.param.f32 %f_t, [p_inv_d];").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_inv, %f_inv;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_coeff, %f_t;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_coeff, %f_coeff, %f_dot;").unwrap();
    writeln!(out, "    neg.f32 %f_coeff, %f_coeff;").unwrap();

    writeln!(out, "    setp.ge.u32 %p0, %r_tid, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    for i in 0..4 {
        writeln!(out, "    fma.rn.f32 %fd{i}, %fx{i}, %f_coeff, %fd{i};").unwrap();
        writeln!(out, "    mul.rn.f32 %fd{i}, %fd{i}, %f_inv;").unwrap();
    }
    writeln!(out, "    mul.wide.u32 %rd_off, %r_tid, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_dx, %rd_off;").unwrap();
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
    writeln!(out, "    bra DONE;").unwrap();

    // ---- Streaming V4 Path (D > 1024, D % 4 == 0) ----
    writeln!(out, "STREAM_V4:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "BSV4_P1:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d4;").unwrap();
    writeln!(out, "    @%p0 bra BSV4_RED;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_x, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_dy, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_g, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_dg, %rd_off;").unwrap();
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
    writeln!(out, "    add.u64 %rd_a, %rd_x, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_dy, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_g, %rd_off;").unwrap();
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
    writeln!(out, "    add.u64 %rd_a, %rd_dx, %rd_off;").unwrap();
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

    // ---- Scalar Fallback ----
    writeln!(out, "SCALAR_PATH:").unwrap();
    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "BSC_P1:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra BSC_RED;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_x, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fx0, [%rd_a];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_dy, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fd0, [%rd_a];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_g, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_a];").unwrap();
    writeln!(out, "    mul.rn.f32 %f_t, %fd0, %fx0;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_t, %f_t, %f_inv;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_dg, %rd_off;").unwrap();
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
    writeln!(out, "    add.u64 %rd_a, %rd_x, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fx0, [%rd_a];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_dy, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fd0, [%rd_a];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_g, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fg0, [%rd_a];").unwrap();
    writeln!(out, "    mul.rn.f32 %fd0, %fd0, %fg0;").unwrap();
    writeln!(out, "    fma.rn.f32 %fd0, %fx0, %f_coeff, %fd0;").unwrap();
    writeln!(out, "    mul.rn.f32 %fd0, %fd0, %f_inv;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_dx, %rd_off;").unwrap();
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

/// Compiled `RmsNormBwdKernel` computing `d_x` (overwrite or accumulate) and `d_gamma` in 1 pass.
#[derive(Debug, Clone)]
pub struct RmsNormBwdKernel {
    kernel: PtxKernel,
    target: TargetArch,
}

impl RmsNormBwdKernel {
    pub const SMEM_BYTES: u32 = 32;

    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_rmsnorm_bwd_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(RMS_BWD_NAME)?;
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
        let mut d = d_model;
        let mut inv_d = 1.0f32 / (d_model as f32);
        let mut acc: u32 = u32::from(accumulate_dx);
        let mut use_v4: u32 =
            u32::from(d_model.is_multiple_of(4) && ((p_x | p_g | p_dy | p_dx | p_dg) & 0xF) == 0);

        let mut params: [*mut c_void; 10] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_inv as *mut u64 as *mut c_void,
            &mut p_dy as *mut u64 as *mut c_void,
            &mut p_dx as *mut u64 as *mut c_void,
            &mut p_dg as *mut u64 as *mut c_void,
            &mut d as *mut u32 as *mut c_void,
            &mut inv_d as *mut f32 as *mut c_void,
            &mut acc as *mut u32 as *mut c_void,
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
        writeln!(out, "    div.rn.f32 %ft, 0f3F800000, %ft;").unwrap();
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
    writeln!(out, "    div.rn.f32 %ft, 0f3F800000, %ft;").unwrap();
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
        writeln!(out, "    div.rn.f32 %fsig, 0f3F800000, %fsig;").unwrap();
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
    writeln!(out, "    div.rn.f32 %fsig, 0f3F800000, %fsig;").unwrap();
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
    for i in 0..4 {
        emit_online_merge(&mut out, "%f_m", "%f_l", &format!("%fv{i}"), "0f3F800000");
    }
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

    // Pass 2: In-place d_logits = exp(logit - m) * (inv_total / l) - (inv_total if col == tgt)
    writeln!(out, "PASS2:").unwrap();
    writeln!(out, "    div.rn.f32 %f_scale, %f_inv_tot, %f_l;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_use_v4, 0;").unwrap();
    writeln!(out, "    @%p0 bra P2_SCALAR;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "P2_V4_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_v4;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 16;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_row, %rd_off;").unwrap();
    writeln!(
        out,
        "    ld.global.v4.f32 {{%fv0, %fv1, %fv2, %fv3}}, [%rd_a];"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_col, %r_c, 2;").unwrap();
    for i in 0..4 {
        if i > 0 {
            writeln!(out, "    add.u32 %r_col, %r_col, 1;").unwrap();
        }
        writeln!(out, "    sub.rn.f32 %f_diff, %fv{i}, %f_m;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_diff, %f_diff, 0f3FB8AA3B;").unwrap();
        writeln!(out, "    ex2.approx.f32 %f_sc, %f_diff;").unwrap();
        writeln!(out, "    mul.rn.f32 %fv{i}, %f_sc, %f_scale;").unwrap();
        writeln!(out, "    setp.eq.u32 %p0, %r_col, %r_tgt;").unwrap();
        writeln!(out, "    sub.rn.f32 %f_sub, %fv{i}, %f_inv_tot;").unwrap();
        writeln!(out, "    selp.f32 %fv{i}, %f_sub, %fv{i}, %p0;").unwrap();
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
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_c, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_row, %rd_off;").unwrap();
    writeln!(out, "    ld.global.f32 %fv0, [%rd_a];").unwrap();
    writeln!(out, "    sub.rn.f32 %f_diff, %fv0, %f_m;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_diff, %f_diff, 0f3FB8AA3B;").unwrap();
    writeln!(out, "    ex2.approx.f32 %f_sc, %f_diff;").unwrap();
    writeln!(out, "    mul.rn.f32 %fv0, %f_sc, %f_scale;").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_c, %r_tgt;").unwrap();
    writeln!(out, "    sub.rn.f32 %f_sub, %fv0, %f_inv_tot;").unwrap();
    writeln!(out, "    selp.f32 %fv0, %f_sub, %fv0, %p0;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_a], %fv0;").unwrap();
    writeln!(out, "    add.u32 %r_c, %r_c, {TRANSFORMER_HELPER_THREADS};").unwrap();
    writeln!(out, "    bra P2_S_LOOP;").unwrap();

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
    pub checkpoint_layers: bool,
    pub lm_head_chunk_tokens: usize,
    pub num_slots: usize,
    pub arch: TargetArch,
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
            lm_head_chunk_tokens: 1024,
            num_slots: 1,
            arch,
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
        if self.head_dim != 64 && self.head_dim != 128 {
            return Err(CodegenError::InvalidConfig(format!(
                "FlashAttention requires head_dim 64 or 128, got {}",
                self.head_dim
            )));
        }
        if self.d_model != self.n_heads * self.head_dim {
            return Err(CodegenError::InvalidConfig(format!(
                "d_model ({}) must equal n_heads ({}) * head_dim ({})",
                self.d_model, self.n_heads, self.head_dim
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
        Ok(())
    }

    #[inline]
    pub const fn d_kv(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Fused QKV output feature width `D_q + 2 * D_kv`.
    #[inline]
    pub const fn d_qkv(&self) -> usize {
        self.d_model + 2 * self.d_kv()
    }

    #[inline]
    pub const fn num_tokens(&self) -> usize {
        self.batch_size * self.seq_len
    }

    /// Returns `(total_params, q4_params, f32_params)`.
    pub fn param_count(&self) -> (usize, usize, usize) {
        let d_kv = self.d_kv();
        let per_layer_q4 = 2 * self.d_model * self.d_model
            + 2 * d_kv * self.d_model
            + 3 * self.d_ffn * self.d_model;
        let q4_params = self.n_layers * per_layer_q4 + self.vocab_size * self.d_model;
        let f32_params = self.vocab_size * self.d_model + (2 * self.n_layers + 1) * self.d_model;
        (q4_params + f32_params, q4_params, f32_params)
    }

    /// Exact forward + backward mathematical model FLOPs per training step:
    /// `6 * T * q4_params` for all linear projections (`fwd + dX + dW`) plus causal FlashAttention
    /// FLOPs `n_layers * B * H_q * N^2 * D * (2 fwd + 5 bwd)`.
    pub fn estimated_flops_per_step(&self) -> f64 {
        let (_, q4_params, _) = self.param_count();
        let t = self.num_tokens() as f64;
        let gemm_flops = 6.0 * t * (q4_params as f64);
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
struct ParamBuffers {
    w: BufferSlice,
    grad: BufferSlice,
    m: BufferSlice,
    v: BufferSlice,
    numel: usize,
}

#[derive(Debug, Clone, Copy)]
struct LayerParams {
    gamma1: ParamBuffers,
    /// Fused QKV weight `[D_q + 2*D_kv, D]` (rows: `[W_q; W_k; W_v]`).
    w_qkv: ParamBuffers,
    w_o: ParamBuffers,
    gamma2: ParamBuffers,
    /// Fused Gate+Up weight `[2*F, D]` (rows: `[W_gate; W_up]`).
    w_gate_up: ParamBuffers,
    w_down: ParamBuffers,
}

#[derive(Debug, Clone, Copy)]
struct LayerWorkBuffers {
    inv_rms1: BufferSlice,
    /// Packed QKV activations `[T, D_q + 2*D_kv]`.
    qkv: BufferSlice,
    attn_o: BufferSlice,
    attn_lse: BufferSlice,
    x_mid: BufferSlice,
    inv_rms2: BufferSlice,
    /// Interleaved-row Gate+Up activations `[T, 2*F]`.
    gate_up: BufferSlice,
}

/// Relative byte ranges inside a single Region 2 saved-activation slot.
#[derive(Debug, Clone)]
struct SlotOffsets {
    token_ids: (usize, usize),
    target_ids: (usize, usize),
    layer_x_in: Vec<(usize, usize)>,
    layer_work: Option<Vec<LayerWorkOffsets>>,
    x_final_in: (usize, usize),
    inv_rms_final: (usize, usize),
}

#[derive(Debug, Clone, Copy)]
struct LayerWorkOffsets {
    inv_rms1: (usize, usize),
    qkv: (usize, usize),
    attn_o: (usize, usize),
    attn_lse: (usize, usize),
    x_mid: (usize, usize),
    inv_rms2: (usize, usize),
    gate_up: (usize, usize),
}

impl LayerWorkOffsets {
    fn plan(p: &mut BumpPlanner, cfg: &Transformer4BitConfig) -> Self {
        let t = cfg.num_tokens();
        let td = t * cfg.d_model * 4;
        let tqkv = t * cfg.d_qkv() * 4;
        let t2f = t * (2 * cfg.d_ffn) * 4;
        let t_f32 = t * 4;
        let lse_b = flash_attn_lse_bytes(
            cfg.batch_size as u32,
            cfg.n_heads as u32,
            cfg.seq_len as u32,
        );
        Self {
            inv_rms1: p.alloc(t_f32),
            qkv: p.alloc(tqkv),
            attn_o: p.alloc(td),
            attn_lse: p.alloc(lse_b),
            x_mid: p.alloc(td),
            inv_rms2: p.alloc(t_f32),
            gate_up: p.alloc(t2f),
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
            qkv: sub(self.qkv)?,
            attn_o: sub(self.attn_o)?,
            attn_lse: sub(self.attn_lse)?,
            x_mid: sub(self.x_mid)?,
            inv_rms2: sub(self.inv_rms2)?,
            gate_up: sub(self.gate_up)?,
        })
    }

    fn resolve_transient(&self, arena: &ThreeRegionArena) -> Result<LayerWorkBuffers> {
        let sub = |r: (usize, usize)| -> Result<BufferSlice> {
            Ok(arena.layout().transient_subslice(r.0, r.1)?)
        };
        Ok(LayerWorkBuffers {
            inv_rms1: sub(self.inv_rms1)?,
            qkv: sub(self.qkv)?,
            attn_o: sub(self.attn_o)?,
            attn_lse: sub(self.attn_lse)?,
            x_mid: sub(self.x_mid)?,
            inv_rms2: sub(self.inv_rms2)?,
            gate_up: sub(self.gate_up)?,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct TransientBuffers {
    x_norm: BufferSlice,
    d_x: BufferSlice,
    d_branch: BufferSlice,
    /// Packed `[dQ | dK | dV]` gradient buffer `[T, D_q + 2*D_kv]`.
    dqkv: BufferSlice,
    d_vec: BufferSlice,
    swiglu: BufferSlice,
    /// Interleaved-row `[dGate | dUp]` gradient buffer `[T, 2*F]`.
    d_gate_up: BufferSlice,
    logits: BufferSlice,
    dw_lm_chunk: Option<BufferSlice>,
    loss_scalar: BufferSlice,
    ckpt_work: Option<LayerWorkBuffers>,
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
            segments: Vec::with_capacity(256),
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
// Transformer4BitEngine
// ============================================================================

/// Complete zero-allocation 4-bit Transformer training engine backed by a single upfront
/// [`ThreeRegionArena`].
pub struct Transformer4BitEngine {
    cfg: Transformer4BitConfig,
    arena: ThreeRegionArena,
    vram_stats: TransformerVramStats,

    // Region 1 parameter descriptors
    w_emb: ParamBuffers,
    layers: Vec<LayerParams>,
    gamma_final: ParamBuffers,
    w_lm: ParamBuffers,

    // Region 2 slot offsets & Region 3 transient slices
    slot_offsets: SlotOffsets,
    tmp: TransientBuffers,

    // Compiled kernels
    gemm_q4_nt: GemmQ4Kernel,
    gemm_q4_nn: GemmQ4Kernel,
    gemm_f32_tn: GemmF32Kernel,
    flash_fwd: FlashAttnFwdKernel,
    flash_bwd: FlashAttnBwdKernel,
    adamw_f32: AdamWF32Kernel,
    adamw_q4: AdamWQ4StochasticKernel,
    emb_fwd: EmbeddingFwdKernel,
    emb_bwd: EmbeddingBwdKernel,
    rmsnorm_fwd: RmsNormFwdInvKernel,
    rmsnorm_bwd: RmsNormBwdKernel,
    swiglu_fwd: SwiGluFwdKernel,
    swiglu_bwd: SwiGluBwdKernel,
    add_inplace: AddInplaceKernel,
    sparse_ce: SparseCrossEntropyFwdBwdKernel,
}

impl Transformer4BitEngine {
    /// Compiles all PTX kernels, allocates a single upfront [`ThreeRegionArena`], initializes
    /// deterministic Q4 & FP32 weights, and zeroes all gradient accumulators and optimizer states.
    pub fn new(ctx: &DeviceContext, cfg: Transformer4BitConfig) -> Result<Self> {
        cfg.validate()?;

        // 1. Compile all kernels upfront
        let gemm_q4_nt = GemmQ4Kernel::compile(
            ctx,
            GemmQ4Config::baseline(cfg.q4_group_size as u32, true, EpilogueKind::None, cfg.arch),
        )?;
        let gemm_q4_nn = GemmQ4Kernel::compile(
            ctx,
            GemmQ4Config::baseline(
                cfg.q4_group_size as u32,
                false,
                EpilogueKind::None,
                cfg.arch,
            ),
        )?;
        let gemm_f32_tn = GemmF32Kernel::compile(
            ctx,
            GemmF32Config::baseline(true, false, EpilogueKind::None, cfg.arch),
        )?;
        let flash_cfg = FlashAttnConfig {
            head_dim: cfg.head_dim as u32,
            causal: true,
            apply_rope: true,
            layout: FlashAttnLayout::Bnhd,
            arch: cfg.arch,
        };
        let flash_fwd = FlashAttnFwdKernel::compile(ctx, flash_cfg)?;
        let flash_bwd = FlashAttnBwdKernel::compile(ctx, flash_cfg)?;
        let adamw_f32 = AdamWF32Kernel::compile(ctx, cfg.arch)?;
        let adamw_q4 = AdamWQ4StochasticKernel::compile(
            ctx,
            AdamWQ4Config {
                group_size: cfg.q4_group_size,
                arch: cfg.arch,
            },
        )?;
        let emb_fwd = EmbeddingFwdKernel::compile(ctx, cfg.arch)?;
        let emb_bwd = EmbeddingBwdKernel::compile(ctx, cfg.arch)?;
        let rmsnorm_fwd = RmsNormFwdInvKernel::compile(ctx, cfg.arch)?;
        let rmsnorm_bwd = RmsNormBwdKernel::compile(ctx, cfg.arch)?;
        let swiglu_fwd = SwiGluFwdKernel::compile(ctx, cfg.arch)?;
        let swiglu_bwd = SwiGluBwdKernel::compile(ctx, cfg.arch)?;
        let add_inplace = AddInplaceKernel::compile(ctx, cfg.arch)?;
        let sparse_ce = SparseCrossEntropyFwdBwdKernel::compile(ctx, cfg.arch)?;

        // 2. Plan Region 1 (Weights -> Grads -> Optimizer m & v)
        let mut r1_weights = BumpPlanner::new();
        let d = cfg.d_model;
        let d_qkv = cfg.d_qkv();
        let f = cfg.d_ffn;
        let two_f = 2 * f;
        let v = cfg.vocab_size;
        let gs = cfg.q4_group_size;

        let q4_bytes = |numel: usize| -> Result<usize> { Ok(q4_layout(numel, gs)?.total_bytes) };
        let f32_bytes = |numel: usize| -> usize { numel * 4 };

        // Weight ranges
        let w_emb_r = r1_weights.alloc(f32_bytes(v * d));
        let mut layer_w_r = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layer_w_r.push((
                r1_weights.alloc(f32_bytes(d)),
                r1_weights.alloc(q4_bytes(d_qkv * d)?),
                r1_weights.alloc(q4_bytes(d * d)?),
                r1_weights.alloc(f32_bytes(d)),
                r1_weights.alloc(q4_bytes(two_f * d)?),
                r1_weights.alloc(q4_bytes(d * f)?),
            ));
        }
        let gamma_final_w_r = r1_weights.alloc(f32_bytes(d));
        let w_lm_w_r = r1_weights.alloc(q4_bytes(v * d)?);
        let region1_weights_bytes = r1_weights.total_aligned();

        // Grad ranges
        let mut r1_grad = BumpPlanner {
            cursor: region1_weights_bytes,
        };
        let g_emb_r = r1_grad.alloc(f32_bytes(v * d));
        let mut layer_g_r = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layer_g_r.push((
                r1_grad.alloc(f32_bytes(d)),
                r1_grad.alloc(f32_bytes(d_qkv * d)),
                r1_grad.alloc(f32_bytes(d * d)),
                r1_grad.alloc(f32_bytes(d)),
                r1_grad.alloc(f32_bytes(two_f * d)),
                r1_grad.alloc(f32_bytes(d * f)),
            ));
        }
        let gamma_final_g_r = r1_grad.alloc(f32_bytes(d));
        let w_lm_g_r = r1_grad.alloc(f32_bytes(v * d));
        let region1_grad_end = r1_grad.total_aligned();
        let region1_grad_bytes = region1_grad_end - region1_weights_bytes;

        // Optimizer m & v ranges
        let mut r1_opt = BumpPlanner {
            cursor: region1_grad_end,
        };
        let alloc_mv = |p: &mut BumpPlanner, numel: usize| -> ((usize, usize), (usize, usize)) {
            let m = p.alloc(f32_bytes(numel));
            let vv = p.alloc(f32_bytes(numel));
            (m, vv)
        };
        let mv_emb_r = alloc_mv(&mut r1_opt, v * d);
        let mut layer_mv_r = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layer_mv_r.push((
                alloc_mv(&mut r1_opt, d),
                alloc_mv(&mut r1_opt, d_qkv * d),
                alloc_mv(&mut r1_opt, d * d),
                alloc_mv(&mut r1_opt, d),
                alloc_mv(&mut r1_opt, two_f * d),
                alloc_mv(&mut r1_opt, d * f),
            ));
        }
        let mv_gamma_final_r = alloc_mv(&mut r1_opt, d);
        let mv_w_lm_r = alloc_mv(&mut r1_opt, v * d);
        let region1_total_bytes = r1_opt.total_aligned();
        let region1_opt_bytes = region1_total_bytes - region1_grad_end;

        // 3. Plan Region 2 (Saved Activations per slot)
        let t = cfg.num_tokens();
        let mut r2 = BumpPlanner::new();
        let token_ids_r = r2.alloc(t * 4);
        let target_ids_r = r2.alloc(t * 4);
        let mut layer_x_in_r = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layer_x_in_r.push(r2.alloc(t * d * 4));
        }
        let layer_work_r = if cfg.checkpoint_layers {
            None
        } else {
            let mut lw = Vec::with_capacity(cfg.n_layers);
            for _ in 0..cfg.n_layers {
                lw.push(LayerWorkOffsets::plan(&mut r2, &cfg));
            }
            Some(lw)
        };
        let x_final_in_r = r2.alloc(t * d * 4);
        let inv_rms_final_r = r2.alloc(t * 4);
        let slot_bytes = r2.total_aligned();
        let slot_offsets = SlotOffsets {
            token_ids: token_ids_r,
            target_ids: target_ids_r,
            layer_x_in: layer_x_in_r,
            layer_work: layer_work_r,
            x_final_in: x_final_in_r,
            inv_rms_final: inv_rms_final_r,
        };

        // 4. Plan Region 3 (Transient Scratchpad)
        let mut r3 = BumpPlanner::new();
        let x_norm_r = r3.alloc(t * d * 4);
        let d_x_r = r3.alloc(t * d * 4);
        let d_branch_r = r3.alloc(t * d * 4);
        let dqkv_r = r3.alloc(t * d_qkv * 4);
        let d_vec_r = r3.alloc(flash_attn_workspace_bytes(
            cfg.batch_size as u32,
            cfg.n_heads as u32,
            cfg.seq_len as u32,
        ));
        let swiglu_r = r3.alloc(t * f * 4);
        let d_gate_up_r = r3.alloc(t * two_f * 4);
        let chunk_t = cfg.lm_head_chunk_tokens.min(t).max(1);
        let logits_r = r3.alloc(chunk_t * v * 4);
        let dw_lm_chunk_r = if t > chunk_t {
            Some(r3.alloc(v * d * 4))
        } else {
            None
        };
        let loss_scalar_r = r3.alloc(4);
        let ckpt_work_r = if cfg.checkpoint_layers {
            Some(LayerWorkOffsets::plan(&mut r3, &cfg))
        } else {
            None
        };
        let region3_transient_bytes = r3.total_aligned();

        // 5. Single upfront ThreeRegionArena allocation!
        let spec = ThreeRegionSpec::new(
            region1_total_bytes,
            slot_bytes,
            cfg.num_slots,
            region3_transient_bytes,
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

        // 6. Resolve Region 1 slices
        let mk_param = |w: (usize, usize),
                        g: (usize, usize),
                        mv: ((usize, usize), (usize, usize)),
                        numel: usize|
         -> Result<ParamBuffers> {
            Ok(ParamBuffers {
                w: arena.layout().weight_subslice(w.0, w.1)?,
                grad: arena.layout().weight_subslice(g.0, g.1)?,
                m: arena.layout().weight_subslice(mv.0 .0, mv.0 .1)?,
                v: arena.layout().weight_subslice(mv.1 .0, mv.1 .1)?,
                numel,
            })
        };

        let w_emb = mk_param(w_emb_r, g_emb_r, mv_emb_r, v * d)?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let lw = layer_w_r[l];
            let lg = layer_g_r[l];
            let lmv = layer_mv_r[l];
            layers.push(LayerParams {
                gamma1: mk_param(lw.0, lg.0, lmv.0, d)?,
                w_qkv: mk_param(lw.1, lg.1, lmv.1, d_qkv * d)?,
                w_o: mk_param(lw.2, lg.2, lmv.2, d * d)?,
                gamma2: mk_param(lw.3, lg.3, lmv.3, d)?,
                w_gate_up: mk_param(lw.4, lg.4, lmv.4, two_f * d)?,
                w_down: mk_param(lw.5, lg.5, lmv.5, d * f)?,
            });
        }
        let gamma_final = mk_param(gamma_final_w_r, gamma_final_g_r, mv_gamma_final_r, d)?;
        let w_lm = mk_param(w_lm_w_r, w_lm_g_r, mv_w_lm_r, v * d)?;

        // 7. Resolve Region 3 transient slices
        let tsub = |r: (usize, usize)| -> Result<BufferSlice> {
            Ok(arena.layout().transient_subslice(r.0, r.1)?)
        };
        let tmp = TransientBuffers {
            x_norm: tsub(x_norm_r)?,
            d_x: tsub(d_x_r)?,
            d_branch: tsub(d_branch_r)?,
            dqkv: tsub(dqkv_r)?,
            d_vec: tsub(d_vec_r)?,
            swiglu: tsub(swiglu_r)?,
            d_gate_up: tsub(d_gate_up_r)?,
            logits: tsub(logits_r)?,
            dw_lm_chunk: match dw_lm_chunk_r {
                Some(r) => Some(tsub(r)?),
                None => None,
            },
            loss_scalar: tsub(loss_scalar_r)?,
            ckpt_work: match ckpt_work_r {
                Some(ref r) => Some(r.resolve_transient(&arena)?),
                None => None,
            },
        };

        let engine = Self {
            cfg,
            arena,
            vram_stats,
            w_emb,
            layers,
            gamma_final,
            w_lm,
            slot_offsets,
            tmp,
            gemm_q4_nt,
            gemm_q4_nn,
            gemm_f32_tn,
            flash_fwd,
            flash_bwd,
            adamw_f32,
            adamw_q4,
            emb_fwd,
            emb_bwd,
            rmsnorm_fwd,
            rmsnorm_bwd,
            swiglu_fwd,
            swiglu_bwd,
            add_inplace,
            sparse_ce,
        };

        engine.init_weights_and_zero_state(ctx)?;
        Ok(engine)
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
        let f = self.cfg.d_ffn;
        let resid_scale = 1.0 / ((2.0 * self.cfg.n_layers as f32).sqrt());
        let bound_d = (1.0 / (d as f32).sqrt()).min(0.08);
        let bound_f = (1.0 / (f as f32).sqrt()).min(0.08);
        let gs = self.cfg.q4_group_size;

        let upload_f32 = |dst: BufferSlice, data: &[f32]| -> Result<()> {
            unsafe { a.copy_htod_async(dst, f32_as_bytes(data), stream)? };
            stream.synchronize()?;
            Ok(())
        };
        let upload_q4 = |dst: BufferSlice, data: &[f32]| -> Result<()> {
            let bytes = quantize_q4_host(data, gs)?;
            unsafe { a.copy_htod_async(dst, &bytes, stream)? };
            stream.synchronize()?;
            Ok(())
        };

        let emb_vals = rng.fill_vec(self.w_emb.numel, 0.05);
        upload_f32(self.w_emb.w, &emb_vals)?;

        let ones_d = vec![1.0f32; d];
        for lp in &self.layers {
            upload_f32(lp.gamma1.w, &ones_d)?;
            upload_q4(lp.w_qkv.w, &rng.fill_vec(lp.w_qkv.numel, bound_d))?;
            upload_q4(lp.w_o.w, &rng.fill_vec(lp.w_o.numel, bound_d * resid_scale))?;
            upload_f32(lp.gamma2.w, &ones_d)?;
            upload_q4(lp.w_gate_up.w, &rng.fill_vec(lp.w_gate_up.numel, bound_d))?;
            upload_q4(
                lp.w_down.w,
                &rng.fill_vec(lp.w_down.numel, bound_f * resid_scale),
            )?;
        }
        upload_f32(self.gamma_final.w, &ones_d)?;
        upload_q4(self.w_lm.w, &rng.fill_vec(self.w_lm.numel, bound_d))?;

        Ok(())
    }

    #[inline]
    pub fn config(&self) -> Transformer4BitConfig {
        self.cfg
    }

    #[inline]
    pub fn vram_stats(&self) -> TransformerVramStats {
        self.vram_stats
    }

    #[inline]
    pub fn arena(&self) -> &ThreeRegionArena {
        &self.arena
    }

    /// Returns JIT & occupancy resource statistics for all compiled kernels in this engine.
    pub fn jit_kernel_stats(&self) -> Vec<TransformerKernelStat> {
        let mut stats = Vec::with_capacity(16);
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
        push(
            EMB_BWD_NAME,
            self.emb_bwd.jit_stats(),
            self.emb_bwd.occupancy(),
            TRANSFORMER_HELPER_THREADS,
            0,
        );
        push(
            RMS_FWD_NAME,
            self.rmsnorm_fwd.jit_stats(),
            self.rmsnorm_fwd.occupancy(),
            TRANSFORMER_HELPER_THREADS,
            RmsNormFwdInvKernel::SMEM_BYTES,
        );
        push(
            RMS_BWD_NAME,
            self.rmsnorm_bwd.jit_stats(),
            self.rmsnorm_bwd.occupancy(),
            TRANSFORMER_HELPER_THREADS,
            RmsNormBwdKernel::SMEM_BYTES,
        );
        push(
            SWIGLU_FWD_NAME,
            self.swiglu_fwd.jit_stats(),
            self.swiglu_fwd.occupancy(),
            TRANSFORMER_HELPER_THREADS,
            0,
        );
        push(
            SWIGLU_BWD_NAME,
            self.swiglu_bwd.jit_stats(),
            self.swiglu_bwd.occupancy(),
            TRANSFORMER_HELPER_THREADS,
            0,
        );
        push(
            ADD_INPLACE_NAME,
            self.add_inplace.jit_stats(),
            self.add_inplace.occupancy(),
            TRANSFORMER_HELPER_THREADS,
            0,
        );
        push(
            SPARSE_CE_NAME,
            self.sparse_ce.jit_stats(),
            self.sparse_ce.occupancy(),
            TRANSFORMER_HELPER_THREADS,
            SparseCrossEntropyFwdBwdKernel::SMEM_BYTES,
        );
        push(
            "flash_attn_fwd",
            self.flash_fwd.jit_stats(),
            self.flash_fwd.occupancy(),
            FLASH_ATTN_THREADS,
            self.flash_fwd.smem_bytes(),
        );
        push(
            "flash_attn_bwd_pre",
            self.flash_bwd.preprocess_jit_stats(),
            occupancy_from_jit_stats(
                self.cfg.arch,
                FLASH_ATTN_THREADS,
                self.flash_bwd.preprocess_jit_stats(),
                0,
            ),
            FLASH_ATTN_THREADS,
            0,
        );
        push(
            "flash_attn_bwd",
            self.flash_bwd.jit_stats(),
            self.flash_bwd.occupancy(),
            FLASH_ATTN_THREADS,
            self.flash_bwd.smem_bytes(),
        );
        push(
            "adamw_f32",
            self.adamw_f32.jit_stats(),
            self.adamw_f32.occupancy(),
            OPTIMIZER_THREADS,
            0,
        );
        push(
            "adamw_q4_stochastic",
            self.adamw_q4.jit_stats(),
            self.adamw_q4.occupancy(),
            OPTIMIZER_THREADS,
            0,
        );
        push(
            "gemm_q4_nt",
            self.gemm_q4_nt.jit_stats(),
            self.gemm_q4_nt.occupancy(),
            self.gemm_q4_nt.config().num_threads(),
            self.gemm_q4_nt.config().smem_bytes(),
        );
        push(
            "gemm_q4_nn",
            self.gemm_q4_nn.jit_stats(),
            self.gemm_q4_nn.occupancy(),
            self.gemm_q4_nn.config().num_threads(),
            self.gemm_q4_nn.config().smem_bytes(),
        );
        push(
            "gemm_f32_tn",
            self.gemm_f32_tn.jit_stats(),
            self.gemm_f32_tn.occupancy(),
            self.gemm_f32_tn.config().num_threads(),
            self.gemm_f32_tn.config().smem_bytes(),
        );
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

    fn resolve_layer_work(&self, slot_idx: usize, layer_idx: usize) -> Result<LayerWorkBuffers> {
        if let Some(ref lw) = self.slot_offsets.layer_work {
            lw[layer_idx].resolve_slot(&self.arena, slot_idx)
        } else {
            Ok(self
                .tmp
                .ckpt_work
                .expect("ckpt_work allocated when checkpoint_layers=true"))
        }
    }

    fn resolve_layer_x_in(&self, slot_idx: usize, layer_idx: usize) -> Result<BufferSlice> {
        let r = self.slot_offsets.layer_x_in[layer_idx];
        Ok(self.arena.layout().slot_subslice(slot_idx, r.0, r.1)?)
    }

    /// Run forward steps `1..=11` (and optionally `12..=13` into `x_next` when `x_next.is_some()`).
    #[allow(clippy::too_many_arguments)]
    fn forward_layer(
        &self,
        stream: &GpuStream,
        layer_idx: usize,
        x_in: BufferSlice,
        x_next: Option<BufferSlice>,
        work: LayerWorkBuffers,
        mut prof: Option<&mut StepProfiler<'_>>,
    ) -> Result<()> {
        let a = self.arena.arena();
        let lp = &self.layers[layer_idx];
        let t = self.cfg.num_tokens() as u32;
        let d = self.cfg.d_model as u32;
        let d_qkv = self.cfg.d_qkv() as u32;
        let f = self.cfg.d_ffn as u32;
        let two_f = 2 * f;
        let td = t * d;

        // 1. RMSNorm 1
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
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::NormsSwiglu)?;
        }

        // 2. Fused QKV projection (single wide Q4 NT GEMM -> [T, D_q + 2*D_kv])
        self.gemm_q4_nt.launch(
            a,
            stream,
            &GemmQ4LaunchArgs::gemm_2d(self.tmp.x_norm, lp.w_qkv.w, work.qkv, None, t, d_qkv, d),
        )?;
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::FwdGemm)?;
        }

        // 3. Causal RoPE FlashAttention-2 Forward (zero-copy strided packed QKV Bnhd)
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
        self.flash_fwd
            .launch_with_strides(a, stream, &attn_args, Some(qkv_strides))?;
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::FwdAttn)?;
        }

        // 4. O projection (Q4 NT) -> work.x_mid
        self.gemm_q4_nt.launch(
            a,
            stream,
            &GemmQ4LaunchArgs::gemm_2d(work.attn_o, lp.w_o.w, work.x_mid, None, t, d, d),
        )?;
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::FwdGemm)?;
        }

        // 5. Residual 1 + 6. RMSNorm 2
        self.add_inplace.launch(a, stream, work.x_mid, x_in, td)?;
        self.rmsnorm_fwd.launch(
            a,
            stream,
            work.x_mid,
            lp.gamma2.w,
            self.tmp.x_norm,
            work.inv_rms2,
            t,
            d,
            self.cfg.rms_eps,
        )?;
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::NormsSwiglu)?;
        }

        // 7. Fused Gate+Up projection (single wide Q4 NT GEMM -> [T, 2*F])
        self.gemm_q4_nt.launch(
            a,
            stream,
            &GemmQ4LaunchArgs::gemm_2d(
                self.tmp.x_norm,
                lp.w_gate_up.w,
                work.gate_up,
                None,
                t,
                two_f,
                d,
            ),
        )?;
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::FwdGemm)?;
        }

        // 8. Fused SwiGLU Forward on interleaved-row [T, 2*F] -> [T, F]
        self.swiglu_fwd
            .launch(a, stream, work.gate_up, self.tmp.swiglu, t, f)?;
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::NormsSwiglu)?;
        }

        // 9-10. Down projection + Residual 2 (skipped during checkpointed recompute!)
        if let Some(x_out) = x_next {
            self.gemm_q4_nt.launch(
                a,
                stream,
                &GemmQ4LaunchArgs::gemm_2d(self.tmp.swiglu, lp.w_down.w, x_out, None, t, d, f),
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::FwdGemm)?;
            }
            self.add_inplace.launch(a, stream, x_out, work.x_mid, td)?;
            if let Some(p) = prof {
                p.mark(ProfBucket::NormsSwiglu)?;
            }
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

        let t = self.cfg.num_tokens();
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;

        let x0 = self.resolve_layer_x_in(slot_idx, 0)?;
        self.emb_fwd
            .launch(a, stream, self.w_emb.w, tok_slice, x0, t as u32, d as u32)?;

        for l in 0..self.cfg.n_layers {
            let x_in = self.resolve_layer_x_in(slot_idx, l)?;
            let x_next = if l + 1 < self.cfg.n_layers {
                self.resolve_layer_x_in(slot_idx, l + 1)?
            } else {
                x_final_in
            };
            let work = self.resolve_layer_work(slot_idx, l)?;
            self.forward_layer(stream, l, x_in, Some(x_next), work, None)?;
        }

        self.rmsnorm_fwd.launch(
            a,
            stream,
            x_final_in,
            self.gamma_final.w,
            self.tmp.x_norm,
            inv_rms_final,
            t as u32,
            d as u32,
            self.cfg.rms_eps,
        )?;

        let chunk_t = self.cfg.lm_head_chunk_tokens.min(t).max(1);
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
            self.sparse_ce.launch(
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

    /// Runs full forward + backward pass populating all Region 1 `grad_acc` buffers (without
    /// applying optimizer updates) and returns mean cross-entropy loss.
    pub fn forward_backward(
        &mut self,
        ctx: &DeviceContext,
        token_ids: &[u32],
        target_ids: &[u32],
    ) -> Result<f32> {
        self.validate_tokens(token_ids, target_ids)?;
        let stream = ctx.compute_stream();
        let a = self.arena.arena();
        self.forward_backward_async(stream, token_ids, target_ids, None)?;
        let mut loss_bytes = [0u8; 4];
        unsafe {
            a.copy_dtoh_async(&mut loss_bytes, self.tmp.loss_scalar, stream)?;
        }
        stream.synchronize()?;
        Ok(f32::from_le_bytes(loss_bytes))
    }

    fn forward_backward_async(
        &self,
        stream: &GpuStream,
        token_ids: &[u32],
        target_ids: &[u32],
        mut prof: Option<&mut StepProfiler<'_>>,
    ) -> Result<()> {
        let a = self.arena.arena();
        let slot_idx = 0usize;
        let t = self.cfg.num_tokens();
        let d = self.cfg.d_model;
        let d_qkv = self.cfg.d_qkv();
        let f = self.cfg.d_ffn;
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

        // Zero loss scalar & atomic-accumulated gradients (w_emb, gammas)
        a.memset_zero_async(self.tmp.loss_scalar, stream)?;
        a.memset_zero_async(self.w_emb.grad, stream)?;
        a.memset_zero_async(self.gamma_final.grad, stream)?;
        for lp in &self.layers {
            a.memset_zero_async(lp.gamma1.grad, stream)?;
            a.memset_zero_async(lp.gamma2.grad, stream)?;
        }

        // H2D tokens & targets
        unsafe {
            a.copy_htod_async(tok_slice, u32_as_bytes(token_ids), stream)?;
            a.copy_htod_async(tgt_slice, u32_as_bytes(target_ids), stream)?;
        }

        // Embedding Forward -> layer 0 x_in
        let x0 = self.resolve_layer_x_in(slot_idx, 0)?;
        self.emb_fwd
            .launch(a, stream, self.w_emb.w, tok_slice, x0, t as u32, d as u32)?;
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::NormsSwiglu)?;
        }

        // Forward over layers 0..n_layers
        for l in 0..self.cfg.n_layers {
            let x_in = self.resolve_layer_x_in(slot_idx, l)?;
            let x_next = if l + 1 < self.cfg.n_layers {
                self.resolve_layer_x_in(slot_idx, l + 1)?
            } else {
                x_final_in
            };
            let work = self.resolve_layer_work(slot_idx, l)?;
            self.forward_layer(stream, l, x_in, Some(x_next), work, prof.as_deref_mut())?;
        }

        // Final RMSNorm Forward -> tmp.x_norm
        self.rmsnorm_fwd.launch(
            a,
            stream,
            x_final_in,
            self.gamma_final.w,
            self.tmp.x_norm,
            inv_rms_final,
            t as u32,
            d as u32,
            self.cfg.rms_eps,
        )?;
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::NormsSwiglu)?;
        }

        // Chunked LM Head Fwd + In-Place Sparse CE Fwd/Bwd + LM Head dX + LM Head dW
        // LM dX writes into tmp.d_branch so Final RMSNorm Bwd writes cleanly into tmp.d_x.
        let chunk_t = self.cfg.lm_head_chunk_tokens.min(t).max(1);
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
            // In-place Sparse CE Fwd + Bwd (logits_chunk becomes d_logits!)
            self.sparse_ce.launch(
                a,
                stream,
                logits_chunk,
                tgt_chunk,
                self.tmp.loss_scalar,
                cur_t as u32,
                v as u32,
                inv_total,
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::LmHeadCe)?;
            }

            // LM Head Bwd dX (Q4 NN): [cur_t, V] @ [V, D] -> [cur_t, D]
            self.gemm_q4_nn.launch(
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

            // LM Head Bwd dW (F32 TN): [cur_t, V]^T @ [cur_t, D] -> [V, D]
            if chunk_start == 0 {
                self.gemm_f32_tn.launch(
                    a,
                    stream,
                    &GemmF32LaunchArgs::gemm_2d(
                        logits_chunk,
                        x_chunk,
                        self.w_lm.grad,
                        None,
                        v as u32,
                        d as u32,
                        cur_t as u32,
                    ),
                )?;
            } else {
                let dw_tmp = self
                    .tmp
                    .dw_lm_chunk
                    .expect("dw_lm_chunk allocated when T > lm_head_chunk_tokens");
                self.gemm_f32_tn.launch(
                    a,
                    stream,
                    &GemmF32LaunchArgs::gemm_2d(
                        logits_chunk,
                        x_chunk,
                        dw_tmp,
                        None,
                        v as u32,
                        d as u32,
                        cur_t as u32,
                    ),
                )?;
                self.add_inplace
                    .launch(a, stream, self.w_lm.grad, dw_tmp, (v * d) as u32)?;
            }
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdDw)?;
            }

            chunk_start += cur_t;
        }

        // Final RMSNorm Backward: d_y = tmp.d_branch -> d_x = tmp.d_x (overwrite)
        self.rmsnorm_bwd.launch(
            a,
            stream,
            x_final_in,
            self.gamma_final.w,
            inv_rms_final,
            self.tmp.d_branch,
            self.tmp.d_x,
            self.gamma_final.grad,
            t as u32,
            d as u32,
            false,
        )?;
        if let Some(p) = prof.as_deref_mut() {
            p.mark(ProfBucket::NormsSwiglu)?;
        }

        // Backward over layers (n_layers - 1)..=0
        let t_u32 = t as u32;
        let d_u32 = d as u32;
        let d_qkv_u32 = d_qkv as u32;
        let f_u32 = f as u32;
        let two_f_u32 = 2 * f_u32;

        for l in (0..self.cfg.n_layers).rev() {
            let lp = &self.layers[l];
            let x_in = self.resolve_layer_x_in(slot_idx, l)?;
            let work = self.resolve_layer_work(slot_idx, l)?;

            if self.cfg.checkpoint_layers {
                // Recompute layer steps into Region 3 (leaves x_norm2 in tmp.x_norm & swiglu in tmp.swiglu)
                self.forward_layer(stream, l, x_in, None, work, prof.as_deref_mut())?;
            } else {
                // Recompute cheap elementwise swiglu & x_norm2 from saved work buffers
                self.swiglu_fwd.launch(
                    a,
                    stream,
                    work.gate_up,
                    self.tmp.swiglu,
                    t_u32,
                    f_u32,
                )?;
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
                if let Some(p) = prof.as_deref_mut() {
                    p.mark(ProfBucket::NormsSwiglu)?;
                }
            }

            // ---- FFN Backward ----
            // dW_down [D, F] = d_x [T, D]^T @ swiglu [T, F]
            self.gemm_f32_tn.launch(
                a,
                stream,
                &GemmF32LaunchArgs::gemm_2d(
                    self.tmp.d_x,
                    self.tmp.swiglu,
                    lp.w_down.grad,
                    None,
                    d_u32,
                    f_u32,
                    t_u32,
                ),
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdDw)?;
            }

            // d_swiglu [T, F] = d_x [T, D] @ w_down [D, F] (overwrite dead tmp.swiglu)
            self.gemm_q4_nn.launch(
                a,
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

            // Fused SwiGLU Backward -> tmp.d_gate_up [T, 2*F]
            self.swiglu_bwd.launch(
                a,
                stream,
                self.tmp.swiglu,
                work.gate_up,
                self.tmp.d_gate_up,
                t_u32,
                f_u32,
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::NormsSwiglu)?;
            }

            // Fused dW_gate_up [2*F, D] = d_gate_up [T, 2*F]^T @ x_norm2 [T, D]
            self.gemm_f32_tn.launch(
                a,
                stream,
                &GemmF32LaunchArgs::gemm_2d(
                    self.tmp.d_gate_up,
                    self.tmp.x_norm,
                    lp.w_gate_up.grad,
                    None,
                    two_f_u32,
                    d_u32,
                    t_u32,
                ),
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdDw)?;
            }

            // Fused d_x_norm2 [T, D] = d_gate_up [T, 2*F] @ w_gate_up [2*F, D] (ZERO add_inplace!)
            self.gemm_q4_nn.launch(
                a,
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

            // RMSNorm 2 Backward (accumulate onto residual tmp.d_x!)
            self.rmsnorm_bwd.launch(
                a,
                stream,
                work.x_mid,
                lp.gamma2.w,
                work.inv_rms2,
                self.tmp.d_branch,
                self.tmp.d_x,
                lp.gamma2.grad,
                t_u32,
                d_u32,
                true,
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::NormsSwiglu)?;
            }

            // ---- Attention Backward ----
            // dW_o [D, D] = d_x [T, D]^T @ attn_o [T, D]
            self.gemm_f32_tn.launch(
                a,
                stream,
                &GemmF32LaunchArgs::gemm_2d(
                    self.tmp.d_x,
                    work.attn_o,
                    lp.w_o.grad,
                    None,
                    d_u32,
                    d_u32,
                    t_u32,
                ),
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdDw)?;
            }

            // d_attn_o [T, D] = d_x [T, D] @ w_o [D, D]
            self.gemm_q4_nn.launch(
                a,
                stream,
                &GemmQ4LaunchArgs::gemm_2d(
                    self.tmp.d_x,
                    lp.w_o.w,
                    self.tmp.d_branch,
                    None,
                    t_u32,
                    d_u32,
                    d_u32,
                ),
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdDx)?;
            }

            // FlashAttention-2 Backward (fused inverse RoPE, causal, zero-copy strided packed QKV/dQKV)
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
            self.flash_bwd
                .launch_with_strides(a, stream, &bwd_args, Some(qkv_strides))?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdAttn)?;
            }

            // Recompute x_norm1 into tmp.x_norm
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
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::NormsSwiglu)?;
            }

            // Fused dW_qkv [D_qkv, D] = dqkv [T, D_qkv]^T @ x_norm1 [T, D] (F32 TN)
            self.gemm_f32_tn.launch(
                a,
                stream,
                &GemmF32LaunchArgs::gemm_2d(
                    self.tmp.dqkv,
                    self.tmp.x_norm,
                    lp.w_qkv.grad,
                    None,
                    d_qkv_u32,
                    d_u32,
                    t_u32,
                ),
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::BwdDw)?;
            }

            // Fused d_x_norm1 [T, D] = dqkv [T, D_qkv] @ w_qkv [D_qkv, D] (Q4 NN, ZERO add_inplace!)
            self.gemm_q4_nn.launch(
                a,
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

            // RMSNorm 1 Backward (accumulate onto residual tmp.d_x!)
            self.rmsnorm_bwd.launch(
                a,
                stream,
                x_in,
                lp.gamma1.w,
                work.inv_rms1,
                self.tmp.d_branch,
                self.tmp.d_x,
                lp.gamma1.grad,
                t_u32,
                d_u32,
                true,
            )?;
            if let Some(p) = prof.as_deref_mut() {
                p.mark(ProfBucket::NormsSwiglu)?;
            }
        }

        // Embedding Backward
        self.emb_bwd.launch(
            a,
            stream,
            self.tmp.d_x,
            tok_slice,
            self.w_emb.grad,
            t_u32,
            d_u32,
        )?;
        if let Some(p) = prof {
            p.mark(ProfBucket::NormsSwiglu)?;
        }

        Ok(())
    }

    fn optimizer_step_async(&self, stream: &GpuStream, opt: AdamWParams) -> Result<()> {
        opt.validate()?;
        let a = self.arena.arena();
        let mut tensor_idx: u32 = 0;

        let step_f32 = |p: ParamBuffers| -> Result<()> {
            self.adamw_f32.launch(
                a,
                stream,
                &AdamWF32LaunchArgs {
                    w: p.w,
                    grad: p.grad,
                    m: p.m,
                    v: p.v,
                    numel: p.numel as u32,
                    params: opt,
                },
            )
        };
        let mut step_q4 = |p: ParamBuffers| -> Result<()> {
            tensor_idx = tensor_idx.wrapping_add(1);
            let mut p_opt = opt;
            p_opt.rng_seed = opt
                .rng_seed
                .wrapping_add(tensor_idx.wrapping_mul(SEED_STRIDE));
            self.adamw_q4.launch(
                a,
                stream,
                &AdamWQ4LaunchArgs {
                    w_q4: p.w,
                    grad: p.grad,
                    m: p.m,
                    v: p.v,
                    numel: p.numel as u32,
                    params: p_opt,
                },
            )
        };

        step_f32(self.w_emb)?;
        for lp in &self.layers {
            step_f32(lp.gamma1)?;
            step_q4(lp.w_qkv)?;
            step_q4(lp.w_o)?;
            step_f32(lp.gamma2)?;
            step_q4(lp.w_gate_up)?;
            step_q4(lp.w_down)?;
        }
        step_f32(self.gamma_final)?;
        step_q4(self.w_lm)?;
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
        self.validate_tokens(token_ids, target_ids)?;
        opt.validate()?;
        let stream = ctx.compute_stream();
        let a = self.arena.arena();

        self.forward_backward_async(stream, token_ids, target_ids, None)?;
        self.optimizer_step_async(stream, opt)?;

        let mut loss_bytes = [0u8; 4];
        unsafe {
            a.copy_dtoh_async(&mut loss_bytes, self.tmp.loss_scalar, stream)?;
        }
        stream.synchronize()?;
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
        self.validate_tokens(token_ids, target_ids)?;
        opt.validate()?;
        let stream = ctx.compute_stream();
        let a = self.arena.arena();

        let mut prof = StepProfiler::new(ctx, stream)?;
        self.forward_backward_async(stream, token_ids, target_ids, Some(&mut prof))?;
        self.optimizer_step_async(stream, opt)?;
        prof.mark(ProfBucket::Optimizer)?;

        let mut loss_bytes = [0u8; 4];
        unsafe {
            a.copy_dtoh_async(&mut loss_bytes, self.tmp.loss_scalar, stream)?;
        }
        stream.synchronize()?;
        let loss = f32::from_le_bytes(loss_bytes);
        prof.finish(loss)
    }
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
            lm_head_chunk_tokens: 32,
            num_slots: 1,
            arch: TargetArch::Sm61,
        }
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
            let k_emb_b = EmbeddingBwdKernel::compile(&ctx, arch).expect("emb_bwd");
            let k_rms_f = RmsNormFwdInvKernel::compile(&ctx, arch).expect("rms_fwd");
            let k_rms_b = RmsNormBwdKernel::compile(&ctx, arch).expect("rms_bwd");
            let k_swi_f = SwiGluFwdKernel::compile(&ctx, arch).expect("swiglu_fwd");
            let k_swi_b = SwiGluBwdKernel::compile(&ctx, arch).expect("swiglu_bwd");
            let k_add = AddInplaceKernel::compile(&ctx, arch).expect("add_inplace");
            let k_ce = SparseCrossEntropyFwdBwdKernel::compile(&ctx, arch).expect("sparse_ce");

            let entries: [(&str, &JitStats, Option<OccupancyInfo>); 8] = [
                ("emb_fwd", k_emb_f.jit_stats(), k_emb_f.occupancy()),
                ("emb_bwd", k_emb_b.jit_stats(), k_emb_b.occupancy()),
                ("rms_fwd", k_rms_f.jit_stats(), k_rms_f.occupancy()),
                ("rms_bwd", k_rms_b.jit_stats(), k_rms_b.occupancy()),
                ("swiglu_fwd", k_swi_f.jit_stats(), k_swi_f.occupancy()),
                ("swiglu_bwd", k_swi_b.jit_stats(), k_swi_b.occupancy()),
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
                    "[JIT {arch}] {name:<12}: regs={regs:2}, smem={:3} B, stack={stack}, spills={spill_st}/{spill_ld}, occ={occ_pct:.1}%",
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
                    regs <= 48,
                    "{name} ({arch}) exceeded 48 register budget: {regs}"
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

        check_grad("w_emb", eng_full.w_emb.grad, eng_ckpt.w_emb.grad);
        check_grad(
            "gamma_final",
            eng_full.gamma_final.grad,
            eng_ckpt.gamma_final.grad,
        );
        check_grad("w_lm", eng_full.w_lm.grad, eng_ckpt.w_lm.grad);
        for l in 0..2 {
            let lf = &eng_full.layers[l];
            let lc = &eng_ckpt.layers[l];
            check_grad("gamma1", lf.gamma1.grad, lc.gamma1.grad);
            check_grad("w_qkv", lf.w_qkv.grad, lc.w_qkv.grad);
            check_grad("w_o", lf.w_o.grad, lc.w_o.grad);
            check_grad("gamma2", lf.gamma2.grad, lc.gamma2.grad);
            check_grad("w_gate_up", lf.w_gate_up.grad, lc.w_gate_up.grad);
            check_grad("w_down", lf.w_down.grad, lc.w_down.grad);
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
        let g_emb = read_f32_slice(eng.arena.arena(), stream, eng.w_emb.grad);
        let g_gamma1_0 = read_f32_slice(eng.arena.arena(), stream, eng.layers[0].gamma1.grad);
        let g_gamma2_1 = read_f32_slice(eng.arena.arena(), stream, eng.layers[1].gamma2.grad);
        let g_gamma_final = read_f32_slice(eng.arena.arena(), stream, eng.gamma_final.grad);
        let g_w_down_1 = read_f32_slice(eng.arena.arena(), stream, eng.layers[1].w_down.grad);
        let g_w_gate_up_1 = read_f32_slice(eng.arena.arena(), stream, eng.layers[1].w_gate_up.grad);
        let g_w_qkv_0 = read_f32_slice(eng.arena.arena(), stream, eng.layers[0].w_qkv.grad);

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
}
