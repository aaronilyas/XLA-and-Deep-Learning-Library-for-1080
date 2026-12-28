//! Fast batched autoregressive KV-cache decode PTX kernels targeting NVIDIA Pascal (`sm_61`,
//! GTX 1080) and Maxwell (`sm_52`).
//!
//! Provides two fused decode kernels designed for `0` register spills, `0 B` stack frame,
//! `<= 64` registers (`~24–36` typical), and `100%` occupancy on both `sm_61` and `sm_52`:
//!
//! 1. [`RopeSplitKvAppendF16Kernel`] (`emit_rope_split_kv_append_f16_ptx`):
//!    Unified prefill (`cur_t = T_prompt`, `pos_offset = 0`) and autoregressive decode
//!    (`cur_t = 1`, `pos_offset = cur_pos` or per-sequence `per_batch_pos[b]`) kernel that reads
//!    packed `QKV [B, cur_t, (H_q + 2*H_kv)*D_h]` in `F32`, applies interleaved RoPE matching
//!    [`crate::flash_attention`] to `Q` and `K` (never `V`) when `apply_rope != 0`, writes
//!    `q_out [B, cur_t, H_q, D_h]` in `F32`, and appends `K`/`V` cast to IEEE 754 `F16` into
//!    `k_cache` and `v_cache` (`[B, max_seq, H_kv, D_h]` `F16`) at `pos = base_pos + t`.
//!    Uses `256` threads/CTA, `0 B` SMEM, coalesced `v2.f32` / packed `u32` (2x F16) memory ops.
//!
//! 2. [`DecodeAttnGqaF16KvKernel`] (`emit_decode_attn_gqa_f16kv_ptx`):
//!    Single-step GQA causal attention over FP16 KV caches for `head_dim ∈ {64, 128}` supporting
//!    both uniform `kv_len` and variable-length batched rollout `kv_lens[b]`.
//!    Uses a warp-parallel `4`-warp (`128`-thread) CTA per `(batch b, q_head hq)`: each lane owns
//!    `E = head_dim / 32` dimensions (`2` for `D_h = 64`, `4` for `D_h = 128`) in registers, each
//!    warp strides `p = w, w + 4, ... < kv_len` with overlapped K/V FP16 loads, `shfl.sync.bfly.b32`
//!    dot-product reductions, log2-space online softmax (`ex2.approx.ftz.f32`), and a bank-conflict-
//!    free 4-warp SMEM merge (`1,056 B` for `D_h = 64`, `2,080 B` for `D_h = 128`).

use std::ffi::c_void;
use std::fmt::Write;

use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, VramArena};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::elementwise::f32_hex;
use crate::error::{CodegenError, Result};
use crate::gguf::{f16_to_f32, f32_to_f16};

/// Threads per block for [`RopeSplitKvAppendF16Kernel`] (`8` warps = `256` threads).
pub const DECODE_THREADS: u32 = 256;

/// Threads per block for [`DecodeAttnGqaF16KvKernel`] (`4` warps = `128` threads).
pub const DECODE_ATTN_THREADS: u32 = 128;

/// Threads per block for [`PackedQkvQkNormKernel`] (`1` warp = `32` threads).
pub const QK_NORM_THREADS: u32 = 32;

/// `1 / (2 * pi)` in IEEE-754 FP32 (matches `flash_attention.rs` 100% identically).
const INV_TWO_PI_F32: f32 = (1.0 / (2.0 * std::f64::consts::PI)) as f32;
/// High exact part of `2 * pi` (`201 / 32 = 6.28125`) for 2-term Cody-Waite range reduction.
const TWO_PI_HI_F32: f32 = 6.28125_f32;
/// Low residual part of `2 * pi` (`2*pi - 6.28125`) for 2-term Cody-Waite range reduction.
const TWO_PI_LO_F32: f32 = (2.0 * std::f64::consts::PI - 6.28125_f64) as f32;

const ROPE_SPLIT_KV_APPEND_F16_NAME: &str = "rope_split_kv_append_f16";

// ============================================================================
// Memory Sizing & Validation Helpers
// ============================================================================

/// Total VRAM bytes required for FP16 `K` and `V` caches across `n_layers` layers:
/// `n_layers * 2 (K + V) * batch * max_seq * n_kv_heads * head_dim * 2 (F16 bytes)`.
#[inline]
pub fn kv_cache_bytes(
    n_layers: usize,
    batch: usize,
    max_seq: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> usize {
    n_layers
        .saturating_mul(2)
        .saturating_mul(batch)
        .saturating_mul(max_seq)
        .saturating_mul(n_kv_heads)
        .saturating_mul(head_dim)
        .saturating_mul(2)
}

/// Byte size of a single FP16 KV cache tensor (`k_cache` or `v_cache`) of shape
/// `[batch, max_seq, n_kv_heads, head_dim]` (`batch * max_seq * n_kv_heads * head_dim * 2`).
#[inline]
pub fn kv_cache_tensor_bytes(
    batch: usize,
    max_seq: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> usize {
    batch
        .saturating_mul(max_seq)
        .saturating_mul(n_kv_heads)
        .saturating_mul(head_dim)
        .saturating_mul(2)
}

#[inline]
fn compute_rope_step(head_dim: u32, rope_theta: f32) -> f32 {
    if rope_theta > 0.0 && rope_theta.is_finite() {
        (-(rope_theta as f64).log2() / ((head_dim / 2) as f64)) as f32
    } else {
        0.0
    }
}

#[inline]
fn validate_head_dim_config(head_dim: u32) -> Result<()> {
    match head_dim {
        64 | 128 => Ok(()),
        d => Err(CodegenError::InvalidConfig(format!(
            "decode KV kernels support head_dim 64 or 128, got {d}"
        ))),
    }
}

#[inline]
fn validate_head_dim_launch(head_dim: u32) -> Result<()> {
    match head_dim {
        64 | 128 => Ok(()),
        d => Err(CodegenError::InvalidLaunch(format!(
            "decode KV kernels support head_dim 64 or 128, got {d}"
        ))),
    }
}

#[inline]
fn decode_attn_kernel_name(head_dim: u32) -> String {
    format!("decode_attn_gqa_f16kv_d{head_dim}")
}

#[inline]
fn chunked_causal_attn_kernel_name(head_dim: u32) -> String {
    format!("chunked_causal_attn_gqa_f16kv_d{head_dim}")
}

#[inline]
fn packed_qkv_qk_norm_kernel_name(head_dim: u32) -> String {
    format!("packed_qkv_qk_norm_d{head_dim}")
}

/// Static shared memory bytes for [`DecodeAttnGqaF16KvKernel`]:
/// `4 * 4 (m_w) + 4 * 4 (l_w) + 4 * head_dim * 4 (acc_w)` = `1,056 B` (`D=64`) or `2,080 B` (`D=128`).
#[inline]
pub const fn decode_attn_smem_bytes(head_dim: u32) -> u32 {
    32 + 4 * head_dim * 4
}

fn check_slice_len(name: &str, slice: BufferSlice, required_bytes: usize) -> Result<()> {
    if slice.len < required_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "decode_kv buffer `{name}` too small: {} bytes, need at least {required_bytes} bytes",
            slice.len
        )));
    }
    Ok(())
}

fn check_align(name: &str, ptr: u64, align: u64) -> Result<()> {
    if !ptr.is_multiple_of(align) {
        return Err(CodegenError::InvalidLaunch(format!(
            "decode_kv buffer `{name}` pointer 0x{ptr:x} must be {align}-byte aligned"
        )));
    }
    Ok(())
}

/// Emits in-register forward RoPE rotation on pair `(x0, x1)` using precomputed `freq_reg`
/// and float position `pos_f_reg`, matching `flash_attention.rs` 100% identically.
fn emit_rope_pair_fwd(out: &mut String, x0: &str, x1: &str, pos_f_reg: &str, freq_reg: &str) {
    let inv_2pi = f32_hex(INV_TWO_PI_F32);
    let two_pi_hi = f32_hex(TWO_PI_HI_F32);
    let two_pi_lo = f32_hex(TWO_PI_LO_F32);

    writeln!(out, "    mul.rn.f32 %f_ang, {pos_f_reg}, {freq_reg};").unwrap();
    writeln!(out, "    mul.rn.f32 %f_t, %f_ang, {inv_2pi};").unwrap();
    writeln!(out, "    cvt.rni.f32.f32 %f_t, %f_t;").unwrap();
    writeln!(out, "    neg.f32 %f_nt, %f_t;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_ang, %f_nt, {two_pi_hi}, %f_ang;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_ang, %f_nt, {two_pi_lo}, %f_ang;").unwrap();
    writeln!(out, "    sin.approx.f32 %f_sin, %f_ang;").unwrap();
    writeln!(out, "    cos.approx.f32 %f_cos, %f_ang;").unwrap();

    // Forward: x0' = x0*cos - x1*sin, x1' = x0*sin + x1*cos
    writeln!(out, "    mul.rn.f32 %f_r0, {x0}, %f_cos;").unwrap();
    writeln!(out, "    neg.f32 %f_nsin, %f_sin;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_r0, {x1}, %f_nsin, %f_r0;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_r1, {x0}, %f_sin;").unwrap();
    writeln!(out, "    fma.rn.f32 {x1}, {x1}, %f_cos, %f_r1;").unwrap();
    writeln!(out, "    mov.f32 {x0}, %f_r0;").unwrap();
}

// ============================================================================
// 1. RopeSplitKvAppendF16Kernel (Unified Prefill + Decode QKV Split / RoPE / F16 KV Append)
// ============================================================================

/// Emit PTX `.version 7.8` for [`RopeSplitKvAppendF16Kernel`] targeting `sm_61` or `sm_52`.
///
/// - Entry name: `rope_split_kv_append_f16`.
/// - Grid: `[cur_t, batch, ceil(total_pairs / 256)]`, Block: `[256, 1, 1]`.
/// - Each thread processes one interleaved `(2p, 2p+1)` feature pair from packed `qkv`,
///   ensuring 100% warp-uniform Q/K/V dispatch (zero divergence for `head_dim ∈ {64, 128}`),
///   coalesced `ld.global.nc.v2.f32` loads, coalesced `st.global.v2.f32` Q writes, and
///   coalesced packed 2xF16 `st.global.u32` K/V cache writes.
/// - Targets `0 B` SMEM, `<= 32` regs, `0` spills, `0 B` stack, `100%` theoretical occupancy.
pub fn emit_rope_split_kv_append_f16_ptx(target: TargetArch) -> String {
    let mut out = String::with_capacity(4096);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {ROPE_SPLIT_KV_APPEND_F16_NAME}(").unwrap();
    writeln!(out, "    .param .u64 p_qkv,").unwrap();
    writeln!(out, "    .param .u64 p_q_out,").unwrap();
    writeln!(out, "    .param .u64 p_k_cache,").unwrap();
    writeln!(out, "    .param .u64 p_v_cache,").unwrap();
    writeln!(out, "    .param .u64 p_per_batch_pos,").unwrap();
    writeln!(out, "    .param .u32 p_cur_t,").unwrap();
    writeln!(out, "    .param .u32 p_pos_offset,").unwrap();
    writeln!(out, "    .param .u32 p_max_seq,").unwrap();
    writeln!(out, "    .param .u32 p_n_heads,").unwrap();
    writeln!(out, "    .param .u32 p_n_kv_heads,").unwrap();
    writeln!(out, "    .param .u32 p_head_dim,").unwrap();
    writeln!(out, "    .param .f32 p_rope_step,").unwrap();
    writeln!(out, "    .param .u32 p_apply_rope").unwrap();
    writeln!(out, ") {{").unwrap();

    writeln!(
        out,
        "    .reg .pred %p0, %p_d128, %p_pbp, %p_is_v, %p_is_k;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_t, %r_b, %r_tid, %r_pair, %r_nh, %r_nkv, %r_hd, %r_half_d;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tot_h, %r_tot_pairs, %r_head, %r_p, %r_cur_t, %r_pos;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_nh_nkv, %r_apply_rope, %r_max_seq, %r_hkv, %r_pack, %r_tmp0, %r_tmp1;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_qkv, %rd_pbp, %rd_dst, %rd_tok, %rd_off, %rd_addr, %rd_tmp0;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %f_x0, %f_x1, %f_rope_step, %f_freq, %f_pos, %f_tmp0;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %f_ang, %f_t, %f_nt, %f_sin, %f_cos, %f_r0, %f_r1, %f_nsin;"
    )
    .unwrap();
    writeln!(out, "    .reg .b16 %h0, %h1;").unwrap();

    // Thread/block indices: t = ctaid.x, b = ctaid.y, pair = ctaid.z * 256 + tid.x
    writeln!(out, "    mov.u32 %r_t, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_b, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_tmp0, %ctaid.z;").unwrap();
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(
        out,
        "    mad.lo.u32 %r_pair, %r_tmp0, {DECODE_THREADS}, %r_tid;"
    )
    .unwrap();

    // total_pairs = (n_heads + 2 * n_kv_heads) * (head_dim / 2)
    writeln!(out, "    ld.param.u32 %r_nh, [p_n_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nkv, [p_n_kv_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_hd, [p_head_dim];").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_nkv, 1;").unwrap();
    writeln!(out, "    add.u32 %r_tot_h, %r_nh, %r_tmp0;").unwrap();
    writeln!(out, "    shr.u32 %r_half_d, %r_hd, 1;").unwrap();
    writeln!(out, "    mul.lo.u32 %r_tot_pairs, %r_tot_h, %r_half_d;").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_pair, %r_tot_pairs;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();

    // Decompose pair -> (head, p) without integer division (head_dim in {64, 128} => half_d in {32, 64})
    writeln!(out, "    setp.eq.u32 %p_d128, %r_hd, 128;").unwrap();
    writeln!(out, "    selp.u32 %r_tmp0, 6, 5, %p_d128;").unwrap();
    writeln!(out, "    shr.u32 %r_head, %r_pair, %r_tmp0;").unwrap();
    writeln!(out, "    sub.u32 %r_tmp1, %r_half_d, 1;").unwrap();
    writeln!(out, "    and.b32 %r_p, %r_pair, %r_tmp1;").unwrap();

    // Load interleaved pair (x0, x1) from qkv[(b * cur_t + t) * total_pairs + pair] (8 B/pair)
    writeln!(out, "    ld.param.u64 %rd_qkv, [p_qkv];").unwrap();
    writeln!(out, "    ld.param.u32 %r_cur_t, [p_cur_t];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tok, %r_b, %r_cur_t;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_t;").unwrap();
    writeln!(out, "    add.u64 %rd_tok, %rd_tok, %rd_tmp0;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tot_pairs;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_tok, %rd_tmp0;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_pair;").unwrap();
    writeln!(out, "    add.u64 %rd_off, %rd_off, %rd_tmp0;").unwrap();
    writeln!(out, "    shl.b64 %rd_off, %rd_off, 3;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_qkv, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.v2.f32 {{%f_x0, %f_x1}}, [%rd_addr];").unwrap();

    // Resolve sequence position: pos = (per_batch_pos ? per_batch_pos[b] : pos_offset) + t
    writeln!(out, "    ld.param.u64 %rd_pbp, [p_per_batch_pos];").unwrap();
    writeln!(out, "    setp.ne.u64 %p_pbp, %rd_pbp, 0;").unwrap();
    writeln!(out, "    @%p_pbp bra LOAD_PBP;").unwrap();
    writeln!(out, "    ld.param.u32 %r_pos, [p_pos_offset];").unwrap();
    writeln!(out, "    bra HAVE_BASE_POS;").unwrap();
    writeln!(out, "LOAD_PBP:").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_b, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_pbp, %rd_tmp0;").unwrap();
    writeln!(out, "    ld.global.nc.u32 %r_pos, [%rd_addr];").unwrap();
    writeln!(out, "HAVE_BASE_POS:").unwrap();
    writeln!(out, "    add.u32 %r_pos, %r_pos, %r_t;").unwrap();

    // Warp-uniform dispatch: V bypasses RoPE completely; Q and K share optional RoPE
    writeln!(out, "    add.u32 %r_nh_nkv, %r_nh, %r_nkv;").unwrap();
    writeln!(out, "    setp.ge.u32 %p_is_v, %r_head, %r_nh_nkv;").unwrap();
    writeln!(out, "    @%p_is_v bra STORE_V;").unwrap();

    // Optional interleaved RoPE for Q and K
    writeln!(out, "    ld.param.u32 %r_apply_rope, [p_apply_rope];").unwrap();
    writeln!(out, "    setp.eq.u32 %p0, %r_apply_rope, 0;").unwrap();
    writeln!(out, "    @%p0 bra AFTER_ROPE;").unwrap();
    writeln!(out, "    ld.param.f32 %f_rope_step, [p_rope_step];").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %f_tmp0, %r_p;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_tmp0, %f_tmp0, %f_rope_step;").unwrap();
    writeln!(out, "    ex2.approx.f32 %f_freq, %f_tmp0;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 %f_pos, %r_pos;").unwrap();
    emit_rope_pair_fwd(&mut out, "%f_x0", "%f_x1", "%f_pos", "%f_freq");

    writeln!(out, "AFTER_ROPE:").unwrap();
    writeln!(out, "    setp.ge.u32 %p_is_k, %r_head, %r_nh;").unwrap();
    writeln!(out, "    @%p_is_k bra STORE_K;").unwrap();

    // Store Q pair to q_out[b, t, hq, 2p..2p+2] (F32, 8 B/pair)
    writeln!(out, "    ld.param.u64 %rd_dst, [p_q_out];").unwrap();
    writeln!(out, "    mul.lo.u32 %r_tmp0, %r_nh, %r_half_d;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_tmp0;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_tok, %rd_tmp0;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_pair;").unwrap();
    writeln!(out, "    add.u64 %rd_off, %rd_off, %rd_tmp0;").unwrap();
    writeln!(out, "    shl.b64 %rd_off, %rd_off, 3;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_dst, %rd_off;").unwrap();
    writeln!(out, "    st.global.v2.f32 [%rd_addr], {{%f_x0, %f_x1}};").unwrap();
    writeln!(out, "    bra DONE;").unwrap();

    // Store K pair to k_cache[b, pos, hkv, 2p..2p+2] (F16, packed u32 = 4 B/pair)
    writeln!(out, "STORE_K:").unwrap();
    writeln!(out, "    ld.param.u32 %r_max_seq, [p_max_seq];").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_pos, %r_max_seq;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    sub.u32 %r_hkv, %r_head, %r_nh;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dst, [p_k_cache];").unwrap();
    writeln!(out, "    bra STORE_KV_COMMON;").unwrap();

    // Store V pair (never rotated) to v_cache[b, pos, hkv, 2p..2p+2] (F16, packed u32 = 4 B/pair)
    writeln!(out, "STORE_V:").unwrap();
    writeln!(out, "    ld.param.u32 %r_max_seq, [p_max_seq];").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_pos, %r_max_seq;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();
    writeln!(out, "    sub.u32 %r_hkv, %r_head, %r_nh_nkv;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_dst, [p_v_cache];").unwrap();

    writeln!(out, "STORE_KV_COMMON:").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_b, %r_max_seq;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_pos;").unwrap();
    writeln!(out, "    add.u64 %rd_off, %rd_off, %rd_tmp0;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_nkv;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_off, %rd_tmp0;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_hkv;").unwrap();
    writeln!(out, "    add.u64 %rd_off, %rd_off, %rd_tmp0;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_half_d;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_off, %rd_off, %rd_tmp0;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp0, %r_p;").unwrap();
    writeln!(out, "    add.u64 %rd_off, %rd_off, %rd_tmp0;").unwrap();
    writeln!(out, "    shl.b64 %rd_off, %rd_off, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_dst, %rd_off;").unwrap();
    writeln!(out, "    cvt.rn.f16.f32 %h0, %f_x0;").unwrap();
    writeln!(out, "    cvt.rn.f16.f32 %h1, %f_x1;").unwrap();
    writeln!(out, "    mov.b32 %r_pack, {{%h0, %h1}};").unwrap();
    writeln!(out, "    st.global.u32 [%rd_addr], %r_pack;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

/// Runtime launch arguments for [`RopeSplitKvAppendF16Kernel`].
#[derive(Debug, Clone, Copy)]
pub struct RopeSplitKvAppendLaunchArgs {
    /// Packed QKV input buffer `[batch, cur_t, (n_heads + 2 * n_kv_heads) * head_dim]` (`F32`).
    pub qkv: BufferSlice,
    /// Output Q tensor `[batch, cur_t, n_heads, head_dim]` (`F32`).
    pub q_out: BufferSlice,
    /// FP16 K cache `[batch, max_seq, n_kv_heads, head_dim]` (`F16`).
    pub k_cache: BufferSlice,
    /// FP16 V cache `[batch, max_seq, n_kv_heads, head_dim]` (`F16`).
    pub v_cache: BufferSlice,
    /// Optional per-sequence starting position offsets `u32[batch]`.
    /// When `None`, every sequence uses uniform `pos_offset`.
    pub per_batch_pos: Option<BufferSlice>,
    pub batch: u32,
    pub cur_t: u32,
    pub pos_offset: u32,
    pub max_seq: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    /// RoPE base frequency `theta` (default: `10000.0`).
    pub rope_theta: f32,
    /// Non-zero (`1`) rotates Q and K (never V); `0` copies Q and K unrotated.
    pub apply_rope: u32,
}

impl RopeSplitKvAppendLaunchArgs {
    /// Convenience constructor for uniform `pos_offset` (`per_batch_pos = None`),
    /// `rope_theta = 10000.0`, and `apply_rope = 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        qkv: BufferSlice,
        q_out: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        batch: u32,
        cur_t: u32,
        pos_offset: u32,
        max_seq: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
    ) -> Self {
        Self {
            qkv,
            q_out,
            k_cache,
            v_cache,
            per_batch_pos: None,
            batch,
            cur_t,
            pos_offset,
            max_seq,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_theta: 10_000.0,
            apply_rope: 1,
        }
    }
}

/// Compiled `RopeSplitKvAppendF16Kernel` for unified prefill & single-token decode KV append.
#[derive(Debug, Clone)]
pub struct RopeSplitKvAppendF16Kernel {
    ptx: String,
    kernel: PtxKernel,
    target: TargetArch,
}

impl RopeSplitKvAppendF16Kernel {
    /// Generates PTX and JIT-compiles `rope_split_kv_append_f16` for `target`.
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_rope_split_kv_append_f16_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(ROPE_SPLIT_KV_APPEND_F16_NAME)?;
        Ok(Self {
            ptx,
            kernel,
            target,
        })
    }

    #[inline]
    pub fn ptx(&self) -> &str {
        &self.ptx
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, DECODE_THREADS, self.jit_stats(), 0)
    }

    #[inline]
    pub fn target(&self) -> TargetArch {
        self.target
    }

    /// Validates dimensions/buffers and launches `rope_split_kv_append_f16` asynchronously on `stream`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &RopeSplitKvAppendLaunchArgs,
    ) -> Result<()> {
        self.launch_split_arenas(arena, arena, stream, args)
    }

    /// Like [`Self::launch`], but resolves `qkv`, `q_out`, and `per_batch_pos` from `work_arena`
    /// while resolving `k_cache` and `v_cache` from a separate `kv_arena` (for ephemeral KV caches).
    pub fn launch_split_arenas(
        &self,
        work_arena: &VramArena,
        kv_arena: &VramArena,
        stream: &GpuStream,
        args: &RopeSplitKvAppendLaunchArgs,
    ) -> Result<()> {
        validate_head_dim_launch(args.head_dim)?;
        if args.n_heads == 0 || args.n_kv_heads == 0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "rope_split_kv_append_f16 requires n_heads > 0 and n_kv_heads > 0, got ({}, {})",
                args.n_heads, args.n_kv_heads
            )));
        }
        if args.apply_rope != 0 && !(args.rope_theta > 0.0 && args.rope_theta.is_finite()) {
            return Err(CodegenError::InvalidLaunch(format!(
                "rope_split_kv_append_f16 requires positive finite rope_theta when apply_rope != 0, got {}",
                args.rope_theta
            )));
        }
        if args.batch == 0 || args.cur_t == 0 {
            return Ok(());
        }
        if args.max_seq == 0 {
            return Err(CodegenError::InvalidLaunch(
                "rope_split_kv_append_f16 requires max_seq > 0 when batch > 0 and cur_t > 0".into(),
            ));
        }
        if args.per_batch_pos.is_none() {
            let end_pos = args.pos_offset.checked_add(args.cur_t).ok_or_else(|| {
                CodegenError::InvalidLaunch("pos_offset + cur_t u32 overflow".into())
            })?;
            if end_pos > args.max_seq {
                return Err(CodegenError::InvalidLaunch(format!(
                    "rope_split_kv_append_f16 pos_offset ({}) + cur_t ({}) = {end_pos} exceeds max_seq ({})",
                    args.pos_offset, args.cur_t, args.max_seq
                )));
            }
        }
        if args.batch > 65_535 {
            return Err(CodegenError::InvalidLaunch(format!(
                "rope_split_kv_append_f16 batch ({}) exceeds CUDA gridDim.y limit (65535)",
                args.batch
            )));
        }

        let b_usize = args.batch as usize;
        let t_usize = args.cur_t as usize;
        let max_seq_usize = args.max_seq as usize;
        let nh_usize = args.n_heads as usize;
        let nkv_usize = args.n_kv_heads as usize;
        let hd_usize = args.head_dim as usize;

        let total_heads = nh_usize
            .checked_add(
                nkv_usize
                    .checked_mul(2)
                    .ok_or_else(|| CodegenError::InvalidLaunch("2 * n_kv_heads overflow".into()))?,
            )
            .ok_or_else(|| CodegenError::InvalidLaunch("total_heads overflow".into()))?;
        let total_pairs_usize = total_heads
            .checked_mul(hd_usize / 2)
            .ok_or_else(|| CodegenError::InvalidLaunch("total_pairs overflow".into()))?;
        let total_pairs = u32::try_from(total_pairs_usize)
            .map_err(|_| CodegenError::InvalidLaunch("total_pairs exceeds u32".into()))?;
        let tiles_z = total_pairs.div_ceil(DECODE_THREADS).max(1);
        if tiles_z > 65_535 {
            return Err(CodegenError::InvalidLaunch(format!(
                "rope_split_kv_append_f16 tiles_z ({tiles_z}) exceeds CUDA gridDim.z limit (65535)"
            )));
        }

        let qkv_bytes = b_usize
            .checked_mul(t_usize)
            .and_then(|v| v.checked_mul(total_heads))
            .and_then(|v| v.checked_mul(hd_usize))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| CodegenError::InvalidLaunch("qkv byte size overflow".into()))?;
        let q_out_bytes = b_usize
            .checked_mul(t_usize)
            .and_then(|v| v.checked_mul(nh_usize))
            .and_then(|v| v.checked_mul(hd_usize))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| CodegenError::InvalidLaunch("q_out byte size overflow".into()))?;
        let kv_bytes = b_usize
            .checked_mul(max_seq_usize)
            .and_then(|v| v.checked_mul(nkv_usize))
            .and_then(|v| v.checked_mul(hd_usize))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| CodegenError::InvalidLaunch("kv_cache byte size overflow".into()))?;

        check_slice_len("qkv", args.qkv, qkv_bytes)?;
        check_slice_len("q_out", args.q_out, q_out_bytes)?;
        check_slice_len("k_cache", args.k_cache, kv_bytes)?;
        check_slice_len("v_cache", args.v_cache, kv_bytes)?;

        let mut p_qkv = work_arena.device_ptr(args.qkv)?;
        let mut p_q_out = work_arena.device_ptr(args.q_out)?;
        let mut p_k_cache = kv_arena.device_ptr(args.k_cache)?;
        let mut p_v_cache = kv_arena.device_ptr(args.v_cache)?;
        check_align("qkv", p_qkv, 8)?;
        check_align("q_out", p_q_out, 8)?;
        check_align("k_cache", p_k_cache, 4)?;
        check_align("v_cache", p_v_cache, 4)?;

        let mut p_per_batch_pos: u64 = match args.per_batch_pos {
            Some(pbp) => {
                let pbp_bytes = b_usize.checked_mul(4).ok_or_else(|| {
                    CodegenError::InvalidLaunch("per_batch_pos byte size overflow".into())
                })?;
                check_slice_len("per_batch_pos", pbp, pbp_bytes)?;
                let ptr = work_arena.device_ptr(pbp)?;
                check_align("per_batch_pos", ptr, 4)?;
                ptr
            }
            None => 0,
        };

        let mut cur_t = args.cur_t;
        let mut pos_offset = args.pos_offset;
        let mut max_seq = args.max_seq;
        let mut n_heads = args.n_heads;
        let mut n_kv_heads = args.n_kv_heads;
        let mut head_dim = args.head_dim;
        let mut rope_step = compute_rope_step(args.head_dim, args.rope_theta);
        let mut apply_rope = args.apply_rope;

        let mut params: [*mut c_void; 13] = [
            (&mut p_qkv as *mut u64).cast(),
            (&mut p_q_out as *mut u64).cast(),
            (&mut p_k_cache as *mut u64).cast(),
            (&mut p_v_cache as *mut u64).cast(),
            (&mut p_per_batch_pos as *mut u64).cast(),
            (&mut cur_t as *mut u32).cast(),
            (&mut pos_offset as *mut u32).cast(),
            (&mut max_seq as *mut u32).cast(),
            (&mut n_heads as *mut u32).cast(),
            (&mut n_kv_heads as *mut u32).cast(),
            (&mut head_dim as *mut u32).cast(),
            (&mut rope_step as *mut f32).cast(),
            (&mut apply_rope as *mut u32).cast(),
        ];

        unsafe {
            self.kernel.launch(
                stream,
                [args.cur_t, args.batch, tiles_z],
                [DECODE_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 2. DecodeAttnGqaF16KvKernel (Warp-Parallel Single-Step GQA Attention over F16 KV Cache)
// ============================================================================

/// Emit PTX `.version 7.8` for [`DecodeAttnGqaF16KvKernel`] targeting `sm_61` or `sm_52`
/// for `head_dim ∈ {64, 128}`.
///
/// - Entry name: `decode_attn_gqa_f16kv_d{head_dim}`.
/// - Grid: `[n_heads, batch, 1]`, Block: `[128, 1, 1]` (`4` warps).
/// - Each lane owns `E = head_dim / 32` dimensions (`E = 2` for `D_h = 64`, `E = 4` for `D_h = 128`).
/// - Each warp `w ∈ 0..4` iterates `p = w, w + 4, ... < kv_len[b]` with overlapped coalesced
///   FP16 K/V loads (`u32` for `D_h = 64`, `v2.u32` for `D_h = 128`), 32-lane `shfl.sync.bfly.b32`
///   dot-product reductions, and log2-space online softmax (`ex2.approx.ftz.f32`).
/// - At the end of the KV loop, warps store `(m_w, l_w, acc_w)` in bank-conflict-free transposed
///   SMEM (`1,056 B` for `D_h = 64`, `2,080 B` for `D_h = 128`), and warp 0 merges all 4 warps
///   and writes coalesced `out[b, hq, :]` (`v2.f32` / `v4.f32`).
/// - Targets `~28–36` registers, `0` spills, `0 B` stack, `100%` occupancy on `sm_61` & `sm_52`.
pub fn emit_decode_attn_gqa_f16kv_ptx(target: TargetArch, head_dim: u32) -> Result<String> {
    validate_head_dim_config(head_dim)?;

    let entry = decode_attn_kernel_name(head_dim);
    let elems_per_lane = head_dim / 32; // 2 for D=64, 4 for D=128
    let smem_bytes = decode_attn_smem_bytes(head_dim);
    let q_head_shift: u32 = if head_dim == 64 { 8 } else { 9 }; // D*4: 256 (<<8), 512 (<<9)
    let lane_q_shift: u32 = if head_dim == 64 { 3 } else { 4 }; // E*4: 8 (<<3), 16 (<<4)
    let kv_head_shift: u32 = if head_dim == 64 { 7 } else { 8 }; // D*2: 128 (<<7), 256 (<<8)
    let lane_kv_shift: u32 = if head_dim == 64 { 2 } else { 3 }; // E*2: 4 (<<2), 8 (<<3)
    let kv_step_shift: u32 = kv_head_shift + 2; // 4 * n_kv * (D*2): <<9 (512) or <<10 (1024)
    let warp_acc_shift: u32 = if head_dim == 64 { 8 } else { 9 }; // D*4: 256 B or 512 B per warp
    let warp_acc_bytes: u32 = head_dim * 4;

    let mut out = String::with_capacity(6144);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {entry}(").unwrap();
    writeln!(out, "    .param .u64 p_q,").unwrap();
    writeln!(out, "    .param .u64 p_k_cache,").unwrap();
    writeln!(out, "    .param .u64 p_v_cache,").unwrap();
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u64 p_kv_lens,").unwrap();
    writeln!(out, "    .param .u32 p_max_seq,").unwrap();
    writeln!(out, "    .param .u32 p_n_heads,").unwrap();
    writeln!(out, "    .param .u32 p_n_kv_heads,").unwrap();
    writeln!(out, "    .param .u32 p_gqa_ratio,").unwrap();
    writeln!(out, "    .param .u32 p_kv_len,").unwrap();
    writeln!(out, "    .param .f32 p_scale_l2e").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[{smem_bytes}];").unwrap();

    writeln!(out, "    .reg .pred %p0, %p_tmp;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_hq, %r_b, %r_lane, %r_warp, %r_smem, %r_soff;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_max_seq, %r_nh, %r_nkv, %r_gqa, %r_hkv, %r_kv_len, %r_p, %r_shfl, %r_tmp0;"
    )
    .unwrap();
    if head_dim == 64 {
        writeln!(out, "    .reg .u32 %r_pk0, %r_pv0;").unwrap();
    } else {
        writeln!(out, "    .reg .u32 %r_pk0, %r_pk1, %r_pv0, %r_pv1;").unwrap();
    }
    writeln!(out, "    .reg .b16 %h0, %h1;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_q, %rd_k, %rd_v, %rd_out, %rd_kvl, %rd_step, %rd_tmp0, %rd_tmp1;"
    )
    .unwrap();
    if head_dim == 64 {
        writeln!(out, "    .reg .f32 %f_q0, %f_q1, %f_a0, %f_a1;").unwrap();
    } else {
        writeln!(
            out,
            "    .reg .f32 %f_q0, %f_q1, %f_q2, %f_q3, %f_a0, %f_a1, %f_a2, %f_a3;"
        )
        .unwrap();
    }
    writeln!(
        out,
        "    .reg .f32 %f_k0, %f_k1, %f_scale_l2e, %f_dot, %f_score, %f_m, %f_l;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %f_mnew, %f_alpha, %f_beta, %f_inv_l, %f_tmp0, %f_tmp1;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %f_m0, %f_m1, %f_m2, %f_m3, %f_l0, %f_l1, %f_l2, %f_l3;"
    )
    .unwrap();

    // Thread/block indices
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_hq, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_b, %ctaid.y;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_q, [p_q];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_k, [p_k_cache];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_v, [p_v_cache];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_kvl, [p_kv_lens];").unwrap();
    writeln!(out, "    ld.param.u32 %r_max_seq, [p_max_seq];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nh, [p_n_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nkv, [p_n_kv_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_gqa, [p_gqa_ratio];").unwrap();
    writeln!(out, "    ld.param.f32 %f_scale_l2e, [p_scale_l2e];").unwrap();

    // Resolve CTA-uniform kv_len for batch item b and clamp to max_seq
    writeln!(out, "    setp.ne.u64 %p0, %rd_kvl, 0;").unwrap();
    writeln!(out, "    @%p0 bra LOAD_KVL;").unwrap();
    writeln!(out, "    ld.param.u32 %r_kv_len, [p_kv_len];").unwrap();
    writeln!(out, "    bra HAVE_KVL;").unwrap();
    writeln!(out, "LOAD_KVL:").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_b, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_kvl, %rd_tmp0;").unwrap();
    writeln!(out, "    ld.global.nc.u32 %r_kv_len, [%rd_tmp0];").unwrap();
    writeln!(out, "HAVE_KVL:").unwrap();
    writeln!(out, "    min.u32 %r_kv_len, %r_kv_len, %r_max_seq;").unwrap();

    // Load Q[b, hq, lane*E ..] into per-lane registers
    writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_b, %r_nh;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_hq;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp0, %rd_tmp0, {q_head_shift};").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_lane, {lane_q_shift};").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    add.u64 %rd_q, %rd_q, %rd_tmp0;").unwrap();
    if head_dim == 64 {
        writeln!(out, "    ld.global.nc.v2.f32 {{%f_q0, %f_q1}}, [%rd_q];").unwrap();
    } else {
        writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%f_q0, %f_q1, %f_q2, %f_q3}}, [%rd_q];"
        )
        .unwrap();
    }

    // Compute h_kv = h_q / gqa_ratio and initial K/V pointers at p = warp
    writeln!(out, "    div.u32 %r_hkv, %r_hq, %r_gqa;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_b, %r_max_seq;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_warp;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_nkv;").unwrap();
    writeln!(out, "    mul.lo.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_hkv;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp0, %rd_tmp0, {kv_head_shift};").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_lane, {lane_kv_shift};").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    add.u64 %rd_k, %rd_k, %rd_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_v, %rd_v, %rd_tmp0;").unwrap();

    // Pointer stride for p += 4: step_bytes = 4 * n_kv_heads * (head_dim * 2)
    writeln!(out, "    cvt.u64.u32 %rd_step, %r_nkv;").unwrap();
    writeln!(out, "    shl.b64 %rd_step, %rd_step, {kv_step_shift};").unwrap();

    // Initialize online softmax state (m in log2 space, l, acc[0..E])
    writeln!(out, "    mov.f32 %f_m, 0fFF800000;").unwrap();
    writeln!(out, "    mov.f32 %f_l, 0f00000000;").unwrap();
    for e in 0..elems_per_lane {
        writeln!(out, "    mov.f32 %f_a{e}, 0f00000000;").unwrap();
    }
    writeln!(out, "    mov.u32 %r_p, %r_warp;").unwrap();

    // Warp-uniform KV position loop: p = warp, warp + 4, ... < kv_len
    writeln!(out, "KV_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_p, %r_kv_len;").unwrap();
    writeln!(out, "    @%p0 bra KV_DONE;").unwrap();

    // Overlapped coalesced F16 K and V loads for memory-level parallelism
    if head_dim == 64 {
        writeln!(out, "    ld.global.nc.u32 %r_pk0, [%rd_k];").unwrap();
        writeln!(out, "    ld.global.nc.u32 %r_pv0, [%rd_v];").unwrap();
        writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_pk0;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k0, %h0;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k1, %h1;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_dot, %f_q0, %f_k0;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_dot, %f_q1, %f_k1, %f_dot;").unwrap();
    } else {
        writeln!(out, "    ld.global.nc.v2.u32 {{%r_pk0, %r_pk1}}, [%rd_k];").unwrap();
        writeln!(out, "    ld.global.nc.v2.u32 {{%r_pv0, %r_pv1}}, [%rd_v];").unwrap();
        writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_pk0;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k0, %h0;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k1, %h1;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_dot, %f_q0, %f_k0;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_dot, %f_q1, %f_k1, %f_dot;").unwrap();
        writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_pk1;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k0, %h0;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k1, %h1;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_dot, %f_q2, %f_k0, %f_dot;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_dot, %f_q3, %f_k1, %f_dot;").unwrap();
    }

    // Full-warp 32-lane butterfly reduction of dot product (matches flash_attention.rs PTX 7.8)
    for delta in [16u32, 8, 4, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, %f_dot;").unwrap();
        writeln!(
            out,
            "    shfl.sync.bfly.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_tmp0, %r_shfl;").unwrap();
        writeln!(out, "    add.rn.f32 %f_dot, %f_dot, %f_tmp0;").unwrap();
    }

    // Online softmax update in log2-space (NaN-safe for m = -inf on first iteration)
    writeln!(out, "    mul.rn.f32 %f_score, %f_dot, %f_scale_l2e;").unwrap();
    writeln!(out, "    max.f32 %f_mnew, %f_m, %f_score;").unwrap();
    writeln!(out, "    sub.rn.f32 %f_tmp0, %f_m, %f_mnew;").unwrap();
    writeln!(out, "    setp.eq.f32 %p_tmp, %f_m, %f_mnew;").unwrap();
    writeln!(out, "    selp.f32 %f_tmp0, 0f00000000, %f_tmp0, %p_tmp;").unwrap();
    writeln!(out, "    ex2.approx.ftz.f32 %f_alpha, %f_tmp0;").unwrap();
    writeln!(out, "    sub.rn.f32 %f_tmp1, %f_score, %f_mnew;").unwrap();
    writeln!(out, "    ex2.approx.ftz.f32 %f_beta, %f_tmp1;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_l, %f_l, %f_alpha, %f_beta;").unwrap();
    writeln!(out, "    mov.f32 %f_m, %f_mnew;").unwrap();

    // Unpack V (already in registers) and update acc[e] = acc[e] * alpha + beta * v[e]
    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_pv0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %f_k0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %f_k1, %h1;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_a0, %f_a0, %f_alpha;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_a0, %f_beta, %f_k0, %f_a0;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_a1, %f_a1, %f_alpha;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_a1, %f_beta, %f_k1, %f_a1;").unwrap();
    if head_dim == 128 {
        writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_pv1;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k0, %h0;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k1, %h1;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_a2, %f_a2, %f_alpha;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_a2, %f_beta, %f_k0, %f_a2;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_a3, %f_a3, %f_alpha;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_a3, %f_beta, %f_k1, %f_a3;").unwrap();
    }

    writeln!(out, "    add.u64 %rd_k, %rd_k, %rd_step;").unwrap();
    writeln!(out, "    add.u64 %rd_v, %rd_v, %rd_step;").unwrap();
    writeln!(out, "    add.u32 %r_p, %r_p, 4;").unwrap();
    writeln!(out, "    bra KV_LOOP;").unwrap();

    // ---- 4-Warp Bank-Conflict-Free SMEM Merge ----
    writeln!(out, "KV_DONE:").unwrap();
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    // Lane 0 of each warp writes (m_w, l_w) to smem[w*4] and smem[16 + w*4]
    writeln!(out, "    setp.eq.u32 %p0, %r_lane, 0;").unwrap();
    writeln!(out, "    @!%p0 bra SKIP_ML_ST;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_warp, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff], %f_m;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff+16], %f_l;").unwrap();
    writeln!(out, "SKIP_ML_ST:").unwrap();

    // Every lane writes acc[e] to smem[32 + w*(D*4) + e*128 + lane*4] (0 bank conflicts)
    writeln!(out, "    shl.b32 %r_soff, %r_warp, {warp_acc_shift};").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_lane, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tmp0;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_smem;").unwrap();
    for e in 0..elems_per_lane {
        let off = 32 + e * 128;
        writeln!(out, "    st.shared.f32 [%r_soff+{off}], %f_a{e};").unwrap();
    }
    writeln!(out, "    bar.sync 0;").unwrap();

    // Warp 0 merges all 4 warps and writes out[b, hq, lane*E ..]
    writeln!(out, "    setp.ne.u32 %p0, %r_warp, 0;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();

    // Broadcast-load m_0..m_3 and l_0..l_3 across all 32 lanes of warp 0 (0 bank conflicts)
    writeln!(out, "    ld.shared.f32 %f_m0, [%r_smem];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_m1, [%r_smem+4];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_m2, [%r_smem+8];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_m3, [%r_smem+12];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_l0, [%r_smem+16];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_l1, [%r_smem+20];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_l2, [%r_smem+24];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_l3, [%r_smem+28];").unwrap();

    writeln!(out, "    max.f32 %f_tmp0, %f_m0, %f_m1;").unwrap();
    writeln!(out, "    max.f32 %f_tmp1, %f_m2, %f_m3;").unwrap();
    writeln!(out, "    max.f32 %f_m, %f_tmp0, %f_tmp1;").unwrap();

    writeln!(out, "    mov.f32 %f_l, 0f00000000;").unwrap();
    for e in 0..elems_per_lane {
        writeln!(out, "    mov.f32 %f_a{e}, 0f00000000;").unwrap();
    }

    // %r_soff = smem + lane * 4 (warp 0's lane slice base; already holds this when warp == 0!)
    writeln!(out, "    shl.b32 %r_tmp0, %r_lane, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_tmp0;").unwrap();

    for w in 0..4u32 {
        // w_scale = (l_w == 0.0) ? 0.0 : ex2(m_w - m_global)  (NaN-safe for empty warps)
        writeln!(out, "    sub.rn.f32 %f_tmp0, %f_m{w}, %f_m;").unwrap();
        writeln!(out, "    ex2.approx.ftz.f32 %f_alpha, %f_tmp0;").unwrap();
        writeln!(out, "    setp.eq.f32 %p_tmp, %f_l{w}, 0f00000000;").unwrap();
        writeln!(out, "    selp.f32 %f_alpha, 0f00000000, %f_alpha, %p_tmp;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_l, %f_l{w}, %f_alpha, %f_l;").unwrap();
        for e in 0..elems_per_lane {
            let off = 32 + w * warp_acc_bytes + e * 128;
            writeln!(out, "    ld.shared.f32 %f_tmp1, [%r_soff+{off}];").unwrap();
            writeln!(out, "    fma.rn.f32 %f_a{e}, %f_tmp1, %f_alpha, %f_a{e};").unwrap();
        }
    }

    // Normalize by l_total (safe 0.0 when kv_len == 0)
    writeln!(out, "    setp.gt.f32 %p_tmp, %f_l, 0f00000000;").unwrap();
    writeln!(out, "    div.rn.f32 %f_inv_l, 0f3F800000, %f_l;").unwrap();
    writeln!(out, "    selp.f32 %f_inv_l, %f_inv_l, 0f00000000, %p_tmp;").unwrap();
    for e in 0..elems_per_lane {
        writeln!(out, "    mul.rn.f32 %f_a{e}, %f_a{e}, %f_inv_l;").unwrap();
    }

    // Compute out[b, hq, lane*E ..] pointer in warp 0 only (keeps %rd_out out of KV_LOOP)
    writeln!(out, "    mov.u32 %r_hq, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_b, %ctaid.y;").unwrap();
    writeln!(out, "    ld.param.u32 %r_nh, [p_n_heads];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_b, %r_nh;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_hq;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp0, %rd_tmp0, {q_head_shift};").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_lane, {lane_q_shift};").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    add.u64 %rd_out, %rd_out, %rd_tmp0;").unwrap();

    if head_dim == 64 {
        writeln!(out, "    st.global.v2.f32 [%rd_out], {{%f_a0, %f_a1}};").unwrap();
    } else {
        writeln!(
            out,
            "    st.global.v4.f32 [%rd_out], {{%f_a0, %f_a1, %f_a2, %f_a3}};"
        )
        .unwrap();
    }

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    Ok(out)
}

/// Runtime launch arguments for [`DecodeAttnGqaF16KvKernel`].
#[derive(Debug, Clone, Copy)]
pub struct DecodeAttnGqaF16KvLaunchArgs {
    /// Query tensor `[batch, n_heads, head_dim]` (`F32`).
    pub q: BufferSlice,
    /// FP16 key cache `[batch, max_seq, n_kv_heads, head_dim]` (`F16`).
    pub k_cache: BufferSlice,
    /// FP16 value cache `[batch, max_seq, n_kv_heads, head_dim]` (`F16`).
    pub v_cache: BufferSlice,
    /// Attention output tensor `[batch, n_heads, head_dim]` (`F32`).
    pub out: BufferSlice,
    /// Optional per-sequence active KV lengths `u32[batch]`.
    /// When `None`, every batch item uses uniform `kv_len`.
    pub kv_lens: Option<BufferSlice>,
    pub batch: u32,
    pub max_seq: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    /// Uniform active KV length used when `kv_lens` is `None`.
    pub kv_len: u32,
    /// Softmax attention scale (default: `1.0 / (head_dim as f32).sqrt()`).
    pub scale: f32,
}

impl DecodeAttnGqaF16KvLaunchArgs {
    /// Convenience constructor using default `scale = 1.0 / sqrt(head_dim)` and uniform `kv_len`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        out: BufferSlice,
        batch: u32,
        max_seq: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        kv_len: u32,
    ) -> Self {
        Self {
            q,
            k_cache,
            v_cache,
            out,
            kv_lens: None,
            batch,
            max_seq,
            n_heads,
            n_kv_heads,
            kv_len,
            scale: 1.0 / (head_dim as f32).sqrt(),
        }
    }
}

/// Compiled `DecodeAttnGqaF16KvKernel` for single-step GQA causal decode over FP16 KV caches.
#[derive(Debug, Clone)]
pub struct DecodeAttnGqaF16KvKernel {
    ptx: String,
    kernel: PtxKernel,
    head_dim: u32,
    smem_bytes: u32,
    target: TargetArch,
}

impl DecodeAttnGqaF16KvKernel {
    /// Generates PTX and JIT-compiles `decode_attn_gqa_f16kv_d{head_dim}` for `(target, head_dim)`.
    pub fn compile(ctx: &DeviceContext, target: TargetArch, head_dim: u32) -> Result<Self> {
        let ptx = emit_decode_attn_gqa_f16kv_ptx(target, head_dim)?;
        let entry = decode_attn_kernel_name(head_dim);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(&entry)?;
        let smem_bytes = kernel
            .jit_stats()
            .smem_bytes
            .unwrap_or_else(|| decode_attn_smem_bytes(head_dim));
        Ok(Self {
            ptx,
            kernel,
            head_dim,
            smem_bytes,
            target,
        })
    }

    #[inline]
    pub fn ptx(&self) -> &str {
        &self.ptx
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(
            self.target,
            DECODE_ATTN_THREADS,
            self.jit_stats(),
            self.smem_bytes,
        )
    }

    #[inline]
    pub fn smem_bytes(&self) -> u32 {
        self.smem_bytes
    }

    #[inline]
    pub fn head_dim(&self) -> u32 {
        self.head_dim
    }

    #[inline]
    pub fn target(&self) -> TargetArch {
        self.target
    }

    /// Validates dimensions/buffers and launches `decode_attn_gqa_f16kv_d{head_dim}` asynchronously.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &DecodeAttnGqaF16KvLaunchArgs,
    ) -> Result<()> {
        self.launch_split_arenas(arena, arena, stream, args)
    }

    /// Like [`Self::launch`], but resolves `q`, `out`, and `kv_lens` from `work_arena`
    /// while resolving `k_cache` and `v_cache` from a separate `kv_arena` (for ephemeral KV caches).
    pub fn launch_split_arenas(
        &self,
        work_arena: &VramArena,
        kv_arena: &VramArena,
        stream: &GpuStream,
        args: &DecodeAttnGqaF16KvLaunchArgs,
    ) -> Result<()> {
        if args.n_heads == 0 || args.n_kv_heads == 0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "decode_attn_gqa_f16kv requires n_heads > 0 and n_kv_heads > 0, got ({}, {})",
                args.n_heads, args.n_kv_heads
            )));
        }
        if !args.n_heads.is_multiple_of(args.n_kv_heads) {
            return Err(CodegenError::InvalidLaunch(format!(
                "decode_attn_gqa_f16kv requires n_heads ({}) divisible by n_kv_heads ({})",
                args.n_heads, args.n_kv_heads
            )));
        }
        if !args.scale.is_finite() {
            return Err(CodegenError::InvalidLaunch(format!(
                "decode_attn_gqa_f16kv requires finite scale, got {}",
                args.scale
            )));
        }
        if args.batch == 0 {
            return Ok(());
        }
        if args.batch > 65_535 {
            return Err(CodegenError::InvalidLaunch(format!(
                "decode_attn_gqa_f16kv batch ({}) exceeds CUDA gridDim.y limit (65535)",
                args.batch
            )));
        }
        if args.kv_lens.is_none() && args.kv_len > args.max_seq {
            return Err(CodegenError::InvalidLaunch(format!(
                "decode_attn_gqa_f16kv kv_len ({}) exceeds max_seq ({})",
                args.kv_len, args.max_seq
            )));
        }

        let b_usize = args.batch as usize;
        let max_seq_usize = args.max_seq as usize;
        let nh_usize = args.n_heads as usize;
        let nkv_usize = args.n_kv_heads as usize;
        let hd_usize = self.head_dim as usize;

        let q_out_bytes = b_usize
            .checked_mul(nh_usize)
            .and_then(|v| v.checked_mul(hd_usize))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| CodegenError::InvalidLaunch("q/out byte size overflow".into()))?;
        let kv_bytes = b_usize
            .checked_mul(max_seq_usize)
            .and_then(|v| v.checked_mul(nkv_usize))
            .and_then(|v| v.checked_mul(hd_usize))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| CodegenError::InvalidLaunch("kv_cache byte size overflow".into()))?;

        check_slice_len("q", args.q, q_out_bytes)?;
        check_slice_len("out", args.out, q_out_bytes)?;
        check_slice_len("k_cache", args.k_cache, kv_bytes)?;
        check_slice_len("v_cache", args.v_cache, kv_bytes)?;

        let q_align = if self.head_dim == 64 { 8u64 } else { 16u64 };
        let kv_align = if self.head_dim == 64 { 4u64 } else { 8u64 };

        let mut p_q = work_arena.device_ptr(args.q)?;
        let mut p_k_cache = kv_arena.device_ptr(args.k_cache)?;
        let mut p_v_cache = kv_arena.device_ptr(args.v_cache)?;
        let mut p_out = work_arena.device_ptr(args.out)?;
        check_align("q", p_q, q_align)?;
        check_align("out", p_out, q_align)?;
        check_align("k_cache", p_k_cache, kv_align)?;
        check_align("v_cache", p_v_cache, kv_align)?;

        let mut p_kv_lens: u64 = match args.kv_lens {
            Some(kvl) => {
                let kvl_bytes = b_usize.checked_mul(4).ok_or_else(|| {
                    CodegenError::InvalidLaunch("kv_lens byte size overflow".into())
                })?;
                check_slice_len("kv_lens", kvl, kvl_bytes)?;
                let ptr = work_arena.device_ptr(kvl)?;
                check_align("kv_lens", ptr, 4)?;
                ptr
            }
            None => 0,
        };

        let mut max_seq = args.max_seq;
        let mut n_heads = args.n_heads;
        let mut n_kv_heads = args.n_kv_heads;
        let mut gqa_ratio = args.n_heads / args.n_kv_heads;
        let mut kv_len = args.kv_len;
        let mut scale_l2e = (args.scale as f64 * std::f64::consts::LOG2_E) as f32;

        let mut params: [*mut c_void; 11] = [
            (&mut p_q as *mut u64).cast(),
            (&mut p_k_cache as *mut u64).cast(),
            (&mut p_v_cache as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut p_kv_lens as *mut u64).cast(),
            (&mut max_seq as *mut u32).cast(),
            (&mut n_heads as *mut u32).cast(),
            (&mut n_kv_heads as *mut u32).cast(),
            (&mut gqa_ratio as *mut u32).cast(),
            (&mut kv_len as *mut u32).cast(),
            (&mut scale_l2e as *mut f32).cast(),
        ];

        unsafe {
            self.kernel.launch(
                stream,
                [args.n_heads, args.batch, 1],
                [DECODE_ATTN_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 2b. ChunkedCausalAttnGqaF16KvKernel (Chunked Prefill GQA Causal Attention over F16 KV Cache)
// ============================================================================

/// Emit PTX `.version 7.8` for [`ChunkedCausalAttnGqaF16KvKernel`] targeting `sm_61` or `sm_52`
/// for `head_dim ∈ {64, 128}`.
///
/// - Entry name: `chunked_causal_attn_gqa_f16kv_d{head_dim}`.
/// - Grid: `[n_heads, cur_t, 1]`, Block: `[128, 1, 1]` (`4` warps).
/// - For query row `t = %ctaid.y` (`0..cur_t`) and query head `hq = %ctaid.x` (`0..n_heads`),
///   computes exact causal GQA attention over positions `0 .. min(pos_offset + t + 1, max_seq)`
///   of the batch-1 FP16 KV cache (`[1, max_seq, n_kv_heads, head_dim]`).
/// - Uses the exact same warp-parallel 4-warp log2-space online softmax + bank-conflict-free SMEM
///   merge (`1,056 B` for `D_h = 64`, `2,080 B` for `D_h = 128`) as [`DecodeAttnGqaF16KvKernel`],
///   guaranteeing `0` register spills, `0 B` stack frame, and `100%` occupancy on `sm_61` & `sm_52`.
pub fn emit_chunked_causal_attn_gqa_f16kv_ptx(target: TargetArch, head_dim: u32) -> Result<String> {
    validate_head_dim_config(head_dim)?;

    let entry = chunked_causal_attn_kernel_name(head_dim);
    let elems_per_lane = head_dim / 32; // 2 for D=64, 4 for D=128
    let smem_bytes = decode_attn_smem_bytes(head_dim);
    let q_head_shift: u32 = if head_dim == 64 { 8 } else { 9 }; // D*4: 256 (<<8), 512 (<<9)
    let lane_q_shift: u32 = if head_dim == 64 { 3 } else { 4 }; // E*4: 8 (<<3), 16 (<<4)
    let kv_head_shift: u32 = if head_dim == 64 { 7 } else { 8 }; // D*2: 128 (<<7), 256 (<<8)
    let lane_kv_shift: u32 = if head_dim == 64 { 2 } else { 3 }; // E*2: 4 (<<2), 8 (<<3)
    let kv_step_shift: u32 = kv_head_shift + 2; // 4 * n_kv * (D*2): <<9 (512) or <<10 (1024)
    let warp_acc_shift: u32 = if head_dim == 64 { 8 } else { 9 }; // D*4: 256 B or 512 B per warp
    let warp_acc_bytes: u32 = head_dim * 4;

    let mut out = String::with_capacity(6144);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {entry}(").unwrap();
    writeln!(out, "    .param .u64 p_q,").unwrap();
    writeln!(out, "    .param .u64 p_k_cache,").unwrap();
    writeln!(out, "    .param .u64 p_v_cache,").unwrap();
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u32 p_cur_t,").unwrap();
    writeln!(out, "    .param .u32 p_pos_offset,").unwrap();
    writeln!(out, "    .param .u32 p_max_seq,").unwrap();
    writeln!(out, "    .param .u32 p_n_heads,").unwrap();
    writeln!(out, "    .param .u32 p_n_kv_heads,").unwrap();
    writeln!(out, "    .param .u32 p_gqa_ratio,").unwrap();
    writeln!(out, "    .param .f32 p_scale_l2e").unwrap();
    writeln!(out, ") {{").unwrap();
    writeln!(out, "    .shared .align 16 .b8 smem[{smem_bytes}];").unwrap();

    writeln!(out, "    .reg .pred %p0, %p_tmp;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_hq, %r_t, %r_lane, %r_warp, %r_smem, %r_soff;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_max_seq, %r_nh, %r_nkv, %r_gqa, %r_hkv, %r_kv_len, %r_p, %r_shfl, %r_tmp0;"
    )
    .unwrap();
    if head_dim == 64 {
        writeln!(out, "    .reg .u32 %r_pk0, %r_pv0;").unwrap();
    } else {
        writeln!(out, "    .reg .u32 %r_pk0, %r_pk1, %r_pv0, %r_pv1;").unwrap();
    }
    writeln!(out, "    .reg .b16 %h0, %h1;").unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_q, %rd_k, %rd_v, %rd_out, %rd_step, %rd_tmp0, %rd_tmp1;"
    )
    .unwrap();
    if head_dim == 64 {
        writeln!(out, "    .reg .f32 %f_q0, %f_q1, %f_a0, %f_a1;").unwrap();
    } else {
        writeln!(
            out,
            "    .reg .f32 %f_q0, %f_q1, %f_q2, %f_q3, %f_a0, %f_a1, %f_a2, %f_a3;"
        )
        .unwrap();
    }
    writeln!(
        out,
        "    .reg .f32 %f_k0, %f_k1, %f_scale_l2e, %f_dot, %f_score, %f_m, %f_l;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %f_mnew, %f_alpha, %f_beta, %f_inv_l, %f_tmp0, %f_tmp1;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .f32 %f_m0, %f_m1, %f_m2, %f_m3, %f_l0, %f_l1, %f_l2, %f_l3;"
    )
    .unwrap();

    // Thread/block indices: hq = ctaid.x, t = ctaid.y
    writeln!(out, "    mov.u32 %r_t, %ctaid.y;").unwrap();
    writeln!(out, "    ld.param.u32 %r_tmp0, [p_cur_t];").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_t, %r_tmp0;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_hq, %ctaid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_q, [p_q];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_k, [p_k_cache];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_v, [p_v_cache];").unwrap();
    writeln!(out, "    ld.param.u32 %r_max_seq, [p_max_seq];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nh, [p_n_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nkv, [p_n_kv_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_gqa, [p_gqa_ratio];").unwrap();
    writeln!(out, "    ld.param.f32 %f_scale_l2e, [p_scale_l2e];").unwrap();

    // Causal KV range for query row t: 0 .. min(pos_offset + t + 1, max_seq)
    writeln!(out, "    ld.param.u32 %r_tmp0, [p_pos_offset];").unwrap();
    writeln!(out, "    add.u32 %r_kv_len, %r_tmp0, %r_t;").unwrap();
    writeln!(out, "    add.u32 %r_kv_len, %r_kv_len, 1;").unwrap();
    writeln!(out, "    min.u32 %r_kv_len, %r_kv_len, %r_max_seq;").unwrap();

    // Load Q[t, hq, lane*E ..] into per-lane registers
    writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_t, %r_nh;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_hq;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp0, %rd_tmp0, {q_head_shift};").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_lane, {lane_q_shift};").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    add.u64 %rd_q, %rd_q, %rd_tmp0;").unwrap();
    if head_dim == 64 {
        writeln!(out, "    ld.global.nc.v2.f32 {{%f_q0, %f_q1}}, [%rd_q];").unwrap();
    } else {
        writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%f_q0, %f_q1, %f_q2, %f_q3}}, [%rd_q];"
        )
        .unwrap();
    }

    // Compute h_kv = h_q / gqa_ratio and initial batch-1 K/V pointers at p = warp
    writeln!(out, "    div.u32 %r_hkv, %r_hq, %r_gqa;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_warp, %r_nkv;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_hkv;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp0, %rd_tmp0, {kv_head_shift};").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_lane, {lane_kv_shift};").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    add.u64 %rd_k, %rd_k, %rd_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_v, %rd_v, %rd_tmp0;").unwrap();

    // Pointer stride for p += 4: step_bytes = 4 * n_kv_heads * (head_dim * 2)
    writeln!(out, "    cvt.u64.u32 %rd_step, %r_nkv;").unwrap();
    writeln!(out, "    shl.b64 %rd_step, %rd_step, {kv_step_shift};").unwrap();

    // Initialize online softmax state (m in log2 space, l, acc[0..E])
    writeln!(out, "    mov.f32 %f_m, 0fFF800000;").unwrap();
    writeln!(out, "    mov.f32 %f_l, 0f00000000;").unwrap();
    for e in 0..elems_per_lane {
        writeln!(out, "    mov.f32 %f_a{e}, 0f00000000;").unwrap();
    }
    writeln!(out, "    mov.u32 %r_p, %r_warp;").unwrap();

    // Warp-uniform KV position loop: p = warp, warp + 4, ... < kv_len
    writeln!(out, "KV_LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_p, %r_kv_len;").unwrap();
    writeln!(out, "    @%p0 bra KV_DONE;").unwrap();

    if head_dim == 64 {
        writeln!(out, "    ld.global.nc.u32 %r_pk0, [%rd_k];").unwrap();
        writeln!(out, "    ld.global.nc.u32 %r_pv0, [%rd_v];").unwrap();
        writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_pk0;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k0, %h0;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k1, %h1;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_dot, %f_q0, %f_k0;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_dot, %f_q1, %f_k1, %f_dot;").unwrap();
    } else {
        writeln!(out, "    ld.global.nc.v2.u32 {{%r_pk0, %r_pk1}}, [%rd_k];").unwrap();
        writeln!(out, "    ld.global.nc.v2.u32 {{%r_pv0, %r_pv1}}, [%rd_v];").unwrap();
        writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_pk0;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k0, %h0;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k1, %h1;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_dot, %f_q0, %f_k0;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_dot, %f_q1, %f_k1, %f_dot;").unwrap();
        writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_pk1;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k0, %h0;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k1, %h1;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_dot, %f_q2, %f_k0, %f_dot;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_dot, %f_q3, %f_k1, %f_dot;").unwrap();
    }

    for delta in [16u32, 8, 4, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, %f_dot;").unwrap();
        writeln!(
            out,
            "    shfl.sync.bfly.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_tmp0, %r_shfl;").unwrap();
        writeln!(out, "    add.rn.f32 %f_dot, %f_dot, %f_tmp0;").unwrap();
    }

    writeln!(out, "    mul.rn.f32 %f_score, %f_dot, %f_scale_l2e;").unwrap();
    writeln!(out, "    max.f32 %f_mnew, %f_m, %f_score;").unwrap();
    writeln!(out, "    sub.rn.f32 %f_tmp0, %f_m, %f_mnew;").unwrap();
    writeln!(out, "    setp.eq.f32 %p_tmp, %f_m, %f_mnew;").unwrap();
    writeln!(out, "    selp.f32 %f_tmp0, 0f00000000, %f_tmp0, %p_tmp;").unwrap();
    writeln!(out, "    ex2.approx.ftz.f32 %f_alpha, %f_tmp0;").unwrap();
    writeln!(out, "    sub.rn.f32 %f_tmp1, %f_score, %f_mnew;").unwrap();
    writeln!(out, "    ex2.approx.ftz.f32 %f_beta, %f_tmp1;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_l, %f_l, %f_alpha, %f_beta;").unwrap();
    writeln!(out, "    mov.f32 %f_m, %f_mnew;").unwrap();

    writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_pv0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %f_k0, %h0;").unwrap();
    writeln!(out, "    cvt.f32.f16 %f_k1, %h1;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_a0, %f_a0, %f_alpha;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_a0, %f_beta, %f_k0, %f_a0;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_a1, %f_a1, %f_alpha;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_a1, %f_beta, %f_k1, %f_a1;").unwrap();
    if head_dim == 128 {
        writeln!(out, "    mov.b32 {{%h0, %h1}}, %r_pv1;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k0, %h0;").unwrap();
        writeln!(out, "    cvt.f32.f16 %f_k1, %h1;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_a2, %f_a2, %f_alpha;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_a2, %f_beta, %f_k0, %f_a2;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_a3, %f_a3, %f_alpha;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_a3, %f_beta, %f_k1, %f_a3;").unwrap();
    }

    writeln!(out, "    add.u64 %rd_k, %rd_k, %rd_step;").unwrap();
    writeln!(out, "    add.u64 %rd_v, %rd_v, %rd_step;").unwrap();
    writeln!(out, "    add.u32 %r_p, %r_p, 4;").unwrap();
    writeln!(out, "    bra KV_LOOP;").unwrap();

    // ---- 4-Warp Bank-Conflict-Free SMEM Merge ----
    writeln!(out, "KV_DONE:").unwrap();
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    and.b32 %r_lane, %r_tid, 31;").unwrap();
    writeln!(out, "    shr.u32 %r_warp, %r_tid, 5;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();

    writeln!(out, "    setp.eq.u32 %p0, %r_lane, 0;").unwrap();
    writeln!(out, "    @!%p0 bra SKIP_ML_ST;").unwrap();
    writeln!(out, "    shl.b32 %r_soff, %r_warp, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_soff;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff], %f_m;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_soff+16], %f_l;").unwrap();
    writeln!(out, "SKIP_ML_ST:").unwrap();

    writeln!(out, "    shl.b32 %r_soff, %r_warp, {warp_acc_shift};").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_lane, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_tmp0;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_soff, %r_smem;").unwrap();
    for e in 0..elems_per_lane {
        let off = 32 + e * 128;
        writeln!(out, "    st.shared.f32 [%r_soff+{off}], %f_a{e};").unwrap();
    }
    writeln!(out, "    bar.sync 0;").unwrap();

    writeln!(out, "    setp.ne.u32 %p0, %r_warp, 0;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();

    writeln!(out, "    ld.shared.f32 %f_m0, [%r_smem];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_m1, [%r_smem+4];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_m2, [%r_smem+8];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_m3, [%r_smem+12];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_l0, [%r_smem+16];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_l1, [%r_smem+20];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_l2, [%r_smem+24];").unwrap();
    writeln!(out, "    ld.shared.f32 %f_l3, [%r_smem+28];").unwrap();

    writeln!(out, "    max.f32 %f_tmp0, %f_m0, %f_m1;").unwrap();
    writeln!(out, "    max.f32 %f_tmp1, %f_m2, %f_m3;").unwrap();
    writeln!(out, "    max.f32 %f_m, %f_tmp0, %f_tmp1;").unwrap();

    writeln!(out, "    mov.f32 %f_l, 0f00000000;").unwrap();
    for e in 0..elems_per_lane {
        writeln!(out, "    mov.f32 %f_a{e}, 0f00000000;").unwrap();
    }

    writeln!(out, "    shl.b32 %r_tmp0, %r_lane, 2;").unwrap();
    writeln!(out, "    add.u32 %r_soff, %r_smem, %r_tmp0;").unwrap();

    for w in 0..4u32 {
        writeln!(out, "    sub.rn.f32 %f_tmp0, %f_m{w}, %f_m;").unwrap();
        writeln!(out, "    ex2.approx.ftz.f32 %f_alpha, %f_tmp0;").unwrap();
        writeln!(out, "    setp.eq.f32 %p_tmp, %f_l{w}, 0f00000000;").unwrap();
        writeln!(out, "    selp.f32 %f_alpha, 0f00000000, %f_alpha, %p_tmp;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_l, %f_l{w}, %f_alpha, %f_l;").unwrap();
        for e in 0..elems_per_lane {
            let off = 32 + w * warp_acc_bytes + e * 128;
            writeln!(out, "    ld.shared.f32 %f_tmp1, [%r_soff+{off}];").unwrap();
            writeln!(out, "    fma.rn.f32 %f_a{e}, %f_tmp1, %f_alpha, %f_a{e};").unwrap();
        }
    }

    writeln!(out, "    setp.gt.f32 %p_tmp, %f_l, 0f00000000;").unwrap();
    writeln!(out, "    div.rn.f32 %f_inv_l, 0f3F800000, %f_l;").unwrap();
    writeln!(out, "    selp.f32 %f_inv_l, %f_inv_l, 0f00000000, %p_tmp;").unwrap();
    for e in 0..elems_per_lane {
        writeln!(out, "    mul.rn.f32 %f_a{e}, %f_a{e}, %f_inv_l;").unwrap();
    }

    // Compute out[t, hq, lane*E ..] pointer in warp 0 only
    writeln!(out, "    mov.u32 %r_hq, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_t, %ctaid.y;").unwrap();
    writeln!(out, "    ld.param.u32 %r_nh, [p_n_heads];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_tmp0, %r_t, %r_nh;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_hq;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp0, %rd_tmp0, {q_head_shift};").unwrap();
    writeln!(out, "    shl.b32 %r_tmp0, %r_lane, {lane_q_shift};").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp1, %r_tmp0;").unwrap();
    writeln!(out, "    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;").unwrap();
    writeln!(out, "    add.u64 %rd_out, %rd_out, %rd_tmp0;").unwrap();

    if head_dim == 64 {
        writeln!(out, "    st.global.v2.f32 [%rd_out], {{%f_a0, %f_a1}};").unwrap();
    } else {
        writeln!(
            out,
            "    st.global.v4.f32 [%rd_out], {{%f_a0, %f_a1, %f_a2, %f_a3}};"
        )
        .unwrap();
    }

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    Ok(out)
}

/// Runtime launch arguments for [`ChunkedCausalAttnGqaF16KvKernel`].
#[derive(Debug, Clone, Copy)]
pub struct ChunkedCausalAttnGqaF16KvLaunchArgs {
    /// Query tensor `[cur_t, n_heads, head_dim]` (`F32`).
    pub q: BufferSlice,
    /// FP16 key cache `[1, max_seq, n_kv_heads, head_dim]` (`F16`).
    pub k_cache: BufferSlice,
    /// FP16 value cache `[1, max_seq, n_kv_heads, head_dim]` (`F16`).
    pub v_cache: BufferSlice,
    /// Attention output tensor `[cur_t, n_heads, head_dim]` (`F32`).
    pub out: BufferSlice,
    /// Number of query rows in this prefill chunk.
    pub cur_t: u32,
    /// Starting KV-cache position for query row `0` (row `t` attends to `0 .. pos_offset + t + 1`).
    pub pos_offset: u32,
    /// Capacity of the KV cache along the sequence dimension.
    pub max_seq: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    /// Softmax attention scale (default: `1.0 / (head_dim as f32).sqrt()`).
    pub scale: f32,
}

impl ChunkedCausalAttnGqaF16KvLaunchArgs {
    /// Convenience constructor using default `scale = 1.0 / sqrt(head_dim)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        out: BufferSlice,
        cur_t: u32,
        pos_offset: u32,
        max_seq: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
    ) -> Self {
        Self {
            q,
            k_cache,
            v_cache,
            out,
            cur_t,
            pos_offset,
            max_seq,
            n_heads,
            n_kv_heads,
            scale: 1.0 / (head_dim as f32).sqrt(),
        }
    }
}

/// Compiled `ChunkedCausalAttnGqaF16KvKernel` for chunked prefill GQA causal attention over
/// batch-1 FP16 KV caches.
#[derive(Debug, Clone)]
pub struct ChunkedCausalAttnGqaF16KvKernel {
    ptx: String,
    kernel: PtxKernel,
    head_dim: u32,
    smem_bytes: u32,
    target: TargetArch,
}

impl ChunkedCausalAttnGqaF16KvKernel {
    /// Generates PTX and JIT-compiles `chunked_causal_attn_gqa_f16kv_d{head_dim}` for
    /// `(target, head_dim)`.
    pub fn compile(ctx: &DeviceContext, target: TargetArch, head_dim: u32) -> Result<Self> {
        let ptx = emit_chunked_causal_attn_gqa_f16kv_ptx(target, head_dim)?;
        let entry = chunked_causal_attn_kernel_name(head_dim);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(&entry)?;
        let smem_bytes = kernel
            .jit_stats()
            .smem_bytes
            .unwrap_or_else(|| decode_attn_smem_bytes(head_dim));
        Ok(Self {
            ptx,
            kernel,
            head_dim,
            smem_bytes,
            target,
        })
    }

    #[inline]
    pub fn ptx(&self) -> &str {
        &self.ptx
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(
            self.target,
            DECODE_ATTN_THREADS,
            self.jit_stats(),
            self.smem_bytes,
        )
    }

    #[inline]
    pub fn smem_bytes(&self) -> u32 {
        self.smem_bytes
    }

    #[inline]
    pub fn head_dim(&self) -> u32 {
        self.head_dim
    }

    #[inline]
    pub fn target(&self) -> TargetArch {
        self.target
    }

    /// Validates dimensions/buffers and launches `chunked_causal_attn_gqa_f16kv_d{head_dim}`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &ChunkedCausalAttnGqaF16KvLaunchArgs,
    ) -> Result<()> {
        self.launch_split_arenas(arena, arena, stream, args)
    }

    /// Like [`Self::launch`], resolving `q` and `out` from `work_arena` and `k_cache`/`v_cache`
    /// from a separate `kv_arena` (e.g. a persistent [`crate::DecodeSession`] KV cache).
    pub fn launch_split_arenas(
        &self,
        work_arena: &VramArena,
        kv_arena: &VramArena,
        stream: &GpuStream,
        args: &ChunkedCausalAttnGqaF16KvLaunchArgs,
    ) -> Result<()> {
        if args.n_heads == 0 || args.n_kv_heads == 0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "chunked_causal_attn_gqa_f16kv requires n_heads > 0 and n_kv_heads > 0, got ({}, {})",
                args.n_heads, args.n_kv_heads
            )));
        }
        if !args.n_heads.is_multiple_of(args.n_kv_heads) {
            return Err(CodegenError::InvalidLaunch(format!(
                "chunked_causal_attn_gqa_f16kv requires n_heads ({}) divisible by n_kv_heads ({})",
                args.n_heads, args.n_kv_heads
            )));
        }
        if !args.scale.is_finite() {
            return Err(CodegenError::InvalidLaunch(format!(
                "chunked_causal_attn_gqa_f16kv requires finite scale, got {}",
                args.scale
            )));
        }
        if args.cur_t == 0 {
            return Ok(());
        }
        if args.cur_t > 65_535 {
            return Err(CodegenError::InvalidLaunch(format!(
                "chunked_causal_attn_gqa_f16kv cur_t ({}) exceeds CUDA gridDim.y limit (65535)",
                args.cur_t
            )));
        }
        let end_pos = args.pos_offset.checked_add(args.cur_t).ok_or_else(|| {
            CodegenError::InvalidLaunch("chunked_causal_attn pos_offset + cur_t overflow".into())
        })?;
        if end_pos > args.max_seq {
            return Err(CodegenError::InvalidLaunch(format!(
                "chunked_causal_attn_gqa_f16kv pos_offset ({}) + cur_t ({}) = {end_pos} exceeds max_seq ({})",
                args.pos_offset, args.cur_t, args.max_seq
            )));
        }

        let cur_t_usize = args.cur_t as usize;
        let max_seq_usize = args.max_seq as usize;
        let nh_usize = args.n_heads as usize;
        let nkv_usize = args.n_kv_heads as usize;
        let hd_usize = self.head_dim as usize;

        let q_out_bytes = cur_t_usize
            .checked_mul(nh_usize)
            .and_then(|v| v.checked_mul(hd_usize))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| CodegenError::InvalidLaunch("q/out byte size overflow".into()))?;
        let kv_bytes = max_seq_usize
            .checked_mul(nkv_usize)
            .and_then(|v| v.checked_mul(hd_usize))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| CodegenError::InvalidLaunch("kv_cache byte size overflow".into()))?;

        check_slice_len("q", args.q, q_out_bytes)?;
        check_slice_len("out", args.out, q_out_bytes)?;
        check_slice_len("k_cache", args.k_cache, kv_bytes)?;
        check_slice_len("v_cache", args.v_cache, kv_bytes)?;

        let q_align = if self.head_dim == 64 { 8u64 } else { 16u64 };
        let kv_align = if self.head_dim == 64 { 4u64 } else { 8u64 };

        let mut p_q = work_arena.device_ptr(args.q)?;
        let mut p_k_cache = kv_arena.device_ptr(args.k_cache)?;
        let mut p_v_cache = kv_arena.device_ptr(args.v_cache)?;
        let mut p_out = work_arena.device_ptr(args.out)?;
        check_align("q", p_q, q_align)?;
        check_align("out", p_out, q_align)?;
        check_align("k_cache", p_k_cache, kv_align)?;
        check_align("v_cache", p_v_cache, kv_align)?;

        let mut cur_t = args.cur_t;
        let mut pos_offset = args.pos_offset;
        let mut max_seq = args.max_seq;
        let mut n_heads = args.n_heads;
        let mut n_kv_heads = args.n_kv_heads;
        let mut gqa_ratio = args.n_heads / args.n_kv_heads;
        let mut scale_l2e = (args.scale as f64 * std::f64::consts::LOG2_E) as f32;

        let mut params: [*mut c_void; 11] = [
            (&mut p_q as *mut u64).cast(),
            (&mut p_k_cache as *mut u64).cast(),
            (&mut p_v_cache as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut cur_t as *mut u32).cast(),
            (&mut pos_offset as *mut u32).cast(),
            (&mut max_seq as *mut u32).cast(),
            (&mut n_heads as *mut u32).cast(),
            (&mut n_kv_heads as *mut u32).cast(),
            (&mut gqa_ratio as *mut u32).cast(),
            (&mut scale_l2e as *mut f32).cast(),
        ];

        unsafe {
            self.kernel.launch(
                stream,
                [args.n_heads, args.cur_t, 1],
                [DECODE_ATTN_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 3. Exact FP64-Accumulated Pure-Rust CPU References
// ============================================================================

#[inline]
fn apply_rope_interleaved_pair_f64(
    x0: f32,
    x1: f32,
    pos: usize,
    pair_idx: usize,
    head_dim: usize,
    rope_theta: f64,
) -> (f32, f32) {
    let freq = rope_theta.powf(-2.0 * (pair_idx as f64) / (head_dim as f64));
    let angle = (pos as f64) * freq;
    let (s, c) = angle.sin_cos();
    let a = x0 as f64;
    let b = x1 as f64;
    ((a * c - b * s) as f32, (a * s + b * c) as f32)
}

/// Pure-Rust CPU reference for [`RopeSplitKvAppendF16Kernel`].
///
/// Splits packed `qkv [batch, cur_t, (n_heads + 2 * n_kv_heads) * head_dim]` (`F32`), applies
/// exact interleaved RoPE to `Q` and `K` (never `V`) when `apply_rope == true`, appends `K`/`V`
/// (quantized to IEEE 754 `F16` bits via round-to-nearest-even) in-place into `k_cache` and
/// `v_cache` (`[batch, max_seq, n_kv_heads, head_dim]`) at `pos = base_pos + t`, and returns
/// `q_out [batch, cur_t, n_heads, head_dim]` (`F32`).
#[allow(clippy::too_many_arguments)]
pub fn rope_split_kv_append_f16_cpu_ref(
    qkv: &[f32],
    k_cache: &mut [u16],
    v_cache: &mut [u16],
    batch: usize,
    cur_t: usize,
    pos_offset: usize,
    per_batch_pos: Option<&[u32]>,
    max_seq: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    apply_rope: bool,
) -> Result<Vec<f32>> {
    if head_dim != 64 && head_dim != 128 {
        return Err(CodegenError::InvalidLaunch(format!(
            "rope_split_kv_append_f16_cpu_ref supports head_dim 64 or 128, got {head_dim}"
        )));
    }
    if n_heads == 0 || n_kv_heads == 0 {
        return Err(CodegenError::InvalidLaunch(format!(
            "rope_split_kv_append_f16_cpu_ref requires n_heads > 0 and n_kv_heads > 0, got ({n_heads}, {n_kv_heads})"
        )));
    }
    if apply_rope && !(rope_theta > 0.0 && rope_theta.is_finite()) {
        return Err(CodegenError::InvalidLaunch(format!(
            "rope_split_kv_append_f16_cpu_ref requires positive finite rope_theta, got {rope_theta}"
        )));
    }
    if let Some(pbp) = per_batch_pos {
        if pbp.len() < batch {
            return Err(CodegenError::InvalidLaunch(format!(
                "per_batch_pos too small: len {} < batch {batch}",
                pbp.len()
            )));
        }
    }

    let qkv_dim = (n_heads + 2 * n_kv_heads)
        .checked_mul(head_dim)
        .ok_or_else(|| CodegenError::InvalidLaunch("qkv_dim overflow".into()))?;
    let qkv_req = batch
        .checked_mul(cur_t)
        .and_then(|v| v.checked_mul(qkv_dim))
        .ok_or_else(|| CodegenError::InvalidLaunch("qkv_req overflow".into()))?;
    let kv_req = batch
        .checked_mul(max_seq)
        .and_then(|v| v.checked_mul(n_kv_heads))
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| CodegenError::InvalidLaunch("kv_req overflow".into()))?;
    let q_out_len = batch
        .checked_mul(cur_t)
        .and_then(|v| v.checked_mul(n_heads))
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| CodegenError::InvalidLaunch("q_out_len overflow".into()))?;

    if qkv.len() < qkv_req {
        return Err(CodegenError::InvalidLaunch(format!(
            "qkv slice too small: {} < {qkv_req}",
            qkv.len()
        )));
    }
    if k_cache.len() < kv_req {
        return Err(CodegenError::InvalidLaunch(format!(
            "k_cache slice too small: {} < {kv_req}",
            k_cache.len()
        )));
    }
    if v_cache.len() < kv_req {
        return Err(CodegenError::InvalidLaunch(format!(
            "v_cache slice too small: {} < {kv_req}",
            v_cache.len()
        )));
    }

    let mut q_out = vec![0.0_f32; q_out_len];
    let half_d = head_dim / 2;
    let theta_f64 = rope_theta as f64;

    for b in 0..batch {
        let base_pos = per_batch_pos.map_or(pos_offset, |p| p[b] as usize);
        for t in 0..cur_t {
            let pos = base_pos + t;
            let tok_row = b * cur_t + t;
            let row_src = &qkv[tok_row * qkv_dim..(tok_row + 1) * qkv_dim];

            // Q -> q_out (F32, optional RoPE)
            for hq in 0..n_heads {
                let src_base = hq * head_dim;
                let dst_base = (tok_row * n_heads + hq) * head_dim;
                for p in 0..half_d {
                    let x0 = row_src[src_base + 2 * p];
                    let x1 = row_src[src_base + 2 * p + 1];
                    let (y0, y1) = if apply_rope {
                        apply_rope_interleaved_pair_f64(x0, x1, pos, p, head_dim, theta_f64)
                    } else {
                        (x0, x1)
                    };
                    q_out[dst_base + 2 * p] = y0;
                    q_out[dst_base + 2 * p + 1] = y1;
                }
            }

            if pos >= max_seq {
                continue;
            }

            // K -> k_cache (F16, optional RoPE) and V -> v_cache (F16, never rotated)
            let kv_tok_base = (b * max_seq + pos) * n_kv_heads;
            for hkv in 0..n_kv_heads {
                let k_src_base = (n_heads + hkv) * head_dim;
                let v_src_base = (n_heads + n_kv_heads + hkv) * head_dim;
                let kv_dst_base = (kv_tok_base + hkv) * head_dim;
                for p in 0..half_d {
                    let kx0 = row_src[k_src_base + 2 * p];
                    let kx1 = row_src[k_src_base + 2 * p + 1];
                    let (ky0, ky1) = if apply_rope {
                        apply_rope_interleaved_pair_f64(kx0, kx1, pos, p, head_dim, theta_f64)
                    } else {
                        (kx0, kx1)
                    };
                    k_cache[kv_dst_base + 2 * p] = f32_to_f16(ky0);
                    k_cache[kv_dst_base + 2 * p + 1] = f32_to_f16(ky1);

                    let vx0 = row_src[v_src_base + 2 * p];
                    let vx1 = row_src[v_src_base + 2 * p + 1];
                    v_cache[kv_dst_base + 2 * p] = f32_to_f16(vx0);
                    v_cache[kv_dst_base + 2 * p + 1] = f32_to_f16(vx1);
                }
            }
        }
    }

    Ok(q_out)
}

/// Exact FP64-accumulated pure-Rust CPU reference for [`DecodeAttnGqaF16KvKernel`].
///
/// Computes single-step GQA causal attention over FP16 KV caches:
/// `q [batch, n_heads, head_dim]` (`F32`), `k_cache` & `v_cache [batch, max_seq, n_kv_heads, head_dim]`
/// (`u16` IEEE 754 `F16` bits), returning `out [batch, n_heads, head_dim]` (`F32`).
/// Uses `kv_lens[b]` when `kv_lens` is `Some`, or uniform `kv_len` when `None` (clamped to `max_seq`).
#[allow(clippy::too_many_arguments)]
pub fn decode_attn_gqa_f16kv_cpu_ref(
    q: &[f32],
    k_cache: &[u16],
    v_cache: &[u16],
    batch: usize,
    max_seq: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_len: usize,
    kv_lens: Option<&[u32]>,
    scale: f32,
) -> Result<Vec<f32>> {
    if head_dim != 64 && head_dim != 128 {
        return Err(CodegenError::InvalidLaunch(format!(
            "decode_attn_gqa_f16kv_cpu_ref supports head_dim 64 or 128, got {head_dim}"
        )));
    }
    if n_heads == 0 || n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
        return Err(CodegenError::InvalidLaunch(format!(
            "decode_attn_gqa_f16kv_cpu_ref requires n_heads ({n_heads}) > 0, n_kv_heads ({n_kv_heads}) > 0, and n_heads % n_kv_heads == 0"
        )));
    }
    if !scale.is_finite() {
        return Err(CodegenError::InvalidLaunch(format!(
            "decode_attn_gqa_f16kv_cpu_ref requires finite scale, got {scale}"
        )));
    }
    if let Some(lens) = kv_lens {
        if lens.len() < batch {
            return Err(CodegenError::InvalidLaunch(format!(
                "kv_lens too small: len {} < batch {batch}",
                lens.len()
            )));
        }
    }

    let q_req = batch
        .checked_mul(n_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| CodegenError::InvalidLaunch("q_req overflow".into()))?;
    let kv_req = batch
        .checked_mul(max_seq)
        .and_then(|v| v.checked_mul(n_kv_heads))
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| CodegenError::InvalidLaunch("kv_req overflow".into()))?;

    if q.len() < q_req {
        return Err(CodegenError::InvalidLaunch(format!(
            "q slice too small: {} < {q_req}",
            q.len()
        )));
    }
    if k_cache.len() < kv_req {
        return Err(CodegenError::InvalidLaunch(format!(
            "k_cache slice too small: {} < {kv_req}",
            k_cache.len()
        )));
    }
    if v_cache.len() < kv_req {
        return Err(CodegenError::InvalidLaunch(format!(
            "v_cache slice too small: {} < {kv_req}",
            v_cache.len()
        )));
    }

    let gqa = n_heads / n_kv_heads;
    let scale_f64 = scale as f64;
    let mut out = vec![0.0_f32; q_req];

    for b in 0..batch {
        let active_len = kv_lens
            .map_or(kv_len, |lens| lens[b] as usize)
            .min(max_seq);
        if active_len == 0 {
            continue;
        }

        for hq in 0..n_heads {
            let hkv = hq / gqa;
            let q_base = (b * n_heads + hq) * head_dim;
            let q_slice = &q[q_base..q_base + head_dim];

            let mut scores = Vec::with_capacity(active_len);
            let mut max_score = f64::NEG_INFINITY;
            for p in 0..active_len {
                let kv_base = ((b * max_seq + p) * n_kv_heads + hkv) * head_dim;
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += (q_slice[d] as f64) * (f16_to_f32(k_cache[kv_base + d]) as f64);
                }
                let s = dot * scale_f64;
                if s > max_score {
                    max_score = s;
                }
                scores.push(s);
            }

            let mut sum_exp = 0.0_f64;
            let mut acc = vec![0.0_f64; head_dim];
            for (p, &s) in scores.iter().enumerate() {
                let w = (s - max_score).exp();
                sum_exp += w;
                let kv_base = ((b * max_seq + p) * n_kv_heads + hkv) * head_dim;
                for d in 0..head_dim {
                    acc[d] += w * (f16_to_f32(v_cache[kv_base + d]) as f64);
                }
            }

            let inv_l = 1.0 / sum_exp;
            for d in 0..head_dim {
                out[q_base + d] = (acc[d] * inv_l) as f32;
            }
        }
    }

    Ok(out)
}

/// Exact FP64-accumulated pure-Rust CPU reference for [`ChunkedCausalAttnGqaF16KvKernel`].
///
/// Computes causal GQA attention for `cur_t` query rows starting at `pos_offset`:
/// `q [cur_t, n_heads, head_dim]` (`F32`), `k_cache` & `v_cache [1, max_seq, n_kv_heads, head_dim]`
/// (`u16` IEEE 754 `F16` bits), returning `out [cur_t, n_heads, head_dim]` (`F32`), where query
/// row `t` attends causally over positions `0 .. min(pos_offset + t + 1, max_seq)`.
#[allow(clippy::too_many_arguments)]
pub fn chunked_causal_attn_gqa_f16kv_cpu_ref(
    q: &[f32],
    k_cache: &[u16],
    v_cache: &[u16],
    cur_t: usize,
    pos_offset: usize,
    max_seq: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<Vec<f32>> {
    if head_dim != 64 && head_dim != 128 {
        return Err(CodegenError::InvalidLaunch(format!(
            "chunked_causal_attn_gqa_f16kv_cpu_ref supports head_dim 64 or 128, got {head_dim}"
        )));
    }
    if n_heads == 0 || n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
        return Err(CodegenError::InvalidLaunch(format!(
            "chunked_causal_attn_gqa_f16kv_cpu_ref requires n_heads ({n_heads}) > 0, n_kv_heads ({n_kv_heads}) > 0, and n_heads % n_kv_heads == 0"
        )));
    }
    if !scale.is_finite() {
        return Err(CodegenError::InvalidLaunch(format!(
            "chunked_causal_attn_gqa_f16kv_cpu_ref requires finite scale, got {scale}"
        )));
    }

    let q_req = cur_t
        .checked_mul(n_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| CodegenError::InvalidLaunch("q_req overflow".into()))?;
    let kv_req = max_seq
        .checked_mul(n_kv_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| CodegenError::InvalidLaunch("kv_req overflow".into()))?;

    if q.len() < q_req {
        return Err(CodegenError::InvalidLaunch(format!(
            "q slice too small: {} < {q_req}",
            q.len()
        )));
    }
    if k_cache.len() < kv_req {
        return Err(CodegenError::InvalidLaunch(format!(
            "k_cache slice too small: {} < {kv_req}",
            k_cache.len()
        )));
    }
    if v_cache.len() < kv_req {
        return Err(CodegenError::InvalidLaunch(format!(
            "v_cache slice too small: {} < {kv_req}",
            v_cache.len()
        )));
    }

    let gqa = n_heads / n_kv_heads;
    let scale_f64 = scale as f64;
    let mut out = vec![0.0_f32; q_req];

    for t in 0..cur_t {
        let active_len = (pos_offset + t + 1).min(max_seq);
        if active_len == 0 {
            continue;
        }
        for hq in 0..n_heads {
            let hkv = hq / gqa;
            let q_base = (t * n_heads + hq) * head_dim;
            let q_slice = &q[q_base..q_base + head_dim];

            let mut scores = Vec::with_capacity(active_len);
            let mut max_score = f64::NEG_INFINITY;
            for p in 0..active_len {
                let kv_base = (p * n_kv_heads + hkv) * head_dim;
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += (q_slice[d] as f64) * (f16_to_f32(k_cache[kv_base + d]) as f64);
                }
                let s = dot * scale_f64;
                if s > max_score {
                    max_score = s;
                }
                scores.push(s);
            }

            let mut sum_exp = 0.0_f64;
            let mut acc = vec![0.0_f64; head_dim];
            for (p, &s) in scores.iter().enumerate() {
                let w = (s - max_score).exp();
                sum_exp += w;
                let kv_base = (p * n_kv_heads + hkv) * head_dim;
                for d in 0..head_dim {
                    acc[d] += w * (f16_to_f32(v_cache[kv_base + d]) as f64);
                }
            }

            let inv_l = 1.0 / sum_exp;
            for d in 0..head_dim {
                out[q_base + d] = (acc[d] * inv_l) as f32;
            }
        }
    }

    Ok(out)
}

// ============================================================================
// 4. PackedQkvQkNormKernel (In-Place Per-Head QK-RMSNorm for Qwen3)
// ============================================================================

/// Emit PTX `.version 7.8` for [`PackedQkvQkNormKernel`] targeting `sm_61` or `sm_52`
/// for `head_dim ∈ {64, 128}`.
///
/// - Entry name: `packed_qkv_qk_norm_d{head_dim}`.
/// - Grid: `[n_heads + n_kv_heads, num_tokens, 1]`, Block: `[32, 1, 1]` (`1` warp).
/// - Each CTA normalizes one Q head (`head_idx < n_heads`, using `p_q_norm`) or one K head
///   (`head_idx >= n_heads`, using `p_k_norm`) in-place inside packed
///   `qkv [num_tokens, (n_heads + 2 * n_kv_heads) * head_dim]`, leaving V heads untouched.
/// - Each lane owns `2` (`D = 64`) or `4` (`D = 128`) coalesced elements (`lane + k * 32`),
///   reduces `sum_sq` across the 32 lanes via `shfl.sync.bfly.b32`, and scales by
///   `rsqrt(sum_sq * (1 / head_dim) + eps) * gamma`.
/// - Uses `0 B` SMEM, `0` barriers, `<= 24` regs, `0` spills, `0 B` stack, `100%` occupancy.
pub fn emit_packed_qkv_qk_norm_ptx(target: TargetArch, head_dim: u32) -> Result<String> {
    validate_head_dim_config(head_dim)?;

    let entry = packed_qkv_qk_norm_kernel_name(head_dim);
    let head_shift: u32 = if head_dim == 64 { 6 } else { 7 }; // head_dim: 64 (<<6) or 128 (<<7)
    let inv_head_dim_hex = f32_hex(1.0_f32 / (head_dim as f32));

    let mut out = String::with_capacity(2048);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {entry}(").unwrap();
    writeln!(out, "    .param .u64 p_qkv,").unwrap();
    writeln!(out, "    .param .u64 p_q_norm,").unwrap();
    writeln!(out, "    .param .u64 p_k_norm,").unwrap();
    writeln!(out, "    .param .u32 p_n_heads,").unwrap();
    writeln!(out, "    .param .u32 p_d_qkv,").unwrap();
    writeln!(out, "    .param .f32 p_eps").unwrap();
    writeln!(out, ") {{").unwrap();

    writeln!(out, "    .reg .pred %p_is_q;").unwrap();
    writeln!(
        out,
        "    .reg .u32 %r_head, %r_tok, %r_lane, %r_nh, %r_dqkv, %r_shfl, %r_tmp;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_qkv, %rd_qn, %rd_kn, %rd_gamma, %rd_row, %rd_off, %rd_tmp;"
    )
    .unwrap();
    if head_dim == 64 {
        writeln!(out, "    .reg .f32 %f_v0, %f_v1, %f_g0, %f_g1;").unwrap();
    } else {
        writeln!(
            out,
            "    .reg .f32 %f_v0, %f_v1, %f_v2, %f_v3, %f_g0, %f_g1, %f_g2, %f_g3;"
        )
        .unwrap();
    }
    writeln!(out, "    .reg .f32 %f_sum, %f_peer, %f_eps, %f_inv_rms;").unwrap();

    writeln!(out, "    mov.u32 %r_head, %ctaid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_tok, %ctaid.y;").unwrap();
    writeln!(out, "    mov.u32 %r_lane, %tid.x;").unwrap();

    writeln!(out, "    ld.param.u64 %rd_qkv, [p_qkv];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_qn, [p_q_norm];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_kn, [p_k_norm];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nh, [p_n_heads];").unwrap();
    writeln!(out, "    ld.param.u32 %r_dqkv, [p_d_qkv];").unwrap();
    writeln!(out, "    ld.param.f32 %f_eps, [p_eps];").unwrap();

    // Select gamma pointer: q_norm for head < n_heads, k_norm for n_heads <= head < n_heads + n_kv_heads
    writeln!(out, "    setp.lt.u32 %p_is_q, %r_head, %r_nh;").unwrap();
    writeln!(out, "    selp.u64 %rd_gamma, %rd_qn, %rd_kn, %p_is_q;").unwrap();

    // Compute coalesced lane pointer into packed QKV:
    // byte_off = (tok * d_qkv + head * head_dim + lane) * 4
    writeln!(out, "    mul.wide.u32 %rd_row, %r_tok, %r_dqkv;").unwrap();
    writeln!(out, "    shl.b32 %r_tmp, %r_head, {head_shift};").unwrap();
    writeln!(out, "    add.u32 %r_tmp, %r_tmp, %r_lane;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_tmp;").unwrap();
    writeln!(out, "    add.u64 %rd_row, %rd_row, %rd_tmp;").unwrap();
    writeln!(out, "    shl.b64 %rd_row, %rd_row, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_qkv, %rd_qkv, %rd_row;").unwrap();

    writeln!(out, "    mul.wide.u32 %rd_off, %r_lane, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_gamma, %rd_gamma, %rd_off;").unwrap();

    // Coalesced loads of head elements and gamma weights
    writeln!(out, "    ld.global.f32 %f_v0, [%rd_qkv];").unwrap();
    writeln!(out, "    ld.global.f32 %f_v1, [%rd_qkv+128];").unwrap();
    if head_dim == 128 {
        writeln!(out, "    ld.global.f32 %f_v2, [%rd_qkv+256];").unwrap();
        writeln!(out, "    ld.global.f32 %f_v3, [%rd_qkv+384];").unwrap();
    }
    writeln!(out, "    ld.global.nc.f32 %f_g0, [%rd_gamma];").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_g1, [%rd_gamma+128];").unwrap();
    if head_dim == 128 {
        writeln!(out, "    ld.global.nc.f32 %f_g2, [%rd_gamma+256];").unwrap();
        writeln!(out, "    ld.global.nc.f32 %f_g3, [%rd_gamma+384];").unwrap();
    }

    // Per-lane sum of squares
    writeln!(out, "    mul.rn.f32 %f_sum, %f_v0, %f_v0;").unwrap();
    writeln!(out, "    fma.rn.f32 %f_sum, %f_v1, %f_v1, %f_sum;").unwrap();
    if head_dim == 128 {
        writeln!(out, "    fma.rn.f32 %f_sum, %f_v2, %f_v2, %f_sum;").unwrap();
        writeln!(out, "    fma.rn.f32 %f_sum, %f_v3, %f_v3, %f_sum;").unwrap();
    }

    // Full-warp butterfly reduction (0 B SMEM, 0 barriers)
    for delta in [16u32, 8, 4, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, %f_sum;").unwrap();
        writeln!(
            out,
            "    shfl.sync.bfly.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %f_peer, %r_shfl;").unwrap();
        writeln!(out, "    add.rn.f32 %f_sum, %f_sum, %f_peer;").unwrap();
    }

    // inv_rms = rsqrt(sum_sq / head_dim + eps)
    writeln!(
        out,
        "    fma.rn.f32 %f_sum, %f_sum, {inv_head_dim_hex}, %f_eps;"
    )
    .unwrap();
    writeln!(out, "    rsqrt.approx.f32 %f_inv_rms, %f_sum;").unwrap();

    // Scale and store in-place
    writeln!(out, "    mul.rn.f32 %f_v0, %f_v0, %f_inv_rms;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_v0, %f_v0, %f_g0;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_qkv], %f_v0;").unwrap();

    writeln!(out, "    mul.rn.f32 %f_v1, %f_v1, %f_inv_rms;").unwrap();
    writeln!(out, "    mul.rn.f32 %f_v1, %f_v1, %f_g1;").unwrap();
    writeln!(out, "    st.global.f32 [%rd_qkv+128], %f_v1;").unwrap();

    if head_dim == 128 {
        writeln!(out, "    mul.rn.f32 %f_v2, %f_v2, %f_inv_rms;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_v2, %f_v2, %f_g2;").unwrap();
        writeln!(out, "    st.global.f32 [%rd_qkv+256], %f_v2;").unwrap();

        writeln!(out, "    mul.rn.f32 %f_v3, %f_v3, %f_inv_rms;").unwrap();
        writeln!(out, "    mul.rn.f32 %f_v3, %f_v3, %f_g3;").unwrap();
        writeln!(out, "    st.global.f32 [%rd_qkv+384], %f_v3;").unwrap();
    }

    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    Ok(out)
}

/// Runtime launch arguments for [`PackedQkvQkNormKernel`].
#[derive(Debug, Clone, Copy)]
pub struct PackedQkvQkNormLaunchArgs {
    /// Packed QKV buffer `[num_tokens, (n_heads + 2 * n_kv_heads) * head_dim]` (`F32`, modified in-place).
    pub qkv: BufferSlice,
    /// Per-head Q RMSNorm gamma `[head_dim]` (`F32`).
    pub q_norm: BufferSlice,
    /// Per-head K RMSNorm gamma `[head_dim]` (`F32`).
    pub k_norm: BufferSlice,
    pub num_tokens: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub rms_eps: f32,
}

/// Compiled 1-warp per-head QK-RMSNorm kernel operating in-place on packed QKV buffers.
#[derive(Debug, Clone)]
pub struct PackedQkvQkNormKernel {
    ptx: String,
    kernel: PtxKernel,
    head_dim: u32,
    target: TargetArch,
}

impl PackedQkvQkNormKernel {
    /// Generates PTX and JIT-compiles `packed_qkv_qk_norm_d{head_dim}` for `target`.
    pub fn compile(ctx: &DeviceContext, target: TargetArch, head_dim: u32) -> Result<Self> {
        let ptx = emit_packed_qkv_qk_norm_ptx(target, head_dim)?;
        let entry = packed_qkv_qk_norm_kernel_name(head_dim);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(&entry)?;
        Ok(Self {
            ptx,
            kernel,
            head_dim,
            target,
        })
    }

    #[inline]
    pub fn ptx(&self) -> &str {
        &self.ptx
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, QK_NORM_THREADS, self.jit_stats(), 0)
    }

    #[inline]
    pub fn head_dim(&self) -> u32 {
        self.head_dim
    }

    #[inline]
    pub fn target(&self) -> TargetArch {
        self.target
    }

    /// Validates dimensions/buffers and launches `packed_qkv_qk_norm_d{head_dim}` asynchronously.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &PackedQkvQkNormLaunchArgs,
    ) -> Result<()> {
        if args.head_dim != self.head_dim {
            return Err(CodegenError::InvalidLaunch(format!(
                "packed_qkv_qk_norm compiled for head_dim={}, got {}",
                self.head_dim, args.head_dim
            )));
        }
        if args.n_heads == 0 || args.n_kv_heads == 0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "packed_qkv_qk_norm requires n_heads > 0 and n_kv_heads > 0, got ({}, {})",
                args.n_heads, args.n_kv_heads
            )));
        }
        if !args.rms_eps.is_finite() || args.rms_eps <= 0.0 {
            return Err(CodegenError::InvalidLaunch(format!(
                "packed_qkv_qk_norm requires finite positive rms_eps, got {}",
                args.rms_eps
            )));
        }
        if args.num_tokens == 0 {
            return Ok(());
        }
        if args.num_tokens > 65_535 {
            return Err(CodegenError::InvalidLaunch(format!(
                "packed_qkv_qk_norm num_tokens ({}) exceeds CUDA gridDim.y limit (65535)",
                args.num_tokens
            )));
        }
        let qk_heads = args
            .n_heads
            .checked_add(args.n_kv_heads)
            .ok_or_else(|| CodegenError::InvalidLaunch("n_heads + n_kv_heads overflow".into()))?;
        let d_qkv = (args.n_heads as usize)
            .checked_add((args.n_kv_heads as usize) * 2)
            .and_then(|h| h.checked_mul(args.head_dim as usize))
            .ok_or_else(|| CodegenError::InvalidLaunch("d_qkv overflow".into()))?;
        let d_qkv_u32 = u32::try_from(d_qkv)
            .map_err(|_| CodegenError::InvalidLaunch("d_qkv exceeds u32".into()))?;

        let qkv_bytes = (args.num_tokens as usize)
            .checked_mul(d_qkv)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| CodegenError::InvalidLaunch("qkv byte size overflow".into()))?;
        let norm_bytes = (args.head_dim as usize) * 4;

        check_slice_len("qkv", args.qkv, qkv_bytes)?;
        check_slice_len("q_norm", args.q_norm, norm_bytes)?;
        check_slice_len("k_norm", args.k_norm, norm_bytes)?;

        let mut p_qkv = arena.device_ptr(args.qkv)?;
        let mut p_q_norm = arena.device_ptr(args.q_norm)?;
        let mut p_k_norm = arena.device_ptr(args.k_norm)?;
        check_align("qkv", p_qkv, 4)?;
        check_align("q_norm", p_q_norm, 4)?;
        check_align("k_norm", p_k_norm, 4)?;

        let mut n_heads = args.n_heads;
        let mut d_qkv_param = d_qkv_u32;
        let mut eps = args.rms_eps;

        let mut params: [*mut c_void; 6] = [
            (&mut p_qkv as *mut u64).cast(),
            (&mut p_q_norm as *mut u64).cast(),
            (&mut p_k_norm as *mut u64).cast(),
            (&mut n_heads as *mut u32).cast(),
            (&mut d_qkv_param as *mut u32).cast(),
            (&mut eps as *mut f32).cast(),
        ];

        unsafe {
            self.kernel.launch(
                stream,
                [qk_heads, args.num_tokens, 1],
                [QK_NORM_THREADS, 1, 1],
                0,
                &mut params,
            )?;
        }
        Ok(())
    }
}

/// Exact FP64-accumulated pure-Rust CPU reference for [`PackedQkvQkNormKernel`].
///
/// Normalizes every Q head (`0..n_heads`) with `q_norm` and every K head (`n_heads..n_heads+n_kv_heads`)
/// with `k_norm` in-place inside `qkv [num_tokens, (n_heads + 2 * n_kv_heads) * head_dim]`,
/// leaving all V heads completely untouched.
#[allow(clippy::too_many_arguments)]
pub fn packed_qkv_qk_norm_cpu_ref(
    qkv: &mut [f32],
    q_norm: &[f32],
    k_norm: &[f32],
    num_tokens: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rms_eps: f32,
) -> Result<()> {
    if head_dim != 64 && head_dim != 128 {
        return Err(CodegenError::InvalidLaunch(format!(
            "packed_qkv_qk_norm_cpu_ref supports head_dim 64 or 128, got {head_dim}"
        )));
    }
    if n_heads == 0 || n_kv_heads == 0 {
        return Err(CodegenError::InvalidLaunch(format!(
            "packed_qkv_qk_norm_cpu_ref requires n_heads > 0 and n_kv_heads > 0, got ({n_heads}, {n_kv_heads})"
        )));
    }
    if !rms_eps.is_finite() || rms_eps <= 0.0 {
        return Err(CodegenError::InvalidLaunch(format!(
            "packed_qkv_qk_norm_cpu_ref requires finite positive rms_eps, got {rms_eps}"
        )));
    }
    let d_qkv = (n_heads + 2 * n_kv_heads) * head_dim;
    let expected = num_tokens
        .checked_mul(d_qkv)
        .ok_or_else(|| CodegenError::InvalidLaunch("qkv numel overflow".into()))?;
    if qkv.len() != expected {
        return Err(CodegenError::InvalidLaunch(format!(
            "packed_qkv_qk_norm_cpu_ref qkv len mismatch: expected {expected}, got {}",
            qkv.len()
        )));
    }
    if q_norm.len() != head_dim || k_norm.len() != head_dim {
        return Err(CodegenError::InvalidLaunch(format!(
            "packed_qkv_qk_norm_cpu_ref q_norm/k_norm len mismatch: expected {head_dim}, got ({}, {})",
            q_norm.len(),
            k_norm.len()
        )));
    }

    let eps64 = rms_eps as f64;
    let inv_d = 1.0_f64 / (head_dim as f64);
    for tok in 0..num_tokens {
        let row_base = tok * d_qkv;
        for h in 0..(n_heads + n_kv_heads) {
            let gamma = if h < n_heads { q_norm } else { k_norm };
            let head_base = row_base + h * head_dim;
            let mut sum_sq = 0.0_f64;
            for j in 0..head_dim {
                let v = qkv[head_base + j] as f64;
                sum_sq += v * v;
            }
            let inv_rms = 1.0_f64 / (sum_sq * inv_d + eps64).sqrt();
            for j in 0..head_dim {
                let v = qkv[head_base + j] as f64;
                qkv[head_base + j] = (v * inv_rms * (gamma[j] as f64)) as f32;
            }
        }
    }
    Ok(())
}

// ============================================================================
// Pure-CPU Unit Tests
// ============================================================================

#[cfg(test)]
pub mod cpu_tests {
    use super::*;
    use crate::flash_attention::{flash_attn_fwd_cpu_ref, FlashAttnLayout};
    use std::collections::HashSet;

    fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(37).wrapping_add(seed * 101 + 17)) % 1009) as f32;
                (x / 504.0 - 1.0) * scale
            })
            .collect()
    }

    /// Simulates the exact 4-warp log2-space online softmax + SMEM merge executed by
    /// `DecodeAttnGqaF16KvKernel` on GPU to verify bit-level algorithm & edge-case safety.
    #[allow(clippy::too_many_arguments)]
    fn sim_4warp_online_decode_attn(
        q: &[f32],
        k_cache: &[u16],
        v_cache: &[u16],
        batch: usize,
        max_seq: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        kv_lens: &[u32],
        scale: f32,
    ) -> Vec<f32> {
        let gqa = n_heads / n_kv_heads;
        let scale_l2e = (scale as f64 * std::f64::consts::LOG2_E) as f32;
        let mut out = vec![0.0_f32; batch * n_heads * head_dim];

        for (b, &kvl) in kv_lens.iter().enumerate().take(batch) {
            let active_len = (kvl as usize).min(max_seq);
            for hq in 0..n_heads {
                let hkv = hq / gqa;
                let q_base = (b * n_heads + hq) * head_dim;

                let mut m_w = [f32::NEG_INFINITY; 4];
                let mut l_w = [0.0_f32; 4];
                let mut acc_w = vec![vec![0.0_f32; head_dim]; 4];

                for w in 0..4usize {
                    let mut p = w;
                    while p < active_len {
                        let kv_base = ((b * max_seq + p) * n_kv_heads + hkv) * head_dim;
                        let mut dot = 0.0_f32;
                        for d in 0..head_dim {
                            dot += q[q_base + d] * f16_to_f32(k_cache[kv_base + d]);
                        }
                        let score = dot * scale_l2e;
                        let m_new = m_w[w].max(score);
                        let diff_m = if m_w[w] == m_new {
                            0.0_f32
                        } else {
                            m_w[w] - m_new
                        };
                        let alpha = diff_m.exp2();
                        let beta = (score - m_new).exp2();
                        l_w[w] = l_w[w] * alpha + beta;
                        m_w[w] = m_new;
                        for d in 0..head_dim {
                            let vd = f16_to_f32(v_cache[kv_base + d]);
                            acc_w[w][d] = acc_w[w][d] * alpha + beta * vd;
                        }
                        p += 4;
                    }
                }

                // 4-warp SMEM merge (exact PTX branchless logic)
                let m_glob = m_w[0].max(m_w[1]).max(m_w[2]).max(m_w[3]);
                let mut l_tot = 0.0_f32;
                let mut acc_tot = vec![0.0_f32; head_dim];
                for w in 0..4usize {
                    let w_scale = if l_w[w] == 0.0_f32 {
                        0.0_f32
                    } else {
                        (m_w[w] - m_glob).exp2()
                    };
                    l_tot += l_w[w] * w_scale;
                    for d in 0..head_dim {
                        acc_tot[d] += acc_w[w][d] * w_scale;
                    }
                }
                let inv_l = if l_tot > 0.0_f32 { 1.0_f32 / l_tot } else { 0.0_f32 };
                for d in 0..head_dim {
                    out[q_base + d] = acc_tot[d] * inv_l;
                }
            }
        }
        out
    }

    /// Structural PTX verifier: checks balanced braces, every `.param` load, every branch label,
    /// and every `%r*`/`%rd*`/`%f*`/`%h*`/`%p*` virtual register is declared in `.reg`.
    fn verify_ptx_structure(ptx: &str) {
        let mut declared_params = HashSet::new();
        let mut declared_regs = HashSet::new();
        let mut defined_labels = HashSet::new();
        let mut referenced_labels = Vec::new();
        let mut used_params = Vec::new();
        let mut used_regs = Vec::new();

        let builtins: HashSet<&str> = [
            "%tid.x", "%tid.y", "%tid.z", "%ctaid.x", "%ctaid.y", "%ctaid.z", "%ntid.x",
            "%nctaid.x",
        ]
        .into_iter()
        .collect();

        let mut brace_depth: i32 = 0;
        let mut entry_count = 0usize;

        for raw_line in ptx.lines() {
            let line = raw_line.split("//").next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with(".visible .entry ") {
                entry_count += 1;
            }
            for ch in line.chars() {
                match ch {
                    '{' => brace_depth += 1,
                    '}' => {
                        brace_depth -= 1;
                        assert!(brace_depth >= 0, "unmatched closing brace in PTX:\n{ptx}");
                    }
                    _ => {}
                }
            }

            if line.starts_with(".param ") {
                let name = line
                    .split_whitespace()
                    .last()
                    .unwrap()
                    .trim_end_matches(',');
                declared_params.insert(name.to_string());
                continue;
            }
            if line.starts_with(".reg ") {
                for tok in line.split(|c: char| c.is_whitespace() || c == ',' || c == ';') {
                    if tok.starts_with('%') {
                        declared_regs.insert(tok.to_string());
                    }
                }
                continue;
            }
            if let Some(lbl) = line.strip_suffix(':') {
                assert!(
                    !lbl.contains(' '),
                    "malformed label `{lbl}` in PTX:\n{ptx}"
                );
                defined_labels.insert(lbl.to_string());
                continue;
            }

            // Collect branch targets
            if let Some(idx) = line.find("bra ") {
                let target = line[idx + 4..]
                    .trim()
                    .trim_end_matches(';')
                    .to_string();
                referenced_labels.push(target);
            }

            // Collect param loads: [p_*]
            if line.contains("ld.param.") {
                if let (Some(l), Some(r)) = (line.find('['), line.find(']')) {
                    used_params.push(line[l + 1..r].trim().to_string());
                }
            }

            // Collect all %registers in instructions
            for tok in line.split(|c: char| {
                c.is_whitespace()
                    || matches!(c, ',' | ';' | '{' | '}' | '[' | ']' | '+' | '@' | '!')
            }) {
                if tok.starts_with('%') && !builtins.contains(tok) {
                    used_regs.push(tok.to_string());
                }
            }
        }

        assert_eq!(entry_count, 1, "expected exactly 1 .entry in PTX");
        assert_eq!(brace_depth, 0, "unbalanced braces in PTX");

        for lbl in referenced_labels {
            assert!(
                defined_labels.contains(&lbl),
                "branch target `{lbl}` is not defined in PTX"
            );
        }
        for p in used_params {
            assert!(
                declared_params.contains(&p),
                "param `{p}` loaded but not declared in .entry"
            );
        }
        for r in used_regs {
            assert!(
                declared_regs.contains(&r),
                "register `{r}` used but not declared in .reg"
            );
        }
    }

    #[test]
    fn kv_cache_bytes_math_and_saturation() {
        // 1 layer, B=1, max_seq=1024, H_kv=4, D_h=64:
        // K = 512 KiB, V = 512 KiB, total = 1 MiB.
        assert_eq!(kv_cache_tensor_bytes(1, 1024, 4, 64), 524_288);
        assert_eq!(kv_cache_bytes(1, 1, 1024, 4, 64), 1_048_576);

        // Llama-3-8B-like: 32 layers, B=4, max_seq=2048, H_kv=8, D_h=128
        // 32 * 2 * 4 * 2048 * 8 * 128 * 2 = 1,073,741,824 B (1 GiB)
        assert_eq!(kv_cache_bytes(32, 4, 2048, 8, 128), 1_073_741_824);

        // Zero and overflow saturation
        assert_eq!(kv_cache_bytes(0, 4, 2048, 8, 128), 0);
        assert_eq!(kv_cache_bytes(usize::MAX, 1024, 1024, 8, 128), usize::MAX);
    }

    #[test]
    fn rope_split_kv_append_and_decode_attn_matches_flash_attn_d64_and_d128_gqa_16_4() {
        let batch = 2usize;
        let n_heads = 16usize;
        let n_kv_heads = 4usize;
        let seq_len = 11usize;
        let prefill_len = 7usize;
        let max_seq = 16usize;
        let rope_theta = 10_000.0_f32;

        for &head_dim in &[64usize, 128usize] {
            let scale = 1.0_f32 / (head_dim as f32).sqrt();
            let qkv_dim = (n_heads + 2 * n_kv_heads) * head_dim;
            let full_qkv = det_f32(batch * seq_len * qkv_dim, head_dim + 3, 0.75);

            for &apply_rope in &[true, false] {
                let mut k_cache = vec![0x7E00u16; batch * max_seq * n_kv_heads * head_dim]; // NaN poison
                let mut v_cache = vec![0x7E00u16; batch * max_seq * n_kv_heads * head_dim];

                // Step 1: Prefill tokens [0..prefill_len) in a single call (pos_offset = 0)
                let mut prefill_qkv = Vec::with_capacity(batch * prefill_len * qkv_dim);
                for b in 0..batch {
                    for t in 0..prefill_len {
                        let row = (b * seq_len + t) * qkv_dim;
                        prefill_qkv.extend_from_slice(&full_qkv[row..row + qkv_dim]);
                    }
                }
                let q_prefill = rope_split_kv_append_f16_cpu_ref(
                    &prefill_qkv,
                    &mut k_cache,
                    &mut v_cache,
                    batch,
                    prefill_len,
                    0,
                    None,
                    max_seq,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    rope_theta,
                    apply_rope,
                )
                .expect("prefill rope_split_kv_append_f16_cpu_ref");

                // Assemble full rotated Q and dequantized FP16 K/V to cross-check against FlashAttention
                let mut q_all_rot = vec![0.0_f32; batch * seq_len * n_heads * head_dim];
                for b in 0..batch {
                    for t in 0..prefill_len {
                        let src = (b * prefill_len + t) * n_heads * head_dim;
                        let dst = (b * seq_len + t) * n_heads * head_dim;
                        q_all_rot[dst..dst + n_heads * head_dim]
                            .copy_from_slice(&q_prefill[src..src + n_heads * head_dim]);
                    }
                }

                // Step 2: Single-token autoregressive decode for t = prefill_len..seq_len
                let mut decode_outputs = Vec::new();
                for t in prefill_len..seq_len {
                    let mut step_qkv = Vec::with_capacity(batch * qkv_dim);
                    for b in 0..batch {
                        let row = (b * seq_len + t) * qkv_dim;
                        step_qkv.extend_from_slice(&full_qkv[row..row + qkv_dim]);
                    }
                    let q_step = rope_split_kv_append_f16_cpu_ref(
                        &step_qkv,
                        &mut k_cache,
                        &mut v_cache,
                        batch,
                        1,
                        t,
                        None,
                        max_seq,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        rope_theta,
                        apply_rope,
                    )
                    .expect("decode rope_split_kv_append_f16_cpu_ref");

                    for b in 0..batch {
                        let src = b * n_heads * head_dim;
                        let dst = (b * seq_len + t) * n_heads * head_dim;
                        q_all_rot[dst..dst + n_heads * head_dim]
                            .copy_from_slice(&q_step[src..src + n_heads * head_dim]);
                    }

                    let out_step = decode_attn_gqa_f16kv_cpu_ref(
                        &q_step,
                        &k_cache,
                        &v_cache,
                        batch,
                        max_seq,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        t + 1,
                        None,
                        scale,
                    )
                    .expect("decode_attn_gqa_f16kv_cpu_ref");
                    decode_outputs.push((t, out_step));
                }

                // Exact comparison #1: FlashAttention on the rotated Q and dequantized FP16 K/V
                let mut k_deq = vec![0.0_f32; batch * seq_len * n_kv_heads * head_dim];
                let mut v_deq = vec![0.0_f32; batch * seq_len * n_kv_heads * head_dim];
                for b in 0..batch {
                    for t in 0..seq_len {
                        let cache_row = (b * max_seq + t) * n_kv_heads * head_dim;
                        let dst_row = (b * seq_len + t) * n_kv_heads * head_dim;
                        for i in 0..(n_kv_heads * head_dim) {
                            k_deq[dst_row + i] = f16_to_f32(k_cache[cache_row + i]);
                            v_deq[dst_row + i] = f16_to_f32(v_cache[cache_row + i]);
                        }
                    }
                }
                let (fa_exact, _) = flash_attn_fwd_cpu_ref(
                    &q_all_rot,
                    &k_deq,
                    &v_deq,
                    batch as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    seq_len as u32,
                    head_dim as u32,
                    scale,
                    true,  // causal
                    false, // RoPE already applied in q_all_rot / k_deq
                    rope_theta,
                    0,
                    FlashAttnLayout::Bnhd,
                );

                // Exact comparison #2: FlashAttention with fused RoPE on raw unquantized Q/K/V
                let mut q_raw = vec![0.0_f32; batch * seq_len * n_heads * head_dim];
                let mut k_raw = vec![0.0_f32; batch * seq_len * n_kv_heads * head_dim];
                let mut v_raw = vec![0.0_f32; batch * seq_len * n_kv_heads * head_dim];
                for b in 0..batch {
                    for t in 0..seq_len {
                        let row = (b * seq_len + t) * qkv_dim;
                        let qd = n_heads * head_dim;
                        let kvd = n_kv_heads * head_dim;
                        q_raw[(b * seq_len + t) * qd..(b * seq_len + t + 1) * qd]
                            .copy_from_slice(&full_qkv[row..row + qd]);
                        k_raw[(b * seq_len + t) * kvd..(b * seq_len + t + 1) * kvd]
                            .copy_from_slice(&full_qkv[row + qd..row + qd + kvd]);
                        v_raw[(b * seq_len + t) * kvd..(b * seq_len + t + 1) * kvd]
                            .copy_from_slice(&full_qkv[row + qd + kvd..row + qd + 2 * kvd]);
                    }
                }
                let (fa_fp32_rope, _) = flash_attn_fwd_cpu_ref(
                    &q_raw,
                    &k_raw,
                    &v_raw,
                    batch as u32,
                    n_heads as u32,
                    n_kv_heads as u32,
                    seq_len as u32,
                    head_dim as u32,
                    scale,
                    true,
                    apply_rope,
                    rope_theta,
                    0,
                    FlashAttnLayout::Bnhd,
                );

                for (t, out_step) in &decode_outputs {
                    for b in 0..batch {
                        let step_base = b * n_heads * head_dim;
                        let fa_base = (b * seq_len + t) * n_heads * head_dim;
                        for i in 0..(n_heads * head_dim) {
                            let got = out_step[step_base + i];
                            let exp_exact = fa_exact[fa_base + i];
                            let exp_fp32 = fa_fp32_rope[fa_base + i];
                            assert!(
                                (got - exp_exact).abs() <= 1e-6,
                                "exact mismatch D={head_dim} rope={apply_rope} t={t} b={b} i={i}: got={got}, exp={exp_exact}"
                            );
                            assert!(
                                (got - exp_fp32).abs() <= 2e-3,
                                "FP16-vs-FP32 RoPE mismatch D={head_dim} rope={apply_rope} t={t} b={b} i={i}: got={got}, exp_fp32={exp_fp32}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn variable_length_batched_rollout_decode_per_batch_pos_and_kv_lens() {
        let batch = 4usize;
        let max_seq = 24usize;
        let n_heads = 16usize;
        let n_kv_heads = 4usize;
        let head_dim = 64usize;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let qkv_dim = (n_heads + 2 * n_kv_heads) * head_dim;

        // Distinct pre-existing prefix lengths per batch sequence:
        // seq 0: 0 prefix -> append at pos 0 -> kv_len = 1 (1 active warp)
        // seq 1: 1 prefix -> append at pos 1 -> kv_len = 2 (2 active warps)
        // seq 2: 2 prefix -> append at pos 2 -> kv_len = 3 (3 active warps)
        // seq 3: 16 prefix -> append at pos 16 -> kv_len = 17 (4 active warps)
        let prefix_lens = [0usize, 1, 2, 16];
        let per_batch_pos: Vec<u32> = prefix_lens.iter().map(|&n| n as u32).collect();
        let kv_lens: Vec<u32> = prefix_lens.iter().map(|&n| (n + 1) as u32).collect();

        // Populate existing prefix caches independently per sequence
        let mut k_cache = vec![0x7E00u16; batch * max_seq * n_kv_heads * head_dim];
        let mut v_cache = vec![0x7E00u16; batch * max_seq * n_kv_heads * head_dim];
        for (b, &plen) in prefix_lens.iter().enumerate() {
            let prefix_vals_k = det_f32(plen * n_kv_heads * head_dim, b * 13 + 1, 0.8);
            let prefix_vals_v = det_f32(plen * n_kv_heads * head_dim, b * 13 + 2, 0.8);
            for p in 0..plen {
                let dst = (b * max_seq + p) * n_kv_heads * head_dim;
                let src = p * n_kv_heads * head_dim;
                for i in 0..(n_kv_heads * head_dim) {
                    k_cache[dst + i] = f32_to_f16(prefix_vals_k[src + i]);
                    v_cache[dst + i] = f32_to_f16(prefix_vals_v[src + i]);
                }
            }
        }

        // Append 1 new token per sequence at variable per_batch_pos[b]
        let step_qkv = det_f32(batch * qkv_dim, 77, 0.9);
        let q_step = rope_split_kv_append_f16_cpu_ref(
            &step_qkv,
            &mut k_cache,
            &mut v_cache,
            batch,
            1,
            999, // ignored when per_batch_pos is Some
            Some(&per_batch_pos),
            max_seq,
            n_heads,
            n_kv_heads,
            head_dim,
            500_000.0,
            true,
        )
        .expect("variable per_batch_pos append");

        // Verify V is never rotated and untouched poison slots beyond kv_len remain intact
        for (b, &plen) in prefix_lens.iter().enumerate() {
            let row = b * qkv_dim;
            let v_src_base = row + (n_heads + n_kv_heads) * head_dim;
            let v_dst_base = (b * max_seq + plen) * n_kv_heads * head_dim;
            for i in 0..(n_kv_heads * head_dim) {
                assert_eq!(
                    v_cache[v_dst_base + i],
                    f32_to_f16(step_qkv[v_src_base + i]),
                    "V must never be rotated"
                );
            }
            // Slot plen + 1 must still be NaN poison (never overwritten)
            let untouched = (b * max_seq + plen + 1) * n_kv_heads * head_dim;
            assert_eq!(k_cache[untouched], 0x7E00);
            assert_eq!(v_cache[untouched], 0x7E00);
        }

        // Batched variable-length decode attention
        let out_batched = decode_attn_gqa_f16kv_cpu_ref(
            &q_step,
            &k_cache,
            &v_cache,
            batch,
            max_seq,
            n_heads,
            n_kv_heads,
            head_dim,
            999, // ignored when kv_lens is Some
            Some(&kv_lens),
            scale,
        )
        .expect("variable kv_lens decode_attn");

        // Cross-check every batch item independently with uniform single-batch call
        for (b, &kvl) in kv_lens.iter().enumerate() {
            let q_b = &q_step[b * n_heads * head_dim..(b + 1) * n_heads * head_dim];
            let kv_stride = max_seq * n_kv_heads * head_dim;
            let k_b = &k_cache[b * kv_stride..(b + 1) * kv_stride];
            let v_b = &v_cache[b * kv_stride..(b + 1) * kv_stride];
            let out_single = decode_attn_gqa_f16kv_cpu_ref(
                q_b,
                k_b,
                v_b,
                1,
                max_seq,
                n_heads,
                n_kv_heads,
                head_dim,
                kvl as usize,
                None,
                scale,
            )
            .expect("single-batch ref");
            assert_eq!(
                &out_batched[b * n_heads * head_dim..(b + 1) * n_heads * head_dim],
                &out_single[..],
                "variable-length batch item {b} (kv_len={kvl}) mismatch"
            );
        }

        // Also check 4-warp online softmax simulation matches exact FP64 ref on variable kv_lens
        let out_sim = sim_4warp_online_decode_attn(
            &q_step,
            &k_cache,
            &v_cache,
            batch,
            max_seq,
            n_heads,
            n_kv_heads,
            head_dim,
            &kv_lens,
            scale,
        );
        for (i, (&got, &exp)) in out_sim.iter().zip(out_batched.iter()).enumerate() {
            assert!(
                got.is_finite() && (got - exp).abs() <= 1e-5,
                "4-warp online merge mismatch at {i}: got={got}, exp={exp}"
            );
        }
    }

    #[test]
    fn warp_parallel_online_softmax_merge_edge_lengths_and_large_scores() {
        let test_lens = [0u32, 1, 2, 3, 4, 5, 7, 31, 64, 257];
        let batch = test_lens.len();
        let max_seq = 260usize;
        let n_heads = 8usize;
        let n_kv_heads = 2usize;

        for &head_dim in &[64usize, 128usize] {
            let scale = 1.0_f32 / (head_dim as f32).sqrt();
            // High magnitude (4.0) stresses softmax range reduction and online rescaling
            let q = det_f32(batch * n_heads * head_dim, 11 + head_dim, 4.0);
            let k_f32 = det_f32(batch * max_seq * n_kv_heads * head_dim, 23 + head_dim, 4.0);
            let v_f32 = det_f32(batch * max_seq * n_kv_heads * head_dim, 37 + head_dim, 2.0);
            let k_cache: Vec<u16> = k_f32.iter().map(|&x| f32_to_f16(x)).collect();
            let v_cache: Vec<u16> = v_f32.iter().map(|&x| f32_to_f16(x)).collect();

            let ref_out = decode_attn_gqa_f16kv_cpu_ref(
                &q,
                &k_cache,
                &v_cache,
                batch,
                max_seq,
                n_heads,
                n_kv_heads,
                head_dim,
                0,
                Some(&test_lens),
                scale,
            )
            .expect("decode_attn ref");
            let sim_out = sim_4warp_online_decode_attn(
                &q,
                &k_cache,
                &v_cache,
                batch,
                max_seq,
                n_heads,
                n_kv_heads,
                head_dim,
                &test_lens,
                scale,
            );

            // Batch 0 has kv_len == 0 -> must produce exact finite 0.0 (no NaN)
            for i in 0..(n_heads * head_dim) {
                assert_eq!(ref_out[i], 0.0);
                assert_eq!(sim_out[i], 0.0);
            }
            for (i, (&got, &exp)) in sim_out.iter().zip(ref_out.iter()).enumerate() {
                assert!(
                    got.is_finite() && (got - exp).abs() <= 2e-5,
                    "D={head_dim} idx={i}: got={got}, exp={exp}"
                );
            }
        }
    }

    #[test]
    fn cpu_ref_validation_and_edge_cases() {
        let mut kc = vec![0u16; 16 * 4 * 64];
        let mut vc = vec![0u16; 16 * 4 * 64];
        let qkv = vec![0.0_f32; (16 + 8) * 64];
        let q = vec![0.0_f32; 16 * 64];

        // Bad head_dim
        assert!(matches!(
            rope_split_kv_append_f16_cpu_ref(&qkv, &mut kc, &mut vc, 1, 1, 0, None, 16, 16, 4, 96, 10000.0, true),
            Err(CodegenError::InvalidLaunch(_))
        ));
        assert!(matches!(
            decode_attn_gqa_f16kv_cpu_ref(&q, &kc, &vc, 1, 16, 16, 4, 32, 1, None, 0.125),
            Err(CodegenError::InvalidLaunch(_))
        ));
        // Non-divisible GQA head ratio
        assert!(matches!(
            decode_attn_gqa_f16kv_cpu_ref(&q, &kc, &vc, 1, 16, 15, 4, 64, 1, None, 0.125),
            Err(CodegenError::InvalidLaunch(_))
        ));
        // Non-finite scale / invalid rope_theta
        assert!(matches!(
            decode_attn_gqa_f16kv_cpu_ref(&q, &kc, &vc, 1, 16, 16, 4, 64, 1, None, f32::NAN),
            Err(CodegenError::InvalidLaunch(_))
        ));
        assert!(matches!(
            rope_split_kv_append_f16_cpu_ref(&qkv, &mut kc, &mut vc, 1, 1, 0, None, 16, 16, 4, 64, 0.0, true),
            Err(CodegenError::InvalidLaunch(_))
        ));
        // apply_rope == false allows arbitrary rope_theta
        let q_out = rope_split_kv_append_f16_cpu_ref(
            &qkv, &mut kc, &mut vc, 1, 1, 0, None, 16, 16, 4, 64, 0.0, false,
        )
        .expect("NoPE succeeds");
        assert_eq!(q_out.len(), 16 * 64);

        // kv_len > max_seq clamped cleanly to max_seq in CPU ref (matching PTX min.u32)
        let clamped = decode_attn_gqa_f16kv_cpu_ref(
            &q,
            &kc,
            &vc,
            1,
            16,
            16,
            4,
            64,
            999,
            None,
            0.125,
        )
        .expect("clamped kv_len");
        assert_eq!(clamped.len(), 16 * 64);
    }

    #[test]
    fn ptx_emission_and_structural_verification_sm61_and_sm52() {
        for target in [TargetArch::Sm61, TargetArch::Sm52] {
            // 1. RopeSplitKvAppendF16Kernel PTX
            let ptx_rope = emit_rope_split_kv_append_f16_ptx(target);
            verify_ptx_structure(&ptx_rope);
            assert!(ptx_rope.contains(".version 7.8"));
            assert!(ptx_rope.contains(&format!(".target {}", target.ptx_target())));
            assert!(ptx_rope.contains(".address_size 64"));
            assert!(!ptx_rope.contains(".shared"), "rope_split_kv_append_f16 must use 0 B SMEM");
            assert!(ptx_rope.contains(".visible .entry rope_split_kv_append_f16("));
            for param in [
                "p_qkv",
                "p_q_out",
                "p_k_cache",
                "p_v_cache",
                "p_per_batch_pos",
                "p_cur_t",
                "p_pos_offset",
                "p_max_seq",
                "p_n_heads",
                "p_n_kv_heads",
                "p_head_dim",
                "p_rope_step",
                "p_apply_rope",
            ] {
                assert!(ptx_rope.contains(param), "missing param {param}");
            }
            assert!(ptx_rope.contains(&f32_hex(INV_TWO_PI_F32)));
            assert!(ptx_rope.contains(&f32_hex(TWO_PI_HI_F32)));
            assert!(ptx_rope.contains(&f32_hex(TWO_PI_LO_F32)));
            assert!(ptx_rope.contains("ex2.approx.f32"));
            assert!(ptx_rope.contains("sin.approx.f32"));
            assert!(ptx_rope.contains("cos.approx.f32"));
            assert!(ptx_rope.contains("ld.global.nc.v2.f32"));
            assert!(ptx_rope.contains("st.global.v2.f32"));
            assert!(ptx_rope.contains("cvt.rn.f16.f32"));
            assert!(ptx_rope.contains("st.global.u32"));

            // 2. DecodeAttnGqaF16KvKernel PTX for head_dim = 64 and head_dim = 128
            for head_dim in [64u32, 128u32] {
                let ptx_attn = emit_decode_attn_gqa_f16kv_ptx(target, head_dim)
                    .expect("emit_decode_attn_gqa_f16kv_ptx");
                verify_ptx_structure(&ptx_attn);
                assert!(ptx_attn.contains(".version 7.8"));
                assert!(ptx_attn.contains(&format!(".target {}", target.ptx_target())));
                assert!(ptx_attn.contains(".address_size 64"));
                assert!(ptx_attn.contains(&format!(
                    ".visible .entry decode_attn_gqa_f16kv_d{head_dim}("
                )));
                let expected_smem = decode_attn_smem_bytes(head_dim);
                assert!(
                    ptx_attn.contains(&format!(".shared .align 16 .b8 smem[{expected_smem}];")),
                    "expected SMEM size {expected_smem} for D={head_dim}"
                );
                assert!(ptx_attn.contains("shfl.sync.bfly.b32"));
                assert!(ptx_attn.contains("ex2.approx.ftz.f32"));
                assert!(ptx_attn.contains("cvt.f32.f16"));
                assert!(ptx_attn.contains("bar.sync 0;"));
                assert!(ptx_attn.contains("p_kv_lens"));
                if head_dim == 64 {
                    assert!(ptx_attn.contains("ld.global.nc.v2.f32"));
                    assert!(ptx_attn.contains("ld.global.nc.u32 %r_pk0"));
                    assert!(ptx_attn.contains("st.global.v2.f32"));
                } else {
                    assert!(ptx_attn.contains("ld.global.nc.v4.f32"));
                    assert!(ptx_attn.contains("ld.global.nc.v2.u32"));
                    assert!(ptx_attn.contains("st.global.v4.f32"));
                }
            }

            // Invalid head_dim rejected
            for bad_d in [0u32, 32, 96, 256] {
                let err = emit_decode_attn_gqa_f16kv_ptx(target, bad_d).unwrap_err();
                assert!(matches!(err, CodegenError::InvalidConfig(_)));
                let err_c = emit_chunked_causal_attn_gqa_f16kv_ptx(target, bad_d).unwrap_err();
                assert!(matches!(err_c, CodegenError::InvalidConfig(_)));
            }

            // 3. ChunkedCausalAttnGqaF16KvKernel PTX for head_dim = 64 and head_dim = 128
            for head_dim in [64u32, 128u32] {
                let ptx_chunk = emit_chunked_causal_attn_gqa_f16kv_ptx(target, head_dim)
                    .expect("emit_chunked_causal_attn_gqa_f16kv_ptx");
                verify_ptx_structure(&ptx_chunk);
                assert!(ptx_chunk.contains(".version 7.8"));
                assert!(ptx_chunk.contains(&format!(".target {}", target.ptx_target())));
                assert!(ptx_chunk.contains(".address_size 64"));
                assert!(ptx_chunk.contains(&format!(
                    ".visible .entry chunked_causal_attn_gqa_f16kv_d{head_dim}("
                )));
                let expected_smem = decode_attn_smem_bytes(head_dim);
                assert!(
                    ptx_chunk.contains(&format!(".shared .align 16 .b8 smem[{expected_smem}];")),
                    "expected SMEM size {expected_smem} for D={head_dim}"
                );
                assert!(ptx_chunk.contains("p_cur_t"));
                assert!(ptx_chunk.contains("p_pos_offset"));
                assert!(ptx_chunk.contains("shfl.sync.bfly.b32"));
                assert!(ptx_chunk.contains("ex2.approx.ftz.f32"));
                assert!(ptx_chunk.contains("cvt.f32.f16"));
                assert!(ptx_chunk.contains("bar.sync 0;"));
                if head_dim == 64 {
                    assert!(ptx_chunk.contains("ld.global.nc.v2.f32"));
                    assert!(ptx_chunk.contains("ld.global.nc.u32 %r_pk0"));
                    assert!(ptx_chunk.contains("st.global.v2.f32"));
                } else {
                    assert!(ptx_chunk.contains("ld.global.nc.v4.f32"));
                    assert!(ptx_chunk.contains("ld.global.nc.v2.u32"));
                    assert!(ptx_chunk.contains("st.global.v4.f32"));
                }
            }
        }
    }

    #[test]
    fn chunked_causal_attn_cpu_ref_matches_single_step_and_full_prefill() {
        let n_heads = 16usize;
        let n_kv_heads = 4usize;
        let total_seq = 13usize;
        let max_seq = 24usize;
        let rope_theta = 500_000.0_f32;

        for &head_dim in &[64usize, 128usize] {
            let scale = 1.0_f32 / (head_dim as f32).sqrt();
            let qkv_dim = (n_heads + 2 * n_kv_heads) * head_dim;
            let full_qkv = det_f32(total_seq * qkv_dim, head_dim + 19, 0.8);

            // Full single-shot prefill into KV cache
            let mut kc_full = vec![0x7E00u16; max_seq * n_kv_heads * head_dim];
            let mut vc_full = vec![0x7E00u16; max_seq * n_kv_heads * head_dim];
            let q_full = rope_split_kv_append_f16_cpu_ref(
                &full_qkv,
                &mut kc_full,
                &mut vc_full,
                1,
                total_seq,
                0,
                None,
                max_seq,
                n_heads,
                n_kv_heads,
                head_dim,
                rope_theta,
                true,
            )
            .expect("full rope_split");
            let out_full = chunked_causal_attn_gqa_f16kv_cpu_ref(
                &q_full,
                &kc_full,
                &vc_full,
                total_seq,
                0,
                max_seq,
                n_heads,
                n_kv_heads,
                head_dim,
                scale,
            )
            .expect("full chunked_causal_attn");

            // Chunked prefill with chunks of size 4 (4 + 4 + 4 + 1 = 13)
            let mut kc_chunked = vec![0x7E00u16; max_seq * n_kv_heads * head_dim];
            let mut vc_chunked = vec![0x7E00u16; max_seq * n_kv_heads * head_dim];
            let mut out_chunked = Vec::with_capacity(out_full.len());
            let mut pos = 0usize;
            while pos < total_seq {
                let cur_t = (total_seq - pos).min(4);
                let qkv_slice = &full_qkv[pos * qkv_dim..(pos + cur_t) * qkv_dim];
                let q_chunk = rope_split_kv_append_f16_cpu_ref(
                    qkv_slice,
                    &mut kc_chunked,
                    &mut vc_chunked,
                    1,
                    cur_t,
                    pos,
                    None,
                    max_seq,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    rope_theta,
                    true,
                )
                .expect("chunk rope_split");
                let out_chunk = chunked_causal_attn_gqa_f16kv_cpu_ref(
                    &q_chunk,
                    &kc_chunked,
                    &vc_chunked,
                    cur_t,
                    pos,
                    max_seq,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    scale,
                )
                .expect("chunk attn");
                out_chunked.extend_from_slice(&out_chunk);

                // Also verify each row matches single-step DecodeAttnGqaF16Kv with kv_len = pos + t + 1
                for t in 0..cur_t {
                    let row_q = &q_chunk[t * n_heads * head_dim..(t + 1) * n_heads * head_dim];
                    let single_out = decode_attn_gqa_f16kv_cpu_ref(
                        row_q,
                        &kc_chunked,
                        &vc_chunked,
                        1,
                        max_seq,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        pos + t + 1,
                        None,
                        scale,
                    )
                    .expect("single-step ref");
                    let chunk_row = &out_chunk[t * n_heads * head_dim..(t + 1) * n_heads * head_dim];
                    assert_eq!(chunk_row, &single_out[..]);
                }

                pos += cur_t;
            }

            assert_eq!(kc_full, kc_chunked);
            assert_eq!(vc_full, vc_chunked);
            assert_eq!(out_full, out_chunked);
        }
    }

    #[test]
    fn packed_qkv_qk_norm_ptx_structure_and_cpu_ref() {
        for target in [TargetArch::Sm61, TargetArch::Sm52] {
            for head_dim in [64u32, 128u32] {
                let ptx = emit_packed_qkv_qk_norm_ptx(target, head_dim)
                    .expect("emit_packed_qkv_qk_norm_ptx");
                verify_ptx_structure(&ptx);
                assert!(ptx.contains(".version 7.8"));
                assert!(ptx.contains(&format!(".target {}", target.ptx_target())));
                assert!(ptx.contains(".address_size 64"));
                assert!(
                    !ptx.contains(".shared"),
                    "packed_qkv_qk_norm must use 0 B SMEM"
                );
                assert!(
                    !ptx.contains("bar.sync"),
                    "1-warp packed_qkv_qk_norm must use 0 barriers"
                );
                assert!(ptx.contains(&format!(
                    ".visible .entry packed_qkv_qk_norm_d{head_dim}("
                )));
                assert!(ptx.contains("shfl.sync.bfly.b32"));
                assert!(ptx.contains("rsqrt.approx.f32"));
                assert!(ptx.contains("selp.u64"));
            }
            for bad_d in [0u32, 32, 96, 256] {
                let err = emit_packed_qkv_qk_norm_ptx(target, bad_d).unwrap_err();
                assert!(matches!(err, CodegenError::InvalidConfig(_)));
            }
        }

        // Pure-CPU ref verification: Q normalized with q_norm, K with k_norm, V untouched
        for &head_dim in &[64usize, 128usize] {
            let num_tokens = 5usize;
            let n_heads = 4usize;
            let n_kv_heads = 2usize;
            let d_qkv = (n_heads + 2 * n_kv_heads) * head_dim;
            let qkv_orig = det_f32(num_tokens * d_qkv, 31 + head_dim, 2.5);
            let q_norm = det_f32(head_dim, 7, 1.5);
            let k_norm = det_f32(head_dim, 13, 1.5);
            let eps = 1e-6_f32;

            let mut qkv = qkv_orig.clone();
            packed_qkv_qk_norm_cpu_ref(
                &mut qkv,
                &q_norm,
                &k_norm,
                num_tokens,
                n_heads,
                n_kv_heads,
                head_dim,
                eps,
            )
            .expect("packed_qkv_qk_norm_cpu_ref");

            for tok in 0..num_tokens {
                let row = tok * d_qkv;
                // Check V heads are bit-for-bit untouched
                let v_start = row + (n_heads + n_kv_heads) * head_dim;
                assert_eq!(
                    &qkv[v_start..v_start + n_kv_heads * head_dim],
                    &qkv_orig[v_start..v_start + n_kv_heads * head_dim],
                    "V heads must be completely untouched by QK-RMSNorm"
                );
                // Check Q and K heads have RMS = 1 before gamma
                for h in 0..(n_heads + n_kv_heads) {
                    let g = if h < n_heads { &q_norm } else { &k_norm };
                    let hb = row + h * head_dim;
                    let ms: f64 = qkv_orig[hb..hb + head_dim]
                        .iter()
                        .map(|&x| (x as f64) * (x as f64))
                        .sum::<f64>()
                        / (head_dim as f64);
                    let inv_rms = 1.0 / (ms + eps as f64).sqrt();
                    for j in 0..head_dim {
                        let exp = (qkv_orig[hb + j] as f64 * inv_rms * g[j] as f64) as f32;
                        assert!((qkv[hb + j] - exp).abs() < 1e-6);
                    }
                }
            }
        }
    }
}
