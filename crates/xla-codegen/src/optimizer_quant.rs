//! Block-wise 8-bit and 4-bit quantized-state fused AdamW PTX kernels (for both FP32 and Q4
//! stochastic-rounding weights) targeting NVIDIA Pascal (`sm_61`, GTX 1080) and Maxwell (`sm_52`).
//!
//! # State Quantization Layouts
//! - **8-bit (`ADAMW_8BIT_BLOCK_SIZE = 256`)**:
//!   - `m_q8`: planar `i8` signed linear symmetric (`m = q_i8 * scale_m`, `scale_m = max(|m|) / 127.0`),
//!     followed by 16-byte-aligned `f32` per-block scales.
//!   - `v_q8`: planar `u8` unsigned non-negative sqrt-space (`sv = q_u8 * scale_sv`, `v = sv * sv`,
//!     `scale_sv = max(sv) / 255.0`), followed by 16-byte-aligned `f32` per-block scales.
//! - **4-bit (`ADAMW_4BIT_BLOCK_SIZE = 128`)**:
//!   - `m_q4`: planar packed nibbles (low nibble = even idx, high nibble = odd idx), biased `+8`
//!     (`m = (q - 8) * scale_m`, `scale_m = max(|m|) / 7.0`, `0.0 -> 8`; zero-initialized buffers
//!     with `scale == 0.0` automatically dequantize to exact `0.0`), followed by 16-byte-aligned
//!     `f32` per-block scales.
//!   - `v_q4`: planar packed nibbles, unsigned sqrt-space (`sv = q * scale_sv`, `v = sv * sv`,
//!     `scale_sv = max(sv) / 15.0`), followed by 16-byte-aligned `f32` per-block scales.
//!
//! # Chunked Offload Support
//! All four kernels accept `elem_offset` (a multiple of `256` for 8-bit or `128` for 4-bit) so an
//! offload engine can update `[elem_offset .. elem_offset + numel)` of a full VRAM weight &
//! gradient tensor in-place using a chunk-sized `(m_q, v_q)` staging buffer starting at offset `0`.

use std::ffi::c_void;
use std::fmt::Write;

use xla_ir::q4_layout;
use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, VramArena};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::error::{CodegenError, Result};
use crate::optimizer::{AdamWParams, AdamWQ4Config, AdamWQ4Expected, OPTIMIZER_THREADS};

/// Quantization block size (elements per `f32` scale) for 8-bit AdamW optimizer states.
pub const ADAMW_8BIT_BLOCK_SIZE: usize = 256;

/// Quantization block size (elements per `f32` scale) for 4-bit AdamW optimizer states.
pub const ADAMW_4BIT_BLOCK_SIZE: usize = 128;

/// Golden-ratio odd constant matching `optimizer.rs` for per-element Murmur3 PRNG seeding.
const SEED_MIX_MUL: u32 = 0x9E37_79B9;

const ADAMW_8BIT_F32_KERNEL_NAME: &str = "adamw_8bit_f32";
const ADAMW_4BIT_F32_KERNEL_NAME: &str = "adamw_4bit_f32";

// ============================================================================
// Planar Block Layouts
// ============================================================================

/// Planar byte layout for a block-quantized optimizer state buffer (`m_q` or `v_q`):
/// `[0 .. data_bytes)` quantized data, `[data_bytes .. scales_offset)` 16-byte alignment padding,
/// `[scales_offset .. total_bytes)` `num_blocks` little-endian `f32` block scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantStateLayout {
    /// Number of logical scalar elements represented by this buffer.
    pub numel: usize,
    /// Quantization block size (`256` for 8-bit, `128` for 4-bit).
    pub block_size: usize,
    /// Quantized payload bytes (`numel` for 8-bit, `ceil(numel / 2)` for 4-bit).
    pub data_bytes: usize,
    /// 16-byte-aligned byte offset where per-block `f32` scales begin.
    pub scales_offset: usize,
    /// Number of quantization blocks (`ceil(numel / block_size)`).
    pub num_blocks: usize,
    /// Total buffer size in bytes (`scales_offset + num_blocks * 4`).
    pub total_bytes: usize,
}

/// Computes the canonical planar layout for an 8-bit quantized optimizer state buffer
/// (`block_size = 256`, `1` byte/element, 16-byte-aligned `f32` scales).
#[inline]
pub fn quant8_layout(numel: usize) -> QuantStateLayout {
    let block_size = ADAMW_8BIT_BLOCK_SIZE;
    let data_bytes = numel;
    let scales_offset = (data_bytes + 15) & !15;
    let num_blocks = numel.div_ceil(block_size);
    let total_bytes = scales_offset + num_blocks * 4;
    QuantStateLayout {
        numel,
        block_size,
        data_bytes,
        scales_offset,
        num_blocks,
        total_bytes,
    }
}

/// Computes the canonical planar layout for a 4-bit quantized optimizer state buffer
/// (`block_size = 128`, packed nibbles: low nibble = even idx, high nibble = odd idx,
/// 16-byte-aligned `f32` scales).
#[inline]
pub fn quant4_layout(numel: usize) -> QuantStateLayout {
    let block_size = ADAMW_4BIT_BLOCK_SIZE;
    let data_bytes = numel.div_ceil(2);
    let scales_offset = (data_bytes + 15) & !15;
    let num_blocks = numel.div_ceil(block_size);
    let total_bytes = scales_offset + num_blocks * 4;
    QuantStateLayout {
        numel,
        block_size,
        data_bytes,
        scales_offset,
        num_blocks,
        total_bytes,
    }
}

// ============================================================================
// Host Encode / Decode Helpers
// ============================================================================

#[inline]
fn read_f32_le(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(buf[off..off + 4].try_into().expect("4-byte f32 slice"))
}

#[inline]
fn write_f32_le(buf: &mut [u8], off: usize, val: f32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn read_nibble(buf: &[u8], idx: usize) -> u8 {
    let byte = buf[idx >> 1];
    if (idx & 1) == 0 {
        byte & 0x0F
    } else {
        (byte >> 4) & 0x0F
    }
}

#[inline]
fn write_nibble_pair(buf: &mut [u8], byte_idx: usize, lo: u8, hi: u8) {
    buf[byte_idx] = (lo & 0x0F) | ((hi & 0x0F) << 4);
}

/// Encodes FP32 values into the canonical 8-bit signed linear symmetric layout (`block_size = 256`).
pub fn encode_q8_signed_host(vals: &[f32]) -> Vec<u8> {
    let layout = quant8_layout(vals.len());
    let mut out = vec![0u8; layout.total_bytes];
    for b in 0..layout.num_blocks {
        let start = b * ADAMW_8BIT_BLOCK_SIZE;
        let end = (start + ADAMW_8BIT_BLOCK_SIZE).min(vals.len());
        let mut max_abs = 0.0f32;
        for &x in &vals[start..end] {
            max_abs = max_abs.max(x.abs());
        }
        let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
        write_f32_le(&mut out, layout.scales_offset + b * 4, scale);
        for i in start..end {
            let q = if scale == 0.0 {
                0i8
            } else {
                (vals[i] / scale).round_ties_even().clamp(-127.0, 127.0) as i8
            };
            out[i] = q as u8;
        }
    }
    out
}

/// Encodes non-negative FP32 second-moment values (`v >= 0`) into the canonical 8-bit unsigned
/// sqrt-space layout (`block_size = 256`, storing `sv = sqrt(v)` quantized to `u8`).
pub fn encode_q8_unsigned_sqrt_host(vals: &[f32]) -> Vec<u8> {
    let layout = quant8_layout(vals.len());
    let mut out = vec![0u8; layout.total_bytes];
    let mut sv_buf = [0.0f32; ADAMW_8BIT_BLOCK_SIZE];
    for b in 0..layout.num_blocks {
        let start = b * ADAMW_8BIT_BLOCK_SIZE;
        let end = (start + ADAMW_8BIT_BLOCK_SIZE).min(vals.len());
        let len = end - start;
        let mut max_sv = 0.0f32;
        for j in 0..len {
            let sv = vals[start + j].max(0.0).sqrt();
            sv_buf[j] = sv;
            max_sv = max_sv.max(sv);
        }
        let scale = if max_sv == 0.0 { 0.0 } else { max_sv / 255.0 };
        write_f32_le(&mut out, layout.scales_offset + b * 4, scale);
        for j in 0..len {
            let q = if scale == 0.0 {
                0u8
            } else {
                (sv_buf[j] / scale).round_ties_even().clamp(0.0, 255.0) as u8
            };
            out[start + j] = q;
        }
    }
    out
}

/// Encodes FP32 values into the canonical 4-bit signed biased-`+8` layout (`block_size = 128`).
pub fn encode_q4_signed_host(vals: &[f32]) -> Vec<u8> {
    let layout = quant4_layout(vals.len());
    let mut out = vec![0u8; layout.total_bytes];
    for b in 0..layout.num_blocks {
        let start = b * ADAMW_4BIT_BLOCK_SIZE;
        let end = (start + ADAMW_4BIT_BLOCK_SIZE).min(vals.len());
        let mut max_abs = 0.0f32;
        for &x in &vals[start..end] {
            max_abs = max_abs.max(x.abs());
        }
        let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
        write_f32_le(&mut out, layout.scales_offset + b * 4, scale);
        let mut i = start;
        while i < end {
            let q0 = if scale == 0.0 {
                8u8
            } else {
                ((vals[i] / scale).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8
            };
            let q1 = if i + 1 < end {
                if scale == 0.0 {
                    8u8
                } else {
                    ((vals[i + 1] / scale).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8
                }
            } else {
                0u8
            };
            write_nibble_pair(&mut out, i >> 1, q0, q1);
            i += 2;
        }
    }
    out
}

/// Encodes non-negative FP32 second-moment values (`v >= 0`) into the canonical 4-bit unsigned
/// sqrt-space layout (`block_size = 128`, storing `sv = sqrt(v)` quantized to `0..=15`).
pub fn encode_q4_unsigned_sqrt_host(vals: &[f32]) -> Vec<u8> {
    let layout = quant4_layout(vals.len());
    let mut out = vec![0u8; layout.total_bytes];
    let mut sv_buf = [0.0f32; ADAMW_4BIT_BLOCK_SIZE];
    for b in 0..layout.num_blocks {
        let start = b * ADAMW_4BIT_BLOCK_SIZE;
        let end = (start + ADAMW_4BIT_BLOCK_SIZE).min(vals.len());
        let len = end - start;
        let mut max_sv = 0.0f32;
        for j in 0..len {
            let sv = vals[start + j].max(0.0).sqrt();
            sv_buf[j] = sv;
            max_sv = max_sv.max(sv);
        }
        let scale = if max_sv == 0.0 { 0.0 } else { max_sv / 15.0 };
        write_f32_le(&mut out, layout.scales_offset + b * 4, scale);
        let q4_v = |sv: f32| -> u8 {
            if scale == 0.0 || sv <= 0.0 {
                0u8
            } else {
                (sv / scale).round_ties_even().clamp(1.0, 15.0) as u8
            }
        };
        let mut j = 0;
        while j < len {
            let q0 = q4_v(sv_buf[j]);
            let q1 = if j + 1 < len { q4_v(sv_buf[j + 1]) } else { 0u8 };
            write_nibble_pair(&mut out, (start + j) >> 1, q0, q1);
            j += 2;
        }
    }
    out
}

/// Decodes an 8-bit signed linear symmetric buffer (`block_size = 256`) to FP32 `m` values
/// (`m = (q_i8 as f32) * scale`).
pub fn decode_q8_signed_host(buf: &[u8], numel: usize) -> Result<Vec<f32>> {
    let layout = quant8_layout(numel);
    if buf.len() < layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "decode_q8_signed_host buffer too small: need {} bytes, got {}",
            layout.total_bytes,
            buf.len()
        )));
    }
    let mut out = Vec::with_capacity(numel);
    for b in 0..layout.num_blocks {
        let scale = read_f32_le(buf, layout.scales_offset + b * 4);
        let start = b * ADAMW_8BIT_BLOCK_SIZE;
        let end = (start + ADAMW_8BIT_BLOCK_SIZE).min(numel);
        for &raw in &buf[start..end] {
            let q = raw as i8;
            out.push(f32::from(q) * scale);
        }
    }
    Ok(out)
}

/// Decodes an 8-bit unsigned sqrt-space buffer (`block_size = 256`) to FP32 second-moment `v`
/// values (`sv = (q_u8 as f32) * scale; v = sv * sv`).
pub fn decode_q8_unsigned_sqrt_host(buf: &[u8], numel: usize) -> Result<Vec<f32>> {
    let layout = quant8_layout(numel);
    if buf.len() < layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "decode_q8_unsigned_sqrt_host buffer too small: need {} bytes, got {}",
            layout.total_bytes,
            buf.len()
        )));
    }
    let mut out = Vec::with_capacity(numel);
    for b in 0..layout.num_blocks {
        let scale = read_f32_le(buf, layout.scales_offset + b * 4);
        let start = b * ADAMW_8BIT_BLOCK_SIZE;
        let end = (start + ADAMW_8BIT_BLOCK_SIZE).min(numel);
        for &raw in &buf[start..end] {
            let sv = f32::from(raw) * scale;
            out.push(sv * sv);
        }
    }
    Ok(out)
}

/// Decodes a 4-bit signed biased-`+8` buffer (`block_size = 128`) to FP32 `m` values
/// (`m = (q as f32 - 8.0) * scale`).
pub fn decode_q4_signed_host(buf: &[u8], numel: usize) -> Result<Vec<f32>> {
    let layout = quant4_layout(numel);
    if buf.len() < layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "decode_q4_signed_host buffer too small: need {} bytes, got {}",
            layout.total_bytes,
            buf.len()
        )));
    }
    let mut out = Vec::with_capacity(numel);
    for b in 0..layout.num_blocks {
        let scale = read_f32_le(buf, layout.scales_offset + b * 4);
        let start = b * ADAMW_4BIT_BLOCK_SIZE;
        let end = (start + ADAMW_4BIT_BLOCK_SIZE).min(numel);
        for i in start..end {
            let q = read_nibble(buf, i);
            out.push((f32::from(q) - 8.0) * scale);
        }
    }
    Ok(out)
}

/// Decodes a 4-bit unsigned sqrt-space buffer (`block_size = 128`) to FP32 second-moment `v`
/// values (`sv = (q as f32) * scale; v = sv * sv`).
pub fn decode_q4_unsigned_sqrt_host(buf: &[u8], numel: usize) -> Result<Vec<f32>> {
    let layout = quant4_layout(numel);
    if buf.len() < layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "decode_q4_unsigned_sqrt_host buffer too small: need {} bytes, got {}",
            layout.total_bytes,
            buf.len()
        )));
    }
    let mut out = Vec::with_capacity(numel);
    for b in 0..layout.num_blocks {
        let scale = read_f32_le(buf, layout.scales_offset + b * 4);
        let start = b * ADAMW_4BIT_BLOCK_SIZE;
        let end = (start + ADAMW_4BIT_BLOCK_SIZE).min(numel);
        for i in start..end {
            let q = read_nibble(buf, i);
            let sv = f32::from(q) * scale;
            out.push(sv * sv);
        }
    }
    Ok(out)
}

// ============================================================================
// CPU Reference Implementations (exact match to PTX kernels)
// ============================================================================

/// Reference CPU implementation of 8-bit quantized-state decoupled AdamW on FP32 weights,
/// updating `w`, `m_q8`, and `v_q8` in-place.
pub fn adamw_8bit_f32_cpu_ref(
    w: &mut [f32],
    grad: &[f32],
    m_q8: &mut [u8],
    v_q8: &mut [u8],
    params: AdamWParams,
) -> Result<()> {
    params.validate()?;
    let numel = w.len();
    if grad.len() != numel {
        return Err(CodegenError::InvalidLaunch(format!(
            "adamw_8bit_f32_cpu_ref length mismatch: w={numel}, grad={}",
            grad.len()
        )));
    }
    let layout = quant8_layout(numel);
    if m_q8.len() < layout.total_bytes || v_q8.len() < layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "adamw_8bit_f32_cpu_ref state buffer too small: need {} bytes, got m_q8={}, v_q8={}",
            layout.total_bytes,
            m_q8.len(),
            v_q8.len()
        )));
    }

    let inv_bc1 = params.inv_bc1();
    let sqrt_inv_bc2 = params.inv_bc2().sqrt();
    let one_m_b1 = 1.0 - params.beta1;
    let one_m_b2 = 1.0 - params.beta2;
    let wd_scale = 1.0 - params.lr * params.weight_decay;

    let mut m_blk = [0.0f32; ADAMW_8BIT_BLOCK_SIZE];
    let mut sv_blk = [0.0f32; ADAMW_8BIT_BLOCK_SIZE];

    for b in 0..layout.num_blocks {
        let s_off = layout.scales_offset + b * 4;
        let sm_old = read_f32_le(m_q8, s_off);
        let sv_old_scale = read_f32_le(v_q8, s_off);
        let start = b * ADAMW_8BIT_BLOCK_SIZE;
        let end = (start + ADAMW_8BIT_BLOCK_SIZE).min(numel);
        let len = end - start;

        let mut max_m = 0.0f32;
        let mut max_sv = 0.0f32;
        for j in 0..len {
            let i = start + j;
            let m_old = f32::from(m_q8[i] as i8) * sm_old;
            let sv_old = f32::from(v_q8[i]) * sv_old_scale;
            let v_old = sv_old * sv_old;

            let g = grad[i] * params.grad_scale;
            let m_new = params.beta1 * m_old + one_m_b1 * g;
            let v_new = params.beta2 * v_old + one_m_b2 * g * g;
            let sv_new = v_new.sqrt();

            let m_hat = m_new * inv_bc1;
            let sqrt_v_hat = sv_new * sqrt_inv_bc2;
            w[i] = w[i] * wd_scale - params.lr * m_hat / (sqrt_v_hat + params.eps);

            m_blk[j] = m_new;
            sv_blk[j] = sv_new;
            max_m = max_m.max(m_new.abs());
            max_sv = max_sv.max(sv_new);
        }

        let sm_new = if max_m == 0.0 { 0.0 } else { max_m / 127.0 };
        let sv_new_scale = if max_sv == 0.0 { 0.0 } else { max_sv / 255.0 };
        write_f32_le(m_q8, s_off, sm_new);
        write_f32_le(v_q8, s_off, sv_new_scale);

        for j in 0..len {
            let i = start + j;
            let qm = if sm_new == 0.0 {
                0i8
            } else {
                (m_blk[j] / sm_new).round_ties_even().clamp(-127.0, 127.0) as i8
            };
            let qv = if sv_new_scale == 0.0 {
                0u8
            } else {
                (sv_blk[j] / sv_new_scale)
                    .round_ties_even()
                    .clamp(0.0, 255.0) as u8
            };
            m_q8[i] = qm as u8;
            v_q8[i] = qv;
        }
    }
    Ok(())
}

/// Reference CPU helper for [`AdamW8BitQ4Kernel`]: dequantizes `w_q4`, updates `m_q8` and `v_q8`
/// in-place, and returns the exact expected FP32 updated weights and new per-group Q4 scales
/// prior to stochastic rounding.
pub fn adamw_8bit_q4_expected_fp32_cpu_ref(
    w_q4: &[u8],
    grad: &[f32],
    m_q8: &mut [u8],
    v_q8: &mut [u8],
    numel: usize,
    group_size: usize,
    params: AdamWParams,
) -> Result<AdamWQ4Expected> {
    params.validate()?;
    let w_layout = q4_layout(numel, group_size)?;
    if w_q4.len() < w_layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "adamw_8bit_q4_expected_fp32_cpu_ref w_q4 buffer too small: need {} bytes, got {}",
            w_layout.total_bytes,
            w_q4.len()
        )));
    }
    if grad.len() != numel {
        return Err(CodegenError::InvalidLaunch(format!(
            "adamw_8bit_q4_expected_fp32_cpu_ref grad length mismatch: numel={numel}, grad={}",
            grad.len()
        )));
    }
    let state_layout = quant8_layout(numel);
    if m_q8.len() < state_layout.total_bytes || v_q8.len() < state_layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "adamw_8bit_q4_expected_fp32_cpu_ref state buffer too small: need {} bytes, got m_q8={}, v_q8={}",
            state_layout.total_bytes,
            m_q8.len(),
            v_q8.len()
        )));
    }

    let inv_bc1 = params.inv_bc1();
    let sqrt_inv_bc2 = params.inv_bc2().sqrt();
    let one_m_b1 = 1.0 - params.beta1;
    let one_m_b2 = 1.0 - params.beta2;
    let wd_scale = 1.0 - params.lr * params.weight_decay;

    let mut w_fp32 = Vec::with_capacity(numel);
    let mut m_blk = [0.0f32; ADAMW_8BIT_BLOCK_SIZE];
    let mut sv_blk = [0.0f32; ADAMW_8BIT_BLOCK_SIZE];

    for b in 0..state_layout.num_blocks {
        let s_off = state_layout.scales_offset + b * 4;
        let sm_old = read_f32_le(m_q8, s_off);
        let sv_old_scale = read_f32_le(v_q8, s_off);
        let start = b * ADAMW_8BIT_BLOCK_SIZE;
        let end = (start + ADAMW_8BIT_BLOCK_SIZE).min(numel);
        let len = end - start;

        let mut max_m = 0.0f32;
        let mut max_sv = 0.0f32;
        for j in 0..len {
            let i = start + j;
            let w_grp = i / group_size;
            let sw_old = read_f32_le(w_q4, w_layout.scales_offset + w_grp * 4);
            let qw = read_nibble(w_q4, i);
            let w_old = (f32::from(qw) - 8.0) * sw_old;

            let m_old = f32::from(m_q8[i] as i8) * sm_old;
            let sv_old = f32::from(v_q8[i]) * sv_old_scale;
            let v_old = sv_old * sv_old;

            let g = grad[i] * params.grad_scale;
            let m_new = params.beta1 * m_old + one_m_b1 * g;
            let v_new = params.beta2 * v_old + one_m_b2 * g * g;
            let sv_new = v_new.sqrt();

            let m_hat = m_new * inv_bc1;
            let sqrt_v_hat = sv_new * sqrt_inv_bc2;
            let w_new = w_old * wd_scale - params.lr * m_hat / (sqrt_v_hat + params.eps);

            w_fp32.push(w_new);
            m_blk[j] = m_new;
            sv_blk[j] = sv_new;
            max_m = max_m.max(m_new.abs());
            max_sv = max_sv.max(sv_new);
        }

        let sm_new = if max_m == 0.0 { 0.0 } else { max_m / 127.0 };
        let sv_new_scale = if max_sv == 0.0 { 0.0 } else { max_sv / 255.0 };
        write_f32_le(m_q8, s_off, sm_new);
        write_f32_le(v_q8, s_off, sv_new_scale);

        for j in 0..len {
            let i = start + j;
            let qm = if sm_new == 0.0 {
                0i8
            } else {
                (m_blk[j] / sm_new).round_ties_even().clamp(-127.0, 127.0) as i8
            };
            let qv = if sv_new_scale == 0.0 {
                0u8
            } else {
                (sv_blk[j] / sv_new_scale)
                    .round_ties_even()
                    .clamp(0.0, 255.0) as u8
            };
            m_q8[i] = qm as u8;
            v_q8[i] = qv;
        }
    }

    let mut scales = Vec::with_capacity(w_layout.num_blocks);
    for g in 0..w_layout.num_blocks {
        let start = g * group_size;
        let end = (start + group_size).min(numel);
        let mut max_abs = 0.0f32;
        for &val in &w_fp32[start..end] {
            max_abs = max_abs.max(val.abs());
        }
        scales.push(if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 });
    }

    Ok(AdamWQ4Expected { w_fp32, scales })
}

/// Reference CPU implementation of 4-bit quantized-state decoupled AdamW on FP32 weights,
/// updating `w`, `m_q4`, and `v_q4` in-place.
pub fn adamw_4bit_f32_cpu_ref(
    w: &mut [f32],
    grad: &[f32],
    m_q4: &mut [u8],
    v_q4: &mut [u8],
    params: AdamWParams,
) -> Result<()> {
    params.validate()?;
    let numel = w.len();
    if grad.len() != numel {
        return Err(CodegenError::InvalidLaunch(format!(
            "adamw_4bit_f32_cpu_ref length mismatch: w={numel}, grad={}",
            grad.len()
        )));
    }
    let layout = quant4_layout(numel);
    if m_q4.len() < layout.total_bytes || v_q4.len() < layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "adamw_4bit_f32_cpu_ref state buffer too small: need {} bytes, got m_q4={}, v_q4={}",
            layout.total_bytes,
            m_q4.len(),
            v_q4.len()
        )));
    }

    let inv_bc1 = params.inv_bc1();
    let sqrt_inv_bc2 = params.inv_bc2().sqrt();
    let one_m_b1 = 1.0 - params.beta1;
    let one_m_b2 = 1.0 - params.beta2;
    let wd_scale = 1.0 - params.lr * params.weight_decay;

    let mut m_blk = [0.0f32; ADAMW_4BIT_BLOCK_SIZE];
    let mut sv_blk = [0.0f32; ADAMW_4BIT_BLOCK_SIZE];

    for b in 0..layout.num_blocks {
        let s_off = layout.scales_offset + b * 4;
        let sm_old = read_f32_le(m_q4, s_off);
        let sv_old_scale = read_f32_le(v_q4, s_off);
        let start = b * ADAMW_4BIT_BLOCK_SIZE;
        let end = (start + ADAMW_4BIT_BLOCK_SIZE).min(numel);
        let len = end - start;

        let mut max_m = 0.0f32;
        let mut max_sv = 0.0f32;
        for j in 0..len {
            let i = start + j;
            let qm_old = read_nibble(m_q4, i);
            let qv_old = read_nibble(v_q4, i);
            let m_old = (f32::from(qm_old) - 8.0) * sm_old;
            let sv_old = f32::from(qv_old) * sv_old_scale;
            let v_old = sv_old * sv_old;

            let g = grad[i] * params.grad_scale;
            let m_new = params.beta1 * m_old + one_m_b1 * g;
            let v_new = params.beta2 * v_old + one_m_b2 * g * g;
            let sv_new = v_new.sqrt();

            let m_hat = m_new * inv_bc1;
            let sqrt_v_hat = sv_new * sqrt_inv_bc2;
            w[i] = w[i] * wd_scale - params.lr * m_hat / (sqrt_v_hat + params.eps);

            m_blk[j] = m_new;
            sv_blk[j] = sv_new;
            max_m = max_m.max(m_new.abs());
            max_sv = max_sv.max(sv_new);
        }

        let sm_new = if max_m == 0.0 { 0.0 } else { max_m / 7.0 };
        let sv_new_scale = if max_sv == 0.0 { 0.0 } else { max_sv / 15.0 };
        write_f32_le(m_q4, s_off, sm_new);
        write_f32_le(v_q4, s_off, sv_new_scale);

        let qv_of = |sv: f32| -> u8 {
            if sv_new_scale == 0.0 || sv <= 0.0 {
                0u8
            } else {
                (sv / sv_new_scale).round_ties_even().clamp(1.0, 15.0) as u8
            }
        };
        let mut j = 0;
        while j < len {
            let qm0 = if sm_new == 0.0 {
                8u8
            } else {
                ((m_blk[j] / sm_new).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8
            };
            let qv0 = qv_of(sv_blk[j]);
            let (qm1, qv1) = if j + 1 < len {
                let qm = if sm_new == 0.0 {
                    8u8
                } else {
                    ((m_blk[j + 1] / sm_new).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8
                };
                (qm, qv_of(sv_blk[j + 1]))
            } else {
                (0u8, 0u8)
            };
            let byte_idx = (start + j) >> 1;
            write_nibble_pair(m_q4, byte_idx, qm0, qm1);
            write_nibble_pair(v_q4, byte_idx, qv0, qv1);
            j += 2;
        }
    }
    Ok(())
}

/// Reference CPU helper for [`AdamW4BitQ4Kernel`]: dequantizes `w_q4`, updates `m_q4` and `v_q4`
/// in-place, and returns the exact expected FP32 updated weights and new per-group Q4 scales
/// prior to stochastic rounding.
pub fn adamw_4bit_q4_expected_fp32_cpu_ref(
    w_q4: &[u8],
    grad: &[f32],
    m_q4: &mut [u8],
    v_q4: &mut [u8],
    numel: usize,
    group_size: usize,
    params: AdamWParams,
) -> Result<AdamWQ4Expected> {
    params.validate()?;
    let w_layout = q4_layout(numel, group_size)?;
    if w_q4.len() < w_layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "adamw_4bit_q4_expected_fp32_cpu_ref w_q4 buffer too small: need {} bytes, got {}",
            w_layout.total_bytes,
            w_q4.len()
        )));
    }
    if grad.len() != numel {
        return Err(CodegenError::InvalidLaunch(format!(
            "adamw_4bit_q4_expected_fp32_cpu_ref grad length mismatch: numel={numel}, grad={}",
            grad.len()
        )));
    }
    let state_layout = quant4_layout(numel);
    if m_q4.len() < state_layout.total_bytes || v_q4.len() < state_layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "adamw_4bit_q4_expected_fp32_cpu_ref state buffer too small: need {} bytes, got m_q4={}, v_q4={}",
            state_layout.total_bytes,
            m_q4.len(),
            v_q4.len()
        )));
    }

    let inv_bc1 = params.inv_bc1();
    let sqrt_inv_bc2 = params.inv_bc2().sqrt();
    let one_m_b1 = 1.0 - params.beta1;
    let one_m_b2 = 1.0 - params.beta2;
    let wd_scale = 1.0 - params.lr * params.weight_decay;

    let mut w_fp32 = Vec::with_capacity(numel);
    let mut m_blk = [0.0f32; ADAMW_4BIT_BLOCK_SIZE];
    let mut sv_blk = [0.0f32; ADAMW_4BIT_BLOCK_SIZE];

    for b in 0..state_layout.num_blocks {
        let s_off = state_layout.scales_offset + b * 4;
        let sm_old = read_f32_le(m_q4, s_off);
        let sv_old_scale = read_f32_le(v_q4, s_off);
        let start = b * ADAMW_4BIT_BLOCK_SIZE;
        let end = (start + ADAMW_4BIT_BLOCK_SIZE).min(numel);
        let len = end - start;

        let mut max_m = 0.0f32;
        let mut max_sv = 0.0f32;
        for j in 0..len {
            let i = start + j;
            let w_grp = i / group_size;
            let sw_old = read_f32_le(w_q4, w_layout.scales_offset + w_grp * 4);
            let qw = read_nibble(w_q4, i);
            let w_old = (f32::from(qw) - 8.0) * sw_old;

            let qm_old = read_nibble(m_q4, i);
            let qv_old = read_nibble(v_q4, i);
            let m_old = (f32::from(qm_old) - 8.0) * sm_old;
            let sv_old = f32::from(qv_old) * sv_old_scale;
            let v_old = sv_old * sv_old;

            let g = grad[i] * params.grad_scale;
            let m_new = params.beta1 * m_old + one_m_b1 * g;
            let v_new = params.beta2 * v_old + one_m_b2 * g * g;
            let sv_new = v_new.sqrt();

            let m_hat = m_new * inv_bc1;
            let sqrt_v_hat = sv_new * sqrt_inv_bc2;
            let w_new = w_old * wd_scale - params.lr * m_hat / (sqrt_v_hat + params.eps);

            w_fp32.push(w_new);
            m_blk[j] = m_new;
            sv_blk[j] = sv_new;
            max_m = max_m.max(m_new.abs());
            max_sv = max_sv.max(sv_new);
        }

        let sm_new = if max_m == 0.0 { 0.0 } else { max_m / 7.0 };
        let sv_new_scale = if max_sv == 0.0 { 0.0 } else { max_sv / 15.0 };
        write_f32_le(m_q4, s_off, sm_new);
        write_f32_le(v_q4, s_off, sv_new_scale);

        let qv_of = |sv: f32| -> u8 {
            if sv_new_scale == 0.0 || sv <= 0.0 {
                0u8
            } else {
                (sv / sv_new_scale).round_ties_even().clamp(1.0, 15.0) as u8
            }
        };
        let mut j = 0;
        while j < len {
            let qm0 = if sm_new == 0.0 {
                8u8
            } else {
                ((m_blk[j] / sm_new).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8
            };
            let qv0 = qv_of(sv_blk[j]);
            let (qm1, qv1) = if j + 1 < len {
                let qm = if sm_new == 0.0 {
                    8u8
                } else {
                    ((m_blk[j + 1] / sm_new).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8
                };
                (qm, qv_of(sv_blk[j + 1]))
            } else {
                (0u8, 0u8)
            };
            let byte_idx = (start + j) >> 1;
            write_nibble_pair(m_q4, byte_idx, qm0, qm1);
            write_nibble_pair(v_q4, byte_idx, qv0, qv1);
            j += 2;
        }
    }

    let mut scales = Vec::with_capacity(w_layout.num_blocks);
    for g in 0..w_layout.num_blocks {
        let start = g * group_size;
        let end = (start + group_size).min(numel);
        let mut max_abs = 0.0f32;
        for &val in &w_fp32[start..end] {
            max_abs = max_abs.max(val.abs());
        }
        scales.push(if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 });
    }

    Ok(AdamWQ4Expected { w_fp32, scales })
}

// ============================================================================
// Launch Arguments & Config Validation
// ============================================================================

/// Launch arguments for [`AdamW8BitF32Kernel`] and [`AdamW4BitF32Kernel`].
///
/// Updates `[elem_offset .. elem_offset + numel)` of `w` and `grad` in-place using chunk-sized
/// quantized optimizer state buffers `m_q` and `v_q` indexed from offset `0`.
#[derive(Debug, Clone, Copy)]
pub struct AdamWQuantF32LaunchArgs {
    /// Full FP32 parameter buffer (at least `(elem_offset + numel) * 4` bytes), updated in-place.
    pub w: BufferSlice,
    /// Full FP32 gradient buffer (at least `(elem_offset + numel) * 4` bytes), read-only.
    pub grad: BufferSlice,
    /// Chunk-sized quantized first-moment buffer (`quant8_layout(numel)` or `quant4_layout(numel)`).
    pub m_q: BufferSlice,
    /// Chunk-sized quantized second-moment buffer (`quant8_layout(numel)` or `quant4_layout(numel)`).
    pub v_q: BufferSlice,
    /// Number of scalar elements updated in this launch.
    pub numel: u32,
    /// Starting element offset within `w` and `grad` (must be a multiple of `256` for 8-bit
    /// or `128` for 4-bit; `0` for full-tensor updates).
    pub elem_offset: u32,
    /// Optimizer hyperparameters.
    pub params: AdamWParams,
}

impl AdamWQuantF32LaunchArgs {
    /// Convenience constructor for a full-tensor update (`elem_offset = 0`).
    #[inline]
    pub fn full(
        w: BufferSlice,
        grad: BufferSlice,
        m_q: BufferSlice,
        v_q: BufferSlice,
        numel: u32,
        params: AdamWParams,
    ) -> Self {
        Self {
            w,
            grad,
            m_q,
            v_q,
            numel,
            elem_offset: 0,
            params,
        }
    }
}

/// Launch arguments for [`AdamW8BitQ4Kernel`] and [`AdamW4BitQ4Kernel`].
///
/// Updates `[elem_offset .. elem_offset + numel)` of the full `w_total_numel`-element planar Q4
/// weight buffer `w_q4` and FP32 `grad` buffer in-place using chunk-sized quantized state buffers
/// `m_q` and `v_q` indexed from offset `0`.
#[derive(Debug, Clone, Copy)]
pub struct AdamWQuantQ4LaunchArgs {
    /// Full canonical planar `Q4Block` weight buffer (`q4_layout(w_total_numel, group_size)`),
    /// updated in-place via unbiased stochastic rounding.
    pub w_q4: BufferSlice,
    /// Full FP32 gradient buffer (at least `(elem_offset + numel) * 4` bytes), read-only.
    pub grad: BufferSlice,
    /// Chunk-sized quantized first-moment buffer (`quant8_layout(numel)` or `quant4_layout(numel)`).
    pub m_q: BufferSlice,
    /// Chunk-sized quantized second-moment buffer (`quant8_layout(numel)` or `quant4_layout(numel)`).
    pub v_q: BufferSlice,
    /// Number of logical weight elements updated in this launch.
    pub numel: u32,
    /// Starting element offset within `w_q4` and `grad` (must be a multiple of `256` for 8-bit
    /// or `128` for 4-bit, and therefore a multiple of `group_size`).
    pub elem_offset: u32,
    /// Total logical element count of the full `w_q4` tensor (determines `w_q4`'s `scales_offset`).
    pub w_total_numel: u32,
    /// Optimizer hyperparameters (including per-step `rng_seed`).
    pub params: AdamWParams,
}

impl AdamWQuantQ4LaunchArgs {
    /// Convenience constructor for a full-tensor update (`elem_offset = 0, w_total_numel = numel`).
    #[inline]
    pub fn full(
        w_q4: BufferSlice,
        grad: BufferSlice,
        m_q: BufferSlice,
        v_q: BufferSlice,
        numel: u32,
        params: AdamWParams,
    ) -> Self {
        Self {
            w_q4,
            grad,
            m_q,
            v_q,
            numel,
            elem_offset: 0,
            w_total_numel: numel,
            params,
        }
    }
}

fn validate_quant_q4_config(cfg: AdamWQ4Config) -> Result<()> {
    cfg.validate()?;
    if !matches!(cfg.group_size, 2 | 4 | 8 | 16 | 32 | 64 | 128) {
        return Err(CodegenError::InvalidConfig(format!(
            "quantized AdamW Q4 group_size must be a power of 2 in {{2, 4, 8, 16, 32, 64, 128}}, got {}",
            cfg.group_size
        )));
    }
    Ok(())
}

#[inline]
fn adamw_8bit_q4_kernel_name(group_size: usize) -> String {
    format!("adamw_8bit_q4_g{group_size}")
}

#[inline]
fn adamw_4bit_q4_kernel_name(group_size: usize) -> String {
    format!("adamw_4bit_q4_g{group_size}")
}

// ============================================================================
// PTX Emission Helpers
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StateBits {
    Bits8,
    Bits4,
}

impl StateBits {
    #[inline]
    const fn block_size(self) -> u32 {
        match self {
            StateBits::Bits8 => ADAMW_8BIT_BLOCK_SIZE as u32,
            StateBits::Bits4 => ADAMW_4BIT_BLOCK_SIZE as u32,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WeightKind {
    F32,
    Q4 { group_size: usize },
}

impl WeightKind {
    #[inline]
    const fn smem_bytes(self) -> u32 {
        match self {
            WeightKind::Q4 { group_size } if group_size >= 64 => 96,
            _ => 64,
        }
    }
}

/// Emit unbiased Murmur3 `fmix32` stochastic rounding of `w_reg` into a 4-bit biased nibble
/// `dst_q_u32` in `1..=15` (or `8` when `p_sz` is true, matching `optimizer.rs` bit-for-bit).
#[allow(clippy::too_many_arguments)]
fn emit_stochastic_q4_round(
    out: &mut String,
    w_reg: &str,
    elem_idx_u32: &str,
    s_safe_reg: &str,
    p_sz: &str,
    dst_q_u32: &str,
    r_h: &str,
    r_ht: &str,
    s_q: &str,
    f_y: &str,
    f_lo: &str,
    f_t: &str,
    p_up: &str,
) {
    writeln!(out, "    div.rn.f32 {f_y}, {w_reg}, {s_safe_reg};").unwrap();
    writeln!(out, "    selp.f32 {f_y}, 0f00000000, {f_y}, {p_sz};").unwrap();
    writeln!(out, "    max.f32 {f_y}, {f_y}, 0fC0E00000;").unwrap();
    writeln!(out, "    min.f32 {f_y}, {f_y}, 0f40E00000;").unwrap();
    writeln!(out, "    cvt.rmi.f32.f32 {f_lo}, {f_y};").unwrap();
    writeln!(out, "    sub.rn.f32 {f_y}, {f_y}, {f_lo};").unwrap();
    writeln!(out, "    ld.param.u32 {r_ht}, [p_seed_mix];").unwrap();
    writeln!(out, "    xor.b32 {r_h}, {elem_idx_u32}, {r_ht};").unwrap();
    writeln!(out, "    add.u32 {r_h}, {r_h}, 0x9E3779B9;").unwrap();
    writeln!(out, "    shr.u32 {r_ht}, {r_h}, 16;").unwrap();
    writeln!(out, "    xor.b32 {r_h}, {r_h}, {r_ht};").unwrap();
    writeln!(out, "    mul.lo.u32 {r_h}, {r_h}, 0x85EBCA6B;").unwrap();
    writeln!(out, "    shr.u32 {r_ht}, {r_h}, 13;").unwrap();
    writeln!(out, "    xor.b32 {r_h}, {r_h}, {r_ht};").unwrap();
    writeln!(out, "    mul.lo.u32 {r_h}, {r_h}, 0xC2B2AE35;").unwrap();
    writeln!(out, "    shr.u32 {r_ht}, {r_h}, 16;").unwrap();
    writeln!(out, "    xor.b32 {r_h}, {r_h}, {r_ht};").unwrap();
    writeln!(out, "    shr.u32 {r_h}, {r_h}, 8;").unwrap();
    writeln!(out, "    cvt.rn.f32.u32 {f_t}, {r_h};").unwrap();
    writeln!(out, "    mul.rn.f32 {f_t}, {f_t}, 0f33800000;").unwrap();
    writeln!(out, "    setp.lt.f32 {p_up}, {f_t}, {f_y};").unwrap();
    writeln!(out, "    add.rn.f32 {f_t}, {f_lo}, 0f3F800000;").unwrap();
    writeln!(out, "    selp.f32 {f_lo}, {f_t}, {f_lo}, {p_up};").unwrap();
    writeln!(out, "    max.f32 {f_lo}, {f_lo}, 0fC0E00000;").unwrap();
    writeln!(out, "    min.f32 {f_lo}, {f_lo}, 0f40E00000;").unwrap();
    writeln!(out, "    cvt.rni.s32.f32 {s_q}, {f_lo};").unwrap();
    writeln!(out, "    add.s32 {s_q}, {s_q}, 8;").unwrap();
    writeln!(out, "    mov.b32 {dst_q_u32}, {s_q};").unwrap();
}

/// Emit warp-uniform 4-bit nibble packing across 8 adjacent threads into coalesced `u32` stores
/// on full 4-byte-aligned blocks, with exact `u8` stores on partial tail blocks or unaligned bases.
///
/// Consumes `q_reg` (`%r_t2`), clobbers `%r_t0`, `%r_t1`, `%r_t2`, `%r_shfl`, `%p_t0`,
/// `%rd_base`, `%rd_off`, `%rd_a`.
fn emit_pack_and_store_nibbles(
    out: &mut String,
    q_reg: &str,
    base_param: &str,
    elem_idx_reg: &str,
    align_bit: u32,
    label_prefix: &str,
) {
    // Force OOB nibble to 0 so odd-tail high nibbles are always 0.
    writeln!(out, "    selp.u32 %r_t0, {q_reg}, 0, %p_in;").unwrap();
    writeln!(out, "    and.b32 %r_t0, %r_t0, 15;").unwrap();

    // Unconditional warp shuffles (100% uniform across all 32 lanes).
    writeln!(
        out,
        "    shfl.sync.down.b32 %r_shfl, %r_t0, 1, 31, 0xffffffff;"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_shfl, %r_shfl, 4;").unwrap();
    writeln!(out, "    or.b32 %r_t0, %r_t0, %r_shfl;").unwrap();

    writeln!(
        out,
        "    shfl.sync.down.b32 %r_shfl, %r_t0, 2, 31, 0xffffffff;"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_shfl, %r_shfl, 8;").unwrap();
    writeln!(out, "    or.b32 %r_t1, %r_t0, %r_shfl;").unwrap();

    writeln!(
        out,
        "    shfl.sync.down.b32 %r_shfl, %r_t1, 4, 31, 0xffffffff;"
    )
    .unwrap();
    writeln!(out, "    shl.b32 %r_shfl, %r_shfl, 16;").unwrap();
    writeln!(out, "    or.b32 %r_t1, %r_t1, %r_shfl;").unwrap();

    // Coalesced u32 store when block is full and base pointer is 4B-aligned.
    writeln!(out, "    ld.param.u32 %r_t2, [p_align_flags];").unwrap();
    writeln!(out, "    and.b32 %r_t2, %r_t2, {align_bit};").unwrap();
    writeln!(out, "    setp.ne.u32 %p_t0, %r_t2, 0;").unwrap();
    writeln!(out, "    and.pred %p_t0, %p_t0, %p_full;").unwrap();
    writeln!(out, "    @!%p_t0 bra {label_prefix}_BYTE_ST;").unwrap();

    writeln!(out, "    and.b32 %r_t2, %r_tid, 7;").unwrap();
    writeln!(out, "    setp.eq.u32 %p_t0, %r_t2, 0;").unwrap();
    writeln!(out, "    @!%p_t0 bra {label_prefix}_ST_DONE;").unwrap();
    writeln!(out, "    shr.u32 %r_t2, {elem_idx_reg}, 1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_t2;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [{base_param}];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.u32 [%rd_a], %r_t1;").unwrap();
    writeln!(out, "    bra {label_prefix}_ST_DONE;").unwrap();

    // Exact per-byte store for partial tail block or unaligned buffer.
    writeln!(out, "{label_prefix}_BYTE_ST:").unwrap();
    writeln!(out, "    and.b32 %r_t2, %r_tid, 1;").unwrap();
    writeln!(out, "    setp.eq.u32 %p_t0, %r_t2, 0;").unwrap();
    writeln!(out, "    and.pred %p_t0, %p_t0, %p_in;").unwrap();
    writeln!(out, "    @!%p_t0 bra {label_prefix}_ST_DONE;").unwrap();
    writeln!(out, "    shr.u32 %r_t2, {elem_idx_reg}, 1;").unwrap();
    writeln!(out, "    cvt.u64.u32 %rd_off, %r_t2;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [{base_param}];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    st.global.u8 [%rd_a], %r_t0;").unwrap();

    writeln!(out, "{label_prefix}_ST_DONE:").unwrap();
}

/// Emit intra-warp max reduction using `shfl.sync.down.b32` (lane 0 holds warp max).
fn emit_warp_down_max(out: &mut String, val_reg: &str) {
    for delta in [16u32, 8, 4, 2, 1] {
        writeln!(out, "    mov.b32 %r_shfl, {val_reg};").unwrap();
        writeln!(
            out,
            "    shfl.sync.down.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
        )
        .unwrap();
        writeln!(out, "    mov.b32 %ft0, %r_shfl;").unwrap();
        writeln!(out, "    max.f32 {val_reg}, {val_reg}, %ft0;").unwrap();
    }
}

/// Emit unified PTX `.version 7.8` kernel for any `(StateBits, WeightKind)` combination.
fn emit_adamw_quant_ptx(
    state_bits: StateBits,
    weight_kind: WeightKind,
    kernel_name: &str,
    target: TargetArch,
) -> String {
    let smem_bytes = weight_kind.smem_bytes();
    let is_q4_w = matches!(weight_kind, WeightKind::Q4 { .. });
    let w_needs_smem = matches!(weight_kind, WeightKind::Q4 { group_size } if group_size >= 64);

    let mut out = String::with_capacity(8192);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {kernel_name}(").unwrap();
    if is_q4_w {
        writeln!(out, "    .param .u64 p_wq4,").unwrap();
    } else {
        writeln!(out, "    .param .u64 p_w,").unwrap();
    }
    writeln!(out, "    .param .u64 p_grad,").unwrap();
    writeln!(out, "    .param .u64 p_m_q,").unwrap();
    writeln!(out, "    .param .u64 p_v_q,").unwrap();
    if is_q4_w {
        writeln!(out, "    .param .u64 p_w_scales_off,").unwrap();
    }
    writeln!(out, "    .param .u64 p_state_scales_off,").unwrap();
    writeln!(out, "    .param .u32 p_numel,").unwrap();
    writeln!(out, "    .param .u32 p_elem_offset,").unwrap();
    writeln!(out, "    .param .u32 p_grad_elem_offset,").unwrap();
    writeln!(out, "    .param .u32 p_num_blocks,").unwrap();
    writeln!(out, "    .param .u32 p_align_flags,").unwrap();
    if is_q4_w {
        writeln!(out, "    .param .u32 p_seed_mix,").unwrap();
    }
    writeln!(out, "    .param .f32 p_beta1,").unwrap();
    writeln!(out, "    .param .f32 p_one_m_b1,").unwrap();
    writeln!(out, "    .param .f32 p_beta2,").unwrap();
    writeln!(out, "    .param .f32 p_one_m_b2,").unwrap();
    writeln!(out, "    .param .f32 p_inv_bc1,").unwrap();
    writeln!(out, "    .param .f32 p_sqrt_inv_bc2,").unwrap();
    writeln!(out, "    .param .f32 p_lr,").unwrap();
    writeln!(out, "    .param .f32 p_eps,").unwrap();
    writeln!(out, "    .param .f32 p_wd_scale,").unwrap();
    writeln!(out, "    .param .f32 p_grad_scale").unwrap();
    writeln!(out, ") {{").unwrap();

    writeln!(out, "    .shared .align 16 .b8 smem[{smem_bytes}];").unwrap();
    if is_q4_w {
        writeln!(
            out,
            "    .reg .pred %p_done, %p_blk, %p_in, %p_full, %p_sz, %p_t0, %p_up;"
        )
        .unwrap();
    } else {
        writeln!(
            out,
            "    .reg .pred %p_done, %p_blk, %p_in, %p_full, %p_sz, %p_t0;"
        )
        .unwrap();
    }
    match state_bits {
        StateBits::Bits8 => {
            writeln!(
                out,
                "    .reg .u32 %r_tid, %r_blk, %r_stride, %r_nblk, %r_numel, %r_smem;"
            )
            .unwrap();
        }
        StateBits::Bits4 => {
            writeln!(
                out,
                "    .reg .u32 %r_tid, %r_blk, %r_stride, %r_nblk, %r_end, %r_numel, %r_smem;"
            )
            .unwrap();
        }
    }
    writeln!(
        out,
        "    .reg .u32 %r_lidx, %r_gidx, %r_t0, %r_t1, %r_t2, %r_shfl;"
    )
    .unwrap();
    writeln!(out, "    .reg .s32 %s_q;").unwrap();
    writeln!(out, "    .reg .u64 %rd_base, %rd_off, %rd_a;").unwrap();
    if is_q4_w {
        writeln!(
            out,
            "    .reg .f32 %fm, %fv, %fw, %f_max_m, %f_max_v, %f_max_w, %ft0, %ft1, %fp0;"
        )
        .unwrap();
    } else {
        writeln!(
            out,
            "    .reg .f32 %fm, %fv, %fw, %f_max_m, %f_max_v, %ft0, %ft1, %fp0;"
        )
        .unwrap();
    }

    // Prologue & grid-stride block setup
    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_smem, smem;").unwrap();
    writeln!(out, "    ld.param.u32 %r_numel, [p_numel];").unwrap();
    writeln!(out, "    ld.param.u32 %r_nblk, [p_num_blocks];").unwrap();

    match state_bits {
        StateBits::Bits8 => {
            writeln!(out, "    mov.u32 %r_blk, %ctaid.x;").unwrap();
            writeln!(out, "    mov.u32 %r_stride, %nctaid.x;").unwrap();
        }
        StateBits::Bits4 => {
            // Round block loop bound up to even so both 128-thread halves iterate uniformly.
            writeln!(out, "    add.u32 %r_end, %r_nblk, 1;").unwrap();
            writeln!(out, "    and.b32 %r_end, %r_end, 0xFFFFFFFE;").unwrap();
            writeln!(out, "    mov.u32 %r_t0, %ctaid.x;").unwrap();
            writeln!(out, "    shl.b32 %r_blk, %r_t0, 1;").unwrap();
            writeln!(out, "    shr.u32 %r_t0, %r_tid, 7;").unwrap();
            writeln!(out, "    add.u32 %r_blk, %r_blk, %r_t0;").unwrap();
            writeln!(out, "    mov.u32 %r_t0, %nctaid.x;").unwrap();
            writeln!(out, "    shl.b32 %r_stride, %r_t0, 1;").unwrap();
        }
    }

    // Main block loop (100% uniform exit across all 256 threads in the CTA)
    writeln!(out, "BLK_LOOP:").unwrap();
    match state_bits {
        StateBits::Bits8 => {
            writeln!(out, "    setp.ge.u32 %p_done, %r_blk, %r_nblk;").unwrap();
            writeln!(out, "    @%p_done bra DONE;").unwrap();
            writeln!(out, "    setp.lt.u32 %p_blk, %r_blk, %r_nblk;").unwrap();
            writeln!(out, "    shl.b32 %r_t0, %r_blk, 8;").unwrap();
            writeln!(out, "    add.u32 %r_lidx, %r_t0, %r_tid;").unwrap();
            writeln!(out, "    sub.u32 %r_t1, %r_numel, %r_t0;").unwrap();
            writeln!(out, "    setp.lt.u32 %p_in, %r_tid, %r_t1;").unwrap();
            writeln!(out, "    setp.ge.u32 %p_full, %r_t1, 256;").unwrap();
        }
        StateBits::Bits4 => {
            writeln!(out, "    setp.ge.u32 %p_done, %r_blk, %r_end;").unwrap();
            writeln!(out, "    @%p_done bra DONE;").unwrap();
            writeln!(out, "    setp.lt.u32 %p_blk, %r_blk, %r_nblk;").unwrap();
            writeln!(out, "    shl.b32 %r_t0, %r_blk, 7;").unwrap();
            writeln!(out, "    and.b32 %r_t2, %r_tid, 127;").unwrap();
            writeln!(out, "    add.u32 %r_lidx, %r_t0, %r_t2;").unwrap();
            writeln!(out, "    sub.u32 %r_t1, %r_numel, %r_t0;").unwrap();
            writeln!(out, "    setp.lt.u32 %p_in, %r_t2, %r_t1;").unwrap();
            writeln!(out, "    and.pred %p_in, %p_in, %p_blk;").unwrap();
            writeln!(out, "    setp.ge.u32 %p_full, %r_t1, 128;").unwrap();
            writeln!(out, "    and.pred %p_full, %p_full, %p_blk;").unwrap();
        }
    }

    writeln!(out, "    ld.param.u32 %r_t0, [p_elem_offset];").unwrap();
    writeln!(out, "    add.u32 %r_gidx, %r_t0, %r_lidx;").unwrap();
    writeln!(out, "    mov.f32 %fm, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %fv, 0f00000000;").unwrap();
    writeln!(out, "    mov.f32 %fw, 0f00000000;").unwrap();
    writeln!(out, "    @!%p_in bra AFTER_UPDATE;").unwrap();

    // 1. Dequantize old m and v (using 64-bit byte offsets)
    writeln!(out, "    mul.wide.u32 %rd_off, %r_blk, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_state_scales_off];").unwrap();
    writeln!(out, "    add.u64 %rd_off, %rd_base, %rd_off;").unwrap();

    // m_old
    writeln!(out, "    ld.param.u64 %rd_base, [p_m_q];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fp0, [%rd_a];").unwrap();
    match state_bits {
        StateBits::Bits8 => {
            writeln!(out, "    cvt.u64.u32 %rd_a, %r_lidx;").unwrap();
            writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_a;").unwrap();
            writeln!(out, "    ld.global.s8 %s_q, [%rd_a];").unwrap();
            writeln!(out, "    cvt.rn.f32.s32 %fm, %s_q;").unwrap();
            writeln!(out, "    mul.rn.f32 %fm, %fm, %fp0;").unwrap();
        }
        StateBits::Bits4 => {
            writeln!(out, "    shr.u32 %r_t0, %r_lidx, 1;").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_a, %r_t0;").unwrap();
            writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_a;").unwrap();
            writeln!(out, "    ld.global.u8 %r_t1, [%rd_a];").unwrap();
            writeln!(out, "    and.b32 %r_t0, %r_tid, 1;").unwrap();
            writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
            writeln!(out, "    shr.u32 %r_t1, %r_t1, %r_t0;").unwrap();
            writeln!(out, "    and.b32 %r_t1, %r_t1, 15;").unwrap();
            writeln!(out, "    cvt.rn.f32.u32 %fm, %r_t1;").unwrap();
            writeln!(out, "    sub.rn.f32 %fm, %fm, 0f41000000;").unwrap();
            writeln!(out, "    mul.rn.f32 %fm, %fm, %fp0;").unwrap();
        }
    }

    // v_old (sqrt-space: sv_old = q * scale_sv_old; v_old = sv_old * sv_old)
    writeln!(out, "    ld.param.u64 %rd_base, [p_v_q];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %fp0, [%rd_a];").unwrap();
    match state_bits {
        StateBits::Bits8 => {
            writeln!(out, "    cvt.u64.u32 %rd_a, %r_lidx;").unwrap();
            writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_a;").unwrap();
            writeln!(out, "    ld.global.u8 %r_t1, [%rd_a];").unwrap();
            writeln!(out, "    cvt.rn.f32.u32 %fv, %r_t1;").unwrap();
            writeln!(out, "    mul.rn.f32 %fv, %fv, %fp0;").unwrap();
            writeln!(out, "    mul.rn.f32 %fv, %fv, %fv;").unwrap();
        }
        StateBits::Bits4 => {
            writeln!(out, "    shr.u32 %r_t0, %r_lidx, 1;").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_a, %r_t0;").unwrap();
            writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_a;").unwrap();
            writeln!(out, "    ld.global.u8 %r_t1, [%rd_a];").unwrap();
            writeln!(out, "    and.b32 %r_t0, %r_tid, 1;").unwrap();
            writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
            writeln!(out, "    shr.u32 %r_t1, %r_t1, %r_t0;").unwrap();
            writeln!(out, "    and.b32 %r_t1, %r_t1, 15;").unwrap();
            writeln!(out, "    cvt.rn.f32.u32 %fv, %r_t1;").unwrap();
            writeln!(out, "    mul.rn.f32 %fv, %fv, %fp0;").unwrap();
            writeln!(out, "    mul.rn.f32 %fv, %fv, %fv;").unwrap();
        }
    }

    // 2. Load scaled grad (indexed via p_grad_elem_offset + %r_lidx) and old weight (%r_gidx)
    writeln!(out, "    ld.param.u32 %r_t0, [p_grad_elem_offset];").unwrap();
    writeln!(out, "    add.u32 %r_t0, %r_t0, %r_lidx;").unwrap();
    writeln!(out, "    mul.wide.u32 %rd_off, %r_t0, 4;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_base, [p_grad];").unwrap();
    writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %ft0, [%rd_a];").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_grad_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft0, %ft0, %fp0;").unwrap();

    match weight_kind {
        WeightKind::F32 => {
            writeln!(out, "    mul.wide.u32 %rd_off, %r_gidx, 4;").unwrap();
            writeln!(out, "    ld.param.u64 %rd_base, [p_w];").unwrap();
            writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
            writeln!(out, "    ld.global.f32 %fw, [%rd_a];").unwrap();
        }
        WeightKind::Q4 { group_size } => {
            let log2_gs = group_size.trailing_zeros();
            writeln!(out, "    shr.u32 %r_t0, %r_gidx, {log2_gs};").unwrap();
            writeln!(out, "    mul.wide.u32 %rd_off, %r_t0, 4;").unwrap();
            writeln!(out, "    ld.param.u64 %rd_base, [p_w_scales_off];").unwrap();
            writeln!(out, "    add.u64 %rd_off, %rd_base, %rd_off;").unwrap();
            writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
            writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
            writeln!(out, "    ld.global.nc.f32 %fp0, [%rd_a];").unwrap();
            writeln!(out, "    shr.u32 %r_t0, %r_gidx, 1;").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_a, %r_t0;").unwrap();
            writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_a;").unwrap();
            writeln!(out, "    ld.global.u8 %r_t1, [%rd_a];").unwrap();
            writeln!(out, "    and.b32 %r_t0, %r_tid, 1;").unwrap();
            writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
            writeln!(out, "    shr.u32 %r_t1, %r_t1, %r_t0;").unwrap();
            writeln!(out, "    and.b32 %r_t1, %r_t1, 15;").unwrap();
            writeln!(out, "    cvt.rn.f32.u32 %fw, %r_t1;").unwrap();
            writeln!(out, "    sub.rn.f32 %fw, %fw, 0f41000000;").unwrap();
            writeln!(out, "    mul.rn.f32 %fw, %fw, %fp0;").unwrap();
        }
    }

    // 3. Decoupled AdamW math (exact match to CPU ref; single sqrt for both sv_new & denominator)
    writeln!(out, "    ld.param.f32 %fp0, [p_one_m_b1];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft1, %fp0, %ft0;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_beta1];").unwrap();
    writeln!(out, "    fma.rn.f32 %fm, %fp0, %fm, %ft1;").unwrap();

    writeln!(out, "    mul.rn.f32 %ft1, %ft0, %ft0;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_one_m_b2];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft1, %fp0, %ft1;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_beta2];").unwrap();
    writeln!(out, "    fma.rn.f32 %fv, %fp0, %fv, %ft1;").unwrap();
    writeln!(out, "    sqrt.rn.f32 %fv, %fv;").unwrap();

    writeln!(out, "    ld.param.f32 %fp0, [p_inv_bc1];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft0, %fm, %fp0;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_lr];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft0, %fp0, %ft0;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_sqrt_inv_bc2];").unwrap();
    writeln!(out, "    mul.rn.f32 %ft1, %fv, %fp0;").unwrap();
    writeln!(out, "    ld.param.f32 %fp0, [p_eps];").unwrap();
    writeln!(out, "    add.rn.f32 %ft1, %ft1, %fp0;").unwrap();
    writeln!(out, "    div.rn.f32 %ft0, %ft0, %ft1;").unwrap();

    writeln!(out, "    ld.param.f32 %fp0, [p_wd_scale];").unwrap();
    writeln!(out, "    mul.rn.f32 %fw, %fw, %fp0;").unwrap();
    writeln!(out, "    sub.rn.f32 %fw, %fw, %ft0;").unwrap();

    // For FP32 weights, store w_new immediately while %rd_a is already pointing to w[gidx]!
    if matches!(weight_kind, WeightKind::F32) {
        writeln!(out, "    st.global.f32 [%rd_a], %fw;").unwrap();
    }

    // 4. Block-wide max reductions (all 256 threads participate uniformly!)
    writeln!(out, "AFTER_UPDATE:").unwrap();
    writeln!(out, "    abs.f32 %f_max_m, %fm;").unwrap();
    writeln!(out, "    mov.f32 %f_max_v, %fv;").unwrap();
    emit_warp_down_max(&mut out, "%f_max_m");
    emit_warp_down_max(&mut out, "%f_max_v");

    if let WeightKind::Q4 { group_size } = weight_kind {
        writeln!(out, "    abs.f32 %f_max_w, %fw;").unwrap();
        if group_size <= 32 {
            let mut delta = (group_size as u32) >> 1;
            while delta >= 1 {
                writeln!(out, "    mov.b32 %r_shfl, %f_max_w;").unwrap();
                writeln!(
                    out,
                    "    shfl.sync.bfly.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"
                )
                .unwrap();
                writeln!(out, "    mov.b32 %ft0, %r_shfl;").unwrap();
                writeln!(out, "    max.f32 %f_max_w, %f_max_w, %ft0;").unwrap();
                delta >>= 1;
            }
        } else {
            emit_warp_down_max(&mut out, "%f_max_w");
        }
    }

    // Warp leaders store warp partials into smem
    writeln!(out, "    and.b32 %r_t0, %r_tid, 31;").unwrap();
    writeln!(out, "    setp.eq.u32 %p_t0, %r_t0, 0;").unwrap();
    writeln!(out, "    @!%p_t0 bra SKIP_SMEM_ST;").unwrap();
    writeln!(out, "    shr.u32 %r_t0, %r_tid, 5;").unwrap();
    writeln!(out, "    shl.b32 %r_t0, %r_t0, 2;").unwrap();
    writeln!(out, "    add.u32 %r_t0, %r_smem, %r_t0;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_t0], %f_max_m;").unwrap();
    writeln!(out, "    st.shared.f32 [%r_t0+32], %f_max_v;").unwrap();
    if w_needs_smem {
        writeln!(out, "    st.shared.f32 [%r_t0+64], %f_max_w;").unwrap();
    }
    writeln!(out, "SKIP_SMEM_ST:").unwrap();
    writeln!(out, "    bar.sync 0;").unwrap();

    // Every thread combines the warp partials for its state block (broadcast-read, 0 bank conflicts)
    match state_bits {
        StateBits::Bits8 => {
            writeln!(out, "    ld.shared.f32 %f_max_m, [%r_smem];").unwrap();
            for off in (4..32).step_by(4) {
                writeln!(out, "    ld.shared.f32 %ft0, [%r_smem+{off}];").unwrap();
                writeln!(out, "    max.f32 %f_max_m, %f_max_m, %ft0;").unwrap();
            }
            writeln!(out, "    ld.shared.f32 %f_max_v, [%r_smem+32];").unwrap();
            for off in (36..64).step_by(4) {
                writeln!(out, "    ld.shared.f32 %ft0, [%r_smem+{off}];").unwrap();
                writeln!(out, "    max.f32 %f_max_v, %f_max_v, %ft0;").unwrap();
            }
        }
        StateBits::Bits4 => {
            writeln!(out, "    shr.u32 %r_t0, %r_tid, 7;").unwrap();
            writeln!(out, "    shl.b32 %r_t0, %r_t0, 4;").unwrap();
            writeln!(out, "    add.u32 %r_t0, %r_smem, %r_t0;").unwrap();
            writeln!(out, "    ld.shared.f32 %f_max_m, [%r_t0];").unwrap();
            for off in [4u32, 8, 12] {
                writeln!(out, "    ld.shared.f32 %ft0, [%r_t0+{off}];").unwrap();
                writeln!(out, "    max.f32 %f_max_m, %f_max_m, %ft0;").unwrap();
            }
            writeln!(out, "    ld.shared.f32 %f_max_v, [%r_t0+32];").unwrap();
            for off in [36u32, 40, 44] {
                writeln!(out, "    ld.shared.f32 %ft0, [%r_t0+{off}];").unwrap();
                writeln!(out, "    max.f32 %f_max_v, %f_max_v, %ft0;").unwrap();
            }
        }
    }

    if let WeightKind::Q4 { group_size } = weight_kind {
        if group_size == 64 {
            writeln!(out, "    shr.u32 %r_t0, %r_tid, 6;").unwrap();
            writeln!(out, "    shl.b32 %r_t0, %r_t0, 3;").unwrap();
            writeln!(out, "    add.u32 %r_t0, %r_smem, %r_t0;").unwrap();
            writeln!(out, "    ld.shared.f32 %f_max_w, [%r_t0+64];").unwrap();
            writeln!(out, "    ld.shared.f32 %ft0, [%r_t0+68];").unwrap();
            writeln!(out, "    max.f32 %f_max_w, %f_max_w, %ft0;").unwrap();
        } else if group_size == 128 {
            writeln!(out, "    shr.u32 %r_t0, %r_tid, 7;").unwrap();
            writeln!(out, "    shl.b32 %r_t0, %r_t0, 4;").unwrap();
            writeln!(out, "    add.u32 %r_t0, %r_smem, %r_t0;").unwrap();
            writeln!(out, "    ld.shared.f32 %f_max_w, [%r_t0+64];").unwrap();
            for off in [68u32, 72, 76] {
                writeln!(out, "    ld.shared.f32 %ft0, [%r_t0+{off}];").unwrap();
                writeln!(out, "    max.f32 %f_max_w, %f_max_w, %ft0;").unwrap();
            }
        }
    }

    // Ensure all threads have read smem before the next loop iteration can overwrite it.
    writeln!(out, "    bar.sync 0;").unwrap();

    // 5. Quantize and store m_q, v_q, and their new scales
    match state_bits {
        StateBits::Bits8 => {
            // 8-bit m: scale = max_m / 127.0, round-ties-even in [-127, 127]
            writeln!(out, "    div.rn.f32 %f_max_m, %f_max_m, 0f42FE0000;").unwrap();
            writeln!(out, "    setp.eq.f32 %p_sz, %f_max_m, 0f00000000;").unwrap();
            writeln!(out, "    selp.f32 %ft1, 0f3F800000, %f_max_m, %p_sz;").unwrap();
            writeln!(out, "    div.rn.f32 %ft0, %fm, %ft1;").unwrap();
            writeln!(out, "    selp.f32 %ft0, 0f00000000, %ft0, %p_sz;").unwrap();
            writeln!(out, "    max.f32 %ft0, %ft0, 0fC2FE0000;").unwrap();
            writeln!(out, "    min.f32 %ft0, %ft0, 0f42FE0000;").unwrap();
            writeln!(out, "    cvt.rni.s32.f32 %s_q, %ft0;").unwrap();
            writeln!(out, "    @!%p_in bra SKIP_ST_M8;").unwrap();
            writeln!(out, "    ld.param.u64 %rd_base, [p_m_q];").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_off, %r_lidx;").unwrap();
            writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
            writeln!(out, "    st.global.s8 [%rd_a], %s_q;").unwrap();
            writeln!(out, "SKIP_ST_M8:").unwrap();

            // 8-bit v: scale = max_sv / 255.0, round-ties-even in [0, 255]
            writeln!(out, "    div.rn.f32 %f_max_v, %f_max_v, 0f437F0000;").unwrap();
            writeln!(out, "    setp.eq.f32 %p_sz, %f_max_v, 0f00000000;").unwrap();
            writeln!(out, "    selp.f32 %ft1, 0f3F800000, %f_max_v, %p_sz;").unwrap();
            writeln!(out, "    div.rn.f32 %ft0, %fv, %ft1;").unwrap();
            writeln!(out, "    selp.f32 %ft0, 0f00000000, %ft0, %p_sz;").unwrap();
            writeln!(out, "    max.f32 %ft0, %ft0, 0f00000000;").unwrap();
            writeln!(out, "    min.f32 %ft0, %ft0, 0f437F0000;").unwrap();
            writeln!(out, "    cvt.rni.u32.f32 %r_t0, %ft0;").unwrap();
            writeln!(out, "    @!%p_in bra SKIP_ST_V8;").unwrap();
            writeln!(out, "    ld.param.u64 %rd_base, [p_v_q];").unwrap();
            writeln!(out, "    cvt.u64.u32 %rd_off, %r_lidx;").unwrap();
            writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
            writeln!(out, "    st.global.u8 [%rd_a], %r_t0;").unwrap();
            writeln!(out, "SKIP_ST_V8:").unwrap();

            // Store both block scales from thread 0
            writeln!(out, "    setp.eq.u32 %p_t0, %r_tid, 0;").unwrap();
            writeln!(out, "    and.pred %p_t0, %p_t0, %p_blk;").unwrap();
            writeln!(out, "    @!%p_t0 bra SKIP_ST_STATE_SCALES;").unwrap();
            writeln!(out, "    mul.wide.u32 %rd_off, %r_blk, 4;").unwrap();
            writeln!(out, "    ld.param.u64 %rd_base, [p_state_scales_off];").unwrap();
            writeln!(out, "    add.u64 %rd_off, %rd_base, %rd_off;").unwrap();
            writeln!(out, "    ld.param.u64 %rd_base, [p_m_q];").unwrap();
            writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
            writeln!(out, "    st.global.f32 [%rd_a], %f_max_m;").unwrap();
            writeln!(out, "    ld.param.u64 %rd_base, [p_v_q];").unwrap();
            writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
            writeln!(out, "    st.global.f32 [%rd_a], %f_max_v;").unwrap();
            writeln!(out, "SKIP_ST_STATE_SCALES:").unwrap();
        }
        StateBits::Bits4 => {
            // 4-bit m: scale = max_m / 7.0, biased +8 -> 1..=15 (0.0 -> 8)
            writeln!(out, "    div.rn.f32 %f_max_m, %f_max_m, 0f40E00000;").unwrap();
            writeln!(out, "    setp.eq.f32 %p_sz, %f_max_m, 0f00000000;").unwrap();
            writeln!(out, "    selp.f32 %ft1, 0f3F800000, %f_max_m, %p_sz;").unwrap();
            writeln!(out, "    div.rn.f32 %ft0, %fm, %ft1;").unwrap();
            writeln!(out, "    selp.f32 %ft0, 0f00000000, %ft0, %p_sz;").unwrap();
            writeln!(out, "    max.f32 %ft0, %ft0, 0fC0E00000;").unwrap();
            writeln!(out, "    min.f32 %ft0, %ft0, 0f40E00000;").unwrap();
            writeln!(out, "    cvt.rni.s32.f32 %s_q, %ft0;").unwrap();
            writeln!(out, "    add.s32 %s_q, %s_q, 8;").unwrap();
            writeln!(out, "    mov.b32 %r_t2, %s_q;").unwrap();
            emit_pack_and_store_nibbles(&mut out, "%r_t2", "p_m_q", "%r_lidx", 2, "M4");

            // 4-bit v: scale = max_sv / 15.0, unsigned 0..=15 (floor to 1 when sv > 0 so non-zero
            // second moment never underflows to 0 and destabilizes 1 / (sqrt(v) + eps)).
            writeln!(out, "    div.rn.f32 %f_max_v, %f_max_v, 0f41700000;").unwrap();
            writeln!(out, "    setp.eq.f32 %p_sz, %f_max_v, 0f00000000;").unwrap();
            writeln!(out, "    selp.f32 %ft1, 0f3F800000, %f_max_v, %p_sz;").unwrap();
            writeln!(out, "    div.rn.f32 %ft0, %fv, %ft1;").unwrap();
            writeln!(out, "    selp.f32 %ft0, 0f00000000, %ft0, %p_sz;").unwrap();
            writeln!(out, "    setp.gt.f32 %p_t0, %fv, 0f00000000;").unwrap();
            writeln!(out, "    selp.f32 %ft1, 0f3F800000, 0f00000000, %p_t0;").unwrap();
            writeln!(out, "    max.f32 %ft0, %ft0, %ft1;").unwrap();
            writeln!(out, "    min.f32 %ft0, %ft0, 0f41700000;").unwrap();
            writeln!(out, "    cvt.rni.u32.f32 %r_t2, %ft0;").unwrap();
            emit_pack_and_store_nibbles(&mut out, "%r_t2", "p_v_q", "%r_lidx", 4, "V4");

            // Store both block scales from each half-CTA leader (tid == 0, tid == 128)
            writeln!(out, "    and.b32 %r_t0, %r_tid, 127;").unwrap();
            writeln!(out, "    setp.eq.u32 %p_t0, %r_t0, 0;").unwrap();
            writeln!(out, "    and.pred %p_t0, %p_t0, %p_blk;").unwrap();
            writeln!(out, "    @!%p_t0 bra SKIP_ST_STATE_SCALES;").unwrap();
            writeln!(out, "    mul.wide.u32 %rd_off, %r_blk, 4;").unwrap();
            writeln!(out, "    ld.param.u64 %rd_base, [p_state_scales_off];").unwrap();
            writeln!(out, "    add.u64 %rd_off, %rd_base, %rd_off;").unwrap();
            writeln!(out, "    ld.param.u64 %rd_base, [p_m_q];").unwrap();
            writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
            writeln!(out, "    st.global.f32 [%rd_a], %f_max_m;").unwrap();
            writeln!(out, "    ld.param.u64 %rd_base, [p_v_q];").unwrap();
            writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
            writeln!(out, "    st.global.f32 [%rd_a], %f_max_v;").unwrap();
            writeln!(out, "SKIP_ST_STATE_SCALES:").unwrap();
        }
    }

    // 6. For Q4 weights: unbiased stochastic rounding + packed nibble store + per-group scale store
    if let WeightKind::Q4 { group_size } = weight_kind {
        let log2_gs = group_size.trailing_zeros();
        let gs_mask = (group_size as u32) - 1;
        writeln!(out, "    div.rn.f32 %f_max_w, %f_max_w, 0f40E00000;").unwrap();
        writeln!(out, "    setp.eq.f32 %p_sz, %f_max_w, 0f00000000;").unwrap();
        writeln!(out, "    selp.f32 %ft1, 0f3F800000, %f_max_w, %p_sz;").unwrap();
        // %fm is dead after step 5, so reuse it as f_lo scratch register to keep reg count minimal.
        emit_stochastic_q4_round(
            &mut out, "%fw", "%r_gidx", "%ft1", "%p_sz", "%r_t2", "%r_t0", "%r_t1", "%s_q",
            "%ft0", "%fm", "%fp0", "%p_up",
        );
        emit_pack_and_store_nibbles(&mut out, "%r_t2", "p_wq4", "%r_gidx", 1, "WQ4");

        writeln!(out, "    and.b32 %r_t0, %r_tid, {gs_mask};").unwrap();
        writeln!(out, "    setp.eq.u32 %p_t0, %r_t0, 0;").unwrap();
        writeln!(out, "    and.pred %p_t0, %p_t0, %p_in;").unwrap();
        writeln!(out, "    @!%p_t0 bra SKIP_ST_SW;").unwrap();
        writeln!(out, "    shr.u32 %r_t0, %r_gidx, {log2_gs};").unwrap();
        writeln!(out, "    mul.wide.u32 %rd_off, %r_t0, 4;").unwrap();
        writeln!(out, "    ld.param.u64 %rd_base, [p_w_scales_off];").unwrap();
        writeln!(out, "    add.u64 %rd_off, %rd_base, %rd_off;").unwrap();
        writeln!(out, "    ld.param.u64 %rd_base, [p_wq4];").unwrap();
        writeln!(out, "    add.u64 %rd_a, %rd_base, %rd_off;").unwrap();
        writeln!(out, "    st.global.f32 [%rd_a], %f_max_w;").unwrap();
        writeln!(out, "SKIP_ST_SW:").unwrap();
    }

    writeln!(out, "    add.u32 %r_blk, %r_blk, %r_stride;").unwrap();
    writeln!(out, "    bra BLK_LOOP;").unwrap();
    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();
    out
}

// ============================================================================
// Public PTX Emitters
// ============================================================================

/// Emit PTX `.version 7.8` for [`AdamW8BitF32Kernel`] (`256` threads/block, `64 B` SMEM).
pub fn emit_adamw_8bit_f32_ptx(target: TargetArch) -> String {
    emit_adamw_quant_ptx(
        StateBits::Bits8,
        WeightKind::F32,
        ADAMW_8BIT_F32_KERNEL_NAME,
        target,
    )
}

/// Emit PTX `.version 7.8` for [`AdamW8BitQ4Kernel`] (`256` threads/block, `64-96 B` SMEM).
///
/// Supports power-of-2 `group_size` in `{2, 4, 8, 16, 32, 64, 128}`.
pub fn emit_adamw_8bit_q4_ptx(cfg: AdamWQ4Config) -> Result<String> {
    validate_quant_q4_config(cfg)?;
    let name = adamw_8bit_q4_kernel_name(cfg.group_size);
    Ok(emit_adamw_quant_ptx(
        StateBits::Bits8,
        WeightKind::Q4 {
            group_size: cfg.group_size,
        },
        &name,
        cfg.arch,
    ))
}

/// Emit PTX `.version 7.8` for [`AdamW4BitF32Kernel`] (`256` threads/block, `64 B` SMEM).
pub fn emit_adamw_4bit_f32_ptx(target: TargetArch) -> String {
    emit_adamw_quant_ptx(
        StateBits::Bits4,
        WeightKind::F32,
        ADAMW_4BIT_F32_KERNEL_NAME,
        target,
    )
}

/// Emit PTX `.version 7.8` for [`AdamW4BitQ4Kernel`] (`256` threads/block, `64-96 B` SMEM).
///
/// Supports power-of-2 `group_size` in `{2, 4, 8, 16, 32, 64, 128}`.
pub fn emit_adamw_4bit_q4_ptx(cfg: AdamWQ4Config) -> Result<String> {
    validate_quant_q4_config(cfg)?;
    let name = adamw_4bit_q4_kernel_name(cfg.group_size);
    Ok(emit_adamw_quant_ptx(
        StateBits::Bits4,
        WeightKind::Q4 {
            group_size: cfg.group_size,
        },
        &name,
        cfg.arch,
    ))
}

// ============================================================================
// Shared Launch Helpers
// ============================================================================

fn launch_quant_f32(
    kernel: &PtxKernel,
    sm_count: u32,
    state_bits: StateBits,
    arena: &VramArena,
    stream: &GpuStream,
    args: &AdamWQuantF32LaunchArgs,
) -> Result<()> {
    args.params.validate()?;
    let block_size = state_bits.block_size();
    if !args.elem_offset.is_multiple_of(block_size) {
        return Err(CodegenError::InvalidLaunch(format!(
            "AdamWQuantF32 elem_offset ({}) must be a multiple of block_size ({block_size})",
            args.elem_offset
        )));
    }
    let end_elem = args
        .elem_offset
        .checked_add(args.numel)
        .ok_or_else(|| CodegenError::InvalidLaunch("elem_offset + numel overflows u32".into()))?;
    let need_f32_bytes = (end_elem as usize).checked_mul(4).ok_or_else(|| {
        CodegenError::InvalidLaunch("(elem_offset + numel) * 4 byte size overflow".into())
    })?;
    if args.w.len < need_f32_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "AdamWQuantF32 w buffer too small: need {need_f32_bytes} bytes, got {}",
            args.w.len
        )));
    }
    if args.grad.len < need_f32_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "AdamWQuantF32 grad buffer too small: need {need_f32_bytes} bytes, got {}",
            args.grad.len
        )));
    }

    let state_layout = match state_bits {
        StateBits::Bits8 => quant8_layout(args.numel as usize),
        StateBits::Bits4 => quant4_layout(args.numel as usize),
    };
    if args.m_q.len < state_layout.total_bytes || args.v_q.len < state_layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "AdamWQuantF32 state buffer too small: need {} bytes, got m_q={}, v_q={}",
            state_layout.total_bytes, args.m_q.len, args.v_q.len
        )));
    }
    if args.numel == 0 {
        return Ok(());
    }

    let mut w_ptr = arena.device_ptr(args.w)?;
    let mut g_ptr = arena.device_ptr(args.grad)?;
    let mut m_ptr = arena.device_ptr(args.m_q)?;
    let mut v_ptr = arena.device_ptr(args.v_q)?;
    let mut state_scales_off = state_layout.scales_offset as u64;
    let mut numel = args.numel;
    let mut elem_offset = args.elem_offset;
    let mut num_blocks = state_layout.num_blocks as u32;

    let mut align_flags: u32 = 0;
    if (m_ptr & 0x3) == 0 {
        align_flags |= 2;
    }
    if (v_ptr & 0x3) == 0 {
        align_flags |= 4;
    }

    let mut beta1 = args.params.beta1;
    let mut one_m_b1 = 1.0 - args.params.beta1;
    let mut beta2 = args.params.beta2;
    let mut one_m_b2 = 1.0 - args.params.beta2;
    let mut inv_bc1 = args.params.inv_bc1();
    let mut sqrt_inv_bc2 = args.params.inv_bc2().sqrt();
    let mut lr = args.params.lr;
    let mut eps = args.params.eps;
    let mut wd_scale = 1.0 - args.params.lr * args.params.weight_decay;
    let mut grad_scale = args.params.grad_scale;

    let mut grad_elem_offset = args.elem_offset;
    let mut params: [*mut c_void; 20] = [
        &mut w_ptr as *mut u64 as *mut c_void,
        &mut g_ptr as *mut u64 as *mut c_void,
        &mut m_ptr as *mut u64 as *mut c_void,
        &mut v_ptr as *mut u64 as *mut c_void,
        &mut state_scales_off as *mut u64 as *mut c_void,
        &mut numel as *mut u32 as *mut c_void,
        &mut elem_offset as *mut u32 as *mut c_void,
        &mut grad_elem_offset as *mut u32 as *mut c_void,
        &mut num_blocks as *mut u32 as *mut c_void,
        &mut align_flags as *mut u32 as *mut c_void,
        &mut beta1 as *mut f32 as *mut c_void,
        &mut one_m_b1 as *mut f32 as *mut c_void,
        &mut beta2 as *mut f32 as *mut c_void,
        &mut one_m_b2 as *mut f32 as *mut c_void,
        &mut inv_bc1 as *mut f32 as *mut c_void,
        &mut sqrt_inv_bc2 as *mut f32 as *mut c_void,
        &mut lr as *mut f32 as *mut c_void,
        &mut eps as *mut f32 as *mut c_void,
        &mut wd_scale as *mut f32 as *mut c_void,
        &mut grad_scale as *mut f32 as *mut c_void,
    ];

    let work_ctas = match state_bits {
        StateBits::Bits8 => num_blocks,
        StateBits::Bits4 => num_blocks.div_ceil(2),
    };
    let grid_x = work_ctas.min(sm_count * 32).max(1);

    unsafe {
        kernel.launch(stream, [grid_x, 1, 1], [OPTIMIZER_THREADS, 1, 1], 0, &mut params)?;
    }
    Ok(())
}

fn launch_quant_q4(
    kernel: &PtxKernel,
    sm_count: u32,
    state_bits: StateBits,
    group_size: usize,
    arena: &VramArena,
    stream: &GpuStream,
    args: &AdamWQuantQ4LaunchArgs,
) -> Result<()> {
    args.params.validate()?;
    let block_size = state_bits.block_size();
    if !args.elem_offset.is_multiple_of(block_size)
        || !(args.elem_offset as usize).is_multiple_of(group_size)
    {
        return Err(CodegenError::InvalidLaunch(format!(
            "AdamWQuantQ4 elem_offset ({}) must be a multiple of block_size ({block_size}) and group_size ({group_size})",
            args.elem_offset
        )));
    }
    let end_elem = args
        .elem_offset
        .checked_add(args.numel)
        .ok_or_else(|| CodegenError::InvalidLaunch("elem_offset + numel overflows u32".into()))?;
    if end_elem > args.w_total_numel {
        return Err(CodegenError::InvalidLaunch(format!(
            "AdamWQuantQ4 range [{} .. {end_elem}) exceeds w_total_numel ({})",
            args.elem_offset, args.w_total_numel
        )));
    }
    if end_elem < args.w_total_numel && !(args.numel as usize).is_multiple_of(group_size) {
        return Err(CodegenError::InvalidLaunch(format!(
            "AdamWQuantQ4 non-final chunk numel ({}) must be a multiple of group_size ({group_size})",
            args.numel
        )));
    }

    let w_layout = q4_layout(args.w_total_numel as usize, group_size)?;
    if args.w_q4.len < w_layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "AdamWQuantQ4 w_q4 buffer too small: need {} bytes (scales_offset={}), got {}",
            w_layout.total_bytes, w_layout.scales_offset, args.w_q4.len
        )));
    }

    let need_grad_bytes = (end_elem as usize).checked_mul(4).ok_or_else(|| {
        CodegenError::InvalidLaunch("(elem_offset + numel) * 4 byte size overflow".into())
    })?;
    if args.grad.len < need_grad_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "AdamWQuantQ4 grad buffer too small: need {need_grad_bytes} bytes, got {}",
            args.grad.len
        )));
    }

    let state_layout = match state_bits {
        StateBits::Bits8 => quant8_layout(args.numel as usize),
        StateBits::Bits4 => quant4_layout(args.numel as usize),
    };
    if args.m_q.len < state_layout.total_bytes || args.v_q.len < state_layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "AdamWQuantQ4 state buffer too small: need {} bytes, got m_q={}, v_q={}",
            state_layout.total_bytes, args.m_q.len, args.v_q.len
        )));
    }
    if args.numel == 0 {
        return Ok(());
    }

    let mut wq4_ptr = arena.device_ptr(args.w_q4)?;
    let mut g_ptr = arena.device_ptr(args.grad)?;
    let mut m_ptr = arena.device_ptr(args.m_q)?;
    let mut v_ptr = arena.device_ptr(args.v_q)?;
    let mut w_scales_off = w_layout.scales_offset as u64;
    let mut state_scales_off = state_layout.scales_offset as u64;
    let mut numel = args.numel;
    let mut elem_offset = args.elem_offset;
    let mut num_blocks = state_layout.num_blocks as u32;

    let mut align_flags: u32 = 0;
    if (wq4_ptr & 0x3) == 0 {
        align_flags |= 1;
    }
    if (m_ptr & 0x3) == 0 {
        align_flags |= 2;
    }
    if (v_ptr & 0x3) == 0 {
        align_flags |= 4;
    }

    let mut seed_mix = args.params.rng_seed.wrapping_mul(SEED_MIX_MUL);
    let mut beta1 = args.params.beta1;
    let mut one_m_b1 = 1.0 - args.params.beta1;
    let mut beta2 = args.params.beta2;
    let mut one_m_b2 = 1.0 - args.params.beta2;
    let mut inv_bc1 = args.params.inv_bc1();
    let mut sqrt_inv_bc2 = args.params.inv_bc2().sqrt();
    let mut lr = args.params.lr;
    let mut eps = args.params.eps;
    let mut wd_scale = 1.0 - args.params.lr * args.params.weight_decay;
    let mut grad_scale = args.params.grad_scale;

    let mut grad_elem_offset = args.elem_offset;
    let mut params: [*mut c_void; 22] = [
        &mut wq4_ptr as *mut u64 as *mut c_void,
        &mut g_ptr as *mut u64 as *mut c_void,
        &mut m_ptr as *mut u64 as *mut c_void,
        &mut v_ptr as *mut u64 as *mut c_void,
        &mut w_scales_off as *mut u64 as *mut c_void,
        &mut state_scales_off as *mut u64 as *mut c_void,
        &mut numel as *mut u32 as *mut c_void,
        &mut elem_offset as *mut u32 as *mut c_void,
        &mut grad_elem_offset as *mut u32 as *mut c_void,
        &mut num_blocks as *mut u32 as *mut c_void,
        &mut align_flags as *mut u32 as *mut c_void,
        &mut seed_mix as *mut u32 as *mut c_void,
        &mut beta1 as *mut f32 as *mut c_void,
        &mut one_m_b1 as *mut f32 as *mut c_void,
        &mut beta2 as *mut f32 as *mut c_void,
        &mut one_m_b2 as *mut f32 as *mut c_void,
        &mut inv_bc1 as *mut f32 as *mut c_void,
        &mut sqrt_inv_bc2 as *mut f32 as *mut c_void,
        &mut lr as *mut f32 as *mut c_void,
        &mut eps as *mut f32 as *mut c_void,
        &mut wd_scale as *mut f32 as *mut c_void,
        &mut grad_scale as *mut f32 as *mut c_void,
    ];

    let work_ctas = match state_bits {
        StateBits::Bits8 => num_blocks,
        StateBits::Bits4 => num_blocks.div_ceil(2),
    };
    let grid_x = work_ctas.min(sm_count * 32).max(1);

    unsafe {
        kernel.launch(stream, [grid_x, 1, 1], [OPTIMIZER_THREADS, 1, 1], 0, &mut params)?;
    }
    Ok(())
}

/// Launches a quantized Q4 AdamW update on a contiguous tile `[elem_offset .. elem_offset + numel)`
/// of a full in-VRAM `(w_q4, m_q_full, v_q_full)` parameter using a tile-local `grad_tile [0..numel]`.
#[allow(clippy::too_many_arguments)]
fn launch_quant_q4_tile_in_vram(
    kernel: &PtxKernel,
    sm_count: u32,
    state_bits: StateBits,
    group_size: usize,
    arena: &VramArena,
    stream: &GpuStream,
    w_q4: BufferSlice,
    grad_tile: BufferSlice,
    m_q_full: BufferSlice,
    v_q_full: BufferSlice,
    elem_offset: u32,
    numel: u32,
    w_total_numel: u32,
    opt: AdamWParams,
) -> Result<()> {
    opt.validate()?;
    let block_size = state_bits.block_size();
    if !elem_offset.is_multiple_of(block_size)
        || !(elem_offset as usize).is_multiple_of(group_size)
    {
        return Err(CodegenError::InvalidLaunch(format!(
            "tile elem_offset ({elem_offset}) must be divisible by block_size ({block_size}) and group_size ({group_size})"
        )));
    }
    let end_elem = elem_offset
        .checked_add(numel)
        .ok_or_else(|| CodegenError::InvalidLaunch("tile elem_offset + numel overflow".into()))?;
    if end_elem > w_total_numel {
        return Err(CodegenError::InvalidLaunch(format!(
            "tile range [{elem_offset}..{end_elem}) exceeds w_total_numel ({w_total_numel})"
        )));
    }
    if numel == 0 {
        return Ok(());
    }
    let w_layout = q4_layout(w_total_numel as usize, group_size)?;
    let full_state = match state_bits {
        StateBits::Bits8 => quant8_layout(w_total_numel as usize),
        StateBits::Bits4 => quant4_layout(w_total_numel as usize),
    };
    if w_q4.len < w_layout.total_bytes
        || grad_tile.len < (numel as usize) * 4
        || m_q_full.len < full_state.total_bytes
        || v_q_full.len < full_state.total_bytes
    {
        return Err(CodegenError::InvalidLaunch(
            "AdamWQuantQ4 tile_in_vram buffer too small".into(),
        ));
    }

    let data_byte_off: u64 = match state_bits {
        StateBits::Bits8 => u64::from(elem_offset),
        StateBits::Bits4 => u64::from(elem_offset / 2),
    };
    let scale_byte_off: u64 = u64::from(elem_offset / block_size) * 4;
    let mut state_scales_off = (full_state.scales_offset as u64) + scale_byte_off - data_byte_off;

    let mut wq4_ptr = arena.device_ptr(w_q4)?;
    let mut g_ptr = arena.device_ptr(grad_tile)?;
    let mut m_ptr = arena.device_ptr(m_q_full)? + data_byte_off;
    let mut v_ptr = arena.device_ptr(v_q_full)? + data_byte_off;
    let mut w_scales_off = w_layout.scales_offset as u64;
    let mut numel_u32 = numel;
    let mut elem_off_u32 = elem_offset;
    let mut grad_elem_offset: u32 = 0;
    let mut num_blocks = numel.div_ceil(block_size);

    let mut align_flags: u32 = 0;
    if (wq4_ptr & 0x3) == 0 {
        align_flags |= 1;
    }
    if (m_ptr & 0x3) == 0 {
        align_flags |= 2;
    }
    if (v_ptr & 0x3) == 0 {
        align_flags |= 4;
    }

    let mut seed_mix = opt.rng_seed.wrapping_mul(SEED_MIX_MUL);
    let mut beta1 = opt.beta1;
    let mut one_m_b1 = 1.0 - opt.beta1;
    let mut beta2 = opt.beta2;
    let mut one_m_b2 = 1.0 - opt.beta2;
    let mut inv_bc1 = opt.inv_bc1();
    let mut sqrt_inv_bc2 = opt.inv_bc2().sqrt();
    let mut lr = opt.lr;
    let mut eps = opt.eps;
    let mut wd_scale = 1.0 - opt.lr * opt.weight_decay;
    let mut grad_scale = opt.grad_scale;

    let mut params: [*mut c_void; 22] = [
        &mut wq4_ptr as *mut u64 as *mut c_void,
        &mut g_ptr as *mut u64 as *mut c_void,
        &mut m_ptr as *mut u64 as *mut c_void,
        &mut v_ptr as *mut u64 as *mut c_void,
        &mut w_scales_off as *mut u64 as *mut c_void,
        &mut state_scales_off as *mut u64 as *mut c_void,
        &mut numel_u32 as *mut u32 as *mut c_void,
        &mut elem_off_u32 as *mut u32 as *mut c_void,
        &mut grad_elem_offset as *mut u32 as *mut c_void,
        &mut num_blocks as *mut u32 as *mut c_void,
        &mut align_flags as *mut u32 as *mut c_void,
        &mut seed_mix as *mut u32 as *mut c_void,
        &mut beta1 as *mut f32 as *mut c_void,
        &mut one_m_b1 as *mut f32 as *mut c_void,
        &mut beta2 as *mut f32 as *mut c_void,
        &mut one_m_b2 as *mut f32 as *mut c_void,
        &mut inv_bc1 as *mut f32 as *mut c_void,
        &mut sqrt_inv_bc2 as *mut f32 as *mut c_void,
        &mut lr as *mut f32 as *mut c_void,
        &mut eps as *mut f32 as *mut c_void,
        &mut wd_scale as *mut f32 as *mut c_void,
        &mut grad_scale as *mut f32 as *mut c_void,
    ];

    let work_ctas = match state_bits {
        StateBits::Bits8 => num_blocks,
        StateBits::Bits4 => num_blocks.div_ceil(2),
    };
    let grid_x = work_ctas.min(sm_count * 32).max(1);
    unsafe {
        kernel.launch(stream, [grid_x, 1, 1], [OPTIMIZER_THREADS, 1, 1], 0, &mut params)?;
    }
    Ok(())
}

#[allow(dead_code)]
fn _launch_quant_q4_sentinel() {}

// ============================================================================
// Compiled Kernel Wrappers
// ============================================================================

/// Compiled 8-bit quantized-state decoupled AdamW PTX kernel for FP32 parameters.
#[derive(Debug, Clone)]
pub struct AdamW8BitF32Kernel {
    kernel: PtxKernel,
    target: TargetArch,
    sm_count: u32,
}

impl AdamW8BitF32Kernel {
    /// Emit PTX and JIT-compile [`AdamW8BitF32Kernel`] for `target`.
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_adamw_8bit_f32_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(ADAMW_8BIT_F32_KERNEL_NAME)?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        Ok(Self {
            kernel,
            target,
            sm_count,
        })
    }

    #[inline]
    pub fn target(&self) -> TargetArch {
        self.target
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(
            self.target,
            OPTIMIZER_THREADS,
            self.jit_stats(),
            WeightKind::F32.smem_bytes(),
        )
    }

    /// Launch 8-bit quantized-state FP32 AdamW update on `stream`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &AdamWQuantF32LaunchArgs,
    ) -> Result<()> {
        launch_quant_f32(
            &self.kernel,
            self.sm_count,
            StateBits::Bits8,
            arena,
            stream,
            args,
        )
    }
}

/// Compiled 8-bit quantized-state decoupled AdamW PTX kernel for in-place Q4 stochastic-rounding
/// weights.
#[derive(Debug, Clone)]
pub struct AdamW8BitQ4Kernel {
    kernel: PtxKernel,
    config: AdamWQ4Config,
    sm_count: u32,
}

impl AdamW8BitQ4Kernel {
    /// Validate `cfg`, emit PTX, and JIT-compile [`AdamW8BitQ4Kernel`].
    pub fn compile(ctx: &DeviceContext, cfg: AdamWQ4Config) -> Result<Self> {
        let ptx = emit_adamw_8bit_q4_ptx(cfg)?;
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(&adamw_8bit_q4_kernel_name(cfg.group_size))?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        Ok(Self {
            kernel,
            config: cfg,
            sm_count,
        })
    }

    #[inline]
    pub fn config(&self) -> AdamWQ4Config {
        self.config
    }

    #[inline]
    pub fn group_size(&self) -> usize {
        self.config.group_size
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(
            self.config.arch,
            OPTIMIZER_THREADS,
            self.jit_stats(),
            WeightKind::Q4 {
                group_size: self.config.group_size,
            }
            .smem_bytes(),
        )
    }

    /// Launch 8-bit quantized-state Q4 stochastic-rounding AdamW update on `stream`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &AdamWQuantQ4LaunchArgs,
    ) -> Result<()> {
        launch_quant_q4(
            &self.kernel,
            self.sm_count,
            StateBits::Bits8,
            self.config.group_size,
            arena,
            stream,
            args,
        )
    }

    /// Launch 8-bit quantized-state Q4 update on a tile `[elem_offset .. elem_offset + numel)`
    /// of a full in-VRAM `(w_q4, m_q_full, v_q_full)` parameter using tile-local `grad_tile`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_tile_in_vram(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        w_q4: BufferSlice,
        grad_tile: BufferSlice,
        m_q_full: BufferSlice,
        v_q_full: BufferSlice,
        elem_offset: u32,
        numel: u32,
        w_total_numel: u32,
        opt: AdamWParams,
    ) -> Result<()> {
        launch_quant_q4_tile_in_vram(
            &self.kernel,
            self.sm_count,
            StateBits::Bits8,
            self.config.group_size,
            arena,
            stream,
            w_q4,
            grad_tile,
            m_q_full,
            v_q_full,
            elem_offset,
            numel,
            w_total_numel,
            opt,
        )
    }
}

/// Compiled 4-bit quantized-state decoupled AdamW PTX kernel for FP32 parameters.
#[derive(Debug, Clone)]
pub struct AdamW4BitF32Kernel {
    kernel: PtxKernel,
    target: TargetArch,
    sm_count: u32,
}

impl AdamW4BitF32Kernel {
    /// Emit PTX and JIT-compile [`AdamW4BitF32Kernel`] for `target`.
    pub fn compile(ctx: &DeviceContext, target: TargetArch) -> Result<Self> {
        let ptx = emit_adamw_4bit_f32_ptx(target);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(ADAMW_4BIT_F32_KERNEL_NAME)?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        Ok(Self {
            kernel,
            target,
            sm_count,
        })
    }

    #[inline]
    pub fn target(&self) -> TargetArch {
        self.target
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(
            self.target,
            OPTIMIZER_THREADS,
            self.jit_stats(),
            WeightKind::F32.smem_bytes(),
        )
    }

    /// Launch 4-bit quantized-state FP32 AdamW update on `stream`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &AdamWQuantF32LaunchArgs,
    ) -> Result<()> {
        launch_quant_f32(
            &self.kernel,
            self.sm_count,
            StateBits::Bits4,
            arena,
            stream,
            args,
        )
    }
}

/// Compiled 4-bit quantized-state decoupled AdamW PTX kernel for in-place Q4 stochastic-rounding
/// weights.
#[derive(Debug, Clone)]
pub struct AdamW4BitQ4Kernel {
    kernel: PtxKernel,
    config: AdamWQ4Config,
    sm_count: u32,
}

impl AdamW4BitQ4Kernel {
    /// Validate `cfg`, emit PTX, and JIT-compile [`AdamW4BitQ4Kernel`].
    pub fn compile(ctx: &DeviceContext, cfg: AdamWQ4Config) -> Result<Self> {
        let ptx = emit_adamw_4bit_q4_ptx(cfg)?;
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(&adamw_4bit_q4_kernel_name(cfg.group_size))?;
        let sm_count = ctx.props().sm_count.max(1) as u32;
        Ok(Self {
            kernel,
            config: cfg,
            sm_count,
        })
    }

    #[inline]
    pub fn config(&self) -> AdamWQ4Config {
        self.config
    }

    #[inline]
    pub fn group_size(&self) -> usize {
        self.config.group_size
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(
            self.config.arch,
            OPTIMIZER_THREADS,
            self.jit_stats(),
            WeightKind::Q4 {
                group_size: self.config.group_size,
            }
            .smem_bytes(),
        )
    }

    /// Launch 4-bit quantized-state Q4 stochastic-rounding AdamW update on `stream`.
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        args: &AdamWQuantQ4LaunchArgs,
    ) -> Result<()> {
        launch_quant_q4(
            &self.kernel,
            self.sm_count,
            StateBits::Bits4,
            self.config.group_size,
            arena,
            stream,
            args,
        )
    }

    /// Launch 4-bit quantized-state Q4 update on a tile `[elem_offset .. elem_offset + numel)`
    /// of a full in-VRAM `(w_q4, m_q_full, v_q_full)` parameter using tile-local `grad_tile`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_tile_in_vram(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        w_q4: BufferSlice,
        grad_tile: BufferSlice,
        m_q_full: BufferSlice,
        v_q_full: BufferSlice,
        elem_offset: u32,
        numel: u32,
        w_total_numel: u32,
        opt: AdamWParams,
    ) -> Result<()> {
        launch_quant_q4_tile_in_vram(
            &self.kernel,
            self.sm_count,
            StateBits::Bits4,
            self.config.group_size,
            arena,
            stream,
            w_q4,
            grad_tile,
            m_q_full,
            v_q_full,
            elem_offset,
            numel,
            w_total_numel,
            opt,
        )
    }
}

// ============================================================================
// Pure-CPU Unit Tests
// ============================================================================

#[cfg(test)]
mod cpu_tests {
    use super::*;
    use crate::optimizer::adamw_f32_cpu_ref;

    fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(37).wrapping_add(seed * 101)) % 1009) as f32;
                (x / 504.0 - 1.0) * scale
            })
            .collect()
    }

    fn quantize_q4_test(vals: &[f32], group_size: usize) -> Vec<u8> {
        let layout = q4_layout(vals.len(), group_size).unwrap();
        let mut out = vec![0u8; layout.total_bytes];
        for g in 0..layout.num_blocks {
            let start = g * group_size;
            let end = (start + group_size).min(vals.len());
            let mut max_abs = 0.0f32;
            for &v in &vals[start..end] {
                max_abs = max_abs.max(v.abs());
            }
            let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
            write_f32_le(&mut out, layout.scales_offset + g * 4, scale);
            let mut i = start;
            while i < end {
                let q0 = if scale == 0.0 {
                    8u8
                } else {
                    ((vals[i] / scale).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8
                };
                let q1 = if i + 1 < end {
                    if scale == 0.0 {
                        8u8
                    } else {
                        ((vals[i + 1] / scale).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8
                    }
                } else {
                    0u8
                };
                write_nibble_pair(&mut out, i >> 1, q0, q1);
                i += 2;
            }
        }
        out
    }

    #[test]
    fn layout_math_exact_alignment_and_block_counts() {
        let l8_0 = quant8_layout(0);
        assert_eq!(l8_0.block_size, 256);
        assert_eq!(l8_0.data_bytes, 0);
        assert_eq!(l8_0.scales_offset, 0);
        assert_eq!(l8_0.num_blocks, 0);
        assert_eq!(l8_0.total_bytes, 0);

        let l8_1 = quant8_layout(1);
        assert_eq!(l8_1.data_bytes, 1);
        assert_eq!(l8_1.scales_offset, 16);
        assert_eq!(l8_1.num_blocks, 1);
        assert_eq!(l8_1.total_bytes, 20);

        let l8_256 = quant8_layout(256);
        assert_eq!(l8_256.data_bytes, 256);
        assert_eq!(l8_256.scales_offset, 256);
        assert_eq!(l8_256.num_blocks, 1);
        assert_eq!(l8_256.total_bytes, 260);

        let l8_257 = quant8_layout(257);
        assert_eq!(l8_257.data_bytes, 257);
        assert_eq!(l8_257.scales_offset, 272);
        assert_eq!(l8_257.num_blocks, 2);
        assert_eq!(l8_257.total_bytes, 280);

        let l4_0 = quant4_layout(0);
        assert_eq!(l4_0.block_size, 128);
        assert_eq!(l4_0.data_bytes, 0);
        assert_eq!(l4_0.scales_offset, 0);
        assert_eq!(l4_0.num_blocks, 0);
        assert_eq!(l4_0.total_bytes, 0);

        let l4_1 = quant4_layout(1);
        assert_eq!(l4_1.data_bytes, 1);
        assert_eq!(l4_1.scales_offset, 16);
        assert_eq!(l4_1.num_blocks, 1);
        assert_eq!(l4_1.total_bytes, 20);

        let l4_128 = quant4_layout(128);
        assert_eq!(l4_128.data_bytes, 64);
        assert_eq!(l4_128.scales_offset, 64);
        assert_eq!(l4_128.num_blocks, 1);
        assert_eq!(l4_128.total_bytes, 68);

        let l4_129 = quant4_layout(129);
        assert_eq!(l4_129.data_bytes, 65);
        assert_eq!(l4_129.scales_offset, 80);
        assert_eq!(l4_129.num_blocks, 2);
        assert_eq!(l4_129.total_bytes, 88);
    }

    #[test]
    fn roundtrip_encode_decode_8bit_and_4bit_signed_and_unsigned_sqrt() {
        for &numel in &[0usize, 1, 7, 127, 128, 129, 255, 256, 257, 513] {
            let m_vals = det_f32(numel, 3, 2.0);
            let v_vals: Vec<f32> = det_f32(numel, 5, 1.5).into_iter().map(|x| x * x).collect();

            // 8-bit signed m
            let m8 = encode_q8_signed_host(&m_vals);
            let m8_dec = decode_q8_signed_host(&m8, numel).unwrap();
            assert_eq!(m8_dec.len(), numel);
            for (i, (&orig, &dec)) in m_vals.iter().zip(m8_dec.iter()).enumerate() {
                let s = read_f32_le(&m8, quant8_layout(numel).scales_offset + (i / 256) * 4);
                assert!(
                    (orig - dec).abs() <= 0.5 * s + 1e-6,
                    "q8_signed numel={numel} i={i}: orig={orig} dec={dec} s={s}"
                );
            }

            // 8-bit unsigned sqrt v
            let v8 = encode_q8_unsigned_sqrt_host(&v_vals);
            let v8_dec = decode_q8_unsigned_sqrt_host(&v8, numel).unwrap();
            assert_eq!(v8_dec.len(), numel);
            for (i, (&orig, &dec)) in v_vals.iter().zip(v8_dec.iter()).enumerate() {
                let s = read_f32_le(&v8, quant8_layout(numel).scales_offset + (i / 256) * 4);
                assert!(
                    (orig.sqrt() - dec.sqrt()).abs() <= 0.5 * s + 1e-6,
                    "q8_usqrt numel={numel} i={i}: orig={orig} dec={dec} s={s}"
                );
            }

            // 4-bit signed m
            let m4 = encode_q4_signed_host(&m_vals);
            let m4_dec = decode_q4_signed_host(&m4, numel).unwrap();
            assert_eq!(m4_dec.len(), numel);
            for (i, (&orig, &dec)) in m_vals.iter().zip(m4_dec.iter()).enumerate() {
                let s = read_f32_le(&m4, quant4_layout(numel).scales_offset + (i / 128) * 4);
                assert!(
                    (orig - dec).abs() <= 0.5 * s + 1e-5,
                    "q4_signed numel={numel} i={i}: orig={orig} dec={dec} s={s}"
                );
            }

            // 4-bit unsigned sqrt v
            let v4 = encode_q4_unsigned_sqrt_host(&v_vals);
            let v4_dec = decode_q4_unsigned_sqrt_host(&v4, numel).unwrap();
            assert_eq!(v4_dec.len(), numel);
            for (i, (&orig, &dec)) in v_vals.iter().zip(v4_dec.iter()).enumerate() {
                let s = read_f32_le(&v4, quant4_layout(numel).scales_offset + (i / 128) * 4);
                // Non-zero second-moment values floor to code `1` (dec.sqrt() == s) to prevent
                // underflow to v=0; values >= s round to nearest integer within 0.5*s.
                let bound = if orig > 0.0 && orig.sqrt() < s {
                    s
                } else {
                    0.5 * s
                };
                assert!(
                    (orig.sqrt() - dec.sqrt()).abs() <= bound + 1e-5,
                    "q4_usqrt numel={numel} i={i}: orig={orig} dec={dec} s={s}"
                );
            }
        }
    }

    #[test]
    fn zero_initialized_buffers_and_zero_block_edge_cases() {
        for &numel in &[1usize, 129, 257] {
            let l8 = quant8_layout(numel);
            let l4 = quant4_layout(numel);

            // All-zero buffers automatically decode to exact 0.0 (even biased 4-bit m!)
            let z8 = vec![0u8; l8.total_bytes];
            let z4 = vec![0u8; l4.total_bytes];
            assert!(decode_q8_signed_host(&z8, numel)
                .unwrap()
                .iter()
                .all(|&x| x == 0.0));
            assert!(decode_q8_unsigned_sqrt_host(&z8, numel)
                .unwrap()
                .iter()
                .all(|&x| x == 0.0));
            assert!(decode_q4_signed_host(&z4, numel)
                .unwrap()
                .iter()
                .all(|&x| x == 0.0));
            assert!(decode_q4_unsigned_sqrt_host(&z4, numel)
                .unwrap()
                .iter()
                .all(|&x| x == 0.0));

            // Zero-gradient step on zero weights produces zero scales, q_m4 = 8, q_m8 = 0, no NaN/Inf
            let mut w8 = vec![0.0f32; numel];
            let mut w4 = vec![0.0f32; numel];
            let grad = vec![0.0f32; numel];
            let mut m8 = vec![0u8; l8.total_bytes];
            let mut v8 = vec![0u8; l8.total_bytes];
            let mut m4 = vec![0u8; l4.total_bytes];
            let mut v4 = vec![0u8; l4.total_bytes];
            let params = AdamWParams::default();

            adamw_8bit_f32_cpu_ref(&mut w8, &grad, &mut m8, &mut v8, params).unwrap();
            adamw_4bit_f32_cpu_ref(&mut w4, &grad, &mut m4, &mut v4, params).unwrap();

            assert!(w8.iter().all(|&x| x == 0.0 && x.is_finite()));
            assert!(w4.iter().all(|&x| x == 0.0 && x.is_finite()));
            for b in 0..l8.num_blocks {
                assert_eq!(read_f32_le(&m8, l8.scales_offset + b * 4), 0.0);
                assert_eq!(read_f32_le(&v8, l8.scales_offset + b * 4), 0.0);
            }
            for b in 0..l4.num_blocks {
                assert_eq!(read_f32_le(&m4, l4.scales_offset + b * 4), 0.0);
                assert_eq!(read_f32_le(&v4, l4.scales_offset + b * 4), 0.0);
            }
            for i in 0..numel {
                assert_eq!(m8[i], 0);
                assert_eq!(v8[i], 0);
                assert_eq!(read_nibble(&m4, i), 8);
                assert_eq!(read_nibble(&v4, i), 0);
            }
            if !numel.is_multiple_of(2) {
                assert_eq!(m4[numel >> 1] >> 4, 0);
                assert_eq!(v4[numel >> 1] >> 4, 0);
            }
        }
    }

    #[test]
    fn multi_step_cpu_ref_tracks_fp32_adamw_and_q4_expected() {
        let numel = 385usize;
        let w_init = det_f32(numel, 11, 1.5);
        let mut w_fp32 = w_init.clone();
        let mut m_fp32 = vec![0.0f32; numel];
        let mut v_fp32 = vec![0.0f32; numel];

        let mut w_q8 = w_init.clone();
        let mut m_q8 = vec![0u8; quant8_layout(numel).total_bytes];
        let mut v_q8 = vec![0u8; quant8_layout(numel).total_bytes];

        let mut w_q4 = w_init.clone();
        let mut m_q4 = vec![0u8; quant4_layout(numel).total_bytes];
        let mut v_q4 = vec![0u8; quant4_layout(numel).total_bytes];

        for step in 1..=10u32 {
            let grad = det_f32(numel, 20 + step as usize, 0.8);
            let params = AdamWParams {
                lr: 1e-2,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                step,
                grad_scale: 0.5,
                rng_seed: step,
            };
            adamw_f32_cpu_ref(&mut w_fp32, &grad, &mut m_fp32, &mut v_fp32, params).unwrap();
            adamw_8bit_f32_cpu_ref(&mut w_q8, &grad, &mut m_q8, &mut v_q8, params).unwrap();
            adamw_4bit_f32_cpu_ref(&mut w_q4, &grad, &mut m_q4, &mut v_q4, params).unwrap();
        }

        // 8-bit state tracks FP32 AdamW very closely; 4-bit tracks within coarse quantization error
        let max_diff_8 = w_fp32
            .iter()
            .zip(w_q8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_diff_4 = w_fp32
            .iter()
            .zip(w_q4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff_8 < 2e-3, "8-bit drift too large: {max_diff_8}");
        assert!(max_diff_4 < 3e-2, "4-bit drift too large: {max_diff_4}");

        // Q4 weight expected CPU ref sanity across group_size = 64
        let gs = 64usize;
        let w_q4_bytes = quantize_q4_test(&w_init, gs);
        let grad = det_f32(numel, 99, 0.7);
        let params = AdamWParams {
            lr: 5e-3,
            step: 2,
            ..Default::default()
        };
        let mut m8_q = vec![0u8; quant8_layout(numel).total_bytes];
        let mut v8_q = vec![0u8; quant8_layout(numel).total_bytes];
        let exp8 =
            adamw_8bit_q4_expected_fp32_cpu_ref(&w_q4_bytes, &grad, &mut m8_q, &mut v8_q, numel, gs, params)
                .unwrap();
        let mut m4_q = vec![0u8; quant4_layout(numel).total_bytes];
        let mut v4_q = vec![0u8; quant4_layout(numel).total_bytes];
        let exp4 =
            adamw_4bit_q4_expected_fp32_cpu_ref(&w_q4_bytes, &grad, &mut m4_q, &mut v4_q, numel, gs, params)
                .unwrap();

        assert_eq!(exp8.w_fp32.len(), numel);
        assert_eq!(exp4.w_fp32.len(), numel);
        // On step from zero-initialized state, m_old == 0 and v_old == 0 for both 8-bit and 4-bit,
        // so expected FP32 updated weights & scales are bit-identical on the first step!
        assert_eq!(exp8.w_fp32, exp4.w_fp32);
        assert_eq!(exp8.scales, exp4.scales);
    }

    #[test]
    fn ptx_emission_and_config_validation() {
        for arch in [TargetArch::Sm61, TargetArch::Sm52] {
            let p8 = emit_adamw_8bit_f32_ptx(arch);
            assert!(p8.contains(".version 7.8"));
            assert!(p8.contains(arch.ptx_target()));
            assert!(p8.contains(".visible .entry adamw_8bit_f32("));

            let p4 = emit_adamw_4bit_f32_ptx(arch);
            assert!(p4.contains(".version 7.8"));
            assert!(p4.contains(arch.ptx_target()));
            assert!(p4.contains(".visible .entry adamw_4bit_f32("));

            for &gs in &[2usize, 4, 8, 16, 32, 64, 128] {
                let cfg = AdamWQ4Config {
                    group_size: gs,
                    arch,
                };
                let pq8 = emit_adamw_8bit_q4_ptx(cfg).unwrap();
                assert!(pq8.contains(&format!(".visible .entry adamw_8bit_q4_g{gs}(")));
                let pq4 = emit_adamw_4bit_q4_ptx(cfg).unwrap();
                assert!(pq4.contains(&format!(".visible .entry adamw_4bit_q4_g{gs}(")));
            }

            for &bad_gs in &[0usize, 1, 3, 6, 48, 96, 256] {
                let cfg = AdamWQ4Config {
                    group_size: bad_gs,
                    arch,
                };
                assert!(matches!(
                    emit_adamw_8bit_q4_ptx(cfg),
                    Err(CodegenError::InvalidConfig(_))
                ));
                assert!(matches!(
                    emit_adamw_4bit_q4_ptx(cfg),
                    Err(CodegenError::InvalidConfig(_))
                ));
            }
        }
    }
}
