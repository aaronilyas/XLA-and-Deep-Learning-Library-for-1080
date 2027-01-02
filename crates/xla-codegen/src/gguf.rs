//! Spec-compliant GGUF v3 exporter and importer (`Q4_0`, `F16`, `F32`) for
//! [`Transformer4BitEngine`], compatible with `llama.cpp` and Ollama.
//!
//! # Architecture & Layout Guarantees
//! - **Exact RoPE match:** `XLA-for-1080` applies interleaved `(2*i, 2*i + 1)` RoPE pairs,
//!   matching `llama.cpp`'s `LLAMA_ROPE_TYPE_NORM` (`llama` architecture) identically—zero
//!   row permutation is needed on `attn_q` / `attn_k`.
//! - **GGUF dimension order:** 2D row-major `[rows, cols]` weights are stored with GGUF
//!   `ne = [cols, rows]` (`ne[0]` = innermost contiguous dimension).
//! - **Block-aligned `Q4Block` <-> `Q4_0` repacking:** When `q4_group_size == 32` and
//!   `numel % 32 == 0`, planar `Q4Block` weights repack directly to/from GGUF `Q4_0`
//!   (`ggml_type = 2`, 18 B/block) via nibble permutation + IEEE-754 `f32 <-> f16` scale cast,
//!   with automatic dequant/requant fallback for `q4_group_size != 32` or negative `Q4_0` scales
//!   from external `llama.cpp` files.
//! - **Zero training overhead & zero VRAM overhead:** All conversion buffers live strictly in
//!   ephemeral host RAM, streamed tensor-by-tensor without touching any PTX kernels or GPU
//!   arena sizing. Exports use atomic temp-file + `sync_all` + rename; imports fully validate
//!   header, architecture, shapes, dtypes, and payload integrity before mutating GPU VRAM.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use xla_ir::{q4_layout, DType};
use xla_runtime::GpuStream;

use crate::checkpoint::atomic_temp_path;
use crate::error::{CodegenError, Result};
use crate::safetensors::{permute_rope_hf_to_interleaved, permute_rope_interleaved_to_hf};
use crate::transformer::{
    dequantize_q4_host, quantize_q4_host, validate_q4_bytes, Transformer4BitConfig,
    Transformer4BitEngine,
};

/// 4-byte GGUF binary magic (`"GGUF"`).
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

/// Supported GGUF format version (`3`).
pub const GGUF_VERSION: u32 = 3;

/// Default GGUF tensor data alignment in bytes (`32`).
pub const GGUF_DEFAULT_ALIGNMENT: u32 = 32;

/// Standard `general.quantization_version` value in `llama.cpp` GGUF files (`2`).
pub const GGUF_QUANTIZATION_VERSION: u32 = 2;

/// Number of elements per GGUF `Q4_0` block (`QK4_0 = 32`).
pub const GGUF_Q4_0_BLOCK_SIZE: usize = 32;

/// Size in bytes of a single GGUF `Q4_0` block (`2` bytes `f16` scale + `16` bytes nibbles).
pub const GGUF_Q4_0_BLOCK_BYTES: usize = 18;

/// Raw `ggml_type` enum value for `F32`.
pub const GGML_TYPE_F32: u32 = 0;
/// Raw `ggml_type` enum value for `F16`.
pub const GGML_TYPE_F16: u32 = 1;
/// Raw `ggml_type` enum value for `Q4_0`.
pub const GGML_TYPE_Q4_0: u32 = 2;
/// Raw `ggml_type` enum value for `Q4_1`.
pub const GGML_TYPE_Q4_1: u32 = 3;
/// Raw `ggml_type` enum value for `Q5_0`.
pub const GGML_TYPE_Q5_0: u32 = 6;
/// Raw `ggml_type` enum value for `Q5_1`.
pub const GGML_TYPE_Q5_1: u32 = 7;
/// Raw `ggml_type` enum value for `Q8_0`.
pub const GGML_TYPE_Q8_0: u32 = 8;
/// Raw `ggml_type` enum value for `Q2_K` (`QK_K = 256`, `84` B/block).
pub const GGML_TYPE_Q2_K: u32 = 10;
/// Raw `ggml_type` enum value for `Q3_K` (`QK_K = 256`, `110` B/block).
pub const GGML_TYPE_Q3_K: u32 = 11;
/// Raw `ggml_type` enum value for `Q4_K` (`QK_K = 256`, `144` B/block).
pub const GGML_TYPE_Q4_K: u32 = 12;
/// Raw `ggml_type` enum value for `Q5_K` (`QK_K = 256`, `176` B/block).
pub const GGML_TYPE_Q5_K: u32 = 13;
/// Raw `ggml_type` enum value for `Q6_K` (`QK_K = 256`, `210` B/block).
pub const GGML_TYPE_Q6_K: u32 = 14;
/// Raw `ggml_type` enum value for `BF16` (`2` B/elem).
pub const GGML_TYPE_BF16: u32 = 30;

/// Returns `(block_elems, block_bytes)` for every `ggml_type` supported for GGUF import
/// (`F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`,
/// `Q6_K`, `BF16`), or `None` for unknown/unsupported quantization types.
#[inline]
pub const fn ggml_type_block_info(ggml_type: u32) -> Option<(usize, usize)> {
    match ggml_type {
        GGML_TYPE_F32 => Some((1, 4)),
        GGML_TYPE_F16 | GGML_TYPE_BF16 => Some((1, 2)),
        GGML_TYPE_Q4_0 => Some((32, 18)),
        GGML_TYPE_Q4_1 => Some((32, 20)),
        GGML_TYPE_Q5_0 => Some((32, 22)),
        GGML_TYPE_Q5_1 => Some((32, 24)),
        GGML_TYPE_Q8_0 => Some((32, 34)),
        GGML_TYPE_Q2_K => Some((256, 84)),
        GGML_TYPE_Q3_K => Some((256, 110)),
        GGML_TYPE_Q4_K => Some((256, 144)),
        GGML_TYPE_Q5_K => Some((256, 176)),
        GGML_TYPE_Q6_K => Some((256, 210)),
        _ => None,
    }
}

/// Computes exact payload byte size for any supported `ggml_type` and GGUF dimension vector `ne`
/// (`ne[0]` = innermost contiguous dimension). Returns `Ok(None)` for unknown `ggml_type`s and
/// `Err` if `ne` is empty, overflows, or violates block divisibility on `ne[0]`.
pub fn ggml_type_storage_bytes(ggml_type: u32, ne: &[u64]) -> Result<Option<u64>> {
    let Some((block_elems, block_bytes)) = ggml_type_block_info(ggml_type) else {
        return Ok(None);
    };
    if ne.is_empty() {
        return Err(CodegenError::Export("GGUF tensor has 0 dimensions".into()));
    }
    let numel = ne.iter().try_fold(1u64, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| CodegenError::Export("GGUF tensor numel overflow".into()))
    })?;
    if block_elems > 1 && !ne[0].is_multiple_of(block_elems as u64) {
        return Err(CodegenError::Export(format!(
            "GGUF ggml_type {ggml_type} requires innermost dimension ne[0] ({}) divisible by {block_elems}",
            ne[0]
        )));
    }
    let blocks = numel / (block_elems as u64);
    let bytes = blocks
        .checked_mul(block_bytes as u64)
        .ok_or_else(|| CodegenError::Export("GGUF tensor byte size overflow".into()))?;
    Ok(Some(bytes))
}

const MAX_GGUF_KV_COUNT: u64 = 1_000_000;
const MAX_GGUF_TENSOR_COUNT: u64 = 1_000_000;
const MAX_GGUF_STRING_LEN: u64 = 64 * 1024 * 1024;
const MAX_GGUF_ARRAY_LEN: u64 = 16_000_000;

// GGUF metadata value type tags
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

// ============================================================================
// Pure-Rust IEEE 754 binary16 (f16) <-> binary32 (f32)
// Matches `crates/xla-cpu-ref/src/f16.rs` bit-for-bit.
// ============================================================================

/// Convert an `f32` to IEEE 754 `f16` bits (`u16`) using round-to-nearest-ties-to-even.
#[inline]
pub(crate) fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    // Inf or NaN
    if exp == 0xFF {
        if frac == 0 {
            return sign | 0x7C00;
        }
        let payload = (frac >> 13) as u16;
        return sign | 0x7E00 | payload;
    }

    let unbiased = exp - 127;

    // Overflow to signed Inf
    if unbiased > 15 {
        return sign | 0x7C00;
    }

    // Normal in f16 (exponent in -14..=15)
    if unbiased >= -14 {
        let mut h_exp = (unbiased + 15) as u32;
        let mant = frac >> 13;
        let rem = frac & 0x1FFF;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0);
        let mut h_mant = mant + u32::from(round_up);
        if h_mant == 0x400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7C00;
            }
        }
        return sign | ((h_exp as u16) << 10) | (h_mant as u16);
    }

    // Subnormal in f16 (unbiased in -25..=-15)
    if unbiased >= -25 {
        let sig = frac | 0x0080_0000;
        let shift = (-1 - unbiased) as u32;
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let mant = sig >> shift;
        let rem = sig & mask;
        let round_up = rem > half || (rem == half && (mant & 1) != 0);
        let h_mant = mant + u32::from(round_up);
        return sign | (h_mant as u16);
    }

    // Underflow to signed zero
    sign
}

/// Convert IEEE 754 `f16` bits (`u16`) to `f32` (exact, lossless for all finite values).
#[inline]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits & 0x8000)) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        let f_mant = m << 13;
        return f32::from_bits(sign | f_exp | f_mant);
    }

    if exp == 0x1F {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }

    let f_exp = ((exp as i32 - 15 + 127) as u32) << 23;
    let f_mant = mant << 13;
    f32::from_bits(sign | f_exp | f_mant)
}

// ============================================================================
// Planar Q4Block Slicing / Concatenation & GGUF Q4_0 Repacking Helpers
// ============================================================================

/// Extracts a contiguous element range `[elem_start .. elem_start + elem_len)` from a planar
/// `Q4Block` buffer. Uses a zero-dequantization block-aligned copy whenever both `elem_start`
/// and `elem_len` are divisible by `group_size`, falling back to `dequantize -> slice -> quantize`
/// otherwise.
pub(crate) fn slice_q4_block_bytes(
    q4_bytes: &[u8],
    total_numel: usize,
    group_size: usize,
    elem_start: usize,
    elem_len: usize,
) -> Result<Vec<u8>> {
    let end = elem_start
        .checked_add(elem_len)
        .ok_or_else(|| CodegenError::Export("Q4 slice range overflow".into()))?;
    if end > total_numel {
        return Err(CodegenError::Export(format!(
            "Q4 slice range {elem_start}..{end} exceeds total_numel={total_numel}"
        )));
    }
    let src_layout = q4_layout(total_numel, group_size)?;
    if q4_bytes.len() != src_layout.total_bytes {
        return Err(CodegenError::Export(format!(
            "Q4 buffer size mismatch: expected {}, got {}",
            src_layout.total_bytes,
            q4_bytes.len()
        )));
    }

    if elem_start.is_multiple_of(group_size) && elem_len.is_multiple_of(group_size) {
        let dst_layout = q4_layout(elem_len, group_size)?;
        let mut out = vec![0u8; dst_layout.total_bytes];
        let nib_start = elem_start / 2;
        out[..dst_layout.nibble_bytes]
            .copy_from_slice(&q4_bytes[nib_start..nib_start + dst_layout.nibble_bytes]);
        let blk_start = elem_start / group_size;
        let src_scale_off = src_layout.scales_offset + blk_start * 4;
        out[dst_layout.scales_offset..dst_layout.scales_offset + dst_layout.scales_bytes]
            .copy_from_slice(&q4_bytes[src_scale_off..src_scale_off + dst_layout.scales_bytes]);
        Ok(out)
    } else {
        let vals = dequantize_q4_host(q4_bytes, total_numel, group_size)?;
        quantize_q4_host(&vals[elem_start..end], group_size)
    }
}

/// Concatenates planar `Q4Block` buffers `(bytes, numel)` into a single fused planar `Q4Block`
/// buffer. Uses a zero-dequantization block-aligned copy whenever every part's `numel` is
/// divisible by `group_size`, falling back to `dequantize -> concat -> quantize` otherwise.
pub(crate) fn concat_q4_block_bytes(
    parts: &[(&[u8], usize)],
    group_size: usize,
) -> Result<Vec<u8>> {
    let total_numel = parts.iter().try_fold(0usize, |acc, &(_, n)| {
        acc.checked_add(n)
            .ok_or_else(|| CodegenError::Export("fused Q4 numel overflow".into()))
    })?;
    let all_aligned = parts.iter().all(|&(_, n)| n.is_multiple_of(group_size));

    if all_aligned {
        let dst_layout = q4_layout(total_numel, group_size)?;
        let mut out = vec![0u8; dst_layout.total_bytes];
        let mut nib_cursor = 0usize;
        let mut blk_cursor = 0usize;
        for &(bytes, numel) in parts {
            let part_layout = q4_layout(numel, group_size)?;
            if bytes.len() != part_layout.total_bytes {
                return Err(CodegenError::Export(format!(
                    "Q4 part byte size mismatch: expected {}, got {}",
                    part_layout.total_bytes,
                    bytes.len()
                )));
            }
            out[nib_cursor..nib_cursor + part_layout.nibble_bytes]
                .copy_from_slice(&bytes[..part_layout.nibble_bytes]);
            nib_cursor += part_layout.nibble_bytes;
            let dst_scale_off = dst_layout.scales_offset + blk_cursor * 4;
            out[dst_scale_off..dst_scale_off + part_layout.scales_bytes].copy_from_slice(
                &bytes[part_layout.scales_offset
                    ..part_layout.scales_offset + part_layout.scales_bytes],
            );
            blk_cursor += part_layout.num_blocks;
        }
        Ok(out)
    } else {
        let mut all = Vec::with_capacity(total_numel);
        for &(bytes, numel) in parts {
            all.extend_from_slice(&dequantize_q4_host(bytes, numel, group_size)?);
        }
        quantize_q4_host(&all, group_size)
    }
}

/// Quantizes a slice of host `f32` values into GGUF `Q4_0` bytes (`18` bytes per 32-element block).
///
/// Requires `values.len() % 32 == 0` and all values finite.
pub fn quantize_f32_to_gguf_q4_0(values: &[f32]) -> Result<Vec<u8>> {
    if !values.len().is_multiple_of(GGUF_Q4_0_BLOCK_SIZE) {
        return Err(CodegenError::Export(format!(
            "GGUF Q4_0 requires element count divisible by {GGUF_Q4_0_BLOCK_SIZE}, got {}",
            values.len()
        )));
    }
    let num_blocks = values.len() / GGUF_Q4_0_BLOCK_SIZE;
    let mut out = vec![0u8; num_blocks * GGUF_Q4_0_BLOCK_BYTES];

    for b in 0..num_blocks {
        let block = &values[b * GGUF_Q4_0_BLOCK_SIZE..(b + 1) * GGUF_Q4_0_BLOCK_SIZE];
        let mut max_abs = 0.0f32;
        for &v in block {
            if !v.is_finite() {
                return Err(CodegenError::Export(format!(
                    "non-finite f32 value {v} encountered while quantizing to GGUF Q4_0"
                )));
            }
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale_f32 = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
        let d_bits = f32_to_f16(scale_f32);
        let d = f16_to_f32(d_bits);
        if !d.is_finite() {
            return Err(CodegenError::Export(format!(
                "Q4_0 scale overflowed f16 range (scale={scale_f32})"
            )));
        }
        let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };

        let dst = &mut out[b * GGUF_Q4_0_BLOCK_BYTES..(b + 1) * GGUF_Q4_0_BLOCK_BYTES];
        dst[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for j in 0..16 {
            let q0 = if d == 0.0 {
                8u8
            } else {
                ((block[j] * inv_d).round().clamp(-8.0, 7.0) as i32 + 8) as u8
            };
            let q1 = if d == 0.0 {
                8u8
            } else {
                ((block[j + 16] * inv_d).round().clamp(-8.0, 7.0) as i32 + 8) as u8
            };
            dst[2 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }
    Ok(out)
}

/// Dequantizes GGUF `Q4_0` bytes (`18` bytes per 32-element block) back to host `f32` values.
///
/// Supports both non-negative and negative `f16` block scales (as emitted by `llama.cpp`).
pub fn dequantize_gguf_q4_0_to_f32(bytes: &[u8], numel: usize) -> Result<Vec<f32>> {
    if !numel.is_multiple_of(GGUF_Q4_0_BLOCK_SIZE) {
        return Err(CodegenError::Export(format!(
            "GGUF Q4_0 requires numel divisible by {GGUF_Q4_0_BLOCK_SIZE}, got {numel}"
        )));
    }
    let num_blocks = numel / GGUF_Q4_0_BLOCK_SIZE;
    let expected = num_blocks * GGUF_Q4_0_BLOCK_BYTES;
    if bytes.len() != expected {
        return Err(CodegenError::Export(format!(
            "GGUF Q4_0 byte length mismatch for numel={numel}: expected {expected}, got {}",
            bytes.len()
        )));
    }

    let mut out = vec![0.0f32; numel];
    for b in 0..num_blocks {
        let src = &bytes[b * GGUF_Q4_0_BLOCK_BYTES..(b + 1) * GGUF_Q4_0_BLOCK_BYTES];
        let d_bits = u16::from_le_bytes([src[0], src[1]]);
        let d = f16_to_f32(d_bits);
        if !d.is_finite() {
            return Err(CodegenError::Export(format!(
                "non-finite GGUF Q4_0 f16 scale at block {b} (bits=0x{d_bits:04X})"
            )));
        }
        let dst = &mut out[b * GGUF_Q4_0_BLOCK_SIZE..(b + 1) * GGUF_Q4_0_BLOCK_SIZE];
        for j in 0..16 {
            let byte = src[2 + j];
            let q0 = f32::from(byte & 0x0F) - 8.0;
            let q1 = f32::from((byte >> 4) & 0x0F) - 8.0;
            dst[j] = q0 * d;
            dst[j + 16] = q1 * d;
        }
    }
    Ok(out)
}

/// Repacks a canonical planar `Q4Block` buffer directly into GGUF `Q4_0` bytes.
///
/// When `group_size == 32` and `numel % 32 == 0`, performs an exact direct block-level nibble
/// permutation + `f32 -> f16` scale cast without dequantizing. When `group_size != 32`, falls
/// back cleanly to `dequantize_q4_host -> quantize_f32_to_gguf_q4_0`.
pub fn repack_q4_to_gguf_q4_0(
    q4_bytes: &[u8],
    numel: usize,
    group_size: usize,
) -> Result<Vec<u8>> {
    if !numel.is_multiple_of(GGUF_Q4_0_BLOCK_SIZE) {
        return Err(CodegenError::Export(format!(
            "GGUF Q4_0 requires numel divisible by {GGUF_Q4_0_BLOCK_SIZE}, got {numel}"
        )));
    }
    validate_q4_bytes(q4_bytes, numel, group_size)?;

    if group_size != GGUF_Q4_0_BLOCK_SIZE {
        let vals = dequantize_q4_host(q4_bytes, numel, group_size)?;
        return quantize_f32_to_gguf_q4_0(&vals);
    }

    let layout = q4_layout(numel, GGUF_Q4_0_BLOCK_SIZE)?;
    let mut out = vec![0u8; layout.num_blocks * GGUF_Q4_0_BLOCK_BYTES];

    for b in 0..layout.num_blocks {
        let scale_off = layout.scales_offset + b * 4;
        let scale_f32 = f32::from_le_bytes(q4_bytes[scale_off..scale_off + 4].try_into().unwrap());
        let d_bits = f32_to_f16(scale_f32);
        if !f16_to_f32(d_bits).is_finite() {
            return Err(CodegenError::Export(format!(
                "Q4Block scale {scale_f32} at block {b} overflowed IEEE-754 f16"
            )));
        }

        let src_qs = &q4_bytes[b * 16..(b + 1) * 16];
        let dst = &mut out[b * GGUF_Q4_0_BLOCK_BYTES..(b + 1) * GGUF_Q4_0_BLOCK_BYTES];
        dst[0..2].copy_from_slice(&d_bits.to_le_bytes());

        // XLA planar Q4Block: src_qs[k] has elem 2*k (low) and elem 2*k+1 (high).
        // GGUF Q4_0: dst[2 + j] has elem j (low, j in 0..16) and elem j+16 (high).
        for j in 0..16 {
            let lo_byte = src_qs[j / 2];
            let hi_byte = src_qs[8 + j / 2];
            let q_lo = if j % 2 == 0 {
                lo_byte & 0x0F
            } else {
                (lo_byte >> 4) & 0x0F
            };
            let q_hi = if j % 2 == 0 {
                hi_byte & 0x0F
            } else {
                (hi_byte >> 4) & 0x0F
            };
            dst[2 + j] = q_lo | (q_hi << 4);
        }
    }

    Ok(out)
}

/// Repacks GGUF `Q4_0` bytes into canonical planar `Q4Block { group_size }` bytes.
///
/// When `group_size == 32` and a block has `d >= 0.0`, performs a lossless direct block-level
/// nibble permutation + `f16 -> f32` scale cast. Blocks with negative `d` (which `llama.cpp`'s
/// quantizer may emit) are transparently dequantized and requantized with a non-negative scale
/// so [`validate_q4_bytes`] invariants always hold. When `group_size != 32`, falls back to
/// `dequantize_gguf_q4_0_to_f32 -> quantize_q4_host`.
pub fn repack_gguf_q4_0_to_q4(
    q4_0_bytes: &[u8],
    numel: usize,
    group_size: usize,
) -> Result<Vec<u8>> {
    if !numel.is_multiple_of(GGUF_Q4_0_BLOCK_SIZE) {
        return Err(CodegenError::Export(format!(
            "GGUF Q4_0 requires numel divisible by {GGUF_Q4_0_BLOCK_SIZE}, got {numel}"
        )));
    }
    let num_blocks = numel / GGUF_Q4_0_BLOCK_SIZE;
    let expected = num_blocks * GGUF_Q4_0_BLOCK_BYTES;
    if q4_0_bytes.len() != expected {
        return Err(CodegenError::Export(format!(
            "GGUF Q4_0 byte length mismatch for numel={numel}: expected {expected}, got {}",
            q4_0_bytes.len()
        )));
    }

    if group_size != GGUF_Q4_0_BLOCK_SIZE {
        let vals = dequantize_gguf_q4_0_to_f32(q4_0_bytes, numel)?;
        return quantize_q4_host(&vals, group_size);
    }

    let layout = q4_layout(numel, GGUF_Q4_0_BLOCK_SIZE)?;
    let mut out = vec![0u8; layout.total_bytes];

    for b in 0..num_blocks {
        let src = &q4_0_bytes[b * GGUF_Q4_0_BLOCK_BYTES..(b + 1) * GGUF_Q4_0_BLOCK_BYTES];
        let d_bits = u16::from_le_bytes([src[0], src[1]]);
        let d = f16_to_f32(d_bits);
        if !d.is_finite() {
            return Err(CodegenError::Export(format!(
                "non-finite GGUF Q4_0 scale at block {b} (bits=0x{d_bits:04X})"
            )));
        }

        let scale_off = layout.scales_offset + b * 4;
        let dst_qs = &mut out[b * 16..(b + 1) * 16];

        if d >= 0.0 {
            // Normalize -0.0 to +0.0 for clean non-negative scale storage.
            let scale_f32 = if d == 0.0 { 0.0f32 } else { d };
            out[scale_off..scale_off + 4].copy_from_slice(&scale_f32.to_le_bytes());

            let src_qs = &src[2..18];
            let dst_qs = &mut out[b * 16..(b + 1) * 16];
            for k in 0..8 {
                let e_lo0 = src_qs[2 * k] & 0x0F;
                let e_lo1 = src_qs[2 * k + 1] & 0x0F;
                dst_qs[k] = e_lo0 | (e_lo1 << 4);

                let e_hi0 = (src_qs[2 * k] >> 4) & 0x0F;
                let e_hi1 = (src_qs[2 * k + 1] >> 4) & 0x0F;
                dst_qs[8 + k] = e_hi0 | (e_hi1 << 4);
            }
        } else {
            // External llama.cpp Q4_0 block with negative delta: dequantize this block and
            // requantize with non-negative scale = max_abs / 7.0.
            let mut vals = [0.0f32; GGUF_Q4_0_BLOCK_SIZE];
            let mut max_abs = 0.0f32;
            for j in 0..16 {
                let byte = src[2 + j];
                let v0 = (f32::from(byte & 0x0F) - 8.0) * d;
                let v1 = (f32::from((byte >> 4) & 0x0F) - 8.0) * d;
                vals[j] = v0;
                vals[j + 16] = v1;
                max_abs = max_abs.max(v0.abs()).max(v1.abs());
            }
            let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
            let inv_s = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            for k in 0..16 {
                let q0 = if scale == 0.0 {
                    8u8
                } else {
                    ((vals[2 * k] * inv_s).round().clamp(-8.0, 7.0) as i32 + 8) as u8
                };
                let q1 = if scale == 0.0 {
                    8u8
                } else {
                    ((vals[2 * k + 1] * inv_s).round().clamp(-8.0, 7.0) as i32 + 8) as u8
                };
                dst_qs[k] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
            out[scale_off..scale_off + 4].copy_from_slice(&scale.to_le_bytes());
        }
    }

    Ok(out)
}

// ============================================================================
// Public GGUF Types
// ============================================================================

/// Supported tensor storage dtypes for GGUF export & import.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgufExportDType {
    /// 32-bit IEEE 754 float (`ggml_type = 0`).
    F32,
    /// 16-bit IEEE 754 float (`ggml_type = 1`).
    F16,
    /// 4-bit block quantization, 32 elements / 18 bytes per block (`ggml_type = 2`).
    Q4_0,
}

impl GgufExportDType {
    /// Returns the raw `ggml_type` integer identifier.
    #[inline]
    pub const fn to_ggml_type(self) -> u32 {
        match self {
            GgufExportDType::F32 => GGML_TYPE_F32,
            GgufExportDType::F16 => GGML_TYPE_F16,
            GgufExportDType::Q4_0 => GGML_TYPE_Q4_0,
        }
    }

    /// Decodes a raw `ggml_type` integer into a supported [`GgufExportDType`].
    pub fn from_ggml_type(ggml_type: u32) -> Result<Self> {
        match ggml_type {
            GGML_TYPE_F32 => Ok(GgufExportDType::F32),
            GGML_TYPE_F16 => Ok(GgufExportDType::F16),
            GGML_TYPE_Q4_0 => Ok(GgufExportDType::Q4_0),
            other => Err(CodegenError::Export(format!(
                "unsupported GGUF ggml_type {other} (supported: 0=F32, 1=F16, 2=Q4_0)"
            ))),
        }
    }

    /// Returns the corresponding `general.file_type` value (`0=ALL_F32`, `1=MOSTLY_F16`,
    /// `2=MOSTLY_Q4_0`).
    #[inline]
    pub const fn to_file_type(self) -> u32 {
        match self {
            GgufExportDType::F32 => 0,
            GgufExportDType::F16 => 1,
            GgufExportDType::Q4_0 => 2,
        }
    }

    /// Computes exact byte size for GGUF dimensions `ne` (`ne[0]` = innermost contiguous dim).
    pub fn storage_bytes(self, ne: &[u64]) -> Result<u64> {
        if ne.is_empty() {
            return Err(CodegenError::Export("GGUF tensor has 0 dimensions".into()));
        }
        let numel = ne.iter().try_fold(1u64, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| CodegenError::Export("GGUF tensor numel overflow".into()))
        })?;
        match self {
            GgufExportDType::F32 => numel
                .checked_mul(4)
                .ok_or_else(|| CodegenError::Export("GGUF F32 byte size overflow".into())),
            GgufExportDType::F16 => numel
                .checked_mul(2)
                .ok_or_else(|| CodegenError::Export("GGUF F16 byte size overflow".into())),
            GgufExportDType::Q4_0 => {
                if !ne[0].is_multiple_of(GGUF_Q4_0_BLOCK_SIZE as u64) {
                    return Err(CodegenError::Export(format!(
                        "GGUF Q4_0 requires innermost dimension ne[0] ({}) divisible by {GGUF_Q4_0_BLOCK_SIZE}",
                        ne[0]
                    )));
                }
                let blocks = numel / (GGUF_Q4_0_BLOCK_SIZE as u64);
                blocks
                    .checked_mul(GGUF_Q4_0_BLOCK_BYTES as u64)
                    .ok_or_else(|| CodegenError::Export("GGUF Q4_0 byte size overflow".into()))
            }
        }
    }
}

/// Typed metadata value stored in a GGUF v3 key-value pair.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufMetadataValue {
    UInt8(u8),
    Int8(i8),
    UInt16(u16),
    Int16(i16),
    UInt32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array {
        elem_type: u32,
        values: Vec<GgufMetadataValue>,
    },
    UInt64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufMetadataValue {
    #[inline]
    pub const fn value_type_tag(&self) -> u32 {
        match self {
            GgufMetadataValue::UInt8(_) => GGUF_TYPE_UINT8,
            GgufMetadataValue::Int8(_) => GGUF_TYPE_INT8,
            GgufMetadataValue::UInt16(_) => GGUF_TYPE_UINT16,
            GgufMetadataValue::Int16(_) => GGUF_TYPE_INT16,
            GgufMetadataValue::UInt32(_) => GGUF_TYPE_UINT32,
            GgufMetadataValue::Int32(_) => GGUF_TYPE_INT32,
            GgufMetadataValue::Float32(_) => GGUF_TYPE_FLOAT32,
            GgufMetadataValue::Bool(_) => GGUF_TYPE_BOOL,
            GgufMetadataValue::String(_) => GGUF_TYPE_STRING,
            GgufMetadataValue::Array { .. } => GGUF_TYPE_ARRAY,
            GgufMetadataValue::UInt64(_) => GGUF_TYPE_UINT64,
            GgufMetadataValue::Int64(_) => GGUF_TYPE_INT64,
            GgufMetadataValue::Float64(_) => GGUF_TYPE_FLOAT64,
        }
    }

    pub fn string_array(vals: &[String]) -> Self {
        GgufMetadataValue::Array {
            elem_type: GGUF_TYPE_STRING,
            values: vals
                .iter()
                .map(|s| GgufMetadataValue::String(s.clone()))
                .collect(),
        }
    }

    pub fn f32_array(vals: &[f32]) -> Self {
        GgufMetadataValue::Array {
            elem_type: GGUF_TYPE_FLOAT32,
            values: vals.iter().copied().map(GgufMetadataValue::Float32).collect(),
        }
    }

    pub fn i32_array(vals: &[i32]) -> Self {
        GgufMetadataValue::Array {
            elem_type: GGUF_TYPE_INT32,
            values: vals.iter().copied().map(GgufMetadataValue::Int32).collect(),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufMetadataValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            GgufMetadataValue::UInt8(v) => Some(u32::from(v)),
            GgufMetadataValue::UInt16(v) => Some(u32::from(v)),
            GgufMetadataValue::UInt32(v) => Some(v),
            GgufMetadataValue::UInt64(v) => u32::try_from(v).ok(),
            GgufMetadataValue::Int32(v) => u32::try_from(v).ok(),
            GgufMetadataValue::Int64(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufMetadataValue::UInt8(v) => Some(u64::from(v)),
            GgufMetadataValue::UInt16(v) => Some(u64::from(v)),
            GgufMetadataValue::UInt32(v) => Some(u64::from(v)),
            GgufMetadataValue::UInt64(v) => Some(v),
            GgufMetadataValue::Int32(v) => u64::try_from(v).ok(),
            GgufMetadataValue::Int64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            GgufMetadataValue::Float32(v) => Some(v),
            GgufMetadataValue::Float64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_string_vec(&self) -> Option<Vec<String>> {
        match self {
            GgufMetadataValue::Array {
                elem_type: GGUF_TYPE_STRING,
                values,
            } => values
                .iter()
                .map(|v| v.as_str().map(str::to_string))
                .collect(),
            _ => None,
        }
    }

    pub fn as_f32_vec(&self) -> Option<Vec<f32>> {
        match self {
            GgufMetadataValue::Array {
                elem_type: GGUF_TYPE_FLOAT32,
                values,
            } => values.iter().map(|v| v.as_f32()).collect(),
            _ => None,
        }
    }

    pub fn as_i32_vec(&self) -> Option<Vec<i32>> {
        match self {
            GgufMetadataValue::Array {
                elem_type: GGUF_TYPE_INT32,
                values,
            } => values
                .iter()
                .map(|v| match *v {
                    GgufMetadataValue::Int32(x) => Some(x),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    }
}

/// Pluggable GGUF tokenizer metadata (`tokenizer.ggml.*` and `tokenizer.chat_template`).
#[derive(Debug, Clone, PartialEq)]
pub struct GgufTokenizerMeta {
    /// Tokenizer family (e.g. `"llama"` or `"gpt2"`).
    pub model: String,
    /// Ordered vocabulary token strings (length must match `vocab_size`).
    pub tokens: Vec<String>,
    /// Optional per-token SentencePiece scores.
    pub scores: Option<Vec<f32>>,
    /// Optional per-token GGML token types (`1 = NORMAL`, `2 = UNKNOWN`, `3 = CONTROL`, ...).
    pub token_types: Option<Vec<i32>>,
    /// Optional BPE merge rules (used by `"gpt2"` / Llama-3 tokenizers).
    pub merges: Option<Vec<String>>,
    /// Optional beginning-of-sequence token ID (`tokenizer.ggml.bos_token_id`).
    pub bos_token_id: Option<u32>,
    /// Optional end-of-sequence token ID (`tokenizer.ggml.eos_token_id`).
    pub eos_token_id: Option<u32>,
    /// Optional unknown token ID (`tokenizer.ggml.unknown_token_id`).
    pub unk_token_id: Option<u32>,
    /// Optional padding token ID (`tokenizer.ggml.padding_token_id`).
    pub pad_token_id: Option<u32>,
    /// Optional Jinja chat template (`tokenizer.chat_template`).
    pub chat_template: Option<String>,
    /// Any additional `tokenizer.*` metadata KVs preserved verbatim when transplanted via
    /// [`GgufTokenizerMeta::from_gguf`].
    pub extra_kv: Vec<(String, GgufMetadataValue)>,
}

impl GgufTokenizerMeta {
    /// Generates valid synthetic `llama` SentencePiece tokenizer metadata for `vocab_size` tokens,
    /// suitable for unit tests and `llama.cpp` / Ollama smoke validation.
    ///
    /// When `vocab_size >= 259`, emits the full 256 SentencePiece byte-fallback table
    /// (`<0x00>..<0xFF>`, token type `6 = BYTE`). For smaller test vocabularies, populates `'▁'`
    /// and printable ASCII characters so `llama-cli` can tokenize and generate cleanly.
    pub fn synthetic_for_vocab(vocab_size: usize) -> Self {
        let mut tokens = Vec::with_capacity(vocab_size);
        let mut scores = Vec::with_capacity(vocab_size);
        let mut token_types = Vec::with_capacity(vocab_size);

        let full_byte_fallback = vocab_size >= 259;

        for i in 0..vocab_size {
            match i {
                0 => {
                    tokens.push("<unk>".to_string());
                    scores.push(0.0);
                    token_types.push(2); // LLAMA_TOKEN_TYPE_UNKNOWN
                }
                1 => {
                    tokens.push("<s>".to_string());
                    scores.push(0.0);
                    token_types.push(3); // LLAMA_TOKEN_TYPE_CONTROL
                }
                2 => {
                    tokens.push("</s>".to_string());
                    scores.push(0.0);
                    token_types.push(3); // LLAMA_TOKEN_TYPE_CONTROL
                }
                3..=258 if full_byte_fallback => {
                    tokens.push(format!("<0x{:02X}>", i - 3));
                    scores.push(0.0);
                    token_types.push(6); // LLAMA_TOKEN_TYPE_BYTE
                }
                3 if !full_byte_fallback => {
                    tokens.push("\u{2581}".to_string());
                    scores.push(-1.0);
                    token_types.push(1); // LLAMA_TOKEN_TYPE_NORMAL
                }
                4..=97 if !full_byte_fallback => {
                    let ch = ((i - 4) as u8 + 0x21) as char;
                    tokens.push(ch.to_string());
                    scores.push(-1.0);
                    token_types.push(1); // LLAMA_TOKEN_TYPE_NORMAL
                }
                _ => {
                    tokens.push(format!("\u{2581}tok{i}"));
                    scores.push(-(i as f32));
                    token_types.push(1); // LLAMA_TOKEN_TYPE_NORMAL
                }
            }
        }

        Self {
            model: "llama".to_string(),
            tokens,
            scores: Some(scores),
            token_types: Some(token_types),
            merges: None,
            bos_token_id: (vocab_size > 1).then_some(1),
            eos_token_id: (vocab_size > 2).then_some(2),
            unk_token_id: (vocab_size > 0).then_some(0),
            pad_token_id: None,
            chat_template: None,
            extra_kv: Vec::new(),
        }
    }

    /// Builds BPE (`"gpt2"` / Llama-3 / SmolLM3) tokenizer metadata directly from vocab, merges,
    /// token types, special token IDs, optional pre-tokenizer name (e.g. `"llama-bpe"`), and
    /// optional chat template.
    #[allow(clippy::too_many_arguments)]
    pub fn from_bpe(
        tokens: Vec<String>,
        merges: Vec<String>,
        token_types: Option<Vec<i32>>,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        pad_token_id: Option<u32>,
        pre: Option<String>,
        chat_template: Option<String>,
    ) -> Self {
        let mut extra_kv = Vec::new();
        if let Some(p) = pre {
            extra_kv.push(("tokenizer.ggml.pre".into(), GgufMetadataValue::String(p)));
        }
        Self {
            model: "gpt2".into(),
            tokens,
            scores: None,
            token_types,
            merges: Some(merges),
            bos_token_id,
            eos_token_id,
            unk_token_id: None,
            pad_token_id,
            chat_template,
            extra_kv,
        }
    }

    /// Extracts all `tokenizer.ggml.*` and `tokenizer.chat_template` metadata keys from an
    /// existing GGUF v3 file (regardless of the source file's tensor quantization types), enabling
    /// effortless transplantation of a real Llama tokenizer into an exported model for Ollama.
    pub fn from_gguf(path: impl AsRef<Path>) -> Result<Self> {
        let info = read_gguf_info(path)?;
        Self::from_file_info(&info)
    }

    /// Extracts tokenizer metadata from an already-parsed [`GgufFileInfo`].
    pub fn from_file_info(info: &GgufFileInfo) -> Result<Self> {
        let mut model: Option<String> = None;
        let mut tokens: Option<Vec<String>> = None;
        let mut scores: Option<Vec<f32>> = None;
        let mut token_types: Option<Vec<i32>> = None;
        let mut merges: Option<Vec<String>> = None;
        let mut bos_token_id: Option<u32> = None;
        let mut eos_token_id: Option<u32> = None;
        let mut unk_token_id: Option<u32> = None;
        let mut pad_token_id: Option<u32> = None;
        let mut chat_template: Option<String> = None;
        let mut extra_kv: Vec<(String, GgufMetadataValue)> = Vec::new();

        for (k, v) in &info.metadata {
            match k.as_str() {
                "tokenizer.ggml.model" => {
                    model = Some(
                        v.as_str()
                            .ok_or_else(|| {
                                CodegenError::Export(
                                    "tokenizer.ggml.model is not a GGUF string".into(),
                                )
                            })?
                            .to_string(),
                    );
                }
                "tokenizer.ggml.tokens" => {
                    tokens = Some(v.as_string_vec().ok_or_else(|| {
                        CodegenError::Export(
                            "tokenizer.ggml.tokens is not a GGUF string array".into(),
                        )
                    })?);
                }
                "tokenizer.ggml.scores" => {
                    scores = Some(v.as_f32_vec().ok_or_else(|| {
                        CodegenError::Export(
                            "tokenizer.ggml.scores is not a GGUF float32 array".into(),
                        )
                    })?);
                }
                "tokenizer.ggml.token_types" => {
                    token_types = Some(v.as_i32_vec().ok_or_else(|| {
                        CodegenError::Export(
                            "tokenizer.ggml.token_types is not a GGUF int32 array".into(),
                        )
                    })?);
                }
                "tokenizer.ggml.merges" => {
                    merges = Some(v.as_string_vec().ok_or_else(|| {
                        CodegenError::Export(
                            "tokenizer.ggml.merges is not a GGUF string array".into(),
                        )
                    })?);
                }
                "tokenizer.ggml.bos_token_id" => {
                    bos_token_id = Some(v.as_u32().ok_or_else(|| {
                        CodegenError::Export(
                            "tokenizer.ggml.bos_token_id is not a GGUF u32".into(),
                        )
                    })?);
                }
                "tokenizer.ggml.eos_token_id" => {
                    eos_token_id = Some(v.as_u32().ok_or_else(|| {
                        CodegenError::Export(
                            "tokenizer.ggml.eos_token_id is not a GGUF u32".into(),
                        )
                    })?);
                }
                "tokenizer.ggml.unknown_token_id" | "tokenizer.ggml.unk_token_id" => {
                    unk_token_id = Some(v.as_u32().ok_or_else(|| {
                        CodegenError::Export(format!("{k} is not a GGUF u32"))
                    })?);
                }
                "tokenizer.ggml.padding_token_id" | "tokenizer.ggml.pad_token_id" => {
                    pad_token_id = Some(v.as_u32().ok_or_else(|| {
                        CodegenError::Export(format!("{k} is not a GGUF u32"))
                    })?);
                }
                "tokenizer.chat_template" => {
                    chat_template = Some(
                        v.as_str()
                            .ok_or_else(|| {
                                CodegenError::Export(
                                    "tokenizer.chat_template is not a GGUF string".into(),
                                )
                            })?
                            .to_string(),
                    );
                }
                other if other.starts_with("tokenizer.") => {
                    extra_kv.push((k.clone(), v.clone()));
                }
                _ => {}
            }
        }

        let model = model.ok_or_else(|| {
            CodegenError::Export("GGUF file is missing required 'tokenizer.ggml.model' key".into())
        })?;
        let tokens = tokens.ok_or_else(|| {
            CodegenError::Export("GGUF file is missing required 'tokenizer.ggml.tokens' key".into())
        })?;

        Ok(Self {
            model,
            tokens,
            scores,
            token_types,
            merges,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            pad_token_id,
            chat_template,
            extra_kv,
        })
    }

    fn validate(&self, vocab_size: usize) -> Result<()> {
        if self.model.is_empty() {
            return Err(CodegenError::Export(
                "tokenizer.ggml.model must be non-empty".into(),
            ));
        }
        if self.tokens.len() != vocab_size {
            return Err(CodegenError::Export(format!(
                "tokenizer.ggml.tokens length ({}) does not match model vocab_size ({vocab_size})",
                self.tokens.len()
            )));
        }
        if let Some(ref s) = self.scores {
            if s.len() != vocab_size {
                return Err(CodegenError::Export(format!(
                    "tokenizer.ggml.scores length ({}) does not match vocab_size ({vocab_size})",
                    s.len()
                )));
            }
        }
        if let Some(ref tt) = self.token_types {
            if tt.len() != vocab_size {
                return Err(CodegenError::Export(format!(
                    "tokenizer.ggml.token_types length ({}) does not match vocab_size ({vocab_size})",
                    tt.len()
                )));
            }
        }
        Ok(())
    }

    fn push_kvs(&self, out: &mut Vec<(String, GgufMetadataValue)>) {
        out.push((
            "tokenizer.ggml.model".into(),
            GgufMetadataValue::String(self.model.clone()),
        ));
        out.push((
            "tokenizer.ggml.tokens".into(),
            GgufMetadataValue::string_array(&self.tokens),
        ));
        if let Some(ref scores) = self.scores {
            out.push((
                "tokenizer.ggml.scores".into(),
                GgufMetadataValue::f32_array(scores),
            ));
        }
        if let Some(ref token_types) = self.token_types {
            out.push((
                "tokenizer.ggml.token_types".into(),
                GgufMetadataValue::i32_array(token_types),
            ));
        }
        if let Some(ref merges) = self.merges {
            out.push((
                "tokenizer.ggml.merges".into(),
                GgufMetadataValue::string_array(merges),
            ));
        }
        if let Some(id) = self.bos_token_id {
            out.push((
                "tokenizer.ggml.bos_token_id".into(),
                GgufMetadataValue::UInt32(id),
            ));
        }
        if let Some(id) = self.eos_token_id {
            out.push((
                "tokenizer.ggml.eos_token_id".into(),
                GgufMetadataValue::UInt32(id),
            ));
        }
        if let Some(id) = self.unk_token_id {
            out.push((
                "tokenizer.ggml.unknown_token_id".into(),
                GgufMetadataValue::UInt32(id),
            ));
        }
        if let Some(id) = self.pad_token_id {
            out.push((
                "tokenizer.ggml.padding_token_id".into(),
                GgufMetadataValue::UInt32(id),
            ));
        }
        if let Some(ref tmpl) = self.chat_template {
            out.push((
                "tokenizer.chat_template".into(),
                GgufMetadataValue::String(tmpl.clone()),
            ));
        }
        let existing: HashSet<&str> = out.iter().map(|(k, _)| k.as_str()).collect();
        let mut extras_to_add = Vec::new();
        for (k, v) in &self.extra_kv {
            if !existing.contains(k.as_str()) {
                extras_to_add.push((k.clone(), v.clone()));
            }
        }
        out.extend(extras_to_add);
    }
}

/// Configuration options for [`Transformer4BitEngine::export_gguf`].
#[derive(Debug, Clone, PartialEq)]
pub struct GgufExportOptions {
    /// Target dtype for linear layer weights (`attn_q/k/v/output`, `ffn_gate/up/down`).
    /// RMSNorm weights (`attn_norm`, `ffn_norm`, `output_norm`) are always exported as `F32`.
    pub weight_dtype: GgufExportDType,
    /// Optional override dtype for `token_embd.weight`. When `None`, defaults to `F32` for `F32`
    /// export, and `F16` for `F16` and `Q4_0` export (preserving FP32 embedding precision).
    pub embd_dtype: Option<GgufExportDType>,
    /// Optional override dtype for `output.weight` (`lm_head`). When `None`, defaults to
    /// `weight_dtype`.
    pub output_dtype: Option<GgufExportDType>,
    /// Optional `general.name` metadata value.
    pub model_name: Option<String>,
    /// Optional `llama.context_length` override (defaults to `engine.config().seq_len as u32`).
    pub context_length: Option<u32>,
    /// Optional tokenizer metadata (`tokenizer.ggml.*` and `tokenizer.chat_template`).
    pub tokenizer: Option<GgufTokenizerMeta>,
    /// Byte alignment for tensor data section and per-tensor offsets (default `32`, must be a
    /// power of two `>= 32`).
    pub alignment: u32,
}

impl Default for GgufExportOptions {
    fn default() -> Self {
        Self::new(GgufExportDType::Q4_0)
    }
}

impl GgufExportOptions {
    /// Creates export options targeting `weight_dtype` with default alignment (`32`).
    pub const fn new(weight_dtype: GgufExportDType) -> Self {
        Self {
            weight_dtype,
            embd_dtype: None,
            output_dtype: None,
            model_name: None,
            context_length: None,
            tokenizer: None,
            alignment: GGUF_DEFAULT_ALIGNMENT,
        }
    }

    pub const fn with_embd_dtype(mut self, dtype: GgufExportDType) -> Self {
        self.embd_dtype = Some(dtype);
        self
    }

    pub const fn with_output_dtype(mut self, dtype: GgufExportDType) -> Self {
        self.output_dtype = Some(dtype);
        self
    }

    pub fn with_model_name(mut self, name: impl Into<String>) -> Self {
        self.model_name = Some(name.into());
        self
    }

    pub const fn with_context_length(mut self, ctx_len: u32) -> Self {
        self.context_length = Some(ctx_len);
        self
    }

    pub fn with_tokenizer(mut self, tokenizer: GgufTokenizerMeta) -> Self {
        self.tokenizer = Some(tokenizer);
        self
    }

    pub const fn with_alignment(mut self, alignment: u32) -> Self {
        self.alignment = alignment;
        self
    }

    #[inline]
    pub const fn effective_embd_dtype(&self) -> GgufExportDType {
        match self.embd_dtype {
            Some(dt) => dt,
            None => match self.weight_dtype {
                GgufExportDType::F32 => GgufExportDType::F32,
                GgufExportDType::F16 | GgufExportDType::Q4_0 => GgufExportDType::F16,
            },
        }
    }

    #[inline]
    pub const fn effective_output_dtype(&self) -> GgufExportDType {
        match self.output_dtype {
            Some(dt) => dt,
            None => self.weight_dtype,
        }
    }
}

/// Directory entry for a tensor in a parsed GGUF v3 file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    /// GGUF tensor name (e.g. `"token_embd.weight"`, `"blk.0.attn_q.weight"`).
    pub name: String,
    /// Dimensions in GGUF order (`ne[0]` is innermost/contiguous).
    pub dimensions: Vec<u64>,
    /// Raw `ggml_type` tag (`0=F32`, `1=F16`, `2=Q4_0`, ...).
    pub ggml_type: u32,
    /// Byte offset relative to [`GgufFileInfo::tensor_data_offset`].
    pub offset: u64,
    /// Exact payload byte size when `ggml_type` is one of the directly supported types
    /// (`F32`, `F16`, `Q4_0`), else `None`.
    pub byte_size: Option<u64>,
}

impl GgufTensorInfo {
    /// Returns the supported [`GgufExportDType`] for this tensor, or an error if unsupported.
    pub fn supported_dtype(&self) -> Result<GgufExportDType> {
        GgufExportDType::from_ggml_type(self.ggml_type)
    }

    /// Total scalar elements (`dimensions.iter().product()`).
    pub fn numel(&self) -> Result<u64> {
        self.dimensions.iter().try_fold(1u64, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| CodegenError::Export("GGUF tensor numel overflow".into()))
        })
    }
}

/// Parsed metadata and tensor directory of a GGUF v3 file.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufFileInfo {
    pub version: u32,
    pub alignment: u32,
    pub tensor_data_offset: u64,
    pub file_size: u64,
    pub metadata: Vec<(String, GgufMetadataValue)>,
    pub tensors: Vec<GgufTensorInfo>,
}

impl GgufFileInfo {
    /// Looks up a metadata value by exact key name.
    pub fn get_metadata(&self, key: &str) -> Option<&GgufMetadataValue> {
        self.metadata
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    /// Looks up a tensor directory entry by exact name.
    pub fn get_tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

// ============================================================================
// GGUF v3 Binary Encoding & Decoding
// ============================================================================

fn align_up_gguf(val: u64, alignment: u64) -> Result<u64> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(CodegenError::Export(format!(
            "invalid GGUF alignment {alignment} (must be a non-zero power of two)"
        )));
    }
    let mask = alignment - 1;
    val.checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| CodegenError::Export("GGUF file offset overflow".into()))
}

fn write_gguf_string(w: &mut impl Write, s: &str) -> Result<()> {
    let bytes = s.as_bytes();
    w.write_all(&(bytes.len() as u64).to_le_bytes())?;
    w.write_all(bytes)?;
    Ok(())
}

fn write_gguf_value_payload(w: &mut impl Write, val: &GgufMetadataValue) -> Result<()> {
    match val {
        GgufMetadataValue::UInt8(v) => w.write_all(&[*v])?,
        GgufMetadataValue::Int8(v) => w.write_all(&v.to_le_bytes())?,
        GgufMetadataValue::UInt16(v) => w.write_all(&v.to_le_bytes())?,
        GgufMetadataValue::Int16(v) => w.write_all(&v.to_le_bytes())?,
        GgufMetadataValue::UInt32(v) => w.write_all(&v.to_le_bytes())?,
        GgufMetadataValue::Int32(v) => w.write_all(&v.to_le_bytes())?,
        GgufMetadataValue::Float32(v) => w.write_all(&v.to_bits().to_le_bytes())?,
        GgufMetadataValue::Bool(v) => w.write_all(&[u8::from(*v)])?,
        GgufMetadataValue::String(s) => write_gguf_string(w, s)?,
        GgufMetadataValue::Array { elem_type, values } => {
            w.write_all(&elem_type.to_le_bytes())?;
            w.write_all(&(values.len() as u64).to_le_bytes())?;
            for item in values {
                if item.value_type_tag() != *elem_type {
                    return Err(CodegenError::Export(format!(
                        "GGUF array element type mismatch: array expects {}, item has {}",
                        elem_type,
                        item.value_type_tag()
                    )));
                }
                write_gguf_value_payload(w, item)?;
            }
        }
        GgufMetadataValue::UInt64(v) => w.write_all(&v.to_le_bytes())?,
        GgufMetadataValue::Int64(v) => w.write_all(&v.to_le_bytes())?,
        GgufMetadataValue::Float64(v) => w.write_all(&v.to_bits().to_le_bytes())?,
    }
    Ok(())
}

struct GgufReader<'a> {
    file: &'a mut File,
    pos: u64,
    file_len: u64,
}

impl<'a> GgufReader<'a> {
    fn new(file: &'a mut File, file_len: u64) -> Self {
        Self {
            file,
            pos: 0,
            file_len,
        }
    }

    fn ensure_remaining(&self, need: u64) -> Result<()> {
        let end = self
            .pos
            .checked_add(need)
            .ok_or_else(|| CodegenError::Export("GGUF read offset overflow".into()))?;
        if end > self.file_len {
            return Err(CodegenError::Export(format!(
                "truncated GGUF file at byte {} (needed {need} more bytes, file length is {})",
                self.pos, self.file_len
            )));
        }
        Ok(())
    }

    fn read_exact_bytes(&mut self, buf: &mut [u8]) -> Result<()> {
        self.ensure_remaining(buf.len() as u64)?;
        self.file.read_exact(buf)?;
        self.pos += buf.len() as u64;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8> {
        let mut b = [0u8; 1];
        self.read_exact_bytes(&mut b)?;
        Ok(b[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        let mut b = [0u8; 2];
        self.read_exact_bytes(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_i16(&mut self) -> Result<i16> {
        let mut b = [0u8; 2];
        self.read_exact_bytes(&mut b)?;
        Ok(i16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(i32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_i64(&mut self) -> Result<i64> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(i64::from_le_bytes(b))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()?;
        if len > MAX_GGUF_STRING_LEN {
            return Err(CodegenError::Export(format!(
                "GGUF string length {len} exceeds safety limit {MAX_GGUF_STRING_LEN}"
            )));
        }
        self.ensure_remaining(len)?;
        let mut bytes = vec![0u8; len as usize];
        self.read_exact_bytes(&mut bytes)?;
        String::from_utf8(bytes)
            .map_err(|e| CodegenError::Export(format!("invalid UTF-8 in GGUF string: {e}")))
    }

    fn read_value(&mut self, value_type: u32, depth: usize) -> Result<GgufMetadataValue> {
        if depth > 8 {
            return Err(CodegenError::Export(
                "GGUF nested array depth exceeds limit".into(),
            ));
        }
        match value_type {
            GGUF_TYPE_UINT8 => Ok(GgufMetadataValue::UInt8(self.read_u8()?)),
            GGUF_TYPE_INT8 => Ok(GgufMetadataValue::Int8(self.read_i8()?)),
            GGUF_TYPE_UINT16 => Ok(GgufMetadataValue::UInt16(self.read_u16()?)),
            GGUF_TYPE_INT16 => Ok(GgufMetadataValue::Int16(self.read_i16()?)),
            GGUF_TYPE_UINT32 => Ok(GgufMetadataValue::UInt32(self.read_u32()?)),
            GGUF_TYPE_INT32 => Ok(GgufMetadataValue::Int32(self.read_i32()?)),
            GGUF_TYPE_FLOAT32 => Ok(GgufMetadataValue::Float32(self.read_f32()?)),
            GGUF_TYPE_BOOL => {
                let raw = self.read_u8()?;
                match raw {
                    0 => Ok(GgufMetadataValue::Bool(false)),
                    1 => Ok(GgufMetadataValue::Bool(true)),
                    other => Err(CodegenError::Export(format!(
                        "invalid GGUF bool byte {other} (expected 0 or 1)"
                    ))),
                }
            }
            GGUF_TYPE_STRING => Ok(GgufMetadataValue::String(self.read_string()?)),
            GGUF_TYPE_ARRAY => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()?;
                if len > MAX_GGUF_ARRAY_LEN {
                    return Err(CodegenError::Export(format!(
                        "GGUF array length {len} exceeds safety limit {MAX_GGUF_ARRAY_LEN}"
                    )));
                }
                let mut values = Vec::with_capacity((len as usize).min(1024));
                for _ in 0..len {
                    values.push(self.read_value(elem_type, depth + 1)?);
                }
                Ok(GgufMetadataValue::Array { elem_type, values })
            }
            GGUF_TYPE_UINT64 => Ok(GgufMetadataValue::UInt64(self.read_u64()?)),
            GGUF_TYPE_INT64 => Ok(GgufMetadataValue::Int64(self.read_i64()?)),
            GGUF_TYPE_FLOAT64 => Ok(GgufMetadataValue::Float64(self.read_f64()?)),
            other => Err(CodegenError::Export(format!(
                "unknown GGUF metadata value type {other}"
            ))),
        }
    }
}

fn read_gguf_info_from_file(file: &mut File, file_len: u64) -> Result<GgufFileInfo> {
    file.seek(SeekFrom::Start(0))?;
    let mut r = GgufReader::new(file, file_len);

    let mut magic = [0u8; 4];
    r.read_exact_bytes(&mut magic)?;
    if magic != GGUF_MAGIC {
        return Err(CodegenError::Export(format!(
            "invalid GGUF magic: expected {:?}, got {:?}",
            GGUF_MAGIC, magic
        )));
    }

    let version = r.read_u32()?;
    if version != GGUF_VERSION {
        return Err(CodegenError::Export(format!(
            "unsupported GGUF version {version} (expected {GGUF_VERSION})"
        )));
    }

    let tensor_count = r.read_u64()?;
    if tensor_count > MAX_GGUF_TENSOR_COUNT {
        return Err(CodegenError::Export(format!(
            "GGUF tensor_count {tensor_count} exceeds safety limit {MAX_GGUF_TENSOR_COUNT}"
        )));
    }
    let metadata_kv_count = r.read_u64()?;
    if metadata_kv_count > MAX_GGUF_KV_COUNT {
        return Err(CodegenError::Export(format!(
            "GGUF metadata_kv_count {metadata_kv_count} exceeds safety limit {MAX_GGUF_KV_COUNT}"
        )));
    }

    let mut metadata = Vec::with_capacity((metadata_kv_count as usize).min(1024));
    let mut alignment = GGUF_DEFAULT_ALIGNMENT;
    for _ in 0..metadata_kv_count {
        let key = r.read_string()?;
        let value_type = r.read_u32()?;
        let val = r.read_value(value_type, 0)?;
        if key == "general.alignment" {
            let a = val.as_u32().ok_or_else(|| {
                CodegenError::Export("general.alignment metadata value is not an integer".into())
            })?;
            if a == 0 || !a.is_power_of_two() {
                return Err(CodegenError::Export(format!(
                    "invalid general.alignment {a} (must be a non-zero power of two)"
                )));
            }
            alignment = a;
        }
        metadata.push((key, val));
    }

    let mut tensors = Vec::with_capacity((tensor_count as usize).min(1024));
    let mut seen_names: HashSet<String> = HashSet::with_capacity((tensor_count as usize).min(1024));
    for _ in 0..tensor_count {
        let name = r.read_string()?;
        if !seen_names.insert(name.clone()) {
            return Err(CodegenError::Export(format!(
                "duplicate GGUF tensor name '{name}'"
            )));
        }
        let n_dims = r.read_u32()?;
        if n_dims == 0 || n_dims > 8 {
            return Err(CodegenError::Export(format!(
                "GGUF tensor '{name}' has invalid n_dimensions={n_dims}"
            )));
        }
        let mut dimensions = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            let d = r.read_u64()?;
            if d == 0 {
                return Err(CodegenError::Export(format!(
                    "GGUF tensor '{name}' has zero dimension in {dimensions:?}"
                )));
            }
            dimensions.push(d);
        }
        let ggml_type = r.read_u32()?;
        let offset = r.read_u64()?;
        if !offset.is_multiple_of(u64::from(alignment)) {
            return Err(CodegenError::Export(format!(
                "GGUF tensor '{name}' offset {offset} is not aligned to {alignment} bytes"
            )));
        }
        let byte_size = match GgufExportDType::from_ggml_type(ggml_type) {
            Ok(dt) => Some(dt.storage_bytes(&dimensions)?),
            Err(_) => ggml_type_storage_bytes(ggml_type, &dimensions)
                .ok()
                .flatten(),
        };
        tensors.push(GgufTensorInfo {
            name,
            dimensions,
            ggml_type,
            offset,
            byte_size,
        });
    }

    let tensor_data_offset = align_up_gguf(r.pos, u64::from(alignment))?;
    if !tensors.is_empty() && tensor_data_offset > file_len {
        return Err(CodegenError::Export(format!(
            "truncated GGUF file: tensor_data_offset {tensor_data_offset} exceeds file size {file_len}"
        )));
    }

    // Validate tensor byte bounds and non-overlap for known-size tensors
    let mut ranges: Vec<(u64, u64, &str)> = Vec::with_capacity(tensors.len());
    for t in &tensors {
        let abs_start = tensor_data_offset.checked_add(t.offset).ok_or_else(|| {
            CodegenError::Export(format!("GGUF tensor '{}' offset overflow", t.name))
        })?;
        if abs_start > file_len {
            return Err(CodegenError::Export(format!(
                "truncated GGUF file: tensor '{}' starts at byte {abs_start} past EOF ({file_len})",
                t.name
            )));
        }
        if let Some(sz) = t.byte_size {
            let abs_end = abs_start.checked_add(sz).ok_or_else(|| {
                CodegenError::Export(format!("GGUF tensor '{}' byte range overflow", t.name))
            })?;
            if abs_end > file_len {
                return Err(CodegenError::Export(format!(
                    "truncated GGUF file in tensor '{}': range {abs_start}..{abs_end} exceeds file size {file_len}",
                    t.name
                )));
            }
            ranges.push((abs_start, abs_end, t.name.as_str()));
        }
    }
    ranges.sort_by_key(|&(start, _, _)| start);
    for pair in ranges.windows(2) {
        let (_, prev_end, prev_name) = pair[0];
        let (cur_start, _, cur_name) = pair[1];
        if prev_end > cur_start {
            return Err(CodegenError::Export(format!(
                "overlapping GGUF tensor payloads: '{prev_name}' ends at {prev_end} > '{cur_name}' starts at {cur_start}"
            )));
        }
    }

    Ok(GgufFileInfo {
        version,
        alignment,
        tensor_data_offset,
        file_size: file_len,
        metadata,
        tensors,
    })
}

/// Parses and validates a GGUF v3 file's header, metadata KVs, tensor directory, alignment, and
/// file bounds without loading tensor payloads into memory.
pub fn read_gguf_info(path: impl AsRef<Path>) -> Result<GgufFileInfo> {
    let mut file = File::open(path.as_ref())?;
    let file_len = file.metadata()?.len();
    read_gguf_info_from_file(&mut file, file_len)
}

// ============================================================================
// Tensor Payload Conversion Helpers
// ============================================================================

pub(crate) fn f32_slice_from_le_bytes(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(CodegenError::Export(format!(
            "F32 buffer length {} is not a multiple of 4",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for &chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

pub(crate) fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(crate) fn f32_slice_to_f16_le_bytes(vals: &[f32]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        if !v.is_finite() {
            return Err(CodegenError::Export(format!(
                "non-finite f32 value {v} encountered while converting to f16"
            )));
        }
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    Ok(out)
}

pub(crate) fn f16_le_bytes_to_f32_vec(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(CodegenError::Export(format!(
            "F16 buffer length {} is not a multiple of 2",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for &chunk in bytes.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(chunk);
        let v = f16_to_f32(bits);
        if !v.is_finite() {
            return Err(CodegenError::Export(format!(
                "non-finite f16 value (bits=0x{bits:04X}) encountered during import"
            )));
        }
        out.push(v);
    }
    Ok(out)
}

fn convert_f32_bytes_to_gguf(raw_f32: &[u8], target: GgufExportDType) -> Result<Vec<u8>> {
    match target {
        GgufExportDType::F32 => Ok(raw_f32.to_vec()),
        GgufExportDType::F16 => {
            let vals = f32_slice_from_le_bytes(raw_f32)?;
            f32_slice_to_f16_le_bytes(&vals)
        }
        GgufExportDType::Q4_0 => {
            let vals = f32_slice_from_le_bytes(raw_f32)?;
            quantize_f32_to_gguf_q4_0(&vals)
        }
    }
}

fn convert_q4_bytes_to_gguf(
    q4_bytes: &[u8],
    numel: usize,
    group_size: usize,
    target: GgufExportDType,
) -> Result<Vec<u8>> {
    match target {
        GgufExportDType::Q4_0 => repack_q4_to_gguf_q4_0(q4_bytes, numel, group_size),
        GgufExportDType::F32 => {
            let vals = dequantize_q4_host(q4_bytes, numel, group_size)?;
            Ok(f32_slice_to_le_bytes(&vals))
        }
        GgufExportDType::F16 => {
            let vals = dequantize_q4_host(q4_bytes, numel, group_size)?;
            f32_slice_to_f16_le_bytes(&vals)
        }
    }
}

// ============================================================================
// Full GGML Dequantizers (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K..Q6_K)
// Bit-for-bit compatible with `llama.cpp` (`ggml-quants.c`).
// ============================================================================

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

#[inline]
fn dequant_block_q4_0(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let d_bits = u16::from_le_bytes([src[0], src[1]]);
    let d = f16_to_f32(d_bits);
    if !d.is_finite() {
        return Err(CodegenError::Export(format!(
            "non-finite GGUF Q4_0 scale (bits=0x{d_bits:04X})"
        )));
    }
    for j in 0..16 {
        let byte = src[2 + j];
        dst[j] = (f32::from(byte & 0x0F) - 8.0) * d;
        dst[j + 16] = (f32::from((byte >> 4) & 0x0F) - 8.0) * d;
    }
    Ok(())
}

#[inline]
fn dequant_block_q4_1(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let d_bits = u16::from_le_bytes([src[0], src[1]]);
    let m_bits = u16::from_le_bytes([src[2], src[3]]);
    let d = f16_to_f32(d_bits);
    let m = f16_to_f32(m_bits);
    if !d.is_finite() || !m.is_finite() {
        return Err(CodegenError::Export(format!(
            "non-finite GGUF Q4_1 scale/min (d=0x{d_bits:04X}, m=0x{m_bits:04X})"
        )));
    }
    for j in 0..16 {
        let byte = src[4 + j];
        dst[j] = f32::from(byte & 0x0F) * d + m;
        dst[j + 16] = f32::from((byte >> 4) & 0x0F) * d + m;
    }
    Ok(())
}

#[inline]
fn dequant_block_q5_0(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let d_bits = u16::from_le_bytes([src[0], src[1]]);
    let d = f16_to_f32(d_bits);
    if !d.is_finite() {
        return Err(CodegenError::Export(format!(
            "non-finite GGUF Q5_0 scale (bits=0x{d_bits:04X})"
        )));
    }
    let qh = u32::from_le_bytes([src[2], src[3], src[4], src[5]]);
    for j in 0..16 {
        let byte = src[6 + j];
        let xh_0 = ((qh >> j) & 1) << 4;
        let xh_1 = (qh >> (j + 12)) & 0x10;
        let q0 = (u32::from(byte & 0x0F) | xh_0) as i32 - 16;
        let q1 = (u32::from((byte >> 4) & 0x0F) | xh_1) as i32 - 16;
        dst[j] = (q0 as f32) * d;
        dst[j + 16] = (q1 as f32) * d;
    }
    Ok(())
}

#[inline]
fn dequant_block_q5_1(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let d_bits = u16::from_le_bytes([src[0], src[1]]);
    let m_bits = u16::from_le_bytes([src[2], src[3]]);
    let d = f16_to_f32(d_bits);
    let m = f16_to_f32(m_bits);
    if !d.is_finite() || !m.is_finite() {
        return Err(CodegenError::Export(format!(
            "non-finite GGUF Q5_1 scale/min (d=0x{d_bits:04X}, m=0x{m_bits:04X})"
        )));
    }
    let qh = u32::from_le_bytes([src[4], src[5], src[6], src[7]]);
    for j in 0..16 {
        let byte = src[8 + j];
        let xh_0 = ((qh >> j) & 1) << 4;
        let xh_1 = (qh >> (j + 12)) & 0x10;
        let q0 = (u32::from(byte & 0x0F) | xh_0) as f32;
        let q1 = (u32::from((byte >> 4) & 0x0F) | xh_1) as f32;
        dst[j] = q0 * d + m;
        dst[j + 16] = q1 * d + m;
    }
    Ok(())
}

#[inline]
fn dequant_block_q8_0(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let d_bits = u16::from_le_bytes([src[0], src[1]]);
    let d = f16_to_f32(d_bits);
    if !d.is_finite() {
        return Err(CodegenError::Export(format!(
            "non-finite GGUF Q8_0 scale (bits=0x{d_bits:04X})"
        )));
    }
    for j in 0..32 {
        dst[j] = f32::from(src[2 + j] as i8) * d;
    }
    Ok(())
}

#[inline]
fn dequant_block_q2_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let scales = &src[0..16];
    let qs = &src[16..80];
    let d_bits = u16::from_le_bytes([src[80], src[81]]);
    let dmin_bits = u16::from_le_bytes([src[82], src[83]]);
    let d = f16_to_f32(d_bits);
    let dmin = f16_to_f32(dmin_bits);
    if !d.is_finite() || !dmin.is_finite() {
        return Err(CodegenError::Export(format!(
            "non-finite GGUF Q2_K scale/dmin (d=0x{d_bits:04X}, dmin=0x{dmin_bits:04X})"
        )));
    }
    let mut is = 0usize;
    let mut out_idx = 0usize;
    for half in 0..2usize {
        let q = &qs[half * 32..half * 32 + 32];
        let mut shift = 0u32;
        for _j in 0..4 {
            let sc = scales[is];
            is += 1;
            let dl = d * f32::from(sc & 0x0F);
            let ml = dmin * f32::from(sc >> 4);
            for &qv in &q[..16] {
                dst[out_idx] = dl * f32::from((qv >> shift) & 3) - ml;
                out_idx += 1;
            }
            let sc = scales[is];
            is += 1;
            let dl = d * f32::from(sc & 0x0F);
            let ml = dmin * f32::from(sc >> 4);
            for &qv in &q[16..32] {
                dst[out_idx] = dl * f32::from((qv >> shift) & 3) - ml;
                out_idx += 1;
            }
            shift += 2;
        }
    }
    Ok(())
}

#[inline]
fn dequant_block_q3_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let hmask = &src[0..32];
    let qs = &src[32..96];
    let sc_raw = &src[96..108];
    let d_bits = u16::from_le_bytes([src[108], src[109]]);
    let d_all = f16_to_f32(d_bits);
    if !d_all.is_finite() {
        return Err(CodegenError::Export(format!(
            "non-finite GGUF Q3_K scale (d=0x{d_bits:04X})"
        )));
    }

    let a0 = u32::from_le_bytes([sc_raw[0], sc_raw[1], sc_raw[2], sc_raw[3]]);
    let a1 = u32::from_le_bytes([sc_raw[4], sc_raw[5], sc_raw[6], sc_raw[7]]);
    let a2 = u32::from_le_bytes([sc_raw[8], sc_raw[9], sc_raw[10], sc_raw[11]]);
    let aux = [
        (a0 & KMASK2) | ((a2 & KMASK1) << 4),
        (a1 & KMASK2) | (((a2 >> 2) & KMASK1) << 4),
        ((a0 >> 4) & KMASK2) | (((a2 >> 4) & KMASK1) << 4),
        ((a1 >> 4) & KMASK2) | (((a2 >> 6) & KMASK1) << 4),
    ];
    let mut scales_i8 = [0i8; 16];
    for (ci, &word) in aux.iter().enumerate() {
        let bytes = word.to_le_bytes();
        for k in 0..4 {
            scales_i8[ci * 4 + k] = bytes[k] as i8;
        }
    }

    let mut is = 0usize;
    let mut out_idx = 0usize;
    let mut m: u8 = 1;
    for half in 0..2usize {
        let q = &qs[half * 32..half * 32 + 32];
        let mut shift = 0u32;
        for _j in 0..4 {
            let dl = d_all * ((i32::from(scales_i8[is]) - 32) as f32);
            is += 1;
            for l in 0..16 {
                let q_low = i32::from((q[l] >> shift) & 3);
                let q_sub = if (hmask[l] & m) != 0 { 0 } else { 4 };
                dst[out_idx] = dl * ((q_low - q_sub) as f32);
                out_idx += 1;
            }
            let dl = d_all * ((i32::from(scales_i8[is]) - 32) as f32);
            is += 1;
            for l in 0..16 {
                let q_low = i32::from((q[l + 16] >> shift) & 3);
                let q_sub = if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                dst[out_idx] = dl * ((q_low - q_sub) as f32);
                out_idx += 1;
            }
            shift += 2;
            m = m.wrapping_shl(1);
        }
    }
    Ok(())
}

#[inline]
fn dequant_block_q4_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let d_bits = u16::from_le_bytes([src[0], src[1]]);
    let dmin_bits = u16::from_le_bytes([src[2], src[3]]);
    let d = f16_to_f32(d_bits);
    let dmin = f16_to_f32(dmin_bits);
    if !d.is_finite() || !dmin.is_finite() {
        return Err(CodegenError::Export(format!(
            "non-finite GGUF Q4_K scale/dmin (d=0x{d_bits:04X}, dmin=0x{dmin_bits:04X})"
        )));
    }
    let scales = &src[4..16];
    let qs = &src[16..144];
    let mut is = 0usize;
    let mut out_idx = 0usize;
    for chunk in 0..4usize {
        let q = &qs[chunk * 32..chunk * 32 + 32];
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let d1 = d * f32::from(sc1);
        let min1 = dmin * f32::from(m1);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d2 = d * f32::from(sc2);
        let min2 = dmin * f32::from(m2);
        for &qv in &q[..32] {
            dst[out_idx] = d1 * f32::from(qv & 0x0F) - min1;
            out_idx += 1;
        }
        for &qv in &q[..32] {
            dst[out_idx] = d2 * f32::from(qv >> 4) - min2;
            out_idx += 1;
        }
        is += 2;
    }
    Ok(())
}

#[inline]
fn dequant_block_q5_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let d_bits = u16::from_le_bytes([src[0], src[1]]);
    let dmin_bits = u16::from_le_bytes([src[2], src[3]]);
    let d = f16_to_f32(d_bits);
    let dmin = f16_to_f32(dmin_bits);
    if !d.is_finite() || !dmin.is_finite() {
        return Err(CodegenError::Export(format!(
            "non-finite GGUF Q5_K scale/dmin (d=0x{d_bits:04X}, dmin=0x{dmin_bits:04X})"
        )));
    }
    let scales = &src[4..16];
    let qh = &src[16..48];
    let qs = &src[48..176];
    let mut is = 0usize;
    let mut out_idx = 0usize;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    for chunk in 0..4usize {
        let ql = &qs[chunk * 32..chunk * 32 + 32];
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let d1 = d * f32::from(sc1);
        let min1 = dmin * f32::from(m1);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d2 = d * f32::from(sc2);
        let min2 = dmin * f32::from(m2);
        for l in 0..32 {
            let hi = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
            dst[out_idx] = d1 * f32::from((ql[l] & 0x0F) + hi) - min1;
            out_idx += 1;
        }
        for l in 0..32 {
            let hi = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
            dst[out_idx] = d2 * f32::from((ql[l] >> 4) + hi) - min2;
            out_idx += 1;
        }
        is += 2;
        u1 = u1.wrapping_shl(2);
        u2 = u2.wrapping_shl(2);
    }
    Ok(())
}

#[inline]
fn dequant_block_q6_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let ql = &src[0..128];
    let qh = &src[128..192];
    let scales = &src[192..208];
    let d_bits = u16::from_le_bytes([src[208], src[209]]);
    let d = f16_to_f32(d_bits);
    if !d.is_finite() {
        return Err(CodegenError::Export(format!(
            "non-finite GGUF Q6_K scale (d=0x{d_bits:04X})"
        )));
    }
    for n in [0usize, 128usize] {
        let ql_slice = &ql[n / 2..n / 2 + 64];
        let qh_slice = &qh[n / 4..n / 4 + 32];
        let sc_slice = &scales[n / 16..n / 16 + 8];
        for l in 0..32 {
            let is = l / 16;
            let q1 = i32::from((ql_slice[l] & 0x0F) | ((qh_slice[l] & 3) << 4)) - 32;
            let q2 = i32::from((ql_slice[l + 32] & 0x0F) | (((qh_slice[l] >> 2) & 3) << 4)) - 32;
            let q3 = i32::from((ql_slice[l] >> 4) | (((qh_slice[l] >> 4) & 3) << 4)) - 32;
            let q4 = i32::from((ql_slice[l + 32] >> 4) | (((qh_slice[l] >> 6) & 3) << 4)) - 32;
            dst[n + l] = d * f32::from(sc_slice[is] as i8) * (q1 as f32);
            dst[n + l + 32] = d * f32::from(sc_slice[is + 2] as i8) * (q2 as f32);
            dst[n + l + 64] = d * f32::from(sc_slice[is + 4] as i8) * (q3 as f32);
            dst[n + l + 96] = d * f32::from(sc_slice[is + 6] as i8) * (q4 as f32);
        }
    }
    Ok(())
}

fn dequant_blocks_parallel(
    raw_bytes: &[u8],
    out: &mut [f32],
    block_elems: usize,
    block_bytes: usize,
    dequant_one: fn(&[u8], &mut [f32]) -> Result<()>,
) -> Result<()> {
    let num_blocks = out.len() / block_elems;
    let n_threads = if num_blocks >= 256 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(num_blocks)
    } else {
        1
    };

    if n_threads <= 1 {
        for b in 0..num_blocks {
            dequant_one(
                &raw_bytes[b * block_bytes..(b + 1) * block_bytes],
                &mut out[b * block_elems..(b + 1) * block_elems],
            )?;
        }
        return Ok(());
    }

    let blocks_per_chunk = num_blocks.div_ceil(n_threads);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        let mut src_rem = raw_bytes;
        let mut dst_rem = out;
        while !dst_rem.is_empty() {
            let take_blocks = (dst_rem.len() / block_elems).min(blocks_per_chunk);
            let (src_chunk, src_rest) = src_rem.split_at(take_blocks * block_bytes);
            let (dst_chunk, dst_rest) = dst_rem.split_at_mut(take_blocks * block_elems);
            src_rem = src_rest;
            dst_rem = dst_rest;
            handles.push(scope.spawn(move || -> Result<()> {
                for b in 0..take_blocks {
                    dequant_one(
                        &src_chunk[b * block_bytes..(b + 1) * block_bytes],
                        &mut dst_chunk[b * block_elems..(b + 1) * block_elems],
                    )?;
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| CodegenError::Export("GGUF dequant worker thread panicked".into()))??;
        }
        Ok(())
    })
}

/// Dequantizes any supported GGUF `ggml_type` (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`,
/// `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) into host `Vec<f32>` using exact
/// `llama.cpp`-compatible formulas, parallelized across CPU threads for large tensors.
pub fn dequantize_ggml_tensor_to_f32(
    ggml_type: u32,
    raw_bytes: &[u8],
    numel: usize,
) -> Result<Vec<f32>> {
    let Some((block_elems, block_bytes)) = ggml_type_block_info(ggml_type) else {
        return Err(CodegenError::Export(format!(
            "unsupported GGUF ggml_type {ggml_type} for dequantization"
        )));
    };
    if !numel.is_multiple_of(block_elems) {
        return Err(CodegenError::Export(format!(
            "GGUF ggml_type {ggml_type} requires numel divisible by {block_elems}, got {numel}"
        )));
    }
    let expected_bytes = (numel / block_elems)
        .checked_mul(block_bytes)
        .ok_or_else(|| CodegenError::Export("GGUF tensor byte size overflow".into()))?;
    if raw_bytes.len() != expected_bytes {
        return Err(CodegenError::Export(format!(
            "GGUF ggml_type {ggml_type} byte length mismatch for numel={numel}: expected {expected_bytes}, got {}",
            raw_bytes.len()
        )));
    }

    match ggml_type {
        GGML_TYPE_F32 => {
            let vals = f32_slice_from_le_bytes(raw_bytes)?;
            for &v in &vals {
                if !v.is_finite() {
                    return Err(CodegenError::Export(format!(
                        "non-finite F32 weight value {v} in GGUF tensor"
                    )));
                }
            }
            Ok(vals)
        }
        GGML_TYPE_F16 => f16_le_bytes_to_f32_vec(raw_bytes),
        GGML_TYPE_BF16 => {
            let mut out = Vec::with_capacity(numel);
            for &chunk in raw_bytes.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                let v = f32::from_bits(u32::from(bits) << 16);
                if !v.is_finite() {
                    return Err(CodegenError::Export(format!(
                        "non-finite BF16 value (bits=0x{bits:04X}) in GGUF tensor"
                    )));
                }
                out.push(v);
            }
            Ok(out)
        }
        GGML_TYPE_Q4_0 => {
            let mut out = vec![0.0f32; numel];
            dequant_blocks_parallel(raw_bytes, &mut out, 32, 18, dequant_block_q4_0)?;
            Ok(out)
        }
        GGML_TYPE_Q4_1 => {
            let mut out = vec![0.0f32; numel];
            dequant_blocks_parallel(raw_bytes, &mut out, 32, 20, dequant_block_q4_1)?;
            Ok(out)
        }
        GGML_TYPE_Q5_0 => {
            let mut out = vec![0.0f32; numel];
            dequant_blocks_parallel(raw_bytes, &mut out, 32, 22, dequant_block_q5_0)?;
            Ok(out)
        }
        GGML_TYPE_Q5_1 => {
            let mut out = vec![0.0f32; numel];
            dequant_blocks_parallel(raw_bytes, &mut out, 32, 24, dequant_block_q5_1)?;
            Ok(out)
        }
        GGML_TYPE_Q8_0 => {
            let mut out = vec![0.0f32; numel];
            dequant_blocks_parallel(raw_bytes, &mut out, 32, 34, dequant_block_q8_0)?;
            Ok(out)
        }
        GGML_TYPE_Q2_K => {
            let mut out = vec![0.0f32; numel];
            dequant_blocks_parallel(raw_bytes, &mut out, 256, 84, dequant_block_q2_k)?;
            Ok(out)
        }
        GGML_TYPE_Q3_K => {
            let mut out = vec![0.0f32; numel];
            dequant_blocks_parallel(raw_bytes, &mut out, 256, 110, dequant_block_q3_k)?;
            Ok(out)
        }
        GGML_TYPE_Q4_K => {
            let mut out = vec![0.0f32; numel];
            dequant_blocks_parallel(raw_bytes, &mut out, 256, 144, dequant_block_q4_k)?;
            Ok(out)
        }
        GGML_TYPE_Q5_K => {
            let mut out = vec![0.0f32; numel];
            dequant_blocks_parallel(raw_bytes, &mut out, 256, 176, dequant_block_q5_k)?;
            Ok(out)
        }
        GGML_TYPE_Q6_K => {
            let mut out = vec![0.0f32; numel];
            dequant_blocks_parallel(raw_bytes, &mut out, 256, 210, dequant_block_q6_k)?;
            Ok(out)
        }
        _ => unreachable!(),
    }
}

/// Multithreaded host Q4 quantization matching [`quantize_q4_host`] bit-for-bit.
fn quantize_q4_host_parallel(values: &[f32], group_size: usize) -> Result<Vec<u8>> {
    if values.len() < 65_536 || !values.len().is_multiple_of(group_size) {
        return quantize_q4_host(values, group_size);
    }
    let layout = q4_layout(values.len(), group_size)?;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(layout.num_blocks);
    if n_threads <= 1 {
        return quantize_q4_host(values, group_size);
    }

    let mut buf = vec![0u8; layout.total_bytes];
    let bytes_per_block = group_size / 2;
    let blocks_per_chunk = layout.num_blocks.div_ceil(n_threads);
    let (nib_part, rest_part) = buf.split_at_mut(layout.scales_offset);
    let scales_part = &mut rest_part[..layout.scales_bytes];

    std::thread::scope(|scope| {
        let mut v_rem = values;
        let mut nib_rem = &mut nib_part[..layout.nibble_bytes];
        let mut sc_rem = scales_part;
        let mut handles = Vec::with_capacity(n_threads);

        while !v_rem.is_empty() {
            let take_blocks = (v_rem.len() / group_size).min(blocks_per_chunk);
            let (v_chunk, v_rest) = v_rem.split_at(take_blocks * group_size);
            let (nib_chunk, nib_rest) = nib_rem.split_at_mut(take_blocks * bytes_per_block);
            let (sc_chunk, sc_rest) = sc_rem.split_at_mut(take_blocks * 4);
            v_rem = v_rest;
            nib_rem = nib_rest;
            sc_rem = sc_rest;

            handles.push(scope.spawn(move || {
                for b in 0..take_blocks {
                    let blk = &v_chunk[b * group_size..(b + 1) * group_size];
                    let mut max_abs = 0.0f32;
                    for &v in blk {
                        max_abs = max_abs.max(v.abs());
                    }
                    let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
                    let inv_s = if scale == 0.0 { 0.0 } else { 1.0 / scale };
                    sc_chunk[b * 4..b * 4 + 4].copy_from_slice(&scale.to_le_bytes());
                    let dst_nib = &mut nib_chunk[b * bytes_per_block..(b + 1) * bytes_per_block];
                    for (k, dst_byte) in dst_nib.iter_mut().enumerate() {
                        let q0 = if scale == 0.0 {
                            8u8
                        } else {
                            ((blk[2 * k] * inv_s).round().clamp(-8.0, 7.0) as i32 + 8) as u8
                        };
                        let q1 = if scale == 0.0 {
                            8u8
                        } else {
                            ((blk[2 * k + 1] * inv_s).round().clamp(-8.0, 7.0) as i32 + 8) as u8
                        };
                        *dst_byte = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                    }
                }
            }));
        }

        for h in handles {
            let _ = h.join();
        }
    });

    Ok(buf)
}

fn read_gguf_tensor_raw(
    file: &mut File,
    info: &GgufFileInfo,
    tensor: &GgufTensorInfo,
) -> Result<Vec<u8>> {
    let byte_size = ggml_type_storage_bytes(tensor.ggml_type, &tensor.dimensions)?
        .ok_or_else(|| {
            CodegenError::Export(format!(
                "unsupported GGUF ggml_type {} for tensor '{}'",
                tensor.ggml_type, tensor.name
            ))
        })? as usize;
    let abs_off = info
        .tensor_data_offset
        .checked_add(tensor.offset)
        .ok_or_else(|| CodegenError::Export("GGUF tensor offset overflow".into()))?;
    file.seek(SeekFrom::Start(abs_off))?;
    let mut buf = vec![0u8; byte_size];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

fn validate_gguf_tensor_payload(
    file: &mut File,
    info: &GgufFileInfo,
    tensor: &GgufTensorInfo,
) -> Result<()> {
    let numel = tensor.numel()? as usize;
    let raw = read_gguf_tensor_raw(file, info, tensor)?;
    let check_f16_at = |off: usize, blk: usize, label: &str| -> Result<()> {
        let bits = u16::from_le_bytes([raw[off], raw[off + 1]]);
        if !f16_to_f32(bits).is_finite() {
            return Err(CodegenError::Export(format!(
                "GGUF tensor '{}' contains non-finite {label} at block {blk} (0x{bits:04X})",
                tensor.name
            )));
        }
        Ok(())
    };
    match tensor.ggml_type {
        GGML_TYPE_F32 => {
            for &chunk in raw.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                if !v.is_finite() {
                    return Err(CodegenError::Export(format!(
                        "GGUF tensor '{}' contains non-finite F32 value {v}",
                        tensor.name
                    )));
                }
            }
        }
        GGML_TYPE_F16 => {
            for &chunk in raw.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                if !f16_to_f32(bits).is_finite() {
                    return Err(CodegenError::Export(format!(
                        "GGUF tensor '{}' contains non-finite F16 value 0x{bits:04X}",
                        tensor.name
                    )));
                }
            }
        }
        GGML_TYPE_BF16 => {
            for &chunk in raw.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                if !f32::from_bits(u32::from(bits) << 16).is_finite() {
                    return Err(CodegenError::Export(format!(
                        "GGUF tensor '{}' contains non-finite BF16 value 0x{bits:04X}",
                        tensor.name
                    )));
                }
            }
        }
        GGML_TYPE_Q4_0 => {
            for b in 0..(numel / 32) {
                check_f16_at(b * 18, b, "Q4_0 scale")?;
            }
        }
        GGML_TYPE_Q4_1 => {
            for b in 0..(numel / 32) {
                check_f16_at(b * 20, b, "Q4_1 scale")?;
                check_f16_at(b * 20 + 2, b, "Q4_1 min")?;
            }
        }
        GGML_TYPE_Q5_0 => {
            for b in 0..(numel / 32) {
                check_f16_at(b * 22, b, "Q5_0 scale")?;
            }
        }
        GGML_TYPE_Q5_1 => {
            for b in 0..(numel / 32) {
                check_f16_at(b * 24, b, "Q5_1 scale")?;
                check_f16_at(b * 24 + 2, b, "Q5_1 min")?;
            }
        }
        GGML_TYPE_Q8_0 => {
            for b in 0..(numel / 32) {
                check_f16_at(b * 34, b, "Q8_0 scale")?;
            }
        }
        GGML_TYPE_Q2_K => {
            for b in 0..(numel / 256) {
                check_f16_at(b * 84 + 80, b, "Q2_K scale")?;
                check_f16_at(b * 84 + 82, b, "Q2_K dmin")?;
            }
        }
        GGML_TYPE_Q3_K => {
            for b in 0..(numel / 256) {
                check_f16_at(b * 110 + 108, b, "Q3_K scale")?;
            }
        }
        GGML_TYPE_Q4_K => {
            for b in 0..(numel / 256) {
                check_f16_at(b * 144, b, "Q4_K scale")?;
                check_f16_at(b * 144 + 2, b, "Q4_K dmin")?;
            }
        }
        GGML_TYPE_Q5_K => {
            for b in 0..(numel / 256) {
                check_f16_at(b * 176, b, "Q5_K scale")?;
                check_f16_at(b * 176 + 2, b, "Q5_K dmin")?;
            }
        }
        GGML_TYPE_Q6_K => {
            for b in 0..(numel / 256) {
                check_f16_at(b * 210 + 208, b, "Q6_K scale")?;
            }
        }
        other => {
            return Err(CodegenError::Export(format!(
                "unsupported GGUF ggml_type {other} for tensor '{}'",
                tensor.name
            )));
        }
    }
    Ok(())
}

// ============================================================================
// Transformer4BitEngine GGUF v3 Export & Import
// ============================================================================

struct ExpectedGgufTensor {
    name: String,
    ne: Vec<u64>,
}

fn expected_llama_gguf_tensors(cfg: &Transformer4BitConfig) -> Vec<ExpectedGgufTensor> {
    let d = cfg.d_model as u64;
    let d_q = cfg.d_q() as u64;
    let d_kv = cfg.d_kv() as u64;
    let hd = cfg.head_dim as u64;
    let f = cfg.d_ffn as u64;
    let v = cfg.vocab_size as u64;

    let per_layer = if cfg.qk_norm { 11 } else { 9 };
    let mut out = Vec::with_capacity(3 + per_layer * cfg.n_layers);
    out.push(ExpectedGgufTensor {
        name: "token_embd.weight".into(),
        ne: vec![d, v],
    });
    for i in 0..cfg.n_layers {
        out.push(ExpectedGgufTensor {
            name: format!("blk.{i}.attn_norm.weight"),
            ne: vec![d],
        });
        out.push(ExpectedGgufTensor {
            name: format!("blk.{i}.attn_q.weight"),
            ne: vec![d, d_q],
        });
        out.push(ExpectedGgufTensor {
            name: format!("blk.{i}.attn_k.weight"),
            ne: vec![d, d_kv],
        });
        out.push(ExpectedGgufTensor {
            name: format!("blk.{i}.attn_v.weight"),
            ne: vec![d, d_kv],
        });
        if cfg.qk_norm {
            out.push(ExpectedGgufTensor {
                name: format!("blk.{i}.attn_q_norm.weight"),
                ne: vec![hd],
            });
            out.push(ExpectedGgufTensor {
                name: format!("blk.{i}.attn_k_norm.weight"),
                ne: vec![hd],
            });
        }
        out.push(ExpectedGgufTensor {
            name: format!("blk.{i}.attn_output.weight"),
            ne: vec![d_q, d],
        });
        out.push(ExpectedGgufTensor {
            name: format!("blk.{i}.ffn_norm.weight"),
            ne: vec![d],
        });
        out.push(ExpectedGgufTensor {
            name: format!("blk.{i}.ffn_gate.weight"),
            ne: vec![d, f],
        });
        out.push(ExpectedGgufTensor {
            name: format!("blk.{i}.ffn_up.weight"),
            ne: vec![d, f],
        });
        out.push(ExpectedGgufTensor {
            name: format!("blk.{i}.ffn_down.weight"),
            ne: vec![f, d],
        });
    }
    out.push(ExpectedGgufTensor {
        name: "output_norm.weight".into(),
        ne: vec![d],
    });
    if !cfg.tie_embeddings {
        out.push(ExpectedGgufTensor {
            name: "output.weight".into(),
            ne: vec![d, v],
        });
    }
    out
}

fn validate_gguf_arch_metadata(info: &GgufFileInfo, cfg: &Transformer4BitConfig) -> Result<String> {
    let arch = info
        .get_metadata("general.architecture")
        .and_then(GgufMetadataValue::as_str)
        .ok_or_else(|| {
            CodegenError::Export("GGUF file missing required 'general.architecture' metadata".into())
        })?;
    if !matches!(arch, "llama" | "smollm3" | "qwen2" | "qwen3") {
        return Err(CodegenError::Export(format!(
            "unsupported GGUF architecture '{arch}' (supported: 'llama', 'smollm3', 'qwen2', 'qwen3')"
        )));
    }
    if cfg.no_rope_layer_interval.is_some() && arch != "smollm3" {
        return Err(CodegenError::Export(format!(
            "GGUF architecture '{arch}' incompatible with no_rope_layer_interval={:?} (expected 'smollm3')",
            cfg.no_rope_layer_interval
        )));
    }
    if cfg.no_rope_layer_interval.is_none() && arch == "smollm3" {
        return Err(CodegenError::Export(
            "GGUF architecture 'smollm3' requires engine no_rope_layer_interval to be Some(_)"
                .into(),
        ));
    }

    let check_u32 = |suffix: &str, expected: usize, required: bool| -> Result<()> {
        let key = format!("{arch}.{suffix}");
        match info.get_metadata(&key) {
            Some(v) => {
                let got = v.as_u32().ok_or_else(|| {
                    CodegenError::Export(format!("GGUF metadata '{key}' is not an integer"))
                })? as usize;
                if got != expected {
                    return Err(CodegenError::Export(format!(
                        "GGUF architecture mismatch for '{key}': file has {got}, engine expects {expected}"
                    )));
                }
                Ok(())
            }
            None if required => Err(CodegenError::Export(format!(
                "GGUF file missing required metadata key '{key}'"
            ))),
            None => Ok(()),
        }
    };

    check_u32("embedding_length", cfg.d_model, true)?;
    check_u32("block_count", cfg.n_layers, true)?;
    check_u32("feed_forward_length", cfg.d_ffn, true)?;
    check_u32("attention.head_count", cfg.n_heads, true)?;
    // Older Llama GGUFs may omit head_count_kv when equal to head_count (MHA).
    let kv_key = format!("{arch}.attention.head_count_kv");
    match info.get_metadata(&kv_key) {
        Some(_) => check_u32("attention.head_count_kv", cfg.n_kv_heads, true)?,
        None => {
            if cfg.n_kv_heads != cfg.n_heads {
                return Err(CodegenError::Export(format!(
                    "GGUF architecture mismatch: file omits '{kv_key}' (implies MHA={}), engine expects n_kv_heads={}",
                    cfg.n_heads, cfg.n_kv_heads
                )));
            }
        }
    }
    check_u32("attention.key_length", cfg.head_dim, false)?;
    check_u32("attention.value_length", cfg.head_dim, false)?;
    check_u32("rope.dimension_count", cfg.head_dim, false)?;
    check_u32("vocab_size", cfg.vocab_size, false)?;

    Ok(arch.to_string())
}

impl Transformer4BitEngine {
    /// Exports all model weights in spec-compliant GGUF v3 format (`llama` architecture,
    /// Ollama / `llama.cpp` ready), streaming tensor-by-tensor through ephemeral host RAM and
    /// atomically renaming into `path`.
    pub fn export_gguf(
        &self,
        path: impl AsRef<Path>,
        opts: &GgufExportOptions,
        stream: &GpuStream,
    ) -> Result<GgufFileInfo> {
        let cfg = self.config();
        if opts.alignment < GGUF_DEFAULT_ALIGNMENT || !opts.alignment.is_power_of_two() {
            return Err(CodegenError::Export(format!(
                "GGUF alignment must be a power of two >= {GGUF_DEFAULT_ALIGNMENT}, got {}",
                opts.alignment
            )));
        }
        if let Some(ref tok) = opts.tokenizer {
            tok.validate(cfg.vocab_size)?;
        }

        let embd_dt = opts.effective_embd_dtype();
        let weight_dt = opts.weight_dtype;
        let output_dt = opts.effective_output_dtype();

        let file_type = if embd_dt == GgufExportDType::F32
            && weight_dt == GgufExportDType::F32
            && (cfg.tie_embeddings || output_dt == GgufExportDType::F32)
        {
            0u32
        } else {
            weight_dt.to_file_type()
        };

        let arch_str = if cfg.qk_norm {
            "qwen3"
        } else if cfg.no_rope_layer_interval.is_some() {
            "smollm3"
        } else {
            "llama"
        };
        let export_neox = arch_str == "qwen3";
        let model_name = opts.model_name.clone().unwrap_or_else(|| {
            format!("xla1080-{arch_str}-{}L-{}D", cfg.n_layers, cfg.d_model)
        });
        let context_length = opts.context_length.unwrap_or(cfg.seq_len as u32);

        // 1. Build metadata KV table
        let mut metadata: Vec<(String, GgufMetadataValue)> = vec![
            (
                "general.architecture".into(),
                GgufMetadataValue::String(arch_str.into()),
            ),
            ("general.name".into(), GgufMetadataValue::String(model_name)),
            (
                "general.file_type".into(),
                GgufMetadataValue::UInt32(file_type),
            ),
            (
                "general.alignment".into(),
                GgufMetadataValue::UInt32(opts.alignment),
            ),
            (
                "general.quantization_version".into(),
                GgufMetadataValue::UInt32(GGUF_QUANTIZATION_VERSION),
            ),
            (
                format!("{arch_str}.context_length"),
                GgufMetadataValue::UInt32(context_length),
            ),
            (
                format!("{arch_str}.embedding_length"),
                GgufMetadataValue::UInt32(cfg.d_model as u32),
            ),
            (
                format!("{arch_str}.block_count"),
                GgufMetadataValue::UInt32(cfg.n_layers as u32),
            ),
            (
                format!("{arch_str}.feed_forward_length"),
                GgufMetadataValue::UInt32(cfg.d_ffn as u32),
            ),
            (
                format!("{arch_str}.attention.head_count"),
                GgufMetadataValue::UInt32(cfg.n_heads as u32),
            ),
            (
                format!("{arch_str}.attention.head_count_kv"),
                GgufMetadataValue::UInt32(cfg.n_kv_heads as u32),
            ),
            (
                format!("{arch_str}.attention.layer_norm_rms_epsilon"),
                GgufMetadataValue::Float32(cfg.rms_eps),
            ),
            (
                format!("{arch_str}.rope.freq_base"),
                GgufMetadataValue::Float32(cfg.rope_theta),
            ),
            (
                format!("{arch_str}.rope.dimension_count"),
                GgufMetadataValue::UInt32(cfg.head_dim as u32),
            ),
            (
                format!("{arch_str}.vocab_size"),
                GgufMetadataValue::UInt32(cfg.vocab_size as u32),
            ),
        ];
        if let Some(step) = cfg.no_rope_layer_interval {
            metadata.push((
                format!("{arch_str}.rope.no_rope_layer_step"),
                GgufMetadataValue::UInt32(step as u32),
            ));
        }
        if arch_str == "qwen3" {
            metadata.push((
                format!("{arch_str}.attention.key_length"),
                GgufMetadataValue::UInt32(cfg.head_dim as u32),
            ));
            metadata.push((
                format!("{arch_str}.attention.value_length"),
                GgufMetadataValue::UInt32(cfg.head_dim as u32),
            ));
        }
        if let Some(ref tok) = opts.tokenizer {
            tok.push_kvs(&mut metadata);
        }

        // 2. Plan tensor directory with exact GGUF offsets upfront
        let align_u64 = u64::from(opts.alignment);
        let expected = expected_llama_gguf_tensors(&cfg);
        let mut tensors: Vec<GgufTensorInfo> = Vec::with_capacity(expected.len());
        let mut rel_offset = 0u64;

        for exp in expected {
            let dt = if exp.name == "token_embd.weight" {
                embd_dt
            } else if exp.name == "output.weight" {
                output_dt
            } else if exp.name.ends_with("_norm.weight") {
                GgufExportDType::F32
            } else {
                weight_dt
            };
            let byte_size = dt.storage_bytes(&exp.ne)?;
            rel_offset = align_up_gguf(rel_offset, align_u64)?;
            tensors.push(GgufTensorInfo {
                name: exp.name,
                dimensions: exp.ne,
                ggml_type: dt.to_ggml_type(),
                offset: rel_offset,
                byte_size: Some(byte_size),
            });
            rel_offset = rel_offset
                .checked_add(byte_size)
                .ok_or_else(|| CodegenError::Export("GGUF total payload size overflow".into()))?;
        }

        // 3. Serialize header + metadata + tensor infos into memory to know exact header length
        let mut header_buf = Vec::with_capacity(4096 + tensors.len() * 64);
        header_buf.extend_from_slice(&GGUF_MAGIC);
        header_buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        header_buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        header_buf.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
        for (k, v) in &metadata {
            write_gguf_string(&mut header_buf, k)?;
            header_buf.extend_from_slice(&v.value_type_tag().to_le_bytes());
            write_gguf_value_payload(&mut header_buf, v)?;
        }
        for t in &tensors {
            write_gguf_string(&mut header_buf, &t.name)?;
            header_buf.extend_from_slice(&(t.dimensions.len() as u32).to_le_bytes());
            for &dim in &t.dimensions {
                header_buf.extend_from_slice(&dim.to_le_bytes());
            }
            header_buf.extend_from_slice(&t.ggml_type.to_le_bytes());
            header_buf.extend_from_slice(&t.offset.to_le_bytes());
        }

        let tensor_data_offset = align_up_gguf(header_buf.len() as u64, align_u64)?;

        // 4. Atomic temp file write, streaming one tensor (or fused tensor) at a time
        let target_path = path.as_ref();
        if let Some(parent) = target_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp_path = atomic_temp_path(target_path);

        let write_result = (|| -> Result<u64> {
            let file = File::create(&tmp_path)?;
            let mut writer = BufWriter::with_capacity(256 * 1024, file);
            let zero_chunk = [0u8; 4096];

            let write_zeros = |w: &mut BufWriter<File>, mut n: u64| -> Result<()> {
                while n > 0 {
                    let take = (n as usize).min(zero_chunk.len());
                    w.write_all(&zero_chunk[..take])?;
                    n -= take as u64;
                }
                Ok(())
            };

            writer.write_all(&header_buf)?;
            let mut file_pos = header_buf.len() as u64;
            if tensor_data_offset > file_pos {
                write_zeros(&mut writer, tensor_data_offset - file_pos)?;
                file_pos = tensor_data_offset;
            }

            // Single reusable host staging buffer sized to the largest weight tensor on GPU
            let max_gpu_weight_bytes = self
                .weight_descriptors()
                .iter()
                .map(|d| d.byte_size)
                .max()
                .unwrap_or(0);
            let mut gpu_buf = vec![0u8; max_gpu_weight_bytes];

            let mut tensor_idx = 0usize;
            let mut write_next_tensor =
                |w: &mut BufWriter<File>, payload: &[u8]| -> Result<()> {
                    let entry = &tensors[tensor_idx];
                    let expected_len = entry.byte_size.unwrap() as usize;
                    if payload.len() != expected_len {
                        return Err(CodegenError::Export(format!(
                            "internal GGUF size mismatch for '{}': expected {expected_len}, got {}",
                            entry.name,
                            payload.len()
                        )));
                    }
                    let target_pos = tensor_data_offset + entry.offset;
                    if target_pos > file_pos {
                        write_zeros(w, target_pos - file_pos)?;
                        file_pos = target_pos;
                    }
                    debug_assert_eq!(file_pos, target_pos);
                    w.write_all(payload)?;
                    file_pos += payload.len() as u64;
                    tensor_idx += 1;
                    Ok(())
                };

            let d = cfg.d_model;
            let d_q = cfg.d_q();
            let d_kv = cfg.d_kv();
            let d_qkv = cfg.d_qkv();
            let f = cfg.d_ffn;
            let v = cfg.vocab_size;
            let gs = cfg.q4_group_size;

            // token_embd.weight ([V, D]: Q4Block when q4_embeddings/tie_embeddings, else F32)
            {
                let src_name = if cfg.tie_embeddings { "w_lm" } else { "w_emb" };
                let desc = self.weight_descriptor(src_name).unwrap();
                let raw = &mut gpu_buf[..desc.byte_size];
                self.download_weight_into(src_name, raw, stream)?;
                let payload = if cfg.q4_embeddings || cfg.tie_embeddings {
                    convert_q4_bytes_to_gguf(raw, v * d, gs, embd_dt)?
                } else {
                    convert_f32_bytes_to_gguf(raw, embd_dt)?
                };
                write_next_tensor(&mut writer, &payload)?;
            }

            // Per-layer weights
            for i in 0..cfg.n_layers {
                // blk.{i}.attn_norm.weight (F32)
                {
                    let name = format!("layers.{i}.gamma1");
                    let desc = self.weight_descriptor(&name).unwrap();
                    let raw = &mut gpu_buf[..desc.byte_size];
                    self.download_weight_into(&name, raw, stream)?;
                    write_next_tensor(&mut writer, raw)?;
                }

                // Download fused w_qkv once and stream Q, K, V
                {
                    let name = format!("layers.{i}.w_qkv");
                    let desc = self.weight_descriptor(&name).unwrap();
                    let raw = &mut gpu_buf[..desc.byte_size];
                    self.download_weight_into(&name, raw, stream)?;

                    let q_numel = d_q * d;
                    let kv_numel = d_kv * d;
                    let total_qkv = d_qkv * d;

                    let q_q4 = slice_q4_block_bytes(raw, total_qkv, gs, 0, q_numel)?;
                    let q_payload = if export_neox {
                        let q_f32 = dequantize_q4_host(&q_q4, q_numel, gs)?;
                        let q_neox =
                            permute_rope_interleaved_to_hf(&q_f32, cfg.n_heads, cfg.head_dim, d)?;
                        convert_f32_bytes_to_gguf(&f32_slice_to_le_bytes(&q_neox), weight_dt)?
                    } else {
                        convert_q4_bytes_to_gguf(&q_q4, q_numel, gs, weight_dt)?
                    };
                    write_next_tensor(&mut writer, &q_payload)?;

                    let k_q4 = slice_q4_block_bytes(raw, total_qkv, gs, q_numel, kv_numel)?;
                    let k_payload = if export_neox {
                        let k_f32 = dequantize_q4_host(&k_q4, kv_numel, gs)?;
                        let k_neox = permute_rope_interleaved_to_hf(
                            &k_f32,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            d,
                        )?;
                        convert_f32_bytes_to_gguf(&f32_slice_to_le_bytes(&k_neox), weight_dt)?
                    } else {
                        convert_q4_bytes_to_gguf(&k_q4, kv_numel, gs, weight_dt)?
                    };
                    write_next_tensor(&mut writer, &k_payload)?;

                    let v_q4 =
                        slice_q4_block_bytes(raw, total_qkv, gs, q_numel + kv_numel, kv_numel)?;
                    let v_payload = convert_q4_bytes_to_gguf(&v_q4, kv_numel, gs, weight_dt)?;
                    write_next_tensor(&mut writer, &v_payload)?;
                }

                // Optional Qwen3 blk.{i}.attn_q_norm.weight & attn_k_norm.weight (F32)
                if cfg.qk_norm {
                    for local_field in ["q_norm", "k_norm"] {
                        let name = format!("layers.{i}.{local_field}");
                        let desc = self.weight_descriptor(&name).unwrap();
                        let raw = &mut gpu_buf[..desc.byte_size];
                        self.download_weight_into(&name, raw, stream)?;
                        if export_neox {
                            let vals = f32_slice_from_le_bytes(raw)?;
                            let neox = permute_rope_interleaved_to_hf(&vals, 1, cfg.head_dim, 1)?;
                            write_next_tensor(&mut writer, &f32_slice_to_le_bytes(&neox))?;
                        } else {
                            write_next_tensor(&mut writer, raw)?;
                        }
                    }
                }

                // blk.{i}.attn_output.weight ([D, D_q])
                {
                    let name = format!("layers.{i}.w_o");
                    let desc = self.weight_descriptor(&name).unwrap();
                    let raw = &mut gpu_buf[..desc.byte_size];
                    self.download_weight_into(&name, raw, stream)?;
                    let payload = convert_q4_bytes_to_gguf(raw, d * d_q, gs, weight_dt)?;
                    write_next_tensor(&mut writer, &payload)?;
                }

                // blk.{i}.ffn_norm.weight (F32)
                {
                    let name = format!("layers.{i}.gamma2");
                    let desc = self.weight_descriptor(&name).unwrap();
                    let raw = &mut gpu_buf[..desc.byte_size];
                    self.download_weight_into(&name, raw, stream)?;
                    write_next_tensor(&mut writer, raw)?;
                }

                // Download fused w_gate_up once and stream gate, up
                {
                    let name = format!("layers.{i}.w_gate_up");
                    let desc = self.weight_descriptor(&name).unwrap();
                    let raw = &mut gpu_buf[..desc.byte_size];
                    self.download_weight_into(&name, raw, stream)?;

                    let part_numel = f * d;
                    let total_gu = 2 * part_numel;

                    let gate_q4 = slice_q4_block_bytes(raw, total_gu, gs, 0, part_numel)?;
                    let gate_payload =
                        convert_q4_bytes_to_gguf(&gate_q4, part_numel, gs, weight_dt)?;
                    write_next_tensor(&mut writer, &gate_payload)?;

                    let up_q4 = slice_q4_block_bytes(raw, total_gu, gs, part_numel, part_numel)?;
                    let up_payload = convert_q4_bytes_to_gguf(&up_q4, part_numel, gs, weight_dt)?;
                    write_next_tensor(&mut writer, &up_payload)?;
                }

                // blk.{i}.ffn_down.weight
                {
                    let name = format!("layers.{i}.w_down");
                    let desc = self.weight_descriptor(&name).unwrap();
                    let raw = &mut gpu_buf[..desc.byte_size];
                    self.download_weight_into(&name, raw, stream)?;
                    let payload = convert_q4_bytes_to_gguf(raw, d * f, gs, weight_dt)?;
                    write_next_tensor(&mut writer, &payload)?;
                }
            }

            // output_norm.weight (F32)
            {
                let desc = self.weight_descriptor("gamma_final").unwrap();
                let raw = &mut gpu_buf[..desc.byte_size];
                self.download_weight_into("gamma_final", raw, stream)?;
                write_next_tensor(&mut writer, raw)?;
            }

            // output.weight ([V, D], stored as Q4Block on GPU; omitted when tie_embeddings == true)
            if !cfg.tie_embeddings {
                let desc = self.weight_descriptor("w_lm").unwrap();
                let raw = &mut gpu_buf[..desc.byte_size];
                self.download_weight_into("w_lm", raw, stream)?;
                let payload = convert_q4_bytes_to_gguf(raw, v * d, gs, output_dt)?;
                write_next_tensor(&mut writer, &payload)?;
            }

            debug_assert_eq!(tensor_idx, tensors.len());

            // Pad end of file to alignment boundary (standard GGUF convention)
            let aligned_eof = align_up_gguf(file_pos, align_u64)?;
            if aligned_eof > file_pos {
                write_zeros(&mut writer, aligned_eof - file_pos)?;
                file_pos = aligned_eof;
            }

            writer.flush()?;
            let file = writer.into_inner().map_err(|e| e.into_error())?;
            file.sync_all()?;
            Ok(file_pos)
        })();

        match write_result {
            Ok(file_size) => {
                if let Err(e) = fs::rename(&tmp_path, target_path) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(CodegenError::Io(e));
                }
                Ok(GgufFileInfo {
                    version: GGUF_VERSION,
                    alignment: opts.alignment,
                    tensor_data_offset,
                    file_size,
                    metadata,
                    tensors,
                })
            }
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                Err(err)
            }
        }
    }

    /// Validates and imports weights from a GGUF v3 file (`Q4_0`, `F16`, or `F32`) into this
    /// engine, fusing `attn_q/k/v -> w_qkv` and `ffn_gate/up -> w_gate_up`, converting to
    /// canonical planar `Q4Block`, and zeroing optimizer states (and persistent grads if present).
    ///
    /// **Atomicity guarantee:** Header, architecture metadata, tensor shapes/dtypes, and every
    /// required tensor's payload integrity (finiteness & bounds) are verified **before** mutating
    /// any live GPU VRAM.
    pub fn import_gguf(
        &mut self,
        path: impl AsRef<Path>,
        stream: &GpuStream,
    ) -> Result<GgufFileInfo> {
        let mut file = File::open(path.as_ref())?;
        let file_len = file.metadata()?.len();
        let info = read_gguf_info_from_file(&mut file, file_len)?;

        let cfg = self.config();

        // 1. Validate architecture metadata
        let arch = validate_gguf_arch_metadata(&info, &cfg)?;
        let is_neox_rope = arch == "qwen2" || arch == "qwen3";

        // 2. Validate every required tensor exists with exact GGUF shape and supported import dtype
        let expected = expected_llama_gguf_tensors(&cfg);
        let tensor_map: HashMap<&str, &GgufTensorInfo> =
            info.tensors.iter().map(|t| (t.name.as_str(), t)).collect();

        for exp in &expected {
            let t = tensor_map.get(exp.name.as_str()).ok_or_else(|| {
                CodegenError::Export(format!("GGUF file missing required tensor '{}'", exp.name))
            })?;
            if t.dimensions != exp.ne {
                return Err(CodegenError::Export(format!(
                    "GGUF tensor '{}' shape mismatch: file has {:?}, engine expects {:?}",
                    exp.name, t.dimensions, exp.ne
                )));
            }
            if ggml_type_storage_bytes(t.ggml_type, &t.dimensions)?.is_none() {
                return Err(CodegenError::Export(format!(
                    "unsupported GGUF ggml_type {} for tensor '{}'",
                    t.ggml_type, t.name
                )));
            }
        }

        // 3. Pre-validate every required tensor's payload BEFORE touching live GPU VRAM
        for exp in &expected {
            let t = tensor_map[exp.name.as_str()];
            validate_gguf_tensor_payload(&mut file, &info, t)?;
        }

        // 4. Streaming upload pass
        let d = cfg.d_model;
        let d_q = cfg.d_q();
        let d_kv = cfg.d_kv();
        let hd = cfg.head_dim;
        let f = cfg.d_ffn;
        let v = cfg.vocab_size;
        let gs = cfg.q4_group_size;

        let load_f32_vec = |file: &mut File, name: &str, numel: usize| -> Result<Vec<f32>> {
            let t = tensor_map[name];
            let raw = read_gguf_tensor_raw(file, &info, t)?;
            dequantize_ggml_tensor_to_f32(t.ggml_type, &raw, numel)
        };

        let load_f32_bytes = |file: &mut File, name: &str, numel: usize| -> Result<Vec<u8>> {
            let t = tensor_map[name];
            let raw = read_gguf_tensor_raw(file, &info, t)?;
            if t.ggml_type == GGML_TYPE_F32 {
                Ok(raw)
            } else {
                let vals = dequantize_ggml_tensor_to_f32(t.ggml_type, &raw, numel)?;
                Ok(f32_slice_to_le_bytes(&vals))
            }
        };

        let load_q4_bytes = |file: &mut File, name: &str, numel: usize| -> Result<Vec<u8>> {
            let t = tensor_map[name];
            let raw = read_gguf_tensor_raw(file, &info, t)?;
            if t.ggml_type == GGML_TYPE_Q4_0 {
                repack_gguf_q4_0_to_q4(&raw, numel, gs)
            } else {
                let vals = dequantize_ggml_tensor_to_f32(t.ggml_type, &raw, numel)?;
                quantize_q4_host_parallel(&vals, gs)
            }
        };

        // token_embd.weight -> w_lm (tied Q4Block), w_emb (Q4Block when q4_embeddings), or w_emb (F32)
        {
            if cfg.tie_embeddings {
                let bytes = load_q4_bytes(&mut file, "token_embd.weight", v * d)?;
                self.upload_weight_bytes("w_lm", &bytes, stream)?;
            } else if cfg.q4_embeddings {
                let bytes = load_q4_bytes(&mut file, "token_embd.weight", v * d)?;
                self.upload_weight_bytes("w_emb", &bytes, stream)?;
            } else {
                let bytes = load_f32_bytes(&mut file, "token_embd.weight", v * d)?;
                self.upload_weight_bytes("w_emb", &bytes, stream)?;
            }
        }

        // Per-layer tensors
        for i in 0..cfg.n_layers {
            // attn_norm -> gamma1 (F32)
            {
                let g1 = load_f32_bytes(&mut file, &format!("blk.{i}.attn_norm.weight"), d)?;
                self.upload_weight_bytes(&format!("layers.{i}.gamma1"), &g1, stream)?;
            }

            // attn_q + attn_k + attn_v -> fused w_qkv (Q4Block)
            {
                let q_numel = d_q * d;
                let kv_numel = d_kv * d;
                let q_q4 = if is_neox_rope {
                    let q_vals = load_f32_vec(&mut file, &format!("blk.{i}.attn_q.weight"), q_numel)?;
                    let q_perm = permute_rope_hf_to_interleaved(&q_vals, cfg.n_heads, hd, d)?;
                    quantize_q4_host_parallel(&q_perm, gs)?
                } else {
                    load_q4_bytes(&mut file, &format!("blk.{i}.attn_q.weight"), q_numel)?
                };
                let k_q4 = if is_neox_rope {
                    let k_vals =
                        load_f32_vec(&mut file, &format!("blk.{i}.attn_k.weight"), kv_numel)?;
                    let k_perm = permute_rope_hf_to_interleaved(&k_vals, cfg.n_kv_heads, hd, d)?;
                    quantize_q4_host_parallel(&k_perm, gs)?
                } else {
                    load_q4_bytes(&mut file, &format!("blk.{i}.attn_k.weight"), kv_numel)?
                };
                let v_q4 = load_q4_bytes(&mut file, &format!("blk.{i}.attn_v.weight"), kv_numel)?;
                let fused = concat_q4_block_bytes(
                    &[(&q_q4, q_numel), (&k_q4, kv_numel), (&v_q4, kv_numel)],
                    gs,
                )?;
                self.upload_weight_bytes(&format!("layers.{i}.w_qkv"), &fused, stream)?;
            }

            // Optional Qwen3 attn_q_norm & attn_k_norm -> q_norm & k_norm (F32)
            if cfg.qk_norm {
                for (gguf_field, local_field) in [
                    ("attn_q_norm.weight", "q_norm"),
                    ("attn_k_norm.weight", "k_norm"),
                ] {
                    let mut vals = load_f32_vec(&mut file, &format!("blk.{i}.{gguf_field}"), hd)?;
                    if is_neox_rope {
                        vals = permute_rope_hf_to_interleaved(&vals, 1, hd, 1)?;
                    }
                    self.upload_weight_bytes(
                        &format!("layers.{i}.{local_field}"),
                        &f32_slice_to_le_bytes(&vals),
                        stream,
                    )?;
                }
            }

            // attn_output -> w_o (Q4Block, shape [D, D_q])
            {
                let wo = load_q4_bytes(&mut file, &format!("blk.{i}.attn_output.weight"), d * d_q)?;
                self.upload_weight_bytes(&format!("layers.{i}.w_o"), &wo, stream)?;
            }

            // ffn_norm -> gamma2 (F32)
            {
                let g2 = load_f32_bytes(&mut file, &format!("blk.{i}.ffn_norm.weight"), d)?;
                self.upload_weight_bytes(&format!("layers.{i}.gamma2"), &g2, stream)?;
            }

            // ffn_gate + ffn_up -> fused w_gate_up (Q4Block)
            {
                let part_numel = f * d;
                let gate_q4 =
                    load_q4_bytes(&mut file, &format!("blk.{i}.ffn_gate.weight"), part_numel)?;
                let up_q4 = load_q4_bytes(&mut file, &format!("blk.{i}.ffn_up.weight"), part_numel)?;
                let fused =
                    concat_q4_block_bytes(&[(&gate_q4, part_numel), (&up_q4, part_numel)], gs)?;
                self.upload_weight_bytes(&format!("layers.{i}.w_gate_up"), &fused, stream)?;
            }

            // ffn_down -> w_down (Q4Block)
            {
                let wd = load_q4_bytes(&mut file, &format!("blk.{i}.ffn_down.weight"), d * f)?;
                self.upload_weight_bytes(&format!("layers.{i}.w_down"), &wd, stream)?;
            }
        }

        // output_norm -> gamma_final (F32)
        {
            let gf = load_f32_bytes(&mut file, "output_norm.weight", d)?;
            self.upload_weight_bytes("gamma_final", &gf, stream)?;
        }

        // output -> w_lm (Q4Block; skipped when tie_embeddings == true since w_lm was loaded from token_embd.weight)
        if !cfg.tie_embeddings {
            let wlm = load_q4_bytes(&mut file, "output.weight", v * d)?;
            self.upload_weight_bytes("w_lm", &wlm, stream)?;
        }

        // Zero optimizer state (and persistent grads if engine holds them)
        self.zero_optimizer_states(stream)?;
        if self.has_persistent_grads() {
            self.zero_grads(stream)?;
        }

        Ok(info)
    }
}

// Keep unused-import-free verification of DType if needed
#[allow(dead_code)]
fn _assert_dtype_compat(_: DType) {}

// ============================================================================
// Pure-CPU Unit Tests for K-Quant / BF16 / Q8_0 Dequantization & Synthetic GGUF
// ============================================================================

#[cfg(test)]
mod cpu_tests {
    use super::*;

    #[test]
    fn bf16_and_legacy_ggml_dequant_exact() {
        // 1. BF16
        let vals = [0.0f32, 1.0, -2.5, 3.25, -0.125, 128.0];
        let mut raw_bf16 = Vec::new();
        for &v in &vals {
            let hi = (v.to_bits() >> 16) as u16;
            raw_bf16.extend_from_slice(&hi.to_le_bytes());
        }
        let got_bf16 = dequantize_ggml_tensor_to_f32(GGML_TYPE_BF16, &raw_bf16, vals.len()).unwrap();
        assert_eq!(got_bf16, vals);
        // BF16 NaN rejected
        assert!(dequantize_ggml_tensor_to_f32(GGML_TYPE_BF16, &0x7FC0u16.to_le_bytes(), 1).is_err());

        // 2. Q8_0 (2B f16 d + 32 i8 qs)
        let d = 0.25f32;
        let mut blk_q8 = vec![0u8; 34];
        blk_q8[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        let mut exp_q8 = vec![0.0f32; 32];
        for j in 0..32 {
            let q = ((j as i8) * 5).wrapping_sub(64);
            blk_q8[2 + j] = q as u8;
            exp_q8[j] = f32::from(q) * d;
        }
        let got_q8 = dequantize_ggml_tensor_to_f32(GGML_TYPE_Q8_0, &blk_q8, 32).unwrap();
        assert_eq!(got_q8, exp_q8);

        // 3. Q4_1 (2B d + 2B m + 16B nibbles)
        let d41 = 0.5f32;
        let m41 = -3.0f32;
        let mut blk_q41 = vec![0u8; 20];
        blk_q41[0..2].copy_from_slice(&f32_to_f16(d41).to_le_bytes());
        blk_q41[2..4].copy_from_slice(&f32_to_f16(m41).to_le_bytes());
        let mut exp_q41 = vec![0.0f32; 32];
        for j in 0..16 {
            let q0 = (j as u8) & 0x0F;
            let q1 = (15 - j as u8) & 0x0F;
            blk_q41[4 + j] = q0 | (q1 << 4);
            exp_q41[j] = f32::from(q0) * d41 + m41;
            exp_q41[j + 16] = f32::from(q1) * d41 + m41;
        }
        let got_q41 = dequantize_ggml_tensor_to_f32(GGML_TYPE_Q4_1, &blk_q41, 32).unwrap();
        assert_eq!(got_q41, exp_q41);

        // 4. Q5_0 (2B d + 4B qh + 16B qs)
        let d50 = 0.125f32;
        let qh: u32 = 0xA5A5_5A5A;
        let mut blk_q50 = vec![0u8; 22];
        blk_q50[0..2].copy_from_slice(&f32_to_f16(d50).to_le_bytes());
        blk_q50[2..6].copy_from_slice(&qh.to_le_bytes());
        let mut exp_q50 = vec![0.0f32; 32];
        for j in 0..16 {
            let lo = (j as u8 * 3) & 0x0F;
            let hi = (j as u8 * 5 + 1) & 0x0F;
            blk_q50[6 + j] = lo | (hi << 4);
            let b0 = ((qh >> j) & 1) << 4;
            let b1 = ((qh >> (j + 16)) & 1) << 4;
            exp_q50[j] = ((u32::from(lo) | b0) as i32 - 16) as f32 * d50;
            exp_q50[j + 16] = ((u32::from(hi) | b1) as i32 - 16) as f32 * d50;
        }
        let got_q50 = dequantize_ggml_tensor_to_f32(GGML_TYPE_Q5_0, &blk_q50, 32).unwrap();
        assert_eq!(got_q50, exp_q50);

        // 5. Q5_1 (2B d + 2B m + 4B qh + 16B qs)
        let d51 = 0.25f32;
        let m51 = -1.5f32;
        let mut blk_q51 = vec![0u8; 24];
        blk_q51[0..2].copy_from_slice(&f32_to_f16(d51).to_le_bytes());
        blk_q51[2..4].copy_from_slice(&f32_to_f16(m51).to_le_bytes());
        blk_q51[4..8].copy_from_slice(&qh.to_le_bytes());
        let mut exp_q51 = vec![0.0f32; 32];
        for j in 0..16 {
            let lo = (j as u8 * 7 + 2) & 0x0F;
            let hi = (j as u8 * 11 + 3) & 0x0F;
            blk_q51[8 + j] = lo | (hi << 4);
            let b0 = ((qh >> j) & 1) << 4;
            let b1 = ((qh >> (j + 16)) & 1) << 4;
            exp_q51[j] = ((u32::from(lo) | b0) as f32) * d51 + m51;
            exp_q51[j + 16] = ((u32::from(hi) | b1) as f32) * d51 + m51;
        }
        let got_q51 = dequantize_ggml_tensor_to_f32(GGML_TYPE_Q5_1, &blk_q51, 32).unwrap();
        assert_eq!(got_q51, exp_q51);
    }

    #[test]
    fn k_quant_q6k_q5k_q4k_q3k_q2k_dequant_exact() {
        // 1. Q6_K (210 B/block): ql[128], qh[64], scales[16] i8, d f16
        let d_q6 = 0.0625f32;
        let mut blk_q6 = vec![0u8; 210];
        for (i, slot) in blk_q6[..128].iter_mut().enumerate() {
            *slot = ((i * 37 + 11) & 0xFF) as u8;
        }
        for i in 0..64 {
            blk_q6[128 + i] = ((i * 53 + 7) & 0xFF) as u8;
        }
        for i in 0..16 {
            let sc: i8 = (i as i8) * 5 - 35;
            blk_q6[192 + i] = sc as u8;
        }
        blk_q6[208..210].copy_from_slice(&f32_to_f16(d_q6).to_le_bytes());

        // Independent reference calculation for Q6_K
        let mut exp_q6 = vec![0.0f32; 256];
        for half in 0..2 {
            let n = half * 128;
            for l in 0..32 {
                let is = l / 16;
                let ql0 = blk_q6[half * 64 + l];
                let ql1 = blk_q6[half * 64 + l + 32];
                let qh_b = blk_q6[128 + half * 32 + l];
                let q1 = (((ql0 & 0xF) | ((qh_b & 3) << 4)) as i32) - 32;
                let q2 = (((ql1 & 0xF) | (((qh_b >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql0 >> 4) | (((qh_b >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql1 >> 4) | (((qh_b >> 6) & 3) << 4)) as i32) - 32;
                let sc = |idx: usize| (blk_q6[192 + half * 8 + idx] as i8) as f32;
                exp_q6[n + l] = d_q6 * sc(is) * (q1 as f32);
                exp_q6[n + l + 32] = d_q6 * sc(is + 2) * (q2 as f32);
                exp_q6[n + l + 64] = d_q6 * sc(is + 4) * (q3 as f32);
                exp_q6[n + l + 96] = d_q6 * sc(is + 6) * (q4 as f32);
            }
        }
        let got_q6 = dequantize_ggml_tensor_to_f32(GGML_TYPE_Q6_K, &blk_q6, 256).unwrap();
        assert_eq!(got_q6, exp_q6);

        // 2. Q4_K (144 B/block): d f16, dmin f16, scales[12], qs[128]
        let d_q4k = 0.25f32;
        let dmin_q4k = 0.125f32;
        let sc_vals: [u8; 8] = [3, 17, 45, 63, 12, 33, 51, 29];
        let min_vals: [u8; 8] = [1, 8, 22, 41, 5, 19, 37, 60];
        let mut packed_sc = [0u8; 12];
        for j in 0..4 {
            packed_sc[j] = (sc_vals[j] & 63) | ((sc_vals[j + 4] >> 4) << 6);
            packed_sc[j + 4] = (min_vals[j] & 63) | ((min_vals[j + 4] >> 4) << 6);
            packed_sc[j + 8] = (sc_vals[j + 4] & 0x0F) | ((min_vals[j + 4] & 0x0F) << 4);
        }
        let mut blk_q4k = vec![0u8; 144];
        blk_q4k[0..2].copy_from_slice(&f32_to_f16(d_q4k).to_le_bytes());
        blk_q4k[2..4].copy_from_slice(&f32_to_f16(dmin_q4k).to_le_bytes());
        blk_q4k[4..16].copy_from_slice(&packed_sc);
        for i in 0..128 {
            blk_q4k[16 + i] = ((i * 29 + 5) & 0xFF) as u8;
        }
        let mut exp_q4k = vec![0.0f32; 256];
        for c in 0..4 {
            let d1 = d_q4k * f32::from(sc_vals[2 * c]);
            let m1 = dmin_q4k * f32::from(min_vals[2 * c]);
            let d2 = d_q4k * f32::from(sc_vals[2 * c + 1]);
            let m2 = dmin_q4k * f32::from(min_vals[2 * c + 1]);
            for l in 0..32 {
                let b = blk_q4k[16 + c * 32 + l];
                exp_q4k[c * 64 + l] = d1 * f32::from(b & 0x0F) - m1;
                exp_q4k[c * 64 + 32 + l] = d2 * f32::from(b >> 4) - m2;
            }
        }
        let got_q4k = dequantize_ggml_tensor_to_f32(GGML_TYPE_Q4_K, &blk_q4k, 256).unwrap();
        assert_eq!(got_q4k, exp_q4k);

        // 3. Q5_K (176 B/block): d f16, dmin f16, scales[12], qh[32], qs[128]
        let mut blk_q5k = vec![0u8; 176];
        blk_q5k[0..2].copy_from_slice(&f32_to_f16(d_q4k).to_le_bytes());
        blk_q5k[2..4].copy_from_slice(&f32_to_f16(dmin_q4k).to_le_bytes());
        blk_q5k[4..16].copy_from_slice(&packed_sc);
        for i in 0..32 {
            blk_q5k[16 + i] = ((i * 71 + 3) & 0xFF) as u8;
        }
        for i in 0..128 {
            blk_q5k[48 + i] = ((i * 19 + 13) & 0xFF) as u8;
        }
        let mut exp_q5k = vec![0.0f32; 256];
        for c in 0..4 {
            let d1 = d_q4k * f32::from(sc_vals[2 * c]);
            let m1 = dmin_q4k * f32::from(min_vals[2 * c]);
            let d2 = d_q4k * f32::from(sc_vals[2 * c + 1]);
            let m2 = dmin_q4k * f32::from(min_vals[2 * c + 1]);
            let bit1 = 1u8 << (2 * c);
            let bit2 = 1u8 << (2 * c + 1);
            for l in 0..32 {
                let b = blk_q5k[48 + c * 32 + l];
                let h1 = if (blk_q5k[16 + l] & bit1) != 0 { 16 } else { 0 };
                let h2 = if (blk_q5k[16 + l] & bit2) != 0 { 16 } else { 0 };
                exp_q5k[c * 64 + l] = d1 * f32::from((b & 0x0F) + h1) - m1;
                exp_q5k[c * 64 + 32 + l] = d2 * f32::from((b >> 4) + h2) - m2;
            }
        }
        let got_q5k = dequantize_ggml_tensor_to_f32(GGML_TYPE_Q5_K, &blk_q5k, 256).unwrap();
        assert_eq!(got_q5k, exp_q5k);

        // 4. Q2_K (84 B/block) & Q3_K (110 B/block) smoke + finiteness + parallel parity
        let mut blk_q2k = vec![0u8; 84];
        for (i, slot) in blk_q2k[..16].iter_mut().enumerate() {
            *slot = ((i * 13 + 1) & 0xFF) as u8;
        }
        for i in 0..64 {
            blk_q2k[16 + i] = ((i * 23 + 9) & 0xFF) as u8;
        }
        blk_q2k[80..82].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        blk_q2k[82..84].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        let got_q2k = dequantize_ggml_tensor_to_f32(GGML_TYPE_Q2_K, &blk_q2k, 256).unwrap();
        assert!(got_q2k.iter().all(|v| v.is_finite()));

        let mut blk_q3k = vec![0u8; 110];
        for (i, slot) in blk_q3k[..108].iter_mut().enumerate() {
            *slot = ((i * 41 + 17) & 0xFF) as u8;
        }
        blk_q3k[108..110].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
        let got_q3k = dequantize_ggml_tensor_to_f32(GGML_TYPE_Q3_K, &blk_q3k, 256).unwrap();
        assert!(got_q3k.iter().all(|v| v.is_finite()));

        // 5. Multithreaded Q6_K dequant & parallel Q4 quantize bit-exactness on 300 blocks (76,800 elems)
        let n_blk = 300usize;
        let big_q6: Vec<u8> = (0..n_blk).flat_map(|_| blk_q6.iter().copied()).collect();
        let big_out = dequantize_ggml_tensor_to_f32(GGML_TYPE_Q6_K, &big_q6, n_blk * 256).unwrap();
        for b in 0..n_blk {
            assert_eq!(&big_out[b * 256..(b + 1) * 256], &exp_q6[..]);
        }
        let q4_seq = quantize_q4_host(&big_out, 32).unwrap();
        let q4_par = quantize_q4_host_parallel(&big_out, 32).unwrap();
        assert_eq!(q4_seq, q4_par);
    }

    #[test]
    fn read_gguf_info_synthetic_q6_k_qwen3() {
        let tmp_path = std::env::temp_dir().join(format!(
            "xla_synth_q6k_qwen3_{}.gguf",
            std::process::id()
        ));
        let alignment = GGUF_DEFAULT_ALIGNMENT as u64;
        let metadata: Vec<(String, GgufMetadataValue)> = vec![
            (
                "general.architecture".into(),
                GgufMetadataValue::String("qwen3".into()),
            ),
            (
                "qwen3.embedding_length".into(),
                GgufMetadataValue::UInt32(256),
            ),
            ("qwen3.block_count".into(), GgufMetadataValue::UInt32(1)),
            (
                "qwen3.attention.head_count".into(),
                GgufMetadataValue::UInt32(4),
            ),
            (
                "qwen3.attention.head_count_kv".into(),
                GgufMetadataValue::UInt32(2),
            ),
            (
                "qwen3.attention.key_length".into(),
                GgufMetadataValue::UInt32(128),
            ),
        ];
        // One Q6_K tensor [ne0=256, ne1=4] -> 4 blocks * 210 = 840 B, and one F32 norm [128] -> 512 B
        let q6_bytes = ggml_type_storage_bytes(GGML_TYPE_Q6_K, &[256, 4])
            .unwrap()
            .unwrap();
        assert_eq!(q6_bytes, 4 * 210);
        let norm_off = align_up_gguf(q6_bytes, alignment).unwrap();

        let mut header = Vec::new();
        header.extend_from_slice(&GGUF_MAGIC);
        header.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        header.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
        header.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
        for (k, v) in &metadata {
            write_gguf_string(&mut header, k).unwrap();
            header.extend_from_slice(&v.value_type_tag().to_le_bytes());
            write_gguf_value_payload(&mut header, v).unwrap();
        }
        // Tensor 0: Q6_K
        write_gguf_string(&mut header, "blk.0.attn_q.weight").unwrap();
        header.extend_from_slice(&2u32.to_le_bytes());
        header.extend_from_slice(&256u64.to_le_bytes());
        header.extend_from_slice(&4u64.to_le_bytes());
        header.extend_from_slice(&GGML_TYPE_Q6_K.to_le_bytes());
        header.extend_from_slice(&0u64.to_le_bytes());
        // Tensor 1: F32 q_norm
        write_gguf_string(&mut header, "blk.0.attn_q_norm.weight").unwrap();
        header.extend_from_slice(&1u32.to_le_bytes());
        header.extend_from_slice(&128u64.to_le_bytes());
        header.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
        header.extend_from_slice(&norm_off.to_le_bytes());

        let data_off = align_up_gguf(header.len() as u64, alignment).unwrap() as usize;
        header.resize(data_off, 0);
        let payload_len = (norm_off + 512) as usize;
        header.resize(data_off + payload_len, 0);
        fs::write(&tmp_path, &header).unwrap();

        let info = read_gguf_info(&tmp_path).unwrap();
        let _ = fs::remove_file(&tmp_path);
        assert_eq!(info.tensors.len(), 2);
        let t0 = info.get_tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(t0.ggml_type, GGML_TYPE_Q6_K);
        assert_eq!(t0.byte_size, Some(840));
        let t1 = info.get_tensor("blk.0.attn_q_norm.weight").unwrap();
        assert_eq!(t1.ggml_type, GGML_TYPE_F32);
        assert_eq!(t1.byte_size, Some(512));
    }
}
