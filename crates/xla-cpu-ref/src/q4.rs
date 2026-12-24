//! Canonical planar `Q4Block` quantization and dequantization matching [`xla_ir::Q4Layout`].

use crate::error::{CpuRefError, Result};
use xla_ir::{q4_layout, Q4Layout};

/// Quantize a contiguous `f32` slice into the canonical planar `Q4Block` byte format.
///
/// Encoding contract (matches GPU magic-float-bias PTX unpacking):
/// - Per-block `scale = max_abs / 7.0` (`0.0` if all zeros in block -> `q = 8`).
/// - Quantized nibble `q = (x / scale).round().clamp(-8.0, 7.0) as i32 + 8` (`q in 0..=15`).
/// - Low nibble (`b & 0x0F`) = even index; high nibble (`(b >> 4) & 0x0F`) = odd index.
/// - Little-endian `f32` scales stored starting at `layout.scales_offset` (16-byte aligned).
pub fn quantize_q4_bytes(values: &[f32], group_size: usize) -> Result<Vec<u8>> {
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

        for (i, &val) in values[start..end].iter().enumerate().map(|(o, v)| (start + o, v)) {
            let q = if scale == 0.0 {
                8u8
            } else {
                ((val / scale).round().clamp(-8.0, 7.0) as i32 + 8) as u8
            };
            let byte_idx = i / 2;
            if i % 2 == 0 {
                buf[byte_idx] = (buf[byte_idx] & 0xF0) | (q & 0x0F);
            } else {
                buf[byte_idx] = (buf[byte_idx] & 0x0F) | ((q & 0x0F) << 4);
            }
        }
    }

    Ok(buf)
}

/// Dequantize a canonical planar `Q4Block` byte buffer back to `f32` values.
///
/// Dequantization formula: `val = (q as f32 - 8.0) * scale`.
pub fn dequantize_q4_bytes(
    bytes: &[u8],
    num_elements: usize,
    group_size: usize,
) -> Result<Vec<f32>> {
    let layout = q4_layout(num_elements, group_size)?;
    if bytes.len() < layout.total_bytes {
        return Err(CpuRefError::BufferTooSmall {
            expected: layout.total_bytes,
            actual: bytes.len(),
        });
    }

    let mut out = Vec::with_capacity(num_elements);
    for b in 0..layout.num_blocks {
        let scale_off = layout.scales_offset + b * 4;
        let scale = f32::from_le_bytes(
            bytes[scale_off..scale_off + 4]
                .try_into()
                .expect("4-byte scale slice"),
        );
        let start = b * group_size;
        let end = (start + group_size).min(num_elements);
        for i in start..end {
            let byte = bytes[i / 2];
            let q = if i % 2 == 0 {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            out.push((f32::from(q) - 8.0) * scale);
        }
    }
    Ok(out)
}

/// Read a single dequantized `f32` element at flat index `idx` from a `Q4Block` buffer.
#[inline]
pub fn read_q4_element(bytes: &[u8], layout: Q4Layout, idx: usize) -> f32 {
    debug_assert!(idx < layout.num_elements);
    let block = idx / layout.group_size;
    let scale_off = layout.scales_offset + block * 4;
    let scale = f32::from_le_bytes(
        bytes[scale_off..scale_off + 4]
            .try_into()
            .expect("4-byte scale slice"),
    );
    let byte = bytes[idx / 2];
    let q = if idx.is_multiple_of(2) {
        byte & 0x0F
    } else {
        (byte >> 4) & 0x0F
    };
    (f32::from(q) - 8.0) * scale
}
