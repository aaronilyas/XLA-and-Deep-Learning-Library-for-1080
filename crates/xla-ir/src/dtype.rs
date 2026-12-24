//! Storage data types and canonical planar `Q4Block` memory layout.

use crate::error::{IrError, Result};
use std::fmt;

/// Byte alignment of the per-group `f32` scales section in a planar `Q4Block` buffer.
pub const Q4_SCALES_ALIGN: usize = 16;

/// Round `value` up to the next multiple of `align` (which must be a power of two).
#[inline]
pub const fn align_up(value: usize, align: usize) -> usize {
    debug_assert!(align > 0 && align.is_power_of_two());
    (value + align - 1) & !(align - 1)
}

/// Storage element data type.
///
/// XLA-for-1080 decouples storage precision (`F32`, `F16`, `I8`, `Q4Block`) from
/// FP32 SIMT compute precision on Maxwell (`sm_52`) and Pascal (`sm_61`) GPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit IEEE 754 floating point.
    F32,
    /// 16-bit IEEE 754 floating point (storage / bandwidth compression).
    F16,
    /// Signed 8-bit integer (quantized activations / boundary compression).
    I8,
    /// Planar 4-bit block-quantized weights/activations with symmetric biased nibbles
    /// (`q in 0..=15`, `val = (q as f32 - 8.0) * scale`) and one `f32` scale per `group_size`
    /// elements. `group_size` must be `>= 2` and even.
    Q4Block { group_size: usize },
}

/// Canonical planar byte layout for a `Q4Block` tensor buffer.
///
/// Layout in memory:
/// 1. `[0 .. nibble_bytes)`: packed 4-bit nibbles, 2 elements per byte:
///    - low nibble (`b & 0x0F`) = even element index `2*i`
///    - high nibble (`(b >> 4) & 0x0F`) = odd element index `2*i + 1`
///    - symmetric biased encoding: `q in 0..=15`, dequantized `val = (q as f32 - 8.0) * scale`
/// 2. `[scales_offset .. total_bytes)`: `num_blocks` little-endian `f32` scales,
///    aligned up to [`Q4_SCALES_ALIGN`] (16 bytes) so GPU `ld.global.v4` loads stay aligned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Q4Layout {
    /// Logical number of scalar elements represented by this buffer.
    pub num_elements: usize,
    /// Number of elements sharing each `f32` scale factor.
    pub group_size: usize,
    /// Size in bytes of the packed nibble section (`ceil(num_elements / 2)`).
    pub nibble_bytes: usize,
    /// Byte offset where the `f32` scale array begins (`align_up(nibble_bytes, 16)`).
    pub scales_offset: usize,
    /// Number of scale blocks (`ceil(num_elements / group_size)`).
    pub num_blocks: usize,
    /// Size in bytes of the `f32` scale section (`num_blocks * 4`).
    pub scales_bytes: usize,
    /// Total buffer size in bytes (`scales_offset + scales_bytes`).
    pub total_bytes: usize,
}

/// Compute the canonical planar [`Q4Layout`] for `num_elements` elements with `group_size`.
///
/// Validates `group_size >= 2 && group_size % 2 == 0`.
pub fn q4_layout(num_elements: usize, group_size: usize) -> Result<Q4Layout> {
    if group_size < 2 || !group_size.is_multiple_of(2) {
        return Err(IrError::InvalidQ4GroupSize { group_size });
    }
    let nibble_bytes = num_elements.div_ceil(2);
    let scales_offset = align_up(nibble_bytes, Q4_SCALES_ALIGN);
    let num_blocks = num_elements.div_ceil(group_size);
    let scales_bytes = num_blocks * 4;
    let total_bytes = scales_offset + scales_bytes;
    Ok(Q4Layout {
        num_elements,
        group_size,
        nibble_bytes,
        scales_offset,
        num_blocks,
        scales_bytes,
        total_bytes,
    })
}

impl DType {
    /// Construct a validated [`DType::Q4Block`].
    pub fn q4(group_size: usize) -> Result<Self> {
        let dt = DType::Q4Block { group_size };
        dt.validate()?;
        Ok(dt)
    }

    /// Validate dtype invariants (specifically `Q4Block` `group_size >= 2 && group_size % 2 == 0`).
    pub fn validate(self) -> Result<()> {
        if let DType::Q4Block { group_size } = self {
            if group_size < 2 || !group_size.is_multiple_of(2) {
                return Err(IrError::InvalidQ4GroupSize { group_size });
            }
        }
        Ok(())
    }

    /// Byte size per element for fixed-width scalar dtypes; `None` for packed `Q4Block`.
    #[inline]
    pub const fn element_bytes(self) -> Option<usize> {
        match self {
            DType::F32 => Some(4),
            DType::F16 => Some(2),
            DType::I8 => Some(1),
            DType::Q4Block { .. } => None,
        }
    }

    /// Returns `true` if `self` is [`DType::Q4Block`].
    #[inline]
    pub const fn is_q4(self) -> bool {
        matches!(self, DType::Q4Block { .. })
    }

    /// Returns `true` if `self` is a floating-point dtype (`F32` or `F16`).
    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, DType::F32 | DType::F16)
    }

    /// Total storage size in bytes for `num_elements` contiguous elements of this dtype.
    pub fn storage_bytes(self, num_elements: usize) -> Result<usize> {
        match self {
            DType::F32 => Ok(num_elements * 4),
            DType::F16 => Ok(num_elements * 2),
            DType::I8 => Ok(num_elements),
            DType::Q4Block { group_size } => Ok(q4_layout(num_elements, group_size)?.total_bytes),
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DType::F32 => write!(f, "f32"),
            DType::F16 => write!(f, "f16"),
            DType::I8 => write!(f, "i8"),
            DType::Q4Block { group_size } => write!(f, "q4_g{group_size}"),
        }
    }
}
