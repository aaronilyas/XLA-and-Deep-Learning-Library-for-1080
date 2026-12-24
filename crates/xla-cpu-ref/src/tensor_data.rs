//! Reference CPU tensor container with shared byte backing (`Arc<Vec<u8>>`)
//! supporting zero-copy strided views and all storage [`DType`]s.

use crate::error::{CpuRefError, Result};
use crate::f16::{f16_to_f32, f32_to_f16};
use crate::q4::{dequantize_q4_bytes, quantize_q4_bytes, read_q4_element};
use std::sync::Arc;
use xla_ir::{q4_layout, DType, TensorMeta};

/// CPU-resident tensor combining [`TensorMeta`] with a reference-counted raw byte buffer.
///
/// View transforms (`reshape`, `permute`, `slice`, `broadcast_to`) clone only the `Arc`
/// handle and update metadata, making CPU reference views genuinely zero-copy.
#[derive(Debug, Clone)]
pub struct TensorData {
    meta: TensorMeta,
    data: Arc<Vec<u8>>,
}

impl TensorData {
    /// Wrap an existing byte buffer and [`TensorMeta`], validating buffer size and invariants.
    pub fn from_raw(meta: TensorMeta, data: Vec<u8>) -> Result<Self> {
        meta.validate()?;
        let required = meta.storage_byte_size()?;
        if data.len() < required {
            return Err(CpuRefError::BufferTooSmall {
                expected: required,
                actual: data.len(),
            });
        }
        Ok(Self {
            meta,
            data: Arc::new(data),
        })
    }

    /// Create a contiguous `F32` tensor from `values`.
    pub fn from_f32(shape: Vec<usize>, values: &[f32]) -> Result<Self> {
        let meta = TensorMeta::contiguous(shape, DType::F32);
        let expected = meta.numel();
        if values.len() != expected {
            return Err(CpuRefError::ElementCountMismatch {
                shape: meta.shape,
                expected,
                actual: values.len(),
            });
        }
        let mut bytes = Vec::with_capacity(expected * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Ok(Self {
            meta,
            data: Arc::new(bytes),
        })
    }

    /// Create a 0-D scalar `F32` tensor.
    pub fn scalar_f32(value: f32) -> Self {
        Self {
            meta: TensorMeta::scalar(DType::F32),
            data: Arc::new(value.to_le_bytes().to_vec()),
        }
    }

    /// Create a contiguous `F16` tensor from raw IEEE 754 `u16` bit patterns.
    pub fn from_f16(shape: Vec<usize>, values: &[u16]) -> Result<Self> {
        let meta = TensorMeta::contiguous(shape, DType::F16);
        let expected = meta.numel();
        if values.len() != expected {
            return Err(CpuRefError::ElementCountMismatch {
                shape: meta.shape,
                expected,
                actual: values.len(),
            });
        }
        let mut bytes = Vec::with_capacity(expected * 2);
        for &bits in values {
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        Ok(Self {
            meta,
            data: Arc::new(bytes),
        })
    }

    /// Create a contiguous `F16` tensor by converting `f32` values via IEEE 754 ties-to-even.
    pub fn from_f32_as_f16(shape: Vec<usize>, values: &[f32]) -> Result<Self> {
        let bits: Vec<u16> = values.iter().map(|&v| f32_to_f16(v)).collect();
        Self::from_f16(shape, &bits)
    }

    /// Create a contiguous `I8` tensor from `i8` values.
    pub fn from_i8(shape: Vec<usize>, values: &[i8]) -> Result<Self> {
        let meta = TensorMeta::contiguous(shape, DType::I8);
        let expected = meta.numel();
        if values.len() != expected {
            return Err(CpuRefError::ElementCountMismatch {
                shape: meta.shape,
                expected,
                actual: values.len(),
            });
        }
        let bytes: Vec<u8> = values.iter().map(|&v| v as u8).collect();
        Ok(Self {
            meta,
            data: Arc::new(bytes),
        })
    }

    /// Quantize `f32` values into a contiguous `Q4Block { group_size }` tensor.
    pub fn quantize_q4(shape: Vec<usize>, values: &[f32], group_size: usize) -> Result<Self> {
        let dtype = DType::q4(group_size)?;
        let meta = TensorMeta::contiguous(shape, dtype);
        let expected = meta.numel();
        if values.len() != expected {
            return Err(CpuRefError::ElementCountMismatch {
                shape: meta.shape,
                expected,
                actual: values.len(),
            });
        }
        let bytes = quantize_q4_bytes(values, group_size)?;
        Ok(Self {
            meta,
            data: Arc::new(bytes),
        })
    }

    /// Tensor metadata (shape, strides, offset, dtype).
    #[inline]
    pub fn meta(&self) -> &TensorMeta {
        &self.meta
    }

    /// Logical tensor shape.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.meta.shape
    }

    /// Storage dtype.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.meta.dtype
    }

    /// Underlying raw backing byte slice.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Read a scalar element at flat backing-buffer element index `elem_idx` (for non-Q4 dtypes).
    #[inline]
    fn read_scalar_elem(&self, elem_idx: usize) -> f32 {
        match self.meta.dtype {
            DType::F32 => {
                let off = elem_idx * 4;
                f32::from_le_bytes(
                    self.data[off..off + 4]
                        .try_into()
                        .expect("4-byte f32 slice"),
                )
            }
            DType::F16 => {
                let off = elem_idx * 2;
                let bits = u16::from_le_bytes(
                    self.data[off..off + 2]
                        .try_into()
                        .expect("2-byte f16 slice"),
                );
                f16_to_f32(bits)
            }
            DType::I8 => f32::from(self.data[elem_idx] as i8),
            DType::Q4Block { group_size } => {
                let layout =
                    q4_layout(self.meta.numel(), group_size).expect("validated Q4Block layout");
                read_q4_element(&self.data, layout, elem_idx)
            }
        }
    }

    /// Read the logical element at multi-dimensional `coords` as `f32`.
    #[inline]
    pub fn read_f32_at(&self, coords: &[usize]) -> f32 {
        let elem_idx = self.meta.linear_index(coords);
        self.read_scalar_elem(elem_idx)
    }

    /// Materialize all logical elements in row-major order as `Vec<f32>`,
    /// accurately honoring arbitrary strides, broadcasts, offsets, and `Q4Block` packing.
    pub fn to_f32_vec(&self) -> Vec<f32> {
        let numel = self.meta.numel();
        if numel == 0 {
            return Vec::new();
        }
        if let DType::Q4Block { group_size } = self.meta.dtype {
            return dequantize_q4_bytes(&self.data, numel, group_size)
                .expect("validated Q4Block TensorData");
        }
        if self.meta.rank() == 0 {
            return vec![self.read_scalar_elem(self.meta.offset)];
        }
        if self.meta.is_contiguous() {
            let mut out = Vec::with_capacity(numel);
            let base = self.meta.offset;
            for i in 0..numel {
                out.push(self.read_scalar_elem(base + i));
            }
            return out;
        }

        // General strided N-D traversal
        let rank = self.meta.rank();
        let mut coords = vec![0usize; rank];
        let mut out = Vec::with_capacity(numel);
        for _ in 0..numel {
            let elem_idx = self.meta.linear_index(&coords);
            out.push(self.read_scalar_elem(elem_idx));
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < self.meta.shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        out
    }

    /// Construct a contiguous `TensorData` of `dtype` from row-major `f32` values.
    pub fn from_f32_as_dtype(shape: Vec<usize>, values: &[f32], dtype: DType) -> Result<Self> {
        match dtype {
            DType::F32 => Self::from_f32(shape, values),
            DType::F16 => Self::from_f32_as_f16(shape, values),
            DType::I8 => {
                let q: Vec<i8> = values
                    .iter()
                    .map(|&v| v.round().clamp(-128.0, 127.0) as i8)
                    .collect();
                Self::from_i8(shape, &q)
            }
            DType::Q4Block { group_size } => Self::quantize_q4(shape, values, group_size),
        }
    }

    /// Materialize this tensor (possibly strided/offset) as a contiguous tensor of `target` dtype.
    pub fn cast(&self, target: DType) -> Result<Self> {
        let vals = self.to_f32_vec();
        Self::from_f32_as_dtype(self.meta.shape.clone(), &vals, target)
    }

    /// Zero-copy `reshape` view (clones only `Arc` pointer).
    pub fn reshape(&self, shape: Vec<usize>) -> Result<Self> {
        let meta = self.meta.reshape(shape)?;
        Ok(Self {
            meta,
            data: Arc::clone(&self.data),
        })
    }

    /// Zero-copy `permute` view (clones only `Arc` pointer).
    pub fn permute(&self, dims: &[usize]) -> Result<Self> {
        let meta = self.meta.permute(dims)?;
        Ok(Self {
            meta,
            data: Arc::clone(&self.data),
        })
    }

    /// Zero-copy `slice` view (clones only `Arc` pointer).
    pub fn slice(&self, ranges: &[(usize, usize)]) -> Result<Self> {
        let meta = self.meta.slice(ranges)?;
        Ok(Self {
            meta,
            data: Arc::clone(&self.data),
        })
    }

    /// Zero-copy `broadcast_to` view (clones only `Arc` pointer).
    pub fn broadcast_to(&self, shape: Vec<usize>) -> Result<Self> {
        let meta = self.meta.broadcast_to(shape)?;
        Ok(Self {
            meta,
            data: Arc::clone(&self.data),
        })
    }

    /// Returns `true` if `self` and `other` share the exact same underlying `Arc` byte allocation.
    pub fn shares_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.data, &other.data)
    }
}
