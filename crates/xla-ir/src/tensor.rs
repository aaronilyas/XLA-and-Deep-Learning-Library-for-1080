//! Tensor metadata (`shape`, `strides`, `offset`, `dtype`) and zero-copy view transforms.

use crate::dtype::{q4_layout, DType};
use crate::error::{IrError, Result};
use std::fmt;

/// Compute row-major (C-contiguous) element strides for `shape`.
pub fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![0usize; shape.len()];
    let mut acc = 1usize;
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        acc = acc.saturating_mul(shape[i]);
    }
    strides
}

/// Compute NumPy/XLA right-aligned broadcast shape of `lhs` and `rhs`.
pub fn broadcast_shape(lhs: &[usize], rhs: &[usize]) -> Result<Vec<usize>> {
    let out_rank = lhs.len().max(rhs.len());
    let mut out = vec![0usize; out_rank];
    for i in 0..out_rank {
        let l = if i < lhs.len() {
            lhs[lhs.len() - 1 - i]
        } else {
            1
        };
        let r = if i < rhs.len() {
            rhs[rhs.len() - 1 - i]
        } else {
            1
        };
        let d = if l == r {
            l
        } else if l == 1 {
            r
        } else if r == 1 {
            l
        } else {
            return Err(IrError::BroadcastIncompatible {
                lhs: lhs.to_vec(),
                rhs: rhs.to_vec(),
            });
        };
        out[out_rank - 1 - i] = d;
    }
    Ok(out)
}

/// Metadata describing a tensor's logical shape, element strides, element offset, and storage dtype.
///
/// Strides and `offset` are measured in **elements** (not bytes).
/// For [`DType::Q4Block`], tensors must remain contiguous with `offset == 0` because
/// 4-bit nibbles and per-group scales use a planar packed layout.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorMeta {
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub offset: usize,
    pub dtype: DType,
}

impl TensorMeta {
    /// Construct a `TensorMeta` with explicit strides and offset, validating invariants.
    pub fn new(shape: Vec<usize>, strides: Vec<usize>, offset: usize, dtype: DType) -> Result<Self> {
        let meta = Self {
            shape,
            strides,
            offset,
            dtype,
        };
        meta.validate()?;
        Ok(meta)
    }

    /// Construct a row-major contiguous `TensorMeta` starting at `offset = 0`.
    pub fn contiguous(shape: Vec<usize>, dtype: DType) -> Self {
        let strides = contiguous_strides(&shape);
        Self {
            shape,
            strides,
            offset: 0,
            dtype,
        }
    }

    /// Construct a 0-D scalar `TensorMeta`.
    pub fn scalar(dtype: DType) -> Self {
        Self {
            shape: Vec::new(),
            strides: Vec::new(),
            offset: 0,
            dtype,
        }
    }

    /// Compute NumPy/XLA right-aligned broadcast shape of `lhs` and `rhs`.
    pub fn broadcast_shape(lhs: &[usize], rhs: &[usize]) -> Result<Vec<usize>> {
        broadcast_shape(lhs, rhs)
    }

    /// Validate dtype, rank/stride length consistency, and `Q4Block` contiguity constraints.
    pub fn validate(&self) -> Result<()> {
        self.dtype.validate()?;
        if self.shape.len() != self.strides.len() {
            return Err(IrError::InvalidShape {
                reason: format!(
                    "shape rank {} does not match strides length {}",
                    self.shape.len(),
                    self.strides.len()
                ),
            });
        }
        if self.dtype.is_q4() && (self.offset != 0 || !self.is_contiguous()) {
            return Err(IrError::NonContiguous { op: "Q4Block" });
        }
        Ok(())
    }

    /// Number of logical elements (`shape.iter().product()`, `1` for scalars).
    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Tensor rank (number of dimensions).
    #[inline]
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Returns `true` if logical elements lie contiguously in row-major order starting from `offset`.
    ///
    /// Size-1 dimensions are permitted to have arbitrary strides (matching PyTorch/XLA semantics).
    pub fn is_contiguous(&self) -> bool {
        if self.numel() == 0 {
            return true;
        }
        let mut expected_stride = 1usize;
        for (&dim, &stride) in self.shape.iter().rev().zip(self.strides.iter().rev()) {
            if dim == 1 {
                continue;
            }
            if stride != expected_stride {
                return false;
            }
            expected_stride *= dim;
        }
        true
    }

    /// Minimum backing buffer element count required to cover all valid logical coordinates
    /// (including `offset` and strided spans).
    pub fn storage_numel(&self) -> usize {
        if self.numel() == 0 {
            return 0;
        }
        let max_index = self.offset
            + self
                .shape
                .iter()
                .zip(self.strides.iter())
                .map(|(&dim, &stride)| (dim - 1) * stride)
                .sum::<usize>();
        max_index + 1
    }

    /// Byte size required to store a contiguous materialization of this tensor's logical `numel()`.
    ///
    /// Panics if `dtype` is an invalid `Q4Block { group_size }` (`group_size < 2` or odd).
    /// Prefer [`TensorMeta::checked_byte_size`] when handling unvalidated `DType`s.
    pub fn byte_size(&self) -> usize {
        self.checked_byte_size()
            .expect("TensorMeta::byte_size called with invalid DType")
    }

    /// Fallible version of [`TensorMeta::byte_size`].
    pub fn checked_byte_size(&self) -> Result<usize> {
        self.dtype.storage_bytes(self.numel())
    }

    /// Minimum backing buffer size in bytes required to cover [`TensorMeta::storage_numel`].
    pub fn storage_byte_size(&self) -> Result<usize> {
        match self.dtype {
            DType::Q4Block { group_size } => {
                if self.offset != 0 || !self.is_contiguous() {
                    return Err(IrError::NonContiguous { op: "Q4Block" });
                }
                Ok(q4_layout(self.numel(), group_size)?.total_bytes)
            }
            dt => dt.storage_bytes(self.storage_numel()),
        }
    }

    /// Compute the backing-buffer element index for logical coordinates `coords`.
    #[inline]
    pub fn linear_index(&self, coords: &[usize]) -> usize {
        debug_assert_eq!(coords.len(), self.rank());
        let mut idx = self.offset;
        for (&c, &s) in coords.iter().zip(self.strides.iter()) {
            idx += c * s;
        }
        idx
    }

    /// Zero-copy `reshape` view transform.
    ///
    /// Requires a contiguous tensor and equal `numel()`. Permitted for `Q4Block` tensors.
    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<TensorMeta> {
        self.validate()?;
        let new_numel: usize = new_shape.iter().product();
        if new_numel != self.numel() {
            return Err(IrError::ShapeMismatch {
                expected: self.shape.clone(),
                actual: new_shape,
            });
        }
        if !self.is_contiguous() {
            return Err(IrError::NonContiguous { op: "reshape" });
        }
        let strides = contiguous_strides(&new_shape);
        Ok(TensorMeta {
            shape: new_shape,
            strides,
            offset: self.offset,
            dtype: self.dtype,
        })
    }

    /// Zero-copy `permute` view transform. Rejected for `Q4Block`.
    pub fn permute(&self, dims: &[usize]) -> Result<TensorMeta> {
        self.validate()?;
        if self.dtype.is_q4() {
            return Err(IrError::UnsupportedDType {
                op: "permute",
                dtype: self.dtype,
            });
        }
        let rank = self.rank();
        if dims.len() != rank {
            return Err(IrError::InvalidPermutation {
                dims: dims.to_vec(),
                rank,
            });
        }
        let mut seen = vec![false; rank];
        for &d in dims {
            if d >= rank || seen[d] {
                return Err(IrError::InvalidPermutation {
                    dims: dims.to_vec(),
                    rank,
                });
            }
            seen[d] = true;
        }
        let new_shape = dims.iter().map(|&d| self.shape[d]).collect();
        let new_strides = dims.iter().map(|&d| self.strides[d]).collect();
        Ok(TensorMeta {
            shape: new_shape,
            strides: new_strides,
            offset: self.offset,
            dtype: self.dtype,
        })
    }

    /// Zero-copy `slice` view transform (`ranges[axis] = (start, end)`). Rejected for `Q4Block`.
    pub fn slice(&self, ranges: &[(usize, usize)]) -> Result<TensorMeta> {
        self.validate()?;
        if self.dtype.is_q4() {
            return Err(IrError::UnsupportedDType {
                op: "slice",
                dtype: self.dtype,
            });
        }
        if ranges.len() != self.rank() {
            return Err(IrError::InvalidShape {
                reason: format!(
                    "slice requires {} ranges for rank-{}, got {}",
                    self.rank(),
                    self.rank(),
                    ranges.len()
                ),
            });
        }
        let mut new_offset = self.offset;
        let mut new_shape = Vec::with_capacity(self.rank());
        for (axis, &(start, end)) in ranges.iter().enumerate() {
            let dim = self.shape[axis];
            if start > end || end > dim {
                return Err(IrError::InvalidSlice {
                    axis,
                    start,
                    end,
                    dim,
                });
            }
            new_offset += start * self.strides[axis];
            new_shape.push(end - start);
        }
        Ok(TensorMeta {
            shape: new_shape,
            strides: self.strides.clone(),
            offset: new_offset,
            dtype: self.dtype,
        })
    }

    /// Zero-copy `broadcast_to` view transform (inserts stride-0 dims). Rejected for `Q4Block`.
    pub fn broadcast_to(&self, target_shape: Vec<usize>) -> Result<TensorMeta> {
        self.validate()?;
        if self.dtype.is_q4() {
            return Err(IrError::UnsupportedDType {
                op: "broadcast_to",
                dtype: self.dtype,
            });
        }
        if target_shape.len() < self.rank() {
            return Err(IrError::BroadcastIncompatible {
                lhs: self.shape.clone(),
                rhs: target_shape,
            });
        }
        let pad = target_shape.len() - self.rank();
        let mut new_strides = vec![0usize; target_shape.len()];
        for i in 0..self.rank() {
            let src_dim = self.shape[i];
            let dst_dim = target_shape[pad + i];
            if src_dim == dst_dim {
                new_strides[pad + i] = self.strides[i];
            } else if src_dim == 1 {
                new_strides[pad + i] = 0;
            } else {
                return Err(IrError::BroadcastIncompatible {
                    lhs: self.shape.clone(),
                    rhs: target_shape,
                });
            }
        }
        Ok(TensorMeta {
            shape: target_shape,
            strides: new_strides,
            offset: self.offset,
            dtype: self.dtype,
        })
    }
}

impl fmt::Display for TensorMeta {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{:?}", self.dtype, self.shape)?;
        if self.offset != 0 || !self.is_contiguous() {
            write!(f, " (strides={:?}, offset={})", self.strides, self.offset)?;
        }
        Ok(())
    }
}
