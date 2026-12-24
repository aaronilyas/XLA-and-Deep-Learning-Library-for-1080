//! Error types for the `xla-runtime` CUDA Driver API layer.

use cudarc::driver::{result::DriverError, sys};
use thiserror::Error;

/// Result type returned by `xla-runtime` operations.
pub type Result<T> = std::result::Result<T, RuntimeError>;

/// Errors produced by `xla-runtime` CUDA driver, memory, stream, event, and PTX operations.
#[derive(Debug, Error)]
pub enum RuntimeError {
    /// A CUDA Driver API call failed.
    #[error("CUDA driver error in `{op}`: {name} ({code:?}): {message}")]
    CudaDriver {
        /// Name of the CUDA driver call or operation that failed.
        op: &'static str,
        /// Raw CUDA driver error code.
        code: sys::CUresult,
        /// Symbolic CUDA error name (from `cuGetErrorName`).
        name: String,
        /// Human-readable description (from `cuGetErrorString`).
        message: String,
    },

    /// Pre-allocated VRAM arena ran out of space.
    #[error(
        "VRAM arena overflow: requested {requested} bytes (align {align}) at offset {offset}, capacity is {capacity} bytes"
    )]
    ArenaOverflow {
        requested: usize,
        align: usize,
        offset: usize,
        capacity: usize,
    },

    /// A buffer slice, offset, or length exceeded valid capacity bounds.
    #[error("buffer access out of bounds: offset {offset} + len {len} exceeds capacity {capacity}")]
    OutOfBounds {
        offset: usize,
        len: usize,
        capacity: usize,
    },

    /// Requested alignment is invalid (must be a non-zero power of two).
    #[error("invalid alignment {align}: must be a non-zero power of two")]
    InvalidAlignment { align: usize },

    /// Host and device transfer sizes did not match.
    #[error("transfer size mismatch: expected {expected} bytes, got {actual} bytes")]
    SizeMismatch { expected: usize, actual: usize },

    /// Device-to-device copy attempted between overlapping VRAM ranges.
    #[error(
        "overlapping device-to-device copy: dst [{dst_offset}..{}) overlaps src [{src_offset}..{})",
        dst_offset + len,
        src_offset + len
    )]
    OverlappingCopy {
        dst_offset: usize,
        src_offset: usize,
        len: usize,
    },

    /// PTX JIT compilation via `cuModuleLoadDataEx` failed.
    #[error("PTX JIT compilation failed ({code:?}):\n--- error log ---\n{error_log}\n--- info log ---\n{info_log}")]
    PtxJitFailed {
        code: sys::CUresult,
        error_log: String,
        info_log: String,
    },

    /// A string passed to the CUDA driver contained an interior NUL byte.
    #[error("string contains interior NUL byte: {0}")]
    InvalidCString(#[from] std::ffi::NulError),

    /// Invalid stream operation (e.g., mismatched contexts or zero launch dims).
    #[error("invalid stream operation: {0}")]
    InvalidStreamOp(String),

    /// Invalid event operation (e.g., mismatched contexts or invalid timing pair).
    #[error("invalid event operation: {0}")]
    InvalidEventOp(String),
}

impl RuntimeError {
    /// Construct a `CudaDriver` error from a `cudarc::driver::DriverError` and operation label.
    pub fn from_driver(op: &'static str, err: DriverError) -> Self {
        Self::from_cu_result(op, err.0)
    }

    /// Construct a `CudaDriver` error from a raw `CUresult` and operation label.
    pub fn from_cu_result(op: &'static str, code: sys::CUresult) -> Self {
        let drv = DriverError(code);
        let name = drv
            .error_name()
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_else(|_| format!("{code:?}"));
        let message = drv
            .error_string()
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "unknown CUDA driver error".to_string());
        Self::CudaDriver {
            op,
            code,
            name,
            message,
        }
    }
}

/// Check a raw CUDA driver `CUresult`, converting non-success into `RuntimeError::CudaDriver`.
#[inline]
pub(crate) fn check_cu(op: &'static str, res: sys::CUresult) -> Result<()> {
    if res == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(RuntimeError::from_cu_result(op, res))
    }
}
