//! Error types for `xla-codegen` PTX generation, compilation, and kernel launch.

use thiserror::Error;
use xla_ir::{DType, IrError};
use xla_runtime::RuntimeError;

/// Result type returned by `xla-codegen` operations.
pub type Result<T> = std::result::Result<T, CodegenError>;

/// Errors produced by `xla-codegen` PTX emitters and kernel launchers.
#[derive(Debug, Error)]
pub enum CodegenError {
    /// Underlying CUDA driver / PTX JIT / runtime error.
    #[error(transparent)]
    Runtime(#[from] RuntimeError),

    /// Underlying IR validation or layout error.
    #[error(transparent)]
    Ir(#[from] IrError),

    /// Invalid tile or kernel configuration parameters.
    #[error("invalid kernel config: {0}")]
    InvalidConfig(String),

    /// Invalid runtime launch dimensions, buffer size, or missing bias buffer.
    #[error("invalid launch arguments: {0}")]
    InvalidLaunch(String),

    /// Unsupported epilogue or output dtype for a kernel.
    #[error("unsupported epilogue: {0}")]
    UnsupportedEpilogue(String),

    /// Unsupported storage dtype.
    #[error("unsupported dtype: {0}")]
    UnsupportedDType(DType),

    /// Filesystem or stream I/O error during checkpoint/weight serialization.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Invalid, corrupted, or incompatible checkpoint or weight payload.
    #[error("checkpoint error: {0}")]
    Checkpoint(String),

    /// Invalid, corrupted, or incompatible GGUF/Safetensors export or import payload.
    #[error("export/import error: {0}")]
    Export(String),
}
