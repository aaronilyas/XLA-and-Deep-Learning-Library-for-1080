//! Error types for the pure-Rust CPU reference evaluator.

use thiserror::Error;
use xla_ir::{DType, IrError, NodeId};

/// Convenience result alias for CPU reference operations.
pub type Result<T> = std::result::Result<T, CpuRefError>;

/// Errors returned by [`crate::TensorData`] and [`crate::CpuEvaluator`].
#[derive(Debug, Error)]
pub enum CpuRefError {
    #[error("IR error: {0}")]
    Ir(#[from] IrError),

    #[error("buffer length mismatch: expected at least {expected} bytes, got {actual} bytes")]
    BufferTooSmall { expected: usize, actual: usize },

    #[error("element count mismatch: shape {shape:?} expects {expected} elements, got {actual}")]
    ElementCountMismatch {
        shape: Vec<usize>,
        expected: usize,
        actual: usize,
    },

    #[error("missing feed tensor for node {node} ({name})")]
    MissingFeed { node: NodeId, name: String },

    #[error("feed shape mismatch for node {node}: expected {expected:?}, got {actual:?}")]
    FeedShapeMismatch {
        node: NodeId,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },

    #[error("feed dtype mismatch for node {node}: expected {expected}, got {actual}")]
    FeedDTypeMismatch {
        node: NodeId,
        expected: DType,
        actual: DType,
    },
}
