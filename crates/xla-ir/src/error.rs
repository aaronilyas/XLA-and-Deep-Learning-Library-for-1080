//! Error types for the XLA-for-1080 intermediate representation.

use crate::dtype::DType;
use crate::op::NodeId;
use thiserror::Error;

/// Convenience result alias for IR construction and validation.
pub type Result<T> = std::result::Result<T, IrError>;

/// Errors produced during IR construction, shape/stride inference, or graph validation.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum IrError {
    #[error("invalid Q4Block group_size {group_size}: must be >= 2 and even")]
    InvalidQ4GroupSize { group_size: usize },

    #[error("invalid shape: {reason}")]
    InvalidShape { reason: String },

    #[error("shape mismatch: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },

    #[error("shapes {lhs:?} and {rhs:?} are not broadcast-compatible")]
    BroadcastIncompatible { lhs: Vec<usize>, rhs: Vec<usize> },

    #[error("dtype mismatch: expected {expected}, got {actual}")]
    DTypeMismatch { expected: DType, actual: DType },

    #[error("unsupported dtype {dtype} for op `{op}`")]
    UnsupportedDType { op: &'static str, dtype: DType },

    #[error("op `{op}` requires a contiguous tensor")]
    NonContiguous { op: &'static str },

    #[error("axis {axis} is out of bounds for rank {rank}")]
    InvalidAxis { axis: usize, rank: usize },

    #[error("duplicate reduction axis {axis}")]
    DuplicateAxis { axis: usize },

    #[error("reduction axes must not be empty")]
    EmptyReductionAxes,

    #[error("invalid permutation {dims:?} for rank {rank}")]
    InvalidPermutation { dims: Vec<usize>, rank: usize },

    #[error("invalid slice range ({start}, {end}) on axis {axis} with dimension {dim}")]
    InvalidSlice {
        axis: usize,
        start: usize,
        end: usize,
        dim: usize,
    },

    #[error("invalid GEMM configuration: {reason}")]
    InvalidGemm { reason: String },

    #[error("invalid node id {0}")]
    InvalidNodeId(NodeId),

    #[error("graph topological violation: node {node} depends on {dep}")]
    TopologicalViolation { node: NodeId, dep: NodeId },

    #[error("invalid quantization scale {scale}: must be finite and strictly positive")]
    InvalidScale { scale: f32 },

    #[error("graph validation failed: {0}")]
    ValidationError(String),

    #[error(
        "VRAM budget exceeded: budget {budget_bytes} bytes, minimum achievable {min_achievable_bytes} bytes (weights={weights_bytes}, saved={saved_bytes}, transient={transient_bytes})"
    )]
    VramBudgetExceeded {
        budget_bytes: usize,
        min_achievable_bytes: usize,
        weights_bytes: usize,
        saved_bytes: usize,
        transient_bytes: usize,
    },

    #[error("memory planning error: {0}")]
    MemoryPlanError(String),
}
