//! Orthogonal static-DAG IR operations, node identifiers, and GEMM epilogues.

use crate::dtype::DType;
use crate::tensor::TensorMeta;
use std::fmt;

/// Index of a node inside a [`crate::Graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub usize);

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.0)
    }
}

/// Fused epilogue applied to the FP32 accumulator of [`Op::Gemm`] before writing to VRAM.
#[derive(Debug, Clone, PartialEq)]
pub enum GemmEpilogue {
    /// Write raw `F32` accumulator directly.
    None,
    /// Add broadcastable `bias` tensor (`F32` output).
    Bias { bias: NodeId },
    /// Apply `SiLU(x) = x / (1 + exp(-x))` (`F32` output).
    SiLU,
    /// Add broadcastable `bias` then apply `SiLU` (`F32` output).
    BiasSiLU { bias: NodeId },
    /// Cast `F32` accumulator to storage dtype `to`.
    Cast { to: DType },
    /// Add broadcastable `bias` then cast to storage dtype `to`.
    BiasCast { bias: NodeId, to: DType },
    /// Fuse pipeline boundary compression directly into the GEMM write-out.
    BoundaryExport { compress_to: DType, scale: f32 },
}

impl GemmEpilogue {
    /// Returns the optional `bias` input node referenced by this epilogue.
    pub const fn bias_node(&self) -> Option<NodeId> {
        match *self {
            GemmEpilogue::Bias { bias }
            | GemmEpilogue::BiasSiLU { bias }
            | GemmEpilogue::BiasCast { bias, .. } => Some(bias),
            GemmEpilogue::None
            | GemmEpilogue::SiLU
            | GemmEpilogue::Cast { .. }
            | GemmEpilogue::BoundaryExport { .. } => None,
        }
    }

    /// Output storage [`DType`] produced by a GEMM with this epilogue.
    pub const fn output_dtype(&self) -> DType {
        match *self {
            GemmEpilogue::None
            | GemmEpilogue::Bias { .. }
            | GemmEpilogue::SiLU
            | GemmEpilogue::BiasSiLU { .. } => DType::F32,
            GemmEpilogue::Cast { to } | GemmEpilogue::BiasCast { to, .. } => to,
            GemmEpilogue::BoundaryExport { compress_to, .. } => compress_to,
        }
    }
}

impl fmt::Display for GemmEpilogue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GemmEpilogue::None => write!(f, "None"),
            GemmEpilogue::Bias { bias } => write!(f, "Bias({bias})"),
            GemmEpilogue::SiLU => write!(f, "SiLU"),
            GemmEpilogue::BiasSiLU { bias } => write!(f, "BiasSiLU({bias})"),
            GemmEpilogue::Cast { to } => write!(f, "Cast({to})"),
            GemmEpilogue::BiasCast { bias, to } => write!(f, "BiasCast({bias}, {to})"),
            GemmEpilogue::BoundaryExport { compress_to, scale } => {
                write!(f, "BoundaryExport({compress_to}, scale={scale})")
            }
        }
    }
}

/// Core orthogonal operation set for the static XLA-for-1080 DAG.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    // --- Graph Sources ---
    /// Runtime input tensor supplied by the caller.
    Input { name: String },
    /// Model weight/parameter tensor (optionally trainable for autograd).
    Parameter { name: String, trainable: bool },
    /// Scalar (or contiguous) FP32 constant.
    Constant { value: f32 },

    // --- Matrix Multiplication ---
    /// 2D or batched ND GEMM (`[..., M, K] x [..., K, N]`) with optional operand transposes,
    /// mixed storage dtypes (`F32`/`F16`/`I8`/`Q4Block`) computed in `F32`, and fused epilogue.
    Gemm {
        lhs: NodeId,
        rhs: NodeId,
        transpose_lhs: bool,
        transpose_rhs: bool,
        epilogue: GemmEpilogue,
    },

    // --- Elementwise Ops (matched shapes; GraphBuilder auto-inserts Broadcast) ---
    Add(NodeId, NodeId),
    Mul(NodeId, NodeId),
    Max(NodeId, NodeId),
    Neg(NodeId),
    Recip(NodeId),
    Exp(NodeId),
    Log(NodeId),
    Rsqrt(NodeId),
    Cast {
        input: NodeId,
        to: DType,
    },
    Where {
        cond: NodeId,
        on_true: NodeId,
        on_false: NodeId,
    },

    // --- Reductions ---
    Sum {
        input: NodeId,
        axes: Vec<usize>,
        keep_dims: bool,
    },
    MaxReduce {
        input: NodeId,
        axes: Vec<usize>,
        keep_dims: bool,
    },

    // --- Zero-Copy Views ---
    Reshape {
        input: NodeId,
        shape: Vec<usize>,
    },
    Permute {
        input: NodeId,
        dims: Vec<usize>,
    },
    Slice {
        input: NodeId,
        ranges: Vec<(usize, usize)>,
    },
    Broadcast {
        input: NodeId,
        shape: Vec<usize>,
    },

    // --- Padding (exact adjoint of Slice) ---
    /// Pad `input` along each axis `(before, after)` with constant `value`.
    Pad {
        input: NodeId,
        padding: Vec<(usize, usize)>,
        value: f32,
    },

    // --- Pipeline-Parallelism Boundary Compression ---
    BoundaryExport {
        input: NodeId,
        compress_to: DType,
        scale: f32,
    },
    BoundaryImport {
        input: NodeId,
        decompress_from: DType,
        output_dtype: DType,
        scale: f32,
    },
}

impl Op {
    /// Returns all input [`NodeId`] dependencies consumed by this operation.
    pub fn inputs(&self) -> Vec<NodeId> {
        match self {
            Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. } => Vec::new(),
            Op::Gemm {
                lhs, rhs, epilogue, ..
            } => {
                let mut deps = Vec::with_capacity(3);
                deps.push(*lhs);
                deps.push(*rhs);
                if let Some(bias) = epilogue.bias_node() {
                    deps.push(bias);
                }
                deps
            }
            Op::Add(a, b) | Op::Mul(a, b) | Op::Max(a, b) => vec![*a, *b],
            Op::Neg(x)
            | Op::Recip(x)
            | Op::Exp(x)
            | Op::Log(x)
            | Op::Rsqrt(x)
            | Op::Cast { input: x, .. }
            | Op::Sum { input: x, .. }
            | Op::MaxReduce { input: x, .. }
            | Op::Reshape { input: x, .. }
            | Op::Permute { input: x, .. }
            | Op::Slice { input: x, .. }
            | Op::Broadcast { input: x, .. }
            | Op::Pad { input: x, .. }
            | Op::BoundaryExport { input: x, .. }
            | Op::BoundaryImport { input: x, .. } => vec![*x],
            Op::Where {
                cond,
                on_true,
                on_false,
            } => vec![*cond, *on_true, *on_false],
        }
    }

    /// Returns `true` if this operation is a zero-copy metadata view transform.
    #[inline]
    pub const fn is_view(&self) -> bool {
        matches!(
            self,
            Op::Reshape { .. } | Op::Permute { .. } | Op::Slice { .. } | Op::Broadcast { .. }
        )
    }
}

impl fmt::Display for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Op::Input { name } => write!(f, "Input(\"{name}\")"),
            Op::Parameter { name, trainable } => {
                write!(f, "Parameter(\"{name}\", trainable={trainable})")
            }
            Op::Constant { value } => write!(f, "Constant({value})"),
            Op::Gemm {
                lhs,
                rhs,
                transpose_lhs,
                transpose_rhs,
                epilogue,
            } => write!(
                f,
                "Gemm({lhs}, {rhs}, trans_lhs={transpose_lhs}, trans_rhs={transpose_rhs}, epilogue={epilogue})"
            ),
            Op::Add(a, b) => write!(f, "Add({a}, {b})"),
            Op::Mul(a, b) => write!(f, "Mul({a}, {b})"),
            Op::Max(a, b) => write!(f, "Max({a}, {b})"),
            Op::Neg(x) => write!(f, "Neg({x})"),
            Op::Recip(x) => write!(f, "Recip({x})"),
            Op::Exp(x) => write!(f, "Exp({x})"),
            Op::Log(x) => write!(f, "Log({x})"),
            Op::Rsqrt(x) => write!(f, "Rsqrt({x})"),
            Op::Cast { input, to } => write!(f, "Cast({input}, to={to})"),
            Op::Where {
                cond,
                on_true,
                on_false,
            } => write!(f, "Where({cond}, {on_true}, {on_false})"),
            Op::Sum {
                input,
                axes,
                keep_dims,
            } => write!(f, "Sum({input}, axes={axes:?}, keep_dims={keep_dims})"),
            Op::MaxReduce {
                input,
                axes,
                keep_dims,
            } => write!(
                f,
                "MaxReduce({input}, axes={axes:?}, keep_dims={keep_dims})"
            ),
            Op::Reshape { input, shape } => write!(f, "Reshape({input}, shape={shape:?})"),
            Op::Permute { input, dims } => write!(f, "Permute({input}, dims={dims:?})"),
            Op::Slice { input, ranges } => write!(f, "Slice({input}, ranges={ranges:?})"),
            Op::Broadcast { input, shape } => write!(f, "Broadcast({input}, shape={shape:?})"),
            Op::Pad {
                input,
                padding,
                value,
            } => write!(f, "Pad({input}, padding={padding:?}, value={value})"),
            Op::BoundaryExport {
                input,
                compress_to,
                scale,
            } => write!(
                f,
                "BoundaryExport({input}, to={compress_to}, scale={scale})"
            ),
            Op::BoundaryImport {
                input,
                decompress_from,
                output_dtype,
                scale,
            } => write!(
                f,
                "BoundaryImport({input}, from={decompress_from}, out={output_dtype}, scale={scale})"
            ),
        }
    }
}

/// A single SSA node in a [`crate::Graph`].
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub id: NodeId,
    pub op: Op,
    pub meta: TensorMeta,
}

impl Node {
    /// Returns all input [`NodeId`] dependencies consumed by this node.
    #[inline]
    pub fn inputs(&self) -> Vec<NodeId> {
        self.op.inputs()
    }
}
