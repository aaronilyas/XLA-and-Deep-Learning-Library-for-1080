//! Static DAG container ([`Graph`]), ergonomic builder ([`GraphBuilder`]),
//! and structural/shape/dtype validation.

use crate::dtype::DType;
use crate::error::{IrError, Result};
use crate::op::{GemmEpilogue, Node, NodeId, Op};
use crate::tensor::{broadcast_shape, TensorMeta};
use std::fmt;

/// Static topologically-ordered SSA DAG of tensor operations.
#[derive(Debug, Clone, PartialEq)]
pub struct Graph {
    nodes: Vec<Node>,
    outputs: Vec<NodeId>,
}

impl Graph {
    /// Construct a `Graph` from raw nodes and outputs, validating all invariants.
    pub fn from_parts(nodes: Vec<Node>, outputs: Vec<NodeId>) -> Result<Self> {
        let g = Self { nodes, outputs };
        g.validate()?;
        Ok(g)
    }

    /// All nodes in topological order (`nodes[i].id == NodeId(i)`).
    #[inline]
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Fetch node by [`NodeId`] (panics if out of bounds).
    #[inline]
    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.0]
    }

    /// Checked node lookup by [`NodeId`].
    #[inline]
    pub fn get_node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(id.0)
    }

    /// Fetch [`TensorMeta`] for `id` (panics if out of bounds).
    #[inline]
    pub fn meta(&self, id: NodeId) -> &TensorMeta {
        &self.nodes[id.0].meta
    }

    /// Designated output nodes of the graph.
    #[inline]
    pub fn outputs(&self) -> &[NodeId] {
        &self.outputs
    }

    /// All [`Op::Input`] nodes in topological order.
    pub fn inputs(&self) -> Vec<NodeId> {
        self.nodes
            .iter()
            .filter(|n| matches!(n.op, Op::Input { .. }))
            .map(|n| n.id)
            .collect()
    }

    /// All [`Op::Parameter`] nodes in topological order.
    pub fn parameters(&self) -> Vec<NodeId> {
        self.nodes
            .iter()
            .filter(|n| matches!(n.op, Op::Parameter { .. }))
            .map(|n| n.id)
            .collect()
    }

    /// Lookup an `Input` or `Parameter` node by name.
    pub fn node_by_name(&self, name: &str) -> Option<NodeId> {
        self.nodes.iter().find_map(|n| match &n.op {
            Op::Input { name: n_name } | Op::Parameter { name: n_name, .. } if n_name == name => {
                Some(n.id)
            }
            _ => None,
        })
    }

    /// Validate topological order, bounds, shapes, strides, dtypes, and every op's contract.
    pub fn validate(&self) -> Result<()> {
        for (idx, node) in self.nodes.iter().enumerate() {
            if node.id != NodeId(idx) {
                return Err(IrError::ValidationError(format!(
                    "node at index {idx} has mismatched id {}",
                    node.id
                )));
            }
            node.meta.validate()?;
            for dep in node.inputs() {
                if dep.0 >= self.nodes.len() {
                    return Err(IrError::InvalidNodeId(dep));
                }
                if dep.0 >= idx {
                    return Err(IrError::TopologicalViolation {
                        node: node.id,
                        dep,
                    });
                }
            }
            let expected_meta = infer_op_meta(&self.nodes[..idx], &node.op, Some(&node.meta))?;
            if expected_meta != node.meta {
                return Err(IrError::ValidationError(format!(
                    "node {} metadata mismatch: expected {}, got {}",
                    node.id, expected_meta, node.meta
                )));
            }
        }
        for &out in &self.outputs {
            if out.0 >= self.nodes.len() {
                return Err(IrError::InvalidNodeId(out));
            }
        }
        Ok(())
    }
}

impl fmt::Display for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Graph (outputs: [")?;
        for (i, out) in self.outputs.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{out}")?;
        }
        writeln!(f, "]):")?;
        for node in &self.nodes {
            writeln!(f, "  {} = {} : {}", node.id, node.op, node.meta)?;
        }
        Ok(())
    }
}

/// Ergonomic builder for constructing validated [`Graph`] instances.
///
/// Binary and ternary elementwise builder methods automatically insert [`Op::Broadcast`]
/// nodes when operand shapes differ but are broadcast-compatible, guaranteeing that core
/// elementwise ops in the DAG always operate on matched shapes.
#[derive(Debug, Default, Clone)]
pub struct GraphBuilder {
    nodes: Vec<Node>,
}

impl GraphBuilder {
    /// Create an empty `GraphBuilder`.
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    /// Fetch [`TensorMeta`] for a previously added node.
    pub fn meta(&self, id: NodeId) -> Result<&TensorMeta> {
        self.nodes
            .get(id.0)
            .map(|n| &n.meta)
            .ok_or(IrError::InvalidNodeId(id))
    }

    /// Number of nodes added so far.
    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if no nodes have been added.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    fn push_node(&mut self, op: Op, meta: TensorMeta) -> Result<NodeId> {
        meta.validate()?;
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node { id, op, meta });
        Ok(id)
    }

    fn push_inferred(&mut self, op: Op) -> Result<NodeId> {
        for dep in op.inputs() {
            if dep.0 >= self.nodes.len() {
                return Err(IrError::InvalidNodeId(dep));
            }
        }
        let meta = infer_op_meta(&self.nodes, &op, None)?;
        self.push_node(op, meta)
    }

    fn broadcast_pair(&mut self, lhs: NodeId, rhs: NodeId) -> Result<(NodeId, NodeId)> {
        let lhs_shape = self.meta(lhs)?.shape.clone();
        let rhs_shape = self.meta(rhs)?.shape.clone();
        let target = broadcast_shape(&lhs_shape, &rhs_shape)?;
        let lhs = if lhs_shape == target {
            lhs
        } else {
            self.broadcast(lhs, target.clone())?
        };
        let rhs = if rhs_shape == target {
            rhs
        } else {
            self.broadcast(rhs, target)?
        };
        Ok((lhs, rhs))
    }

    /// Add a graph input node with contiguous layout.
    pub fn input(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        dtype: DType,
    ) -> Result<NodeId> {
        dtype.validate()?;
        self.push_node(
            Op::Input { name: name.into() },
            TensorMeta::contiguous(shape, dtype),
        )
    }

    /// Add a model parameter node with contiguous layout.
    pub fn parameter(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        dtype: DType,
        trainable: bool,
    ) -> Result<NodeId> {
        dtype.validate()?;
        self.push_node(
            Op::Parameter {
                name: name.into(),
                trainable,
            },
            TensorMeta::contiguous(shape, dtype),
        )
    }

    /// Add a 0-D scalar `F32` constant node.
    pub fn constant(&mut self, value: f32) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node {
            id,
            op: Op::Constant { value },
            meta: TensorMeta::scalar(DType::F32),
        });
        id
    }

    /// Add a scalar `F32` constant broadcast to `shape` (zero-copy stride-0 view).
    pub fn full(&mut self, value: f32, shape: Vec<usize>) -> Result<NodeId> {
        let c = self.constant(value);
        if shape.is_empty() {
            Ok(c)
        } else {
            self.broadcast(c, shape)
        }
    }

    /// Add a 2D or batched ND GEMM node with optional operand transposes and fused epilogue.
    pub fn gemm(
        &mut self,
        lhs: NodeId,
        rhs: NodeId,
        transpose_lhs: bool,
        transpose_rhs: bool,
        epilogue: GemmEpilogue,
    ) -> Result<NodeId> {
        self.push_inferred(Op::Gemm {
            lhs,
            rhs,
            transpose_lhs,
            transpose_rhs,
            epilogue,
        })
    }

    /// Convenience 2D/batched matrix multiplication (`Gemm` with no transposes and `GemmEpilogue::None`).
    pub fn matmul(&mut self, lhs: NodeId, rhs: NodeId) -> Result<NodeId> {
        self.gemm(lhs, rhs, false, false, GemmEpilogue::None)
    }

    /// Elementwise addition with automatic NumPy-style broadcasting.
    pub fn add(&mut self, lhs: NodeId, rhs: NodeId) -> Result<NodeId> {
        let (lhs, rhs) = self.broadcast_pair(lhs, rhs)?;
        self.push_inferred(Op::Add(lhs, rhs))
    }

    /// Elementwise multiplication with automatic NumPy-style broadcasting.
    pub fn mul(&mut self, lhs: NodeId, rhs: NodeId) -> Result<NodeId> {
        let (lhs, rhs) = self.broadcast_pair(lhs, rhs)?;
        self.push_inferred(Op::Mul(lhs, rhs))
    }

    /// Elementwise maximum with automatic NumPy-style broadcasting.
    pub fn max(&mut self, lhs: NodeId, rhs: NodeId) -> Result<NodeId> {
        let (lhs, rhs) = self.broadcast_pair(lhs, rhs)?;
        self.push_inferred(Op::Max(lhs, rhs))
    }

    /// Convenience subtraction decomposed into `Add(lhs, Neg(rhs))`.
    pub fn sub(&mut self, lhs: NodeId, rhs: NodeId) -> Result<NodeId> {
        let neg_rhs = self.neg(rhs)?;
        self.add(lhs, neg_rhs)
    }

    /// Convenience division decomposed into `Mul(lhs, Recip(rhs))`.
    pub fn div(&mut self, lhs: NodeId, rhs: NodeId) -> Result<NodeId> {
        let inv_rhs = self.recip(rhs)?;
        self.mul(lhs, inv_rhs)
    }

    /// Elementwise negation.
    pub fn neg(&mut self, input: NodeId) -> Result<NodeId> {
        self.push_inferred(Op::Neg(input))
    }

    /// Elementwise reciprocal (`1 / x`).
    pub fn recip(&mut self, input: NodeId) -> Result<NodeId> {
        self.push_inferred(Op::Recip(input))
    }

    /// Elementwise exponential (`exp(x)`).
    pub fn exp(&mut self, input: NodeId) -> Result<NodeId> {
        self.push_inferred(Op::Exp(input))
    }

    /// Elementwise natural logarithm (`ln(x)`).
    pub fn log(&mut self, input: NodeId) -> Result<NodeId> {
        self.push_inferred(Op::Log(input))
    }

    /// Elementwise reciprocal square root (`1 / sqrt(x)`).
    pub fn rsqrt(&mut self, input: NodeId) -> Result<NodeId> {
        self.push_inferred(Op::Rsqrt(input))
    }

    /// Elementwise dtype conversion (including `Q4Block` quantization/dequantization).
    pub fn cast(&mut self, input: NodeId, to: DType) -> Result<NodeId> {
        self.push_inferred(Op::Cast { input, to })
    }

    /// Elementwise ternary select (`cond != 0 ? on_true : on_false`) with automatic broadcasting.
    pub fn where_op(
        &mut self,
        cond: NodeId,
        on_true: NodeId,
        on_false: NodeId,
    ) -> Result<NodeId> {
        let c_shape = self.meta(cond)?.shape.clone();
        let t_shape = self.meta(on_true)?.shape.clone();
        let f_shape = self.meta(on_false)?.shape.clone();
        let ct = broadcast_shape(&c_shape, &t_shape)?;
        let target = broadcast_shape(&ct, &f_shape)?;
        let cond = if c_shape == target {
            cond
        } else {
            self.broadcast(cond, target.clone())?
        };
        let on_true = if t_shape == target {
            on_true
        } else {
            self.broadcast(on_true, target.clone())?
        };
        let on_false = if f_shape == target {
            on_false
        } else {
            self.broadcast(on_false, target)?
        };
        self.push_inferred(Op::Where {
            cond,
            on_true,
            on_false,
        })
    }

    /// Sum reduction over `axes`.
    pub fn sum(&mut self, input: NodeId, axes: Vec<usize>, keep_dims: bool) -> Result<NodeId> {
        self.push_inferred(Op::Sum {
            input,
            axes,
            keep_dims,
        })
    }

    /// Maximum reduction over `axes`.
    pub fn max_reduce(
        &mut self,
        input: NodeId,
        axes: Vec<usize>,
        keep_dims: bool,
    ) -> Result<NodeId> {
        self.push_inferred(Op::MaxReduce {
            input,
            axes,
            keep_dims,
        })
    }

    /// Zero-copy `reshape` view.
    pub fn reshape(&mut self, input: NodeId, shape: Vec<usize>) -> Result<NodeId> {
        self.push_inferred(Op::Reshape { input, shape })
    }

    /// Zero-copy `permute` view.
    pub fn permute(&mut self, input: NodeId, dims: Vec<usize>) -> Result<NodeId> {
        self.push_inferred(Op::Permute { input, dims })
    }

    /// Zero-copy `slice` view.
    pub fn slice(&mut self, input: NodeId, ranges: Vec<(usize, usize)>) -> Result<NodeId> {
        self.push_inferred(Op::Slice { input, ranges })
    }

    /// Zero-copy `broadcast` view.
    pub fn broadcast(&mut self, input: NodeId, shape: Vec<usize>) -> Result<NodeId> {
        self.push_inferred(Op::Broadcast { input, shape })
    }

    /// Constant padding along each axis `(before, after)` with `value` (exact adjoint of `Slice`).
    pub fn pad(
        &mut self,
        input: NodeId,
        padding: Vec<(usize, usize)>,
        value: f32,
    ) -> Result<NodeId> {
        self.push_inferred(Op::Pad {
            input,
            padding,
            value,
        })
    }

    /// Pipeline-stage boundary compression op.
    pub fn boundary_export(
        &mut self,
        input: NodeId,
        compress_to: DType,
        scale: f32,
    ) -> Result<NodeId> {
        self.push_inferred(Op::BoundaryExport {
            input,
            compress_to,
            scale,
        })
    }

    /// Pipeline-stage boundary decompression op.
    pub fn boundary_import(
        &mut self,
        input: NodeId,
        decompress_from: DType,
        output_dtype: DType,
        scale: f32,
    ) -> Result<NodeId> {
        self.push_inferred(Op::BoundaryImport {
            input,
            decompress_from,
            output_dtype,
            scale,
        })
    }

    /// Finalize and validate the static [`Graph`] with the given `outputs`.
    pub fn build(self, outputs: Vec<NodeId>) -> Result<Graph> {
        Graph::from_parts(self.nodes, outputs)
    }
}

fn validate_scale(scale: f32) -> Result<()> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(IrError::InvalidScale { scale });
    }
    Ok(())
}

fn validate_reduction(
    in_meta: &TensorMeta,
    axes: &[usize],
    keep_dims: bool,
    op_name: &'static str,
) -> Result<TensorMeta> {
    if !in_meta.dtype.is_float() {
        return Err(IrError::UnsupportedDType {
            op: op_name,
            dtype: in_meta.dtype,
        });
    }
    if axes.is_empty() {
        return Err(IrError::EmptyReductionAxes);
    }
    let rank = in_meta.rank();
    let mut reduced = vec![false; rank];
    for &axis in axes {
        if axis >= rank {
            return Err(IrError::InvalidAxis { axis, rank });
        }
        if reduced[axis] {
            return Err(IrError::DuplicateAxis { axis });
        }
        reduced[axis] = true;
    }
    let mut out_shape = Vec::with_capacity(rank);
    for (i, &dim) in in_meta.shape.iter().enumerate() {
        if reduced[i] {
            if keep_dims {
                out_shape.push(1);
            }
        } else {
            out_shape.push(dim);
        }
    }
    Ok(TensorMeta::contiguous(out_shape, in_meta.dtype))
}

/// Infer expected output [`TensorMeta`] for `op` given preceding `nodes`.
///
/// For source ops (`Input`, `Parameter`, `Constant`), `existing_meta` is validated and returned.
fn infer_op_meta(
    nodes: &[Node],
    op: &Op,
    existing_meta: Option<&TensorMeta>,
) -> Result<TensorMeta> {
    match op {
        Op::Input { .. } | Op::Parameter { .. } => {
            let m = existing_meta.ok_or_else(|| {
                IrError::ValidationError("source op requires explicit metadata".into())
            })?;
            m.validate()?;
            Ok(m.clone())
        }
        Op::Constant { .. } => {
            let m = existing_meta.ok_or_else(|| {
                IrError::ValidationError("constant op requires explicit metadata".into())
            })?;
            m.validate()?;
            if m.dtype != DType::F32 {
                return Err(IrError::UnsupportedDType {
                    op: "Constant",
                    dtype: m.dtype,
                });
            }
            if m.offset != 0 || !m.is_contiguous() {
                return Err(IrError::NonContiguous { op: "Constant" });
            }
            Ok(m.clone())
        }
        Op::Gemm {
            lhs,
            rhs,
            transpose_lhs,
            transpose_rhs,
            epilogue,
        } => {
            let lhs_meta = &nodes[lhs.0].meta;
            let rhs_meta = &nodes[rhs.0].meta;
            if lhs_meta.rank() < 2 || rhs_meta.rank() < 2 {
                return Err(IrError::InvalidGemm {
                    reason: format!(
                        "GEMM operands must have rank >= 2, got lhs rank {} and rhs rank {}",
                        lhs_meta.rank(),
                        rhs_meta.rank()
                    ),
                });
            }
            let lr = lhs_meta.rank();
            let rr = rhs_meta.rank();
            let (m, k_l) = if *transpose_lhs {
                (lhs_meta.shape[lr - 1], lhs_meta.shape[lr - 2])
            } else {
                (lhs_meta.shape[lr - 2], lhs_meta.shape[lr - 1])
            };
            let (k_r, n) = if *transpose_rhs {
                (rhs_meta.shape[rr - 1], rhs_meta.shape[rr - 2])
            } else {
                (rhs_meta.shape[rr - 2], rhs_meta.shape[rr - 1])
            };
            if k_l != k_r {
                return Err(IrError::InvalidGemm {
                    reason: format!(
                        "inner K dimensions mismatch: lhs K={k_l} vs rhs K={k_r} (lhs={:?}, rhs={:?}, trans_lhs={transpose_lhs}, trans_rhs={transpose_rhs})",
                        lhs_meta.shape, rhs_meta.shape
                    ),
                });
            }
            let out_batch = broadcast_shape(&lhs_meta.shape[..lr - 2], &rhs_meta.shape[..rr - 2])?;
            let mut out_shape = out_batch;
            out_shape.push(m);
            out_shape.push(n);

            // Validate epilogue
            if let Some(bias_id) = epilogue.bias_node() {
                let bias_meta = &nodes[bias_id.0].meta;
                if bias_meta.dtype.is_q4() {
                    return Err(IrError::UnsupportedDType {
                        op: "Gemm::Bias",
                        dtype: bias_meta.dtype,
                    });
                }
                let bcast = broadcast_shape(&bias_meta.shape, &out_shape)?;
                if bcast != out_shape {
                    return Err(IrError::InvalidGemm {
                        reason: format!(
                            "bias shape {:?} cannot broadcast into GEMM output shape {:?}",
                            bias_meta.shape, out_shape
                        ),
                    });
                }
            }
            match *epilogue {
                GemmEpilogue::Cast { to } | GemmEpilogue::BiasCast { to, .. } => to.validate()?,
                GemmEpilogue::BoundaryExport { compress_to, scale } => {
                    compress_to.validate()?;
                    validate_scale(scale)?;
                }
                GemmEpilogue::None
                | GemmEpilogue::Bias { .. }
                | GemmEpilogue::SiLU
                | GemmEpilogue::BiasSiLU { .. } => {}
            }
            Ok(TensorMeta::contiguous(out_shape, epilogue.output_dtype()))
        }
        Op::Add(a, b) | Op::Mul(a, b) | Op::Max(a, b) => {
            let op_name = match op {
                Op::Add(_, _) => "Add",
                Op::Mul(_, _) => "Mul",
                Op::Max(_, _) => "Max",
                _ => unreachable!(),
            };
            let ma = &nodes[a.0].meta;
            let mb = &nodes[b.0].meta;
            if !ma.dtype.is_float() {
                return Err(IrError::UnsupportedDType {
                    op: op_name,
                    dtype: ma.dtype,
                });
            }
            if ma.dtype != mb.dtype {
                return Err(IrError::DTypeMismatch {
                    expected: ma.dtype,
                    actual: mb.dtype,
                });
            }
            if ma.shape != mb.shape {
                return Err(IrError::ShapeMismatch {
                    expected: ma.shape.clone(),
                    actual: mb.shape.clone(),
                });
            }
            Ok(TensorMeta::contiguous(ma.shape.clone(), ma.dtype))
        }
        Op::Neg(x) | Op::Recip(x) | Op::Exp(x) | Op::Log(x) | Op::Rsqrt(x) => {
            let op_name = match op {
                Op::Neg(_) => "Neg",
                Op::Recip(_) => "Recip",
                Op::Exp(_) => "Exp",
                Op::Log(_) => "Log",
                Op::Rsqrt(_) => "Rsqrt",
                _ => unreachable!(),
            };
            let mx = &nodes[x.0].meta;
            if !mx.dtype.is_float() {
                return Err(IrError::UnsupportedDType {
                    op: op_name,
                    dtype: mx.dtype,
                });
            }
            Ok(TensorMeta::contiguous(mx.shape.clone(), mx.dtype))
        }
        Op::Cast { input, to } => {
            to.validate()?;
            let mx = &nodes[input.0].meta;
            Ok(TensorMeta::contiguous(mx.shape.clone(), *to))
        }
        Op::Where {
            cond,
            on_true,
            on_false,
        } => {
            let mc = &nodes[cond.0].meta;
            let mt = &nodes[on_true.0].meta;
            let mf = &nodes[on_false.0].meta;
            if mc.dtype.is_q4() {
                return Err(IrError::UnsupportedDType {
                    op: "Where::cond",
                    dtype: mc.dtype,
                });
            }
            if mt.dtype.is_q4() {
                return Err(IrError::UnsupportedDType {
                    op: "Where",
                    dtype: mt.dtype,
                });
            }
            if mt.dtype != mf.dtype {
                return Err(IrError::DTypeMismatch {
                    expected: mt.dtype,
                    actual: mf.dtype,
                });
            }
            if mc.shape != mt.shape {
                return Err(IrError::ShapeMismatch {
                    expected: mt.shape.clone(),
                    actual: mc.shape.clone(),
                });
            }
            if mf.shape != mt.shape {
                return Err(IrError::ShapeMismatch {
                    expected: mt.shape.clone(),
                    actual: mf.shape.clone(),
                });
            }
            Ok(TensorMeta::contiguous(mt.shape.clone(), mt.dtype))
        }
        Op::Sum {
            input,
            axes,
            keep_dims,
        } => validate_reduction(&nodes[input.0].meta, axes, *keep_dims, "Sum"),
        Op::MaxReduce {
            input,
            axes,
            keep_dims,
        } => validate_reduction(&nodes[input.0].meta, axes, *keep_dims, "MaxReduce"),
        Op::Reshape { input, shape } => nodes[input.0].meta.reshape(shape.clone()),
        Op::Permute { input, dims } => nodes[input.0].meta.permute(dims),
        Op::Slice { input, ranges } => nodes[input.0].meta.slice(ranges),
        Op::Broadcast { input, shape } => nodes[input.0].meta.broadcast_to(shape.clone()),
        Op::Pad {
            input,
            padding,
            value,
        } => {
            let in_meta = &nodes[input.0].meta;
            if in_meta.dtype.is_q4() {
                return Err(IrError::UnsupportedDType {
                    op: "Pad",
                    dtype: in_meta.dtype,
                });
            }
            if padding.len() != in_meta.rank() {
                return Err(IrError::InvalidShape {
                    reason: format!(
                        "pad requires {} padding pairs for rank-{}, got {}",
                        in_meta.rank(),
                        in_meta.rank(),
                        padding.len()
                    ),
                });
            }
            if !value.is_finite() {
                return Err(IrError::ValidationError(format!(
                    "pad value must be finite, got {value}"
                )));
            }
            let mut out_shape = Vec::with_capacity(in_meta.rank());
            for (&dim, &(before, after)) in in_meta.shape.iter().zip(padding.iter()) {
                let new_dim = before
                    .checked_add(dim)
                    .and_then(|v| v.checked_add(after))
                    .ok_or_else(|| IrError::InvalidShape {
                        reason: format!("pad dimension overflow on ({before} + {dim} + {after})"),
                    })?;
                out_shape.push(new_dim);
            }
            Ok(TensorMeta::contiguous(out_shape, in_meta.dtype))
        }
        Op::BoundaryExport {
            input,
            compress_to,
            scale,
        } => {
            compress_to.validate()?;
            validate_scale(*scale)?;
            let mx = &nodes[input.0].meta;
            if !mx.dtype.is_float() {
                return Err(IrError::UnsupportedDType {
                    op: "BoundaryExport",
                    dtype: mx.dtype,
                });
            }
            Ok(TensorMeta::contiguous(mx.shape.clone(), *compress_to))
        }
        Op::BoundaryImport {
            input,
            decompress_from,
            output_dtype,
            scale,
        } => {
            decompress_from.validate()?;
            output_dtype.validate()?;
            validate_scale(*scale)?;
            let mx = &nodes[input.0].meta;
            if mx.dtype != *decompress_from {
                return Err(IrError::DTypeMismatch {
                    expected: *decompress_from,
                    actual: mx.dtype,
                });
            }
            if !output_dtype.is_float() {
                return Err(IrError::UnsupportedDType {
                    op: "BoundaryImport",
                    dtype: *output_dtype,
                });
            }
            Ok(TensorMeta::contiguous(mx.shape.clone(), *output_dtype))
        }
    }
}
