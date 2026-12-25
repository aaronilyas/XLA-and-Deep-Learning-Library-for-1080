//! Dead Code Elimination (DCE) pass for static [`Graph`]s.
//!
//! Performs backward reachability from [`Graph::outputs`] and compacts live nodes in
//! topological order while remapping every [`NodeId`] reference (including fused
//! [`GemmEpilogue`] bias operands).

use crate::error::Result;
use crate::graph::Graph;
use crate::op::{GemmEpilogue, Node, NodeId, Op};

/// Result of running [`eliminate_dead_code`] on a [`Graph`].
#[derive(Debug, Clone, PartialEq)]
pub struct DceResult {
    /// Validated compacted graph containing only nodes reachable from `graph.outputs()`.
    pub graph: Graph,
    /// Mapping from each original `NodeId(old)` to its compacted `Some(NodeId(new))`
    /// or `None` if removed.
    pub old_to_new: Vec<Option<NodeId>>,
    /// Mapping from each compacted `NodeId(new)` back to its original `NodeId(old)`.
    pub new_to_old: Vec<NodeId>,
    /// Number of dead nodes removed.
    pub removed_count: usize,
}

fn remap_id(id: NodeId, old_to_new: &[Option<NodeId>]) -> NodeId {
    old_to_new[id.0].expect("live node dependency must be live")
}

fn remap_epilogue(epilogue: &GemmEpilogue, old_to_new: &[Option<NodeId>]) -> GemmEpilogue {
    match *epilogue {
        GemmEpilogue::None => GemmEpilogue::None,
        GemmEpilogue::Bias { bias } => GemmEpilogue::Bias {
            bias: remap_id(bias, old_to_new),
        },
        GemmEpilogue::SiLU => GemmEpilogue::SiLU,
        GemmEpilogue::BiasSiLU { bias } => GemmEpilogue::BiasSiLU {
            bias: remap_id(bias, old_to_new),
        },
        GemmEpilogue::Cast { to } => GemmEpilogue::Cast { to },
        GemmEpilogue::BiasCast { bias, to } => GemmEpilogue::BiasCast {
            bias: remap_id(bias, old_to_new),
            to,
        },
        GemmEpilogue::BoundaryExport { compress_to, scale } => {
            GemmEpilogue::BoundaryExport { compress_to, scale }
        }
    }
}

fn remap_op(op: &Op, old_to_new: &[Option<NodeId>]) -> Op {
    match op {
        Op::Input { name } => Op::Input { name: name.clone() },
        Op::Parameter { name, trainable } => Op::Parameter {
            name: name.clone(),
            trainable: *trainable,
        },
        Op::Constant { value } => Op::Constant { value: *value },
        Op::Gemm {
            lhs,
            rhs,
            transpose_lhs,
            transpose_rhs,
            epilogue,
        } => Op::Gemm {
            lhs: remap_id(*lhs, old_to_new),
            rhs: remap_id(*rhs, old_to_new),
            transpose_lhs: *transpose_lhs,
            transpose_rhs: *transpose_rhs,
            epilogue: remap_epilogue(epilogue, old_to_new),
        },
        Op::Add(a, b) => Op::Add(remap_id(*a, old_to_new), remap_id(*b, old_to_new)),
        Op::Mul(a, b) => Op::Mul(remap_id(*a, old_to_new), remap_id(*b, old_to_new)),
        Op::Max(a, b) => Op::Max(remap_id(*a, old_to_new), remap_id(*b, old_to_new)),
        Op::Neg(x) => Op::Neg(remap_id(*x, old_to_new)),
        Op::Recip(x) => Op::Recip(remap_id(*x, old_to_new)),
        Op::Exp(x) => Op::Exp(remap_id(*x, old_to_new)),
        Op::Log(x) => Op::Log(remap_id(*x, old_to_new)),
        Op::Rsqrt(x) => Op::Rsqrt(remap_id(*x, old_to_new)),
        Op::Cast { input, to } => Op::Cast {
            input: remap_id(*input, old_to_new),
            to: *to,
        },
        Op::Where {
            cond,
            on_true,
            on_false,
        } => Op::Where {
            cond: remap_id(*cond, old_to_new),
            on_true: remap_id(*on_true, old_to_new),
            on_false: remap_id(*on_false, old_to_new),
        },
        Op::Sum {
            input,
            axes,
            keep_dims,
        } => Op::Sum {
            input: remap_id(*input, old_to_new),
            axes: axes.clone(),
            keep_dims: *keep_dims,
        },
        Op::MaxReduce {
            input,
            axes,
            keep_dims,
        } => Op::MaxReduce {
            input: remap_id(*input, old_to_new),
            axes: axes.clone(),
            keep_dims: *keep_dims,
        },
        Op::Reshape { input, shape } => Op::Reshape {
            input: remap_id(*input, old_to_new),
            shape: shape.clone(),
        },
        Op::Permute { input, dims } => Op::Permute {
            input: remap_id(*input, old_to_new),
            dims: dims.clone(),
        },
        Op::Slice { input, ranges } => Op::Slice {
            input: remap_id(*input, old_to_new),
            ranges: ranges.clone(),
        },
        Op::Broadcast { input, shape } => Op::Broadcast {
            input: remap_id(*input, old_to_new),
            shape: shape.clone(),
        },
        Op::Pad {
            input,
            padding,
            value,
        } => Op::Pad {
            input: remap_id(*input, old_to_new),
            padding: padding.clone(),
            value: *value,
        },
        Op::BoundaryExport {
            input,
            compress_to,
            scale,
        } => Op::BoundaryExport {
            input: remap_id(*input, old_to_new),
            compress_to: *compress_to,
            scale: *scale,
        },
        Op::BoundaryImport {
            input,
            decompress_from,
            output_dtype,
            scale,
        } => Op::BoundaryImport {
            input: remap_id(*input, old_to_new),
            decompress_from: *decompress_from,
            output_dtype: *output_dtype,
            scale: *scale,
        },
    }
}

/// Eliminate all nodes not reachable backward from `graph.outputs()`.
///
/// If `graph.outputs()` is empty, returns an empty valid [`Graph`] with
/// `removed_count == graph.nodes().len()`.
pub fn eliminate_dead_code(graph: &Graph) -> Result<DceResult> {
    graph.validate()?;
    let n = graph.nodes().len();
    let mut live = vec![false; n];
    let mut stack = Vec::new();

    for &out in graph.outputs() {
        if !live[out.0] {
            live[out.0] = true;
            stack.push(out);
        }
    }

    while let Some(id) = stack.pop() {
        for dep in graph.node(id).inputs() {
            if !live[dep.0] {
                live[dep.0] = true;
                stack.push(dep);
            }
        }
    }

    let mut old_to_new = vec![None; n];
    let mut new_to_old = Vec::new();
    let mut new_nodes = Vec::new();

    for (old_idx, node) in graph.nodes().iter().enumerate() {
        if !live[old_idx] {
            continue;
        }
        let new_id = NodeId(new_nodes.len());
        old_to_new[old_idx] = Some(new_id);
        new_to_old.push(NodeId(old_idx));
        let new_op = remap_op(&node.op, &old_to_new);
        new_nodes.push(Node {
            id: new_id,
            op: new_op,
            meta: node.meta.clone(),
        });
    }

    let new_outputs: Vec<NodeId> = graph
        .outputs()
        .iter()
        .map(|&out| remap_id(out, &old_to_new))
        .collect();

    let removed_count = n - new_nodes.len();
    let new_graph = Graph::from_parts(new_nodes, new_outputs)?;

    Ok(DceResult {
        graph: new_graph,
        old_to_new,
        new_to_old,
        removed_count,
    })
}

impl Graph {
    /// Run dead code elimination on this graph, returning a compacted validated [`Graph`]
    /// and bidirectional [`NodeId`] remapping tables.
    pub fn eliminate_dead_code(&self) -> Result<DceResult> {
        eliminate_dead_code(self)
    }
}
