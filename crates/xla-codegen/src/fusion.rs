//! Greedy graph fusion and pattern-matching pass (`fuse_graph`) for `xla_ir::Graph`.
//!
//! Transforms a static SSA [`xla_ir::Graph`] into a topologically ordered [`FusedPlan`] of
//! GPU execution stages:
//! - Zero-copy view folding (`Reshape`, `Permute`, `Slice`, `Broadcast`) resolving logical
//!   views to `(base_node, TensorMeta)` and folding `Constant`s as inline FP32 literals.
//! - High-level fused pattern matchers (matched largest-first):
//!   - **CrossEntropy** (`-Sum(target * log_softmax(logits), axis=last)` — 1-pass online,
//!     never materializes `[rows, vocab]` probabilities or log-probabilities).
//!   - **LogSoftmax** (`x - m - Log(Sum(Exp(x - m)))` or `Log(Softmax(x))`).
//!   - **Softmax** (`MaxReduce -> Sub -> Exp -> Sum -> Div`, optional elementwise prologue &
//!     trailing `Cast`/`BoundaryExport`).
//!   - **RMSNorm** (`x -> x^2 -> Sum -> *inv_d -> +eps -> Rsqrt -> *x`, optional residual add
//!     prologue, optional affine weight, optional trailing `Cast`/`BoundaryExport`).
//! - **GEMM epilogue & `BoundaryExport` folding** into `GemmF32Kernel` / `GemmQ4Kernel`'s
//!   [`EpilogueKind`], plus automatic materialization of non-contiguous / non-F32 GEMM inputs.
//! - **General `FusedReduction`** (`Sum` / `MaxReduce`) with single-use elementwise + view +
//!   `BoundaryImport` prologue AND single-use elementwise + `Cast` + `BoundaryExport` epilogue,
//!   for both inner-contiguous and arbitrary/non-inner axes.
//! - **Greedy `FusedElementwise` clustering** collapsing maximal connected cycle-free
//!   same-shape elementwise DAGs into multi-output grid-stride PTX kernels.
//! - **`Q4Quantize` / `Q4Dequantize`** stages for `DType::Q4Block` conversions & boundaries.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use xla_ir::{DType, GemmEpilogue, Graph, NodeId, Op, TensorMeta};

use crate::epilogue::EpilogueKind;
use crate::error::{CodegenError, Result};

/// Maximum scalar ops inside a single `FusedElementwise` kernel (keeps I-cache `< 8 KB`
/// and registers `<= 64`).
const MAX_EW_CLUSTER_OPS: usize = 64;
/// Maximum distinct external tensor inputs in a single `FusedElementwise` kernel.
const MAX_EW_CLUSTER_INPUTS: usize = 12;
/// Maximum distinct outputs in a single `FusedElementwise` kernel.
const MAX_EW_CLUSTER_OUTPUTS: usize = 6;
/// Maximum scalar ops in a fused reduction/softmax prologue.
const MAX_PROLOGUE_OPS: usize = 24;
/// Maximum external inputs in a fused reduction prologue.
const MAX_PROLOGUE_INPUTS: usize = 8;
/// Maximum scalar ops in a fused reduction epilogue.
const MAX_EPILOGUE_OPS: usize = 16;
/// Maximum external inputs in a fused reduction epilogue.
const MAX_EPILOGUE_INPUTS: usize = 4;

/// Logical view resolved through zero-copy chains of `Reshape`/`Permute`/`Slice`/`Broadcast`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedView {
    /// Physical backing node (never a view op).
    pub base: NodeId,
    /// Logical metadata (`shape`, `strides`, `offset`, `dtype`) relative to `base`.
    pub meta: TensorMeta,
}

/// Fused output dtype conversion or boundary compression epilogue for reduction/norm kernels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OutputEpilogue {
    /// Store FP32 directly.
    None,
    /// Cast FP32 to `F16` (round-to-nearest-even) or `I8` (round-half-away-from-zero).
    Cast { to: DType },
    /// Pipeline boundary export (`F32`, `F16`, or `I8` with `round(x / scale).clamp(-128, 127)`).
    BoundaryExport { compress_to: DType, scale: f32 },
}

impl OutputEpilogue {
    /// Output storage [`DType`] written by this epilogue.
    #[inline]
    pub const fn output_dtype(self) -> DType {
        match self {
            OutputEpilogue::None => DType::F32,
            OutputEpilogue::Cast { to } => to,
            OutputEpilogue::BoundaryExport { compress_to, .. } => compress_to,
        }
    }

    /// Output element byte width (`4` for F32, `2` for F16, `1` for I8).
    #[inline]
    pub const fn output_elem_bytes(self) -> usize {
        match self.output_dtype() {
            DType::F32 => 4,
            DType::F16 => 2,
            DType::I8 => 1,
            DType::Q4Block { .. } => unreachable!(),
        }
    }

    /// Returns `Some(scale)` when exporting to `I8` with a scale factor.
    #[inline]
    pub const fn i8_scale(self) -> Option<f32> {
        match self {
            OutputEpilogue::Cast { to: DType::I8 } => Some(1.0),
            OutputEpilogue::BoundaryExport {
                compress_to: DType::I8,
                scale,
            } => Some(scale),
            _ => None,
        }
    }

    /// Returns `true` if this epilogue folds a `BoundaryExport` node.
    #[inline]
    pub const fn is_boundary_export(self) -> bool {
        matches!(self, OutputEpilogue::BoundaryExport { .. })
    }
}

/// Padding bounds and fill value applied during a predicated load in [`FusedElementwiseStage`].
#[derive(Debug, Clone, PartialEq)]
pub struct PadSpec {
    pub padding: Vec<(usize, usize)>,
    pub in_shape: Vec<usize>,
    pub value: f32,
}

/// External tensor buffer read by a fused scalar DAG.
#[derive(Debug, Clone, PartialEq)]
pub struct ExternalInput {
    /// Physical backing node ID (graph node or synthetic materialized buffer).
    pub node_id: NodeId,
    /// Logical view metadata addressing into `node_id`.
    pub meta: TensorMeta,
    /// Optional constant-padding bounds applied on load (used for fused `Op::Pad`).
    pub pad: Option<PadSpec>,
}

/// Single scalar SSA operation evaluated in FP32 inside a fused PTX kernel.
#[derive(Debug, Clone, PartialEq)]
pub enum ScalarOp {
    /// Load element from `inputs[input_idx]` (promoted to FP32).
    Load { input_idx: usize },
    /// Reference to the primary reduced scalar value (used inside reduction epilogues).
    ReduceVal,
    /// Inline FP32 constant literal.
    Const(f32),
    Add(usize, usize),
    Mul(usize, usize),
    Max(usize, usize),
    Neg(usize),
    Recip(usize),
    Exp(usize),
    Log(usize),
    Rsqrt(usize),
    Where {
        cond: usize,
        on_true: usize,
        on_false: usize,
    },
    /// Quantize/round FP32 value to `to` (`F32`/`F16`/`I8`) and back to FP32.
    Cast { src: usize, to: DType },
    /// BoundaryExport rounding semantics in FP32.
    BoundaryExport {
        src: usize,
        compress_to: DType,
        scale: f32,
    },
    /// BoundaryImport decompression applied to a loaded value.
    BoundaryImport {
        src: usize,
        decompress_from: DType,
        output_dtype: DType,
        scale: f32,
    },
}

/// Self-contained scalar DAG evaluated per element inside a fused kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct ScalarDag {
    pub inputs: Vec<ExternalInput>,
    pub ops: Vec<ScalarOp>,
    /// SSA index in `ops` that produces the primary output (used by prologues/epilogues).
    pub root: usize,
}

/// One output buffer written by a [`FusedElementwiseStage`].
#[derive(Debug, Clone, PartialEq)]
pub struct ElementwiseOutput {
    pub node_id: NodeId,
    /// SSA index in `ops` producing the FP32 value to store.
    pub src_ssa: usize,
    /// Final conversion / export applied on store.
    pub epilogue: OutputEpilogue,
}

/// Fused elementwise kernel stage (single or multi-output, identical logical shape).
#[derive(Debug, Clone, PartialEq)]
pub struct FusedElementwiseStage {
    pub shape: Vec<usize>,
    pub inputs: Vec<ExternalInput>,
    pub ops: Vec<ScalarOp>,
    pub outputs: Vec<ElementwiseOutput>,
    /// Number of `BoundaryExport` nodes fused with preceding compute ops in this stage.
    pub boundary_exports_fused: usize,
}

/// Q4 block quantization stage (`F32`/`F16` -> `Q4Block { group_size }`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Q4QuantizeStage {
    pub input: NodeId,
    pub input_dtype: DType,
    pub output: NodeId,
    pub shape: Vec<usize>,
    pub group_size: usize,
    pub is_boundary_export: bool,
}

/// Q4 block dequantization stage (`Q4Block { group_size }` -> `F32`/`F16`/`I8`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Q4DequantizeStage {
    pub input: NodeId,
    pub output: NodeId,
    pub shape: Vec<usize>,
    pub group_size: usize,
    pub output_dtype: DType,
}

/// Fused `RMSNorm` stage.
#[derive(Debug, Clone, PartialEq)]
pub struct RmsNormStage {
    pub x: NodeId,
    pub residual: Option<NodeId>,
    /// If `Some`, also writes `x + residual` to this output node (skip connection).
    pub residual_out: Option<NodeId>,
    pub weight: Option<NodeId>,
    pub output: NodeId,
    pub shape: Vec<usize>,
    pub num_rows: usize,
    pub row_len: usize,
    pub inv_d: f32,
    pub eps: f32,
    pub epilogue: OutputEpilogue,
}

/// Fused `Softmax` stage.
#[derive(Debug, Clone, PartialEq)]
pub struct SoftmaxStage {
    /// Elementwise prologue producing the logits `[..., row_len]` to softmax (at minimum a
    /// single `Load` from `x`, or e.g. `x * scale + mask`).
    pub prologue: ScalarDag,
    pub output: NodeId,
    pub shape: Vec<usize>,
    pub num_rows: usize,
    pub row_len: usize,
    pub epilogue: OutputEpilogue,
}

/// Fused 1-pass online `CrossEntropy` stage (`-sum(target * log_softmax(logits), axis=-1)`).
#[derive(Debug, Clone, PartialEq)]
pub struct CrossEntropyStage {
    pub logits: NodeId,
    pub target: NodeId,
    pub output: NodeId,
    pub out_shape: Vec<usize>,
    pub num_rows: usize,
    pub vocab_size: usize,
    /// Optional scalar multiplier applied to each row's cross-entropy (default `1.0`).
    pub scale: f32,
    pub epilogue: OutputEpilogue,
}

/// Fused `LogSoftmax` stage (`x - max(x) - log(sum(exp(x - max(x))))`).
#[derive(Debug, Clone, PartialEq)]
pub struct LogSoftmaxStage {
    pub input: NodeId,
    pub output: NodeId,
    pub shape: Vec<usize>,
    pub num_rows: usize,
    pub row_len: usize,
    pub epilogue: OutputEpilogue,
}

/// Reduction operator kind for [`GeneralReductionStage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceKind {
    Sum,
    Max,
}

/// General fused `Sum` or `MaxReduce` stage with optional prologue & epilogue.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneralReductionStage {
    pub kind: ReduceKind,
    pub in_shape: Vec<usize>,
    pub out_shape: Vec<usize>,
    /// Sorted unique reduced axes.
    pub axes: Vec<usize>,
    pub prologue: ScalarDag,
    /// Post-reduction scalar DAG starting from `ScalarOp::ReduceVal` (if `None`, identity).
    pub epilogue_dag: Option<ScalarDag>,
    pub output_epilogue: OutputEpilogue,
    pub output: NodeId,
}

/// Fused FP32 or Q4 GEMM stage lowered to `GemmF32Kernel` or `GemmQ4Kernel`.
#[derive(Debug, Clone, PartialEq)]
pub struct GemmStage {
    pub lhs: NodeId,
    pub rhs: NodeId,
    pub bias: Option<NodeId>,
    pub output: NodeId,
    pub transpose_lhs: bool,
    pub transpose_rhs: bool,
    pub epilogue: EpilogueKind,
    /// `Some(group_size)` if `rhs` is `DType::Q4Block { group_size }` (`GemmQ4Kernel`).
    pub q4_group_size: Option<usize>,
    pub batch: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub batch_stride_a_bytes: u64,
    pub batch_stride_b_bytes: u64,
    pub batch_stride_c_bytes: u64,
    pub out_shape: Vec<usize>,
    pub boundary_export_fused: bool,
}

/// One executable GPU stage in a [`FusedPlan`].
#[derive(Debug, Clone, PartialEq)]
pub enum FusedStage {
    Gemm(GemmStage),
    Elementwise(FusedElementwiseStage),
    Q4Quantize(Q4QuantizeStage),
    Q4Dequantize(Q4DequantizeStage),
    RmsNorm(RmsNormStage),
    Softmax(SoftmaxStage),
    CrossEntropy(CrossEntropyStage),
    LogSoftmax(LogSoftmaxStage),
    GeneralReduction(GeneralReductionStage),
}

impl FusedStage {
    /// All physical node IDs produced (written to VRAM) by this stage.
    pub fn outputs(&self) -> Vec<NodeId> {
        match self {
            FusedStage::Gemm(s) => vec![s.output],
            FusedStage::Elementwise(s) => s.outputs.iter().map(|o| o.node_id).collect(),
            FusedStage::Q4Quantize(s) => vec![s.output],
            FusedStage::Q4Dequantize(s) => vec![s.output],
            FusedStage::RmsNorm(s) => {
                let mut v = vec![s.output];
                if let Some(ro) = s.residual_out {
                    v.push(ro);
                }
                v
            }
            FusedStage::Softmax(s) => vec![s.output],
            FusedStage::CrossEntropy(s) => vec![s.output],
            FusedStage::LogSoftmax(s) => vec![s.output],
            FusedStage::GeneralReduction(s) => vec![s.output],
        }
    }

    /// All physical node IDs read from VRAM by this stage.
    pub fn input_nodes(&self) -> Vec<NodeId> {
        let mut out = Vec::new();
        match self {
            FusedStage::Gemm(s) => {
                out.push(s.lhs);
                out.push(s.rhs);
                if let Some(b) = s.bias {
                    out.push(b);
                }
            }
            FusedStage::Elementwise(s) => {
                for inp in &s.inputs {
                    out.push(inp.node_id);
                }
            }
            FusedStage::Q4Quantize(s) => out.push(s.input),
            FusedStage::Q4Dequantize(s) => out.push(s.input),
            FusedStage::RmsNorm(s) => {
                out.push(s.x);
                if let Some(r) = s.residual {
                    out.push(r);
                }
                if let Some(w) = s.weight {
                    out.push(w);
                }
            }
            FusedStage::Softmax(s) => {
                for inp in &s.prologue.inputs {
                    out.push(inp.node_id);
                }
            }
            FusedStage::CrossEntropy(s) => {
                out.push(s.logits);
                out.push(s.target);
            }
            FusedStage::LogSoftmax(s) => out.push(s.input),
            FusedStage::GeneralReduction(s) => {
                for inp in &s.prologue.inputs {
                    out.push(inp.node_id);
                }
                if let Some(ep) = &s.epilogue_dag {
                    for inp in &ep.inputs {
                        out.push(inp.node_id);
                    }
                }
            }
        }
        out
    }

    /// Short human-readable stage kind name.
    pub const fn kind_name(&self) -> &'static str {
        match self {
            FusedStage::Gemm(s) => {
                if s.q4_group_size.is_some() {
                    "GemmQ4"
                } else {
                    "GemmF32"
                }
            }
            FusedStage::Elementwise(_) => "FusedElementwise",
            FusedStage::Q4Quantize(_) => "Q4Quantize",
            FusedStage::Q4Dequantize(_) => "Q4Dequantize",
            FusedStage::RmsNorm(_) => "RmsNorm",
            FusedStage::Softmax(_) => "Softmax",
            FusedStage::CrossEntropy(_) => "CrossEntropy",
            FusedStage::LogSoftmax(_) => "LogSoftmax",
            FusedStage::GeneralReduction(_) => "GeneralReduction",
        }
    }
}

/// Complete fused execution plan returned by [`fuse_graph`].
#[derive(Debug, Clone)]
pub struct FusedPlan {
    stages: Vec<FusedStage>,
    resolved_views: Vec<ResolvedView>,
    /// Zero-copy output aliases (`graph_output_id -> physical_buffer_id`).
    output_aliases: HashMap<NodeId, NodeId>,
    graph_outputs: Vec<NodeId>,
    num_graph_nodes: usize,
    num_boundary_exports_fused: usize,
}

impl FusedPlan {
    /// Topologically sorted GPU stages.
    #[inline]
    pub fn stages(&self) -> &[FusedStage] {
        &self.stages
    }

    /// Total number of compiled GPU kernels / stages in this plan.
    #[inline]
    pub fn num_kernels(&self) -> usize {
        self.stages.len()
    }

    /// Number of `BoundaryExport` operations folded into producer kernels without launching
    /// a separate export kernel.
    #[inline]
    pub fn num_boundary_exports_fused(&self) -> usize {
        self.num_boundary_exports_fused
    }

    /// Original graph output node IDs.
    #[inline]
    pub fn graph_outputs(&self) -> &[NodeId] {
        &self.graph_outputs
    }

    /// Number of original nodes in the source [`Graph`].
    #[inline]
    pub fn num_graph_nodes(&self) -> usize {
        self.num_graph_nodes
    }

    /// Zero-copy alias mapping from contiguous view graph output `NodeId` to its physical
    /// producer `NodeId`.
    #[inline]
    pub fn output_aliases(&self) -> &HashMap<NodeId, NodeId> {
        &self.output_aliases
    }

    /// Lookup the resolved zero-copy view for a graph node.
    #[inline]
    pub fn resolved_view(&self, id: NodeId) -> Option<&ResolvedView> {
        self.resolved_views.get(id.0)
    }

    /// Count of stages matching a predicate (helpful for fusion assertions).
    pub fn count_stages<F: Fn(&FusedStage) -> bool>(&self, pred: F) -> usize {
        self.stages.iter().filter(|s| pred(s)).count()
    }
}

// ============================================================================
// Fusion pass implementation
// ============================================================================

struct FusionCtx<'g> {
    graph: &'g Graph,
    views: Vec<ResolvedView>,
    const_val: Vec<Option<f32>>,
    consumers: Vec<Vec<NodeId>>,
    is_output: Vec<bool>,
    claimed: Vec<bool>,
    /// Next synthetic node ID for materialized helper buffers (`>= graph.nodes().len()`).
    next_synth_id: usize,
    stages: Vec<FusedStage>,
    num_boundary_exports_fused: usize,
}

impl<'g> FusionCtx<'g> {
    fn new(graph: &'g Graph) -> Self {
        let n = graph.nodes().len();
        let mut views: Vec<ResolvedView> = Vec::with_capacity(n);
        let mut const_val = vec![None; n];
        let mut consumers = vec![Vec::new(); n];
        let mut is_output = vec![false; n];

        for &out in graph.outputs() {
            is_output[out.0] = true;
        }

        for node in graph.nodes() {
            for dep in node.inputs() {
                consumers[dep.0].push(node.id);
            }
            let view = match &node.op {
                Op::Reshape { input, .. }
                | Op::Permute { input, .. }
                | Op::Slice { input, .. }
                | Op::Broadcast { input, .. } => {
                    let base = views[input.0].base;
                    const_val[node.id.0] = const_val[input.0];
                    ResolvedView {
                        base,
                        meta: node.meta.clone(),
                    }
                }
                Op::Constant { value } => {
                    const_val[node.id.0] = Some(*value);
                    ResolvedView {
                        base: node.id,
                        meta: node.meta.clone(),
                    }
                }
                _ => ResolvedView {
                    base: node.id,
                    meta: node.meta.clone(),
                },
            };
            views.push(view);
        }

        Self {
            graph,
            views,
            const_val,
            consumers,
            is_output,
            claimed: vec![false; n],
            next_synth_id: n,
            stages: Vec::new(),
            num_boundary_exports_fused: 0,
        }
    }

    fn alloc_synth_id(&mut self) -> NodeId {
        let id = NodeId(self.next_synth_id);
        self.next_synth_id += 1;
        id
    }

    #[inline]
    fn op(&self, id: NodeId) -> &Op {
        &self.graph.node(id).op
    }

    #[inline]
    fn meta(&self, id: NodeId) -> &TensorMeta {
        &self.graph.node(id).meta
    }

    /// True if `id` is NOT a graph output, NOT claimed, and has no consumers outside `allowed`.
    fn is_internal_only(&self, id: NodeId, allowed: &HashSet<NodeId>) -> bool {
        if self.is_output[id.0] || self.claimed[id.0] {
            return false;
        }
        self.consumers[id.0].iter().all(|c| allowed.contains(c))
    }

    /// If `id` is a `Constant` (possibly through views or `Recip(Constant)`), return its value.
    fn eval_const(&self, id: NodeId) -> Option<f32> {
        if let Some(v) = self.const_val[id.0] {
            return Some(v);
        }
        match self.op(id) {
            Op::Neg(x) => self.eval_const(*x).map(|v| -v),
            Op::Recip(x) => self.eval_const(*x).map(|v| 1.0 / v),
            Op::Broadcast { input, .. } | Op::Reshape { input, .. } => self.eval_const(*input),
            _ => None,
        }
    }

    /// Unwrap `Broadcast` / `Reshape` views that preserve element values (for scalar/row broadcast
    /// matching in RMSNorm/Softmax/CrossEntropy).
    fn unwrap_bcast_reshape(&self, mut id: NodeId) -> (NodeId, Vec<NodeId>) {
        let mut chain = Vec::new();
        while let Op::Broadcast { input, .. } | Op::Reshape { input, .. } = self.op(id) {
            chain.push(id);
            id = *input;
        }
        (id, chain)
    }

    /// Match `Add(lhs, Neg(bcast(rhs)))` or `Add(lhs, bcast(Neg(rhs)))` (both operand orders).
    /// Returns `Some((rhs_root, internal_nodes))` where `internal_nodes` are the Neg/Broadcast
    /// nodes along the rhs branch (not including `add_id` or `rhs_root`).
    fn match_sub_bcast(
        &self,
        add_id: NodeId,
        expected_lhs: NodeId,
    ) -> Option<(NodeId, Vec<NodeId>)> {
        let Op::Add(a, b) = *self.op(add_id) else {
            return None;
        };
        let neg_side = if a == expected_lhs {
            b
        } else if b == expected_lhs {
            a
        } else {
            return None;
        };
        let mut internal = Vec::new();
        // Case 1: neg_side = Broadcast/Reshape -> Neg -> (Broadcast/Reshape) -> rhs
        let (u1, c1) = self.unwrap_bcast_reshape(neg_side);
        if let Op::Neg(inner) = *self.op(u1) {
            internal.extend(c1);
            internal.push(u1);
            let (rhs, c2) = self.unwrap_bcast_reshape(inner);
            internal.extend(c2);
            return Some((rhs, internal));
        }
        None
    }

    /// Match `Mul(lhs, Recip(bcast(rhs)))` or `Mul(lhs, bcast(Recip(rhs)))` (both operand orders).
    fn match_div_bcast(
        &self,
        mul_id: NodeId,
        expected_lhs: NodeId,
    ) -> Option<(NodeId, Vec<NodeId>)> {
        let Op::Mul(a, b) = *self.op(mul_id) else {
            return None;
        };
        let inv_side = if a == expected_lhs {
            b
        } else if b == expected_lhs {
            a
        } else {
            return None;
        };
        let mut internal = Vec::new();
        let (u1, c1) = self.unwrap_bcast_reshape(inv_side);
        if let Op::Recip(inner) = *self.op(u1) {
            internal.extend(c1);
            internal.push(u1);
            let (rhs, c2) = self.unwrap_bcast_reshape(inner);
            internal.extend(c2);
            return Some((rhs, internal));
        }
        None
    }

    /// Match optional trailing `Cast(F16|I8)` or `BoundaryExport(F32|F16|I8, scale)` on a
    /// single-use non-output node. Returns `(final_output_node, epilogue, extra_claimed)`.
    fn match_trailing_output_epilogue(&self, producer: NodeId) -> (NodeId, OutputEpilogue, Option<NodeId>) {
        if self.is_output[producer.0] || self.consumers[producer.0].len() != 1 {
            return (producer, OutputEpilogue::None, None);
        }
        let cons = self.consumers[producer.0][0];
        if self.claimed[cons.0] {
            return (producer, OutputEpilogue::None, None);
        }
        match *self.op(cons) {
            Op::Cast { input, to } if input == producer && !to.is_q4() => {
                let ep = if to == DType::F32 {
                    OutputEpilogue::None
                } else {
                    OutputEpilogue::Cast { to }
                };
                (cons, ep, Some(cons))
            }
            Op::BoundaryExport {
                input,
                compress_to,
                scale,
            } if input == producer && !compress_to.is_q4() => (
                cons,
                OutputEpilogue::BoundaryExport { compress_to, scale },
                Some(cons),
            ),
            _ => (producer, OutputEpilogue::None, None),
        }
    }

    /// Check if `node` resolves to a contiguous zero-offset F32 buffer (returning its base `NodeId`).
    fn contiguous_f32_base(&self, id: NodeId) -> Option<NodeId> {
        let v = &self.views[id.0];
        if self.const_val[id.0].is_some() {
            return None;
        }
        if v.meta.dtype == DType::F32 && v.meta.offset == 0 && v.meta.is_contiguous() {
            Some(v.base)
        } else {
            None
        }
    }

    /// Check if `node` is a 1D `[dim]` contiguous F32 tensor broadcast to `target_shape`
    /// (last-dim broadcast: stride `[0, ..., 0, 1]`, offset 0).
    fn last_dim_1d_f32_base(&self, id: NodeId, dim: usize) -> Option<NodeId> {
        let v = &self.views[id.0];
        if self.const_val[id.0].is_some() || v.meta.dtype != DType::F32 || v.meta.offset != 0 {
            return None;
        }
        let rank = v.meta.rank();
        if rank == 0 || v.meta.shape[rank - 1] != dim {
            return None;
        }
        if dim > 1 && v.meta.strides[rank - 1] != 1 {
            return None;
        }
        for d in 0..(rank - 1) {
            if v.meta.shape[d] > 1 && v.meta.strides[d] != 0 {
                return None;
            }
        }
        // Check underlying base buffer has exactly `dim` contiguous elements.
        let base_meta = self.meta(v.base);
        if base_meta.dtype == DType::F32
            && base_meta.numel() == dim
            && base_meta.is_contiguous()
            && base_meta.offset == 0
        {
            Some(v.base)
        } else {
            None
        }
    }

    /// Collect all internal nodes of a single-use Softmax core starting at its `probs` node.
    /// Returns `(logits_input, all_core_nodes)` if `probs_id` is a valid last-axis Softmax.
    fn match_softmax_core(&self, probs_id: NodeId) -> Option<(NodeId, HashSet<NodeId>)> {
        // probs = Mul(ex, Recip(bcast(s))) or Mul(ex, bcast(Recip(s)))
        let Op::Mul(a, b) = *self.op(probs_id) else {
            return None;
        };
        // Try both orientations of Mul(ex, inv_s)
        for (ex_cand, _) in [(a, b), (b, a)] {
            let Op::Exp(shifted_id) = *self.op(ex_cand) else {
                continue;
            };
            let Some((s_id, div_internal)) = self.match_div_bcast(probs_id, ex_cand) else {
                continue;
            };
            let Op::Sum {
                input: sum_in,
                ref axes,
                ..
            } = *self.op(s_id)
            else {
                continue;
            };
            if sum_in != ex_cand {
                continue;
            }
            let rank = self.meta(ex_cand).rank();
            if rank == 0 || axes.as_slice() != [rank - 1] || self.meta(ex_cand).dtype != DType::F32 {
                continue;
            }
            // shifted = x - m
            let Op::Add(sa, sb) = *self.op(shifted_id) else {
                continue;
            };
            for x_cand in [sa, sb] {
                let Some((m_id, sub_internal)) = self.match_sub_bcast(shifted_id, x_cand) else {
                    continue;
                };
                let Op::MaxReduce {
                    input: max_in,
                    axes: ref max_axes,
                    ..
                } = *self.op(m_id)
                else {
                    continue;
                };
                if max_in != x_cand || max_axes.as_slice() != [rank - 1] {
                    continue;
                }
                if self.meta(x_cand).dtype != DType::F32 {
                    continue;
                }

                let mut internal = HashSet::new();
                internal.insert(m_id);
                internal.extend(sub_internal);
                internal.insert(shifted_id);
                internal.insert(ex_cand);
                internal.insert(s_id);
                internal.extend(div_internal.iter().copied());
                internal.insert(probs_id);

                // Every node except probs_id itself must be strictly internal to this pattern
                let ok = internal
                    .iter()
                    .all(|&nid| nid == probs_id || self.is_internal_only(nid, &internal));
                if ok && !self.claimed[probs_id.0] {
                    return Some((x_cand, internal));
                }
            }
        }
        None
    }

    /// Match a `LogSoftmax` core producing `log_sm_id`.
    /// Supports:
    /// 1. `Log(Softmax(x))`
    /// 2. `shifted - Log(Sum(Exp(shifted)))` where `shifted = x - MaxReduce(x, last)`
    /// 3. `x - (MaxReduce(x, last) + Log(Sum(Exp(x - MaxReduce(x, last)))))`
    fn match_log_softmax_core(&self, log_sm_id: NodeId) -> Option<(NodeId, HashSet<NodeId>)> {
        if self.claimed[log_sm_id.0] || self.meta(log_sm_id).dtype != DType::F32 {
            return None;
        }
        let rank = self.meta(log_sm_id).rank();
        if rank == 0 {
            return None;
        }

        // Pattern 1: Log(Softmax(x))
        if let Op::Log(probs_id) = *self.op(log_sm_id) {
            if let Some((x_id, mut core)) = self.match_softmax_core(probs_id) {
                core.insert(log_sm_id);
                if self.is_internal_only(probs_id, &core) {
                    return Some((x_id, core));
                }
            }
        }

        // Pattern 2 & 3: Add(lhs, Neg(bcast(rhs)))
        if let Op::Add(aa, ab) = *self.op(log_sm_id) {
            for lhs_cand in [aa, ab] {
                let Some((rhs_root, sub_out_internal)) = self.match_sub_bcast(log_sm_id, lhs_cand)
                else {
                    continue;
                };

                // Pattern 2: lhs_cand = shifted = x - m, rhs_root = Log(Sum(Exp(shifted)))
                if let Op::Log(s_id) = *self.op(rhs_root) {
                    if let Op::Sum {
                        input: ex_id,
                        axes: ref s_axes,
                        ..
                    } = *self.op(s_id)
                    {
                        if s_axes.as_slice() == [rank - 1] {
                            if let Op::Exp(sh_id) = *self.op(ex_id) {
                                if sh_id == lhs_cand {
                                    if let Op::Add(sa, sb) = *self.op(sh_id) {
                                        for x_cand in [sa, sb] {
                                            if let Some((m_id, sub_m_int)) =
                                                self.match_sub_bcast(sh_id, x_cand)
                                            {
                                                if let Op::MaxReduce {
                                                    input: max_in,
                                                    axes: ref m_axes,
                                                    ..
                                                } = *self.op(m_id)
                                                {
                                                    if max_in == x_cand
                                                        && m_axes.as_slice() == [rank - 1]
                                                        && self.meta(x_cand).dtype == DType::F32
                                                    {
                                                        let mut core = HashSet::new();
                                                        core.insert(m_id);
                                                        core.extend(sub_m_int);
                                                        core.insert(sh_id);
                                                        core.insert(ex_id);
                                                        core.insert(s_id);
                                                        core.insert(rhs_root);
                                                        core.extend(sub_out_internal.iter().copied());
                                                        core.insert(log_sm_id);
                                                        let ok = core.iter().all(|&nid| {
                                                            nid == log_sm_id
                                                                || self.is_internal_only(nid, &core)
                                                        });
                                                        if ok {
                                                            return Some((x_cand, core));
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Pattern 3: lhs_cand = x, rhs_root = Add(m, Log(Sum(Exp(x - m))))
                if let Op::Add(la, lb) = *self.op(rhs_root) {
                    for (m_cand, log_cand) in [(la, lb), (lb, la)] {
                        let (m_id, m_chain) = self.unwrap_bcast_reshape(m_cand);
                        let (log_id, log_chain) = self.unwrap_bcast_reshape(log_cand);
                        let Op::MaxReduce {
                            input: max_in,
                            axes: ref m_axes,
                            ..
                        } = *self.op(m_id)
                        else {
                            continue;
                        };
                        if max_in != lhs_cand || m_axes.as_slice() != [rank - 1] {
                            continue;
                        }
                        let Op::Log(s_id) = *self.op(log_id) else {
                            continue;
                        };
                        let Op::Sum {
                            input: ex_id,
                            axes: ref s_axes,
                            ..
                        } = *self.op(s_id)
                        else {
                            continue;
                        };
                        if s_axes.as_slice() != [rank - 1] {
                            continue;
                        }
                        let Op::Exp(sh_id) = *self.op(ex_id) else {
                            continue;
                        };
                        let Some((m2_id, sub_m_int)) = self.match_sub_bcast(sh_id, lhs_cand) else {
                            continue;
                        };
                        if m2_id != m_id {
                            continue;
                        }
                        let mut core = HashSet::new();
                        core.insert(m_id);
                        core.extend(m_chain);
                        core.extend(sub_m_int);
                        core.insert(sh_id);
                        core.insert(ex_id);
                        core.insert(s_id);
                        core.insert(log_id);
                        core.extend(log_chain);
                        core.insert(rhs_root);
                        core.extend(sub_out_internal.iter().copied());
                        core.insert(log_sm_id);
                        let ok = core
                            .iter()
                            .all(|&nid| nid == log_sm_id || self.is_internal_only(nid, &core));
                        if ok {
                            return Some((lhs_cand, core));
                        }
                    }
                }
            }
        }

        None
    }

    // ------------------------------------------------------------------------
    // Pass 1: CrossEntropy matcher
    // ------------------------------------------------------------------------
    fn match_cross_entropy_pass(&mut self) {
        let n = self.graph.nodes().len();
        for idx in 0..n {
            let id = NodeId(idx);
            if self.claimed[idx] {
                continue;
            }
            // Match either:
            // A) Neg(Sum(Mul(target, log_sm), axis=last))
            // B) Sum(Neg(Mul(target, log_sm)), axis=last)
            // C) Sum(Mul(Neg(target), log_sm), axis=last) / Sum(Mul(target, Neg(log_sm)), axis=last)
            let matched = self.try_match_cross_entropy_at(id);
            if let Some((stage, all_claimed)) = matched {
                for cid in all_claimed {
                    self.claimed[cid.0] = true;
                }
                if stage.epilogue.is_boundary_export() {
                    self.num_boundary_exports_fused += 1;
                }
                self.stages.push(FusedStage::CrossEntropy(stage));
            }
        }
    }

    fn try_match_cross_entropy_at(
        &self,
        root_id: NodeId,
    ) -> Option<(CrossEntropyStage, HashSet<NodeId>)> {
        let (sum_id, outer_neg): (NodeId, Option<NodeId>) = match *self.op(root_id) {
            Op::Neg(inner) if matches!(self.op(inner), Op::Sum { .. }) => (inner, Some(root_id)),
            Op::Sum { .. } => (root_id, None),
            _ => return None,
        };
        if self.claimed[sum_id.0] {
            return None;
        }
        let Op::Sum {
            input: sum_in,
            ref axes,
            ..
        } = *self.op(sum_id)
        else {
            return None;
        };
        let in_meta = self.meta(sum_in);
        let rank = in_meta.rank();
        if rank == 0 || axes.as_slice() != [rank - 1] || in_meta.dtype != DType::F32 {
            return None;
        }

        let mut extra_nodes = HashSet::new();
        extra_nodes.insert(sum_id);
        if let Some(neg_id) = outer_neg {
            extra_nodes.insert(neg_id);
        }

        // Determine if negation is on the outside (`outer_neg.is_some()`) or inside `sum_in`
        let (mul_id, has_neg) = if outer_neg.is_some() {
            (sum_in, true)
        } else if let Op::Neg(inner) = *self.op(sum_in) {
            extra_nodes.insert(sum_in);
            (inner, true)
        } else {
            (sum_in, false)
        };

        let Op::Mul(ma, mb) = *self.op(mul_id) else {
            return None;
        };
        extra_nodes.insert(mul_id);

        // Try (ma = target, mb = log_sm) and swapped, with optional Neg on one operand if !has_neg
        let candidates = [(ma, mb), (mb, ma)];
        let mut found: Option<(NodeId, NodeId, HashSet<NodeId>)> = None;
        for (t_cand, lsm_cand) in candidates {
            if has_neg {
                if let Some((logits_id, lsm_core)) = self.match_log_softmax_core(lsm_cand) {
                    let mut all = lsm_core;
                    all.extend(extra_nodes.iter().copied());
                    if self.is_internal_only(lsm_cand, &all) {
                        found = Some((logits_id, t_cand, all));
                        break;
                    }
                }
            } else {
                // Check Mul(Neg(target), log_sm) or Mul(target, Neg(log_sm))
                if let Op::Neg(inner_t) = *self.op(t_cand) {
                    if let Some((logits_id, lsm_core)) = self.match_log_softmax_core(lsm_cand) {
                        let mut all = lsm_core;
                        all.extend(extra_nodes.iter().copied());
                        all.insert(t_cand);
                        if self.is_internal_only(lsm_cand, &all)
                            && self.is_internal_only(t_cand, &all)
                        {
                            found = Some((logits_id, inner_t, all));
                            break;
                        }
                    }
                }
                if let Op::Neg(inner_lsm) = *self.op(lsm_cand) {
                    if let Some((logits_id, lsm_core)) = self.match_log_softmax_core(inner_lsm) {
                        let mut all = lsm_core;
                        all.extend(extra_nodes.iter().copied());
                        all.insert(lsm_cand);
                        if self.is_internal_only(inner_lsm, &all)
                            && self.is_internal_only(lsm_cand, &all)
                        {
                            found = Some((logits_id, t_cand, all));
                            break;
                        }
                    }
                }
            }
        }

        let (logits_id, target_id, mut all_nodes) = found?;
        let logits_base = self.contiguous_f32_base(logits_id)?;
        let target_base = self.contiguous_f32_base(target_id)?;

        // Check all internal nodes strictly internal (except root_id)
        if !all_nodes
            .iter()
            .all(|&nid| nid == root_id || self.is_internal_only(nid, &all_nodes))
        {
            return None;
        }

        // Optional scalar scale Mul(root_id, const) or Div(root_id, const)
        let mut cur_out = root_id;
        let mut scale = 1.0f32;
        if !self.is_output[cur_out.0] && self.consumers[cur_out.0].len() == 1 {
            let cons = self.consumers[cur_out.0][0];
            if !self.claimed[cons.0] {
                if let Op::Mul(a, b) = *self.op(cons) {
                    let other = if a == cur_out { Some(b) } else if b == cur_out { Some(a) } else { None };
                    if let Some(other_id) = other {
                        if let Some(c) = self.eval_const(other_id) {
                            scale = c;
                            all_nodes.insert(cons);
                            cur_out = cons;
                        }
                    }
                }
            }
        }

        let (final_out, epilogue, ep_node) = self.match_trailing_output_epilogue(cur_out);
        if let Some(en) = ep_node {
            all_nodes.insert(en);
        }

        let in_shape = &self.meta(logits_id).shape;
        let vocab_size = *in_shape.last().unwrap();
        let num_rows: usize = in_shape[..in_shape.len() - 1].iter().product();
        let out_shape = self.meta(final_out).shape.clone();

        Some((
            CrossEntropyStage {
                logits: logits_base,
                target: target_base,
                output: final_out,
                out_shape,
                num_rows,
                vocab_size,
                scale,
                epilogue,
            },
            all_nodes,
        ))
    }

    // ------------------------------------------------------------------------
    // Pass 2: LogSoftmax matcher
    // ------------------------------------------------------------------------
    fn match_log_softmax_pass(&mut self) {
        let n = self.graph.nodes().len();
        for idx in 0..n {
            let id = NodeId(idx);
            if self.claimed[idx] {
                continue;
            }
            let Some((x_id, mut core)) = self.match_log_softmax_core(id) else {
                continue;
            };
            let Some(x_base) = self.contiguous_f32_base(x_id) else {
                continue;
            };
            let (final_out, epilogue, ep_node) = self.match_trailing_output_epilogue(id);
            if let Some(en) = ep_node {
                core.insert(en);
            }
            for cid in core {
                self.claimed[cid.0] = true;
            }
            if epilogue.is_boundary_export() {
                self.num_boundary_exports_fused += 1;
            }
            let shape = self.meta(final_out).shape.clone();
            let row_len = *shape.last().unwrap();
            let num_rows: usize = shape[..shape.len() - 1].iter().product();
            self.stages.push(FusedStage::LogSoftmax(LogSoftmaxStage {
                input: x_base,
                output: final_out,
                shape,
                num_rows,
                row_len,
                epilogue,
            }));
        }
    }

    // ------------------------------------------------------------------------
    // Pass 3: Softmax matcher (with optional elementwise prologue & epilogue)
    // ------------------------------------------------------------------------
    fn match_softmax_pass(&mut self) {
        let n = self.graph.nodes().len();
        for idx in 0..n {
            let id = NodeId(idx);
            if self.claimed[idx] {
                continue;
            }
            let Some((x_id, mut core)) = self.match_softmax_core(id) else {
                continue;
            };

            // Try to absorb an optional single-use elementwise prologue producing `x_id`
            let (prologue, prologue_nodes) = self.build_prologue_for_node(x_id, &core, 8, 2);
            let prologue_exports = prologue_nodes
                .iter()
                .filter(|&&nid| matches!(self.op(nid), Op::BoundaryExport { .. }))
                .count();
            core.extend(prologue_nodes);

            let (final_out, epilogue, ep_node) = self.match_trailing_output_epilogue(id);
            if let Some(en) = ep_node {
                core.insert(en);
            }
            for cid in core {
                self.claimed[cid.0] = true;
            }
            self.num_boundary_exports_fused += prologue_exports;
            if epilogue.is_boundary_export() {
                self.num_boundary_exports_fused += 1;
            }
            let shape = self.meta(final_out).shape.clone();
            let row_len = *shape.last().unwrap();
            let num_rows: usize = shape[..shape.len() - 1].iter().product();
            self.stages.push(FusedStage::Softmax(SoftmaxStage {
                prologue,
                output: final_out,
                shape,
                num_rows,
                row_len,
                epilogue,
            }));
        }
    }

    // ------------------------------------------------------------------------
    // Pass 4: RMSNorm matcher
    // ------------------------------------------------------------------------
    fn match_rmsnorm_pass(&mut self) {
        let n = self.graph.nodes().len();
        for idx in 0..n {
            let id = NodeId(idx);
            if self.claimed[idx] {
                continue;
            }
            if let Some((stage, all_claimed)) = self.try_match_rmsnorm_at(id) {
                for cid in all_claimed {
                    self.claimed[cid.0] = true;
                }
                if stage.epilogue.is_boundary_export() {
                    self.num_boundary_exports_fused += 1;
                }
                self.stages.push(FusedStage::RmsNorm(stage));
            }
        }
    }

    fn try_match_rmsnorm_at(&self, normed_id: NodeId) -> Option<(RmsNormStage, HashSet<NodeId>)> {
        // normed = Mul(h, bcast(inv_rms))
        let Op::Mul(ma, mb) = *self.op(normed_id) else {
            return None;
        };
        if self.meta(normed_id).dtype != DType::F32 {
            return None;
        }
        let rank = self.meta(normed_id).rank();
        if rank == 0 {
            return None;
        }

        let mut matched_core = None;
        for (h_cand, inv_rms_bcast) in [(ma, mb), (mb, ma)] {
            let (inv_rms_id, inv_bcast_chain) = self.unwrap_bcast_reshape(inv_rms_bcast);
            let Op::Rsqrt(mean_eps_id) = *self.op(inv_rms_id) else {
                continue;
            };

            // Optional Add(mean, eps)
            let (mean_id, eps, eps_node) = match *self.op(mean_eps_id) {
                Op::Add(aa, ab) => {
                    if let Some(e) = self.eval_const(ab) {
                        if e >= 0.0 {
                            (aa, e, Some(mean_eps_id))
                        } else {
                            continue;
                        }
                    } else if let Some(e) = self.eval_const(aa) {
                        if e >= 0.0 {
                            (ab, e, Some(mean_eps_id))
                        } else {
                            continue;
                        }
                    } else {
                        continue;
                    }
                }
                _ => (mean_eps_id, 0.0f32, None),
            };

            // Mean: Mul(sum_sq, inv_d) OR Mul(sum_sq, Recip(d))
            let (sum_sq_id, inv_d, mean_internal) = match *self.op(mean_id) {
                Op::Mul(pa, pb) => {
                    if let Some(c) = self.eval_const(pb) {
                        let mut v = vec![mean_id];
                        if matches!(self.op(pb), Op::Recip(_)) {
                            v.push(pb);
                        }
                        (pa, c, v)
                    } else if let Some(c) = self.eval_const(pa) {
                        let mut v = vec![mean_id];
                        if matches!(self.op(pa), Op::Recip(_)) {
                            v.push(pa);
                        }
                        (pb, c, v)
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };
            if !inv_d.is_finite() || inv_d <= 0.0 {
                continue;
            }

            let Op::Sum {
                input: sq_id,
                ref axes,
                ..
            } = *self.op(sum_sq_id)
            else {
                continue;
            };
            if axes.as_slice() != [rank - 1] {
                continue;
            }
            let Op::Mul(sq_a, sq_b) = *self.op(sq_id) else {
                continue;
            };
            if sq_a != h_cand || sq_b != h_cand {
                continue;
            }
            if self.meta(h_cand).dtype != DType::F32 {
                continue;
            }

            let mut core = HashSet::new();
            core.insert(sq_id);
            core.insert(sum_sq_id);
            core.extend(mean_internal);
            if let Some(en) = eps_node {
                core.insert(en);
            }
            core.insert(inv_rms_id);
            core.extend(inv_bcast_chain);
            core.insert(normed_id);

            let ok = core
                .iter()
                .all(|&nid| nid == normed_id || self.is_internal_only(nid, &core));
            if ok {
                matched_core = Some((h_cand, inv_d, eps, core));
                break;
            }
        }

        let (h_id, inv_d, eps, mut all_nodes) = matched_core?;

        let shape = self.meta(normed_id).shape.clone();
        let row_len = *shape.last().unwrap();
        let num_rows: usize = shape[..shape.len() - 1].iter().product();

        // Optional residual Add(x, residual) prologue on `h_id`
        let (x_base, residual_base, residual_out) = if !self.claimed[h_id.0] {
            if let Op::Add(ra, rb) = *self.op(h_id) {
                if let (Some(xa), Some(xb)) =
                    (self.contiguous_f32_base(ra), self.contiguous_f32_base(rb))
                {
                    let h_only_inside = self.is_internal_only(h_id, &all_nodes);
                    if h_only_inside {
                        all_nodes.insert(h_id);
                        (xa, Some(xb), None)
                    } else {
                        // Also used downstream (e.g. Transformer skip connection): fuse residual
                        // add AND write out `h_id` in the same single pass!
                        all_nodes.insert(h_id);
                        (xa, Some(xb), Some(h_id))
                    }
                } else {
                    (self.contiguous_f32_base(h_id)?, None, None)
                }
            } else {
                (self.contiguous_f32_base(h_id)?, None, None)
            }
        } else {
            (self.contiguous_f32_base(h_id)?, None, None)
        };

        // Optional affine weight Mul(normed, weight) where weight is 1D [row_len] F32
        let mut cur_out = normed_id;
        let mut weight_base = None;
        if !self.is_output[cur_out.0] && self.consumers[cur_out.0].len() == 1 {
            let cons = self.consumers[cur_out.0][0];
            if !self.claimed[cons.0] {
                if let Op::Mul(wa, wb) = *self.op(cons) {
                    let other = if wa == cur_out {
                        Some(wb)
                    } else if wb == cur_out {
                        Some(wa)
                    } else {
                        None
                    };
                    if let Some(w_id) = other {
                        if let Some(wb_id) = self.last_dim_1d_f32_base(w_id, row_len) {
                            weight_base = Some(wb_id);
                            all_nodes.insert(cons);
                            cur_out = cons;
                        }
                    }
                }
            }
        }

        // Optional trailing Cast(F16|I8) or BoundaryExport(F32|F16|I8, scale)
        let (final_out, epilogue, ep_node) = self.match_trailing_output_epilogue(cur_out);
        if let Some(en) = ep_node {
            all_nodes.insert(en);
        }

        Some((
            RmsNormStage {
                x: x_base,
                residual: residual_base,
                residual_out,
                weight: weight_base,
                output: final_out,
                shape,
                num_rows,
                row_len,
                inv_d,
                eps,
                epilogue,
            },
            all_nodes,
        ))
    }

    // ------------------------------------------------------------------------
    // Pass 5: GEMM epilogue & BoundaryExport folding
    // ------------------------------------------------------------------------
    fn match_gemm_pass(&mut self) -> Result<()> {
        let n = self.graph.nodes().len();
        for idx in 0..n {
            let id = NodeId(idx);
            if self.claimed[idx] {
                continue;
            }
            let Op::Gemm {
                lhs,
                rhs,
                transpose_lhs,
                transpose_rhs,
                ref epilogue,
            } = self.graph.node(id).op
            else {
                continue;
            };
            let epilogue = epilogue.clone();
            self.lower_gemm_node(id, lhs, rhs, transpose_lhs, transpose_rhs, &epilogue)?;
        }
        Ok(())
    }

    /// Emit a contiguous F32 materialization stage for `src` (with view `meta`) returning a
    /// synthetic `NodeId`.
    fn emit_materialize_f32(&mut self, src_id: NodeId, target_shape: Vec<usize>) -> NodeId {
        let synth = self.alloc_synth_id();
        let view = self.views[src_id.0].clone();
        let meta = if view.meta.shape == target_shape {
            view.meta
        } else {
            view.meta
                .broadcast_to(target_shape.clone())
                .unwrap_or(view.meta)
        };
        if let Some(c) = self.const_val[src_id.0] {
            self.stages
                .push(FusedStage::Elementwise(FusedElementwiseStage {
                    shape: target_shape,
                    inputs: Vec::new(),
                    ops: vec![ScalarOp::Const(c)],
                    outputs: vec![ElementwiseOutput {
                        node_id: synth,
                        src_ssa: 0,
                        epilogue: OutputEpilogue::None,
                    }],
                    boundary_exports_fused: 0,
                }));
            return synth;
        }
        if let DType::Q4Block { group_size } = meta.dtype {
            // Dequantize Q4 to contiguous F32 first
            let deq_id = if meta.shape == target_shape {
                synth
            } else {
                self.alloc_synth_id()
            };
            self.stages
                .push(FusedStage::Q4Dequantize(Q4DequantizeStage {
                    input: view.base,
                    output: deq_id,
                    shape: meta.shape.clone(),
                    group_size,
                    output_dtype: DType::F32,
                }));
            if deq_id != synth {
                let bcast_meta = TensorMeta::contiguous(meta.shape, DType::F32)
                    .broadcast_to(target_shape.clone())
                    .expect("valid broadcast");
                self.stages
                    .push(FusedStage::Elementwise(FusedElementwiseStage {
                        shape: target_shape,
                        inputs: vec![ExternalInput {
                            node_id: deq_id,
                            meta: bcast_meta,
                            pad: None,
                        }],
                        ops: vec![ScalarOp::Load { input_idx: 0 }],
                        outputs: vec![ElementwiseOutput {
                            node_id: synth,
                            src_ssa: 0,
                            epilogue: OutputEpilogue::None,
                        }],
                        boundary_exports_fused: 0,
                    }));
            }
            return synth;
        }
        self.stages
            .push(FusedStage::Elementwise(FusedElementwiseStage {
                shape: target_shape,
                inputs: vec![ExternalInput {
                    node_id: view.base,
                    meta,
                    pad: None,
                }],
                ops: vec![ScalarOp::Load { input_idx: 0 }],
                outputs: vec![ElementwiseOutput {
                    node_id: synth,
                    src_ssa: 0,
                    epilogue: OutputEpilogue::None,
                }],
                boundary_exports_fused: 0,
            }));
        synth
    }

    /// Match SiLU pattern `Mul(y, Recip(Add(1.0, Exp(Neg(y)))))` (and commutations) consuming `y`.
    fn match_trailing_silu(&self, y_id: NodeId) -> Option<(NodeId, Vec<NodeId>)> {
        if self.is_output[y_id.0] || self.consumers[y_id.0].len() != 2 {
            return None;
        }
        let c0 = self.consumers[y_id.0][0];
        let c1 = self.consumers[y_id.0][1];
        let (neg_id, mul_id) = match (self.op(c0), self.op(c1)) {
            (Op::Neg(_), Op::Mul(_, _)) => (c0, c1),
            (Op::Mul(_, _), Op::Neg(_)) => (c1, c0),
            _ => return None,
        };
        if self.claimed[neg_id.0]
            || self.claimed[mul_id.0]
            || self.is_output[neg_id.0]
            || self.consumers[neg_id.0].len() != 1
        {
            return None;
        }
        let exp_id = self.consumers[neg_id.0][0];
        if !matches!(self.op(exp_id), Op::Exp(_))
            || self.claimed[exp_id.0]
            || self.is_output[exp_id.0]
            || self.consumers[exp_id.0].len() != 1
        {
            return None;
        }
        let add_id = self.consumers[exp_id.0][0];
        let Op::Add(aa, ab) = *self.op(add_id) else {
            return None;
        };
        let other_add = if aa == exp_id {
            ab
        } else if ab == exp_id {
            aa
        } else {
            return None;
        };
        if self.eval_const(other_add) != Some(1.0)
            || self.claimed[add_id.0]
            || self.is_output[add_id.0]
            || self.consumers[add_id.0].len() != 1
        {
            return None;
        }
        let rcp_id = self.consumers[add_id.0][0];
        if !matches!(self.op(rcp_id), Op::Recip(_))
            || self.claimed[rcp_id.0]
            || self.is_output[rcp_id.0]
            || self.consumers[rcp_id.0].len() != 1
            || self.consumers[rcp_id.0][0] != mul_id
        {
            return None;
        }
        let Op::Mul(ma, mb) = *self.op(mul_id) else {
            return None;
        };
        if (ma == y_id && mb == rcp_id) || (ma == rcp_id && mb == y_id) {
            Some((mul_id, vec![neg_id, exp_id, add_id, rcp_id, mul_id]))
        } else {
            None
        }
    }

    fn lower_gemm_node(
        &mut self,
        gemm_id: NodeId,
        lhs: NodeId,
        rhs: NodeId,
        mut transpose_lhs: bool,
        mut transpose_rhs: bool,
        ir_epilogue: &GemmEpilogue,
    ) -> Result<()> {
        let out_shape = self.meta(gemm_id).shape.clone();
        let out_rank = out_shape.len();
        let m = out_shape[out_rank - 2];
        let n = out_shape[out_rank - 1];
        let out_batch_shape = &out_shape[..out_rank - 2];
        let total_batch: usize = out_batch_shape.iter().product();

        let lhs_shape = self.meta(lhs).shape.clone();
        let rhs_shape = self.meta(rhs).shape.clone();
        let k = if transpose_lhs {
            lhs_shape[lhs_shape.len() - 2]
        } else {
            lhs_shape[lhs_shape.len() - 1]
        };

        let lhs_batch_shape = &lhs_shape[..lhs_shape.len() - 2];
        let rhs_batch_shape = &rhs_shape[..rhs_shape.len() - 2];
        let lhs_batch_numel: usize = lhs_batch_shape.iter().product();
        let rhs_batch_numel: usize = rhs_batch_shape.iter().product();

        // Check if RHS can use GemmQ4Kernel directly:
        // Requires RHS Q4Block contiguous, transpose_lhs == false, and either batch == 1 or RHS
        // shared across batches (rhs_batch_numel == 1).
        let rhs_view = self.views[rhs.0].clone();
        let use_q4 = match rhs_view.meta.dtype {
            DType::Q4Block { group_size }
                if !transpose_lhs
                    && rhs_view.meta.offset == 0
                    && rhs_view.meta.is_contiguous()
                    && (total_batch == 1 || rhs_batch_numel == 1) =>
            {
                Some(group_size)
            }
            _ => None,
        };

        // Resolve/materialize LHS (must be contiguous F32)
        let lhs_needs_batch_bcast = total_batch > 1 && lhs_batch_numel != 1 && lhs_batch_shape != out_batch_shape;
        let lhs_phys = if !lhs_needs_batch_bcast {
            if let Some(base) = self.contiguous_f32_base(lhs) {
                base
            } else {
                // Check if LHS is a simple 2D Permute([1, 0]) of contiguous F32 (only when not Q4)
                let v = &self.views[lhs.0];
                if use_q4.is_none()
                    && v.meta.dtype == DType::F32
                    && v.meta.offset == 0
                    && v.meta.rank() == 2
                    && v.meta.strides == [1, v.meta.shape[0]]
                {
                    transpose_lhs = !transpose_lhs;
                    v.base
                } else {
                    self.emit_materialize_f32(lhs, lhs_shape.clone())
                }
            }
        } else {
            let mut target = out_batch_shape.to_vec();
            target.push(lhs_shape[lhs_shape.len() - 2]);
            target.push(lhs_shape[lhs_shape.len() - 1]);
            self.emit_materialize_f32(lhs, target)
        };

        // Resolve/materialize RHS
        let rhs_needs_batch_bcast = total_batch > 1 && rhs_batch_numel != 1 && rhs_batch_shape != out_batch_shape;
        let rhs_phys = if use_q4.is_some() {
            rhs_view.base
        } else if !rhs_needs_batch_bcast {
            if let Some(base) = self.contiguous_f32_base(rhs) {
                base
            } else {
                let v = &self.views[rhs.0];
                if v.meta.dtype == DType::F32
                    && v.meta.offset == 0
                    && v.meta.rank() == 2
                    && v.meta.strides == [1, v.meta.shape[0]]
                {
                    transpose_rhs = !transpose_rhs;
                    v.base
                } else {
                    self.emit_materialize_f32(rhs, rhs_shape.clone())
                }
            }
        } else {
            let mut target = out_batch_shape.to_vec();
            target.push(rhs_shape[rhs_shape.len() - 2]);
            target.push(rhs_shape[rhs_shape.len() - 1]);
            self.emit_materialize_f32(rhs, target)
        };

        // Lower built-in IR epilogue into (EpilogueKind, optional bias, optional post-stage)
        enum PostGemm {
            None,
            BiasAdd { bias: NodeId, out_dtype: DType },
            BoundaryExportI8 { scale: f32 },
            Q4Quantize { group_size: usize, is_boundary_export: bool },
        }

        let check_bias_1d = |this: &Self, bias_id: NodeId| -> Option<NodeId> {
            let v = &this.views[bias_id.0];
            if this.const_val[bias_id.0].is_some()
                || v.meta.dtype != DType::F32
                || v.meta.offset != 0
                || !v.meta.is_contiguous()
            {
                return None;
            }
            if v.meta.numel() == n && v.meta.shape.last() == Some(&n) {
                Some(v.base)
            } else {
                None
            }
        };

        let mut ep_kind = EpilogueKind::None;
        let mut bias_phys: Option<NodeId> = None;
        let mut post = PostGemm::None;
        let mut boundary_export_fused = false;

        match *ir_epilogue {
            GemmEpilogue::None => {}
            GemmEpilogue::Bias { bias } => {
                if let Some(b) = check_bias_1d(self, bias) {
                    ep_kind = EpilogueKind::Bias;
                    bias_phys = Some(b);
                } else {
                    post = PostGemm::BiasAdd {
                        bias,
                        out_dtype: DType::F32,
                    };
                }
            }
            GemmEpilogue::SiLU => {
                ep_kind = EpilogueKind::SiLU;
            }
            GemmEpilogue::BiasSiLU { bias } => {
                if let Some(b) = check_bias_1d(self, bias) {
                    ep_kind = EpilogueKind::BiasSiLU;
                    bias_phys = Some(b);
                } else {
                    // Fallback: materialize Bias + SiLU in elementwise stage
                    return Err(CodegenError::UnsupportedEpilogue(
                        "non-1D BiasSiLU GEMM epilogue is not supported".into(),
                    ));
                }
            }
            GemmEpilogue::Cast { to } => match to {
                DType::F32 => ep_kind = EpilogueKind::None,
                DType::F16 => ep_kind = EpilogueKind::CastF16,
                DType::I8 => ep_kind = EpilogueKind::CastI8,
                DType::Q4Block { group_size } => {
                    post = PostGemm::Q4Quantize {
                        group_size,
                        is_boundary_export: false,
                    };
                }
            },
            GemmEpilogue::BiasCast { bias, to } => match (check_bias_1d(self, bias), to) {
                (Some(b), DType::F32) => {
                    ep_kind = EpilogueKind::Bias;
                    bias_phys = Some(b);
                }
                (Some(b), DType::F16) => {
                    ep_kind = EpilogueKind::BiasCastF16;
                    bias_phys = Some(b);
                }
                (Some(b), DType::I8) => {
                    ep_kind = EpilogueKind::BiasCastI8;
                    bias_phys = Some(b);
                }
                (Some(b), DType::Q4Block { group_size }) => {
                    ep_kind = EpilogueKind::Bias;
                    bias_phys = Some(b);
                    post = PostGemm::Q4Quantize {
                        group_size,
                        is_boundary_export: false,
                    };
                }
                (None, to) if !to.is_q4() => {
                    post = PostGemm::BiasAdd {
                        bias,
                        out_dtype: to,
                    };
                }
                (None, DType::Q4Block { .. }) => {
                    return Err(CodegenError::UnsupportedEpilogue(
                        "non-1D BiasCast to Q4Block is not supported".into(),
                    ));
                }
                _ => unreachable!(),
            },
            GemmEpilogue::BoundaryExport { compress_to, scale } => match compress_to {
                DType::F32 => {
                    ep_kind = EpilogueKind::None;
                    boundary_export_fused = true;
                }
                DType::F16 => {
                    ep_kind = EpilogueKind::CastF16;
                    boundary_export_fused = true;
                }
                DType::I8 if scale == 1.0 => {
                    ep_kind = EpilogueKind::CastI8;
                    boundary_export_fused = true;
                }
                DType::I8 => {
                    ep_kind = EpilogueKind::None;
                    post = PostGemm::BoundaryExportI8 { scale };
                }
                DType::Q4Block { group_size } => {
                    ep_kind = EpilogueKind::None;
                    post = PostGemm::Q4Quantize {
                        group_size,
                        is_boundary_export: true,
                    };
                }
            },
        }

        // Fold single-use trailing Bias / SiLU / Cast / BoundaryExport when post == None
        let mut final_out = gemm_id;
        let mut claimed_nodes = vec![gemm_id];

        if matches!(post, PostGemm::None) {
            // 1. Optional trailing 1D Bias Add when ep_kind == None
            if ep_kind == EpilogueKind::None
                && !self.is_output[final_out.0]
                && self.consumers[final_out.0].len() == 1
            {
                let cons = self.consumers[final_out.0][0];
                if !self.claimed[cons.0] {
                    if let Op::Add(aa, ab) = *self.op(cons) {
                        let other = if aa == final_out {
                            Some(ab)
                        } else if ab == final_out {
                            Some(aa)
                        } else {
                            None
                        };
                        if let Some(b_cand) = other {
                            if let Some(b_base) = self.last_dim_1d_f32_base(b_cand, n) {
                                ep_kind = EpilogueKind::Bias;
                                bias_phys = Some(b_base);
                                final_out = cons;
                                claimed_nodes.push(cons);
                            }
                        }
                    }
                }
            }

            // 2. Optional trailing SiLU when ep_kind == None or Bias
            if matches!(ep_kind, EpilogueKind::None | EpilogueKind::Bias) {
                if let Some((silu_out, silu_nodes)) = self.match_trailing_silu(final_out) {
                    ep_kind = match ep_kind {
                        EpilogueKind::None => EpilogueKind::SiLU,
                        EpilogueKind::Bias => EpilogueKind::BiasSiLU,
                        _ => unreachable!(),
                    };
                    final_out = silu_out;
                    claimed_nodes.extend(silu_nodes);
                }
            }

            // 3. Optional trailing Cast(F16|I8) or BoundaryExport(F32|F16|I8@1.0) when None/Bias
            if matches!(ep_kind, EpilogueKind::None | EpilogueKind::Bias)
                && !self.is_output[final_out.0]
                && self.consumers[final_out.0].len() == 1
            {
                let cons = self.consumers[final_out.0][0];
                if !self.claimed[cons.0] {
                    match *self.op(cons) {
                        Op::Cast { input, to } if input == final_out => match to {
                            DType::F16 => {
                                ep_kind = if ep_kind == EpilogueKind::Bias {
                                    EpilogueKind::BiasCastF16
                                } else {
                                    EpilogueKind::CastF16
                                };
                                final_out = cons;
                                claimed_nodes.push(cons);
                            }
                            DType::I8 => {
                                ep_kind = if ep_kind == EpilogueKind::Bias {
                                    EpilogueKind::BiasCastI8
                                } else {
                                    EpilogueKind::CastI8
                                };
                                final_out = cons;
                                claimed_nodes.push(cons);
                            }
                            _ => {}
                        },
                        Op::BoundaryExport {
                            input,
                            compress_to,
                            scale,
                        } if input == final_out => match compress_to {
                            DType::F32 => {
                                boundary_export_fused = true;
                                final_out = cons;
                                claimed_nodes.push(cons);
                            }
                            DType::F16 => {
                                ep_kind = if ep_kind == EpilogueKind::Bias {
                                    EpilogueKind::BiasCastF16
                                } else {
                                    EpilogueKind::CastF16
                                };
                                boundary_export_fused = true;
                                final_out = cons;
                                claimed_nodes.push(cons);
                            }
                            DType::I8 if scale == 1.0 => {
                                ep_kind = if ep_kind == EpilogueKind::Bias {
                                    EpilogueKind::BiasCastI8
                                } else {
                                    EpilogueKind::CastI8
                                };
                                boundary_export_fused = true;
                                final_out = cons;
                                claimed_nodes.push(cons);
                            }
                            _ => {}
                        },
                        _ => {}
                    }
                }
            }
        }

        for cid in claimed_nodes {
            self.claimed[cid.0] = true;
        }
        if boundary_export_fused {
            self.num_boundary_exports_fused += 1;
        }

        // Compute effective batch / strides (flatten [B, M, K] x [N, K] into [B*M, K] x [N, K]
        // when transpose_lhs == false and RHS is shared across batches!)
        let (eff_batch, eff_m, stride_a, stride_b, stride_c) =
            if total_batch > 1 && !transpose_lhs && rhs_batch_numel == 1 && lhs_batch_numel == total_batch {
                (1u32, (total_batch * m) as u32, 0u64, 0u64, 0u64)
            } else {
                let sa = if total_batch == 1 || lhs_batch_numel == 1 {
                    0u64
                } else {
                    (m * k * 4) as u64
                };
                let sb = if total_batch == 1 || rhs_batch_numel == 1 {
                    0u64
                } else {
                    (k * n * 4) as u64
                };
                let sc = if total_batch == 1 {
                    0u64
                } else {
                    (m * n * ep_kind.output_elem_bytes()) as u64
                };
                (total_batch as u32, m as u32, sa, sb, sc)
            };

        let gemm_out_id = if matches!(post, PostGemm::None) {
            final_out
        } else {
            self.alloc_synth_id()
        };

        self.stages.push(FusedStage::Gemm(GemmStage {
            lhs: lhs_phys,
            rhs: rhs_phys,
            bias: bias_phys,
            output: gemm_out_id,
            transpose_lhs,
            transpose_rhs,
            epilogue: ep_kind,
            q4_group_size: use_q4,
            batch: eff_batch,
            m: eff_m,
            n: n as u32,
            k: k as u32,
            batch_stride_a_bytes: stride_a,
            batch_stride_b_bytes: stride_b,
            batch_stride_c_bytes: stride_c,
            out_shape: out_shape.clone(),
            boundary_export_fused,
        }));

        match post {
            PostGemm::None => {}
            PostGemm::BiasAdd { bias, out_dtype } => {
                let b_view = self.views[bias.0].clone();
                let b_meta = b_view
                    .meta
                    .broadcast_to(out_shape.clone())
                    .expect("validated bias broadcast");
                let out_ep = if out_dtype == DType::F32 {
                    OutputEpilogue::None
                } else {
                    OutputEpilogue::Cast { to: out_dtype }
                };
                self.stages
                    .push(FusedStage::Elementwise(FusedElementwiseStage {
                        shape: out_shape.clone(),
                        inputs: vec![
                            ExternalInput {
                                node_id: gemm_out_id,
                                meta: TensorMeta::contiguous(out_shape, DType::F32),
                                pad: None,
                            },
                            ExternalInput {
                                node_id: b_view.base,
                                meta: b_meta,
                                pad: None,
                            },
                        ],
                        ops: vec![
                            ScalarOp::Load { input_idx: 0 },
                            ScalarOp::Load { input_idx: 1 },
                            ScalarOp::Add(0, 1),
                        ],
                        outputs: vec![ElementwiseOutput {
                            node_id: final_out,
                            src_ssa: 2,
                            epilogue: out_ep,
                        }],
                        boundary_exports_fused: 0,
                    }));
            }
            PostGemm::BoundaryExportI8 { scale } => {
                self.stages
                    .push(FusedStage::Elementwise(FusedElementwiseStage {
                        shape: out_shape.clone(),
                        inputs: vec![ExternalInput {
                            node_id: gemm_out_id,
                            meta: TensorMeta::contiguous(out_shape, DType::F32),
                            pad: None,
                        }],
                        ops: vec![ScalarOp::Load { input_idx: 0 }],
                        outputs: vec![ElementwiseOutput {
                            node_id: final_out,
                            src_ssa: 0,
                            epilogue: OutputEpilogue::BoundaryExport {
                                compress_to: DType::I8,
                                scale,
                            },
                        }],
                        boundary_exports_fused: 0,
                    }));
            }
            PostGemm::Q4Quantize {
                group_size,
                is_boundary_export,
            } => {
                self.stages.push(FusedStage::Q4Quantize(Q4QuantizeStage {
                    input: gemm_out_id,
                    input_dtype: DType::F32,
                    output: final_out,
                    shape: out_shape,
                    group_size,
                    is_boundary_export,
                }));
            }
        }

        Ok(())
    }

    // ------------------------------------------------------------------------
    // Pass 6: Q4Quantize / Q4Dequantize stages
    // ------------------------------------------------------------------------
    fn match_q4_pass(&mut self) {
        let n = self.graph.nodes().len();
        for idx in 0..n {
            let id = NodeId(idx);
            if self.claimed[idx] {
                continue;
            }
            match self.graph.node(id).op.clone() {
                Op::Cast {
                    input,
                    to: DType::Q4Block { group_size },
                } => {
                    self.emit_q4_quantize(id, input, group_size, false);
                }
                Op::BoundaryExport {
                    input,
                    compress_to: DType::Q4Block { group_size },
                    ..
                } => {
                    self.emit_q4_quantize(id, input, group_size, true);
                }
                Op::Cast { input, to } if self.meta(input).dtype.is_q4() => {
                    let DType::Q4Block { group_size } = self.meta(input).dtype else {
                        unreachable!();
                    };
                    if to.is_q4() {
                        // Q4 -> Q4 re-quantize via F32 intermediate
                        let f32_tmp = self.alloc_synth_id();
                        let shape = self.meta(id).shape.clone();
                        let DType::Q4Block { group_size: dst_gs } = to else {
                            unreachable!();
                        };
                        self.stages.push(FusedStage::Q4Dequantize(Q4DequantizeStage {
                            input: self.views[input.0].base,
                            output: f32_tmp,
                            shape: shape.clone(),
                            group_size,
                            output_dtype: DType::F32,
                        }));
                        self.stages.push(FusedStage::Q4Quantize(Q4QuantizeStage {
                            input: f32_tmp,
                            input_dtype: DType::F32,
                            output: id,
                            shape,
                            group_size: dst_gs,
                            is_boundary_export: false,
                        }));
                    } else {
                        self.stages.push(FusedStage::Q4Dequantize(Q4DequantizeStage {
                            input: self.views[input.0].base,
                            output: id,
                            shape: self.meta(id).shape.clone(),
                            group_size,
                            output_dtype: to,
                        }));
                    }
                    self.claimed[idx] = true;
                }
                Op::BoundaryImport {
                    input,
                    decompress_from: DType::Q4Block { group_size },
                    output_dtype,
                    ..
                } => {
                    self.stages.push(FusedStage::Q4Dequantize(Q4DequantizeStage {
                        input: self.views[input.0].base,
                        output: id,
                        shape: self.meta(id).shape.clone(),
                        group_size,
                        output_dtype,
                    }));
                    self.claimed[idx] = true;
                }
                _ => {}
            }
        }
    }

    fn emit_q4_quantize(
        &mut self,
        out_id: NodeId,
        input: NodeId,
        group_size: usize,
        is_boundary_export: bool,
    ) {
        let shape = self.meta(out_id).shape.clone();
        let view = self.views[input.0].clone();
        let (in_phys, in_dtype) = if self.const_val[input.0].is_none()
            && view.meta.offset == 0
            && view.meta.is_contiguous()
            && matches!(view.meta.dtype, DType::F32 | DType::F16)
        {
            (view.base, view.meta.dtype)
        } else {
            (self.emit_materialize_f32(input, shape.clone()), DType::F32)
        };
        self.stages.push(FusedStage::Q4Quantize(Q4QuantizeStage {
            input: in_phys,
            input_dtype: in_dtype,
            output: out_id,
            shape,
            group_size,
            is_boundary_export,
        }));
        self.claimed[out_id.0] = true;
    }

    // ------------------------------------------------------------------------
    // Pass 7: General FusedReduction (Sum / MaxReduce)
    // ------------------------------------------------------------------------
    fn match_general_reduction_pass(&mut self) {
        let n = self.graph.nodes().len();
        for idx in 0..n {
            let id = NodeId(idx);
            if self.claimed[idx] {
                continue;
            }
            let (kind, input, axes) = match &self.graph.node(id).op {
                Op::Sum { input, axes, .. } => (ReduceKind::Sum, *input, axes.clone()),
                Op::MaxReduce { input, axes, .. } => (ReduceKind::Max, *input, axes.clone()),
                _ => continue,
            };

            let mut sorted_axes = axes;
            sorted_axes.sort_unstable();
            let in_shape = self.meta(input).shape.clone();

            // 1. Fuse single-use elementwise + view + BoundaryImport prologue
            let mut consumer_set = HashSet::new();
            consumer_set.insert(id);
            let (prologue, prologue_nodes) = self.build_prologue_for_node(
                input,
                &consumer_set,
                MAX_PROLOGUE_OPS,
                MAX_PROLOGUE_INPUTS,
            );

            // 2. Fuse single-use same-shape elementwise + Cast + BoundaryExport epilogue
            let (final_out, epilogue_dag, output_epilogue, epilogue_nodes) =
                self.build_reduction_epilogue(id);

            let prologue_exports = prologue_nodes
                .iter()
                .filter(|&&nid| matches!(self.op(nid), Op::BoundaryExport { .. }))
                .count();
            self.claimed[idx] = true;
            for pn in prologue_nodes {
                self.claimed[pn.0] = true;
            }
            for en in epilogue_nodes {
                self.claimed[en.0] = true;
            }
            self.num_boundary_exports_fused += prologue_exports;
            if output_epilogue.is_boundary_export() {
                self.num_boundary_exports_fused += 1;
            }

            let out_shape = self.meta(final_out).shape.clone();
            self.stages
                .push(FusedStage::GeneralReduction(GeneralReductionStage {
                    kind,
                    in_shape,
                    out_shape,
                    axes: sorted_axes,
                    prologue,
                    epilogue_dag,
                    output_epilogue,
                    output: final_out,
                }));
        }
    }

    /// Build an inline [`ScalarDag`] prologue for `root_input`, absorbing single-use unclaimed
    /// non-Q4 elementwise/BoundaryImport ops of identical shape whose consumers lie inside
    /// `root_consumers` (or inside the absorbed prologue itself).
    fn build_prologue_for_node(
        &self,
        root_input: NodeId,
        root_consumers: &HashSet<NodeId>,
        max_ops: usize,
        max_inputs: usize,
    ) -> (ScalarDag, HashSet<NodeId>) {
        let target_shape = &self.meta(root_input).shape;

        // Greedily collect candidate absorbed nodes backwards from `root_input`.
        let mut absorbed = HashSet::new();
        let mut queue = VecDeque::new();
        queue.push_back(root_input);

        while let Some(cand) = queue.pop_front() {
            if absorbed.contains(&cand) || self.claimed[cand.0] || self.is_output[cand.0] {
                continue;
            }
            if !self.is_fusable_elementwise_node(cand) {
                continue;
            }
            if &self.meta(cand).shape != target_shape {
                continue;
            }
            // Check all consumers of `cand` are inside `root_consumers` or `absorbed`
            let all_cons_inside = self.consumers[cand.0]
                .iter()
                .all(|c| root_consumers.contains(c) || absorbed.contains(c));
            if !all_cons_inside {
                continue;
            }
            if absorbed.len() >= max_ops {
                break;
            }
            absorbed.insert(cand);
            for dep in self.graph.node(cand).inputs() {
                if !dep.0.eq(&cand.0) {
                    queue.push_back(dep);
                }
            }
        }

        // Verify external input count does not exceed `max_inputs`; if it does, fall back to direct load.
        let mut builder = ScalarDagBuilder::new(self);
        let root_ssa = builder.lower_node(root_input, &absorbed);
        if builder.inputs.len() > max_inputs || builder.ops.len() > max_ops + max_inputs {
            let empty = HashSet::new();
            let mut simple = ScalarDagBuilder::new(self);
            let r = simple.lower_node(root_input, &empty);
            return (simple.finish(r), empty);
        }
        (builder.finish(root_ssa), absorbed)
    }

    /// Greedily fuse single-use same-shape elementwise ops + trailing `Cast`/`BoundaryExport`
    /// directly after a reduction node `red_id`.
    fn build_reduction_epilogue(
        &self,
        red_id: NodeId,
    ) -> (NodeId, Option<ScalarDag>, OutputEpilogue, Vec<NodeId>) {
        let target_shape = &self.meta(red_id).shape;
        let mut chain = Vec::new();
        let mut cur = red_id;

        while !self.is_output[cur.0] && self.consumers[cur.0].len() == 1 {
            let cons = self.consumers[cur.0][0];
            if self.claimed[cons.0] {
                break;
            }
            if &self.meta(cons).shape != target_shape {
                break;
            }
            // Stop before Cast/BoundaryExport so we handle them as OutputEpilogue if terminal
            match self.op(cons) {
                Op::Cast { to, .. } if !to.is_q4() => {
                    if self.is_output[cons.0] || self.consumers[cons.0].is_empty() {
                        break;
                    }
                    // Could also be terminal for this epilogue even if it has downstream consumers
                    break;
                }
                Op::BoundaryExport { compress_to, .. } if !compress_to.is_q4() => break,
                _ => {}
            }
            if !self.is_fusable_elementwise_node(cons) {
                break;
            }
            if chain.len() >= MAX_EPILOGUE_OPS {
                break;
            }
            chain.push(cons);
            cur = cons;
        }

        // Check trailing Cast / BoundaryExport on `cur`
        let (final_out, out_ep, ep_node) = self.match_trailing_output_epilogue(cur);
        if let Some(en) = ep_node {
            chain.push(en);
        }

        // Build ScalarDag over the non-terminal elementwise ops (excluding `ep_node`)
        let ew_nodes: Vec<NodeId> = chain
            .iter()
            .copied()
            .filter(|&nid| Some(nid) != ep_node)
            .collect();

        if ew_nodes.is_empty() {
            return (final_out, None, out_ep, chain);
        }

        let mut builder = ScalarDagBuilder::new(self);
        let red_ssa = builder.push_op(ScalarOp::ReduceVal);
        builder.node_to_ssa.insert(red_id, red_ssa);

        let absorbed: HashSet<NodeId> = ew_nodes.iter().copied().collect();
        let root_ssa = builder.lower_node(cur, &absorbed);

        if builder.inputs.len() > MAX_EPILOGUE_INPUTS {
            // Too many external inputs; only fuse trailing Cast/BoundaryExport on `red_id`
            let (f_out, f_ep, f_node) = self.match_trailing_output_epilogue(red_id);
            let claimed = f_node.into_iter().collect();
            return (f_out, None, f_ep, claimed);
        }

        (final_out, Some(builder.finish(root_ssa)), out_ep, chain)
    }

    fn is_fusable_elementwise_node(&self, id: NodeId) -> bool {
        match *self.op(id) {
            Op::Add(_, _)
            | Op::Mul(_, _)
            | Op::Max(_, _)
            | Op::Neg(_)
            | Op::Recip(_)
            | Op::Exp(_)
            | Op::Log(_)
            | Op::Rsqrt(_)
            | Op::Where { .. } => true,
            Op::Cast { input, to } => !to.is_q4() && !self.meta(input).dtype.is_q4(),
            Op::BoundaryExport { compress_to, .. } => !compress_to.is_q4(),
            Op::BoundaryImport {
                decompress_from, ..
            } => !decompress_from.is_q4(),
            _ => false,
        }
    }

    fn is_fusable_ew_cluster_node(&self, id: NodeId) -> bool {
        self.is_fusable_elementwise_node(id) || matches!(self.op(id), Op::Pad { .. })
    }

    // ------------------------------------------------------------------------
    // Pass 8: Greedy FusedElementwise clustering
    // ------------------------------------------------------------------------
    fn match_elementwise_clusters_pass(&mut self) {
        let n = self.graph.nodes().len();

        for seed_idx in 0..n {
            if self.claimed[seed_idx] {
                continue;
            }
            let seed = NodeId(seed_idx);
            if !self.is_fusable_ew_cluster_node(seed) {
                continue;
            }

            let target_shape = self.meta(seed).shape.clone();
            let mut cluster: Vec<NodeId> = vec![seed];
            let mut in_cluster = vec![false; n];
            in_cluster[seed_idx] = true;

            // Fixed-point forward + backward connected-component absorption (100% cycle-free).
            loop {
                let mut changed = false;

                // Forward reachability outside cluster:
                // `reaches_from_cluster[u]` is true iff `u` is NOT in `cluster` and depends
                // (directly or transitively) on at least one node in `cluster`.
                let mut reaches_from_cluster = vec![false; n];
                for u_idx in 0..n {
                    if in_cluster[u_idx] {
                        continue;
                    }
                    let deps = self.graph.node(NodeId(u_idx)).inputs();
                    let any_in = deps.iter().any(|d| in_cluster[d.0]);
                    let any_out = deps.iter().any(|d| reaches_from_cluster[d.0]);

                    // Op::Pad requires an external materialized input buffer, so never absorb
                    // an Op::Pad downstream of a node already inside this cluster.
                    let is_pad = matches!(self.op(NodeId(u_idx)), Op::Pad { .. });
                    let eligible = !self.claimed[u_idx]
                        && !is_pad
                        && self.is_fusable_elementwise_node(NodeId(u_idx))
                        && self.meta(NodeId(u_idx)).shape == target_shape
                        && any_in
                        && !any_out
                        && cluster.len() < MAX_EW_CLUSTER_OPS;

                    if eligible {
                        in_cluster[u_idx] = true;
                        cluster.push(NodeId(u_idx));
                        let (num_in, num_out) = self.count_cluster_io(&cluster, &in_cluster);
                        if num_in > MAX_EW_CLUSTER_INPUTS || num_out > MAX_EW_CLUSTER_OUTPUTS {
                            cluster.pop();
                            in_cluster[u_idx] = false;
                            reaches_from_cluster[u_idx] = true;
                        } else {
                            changed = true;
                        }
                    } else if any_in || any_out {
                        reaches_from_cluster[u_idx] = true;
                    }
                }

                // Backward reachability to cluster (to pull in cycle-free sibling/predecessor
                // branches such as `Where(cond, branchA, branchB)` or `Add(Pad(x), y)`):
                // `reaches_to_cluster[u]` is true iff `u` is NOT in `cluster` and can reach a
                // node in `cluster` via a path of length >= 1.
                let mut reaches_to_cluster = vec![false; n];
                for u_idx in (0..n).rev() {
                    if in_cluster[u_idx] {
                        continue;
                    }
                    let cons = &self.consumers[u_idx];
                    let any_direct = cons.iter().any(|c| in_cluster[c.0]);
                    let any_indirect = cons.iter().any(|c| reaches_to_cluster[c.0]);
                    // Never absorb the input operand of an Op::Pad already in this cluster.
                    let feeds_pad_in_cluster = cons
                        .iter()
                        .any(|c| in_cluster[c.0] && matches!(self.op(*c), Op::Pad { .. }));

                    // Adding `u` is cycle-free iff `u` does not depend on cluster
                    // (`!reaches_from_cluster[u]`) AND no external consumer of `u` reaches cluster
                    // (`!any_indirect`).
                    let eligible = !self.claimed[u_idx]
                        && self.is_fusable_ew_cluster_node(NodeId(u_idx))
                        && self.meta(NodeId(u_idx)).shape == target_shape
                        && any_direct
                        && !any_indirect
                        && !reaches_from_cluster[u_idx]
                        && !feeds_pad_in_cluster
                        && cluster.len() < MAX_EW_CLUSTER_OPS;

                    if eligible {
                        in_cluster[u_idx] = true;
                        cluster.push(NodeId(u_idx));
                        let (num_in, num_out) = self.count_cluster_io(&cluster, &in_cluster);
                        if num_in > MAX_EW_CLUSTER_INPUTS || num_out > MAX_EW_CLUSTER_OUTPUTS {
                            cluster.pop();
                            in_cluster[u_idx] = false;
                            reaches_to_cluster[u_idx] = true;
                        } else {
                            changed = true;
                        }
                    } else if any_direct || any_indirect {
                        reaches_to_cluster[u_idx] = true;
                    }
                }

                if !changed {
                    break;
                }
            }
            cluster.sort_unstable();

            // Build FusedElementwiseStage from `cluster`
            let cluster_set: HashSet<NodeId> = cluster.iter().copied().collect();
            let mut outputs_ids = Vec::new();
            for &nid in &cluster {
                let has_external_consumer = self.consumers[nid.0]
                    .iter()
                    .any(|c| !cluster_set.contains(c));
                if self.is_output[nid.0] || has_external_consumer {
                    outputs_ids.push(nid);
                }
            }
            if outputs_ids.is_empty() {
                // Dead code (no consumers and not a graph output) — still claim it and skip
                for &nid in &cluster {
                    self.claimed[nid.0] = true;
                }
                continue;
            }

            // If any Op::Pad in the cluster reads from a Constant (or view of Constant),
            // materialize it into a backing F32 buffer first so predicated loads have a valid ptr.
            let mut pad_const_overrides: HashMap<NodeId, NodeId> = HashMap::new();
            for &nid in &cluster {
                if let Op::Pad { input, .. } = *self.op(nid) {
                    if self.const_val[input.0].is_some() && !pad_const_overrides.contains_key(&input) {
                        let synth = self.emit_materialize_f32(input, self.meta(input).shape.clone());
                        pad_const_overrides.insert(input, synth);
                    }
                }
            }

            let mut builder = ScalarDagBuilder::with_pad_overrides(self, pad_const_overrides);
            let mut ew_outputs = Vec::with_capacity(outputs_ids.len());
            let mut boundary_exports_fused = 0usize;

            for &out_id in &outputs_ids {
                // If `out_id` is a terminal Cast or BoundaryExport with no internal consumers,
                // lower its input directly and apply the OutputEpilogue on store!
                let has_internal_consumer = self.consumers[out_id.0]
                    .iter()
                    .any(|c| cluster_set.contains(c));
                if !has_internal_consumer {
                    match *self.op(out_id) {
                        Op::Cast { input, to } if !to.is_q4() => {
                            let src_ssa = builder.lower_node(input, &cluster_set);
                            let ep = if to == DType::F32 {
                                OutputEpilogue::None
                            } else {
                                OutputEpilogue::Cast { to }
                            };
                            ew_outputs.push(ElementwiseOutput {
                                node_id: out_id,
                                src_ssa,
                                epilogue: ep,
                            });
                            continue;
                        }
                        Op::BoundaryExport {
                            input,
                            compress_to,
                            scale,
                        } if !compress_to.is_q4() => {
                            let src_ssa = builder.lower_node(input, &cluster_set);
                            if cluster.len() > 1 {
                                boundary_exports_fused += 1;
                            }
                            ew_outputs.push(ElementwiseOutput {
                                node_id: out_id,
                                src_ssa,
                                epilogue: OutputEpilogue::BoundaryExport { compress_to, scale },
                            });
                            continue;
                        }
                        _ => {}
                    }
                }
                let src_ssa = builder.lower_node(out_id, &cluster_set);
                let out_dt = self.meta(out_id).dtype;
                let ep = if out_dt == DType::F32 {
                    OutputEpilogue::None
                } else {
                    OutputEpilogue::Cast { to: out_dt }
                };
                ew_outputs.push(ElementwiseOutput {
                    node_id: out_id,
                    src_ssa,
                    epilogue: ep,
                });
            }

            let (ew_inputs, ew_ops) = (builder.inputs, builder.ops);

            for &nid in &cluster {
                self.claimed[nid.0] = true;
            }
            self.num_boundary_exports_fused += boundary_exports_fused;

            self.stages
                .push(FusedStage::Elementwise(FusedElementwiseStage {
                    shape: target_shape,
                    inputs: ew_inputs,
                    ops: ew_ops,
                    outputs: ew_outputs,
                    boundary_exports_fused,
                }));
        }
    }

    fn count_cluster_io(&self, cluster: &[NodeId], in_cluster: &[bool]) -> (usize, usize) {
        let mut ext_inputs = HashSet::new();
        let mut num_outputs = 0usize;
        for &nid in cluster {
            if let Op::Pad {
                input,
                ref padding,
                value,
            } = *self.op(nid)
            {
                let v = &self.views[input.0];
                ext_inputs.insert((
                    v.base,
                    v.meta.strides.clone(),
                    v.meta.offset,
                    Some((padding.clone(), v.meta.shape.clone(), value.to_bits())),
                ));
            } else {
                for dep in self.graph.node(nid).inputs() {
                    if !in_cluster[dep.0] && self.const_val[dep.0].is_none() {
                        let v = &self.views[dep.0];
                        ext_inputs.insert((v.base, v.meta.strides.clone(), v.meta.offset, None));
                    }
                }
            }
            let has_ext_cons = self.consumers[nid.0].iter().any(|c| !in_cluster[c.0]);
            if self.is_output[nid.0] || has_ext_cons {
                num_outputs += 1;
            }
        }
        (ext_inputs.len(), num_outputs)
    }

    // ------------------------------------------------------------------------
    // Pass 9: Materialize any graph outputs that are Constants or non-contiguous views
    // ------------------------------------------------------------------------
    fn materialize_view_outputs(&mut self) -> HashMap<NodeId, NodeId> {
        let mut aliases = HashMap::new();
        let mut handled = HashSet::new();

        for &out_id in self.graph.outputs() {
            if !handled.insert(out_id) || self.claimed[out_id.0] {
                continue;
            }
            match self.op(out_id) {
                Op::Input { .. } | Op::Parameter { .. } => {}
                Op::Constant { value } => {
                    let v = *value;
                    let shape = self.meta(out_id).shape.clone();
                    self.stages
                        .push(FusedStage::Elementwise(FusedElementwiseStage {
                            shape,
                            inputs: Vec::new(),
                            ops: vec![ScalarOp::Const(v)],
                            outputs: vec![ElementwiseOutput {
                                node_id: out_id,
                                src_ssa: 0,
                                epilogue: OutputEpilogue::None,
                            }],
                            boundary_exports_fused: 0,
                        }));
                    self.claimed[out_id.0] = true;
                }
                op if op.is_view() => {
                    if let Some(c) = self.const_val[out_id.0] {
                        let shape = self.meta(out_id).shape.clone();
                        self.stages
                            .push(FusedStage::Elementwise(FusedElementwiseStage {
                                shape,
                                inputs: Vec::new(),
                                ops: vec![ScalarOp::Const(c)],
                                outputs: vec![ElementwiseOutput {
                                    node_id: out_id,
                                    src_ssa: 0,
                                    epilogue: OutputEpilogue::None,
                                }],
                                boundary_exports_fused: 0,
                            }));
                        self.claimed[out_id.0] = true;
                    } else {
                        let view = self.views[out_id.0].clone();
                        if view.meta.offset == 0 && view.meta.is_contiguous() {
                            // Zero-copy contiguous view alias!
                            aliases.insert(out_id, view.base);
                        } else {
                            let ep = match view.meta.dtype {
                                DType::F32 => OutputEpilogue::None,
                                dt => OutputEpilogue::Cast { to: dt },
                            };
                            self.stages
                                .push(FusedStage::Elementwise(FusedElementwiseStage {
                                    shape: view.meta.shape.clone(),
                                    inputs: vec![ExternalInput {
                                        node_id: view.base,
                                        meta: view.meta,
                                        pad: None,
                                    }],
                                    ops: vec![ScalarOp::Load { input_idx: 0 }],
                                    outputs: vec![ElementwiseOutput {
                                        node_id: out_id,
                                        src_ssa: 0,
                                        epilogue: ep,
                                    }],
                                    boundary_exports_fused: 0,
                                }));
                            self.claimed[out_id.0] = true;
                        }
                    }
                }
                _ => {}
            }
        }

        aliases
    }
}

type PadKey = (Vec<(usize, usize)>, Vec<usize>, u32);
type InputInternKey = (NodeId, Vec<usize>, Vec<usize>, usize, DType, Option<PadKey>);

/// Helper building a deduplicated [`ScalarDag`] over a set of absorbed graph nodes.
struct ScalarDagBuilder<'a, 'g> {
    ctx: &'a FusionCtx<'g>,
    inputs: Vec<ExternalInput>,
    input_map: HashMap<InputInternKey, usize>,
    ops: Vec<ScalarOp>,
    node_to_ssa: HashMap<NodeId, usize>,
    pad_const_overrides: HashMap<NodeId, NodeId>,
}

impl<'a, 'g> ScalarDagBuilder<'a, 'g> {
    fn new(ctx: &'a FusionCtx<'g>) -> Self {
        Self::with_pad_overrides(ctx, HashMap::new())
    }

    fn with_pad_overrides(
        ctx: &'a FusionCtx<'g>,
        pad_const_overrides: HashMap<NodeId, NodeId>,
    ) -> Self {
        Self {
            ctx,
            inputs: Vec::new(),
            input_map: HashMap::new(),
            ops: Vec::new(),
            node_to_ssa: HashMap::new(),
            pad_const_overrides,
        }
    }

    fn push_op(&mut self, op: ScalarOp) -> usize {
        let idx = self.ops.len();
        self.ops.push(op);
        idx
    }

    fn intern_input(&mut self, view: &ResolvedView) -> usize {
        self.intern_input_with_pad(view.base, view.meta.clone(), None)
    }

    fn intern_input_with_pad(
        &mut self,
        node_id: NodeId,
        meta: TensorMeta,
        pad: Option<PadSpec>,
    ) -> usize {
        let pad_key = pad
            .as_ref()
            .map(|p| (p.padding.clone(), p.in_shape.clone(), p.value.to_bits()));
        let key = (
            node_id,
            meta.shape.clone(),
            meta.strides.clone(),
            meta.offset,
            meta.dtype,
            pad_key,
        );
        if let Some(&idx) = self.input_map.get(&key) {
            return idx;
        }
        let idx = self.inputs.len();
        self.inputs.push(ExternalInput { node_id, meta, pad });
        self.input_map.insert(key, idx);
        idx
    }

    fn lower_node(&mut self, id: NodeId, absorbed: &HashSet<NodeId>) -> usize {
        if let Some(&ssa) = self.node_to_ssa.get(&id) {
            return ssa;
        }
        if let Some(c) = self.ctx.const_val[id.0] {
            let ssa = self.push_op(ScalarOp::Const(c));
            self.node_to_ssa.insert(id, ssa);
            return ssa;
        }
        if !absorbed.contains(&id) {
            let view = &self.ctx.views[id.0];
            let input_idx = self.intern_input(view);
            let ssa = self.push_op(ScalarOp::Load { input_idx });
            self.node_to_ssa.insert(id, ssa);
            return ssa;
        }

        let op_ssa = match *self.ctx.op(id) {
            Op::Add(a, b) => {
                let sa = self.lower_node(a, absorbed);
                let sb = self.lower_node(b, absorbed);
                self.push_op(ScalarOp::Add(sa, sb))
            }
            Op::Mul(a, b) => {
                let sa = self.lower_node(a, absorbed);
                let sb = self.lower_node(b, absorbed);
                self.push_op(ScalarOp::Mul(sa, sb))
            }
            Op::Max(a, b) => {
                let sa = self.lower_node(a, absorbed);
                let sb = self.lower_node(b, absorbed);
                self.push_op(ScalarOp::Max(sa, sb))
            }
            Op::Neg(x) => {
                let sx = self.lower_node(x, absorbed);
                self.push_op(ScalarOp::Neg(sx))
            }
            Op::Recip(x) => {
                let sx = self.lower_node(x, absorbed);
                self.push_op(ScalarOp::Recip(sx))
            }
            Op::Exp(x) => {
                let sx = self.lower_node(x, absorbed);
                self.push_op(ScalarOp::Exp(sx))
            }
            Op::Log(x) => {
                let sx = self.lower_node(x, absorbed);
                self.push_op(ScalarOp::Log(sx))
            }
            Op::Rsqrt(x) => {
                let sx = self.lower_node(x, absorbed);
                self.push_op(ScalarOp::Rsqrt(sx))
            }
            Op::Where {
                cond,
                on_true,
                on_false,
            } => {
                let sc = self.lower_node(cond, absorbed);
                let st = self.lower_node(on_true, absorbed);
                let sf = self.lower_node(on_false, absorbed);
                self.push_op(ScalarOp::Where {
                    cond: sc,
                    on_true: st,
                    on_false: sf,
                })
            }
            Op::Cast { input, to } => {
                let sx = self.lower_node(input, absorbed);
                if to == DType::F32 {
                    sx
                } else {
                    self.push_op(ScalarOp::Cast { src: sx, to })
                }
            }
            Op::BoundaryExport {
                input,
                compress_to,
                scale,
            } => {
                let sx = self.lower_node(input, absorbed);
                self.push_op(ScalarOp::BoundaryExport {
                    src: sx,
                    compress_to,
                    scale,
                })
            }
            Op::BoundaryImport {
                input,
                decompress_from,
                output_dtype,
                scale,
            } => {
                let sx = self.lower_node(input, absorbed);
                self.push_op(ScalarOp::BoundaryImport {
                    src: sx,
                    decompress_from,
                    output_dtype,
                    scale,
                })
            }
            Op::Pad {
                input,
                ref padding,
                value,
            } => {
                let (node_id, meta) = if let Some(&synth_id) = self.pad_const_overrides.get(&input) {
                    (
                        synth_id,
                        TensorMeta::contiguous(self.ctx.meta(input).shape.clone(), DType::F32),
                    )
                } else {
                    let v = &self.ctx.views[input.0];
                    (v.base, v.meta.clone())
                };
                let pad_spec = PadSpec {
                    padding: padding.clone(),
                    in_shape: meta.shape.clone(),
                    value,
                };
                let input_idx = self.intern_input_with_pad(node_id, meta, Some(pad_spec));
                let load_ssa = self.push_op(ScalarOp::Load { input_idx });
                if self.ctx.meta(id).dtype == DType::I8 {
                    self.push_op(ScalarOp::Cast {
                        src: load_ssa,
                        to: DType::I8,
                    })
                } else {
                    load_ssa
                }
            }
            _ => unreachable!("non-elementwise op inside absorbed set"),
        };

        // Match `eval.rs`: FP16 arithmetic nodes round intermediate results to F16.
        let final_ssa = if self.ctx.meta(id).dtype == DType::F16
            && !matches!(
                self.ctx.op(id),
                Op::Cast { .. } | Op::BoundaryExport { .. } | Op::BoundaryImport { .. }
            )
        {
            self.push_op(ScalarOp::Cast {
                src: op_ssa,
                to: DType::F16,
            })
        } else {
            op_ssa
        };

        self.node_to_ssa.insert(id, final_ssa);
        final_ssa
    }

    fn finish(self, root: usize) -> ScalarDag {
        ScalarDag {
            inputs: self.inputs,
            ops: self.ops,
            root,
        }
    }
}

/// Topologically sort `stages` so every stage's input buffers are produced before it executes.
fn topo_sort_stages(stages: Vec<FusedStage>) -> Result<Vec<FusedStage>> {
    let m = stages.len();
    let mut producer_of: HashMap<NodeId, usize> = HashMap::new();
    for (i, st) in stages.iter().enumerate() {
        for out in st.outputs() {
            producer_of.insert(out, i);
        }
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut in_deg: Vec<usize> = vec![0; m];

    for (i, st) in stages.iter().enumerate() {
        let mut seen_deps = HashSet::new();
        for inp in st.input_nodes() {
            if let Some(&p) = producer_of.get(&inp) {
                if p != i && seen_deps.insert(p) {
                    adj[p].push(i);
                    in_deg[i] += 1;
                }
            }
        }
    }

    // Deterministic consumer-first tie-breaking: schedule ready consumer stages (those with
    // dependencies on earlier stages) before starting new independent root stages so live
    // intermediate buffers (such as `raw_dw` before in-place `grad_acc` addition) are freed
    // immediately, minimizing peak transient scratchpad VRAM.
    let orig_in_deg = in_deg.clone();
    let stage_priority: Vec<usize> = stages
        .iter()
        .map(|s| s.outputs().iter().map(|n| n.0).min().unwrap_or(usize::MAX))
        .collect();

    let mut ready: BTreeSet<(usize, usize, usize)> = BTreeSet::new();
    for i in 0..m {
        if in_deg[i] == 0 {
            let group = usize::from(orig_in_deg[i] == 0);
            ready.insert((group, stage_priority[i], i));
        }
    }

    let mut order = Vec::with_capacity(m);
    let mut step_counter = 0usize;
    while let Some((_, _, u)) = ready.pop_first() {
        order.push(u);
        step_counter += 1;
        for &v in &adj[u] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                let group = usize::from(orig_in_deg[v] == 0);
                // LIFO for ready consumers so newly unlocked consumers immediately free
                // their producer's scratchpad buffer.
                let prio = if group == 0 {
                    usize::MAX - step_counter
                } else {
                    stage_priority[v]
                };
                ready.insert((group, prio, v));
            }
        }
    }

    if order.len() != m {
        return Err(CodegenError::InvalidConfig(
            "cyclic stage dependency detected during graph fusion".into(),
        ));
    }

    let mut slots: Vec<Option<FusedStage>> = stages.into_iter().map(Some).collect();
    let sorted = order
        .into_iter()
        .map(|i| slots[i].take().expect("stage taken once"))
        .collect();
    Ok(sorted)
}

/// Run the greedy graph fusion and pattern-matching pass over `graph`.
pub fn fuse_graph(graph: &Graph) -> Result<FusedPlan> {
    graph.validate()?;

    let mut ctx = FusionCtx::new(graph);

    // 1. High-level fused reduction/normalization matchers (largest patterns first!)
    ctx.match_cross_entropy_pass();
    ctx.match_log_softmax_pass();
    ctx.match_softmax_pass();
    ctx.match_rmsnorm_pass();

    // 2. GEMM epilogue & BoundaryExport folding (+ input materialization if needed)
    ctx.match_gemm_pass()?;

    // 3. Q4Block quantize / dequantize stages
    ctx.match_q4_pass();

    // 4. General Sum / MaxReduce with fused prologue & epilogue
    ctx.match_general_reduction_pass();

    // 5. Greedy cycle-free elementwise clustering
    ctx.match_elementwise_clusters_pass();

    // 6. Materialize Constant or non-contiguous view graph outputs; alias contiguous view outputs
    let output_aliases = ctx.materialize_view_outputs();

    // 7. Topologically sort stages
    let stages = topo_sort_stages(ctx.stages)?;

    Ok(FusedPlan {
        stages,
        resolved_views: ctx.views,
        output_aliases,
        graph_outputs: graph.outputs().to_vec(),
        num_graph_nodes: graph.nodes().len(),
        num_boundary_exports_fused: ctx.num_boundary_exports_fused,
    })
}
