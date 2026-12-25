//! Decoupled reverse-mode automatic differentiation (autograd) for static [`Graph`]s.
//!
//! Splits the backward pass of a forward [`Graph`] into two independent static DAGs:
//! - `backward_input` (`dX` / activation gradients): propagates gradients across activations
//!   and pipeline stages, keeping quantized `Q4Block` base weights intact so `xla-codegen`
//!   dispatches `GemmQ4Kernel` natively without VRAM dequantization.
//! - `backward_weight` (`dW` / parameter gradients): computes parameter gradients (including
//!   LoRA adapters, biases, RMSNorm affine weights, and optional 4-bit STE master weights)
//!   with optional in-graph microbatch gradient accumulation (`grad_acc_*`).
//!
//! Under [`DecoupleStrategy::ZeroBubbleBridged`], `backward_input` exports minimal upstream
//! bridge gradients (`__bridge_grad_*`) at activation-to-parameter boundaries so
//! `backward_weight` runs with **zero duplicated `dX` GEMMs**, enabling Zero-Bubble
//! pipeline scheduling (`B` / `W` split).

use crate::dce::eliminate_dead_code;
use crate::dtype::DType;
use crate::error::{IrError, Result};
use crate::graph::{Graph, GraphBuilder};
use crate::op::{GemmEpilogue, NodeId, Op};
use crate::tensor::TensorMeta;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Training precision & frozen-weight policy for reverse-mode autograd.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AutogradMode {
    /// QLoRA fine-tuning: only trainable non-`Q4Block` parameters receive `dW` in
    /// `backward_weight`. `Q4Block` base weights are frozen (skipped in `dW`), while still
    /// used natively in `backward_input` (`GemmQ4Kernel`).
    QLoRA,
    /// 4-bit pre-training with Straight-Through Estimator (STE): all `trainable: true`
    /// parameters (including `DType::Q4Block`) receive `F32` `dW` gradients.
    PretrainQ4Ste,
}

/// Strategy for decoupling `backward_input` (`dX`) and `backward_weight` (`dW`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecoupleStrategy {
    /// Zero-Bubble bridged split: `backward_input` exports minimal upstream bridge gradients
    /// (`__bridge_grad_*`) at activation-to-parameter boundaries, and `backward_weight` consumes
    /// them directly with zero duplicated `dX` GEMMs.
    ZeroBubbleBridged,
    /// Fully standalone split: `backward_input` and `backward_weight` each start independently
    /// from `loss_node`'s seed gradient with no bridge tensors between them.
    Standalone,
}

/// Initial upstream gradient seeded at `config.loss_node`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SeedGrad {
    /// Constant tensor of ones (`1.0f32`) matching `loss_node`'s shape (standard scalar loss).
    Ones,
    /// External `F32` input tensor supplied at runtime (for pipeline stage upstream `dY`).
    Input { name: String },
}

/// Configuration for [`differentiate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutogradConfig {
    /// Forward node to differentiate from (scalar loss or pipeline stage output).
    pub loss_node: NodeId,
    /// QLoRA vs 4-bit STE pre-training mode.
    pub mode: AutogradMode,
    /// Zero-Bubble bridged vs standalone `dX`/`dW` decoupling strategy.
    pub decouple: DecoupleStrategy,
    /// Initial seed gradient at `loss_node`.
    pub seed_grad: SeedGrad,
    /// When `true`, `backward_weight` adds each `dW` to a `grad_acc_{param_name}` `F32` input.
    pub accumulate_weight_grads: bool,
    /// Explicit forward `Op::Input` nodes to compute `dX` for.
    /// `None` defaults to all floating-point `Op::Input` ancestors of `loss_node`.
    pub target_inputs: Option<Vec<NodeId>>,
    /// Run dead code elimination on both `backward_input` and `backward_weight` (default `true`).
    pub run_dce: bool,
}

impl AutogradConfig {
    /// Create a default [`AutogradMode::QLoRA`] configuration for `loss_node`.
    pub fn qlora(loss_node: NodeId) -> Self {
        Self {
            loss_node,
            mode: AutogradMode::QLoRA,
            decouple: DecoupleStrategy::ZeroBubbleBridged,
            seed_grad: SeedGrad::Ones,
            accumulate_weight_grads: false,
            target_inputs: None,
            run_dce: true,
        }
    }

    /// Create a default [`AutogradMode::PretrainQ4Ste`] configuration for `loss_node`.
    pub fn pretrain_q4_ste(loss_node: NodeId) -> Self {
        Self {
            loss_node,
            mode: AutogradMode::PretrainQ4Ste,
            decouple: DecoupleStrategy::ZeroBubbleBridged,
            seed_grad: SeedGrad::Ones,
            accumulate_weight_grads: false,
            target_inputs: None,
            run_dce: true,
        }
    }

    /// Set the `dX`/`dW` decoupling strategy.
    pub fn with_decouple(mut self, decouple: DecoupleStrategy) -> Self {
        self.decouple = decouple;
        self
    }

    /// Set the initial seed gradient specification.
    pub fn with_seed_grad(mut self, seed_grad: SeedGrad) -> Self {
        self.seed_grad = seed_grad;
        self
    }

    /// Convenience builder setting `seed_grad = SeedGrad::Input { name }`.
    pub fn with_seed_input(mut self, name: impl Into<String>) -> Self {
        self.seed_grad = SeedGrad::Input { name: name.into() };
        self
    }

    /// Enable or disable in-graph microbatch weight gradient accumulation (`grad_acc_*`).
    pub fn with_accumulate_weight_grads(mut self, accumulate: bool) -> Self {
        self.accumulate_weight_grads = accumulate;
        self
    }

    /// Override the list of forward `Op::Input` nodes to differentiate into `input_grads`.
    pub fn with_target_inputs(mut self, targets: Vec<NodeId>) -> Self {
        self.target_inputs = Some(targets);
        self
    }

    /// Enable or disable dead code elimination on generated backward graphs.
    pub fn with_dce(mut self, run_dce: bool) -> Self {
        self.run_dce = run_dce;
        self
    }
}

/// Forward intermediate activation tensor saved for use in `backward_input` and/or `backward_weight`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedTensorSpec {
    /// Original [`NodeId`] in the forward [`Graph`].
    pub forward_id: NodeId,
    /// Input tensor name (`__saved_{forward_id}`) used in backward graphs.
    pub backward_name: String,
    /// Contiguous metadata of the saved tensor.
    pub meta: TensorMeta,
    /// Whether this saved tensor is read by `backward_input` (after DCE).
    pub used_by_dx: bool,
    /// Whether this saved tensor is read by `backward_weight` (after DCE).
    pub used_by_dw: bool,
}

/// Bridge gradient exported by `backward_input` and consumed by `backward_weight`
/// under [`DecoupleStrategy::ZeroBubbleBridged`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BridgeGradSpec {
    /// Forward activation [`NodeId`] where the bridge gradient originates.
    pub forward_node_id: NodeId,
    /// Bridge tensor name (`__bridge_grad_{forward_node_id}`).
    pub bridge_name: String,
    /// Output index inside `backward_input.outputs()`.
    pub dx_output_idx: usize,
    /// Output [`NodeId`] inside `backward_input`.
    pub dx_output_id: NodeId,
    /// Input [`NodeId`] inside `backward_weight`.
    pub dw_input_id: NodeId,
    /// Contiguous `F32` metadata of the bridge gradient tensor.
    pub meta: TensorMeta,
}

/// Metadata describing a single gradient output of `backward_input` or `backward_weight`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradOutputSpec {
    /// Forward `Op::Input` or `Op::Parameter` [`NodeId`] this gradient differentiates.
    pub target_forward_id: NodeId,
    /// Name of the forward `Op::Input` or `Op::Parameter`.
    pub target_name: String,
    /// Index into the backward graph's `outputs()`.
    pub output_idx: usize,
    /// Output [`NodeId`] inside the backward graph.
    pub backward_output_id: NodeId,
    /// Optional `grad_acc_{target_name}` input [`NodeId`] inside `backward_weight`.
    pub acc_input_id: Option<NodeId>,
    /// Contiguous `F32` metadata of the gradient tensor.
    pub meta: TensorMeta,
}

/// Decoupled backward graphs and wiring metadata produced by [`differentiate`].
#[derive(Debug, Clone, PartialEq)]
pub struct AutogradGraphs {
    /// Activation gradient graph (`dX`) plus bridge gradient outputs (when bridged).
    pub backward_input: Graph,
    /// Parameter gradient graph (`dW`).
    pub backward_weight: Graph,
    /// Activation gradient outputs in `backward_input`.
    pub input_grads: Vec<GradOutputSpec>,
    /// Parameter gradient outputs in `backward_weight`.
    pub weight_grads: Vec<GradOutputSpec>,
    /// Bridge gradients linking `backward_input` outputs to `backward_weight` inputs.
    pub bridge_grads: Vec<BridgeGradSpec>,
    /// Forward intermediate tensors required by `backward_input` and/or `backward_weight`.
    pub saved_tensors: Vec<SavedTensorSpec>,
    /// Name of the external seed gradient input if `SeedGrad::Input` was configured.
    pub seed_input_name: Option<String>,
}

impl AutogradGraphs {
    /// Clone `forward` with outputs extended to `[orig_outputs..., unique saved intermediate forward_ids...]`.
    pub fn forward_with_saved_outputs(&self, forward: &Graph) -> Result<Graph> {
        forward.validate()?;
        let mut outputs = forward.outputs().to_vec();
        let mut seen: HashSet<NodeId> = outputs.iter().copied().collect();
        for spec in &self.saved_tensors {
            if spec.forward_id.0 >= forward.nodes().len() {
                return Err(IrError::InvalidNodeId(spec.forward_id));
            }
            if !matches!(
                forward.node(spec.forward_id).op,
                Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. }
            ) && seen.insert(spec.forward_id)
            {
                outputs.push(spec.forward_id);
            }
        }
        Graph::from_parts(forward.nodes().to_vec(), outputs)
    }
}

// ============================================================================
// Forward graph classification
// ============================================================================

struct ForwardAnalysis {
    reachable: Vec<bool>,
    is_const_reemittable: Vec<bool>,
    is_param_only: Vec<bool>,
    is_activation: Vec<bool>,
    has_trainable_param: Vec<bool>,
    trainable_params: Vec<NodeId>,
    target_inputs: Vec<NodeId>,
}

fn is_trainable_param(op: &Op, dtype: DType, mode: AutogradMode) -> bool {
    match *op {
        Op::Parameter {
            trainable: true, ..
        } => match mode {
            AutogradMode::QLoRA => !dtype.is_q4(),
            AutogradMode::PretrainQ4Ste => true,
        },
        _ => false,
    }
}

/// Returns all differentiable input dependencies of `op` (excludes `Where::cond`).
fn differentiable_inputs(op: &Op) -> Vec<NodeId> {
    match op {
        Op::Where {
            on_true, on_false, ..
        } => vec![*on_true, *on_false],
        other => other.inputs(),
    }
}

fn analyze_forward(forward: &Graph, config: &AutogradConfig) -> Result<ForwardAnalysis> {
    let n = forward.nodes().len();
    if config.loss_node.0 >= n {
        return Err(IrError::InvalidNodeId(config.loss_node));
    }

    // 1. Backward reachability from loss_node
    let mut reachable = vec![false; n];
    let mut stack = vec![config.loss_node];
    reachable[config.loss_node.0] = true;
    while let Some(id) = stack.pop() {
        for dep in forward.node(id).inputs() {
            if !reachable[dep.0] {
                reachable[dep.0] = true;
                stack.push(dep);
            }
        }
    }

    // 2. Forward classification in topological order
    let mut is_const_only = vec![false; n];
    let mut is_const_reemittable = vec![false; n];
    let mut has_param = vec![false; n];
    let mut has_input = vec![false; n];
    let mut has_trainable_param = vec![false; n];

    for node in forward.nodes() {
        let i = node.id.0;
        let deps = node.inputs();
        let diff_deps = differentiable_inputs(&node.op);
        match &node.op {
            Op::Constant { .. } => {
                is_const_only[i] = true;
                is_const_reemittable[i] = true;
            }
            Op::Input { .. } => {
                has_input[i] = true;
            }
            Op::Parameter { .. } => {
                has_param[i] = true;
                has_trainable_param[i] = is_trainable_param(&node.op, node.meta.dtype, config.mode);
            }
            op => {
                is_const_only[i] = deps.iter().all(|d| is_const_only[d.0]);
                is_const_reemittable[i] = match op {
                    Op::Reshape { input, .. }
                    | Op::Permute { input, .. }
                    | Op::Slice { input, .. }
                    | Op::Broadcast { input, .. }
                    | Op::Neg(input)
                    | Op::Recip(input) => is_const_reemittable[input.0],
                    _ => false,
                };
                has_param[i] = deps.iter().any(|d| has_param[d.0]);
                has_input[i] = deps.iter().any(|d| has_input[d.0]);
                has_trainable_param[i] = diff_deps.iter().any(|d| has_trainable_param[d.0]);
            }
        }
    }

    let is_param_only: Vec<bool> = (0..n).map(|i| has_param[i] && !has_input[i]).collect();
    let is_activation: Vec<bool> = (0..n)
        .map(|i| reachable[i] && !is_param_only[i] && !is_const_only[i])
        .collect();

    // 3. Collect trainable parameters reachable along differentiable paths from loss_node
    let mut diff_reachable = vec![false; n];
    let mut dstack = vec![config.loss_node];
    diff_reachable[config.loss_node.0] = true;
    while let Some(id) = dstack.pop() {
        for dep in differentiable_inputs(&forward.node(id).op) {
            if !diff_reachable[dep.0] {
                diff_reachable[dep.0] = true;
                dstack.push(dep);
            }
        }
    }

    let trainable_params: Vec<NodeId> = forward
        .nodes()
        .iter()
        .filter(|node| {
            diff_reachable[node.id.0]
                && is_trainable_param(&node.op, node.meta.dtype, config.mode)
        })
        .map(|node| node.id)
        .collect();

    // 4. Resolve target_inputs
    let target_inputs = match &config.target_inputs {
        Some(list) => {
            let mut seen = HashSet::new();
            let mut out = Vec::with_capacity(list.len());
            for &id in list {
                if id.0 >= n {
                    return Err(IrError::InvalidNodeId(id));
                }
                if !matches!(forward.node(id).op, Op::Input { .. }) {
                    return Err(IrError::ValidationError(format!(
                        "target_input {id} is not an Op::Input node"
                    )));
                }
                if !seen.insert(id) {
                    return Err(IrError::ValidationError(format!(
                        "duplicate target_input {id}"
                    )));
                }
                out.push(id);
            }
            out
        }
        None => forward
            .nodes()
            .iter()
            .filter(|node| {
                reachable[node.id.0]
                    && matches!(node.op, Op::Input { .. })
                    && node.meta.dtype.is_float()
            })
            .map(|node| node.id)
            .collect(),
    };

    Ok(ForwardAnalysis {
        reachable,
        is_const_reemittable,
        is_param_only,
        is_activation,
        has_trainable_param,
        trainable_params,
        target_inputs,
    })
}

// ============================================================================
// Reverse-mode VJP builder
// ============================================================================

struct BackwardBuilder<'g, 'a> {
    forward: &'g Graph,
    analysis: &'a ForwardAnalysis,
    b: GraphBuilder,
    fwd_map: HashMap<NodeId, NodeId>,
    fwd_f32_map: HashMap<NodeId, NodeId>,
    saved_intermediates: HashMap<NodeId, NodeId>,
    grads: Vec<Option<NodeId>>,
}

impl<'g, 'a> BackwardBuilder<'g, 'a> {
    fn new(forward: &'g Graph, analysis: &'a ForwardAnalysis) -> Self {
        let n = forward.nodes().len();
        Self {
            forward,
            analysis,
            b: GraphBuilder::new(),
            fwd_map: HashMap::new(),
            fwd_f32_map: HashMap::new(),
            saved_intermediates: HashMap::new(),
            grads: vec![None; n],
        }
    }

    fn emit_seed(&mut self, seed_grad: &SeedGrad, shape: Vec<usize>) -> Result<NodeId> {
        match seed_grad {
            SeedGrad::Ones => self.b.full(1.0, shape),
            SeedGrad::Input { name } => self.b.input(name.clone(), shape, DType::F32),
        }
    }

    fn accumulate_grad(&mut self, fwd_id: NodeId, contrib: NodeId) -> Result<()> {
        if let Some(existing) = self.grads[fwd_id.0] {
            let sum = self.b.add(existing, contrib)?;
            self.grads[fwd_id.0] = Some(sum);
        } else {
            self.grads[fwd_id.0] = Some(contrib);
        }
        Ok(())
    }

    fn ensure_contiguous(&mut self, node: NodeId) -> Result<NodeId> {
        if self.b.meta(node)?.is_contiguous() {
            Ok(node)
        } else {
            let zero = self.b.constant(0.0);
            self.b.add(node, zero)
        }
    }

    /// Obtain a handle to forward node `fwd_id` inside this backward graph (preserving original dtype).
    fn get_fwd(&mut self, fwd_id: NodeId) -> Result<NodeId> {
        if let Some(&mapped) = self.fwd_map.get(&fwd_id) {
            return Ok(mapped);
        }
        let node = self.forward.node(fwd_id);
        let mapped = if self.analysis.is_const_reemittable[fwd_id.0] {
            match &node.op {
                Op::Constant { value } => {
                    if node.meta.shape.is_empty() {
                        self.b.constant(*value)
                    } else {
                        self.b.full(*value, node.meta.shape.clone())?
                    }
                }
                Op::Reshape { input, shape } => {
                    let inp = self.get_fwd(*input)?;
                    self.b.reshape(inp, shape.clone())?
                }
                Op::Permute { input, dims } => {
                    let inp = self.get_fwd(*input)?;
                    self.b.permute(inp, dims.clone())?
                }
                Op::Slice { input, ranges } => {
                    let inp = self.get_fwd(*input)?;
                    self.b.slice(inp, ranges.clone())?
                }
                Op::Broadcast { input, shape } => {
                    let inp = self.get_fwd(*input)?;
                    self.b.broadcast(inp, shape.clone())?
                }
                Op::Neg(input) => {
                    let inp = self.get_fwd(*input)?;
                    self.b.neg(inp)?
                }
                Op::Recip(input) => {
                    let inp = self.get_fwd(*input)?;
                    self.b.recip(inp)?
                }
                _ => unreachable!("is_const_reemittable invariant"),
            }
        } else {
            match &node.op {
                Op::Input { name } => {
                    self.b
                        .input(name.clone(), node.meta.shape.clone(), node.meta.dtype)?
                }
                Op::Parameter { name, trainable } => self.b.parameter(
                    name.clone(),
                    node.meta.shape.clone(),
                    node.meta.dtype,
                    *trainable,
                )?,
                _ => {
                    let saved_id = self.b.input(
                        format!("__saved_{}", fwd_id.0),
                        node.meta.shape.clone(),
                        node.meta.dtype,
                    )?;
                    self.saved_intermediates.insert(fwd_id, saved_id);
                    saved_id
                }
            }
        };
        self.fwd_map.insert(fwd_id, mapped);
        Ok(mapped)
    }

    /// Obtain an `F32` handle to forward node `fwd_id` inside this backward graph.
    fn get_fwd_f32(&mut self, fwd_id: NodeId) -> Result<NodeId> {
        if let Some(&mapped) = self.fwd_f32_map.get(&fwd_id) {
            return Ok(mapped);
        }
        let raw = self.get_fwd(fwd_id)?;
        let f32_id = if self.b.meta(raw)?.dtype == DType::F32 {
            raw
        } else {
            self.b.cast(raw, DType::F32)?
        };
        self.fwd_f32_map.insert(fwd_id, f32_id);
        Ok(f32_id)
    }

    /// Reduce `grad` by summing over broadcast axes and reshaping to `target_shape`.
    fn reduce_sum_to_shape(&mut self, mut grad: NodeId, target_shape: &[usize]) -> Result<NodeId> {
        let g_shape = self.b.meta(grad)?.shape.clone();
        if g_shape == target_shape {
            return Ok(grad);
        }
        let rank_diff = g_shape.len() - target_shape.len();
        let mut axes = Vec::new();
        for (d, &gdim) in g_shape.iter().enumerate().take(rank_diff) {
            if gdim > 1 {
                axes.push(d);
            }
        }
        for (i, &tdim) in target_shape.iter().enumerate() {
            if tdim == 1 && g_shape[rank_diff + i] > 1 {
                axes.push(rank_diff + i);
            }
        }
        if !axes.is_empty() {
            grad = self.b.sum(grad, axes, true)?;
        }
        if self.b.meta(grad)?.shape.as_slice() != target_shape {
            grad = self.ensure_contiguous(grad)?;
            grad = self.b.reshape(grad, target_shape.to_vec())?;
        }
        Ok(grad)
    }

    /// Compute the kept-dims shape for a reduction of `in_shape` over `axes`.
    fn reduced_kept_shape(in_shape: &[usize], axes: &[usize]) -> Vec<usize> {
        let mut is_red = vec![false; in_shape.len()];
        for &ax in axes {
            is_red[ax] = true;
        }
        in_shape
            .iter()
            .enumerate()
            .map(|(d, &dim)| if is_red[d] { 1 } else { dim })
            .collect()
    }

    /// Expand a reduced tensor `t` (`keep_dims` or squeezed) back to `in_shape`.
    fn expand_reduced(
        &mut self,
        mut t: NodeId,
        in_shape: &[usize],
        axes: &[usize],
        keep_dims: bool,
    ) -> Result<NodeId> {
        if !keep_dims {
            let kept = Self::reduced_kept_shape(in_shape, axes);
            if self.b.meta(t)?.shape != kept {
                t = self.ensure_contiguous(t)?;
                t = self.b.reshape(t, kept)?;
            }
        }
        if self.b.meta(t)?.shape.as_slice() != in_shape {
            t = self.b.broadcast(t, in_shape.to_vec())?;
        }
        Ok(t)
    }

    /// Compute pre-epilogue `dZ` from `dY` for a [`Op::Gemm`] node.
    fn gemm_epilogue_vjp(
        &mut self,
        lhs: NodeId,
        rhs: NodeId,
        transpose_lhs: bool,
        transpose_rhs: bool,
        epilogue: &GemmEpilogue,
        dy: NodeId,
    ) -> Result<NodeId> {
        match *epilogue {
            GemmEpilogue::None
            | GemmEpilogue::Bias { .. }
            | GemmEpilogue::Cast { .. }
            | GemmEpilogue::BiasCast { .. } => Ok(dy),
            GemmEpilogue::BoundaryExport { compress_to, scale } => {
                if compress_to == DType::I8 && scale != 1.0 {
                    let inv_scale = self.b.constant(1.0 / scale);
                    self.b.mul(dy, inv_scale)
                } else {
                    Ok(dy)
                }
            }
            GemmEpilogue::SiLU | GemmEpilogue::BiasSiLU { .. } => {
                // Recompute pre-activation `u = lhs @ rhs (+ bias)` keeping Q4 rhs intact!
                let lhs_v = self.get_fwd(lhs)?;
                let rhs_v = self.get_fwd(rhs)?;
                let pre_ep = match *epilogue {
                    GemmEpilogue::BiasSiLU { bias } => GemmEpilogue::Bias {
                        bias: self.get_fwd(bias)?,
                    },
                    _ => GemmEpilogue::None,
                };
                let u = self
                    .b
                    .gemm(lhs_v, rhs_v, transpose_lhs, transpose_rhs, pre_ep)?;
                // Exact SiLU'(u) = s * (1 + u * (1 - s)), s = 1 / (1 + exp(-u))
                let one = self.b.constant(1.0);
                let neg_u = self.b.neg(u)?;
                let exp_neg_u = self.b.exp(neg_u)?;
                let denom = self.b.add(one, exp_neg_u)?;
                let s = self.b.recip(denom)?;
                let one_minus_s = self.b.sub(one, s)?;
                let u_term = self.b.mul(u, one_minus_s)?;
                let bracket = self.b.add(one, u_term)?;
                let dsilu = self.b.mul(s, bracket)?;
                self.b.mul(dy, dsilu)
            }
        }
    }

    /// Emit VJP contributions from `dz` (already post-epilogue) into `lhs`, `rhs`, and optional `bias`.
    #[allow(clippy::too_many_arguments)]
    fn emit_gemm_core_vjp<F>(
        &mut self,
        fwd_id: NodeId,
        lhs: NodeId,
        rhs: NodeId,
        transpose_lhs: bool,
        transpose_rhs: bool,
        epilogue: &GemmEpilogue,
        dz: NodeId,
        want_grad: &F,
    ) -> Result<()>
    where
        F: Fn(NodeId) -> bool,
    {
        let out_shape = self.forward.meta(fwd_id).shape.clone();
        let a_shape = self.forward.meta(lhs).shape.clone();
        let b_shape = self.forward.meta(rhs).shape.clone();
        let out_batch = &out_shape[..out_shape.len() - 2];
        let a_batch = &a_shape[..a_shape.len() - 2];
        let b_batch = &b_shape[..b_shape.len() - 2];
        let b_total: usize = out_batch.iter().product();
        let b_batch_numel: usize = b_batch.iter().product();

        // 1. Bias gradient
        if let Some(bias_id) = epilogue.bias_node() {
            if want_grad(bias_id) {
                let bias_shape = self.forward.meta(bias_id).shape.clone();
                let dbias = self.reduce_sum_to_shape(dz, &bias_shape)?;
                self.accumulate_grad(bias_id, dbias)?;
            }
        }

        // 2. LHS gradient (dA)
        if want_grad(lhs) {
            let da_raw = match (transpose_lhs, transpose_rhs) {
                (false, false) => {
                    // Z = A @ B => dA = dZ @ B^T (keep Q4 B intact!)
                    let b_val = self.get_fwd(rhs)?;
                    self.b.gemm(dz, b_val, false, true, GemmEpilogue::None)?
                }
                (false, true) => {
                    // Z = A @ B^T => dA = dZ @ B (keep Q4 B intact!)
                    let b_val = self.get_fwd(rhs)?;
                    self.b.gemm(dz, b_val, false, false, GemmEpilogue::None)?
                }
                (true, false) => {
                    // Z = A^T @ B => dA = B @ dZ^T
                    let b_val = self.get_fwd_f32(rhs)?;
                    self.b.gemm(b_val, dz, false, true, GemmEpilogue::None)?
                }
                (true, true) => {
                    // Z = A^T @ B^T => dA = B^T @ dZ^T
                    let b_val = self.get_fwd_f32(rhs)?;
                    self.b.gemm(b_val, dz, true, true, GemmEpilogue::None)?
                }
            };
            let da = self.reduce_sum_to_shape(da_raw, &a_shape)?;
            self.accumulate_grad(lhs, da)?;
        }

        // 3. RHS gradient (dB)
        if want_grad(rhs) {
            let a_f32 = self.get_fwd_f32(lhs)?;
            let can_flatten_2d = !transpose_lhs
                && b_total > 1
                && b_batch_numel == 1
                && a_batch == out_batch
                && self.b.meta(a_f32)?.is_contiguous()
                && self.b.meta(dz)?.is_contiguous();

            let db = if can_flatten_2d {
                let m = out_shape[out_shape.len() - 2];
                let n_dim = out_shape[out_shape.len() - 1];
                let k = a_shape[a_shape.len() - 1];
                let flat_m = b_total * m;
                let a_2d = self.b.reshape(a_f32, vec![flat_m, k])?;
                let dz_2d = self.b.reshape(dz, vec![flat_m, n_dim])?;
                let db_2d = if transpose_rhs {
                    // B is [..., N, K]: dB = dZ^T @ A
                    self.b.gemm(dz_2d, a_2d, true, false, GemmEpilogue::None)?
                } else {
                    // B is [..., K, N]: dB = A^T @ dZ
                    self.b.gemm(a_2d, dz_2d, true, false, GemmEpilogue::None)?
                };
                if b_shape.len() > 2 {
                    self.b.reshape(db_2d, b_shape)?
                } else {
                    db_2d
                }
            } else {
                let db_raw = match (transpose_lhs, transpose_rhs) {
                    (false, false) => {
                        // Z = A @ B => dB = A^T @ dZ
                        self.b.gemm(a_f32, dz, true, false, GemmEpilogue::None)?
                    }
                    (false, true) => {
                        // Z = A @ B^T => dB = dZ^T @ A
                        self.b.gemm(dz, a_f32, true, false, GemmEpilogue::None)?
                    }
                    (true, false) => {
                        // Z = A^T @ B => dB = A @ dZ
                        self.b.gemm(a_f32, dz, false, false, GemmEpilogue::None)?
                    }
                    (true, true) => {
                        // Z = A^T @ B^T => dB = dZ^T @ A^T
                        self.b.gemm(dz, a_f32, true, true, GemmEpilogue::None)?
                    }
                };
                self.reduce_sum_to_shape(db_raw, &b_shape)?
            };
            self.accumulate_grad(rhs, db)?;
        }

        Ok(())
    }

    /// Emit VJP for any forward node `fwd_id` given upstream gradient `dy`, accumulating into
    /// all differentiable operands satisfying `want_grad`.
    ///
    /// Returns the effective upstream gradient (`dZ` for `Gemm`, `dy` for all other ops) so
    /// bridged `backward_input` can export it directly as `__bridge_grad_{fwd_id}`.
    fn emit_vjp<F>(
        &mut self,
        fwd_id: NodeId,
        dy: NodeId,
        want_grad: &F,
        gemm_dy_is_already_dz: bool,
        force_compute_gemm_dz: bool,
    ) -> Result<NodeId>
    where
        F: Fn(NodeId) -> bool,
    {
        let op = self.forward.node(fwd_id).op.clone();
        match op {
            Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. } => Ok(dy),

            Op::Gemm {
                lhs,
                rhs,
                transpose_lhs,
                transpose_rhs,
                ref epilogue,
            } => {
                let any_wanted = want_grad(lhs)
                    || want_grad(rhs)
                    || epilogue.bias_node().is_some_and(want_grad);
                if !any_wanted && !force_compute_gemm_dz {
                    return Ok(dy);
                }
                let dz = if gemm_dy_is_already_dz {
                    dy
                } else {
                    self.gemm_epilogue_vjp(lhs, rhs, transpose_lhs, transpose_rhs, epilogue, dy)?
                };
                self.emit_gemm_core_vjp(
                    fwd_id,
                    lhs,
                    rhs,
                    transpose_lhs,
                    transpose_rhs,
                    epilogue,
                    dz,
                    want_grad,
                )?;
                Ok(dz)
            }

            Op::Add(a, b) => {
                if want_grad(a) {
                    self.accumulate_grad(a, dy)?;
                }
                if want_grad(b) {
                    self.accumulate_grad(b, dy)?;
                }
                Ok(dy)
            }

            Op::Mul(a, b) => {
                if want_grad(a) {
                    let bf = self.get_fwd_f32(b)?;
                    let da = self.b.mul(dy, bf)?;
                    self.accumulate_grad(a, da)?;
                }
                if want_grad(b) {
                    let af = self.get_fwd_f32(a)?;
                    let db = self.b.mul(dy, af)?;
                    self.accumulate_grad(b, db)?;
                }
                Ok(dy)
            }

            Op::Max(a, b) => {
                if want_grad(a) || want_grad(b) {
                    let af = self.get_fwd_f32(a)?;
                    let bf = self.get_fwd_f32(b)?;
                    let yf = self.get_fwd_f32(fwd_id)?;
                    let zero = self.b.constant(0.0);
                    let one = self.b.constant(1.0);
                    let diff_a = self.b.sub(af, yf)?;
                    let diff_b = self.b.sub(bf, yf)?;
                    let mask_a = self.b.where_op(diff_a, zero, one)?;
                    let mask_b = self.b.where_op(diff_b, zero, one)?;
                    let cnt = self.b.add(mask_a, mask_b)?;
                    let inv_cnt = self.b.recip(cnt)?;
                    if want_grad(a) {
                        let wa = self.b.mul(mask_a, inv_cnt)?;
                        let da = self.b.mul(dy, wa)?;
                        self.accumulate_grad(a, da)?;
                    }
                    if want_grad(b) {
                        let wb = self.b.mul(mask_b, inv_cnt)?;
                        let db = self.b.mul(dy, wb)?;
                        self.accumulate_grad(b, db)?;
                    }
                }
                Ok(dy)
            }

            Op::Neg(x) => {
                if want_grad(x) {
                    let dx = self.b.neg(dy)?;
                    self.accumulate_grad(x, dx)?;
                }
                Ok(dy)
            }

            Op::Recip(x) => {
                if want_grad(x) {
                    let yf = self.get_fwd_f32(fwd_id)?;
                    let y2 = self.b.mul(yf, yf)?;
                    let prod = self.b.mul(dy, y2)?;
                    let dx = self.b.neg(prod)?;
                    self.accumulate_grad(x, dx)?;
                }
                Ok(dy)
            }

            Op::Exp(x) => {
                if want_grad(x) {
                    let yf = self.get_fwd_f32(fwd_id)?;
                    let dx = self.b.mul(dy, yf)?;
                    self.accumulate_grad(x, dx)?;
                }
                Ok(dy)
            }

            Op::Log(x) => {
                if want_grad(x) {
                    let xf = self.get_fwd_f32(x)?;
                    let inv_x = self.b.recip(xf)?;
                    let dx = self.b.mul(dy, inv_x)?;
                    self.accumulate_grad(x, dx)?;
                }
                Ok(dy)
            }

            Op::Rsqrt(x) => {
                if want_grad(x) {
                    let yf = self.get_fwd_f32(fwd_id)?;
                    let y2 = self.b.mul(yf, yf)?;
                    let y3 = self.b.mul(y2, yf)?;
                    let neg_half = self.b.constant(-0.5);
                    let scaled = self.b.mul(dy, neg_half)?;
                    let dx = self.b.mul(scaled, y3)?;
                    self.accumulate_grad(x, dx)?;
                }
                Ok(dy)
            }

            Op::Cast { input, .. } => {
                if want_grad(input) {
                    // Straight-Through Estimator in F32
                    self.accumulate_grad(input, dy)?;
                }
                Ok(dy)
            }

            Op::Where {
                cond,
                on_true,
                on_false,
            } => {
                if want_grad(on_true) || want_grad(on_false) {
                    let c = self.get_fwd(cond)?;
                    let zero = self.b.constant(0.0);
                    if want_grad(on_true) {
                        let dt = self.b.where_op(c, dy, zero)?;
                        self.accumulate_grad(on_true, dt)?;
                    }
                    if want_grad(on_false) {
                        let df = self.b.where_op(c, zero, dy)?;
                        self.accumulate_grad(on_false, df)?;
                    }
                }
                Ok(dy)
            }

            Op::Sum {
                input,
                axes,
                keep_dims,
            } => {
                if want_grad(input) {
                    let in_shape = self.forward.meta(input).shape.clone();
                    let dx = self.expand_reduced(dy, &in_shape, &axes, keep_dims)?;
                    self.accumulate_grad(input, dx)?;
                }
                Ok(dy)
            }

            Op::MaxReduce {
                input,
                axes,
                keep_dims,
            } => {
                if want_grad(input) {
                    let in_shape = self.forward.meta(input).shape.clone();
                    let xf = self.get_fwd_f32(input)?;
                    let yf = self.get_fwd_f32(fwd_id)?;
                    let y_bcast = self.expand_reduced(yf, &in_shape, &axes, keep_dims)?;
                    let dy_bcast = self.expand_reduced(dy, &in_shape, &axes, keep_dims)?;
                    let zero = self.b.constant(0.0);
                    let one = self.b.constant(1.0);
                    let diff = self.b.sub(xf, y_bcast)?;
                    let mask = self.b.where_op(diff, zero, one)?;
                    let tie_count = self.b.sum(mask, axes.clone(), true)?;
                    let inv_count = self.b.recip(tie_count)?;
                    let inv_count_bcast = self.b.broadcast(inv_count, in_shape)?;
                    let weight = self.b.mul(mask, inv_count_bcast)?;
                    let dx = self.b.mul(dy_bcast, weight)?;
                    self.accumulate_grad(input, dx)?;
                }
                Ok(dy)
            }

            Op::Reshape { input, .. } => {
                if want_grad(input) {
                    let in_shape = self.forward.meta(input).shape.clone();
                    let dy_c = self.ensure_contiguous(dy)?;
                    let dx = self.b.reshape(dy_c, in_shape)?;
                    self.accumulate_grad(input, dx)?;
                }
                Ok(dy)
            }

            Op::Permute { input, dims } => {
                if want_grad(input) {
                    let mut inv = vec![0usize; dims.len()];
                    for (i, &d) in dims.iter().enumerate() {
                        inv[d] = i;
                    }
                    let dx = self.b.permute(dy, inv)?;
                    self.accumulate_grad(input, dx)?;
                }
                Ok(dy)
            }

            Op::Slice { input, ranges } => {
                if want_grad(input) {
                    let in_shape = self.forward.meta(input).shape.clone();
                    let padding: Vec<(usize, usize)> = ranges
                        .iter()
                        .zip(in_shape.iter())
                        .map(|(&(start, end), &dim)| (start, dim - end))
                        .collect();
                    let dx = if padding.iter().all(|&(b, a)| b == 0 && a == 0) {
                        dy
                    } else {
                        self.b.pad(dy, padding, 0.0)?
                    };
                    self.accumulate_grad(input, dx)?;
                }
                Ok(dy)
            }

            Op::Pad { input, padding, .. } => {
                if want_grad(input) {
                    let in_shape = self.forward.meta(input).shape.clone();
                    let ranges: Vec<(usize, usize)> = padding
                        .iter()
                        .zip(in_shape.iter())
                        .map(|(&(before, _), &dim)| (before, before + dim))
                        .collect();
                    let dx = if padding.iter().all(|&(b, a)| b == 0 && a == 0) {
                        dy
                    } else {
                        self.b.slice(dy, ranges)?
                    };
                    self.accumulate_grad(input, dx)?;
                }
                Ok(dy)
            }

            Op::Broadcast { input, .. } => {
                if want_grad(input) {
                    let in_shape = self.forward.meta(input).shape.clone();
                    let dx = self.reduce_sum_to_shape(dy, &in_shape)?;
                    self.accumulate_grad(input, dx)?;
                }
                Ok(dy)
            }

            Op::BoundaryExport {
                input,
                compress_to,
                scale,
            } => {
                if want_grad(input) {
                    let dx = if compress_to == DType::I8 && scale != 1.0 {
                        let inv_s = self.b.constant(1.0 / scale);
                        self.b.mul(dy, inv_s)?
                    } else {
                        dy
                    };
                    self.accumulate_grad(input, dx)?;
                }
                Ok(dy)
            }

            Op::BoundaryImport {
                input,
                decompress_from,
                scale,
                ..
            } => {
                if want_grad(input) {
                    let dx = if decompress_from == DType::I8 && scale != 1.0 {
                        let s = self.b.constant(scale);
                        self.b.mul(dy, s)?
                    } else {
                        dy
                    };
                    self.accumulate_grad(input, dx)?;
                }
                Ok(dy)
            }
        }
    }
}

/// Returns `true` if activation node `fwd_id` has at least one differentiable `param_only`
/// operand with `has_trainable_param == true` (requiring a Zero-Bubble bridge gradient).
fn needs_bridge(forward: &Graph, analysis: &ForwardAnalysis, fwd_id: NodeId) -> bool {
    if !analysis.is_activation[fwd_id.0] {
        return false;
    }
    differentiable_inputs(&forward.node(fwd_id).op)
        .into_iter()
        .any(|dep| analysis.is_param_only[dep.0] && analysis.has_trainable_param[dep.0])
}

fn input_or_param_name(forward: &Graph, id: NodeId) -> String {
    match &forward.node(id).op {
        Op::Input { name } | Op::Parameter { name, .. } => name.clone(),
        _ => format!("node_{}", id.0),
    }
}

/// Differentiate `forward` from `config.loss_node` into decoupled `backward_input` (`dX`)
/// and `backward_weight` (`dW`) static [`Graph`]s.
pub fn differentiate(forward: &Graph, config: &AutogradConfig) -> Result<AutogradGraphs> {
    forward.validate()?;
    let analysis = analyze_forward(forward, config)?;
    let n = forward.nodes().len();
    let loss_shape = forward.meta(config.loss_node).shape.clone();
    let seed_input_name = match &config.seed_grad {
        SeedGrad::Ones => None,
        SeedGrad::Input { name } => Some(name.clone()),
    };

    // ========================================================================
    // 1. Build `backward_input` (`dX` + optional bridge outputs)
    // ========================================================================
    let mut dx_builder = BackwardBuilder::new(forward, &analysis);
    let mut raw_bridge_nodes: Vec<(NodeId, NodeId)> = Vec::new(); // (fwd_id, dx_bwd_node_id)

    if analysis.is_activation[config.loss_node.0] {
        let seed = dx_builder.emit_seed(&config.seed_grad, loss_shape.clone())?;
        dx_builder.grads[config.loss_node.0] = Some(seed);

        let want_dx = |dep: NodeId| analysis.is_activation[dep.0];
        for idx in (0..n).rev() {
            let fwd_id = NodeId(idx);
            if !analysis.is_activation[idx] {
                continue;
            }
            let Some(dy) = dx_builder.grads[idx] else {
                continue;
            };
            let export_bridge = config.decouple == DecoupleStrategy::ZeroBubbleBridged
                && needs_bridge(forward, &analysis, fwd_id);
            let effective_grad =
                dx_builder.emit_vjp(fwd_id, dy, &want_dx, false, export_bridge)?;
            if export_bridge {
                raw_bridge_nodes.push((fwd_id, effective_grad));
            }
        }
    }

    // Deterministic ascending order by forward node ID for bridge grads
    raw_bridge_nodes.sort_by_key(|&(fwd_id, _)| fwd_id);

    let mut dx_outputs: Vec<NodeId> = Vec::new();
    let mut input_grads: Vec<GradOutputSpec> = Vec::new();
    for &inp_id in &analysis.target_inputs {
        let shape = forward.meta(inp_id).shape.clone();
        let grad_id = match dx_builder.grads[inp_id.0] {
            Some(g) => g,
            None => dx_builder.b.full(0.0, shape.clone())?,
        };
        let output_idx = dx_outputs.len();
        dx_outputs.push(grad_id);
        input_grads.push(GradOutputSpec {
            target_forward_id: inp_id,
            target_name: input_or_param_name(forward, inp_id),
            output_idx,
            backward_output_id: grad_id,
            acc_input_id: None,
            meta: TensorMeta::contiguous(shape, DType::F32),
        });
    }

    let mut bridge_dx_entries: Vec<(NodeId, String, usize, NodeId, TensorMeta)> = Vec::new();
    for (fwd_id, grad_id) in raw_bridge_nodes {
        let bridge_name = format!("__bridge_grad_{}", fwd_id.0);
        let dx_output_idx = dx_outputs.len();
        let meta = TensorMeta::contiguous(forward.meta(fwd_id).shape.clone(), DType::F32);
        dx_outputs.push(grad_id);
        bridge_dx_entries.push((fwd_id, bridge_name, dx_output_idx, grad_id, meta));
    }

    let dx_saved_raw = dx_builder.saved_intermediates;
    let raw_backward_input = dx_builder.b.build(dx_outputs)?;

    // ========================================================================
    // 2. Build `backward_weight` (`dW`)
    // ========================================================================
    let mut dw_builder = BackwardBuilder::new(forward, &analysis);
    let mut bridge_dw_inputs: HashMap<NodeId, NodeId> = HashMap::new();

    match config.decouple {
        DecoupleStrategy::ZeroBubbleBridged => {
            if analysis.is_activation[config.loss_node.0] {
                for (fwd_id, bridge_name, _, _, meta) in &bridge_dx_entries {
                    let dw_in = dw_builder.b.input(
                        bridge_name.clone(),
                        meta.shape.clone(),
                        DType::F32,
                    )?;
                    bridge_dw_inputs.insert(*fwd_id, dw_in);
                }

                let want_dw =
                    |dep: NodeId| analysis.is_param_only[dep.0] && analysis.has_trainable_param[dep.0];
                for idx in (0..n).rev() {
                    let fwd_id = NodeId(idx);
                    if let Some(&bridge_in) = bridge_dw_inputs.get(&fwd_id) {
                        dw_builder.emit_vjp(fwd_id, bridge_in, &want_dw, true, false)?;
                    } else if analysis.is_param_only[idx] && analysis.has_trainable_param[idx] {
                        if let Some(dy) = dw_builder.grads[idx] {
                            dw_builder.emit_vjp(fwd_id, dy, &want_dw, false, false)?;
                        }
                    }
                }
            } else if analysis.is_param_only[config.loss_node.0]
                && analysis.has_trainable_param[config.loss_node.0]
            {
                // Edge case: no Input ancestors at all; compute directly from loss_node seed grad!
                let seed = dw_builder.emit_seed(&config.seed_grad, loss_shape)?;
                dw_builder.grads[config.loss_node.0] = Some(seed);
                let want_dw =
                    |dep: NodeId| analysis.is_param_only[dep.0] && analysis.has_trainable_param[dep.0];
                for idx in (0..n).rev() {
                    let fwd_id = NodeId(idx);
                    if analysis.is_param_only[idx] && analysis.has_trainable_param[idx] {
                        if let Some(dy) = dw_builder.grads[idx] {
                            dw_builder.emit_vjp(fwd_id, dy, &want_dw, false, false)?;
                        }
                    }
                }
            }
        }
        DecoupleStrategy::Standalone => {
            if !analysis.trainable_params.is_empty() && analysis.has_trainable_param[config.loss_node.0]
            {
                let seed = dw_builder.emit_seed(&config.seed_grad, loss_shape)?;
                dw_builder.grads[config.loss_node.0] = Some(seed);
                let want_dw = |dep: NodeId| analysis.has_trainable_param[dep.0];
                for idx in (0..n).rev() {
                    let fwd_id = NodeId(idx);
                    if !analysis.reachable[idx] || !analysis.has_trainable_param[idx] {
                        continue;
                    }
                    if let Some(dy) = dw_builder.grads[idx] {
                        dw_builder.emit_vjp(fwd_id, dy, &want_dw, false, false)?;
                    }
                }
            }
        }
    }

    let mut dw_outputs: Vec<NodeId> = Vec::new();
    let mut weight_grads: Vec<GradOutputSpec> = Vec::new();
    for &param_id in &analysis.trainable_params {
        let Some(raw_grad) = dw_builder.grads[param_id.0] else {
            continue;
        };
        let shape = forward.meta(param_id).shape.clone();
        let pname = input_or_param_name(forward, param_id);
        let (final_grad, acc_input_id) = if config.accumulate_weight_grads {
            let acc_id = dw_builder.b.input(
                format!("grad_acc_{pname}"),
                shape.clone(),
                DType::F32,
            )?;
            let summed = dw_builder.b.add(acc_id, raw_grad)?;
            (summed, Some(acc_id))
        } else {
            (raw_grad, None)
        };
        let output_idx = dw_outputs.len();
        dw_outputs.push(final_grad);
        weight_grads.push(GradOutputSpec {
            target_forward_id: param_id,
            target_name: pname,
            output_idx,
            backward_output_id: final_grad,
            acc_input_id,
            meta: TensorMeta::contiguous(shape, DType::F32),
        });
    }

    let mut bridge_grads: Vec<BridgeGradSpec> = bridge_dx_entries
        .into_iter()
        .map(|(fwd_id, bridge_name, dx_output_idx, dx_output_id, meta)| {
            let dw_input_id = bridge_dw_inputs[&fwd_id];
            BridgeGradSpec {
                forward_node_id: fwd_id,
                bridge_name,
                dx_output_idx,
                dx_output_id,
                dw_input_id,
                meta,
            }
        })
        .collect();

    let dw_saved_raw = dw_builder.saved_intermediates;
    let raw_backward_weight = dw_builder.b.build(dw_outputs)?;

    // ========================================================================
    // 3. Optional Dead Code Elimination + accurate NodeId & saved-tensor remapping
    // ========================================================================
    let (backward_input, dx_old_to_new) = if config.run_dce {
        let dce = eliminate_dead_code(&raw_backward_input)?;
        (dce.graph, Some(dce.old_to_new))
    } else {
        (raw_backward_input, None)
    };

    let (backward_weight, dw_old_to_new) = if config.run_dce {
        let dce = eliminate_dead_code(&raw_backward_weight)?;
        (dce.graph, Some(dce.old_to_new))
    } else {
        (raw_backward_weight, None)
    };

    if let Some(ref map) = dx_old_to_new {
        for spec in &mut input_grads {
            spec.backward_output_id = map[spec.backward_output_id.0]
                .expect("input_grad output must survive DCE");
        }
        for spec in &mut bridge_grads {
            spec.dx_output_id = map[spec.dx_output_id.0]
                .expect("bridge_grad dx output must survive DCE");
        }
    }

    if let Some(ref map) = dw_old_to_new {
        for spec in &mut weight_grads {
            spec.backward_output_id = map[spec.backward_output_id.0]
                .expect("weight_grad output must survive DCE");
            spec.acc_input_id = spec.acc_input_id.and_then(|id| map[id.0]);
        }
        for spec in &mut bridge_grads {
            spec.dw_input_id = map[spec.dw_input_id.0]
                .expect("bridge_grad dw input must survive DCE");
        }
    }

    // Recompute saved_tensors based on which saved intermediate nodes survived DCE
    let mut saved_flags: BTreeMap<NodeId, (bool, bool)> = BTreeMap::new();
    for (&fwd_id, &bwd_id) in &dx_saved_raw {
        let live = dx_old_to_new
            .as_ref()
            .is_none_or(|map| map[bwd_id.0].is_some());
        if live {
            saved_flags.entry(fwd_id).or_insert((false, false)).0 = true;
        }
    }
    for (&fwd_id, &bwd_id) in &dw_saved_raw {
        let live = dw_old_to_new
            .as_ref()
            .is_none_or(|map| map[bwd_id.0].is_some());
        if live {
            saved_flags.entry(fwd_id).or_insert((false, false)).1 = true;
        }
    }

    let saved_tensors: Vec<SavedTensorSpec> = saved_flags
        .into_iter()
        .map(|(forward_id, (used_by_dx, used_by_dw))| {
            let fmeta = forward.meta(forward_id);
            SavedTensorSpec {
                forward_id,
                backward_name: format!("__saved_{}", forward_id.0),
                meta: TensorMeta::contiguous(fmeta.shape.clone(), fmeta.dtype),
                used_by_dx,
                used_by_dw,
            }
        })
        .collect();

    Ok(AutogradGraphs {
        backward_input,
        backward_weight,
        input_grads,
        weight_grads,
        bridge_grads,
        saved_tensors,
        seed_input_name,
    })
}
