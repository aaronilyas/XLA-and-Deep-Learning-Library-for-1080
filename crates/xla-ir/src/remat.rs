//! Budget-driven automatic activation rematerialization (checkpointing) for static autograd DAGs.
//!
//! Given a forward [`Graph`], its decoupled [`AutogradGraphs`] (`dX` / `dW`), and a strict
//! VRAM budget ([`RematConfig`]), this pass:
//! 1. Models total 3-region peak VRAM ([`VramBreakdown`]) across Weights & Optimizer,
//!    multi-slot Saved Activations, and interval-packed Transient Scratchpad.
//! 2. Scores discardable saved activations by `saved_bytes_gain / marginal_recompute_flops`
//!    (accounting for automatic CSE across already-discarded nodes and `dX`/`dW` usage).
//! 3. Rewrites `backward_input` and `backward_weight` via [`rebuild_autograd_with_saved_set`],
//!    cloning minimal forward ancestor cones with 100% per-graph CSE and running DCE.
//! 4. Returns [`IrError::VramBudgetExceeded`] with exact minimum achievable region sizes if
//!    the target VRAM budget is physically impossible.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::autograd::{AutogradGraphs, SavedTensorSpec};
use crate::dce::eliminate_dead_code;
use crate::dtype::DType;
use crate::error::{IrError, Result};
use crate::graph::{Graph, GraphBuilder};
use crate::memory_plan::{
    checked_align_up, pack_intervals, BufferRequest, DEFAULT_MEMORY_ALIGN,
};
use crate::op::{GemmEpilogue, NodeId, Op};
use crate::tensor::TensorMeta;

/// Detailed 3-region peak VRAM breakdown for a training step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramBreakdown {
    /// Aligned sum of forward `Op::Parameter` buffers plus F32 weight gradient buffers.
    pub weights_bytes: usize,
    /// Aligned extra optimizer state bytes (e.g., AdamW `m`, `v`, master weights).
    pub optimizer_bytes: usize,
    /// Aligned per-microbatch slot size (saved forward inputs + saved activations + bridge grads).
    pub saved_slot_bytes: usize,
    /// Number of concurrent saved activation slots (e.g., pipeline microbatches).
    pub num_activation_slots: usize,
    /// Total saved activations region size (`saved_slot_bytes * num_activation_slots`).
    pub saved_total_bytes: usize,
    /// Packed transient scratchpad bytes for `forward_with_saved`.
    pub transient_fwd_bytes: usize,
    /// Packed transient scratchpad bytes for `backward_input` (`dX`).
    pub transient_dx_bytes: usize,
    /// Packed transient scratchpad bytes for `backward_weight` (`dW`).
    pub transient_dw_bytes: usize,
    /// Peak transient scratchpad across forward, `dX`, and `dW`.
    pub transient_peak_bytes: usize,
    /// Total peak VRAM (`weights + optimizer + saved_total + transient_peak`).
    pub total_peak_bytes: usize,
}

/// Configuration for budget-driven automatic rematerialization ([`rematerialize_to_budget`]).
#[derive(Debug, Clone, PartialEq)]
pub struct RematConfig {
    /// Hard VRAM ceiling in bytes across all 3 regions.
    pub vram_budget_bytes: usize,
    /// Number of independent saved activation slots (must be `>= 1`).
    pub num_activation_slots: usize,
    /// Additional persistent optimizer state bytes in Region 1.
    pub extra_optimizer_bytes: usize,
    /// Buffer alignment in bytes (default [`DEFAULT_MEMORY_ALIGN`] = 256).
    pub align: usize,
    /// Optional threshold (`bytes_freed / recompute_flops`) above which cheap saved activations
    /// are proactively rematerialized even when already under budget (provided total peak VRAM
    /// does not increase).
    pub remat_cheap_threshold_bytes_per_flop: Option<f64>,
}

impl RematConfig {
    /// Creates a new [`RematConfig`] targeting `vram_budget_bytes` with 1 slot and 256B alignment.
    pub fn new(vram_budget_bytes: usize) -> Self {
        Self {
            vram_budget_bytes,
            num_activation_slots: 1,
            extra_optimizer_bytes: 0,
            align: DEFAULT_MEMORY_ALIGN,
            remat_cheap_threshold_bytes_per_flop: None,
        }
    }

    /// Sets the number of concurrent saved activation slots.
    pub fn with_num_slots(mut self, num_slots: usize) -> Self {
        self.num_activation_slots = num_slots;
        self
    }

    /// Sets additional persistent optimizer state bytes in Region 1.
    pub fn with_extra_optimizer_bytes(mut self, bytes: usize) -> Self {
        self.extra_optimizer_bytes = bytes;
        self
    }

    /// Sets buffer alignment in bytes.
    pub fn with_align(mut self, align: usize) -> Self {
        self.align = align;
        self
    }

    /// Sets the optional proactive cheap-rematerialization threshold (`bytes / FLOP`).
    pub fn with_cheap_remat_threshold(mut self, threshold: Option<f64>) -> Self {
        self.remat_cheap_threshold_bytes_per_flop = threshold;
        self
    }
}

/// Record of a single rematerialization decision taken by [`rematerialize_to_budget`].
#[derive(Debug, Clone, PartialEq)]
pub struct RematDecision {
    pub discarded_forward_id: NodeId,
    pub saved_bytes_freed: usize,
    pub marginal_recompute_flops: f64,
    pub score_bytes_per_flop: f64,
    pub peak_vram_after: usize,
}

/// Output of [`rematerialize_to_budget`], containing rewritten autograd graphs and metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct RematResult {
    pub forward_with_saved: Graph,
    pub autograd: AutogradGraphs,
    pub initial_vram: VramBreakdown,
    pub final_vram: VramBreakdown,
    pub decisions: Vec<RematDecision>,
    pub total_recompute_flops: f64,
    pub forward_flops: f64,
}

/// Estimates floating-point operations (FLOPs) for a single IR node in `graph`.
///
/// - `Gemm`: `2 * B * M * N * K`
/// - Transcendentals (`Exp`, `Log`, `Rsqrt`, `Recip`): `4 * numel`
/// - Elementwise / reductions / `Pad` / boundary ops: `1 * numel` (input `numel` for reductions)
/// - Zero-copy views and sources (`Input`, `Parameter`, `Constant`): `0.0`
pub fn estimate_op_flops(graph: &Graph, id: NodeId) -> f64 {
    let node = graph.node(id);
    match &node.op {
        Op::Input { .. }
        | Op::Parameter { .. }
        | Op::Constant { .. }
        | Op::Reshape { .. }
        | Op::Permute { .. }
        | Op::Slice { .. }
        | Op::Broadcast { .. } => 0.0,
        Op::Gemm {
            lhs, transpose_lhs, ..
        } => {
            let out_shape = &node.meta.shape;
            let rank = out_shape.len();
            let batch: usize = out_shape[..rank - 2].iter().product();
            let m = out_shape[rank - 2];
            let n = out_shape[rank - 1];
            let lhs_shape = &graph.meta(*lhs).shape;
            let lr = lhs_shape.len();
            let k = if *transpose_lhs {
                lhs_shape[lr - 2]
            } else {
                lhs_shape[lr - 1]
            };
            2.0 * (batch as f64) * (m as f64) * (n as f64) * (k as f64)
        }
        Op::Exp(_) | Op::Log(_) | Op::Rsqrt(_) | Op::Recip(_) => 4.0 * (node.meta.numel() as f64),
        Op::Sum { input, .. } | Op::MaxReduce { input, .. } => graph.meta(*input).numel() as f64,
        Op::Add(_, _)
        | Op::Mul(_, _)
        | Op::Max(_, _)
        | Op::Neg(_)
        | Op::Cast { .. }
        | Op::Where { .. }
        | Op::Pad { .. }
        | Op::BoundaryExport { .. }
        | Op::BoundaryImport { .. } => node.meta.numel() as f64,
    }
}

/// Estimates total 3-region peak VRAM for training `forward` with `autograd`.
pub fn estimate_training_vram(
    forward: &Graph,
    autograd: &AutogradGraphs,
    num_activation_slots: usize,
    extra_optimizer_bytes: usize,
    align: usize,
) -> Result<VramBreakdown> {
    forward.validate()?;
    autograd.backward_input.validate()?;
    autograd.backward_weight.validate()?;
    if align == 0 || !align.is_power_of_two() {
        return Err(IrError::MemoryPlanError(format!(
            "invalid alignment {align}: must be a non-zero power of two"
        )));
    }
    if num_activation_slots == 0 {
        return Err(IrError::MemoryPlanError(
            "num_activation_slots must be >= 1".into(),
        ));
    }

    let add_aligned = |acc: usize, bytes: usize, label: &str| -> Result<usize> {
        let aligned = checked_align_up(bytes, align)
            .ok_or_else(|| IrError::MemoryPlanError(format!("{label} alignment overflow")))?;
        acc.checked_add(aligned)
            .ok_or_else(|| IrError::MemoryPlanError(format!("{label} byte sum overflow")))
    };

    // Region 1: weights + F32 weight grad / grad_acc buffers + optimizer states
    let mut weights_bytes = 0usize;
    for pid in forward.parameters() {
        weights_bytes = add_aligned(
            weights_bytes,
            forward.meta(pid).checked_byte_size()?,
            "parameter",
        )?;
    }
    for wg in &autograd.weight_grads {
        weights_bytes = add_aligned(weights_bytes, wg.meta.checked_byte_size()?, "weight_grad")?;
    }
    let optimizer_bytes = checked_align_up(extra_optimizer_bytes, align)
        .ok_or_else(|| IrError::MemoryPlanError("optimizer_bytes alignment overflow".into()))?;

    // Region 2: per-slot forward inputs + saved intermediates + bridge grads + optional seed grad
    let mut saved_slot_bytes = 0usize;
    for inp_id in forward.inputs() {
        saved_slot_bytes = add_aligned(
            saved_slot_bytes,
            forward.meta(inp_id).checked_byte_size()?,
            "saved_input",
        )?;
    }
    for spec in &autograd.saved_tensors {
        saved_slot_bytes = add_aligned(
            saved_slot_bytes,
            spec.meta.checked_byte_size()?,
            "saved_tensor",
        )?;
    }
    let mut seen_bridge_dx: HashSet<NodeId> = HashSet::new();
    for bg in &autograd.bridge_grads {
        if seen_bridge_dx.insert(bg.dx_output_id) {
            saved_slot_bytes = add_aligned(
                saved_slot_bytes,
                bg.meta.checked_byte_size()?,
                "bridge_grad",
            )?;
        }
    }
    if let Some(seed_name) = autograd.seed_input_name.as_deref() {
        let seed_bytes = autograd
            .backward_input
            .node_by_name(seed_name)
            .map(|id| autograd.backward_input.meta(id).checked_byte_size())
            .or_else(|| {
                autograd
                    .backward_weight
                    .node_by_name(seed_name)
                    .map(|id| autograd.backward_weight.meta(id).checked_byte_size())
            })
            .transpose()?;
        if let Some(bytes) = seed_bytes {
            saved_slot_bytes = add_aligned(saved_slot_bytes, bytes, "seed_grad")?;
        }
    }
    let saved_total_bytes = saved_slot_bytes
        .checked_mul(num_activation_slots)
        .ok_or_else(|| IrError::MemoryPlanError("saved_total_bytes overflow".into()))?;

    // Region 3: transient scratchpad peak across forward_with_saved, dX, dW
    // Uses consumer-first topological scheduling to match `xla-codegen`'s fused stage scheduler
    // (preventing false linear blowup when independent `dW -> grad_acc` pairs appear at the end).
    let forward_with_saved = autograd.forward_with_saved_outputs(forward)?;
    let fwd_ext: HashSet<NodeId> = autograd
        .saved_tensors
        .iter()
        .map(|s| s.forward_id)
        .collect();
    let transient_fwd_bytes =
        estimate_graph_transient_bytes(&forward_with_saved, &fwd_ext, align)?;

    let dx_ext: HashSet<NodeId> = autograd
        .bridge_grads
        .iter()
        .map(|b| b.dx_output_id)
        .collect();
    let transient_dx_bytes =
        estimate_graph_transient_bytes(&autograd.backward_input, &dx_ext, align)?;

    let dw_ext: HashSet<NodeId> = autograd
        .weight_grads
        .iter()
        .map(|w| w.backward_output_id)
        .collect();
    let transient_dw_bytes =
        estimate_graph_transient_bytes(&autograd.backward_weight, &dw_ext, align)?;

    let transient_peak_bytes = transient_fwd_bytes
        .max(transient_dx_bytes)
        .max(transient_dw_bytes);

    let total_peak_bytes = weights_bytes
        .checked_add(optimizer_bytes)
        .and_then(|v| v.checked_add(saved_total_bytes))
        .and_then(|v| v.checked_add(transient_peak_bytes))
        .ok_or_else(|| IrError::MemoryPlanError("total_peak_bytes overflow".into()))?;

    Ok(VramBreakdown {
        weights_bytes,
        optimizer_bytes,
        saved_slot_bytes,
        num_activation_slots,
        saved_total_bytes,
        transient_fwd_bytes,
        transient_dx_bytes,
        transient_dw_bytes,
        transient_peak_bytes,
        total_peak_bytes,
    })
}

/// Estimates packed transient scratchpad bytes for `graph` using a consumer-first topological
/// schedule (matching `xla-codegen`'s fused stage scheduler so independent producer->consumer
/// pairs like `raw_dw -> grad_acc` free intermediates immediately).
fn estimate_graph_transient_bytes(
    graph: &Graph,
    external_outputs: &HashSet<NodeId>,
    align: usize,
) -> Result<usize> {
    let n = graph.nodes().len();
    if n == 0 {
        return Ok(0);
    }

    // Resolve zero-copy views to physical backing nodes.
    let mut base_of = vec![NodeId(0); n];
    let mut is_scratch = vec![false; n];
    for (idx, node) in graph.nodes().iter().enumerate() {
        if node.op.is_view() {
            base_of[idx] = base_of[node.inputs()[0].0];
        } else {
            base_of[idx] = node.id;
            if !matches!(
                node.op,
                Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. }
            ) {
                is_scratch[idx] = true;
            }
        }
    }

    // Build dependency graph over all nodes and schedule consumer-first:
    //   group 0: source nodes (Input/Parameter/Constant) — 0 scratchpad cost
    //   group 1: consumers of at least one physical scratchpad buffer (LIFO via Reverse(step)
    //            so newly unlocked consumers free their producer buffer immediately)
    //   group 2: root compute nodes depending only on sources
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_deg = vec![0usize; n];
    let mut has_scratch_dep = vec![false; n];
    for (idx, node) in graph.nodes().iter().enumerate() {
        let mut seen = HashSet::new();
        for dep in node.inputs() {
            if is_scratch[base_of[dep.0].0] {
                has_scratch_dep[idx] = true;
            }
            if seen.insert(dep.0) {
                adj[dep.0].push(idx);
                in_deg[idx] += 1;
            }
        }
    }
    let node_group = |i: usize| -> usize {
        if matches!(
            graph.node(NodeId(i)).op,
            Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. }
        ) {
            0
        } else if has_scratch_dep[i] {
            1
        } else {
            2
        }
    };
    let mut ready: BTreeSet<(usize, usize, usize)> = BTreeSet::new();
    for (i, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            ready.insert((node_group(i), 0, i));
        }
    }
    let mut order = Vec::with_capacity(n);
    let mut step_counter = 0usize;
    while let Some((_, _, u)) = ready.pop_first() {
        order.push(u);
        step_counter += 1;
        for &v in &adj[u] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                let g = node_group(v);
                // LIFO for consumers (smaller key = unlocked more recently), FIFO for roots
                let prio = if g == 1 { usize::MAX - step_counter } else { v };
                ready.insert((g, prio, v));
            }
        }
    }

    let mut first_write = vec![0usize; n];
    let mut last_read = vec![0usize; n];
    for (step, &node_idx) in order.iter().enumerate() {
        if is_scratch[node_idx] {
            first_write[node_idx] = step;
            last_read[node_idx] = step;
        }
        for dep in graph.node(NodeId(node_idx)).inputs() {
            let phys = base_of[dep.0].0;
            if is_scratch[phys] {
                last_read[phys] = last_read[phys].max(step);
            }
        }
    }

    let mut external_phys = HashSet::new();
    for &ext_id in external_outputs {
        if ext_id.0 >= n {
            return Err(IrError::InvalidNodeId(ext_id));
        }
        external_phys.insert(base_of[ext_id.0]);
    }
    for &out_id in graph.outputs() {
        let phys = base_of[out_id.0];
        if is_scratch[phys.0] && !external_phys.contains(&phys) {
            last_read[phys.0] = n;
        }
    }

    let mut requests = Vec::new();
    for idx in 0..n {
        let id = NodeId(idx);
        if !is_scratch[idx] || external_phys.contains(&id) {
            continue;
        }
        requests.push(BufferRequest {
            id,
            size_bytes: graph.meta(id).checked_byte_size()?,
            first_write: first_write[idx],
            last_read: last_read[idx].max(first_write[idx]),
        });
    }

    Ok(pack_intervals(&requests, align)?.total_bytes)
}

/// Parses a `__saved_{id}` backward input tensor name into its forward [`NodeId`].
#[inline]
pub(crate) fn parse_saved_name(name: &str) -> Option<NodeId> {
    name.strip_prefix("__saved_")
        .and_then(|rest| rest.parse::<usize>().ok())
        .map(NodeId)
}

/// Rewrites `original.backward_input` and `original.backward_weight` so that only forward
/// intermediates in `active_saved` remain as `__saved_*` inputs; all other `__saved_{id}`
/// inputs are replaced by cloning their minimal ancestor cone from `forward` (stopping at
/// `Input`, `Parameter`, `Constant`, or `active_saved`) with full per-graph CSE and DCE.
pub fn rebuild_autograd_with_saved_set(
    forward: &Graph,
    original: &AutogradGraphs,
    active_saved: &HashSet<NodeId>,
) -> Result<AutogradGraphs> {
    forward.validate()?;
    original.backward_input.validate()?;
    original.backward_weight.validate()?;

    let (backward_input, dx_map, dx_surviving) =
        rewrite_backward_graph(forward, &original.backward_input, active_saved)?;
    let (backward_weight, dw_map, dw_surviving) =
        rewrite_backward_graph(forward, &original.backward_weight, active_saved)?;

    let mut input_grads = original.input_grads.clone();
    for spec in &mut input_grads {
        spec.backward_output_id = dx_map[spec.backward_output_id.0].ok_or_else(|| {
            IrError::MemoryPlanError(format!(
                "input_grad output {} disappeared during remat rewrite",
                spec.backward_output_id
            ))
        })?;
    }

    let mut weight_grads = original.weight_grads.clone();
    for spec in &mut weight_grads {
        spec.backward_output_id = dw_map[spec.backward_output_id.0].ok_or_else(|| {
            IrError::MemoryPlanError(format!(
                "weight_grad output {} disappeared during remat rewrite",
                spec.backward_output_id
            ))
        })?;
        spec.acc_input_id = spec.acc_input_id.and_then(|id| dw_map[id.0]);
    }

    let mut bridge_grads = original.bridge_grads.clone();
    for spec in &mut bridge_grads {
        spec.dx_output_id = dx_map[spec.dx_output_id.0].ok_or_else(|| {
            IrError::MemoryPlanError(format!(
                "bridge_grad dx output {} disappeared during remat rewrite",
                spec.dx_output_id
            ))
        })?;
        spec.dw_input_id = dw_map[spec.dw_input_id.0].ok_or_else(|| {
            IrError::MemoryPlanError(format!(
                "bridge_grad dw input {} disappeared during remat rewrite",
                spec.dw_input_id
            ))
        })?;
    }

    let mut all_surviving: BTreeSet<NodeId> = BTreeSet::new();
    all_surviving.extend(dx_surviving.iter().copied());
    all_surviving.extend(dw_surviving.iter().copied());

    let saved_tensors: Vec<SavedTensorSpec> = all_surviving
        .into_iter()
        .map(|forward_id| {
            let fmeta = forward.meta(forward_id);
            SavedTensorSpec {
                forward_id,
                backward_name: format!("__saved_{}", forward_id.0),
                meta: TensorMeta::contiguous(fmeta.shape.clone(), fmeta.dtype),
                used_by_dx: dx_surviving.contains(&forward_id),
                used_by_dw: dw_surviving.contains(&forward_id),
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
        seed_input_name: original.seed_input_name.clone(),
    })
}

struct BackwardRewriter<'g> {
    forward: &'g Graph,
    active_saved: &'g HashSet<NodeId>,
    b: GraphBuilder,
    fwd_cache: HashMap<NodeId, NodeId>,
    named_inputs: HashMap<String, NodeId>,
    named_params: HashMap<String, NodeId>,
}

impl<'g> BackwardRewriter<'g> {
    fn new(forward: &'g Graph, active_saved: &'g HashSet<NodeId>) -> Self {
        Self {
            forward,
            active_saved,
            b: GraphBuilder::new(),
            fwd_cache: HashMap::new(),
            named_inputs: HashMap::new(),
            named_params: HashMap::new(),
        }
    }

    fn get_or_create_input(
        &mut self,
        name: &str,
        shape: Vec<usize>,
        dtype: DType,
    ) -> Result<NodeId> {
        if let Some(&existing) = self.named_inputs.get(name) {
            return Ok(existing);
        }
        let id = self.b.input(name.to_string(), shape, dtype)?;
        self.named_inputs.insert(name.to_string(), id);
        Ok(id)
    }

    fn get_or_create_param(
        &mut self,
        name: &str,
        shape: Vec<usize>,
        dtype: DType,
        trainable: bool,
    ) -> Result<NodeId> {
        if let Some(&existing) = self.named_params.get(name) {
            return Ok(existing);
        }
        let id = self.b.parameter(name.to_string(), shape, dtype, trainable)?;
        self.named_params.insert(name.to_string(), id);
        Ok(id)
    }

    fn materialize_contiguous(&mut self, node: NodeId) -> Result<NodeId> {
        let meta = self.b.meta(node)?.clone();
        if meta.is_contiguous() && meta.offset == 0 {
            return Ok(node);
        }
        match meta.dtype {
            DType::F32 => {
                let zero = self.b.constant(0.0);
                self.b.add(node, zero)
            }
            DType::F16 => {
                let z = self.b.constant(0.0);
                let z_f16 = self.b.cast(z, DType::F16)?;
                self.b.add(node, z_f16)
            }
            DType::I8 => {
                let zeros = vec![(0, 0); meta.rank()];
                self.b.pad(node, zeros, 0.0)
            }
            DType::Q4Block { .. } => Ok(node),
        }
    }

    fn clone_fwd_node(&mut self, fwd_id: NodeId) -> Result<NodeId> {
        if let Some(&cached) = self.fwd_cache.get(&fwd_id) {
            return Ok(cached);
        }
        if fwd_id.0 >= self.forward.nodes().len() {
            return Err(IrError::InvalidNodeId(fwd_id));
        }

        let fnode = self.forward.node(fwd_id);
        let mapped = match &fnode.op {
            Op::Input { name } => {
                self.get_or_create_input(name, fnode.meta.shape.clone(), fnode.meta.dtype)?
            }
            Op::Parameter { name, trainable } => self.get_or_create_param(
                name,
                fnode.meta.shape.clone(),
                fnode.meta.dtype,
                *trainable,
            )?,
            Op::Constant { value } => {
                if fnode.meta.shape.is_empty() {
                    self.b.constant(*value)
                } else {
                    self.b.full(*value, fnode.meta.shape.clone())?
                }
            }
            op => {
                if self.active_saved.contains(&fwd_id) {
                    let saved_name = format!("__saved_{}", fwd_id.0);
                    self.get_or_create_input(
                        &saved_name,
                        fnode.meta.shape.clone(),
                        fnode.meta.dtype,
                    )?
                } else {
                    // Clone dependencies first (with full CSE via `fwd_cache`)
                    let deps = op.inputs();
                    let mut dep_map = HashMap::with_capacity(deps.len());
                    for dep in deps {
                        let cloned_dep = self.clone_fwd_node(dep)?;
                        dep_map.insert(dep, cloned_dep);
                    }
                    emit_remapped_op(&mut self.b, op, &fnode.meta, &|d| dep_map[&d])?
                }
            }
        };

        self.fwd_cache.insert(fwd_id, mapped);
        Ok(mapped)
    }
}

fn emit_remapped_op(
    b: &mut GraphBuilder,
    op: &Op,
    meta: &TensorMeta,
    remap: &impl Fn(NodeId) -> NodeId,
) -> Result<NodeId> {
    match op {
        Op::Input { .. } | Op::Parameter { .. } => {
            unreachable!("source ops handled by caller")
        }
        Op::Constant { value } => {
            if meta.shape.is_empty() {
                Ok(b.constant(*value))
            } else {
                b.full(*value, meta.shape.clone())
            }
        }
        Op::Gemm {
            lhs,
            rhs,
            transpose_lhs,
            transpose_rhs,
            epilogue,
        } => {
            let new_ep = match *epilogue {
                GemmEpilogue::None => GemmEpilogue::None,
                GemmEpilogue::Bias { bias } => GemmEpilogue::Bias { bias: remap(bias) },
                GemmEpilogue::SiLU => GemmEpilogue::SiLU,
                GemmEpilogue::BiasSiLU { bias } => GemmEpilogue::BiasSiLU { bias: remap(bias) },
                GemmEpilogue::Cast { to } => GemmEpilogue::Cast { to },
                GemmEpilogue::BiasCast { bias, to } => GemmEpilogue::BiasCast {
                    bias: remap(bias),
                    to,
                },
                GemmEpilogue::BoundaryExport { compress_to, scale } => {
                    GemmEpilogue::BoundaryExport { compress_to, scale }
                }
            };
            b.gemm(remap(*lhs), remap(*rhs), *transpose_lhs, *transpose_rhs, new_ep)
        }
        Op::Add(x, y) => b.add(remap(*x), remap(*y)),
        Op::Mul(x, y) => b.mul(remap(*x), remap(*y)),
        Op::Max(x, y) => b.max(remap(*x), remap(*y)),
        Op::Neg(x) => b.neg(remap(*x)),
        Op::Recip(x) => b.recip(remap(*x)),
        Op::Exp(x) => b.exp(remap(*x)),
        Op::Log(x) => b.log(remap(*x)),
        Op::Rsqrt(x) => b.rsqrt(remap(*x)),
        Op::Cast { input, to } => b.cast(remap(*input), *to),
        Op::Where {
            cond,
            on_true,
            on_false,
        } => b.where_op(remap(*cond), remap(*on_true), remap(*on_false)),
        Op::Sum {
            input,
            axes,
            keep_dims,
        } => b.sum(remap(*input), axes.clone(), *keep_dims),
        Op::MaxReduce {
            input,
            axes,
            keep_dims,
        } => b.max_reduce(remap(*input), axes.clone(), *keep_dims),
        Op::Reshape { input, shape } => b.reshape(remap(*input), shape.clone()),
        Op::Permute { input, dims } => b.permute(remap(*input), dims.clone()),
        Op::Slice { input, ranges } => b.slice(remap(*input), ranges.clone()),
        Op::Broadcast { input, shape } => b.broadcast(remap(*input), shape.clone()),
        Op::Pad {
            input,
            padding,
            value,
        } => b.pad(remap(*input), padding.clone(), *value),
        Op::BoundaryExport {
            input,
            compress_to,
            scale,
        } => b.boundary_export(remap(*input), *compress_to, *scale),
        Op::BoundaryImport {
            input,
            decompress_from,
            output_dtype,
            scale,
        } => b.boundary_import(remap(*input), *decompress_from, *output_dtype, *scale),
    }
}

fn rewrite_backward_graph(
    forward: &Graph,
    orig_bwd: &Graph,
    active_saved: &HashSet<NodeId>,
) -> Result<(Graph, Vec<Option<NodeId>>, HashSet<NodeId>)> {
    let mut rw = BackwardRewriter::new(forward, active_saved);
    let mut old_to_rewritten = Vec::with_capacity(orig_bwd.nodes().len());

    for node in orig_bwd.nodes() {
        let new_id = match &node.op {
            Op::Input { name } => {
                if let Some(fwd_id) = parse_saved_name(name) {
                    if active_saved.contains(&fwd_id) {
                        rw.get_or_create_input(name, node.meta.shape.clone(), node.meta.dtype)?
                    } else {
                        let recomputed = rw.clone_fwd_node(fwd_id)?;
                        rw.materialize_contiguous(recomputed)?
                    }
                } else {
                    rw.get_or_create_input(name, node.meta.shape.clone(), node.meta.dtype)?
                }
            }
            Op::Parameter { name, trainable } => rw.get_or_create_param(
                name,
                node.meta.shape.clone(),
                node.meta.dtype,
                *trainable,
            )?,
            op => emit_remapped_op(&mut rw.b, op, &node.meta, &|d| old_to_rewritten[d.0])?,
        };
        old_to_rewritten.push(new_id);
    }

    let new_outputs: Vec<NodeId> = orig_bwd
        .outputs()
        .iter()
        .map(|&out| old_to_rewritten[out.0])
        .collect();
    let rewritten = rw.b.build(new_outputs)?;
    let dce = eliminate_dead_code(&rewritten)?;

    let composed_map: Vec<Option<NodeId>> = old_to_rewritten
        .iter()
        .map(|&mid| dce.old_to_new[mid.0])
        .collect();

    let mut surviving_saved = HashSet::new();
    for node in dce.graph.nodes() {
        if let Op::Input { name } = &node.op {
            if let Some(fwd_id) = parse_saved_name(name) {
                surviving_saved.insert(fwd_id);
            }
        }
    }

    Ok((dce.graph, composed_map, surviving_saved))
}

/// Collects the ancestor cone in `forward` needed to recompute `root_id`, stopping at
/// sources (`Input`, `Parameter`, `Constant`) and nodes in `stop_at`.
fn recompute_cone(
    forward: &Graph,
    root_id: NodeId,
    stop_at: &HashSet<NodeId>,
    out_cone: &mut HashSet<NodeId>,
) {
    let mut stack = vec![root_id];
    while let Some(id) = stack.pop() {
        if !out_cone.insert(id) {
            continue;
        }
        let node = forward.node(id);
        if matches!(
            node.op,
            Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. }
        ) {
            continue;
        }
        for dep in node.inputs() {
            if !stop_at.contains(&dep) {
                let dep_op = &forward.node(dep).op;
                if !matches!(
                    dep_op,
                    Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. }
                ) {
                    stack.push(dep);
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct ScoredCandidate {
    fwd_id: NodeId,
    saved_bytes_gain: usize,
    marginal_flops: f64,
    score: f64,
}

fn score_candidates(
    forward: &Graph,
    original: &AutogradGraphs,
    current: &AutogradGraphs,
    active_saved: &HashSet<NodeId>,
    num_slots: usize,
    align: usize,
) -> Result<Vec<ScoredCandidate>> {
    // Compute forward nodes ALREADY recomputed in dX and dW for CSE-accurate marginal FLOPs.
    let mut already_dx = HashSet::new();
    let mut already_dw = HashSet::new();
    for spec in &original.saved_tensors {
        if active_saved.contains(&spec.forward_id) {
            continue;
        }
        if matches!(
            forward.node(spec.forward_id).op,
            Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. }
        ) {
            continue;
        }
        if spec.used_by_dx {
            recompute_cone(forward, spec.forward_id, active_saved, &mut already_dx);
        }
        if spec.used_by_dw {
            recompute_cone(forward, spec.forward_id, active_saved, &mut already_dw);
        }
    }

    let mut out = Vec::new();
    for spec in &current.saved_tensors {
        let fid = spec.forward_id;
        if matches!(
            forward.node(fid).op,
            Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. }
        ) {
            continue;
        }
        let per_slot_aligned = checked_align_up(spec.meta.checked_byte_size()?, align)
            .ok_or_else(|| IrError::MemoryPlanError("saved tensor size overflow".into()))?;
        let saved_bytes_gain = per_slot_aligned.saturating_mul(num_slots);

        let mut stop_without = active_saved.clone();
        stop_without.remove(&fid);

        let mut cone = HashSet::new();
        recompute_cone(forward, fid, &stop_without, &mut cone);

        let mut marginal_flops = 0.0f64;
        if spec.used_by_dx {
            for &nid in &cone {
                if !already_dx.contains(&nid) {
                    marginal_flops += estimate_op_flops(forward, nid);
                }
            }
        }
        if spec.used_by_dw {
            for &nid in &cone {
                if !already_dw.contains(&nid) {
                    marginal_flops += estimate_op_flops(forward, nid);
                }
            }
        }

        let has_gemm_in_cone = cone
            .iter()
            .any(|&nid| matches!(forward.node(nid).op, Op::Gemm { .. }));
        let mut effective_bytes = saved_bytes_gain;
        // Small reduction/norm intermediates (e.g. `inv_rms` = `[B, 1]` from `Rsqrt`) whose
        // recompute cone contains zero GEMMs block 1-pass `RmsNorm`/`Softmax` fusion when
        // exported from `forward_with_saved`, costing an extra full-tensor DRAM pass.
        if !has_gemm_in_cone
            && matches!(
                forward.node(fid).op,
                Op::Rsqrt(_) | Op::Sum { .. } | Op::MaxReduce { .. }
            )
        {
            let mut max_consumer_bytes = 0usize;
            for node in forward.nodes() {
                if node.inputs().iter().any(|&dep| {
                    dep == fid
                        || (forward.node(dep).op.is_view()
                            && forward.node(dep).inputs().first() == Some(&fid))
                }) {
                    if let Ok(sz) = node.meta.checked_byte_size() {
                        max_consumer_bytes = max_consumer_bytes.max(sz);
                    }
                }
            }
            effective_bytes = effective_bytes.max(max_consumer_bytes.saturating_mul(num_slots));
        }

        let score = (effective_bytes as f64) / marginal_flops.max(1.0);
        out.push(ScoredCandidate {
            fwd_id: fid,
            saved_bytes_gain,
            marginal_flops,
            score,
        });
    }

    out.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.saved_bytes_gain.cmp(&a.saved_bytes_gain))
            .then_with(|| a.fwd_id.cmp(&b.fwd_id))
    });
    Ok(out)
}

/// Automatically discards and recomputes saved activations until peak training VRAM fits within
/// `config.vram_budget_bytes`, prioritizing highest `bytes_freed / marginal_recompute_flops`.
///
/// Returns [`IrError::VramBudgetExceeded`] reporting the exact minimum achievable VRAM breakdown
/// if the requested budget cannot be satisfied.
pub fn rematerialize_to_budget(
    forward: &Graph,
    autograd: &AutogradGraphs,
    config: &RematConfig,
) -> Result<RematResult> {
    forward.validate()?;
    autograd.backward_input.validate()?;
    autograd.backward_weight.validate()?;
    if config.align == 0 || !config.align.is_power_of_two() {
        return Err(IrError::MemoryPlanError(format!(
            "invalid alignment {}: must be a non-zero power of two",
            config.align
        )));
    }
    if config.num_activation_slots == 0 {
        return Err(IrError::MemoryPlanError(
            "num_activation_slots must be >= 1".into(),
        ));
    }

    let forward_flops: f64 = forward
        .nodes()
        .iter()
        .map(|n| estimate_op_flops(forward, n.id))
        .sum();

    let initial_vram = estimate_training_vram(
        forward,
        autograd,
        config.num_activation_slots,
        config.extra_optimizer_bytes,
        config.align,
    )?;

    let mut active_saved: HashSet<NodeId> = autograd
        .saved_tensors
        .iter()
        .map(|s| s.forward_id)
        .filter(|&id| {
            !matches!(
                forward.node(id).op,
                Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. }
            )
        })
        .collect();

    let mut current_autograd = autograd.clone();
    let mut current_vram = initial_vram.clone();
    let mut decisions = Vec::new();
    let mut total_recompute_flops = 0.0f64;

    // Pass 1: Optional proactive cheap-rematerialization pass
    if let Some(thresh) = config.remat_cheap_threshold_bytes_per_flop {
        loop {
            let candidates = score_candidates(
                forward,
                autograd,
                &current_autograd,
                &active_saved,
                config.num_activation_slots,
                config.align,
            )?;
            let mut accepted = false;
            for cand in candidates {
                if cand.score < thresh {
                    break;
                }
                let mut trial_saved = active_saved.clone();
                trial_saved.remove(&cand.fwd_id);
                let trial_ag = rebuild_autograd_with_saved_set(forward, autograd, &trial_saved)?;
                let trial_vram = estimate_training_vram(
                    forward,
                    &trial_ag,
                    config.num_activation_slots,
                    config.extra_optimizer_bytes,
                    config.align,
                )?;
                if trial_vram.total_peak_bytes <= current_vram.total_peak_bytes {
                    active_saved = trial_saved;
                    current_autograd = trial_ag;
                    current_vram = trial_vram;
                    total_recompute_flops += cand.marginal_flops;
                    decisions.push(RematDecision {
                        discarded_forward_id: cand.fwd_id,
                        saved_bytes_freed: cand.saved_bytes_gain,
                        marginal_recompute_flops: cand.marginal_flops,
                        score_bytes_per_flop: cand.score,
                        peak_vram_after: current_vram.total_peak_bytes,
                    });
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                break;
            }
        }
    }

    // Pass 2: Strict VRAM budget enforcement loop.
    // Tracks the lowest peak VRAM achieved so far; when discarding the first layer of a
    // repeated op temporarily trades saved bytes for a reusable transient slot (1-step plateau),
    // stepping across the plateau lets layers 2..L reuse that same transient slot for net savings.
    let mut best_vram = current_vram.clone();
    while current_vram.total_peak_bytes > config.vram_budget_bytes {
        let candidates = score_candidates(
            forward,
            autograd,
            &current_autograd,
            &active_saved,
            config.num_activation_slots,
            config.align,
        )?;
        if candidates.is_empty() {
            return Err(IrError::VramBudgetExceeded {
                budget_bytes: config.vram_budget_bytes,
                min_achievable_bytes: best_vram.total_peak_bytes,
                weights_bytes: best_vram.weights_bytes + best_vram.optimizer_bytes,
                saved_bytes: best_vram.saved_total_bytes,
                transient_bytes: best_vram.transient_peak_bytes,
            });
        }

        let mut chosen: Option<(ScoredCandidate, HashSet<NodeId>, AutogradGraphs, VramBreakdown)> =
            None;
        let mut plateau_fallback: Option<(
            ScoredCandidate,
            HashSet<NodeId>,
            AutogradGraphs,
            VramBreakdown,
        )> = None;

        for cand in candidates {
            let mut trial_saved = active_saved.clone();
            trial_saved.remove(&cand.fwd_id);
            let trial_ag = rebuild_autograd_with_saved_set(forward, autograd, &trial_saved)?;
            let trial_vram = estimate_training_vram(
                forward,
                &trial_ag,
                config.num_activation_slots,
                config.extra_optimizer_bytes,
                config.align,
            )?;
            if trial_vram.total_peak_bytes < current_vram.total_peak_bytes {
                chosen = Some((cand, trial_saved, trial_ag, trial_vram));
                break;
            }
            if trial_vram.saved_total_bytes < current_vram.saved_total_bytes {
                let replace = match &plateau_fallback {
                    None => true,
                    Some((_, _, _, best_fb)) => {
                        trial_vram.total_peak_bytes < best_fb.total_peak_bytes
                    }
                };
                if replace {
                    plateau_fallback = Some((cand, trial_saved, trial_ag, trial_vram));
                }
            }
        }

        let Some((cand, next_saved, next_ag, next_vram)) = chosen.or(plateau_fallback) else {
            return Err(IrError::VramBudgetExceeded {
                budget_bytes: config.vram_budget_bytes,
                min_achievable_bytes: best_vram.total_peak_bytes,
                weights_bytes: best_vram.weights_bytes + best_vram.optimizer_bytes,
                saved_bytes: best_vram.saved_total_bytes,
                transient_bytes: best_vram.transient_peak_bytes,
            });
        };

        active_saved = next_saved;
        current_autograd = next_ag;
        current_vram = next_vram;
        total_recompute_flops += cand.marginal_flops;
        decisions.push(RematDecision {
            discarded_forward_id: cand.fwd_id,
            saved_bytes_freed: cand.saved_bytes_gain,
            marginal_recompute_flops: cand.marginal_flops,
            score_bytes_per_flop: cand.score,
            peak_vram_after: current_vram.total_peak_bytes,
        });
        if current_vram.total_peak_bytes < best_vram.total_peak_bytes {
            best_vram = current_vram.clone();
        }
    }

    let forward_with_saved = current_autograd.forward_with_saved_outputs(forward)?;
    Ok(RematResult {
        forward_with_saved,
        autograd: current_autograd,
        initial_vram,
        final_vram: current_vram,
        decisions,
        total_recompute_flops,
        forward_flops,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::{differentiate, AutogradConfig};
    use crate::op::GemmEpilogue;

    /// Builds a small RMSNorm + Linear + SiLU + Linear block with both cheap ops (`inv_rms`,
    /// `SiLU` intermediates) and expensive `Gemm` ops saved by autograd.
    fn build_rmsnorm_mlp_graph() -> (Graph, NodeId, NodeId, NodeId) {
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![16, 32], DType::F32).unwrap();
        let w1 = b.parameter("w1", vec![32, 64], DType::F32, true).unwrap();
        let w2 = b.parameter("w2", vec![64, 32], DType::F32, true).unwrap();

        // RMSNorm(x): x * rsqrt(mean(x^2) + eps)
        let x2 = b.mul(x, x).unwrap();
        let sum_x2 = b.sum(x2, vec![1], true).unwrap();
        let inv_d = b.constant(1.0 / 32.0);
        let mean_x2 = b.mul(sum_x2, inv_d).unwrap();
        let eps = b.constant(1e-5);
        let var_eps = b.add(mean_x2, eps).unwrap();
        let inv_rms = b.rsqrt(var_eps).unwrap();
        let xn = b.mul(x, inv_rms).unwrap();

        // Gemm1 + explicit SiLU: h1 = xn @ w1, sig = 1/(1+exp(-h1)), act = h1 * sig
        let h1 = b.gemm(xn, w1, false, false, GemmEpilogue::None).unwrap();
        let neg_h1 = b.neg(h1).unwrap();
        let exp_neg = b.exp(neg_h1).unwrap();
        let one = b.constant(1.0);
        let denom = b.add(one, exp_neg).unwrap();
        let sig = b.recip(denom).unwrap();
        let act = b.mul(h1, sig).unwrap();

        // Gemm2 + scalar loss
        let h2 = b.gemm(act, w2, false, false, GemmEpilogue::None).unwrap();
        let loss = b.sum(h2, vec![0, 1], false).unwrap();

        let g = b.build(vec![loss]).unwrap();
        (g, loss, h1, inv_rms)
    }

    #[test]
    fn remat_discards_cheap_ops_before_gemms_and_validates() {
        let (forward, loss, h1_gemm, _inv_rms) = build_rmsnorm_mlp_graph();
        let ag = differentiate(&forward, &AutogradConfig::qlora(loss)).unwrap();

        // With 8 activation slots, saved activations dominate so discarding cheap elementwise
        // ops immediately drops total peak VRAM while keeping expensive Gemm saved until needed.
        let init_vram = estimate_training_vram(&forward, &ag, 8, 0, DEFAULT_MEMORY_ALIGN).unwrap();
        assert!(init_vram.saved_total_bytes > 0);
        assert!(ag.saved_tensors.iter().any(|s| s.forward_id == h1_gemm));

        // Set a tight budget slightly below initial VRAM so at least 1-2 cheap activations are
        // discarded without having to discard the expensive Gemm `h1_gemm` first.
        let target_budget = init_vram.total_peak_bytes - 4 * 4096;
        let cfg = RematConfig::new(target_budget).with_num_slots(8);
        let res = rematerialize_to_budget(&forward, &ag, &cfg).unwrap();

        assert!(res.final_vram.total_peak_bytes <= target_budget);
        assert!(!res.decisions.is_empty());
        // First discarded node must NOT be a Gemm (elementwise/Rsqrt/Exp/Mul are vastly cheaper!)
        let first_discarded = res.decisions[0].discarded_forward_id;
        assert!(
            !matches!(forward.node(first_discarded).op, Op::Gemm { .. }),
            "expected cheap op to be discarded before Gemm, got {:?}",
            forward.node(first_discarded).op
        );

        // Rewritten graphs must pass full IR validation
        res.forward_with_saved.validate().unwrap();
        res.autograd.backward_input.validate().unwrap();
        res.autograd.backward_weight.validate().unwrap();
    }

    #[test]
    fn remat_reports_vram_budget_exceeded_when_budget_below_weights() {
        let (forward, loss, _, _) = build_rmsnorm_mlp_graph();
        let ag = differentiate(&forward, &AutogradConfig::qlora(loss)).unwrap();
        let init_vram = estimate_training_vram(&forward, &ag, 1, 0, DEFAULT_MEMORY_ALIGN).unwrap();

        let impossible_budget = init_vram.weights_bytes / 2;
        let cfg = RematConfig::new(impossible_budget).with_num_slots(1);
        let err = rematerialize_to_budget(&forward, &ag, &cfg).unwrap_err();
        match err {
            IrError::VramBudgetExceeded {
                budget_bytes,
                min_achievable_bytes,
                weights_bytes,
                saved_bytes,
                transient_bytes,
            } => {
                assert_eq!(budget_bytes, impossible_budget);
                assert!(min_achievable_bytes > budget_bytes);
                assert_eq!(
                    min_achievable_bytes,
                    weights_bytes + saved_bytes + transient_bytes
                );
                assert_eq!(weights_bytes, init_vram.weights_bytes);
            }
            other => panic!("expected VramBudgetExceeded, got {other:?}"),
        }
    }

    #[test]
    fn rebuild_autograd_with_empty_saved_set_recomputes_everything_cleanly() {
        let (forward, loss, _, _) = build_rmsnorm_mlp_graph();
        let ag = differentiate(&forward, &AutogradConfig::qlora(loss)).unwrap();
        let empty = HashSet::new();
        let rebuilt = rebuild_autograd_with_saved_set(&forward, &ag, &empty).unwrap();
        assert!(rebuilt.saved_tensors.is_empty());
        rebuilt.backward_input.validate().unwrap();
        rebuilt.backward_weight.validate().unwrap();
        assert_eq!(rebuilt.input_grads.len(), ag.input_grads.len());
        assert_eq!(rebuilt.weight_grads.len(), ag.weight_grads.len());
        assert_eq!(rebuilt.bridge_grads.len(), ag.bridge_grads.len());
    }
}
