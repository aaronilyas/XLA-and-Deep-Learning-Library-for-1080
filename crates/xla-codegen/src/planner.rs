//! End-to-end static training step planner ([`PlannedTrainingStep`]).
//!
//! Combines:
//! 1. Decoupled reverse-mode autograd (`xla_ir::differentiate`),
//! 2. Budget-driven automatic activation rematerialization (`xla_ir::rematerialize_to_budget`),
//! 3. Kernel fusion, PTX JIT compilation, and stage-level interval packing
//!    ([`CompiledGraph::plan_memory_with_options`]) with in-place gradient accumulation and
//!    direct external output routing,
//! 4. Single upfront 3-region VRAM allocation ([`ThreeRegionArena`]), guaranteeing **zero**
//!    `cudaMalloc` and **zero** bump-allocator growth during training steps.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use xla_ir::{
    differentiate, estimate_op_flops, estimate_training_vram, rebuild_autograd_with_saved_set,
    rematerialize_to_budget, AutogradConfig, AutogradGraphs, Graph, IrError, NodeId, Op,
    RematConfig, RematDecision, RematResult,
};
use xla_runtime::{
    BufferSlice, DeviceContext, GpuStream, ThreeRegionArena, ThreeRegionSpec, DEFAULT_ALIGN,
};

use crate::arch::TargetArch;
use crate::checkpoint::{atomic_temp_path, crc32};
use crate::error::{CodegenError, Result};
use crate::executor::{CompiledGraph, FusedMemoryPlan, FusedMemoryPlanOptions};

/// Configuration for compiling a static 3-region [`PlannedTrainingStep`].
#[derive(Debug, Clone, PartialEq)]
pub struct TrainingPlanConfig {
    /// Reverse-mode autograd configuration (`QLoRA` / `PretrainQ4Ste`, bridged / standalone, etc.).
    pub autograd: AutogradConfig,
    /// Hard VRAM budget in bytes across all 3 regions of [`ThreeRegionArena`].
    pub vram_budget_bytes: usize,
    /// Number of independent saved activation microbatch slots (`>= 1`).
    pub num_activation_slots: usize,
    /// Additional persistent optimizer bytes reserved inside Region 1.
    pub extra_optimizer_bytes: usize,
    /// When `true`, automatically reserves `2 * aligned(F32 param bytes)` per trainable parameter
    /// inside Region 1 for AdamW first/second moments (`m`, `v`).
    pub include_adamw_states: bool,
    /// Optional proactive cheap-rematerialization threshold (`bytes_freed / marginal_flops`).
    pub remat_cheap_threshold_bytes_per_flop: Option<f64>,
    /// Target NVIDIA GPU PTX architecture (`sm_61` or `sm_52`).
    pub arch: TargetArch,
    /// Buffer alignment in bytes (default `256`).
    pub align: usize,
}

impl TrainingPlanConfig {
    /// Creates a new [`TrainingPlanConfig`] with 1 activation slot, no extra optimizer states,
    /// and 256-byte alignment.
    pub fn new(autograd: AutogradConfig, vram_budget_bytes: usize, arch: TargetArch) -> Self {
        Self {
            autograd,
            vram_budget_bytes,
            num_activation_slots: 1,
            extra_optimizer_bytes: 0,
            include_adamw_states: false,
            remat_cheap_threshold_bytes_per_flop: None,
            arch,
            align: DEFAULT_ALIGN,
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

    /// Enables or disables automatic AdamW (`m`, `v`) state reservation in Region 1.
    pub fn with_adamw_states(mut self, include: bool) -> Self {
        self.include_adamw_states = include;
        self
    }

    /// Sets the optional proactive cheap-rematerialization threshold (`bytes / FLOP`).
    pub fn with_cheap_remat_threshold(mut self, threshold: Option<f64>) -> Self {
        self.remat_cheap_threshold_bytes_per_flop = threshold;
        self
    }

    /// Sets buffer alignment in bytes.
    pub fn with_align(mut self, align: usize) -> Self {
        self.align = align;
        self
    }
}

/// Exact compiled 3-region VRAM, packing, kernel, and rematerialization statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedTrainingStats {
    /// Aligned parameter storage bytes in Region 1.
    pub weights_bytes: usize,
    /// Aligned F32 weight gradient / accumulator bytes in Region 1.
    pub grad_acc_bytes: usize,
    /// Aligned optimizer state bytes in Region 1 (`extra_optimizer_bytes + AdamW m,v`).
    pub optimizer_bytes: usize,
    /// Aligned byte stride per saved activation microbatch slot in Region 2.
    pub slot_stride_bytes: usize,
    /// Number of saved activation slots in Region 2.
    pub num_slots: usize,
    /// Total Region 2 size (`slot_stride_bytes * num_slots`).
    pub saved_total_bytes: usize,
    /// Packed transient scratchpad bytes for `forward_with_saved`.
    pub transient_fwd_bytes: usize,
    /// Packed transient scratchpad bytes for `backward_input` (`dX`).
    pub transient_dx_bytes: usize,
    /// Packed transient scratchpad bytes for `backward_weight` (`dW`).
    pub transient_dw_bytes: usize,
    /// Region 3 size (`max(fwd, dX, dW)` transient bytes).
    pub transient_peak_bytes: usize,
    /// Total VRAM without transient interval packing (`weights + grad_acc + optimizer + saved + max_naive_transient`).
    pub naive_total_bytes: usize,
    /// Exact total allocated VRAM across all 3 regions.
    pub total_vram_bytes: usize,
    /// Number of trainable parameters using verified zero-copy in-place gradient accumulation.
    pub inplace_grad_acc_count: usize,
    /// Number of saved activations discarded & recomputed by rematerialization.
    pub remat_decisions_count: usize,
    /// Total estimated recomputation FLOPs added to backward passes.
    pub recompute_flops: f64,
    /// Total estimated FLOPs of the forward pass.
    pub forward_flops: f64,
    /// Number of fused GPU kernels in `forward_with_saved`.
    pub fwd_kernels: usize,
    /// Number of fused GPU kernels in `backward_input`.
    pub dx_kernels: usize,
    /// Number of fused GPU kernels in `backward_weight`.
    pub dw_kernels: usize,
}

#[derive(Debug, Clone)]
enum FeedBinding {
    Param(String),
    UserInput(String),
    SavedTensor(NodeId),
    BridgeGrad(NodeId),
    WeightGradAcc(String),
    SeedGrad,
}

struct CompiledCandidate {
    fwd_compiled: CompiledGraph,
    dx_compiled: CompiledGraph,
    dw_compiled: CompiledGraph,
    fwd_plan: FusedMemoryPlan,
    dx_plan: FusedMemoryPlan,
    dw_plan: FusedMemoryPlan,
    param_offsets: HashMap<String, (usize, usize)>,
    weight_grad_offsets: HashMap<String, (usize, usize)>,
    weights_only_bytes: usize,
    grad_acc_bytes: usize,
    optimizer_rel_offset: usize,
    optimizer_bytes: usize,
    region1_bytes: usize,
    slot_input_offsets: HashMap<String, (usize, usize)>,
    slot_saved_offsets: HashMap<NodeId, (usize, usize)>,
    slot_bridge_offsets: HashMap<NodeId, (usize, usize)>,
    slot_seed_offset: Option<(usize, usize)>,
    slot_stride_bytes: usize,
    transient_peak_bytes: usize,
    spec: ThreeRegionSpec,
    total_vram_bytes: usize,
}

/// Pre-planned, JIT-compiled static 3-region training step executable with zero allocations.
#[derive(Debug)]
pub struct PlannedTrainingStep {
    arena: ThreeRegionArena,
    stats: PlannedTrainingStats,
    remat: RematResult,
    fwd_compiled: CompiledGraph,
    dx_compiled: CompiledGraph,
    dw_compiled: CompiledGraph,
    fwd_plan: FusedMemoryPlan,
    dx_plan: FusedMemoryPlan,
    dw_plan: FusedMemoryPlan,
    orig_forward_outputs: Vec<NodeId>,
    param_offsets: HashMap<String, (usize, usize)>,
    weight_grad_offsets: HashMap<String, (usize, usize)>,
    weights_only_bytes: usize,
    grad_acc_bytes: usize,
    optimizer_rel_offset: usize,
    optimizer_bytes: usize,
    slot_input_offsets: HashMap<String, (usize, usize)>,
    slot_saved_offsets: HashMap<NodeId, (usize, usize)>,
    slot_bridge_offsets: HashMap<NodeId, (usize, usize)>,
    slot_seed_offset: Option<(usize, usize)>,
    fwd_feed_bindings: Vec<(NodeId, FeedBinding)>,
    dx_feed_bindings: Vec<(NodeId, FeedBinding)>,
    dw_feed_bindings: Vec<(NodeId, FeedBinding)>,
}

impl PlannedTrainingStep {
    /// Differentiates `forward`, runs budget-driven activation rematerialization, compiles and
    /// interval-packs all three GPU graphs, verifies the exact compiled VRAM total fits under
    /// `config.vram_budget_bytes`, and allocates a single upfront [`ThreeRegionArena`].
    pub fn compile(
        ctx: &DeviceContext,
        forward: &Graph,
        config: TrainingPlanConfig,
    ) -> Result<Self> {
        forward.validate()?;
        if config.align == 0 || !config.align.is_power_of_two() {
            return Err(CodegenError::InvalidConfig(format!(
                "invalid alignment {}: must be a non-zero power of two",
                config.align
            )));
        }
        if config.num_activation_slots == 0 {
            return Err(CodegenError::InvalidConfig(
                "num_activation_slots must be >= 1".into(),
            ));
        }

        // 1. Differentiate forward graph into decoupled dX / dW graphs.
        let base_autograd = differentiate(forward, &config.autograd)?;

        // 2. Compute persistent optimizer reservation (extra + optional AdamW m,v).
        let mut adamw_bytes = 0usize;
        if config.include_adamw_states {
            for wg in &base_autograd.weight_grads {
                let sz = wg.meta.checked_byte_size()?;
                let aligned = checked_align_up(sz, config.align).ok_or_else(|| {
                    CodegenError::InvalidConfig("AdamW state size alignment overflow".into())
                })?;
                adamw_bytes = adamw_bytes
                    .checked_add(aligned.saturating_mul(2))
                    .ok_or_else(|| CodegenError::InvalidConfig("AdamW state sum overflow".into()))?;
            }
        }
        let total_optimizer_bytes =
            checked_align_up(
                config
                    .extra_optimizer_bytes
                    .checked_add(adamw_bytes)
                    .ok_or_else(|| {
                        CodegenError::InvalidConfig("optimizer bytes sum overflow".into())
                    })?,
                config.align,
            )
            .ok_or_else(|| CodegenError::InvalidConfig("optimizer bytes alignment overflow".into()))?;

        // 3. IR-level budget-driven rematerialization.
        let remat_cfg = RematConfig::new(config.vram_budget_bytes)
            .with_num_slots(config.num_activation_slots)
            .with_extra_optimizer_bytes(total_optimizer_bytes)
            .with_align(config.align)
            .with_cheap_remat_threshold(config.remat_cheap_threshold_bytes_per_flop);
        let mut remat = rematerialize_to_budget(forward, &base_autograd, &remat_cfg)?;

        // 4. Compile & plan all 3 graphs.
        let mut compiled = compile_and_plan_candidate(
            ctx,
            forward,
            &remat.forward_with_saved,
            &remat.autograd,
            total_optimizer_bytes,
            &config,
        )?;

        // 5. Verify exact compiled VRAM fits under budget; if synthetic buffers pushed compiled
        //    transient slightly above the IR estimate, run additional remat steps until it fits.
        let mut active_saved: HashSet<NodeId> = remat
            .autograd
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

        while compiled.total_vram_bytes > config.vram_budget_bytes {
            let candidates = score_compiled_candidates(
                forward,
                &base_autograd,
                &remat.autograd,
                &active_saved,
                config.num_activation_slots,
                config.align,
            )?;

            let mut accepted = false;
            for (cand_id, saved_bytes_gain, marginal_flops, score) in candidates {
                let mut trial_saved = active_saved.clone();
                trial_saved.remove(&cand_id);
                let trial_ag =
                    rebuild_autograd_with_saved_set(forward, &base_autograd, &trial_saved)?;
                let trial_fwd = trial_ag.forward_with_saved_outputs(forward)?;
                let trial_compiled = compile_and_plan_candidate(
                    ctx,
                    forward,
                    &trial_fwd,
                    &trial_ag,
                    total_optimizer_bytes,
                    &config,
                )?;
                if trial_compiled.total_vram_bytes < compiled.total_vram_bytes {
                    active_saved = trial_saved;
                    let trial_vram = estimate_training_vram(
                        forward,
                        &trial_ag,
                        config.num_activation_slots,
                        total_optimizer_bytes,
                        config.align,
                    )?;
                    remat.forward_with_saved = trial_fwd;
                    remat.autograd = trial_ag;
                    remat.final_vram = trial_vram;
                    remat.total_recompute_flops += marginal_flops;
                    remat.decisions.push(RematDecision {
                        discarded_forward_id: cand_id,
                        saved_bytes_freed: saved_bytes_gain,
                        marginal_recompute_flops: marginal_flops,
                        score_bytes_per_flop: score,
                        peak_vram_after: trial_compiled.total_vram_bytes,
                    });
                    compiled = trial_compiled;
                    accepted = true;
                    break;
                }
            }

            if !accepted {
                let saved_total = compiled
                    .slot_stride_bytes
                    .saturating_mul(config.num_activation_slots);
                return Err(CodegenError::Ir(IrError::VramBudgetExceeded {
                    budget_bytes: config.vram_budget_bytes,
                    min_achievable_bytes: compiled.total_vram_bytes,
                    weights_bytes: compiled.region1_bytes,
                    saved_bytes: saved_total,
                    transient_bytes: compiled.transient_peak_bytes,
                }));
            }
        }

        // 6. Allocate a SINGLE upfront 3-region VRAM arena.
        let arena = ThreeRegionArena::new(ctx, compiled.spec)?;

        // 7. Precompute deterministic feed bindings for fast zero-allocation execution.
        let fwd_feed_bindings = build_forward_feed_bindings(&remat.forward_with_saved);
        let dx_feed_bindings = build_backward_feed_bindings(
            &remat.autograd.backward_input,
            remat.autograd.seed_input_name.as_deref(),
            &compiled.slot_input_offsets,
        )?;
        let dw_feed_bindings = build_backward_feed_bindings(
            &remat.autograd.backward_weight,
            remat.autograd.seed_input_name.as_deref(),
            &compiled.slot_input_offsets,
        )?;

        let saved_total_bytes = compiled
            .slot_stride_bytes
            .saturating_mul(config.num_activation_slots);
        let max_naive_transient = compiled
            .fwd_plan
            .naive_bytes
            .max(compiled.dx_plan.naive_bytes)
            .max(compiled.dw_plan.naive_bytes);
        let naive_total_bytes = compiled
            .region1_bytes
            .saturating_add(saved_total_bytes)
            .saturating_add(max_naive_transient);

        let stats = PlannedTrainingStats {
            weights_bytes: compiled.weights_only_bytes,
            grad_acc_bytes: compiled.grad_acc_bytes,
            optimizer_bytes: compiled.optimizer_bytes,
            slot_stride_bytes: compiled.slot_stride_bytes,
            num_slots: config.num_activation_slots,
            saved_total_bytes,
            transient_fwd_bytes: compiled.fwd_plan.transient_bytes,
            transient_dx_bytes: compiled.dx_plan.transient_bytes,
            transient_dw_bytes: compiled.dw_plan.transient_bytes,
            transient_peak_bytes: compiled.transient_peak_bytes,
            naive_total_bytes,
            total_vram_bytes: compiled.total_vram_bytes,
            inplace_grad_acc_count: compiled.dw_plan.active_inplace_aliases.len(),
            remat_decisions_count: remat.decisions.len(),
            recompute_flops: remat.total_recompute_flops,
            forward_flops: remat.forward_flops,
            fwd_kernels: compiled.fwd_compiled.plan().num_kernels(),
            dx_kernels: compiled.dx_compiled.plan().num_kernels(),
            dw_kernels: compiled.dw_compiled.plan().num_kernels(),
        };

        Ok(Self {
            arena,
            stats,
            remat,
            fwd_compiled: compiled.fwd_compiled,
            dx_compiled: compiled.dx_compiled,
            dw_compiled: compiled.dw_compiled,
            fwd_plan: compiled.fwd_plan,
            dx_plan: compiled.dx_plan,
            dw_plan: compiled.dw_plan,
            orig_forward_outputs: forward.outputs().to_vec(),
            param_offsets: compiled.param_offsets,
            weight_grad_offsets: compiled.weight_grad_offsets,
            weights_only_bytes: compiled.weights_only_bytes,
            grad_acc_bytes: compiled.grad_acc_bytes,
            optimizer_rel_offset: compiled.optimizer_rel_offset,
            optimizer_bytes: compiled.optimizer_bytes,
            slot_input_offsets: compiled.slot_input_offsets,
            slot_saved_offsets: compiled.slot_saved_offsets,
            slot_bridge_offsets: compiled.slot_bridge_offsets,
            slot_seed_offset: compiled.slot_seed_offset,
            fwd_feed_bindings,
            dx_feed_bindings,
            dw_feed_bindings,
        })
    }

    /// Underlying single upfront [`ThreeRegionArena`].
    #[inline]
    pub fn arena(&self) -> &ThreeRegionArena {
        &self.arena
    }

    /// Exact compiled 3-region VRAM and rematerialization statistics.
    #[inline]
    pub fn stats(&self) -> &PlannedTrainingStats {
        &self.stats
    }

    /// Final (possibly rematerialized) decoupled [`AutogradGraphs`].
    #[inline]
    pub fn autograd(&self) -> &AutogradGraphs {
        &self.remat.autograd
    }

    /// Full [`RematResult`] including initial/final VRAM breakdowns and remat decisions.
    #[inline]
    pub fn remat_result(&self) -> &RematResult {
        &self.remat
    }

    /// Compiled forward graph (with surviving saved activations exported).
    #[inline]
    pub fn forward_graph(&self) -> &CompiledGraph {
        &self.fwd_compiled
    }

    /// Compiled activation-gradient (`dX`) graph.
    #[inline]
    pub fn backward_input_graph(&self) -> &CompiledGraph {
        &self.dx_compiled
    }

    /// Compiled parameter-gradient (`dW`) graph.
    #[inline]
    pub fn backward_weight_graph(&self) -> &CompiledGraph {
        &self.dw_compiled
    }

    /// Static [`BufferSlice`] for model parameter `name` inside Region 1 (`Weights & Optimizer`).
    pub fn param_slice(&self, name: &str) -> Option<BufferSlice> {
        let &(rel_offset, len) = self.param_offsets.get(name)?;
        self.arena.layout().weight_subslice(rel_offset, len).ok()
    }

    /// Static [`BufferSlice`] for F32 weight gradient / accumulator of parameter `name` inside
    /// Region 1 (`Weights & Optimizer`).
    pub fn weight_grad_slice(&self, name: &str) -> Option<BufferSlice> {
        let &(rel_offset, len) = self.weight_grad_offsets.get(name)?;
        self.arena.layout().weight_subslice(rel_offset, len).ok()
    }

    /// Static [`BufferSlice`] covering the reserved optimizer state sub-region inside Region 1.
    pub fn optimizer_region(&self) -> BufferSlice {
        self.arena
            .layout()
            .weight_subslice(self.optimizer_rel_offset, self.optimizer_bytes)
            .expect("validated optimizer region must be within weights_region")
    }

    /// Static [`BufferSlice`] for saved forward input `name` inside activation slot `slot_idx`.
    pub fn slot_input_slice(&self, slot_idx: usize, name: &str) -> Result<Option<BufferSlice>> {
        let _ = self.arena.slot(slot_idx)?;
        match self.slot_input_offsets.get(name) {
            Some(&(rel_offset, len)) => {
                Ok(Some(self.arena.layout().slot_subslice(slot_idx, rel_offset, len)?))
            }
            None => Ok(None),
        }
    }

    /// Static [`BufferSlice`] for saved intermediate `fwd_id` inside activation slot `slot_idx`.
    pub fn slot_saved_slice(&self, slot_idx: usize, fwd_id: NodeId) -> Result<Option<BufferSlice>> {
        let _ = self.arena.slot(slot_idx)?;
        match self.slot_saved_offsets.get(&fwd_id) {
            Some(&(rel_offset, len)) => {
                Ok(Some(self.arena.layout().slot_subslice(slot_idx, rel_offset, len)?))
            }
            None => Ok(None),
        }
    }

    /// Static [`BufferSlice`] for Zero-Bubble bridge gradient `fwd_id` inside activation slot `slot_idx`.
    pub fn slot_bridge_slice(
        &self,
        slot_idx: usize,
        fwd_id: NodeId,
    ) -> Result<Option<BufferSlice>> {
        let _ = self.arena.slot(slot_idx)?;
        match self.slot_bridge_offsets.get(&fwd_id) {
            Some(&(rel_offset, len)) => {
                Ok(Some(self.arena.layout().slot_subslice(slot_idx, rel_offset, len)?))
            }
            None => Ok(None),
        }
    }

    /// Static [`BufferSlice`] for the per-slot external seed gradient (`SeedGrad::Input`) inside
    /// activation slot `slot_idx`, or `None` when `SeedGrad::Ones` was configured.
    pub fn slot_seed_slice(&self, slot_idx: usize) -> Result<Option<BufferSlice>> {
        let _ = self.arena.slot(slot_idx)?;
        match self.slot_seed_offset {
            Some((rel_offset, len)) => {
                Ok(Some(self.arena.layout().slot_subslice(slot_idx, rel_offset, len)?))
            }
            None => Ok(None),
        }
    }

    /// Safely uploads host `bytes` for the external seed gradient (`SeedGrad::Input`) directly
    /// into activation slot `slot_idx` and returns its [`BufferSlice`] (synchronizing `stream`
    /// before returning).
    pub fn upload_seed_grad_to_slot(
        &self,
        slot_idx: usize,
        bytes: &[u8],
        stream: &GpuStream,
    ) -> Result<BufferSlice> {
        let slice = self.slot_seed_slice(slot_idx)?.ok_or_else(|| {
            CodegenError::InvalidLaunch(
                "PlannedTrainingStep does not have a SeedGrad::Input slot buffer".into(),
            )
        })?;
        if bytes.len() != slice.len {
            return Err(CodegenError::InvalidLaunch(format!(
                "slot seed_grad byte length mismatch: expected {}, got {}",
                slice.len,
                bytes.len()
            )));
        }
        // SAFETY: `stream.synchronize()` completes the DMA transfer before `bytes` borrow ends.
        unsafe {
            self.arena.arena().copy_htod_async(slice, bytes, stream)?;
        }
        stream.synchronize()?;
        Ok(slice)
    }

    /// Asynchronously zeros all F32 weight gradient / accumulator buffers in Region 1 on `stream`.
    pub fn zero_weight_grads(&self, stream: &GpuStream) -> Result<()> {
        if self.grad_acc_bytes == 0 {
            return Ok(());
        }
        let slice = self
            .arena
            .layout()
            .weight_subslice(self.weights_only_bytes, self.grad_acc_bytes)?;
        self.arena.arena().memset_zero_async(slice, stream)?;
        Ok(())
    }

    /// Safely uploads host `bytes` into parameter `name` in Region 1 (synchronizing `stream`
    /// before returning so `bytes` does not need to outlive this call).
    pub fn upload_parameter(&self, name: &str, bytes: &[u8], stream: &GpuStream) -> Result<()> {
        let slice = self.param_slice(name).ok_or_else(|| {
            CodegenError::InvalidLaunch(format!("unknown parameter '{name}' in PlannedTrainingStep"))
        })?;
        if bytes.len() != slice.len {
            return Err(CodegenError::InvalidLaunch(format!(
                "parameter '{name}' byte length mismatch: expected {}, got {}",
                slice.len,
                bytes.len()
            )));
        }
        // SAFETY: `stream.synchronize()` completes the DMA transfer before `bytes` borrow ends.
        unsafe {
            self.arena.arena().copy_htod_async(slice, bytes, stream)?;
        }
        stream.synchronize()?;
        Ok(())
    }

    /// Returns all parameter names stored in Region 1 in deterministic sorted order.
    pub fn param_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.param_offsets.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    /// Downloads raw host bytes for parameter `name` from Region 1, synchronizing `stream` before
    /// returning.
    pub fn download_parameter(&self, name: &str, stream: &GpuStream) -> Result<Vec<u8>> {
        let slice = self.param_slice(name).ok_or_else(|| {
            CodegenError::InvalidLaunch(format!("unknown parameter '{name}' in PlannedTrainingStep"))
        })?;
        let mut out = vec![0u8; slice.len];
        // SAFETY: `stream.synchronize()` completes the DMA transfer before `out` is returned.
        unsafe {
            self.arena.arena().copy_dtoh_async(&mut out, slice, stream)?;
        }
        stream.synchronize()?;
        Ok(out)
    }

    /// Atomically saves all Region 1 parameters of this [`PlannedTrainingStep`] to `path`
    /// with a versioned header and CRC32 integrity checksum.
    pub fn save_parameters(&self, path: impl AsRef<Path>, stream: &GpuStream) -> Result<()> {
        const MAGIC: [u8; 8] = *b"XLA1080P";
        const VERSION: u32 = 1;

        let target = path.as_ref();
        if let Some(parent) = target.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let names = self.param_names();
        let num_params = u32::try_from(names.len())
            .map_err(|_| CodegenError::Checkpoint("parameter count exceeds u32::MAX".into()))?;

        let mut body = Vec::new();
        for name in names {
            let bytes = self.download_parameter(name, stream)?;
            let name_bytes = name.as_bytes();
            let name_len = u16::try_from(name_bytes.len()).map_err(|_| {
                CodegenError::Checkpoint(format!("parameter name '{name}' exceeds 65535 bytes"))
            })?;
            body.extend_from_slice(&name_len.to_le_bytes());
            body.extend_from_slice(name_bytes);
            body.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            body.extend_from_slice(&bytes);
        }
        let body_crc = crc32(&body);

        let tmp_path = atomic_temp_path(target);
        let res = (|| -> Result<()> {
            let file = File::create(&tmp_path)?;
            let mut w = BufWriter::new(file);
            w.write_all(&MAGIC)?;
            w.write_all(&VERSION.to_le_bytes())?;
            w.write_all(&num_params.to_le_bytes())?;
            w.write_all(&body_crc.to_le_bytes())?;
            w.write_all(&body)?;
            w.flush()?;
            w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
            Ok(())
        })();

        match res {
            Ok(()) => {
                if let Err(e) = fs::rename(&tmp_path, target) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(CodegenError::Io(e));
                }
                Ok(())
            }
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                Err(err)
            }
        }
    }

    /// Verifies and loads all Region 1 parameters of this [`PlannedTrainingStep`] from `path`,
    /// validating magic, version, CRC32, and exact parameter set/sizes before mutating GPU VRAM.
    pub fn load_parameters(&self, path: impl AsRef<Path>, stream: &GpuStream) -> Result<()> {
        const MAGIC: [u8; 8] = *b"XLA1080P";
        const VERSION: u32 = 1;

        let mut file = File::open(path.as_ref())?;
        let mut raw = Vec::new();
        file.read_to_end(&mut raw)?;
        if raw.len() < 20 {
            return Err(CodegenError::Checkpoint(format!(
                "parameter checkpoint truncated: expected >= 20 bytes, got {}",
                raw.len()
            )));
        }
        if raw[0..8] != MAGIC {
            return Err(CodegenError::Checkpoint(format!(
                "invalid parameter checkpoint magic: expected {:?}, got {:?}",
                MAGIC,
                &raw[0..8]
            )));
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != VERSION {
            return Err(CodegenError::Checkpoint(format!(
                "unsupported parameter checkpoint version {version} (expected {VERSION})"
            )));
        }
        let num_params = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let expected_crc = u32::from_le_bytes(raw[16..20].try_into().unwrap());
        let body = &raw[20..];
        let actual_crc = crc32(body);
        if actual_crc != expected_crc {
            return Err(CodegenError::Checkpoint(format!(
                "parameter checkpoint CRC32 mismatch: expected 0x{expected_crc:08X}, got 0x{actual_crc:08X}"
            )));
        }

        let mut pos = 0usize;
        let mut parsed: Vec<(String, &[u8])> = Vec::with_capacity(num_params);
        let mut seen: HashSet<String> = HashSet::with_capacity(num_params);
        for _ in 0..num_params {
            if pos + 2 > body.len() {
                return Err(CodegenError::Checkpoint(
                    "truncated parameter name length".into(),
                ));
            }
            let name_len = u16::from_le_bytes(body[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            if pos + name_len + 8 > body.len() {
                return Err(CodegenError::Checkpoint(
                    "truncated parameter entry header".into(),
                ));
            }
            let name = std::str::from_utf8(&body[pos..pos + name_len])
                .map_err(|e| CodegenError::Checkpoint(format!("invalid UTF-8 param name: {e}")))?
                .to_string();
            pos += name_len;
            let byte_len =
                u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap()) as usize;
            pos += 8;
            if pos + byte_len > body.len() {
                return Err(CodegenError::Checkpoint(format!(
                    "truncated payload for parameter '{name}'"
                )));
            }
            let payload = &body[pos..pos + byte_len];
            pos += byte_len;

            if !seen.insert(name.clone()) {
                return Err(CodegenError::Checkpoint(format!(
                    "duplicate parameter '{name}' in checkpoint"
                )));
            }
            let slice = self.param_slice(&name).ok_or_else(|| {
                CodegenError::Checkpoint(format!(
                    "unexpected parameter '{name}' not present in PlannedTrainingStep"
                ))
            })?;
            if payload.len() != slice.len {
                return Err(CodegenError::Checkpoint(format!(
                    "parameter '{name}' size mismatch: checkpoint has {}, step expects {}",
                    payload.len(),
                    slice.len
                )));
            }
            parsed.push((name, payload));
        }
        if pos != body.len() {
            return Err(CodegenError::Checkpoint(
                "trailing bytes in parameter checkpoint".into(),
            ));
        }
        if seen.len() != self.param_offsets.len() {
            return Err(CodegenError::Checkpoint(format!(
                "parameter count mismatch: checkpoint has {}, step expects {}",
                seen.len(),
                self.param_offsets.len()
            )));
        }

        // All checks passed — upload every parameter to Region 1
        for (name, payload) in parsed {
            self.upload_parameter(&name, payload, stream)?;
        }
        Ok(())
    }

    /// Safely uploads host `bytes` for saved forward input `name` directly into activation slot
    /// `slot_idx` and returns its [`BufferSlice`] (synchronizing `stream` before returning).
    pub fn upload_input_to_slot(
        &self,
        slot_idx: usize,
        name: &str,
        bytes: &[u8],
        stream: &GpuStream,
    ) -> Result<BufferSlice> {
        let slice = self.slot_input_slice(slot_idx, name)?.ok_or_else(|| {
            CodegenError::InvalidLaunch(format!(
                "input '{name}' is not stored in activation slots (not referenced by backward graphs)"
            ))
        })?;
        if bytes.len() != slice.len {
            return Err(CodegenError::InvalidLaunch(format!(
                "slot input '{name}' byte length mismatch: expected {}, got {}",
                slice.len,
                bytes.len()
            )));
        }
        // SAFETY: `stream.synchronize()` completes the DMA transfer before `bytes` borrow ends.
        unsafe {
            self.arena.arena().copy_htod_async(slice, bytes, stream)?;
        }
        stream.synchronize()?;
        Ok(slice)
    }

    /// Executes the compiled forward graph for microbatch slot `slot_idx` with zero allocations.
    ///
    /// - Copies any `inputs` needed by backward into `slot(slot_idx)` unless `src == dst`.
    /// - Routes surviving saved activations directly into `slot(slot_idx)`.
    /// - Returns [`BufferSlice`]s corresponding to the original `forward.outputs()` in order.
    pub fn run_forward(
        &self,
        stream: &GpuStream,
        slot_idx: usize,
        inputs: &HashMap<String, BufferSlice>,
    ) -> Result<Vec<BufferSlice>> {
        let _ = self.arena.slot(slot_idx)?;

        let mut feeds = HashMap::with_capacity(self.fwd_feed_bindings.len());
        for (node_id, binding) in &self.fwd_feed_bindings {
            let slice = match binding {
                FeedBinding::Param(name) => self.param_slice(name).ok_or_else(|| {
                    CodegenError::InvalidLaunch(format!("missing parameter '{name}'"))
                })?,
                FeedBinding::UserInput(name) => {
                    let src = inputs.get(name).copied().ok_or_else(|| {
                        CodegenError::InvalidLaunch(format!(
                            "missing forward input '{name}' for {node_id}"
                        ))
                    })?;
                    if let Some(dst) = self.slot_input_slice(slot_idx, name)? {
                        if src != dst {
                            self.arena.arena().copy_dtod_async(dst, src, stream)?;
                        }
                        dst
                    } else {
                        src
                    }
                }
                _ => unreachable!("forward graph only binds Param and UserInput"),
            };
            feeds.insert(*node_id, slice);
        }

        let mut ext_targets = HashMap::with_capacity(self.slot_saved_offsets.len());
        for (&fwd_id, &(rel_offset, len)) in &self.slot_saved_offsets {
            let dst = self.arena.layout().slot_subslice(slot_idx, rel_offset, len)?;
            ext_targets.insert(fwd_id, dst);
        }

        let all = self.fwd_compiled.execute_planned(
            self.arena.arena(),
            self.arena.transient_region(),
            &self.fwd_plan,
            stream,
            &feeds,
            &ext_targets,
        )?;

        self.orig_forward_outputs
            .iter()
            .map(|id| {
                all.get(id).copied().ok_or_else(|| {
                    CodegenError::InvalidLaunch(format!("missing forward output buffer for {id}"))
                })
            })
            .collect()
    }

    /// Executes the compiled activation-gradient (`dX`) graph for microbatch slot `slot_idx`.
    ///
    /// Reads saved inputs/activations from `slot(slot_idx)` and weights from Region 1, routes
    /// Zero-Bubble bridge gradients directly into `slot(slot_idx)`, and returns `dX` slices
    /// matching `self.autograd().input_grads` order.
    pub fn run_backward_input(
        &self,
        stream: &GpuStream,
        slot_idx: usize,
        seed_grad: Option<BufferSlice>,
    ) -> Result<Vec<BufferSlice>> {
        let _ = self.arena.slot(slot_idx)?;
        let feeds = self.resolve_backward_feeds(&self.dx_feed_bindings, slot_idx, seed_grad)?;

        let mut ext_targets = HashMap::with_capacity(self.remat.autograd.bridge_grads.len());
        for bg in &self.remat.autograd.bridge_grads {
            let dst = self
                .slot_bridge_slice(slot_idx, bg.forward_node_id)?
                .ok_or_else(|| {
                    CodegenError::InvalidLaunch(format!(
                        "missing slot allocation for bridge grad {}",
                        bg.forward_node_id
                    ))
                })?;
            ext_targets.insert(bg.dx_output_id, dst);
        }

        let all = self.dx_compiled.execute_planned(
            self.arena.arena(),
            self.arena.transient_region(),
            &self.dx_plan,
            stream,
            &feeds,
            &ext_targets,
        )?;

        self.remat
            .autograd
            .input_grads
            .iter()
            .map(|ig| {
                all.get(&ig.backward_output_id).copied().ok_or_else(|| {
                    CodegenError::InvalidLaunch(format!(
                        "missing dX output buffer for '{}' ({})",
                        ig.target_name, ig.backward_output_id
                    ))
                })
            })
            .collect()
    }

    /// Executes the compiled parameter-gradient (`dW`) graph for microbatch slot `slot_idx`.
    ///
    /// Reads saved activations and bridge gradients from `slot(slot_idx)` and weights /
    /// `grad_acc` from Region 1, writes or accumulates `dW` directly / in-place into Region 1,
    /// and returns `dW` slices matching `self.autograd().weight_grads` order.
    pub fn run_backward_weight(
        &self,
        stream: &GpuStream,
        slot_idx: usize,
        seed_grad: Option<BufferSlice>,
    ) -> Result<Vec<BufferSlice>> {
        let _ = self.arena.slot(slot_idx)?;
        let feeds = self.resolve_backward_feeds(&self.dw_feed_bindings, slot_idx, seed_grad)?;

        let mut ext_targets = HashMap::with_capacity(self.remat.autograd.weight_grads.len());
        for wg in &self.remat.autograd.weight_grads {
            let dst = self.weight_grad_slice(&wg.target_name).ok_or_else(|| {
                CodegenError::InvalidLaunch(format!(
                    "missing weight_grad allocation for parameter '{}'",
                    wg.target_name
                ))
            })?;
            ext_targets.insert(wg.backward_output_id, dst);
        }

        let all = self.dw_compiled.execute_planned(
            self.arena.arena(),
            self.arena.transient_region(),
            &self.dw_plan,
            stream,
            &feeds,
            &ext_targets,
        )?;

        self.remat
            .autograd
            .weight_grads
            .iter()
            .map(|wg| {
                all.get(&wg.backward_output_id).copied().ok_or_else(|| {
                    CodegenError::InvalidLaunch(format!(
                        "missing dW output buffer for '{}' ({})",
                        wg.target_name, wg.backward_output_id
                    ))
                })
            })
            .collect()
    }

    fn resolve_backward_feeds(
        &self,
        bindings: &[(NodeId, FeedBinding)],
        slot_idx: usize,
        seed_grad: Option<BufferSlice>,
    ) -> Result<HashMap<NodeId, BufferSlice>> {
        let mut feeds = HashMap::with_capacity(bindings.len());
        for (node_id, binding) in bindings {
            let slice = match binding {
                FeedBinding::Param(name) => self.param_slice(name).ok_or_else(|| {
                    CodegenError::InvalidLaunch(format!("missing parameter '{name}'"))
                })?,
                FeedBinding::UserInput(name) => {
                    self.slot_input_slice(slot_idx, name)?.ok_or_else(|| {
                        CodegenError::InvalidLaunch(format!(
                            "missing slot input '{name}' in slot {slot_idx}"
                        ))
                    })?
                }
                FeedBinding::SavedTensor(fwd_id) => {
                    self.slot_saved_slice(slot_idx, *fwd_id)?.ok_or_else(|| {
                        CodegenError::InvalidLaunch(format!(
                            "missing saved tensor {fwd_id} in slot {slot_idx}"
                        ))
                    })?
                }
                FeedBinding::BridgeGrad(fwd_id) => {
                    self.slot_bridge_slice(slot_idx, *fwd_id)?.ok_or_else(|| {
                        CodegenError::InvalidLaunch(format!(
                            "missing bridge grad {fwd_id} in slot {slot_idx}"
                        ))
                    })?
                }
                FeedBinding::WeightGradAcc(pname) => {
                    self.weight_grad_slice(pname).ok_or_else(|| {
                        CodegenError::InvalidLaunch(format!(
                            "missing weight grad accumulator for '{pname}'"
                        ))
                    })?
                }
                FeedBinding::SeedGrad => match seed_grad {
                    Some(slice) => slice,
                    None => self.slot_seed_slice(slot_idx)?.ok_or_else(|| {
                        CodegenError::InvalidLaunch(
                            "backward graph requires external seed_grad BufferSlice".into(),
                        )
                    })?,
                },
            };
            feeds.insert(*node_id, slice);
        }
        Ok(feeds)
    }
}

fn compile_and_plan_candidate(
    ctx: &DeviceContext,
    forward: &Graph,
    fwd_with_saved: &Graph,
    autograd: &AutogradGraphs,
    optimizer_bytes: usize,
    config: &TrainingPlanConfig,
) -> Result<CompiledCandidate> {
    let align = config.align;

    // Region 1 layout: parameters, then weight grad accumulators, then optimizer state.
    let mut w_cursor = 0usize;
    let mut param_offsets = HashMap::new();
    for pid in forward.parameters() {
        if let Op::Parameter { name, .. } = &forward.node(pid).op {
            let bytes = forward.meta(pid).checked_byte_size()?;
            let aligned = checked_align_up(bytes, align)
                .ok_or_else(|| CodegenError::InvalidConfig("parameter alignment overflow".into()))?;
            param_offsets.insert(name.clone(), (w_cursor, bytes));
            w_cursor = w_cursor
                .checked_add(aligned)
                .ok_or_else(|| CodegenError::InvalidConfig("weights region size overflow".into()))?;
        }
    }
    let weights_only_bytes = w_cursor;

    let mut weight_grad_offsets = HashMap::new();
    for wg in &autograd.weight_grads {
        let bytes = wg.meta.checked_byte_size()?;
        let aligned = checked_align_up(bytes, align)
            .ok_or_else(|| CodegenError::InvalidConfig("weight_grad alignment overflow".into()))?;
        weight_grad_offsets.insert(wg.target_name.clone(), (w_cursor, bytes));
        w_cursor = w_cursor
            .checked_add(aligned)
            .ok_or_else(|| CodegenError::InvalidConfig("grad_acc region size overflow".into()))?;
    }
    let grad_acc_bytes = w_cursor - weights_only_bytes;
    let optimizer_rel_offset = w_cursor;
    w_cursor = w_cursor
        .checked_add(optimizer_bytes)
        .ok_or_else(|| CodegenError::InvalidConfig("optimizer region size overflow".into()))?;
    let region1_bytes = w_cursor;

    // Region 2 per-slot layout: ALL forward inputs, saved intermediates, bridge grads, optional seed grad.
    let mut s_cursor = 0usize;
    let mut slot_input_offsets = HashMap::new();
    for inp_id in forward.inputs() {
        if let Op::Input { name } = &forward.node(inp_id).op {
            let bytes = forward.meta(inp_id).checked_byte_size()?;
            let aligned = checked_align_up(bytes, align)
                .ok_or_else(|| CodegenError::InvalidConfig("slot input alignment overflow".into()))?;
            slot_input_offsets.insert(name.clone(), (s_cursor, bytes));
            s_cursor = s_cursor
                .checked_add(aligned)
                .ok_or_else(|| CodegenError::InvalidConfig("slot size overflow".into()))?;
        }
    }

    let mut slot_saved_offsets = HashMap::new();
    for spec in &autograd.saved_tensors {
        let bytes = spec.meta.checked_byte_size()?;
        let aligned = checked_align_up(bytes, align)
            .ok_or_else(|| CodegenError::InvalidConfig("saved tensor alignment overflow".into()))?;
        slot_saved_offsets.insert(spec.forward_id, (s_cursor, bytes));
        s_cursor = s_cursor
            .checked_add(aligned)
            .ok_or_else(|| CodegenError::InvalidConfig("slot size overflow".into()))?;
    }

    let mut slot_bridge_offsets = HashMap::new();
    let mut bridge_by_dx_out: HashMap<NodeId, (usize, usize)> = HashMap::new();
    for bg in &autograd.bridge_grads {
        let entry = if let Some(&existing) = bridge_by_dx_out.get(&bg.dx_output_id) {
            existing
        } else {
            let bytes = bg.meta.checked_byte_size()?;
            let aligned = checked_align_up(bytes, align).ok_or_else(|| {
                CodegenError::InvalidConfig("bridge grad alignment overflow".into())
            })?;
            let alloc = (s_cursor, bytes);
            s_cursor = s_cursor
                .checked_add(aligned)
                .ok_or_else(|| CodegenError::InvalidConfig("slot size overflow".into()))?;
            bridge_by_dx_out.insert(bg.dx_output_id, alloc);
            alloc
        };
        slot_bridge_offsets.insert(bg.forward_node_id, entry);
    }

    let mut slot_seed_offset = None;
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
            let aligned = checked_align_up(bytes, align).ok_or_else(|| {
                CodegenError::InvalidConfig("slot seed_grad alignment overflow".into())
            })?;
            slot_seed_offset = Some((s_cursor, bytes));
            s_cursor = s_cursor
                .checked_add(aligned)
                .ok_or_else(|| CodegenError::InvalidConfig("slot size overflow".into()))?;
        }
    }
    let slot_stride_bytes = s_cursor;

    // Compile all 3 fused graphs and compute their static interval-packed memory plans.
    let fwd_compiled = CompiledGraph::compile(ctx, fwd_with_saved, config.arch)?;
    let dx_compiled = CompiledGraph::compile(ctx, &autograd.backward_input, config.arch)?;
    let dw_compiled = CompiledGraph::compile(ctx, &autograd.backward_weight, config.arch)?;

    let fwd_ext: HashSet<NodeId> = slot_saved_offsets.keys().copied().collect();
    let fwd_plan = fwd_compiled.plan_memory_with_options(&FusedMemoryPlanOptions {
        align,
        external_outputs: fwd_ext,
        inplace_aliases: HashMap::new(),
    })?;

    let dx_ext: HashSet<NodeId> = autograd
        .bridge_grads
        .iter()
        .map(|b| b.dx_output_id)
        .collect();
    let dx_plan = dx_compiled.plan_memory_with_options(&FusedMemoryPlanOptions {
        align,
        external_outputs: dx_ext,
        inplace_aliases: HashMap::new(),
    })?;

    let mut dw_ext = HashSet::new();
    let mut dw_inplace = HashMap::new();
    for wg in &autograd.weight_grads {
        dw_ext.insert(wg.backward_output_id);
        if let Some(acc_id) = wg.acc_input_id {
            dw_inplace.insert(wg.backward_output_id, acc_id);
        }
    }
    let dw_plan = dw_compiled.plan_memory_with_options(&FusedMemoryPlanOptions {
        align,
        external_outputs: dw_ext,
        inplace_aliases: dw_inplace,
    })?;

    let transient_peak_bytes = fwd_plan
        .transient_bytes
        .max(dx_plan.transient_bytes)
        .max(dw_plan.transient_bytes);

    let spec = ThreeRegionSpec::new(
        region1_bytes,
        slot_stride_bytes,
        config.num_activation_slots,
        transient_peak_bytes,
    )
    .with_align(align);
    let total_vram_bytes = spec.total_bytes()?;

    Ok(CompiledCandidate {
        fwd_compiled,
        dx_compiled,
        dw_compiled,
        fwd_plan,
        dx_plan,
        dw_plan,
        param_offsets,
        weight_grad_offsets,
        weights_only_bytes,
        grad_acc_bytes,
        optimizer_rel_offset,
        optimizer_bytes,
        region1_bytes,
        slot_input_offsets,
        slot_saved_offsets,
        slot_bridge_offsets,
        slot_seed_offset,
        slot_stride_bytes,
        transient_peak_bytes,
        spec,
        total_vram_bytes,
    })
}

fn build_forward_feed_bindings(fwd: &Graph) -> Vec<(NodeId, FeedBinding)> {
    let mut out = Vec::new();
    for node in fwd.nodes() {
        match &node.op {
            Op::Parameter { name, .. } => out.push((node.id, FeedBinding::Param(name.clone()))),
            Op::Input { name } => out.push((node.id, FeedBinding::UserInput(name.clone()))),
            _ => {}
        }
    }
    out
}

fn build_backward_feed_bindings(
    bwd: &Graph,
    seed_input_name: Option<&str>,
    slot_input_offsets: &HashMap<String, (usize, usize)>,
) -> Result<Vec<(NodeId, FeedBinding)>> {
    let mut out = Vec::new();
    for node in bwd.nodes() {
        match &node.op {
            Op::Parameter { name, .. } => out.push((node.id, FeedBinding::Param(name.clone()))),
            Op::Input { name } => {
                let binding = if seed_input_name == Some(name.as_str()) {
                    FeedBinding::SeedGrad
                } else if let Some(rest) = name.strip_prefix("__saved_") {
                    let id = rest.parse::<usize>().map_err(|_| {
                        CodegenError::InvalidConfig(format!("invalid saved tensor name '{name}'"))
                    })?;
                    FeedBinding::SavedTensor(NodeId(id))
                } else if let Some(rest) = name.strip_prefix("__bridge_grad_") {
                    let id = rest.parse::<usize>().map_err(|_| {
                        CodegenError::InvalidConfig(format!("invalid bridge grad name '{name}'"))
                    })?;
                    FeedBinding::BridgeGrad(NodeId(id))
                } else if let Some(pname) = name.strip_prefix("grad_acc_") {
                    FeedBinding::WeightGradAcc(pname.to_string())
                } else if slot_input_offsets.contains_key(name) {
                    FeedBinding::UserInput(name.clone())
                } else {
                    return Err(CodegenError::InvalidConfig(format!(
                        "unrecognized backward input '{name}' ({})",
                        node.id
                    )));
                };
                out.push((node.id, binding));
            }
            _ => {}
        }
    }
    Ok(out)
}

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

fn score_compiled_candidates(
    forward: &Graph,
    original: &AutogradGraphs,
    current: &AutogradGraphs,
    active_saved: &HashSet<NodeId>,
    num_slots: usize,
    align: usize,
) -> Result<Vec<(NodeId, usize, f64, f64)>> {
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
        let aligned = checked_align_up(spec.meta.checked_byte_size()?, align)
            .ok_or_else(|| CodegenError::InvalidConfig("saved tensor size overflow".into()))?;
        let saved_bytes_gain = aligned.saturating_mul(num_slots);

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
        let score = (saved_bytes_gain as f64) / marginal_flops.max(1.0);
        out.push((fid, saved_bytes_gain, marginal_flops, score));
    }

    out.sort_by(|a, b| {
        b.3.total_cmp(&a.3)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    Ok(out)
}

#[inline]
fn checked_align_up(value: usize, align: usize) -> Option<usize> {
    debug_assert!(align > 0 && align.is_power_of_two());
    let mask = align - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xla_cpu_ref::{allclose_f32, compare_f32, CpuEvaluator, TensorData};
    use xla_ir::{DType, GemmEpilogue, GraphBuilder};

    fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(37).wrapping_add(seed * 101)) % 1009) as f32;
                (x / 504.0 - 1.0) * scale
            })
            .collect()
    }

    fn f32_as_bytes(s: &[f32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
    }

    fn download_f32(
        step: &PlannedTrainingStep,
        slice: BufferSlice,
        stream: &GpuStream,
    ) -> Vec<f32> {
        let mut bytes = vec![0u8; slice.len];
        unsafe {
            step.arena()
                .arena()
                .copy_dtoh_async(&mut bytes, slice, stream)
                .unwrap();
        }
        stream.synchronize().unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    /// Builds a 2-layer RMSNorm + SiLU MLP returning scalar loss.
    fn build_mlp_graph() -> (Graph, NodeId, NodeId, NodeId, NodeId) {
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![16, 32], DType::F32).unwrap();
        let w1 = b.parameter("w1", vec![32, 64], DType::F32, true).unwrap();
        let b1 = b.parameter("b1", vec![64], DType::F32, true).unwrap();
        let w2 = b.parameter("w2", vec![64, 32], DType::F32, true).unwrap();

        let x2 = b.mul(x, x).unwrap();
        let sum_x2 = b.sum(x2, vec![1], true).unwrap();
        let inv_d = b.constant(1.0 / 32.0);
        let mean_x2 = b.mul(sum_x2, inv_d).unwrap();
        let eps = b.constant(1e-5);
        let var_eps = b.add(mean_x2, eps).unwrap();
        let inv_rms = b.rsqrt(var_eps).unwrap();
        let xn = b.mul(x, inv_rms).unwrap();

        let h1 = b
            .gemm(xn, w1, false, false, GemmEpilogue::Bias { bias: b1 })
            .unwrap();
        let neg_h1 = b.neg(h1).unwrap();
        let exp_neg = b.exp(neg_h1).unwrap();
        let one = b.constant(1.0);
        let denom = b.add(one, exp_neg).unwrap();
        let sig = b.recip(denom).unwrap();
        let act = b.mul(h1, sig).unwrap();

        let h2 = b.gemm(act, w2, false, false, GemmEpilogue::None).unwrap();
        let loss = b.sum(h2, vec![0, 1], false).unwrap();
        let g = b.build(vec![loss]).unwrap();
        (g, x, w1, w2, loss)
    }

    #[test]
    fn planned_training_step_multislot_inplace_grad_acc_and_remat_match_cpu() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let stream = ctx.compute_stream();

        let (forward, x_id, w1_id, w2_id, loss_id) = build_mlp_graph();
        let b1_id = forward.node_by_name("b1").unwrap();

        let w1_vals = det_f32(32 * 64, 1, 0.25);
        let b1_vals = det_f32(64, 2, 0.1);
        let w2_vals = det_f32(64 * 32, 3, 0.25);

        let num_slots = 4usize;
        let x_batches: Vec<Vec<f32>> = (0..num_slots)
            .map(|s| det_f32(16 * 32, 10 + s, 0.8))
            .collect();

        // Compute exact CPU reference gradients accumulated across all 4 microbatches.
        let ref_ag = differentiate(
            &forward,
            &AutogradConfig::qlora(loss_id).with_accumulate_weight_grads(false),
        )
        .unwrap();
        let ref_fwd = ref_ag.forward_with_saved_outputs(&forward).unwrap();

        let mut expected_losses = Vec::new();
        let mut expected_dxs = Vec::new();
        let mut expected_dw_acc: HashMap<String, Vec<f32>> = HashMap::new();
        for wg in &ref_ag.weight_grads {
            expected_dw_acc.insert(wg.target_name.clone(), vec![0.0f32; wg.meta.numel()]);
        }

        for x_vals in &x_batches {
            let mut f_feeds = HashMap::new();
            f_feeds.insert(x_id, TensorData::from_f32(vec![16, 32], x_vals).unwrap());
            f_feeds.insert(w1_id, TensorData::from_f32(vec![32, 64], &w1_vals).unwrap());
            f_feeds.insert(b1_id, TensorData::from_f32(vec![64], &b1_vals).unwrap());
            f_feeds.insert(w2_id, TensorData::from_f32(vec![64, 32], &w2_vals).unwrap());
            let f_outs = CpuEvaluator::eval(&ref_fwd, &f_feeds).unwrap();
            expected_losses.push(f_outs[0].to_f32_vec());

            let mut saved_map: HashMap<String, TensorData> = HashMap::new();
            saved_map.insert("x".into(), TensorData::from_f32(vec![16, 32], x_vals).unwrap());
            saved_map.insert("w1".into(), TensorData::from_f32(vec![32, 64], &w1_vals).unwrap());
            saved_map.insert("b1".into(), TensorData::from_f32(vec![64], &b1_vals).unwrap());
            saved_map.insert("w2".into(), TensorData::from_f32(vec![64, 32], &w2_vals).unwrap());
            for (i, &out_id) in ref_fwd.outputs().iter().enumerate().skip(1) {
                saved_map.insert(format!("__saved_{}", out_id.0), f_outs[i].clone());
            }

            let mut dx_feeds = HashMap::new();
            for n in ref_ag.backward_input.nodes() {
                if let Op::Input { name } | Op::Parameter { name, .. } = &n.op {
                    dx_feeds.insert(n.id, saved_map[name].clone());
                }
            }
            let dx_outs = CpuEvaluator::eval(&ref_ag.backward_input, &dx_feeds).unwrap();
            expected_dxs.push(dx_outs[0].to_f32_vec());
            for bg in &ref_ag.bridge_grads {
                saved_map.insert(bg.bridge_name.clone(), dx_outs[bg.dx_output_idx].clone());
            }

            let mut dw_feeds = HashMap::new();
            for n in ref_ag.backward_weight.nodes() {
                if let Op::Input { name } | Op::Parameter { name, .. } = &n.op {
                    dw_feeds.insert(n.id, saved_map[name].clone());
                }
            }
            let dw_outs = CpuEvaluator::eval(&ref_ag.backward_weight, &dw_feeds).unwrap();
            for wg in &ref_ag.weight_grads {
                let acc = expected_dw_acc.get_mut(&wg.target_name).unwrap();
                for (a, v) in acc.iter_mut().zip(dw_outs[wg.output_idx].to_f32_vec()) {
                    *a += v;
                }
            }
        }

        // First compile with generous budget to inspect baseline VRAM, then re-compile with a
        // tighter budget forcing rematerialization AND verify exact AdamW + in-place grad_acc!
        let ag_cfg = AutogradConfig::qlora(loss_id).with_accumulate_weight_grads(true);
        let generous = TrainingPlanConfig::new(ag_cfg.clone(), 64 * 1024 * 1024, TargetArch::Sm61)
            .with_num_slots(num_slots)
            .with_adamw_states(true);
        let base_step = PlannedTrainingStep::compile(&ctx, &forward, generous).unwrap();
        let base_vram = base_step.stats().total_vram_bytes;
        assert_eq!(
            base_step.stats().inplace_grad_acc_count,
            base_step.autograd().weight_grads.len(),
            "all trainable params should accumulate gradients in-place"
        );
        assert!(base_step.stats().optimizer_bytes > 0);
        assert_eq!(base_step.optimizer_region().len, base_step.stats().optimizer_bytes);

        // Compile under tight budget forcing rematerialization!
        let tight_budget = base_vram - 4 * 4096;
        let tight = TrainingPlanConfig::new(ag_cfg.clone(), tight_budget, TargetArch::Sm61)
            .with_num_slots(num_slots)
            .with_adamw_states(true);
        let step = PlannedTrainingStep::compile(&ctx, &forward, tight).unwrap();
        assert!(step.stats().total_vram_bytes <= tight_budget);
        assert!(step.stats().remat_decisions_count >= 1);
        assert!(step.stats().total_vram_bytes <= step.stats().naive_total_bytes);

        let used_before = step.arena().arena().used();

        // Upload weights and zero grad accumulators
        step.upload_parameter("w1", f32_as_bytes(&w1_vals), stream)
            .unwrap();
        step.upload_parameter("b1", f32_as_bytes(&b1_vals), stream)
            .unwrap();
        step.upload_parameter("w2", f32_as_bytes(&w2_vals), stream)
            .unwrap();
        step.zero_weight_grads(stream).unwrap();

        // Run all 4 forwards into slots 0..4 BEFORE running any backward (proving strict
        // multi-slot isolation as required for 1F1B / Zero-Bubble pipeline scheduling!).
        for (slot_idx, x_vals) in x_batches.iter().enumerate() {
            let x_slice = step
                .upload_input_to_slot(slot_idx, "x", f32_as_bytes(x_vals), stream)
                .unwrap();
            let mut inputs = HashMap::new();
            inputs.insert("x".to_string(), x_slice);
            let outs = step.run_forward(stream, slot_idx, &inputs).unwrap();
            let loss_gpu = download_f32(&step, outs[0], stream);
            let stats = compare_f32(&loss_gpu, &expected_losses[slot_idx]);
            assert!(
                !stats.has_nan_or_inf_mismatch
                    && allclose_f32(&loss_gpu, &expected_losses[slot_idx], 1e-4, 1e-4),
                "slot {slot_idx} forward loss mismatch: {stats:?}"
            );
        }

        // Now run dX for all 4 slots, then dW for all 4 slots (Zero-Bubble split!).
        for (slot_idx, expected_dx) in expected_dxs.iter().enumerate() {
            let dx_slices = step.run_backward_input(stream, slot_idx, None).unwrap();
            let dx_gpu = download_f32(&step, dx_slices[0], stream);
            let stats = compare_f32(&dx_gpu, expected_dx);
            assert!(
                !stats.has_nan_or_inf_mismatch && allclose_f32(&dx_gpu, expected_dx, 1e-4, 1e-4),
                "slot {slot_idx} dX mismatch after remat: {stats:?}"
            );
        }
        for slot_idx in 0..num_slots {
            let _ = step.run_backward_weight(stream, slot_idx, None).unwrap();
        }

        // Verify accumulated weight gradients match CPU sum across all 4 microbatches!
        for wg in &step.autograd().weight_grads {
            let slice = step.weight_grad_slice(&wg.target_name).unwrap();
            let actual = download_f32(&step, slice, stream);
            let expected = &expected_dw_acc[&wg.target_name];
            let stats = compare_f32(&actual, expected);
            assert!(
                !stats.has_nan_or_inf_mismatch && allclose_f32(&actual, expected, 1e-4, 1e-4),
                "accumulated dW '{}' mismatch: {stats:?}",
                wg.target_name
            );
        }

        // Zero bump-allocator growth guarantee
        assert_eq!(step.arena().arena().used(), used_before);

        // Impossible budget returns VramBudgetExceeded cleanly
        let impossible = TrainingPlanConfig::new(ag_cfg, 1024, TargetArch::Sm61);
        let err = PlannedTrainingStep::compile(&ctx, &forward, impossible).unwrap_err();
        assert!(matches!(
            err,
            CodegenError::Ir(IrError::VramBudgetExceeded { .. })
        ));
    }

    #[test]
    fn planned_training_step_seed_input_uses_per_slot_seed_buffer() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let stream = ctx.compute_stream();

        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![8, 16], DType::F32).unwrap();
        let w = b.parameter("w", vec![16, 8], DType::F32, true).unwrap();
        let y = b.gemm(x, w, false, false, GemmEpilogue::None).unwrap();
        let g = b.build(vec![y]).unwrap();

        let ag_cfg = AutogradConfig::qlora(y)
            .with_seed_input("dy")
            .with_accumulate_weight_grads(true);
        let cfg = TrainingPlanConfig::new(ag_cfg, 16 * 1024 * 1024, TargetArch::Sm61)
            .with_num_slots(2);
        let step = PlannedTrainingStep::compile(&ctx, &g, cfg).unwrap();

        let w_vals = det_f32(16 * 8, 5, 0.5);
        let x_vals = det_f32(8 * 16, 7, 0.5);
        let dy_vals = det_f32(8 * 8, 9, 0.5);

        step.upload_parameter("w", f32_as_bytes(&w_vals), stream)
            .unwrap();
        step.zero_weight_grads(stream).unwrap();

        let x_slice = step
            .upload_input_to_slot(1, "x", f32_as_bytes(&x_vals), stream)
            .unwrap();
        let seed_slice = step
            .upload_seed_grad_to_slot(1, f32_as_bytes(&dy_vals), stream)
            .unwrap();
        assert_eq!(step.slot_seed_slice(1).unwrap(), Some(seed_slice));

        let mut inputs = HashMap::new();
        inputs.insert("x".to_string(), x_slice);
        let _ = step.run_forward(stream, 1, &inputs).unwrap();

        // Pass `seed_grad: None` — automatically resolves `slot_seed_slice(1)`!
        // Note: `dx_slices[0]` lives in the reusable Transient Scratchpad, so read it before
        // running `run_backward_weight` (which reuses the same Transient Scratchpad).
        let dx_slices = step.run_backward_input(stream, 1, None).unwrap();
        let dx_gpu = download_f32(&step, dx_slices[0], stream);
        let dw_slices = step.run_backward_weight(stream, 1, None).unwrap();
        let dw_gpu = download_f32(&step, dw_slices[0], stream);

        // Verify exact CPU match: dX = dY @ W^T, dW = X^T @ dY
        let mut expected_dx = vec![0.0f32; 8 * 16];
        for i in 0..8 {
            for k in 0..16 {
                let mut acc = 0.0f32;
                for j in 0..8 {
                    acc += dy_vals[i * 8 + j] * w_vals[k * 8 + j];
                }
                expected_dx[i * 16 + k] = acc;
            }
        }
        let mut expected_dw = vec![0.0f32; 16 * 8];
        for k in 0..16 {
            for j in 0..8 {
                let mut acc = 0.0f32;
                for i in 0..8 {
                    acc += x_vals[i * 16 + k] * dy_vals[i * 8 + j];
                }
                expected_dw[k * 8 + j] = acc;
            }
        }
        assert!(allclose_f32(&dx_gpu, &expected_dx, 1e-4, 1e-4));
        assert!(allclose_f32(&dw_gpu, &expected_dw, 1e-4, 1e-4));
    }
}
