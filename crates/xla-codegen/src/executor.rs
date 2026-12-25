//! Compiled static-graph executor (`CompiledGraph`) driving [`FusedPlan`] stages on GPU
//! with zero `cudaMalloc` allocations per execution, including static interval-packed
//! scratchpad planning ([`FusedMemoryPlan`]) and zero-bump planned execution
//! ([`CompiledGraph::execute_planned`]).

use std::collections::{BTreeSet, HashMap, HashSet};

use xla_ir::{
    pack_intervals, q4_layout, BufferRequest, Graph, IntervalPackingPlan, NodeId, Op,
    DEFAULT_MEMORY_ALIGN,
};
use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, VramArena};

use crate::arch::{OccupancyInfo, TargetArch};
use crate::elementwise::{
    ElementwiseKernel, Q4DequantizeKernel, Q4QuantizeKernel, ELEMENTWISE_THREADS,
};
use crate::error::{CodegenError, Result};
use crate::fusion::{fuse_graph, FusedPlan, FusedStage};
use crate::gemm_f32::{GemmF32Config, GemmF32Kernel, GemmF32LaunchArgs};
use crate::gemm_q4_f32::{GemmQ4Config, GemmQ4Kernel, GemmQ4LaunchArgs};
use crate::reduction::{
    CrossEntropyKernel, GeneralReductionKernel, GeneralReductionMode, LogSoftmaxKernel,
    RmsNormKernel, SoftmaxKernel, REDUCTION_THREADS,
};

/// Compiled JIT & occupancy resource statistics for a single stage kernel in [`CompiledGraph`].
#[derive(Debug, Clone)]
pub struct CompiledKernelStat {
    pub stage_idx: usize,
    pub kind: &'static str,
    pub name: String,
    pub jit_stats: JitStats,
    pub occupancy: Option<OccupancyInfo>,
    pub threads_per_block: u32,
    pub smem_bytes: u32,
}

/// Options controlling stage-level static memory planning on a [`CompiledGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedMemoryPlanOptions {
    /// Byte alignment for all transient scratchpad allocations (default `256`).
    pub align: usize,
    /// Graph output [`NodeId`]s routed into caller-owned external buffers instead of scratchpad.
    pub external_outputs: HashSet<NodeId>,
    /// Requested in-place buffer aliases (`output_id -> input_id`). Each alias is verified
    /// against formal liveness, contiguity, and stage-kind safety rules before activation.
    pub inplace_aliases: HashMap<NodeId, NodeId>,
}

impl Default for FusedMemoryPlanOptions {
    fn default() -> Self {
        Self {
            align: DEFAULT_MEMORY_ALIGN,
            external_outputs: HashSet::new(),
            inplace_aliases: HashMap::new(),
        }
    }
}

/// Verified stage-level static memory plan for a [`CompiledGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedMemoryPlan {
    /// Packed interval assignment for all transient scratchpad buffers.
    pub packing: IntervalPackingPlan,
    /// Minimum transient scratchpad size in bytes required by [`CompiledGraph::execute_planned`].
    pub transient_bytes: usize,
    /// Naive un-packed sum of aligned transient buffer sizes.
    pub naive_bytes: usize,
    /// Exact sweep-line peak live transient bytes.
    pub peak_live_bytes: usize,
    /// Maps physical buffer ID -> external output [`NodeId`] written directly into the caller's
    /// target buffer (zero copy).
    pub direct_external_outputs: HashMap<NodeId, NodeId>,
    /// Deferred DtoD copies `(src_phys_id, dst_external_output_id)` executed after all stages
    /// finish (used when an external output aliases a feed, shares a physical buffer with
    /// another external output, or failed an in-place safety check).
    pub post_stage_copies: Vec<(NodeId, NodeId)>,
    /// Verified safe in-place buffer aliases (`output_id -> input_id`).
    pub active_inplace_aliases: HashMap<NodeId, NodeId>,
}

impl FusedMemoryPlan {
    /// Verifies non-overlap and structural consistency of this memory plan.
    pub fn verify(&self) -> Result<()> {
        self.packing.verify_no_overlap()?;
        if self.transient_bytes != self.packing.total_bytes
            || self.naive_bytes != self.packing.naive_bytes
            || self.peak_live_bytes != self.packing.peak_live_bytes
        {
            return Err(CodegenError::InvalidConfig(
                "FusedMemoryPlan summary bytes disagree with IntervalPackingPlan".into(),
            ));
        }
        for &id in self.direct_external_outputs.keys() {
            if self.packing.offset_by_id.contains_key(&id) {
                return Err(CodegenError::InvalidConfig(format!(
                    "direct external output {id} must not also be allocated in transient scratchpad"
                )));
            }
        }
        for &id in self.active_inplace_aliases.keys() {
            if self.packing.offset_by_id.contains_key(&id) {
                return Err(CodegenError::InvalidConfig(format!(
                    "in-place aliased output {id} must not also be allocated in transient scratchpad"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
enum CompiledStage {
    GemmF32 {
        kernel: GemmF32Kernel,
        lhs: NodeId,
        rhs: NodeId,
        bias: Option<NodeId>,
        output: NodeId,
        out_bytes: usize,
        batch: u32,
        m: u32,
        n: u32,
        k: u32,
        batch_stride_a_bytes: u64,
        batch_stride_b_bytes: u64,
        batch_stride_c_bytes: u64,
    },
    GemmQ4 {
        kernel: GemmQ4Kernel,
        lhs: NodeId,
        rhs: NodeId,
        bias: Option<NodeId>,
        output: NodeId,
        out_bytes: usize,
        batch: u32,
        m: u32,
        n: u32,
        k: u32,
        batch_stride_a_bytes: u64,
        batch_stride_b_bytes: u64,
        batch_stride_c_bytes: u64,
    },
    Elementwise {
        kernel: ElementwiseKernel,
        inputs: Vec<NodeId>,
        outputs: Vec<(NodeId, usize)>,
    },
    Q4Quantize {
        kernel: Q4QuantizeKernel,
        input: NodeId,
        output: NodeId,
        out_bytes: usize,
    },
    Q4Dequantize {
        kernel: Q4DequantizeKernel,
        input: NodeId,
        output: NodeId,
        out_bytes: usize,
    },
    RmsNorm {
        kernel: RmsNormKernel,
        x: NodeId,
        residual: Option<NodeId>,
        residual_out: Option<(NodeId, usize)>,
        weight: Option<NodeId>,
        output: NodeId,
        out_bytes: usize,
    },
    Softmax {
        kernel: SoftmaxKernel,
        inputs: Vec<NodeId>,
        output: NodeId,
        out_bytes: usize,
    },
    CrossEntropy {
        kernel: CrossEntropyKernel,
        logits: NodeId,
        target: NodeId,
        output: NodeId,
        out_bytes: usize,
    },
    LogSoftmax {
        kernel: LogSoftmaxKernel,
        input: NodeId,
        output: NodeId,
        out_bytes: usize,
    },
    GeneralReduction {
        kernel: GeneralReductionKernel,
        prologue_inputs: Vec<NodeId>,
        epilogue_inputs: Vec<NodeId>,
        output: NodeId,
        out_bytes: usize,
    },
}

#[derive(Debug, Clone)]
struct RequiredFeed {
    node_id: NodeId,
    name: String,
    min_bytes: usize,
}

impl CompiledStage {
    fn input_nodes(&self) -> Vec<NodeId> {
        match self {
            CompiledStage::GemmF32 { lhs, rhs, bias, .. }
            | CompiledStage::GemmQ4 { lhs, rhs, bias, .. } => {
                let mut v = Vec::with_capacity(3);
                v.push(*lhs);
                v.push(*rhs);
                if let Some(b) = bias {
                    v.push(*b);
                }
                v
            }
            CompiledStage::Elementwise { inputs, .. } | CompiledStage::Softmax { inputs, .. } => {
                inputs.clone()
            }
            CompiledStage::Q4Quantize { input, .. }
            | CompiledStage::Q4Dequantize { input, .. }
            | CompiledStage::LogSoftmax { input, .. } => vec![*input],
            CompiledStage::RmsNorm {
                x,
                residual,
                weight,
                ..
            } => {
                let mut v = Vec::with_capacity(3);
                v.push(*x);
                if let Some(r) = residual {
                    v.push(*r);
                }
                if let Some(w) = weight {
                    v.push(*w);
                }
                v
            }
            CompiledStage::CrossEntropy { logits, target, .. } => vec![*logits, *target],
            CompiledStage::GeneralReduction {
                prologue_inputs,
                epilogue_inputs,
                ..
            } => {
                let mut v = Vec::with_capacity(prologue_inputs.len() + epilogue_inputs.len());
                v.extend_from_slice(prologue_inputs);
                v.extend_from_slice(epilogue_inputs);
                v
            }
        }
    }

    fn output_buffers(&self) -> Vec<(NodeId, usize)> {
        match self {
            CompiledStage::GemmF32 {
                output, out_bytes, ..
            }
            | CompiledStage::GemmQ4 {
                output, out_bytes, ..
            }
            | CompiledStage::Q4Quantize {
                output, out_bytes, ..
            }
            | CompiledStage::Q4Dequantize {
                output, out_bytes, ..
            }
            | CompiledStage::Softmax {
                output, out_bytes, ..
            }
            | CompiledStage::CrossEntropy {
                output, out_bytes, ..
            }
            | CompiledStage::LogSoftmax {
                output, out_bytes, ..
            }
            | CompiledStage::GeneralReduction {
                output, out_bytes, ..
            } => vec![(*output, *out_bytes)],
            CompiledStage::Elementwise { outputs, .. } => outputs.clone(),
            CompiledStage::RmsNorm {
                output,
                out_bytes,
                residual_out,
                ..
            } => {
                let mut v = vec![(*output, *out_bytes)];
                if let Some(ro) = residual_out {
                    v.push(*ro);
                }
                v
            }
        }
    }
}

/// Fused and JIT-compiled static [`xla_ir::Graph`] executable on GPU with zero `cudaMalloc`.
#[derive(Debug, Clone)]
pub struct CompiledGraph {
    plan: FusedPlan,
    stages: Vec<CompiledStage>,
    kernel_stats: Vec<CompiledKernelStat>,
    required_feeds: Vec<RequiredFeed>,
}

impl CompiledGraph {
    /// Fuse `graph` via [`fuse_graph`] and JIT-compile every stage PTX kernel for `arch`.
    pub fn compile(ctx: &DeviceContext, graph: &Graph, arch: TargetArch) -> Result<Self> {
        let plan = fuse_graph(graph)?;

        let mut required_feeds = Vec::new();
        for node in graph.nodes() {
            if let Op::Input { name } | Op::Parameter { name, .. } = &node.op {
                required_feeds.push(RequiredFeed {
                    node_id: node.id,
                    name: name.clone(),
                    min_bytes: node.meta.checked_byte_size()?,
                });
            }
        }

        let mut stages = Vec::with_capacity(plan.stages().len());
        let mut kernel_stats = Vec::with_capacity(plan.stages().len());

        for (stage_idx, stage) in plan.stages().iter().enumerate() {
            let kind = stage.kind_name();
            match stage {
                FusedStage::Gemm(g) => {
                    let out_numel: usize = g.out_shape.iter().product();
                    let out_bytes = out_numel * g.epilogue.output_elem_bytes();
                    if let Some(gs) = g.q4_group_size {
                        let cfg =
                            GemmQ4Config::baseline(gs as u32, g.transpose_rhs, g.epilogue, arch);
                        let kernel = GemmQ4Kernel::compile(ctx, cfg)?;
                        let (stats, threads, smem, _) = kernel.jit_stats_for(g.m, g.n, g.k);
                        kernel_stats.push(CompiledKernelStat {
                            stage_idx,
                            kind,
                            name: cfg.kernel_name(),
                            jit_stats: stats.clone(),
                            occupancy: kernel.occupancy(),
                            threads_per_block: threads,
                            smem_bytes: smem,
                        });
                        stages.push(CompiledStage::GemmQ4 {
                            kernel,
                            lhs: g.lhs,
                            rhs: g.rhs,
                            bias: g.bias,
                            output: g.output,
                            out_bytes,
                            batch: g.batch,
                            m: g.m,
                            n: g.n,
                            k: g.k,
                            batch_stride_a_bytes: g.batch_stride_a_bytes,
                            batch_stride_b_bytes: g.batch_stride_b_bytes,
                            batch_stride_c_bytes: g.batch_stride_c_bytes,
                        });
                    } else {
                        let cfg = GemmF32Config::baseline(
                            g.transpose_lhs,
                            g.transpose_rhs,
                            g.epilogue,
                            arch,
                        );
                        let kernel = GemmF32Kernel::compile(ctx, cfg)?;
                        let (stats, threads, smem, _) =
                            kernel.jit_stats_for(g.m, g.n, g.k, g.batch);
                        kernel_stats.push(CompiledKernelStat {
                            stage_idx,
                            kind,
                            name: cfg.kernel_name(),
                            jit_stats: stats.clone(),
                            occupancy: kernel.occupancy(),
                            threads_per_block: threads,
                            smem_bytes: smem,
                        });
                        stages.push(CompiledStage::GemmF32 {
                            kernel,
                            lhs: g.lhs,
                            rhs: g.rhs,
                            bias: g.bias,
                            output: g.output,
                            out_bytes,
                            batch: g.batch,
                            m: g.m,
                            n: g.n,
                            k: g.k,
                            batch_stride_a_bytes: g.batch_stride_a_bytes,
                            batch_stride_b_bytes: g.batch_stride_b_bytes,
                            batch_stride_c_bytes: g.batch_stride_c_bytes,
                        });
                    }
                }
                FusedStage::Elementwise(ew) => {
                    let kname = format!("xla_ew_s{stage_idx}");
                    let kernel = ElementwiseKernel::compile(ctx, ew, &kname, arch)?;
                    kernel_stats.push(CompiledKernelStat {
                        stage_idx,
                        kind,
                        name: kname,
                        jit_stats: kernel.jit_stats().clone(),
                        occupancy: kernel.occupancy(),
                        threads_per_block: ELEMENTWISE_THREADS,
                        smem_bytes: 0,
                    });
                    let numel: usize = ew.shape.iter().product();
                    let inputs = ew.inputs.iter().map(|i| i.node_id).collect();
                    let outputs = ew
                        .outputs
                        .iter()
                        .map(|o| (o.node_id, numel * o.epilogue.output_elem_bytes()))
                        .collect();
                    stages.push(CompiledStage::Elementwise {
                        kernel,
                        inputs,
                        outputs,
                    });
                }
                FusedStage::Q4Quantize(q) => {
                    let kname = format!("xla_q4_quant_s{stage_idx}");
                    let kernel = Q4QuantizeKernel::compile(ctx, q, &kname, arch)?;
                    kernel_stats.push(CompiledKernelStat {
                        stage_idx,
                        kind,
                        name: kname,
                        jit_stats: kernel.jit_stats().clone(),
                        occupancy: kernel.occupancy(),
                        threads_per_block: ELEMENTWISE_THREADS,
                        smem_bytes: 0,
                    });
                    let numel: usize = q.shape.iter().product();
                    let out_bytes = q4_layout(numel, q.group_size)?.total_bytes;
                    stages.push(CompiledStage::Q4Quantize {
                        kernel,
                        input: q.input,
                        output: q.output,
                        out_bytes,
                    });
                }
                FusedStage::Q4Dequantize(dq) => {
                    let kname = format!("xla_q4_dequant_s{stage_idx}");
                    let kernel = Q4DequantizeKernel::compile(ctx, dq, &kname, arch)?;
                    kernel_stats.push(CompiledKernelStat {
                        stage_idx,
                        kind,
                        name: kname,
                        jit_stats: kernel.jit_stats().clone(),
                        occupancy: kernel.occupancy(),
                        threads_per_block: ELEMENTWISE_THREADS,
                        smem_bytes: 0,
                    });
                    let numel: usize = dq.shape.iter().product();
                    let out_bytes = dq.output_dtype.storage_bytes(numel)?;
                    stages.push(CompiledStage::Q4Dequantize {
                        kernel,
                        input: dq.input,
                        output: dq.output,
                        out_bytes,
                    });
                }
                FusedStage::RmsNorm(rn) => {
                    let kname = format!("xla_rmsnorm_s{stage_idx}");
                    let kernel = RmsNormKernel::compile(ctx, rn, &kname, arch)?;
                    kernel_stats.push(CompiledKernelStat {
                        stage_idx,
                        kind,
                        name: kname,
                        jit_stats: kernel.jit_stats().clone(),
                        occupancy: kernel.occupancy(),
                        threads_per_block: REDUCTION_THREADS,
                        smem_bytes: 32,
                    });
                    let numel: usize = rn.shape.iter().product();
                    let out_bytes = numel * rn.epilogue.output_elem_bytes();
                    let residual_out = rn.residual_out.map(|id| (id, numel * 4));
                    stages.push(CompiledStage::RmsNorm {
                        kernel,
                        x: rn.x,
                        residual: rn.residual,
                        residual_out,
                        weight: rn.weight,
                        output: rn.output,
                        out_bytes,
                    });
                }
                FusedStage::Softmax(sm) => {
                    let kname = format!("xla_softmax_s{stage_idx}");
                    let kernel = SoftmaxKernel::compile(ctx, sm, &kname, arch)?;
                    let smem = if kernel.is_reg_cached() { 32 } else { 64 };
                    kernel_stats.push(CompiledKernelStat {
                        stage_idx,
                        kind,
                        name: kname,
                        jit_stats: kernel.jit_stats().clone(),
                        occupancy: kernel.occupancy(),
                        threads_per_block: REDUCTION_THREADS,
                        smem_bytes: smem,
                    });
                    let numel: usize = sm.shape.iter().product();
                    let out_bytes = numel * sm.epilogue.output_elem_bytes();
                    let inputs = sm.prologue.inputs.iter().map(|i| i.node_id).collect();
                    stages.push(CompiledStage::Softmax {
                        kernel,
                        inputs,
                        output: sm.output,
                        out_bytes,
                    });
                }
                FusedStage::CrossEntropy(ce) => {
                    let kname = format!("xla_crossentropy_s{stage_idx}");
                    let kernel = CrossEntropyKernel::compile(ctx, ce, &kname, arch)?;
                    kernel_stats.push(CompiledKernelStat {
                        stage_idx,
                        kind,
                        name: kname,
                        jit_stats: kernel.jit_stats().clone(),
                        occupancy: kernel.occupancy(),
                        threads_per_block: REDUCTION_THREADS,
                        smem_bytes: 128,
                    });
                    let out_numel: usize = ce.out_shape.iter().product();
                    let out_bytes = out_numel * ce.epilogue.output_elem_bytes();
                    stages.push(CompiledStage::CrossEntropy {
                        kernel,
                        logits: ce.logits,
                        target: ce.target,
                        output: ce.output,
                        out_bytes,
                    });
                }
                FusedStage::LogSoftmax(lsm) => {
                    let kname = format!("xla_logsoftmax_s{stage_idx}");
                    let kernel = LogSoftmaxKernel::compile(ctx, lsm, &kname, arch)?;
                    let smem = if kernel.is_reg_cached() { 32 } else { 64 };
                    kernel_stats.push(CompiledKernelStat {
                        stage_idx,
                        kind,
                        name: kname,
                        jit_stats: kernel.jit_stats().clone(),
                        occupancy: kernel.occupancy(),
                        threads_per_block: REDUCTION_THREADS,
                        smem_bytes: smem,
                    });
                    let numel: usize = lsm.shape.iter().product();
                    let out_bytes = numel * lsm.epilogue.output_elem_bytes();
                    stages.push(CompiledStage::LogSoftmax {
                        kernel,
                        input: lsm.input,
                        output: lsm.output,
                        out_bytes,
                    });
                }
                FusedStage::GeneralReduction(gr) => {
                    let kname = format!("xla_reduce_s{stage_idx}");
                    let kernel = GeneralReductionKernel::compile(ctx, gr, &kname, arch)?;
                    let smem = match kernel.mode() {
                        GeneralReductionMode::ArbitraryPerThread => 0,
                        _ => 32,
                    };
                    kernel_stats.push(CompiledKernelStat {
                        stage_idx,
                        kind,
                        name: kname,
                        jit_stats: kernel.jit_stats().clone(),
                        occupancy: kernel.occupancy(),
                        threads_per_block: REDUCTION_THREADS,
                        smem_bytes: smem,
                    });
                    let out_numel: usize = gr.out_shape.iter().product();
                    let out_bytes = out_numel * gr.output_epilogue.output_elem_bytes();
                    let prologue_inputs = gr.prologue.inputs.iter().map(|i| i.node_id).collect();
                    let epilogue_inputs = gr
                        .epilogue_dag
                        .as_ref()
                        .map_or_else(Vec::new, |d| d.inputs.iter().map(|i| i.node_id).collect());
                    stages.push(CompiledStage::GeneralReduction {
                        kernel,
                        prologue_inputs,
                        epilogue_inputs,
                        output: gr.output,
                        out_bytes,
                    });
                }
            }
        }

        Ok(Self {
            plan,
            stages,
            kernel_stats,
            required_feeds,
        })
    }

    /// Underlying [`FusedPlan`] produced by [`fuse_graph`].
    #[inline]
    pub fn plan(&self) -> &FusedPlan {
        &self.plan
    }

    /// Per-stage compiled kernel JIT statistics and occupancy breakdown.
    #[inline]
    pub fn kernel_stats(&self) -> &[CompiledKernelStat] {
        &self.kernel_stats
    }

    /// Execute the entire compiled graph asynchronously on `stream`, allocating all intermediate
    /// and output buffers from `arena` (zero `cudaMalloc`).
    ///
    /// Returns a map containing all materialized graph nodes (including every node in
    /// `graph.outputs()`).
    pub fn execute(
        &self,
        arena: &mut VramArena,
        stream: &GpuStream,
        feeds: &HashMap<NodeId, BufferSlice>,
    ) -> Result<HashMap<NodeId, BufferSlice>> {
        let mut buffers: HashMap<NodeId, BufferSlice> =
            HashMap::with_capacity(self.plan.num_graph_nodes());

        for req in &self.required_feeds {
            let slice = feeds.get(&req.node_id).ok_or_else(|| {
                CodegenError::InvalidLaunch(format!(
                    "missing required feed for {} ('{}')",
                    req.node_id, req.name
                ))
            })?;
            if slice.len < req.min_bytes {
                return Err(CodegenError::InvalidLaunch(format!(
                    "feed for {} ('{}') too small: got {} bytes, need at least {}",
                    req.node_id, req.name, slice.len, req.min_bytes
                )));
            }
            buffers.insert(req.node_id, *slice);
        }

        let get_buf = |map: &HashMap<NodeId, BufferSlice>, id: NodeId| -> Result<BufferSlice> {
            map.get(&id).copied().ok_or_else(|| {
                CodegenError::InvalidLaunch(format!("internal error: missing buffer for {id}"))
            })
        };

        for stage in &self.stages {
            match stage {
                CompiledStage::GemmF32 {
                    kernel,
                    lhs,
                    rhs,
                    bias,
                    output,
                    out_bytes,
                    batch,
                    m,
                    n,
                    k,
                    batch_stride_a_bytes,
                    batch_stride_b_bytes,
                    batch_stride_c_bytes,
                } => {
                    let a = get_buf(&buffers, *lhs)?;
                    let b = get_buf(&buffers, *rhs)?;
                    let bias_buf = bias.map(|id| get_buf(&buffers, id)).transpose()?;
                    let c = arena.alloc_aligned(*out_bytes)?;
                    let args = GemmF32LaunchArgs {
                        a,
                        b,
                        c,
                        bias: bias_buf,
                        m: *m,
                        n: *n,
                        k: *k,
                        batch: *batch,
                        batch_stride_a_bytes: *batch_stride_a_bytes,
                        batch_stride_b_bytes: *batch_stride_b_bytes,
                        batch_stride_c_bytes: *batch_stride_c_bytes,
                    };
                    kernel.launch(arena, stream, &args)?;
                    buffers.insert(*output, c);
                }
                CompiledStage::GemmQ4 {
                    kernel,
                    lhs,
                    rhs,
                    bias,
                    output,
                    out_bytes,
                    batch,
                    m,
                    n,
                    k,
                    batch_stride_a_bytes,
                    batch_stride_b_bytes,
                    batch_stride_c_bytes,
                } => {
                    let a = get_buf(&buffers, *lhs)?;
                    let b_q4 = get_buf(&buffers, *rhs)?;
                    let bias_buf = bias.map(|id| get_buf(&buffers, id)).transpose()?;
                    let c = arena.alloc_aligned(*out_bytes)?;
                    let args = GemmQ4LaunchArgs {
                        a,
                        b_q4,
                        c,
                        bias: bias_buf,
                        m: *m,
                        n: *n,
                        k: *k,
                        batch: *batch,
                        batch_stride_a_bytes: *batch_stride_a_bytes,
                        batch_stride_b_bytes: *batch_stride_b_bytes,
                        batch_stride_c_bytes: *batch_stride_c_bytes,
                    };
                    kernel.launch(arena, stream, &args)?;
                    buffers.insert(*output, c);
                }
                CompiledStage::Elementwise {
                    kernel,
                    inputs,
                    outputs,
                } => {
                    let mut in_bufs = Vec::with_capacity(inputs.len());
                    for &id in inputs {
                        in_bufs.push(get_buf(&buffers, id)?);
                    }
                    let mut out_bufs = Vec::with_capacity(outputs.len());
                    for &(_, bytes) in outputs {
                        out_bufs.push(arena.alloc_aligned(bytes)?);
                    }
                    kernel.launch(arena, stream, &in_bufs, &out_bufs)?;
                    for (&(id, _), buf) in outputs.iter().zip(out_bufs) {
                        buffers.insert(id, buf);
                    }
                }
                CompiledStage::Q4Quantize {
                    kernel,
                    input,
                    output,
                    out_bytes,
                } => {
                    let inp = get_buf(&buffers, *input)?;
                    let out = arena.alloc_aligned(*out_bytes)?;
                    kernel.launch(arena, stream, inp, out)?;
                    buffers.insert(*output, out);
                }
                CompiledStage::Q4Dequantize {
                    kernel,
                    input,
                    output,
                    out_bytes,
                } => {
                    let inp = get_buf(&buffers, *input)?;
                    let out = arena.alloc_aligned(*out_bytes)?;
                    kernel.launch(arena, stream, inp, out)?;
                    buffers.insert(*output, out);
                }
                CompiledStage::RmsNorm {
                    kernel,
                    x,
                    residual,
                    residual_out,
                    weight,
                    output,
                    out_bytes,
                } => {
                    let x_buf = get_buf(&buffers, *x)?;
                    let res_buf = residual.map(|id| get_buf(&buffers, id)).transpose()?;
                    let w_buf = weight.map(|id| get_buf(&buffers, id)).transpose()?;
                    let res_out_buf = match residual_out {
                        Some((_, bytes)) => Some(arena.alloc_aligned(*bytes)?),
                        None => None,
                    };
                    let out_buf = arena.alloc_aligned(*out_bytes)?;
                    kernel.launch(arena, stream, x_buf, res_buf, res_out_buf, w_buf, out_buf)?;
                    if let (Some((ro_id, _)), Some(ro_buf)) = (residual_out, res_out_buf) {
                        buffers.insert(*ro_id, ro_buf);
                    }
                    buffers.insert(*output, out_buf);
                }
                CompiledStage::Softmax {
                    kernel,
                    inputs,
                    output,
                    out_bytes,
                } => {
                    let mut in_bufs = Vec::with_capacity(inputs.len());
                    for &id in inputs {
                        in_bufs.push(get_buf(&buffers, id)?);
                    }
                    let out_buf = arena.alloc_aligned(*out_bytes)?;
                    kernel.launch(arena, stream, &in_bufs, out_buf)?;
                    buffers.insert(*output, out_buf);
                }
                CompiledStage::CrossEntropy {
                    kernel,
                    logits,
                    target,
                    output,
                    out_bytes,
                } => {
                    let l_buf = get_buf(&buffers, *logits)?;
                    let t_buf = get_buf(&buffers, *target)?;
                    let out_buf = arena.alloc_aligned(*out_bytes)?;
                    kernel.launch(arena, stream, l_buf, t_buf, out_buf)?;
                    buffers.insert(*output, out_buf);
                }
                CompiledStage::LogSoftmax {
                    kernel,
                    input,
                    output,
                    out_bytes,
                } => {
                    let in_buf = get_buf(&buffers, *input)?;
                    let out_buf = arena.alloc_aligned(*out_bytes)?;
                    kernel.launch(arena, stream, in_buf, out_buf)?;
                    buffers.insert(*output, out_buf);
                }
                CompiledStage::GeneralReduction {
                    kernel,
                    prologue_inputs,
                    epilogue_inputs,
                    output,
                    out_bytes,
                } => {
                    let mut p_bufs = Vec::with_capacity(prologue_inputs.len());
                    for &id in prologue_inputs {
                        p_bufs.push(get_buf(&buffers, id)?);
                    }
                    let mut e_bufs = Vec::with_capacity(epilogue_inputs.len());
                    for &id in epilogue_inputs {
                        e_bufs.push(get_buf(&buffers, id)?);
                    }
                    let out_buf = arena.alloc_aligned(*out_bytes)?;
                    kernel.launch(arena, stream, &p_bufs, &e_bufs, out_buf)?;
                    buffers.insert(*output, out_buf);
                }
            }
        }

        // Resolve zero-copy contiguous view aliases for graph outputs
        for (&out_id, &base_id) in self.plan.output_aliases() {
            let base_buf = get_buf(&buffers, base_id)?;
            buffers.insert(out_id, base_buf);
        }

        // Filter out internal synthetic node IDs before returning
        let n_nodes = self.plan.num_graph_nodes();
        buffers.retain(|id, _| id.0 < n_nodes);
        Ok(buffers)
    }

    /// Execute the compiled graph and return [`BufferSlice`]s corresponding to `graph.outputs()`
    /// in order.
    pub fn execute_outputs(
        &self,
        arena: &mut VramArena,
        stream: &GpuStream,
        feeds: &HashMap<NodeId, BufferSlice>,
    ) -> Result<Vec<BufferSlice>> {
        let all = self.execute(arena, stream, feeds)?;
        self.plan
            .graph_outputs()
            .iter()
            .map(|id| {
                all.get(id).copied().ok_or_else(|| {
                    CodegenError::InvalidLaunch(format!("missing output buffer for {id}"))
                })
            })
            .collect()
    }

    /// Computes a static interval-packed [`FusedMemoryPlan`] for this compiled graph at byte
    /// alignment `align` with all outputs placed in the transient scratchpad.
    pub fn plan_memory(&self, align: usize) -> Result<FusedMemoryPlan> {
        self.plan_memory_with_options(&FusedMemoryPlanOptions {
            align,
            external_outputs: HashSet::new(),
            inplace_aliases: HashMap::new(),
        })
    }

    /// Computes a verified static interval-packed [`FusedMemoryPlan`] over all compiled stages
    /// (including synthetic materialization buffers), validating optional in-place aliases and
    /// direct external output routing.
    pub fn plan_memory_with_options(
        &self,
        options: &FusedMemoryPlanOptions,
    ) -> Result<FusedMemoryPlan> {
        if options.align == 0 || !options.align.is_power_of_two() {
            return Err(CodegenError::InvalidConfig(format!(
                "invalid memory alignment {}: must be a non-zero power of two",
                options.align
            )));
        }

        let num_stages = self.stages.len();
        let feed_ids: HashSet<NodeId> = self.required_feeds.iter().map(|f| f.node_id).collect();
        let output_aliases = self.plan.output_aliases();
        let resolve_phys = |id: NodeId| -> NodeId { output_aliases.get(&id).copied().unwrap_or(id) };

        // 1. Collect all stage-produced buffers (including synthetic buffers) and exact lifetimes.
        let mut produced: HashMap<NodeId, (usize, usize)> = HashMap::new(); // id -> (stage_idx, bytes)
        let mut produced_order: Vec<NodeId> = Vec::new();
        let mut last_read: HashMap<NodeId, usize> = HashMap::new();

        for (s_idx, stage) in self.stages.iter().enumerate() {
            for inp_id in stage.input_nodes() {
                last_read
                    .entry(inp_id)
                    .and_modify(|lr| *lr = (*lr).max(s_idx))
                    .or_insert(s_idx);
            }
            for (out_id, out_bytes) in stage.output_buffers() {
                if produced.insert(out_id, (s_idx, out_bytes)).is_some() {
                    return Err(CodegenError::InvalidConfig(format!(
                        "duplicate producer stage for physical buffer {out_id}"
                    )));
                }
                produced_order.push(out_id);
                last_read.entry(out_id).or_insert(s_idx);
            }
        }

        // Physical nodes referenced by graph outputs (used to prevent clobbering live outputs)
        let mut graph_output_phys: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
        for &g_out in self.plan.graph_outputs() {
            graph_output_phys
                .entry(resolve_phys(g_out))
                .or_default()
                .push(g_out);
        }

        // Physical nodes requested as external outputs
        let sorted_ext_outputs: BTreeSet<NodeId> =
            options.external_outputs.iter().copied().collect();
        let mut ext_phys_set: HashSet<NodeId> = HashSet::with_capacity(sorted_ext_outputs.len());
        for &ext_id in &sorted_ext_outputs {
            let phys = resolve_phys(ext_id);
            if !produced.contains_key(&phys) && !feed_ids.contains(&phys) {
                return Err(CodegenError::InvalidLaunch(format!(
                    "external output {ext_id} (physical {phys}) is neither produced by any stage nor a feed"
                )));
            }
            ext_phys_set.insert(phys);
        }

        // 2. Formal in-place alias safety verification (deterministic order by output NodeId).
        let mut requested_inplace: Vec<(NodeId, NodeId)> = options
            .inplace_aliases
            .iter()
            .map(|(&out_id, &in_id)| (out_id, in_id))
            .collect();
        requested_inplace.sort_by_key(|&(out_id, _)| out_id);

        let mut active_inplace_aliases: HashMap<NodeId, NodeId> = HashMap::new();
        let mut claimed_inputs: HashSet<NodeId> = HashSet::new();
        let mut requested_inplace_phys: HashSet<NodeId> = HashSet::new();

        for (out_id, in_id) in requested_inplace {
            let phys_out = resolve_phys(out_id);
            requested_inplace_phys.insert(phys_out);

            if phys_out != out_id || out_id == in_id {
                continue;
            }
            let Some(&(s_idx, out_bytes)) = produced.get(&out_id) else {
                continue;
            };
            let FusedStage::Elementwise(ew) = &self.plan.stages()[s_idx] else {
                continue;
            };

            // Verify matching ElementwiseOutput and non-Q4 output dtype
            let Some(ew_out) = ew.outputs.iter().find(|o| o.node_id == out_id) else {
                continue;
            };
            if ew_out.epilogue.output_dtype().is_q4() {
                continue;
            }
            let out_numel: usize = ew.shape.iter().product();
            if out_numel * ew_out.epilogue.output_elem_bytes() != out_bytes {
                continue;
            }

            // Verify `in_id` appears in `ew.inputs` and EVERY occurrence has contiguous,
            // zero-offset, unpadded, non-Q4 layout with identical shape and byte size.
            let mut found_in = false;
            let mut layout_safe = true;
            for inp in &ew.inputs {
                if inp.node_id == in_id {
                    found_in = true;
                    let in_bytes_ok = inp
                        .meta
                        .checked_byte_size()
                        .is_ok_and(|sz| sz == out_bytes);
                    if inp.meta.offset != 0
                        || !inp.meta.is_contiguous()
                        || inp.pad.is_some()
                        || inp.meta.shape != ew.shape
                        || inp.meta.dtype.is_q4()
                        || !in_bytes_ok
                    {
                        layout_safe = false;
                        break;
                    }
                }
            }
            if !found_in || !layout_safe {
                continue;
            }

            // Input must not be read by any later stage (`> s_idx`)
            if last_read.get(&in_id).copied().unwrap_or(0) > s_idx {
                continue;
            }
            // Input must not be another output of this stage
            if ew.outputs.iter().any(|o| o.node_id == in_id) {
                continue;
            }
            // Input must not be a live graph output (nor physical base of another graph output)
            if graph_output_phys.contains_key(&in_id) {
                continue;
            }
            // Input must not be an external output physical target
            if ext_phys_set.contains(&in_id) {
                continue;
            }
            // Input must not already be claimed by another in-place alias
            if claimed_inputs.contains(&in_id) {
                continue;
            }

            active_inplace_aliases.insert(out_id, in_id);
            claimed_inputs.insert(in_id);
        }

        // 3. Route external outputs directly to caller targets when safe, else queue post-stage copy.
        let mut direct_external_outputs: HashMap<NodeId, NodeId> = HashMap::new();
        let mut post_stage_copies: Vec<(NodeId, NodeId)> = Vec::new();

        for &ext_out_id in &sorted_ext_outputs {
            let phys_id = resolve_phys(ext_out_id);
            if active_inplace_aliases.contains_key(&phys_id) {
                // Already written in-place into its aliased input buffer; post_stage_copies skips
                // copying if target == aliased input buffer, and copies otherwise.
                post_stage_copies.push((phys_id, ext_out_id));
            } else if feed_ids.contains(&phys_id) {
                post_stage_copies.push((phys_id, ext_out_id));
            } else if requested_inplace_phys.contains(&phys_id) {
                // Caller requested in-place alias (target may alias a feed), but safety check
                // rejected in-place write. Compute into transient scratchpad, then copy safely!
                post_stage_copies.push((phys_id, ext_out_id));
            } else if let std::collections::hash_map::Entry::Vacant(e) =
                direct_external_outputs.entry(phys_id)
            {
                e.insert(ext_out_id);
            } else {
                // Multiple external outputs alias the same physical buffer.
                post_stage_copies.push((phys_id, ext_out_id));
            }
        }

        // 4. Extend lifetimes for non-direct graph outputs and post-stage copy sources through `num_stages`.
        for &g_out in self.plan.graph_outputs() {
            let phys = resolve_phys(g_out);
            if produced.contains_key(&phys)
                && !direct_external_outputs.contains_key(&phys)
                && !active_inplace_aliases.contains_key(&phys)
            {
                last_read.insert(phys, num_stages);
            }
        }
        for &(src_phys, _) in &post_stage_copies {
            if produced.contains_key(&src_phys)
                && !direct_external_outputs.contains_key(&src_phys)
                && !active_inplace_aliases.contains_key(&src_phys)
            {
                last_read.insert(src_phys, num_stages);
            }
        }

        // Propagate extended lifetimes backward through transient-to-transient in-place aliases.
        for &phys_id in produced_order.iter().rev() {
            if let Some(&in_id) = active_inplace_aliases.get(&phys_id) {
                let out_lr = last_read.get(&phys_id).copied().unwrap_or(0);
                // If the aliased output is itself a graph output or post-stage copy source,
                // keep the underlying buffer live through `num_stages`.
                let effective_lr = if graph_output_phys.contains_key(&phys_id)
                    || post_stage_copies.iter().any(|&(s, _)| s == phys_id)
                {
                    out_lr.max(num_stages)
                } else {
                    out_lr
                };
                if produced.contains_key(&in_id) {
                    last_read
                        .entry(in_id)
                        .and_modify(|lr| *lr = (*lr).max(effective_lr))
                        .or_insert(effective_lr);
                }
            }
        }

        // 5. Pack remaining transient scratchpad buffers.
        let mut requests = Vec::new();
        for &phys_id in &produced_order {
            if direct_external_outputs.contains_key(&phys_id)
                || active_inplace_aliases.contains_key(&phys_id)
            {
                continue;
            }
            let (first_write, size_bytes) = produced[&phys_id];
            let lr = last_read.get(&phys_id).copied().unwrap_or(first_write);
            requests.push(BufferRequest {
                id: phys_id,
                size_bytes,
                first_write,
                last_read: lr.max(first_write),
            });
        }

        let packing = pack_intervals(&requests, options.align)?;
        let plan = FusedMemoryPlan {
            transient_bytes: packing.total_bytes,
            naive_bytes: packing.naive_bytes,
            peak_live_bytes: packing.peak_live_bytes,
            packing,
            direct_external_outputs,
            post_stage_copies,
            active_inplace_aliases,
        };
        plan.verify()?;
        Ok(plan)
    }

    /// Executes the compiled graph asynchronously on `stream` using static pre-planned offsets
    /// inside `scratch` and caller-owned `external_output_targets`.
    ///
    /// Takes an **immutable** `&VramArena` — guarantees **zero** `cudaMalloc` and **zero** bump
    /// allocator growth.
    pub fn execute_planned(
        &self,
        arena: &VramArena,
        scratch: BufferSlice,
        memory_plan: &FusedMemoryPlan,
        stream: &GpuStream,
        feeds: &HashMap<NodeId, BufferSlice>,
        external_output_targets: &HashMap<NodeId, BufferSlice>,
    ) -> Result<HashMap<NodeId, BufferSlice>> {
        if scratch.len < memory_plan.transient_bytes {
            return Err(CodegenError::InvalidLaunch(format!(
                "scratch buffer too small: got {} bytes, memory plan requires {} bytes",
                scratch.len, memory_plan.transient_bytes
            )));
        }
        // Validate scratch bounds inside `arena`.
        let _ = arena.device_ptr(scratch)?;

        let mut buffers: HashMap<NodeId, BufferSlice> =
            HashMap::with_capacity(self.plan.num_graph_nodes());

        for req in &self.required_feeds {
            let slice = feeds.get(&req.node_id).ok_or_else(|| {
                CodegenError::InvalidLaunch(format!(
                    "missing required feed for {} ('{}')",
                    req.node_id, req.name
                ))
            })?;
            if slice.len < req.min_bytes {
                return Err(CodegenError::InvalidLaunch(format!(
                    "feed for {} ('{}') too small: got {} bytes, need at least {}",
                    req.node_id, req.name, slice.len, req.min_bytes
                )));
            }
            let _ = arena.device_ptr(*slice)?;
            buffers.insert(req.node_id, *slice);
        }

        let get_buf = |map: &HashMap<NodeId, BufferSlice>, id: NodeId| -> Result<BufferSlice> {
            map.get(&id).copied().ok_or_else(|| {
                CodegenError::InvalidLaunch(format!("internal error: missing buffer for {id}"))
            })
        };

        let resolve_out = |map: &HashMap<NodeId, BufferSlice>,
                           id: NodeId,
                           out_bytes: usize|
         -> Result<BufferSlice> {
            if let Some(&in_id) = memory_plan.active_inplace_aliases.get(&id) {
                let in_buf = get_buf(map, in_id)?;
                if in_buf.len < out_bytes {
                    return Err(CodegenError::InvalidLaunch(format!(
                        "in-place aliased input {in_id} too small for output {id}: {} < {out_bytes}",
                        in_buf.len
                    )));
                }
                return Ok(in_buf.subslice(0, out_bytes)?);
            }
            if let Some(&ext_out_id) = memory_plan.direct_external_outputs.get(&id) {
                let target = external_output_targets.get(&ext_out_id).copied().ok_or_else(|| {
                    CodegenError::InvalidLaunch(format!(
                        "missing external_output_target for {ext_out_id} (physical {id})"
                    ))
                })?;
                if target.len < out_bytes {
                    return Err(CodegenError::InvalidLaunch(format!(
                        "external_output_target for {ext_out_id} too small: got {} bytes, need {out_bytes}",
                        target.len
                    )));
                }
                let _ = arena.device_ptr(target)?;
                return Ok(target.subslice(0, out_bytes)?);
            }
            let offset = memory_plan
                .packing
                .offset_by_id
                .get(&id)
                .copied()
                .ok_or_else(|| {
                    CodegenError::InvalidLaunch(format!(
                        "missing static scratchpad offset in FusedMemoryPlan for {id}"
                    ))
                })?;
            Ok(scratch.subslice(offset, out_bytes)?)
        };

        for stage in &self.stages {
            match stage {
                CompiledStage::GemmF32 {
                    kernel,
                    lhs,
                    rhs,
                    bias,
                    output,
                    out_bytes,
                    batch,
                    m,
                    n,
                    k,
                    batch_stride_a_bytes,
                    batch_stride_b_bytes,
                    batch_stride_c_bytes,
                } => {
                    let a = get_buf(&buffers, *lhs)?;
                    let b = get_buf(&buffers, *rhs)?;
                    let bias_buf = bias.map(|id| get_buf(&buffers, id)).transpose()?;
                    let c = resolve_out(&buffers, *output, *out_bytes)?;
                    let args = GemmF32LaunchArgs {
                        a,
                        b,
                        c,
                        bias: bias_buf,
                        m: *m,
                        n: *n,
                        k: *k,
                        batch: *batch,
                        batch_stride_a_bytes: *batch_stride_a_bytes,
                        batch_stride_b_bytes: *batch_stride_b_bytes,
                        batch_stride_c_bytes: *batch_stride_c_bytes,
                    };
                    kernel.launch(arena, stream, &args)?;
                    buffers.insert(*output, c);
                }
                CompiledStage::GemmQ4 {
                    kernel,
                    lhs,
                    rhs,
                    bias,
                    output,
                    out_bytes,
                    batch,
                    m,
                    n,
                    k,
                    batch_stride_a_bytes,
                    batch_stride_b_bytes,
                    batch_stride_c_bytes,
                } => {
                    let a = get_buf(&buffers, *lhs)?;
                    let b_q4 = get_buf(&buffers, *rhs)?;
                    let bias_buf = bias.map(|id| get_buf(&buffers, id)).transpose()?;
                    let c = resolve_out(&buffers, *output, *out_bytes)?;
                    let args = GemmQ4LaunchArgs {
                        a,
                        b_q4,
                        c,
                        bias: bias_buf,
                        m: *m,
                        n: *n,
                        k: *k,
                        batch: *batch,
                        batch_stride_a_bytes: *batch_stride_a_bytes,
                        batch_stride_b_bytes: *batch_stride_b_bytes,
                        batch_stride_c_bytes: *batch_stride_c_bytes,
                    };
                    kernel.launch(arena, stream, &args)?;
                    buffers.insert(*output, c);
                }
                CompiledStage::Elementwise {
                    kernel,
                    inputs,
                    outputs,
                } => {
                    let mut in_bufs = Vec::with_capacity(inputs.len());
                    for &id in inputs {
                        in_bufs.push(get_buf(&buffers, id)?);
                    }
                    let mut out_bufs = Vec::with_capacity(outputs.len());
                    for &(id, bytes) in outputs {
                        out_bufs.push(resolve_out(&buffers, id, bytes)?);
                    }
                    kernel.launch(arena, stream, &in_bufs, &out_bufs)?;
                    for (&(id, _), buf) in outputs.iter().zip(out_bufs) {
                        buffers.insert(id, buf);
                    }
                }
                CompiledStage::Q4Quantize {
                    kernel,
                    input,
                    output,
                    out_bytes,
                } => {
                    let inp = get_buf(&buffers, *input)?;
                    let out = resolve_out(&buffers, *output, *out_bytes)?;
                    kernel.launch(arena, stream, inp, out)?;
                    buffers.insert(*output, out);
                }
                CompiledStage::Q4Dequantize {
                    kernel,
                    input,
                    output,
                    out_bytes,
                } => {
                    let inp = get_buf(&buffers, *input)?;
                    let out = resolve_out(&buffers, *output, *out_bytes)?;
                    kernel.launch(arena, stream, inp, out)?;
                    buffers.insert(*output, out);
                }
                CompiledStage::RmsNorm {
                    kernel,
                    x,
                    residual,
                    residual_out,
                    weight,
                    output,
                    out_bytes,
                } => {
                    let x_buf = get_buf(&buffers, *x)?;
                    let res_buf = residual.map(|id| get_buf(&buffers, id)).transpose()?;
                    let w_buf = weight.map(|id| get_buf(&buffers, id)).transpose()?;
                    let res_out_buf = match residual_out {
                        Some((ro_id, bytes)) => Some(resolve_out(&buffers, *ro_id, *bytes)?),
                        None => None,
                    };
                    let out_buf = resolve_out(&buffers, *output, *out_bytes)?;
                    kernel.launch(arena, stream, x_buf, res_buf, res_out_buf, w_buf, out_buf)?;
                    if let (Some((ro_id, _)), Some(ro_buf)) = (residual_out, res_out_buf) {
                        buffers.insert(*ro_id, ro_buf);
                    }
                    buffers.insert(*output, out_buf);
                }
                CompiledStage::Softmax {
                    kernel,
                    inputs,
                    output,
                    out_bytes,
                } => {
                    let mut in_bufs = Vec::with_capacity(inputs.len());
                    for &id in inputs {
                        in_bufs.push(get_buf(&buffers, id)?);
                    }
                    let out_buf = resolve_out(&buffers, *output, *out_bytes)?;
                    kernel.launch(arena, stream, &in_bufs, out_buf)?;
                    buffers.insert(*output, out_buf);
                }
                CompiledStage::CrossEntropy {
                    kernel,
                    logits,
                    target,
                    output,
                    out_bytes,
                } => {
                    let l_buf = get_buf(&buffers, *logits)?;
                    let t_buf = get_buf(&buffers, *target)?;
                    let out_buf = resolve_out(&buffers, *output, *out_bytes)?;
                    kernel.launch(arena, stream, l_buf, t_buf, out_buf)?;
                    buffers.insert(*output, out_buf);
                }
                CompiledStage::LogSoftmax {
                    kernel,
                    input,
                    output,
                    out_bytes,
                } => {
                    let in_buf = get_buf(&buffers, *input)?;
                    let out_buf = resolve_out(&buffers, *output, *out_bytes)?;
                    kernel.launch(arena, stream, in_buf, out_buf)?;
                    buffers.insert(*output, out_buf);
                }
                CompiledStage::GeneralReduction {
                    kernel,
                    prologue_inputs,
                    epilogue_inputs,
                    output,
                    out_bytes,
                } => {
                    let mut p_bufs = Vec::with_capacity(prologue_inputs.len());
                    for &id in prologue_inputs {
                        p_bufs.push(get_buf(&buffers, id)?);
                    }
                    let mut e_bufs = Vec::with_capacity(epilogue_inputs.len());
                    for &id in epilogue_inputs {
                        e_bufs.push(get_buf(&buffers, id)?);
                    }
                    let out_buf = resolve_out(&buffers, *output, *out_bytes)?;
                    kernel.launch(arena, stream, &p_bufs, &e_bufs, out_buf)?;
                    buffers.insert(*output, out_buf);
                }
            }
        }

        // Deferred copies for external outputs aliasing feeds, shared physical buffers, or
        // fallback from rejected in-place aliases.
        for &(src_phys, ext_out_id) in &memory_plan.post_stage_copies {
            let src = get_buf(&buffers, src_phys)?;
            let target = external_output_targets
                .get(&ext_out_id)
                .copied()
                .ok_or_else(|| {
                    CodegenError::InvalidLaunch(format!(
                        "missing external_output_target for {ext_out_id}"
                    ))
                })?;
            if target.len < src.len {
                return Err(CodegenError::InvalidLaunch(format!(
                    "external_output_target for {ext_out_id} too small: got {} bytes, need {}",
                    target.len, src.len
                )));
            }
            let dst = target.subslice(0, src.len)?;
            if src != dst {
                arena.copy_dtod_async(dst, src, stream)?;
            }
            buffers.insert(ext_out_id, dst);
        }

        // Resolve zero-copy contiguous view aliases for graph outputs (without overwriting
        // post-stage copied external outputs).
        for (&out_id, &base_id) in self.plan.output_aliases() {
            let base_buf = get_buf(&buffers, base_id)?;
            buffers.entry(out_id).or_insert(base_buf);
        }

        // Filter out internal synthetic node IDs before returning.
        let n_nodes = self.plan.num_graph_nodes();
        buffers.retain(|id, _| id.0 < n_nodes);
        Ok(buffers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xla_ir::{DType, GraphBuilder};

    #[test]
    fn execute_planned_inplace_alias_and_post_stage_copy_zero_bump() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let stream = ctx.compute_stream();

        // Graph: out_acc = acc + x, out_alias = reshape(x, [16]) (aliases feed -> post_stage_copy)
        let mut b = GraphBuilder::new();
        let acc = b.input("acc", vec![4, 4], DType::F32).unwrap();
        let x = b.input("x", vec![4, 4], DType::F32).unwrap();
        let out_acc = b.add(acc, x).unwrap();
        let out_alias = b.reshape(x, vec![16]).unwrap();
        let g = b.build(vec![out_acc, out_alias]).unwrap();

        let compiled = CompiledGraph::compile(&ctx, &g, TargetArch::Sm61).unwrap();
        let mut ext = HashSet::new();
        ext.insert(out_acc);
        ext.insert(out_alias);
        let mut inplace = HashMap::new();
        inplace.insert(out_acc, acc);

        let mem_plan = compiled
            .plan_memory_with_options(&FusedMemoryPlanOptions {
                align: DEFAULT_MEMORY_ALIGN,
                external_outputs: ext,
                inplace_aliases: inplace,
            })
            .unwrap();
        mem_plan.verify().unwrap();
        assert_eq!(mem_plan.active_inplace_aliases.get(&out_acc), Some(&acc));
        assert_eq!(mem_plan.transient_bytes, 0);

        let mut arena = VramArena::new(&ctx, 4096).unwrap();
        let acc_buf = arena.alloc_aligned(16 * 4).unwrap();
        let x_buf = arena.alloc_aligned(16 * 4).unwrap();
        let alias_dst = arena.alloc_aligned(16 * 4).unwrap();
        let scratch = arena.alloc_aligned(mem_plan.transient_bytes).unwrap();
        let used_mark = arena.used();

        let acc_host: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let x_host: Vec<f32> = (0..16).map(|i| (i * 2) as f32 + 0.5).collect();
        unsafe {
            arena
                .copy_htod_async(
                    acc_buf,
                    std::slice::from_raw_parts(acc_host.as_ptr() as *const u8, 64),
                    stream,
                )
                .unwrap();
            arena
                .copy_htod_async(
                    x_buf,
                    std::slice::from_raw_parts(x_host.as_ptr() as *const u8, 64),
                    stream,
                )
                .unwrap();
        }

        let mut feeds = HashMap::new();
        feeds.insert(acc, acc_buf);
        feeds.insert(x, x_buf);
        let mut ext_targets = HashMap::new();
        ext_targets.insert(out_acc, acc_buf);
        ext_targets.insert(out_alias, alias_dst);

        let res = compiled
            .execute_planned(&arena, scratch, &mem_plan, stream, &feeds, &ext_targets)
            .unwrap();
        assert_eq!(arena.used(), used_mark);
        assert_eq!(res[&out_acc], acc_buf);
        assert_eq!(res[&out_alias], alias_dst);

        let mut got_acc_bytes = vec![0u8; 64];
        let mut got_alias_bytes = vec![0u8; 64];
        unsafe {
            arena
                .copy_dtoh_async(&mut got_acc_bytes, acc_buf, stream)
                .unwrap();
            arena
                .copy_dtoh_async(&mut got_alias_bytes, alias_dst, stream)
                .unwrap();
        }
        stream.synchronize().unwrap();

        let got_acc: Vec<f32> = got_acc_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let got_alias: Vec<f32> = got_alias_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();

        for i in 0..16 {
            assert!((got_acc[i] - (acc_host[i] + x_host[i])).abs() < 1e-6);
            assert!((got_alias[i] - x_host[i]).abs() < 1e-6);
        }
    }
}
