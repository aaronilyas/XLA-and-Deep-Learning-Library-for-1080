//! Compiled static-graph executor (`CompiledGraph`) driving [`FusedPlan`] stages on GPU
//! with zero `cudaMalloc` allocations per execution.

use std::collections::HashMap;

use xla_ir::{q4_layout, Graph, NodeId, Op};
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
}
