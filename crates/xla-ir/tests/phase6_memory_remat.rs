//! Comprehensive Phase 6 IR verification tests for static interval-graph memory planning
//! (`xla_ir::memory_plan`) and budget-driven automatic rematerialization (`xla_ir::remat`),
//! including exact `xla-cpu-ref` numerical equivalence across remat levels on awkward
//! non-power-of-two shapes in both 4-bit STE and QLoRA modes.

use std::collections::{HashMap, HashSet};

use xla_cpu_ref::{compare_f32, CpuEvaluator, TensorData};
use xla_ir::{
    align_up, differentiate, estimate_training_vram, plan_graph_memory,
    plan_graph_memory_with_options, rebuild_autograd_with_saved_set, rematerialize_to_budget,
    AutogradConfig, AutogradGraphs, DType, DecoupleStrategy, GemmEpilogue, Graph, GraphBuilder,
    GraphMemoryPlanOptions, IrError, NodeId, Op, RematConfig, DEFAULT_MEMORY_ALIGN,
};

fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i.wrapping_mul(37).wrapping_add(seed * 131)) % 1009) as f32;
            (x / 504.0 - 1.0) * scale
        })
        .collect()
}

fn det_pos_f32(len: usize, seed: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i.wrapping_mul(53).wrapping_add(seed * 97)) % 1009) as f32 / 1008.0;
            lo + x * (hi - lo)
        })
        .collect()
}

/// Independent reference computation of exact `[first_write, last_read]` intervals over
/// topological order with zero-copy view folding and external-output exclusion.
fn compute_reference_liveness(
    graph: &Graph,
    external_outputs: &HashSet<NodeId>,
) -> (HashMap<NodeId, (usize, usize)>, HashMap<NodeId, NodeId>) {
    let n = graph.nodes().len();
    let mut base_of = vec![NodeId(0); n];
    let mut view_aliases = HashMap::new();
    let mut is_scratch = vec![false; n];
    let mut fw = vec![0usize; n];
    let mut lr = vec![0usize; n];

    for (idx, node) in graph.nodes().iter().enumerate() {
        if node.op.is_view() {
            let base = base_of[node.inputs()[0].0];
            base_of[idx] = base;
            view_aliases.insert(node.id, base);
        } else {
            base_of[idx] = node.id;
            if !matches!(
                node.op,
                Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. }
            ) {
                is_scratch[idx] = true;
                fw[idx] = idx;
                lr[idx] = idx;
            }
        }
        for dep in node.inputs() {
            let phys = base_of[dep.0];
            if is_scratch[phys.0] {
                lr[phys.0] = lr[phys.0].max(idx);
            }
        }
    }

    let ext_phys: HashSet<NodeId> = external_outputs
        .iter()
        .map(|&id| base_of[id.0])
        .collect();

    for &out_id in graph.outputs() {
        let phys = base_of[out_id.0];
        if is_scratch[phys.0] && !ext_phys.contains(&phys) {
            lr[phys.0] = n;
        }
    }

    let mut intervals = HashMap::new();
    for idx in 0..n {
        if is_scratch[idx] {
            intervals.insert(NodeId(idx), (fw[idx], lr[idx]));
        }
    }
    (intervals, view_aliases)
}

/// Builds an `L`-layer 4-bit Pretrain STE RMSNorm -> SwiGLU Q4 + Residual stack.
fn build_q4_ste_stack(
    num_layers: usize,
    batch_seq: usize,
    d_model: usize,
    d_ff: usize,
    group_size: usize,
) -> (Graph, NodeId) {
    let q4 = DType::q4(group_size).unwrap();
    let mut gb = GraphBuilder::new();
    let mut h = gb.input("x", vec![batch_seq, d_model], DType::F32).unwrap();

    for l in 0..num_layers {
        let sq = gb.mul(h, h).unwrap();
        let sum_sq = gb.sum(sq, vec![1], true).unwrap();
        let inv_d = gb.constant(1.0 / (d_model as f32));
        let mean = gb.mul(sum_sq, inv_d).unwrap();
        let eps = gb.constant(1e-5);
        let var_eps = gb.add(mean, eps).unwrap();
        let inv_rms = gb.rsqrt(var_eps).unwrap();
        let normed = gb.mul(h, inv_rms).unwrap();
        let rms_w = gb
            .parameter(format!("l{l}_rms_w"), vec![d_model], DType::F32, true)
            .unwrap();
        let xn = gb.mul(normed, rms_w).unwrap();

        let w_gate = gb
            .parameter(format!("l{l}_w_gate"), vec![d_ff, d_model], q4, true)
            .unwrap();
        let w_up = gb
            .parameter(format!("l{l}_w_up"), vec![d_ff, d_model], q4, true)
            .unwrap();
        let w_down = gb
            .parameter(format!("l{l}_w_down"), vec![d_model, d_ff], q4, true)
            .unwrap();

        let gate_pre = gb
            .gemm(xn, w_gate, false, true, GemmEpilogue::None)
            .unwrap();
        let neg_g = gb.neg(gate_pre).unwrap();
        let exp_neg_g = gb.exp(neg_g).unwrap();
        let one = gb.constant(1.0);
        let denom = gb.add(one, exp_neg_g).unwrap();
        let sig = gb.recip(denom).unwrap();
        let gate = gb.mul(gate_pre, sig).unwrap();

        let up = gb.gemm(xn, w_up, false, true, GemmEpilogue::None).unwrap();
        let swiglu = gb.mul(gate, up).unwrap();
        let down = gb
            .gemm(swiglu, w_down, false, true, GemmEpilogue::None)
            .unwrap();

        h = gb.add(h, down).unwrap();
    }

    let graph = gb.build(vec![h]).unwrap();
    (graph, h)
}

/// Builds an `L`-layer QLoRA RMSNorm -> SwiGLU (frozen Q4 base + F32 LoRA A/B rank `r`) + Residual stack.
fn build_qlora_stack(
    num_layers: usize,
    batch_seq: usize,
    d_model: usize,
    d_ff: usize,
    rank: usize,
    group_size: usize,
) -> (Graph, NodeId) {
    let q4 = DType::q4(group_size).unwrap();
    let mut gb = GraphBuilder::new();
    let mut h = gb.input("x", vec![batch_seq, d_model], DType::F32).unwrap();

    for l in 0..num_layers {
        let sq = gb.mul(h, h).unwrap();
        let sum_sq = gb.sum(sq, vec![1], true).unwrap();
        let inv_d = gb.constant(1.0 / (d_model as f32));
        let mean = gb.mul(sum_sq, inv_d).unwrap();
        let eps = gb.constant(1e-5);
        let var_eps = gb.add(mean, eps).unwrap();
        let inv_rms = gb.rsqrt(var_eps).unwrap();
        let normed = gb.mul(h, inv_rms).unwrap();
        let rms_w = gb
            .parameter(format!("l{l}_rms_w"), vec![d_model], DType::F32, true)
            .unwrap();
        let xn = gb.mul(normed, rms_w).unwrap();

        // Gate: frozen Q4 base + LoRA(A, B)
        let w_gate = gb
            .parameter(format!("l{l}_w_gate"), vec![d_ff, d_model], q4, false)
            .unwrap();
        let a_gate = gb
            .parameter(format!("l{l}_a_gate"), vec![rank, d_model], DType::F32, true)
            .unwrap();
        let b_gate = gb
            .parameter(format!("l{l}_b_gate"), vec![d_ff, rank], DType::F32, true)
            .unwrap();
        let gate_base = gb
            .gemm(xn, w_gate, false, true, GemmEpilogue::None)
            .unwrap();
        let gate_la = gb
            .gemm(xn, a_gate, false, true, GemmEpilogue::None)
            .unwrap();
        let gate_lb = gb
            .gemm(gate_la, b_gate, false, true, GemmEpilogue::None)
            .unwrap();
        let gate_pre = gb.add(gate_base, gate_lb).unwrap();

        let neg_g = gb.neg(gate_pre).unwrap();
        let exp_neg_g = gb.exp(neg_g).unwrap();
        let one = gb.constant(1.0);
        let denom = gb.add(one, exp_neg_g).unwrap();
        let sig = gb.recip(denom).unwrap();
        let gate = gb.mul(gate_pre, sig).unwrap();

        // Up: frozen Q4 base + LoRA(A, B)
        let w_up = gb
            .parameter(format!("l{l}_w_up"), vec![d_ff, d_model], q4, false)
            .unwrap();
        let a_up = gb
            .parameter(format!("l{l}_a_up"), vec![rank, d_model], DType::F32, true)
            .unwrap();
        let b_up = gb
            .parameter(format!("l{l}_b_up"), vec![d_ff, rank], DType::F32, true)
            .unwrap();
        let up_base = gb.gemm(xn, w_up, false, true, GemmEpilogue::None).unwrap();
        let up_la = gb.gemm(xn, a_up, false, true, GemmEpilogue::None).unwrap();
        let up_lb = gb
            .gemm(up_la, b_up, false, true, GemmEpilogue::None)
            .unwrap();
        let up = gb.add(up_base, up_lb).unwrap();

        let swiglu = gb.mul(gate, up).unwrap();

        // Down: frozen Q4 base + LoRA(A, B) + bias
        let w_down = gb
            .parameter(format!("l{l}_w_down"), vec![d_model, d_ff], q4, false)
            .unwrap();
        let bias_down = gb
            .parameter(format!("l{l}_bias_down"), vec![d_model], DType::F32, true)
            .unwrap();
        let a_down = gb
            .parameter(format!("l{l}_a_down"), vec![rank, d_ff], DType::F32, true)
            .unwrap();
        let b_down = gb
            .parameter(format!("l{l}_b_down"), vec![d_model, rank], DType::F32, true)
            .unwrap();
        let down_base = gb
            .gemm(
                swiglu,
                w_down,
                false,
                true,
                GemmEpilogue::Bias { bias: bias_down },
            )
            .unwrap();
        let down_la = gb
            .gemm(swiglu, a_down, false, true, GemmEpilogue::None)
            .unwrap();
        let down_lb = gb
            .gemm(down_la, b_down, false, true, GemmEpilogue::None)
            .unwrap();
        let down = gb.add(down_base, down_lb).unwrap();

        h = gb.add(h, down).unwrap();
    }

    let graph = gb.build(vec![h]).unwrap();
    (graph, h)
}

type CpuAutogradOutput = (
    Vec<f32>,
    HashMap<String, Vec<f32>>,
    HashMap<String, Vec<f32>>,
);

/// Evaluates forward + decoupled `backward_input` (`dX`) + `backward_weight` (`dW`) on `xla-cpu-ref`.
fn eval_autograd_cpu(
    forward: &Graph,
    ag: &AutogradGraphs,
    base_feeds: &HashMap<String, TensorData>,
    seed_feed: Option<(&str, &TensorData)>,
) -> CpuAutogradOutput {
    let fwd_saved = ag.forward_with_saved_outputs(forward).unwrap();
    let fwd_all = CpuEvaluator::eval_all_by_name(&fwd_saved, base_feeds).unwrap();
    let fwd_out = fwd_all[&forward.outputs()[0]].to_f32_vec();

    let mut dx_feeds = base_feeds.clone();
    let mut dw_feeds = base_feeds.clone();
    for s in &ag.saved_tensors {
        let td = fwd_all[&s.forward_id].clone();
        if s.used_by_dx {
            dx_feeds.insert(s.backward_name.clone(), td.clone());
        }
        if s.used_by_dw {
            dw_feeds.insert(s.backward_name.clone(), td);
        }
    }
    if let Some((sname, sdata)) = seed_feed {
        dx_feeds.insert(sname.to_string(), sdata.clone());
        dw_feeds.insert(sname.to_string(), sdata.clone());
    }

    let dx_outs = CpuEvaluator::eval_by_name(&ag.backward_input, &dx_feeds).unwrap();
    for bg in &ag.bridge_grads {
        dw_feeds.insert(bg.bridge_name.clone(), dx_outs[bg.dx_output_idx].clone());
    }
    let dw_outs = CpuEvaluator::eval_by_name(&ag.backward_weight, &dw_feeds).unwrap();

    let mut dx_map = HashMap::new();
    for ig in &ag.input_grads {
        dx_map.insert(ig.target_name.clone(), dx_outs[ig.output_idx].to_f32_vec());
    }
    let mut dw_map = HashMap::new();
    for wg in &ag.weight_grads {
        dw_map.insert(wg.target_name.clone(), dw_outs[wg.output_idx].to_f32_vec());
    }
    (fwd_out, dx_map, dw_map)
}

fn build_feeds_for_graph(graph: &Graph, seed_base: usize) -> HashMap<String, TensorData> {
    let mut feeds = HashMap::new();
    for (idx, node) in graph.nodes().iter().enumerate() {
        let name = match &node.op {
            Op::Input { name } | Op::Parameter { name, .. } => name.clone(),
            _ => continue,
        };
        let shape = node.meta.shape.clone();
        let numel = node.meta.numel();
        let td = match node.meta.dtype {
            DType::F32 => {
                let vals = if name.contains("rms_w") {
                    det_pos_f32(numel, seed_base + idx, 0.7, 1.3)
                } else {
                    det_f32(numel, seed_base + idx, 0.25)
                };
                TensorData::from_f32(shape, &vals).unwrap()
            }
            DType::Q4Block { group_size } => {
                let vals = det_f32(numel, seed_base + idx, 0.25);
                TensorData::quantize_q4(shape, &vals, group_size).unwrap()
            }
            other => panic!("unexpected dtype {other} in test feed"),
        };
        feeds.insert(name, td);
    }
    feeds
}

// ============================================================================
// 1. Static Interval-Graph Memory Planner Tests
// ============================================================================

#[test]
fn memory_plan_deep_12_layer_chain_exact_liveness_and_compression() {
    // 12-layer deep chain on awkward non-power-of-two 3D shapes [3, 29, 41] -> [3, 29, 53] -> ...
    let mut gb = GraphBuilder::new();
    let mut h = gb.input("x", vec![3, 29, 41], DType::F32).unwrap();

    for l in 0..12 {
        let w1 = gb
            .parameter(format!("w1_{l}"), vec![3, 41, 53], DType::F32, true)
            .unwrap();
        let w2 = gb
            .parameter(format!("w2_{l}"), vec![3, 53, 41], DType::F32, true)
            .unwrap();
        let a = gb.gemm(h, w1, false, false, GemmEpilogue::None).unwrap();
        let b = gb.neg(a).unwrap();
        let c = gb.exp(b).unwrap();
        let d = gb.gemm(c, w2, false, false, GemmEpilogue::None).unwrap();
        h = gb.add(d, d).unwrap();
    }
    let g = gb.build(vec![h]).unwrap();

    let plan = plan_graph_memory(&g, DEFAULT_MEMORY_ALIGN).unwrap();
    plan.verify().unwrap();
    plan.packing.verify_no_overlap().unwrap();

    let (ref_intervals, ref_views) = compute_reference_liveness(&g, &HashSet::new());
    assert_eq!(plan.live_intervals, ref_intervals);
    assert_eq!(plan.view_aliases, ref_views);

    // Every physical intermediate must be 256B-aligned with exact aligned size
    for a in &plan.packing.assignments {
        assert_eq!(a.offset % DEFAULT_MEMORY_ALIGN, 0);
        assert_eq!(
            a.aligned_size,
            align_up(a.size_bytes, DEFAULT_MEMORY_ALIGN)
        );
        assert_eq!(
            (a.first_write, a.last_read),
            ref_intervals[&a.id],
            "liveness mismatch for {}",
            a.id
        );
    }

    // Deep 12-layer chain (60 intermediates) must achieve very strong compression (>> 2.5x)
    let ratio = plan.packing.compression_ratio();
    assert!(
        ratio > 2.5,
        "expected >2.5x packing compression on 12-layer chain, got {ratio:.2}x (naive={}B, packed={}B)",
        plan.packing.naive_bytes,
        plan.packing.total_bytes
    );
}

#[test]
fn memory_plan_diamond_multi_output_views_external_and_awkward_shapes() {
    // Test awkward non-power-of-two shapes [17, 37, 53] and [3, 29, 41], diamonds,
    // all 4 zero-copy views (Reshape, Permute, Slice, Broadcast), multi-outputs, and external outputs.
    let mut gb = GraphBuilder::new();
    let x = gb.input("x", vec![17, 37, 53], DType::F32).unwrap();
    let bias = gb.parameter("bias", vec![1, 1, 53], DType::F32, true).unwrap();

    // Broadcast view of source parameter + add -> physical t0 [17, 37, 53]
    let bias_bcast = gb.broadcast(bias, vec![17, 37, 53]).unwrap();
    let t0 = gb.add(x, bias_bcast).unwrap();

    // Diamond branch A: Slice [3..6, 4..33, 5..46] -> [3, 29, 41] (view) -> Exp -> Mul
    let s_view = gb.slice(t0, vec![(3, 6), (4, 33), (5, 46)]).unwrap();
    let a1 = gb.exp(s_view).unwrap(); // [3, 29, 41]
    let a1_perm = gb.permute(a1, vec![0, 2, 1]).unwrap(); // [3, 41, 29] (view of a1)
    let a2 = gb.neg(a1_perm).unwrap(); // [3, 41, 29], extends a1's last_read!
    let a2_perm_back = gb.permute(a2, vec![0, 2, 1]).unwrap(); // [3, 29, 41] (view of a2)

    // Diamond branch B: Reshape t0 [17*37, 53] -> [629, 53] (view of t0) -> Neg -> Slice -> Reshape [3, 29, 41]
    let r_view = gb.reshape(t0, vec![17 * 37, 53]).unwrap();
    let b1 = gb.neg(r_view).unwrap(); // reads t0 via r_view!
    let b1_unflat = gb.reshape(b1, vec![17, 37, 53]).unwrap();
    let b1_slice = gb
        .slice(b1_unflat, vec![(0, 3), (0, 29), (0, 41)])
        .unwrap(); // [3, 29, 41] (view of b1)
    let b2 = gb.exp(b1_slice).unwrap(); // [3, 29, 41]

    // Broadcast a physical intermediate [3, 1, 41] -> [3, 29, 41]
    let red = gb.sum(b2, vec![1], true).unwrap(); // [3, 1, 41]
    let red_bcast = gb.broadcast(red, vec![3, 29, 41]).unwrap(); // view of red

    // Merge diamond branches + broadcast view
    let merge1 = gb.add(a2_perm_back, b2).unwrap(); // [3, 29, 41]
    let merge2 = gb.mul(merge1, red_bcast).unwrap(); // [3, 29, 41]

    // Multi-output graph: 3 distinct outputs (including a view output `a1_perm` and leaf `merge2`)
    let g = gb.build(vec![merge2, a1_perm, b1]).unwrap();

    // 1. Plan with NO external outputs
    let plan = plan_graph_memory(&g, DEFAULT_MEMORY_ALIGN).unwrap();
    plan.verify().unwrap();
    plan.packing.verify_no_overlap().unwrap();

    let (ref_intervals, ref_views) = compute_reference_liveness(&g, &HashSet::new());
    assert_eq!(plan.live_intervals, ref_intervals);
    assert_eq!(plan.view_aliases, ref_views);

    // Verify all 4 view types map transitively to their physical bases and allocate 0 bytes
    for (view_id, expected_base) in [
        (bias_bcast, bias),
        (s_view, t0),
        (r_view, t0),
        (a1_perm, a1),
        (a2_perm_back, a2),
        (b1_unflat, b1),
        (b1_slice, b1),
        (red_bcast, red),
    ] {
        assert_eq!(
            plan.view_aliases.get(&view_id),
            Some(&expected_base),
            "view {view_id} should alias physical base {expected_base}"
        );
        assert!(
            !plan.packing.offset_by_id.contains_key(&view_id),
            "view {view_id} must not occupy scratchpad bytes"
        );
    }

    // Verify non-external graph outputs stay live through g.nodes().len()
    let n = g.nodes().len();
    assert_eq!(plan.live_intervals[&merge2], (merge2.0, n));
    assert_eq!(plan.live_intervals[&a1], (a1.0, n)); // via view output `a1_perm`
    assert_eq!(plan.live_intervals[&b1], (b1.0, n));
    // Verify t0's last_read was extended to b1 (consumer of r_view)
    assert_eq!(plan.live_intervals[&t0], (t0.0, b1.0));
    // Verify red's last_read was extended to merge2 (consumer of red_bcast)
    assert_eq!(plan.live_intervals[&red], (red.0, merge2.0));

    // 2. Plan with external outputs (including duplicate-base views `b1_slice` & `b1_unflat` plus `a1_perm` and `merge2`)
    let mut ext = HashSet::new();
    ext.insert(merge2);
    ext.insert(a1_perm); // resolves to a1
    ext.insert(b1_slice); // resolves to b1
    ext.insert(b1_unflat); // also resolves to b1 — must be counted only once!

    let ext_plan = plan_graph_memory_with_options(
        &g,
        &GraphMemoryPlanOptions {
            align: DEFAULT_MEMORY_ALIGN,
            external_outputs: ext.clone(),
        },
    )
    .unwrap();
    ext_plan.verify().unwrap();
    ext_plan.packing.verify_no_overlap().unwrap();

    let (ref_ext_intervals, _) = compute_reference_liveness(&g, &ext);
    assert_eq!(ext_plan.live_intervals, ref_ext_intervals);

    // Excluded from transient scratchpad
    assert!(!ext_plan.packing.offset_by_id.contains_key(&merge2));
    assert!(!ext_plan.packing.offset_by_id.contains_key(&a1));
    assert!(!ext_plan.packing.offset_by_id.contains_key(&b1));

    // Exact external_output_bytes (unique physical bases: merge2 + a1 + b1)
    let expected_ext_bytes = align_up(g.meta(merge2).byte_size(), DEFAULT_MEMORY_ALIGN)
        + align_up(g.meta(a1).byte_size(), DEFAULT_MEMORY_ALIGN)
        + align_up(g.meta(b1).byte_size(), DEFAULT_MEMORY_ALIGN);
    assert_eq!(ext_plan.external_output_bytes, expected_ext_bytes);
}

// ============================================================================
// 2. Auto-Rematerialization Priority, Deep Stacks, Numerical Equivalence & Errors
// ============================================================================

#[test]
fn remat_discards_cheap_ops_before_gemms() {
    let (forward, out_id) = build_q4_ste_stack(4, 37, 64, 96, 32);
    let ag = differentiate(
        &forward,
        &AutogradConfig::pretrain_q4_ste(out_id)
            .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
            .with_seed_input("dy"),
    )
    .unwrap();

    // Count how many cheap (non-Gemm) vs Gemm saved tensors exist initially.
    let init_gemm_saved: HashSet<NodeId> = ag
        .saved_tensors
        .iter()
        .map(|s| s.forward_id)
        .filter(|&id| matches!(forward.node(id).op, Op::Gemm { .. }))
        .collect();
    let init_cheap_saved: HashSet<NodeId> = ag
        .saved_tensors
        .iter()
        .map(|s| s.forward_id)
        .filter(|&id| {
            !matches!(
                forward.node(id).op,
                Op::Gemm { .. } | Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. }
            )
        })
        .collect();
    assert!(!init_gemm_saved.is_empty(), "expected saved Gemm outputs");
    assert!(
        !init_cheap_saved.is_empty(),
        "expected saved cheap ops (inv_rms / SiLU / elementwise)"
    );

    // 1. Proactive cheap-remat threshold (0.25 bytes/FLOP) discards cheap ops without touching Gemms
    let init_vram = estimate_training_vram(&forward, &ag, 4, 0, DEFAULT_MEMORY_ALIGN).unwrap();
    let cheap_cfg = RematConfig::new(init_vram.total_peak_bytes * 2)
        .with_num_slots(4)
        .with_cheap_remat_threshold(Some(0.25));
    let cheap_res = rematerialize_to_budget(&forward, &ag, &cheap_cfg).unwrap();
    assert!(!cheap_res.decisions.is_empty());
    for d in &cheap_res.decisions {
        assert!(
            !matches!(forward.node(d.discarded_forward_id).op, Op::Gemm { .. }),
            "cheap-remat threshold 0.25 must not discard Gemm, got {:?}",
            forward.node(d.discarded_forward_id).op
        );
    }

    // 2. Tight budget without proactive threshold: verify ALL cheap ops are discarded BEFORE any Gemm
    let discardable_saved_bytes: usize = ag
        .saved_tensors
        .iter()
        .map(|s| align_up(s.meta.byte_size(), DEFAULT_MEMORY_ALIGN) * 4)
        .sum();
    let tight_budget = init_vram
        .total_peak_bytes
        .saturating_sub((discardable_saved_bytes * 3) / 4);
    let tight_cfg = RematConfig::new(tight_budget).with_num_slots(4);
    let tight_res = rematerialize_to_budget(&forward, &ag, &tight_cfg).unwrap();
    assert!(tight_res.final_vram.total_peak_bytes <= tight_budget);

    let first_gemm_pos = tight_res
        .decisions
        .iter()
        .position(|d| matches!(forward.node(d.discarded_forward_id).op, Op::Gemm { .. }))
        .expect("tight budget should eventually discard at least one Gemm");
    assert!(
        first_gemm_pos >= 1,
        "at least one cheap op must be discarded before any Gemm"
    );
    // Every decision before `first_gemm_pos` must be a non-Gemm op (inv_rms, SiLU, elementwise)
    for d in &tight_res.decisions[..first_gemm_pos] {
        assert!(
            !matches!(forward.node(d.discarded_forward_id).op, Op::Gemm { .. }),
            "expected cheap op before first Gemm"
        );
    }
    // Check that inv_rms (`Rsqrt`) nodes were discarded before the first Gemm
    let rsqrt_before_gemm = tight_res.decisions[..first_gemm_pos]
        .iter()
        .filter(|d| matches!(forward.node(d.discarded_forward_id).op, Op::Rsqrt(_)))
        .count();
    assert_eq!(
        rsqrt_before_gemm, 4,
        "all 4 inv_rms (Rsqrt) tensors should be discarded before any Gemm"
    );

    tight_res.forward_with_saved.validate().unwrap();
    tight_res.autograd.backward_input.validate().unwrap();
    tight_res.autograd.backward_weight.validate().unwrap();
}

#[test]
fn remat_tight_vram_budgets_deep_6_and_12_layer_stacks_k1_and_k4() {
    for &(layers, slots) in &[(6usize, 1usize), (6, 4), (12, 1), (12, 4)] {
        let (forward, out_id) = build_q4_ste_stack(layers, 64, 128, 256, 32);
        let ag = differentiate(
            &forward,
            &AutogradConfig::pretrain_q4_ste(out_id)
                .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
                .with_seed_input("dy")
                .with_accumulate_weight_grads(true),
        )
        .unwrap();

        let init_vram =
            estimate_training_vram(&forward, &ag, slots, 0, DEFAULT_MEMORY_ALIGN).unwrap();
        let discardable_saved: usize = ag
            .saved_tensors
            .iter()
            .map(|s| align_up(s.meta.byte_size(), DEFAULT_MEMORY_ALIGN) * slots)
            .sum();

        // Target ~85% reduction of discardable saved activations (cheap ops alone are ~73%,
        // so 85% strictly forces Gemm layer-checkpointing on both K=1 and K=4).
        let target_budget = init_vram
            .total_peak_bytes
            .saturating_sub((discardable_saved * 85) / 100);
        let cfg = RematConfig::new(target_budget)
            .with_num_slots(slots)
            .with_cheap_remat_threshold(Some(0.25));
        let res = rematerialize_to_budget(&forward, &ag, &cfg).unwrap_or_else(|e| {
            panic!("L={layers} K={slots} remat to budget {target_budget}B failed: {e}")
        });

        assert!(
            res.final_vram.total_peak_bytes <= target_budget,
            "L={layers} K={slots}: final {}B > budget {}B",
            res.final_vram.total_peak_bytes,
            target_budget
        );
        assert!(
            res.final_vram.total_peak_bytes < res.initial_vram.total_peak_bytes,
            "L={layers} K={slots}: expected strict VRAM reduction"
        );
        assert!(
            !res.decisions.is_empty(),
            "L={layers} K={slots}: expected remat decisions"
        );
        assert!(
            res.decisions
                .iter()
                .any(|d| matches!(forward.node(d.discarded_forward_id).op, Op::Gemm { .. })),
            "L={layers} K={slots}: tight budget should trigger Gemm checkpointing"
        );

        res.forward_with_saved.validate().unwrap();
        res.autograd.backward_input.validate().unwrap();
        res.autograd.backward_weight.validate().unwrap();
    }
}

#[test]
fn remat_cpu_ref_numerical_equivalence_q4_ste_and_qlora_awkward_shapes() {
    // 1. 4-bit Pretrain STE on awkward non-power-of-two shape: B=17, D=30, H=42, Q4 group_size=6
    {
        let (b, d, h, gs) = (17usize, 30usize, 42usize, 6usize);
        let (forward, out_id) = build_q4_ste_stack(3, b, d, h, gs);
        let base_ag = differentiate(
            &forward,
            &AutogradConfig::pretrain_q4_ste(out_id)
                .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
                .with_seed_input("dy"),
        )
        .unwrap();

        let feeds = build_feeds_for_graph(&forward, 100);
        let dy = TensorData::from_f32(vec![b, d], &det_f32(b * d, 999, 0.2)).unwrap();

        let (base_fwd, base_dx, base_dw) =
            eval_autograd_cpu(&forward, &base_ag, &feeds, Some(("dy", &dy)));

        let init_vram =
            estimate_training_vram(&forward, &base_ag, 4, 0, DEFAULT_MEMORY_ALIGN).unwrap();
        let discardable: usize = base_ag
            .saved_tensors
            .iter()
            .map(|s| align_up(s.meta.byte_size(), DEFAULT_MEMORY_ALIGN) * 4)
            .sum();

        // (a) Cheap-remat
        let cheap_res = rematerialize_to_budget(
            &forward,
            &base_ag,
            &RematConfig::new(init_vram.total_peak_bytes * 2)
                .with_num_slots(4)
                .with_cheap_remat_threshold(Some(0.25)),
        )
        .unwrap();
        assert!(!cheap_res.decisions.is_empty());

        // (b) Aggressive layer-checkpointing remat discarding Gemm outputs
        let tight_budget = init_vram
            .total_peak_bytes
            .saturating_sub((discardable * 3) / 4);
        let tight_res = rematerialize_to_budget(
            &forward,
            &base_ag,
            &RematConfig::new(tight_budget)
                .with_num_slots(4)
                .with_cheap_remat_threshold(Some(0.25)),
        )
        .unwrap();
        assert!(tight_res.final_vram.total_peak_bytes <= tight_budget);
        assert!(
            tight_res
                .decisions
                .iter()
                .any(|dec| matches!(forward.node(dec.discarded_forward_id).op, Op::Gemm { .. })),
            "Q4 STE tight remat must discard Gemm outputs"
        );

        // (c) Full empty-saved-set complete recomputation
        let full_remat_ag =
            rebuild_autograd_with_saved_set(&forward, &base_ag, &HashSet::new()).unwrap();
        assert!(full_remat_ag.saved_tensors.is_empty());

        for (tag, ag) in [
            ("q4_ste_cheap_remat", &cheap_res.autograd),
            ("q4_ste_tight_gemm_remat", &tight_res.autograd),
            ("q4_ste_zero_saved_remat", &full_remat_ag),
        ] {
            let (fwd_o, dx_map, dw_map) =
                eval_autograd_cpu(&forward, ag, &feeds, Some(("dy", &dy)));
            let fwd_st = compare_f32(&fwd_o, &base_fwd);
            assert!(
                fwd_st.max_abs_err < 1e-5 && !fwd_st.has_nan_or_inf_mismatch,
                "[{tag}] forward diff exceeded 1e-5: {fwd_st:?}"
            );
            assert_eq!(dx_map.len(), base_dx.len());
            for (k, exp) in &base_dx {
                let st = compare_f32(&dx_map[k], exp);
                assert!(
                    st.max_abs_err < 1e-5 && !st.has_nan_or_inf_mismatch,
                    "[{tag}] dX '{k}' diff exceeded 1e-5: {st:?}"
                );
            }
            assert_eq!(dw_map.len(), base_dw.len());
            for (k, exp) in &base_dw {
                let st = compare_f32(&dw_map[k], exp);
                assert!(
                    st.max_abs_err < 1e-5 && !st.has_nan_or_inf_mismatch,
                    "[{tag}] dW '{k}' diff exceeded 1e-5: {st:?}"
                );
            }
        }
    }

    // 2. QLoRA (frozen Q4 base + F32 LoRA r=5) on prime non-power-of-two shape: B=13, D=29, H=41, g=2
    {
        let (b, d, h, r, gs) = (13usize, 29usize, 41usize, 5usize, 2usize);
        let (forward, out_id) = build_qlora_stack(3, b, d, h, r, gs);
        let base_ag = differentiate(
            &forward,
            &AutogradConfig::qlora(out_id)
                .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
                .with_seed_input("dy"),
        )
        .unwrap();

        let feeds = build_feeds_for_graph(&forward, 300);
        let dy = TensorData::from_f32(vec![b, d], &det_f32(b * d, 777, 0.2)).unwrap();

        let (base_fwd, base_dx, base_dw) =
            eval_autograd_cpu(&forward, &base_ag, &feeds, Some(("dy", &dy)));

        let init_vram =
            estimate_training_vram(&forward, &base_ag, 4, 0, DEFAULT_MEMORY_ALIGN).unwrap();
        let discardable: usize = base_ag
            .saved_tensors
            .iter()
            .map(|s| align_up(s.meta.byte_size(), DEFAULT_MEMORY_ALIGN) * 4)
            .sum();

        let cheap_res = rematerialize_to_budget(
            &forward,
            &base_ag,
            &RematConfig::new(init_vram.total_peak_bytes * 2)
                .with_num_slots(4)
                .with_cheap_remat_threshold(Some(0.25)),
        )
        .unwrap();
        assert!(!cheap_res.decisions.is_empty());

        let tight_budget = init_vram
            .total_peak_bytes
            .saturating_sub((discardable * 3) / 4);
        let tight_res = rematerialize_to_budget(
            &forward,
            &base_ag,
            &RematConfig::new(tight_budget)
                .with_num_slots(4)
                .with_cheap_remat_threshold(Some(0.25)),
        )
        .unwrap();
        assert!(tight_res.final_vram.total_peak_bytes <= tight_budget);
        assert!(
            tight_res
                .decisions
                .iter()
                .any(|dec| matches!(forward.node(dec.discarded_forward_id).op, Op::Gemm { .. })),
            "QLoRA tight remat must discard Gemm outputs"
        );

        let full_remat_ag =
            rebuild_autograd_with_saved_set(&forward, &base_ag, &HashSet::new()).unwrap();
        assert!(full_remat_ag.saved_tensors.is_empty());

        for (tag, ag) in [
            ("qlora_cheap_remat", &cheap_res.autograd),
            ("qlora_tight_gemm_remat", &tight_res.autograd),
            ("qlora_zero_saved_remat", &full_remat_ag),
        ] {
            let (fwd_o, dx_map, dw_map) =
                eval_autograd_cpu(&forward, ag, &feeds, Some(("dy", &dy)));
            let fwd_st = compare_f32(&fwd_o, &base_fwd);
            assert!(
                fwd_st.max_abs_err < 1e-5 && !fwd_st.has_nan_or_inf_mismatch,
                "[{tag}] forward diff exceeded 1e-5: {fwd_st:?}"
            );
            assert_eq!(dx_map.len(), base_dx.len());
            for (k, exp) in &base_dx {
                let st = compare_f32(&dx_map[k], exp);
                assert!(
                    st.max_abs_err < 1e-5 && !st.has_nan_or_inf_mismatch,
                    "[{tag}] dX '{k}' diff exceeded 1e-5: {st:?}"
                );
            }
            assert_eq!(dw_map.len(), base_dw.len());
            for (k, exp) in &base_dw {
                let st = compare_f32(&dw_map[k], exp);
                assert!(
                    st.max_abs_err < 1e-5 && !st.has_nan_or_inf_mismatch,
                    "[{tag}] dW '{k}' diff exceeded 1e-5: {st:?}"
                );
            }
        }
    }
}

#[test]
fn remat_vram_budget_exceeded_reports_exact_min_achievable_bytes() {
    let (forward, out_id) = build_q4_ste_stack(3, 32, 64, 96, 32);
    let ag = differentiate(
        &forward,
        &AutogradConfig::pretrain_q4_ste(out_id)
            .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
            .with_seed_input("dy"),
    )
    .unwrap();
    let init_vram = estimate_training_vram(&forward, &ag, 2, 4096, DEFAULT_MEMORY_ALIGN).unwrap();

    // Case 1: Budget below weights region
    let tiny_budget = init_vram.weights_bytes / 2;
    let err1 = rematerialize_to_budget(
        &forward,
        &ag,
        &RematConfig::new(tiny_budget)
            .with_num_slots(2)
            .with_extra_optimizer_bytes(4096),
    )
    .unwrap_err();
    let min_achievable = match err1 {
        IrError::VramBudgetExceeded {
            budget_bytes,
            min_achievable_bytes,
            weights_bytes,
            saved_bytes,
            transient_bytes,
        } => {
            assert_eq!(budget_bytes, tiny_budget);
            assert_eq!(
                min_achievable_bytes,
                weights_bytes + saved_bytes + transient_bytes
            );
            assert_eq!(
                weights_bytes,
                init_vram.weights_bytes + init_vram.optimizer_bytes
            );
            assert!(min_achievable_bytes > budget_bytes);
            min_achievable_bytes
        }
        other => panic!("expected VramBudgetExceeded, got {other:?}"),
    };

    // Case 2: Exact boundary `min_achievable - 1` must still fail with identical `min_achievable_bytes`
    let err2 = rematerialize_to_budget(
        &forward,
        &ag,
        &RematConfig::new(min_achievable - 1)
            .with_num_slots(2)
            .with_extra_optimizer_bytes(4096),
    )
    .unwrap_err();
    match err2 {
        IrError::VramBudgetExceeded {
            budget_bytes,
            min_achievable_bytes,
            ..
        } => {
            assert_eq!(budget_bytes, min_achievable - 1);
            assert_eq!(min_achievable_bytes, min_achievable);
        }
        other => panic!("expected VramBudgetExceeded at boundary, got {other:?}"),
    }

    // Case 3: Exact `min_achievable` succeeds!
    let ok = rematerialize_to_budget(
        &forward,
        &ag,
        &RematConfig::new(min_achievable)
            .with_num_slots(2)
            .with_extra_optimizer_bytes(4096),
    )
    .unwrap();
    assert!(ok.final_vram.total_peak_bytes <= min_achievable);
}
