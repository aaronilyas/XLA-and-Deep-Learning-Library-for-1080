//! Comprehensive Phase 6 GPU verification suite for `xla-codegen`:
//! - GPU vs `xla-cpu-ref` numerical accuracy across rematerialization levels (Unconstrained,
//!   Cheap-Remat restoring 1-pass `RmsNorm` fusion, and Tight-Budget `Gemm` checkpointing)
//!   on awkward non-power-of-two and aligned shapes in both 4-bit Pretrain STE and QLoRA modes.
//! - Multi-slot (`K=4`) pipeline `1F1B` / Zero-Bubble strict isolation (bit-exact `0.0` diff vs
//!   clean `K=1` reference across 5 interleaved microbatches) + 10-step zero-bump stability.
//! - OOB VRAM canary guards (256B `0xDEADBEEF` sentinel strips flanking weights, grad_acc,
//!   every activation slot `0..4`, and transient scratchpad) via `CompiledGraph::execute_planned`.
//! - `sm_61` + `sm_52` JIT & 0-spill / 0-stack-frame gate on rematerialized `PlannedTrainingStep`.

use std::collections::{HashMap, HashSet};

use xla_codegen::{
    CompiledGraph, FusedMemoryPlanOptions, FusedStage, PlannedTrainingStep, TargetArch,
    TrainingPlanConfig,
};
use xla_cpu_ref::{allclose_f32, compare_f32, CpuEvaluator, TensorData};
use xla_ir::{
    align_up, differentiate, AutogradConfig, AutogradGraphs, DType, DecoupleStrategy, GemmEpilogue,
    Graph, GraphBuilder, NodeId, Op, DEFAULT_MEMORY_ALIGN,
};
use xla_runtime::{BufferSlice, DeviceContext, GpuStream, VramArena, DEFAULT_ALIGN};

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

fn f32_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn download_f32(arena: &VramArena, slice: BufferSlice, stream: &GpuStream) -> Vec<f32> {
    let mut bytes = vec![0u8; slice.len];
    if !bytes.is_empty() {
        unsafe {
            arena.copy_dtoh_async(&mut bytes, slice, stream).unwrap();
        }
    }
    stream.synchronize().unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

/// Builds an `L`-layer 4-bit Pretrain STE stack:
/// `RMSNorm -> SwiGLU Q4(group_size) + Residual`.
fn build_pretrain_q4_ste_stack(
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

    let g = gb.build(vec![h]).unwrap();
    (g, h)
}

/// Builds an `L`-layer F32 RMSNorm -> SwiGLU + Residual stack (supports arbitrary prime shapes).
fn build_f32_ffn_stack(
    num_layers: usize,
    batch_seq: usize,
    d_model: usize,
    d_ff: usize,
) -> (Graph, NodeId) {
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
            .parameter(format!("l{l}_w_gate"), vec![d_ff, d_model], DType::F32, true)
            .unwrap();
        let w_up = gb
            .parameter(format!("l{l}_w_up"), vec![d_ff, d_model], DType::F32, true)
            .unwrap();
        let w_down = gb
            .parameter(format!("l{l}_w_down"), vec![d_model, d_ff], DType::F32, true)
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

    let g = gb.build(vec![h]).unwrap();
    (g, h)
}

/// Builds an `L`-layer QLoRA stack (frozen Q4 g32 base weights + F32 LoRA rank `r`).
fn build_qlora_ffn_stack(
    num_layers: usize,
    batch_seq: usize,
    d_model: usize,
    d_ff: usize,
    rank: usize,
) -> (Graph, NodeId, Vec<String>) {
    let q4 = DType::q4(32).unwrap();
    let mut gb = GraphBuilder::new();
    let mut h = gb.input("x", vec![batch_seq, d_model], DType::F32).unwrap();
    let mut q4_names = Vec::new();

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

        let wg_name = format!("l{l}_w_gate");
        q4_names.push(wg_name.clone());
        let w_gate = gb
            .parameter(wg_name, vec![d_ff, d_model], q4, false)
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

        let wu_name = format!("l{l}_w_up");
        q4_names.push(wu_name.clone());
        let w_up = gb
            .parameter(wu_name, vec![d_ff, d_model], q4, false)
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

        let wd_name = format!("l{l}_w_down");
        q4_names.push(wd_name.clone());
        let w_down = gb
            .parameter(wd_name, vec![d_model, d_ff], q4, false)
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

    let g = gb.build(vec![h]).unwrap();
    (g, h, q4_names)
}

fn build_param_feeds(graph: &Graph, seed_base: usize) -> HashMap<String, TensorData> {
    let mut feeds = HashMap::new();
    for (idx, node) in graph.nodes().iter().enumerate() {
        let Op::Parameter { name, .. } = &node.op else {
            continue;
        };
        let shape = node.meta.shape.clone();
        let numel = node.meta.numel();
        let td = match node.meta.dtype {
            DType::F32 => {
                let vals = if name.contains("rms_w") {
                    det_pos_f32(numel, seed_base + idx, 0.7, 1.3)
                } else {
                    det_f32(numel, seed_base + idx, 0.2)
                };
                TensorData::from_f32(shape, &vals).unwrap()
            }
            DType::Q4Block { group_size } => {
                let vals = det_f32(numel, seed_base + idx, 0.2);
                TensorData::quantize_q4(shape, &vals, group_size).unwrap()
            }
            other => panic!("unexpected parameter dtype {other}"),
        };
        feeds.insert(name.clone(), td);
    }
    feeds
}

type CpuAutogradOutput = (
    Vec<f32>,
    HashMap<String, Vec<f32>>,
    HashMap<String, Vec<f32>>,
);

fn eval_autograd_cpu(
    forward: &Graph,
    ag: &AutogradGraphs,
    base_feeds: &HashMap<String, TensorData>,
    seed_name: &str,
    seed_data: &TensorData,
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
    dx_feeds.insert(seed_name.to_string(), seed_data.clone());
    dw_feeds.insert(seed_name.to_string(), seed_data.clone());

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

fn upload_all_params(
    step: &PlannedTrainingStep,
    param_feeds: &HashMap<String, TensorData>,
    stream: &GpuStream,
) {
    for (name, td) in param_feeds {
        step.upload_parameter(name, td.as_bytes(), stream).unwrap();
    }
}

fn assert_step_zero_spills(step: &PlannedTrainingStep, tag: &str) {
    for (part, cg) in [
        ("fwd", step.forward_graph()),
        ("dx", step.backward_input_graph()),
        ("dw", step.backward_weight_graph()),
    ] {
        assert!(
            !cg.kernel_stats().is_empty(),
            "[{tag}:{part}] expected at least one compiled kernel"
        );
        for ks in cg.kernel_stats() {
            assert!(
                ks.jit_stats.registers.is_some(),
                "[{tag}:{part}] missing JIT register stats for {} ({})\n{}",
                ks.name,
                ks.kind,
                ks.jit_stats.raw_log
            );
            let spill_ld = ks.jit_stats.spill_loads_bytes.unwrap_or(0);
            let spill_st = ks.jit_stats.spill_stores_bytes.unwrap_or(0);
            let stack = ks.jit_stats.stack_frame_bytes.unwrap_or(0);
            assert_eq!(
                spill_ld, 0,
                "[{tag}:{part}] {} ({}) spill_loads={spill_ld}B\n{}",
                ks.name, ks.kind, ks.jit_stats.raw_log
            );
            assert_eq!(
                spill_st, 0,
                "[{tag}:{part}] {} ({}) spill_stores={spill_st}B\n{}",
                ks.name, ks.kind, ks.jit_stats.raw_log
            );
            assert_eq!(
                stack, 0,
                "[{tag}:{part}] {} ({}) stack_frame={stack}B\n{}",
                ks.name, ks.kind, ks.jit_stats.raw_log
            );
        }
    }
}

// ============================================================================
// 1. GPU vs CPU Numerical Accuracy across Remat Levels (4-bit Pretrain STE)
// ============================================================================

#[test]
fn verify_gpu_vs_cpu_pretrain_q4_ste_across_remat_levels() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();

    let mut global_max_abs = 0.0f32;
    let mut global_max_rel = 0.0f32;

    for &(label, b, d, h) in &[("odd_B37_D64_H96", 37usize, 64usize, 96usize), ("aligned_B64_D128_H256", 64, 128, 256)] {
        let (forward, out_id) = build_pretrain_q4_ste_stack(4, b, d, h, 32);
        let param_feeds = build_param_feeds(&forward, 10 + b);
        let x_vals = det_f32(b * d, 50 + b, 0.35);
        let dy_vals = det_f32(b * d, 90 + b, 0.25);

        let mut cpu_feeds = param_feeds.clone();
        cpu_feeds.insert(
            "x".into(),
            TensorData::from_f32(vec![b, d], &x_vals).unwrap(),
        );
        let dy_td = TensorData::from_f32(vec![b, d], &dy_vals).unwrap();

        // Exact CPU reference (without grad_acc for clean single-step evaluation)
        let ref_ag = differentiate(
            &forward,
            &AutogradConfig::pretrain_q4_ste(out_id)
                .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
                .with_seed_input("dy")
                .with_accumulate_weight_grads(false),
        )
        .unwrap();
        let (cpu_fwd, cpu_dx, cpu_dw) =
            eval_autograd_cpu(&forward, &ref_ag, &cpu_feeds, "dy", &dy_td);

        let ag_cfg = AutogradConfig::pretrain_q4_ste(out_id)
            .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
            .with_seed_input("dy")
            .with_accumulate_weight_grads(true);

        // (a) Unconstrained packed
        let step_unc = PlannedTrainingStep::compile(
            &ctx,
            &forward,
            TrainingPlanConfig::new(ag_cfg.clone(), 512 * 1024 * 1024, TargetArch::Sm61),
        )
        .unwrap();
        let base_vram = step_unc.stats().total_vram_bytes;
        let discardable_saved: usize = step_unc
            .autograd()
            .saved_tensors
            .iter()
            .map(|s| align_up(s.meta.byte_size(), DEFAULT_MEMORY_ALIGN))
            .sum();

        // (b) Cheap-Remat (0.25) -> MUST restore 1-pass RmsNorm fusion for all 4 layers!
        let step_cheap = PlannedTrainingStep::compile(
            &ctx,
            &forward,
            TrainingPlanConfig::new(ag_cfg.clone(), 512 * 1024 * 1024, TargetArch::Sm61)
                .with_cheap_remat_threshold(Some(0.25)),
        )
        .unwrap();
        let rmsnorm_stages = step_cheap
            .forward_graph()
            .plan()
            .count_stages(|s| matches!(s, FusedStage::RmsNorm(_)));
        assert_eq!(
            rmsnorm_stages, 4,
            "[{label}] cheap-remat (0.25) must restore 1-pass RmsNorm fusion for all 4 layers, got {rmsnorm_stages}"
        );

        // (c) Tight-Budget Remat -> forces Gemm checkpointing & fits strictly under budget!
        let tight_budget = base_vram.saturating_sub((discardable_saved * 80) / 100);
        let step_tight = PlannedTrainingStep::compile(
            &ctx,
            &forward,
            TrainingPlanConfig::new(ag_cfg.clone(), tight_budget, TargetArch::Sm61)
                .with_cheap_remat_threshold(Some(0.25)),
        )
        .unwrap_or_else(|e| panic!("[{label}] tight budget {tight_budget}B failed: {e}"));
        assert!(
            step_tight.stats().remat_decisions_count > 0,
            "[{label}] tight remat must make >0 remat decisions"
        );
        assert!(
            step_tight.stats().total_vram_bytes <= tight_budget,
            "[{label}] tight total_vram {}B > budget {}B",
            step_tight.stats().total_vram_bytes,
            tight_budget
        );
        assert!(
            step_tight
                .remat_result()
                .decisions
                .iter()
                .any(|dec| matches!(forward.node(dec.discarded_forward_id).op, Op::Gemm { .. })),
            "[{label}] tight budget must trigger Gemm checkpointing"
        );

        // Verify GPU vs CPU accuracy and inplace_grad_acc_count > 0 for all 3 levels
        for (mode_tag, step) in [
            ("unconstrained", &step_unc),
            ("cheap_remat", &step_cheap),
            ("tight_remat", &step_tight),
        ] {
            assert!(
                step.stats().inplace_grad_acc_count > 0,
                "[{label}:{mode_tag}] expected inplace_grad_acc_count > 0"
            );
            assert_eq!(
                step.stats().inplace_grad_acc_count,
                step.autograd().weight_grads.len(),
                "[{label}:{mode_tag}] all trainable params should use in-place grad_acc"
            );

            upload_all_params(step, &param_feeds, stream);
            step.zero_weight_grads(stream).unwrap();
            let x_slice = step
                .upload_input_to_slot(0, "x", f32_as_bytes(&x_vals), stream)
                .unwrap();
            let _ = step
                .upload_seed_grad_to_slot(0, f32_as_bytes(&dy_vals), stream)
                .unwrap();

            let fwd_slices = step
                .run_forward(stream, 0, &HashMap::from([("x".to_string(), x_slice)]))
                .unwrap();
            let gpu_fwd = download_f32(step.arena().arena(), fwd_slices[0], stream);
            let fwd_cmp = compare_f32(&gpu_fwd, &cpu_fwd);
            global_max_abs = global_max_abs.max(fwd_cmp.max_abs_err);
            global_max_rel = global_max_rel.max(fwd_cmp.max_rel_err);
            assert!(
                !fwd_cmp.has_nan_or_inf_mismatch && allclose_f32(&gpu_fwd, &cpu_fwd, 2e-4, 2e-4),
                "[{label}:{mode_tag}] forward mismatch: {fwd_cmp:?}"
            );

            let dx_slices = step.run_backward_input(stream, 0, None).unwrap();
            let gpu_dx = download_f32(step.arena().arena(), dx_slices[0], stream);
            let dx_cmp = compare_f32(&gpu_dx, &cpu_dx["x"]);
            global_max_abs = global_max_abs.max(dx_cmp.max_abs_err);
            global_max_rel = global_max_rel.max(dx_cmp.max_rel_err);
            assert!(
                !dx_cmp.has_nan_or_inf_mismatch && allclose_f32(&gpu_dx, &cpu_dx["x"], 3e-4, 3e-4),
                "[{label}:{mode_tag}] dX mismatch: {dx_cmp:?}"
            );

            let _ = step.run_backward_weight(stream, 0, None).unwrap();
            for wg in &step.autograd().weight_grads {
                let sl = step.weight_grad_slice(&wg.target_name).unwrap();
                let gpu_dw = download_f32(step.arena().arena(), sl, stream);
                let dw_cmp = compare_f32(&gpu_dw, &cpu_dw[&wg.target_name]);
                global_max_abs = global_max_abs.max(dw_cmp.max_abs_err);
                global_max_rel = global_max_rel.max(dw_cmp.max_rel_err);
                assert!(
                    !dw_cmp.has_nan_or_inf_mismatch
                        && allclose_f32(&gpu_dw, &cpu_dw[&wg.target_name], 5e-4, 5e-4),
                    "[{label}:{mode_tag}] dW '{}' mismatch: {dw_cmp:?}",
                    wg.target_name
                );
            }
        }
    }

    println!(
        "[phase6_verify:pretrain_q4_ste] PASS max_abs={global_max_abs:.3e} max_rel={global_max_rel:.3e}"
    );
}

// ============================================================================
// 2. GPU vs CPU QLoRA (r=8, frozen Q4 + F32 LoRA) + SeedGrad::Input + AdamW
// ============================================================================

#[test]
fn verify_gpu_vs_cpu_qlora_seed_input_and_adamw_states() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();

    let (b, d, h, rank) = (37usize, 64usize, 96usize, 8usize);
    let (forward, out_id, q4_names) = build_qlora_ffn_stack(2, b, d, h, rank);
    let param_feeds = build_param_feeds(&forward, 200);

    let ag_cfg = AutogradConfig::qlora(out_id)
        .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
        .with_seed_input("dy")
        .with_accumulate_weight_grads(true);
    let plan_cfg = TrainingPlanConfig::new(ag_cfg, 256 * 1024 * 1024, TargetArch::Sm61)
        .with_num_slots(2)
        .with_adamw_states(true)
        .with_cheap_remat_threshold(Some(0.25));
    let step = PlannedTrainingStep::compile(&ctx, &forward, plan_cfg).unwrap();

    // Verify frozen Q4 base weights are excluded from weight_grads
    for qname in &q4_names {
        assert!(
            step.weight_grad_slice(qname).is_none(),
            "frozen Q4 weight '{qname}' must not have a weight_grad in QLoRA"
        );
    }
    assert!(step.stats().inplace_grad_acc_count > 0);
    assert_eq!(
        step.stats().inplace_grad_acc_count,
        step.autograd().weight_grads.len()
    );

    // Verify exact AdamW optimizer_region sizing: 2 * sum(align_up(wg.byte_size, 256))
    let expected_opt_bytes: usize = step
        .autograd()
        .weight_grads
        .iter()
        .map(|wg| align_up(wg.meta.byte_size(), DEFAULT_ALIGN) * 2)
        .sum();
    assert!(expected_opt_bytes > 0);
    assert_eq!(step.stats().optimizer_bytes, expected_opt_bytes);
    assert_eq!(step.optimizer_region().len, expected_opt_bytes);

    // Prepare 2 distinct microbatches for slots 0 and 1
    let ref_ag = differentiate(
        &forward,
        &AutogradConfig::qlora(out_id)
            .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
            .with_seed_input("dy")
            .with_accumulate_weight_grads(false),
    )
    .unwrap();

    let x_mbs = [det_f32(b * d, 301, 0.35), det_f32(b * d, 302, 0.35)];
    let dy_mbs = [det_f32(b * d, 401, 0.25), det_f32(b * d, 402, 0.25)];

    let mut exp_fwds = Vec::new();
    let mut exp_dxs = Vec::new();
    let mut exp_dw_acc: HashMap<String, Vec<f32>> = step
        .autograd()
        .weight_grads
        .iter()
        .map(|wg| (wg.target_name.clone(), vec![0.0f32; wg.meta.numel()]))
        .collect();

    for mb in 0..2 {
        let mut feeds = param_feeds.clone();
        feeds.insert(
            "x".into(),
            TensorData::from_f32(vec![b, d], &x_mbs[mb]).unwrap(),
        );
        let dy_td = TensorData::from_f32(vec![b, d], &dy_mbs[mb]).unwrap();
        let (f_o, dx_m, dw_m) = eval_autograd_cpu(&forward, &ref_ag, &feeds, "dy", &dy_td);
        exp_fwds.push(f_o);
        exp_dxs.push(dx_m["x"].clone());
        for (k, v) in dw_m {
            let acc = exp_dw_acc.get_mut(&k).unwrap();
            for (a, x) in acc.iter_mut().zip(v) {
                *a += x;
            }
        }
    }

    // Execute both slots on GPU using per-slot upload_seed_grad_to_slot
    upload_all_params(&step, &param_feeds, stream);
    step.zero_weight_grads(stream).unwrap();

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;

    for slot in 0..2 {
        let x_sl = step
            .upload_input_to_slot(slot, "x", f32_as_bytes(&x_mbs[slot]), stream)
            .unwrap();
        let seed_sl = step
            .upload_seed_grad_to_slot(slot, f32_as_bytes(&dy_mbs[slot]), stream)
            .unwrap();
        assert_eq!(step.slot_seed_slice(slot).unwrap(), Some(seed_sl));

        let fwd_out = step
            .run_forward(stream, slot, &HashMap::from([("x".to_string(), x_sl)]))
            .unwrap();
        let gpu_fwd = download_f32(step.arena().arena(), fwd_out[0], stream);
        let cmp = compare_f32(&gpu_fwd, &exp_fwds[slot]);
        max_abs = max_abs.max(cmp.max_abs_err);
        max_rel = max_rel.max(cmp.max_rel_err);
        assert!(
            !cmp.has_nan_or_inf_mismatch && allclose_f32(&gpu_fwd, &exp_fwds[slot], 2e-4, 2e-4),
            "[qlora slot {slot}] fwd mismatch: {cmp:?}"
        );
    }

    for (slot, exp_dx) in exp_dxs.iter().enumerate() {
        let dx_out = step.run_backward_input(stream, slot, None).unwrap();
        let gpu_dx = download_f32(step.arena().arena(), dx_out[0], stream);
        let cmp = compare_f32(&gpu_dx, exp_dx);
        max_abs = max_abs.max(cmp.max_abs_err);
        max_rel = max_rel.max(cmp.max_rel_err);
        assert!(
            !cmp.has_nan_or_inf_mismatch && allclose_f32(&gpu_dx, exp_dx, 3e-4, 3e-4),
            "[qlora slot {slot}] dX mismatch: {cmp:?}"
        );
    }

    for slot in 0..2 {
        let _ = step.run_backward_weight(stream, slot, None).unwrap();
    }

    for wg in &step.autograd().weight_grads {
        let sl = step.weight_grad_slice(&wg.target_name).unwrap();
        let gpu_dw = download_f32(step.arena().arena(), sl, stream);
        let cmp = compare_f32(&gpu_dw, &exp_dw_acc[&wg.target_name]);
        max_abs = max_abs.max(cmp.max_abs_err);
        max_rel = max_rel.max(cmp.max_rel_err);
        assert!(
            !cmp.has_nan_or_inf_mismatch
                && allclose_f32(&gpu_dw, &exp_dw_acc[&wg.target_name], 4e-4, 4e-4),
            "[qlora] accumulated dW '{}' mismatch: {cmp:?} (gpu[..4]={:?}, exp[..4]={:?})",
            wg.target_name,
            &gpu_dw[..gpu_dw.len().min(4)],
            &exp_dw_acc[&wg.target_name][..exp_dw_acc[&wg.target_name].len().min(4)]
        );
    }

    println!("[phase6_verify:qlora_adamw] PASS max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
}

// ============================================================================
// 3. Multi-Slot (K=4) Pipeline 1F1B / Zero-Bubble Isolation & Zero-Bump Test
// ============================================================================

#[test]
fn verify_multislot_k4_1f1b_zero_bubble_isolation_and_zero_bump() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();

    let (b, d, h) = (37usize, 64usize, 96usize);
    let (forward, out_id) = build_pretrain_q4_ste_stack(3, b, d, h, 32);
    let param_feeds = build_param_feeds(&forward, 500);

    let ag_cfg = AutogradConfig::pretrain_q4_ste(out_id)
        .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
        .with_seed_input("dy")
        .with_accumulate_weight_grads(true);

    let step_k1 = PlannedTrainingStep::compile(
        &ctx,
        &forward,
        TrainingPlanConfig::new(ag_cfg.clone(), 256 * 1024 * 1024, TargetArch::Sm61)
            .with_num_slots(1)
            .with_cheap_remat_threshold(Some(0.25)),
    )
    .unwrap();
    let step_k4 = PlannedTrainingStep::compile(
        &ctx,
        &forward,
        TrainingPlanConfig::new(ag_cfg, 256 * 1024 * 1024, TargetArch::Sm61)
            .with_num_slots(4)
            .with_cheap_remat_threshold(Some(0.25)),
    )
    .unwrap();

    // Prepare 5 distinct microbatches (mb = 0..5)
    let x_mbs: Vec<Vec<f32>> = (0..5)
        .map(|mb| det_f32(b * d, 600 + mb * 17, 0.35))
        .collect();
    let dy_mbs: Vec<Vec<f32>> = (0..5)
        .map(|mb| det_f32(b * d, 700 + mb * 23, 0.25))
        .collect();

    // Clean single-slot (K=1) reference runs for each microbatch
    upload_all_params(&step_k1, &param_feeds, stream);
    let mut ref_fwd: Vec<Vec<f32>> = Vec::with_capacity(5);
    let mut ref_dx: Vec<Vec<f32>> = Vec::with_capacity(5);
    let mut ref_dw_sum: HashMap<String, Vec<f32>> = step_k1
        .autograd()
        .weight_grads
        .iter()
        .map(|wg| (wg.target_name.clone(), vec![0.0f32; wg.meta.numel()]))
        .collect();

    for mb in 0..5 {
        step_k1.zero_weight_grads(stream).unwrap();
        let x_sl = step_k1
            .upload_input_to_slot(0, "x", f32_as_bytes(&x_mbs[mb]), stream)
            .unwrap();
        let _ = step_k1
            .upload_seed_grad_to_slot(0, f32_as_bytes(&dy_mbs[mb]), stream)
            .unwrap();
        let f_out = step_k1
            .run_forward(stream, 0, &HashMap::from([("x".to_string(), x_sl)]))
            .unwrap();
        ref_fwd.push(download_f32(step_k1.arena().arena(), f_out[0], stream));

        let dx_out = step_k1.run_backward_input(stream, 0, None).unwrap();
        ref_dx.push(download_f32(step_k1.arena().arena(), dx_out[0], stream));

        let _ = step_k1.run_backward_weight(stream, 0, None).unwrap();
        for wg in &step_k1.autograd().weight_grads {
            let sl = step_k1.weight_grad_slice(&wg.target_name).unwrap();
            let dw = download_f32(step_k1.arena().arena(), sl, stream);
            let acc = ref_dw_sum.get_mut(&wg.target_name).unwrap();
            for (a, v) in acc.iter_mut().zip(dw) {
                *a += v;
            }
        }
    }

    // Interleaved K=4 1F1B / Zero-Bubble schedule:
    // F(0,mb0), F(1,mb1), F(2,mb2), F(3,mb3),
    // B(0), W(0), B(1), F(0,mb4), W(1), B(2), W(2), B(3), W(3), B(0), W(0)
    upload_all_params(&step_k4, &param_feeds, stream);
    step_k4.zero_weight_grads(stream).unwrap();

    let run_f = |slot: usize, mb: usize| -> Vec<f32> {
        let x_sl = step_k4
            .upload_input_to_slot(slot, "x", f32_as_bytes(&x_mbs[mb]), stream)
            .unwrap();
        let _ = step_k4
            .upload_seed_grad_to_slot(slot, f32_as_bytes(&dy_mbs[mb]), stream)
            .unwrap();
        let outs = step_k4
            .run_forward(stream, slot, &HashMap::from([("x".to_string(), x_sl)]))
            .unwrap();
        download_f32(step_k4.arena().arena(), outs[0], stream)
    };
    let run_b = |slot: usize| -> Vec<f32> {
        let outs = step_k4.run_backward_input(stream, slot, None).unwrap();
        download_f32(step_k4.arena().arena(), outs[0], stream)
    };
    let run_w = |slot: usize| {
        let _ = step_k4.run_backward_weight(stream, slot, None).unwrap();
    };

    let mut got_fwd: Vec<Option<Vec<f32>>> = vec![None; 5];
    let mut got_dx: Vec<Option<Vec<f32>>> = vec![None; 5];

    got_fwd[0] = Some(run_f(0, 0));
    got_fwd[1] = Some(run_f(1, 1));
    got_fwd[2] = Some(run_f(2, 2));
    got_fwd[3] = Some(run_f(3, 3));
    got_dx[0] = Some(run_b(0));
    run_w(0);
    got_dx[1] = Some(run_b(1));
    got_fwd[4] = Some(run_f(0, 4)); // Reuses slot 0 while W(1) is pending and slots 2,3 are live!
    run_w(1);
    got_dx[2] = Some(run_b(2));
    run_w(2);
    got_dx[3] = Some(run_b(3));
    run_w(3);
    got_dx[4] = Some(run_b(0));
    run_w(0);

    // Assert BIT-EXACT (0.0 max diff!) forward and dX across all 5 microbatches
    for mb in 0..5 {
        let gf = got_fwd[mb].as_ref().unwrap();
        let f_cmp = compare_f32(gf, &ref_fwd[mb]);
        assert_eq!(
            f_cmp.max_abs_err, 0.0,
            "[1F1B mb={mb}] forward not bit-exact vs K=1: {f_cmp:?}"
        );
        assert!(
            gf.iter()
                .zip(&ref_fwd[mb])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "[1F1B mb={mb}] forward bit pattern mismatch vs K=1"
        );

        let gd = got_dx[mb].as_ref().unwrap();
        let dx_cmp = compare_f32(gd, &ref_dx[mb]);
        assert_eq!(
            dx_cmp.max_abs_err, 0.0,
            "[1F1B mb={mb}] dX not bit-exact vs K=1: {dx_cmp:?}"
        );
        assert!(
            gd.iter()
                .zip(&ref_dx[mb])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "[1F1B mb={mb}] dX bit pattern mismatch vs K=1"
        );
    }

    // Assert accumulated dW matches exact sum of 5 independent K=1 runs
    let mut max_dw_diff = 0.0f32;
    for wg in &step_k4.autograd().weight_grads {
        let sl = step_k4.weight_grad_slice(&wg.target_name).unwrap();
        let got_dw = download_f32(step_k4.arena().arena(), sl, stream);
        let exp_dw = &ref_dw_sum[&wg.target_name];
        let cmp = compare_f32(&got_dw, exp_dw);
        max_dw_diff = max_dw_diff.max(cmp.max_abs_err);
        assert!(
            !cmp.has_nan_or_inf_mismatch && allclose_f32(&got_dw, exp_dw, 1e-6, 1e-6),
            "[1F1B] accumulated dW '{}' mismatch vs 5x K=1 sum: {cmp:?}",
            wg.target_name
        );
    }

    // Run 10 consecutive steps verifying zero bump growth / constant static VRAM footprint
    let initial_used = step_k4.arena().arena().used();
    let initial_cap = step_k4.arena().arena().capacity();
    assert_eq!(initial_cap, step_k4.stats().total_vram_bytes);

    for iter in 0..10 {
        step_k4.zero_weight_grads(stream).unwrap();
        for s in 0..4 {
            let x_sl = step_k4
                .upload_input_to_slot(s, "x", f32_as_bytes(&x_mbs[s]), stream)
                .unwrap();
            let _ = step_k4
                .upload_seed_grad_to_slot(s, f32_as_bytes(&dy_mbs[s]), stream)
                .unwrap();
            let _ = step_k4
                .run_forward(stream, s, &HashMap::from([("x".to_string(), x_sl)]))
                .unwrap();
        }
        for s in 0..4 {
            let _ = step_k4.run_backward_input(stream, s, None).unwrap();
            let _ = step_k4.run_backward_weight(stream, s, None).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(
            step_k4.arena().arena().used(),
            initial_used,
            "VRAM arena bump cursor grew on step {iter}"
        );
        assert_eq!(
            step_k4.arena().arena().capacity(),
            initial_cap,
            "VRAM arena capacity changed on step {iter}"
        );
    }

    println!(
        "[phase6_verify:k4_1f1b_isolation] PASS fwd/dx_diff=0.0(bit-exact) dw_sum_max_diff={max_dw_diff:.3e} 10-step_vram={}B",
        initial_cap
    );
}

// ============================================================================
// 4. OOB VRAM Canary Guard Checks via CompiledGraph::execute_planned
// ============================================================================

const CANARY_BYTES: usize = 256;

fn deadbeef_canary() -> Vec<u8> {
    let word = 0xDEAD_BEEFu32.to_le_bytes();
    let mut out = Vec::with_capacity(CANARY_BYTES);
    for _ in 0..(CANARY_BYTES / 4) {
        out.extend_from_slice(&word);
    }
    out
}

fn alloc_canary_strip(
    arena: &mut VramArena,
    stream: &GpuStream,
    pattern: &[u8],
    label: String,
    canaries: &mut Vec<(String, BufferSlice)>,
) {
    let sl = arena.alloc_aligned(CANARY_BYTES).unwrap();
    unsafe {
        arena.copy_htod_async(sl, pattern, stream).unwrap();
    }
    canaries.push((label, sl));
}

fn run_oob_canary_check_for_graph(
    ctx: &DeviceContext,
    forward: &Graph,
    out_id: NodeId,
    label: &str,
) -> (usize, usize) {
    let stream = ctx.compute_stream();
    let num_slots = 4usize;

    let ag = differentiate(
        forward,
        &AutogradConfig::pretrain_q4_ste(out_id)
            .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
            .with_seed_input("dy")
            .with_accumulate_weight_grads(true),
    )
    .unwrap();
    let fwd_with_saved = ag.forward_with_saved_outputs(forward).unwrap();

    let fwd_compiled = CompiledGraph::compile(ctx, &fwd_with_saved, TargetArch::Sm61).unwrap();
    let dx_compiled = CompiledGraph::compile(ctx, &ag.backward_input, TargetArch::Sm61).unwrap();
    let dw_compiled = CompiledGraph::compile(ctx, &ag.backward_weight, TargetArch::Sm61).unwrap();

    let fwd_ext: HashSet<NodeId> = ag.saved_tensors.iter().map(|s| s.forward_id).collect();
    let fwd_plan = fwd_compiled
        .plan_memory_with_options(&FusedMemoryPlanOptions {
            align: DEFAULT_ALIGN,
            external_outputs: fwd_ext,
            inplace_aliases: HashMap::new(),
        })
        .unwrap();

    let dx_ext: HashSet<NodeId> = ag.bridge_grads.iter().map(|b| b.dx_output_id).collect();
    let dx_plan = dx_compiled
        .plan_memory_with_options(&FusedMemoryPlanOptions {
            align: DEFAULT_ALIGN,
            external_outputs: dx_ext,
            inplace_aliases: HashMap::new(),
        })
        .unwrap();

    let mut dw_ext = HashSet::new();
    let mut dw_inplace = HashMap::new();
    for wg in &ag.weight_grads {
        dw_ext.insert(wg.backward_output_id);
        if let Some(acc_id) = wg.acc_input_id {
            dw_inplace.insert(wg.backward_output_id, acc_id);
        }
    }
    let dw_plan = dw_compiled
        .plan_memory_with_options(&FusedMemoryPlanOptions {
            align: DEFAULT_ALIGN,
            external_outputs: dw_ext,
            inplace_aliases: dw_inplace,
        })
        .unwrap();

    let transient_peak = fwd_plan
        .transient_bytes
        .max(dx_plan.transient_bytes)
        .max(dw_plan.transient_bytes);

    let pattern = deadbeef_canary();
    let mut arena = VramArena::new(ctx, 64 * 1024 * 1024).unwrap();
    let mut canaries: Vec<(String, BufferSlice)> = Vec::new();

    // 1. Weights & grad_acc region with flanking 256B 0xDEADBEEF canary strips
    alloc_canary_strip(
        &mut arena,
        stream,
        &pattern,
        format!("{label}:pre_weights"),
        &mut canaries,
    );
    let param_feeds = build_param_feeds(forward, 800);
    let mut param_slices: HashMap<String, BufferSlice> = HashMap::new();
    for pid in forward.parameters() {
        if let Op::Parameter { name, .. } = &forward.node(pid).op {
            let bytes = param_feeds[name].as_bytes();
            let sl = arena.alloc_aligned(bytes.len()).unwrap();
            unsafe {
                arena.copy_htod_async(sl, bytes, stream).unwrap();
            }
            param_slices.insert(name.clone(), sl);
        }
    }
    alloc_canary_strip(
        &mut arena,
        stream,
        &pattern,
        format!("{label}:post_weights_pre_grad_acc"),
        &mut canaries,
    );

    let mut grad_acc_slices: HashMap<String, BufferSlice> = HashMap::new();
    for wg in &ag.weight_grads {
        let bytes = wg.meta.byte_size();
        let sl = arena.alloc_aligned(bytes).unwrap();
        arena.memset_zero_async(sl, stream).unwrap();
        grad_acc_slices.insert(wg.target_name.clone(), sl);
    }
    alloc_canary_strip(
        &mut arena,
        stream,
        &pattern,
        format!("{label}:post_grad_acc"),
        &mut canaries,
    );

    // 2. Four activation slots (0..4), EACH flanked by 256B 0xDEADBEEF canary strips!
    let x_node = forward.inputs()[0];
    let x_meta = forward.meta(x_node);
    let x_shape = x_meta.shape.clone();
    let x_numel = x_meta.numel();
    let dy_bytes = forward.meta(out_id).byte_size();

    let mut slot_x: Vec<BufferSlice> = Vec::with_capacity(num_slots);
    let mut slot_dy: Vec<BufferSlice> = Vec::with_capacity(num_slots);
    let mut slot_saved: Vec<HashMap<NodeId, BufferSlice>> = Vec::with_capacity(num_slots);
    let mut slot_bridge: Vec<HashMap<NodeId, BufferSlice>> = Vec::with_capacity(num_slots);

    for s in 0..num_slots {
        alloc_canary_strip(
            &mut arena,
            stream,
            &pattern,
            format!("{label}:pre_slot_{s}"),
            &mut canaries,
        );

        let x_vals = det_f32(x_numel, 900 + s * 11, 0.35);
        let x_sl = arena.alloc_aligned(x_vals.len() * 4).unwrap();
        unsafe {
            arena
                .copy_htod_async(x_sl, f32_as_bytes(&x_vals), stream)
                .unwrap();
        }
        slot_x.push(x_sl);

        let dy_vals = det_f32(dy_bytes / 4, 950 + s * 13, 0.25);
        let dy_sl = arena.alloc_aligned(dy_bytes).unwrap();
        unsafe {
            arena
                .copy_htod_async(dy_sl, f32_as_bytes(&dy_vals), stream)
                .unwrap();
        }
        slot_dy.push(dy_sl);

        let mut saved_map = HashMap::new();
        for spec in &ag.saved_tensors {
            let sl = arena.alloc_aligned(spec.meta.byte_size()).unwrap();
            saved_map.insert(spec.forward_id, sl);
        }
        slot_saved.push(saved_map);

        let mut bridge_map = HashMap::new();
        for bg in &ag.bridge_grads {
            let sl = arena.alloc_aligned(bg.meta.byte_size()).unwrap();
            bridge_map.insert(bg.forward_node_id, sl);
        }
        slot_bridge.push(bridge_map);

        alloc_canary_strip(
            &mut arena,
            stream,
            &pattern,
            format!("{label}:post_slot_{s}"),
            &mut canaries,
        );
    }

    // 3. Transient scratchpad flanked by leading & trailing 256B 0xDEADBEEF canary strips
    alloc_canary_strip(
        &mut arena,
        stream,
        &pattern,
        format!("{label}:pre_transient"),
        &mut canaries,
    );
    let scratch = arena.alloc_aligned(transient_peak).unwrap();
    alloc_canary_strip(
        &mut arena,
        stream,
        &pattern,
        format!("{label}:post_transient"),
        &mut canaries,
    );
    stream.synchronize().unwrap();

    let used_before = arena.used();

    // Execute Forward across all 4 slots using `CompiledGraph::execute_planned`
    for s in 0..num_slots {
        let mut feeds = HashMap::new();
        for node in fwd_with_saved.nodes() {
            match &node.op {
                Op::Input { name } if name == "x" => {
                    feeds.insert(node.id, slot_x[s]);
                }
                Op::Parameter { name, .. } => {
                    feeds.insert(node.id, param_slices[name]);
                }
                _ => {}
            }
        }
        let _ = fwd_compiled
            .execute_planned(&arena, scratch, &fwd_plan, stream, &feeds, &slot_saved[s])
            .unwrap();
    }

    // Execute dX across all 4 slots using `CompiledGraph::execute_planned`
    for s in 0..num_slots {
        let mut feeds = HashMap::new();
        for node in ag.backward_input.nodes() {
            match &node.op {
                Op::Parameter { name, .. } => {
                    feeds.insert(node.id, param_slices[name]);
                }
                Op::Input { name } => {
                    let sl = if name == "x" {
                        slot_x[s]
                    } else if name == "dy" {
                        slot_dy[s]
                    } else if let Some(rest) = name.strip_prefix("__saved_") {
                        let id = NodeId(rest.parse().unwrap());
                        slot_saved[s][&id]
                    } else {
                        panic!("unexpected dX input '{name}'");
                    };
                    feeds.insert(node.id, sl);
                }
                _ => {}
            }
        }
        let mut ext_targets = HashMap::new();
        for bg in &ag.bridge_grads {
            ext_targets.insert(bg.dx_output_id, slot_bridge[s][&bg.forward_node_id]);
        }
        let _ = dx_compiled
            .execute_planned(&arena, scratch, &dx_plan, stream, &feeds, &ext_targets)
            .unwrap();
    }

    // Execute dW across all 4 slots using `CompiledGraph::execute_planned`
    for s in 0..num_slots {
        let mut feeds = HashMap::new();
        for node in ag.backward_weight.nodes() {
            match &node.op {
                Op::Parameter { name, .. } => {
                    feeds.insert(node.id, param_slices[name]);
                }
                Op::Input { name } => {
                    let sl = if name == "x" {
                        slot_x[s]
                    } else if name == "dy" {
                        slot_dy[s]
                    } else if let Some(rest) = name.strip_prefix("__saved_") {
                        let id = NodeId(rest.parse().unwrap());
                        slot_saved[s][&id]
                    } else if let Some(rest) = name.strip_prefix("__bridge_grad_") {
                        let id = NodeId(rest.parse().unwrap());
                        slot_bridge[s][&id]
                    } else if let Some(pname) = name.strip_prefix("grad_acc_") {
                        grad_acc_slices[pname]
                    } else {
                        panic!("unexpected dW input '{name}'");
                    };
                    feeds.insert(node.id, sl);
                }
                _ => {}
            }
        }
        let mut ext_targets = HashMap::new();
        for wg in &ag.weight_grads {
            ext_targets.insert(wg.backward_output_id, grad_acc_slices[&wg.target_name]);
        }
        let _ = dw_compiled
            .execute_planned(&arena, scratch, &dw_plan, stream, &feeds, &ext_targets)
            .unwrap();
    }

    stream.synchronize().unwrap();
    assert_eq!(arena.used(), used_before, "[{label}] execute_planned bumped arena");

    // Verify 0 corrupted bytes across EVERY canary strip!
    let mut corrupted_bytes = 0usize;
    for (cname, cslice) in &canaries {
        let mut rb = vec![0u8; CANARY_BYTES];
        unsafe {
            arena.copy_dtoh_async(&mut rb, *cslice, stream).unwrap();
        }
        stream.synchronize().unwrap();
        let bad = rb
            .iter()
            .zip(pattern.iter())
            .filter(|(a, b)| a != b)
            .count();
        corrupted_bytes += bad;
        assert_eq!(
            bad, 0,
            "[{label}] OOB canary corruption detected in '{cname}': {bad}/{CANARY_BYTES} bytes corrupted!"
        );
    }
    assert_eq!(corrupted_bytes, 0);

    // Sanity check that accumulated dW matches CPU sum for this odd-shaped graph
    let ref_ag = differentiate(
        forward,
        &AutogradConfig::pretrain_q4_ste(out_id)
            .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
            .with_seed_input("dy")
            .with_accumulate_weight_grads(false),
    )
    .unwrap();
    let mut exp_dw_acc: HashMap<String, Vec<f32>> = ag
        .weight_grads
        .iter()
        .map(|wg| (wg.target_name.clone(), vec![0.0f32; wg.meta.numel()]))
        .collect();
    for s in 0..num_slots {
        let x_vals = det_f32(x_numel, 900 + s * 11, 0.35);
        let dy_vals = det_f32(dy_bytes / 4, 950 + s * 13, 0.25);
        let mut feeds = param_feeds.clone();
        feeds.insert(
            "x".into(),
            TensorData::from_f32(x_shape.clone(), &x_vals).unwrap(),
        );
        let dy_td = TensorData::from_f32(forward.meta(out_id).shape.clone(), &dy_vals).unwrap();
        let (_, _, dw_m) = eval_autograd_cpu(forward, &ref_ag, &feeds, "dy", &dy_td);
        for (k, v) in dw_m {
            let acc = exp_dw_acc.get_mut(&k).unwrap();
            for (a, x) in acc.iter_mut().zip(v) {
                *a += x;
            }
        }
    }
    for wg in &ag.weight_grads {
        let gpu_dw = download_f32(&arena, grad_acc_slices[&wg.target_name], stream);
        let cmp = compare_f32(&gpu_dw, &exp_dw_acc[&wg.target_name]);
        assert!(
            !cmp.has_nan_or_inf_mismatch
                && allclose_f32(&gpu_dw, &exp_dw_acc[&wg.target_name], 5e-4, 5e-4),
            "[{label}] canaried dW '{}' mismatch: {cmp:?}",
            wg.target_name
        );
    }

    (canaries.len(), canaries.len() * CANARY_BYTES)
}

#[test]
fn verify_oob_vram_canary_guards_planned_execution() {
    let ctx = DeviceContext::new(0).expect("CUDA init");

    // 1. All-odd prime dimensions F32 stack: B=37, D=53, H=71 (2 layers, K=4 slots)
    let (fwd_f32, out_f32) = build_f32_ffn_stack(2, 37, 53, 71);
    let (c1, b1) = run_oob_canary_check_for_graph(&ctx, &fwd_f32, out_f32, "odd_f32_37x53x71");

    // 2. Odd-batch Q4(g32) STE stack: B=37, D=64, H=96 (2 layers, K=4 slots)
    let (fwd_q4, out_q4) = build_pretrain_q4_ste_stack(2, 37, 64, 96, 32);
    let (c2, b2) = run_oob_canary_check_for_graph(&ctx, &fwd_q4, out_q4, "odd_q4g32_37x64x96");

    println!(
        "[phase6_verify:oob_canaries] PASS guards={} bytes={} corrupted=0",
        c1 + c2,
        b1 + b2
    );
}

// ============================================================================
// 5. sm_61 + sm_52 JIT & 0-Spill / 0-Stack-Frame Gate
// ============================================================================

#[test]
fn verify_sm52_and_sm61_jit_zero_spills_rematerialized_step() {
    let ctx = DeviceContext::new(0).expect("CUDA init");

    // 1. Rematerialized 4-layer 4-bit Pretrain STE (tight budget forcing Gemm checkpointing)
    let (fwd_ste, out_ste) = build_pretrain_q4_ste_stack(4, 37, 64, 96, 32);
    let ag_ste = AutogradConfig::pretrain_q4_ste(out_ste)
        .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
        .with_seed_input("dy")
        .with_accumulate_weight_grads(true);

    let unc = PlannedTrainingStep::compile(
        &ctx,
        &fwd_ste,
        TrainingPlanConfig::new(ag_ste.clone(), 256 * 1024 * 1024, TargetArch::Sm61)
            .with_num_slots(2),
    )
    .unwrap();
    let discardable: usize = unc
        .autograd()
        .saved_tensors
        .iter()
        .map(|s| align_up(s.meta.byte_size(), DEFAULT_MEMORY_ALIGN) * 2)
        .sum();
    let tight_budget = unc
        .stats()
        .total_vram_bytes
        .saturating_sub((discardable * 80) / 100);

    let mut total_kernels_sm61 = 0usize;
    let mut total_kernels_sm52 = 0usize;

    for arch in [TargetArch::Sm61, TargetArch::Sm52] {
        let step = PlannedTrainingStep::compile(
            &ctx,
            &fwd_ste,
            TrainingPlanConfig::new(ag_ste.clone(), tight_budget, arch)
                .with_num_slots(2)
                .with_cheap_remat_threshold(Some(0.25)),
        )
        .unwrap_or_else(|e| panic!("rematerialized STE compile failed for {arch}: {e}"));

        assert!(step.stats().remat_decisions_count > 0);
        assert!(step.stats().total_vram_bytes <= tight_budget);
        assert!(
            step.remat_result()
                .decisions
                .iter()
                .any(|d| matches!(fwd_ste.node(d.discarded_forward_id).op, Op::Gemm { .. })),
            "[{arch}] expected Gemm checkpointing in rematerialized STE step"
        );
        assert_step_zero_spills(&step, &format!("ste_remat_{arch}"));

        let kcount = step.forward_graph().kernel_stats().len()
            + step.backward_input_graph().kernel_stats().len()
            + step.backward_weight_graph().kernel_stats().len();
        if arch == TargetArch::Sm61 {
            total_kernels_sm61 += kcount;
        } else {
            total_kernels_sm52 += kcount;
        }
    }

    // 2. Rematerialized 2-layer QLoRA (r=8) + AdamW states on both sm_61 & sm_52
    let (fwd_qlora, out_qlora, _) = build_qlora_ffn_stack(2, 37, 64, 96, 8);
    let ag_qlora = AutogradConfig::qlora(out_qlora)
        .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
        .with_seed_input("dy")
        .with_accumulate_weight_grads(true);

    for arch in [TargetArch::Sm61, TargetArch::Sm52] {
        let step = PlannedTrainingStep::compile(
            &ctx,
            &fwd_qlora,
            TrainingPlanConfig::new(ag_qlora.clone(), 256 * 1024 * 1024, arch)
                .with_num_slots(2)
                .with_adamw_states(true)
                .with_cheap_remat_threshold(Some(0.25)),
        )
        .unwrap_or_else(|e| panic!("rematerialized QLoRA compile failed for {arch}: {e}"));

        assert!(step.stats().remat_decisions_count > 0);
        assert_step_zero_spills(&step, &format!("qlora_remat_{arch}"));

        let kcount = step.forward_graph().kernel_stats().len()
            + step.backward_input_graph().kernel_stats().len()
            + step.backward_weight_graph().kernel_stats().len();
        if arch == TargetArch::Sm61 {
            total_kernels_sm61 += kcount;
        } else {
            total_kernels_sm52 += kcount;
        }
    }

    println!(
        "[phase6_verify:jit_zero_spills] PASS sm_61_kernels={total_kernels_sm61} sm_52_kernels={total_kernels_sm52} spills=0B stack=0B"
    );
}
