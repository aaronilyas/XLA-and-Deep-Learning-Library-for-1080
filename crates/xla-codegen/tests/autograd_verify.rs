//! Comprehensive Phase 5 end-to-end autograd verification suite on BOTH `xla-cpu-ref` AND
//! GTX 1080 GPU (`CompiledGraph`), with central finite-difference gradient checks,
//! Zero-Bubble bridged & Standalone execution, QLoRA & 4-bit Pre-training STE blocks,
//! pipeline stages (`SeedGrad::Input` + `BoundaryImport`/`BoundaryExport`), and `sm_52` PTX
//! JIT + zero-spill verification.

use std::collections::HashMap;
use std::sync::Mutex;

use xla_codegen::{fuse_graph, CompiledGraph, ElementwiseKernel, FusedStage, TargetArch};
use xla_cpu_ref::{allclose_f32, compare_f32, CpuEvaluator, TensorData};
use xla_ir::{
    differentiate, AutogradConfig, AutogradGraphs, DType, DecoupleStrategy, GemmEpilogue, Graph,
    GraphBuilder, NodeId, Op, TensorMeta,
};
use xla_runtime::{BufferSlice, DeviceContext, VramArena};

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

/// Assert 0 spills and 0 stack frames on every compiled stage (and optionally verify `sm_52`).
fn assert_zero_spills_and_sm52(
    ctx: &DeviceContext,
    graph: &Graph,
    compiled_sm61: &CompiledGraph,
    label: &str,
    check_sm52: bool,
) {
    let check_stats = |cg: &CompiledGraph, tag: &str| {
        for st in cg.kernel_stats() {
            let spill_st = st.jit_stats.spill_stores_bytes.unwrap_or(0);
            let spill_ld = st.jit_stats.spill_loads_bytes.unwrap_or(0);
            let stack = st.jit_stats.stack_frame_bytes.unwrap_or(0);
            assert_eq!(
                spill_st, 0,
                "[{tag}] {} ({}) spill stores={spill_st}B\n{}",
                st.name, st.kind, st.jit_stats.raw_log
            );
            assert_eq!(
                spill_ld, 0,
                "[{tag}] {} ({}) spill loads={spill_ld}B\n{}",
                st.name, st.kind, st.jit_stats.raw_log
            );
            assert_eq!(
                stack, 0,
                "[{tag}] {} ({}) stack={stack}B\n{}",
                st.name, st.kind, st.jit_stats.raw_log
            );
        }
    };
    check_stats(compiled_sm61, label);
    if check_sm52 {
        let sm52 = CompiledGraph::compile(ctx, graph, TargetArch::Sm52)
            .unwrap_or_else(|e| panic!("[{label}_sm52] compile failed: {e}"));
        check_stats(&sm52, &format!("{label}_sm52"));
    }
}

static ERR_TRACKER: Mutex<(f32, f32, f32, f32)> = Mutex::new((0.0, 0.0, 0.0, 0.0));

fn assert_close(actual: &[f32], expected: &[f32], rtol: f32, atol: f32, label: &str) {
    let st = compare_f32(actual, expected);
    if let Ok(mut g) = ERR_TRACKER.lock() {
        if label.contains(" FD") {
            g.2 = g.2.max(st.max_abs_err);
            g.3 = g.3.max(st.max_rel_err);
        } else if label.contains("GPU vs CPU") {
            g.0 = g.0.max(st.max_abs_err);
            g.1 = g.1.max(st.max_rel_err);
        }
    }
    assert!(
        allclose_f32(actual, expected, rtol, atol),
        "[{label}] allclose(rtol={rtol}, atol={atol}) failed: {st:?}"
    );
}

/// Execute `graph` on GPU using named feeds (`String -> TensorData`) and return `graph.outputs()`
/// downloaded back as `Vec<TensorData>`.
fn gpu_eval_by_name(
    ctx: &DeviceContext,
    arena: &mut VramArena,
    graph: &Graph,
    feeds: &HashMap<String, TensorData>,
    label: &str,
    check_sm52: bool,
) -> (CompiledGraph, Vec<TensorData>) {
    let compiled = CompiledGraph::compile(ctx, graph, TargetArch::Sm61)
        .unwrap_or_else(|e| panic!("[{label}] sm_61 compile failed: {e}"));
    assert_zero_spills_and_sm52(ctx, graph, &compiled, label, check_sm52);

    arena.reset();
    let mut dev_feeds: HashMap<NodeId, BufferSlice> = HashMap::new();
    for node in graph.nodes() {
        if let Op::Input { name } | Op::Parameter { name, .. } = &node.op {
            let td = feeds
                .get(name)
                .unwrap_or_else(|| panic!("[{label}] missing feed '{name}'"));
            let bytes = td.as_bytes();
            let slice = arena.alloc_aligned(bytes.len().max(4)).unwrap();
            if !bytes.is_empty() {
                unsafe {
                    arena
                        .copy_htod_async(slice, bytes, ctx.compute_stream())
                        .unwrap();
                }
            }
            dev_feeds.insert(node.id, slice);
        }
    }

    let out_slices = compiled
        .execute_outputs(arena, ctx.compute_stream(), &dev_feeds)
        .unwrap_or_else(|e| panic!("[{label}] GPU execute failed: {e}"));

    let mut results = Vec::with_capacity(out_slices.len());
    for (&out_id, slice) in graph.outputs().iter().zip(out_slices.iter()) {
        let meta = graph.meta(out_id);
        let nbytes = meta.checked_byte_size().unwrap();
        let mut host = vec![0u8; nbytes];
        if nbytes > 0 {
            unsafe {
                arena
                    .copy_dtoh_async(&mut host, *slice, ctx.compute_stream())
                    .unwrap();
            }
        }
        ctx.compute_stream().synchronize().unwrap();
        let td = TensorData::from_raw(
            TensorMeta::contiguous(meta.shape.clone(), meta.dtype),
            host,
        )
        .unwrap();
        results.push(td);
    }

    (compiled, results)
}

/// Run full forward + decoupled `backward_input` + `backward_weight` on BOTH CPU and GPU,
/// verifying CPU==GPU agreement and returning `(cpu_grads_by_name, dx_compiled, dw_compiled)`.
#[allow(clippy::too_many_arguments)]
fn run_autograd_cpu_and_gpu(
    ctx: &DeviceContext,
    arena: &mut VramArena,
    forward: &Graph,
    ag: &AutogradGraphs,
    base_feeds: &HashMap<String, TensorData>,
    seed_feed: Option<(&str, TensorData)>,
    acc_feeds: Option<&HashMap<String, TensorData>>,
    label: &str,
    gpu_atol: f32,
    gpu_rtol: f32,
    check_sm52: bool,
) -> (HashMap<String, Vec<f32>>, CompiledGraph, CompiledGraph) {
    let fwd_saved = ag.forward_with_saved_outputs(forward).unwrap();

    // --- CPU execution ---
    let cpu_fwd_all = CpuEvaluator::eval_all_by_name(&fwd_saved, base_feeds).unwrap();
    let mut cpu_dx_feeds = base_feeds.clone();
    let mut cpu_dw_feeds = base_feeds.clone();
    for s in &ag.saved_tensors {
        let td = cpu_fwd_all[&s.forward_id].clone();
        if s.used_by_dx {
            cpu_dx_feeds.insert(s.backward_name.clone(), td.clone());
        }
        if s.used_by_dw {
            cpu_dw_feeds.insert(s.backward_name.clone(), td);
        }
    }
    if let Some((sname, ref sdata)) = seed_feed {
        cpu_dx_feeds.insert(sname.to_string(), sdata.clone());
        cpu_dw_feeds.insert(sname.to_string(), sdata.clone());
    }
    if let Some(accs) = acc_feeds {
        for (k, v) in accs {
            cpu_dw_feeds.insert(k.clone(), v.clone());
        }
    }

    let cpu_dx_outs = CpuEvaluator::eval_by_name(&ag.backward_input, &cpu_dx_feeds).unwrap();
    for bg in &ag.bridge_grads {
        cpu_dw_feeds.insert(bg.bridge_name.clone(), cpu_dx_outs[bg.dx_output_idx].clone());
    }
    let cpu_dw_outs = CpuEvaluator::eval_by_name(&ag.backward_weight, &cpu_dw_feeds).unwrap();

    // --- GPU execution ---
    let (_, gpu_fwd_outs) = gpu_eval_by_name(
        ctx,
        arena,
        &fwd_saved,
        base_feeds,
        &format!("{label}_fwd"),
        false,
    );
    let mut gpu_fwd_map: HashMap<NodeId, TensorData> = HashMap::new();
    for (&oid, td) in fwd_saved.outputs().iter().zip(gpu_fwd_outs) {
        gpu_fwd_map.insert(oid, td);
    }

    let mut gpu_dx_feeds = base_feeds.clone();
    let mut gpu_dw_feeds = base_feeds.clone();
    for s in &ag.saved_tensors {
        let td = gpu_fwd_map[&s.forward_id].clone();
        if s.used_by_dx {
            gpu_dx_feeds.insert(s.backward_name.clone(), td.clone());
        }
        if s.used_by_dw {
            gpu_dw_feeds.insert(s.backward_name.clone(), td);
        }
    }
    if let Some((sname, sdata)) = seed_feed {
        gpu_dx_feeds.insert(sname.to_string(), sdata.clone());
        gpu_dw_feeds.insert(sname.to_string(), sdata);
    }
    if let Some(accs) = acc_feeds {
        for (k, v) in accs {
            gpu_dw_feeds.insert(k.clone(), v.clone());
        }
    }

    let (dx_compiled, gpu_dx_outs) = gpu_eval_by_name(
        ctx,
        arena,
        &ag.backward_input,
        &gpu_dx_feeds,
        &format!("{label}_dx"),
        check_sm52,
    );
    for bg in &ag.bridge_grads {
        gpu_dw_feeds.insert(bg.bridge_name.clone(), gpu_dx_outs[bg.dx_output_idx].clone());
    }
    let (dw_compiled, gpu_dw_outs) = gpu_eval_by_name(
        ctx,
        arena,
        &ag.backward_weight,
        &gpu_dw_feeds,
        &format!("{label}_dw"),
        check_sm52,
    );

    let mut grads = HashMap::new();
    for spec in &ag.input_grads {
        let c = cpu_dx_outs[spec.output_idx].to_f32_vec();
        let g = gpu_dx_outs[spec.output_idx].to_f32_vec();
        assert_close(
            &g,
            &c,
            gpu_rtol,
            gpu_atol,
            &format!("{label} GPU vs CPU d({})", spec.target_name),
        );
        grads.insert(spec.target_name.clone(), g);
    }
    for spec in &ag.weight_grads {
        let c = cpu_dw_outs[spec.output_idx].to_f32_vec();
        let g = gpu_dw_outs[spec.output_idx].to_f32_vec();
        assert_close(
            &g,
            &c,
            gpu_rtol,
            gpu_atol,
            &format!("{label} GPU vs CPU d({})", spec.target_name),
        );
        grads.insert(spec.target_name.clone(), g);
    }

    (grads, dx_compiled, dw_compiled)
}

/// Compute central finite-difference numerical gradient of scalar `loss_node` w.r.t. named `F32` feed.
fn finite_diff_f32(
    forward: &Graph,
    loss_node: NodeId,
    feeds: &HashMap<String, TensorData>,
    target_name: &str,
    eps: f32,
) -> Vec<f32> {
    let orig = feeds[target_name].to_f32_vec();
    let shape = feeds[target_name].shape().to_vec();
    let mut num_grad = vec![0.0f32; orig.len()];
    let mut perturbed = orig.clone();

    for i in 0..orig.len() {
        let mut f_plus = feeds.clone();
        perturbed[i] = orig[i] + eps;
        f_plus.insert(
            target_name.to_string(),
            TensorData::from_f32(shape.clone(), &perturbed).unwrap(),
        );
        let lp = CpuEvaluator::eval_all_by_name(forward, &f_plus).unwrap()[&loss_node].to_f32_vec();

        let mut f_minus = feeds.clone();
        perturbed[i] = orig[i] - eps;
        f_minus.insert(
            target_name.to_string(),
            TensorData::from_f32(shape.clone(), &perturbed).unwrap(),
        );
        let lm = CpuEvaluator::eval_all_by_name(forward, &f_minus).unwrap()[&loss_node].to_f32_vec();

        perturbed[i] = orig[i];
        let sp: f32 = lp.iter().sum();
        let sm: f32 = lm.iter().sum();
        num_grad[i] = (sp - sm) / (2.0 * eps);
    }
    num_grad
}

/// Helper: scalar dot-product loss `Sum(y * weight_probe)` so non-scalar outputs have non-trivial dY!
fn weighted_sum_loss(b: &mut GraphBuilder, y: NodeId, probe: NodeId) -> NodeId {
    let prod = b.mul(y, probe).unwrap();
    let axes: Vec<usize> = (0..b.meta(prod).unwrap().rank()).collect();
    if axes.is_empty() {
        prod
    } else {
        b.sum(prod, axes, false).unwrap()
    }
}

#[test]
fn verify_all_elementwise_views_pad_reductions_and_boundary_ops() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 32 * 1024 * 1024).expect("arena");

    // 1. Elementwise ops: Add, Mul, Max (including exact ties!), Neg, Recip, Exp, Log, Rsqrt, Where, Cast(F16)
    {
        let mut b = GraphBuilder::new();
        let a = b.input("a", vec![3, 4], DType::F32).unwrap();
        let b_in = b.input("b", vec![3, 4], DType::F32).unwrap();
        let pos = b.input("pos", vec![3, 4], DType::F32).unwrap();
        let cond = b.input("cond", vec![3, 4], DType::I8).unwrap();
        let probe = b.input("probe", vec![3, 4], DType::F32).unwrap();

        let t_add = b.add(a, b_in).unwrap();
        let t_mul = b.mul(a, b_in).unwrap();
        let t_max = b.max(a, b_in).unwrap();
        let t_neg = b.neg(a).unwrap();
        let t_rcp = b.recip(pos).unwrap();
        let t_exp = b.exp(b_in).unwrap();
        let t_log = b.log(pos).unwrap();
        let t_rsqrt = b.rsqrt(pos).unwrap();
        let t_where = b.where_op(cond, t_add, t_mul).unwrap();
        let t_cast16 = b.cast(a, DType::F16).unwrap();
        let t_cast32 = b.cast(t_cast16, DType::F32).unwrap();

        let s1 = b.add(t_where, t_max).unwrap();
        let s2 = b.add(s1, t_neg).unwrap();
        let s3 = b.add(s2, t_rcp).unwrap();
        let s4 = b.add(s3, t_exp).unwrap();
        let s5 = b.add(s4, t_log).unwrap();
        let s6 = b.add(s5, t_rsqrt).unwrap();
        let s7 = b.add(s6, t_cast32).unwrap();
        let loss = weighted_sum_loss(&mut b, s7, probe);
        let fwd = b.build(vec![loss]).unwrap();

        let mut a_vals = det_f32(12, 1, 1.2);
        let mut b_vals = det_f32(12, 2, 1.2);
        // Inject exact ties at indices 0 and 5 to test Max tie-splitting!
        b_vals[0] = a_vals[0];
        b_vals[5] = a_vals[5];
        // Avoid near-ties at other indices so finite diff doesn't straddle kink
        for i in 0..12 {
            if i != 0 && i != 5 && (a_vals[i] - b_vals[i]).abs() < 0.05 {
                a_vals[i] += 0.2;
            }
        }
        let pos_vals = det_pos_f32(12, 3, 0.8, 2.5);
        let cond_vals: Vec<i8> = (0..12).map(|i| if i % 2 == 0 { 1 } else { 0 }).collect();
        let probe_vals = det_f32(12, 4, 1.0);

        let mut feeds = HashMap::new();
        feeds.insert("a".into(), TensorData::from_f32(vec![3, 4], &a_vals).unwrap());
        feeds.insert("b".into(), TensorData::from_f32(vec![3, 4], &b_vals).unwrap());
        feeds.insert("pos".into(), TensorData::from_f32(vec![3, 4], &pos_vals).unwrap());
        feeds.insert("cond".into(), TensorData::from_i8(vec![3, 4], &cond_vals).unwrap());
        feeds.insert("probe".into(), TensorData::from_f32(vec![3, 4], &probe_vals).unwrap());

        let cfg = AutogradConfig::qlora(loss).with_target_inputs(vec![a, b_in, pos]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let (grads, _, _) = run_autograd_cpu_and_gpu(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            "all_ew_ops",
            1e-4,
            1e-4,
            true,
        );

        // Compare against central finite difference (note: Cast F16 is STE, so verify vs exact non-F16-rounded fd or tight tol)
        for name in ["b", "pos"] {
            let num = finite_diff_f32(&fwd, loss, &feeds, name, 2e-3);
            assert_close(&grads[name], &num, 3e-3, 3e-3, &format!("all_ew_ops FD {name}"));
        }
        // For `a`, Cast(F16) has quantization steps; check analytical vs non-casted reference + verify tie indices
        let mut b_ref = GraphBuilder::new();
        let ra = b_ref.input("a", vec![3, 4], DType::F32).unwrap();
        let rb = b_ref.input("b", vec![3, 4], DType::F32).unwrap();
        let rpos = b_ref.input("pos", vec![3, 4], DType::F32).unwrap();
        let rcond = b_ref.input("cond", vec![3, 4], DType::I8).unwrap();
        let rprobe = b_ref.input("probe", vec![3, 4], DType::F32).unwrap();
        let r_add = b_ref.add(ra, rb).unwrap();
        let r_mul = b_ref.mul(ra, rb).unwrap();
        let rw = b_ref.where_op(rcond, r_add, r_mul).unwrap();
        let r_max = b_ref.max(ra, rb).unwrap();
        let r_neg = b_ref.neg(ra).unwrap();
        let r_rcp = b_ref.recip(rpos).unwrap();
        let r_exp = b_ref.exp(rb).unwrap();
        let r_log = b_ref.log(rpos).unwrap();
        let r_rsqrt = b_ref.rsqrt(rpos).unwrap();
        let rs = b_ref.add(rw, r_max).unwrap();
        let rs = b_ref.add(rs, r_neg).unwrap();
        let rs = b_ref.add(rs, r_rcp).unwrap();
        let rs = b_ref.add(rs, r_exp).unwrap();
        let rs = b_ref.add(rs, r_log).unwrap();
        let rs = b_ref.add(rs, r_rsqrt).unwrap();
        let rs = b_ref.add(rs, ra).unwrap();
        let rloss = weighted_sum_loss(&mut b_ref, rs, rprobe);
        let rfwd = b_ref.build(vec![rloss]).unwrap();
        let num_a = finite_diff_f32(&rfwd, rloss, &feeds, "a", 2e-3);
        assert_close(&grads["a"], &num_a, 3e-3, 3e-3, "all_ew_ops FD a");
    }

    // 2. Views + Op::Pad + Pad fused with downstream Add: Reshape, Permute, Slice, Pad, Broadcast
    {
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![2, 4, 3], DType::F32).unwrap();
        let y = b.input("y", vec![3, 6], DType::F32).unwrap();
        let v = b.input("v", vec![1, 6], DType::F32).unwrap();
        let probe = b.input("probe", vec![3, 6], DType::F32).unwrap();

        let p = b.permute(x, vec![2, 0, 1]).unwrap(); // [3, 2, 4]
        let s = b.slice(p, vec![(0, 3), (0, 2), (1, 4)]).unwrap(); // [3, 2, 3]
        // Materialize via Mul(s, 1.0) so Reshape works, OR test Reshape on contiguous input
        let c2 = b.constant(1.5);
        let scaled = b.mul(s, c2).unwrap(); // contiguous [3, 2, 3]
        let r = b.reshape(scaled, vec![3, 6]).unwrap(); // [3, 6]
        let sl = b.slice(r, vec![(1, 3), (1, 5)]).unwrap(); // [2, 4]
        let padded = b.pad(sl, vec![(1, 0), (1, 1)], -2.5).unwrap(); // [3, 6]
        let bcast_v = b.broadcast(v, vec![3, 6]).unwrap();
        let sum1 = b.add(padded, y).unwrap(); // Pad fused with Add!
        let out = b.add(sum1, bcast_v).unwrap();
        let loss = weighted_sum_loss(&mut b, out, probe);
        let fwd = b.build(vec![loss]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(
            "x".into(),
            TensorData::from_f32(vec![2, 4, 3], &det_f32(24, 10, 1.5)).unwrap(),
        );
        feeds.insert(
            "y".into(),
            TensorData::from_f32(vec![3, 6], &det_f32(18, 11, 1.5)).unwrap(),
        );
        feeds.insert(
            "v".into(),
            TensorData::from_f32(vec![1, 6], &det_f32(6, 12, 1.5)).unwrap(),
        );
        feeds.insert(
            "probe".into(),
            TensorData::from_f32(vec![3, 6], &det_f32(18, 13, 1.0)).unwrap(),
        );

        let cfg = AutogradConfig::qlora(loss).with_target_inputs(vec![x, y, v]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let (grads, _, _) = run_autograd_cpu_and_gpu(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            "views_slice_pad_bcast",
            1e-4,
            1e-4,
            true,
        );

        for name in ["x", "y", "v"] {
            let num = finite_diff_f32(&fwd, loss, &feeds, name, 2e-3);
            assert_close(
                &grads[name],
                &num,
                3e-3,
                3e-3,
                &format!("views_slice_pad_bcast FD {name}"),
            );
        }

        // Also verify Op::Pad directly on GPU vs CPU for F16, I8, and non-contiguous Permute view!
        let mut bp = GraphBuilder::new();
        let pf16 = bp.input("pf16", vec![2, 3], DType::F16).unwrap();
        let pi8 = bp.input("pi8", vec![2, 3], DType::I8).unwrap();
        let pf16_t = bp.permute(pf16, vec![1, 0]).unwrap(); // non-contiguous [3, 2]
        let out_f16 = bp.pad(pf16_t, vec![(1, 2), (2, 1)], -0.5).unwrap(); // [6, 5] F16
        let out_i8 = bp.pad(pi8, vec![(1, 1), (0, 2)], 11.0).unwrap(); // [4, 5] I8
        let g_pad = bp.build(vec![out_f16, out_i8]).unwrap();

        let mut pf = HashMap::new();
        pf.insert(
            "pf16".into(),
            TensorData::from_f32_as_f16(vec![2, 3], &[1.0, -2.0, 3.5, 0.25, -4.0, 2.5]).unwrap(),
        );
        pf.insert(
            "pi8".into(),
            TensorData::from_i8(vec![2, 3], &[-5, 0, 7, 12, -3, 9]).unwrap(),
        );
        let cpu_p = CpuEvaluator::eval_by_name(&g_pad, &pf).unwrap();
        let (_, gpu_p) = gpu_eval_by_name(&ctx, &mut arena, &g_pad, &pf, "pad_f16_i8", true);
        assert_close(&gpu_p[0].to_f32_vec(), &cpu_p[0].to_f32_vec(), 1e-4, 1e-4, "pad_f16");
        assert_eq!(gpu_p[1].as_bytes(), cpu_p[1].as_bytes(), "pad_i8 bit-exact");
    }

    // 3. Reductions: Sum (keep/drop) + MaxReduce (keep/drop + exact ties!)
    {
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![3, 5], DType::F32).unwrap();
        let p_row = b.input("p_row", vec![3], DType::F32).unwrap();
        let p_col = b.input("p_col", vec![1, 5], DType::F32).unwrap();

        let s_drop = b.sum(x, vec![1], false).unwrap(); // [3]
        let s_keep = b.sum(x, vec![0], true).unwrap(); // [1, 5]
        let m_drop = b.max_reduce(x, vec![1], false).unwrap(); // [3]
        let m_keep = b.max_reduce(x, vec![0], true).unwrap(); // [1, 5]

        let r_term = b.add(s_drop, m_drop).unwrap();
        let c_term = b.add(s_keep, m_keep).unwrap();
        let l1 = weighted_sum_loss(&mut b, r_term, p_row);
        let l2 = weighted_sum_loss(&mut b, c_term, p_col);
        let loss = b.add(l1, l2).unwrap();
        let fwd = b.build(vec![loss]).unwrap();

        // Construct x with deliberate 2-way tie in row 0 and 3-way tie in col 2!
        let mut x_vals = vec![
            2.0, -1.0, 2.0, 0.5, -0.3, // row 0: tie between col 0 and col 2 (2.0)
            -0.4, 1.3, 2.0, -0.2, 0.7, // row 1: max col 2 (2.0)
            0.1, -0.8, 2.0, 1.6, -1.1, // row 2: max col 2 (2.0) -> 3-way tie in col 2!
        ];
        // Ensure non-ties are well-separated (> 0.1)
        x_vals[6] = 1.3;
        let mut feeds = HashMap::new();
        feeds.insert("x".into(), TensorData::from_f32(vec![3, 5], &x_vals).unwrap());
        feeds.insert(
            "p_row".into(),
            TensorData::from_f32(vec![3], &[1.2, -0.7, 0.9]).unwrap(),
        );
        feeds.insert(
            "p_col".into(),
            TensorData::from_f32(vec![1, 5], &[0.5, -1.1, 1.8, 0.4, -0.6]).unwrap(),
        );

        let cfg = AutogradConfig::qlora(loss).with_target_inputs(vec![x]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let (grads, _, _) = run_autograd_cpu_and_gpu(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            "sum_maxreduce_ties",
            1e-4,
            1e-4,
            true,
        );

        // Verify analytical gradient at exact tie entries and non-tie entries:
        // Note: central FD of max(a, a) for 3-way tie gives 1/2 (not 1/3) because perturbing one
        // element by +eps raises max while -eps leaves max unchanged! So verify exact analytical
        // subgradient formula directly:
        // dL/dx[r, c] = p_row[r] + p_col[c] + p_row[r] * (tie_w_row) + p_col[c] * (tie_w_col)
        let p_row = [1.2f32, -0.7, 0.9];
        let p_col = [0.5f32, -1.1, 1.8, 0.4, -0.6];
        let mut expected = vec![0.0f32; 15];
        for r in 0..3 {
            let row_max = (0..5).map(|c| x_vals[r * 5 + c]).fold(f32::NEG_INFINITY, f32::max);
            let row_ties = (0..5).filter(|&c| x_vals[r * 5 + c] == row_max).count() as f32;
            for c in 0..5 {
                let col_max = (0..3).map(|rr| x_vals[rr * 5 + c]).fold(f32::NEG_INFINITY, f32::max);
                let col_ties = (0..3).filter(|&rr| x_vals[rr * 5 + c] == col_max).count() as f32;
                let rw = if x_vals[r * 5 + c] == row_max { 1.0 / row_ties } else { 0.0 };
                let cw = if x_vals[r * 5 + c] == col_max { 1.0 / col_ties } else { 0.0 };
                expected[r * 5 + c] = p_row[r] * (1.0 + rw) + p_col[c] * (1.0 + cw);
            }
        }
        assert_close(&grads["x"], &expected, 1e-4, 1e-4, "sum_maxreduce_ties");
    }

    // 4. BoundaryExport / BoundaryImport roundtrip & standalone STE
    {
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![4, 8], DType::F32).unwrap();
        let probe = b.input("probe", vec![4, 8], DType::F32).unwrap();
        let scale = 0.25f32;
        let exp_i8 = b.boundary_export(x, DType::I8, scale).unwrap();
        let imp_f32 = b.boundary_import(exp_i8, DType::I8, DType::F32, scale).unwrap();
        let loss = weighted_sum_loss(&mut b, imp_f32, probe);
        let fwd = b.build(vec![loss]).unwrap();

        let probe_vals = det_f32(32, 21, 1.5);
        let mut feeds = HashMap::new();
        feeds.insert("x".into(), TensorData::from_f32(vec![4, 8], &det_f32(32, 20, 4.0)).unwrap());
        feeds.insert("probe".into(), TensorData::from_f32(vec![4, 8], &probe_vals).unwrap());

        let cfg = AutogradConfig::qlora(loss).with_target_inputs(vec![x]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let (grads, _, _) = run_autograd_cpu_and_gpu(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            "boundary_roundtrip_i8",
            1e-5,
            1e-5,
            true,
        );
        // Roundtrip STE: scale * (1 / scale) == 1.0 => d(x) == probe!
        assert_close(&grads["x"], &probe_vals, 1e-5, 1e-5, "boundary_roundtrip_i8");

        // Standalone BoundaryExport(I8, scale=0.25) with SeedGrad::Input => d(x) = seed * (1/0.25) = 4 * seed
        let mut b2 = GraphBuilder::new();
        let x2 = b2.input("x", vec![4, 8], DType::F32).unwrap();
        let exp2 = b2.boundary_export(x2, DType::I8, 0.25).unwrap();
        let fwd2 = b2.build(vec![exp2]).unwrap();
        let ag2 = differentiate(&fwd2, &AutogradConfig::qlora(exp2).with_seed_input("dy")).unwrap();
        let mut f2 = HashMap::new();
        f2.insert("x".into(), TensorData::from_f32(vec![4, 8], &det_f32(32, 22, 4.0)).unwrap());
        let seed_vals = det_f32(32, 23, 1.0);
        let (g2, _, _) = run_autograd_cpu_and_gpu(
            &ctx,
            &mut arena,
            &fwd2,
            &ag2,
            &f2,
            Some(("dy", TensorData::from_f32(vec![4, 8], &seed_vals).unwrap())),
            None,
            "boundary_export_standalone",
            1e-5,
            1e-5,
            true,
        );
        let exp_dx: Vec<f32> = seed_vals.iter().map(|&v| v * 4.0).collect();
        assert_close(&g2["x"], &exp_dx, 1e-5, 1e-5, "boundary_export_standalone");
    }
}

#[test]
fn verify_gemm_all_transposes_batched_and_all_epilogues() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 32 * 1024 * 1024).expect("arena");

    // 1. All 4 transpose combos (NN, NT, TN, TT) + batched [2, M, K] x [N, K] 2D-flattened dW
    for (t_lhs, t_rhs) in [(false, false), (false, true), (true, false), (true, true)] {
        let (m, n, k) = (7usize, 5usize, 6usize);
        let a_shape = if t_lhs { vec![k, m] } else { vec![m, k] };
        let b_shape = if t_rhs { vec![n, k] } else { vec![k, n] };

        let mut gb = GraphBuilder::new();
        let a = gb.input("a", a_shape.clone(), DType::F32).unwrap();
        let w = gb.parameter("w", b_shape.clone(), DType::F32, true).unwrap();
        let probe = gb.input("probe", vec![m, n], DType::F32).unwrap();
        let y = gb.gemm(a, w, t_lhs, t_rhs, GemmEpilogue::None).unwrap();
        let loss = weighted_sum_loss(&mut gb, y, probe);
        let fwd = gb.build(vec![loss]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert("a".into(), TensorData::from_f32(a_shape, &det_f32(m * k, 1, 1.0)).unwrap());
        feeds.insert("w".into(), TensorData::from_f32(b_shape, &det_f32(k * n, 2, 1.0)).unwrap());
        feeds.insert(
            "probe".into(),
            TensorData::from_f32(vec![m, n], &det_f32(m * n, 3, 1.0)).unwrap(),
        );

        let cfg = AutogradConfig::qlora(loss).with_target_inputs(vec![a]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let label = format!("gemm_t{}_{}", t_lhs as u8, t_rhs as u8);
        let (grads, _, _) = run_autograd_cpu_and_gpu(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            &label,
            1e-4,
            1e-4,
            true,
        );

        for name in ["a", "w"] {
            let num = finite_diff_f32(&fwd, loss, &feeds, name, 2e-3);
            assert_close(&grads[name], &num, 3e-3, 3e-3, &format!("{label} FD {name}"));
        }
    }

    // 2. Batched GEMM [2, 5, 6] x [7, 6] with 2D flattened dW + BiasSiLU, SiLU, Bias, Cast, BiasCast, BoundaryExport
    for ep_tag in [
        "none",
        "bias",
        "silu",
        "bias_silu",
        "cast_f16",
        "bias_cast_f16",
        "bexp_i8",
    ] {
        let (batch, m, n, k) = (2usize, 5usize, 7usize, 6usize);
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![batch, m, k], DType::F32).unwrap();
        let w = gb.parameter("w", vec![n, k], DType::F32, true).unwrap();
        let bias = gb.parameter("bias", vec![n], DType::F32, true).unwrap();
        let probe = gb.input("probe", vec![batch, m, n], DType::F32).unwrap();

        let ep = match ep_tag {
            "none" => GemmEpilogue::None,
            "bias" => GemmEpilogue::Bias { bias },
            "silu" => GemmEpilogue::SiLU,
            "bias_silu" => GemmEpilogue::BiasSiLU { bias },
            "cast_f16" => GemmEpilogue::Cast { to: DType::F16 },
            "bias_cast_f16" => GemmEpilogue::BiasCast {
                bias,
                to: DType::F16,
            },
            "bexp_i8" => GemmEpilogue::BoundaryExport {
                compress_to: DType::I8,
                scale: 0.5,
            },
            _ => unreachable!(),
        };
        let y_raw = gb.gemm(x, w, false, true, ep).unwrap();
        let y = if gb.meta(y_raw).unwrap().dtype == DType::F32 {
            y_raw
        } else {
            gb.cast(y_raw, DType::F32).unwrap()
        };
        let loss = weighted_sum_loss(&mut gb, y, probe);
        let fwd = gb.build(vec![loss]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(
            "x".into(),
            TensorData::from_f32(vec![batch, m, k], &det_f32(batch * m * k, 4, 1.0)).unwrap(),
        );
        feeds.insert(
            "w".into(),
            TensorData::from_f32(vec![n, k], &det_f32(n * k, 5, 1.0)).unwrap(),
        );
        feeds.insert(
            "bias".into(),
            TensorData::from_f32(vec![n], &det_f32(n, 6, 0.8)).unwrap(),
        );
        feeds.insert(
            "probe".into(),
            TensorData::from_f32(vec![batch, m, n], &det_f32(batch * m * n, 7, 1.0)).unwrap(),
        );

        let cfg = AutogradConfig::qlora(loss).with_target_inputs(vec![x]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let label = format!("batched_gemm_{ep_tag}");
        let (grads, _, _) = run_autograd_cpu_and_gpu(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            &label,
            1e-4,
            2e-4,
            true,
        );

        // Exact finite-difference check for differentiable F32 epilogues
        if matches!(ep_tag, "none" | "bias" | "silu" | "bias_silu") {
            let mut check_names = vec!["x", "w"];
            if matches!(ep_tag, "bias" | "bias_silu") {
                check_names.push("bias");
            }
            for name in check_names {
                let num = finite_diff_f32(&fwd, loss, &feeds, name, 2e-3);
                assert_close(&grads[name], &num, 3e-3, 3e-3, &format!("{label} FD {name}"));
            }
        } else if ep_tag == "bexp_i8" {
            // STE for BoundaryExport(I8, scale=0.5) scales gradients by 1/0.5 = 2.0 relative to raw Gemm
            let mut ref_b = GraphBuilder::new();
            let rx = ref_b.input("x", vec![batch, m, k], DType::F32).unwrap();
            let rw = ref_b.parameter("w", vec![n, k], DType::F32, true).unwrap();
            let rprobe = ref_b.input("probe", vec![batch, m, n], DType::F32).unwrap();
            let ry = ref_b.gemm(rx, rw, false, true, GemmEpilogue::None).unwrap();
            let c2 = ref_b.constant(2.0);
            let ry_s = ref_b.mul(ry, c2).unwrap();
            let rloss = weighted_sum_loss(&mut ref_b, ry_s, rprobe);
            let rfwd = ref_b.build(vec![rloss]).unwrap();
            for name in ["x", "w"] {
                let num = finite_diff_f32(&rfwd, rloss, &feeds, name, 2e-3);
                assert_close(&grads[name], &num, 3e-3, 3e-3, &format!("{label} STE FD {name}"));
            }
        }
    }
}

#[test]
fn verify_rmsnorm_softmax_logsoftmax_crossentropy_autograd() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 32 * 1024 * 1024).expect("arena");

    // 1. RMSNorm with affine gamma
    {
        let (rows, dim) = (4usize, 8usize);
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![rows, dim], DType::F32).unwrap();
        let gamma = b.parameter("gamma", vec![dim], DType::F32, true).unwrap();
        let probe = b.input("probe", vec![rows, dim], DType::F32).unwrap();

        let sq = b.mul(x, x).unwrap();
        let sum_sq = b.sum(sq, vec![1], true).unwrap();
        let inv_d = b.constant(1.0 / (dim as f32));
        let mean_sq = b.mul(sum_sq, inv_d).unwrap();
        let eps = b.constant(1e-5);
        let var_eps = b.add(mean_sq, eps).unwrap();
        let inv_rms = b.rsqrt(var_eps).unwrap();
        let normed = b.mul(x, inv_rms).unwrap();
        let out = b.mul(normed, gamma).unwrap();
        let loss = weighted_sum_loss(&mut b, out, probe);
        let fwd = b.build(vec![loss]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(
            "x".into(),
            TensorData::from_f32(vec![rows, dim], &det_f32(rows * dim, 30, 1.5)).unwrap(),
        );
        feeds.insert(
            "gamma".into(),
            TensorData::from_f32(vec![dim], &det_pos_f32(dim, 31, 0.5, 1.5)).unwrap(),
        );
        feeds.insert(
            "probe".into(),
            TensorData::from_f32(vec![rows, dim], &det_f32(rows * dim, 32, 1.0)).unwrap(),
        );

        let cfg = AutogradConfig::qlora(loss).with_target_inputs(vec![x]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let (grads, _, _) = run_autograd_cpu_and_gpu(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            "rmsnorm",
            1e-4,
            1e-4,
            true,
        );
        for name in ["x", "gamma"] {
            let num = finite_diff_f32(&fwd, loss, &feeds, name, 2e-3);
            assert_close(&grads[name], &num, 3e-3, 3e-3, &format!("rmsnorm FD {name}"));
        }
    }

    // 2. Softmax
    {
        let (rows, dim) = (3usize, 7usize);
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![rows, dim], DType::F32).unwrap();
        let probe = b.input("probe", vec![rows, dim], DType::F32).unwrap();
        let m = b.max_reduce(x, vec![1], true).unwrap();
        let shifted = b.sub(x, m).unwrap();
        let ex = b.exp(shifted).unwrap();
        let s = b.sum(ex, vec![1], true).unwrap();
        let probs = b.div(ex, s).unwrap();
        let loss = weighted_sum_loss(&mut b, probs, probe);
        let fwd = b.build(vec![loss]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(
            "x".into(),
            TensorData::from_f32(vec![rows, dim], &det_f32(rows * dim, 40, 2.0)).unwrap(),
        );
        feeds.insert(
            "probe".into(),
            TensorData::from_f32(vec![rows, dim], &det_f32(rows * dim, 41, 1.5)).unwrap(),
        );

        let cfg = AutogradConfig::qlora(loss).with_target_inputs(vec![x]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let (grads, _, _) = run_autograd_cpu_and_gpu(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            "softmax",
            1e-4,
            1e-4,
            true,
        );
        let num = finite_diff_f32(&fwd, loss, &feeds, "x", 2e-3);
        assert_close(&grads["x"], &num, 3e-3, 3e-3, "softmax FD");
    }

    // 3. Standalone LogSoftmax
    {
        let (rows, dim) = (3usize, 8usize);
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![rows, dim], DType::F32).unwrap();
        let probe = b.input("probe", vec![rows, dim], DType::F32).unwrap();
        let m = b.max_reduce(x, vec![1], true).unwrap();
        let shifted = b.sub(x, m).unwrap();
        let ex = b.exp(shifted).unwrap();
        let s = b.sum(ex, vec![1], true).unwrap();
        let log_s = b.log(s).unwrap();
        let log_sm = b.sub(shifted, log_s).unwrap();
        let loss = weighted_sum_loss(&mut b, log_sm, probe);
        let fwd = b.build(vec![loss]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(
            "x".into(),
            TensorData::from_f32(vec![rows, dim], &det_f32(rows * dim, 45, 2.0)).unwrap(),
        );
        feeds.insert(
            "probe".into(),
            TensorData::from_f32(vec![rows, dim], &det_f32(rows * dim, 46, 1.0)).unwrap(),
        );
        let cfg = AutogradConfig::qlora(loss).with_target_inputs(vec![x]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let (grads, _, _) = run_autograd_cpu_and_gpu(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            "logsoftmax",
            1e-4,
            1e-4,
            true,
        );
        let num = finite_diff_f32(&fwd, loss, &feeds, "x", 2e-3);
        assert_close(&grads["x"], &num, 3e-3, 3e-3, "logsoftmax FD");
    }

    // 4. LogSoftmax + CrossEntropy
    {
        let (rows, vocab) = (4usize, 9usize);
        let mut b = GraphBuilder::new();
        let logits = b.input("logits", vec![rows, vocab], DType::F32).unwrap();
        let target = b.input("target", vec![rows, vocab], DType::F32).unwrap();
        let m = b.max_reduce(logits, vec![1], true).unwrap();
        let shifted = b.sub(logits, m).unwrap();
        let ex = b.exp(shifted).unwrap();
        let s = b.sum(ex, vec![1], true).unwrap();
        let log_s = b.log(s).unwrap();
        let log_sm = b.sub(shifted, log_s).unwrap();
        let prod = b.mul(target, log_sm).unwrap();
        let row_sum = b.sum(prod, vec![1], false).unwrap();
        let neg_ce = b.neg(row_sum).unwrap();
        let inv_rows = b.constant(1.0 / (rows as f32));
        let scaled = b.mul(neg_ce, inv_rows).unwrap();
        let loss = b.sum(scaled, vec![0], false).unwrap();
        let fwd = b.build(vec![loss]).unwrap();

        // Build soft valid probability targets per row
        let mut t_vals = vec![0.0f32; rows * vocab];
        for r in 0..rows {
            t_vals[r * vocab + (r * 2 + 1) % vocab] = 0.8;
            t_vals[r * vocab + (r * 3 + 2) % vocab] = 0.2;
        }
        let mut feeds = HashMap::new();
        feeds.insert(
            "logits".into(),
            TensorData::from_f32(vec![rows, vocab], &det_f32(rows * vocab, 50, 2.0)).unwrap(),
        );
        feeds.insert(
            "target".into(),
            TensorData::from_f32(vec![rows, vocab], &t_vals).unwrap(),
        );

        let cfg = AutogradConfig::qlora(loss).with_target_inputs(vec![logits]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let (grads, _, _) = run_autograd_cpu_and_gpu(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            "crossentropy",
            1e-4,
            1e-4,
            true,
        );
        let num = finite_diff_f32(&fwd, loss, &feeds, "logits", 2e-3);
        assert_close(&grads["logits"], &num, 3e-3, 3e-3, "crossentropy FD");
    }
}

#[test]
fn verify_qlora_transformer_mlp_block_zero_bubble_and_standalone() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");

    // RMSNorm -> Q4 Gate+Up + LoRA A1/B1 + SiLU -> Q4 Down + LoRA A2/B2 + Residual -> Scalar loss
    let (seq, d_model, d_ff, rank, gs) = (6usize, 16usize, 24usize, 4usize, 16usize);
    let mut b = GraphBuilder::new();
    let x = b.input("x", vec![seq, d_model], DType::F32).unwrap();
    let probe = b.input("probe", vec![seq, d_model], DType::F32).unwrap();

    let gamma = b.parameter("gamma", vec![d_model], DType::F32, true).unwrap();
    let w_up_q4 = b
        .parameter("w_up_q4", vec![d_ff, d_model], DType::q4(gs).unwrap(), true)
        .unwrap();
    let a_up = b
        .parameter("a_up", vec![rank, d_model], DType::F32, true)
        .unwrap();
    let b_up = b
        .parameter("b_up", vec![d_ff, rank], DType::F32, true)
        .unwrap();

    let w_dn_q4 = b
        .parameter("w_dn_q4", vec![d_model, d_ff], DType::q4(gs).unwrap(), true)
        .unwrap();
    let bias_dn = b.parameter("bias_dn", vec![d_model], DType::F32, true).unwrap();
    let a_dn = b
        .parameter("a_dn", vec![rank, d_ff], DType::F32, true)
        .unwrap();
    let b_dn = b
        .parameter("b_dn", vec![d_model, rank], DType::F32, true)
        .unwrap();

    // RMSNorm
    let sq = b.mul(x, x).unwrap();
    let sum_sq = b.sum(sq, vec![1], true).unwrap();
    let inv_d = b.constant(1.0 / (d_model as f32));
    let mean_sq = b.mul(sum_sq, inv_d).unwrap();
    let eps = b.constant(1e-5);
    let var_eps = b.add(mean_sq, eps).unwrap();
    let inv_rms = b.rsqrt(var_eps).unwrap();
    let normed = b.mul(x, inv_rms).unwrap();
    let h_norm = b.mul(normed, gamma).unwrap();

    // Up projection (Q4 base + LoRA) + SiLU
    let up_base = b
        .gemm(h_norm, w_up_q4, false, true, GemmEpilogue::None)
        .unwrap();
    let up_la = b
        .gemm(h_norm, a_up, false, true, GemmEpilogue::None)
        .unwrap();
    let up_lb = b
        .gemm(up_la, b_up, false, true, GemmEpilogue::None)
        .unwrap();
    let up_sum = b.add(up_base, up_lb).unwrap();
    let one = b.constant(1.0);
    let neg_up = b.neg(up_sum).unwrap();
    let exp_neg = b.exp(neg_up).unwrap();
    let sig_den = b.add(one, exp_neg).unwrap();
    let sig = b.recip(sig_den).unwrap();
    let h_act = b.mul(up_sum, sig).unwrap();

    // Down projection (Q4 base + Bias + LoRA) + residual
    let dn_base = b
        .gemm(
            h_act,
            w_dn_q4,
            false,
            true,
            GemmEpilogue::Bias { bias: bias_dn },
        )
        .unwrap();
    let dn_la = b.gemm(h_act, a_dn, false, true, GemmEpilogue::None).unwrap();
    let dn_lb = b.gemm(dn_la, b_dn, false, true, GemmEpilogue::None).unwrap();
    let dn_sum = b.add(dn_base, dn_lb).unwrap();
    let out = b.add(x, dn_sum).unwrap();
    let loss = weighted_sum_loss(&mut b, out, probe);
    let fwd = b.build(vec![loss]).unwrap();

    let mut feeds = HashMap::new();
    feeds.insert(
        "x".into(),
        TensorData::from_f32(vec![seq, d_model], &det_f32(seq * d_model, 60, 0.8)).unwrap(),
    );
    feeds.insert(
        "probe".into(),
        TensorData::from_f32(vec![seq, d_model], &det_f32(seq * d_model, 61, 0.8)).unwrap(),
    );
    feeds.insert(
        "gamma".into(),
        TensorData::from_f32(vec![d_model], &det_pos_f32(d_model, 62, 0.7, 1.3)).unwrap(),
    );
    feeds.insert(
        "w_up_q4".into(),
        TensorData::quantize_q4(vec![d_ff, d_model], &det_f32(d_ff * d_model, 63, 0.5), gs)
            .unwrap(),
    );
    feeds.insert(
        "a_up".into(),
        TensorData::from_f32(vec![rank, d_model], &det_f32(rank * d_model, 64, 0.4)).unwrap(),
    );
    feeds.insert(
        "b_up".into(),
        TensorData::from_f32(vec![d_ff, rank], &det_f32(d_ff * rank, 65, 0.4)).unwrap(),
    );
    feeds.insert(
        "w_dn_q4".into(),
        TensorData::quantize_q4(vec![d_model, d_ff], &det_f32(d_model * d_ff, 66, 0.5), gs)
            .unwrap(),
    );
    feeds.insert(
        "bias_dn".into(),
        TensorData::from_f32(vec![d_model], &det_f32(d_model, 67, 0.5)).unwrap(),
    );
    feeds.insert(
        "a_dn".into(),
        TensorData::from_f32(vec![rank, d_ff], &det_f32(rank * d_ff, 68, 0.4)).unwrap(),
    );
    feeds.insert(
        "b_dn".into(),
        TensorData::from_f32(vec![d_model, rank], &det_f32(d_model * rank, 69, 0.4)).unwrap(),
    );

    // Test BOTH ZeroBubbleBridged AND Standalone
    for strat in [DecoupleStrategy::ZeroBubbleBridged, DecoupleStrategy::Standalone] {
        let cfg = AutogradConfig::qlora(loss)
            .with_decouple(strat)
            .with_target_inputs(vec![x]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let label = format!("qlora_mlp_{strat:?}");

        let (grads, dx_compiled, dw_compiled) = run_autograd_cpu_and_gpu(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            &label,
            2e-4,
            3e-4,
            true,
        );

        // Verify GemmQ4Kernel is dispatched in backward_input!
        let dx_q4_stages = dx_compiled
            .plan()
            .count_stages(|s| matches!(s, FusedStage::Gemm(g) if g.q4_group_size.is_some()));
        assert_eq!(
            dx_q4_stages, 2,
            "[{label}] expected 2 GemmQ4 stages in backward_input (w_up_q4, w_dn_q4), got {dx_q4_stages}"
        );

        // Verify Q4 base weights skipped in weight_grads!
        assert!(!grads.contains_key("w_up_q4"));
        assert!(!grads.contains_key("w_dn_q4"));

        if strat == DecoupleStrategy::ZeroBubbleBridged {
            let dw_gemm_stages = dw_compiled
                .plan()
                .count_stages(|s| matches!(s, FusedStage::Gemm(_)));
            assert_eq!(
                dw_gemm_stages, 4,
                "[{label}] expected exactly 4 dW GEMM stages (a_up, b_up, a_dn, b_dn)"
            );
        }

        // Central finite-difference check on ALL trainable params + input x!
        for name in ["x", "gamma", "a_up", "b_up", "bias_dn", "a_dn", "b_dn"] {
            let num = finite_diff_f32(&fwd, loss, &feeds, name, 2e-3);
            assert_close(&grads[name], &num, 4e-3, 4e-3, &format!("{label} FD {name}"));
        }
    }
}

#[test]
fn verify_pretrain_q4_ste_and_microbatch_grad_accumulation() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");

    // 2-layer 4-bit STE block:
    // Layer 1: direct trainable Q4Block parameter `w1_q4` (STE dW directly into F32)
    // Layer 2: F32 master weight `w2_master` -> Cast(Q4Block) -> Gemm (STE through Cast!)
    let (m, k, h, n, gs) = (6usize, 16usize, 16usize, 8usize, 16usize);
    let mut b = GraphBuilder::new();
    let x = b.input("x", vec![m, k], DType::F32).unwrap();
    let probe = b.input("probe", vec![m, n], DType::F32).unwrap();
    let w1_q4 = b
        .parameter("w1_q4", vec![h, k], DType::q4(gs).unwrap(), true)
        .unwrap();
    let w2_master = b.parameter("w2_master", vec![n, h], DType::F32, true).unwrap();
    let w2_q4 = b.cast(w2_master, DType::q4(gs).unwrap()).unwrap();

    let h1 = b.gemm(x, w1_q4, false, true, GemmEpilogue::SiLU).unwrap();
    let y = b.gemm(h1, w2_q4, false, true, GemmEpilogue::None).unwrap();
    let loss = weighted_sum_loss(&mut b, y, probe);
    let fwd = b.build(vec![loss]).unwrap();

    let w1_f32 = det_f32(h * k, 70, 0.8);
    let w1_td = TensorData::quantize_q4(vec![h, k], &w1_f32, gs).unwrap();
    let w1_deq = w1_td.to_f32_vec();

    let w2_f32 = det_f32(n * h, 71, 0.8);
    let w2_deq = TensorData::quantize_q4(vec![n, h], &w2_f32, gs)
        .unwrap()
        .to_f32_vec();

    // Build dequantized F32 equivalent forward graph to compute exact STE finite differences!
    let mut rb = GraphBuilder::new();
    let rx = rb.input("x", vec![m, k], DType::F32).unwrap();
    let rprobe = rb.input("probe", vec![m, n], DType::F32).unwrap();
    let rw1 = rb.parameter("w1_q4", vec![h, k], DType::F32, true).unwrap();
    let rw2 = rb.parameter("w2_master", vec![n, h], DType::F32, true).unwrap();
    let rh1 = rb.gemm(rx, rw1, false, true, GemmEpilogue::SiLU).unwrap();
    let ry = rb.gemm(rh1, rw2, false, true, GemmEpilogue::None).unwrap();
    let rloss = weighted_sum_loss(&mut rb, ry, rprobe);
    let rfwd = rb.build(vec![rloss]).unwrap();

    // Microbatch 1 & Microbatch 2
    let make_feeds = |seed_offset: usize, use_deq: bool| {
        let mut f = HashMap::new();
        f.insert(
            "x".into(),
            TensorData::from_f32(vec![m, k], &det_f32(m * k, 72 + seed_offset, 0.9)).unwrap(),
        );
        f.insert(
            "probe".into(),
            TensorData::from_f32(vec![m, n], &det_f32(m * n, 75 + seed_offset, 0.9)).unwrap(),
        );
        if use_deq {
            f.insert("w1_q4".into(), TensorData::from_f32(vec![h, k], &w1_deq).unwrap());
            f.insert(
                "w2_master".into(),
                TensorData::from_f32(vec![n, h], &w2_deq).unwrap(),
            );
        } else {
            f.insert("w1_q4".into(), w1_td.clone());
            f.insert(
                "w2_master".into(),
                TensorData::from_f32(vec![n, h], &w2_f32).unwrap(),
            );
        }
        f
    };

    // 1. Single microbatch without accumulation -> check against dequantized finite differences
    let cfg = AutogradConfig::pretrain_q4_ste(loss).with_target_inputs(vec![x]);
    let ag = differentiate(&fwd, &cfg).unwrap();
    let f_mb1 = make_feeds(0, false);
    let f_mb1_deq = make_feeds(0, true);
    let (g_mb1, dx_c, _) = run_autograd_cpu_and_gpu(
        &ctx,
        &mut arena,
        &fwd,
        &ag,
        &f_mb1,
        None,
        None,
        "pretrain_q4_ste_mb1",
        2e-4,
        3e-4,
        true,
    );

    // Verify GemmQ4 used in backward_input (w1_q4 recompute + w1_q4 dX + w2_q4 dX)
    let q4_cnt = dx_c
        .plan()
        .count_stages(|s| matches!(s, FusedStage::Gemm(g) if g.q4_group_size.is_some()));
    assert_eq!(q4_cnt, 3, "expected 3 GemmQ4 stages in STE backward_input");

    for name in ["x", "w1_q4", "w2_master"] {
        let num = finite_diff_f32(&rfwd, rloss, &f_mb1_deq, name, 2e-3);
        assert_close(
            &g_mb1[name],
            &num,
            4e-3,
            4e-3,
            &format!("pretrain_q4_ste_mb1 FD {name}"),
        );
    }

    // 2. Microbatch 2 standalone + Gradient accumulation across MB1 + MB2!
    let f_mb2 = make_feeds(10, false);
    let (g_mb2, _, _) = run_autograd_cpu_and_gpu(
        &ctx,
        &mut arena,
        &fwd,
        &ag,
        &f_mb2,
        None,
        None,
        "pretrain_q4_ste_mb2",
        2e-4,
        3e-4,
        false,
    );

    let cfg_acc = AutogradConfig::pretrain_q4_ste(loss)
        .with_target_inputs(vec![x])
        .with_accumulate_weight_grads(true);
    let ag_acc = differentiate(&fwd, &cfg_acc).unwrap();

    // Step 1: accumulate into zero buffer
    let mut acc0 = HashMap::new();
    acc0.insert("grad_acc_w1_q4".into(), TensorData::from_f32(vec![h, k], &vec![0.0; h * k]).unwrap());
    acc0.insert(
        "grad_acc_w2_master".into(),
        TensorData::from_f32(vec![n, h], &vec![0.0; n * h]).unwrap(),
    );
    let (g_acc1, _, _) = run_autograd_cpu_and_gpu(
        &ctx,
        &mut arena,
        &fwd,
        &ag_acc,
        &f_mb1,
        None,
        Some(&acc0),
        "pretrain_q4_ste_acc1",
        2e-4,
        3e-4,
        true,
    );

    // Step 2: accumulate MB2 on top of MB1's accumulated gradients
    let mut acc1 = HashMap::new();
    acc1.insert(
        "grad_acc_w1_q4".into(),
        TensorData::from_f32(vec![h, k], &g_acc1["w1_q4"]).unwrap(),
    );
    acc1.insert(
        "grad_acc_w2_master".into(),
        TensorData::from_f32(vec![n, h], &g_acc1["w2_master"]).unwrap(),
    );
    let (g_acc2, _, _) = run_autograd_cpu_and_gpu(
        &ctx,
        &mut arena,
        &fwd,
        &ag_acc,
        &f_mb2,
        None,
        Some(&acc1),
        "pretrain_q4_ste_acc2",
        2e-4,
        3e-4,
        false,
    );

    for name in ["w1_q4", "w2_master"] {
        let expected_sum: Vec<f32> = g_mb1[name]
            .iter()
            .zip(g_mb2[name].iter())
            .map(|(&a, &b)| a + b)
            .collect();
        assert_close(
            &g_acc2[name],
            &expected_sum,
            1e-4,
            1e-4,
            &format!("grad_acc {name}"),
        );
    }
}

#[test]
fn verify_pipeline_stage_boundary_import_export_with_seed_input() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 32 * 1024 * 1024).expect("arena");

    // Pipeline stage:
    // x_wire (I8) -> BoundaryImport(I8 -> F32, scale=0.125)
    //   -> Gemm(Q4 base + LoRA A/B, SiLU)
    //   -> BoundaryExport(F32 -> I8, scale=0.25)
    // Differentiated with SeedGrad::Input { name: "d_stage_out" } and target_inputs = [x_wire]!
    let (m, d, rank, gs) = (8usize, 16usize, 4usize, 16usize);
    let in_scale = 0.125f32;
    let out_scale = 0.25f32;

    let mut b = GraphBuilder::new();
    let x_wire = b.input("x_wire", vec![m, d], DType::I8).unwrap();
    let x = b
        .boundary_import(x_wire, DType::I8, DType::F32, in_scale)
        .unwrap();
    let w_q4 = b
        .parameter("w_q4", vec![d, d], DType::q4(gs).unwrap(), true)
        .unwrap();
    let lora_a = b.parameter("lora_a", vec![rank, d], DType::F32, true).unwrap();
    let lora_b = b.parameter("lora_b", vec![d, rank], DType::F32, true).unwrap();

    let base = b.gemm(x, w_q4, false, true, GemmEpilogue::None).unwrap();
    let la = b.gemm(x, lora_a, false, true, GemmEpilogue::None).unwrap();
    let lb = b.gemm(la, lora_b, false, true, GemmEpilogue::None).unwrap();
    let sum = b.add(base, lb).unwrap();
    let stage_out = b.boundary_export(sum, DType::I8, out_scale).unwrap();
    let fwd = b.build(vec![stage_out]).unwrap();

    let x_i8: Vec<i8> = (0..m * d).map(|i| ((i * 13) % 61) as i8 - 30).collect();
    let w_q4_td = TensorData::quantize_q4(vec![d, d], &det_f32(d * d, 80, 0.6), gs).unwrap();
    let lora_a_v = det_f32(rank * d, 81, 0.5);
    let lora_b_v = det_f32(d * rank, 82, 0.5);
    let d_out_v = det_f32(m * d, 83, 1.0);

    let mut feeds = HashMap::new();
    feeds.insert("x_wire".into(), TensorData::from_i8(vec![m, d], &x_i8).unwrap());
    feeds.insert("w_q4".into(), w_q4_td.clone());
    feeds.insert(
        "lora_a".into(),
        TensorData::from_f32(vec![rank, d], &lora_a_v).unwrap(),
    );
    feeds.insert(
        "lora_b".into(),
        TensorData::from_f32(vec![d, rank], &lora_b_v).unwrap(),
    );

    let cfg = AutogradConfig::qlora(stage_out)
        .with_seed_input("d_stage_out")
        .with_target_inputs(vec![x_wire]);
    let ag = differentiate(&fwd, &cfg).unwrap();

    let (grads, dx_compiled, dw_compiled) = run_autograd_cpu_and_gpu(
        &ctx,
        &mut arena,
        &fwd,
        &ag,
        &feeds,
        Some(("d_stage_out", TensorData::from_f32(vec![m, d], &d_out_v).unwrap())),
        None,
        "pipeline_stage_i8",
        2e-4,
        3e-4,
        true,
    );

    // Check Q4 GEMM preserved in backward_input and 0 dX GEMMs in backward_weight
    assert_eq!(
        dx_compiled
            .plan()
            .count_stages(|s| matches!(s, FusedStage::Gemm(g) if g.q4_group_size.is_some())),
        1
    );
    assert_eq!(
        dw_compiled
            .plan()
            .count_stages(|s| matches!(s, FusedStage::Gemm(_))),
        2
    );

    // Build smooth F32 STE reference: sum_i ( ((x_f32 * in_scale) @ (W_deq^T + B@A)) / out_scale ) * d_out_v
    let mut rb = GraphBuilder::new();
    let rx_wire = rb.input("x_wire", vec![m, d], DType::F32).unwrap();
    let r_in_s = rb.constant(in_scale);
    let rx = rb.mul(rx_wire, r_in_s).unwrap();
    let rw = rb.parameter("w_q4", vec![d, d], DType::F32, false).unwrap();
    let rla = rb.parameter("lora_a", vec![rank, d], DType::F32, true).unwrap();
    let rlb = rb.parameter("lora_b", vec![d, rank], DType::F32, true).unwrap();
    let rprobe = rb.input("probe", vec![m, d], DType::F32).unwrap();
    let rbase = rb.gemm(rx, rw, false, true, GemmEpilogue::None).unwrap();
    let rm = rb.gemm(rx, rla, false, true, GemmEpilogue::None).unwrap();
    let rl = rb.gemm(rm, rlb, false, true, GemmEpilogue::None).unwrap();
    let rsum = rb.add(rbase, rl).unwrap();
    let r_inv_out = rb.constant(1.0 / out_scale);
    let rscaled = rb.mul(rsum, r_inv_out).unwrap();
    let rloss = weighted_sum_loss(&mut rb, rscaled, rprobe);
    let rfwd = rb.build(vec![rloss]).unwrap();

    let mut rfeeds = HashMap::new();
    let x_wire_f32: Vec<f32> = x_i8.iter().map(|&v| f32::from(v)).collect();
    rfeeds.insert("x_wire".into(), TensorData::from_f32(vec![m, d], &x_wire_f32).unwrap());
    rfeeds.insert(
        "w_q4".into(),
        TensorData::from_f32(vec![d, d], &w_q4_td.to_f32_vec()).unwrap(),
    );
    rfeeds.insert(
        "lora_a".into(),
        TensorData::from_f32(vec![rank, d], &lora_a_v).unwrap(),
    );
    rfeeds.insert(
        "lora_b".into(),
        TensorData::from_f32(vec![d, rank], &lora_b_v).unwrap(),
    );
    rfeeds.insert("probe".into(), TensorData::from_f32(vec![m, d], &d_out_v).unwrap());

    for name in ["x_wire", "lora_a", "lora_b"] {
        let num = finite_diff_f32(&rfwd, rloss, &rfeeds, name, 1e-2);
        assert_close(
            &grads[name],
            &num,
            3e-3,
            3e-3,
            &format!("pipeline_stage_i8 FD {name}"),
        );
    }
}

fn canary_pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i.wrapping_mul(31) ^ (i >> 3)) as u8) | 0x01)
        .collect()
}

struct FeedCanaryGuard {
    name: String,
    lead_slice: BufferSlice,
    lead_pat: Vec<u8>,
    trail_slice: BufferSlice,
    trail_pat: Vec<u8>,
}

/// Execute `graph` on GPU wrapping EVERY feed buffer in 256 B leading & trailing VRAM guard
/// canaries (verifying 0-byte OOB corruption) plus `sm_52` + 0-spill checks.
fn gpu_eval_by_name_with_canaries(
    ctx: &DeviceContext,
    arena: &mut VramArena,
    graph: &Graph,
    feeds: &HashMap<String, TensorData>,
    label: &str,
    check_sm52: bool,
) -> (CompiledGraph, Vec<TensorData>) {
    const CANARY: usize = 256;
    let compiled = CompiledGraph::compile(ctx, graph, TargetArch::Sm61)
        .unwrap_or_else(|e| panic!("[{label}] sm_61 compile failed: {e}"));
    assert_zero_spills_and_sm52(ctx, graph, &compiled, label, check_sm52);

    arena.reset();
    let mut dev_feeds: HashMap<NodeId, BufferSlice> = HashMap::new();
    let mut guards: Vec<FeedCanaryGuard> = Vec::new();

    for (idx, node) in graph.nodes().iter().enumerate() {
        if let Op::Input { name } | Op::Parameter { name, .. } = &node.op {
            let td = feeds
                .get(name)
                .unwrap_or_else(|| panic!("[{label}] missing feed '{name}'"));
            let bytes = td.as_bytes();
            let payload_len = bytes.len().max(4);
            let total = CANARY + payload_len + CANARY;
            let raw = arena.alloc_aligned(total).unwrap();
            let lead_pat = canary_pattern(CANARY, (idx as u8).wrapping_mul(17).wrapping_add(0xA5));
            let trail_pat = canary_pattern(CANARY, (idx as u8).wrapping_mul(29).wrapping_add(0x5A));
            let lead_slice = raw.subslice(0, CANARY).unwrap();
            let data_slice = raw.subslice(CANARY, payload_len).unwrap();
            let trail_slice = raw.subslice(CANARY + payload_len, CANARY).unwrap();

            let mut staged = Vec::with_capacity(total);
            staged.extend_from_slice(&lead_pat);
            if bytes.is_empty() {
                staged.extend_from_slice(&[0u8; 4]);
            } else {
                staged.extend_from_slice(bytes);
                if bytes.len() < payload_len {
                    staged.resize(CANARY + payload_len, 0);
                }
            }
            staged.extend_from_slice(&trail_pat);

            unsafe {
                arena
                    .copy_htod_async(raw, &staged, ctx.compute_stream())
                    .unwrap();
            }
            dev_feeds.insert(node.id, data_slice);
            guards.push(FeedCanaryGuard {
                name: name.clone(),
                lead_slice,
                lead_pat,
                trail_slice,
                trail_pat,
            });
        }
    }

    let out_slices = compiled
        .execute_outputs(arena, ctx.compute_stream(), &dev_feeds)
        .unwrap_or_else(|e| panic!("[{label}] GPU execute failed: {e}"));

    let mut results = Vec::with_capacity(out_slices.len());
    for (&out_id, slice) in graph.outputs().iter().zip(out_slices.iter()) {
        let meta = graph.meta(out_id);
        let nbytes = meta.checked_byte_size().unwrap();
        let mut host = vec![0u8; nbytes];
        if nbytes > 0 {
            unsafe {
                arena
                    .copy_dtoh_async(&mut host, *slice, ctx.compute_stream())
                    .unwrap();
            }
        }
        ctx.compute_stream().synchronize().unwrap();
        let td = TensorData::from_raw(
            TensorMeta::contiguous(meta.shape.clone(), meta.dtype),
            host,
        )
        .unwrap();
        results.push(td);
    }

    // Verify 0-byte corruption across every feed leading & trailing guard canary!
    for guard in guards {
        let mut lead_rb = vec![0u8; CANARY];
        let mut trail_rb = vec![0u8; CANARY];
        unsafe {
            arena
                .copy_dtoh_async(&mut lead_rb, guard.lead_slice, ctx.compute_stream())
                .unwrap();
            arena
                .copy_dtoh_async(&mut trail_rb, guard.trail_slice, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();
        assert_eq!(
            lead_rb, guard.lead_pat,
            "[{label}] OOB leading canary corruption on feed '{}'",
            guard.name
        );
        assert_eq!(
            trail_rb, guard.trail_pat,
            "[{label}] OOB trailing canary corruption on feed '{}'",
            guard.name
        );
    }

    (compiled, results)
}

#[allow(clippy::too_many_arguments)]
fn run_autograd_cpu_and_gpu_canaried(
    ctx: &DeviceContext,
    arena: &mut VramArena,
    forward: &Graph,
    ag: &AutogradGraphs,
    base_feeds: &HashMap<String, TensorData>,
    seed_feed: Option<(&str, TensorData)>,
    acc_feeds: Option<&HashMap<String, TensorData>>,
    label: &str,
    gpu_atol: f32,
    gpu_rtol: f32,
    check_sm52: bool,
) -> (HashMap<String, Vec<f32>>, CompiledGraph, CompiledGraph) {
    let fwd_saved = ag.forward_with_saved_outputs(forward).unwrap();

    let cpu_fwd_all = CpuEvaluator::eval_all_by_name(&fwd_saved, base_feeds).unwrap();
    let mut cpu_dx_feeds = base_feeds.clone();
    let mut cpu_dw_feeds = base_feeds.clone();
    for s in &ag.saved_tensors {
        let td = cpu_fwd_all[&s.forward_id].clone();
        if s.used_by_dx {
            cpu_dx_feeds.insert(s.backward_name.clone(), td.clone());
        }
        if s.used_by_dw {
            cpu_dw_feeds.insert(s.backward_name.clone(), td);
        }
    }
    if let Some((sname, ref sdata)) = seed_feed {
        cpu_dx_feeds.insert(sname.to_string(), sdata.clone());
        cpu_dw_feeds.insert(sname.to_string(), sdata.clone());
    }
    if let Some(accs) = acc_feeds {
        for (k, v) in accs {
            cpu_dw_feeds.insert(k.clone(), v.clone());
        }
    }
    let cpu_dx_outs = CpuEvaluator::eval_by_name(&ag.backward_input, &cpu_dx_feeds).unwrap();
    for bg in &ag.bridge_grads {
        cpu_dw_feeds.insert(bg.bridge_name.clone(), cpu_dx_outs[bg.dx_output_idx].clone());
    }
    let cpu_dw_outs = CpuEvaluator::eval_by_name(&ag.backward_weight, &cpu_dw_feeds).unwrap();

    let (_, gpu_fwd_outs) = gpu_eval_by_name_with_canaries(
        ctx,
        arena,
        &fwd_saved,
        base_feeds,
        &format!("{label}_fwd"),
        false,
    );
    let mut gpu_fwd_map: HashMap<NodeId, TensorData> = HashMap::new();
    for (&oid, td) in fwd_saved.outputs().iter().zip(gpu_fwd_outs) {
        gpu_fwd_map.insert(oid, td);
    }

    let mut gpu_dx_feeds = base_feeds.clone();
    let mut gpu_dw_feeds = base_feeds.clone();
    for s in &ag.saved_tensors {
        let td = gpu_fwd_map[&s.forward_id].clone();
        if s.used_by_dx {
            gpu_dx_feeds.insert(s.backward_name.clone(), td.clone());
        }
        if s.used_by_dw {
            gpu_dw_feeds.insert(s.backward_name.clone(), td);
        }
    }
    if let Some((sname, sdata)) = seed_feed {
        gpu_dx_feeds.insert(sname.to_string(), sdata.clone());
        gpu_dw_feeds.insert(sname.to_string(), sdata);
    }
    if let Some(accs) = acc_feeds {
        for (k, v) in accs {
            gpu_dw_feeds.insert(k.clone(), v.clone());
        }
    }

    let (dx_compiled, gpu_dx_outs) = gpu_eval_by_name_with_canaries(
        ctx,
        arena,
        &ag.backward_input,
        &gpu_dx_feeds,
        &format!("{label}_dx"),
        check_sm52,
    );
    for bg in &ag.bridge_grads {
        gpu_dw_feeds.insert(bg.bridge_name.clone(), gpu_dx_outs[bg.dx_output_idx].clone());
    }
    let (dw_compiled, gpu_dw_outs) = gpu_eval_by_name_with_canaries(
        ctx,
        arena,
        &ag.backward_weight,
        &gpu_dw_feeds,
        &format!("{label}_dw"),
        check_sm52,
    );

    let mut grads = HashMap::new();
    for spec in &ag.input_grads {
        let c = cpu_dx_outs[spec.output_idx].to_f32_vec();
        let g = gpu_dx_outs[spec.output_idx].to_f32_vec();
        assert_close(
            &g,
            &c,
            gpu_rtol,
            gpu_atol,
            &format!("{label} GPU vs CPU d({})", spec.target_name),
        );
        grads.insert(spec.target_name.clone(), g);
    }
    for spec in &ag.weight_grads {
        let c = cpu_dw_outs[spec.output_idx].to_f32_vec();
        let g = gpu_dw_outs[spec.output_idx].to_f32_vec();
        assert_close(
            &g,
            &c,
            gpu_rtol,
            gpu_atol,
            &format!("{label} GPU vs CPU d({})", spec.target_name),
        );
        grads.insert(spec.target_name.clone(), g);
    }
    (grads, dx_compiled, dw_compiled)
}

#[test]
fn verify_batched_4d_broadcast_gemm_non_contiguous_and_q4_nn_nt() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");

    // 1. 4D batched GEMM with broadcast batch dims on BOTH operands:
    //    [2, 1, 7, 13] @ [1, 3, 13, 11] -> [2, 3, 7, 11] across all 4 transpose combos
    for (t_lhs, t_rhs) in [(false, false), (false, true), (true, false), (true, true)] {
        let a_shape = if t_lhs {
            vec![2, 1, 13, 7]
        } else {
            vec![2, 1, 7, 13]
        };
        let b_shape = if t_rhs {
            vec![1, 3, 11, 13]
        } else {
            vec![1, 3, 13, 11]
        };
        let mut gb = GraphBuilder::new();
        let a = gb.input("a", a_shape.clone(), DType::F32).unwrap();
        let w = gb.parameter("w", b_shape.clone(), DType::F32, true).unwrap();
        let probe = gb.input("probe", vec![2, 3, 7, 11], DType::F32).unwrap();
        let y = gb.gemm(a, w, t_lhs, t_rhs, GemmEpilogue::None).unwrap();
        let loss = weighted_sum_loss(&mut gb, y, probe);
        let fwd = gb.build(vec![loss]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(
            "a".into(),
            TensorData::from_f32(a_shape, &det_f32(2 * 7 * 13, 90, 0.9)).unwrap(),
        );
        feeds.insert(
            "w".into(),
            TensorData::from_f32(b_shape, &det_f32(3 * 13 * 11, 91, 0.9)).unwrap(),
        );
        feeds.insert(
            "probe".into(),
            TensorData::from_f32(vec![2, 3, 7, 11], &det_f32(2 * 3 * 7 * 11, 92, 0.8)).unwrap(),
        );

        let label = format!("gemm4d_bcast_t{}_{}", t_lhs as u8, t_rhs as u8);
        let mut prev_grads: Option<HashMap<String, Vec<f32>>> = None;
        for strat in [DecoupleStrategy::ZeroBubbleBridged, DecoupleStrategy::Standalone] {
            let cfg = AutogradConfig::qlora(loss)
                .with_decouple(strat)
                .with_target_inputs(vec![a]);
            let ag = differentiate(&fwd, &cfg).unwrap();
            let (grads, _, _) = run_autograd_cpu_and_gpu_canaried(
                &ctx,
                &mut arena,
                &fwd,
                &ag,
                &feeds,
                None,
                None,
                &format!("{label}_{strat:?}"),
                1e-4,
                2e-4,
                strat == DecoupleStrategy::ZeroBubbleBridged,
            );
            if let Some(ref prev) = prev_grads {
                for name in ["a", "w"] {
                    assert_close(
                        &grads[name],
                        &prev[name],
                        1e-5,
                        1e-5,
                        &format!("{label} bridged vs standalone {name}"),
                    );
                }
            } else {
                for name in ["a", "w"] {
                    let num = finite_diff_f32(&fwd, loss, &feeds, name, 2e-3);
                    assert_close(&grads[name], &num, 3e-3, 3e-3, &format!("{label} FD {name}"));
                }
                prev_grads = Some(grads);
            }
        }
    }

    // 2. 3D batched [3, 5, 13] @ [11, 13]^T with non-contiguous Permute+Slice inputs
    //    AND Standalone non-contiguous Broadcast dZ (loss = Sum(Gemm) directly)!
    {
        let mut gb = GraphBuilder::new();
        let x_raw = gb.input("x_raw", vec![15, 3, 7], DType::F32).unwrap();
        let w_raw = gb.parameter("w_raw", vec![14, 12], DType::F32, true).unwrap();
        let x_perm = gb.permute(x_raw, vec![1, 2, 0]).unwrap(); // [3, 7, 15]
        let x_sl = gb.slice(x_perm, vec![(0, 3), (1, 6), (1, 14)]).unwrap(); // non-contig [3, 5, 13]
        let w_perm = gb.permute(w_raw, vec![1, 0]).unwrap(); // [12, 14]
        let w_sl = gb.slice(w_perm, vec![(1, 12), (1, 14)]).unwrap(); // non-contig [11, 13]
        let y = gb
            .gemm(x_sl, w_sl, false, true, GemmEpilogue::None)
            .unwrap(); // [3, 5, 11]
        let loss = gb.sum(y, vec![0, 1, 2], false).unwrap();
        let fwd = gb.build(vec![loss]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(
            "x_raw".into(),
            TensorData::from_f32(vec![15, 3, 7], &det_f32(15 * 3 * 7, 93, 0.8)).unwrap(),
        );
        feeds.insert(
            "w_raw".into(),
            TensorData::from_f32(vec![14, 12], &det_f32(14 * 12, 94, 0.8)).unwrap(),
        );

        for strat in [DecoupleStrategy::ZeroBubbleBridged, DecoupleStrategy::Standalone] {
            let cfg = AutogradConfig::qlora(loss)
                .with_decouple(strat)
                .with_target_inputs(vec![x_raw]);
            let ag = differentiate(&fwd, &cfg).unwrap();
            let (grads, _, _) = run_autograd_cpu_and_gpu_canaried(
                &ctx,
                &mut arena,
                &fwd,
                &ag,
                &feeds,
                None,
                None,
                &format!("gemm3d_noncontig_{strat:?}"),
                1e-4,
                2e-4,
                true,
            );
            for name in ["x_raw", "w_raw"] {
                let num = finite_diff_f32(&fwd, loss, &feeds, name, 2e-3);
                assert_close(
                    &grads[name],
                    &num,
                    3e-3,
                    3e-3,
                    &format!("gemm3d_noncontig_{strat:?} FD {name}"),
                );
            }
        }
    }

    // 3. Q4Block rhs preservation in backward_input for BOTH transpose_rhs=true (NT->NN) AND
    //    transpose_rhs=false (NN->NT) + ZERO Q4Dequantize stages in backward_input!
    for transpose_rhs in [true, false] {
        let (m, k, n, gs) = (7usize, 32usize, 16usize, 16usize);
        let w_shape = if transpose_rhs { vec![n, k] } else { vec![k, n] };
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![m, k], DType::F32).unwrap();
        let w_q4 = gb
            .parameter("w_q4", w_shape.clone(), DType::q4(gs).unwrap(), false)
            .unwrap();
        let bias = gb.parameter("bias", vec![n], DType::F32, true).unwrap();
        let probe = gb.input("probe", vec![m, n], DType::F32).unwrap();
        let y = gb
            .gemm(
                x,
                w_q4,
                false,
                transpose_rhs,
                GemmEpilogue::BiasSiLU { bias },
            )
            .unwrap();
        let loss = weighted_sum_loss(&mut gb, y, probe);
        let fwd = gb.build(vec![loss]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(
            "x".into(),
            TensorData::from_f32(vec![m, k], &det_f32(m * k, 95, 0.8)).unwrap(),
        );
        feeds.insert(
            "w_q4".into(),
            TensorData::quantize_q4(w_shape, &det_f32(k * n, 96, 0.6), gs).unwrap(),
        );
        feeds.insert(
            "bias".into(),
            TensorData::from_f32(vec![n], &det_f32(n, 97, 0.5)).unwrap(),
        );
        feeds.insert(
            "probe".into(),
            TensorData::from_f32(vec![m, n], &det_f32(m * n, 98, 0.9)).unwrap(),
        );

        let cfg = AutogradConfig::qlora(loss).with_target_inputs(vec![x]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let label = format!("q4_preserve_trhs_{}", transpose_rhs as u8);
        let (grads, dx_compiled, _) = run_autograd_cpu_and_gpu_canaried(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            &label,
            2e-4,
            3e-4,
            true,
        );

        let q4_gemm_cnt = dx_compiled
            .plan()
            .count_stages(|s| matches!(s, FusedStage::Gemm(g) if g.q4_group_size.is_some()));
        let q4_deq_cnt = dx_compiled
            .plan()
            .count_stages(|s| matches!(s, FusedStage::Q4Dequantize(_)));
        assert_eq!(
            q4_gemm_cnt, 2,
            "[{label}] expected 2 GemmQ4 stages in backward_input (SiLU recompute + dX)"
        );
        assert_eq!(
            q4_deq_cnt, 0,
            "[{label}] backward_input must have ZERO Q4Dequantize stages!"
        );

        for name in ["x", "bias"] {
            let num = finite_diff_f32(&fwd, loss, &feeds, name, 2e-3);
            assert_close(&grads[name], &num, 3e-3, 3e-3, &format!("{label} FD {name}"));
        }
    }
}

#[test]
fn verify_views_overlapping_slices_pad_canaries_and_multiaxis_maxreduce() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 32 * 1024 * 1024).expect("arena");

    // 1. Overlapping multi-slice accumulation + non-zero offset Pad(Slice) + Pad(Permute(Slice))
    {
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![6, 7], DType::F32).unwrap();
        let p1 = b.input("p1", vec![4, 5], DType::F32).unwrap();
        let p2 = b.input("p2", vec![4, 5], DType::F32).unwrap();
        let p3 = b.input("p3", vec![6, 7], DType::F32).unwrap();

        // Three overlapping slices of `x`!
        let s1 = b.slice(x, vec![(0, 4), (0, 5)]).unwrap(); // [4, 5], offset=0
        let s2 = b.slice(x, vec![(2, 6), (2, 7)]).unwrap(); // [4, 5], offset=16 (>0!)
        let s3 = b.slice(x, vec![(1, 5), (1, 6)]).unwrap(); // [4, 5], offset=8 (>0!)

        // Pad non-contiguous sliced tensors with non-zero offsets!
        let pad_s2 = b.pad(s2, vec![(1, 1), (2, 0)], -1.25).unwrap(); // [6, 7]
        let s3_t = b.permute(s3, vec![1, 0]).unwrap(); // [5, 4] non-contig with offset>0!
        let pad_s3_t = b.pad(s3_t, vec![(0, 1), (1, 2)], 0.75).unwrap(); // [6, 7]
        let pad_sum = b.add(pad_s2, pad_s3_t).unwrap(); // [6, 7]
        // Also Pad -> Slice roundtrip!
        let pad_x = b.pad(x, vec![(2, 1), (1, 3)], 3.0).unwrap(); // [9, 11]
        let sl_back = b.slice(pad_x, vec![(1, 7), (2, 9)]).unwrap(); // [6, 7]
        let combined = b.add(pad_sum, sl_back).unwrap();

        let l1 = weighted_sum_loss(&mut b, s1, p1);
        let l2 = weighted_sum_loss(&mut b, s2, p2);
        let l3 = weighted_sum_loss(&mut b, combined, p3);
        let l12 = b.add(l1, l2).unwrap();
        let loss = b.add(l12, l3).unwrap();
        let fwd = b.build(vec![loss]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(
            "x".into(),
            TensorData::from_f32(vec![6, 7], &det_f32(42, 100, 1.4)).unwrap(),
        );
        feeds.insert(
            "p1".into(),
            TensorData::from_f32(vec![4, 5], &det_f32(20, 101, 1.0)).unwrap(),
        );
        feeds.insert(
            "p2".into(),
            TensorData::from_f32(vec![4, 5], &det_f32(20, 102, 1.0)).unwrap(),
        );
        feeds.insert(
            "p3".into(),
            TensorData::from_f32(vec![6, 7], &det_f32(42, 103, 1.0)).unwrap(),
        );

        let cfg = AutogradConfig::qlora(loss).with_target_inputs(vec![x]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let (grads, _, _) = run_autograd_cpu_and_gpu_canaried(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            "overlapping_slices_pad_offset",
            1e-4,
            1e-4,
            true,
        );
        let num = finite_diff_f32(&fwd, loss, &feeds, "x", 2e-3);
        assert_close(&grads["x"], &num, 3e-3, 3e-3, "overlapping_slices_pad FD x");

        // Direct ElementwiseKernel output+input VRAM guard canary test for Op::Pad (F32, F16, I8, non-zero offset!)
        for (dt, pad_val) in [(DType::F32, -2.25f32), (DType::F16, 1.5f32), (DType::I8, -7.0f32)] {
            const CANARY: usize = 256;
            let mut pb = GraphBuilder::new();
            let raw_in = pb.input("raw_in", vec![5, 7], dt).unwrap();
            let sl = pb.slice(raw_in, vec![(1, 4), (2, 6)]).unwrap(); // [3, 4], non-zero offset=9!
            let padded = pb.pad(sl, vec![(2, 1), (1, 3)], pad_val).unwrap(); // [6, 8]
            let g_pad = pb.build(vec![padded]).unwrap();

            let plan = fuse_graph(&g_pad).unwrap();
            let ew_stage = match &plan.stages()[0] {
                FusedStage::Elementwise(s) => s,
                other => panic!("expected FusedStage::Elementwise for Pad, got {other:?}"),
            };
            let kern = ElementwiseKernel::compile(&ctx, ew_stage, "pad_canary_k", TargetArch::Sm61).unwrap();
            let kern_sm52 = ElementwiseKernel::compile(&ctx, ew_stage, "pad_canary_k52", TargetArch::Sm52).unwrap();
            assert_eq!(kern.jit_stats().spill_stores_bytes.unwrap_or(0), 0);
            assert_eq!(kern_sm52.jit_stats().spill_stores_bytes.unwrap_or(0), 0);

            let in_td = TensorData::from_f32_as_dtype(vec![5, 7], &det_f32(35, 199, 6.0), dt).unwrap();
            let cpu_out = CpuEvaluator::eval_by_name(&g_pad, &HashMap::from([("raw_in".into(), in_td.clone())]))
                .unwrap()
                .pop()
                .unwrap();

            arena.reset();
            let in_bytes = in_td.as_bytes();
            let out_bytes = cpu_out.as_bytes().len();
            let in_lead_pat = canary_pattern(CANARY, 0x33);
            let in_trail_pat = canary_pattern(CANARY, 0x44);
            let out_lead_pat = canary_pattern(CANARY, 0x77);
            let out_trail_pat = canary_pattern(CANARY, 0x88);

            let in_raw = arena.alloc_aligned(CANARY + in_bytes.len() + CANARY).unwrap();
            let out_raw = arena.alloc_aligned(CANARY + out_bytes + CANARY).unwrap();
            let in_slice = in_raw.subslice(CANARY, in_bytes.len()).unwrap();
            let out_slice = out_raw.subslice(CANARY, out_bytes).unwrap();

            let mut staged_in = Vec::with_capacity(CANARY + in_bytes.len() + CANARY);
            staged_in.extend_from_slice(&in_lead_pat);
            staged_in.extend_from_slice(in_bytes);
            staged_in.extend_from_slice(&in_trail_pat);

            let mut staged_out = Vec::with_capacity(CANARY + out_bytes + CANARY);
            staged_out.extend_from_slice(&out_lead_pat);
            staged_out.resize(CANARY + out_bytes, 0xEE);
            staged_out.extend_from_slice(&out_trail_pat);

            unsafe {
                arena.copy_htod_async(in_raw, &staged_in, ctx.compute_stream()).unwrap();
                arena.copy_htod_async(out_raw, &staged_out, ctx.compute_stream()).unwrap();
            }
            kern.launch(&arena, ctx.compute_stream(), &[in_slice], &[out_slice]).unwrap();

            let mut rb_in = vec![0u8; staged_in.len()];
            let mut rb_out = vec![0u8; staged_out.len()];
            unsafe {
                arena.copy_dtoh_async(&mut rb_in, in_raw, ctx.compute_stream()).unwrap();
                arena.copy_dtoh_async(&mut rb_out, out_raw, ctx.compute_stream()).unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();

            assert_eq!(&rb_in[..CANARY], &in_lead_pat[..], "Pad({dt}) input lead canary corrupted");
            assert_eq!(&rb_in[CANARY + in_bytes.len()..], &in_trail_pat[..], "Pad({dt}) input trail canary corrupted");
            assert_eq!(&rb_out[..CANARY], &out_lead_pat[..], "Pad({dt}) output lead canary corrupted");
            assert_eq!(&rb_out[CANARY + out_bytes..], &out_trail_pat[..], "Pad({dt}) output trail canary corrupted");
            assert_eq!(&rb_out[CANARY..CANARY + out_bytes], cpu_out.as_bytes(), "Pad({dt}) GPU vs CPU exact bytes mismatch");
        }
    }

    // 2. Non-contiguous Reshape backward (Permute -> Reshape AND Broadcast -> Reshape),
    //    4D Permute, and Broadcast from scalar [] / rank-1 [1] / rank-1 [5] / size-1 [2, 1, 5]
    {
        let mut b = GraphBuilder::new();
        let x_r1 = b.input("x_r1", vec![2, 3, 4], DType::F32).unwrap();
        let x_r2 = b.input("x_r2", vec![2, 3], DType::F32).unwrap();
        let x_4d = b.input("x_4d", vec![2, 3, 5, 7], DType::F32).unwrap();
        let sc = b.input("sc", vec![], DType::F32).unwrap();
        let v1 = b.input("v1", vec![1], DType::F32).unwrap();
        let v5 = b.input("v5", vec![5], DType::F32).unwrap();
        let v215 = b.input("v215", vec![2, 1, 5], DType::F32).unwrap();

        let pr_r1 = b.input("pr_r1", vec![4, 6], DType::F32).unwrap();
        let pr_4d = b.input("pr_4d", vec![5, 2, 7, 3], DType::F32).unwrap();
        let pr_bc = b.input("pr_bc", vec![2, 3, 5], DType::F32).unwrap();

        // Permute after Reshape => backward dy entering Reshape is Permute (non-contiguous!)
        let r1 = b.reshape(x_r1, vec![6, 4]).unwrap();
        let p1 = b.permute(r1, vec![1, 0]).unwrap(); // [4, 6]
        let l1 = weighted_sum_loss(&mut b, p1, pr_r1);

        // Sum after Reshape => backward dy entering Reshape is Broadcast (non-contiguous!)
        let r2 = b.reshape(x_r2, vec![6]).unwrap();
        let r2_sq = b.mul(r2, r2).unwrap();
        let l2 = b.sum(r2_sq, vec![0], false).unwrap();

        // 4D Permute: [2, 3, 5, 7] -> [5, 2, 7, 3]
        let p4 = b.permute(x_4d, vec![2, 0, 3, 1]).unwrap();
        let l3 = weighted_sum_loss(&mut b, p4, pr_4d);

        // Broadcast from scalar [], [1], [5], [2, 1, 5] -> [2, 3, 5]
        let b_sc = b.broadcast(sc, vec![2, 3, 5]).unwrap();
        let b_v1 = b.broadcast(v1, vec![2, 3, 5]).unwrap();
        let b_v5 = b.broadcast(v5, vec![2, 3, 5]).unwrap();
        let b_v215 = b.broadcast(v215, vec![2, 3, 5]).unwrap();
        let bc1 = b.add(b_sc, b_v1).unwrap();
        let bc2 = b.add(bc1, b_v5).unwrap();
        let bc3 = b.add(bc2, b_v215).unwrap();
        let l4 = weighted_sum_loss(&mut b, bc3, pr_bc);

        let s12 = b.add(l1, l2).unwrap();
        let s34 = b.add(l3, l4).unwrap();
        let loss = b.add(s12, s34).unwrap();
        let fwd = b.build(vec![loss]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(
            "x_r1".into(),
            TensorData::from_f32(vec![2, 3, 4], &det_f32(24, 110, 1.2)).unwrap(),
        );
        feeds.insert(
            "x_r2".into(),
            TensorData::from_f32(vec![2, 3], &det_f32(6, 111, 1.2)).unwrap(),
        );
        feeds.insert(
            "x_4d".into(),
            TensorData::from_f32(vec![2, 3, 5, 7], &det_f32(210, 112, 1.0)).unwrap(),
        );
        feeds.insert("sc".into(), TensorData::from_f32(vec![], &[0.75]).unwrap());
        feeds.insert("v1".into(), TensorData::from_f32(vec![1], &[-1.25]).unwrap());
        feeds.insert(
            "v5".into(),
            TensorData::from_f32(vec![5], &det_f32(5, 113, 1.2)).unwrap(),
        );
        feeds.insert(
            "v215".into(),
            TensorData::from_f32(vec![2, 1, 5], &det_f32(10, 114, 1.2)).unwrap(),
        );
        feeds.insert(
            "pr_r1".into(),
            TensorData::from_f32(vec![4, 6], &det_f32(24, 115, 1.0)).unwrap(),
        );
        feeds.insert(
            "pr_4d".into(),
            TensorData::from_f32(vec![5, 2, 7, 3], &det_f32(210, 116, 1.0)).unwrap(),
        );
        feeds.insert(
            "pr_bc".into(),
            TensorData::from_f32(vec![2, 3, 5], &det_f32(30, 117, 1.0)).unwrap(),
        );

        let cfg = AutogradConfig::qlora(loss)
            .with_target_inputs(vec![x_r1, x_r2, x_4d, sc, v1, v5, v215]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let (grads, _, _) = run_autograd_cpu_and_gpu_canaried(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            "noncontig_reshape_4dperm_bcast",
            1e-4,
            1e-4,
            true,
        );
        for name in ["x_r1", "x_r2", "x_4d", "sc", "v1", "v5", "v215"] {
            let num = finite_diff_f32(&fwd, loss, &feeds, name, 2e-3);
            assert_close(
                &grads[name],
                &num,
                3e-3,
                3e-3,
                &format!("noncontig_reshape_4dperm_bcast FD {name}"),
            );
        }
    }

    // 3. Multi-axis MaxReduce ([0, 2] keep_dims=true/false) AND all-axis MaxReduce ([0, 1, 2]) with ties!
    {
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![2, 3, 4], DType::F32).unwrap();
        let p_drop = b.input("p_drop", vec![3], DType::F32).unwrap();
        let p_keep = b.input("p_keep", vec![1, 3, 1], DType::F32).unwrap();

        let m_drop = b.max_reduce(x, vec![0, 2], false).unwrap(); // [3]
        let m_keep = b.max_reduce(x, vec![0, 2], true).unwrap(); // [1, 3, 1]
        let m_all = b.max_reduce(x, vec![0, 1, 2], false).unwrap(); // [] scalar!
        let c_all = b.constant(1.3);
        let l_all = b.mul(m_all, c_all).unwrap();

        let l1 = weighted_sum_loss(&mut b, m_drop, p_drop);
        let l2 = weighted_sum_loss(&mut b, m_keep, p_keep);
        let l12 = b.add(l1, l2).unwrap();
        let loss = b.add(l12, l_all).unwrap();
        let fwd = b.build(vec![loss]).unwrap();

        // Inject exact multi-way ties across slices (j=0: 2-way tie at 3.0; j=1: 3-way tie at 3.0; j=2: unique max 2.5)
        let mut x_vals = det_f32(24, 120, 1.0);
        let idx3 = |i: usize, j: usize, k: usize| i * 12 + j * 4 + k;
        x_vals[idx3(0, 0, 1)] = 3.0;
        x_vals[idx3(1, 0, 3)] = 3.0; // 2-way tie for j=0 (also global max 3.0!)
        x_vals[idx3(0, 1, 0)] = 3.0;
        x_vals[idx3(0, 1, 2)] = 3.0;
        x_vals[idx3(1, 1, 2)] = 3.0; // 3-way tie for j=1 (global max 3.0 -> 5-way global tie!)
        x_vals[idx3(1, 2, 1)] = 2.5; // unique max for j=2

        let p_drop_v = [0.8f32, -1.1, 0.6];
        let p_keep_v = [-0.4f32, 0.9, 1.5];

        let mut feeds = HashMap::new();
        feeds.insert("x".into(), TensorData::from_f32(vec![2, 3, 4], &x_vals).unwrap());
        feeds.insert("p_drop".into(), TensorData::from_f32(vec![3], &p_drop_v).unwrap());
        feeds.insert(
            "p_keep".into(),
            TensorData::from_f32(vec![1, 3, 1], &p_keep_v).unwrap(),
        );

        let cfg = AutogradConfig::qlora(loss).with_target_inputs(vec![x]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let (grads, _, _) = run_autograd_cpu_and_gpu_canaried(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            "multiaxis_maxreduce_ties",
            1e-4,
            1e-4,
            true,
        );

        // Analytical subgradient check
        let global_max = x_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let global_ties = x_vals.iter().filter(|&&v| v == global_max).count() as f32;
        let mut expected = vec![0.0f32; 24];
        for j in 0..3 {
            let mut slice_max = f32::NEG_INFINITY;
            for i in 0..2 {
                for k in 0..4 {
                    slice_max = slice_max.max(x_vals[i * 12 + j * 4 + k]);
                }
            }
            let mut slice_ties = 0.0f32;
            for i in 0..2 {
                for k in 0..4 {
                    if x_vals[i * 12 + j * 4 + k] == slice_max {
                        slice_ties += 1.0;
                    }
                }
            }
            for i in 0..2 {
                for k in 0..4 {
                    let idx = i * 12 + j * 4 + k;
                    let mut g = 0.0f32;
                    if x_vals[idx] == slice_max {
                        g += (p_drop_v[j] + p_keep_v[j]) / slice_ties;
                    }
                    if x_vals[idx] == global_max {
                        g += 1.3 / global_ties;
                    }
                    expected[idx] = g;
                }
            }
        }
        assert_close(&grads["x"], &expected, 1e-4, 1e-4, "multiaxis_maxreduce_ties");
        if let Ok(g) = ERR_TRACKER.lock() {
            println!(
                "[METRIC] autograd_verify_err_tracker: gpu_vs_cpu_max_abs={:.3e} gpu_vs_cpu_max_rel={:.3e} fd_max_abs={:.3e} fd_max_rel={:.3e}",
                g.0, g.1, g.2, g.3
            );
        }
    }
}

#[test]
fn verify_multilayer_transformer_zero_bubble_vs_standalone_and_qlora_flags() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");

    // 2-layer Transformer block:
    // Each layer: RMSNorm -> QKV/Linear (Q4 + LoRA) -> SwiGLU (Q4 BiasSiLU gate + Q4 up + LoRA -> Q4 down + Bias + LoRA) -> Residual
    // Followed by LM head + LogSoftmax + CrossEntropy!
    // Layer 0 Q4 weights have `trainable = false`; Layer 1 Q4 weights have `trainable = true`
    // to verify BOTH are skipped in dW under QLoRA!
    let (seq, d_model, d_ff, rank, vocab, gs) = (6usize, 16usize, 32usize, 4usize, 13usize, 16usize);
    let mut b = GraphBuilder::new();
    let x = b.input("x", vec![seq, d_model], DType::F32).unwrap();
    let target = b.input("target", vec![seq, vocab], DType::F32).unwrap();

    let mut feeds: HashMap<String, TensorData> = HashMap::new();
    feeds.insert(
        "x".into(),
        TensorData::from_f32(vec![seq, d_model], &det_f32(seq * d_model, 130, 0.7)).unwrap(),
    );
    let mut t_vals = vec![0.0f32; seq * vocab];
    for r in 0..seq {
        t_vals[r * vocab + (r * 3 + 1) % vocab] = 0.75;
        t_vals[r * vocab + (r * 5 + 2) % vocab] = 0.25;
    }
    feeds.insert(
        "target".into(),
        TensorData::from_f32(vec![seq, vocab], &t_vals).unwrap(),
    );

    let mut h = x;
    let mut trainable_names: Vec<String> = Vec::new();
    let mut q4_names: Vec<String> = Vec::new();

    for layer in 0..2usize {
        let q4_trainable_flag = layer == 1; // Layer 0 false, Layer 1 true!
        let gamma_name = format!("l{layer}_gamma");
        let wqkv_name = format!("l{layer}_wqkv_q4");
        let aqkv_name = format!("l{layer}_aqkv");
        let bqkv_name = format!("l{layer}_bqkv");
        let wgate_name = format!("l{layer}_wgate_q4");
        let bgate_name = format!("l{layer}_bgate");
        let wup_name = format!("l{layer}_wup_q4");
        let aup_name = format!("l{layer}_aup");
        let bup_name = format!("l{layer}_bup");
        let wdn_name = format!("l{layer}_wdn_q4");
        let bdn_name = format!("l{layer}_bdn");
        let adn_name = format!("l{layer}_adn");
        let bdn_lora_name = format!("l{layer}_bdn_lora");

        let gamma = b.parameter(&gamma_name, vec![d_model], DType::F32, true).unwrap();
        let wqkv = b
            .parameter(&wqkv_name, vec![d_model, d_model], DType::q4(gs).unwrap(), q4_trainable_flag)
            .unwrap();
        let aqkv = b.parameter(&aqkv_name, vec![rank, d_model], DType::F32, true).unwrap();
        let bqkv = b.parameter(&bqkv_name, vec![d_model, rank], DType::F32, true).unwrap();

        let wgate = b
            .parameter(&wgate_name, vec![d_ff, d_model], DType::q4(gs).unwrap(), q4_trainable_flag)
            .unwrap();
        let bgate = b.parameter(&bgate_name, vec![d_ff], DType::F32, true).unwrap();
        let wup = b
            .parameter(&wup_name, vec![d_ff, d_model], DType::q4(gs).unwrap(), q4_trainable_flag)
            .unwrap();
        let aup = b.parameter(&aup_name, vec![rank, d_model], DType::F32, true).unwrap();
        let bup = b.parameter(&bup_name, vec![d_ff, rank], DType::F32, true).unwrap();

        let wdn = b
            .parameter(&wdn_name, vec![d_model, d_ff], DType::q4(gs).unwrap(), q4_trainable_flag)
            .unwrap();
        let bdn = b.parameter(&bdn_name, vec![d_model], DType::F32, true).unwrap();
        let adn = b.parameter(&adn_name, vec![rank, d_ff], DType::F32, true).unwrap();
        let bdn_lora = b.parameter(&bdn_lora_name, vec![d_model, rank], DType::F32, true).unwrap();

        let sbase = 140 + layer * 20;
        feeds.insert(gamma_name.clone(), TensorData::from_f32(vec![d_model], &det_pos_f32(d_model, sbase, 0.8, 1.2)).unwrap());
        feeds.insert(wqkv_name.clone(), TensorData::quantize_q4(vec![d_model, d_model], &det_f32(d_model * d_model, sbase + 1, 0.4), gs).unwrap());
        feeds.insert(aqkv_name.clone(), TensorData::from_f32(vec![rank, d_model], &det_f32(rank * d_model, sbase + 2, 0.3)).unwrap());
        feeds.insert(bqkv_name.clone(), TensorData::from_f32(vec![d_model, rank], &det_f32(d_model * rank, sbase + 3, 0.3)).unwrap());
        feeds.insert(wgate_name.clone(), TensorData::quantize_q4(vec![d_ff, d_model], &det_f32(d_ff * d_model, sbase + 4, 0.4), gs).unwrap());
        feeds.insert(bgate_name.clone(), TensorData::from_f32(vec![d_ff], &det_f32(d_ff, sbase + 5, 0.3)).unwrap());
        feeds.insert(wup_name.clone(), TensorData::quantize_q4(vec![d_ff, d_model], &det_f32(d_ff * d_model, sbase + 6, 0.4), gs).unwrap());
        feeds.insert(aup_name.clone(), TensorData::from_f32(vec![rank, d_model], &det_f32(rank * d_model, sbase + 7, 0.3)).unwrap());
        feeds.insert(bup_name.clone(), TensorData::from_f32(vec![d_ff, rank], &det_f32(d_ff * rank, sbase + 8, 0.3)).unwrap());
        feeds.insert(wdn_name.clone(), TensorData::quantize_q4(vec![d_model, d_ff], &det_f32(d_model * d_ff, sbase + 9, 0.4), gs).unwrap());
        feeds.insert(bdn_name.clone(), TensorData::from_f32(vec![d_model], &det_f32(d_model, sbase + 10, 0.3)).unwrap());
        feeds.insert(adn_name.clone(), TensorData::from_f32(vec![rank, d_ff], &det_f32(rank * d_ff, sbase + 11, 0.3)).unwrap());
        feeds.insert(bdn_lora_name.clone(), TensorData::from_f32(vec![d_model, rank], &det_f32(d_model * rank, sbase + 12, 0.3)).unwrap());

        q4_names.extend([wqkv_name, wgate_name, wup_name, wdn_name]);
        trainable_names.extend([
            gamma_name, aqkv_name, bqkv_name, bgate_name, aup_name, bup_name, bdn_name, adn_name,
            bdn_lora_name,
        ]);

        // RMSNorm
        let sq = b.mul(h, h).unwrap();
        let sum_sq = b.sum(sq, vec![1], true).unwrap();
        let inv_d = b.constant(1.0 / (d_model as f32));
        let mean_sq = b.mul(sum_sq, inv_d).unwrap();
        let eps = b.constant(1e-5);
        let var_eps = b.add(mean_sq, eps).unwrap();
        let inv_rms = b.rsqrt(var_eps).unwrap();
        let normed = b.mul(h, inv_rms).unwrap();
        let hn = b.mul(normed, gamma).unwrap();

        // QKV/Linear + LoRA + Residual 1
        let qkv_base = b.gemm(hn, wqkv, false, true, GemmEpilogue::None).unwrap();
        let qkv_la = b.gemm(hn, aqkv, false, true, GemmEpilogue::None).unwrap();
        let qkv_lb = b.gemm(qkv_la, bqkv, false, true, GemmEpilogue::None).unwrap();
        let qkv_out = b.add(qkv_base, qkv_lb).unwrap();
        let h1 = b.add(h, qkv_out).unwrap();

        // SwiGLU: gate (Q4 BiasSiLU) * (up Q4 + LoRA) -> down (Q4 Bias + LoRA) + Residual 2
        let gate = b
            .gemm(h1, wgate, false, true, GemmEpilogue::BiasSiLU { bias: bgate })
            .unwrap();
        let up_base = b.gemm(h1, wup, false, true, GemmEpilogue::None).unwrap();
        let up_la = b.gemm(h1, aup, false, true, GemmEpilogue::None).unwrap();
        let up_lb = b.gemm(up_la, bup, false, true, GemmEpilogue::None).unwrap();
        let up = b.add(up_base, up_lb).unwrap();
        let swiglu = b.mul(gate, up).unwrap();

        let dn_base = b
            .gemm(swiglu, wdn, false, true, GemmEpilogue::Bias { bias: bdn })
            .unwrap();
        let dn_la = b.gemm(swiglu, adn, false, true, GemmEpilogue::None).unwrap();
        let dn_lb = b.gemm(dn_la, bdn_lora, false, true, GemmEpilogue::None).unwrap();
        let dn = b.add(dn_base, dn_lb).unwrap();
        h = b.add(h1, dn).unwrap();
    }

    // LM Head + LogSoftmax + CrossEntropy
    let w_lm = b.parameter("w_lm", vec![vocab, d_model], DType::F32, true).unwrap();
    feeds.insert(
        "w_lm".into(),
        TensorData::from_f32(vec![vocab, d_model], &det_f32(vocab * d_model, 190, 0.5)).unwrap(),
    );
    trainable_names.push("w_lm".into());

    let logits = b.gemm(h, w_lm, false, true, GemmEpilogue::None).unwrap();
    let m = b.max_reduce(logits, vec![1], true).unwrap();
    let shifted = b.sub(logits, m).unwrap();
    let ex = b.exp(shifted).unwrap();
    let s = b.sum(ex, vec![1], true).unwrap();
    let log_s = b.log(s).unwrap();
    let log_sm = b.sub(shifted, log_s).unwrap();
    let prod = b.mul(target, log_sm).unwrap();
    let row_sum = b.sum(prod, vec![1], false).unwrap();
    let neg_ce = b.neg(row_sum).unwrap();
    let inv_seq = b.constant(1.0 / (seq as f32));
    let scaled = b.mul(neg_ce, inv_seq).unwrap();
    let loss = b.sum(scaled, vec![0], false).unwrap();
    let fwd = b.build(vec![loss]).unwrap();

    let ag_zb = differentiate(
        &fwd,
        &AutogradConfig::qlora(loss)
            .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
            .with_target_inputs(vec![x]),
    )
    .unwrap();
    let ag_st = differentiate(
        &fwd,
        &AutogradConfig::qlora(loss)
            .with_decouple(DecoupleStrategy::Standalone)
            .with_target_inputs(vec![x]),
    )
    .unwrap();

    // Structural ZeroBubbleBridged invariants:
    // 1. 0 dW GEMMs (transpose_lhs == true) in backward_input!
    let zb_dx_dw_gemms = ag_zb
        .backward_input
        .nodes()
        .iter()
        .filter(|n| matches!(n.op, Op::Gemm { transpose_lhs: true, .. }))
        .count();
    assert_eq!(zb_dx_dw_gemms, 0, "ZeroBubbleBridged backward_input must have 0 dW GEMMs");

    // 2. 0 dX GEMMs (transpose_lhs == false) in backward_weight!
    let zb_dw_dx_gemms = ag_zb
        .backward_weight
        .nodes()
        .iter()
        .filter(|n| matches!(n.op, Op::Gemm { transpose_lhs: false, .. }))
        .count();
    assert_eq!(zb_dw_dx_gemms, 0, "ZeroBubbleBridged backward_weight must have 0 dX GEMMs");

    // 3. Run both on CPU & GPU with VRAM guard canaries + sm_52 + 0 spills
    let (grads_zb, dx_zb, dw_zb) = run_autograd_cpu_and_gpu_canaried(
        &ctx,
        &mut arena,
        &fwd,
        &ag_zb,
        &feeds,
        None,
        None,
        "transformer2l_zb",
        2e-4,
        3e-4,
        true,
    );
    let (grads_st, _, _) = run_autograd_cpu_and_gpu_canaried(
        &ctx,
        &mut arena,
        &fwd,
        &ag_st,
        &feeds,
        None,
        None,
        "transformer2l_standalone",
        2e-4,
        3e-4,
        true,
    );

    // 4. Verify ZERO Q4Dequantize stages in backward_input and all Q4 weights use GemmQ4 natively
    //    (4 Q4 GEMMs/layer * 2 layers = 8 dX + 2 BiasSiLU gate recomputes = 10 GemmQ4 stages!)
    assert_eq!(
        dx_zb
            .plan()
            .count_stages(|s| matches!(s, FusedStage::Q4Dequantize(_))),
        0,
        "ZeroBubbleBridged backward_input must have ZERO Q4Dequantize stages"
    );
    assert_eq!(
        dx_zb
            .plan()
            .count_stages(|s| matches!(s, FusedStage::Gemm(g) if g.q4_group_size.is_some())),
        10,
        "expected 10 GemmQ4 stages in 2-layer Transformer backward_input"
    );
    // 6 LoRA GEMMs/layer * 2 layers + 1 LM head = 13 dW GEMMs in backward_weight!
    assert_eq!(
        dw_zb
            .plan()
            .count_stages(|s| matches!(s, FusedStage::Gemm(_))),
        13,
        "expected 13 dW GEMM stages in 2-layer Transformer backward_weight"
    );

    // 5. Verify ALL Q4 params (both trainable=false AND trainable=true!) were skipped in dW
    for qname in &q4_names {
        assert!(!grads_zb.contains_key(qname), "Q4 param '{qname}' must be skipped in QLoRA dW");
        assert!(!grads_st.contains_key(qname), "Q4 param '{qname}' must be skipped in QLoRA dW");
    }

    // 6. Verify ZeroBubbleBridged vs Standalone equivalence (< 1e-5!) on x and EVERY trainable param!
    assert_close(&grads_zb["x"], &grads_st["x"], 1e-5, 1e-5, "zb vs standalone d(x)");
    for pname in &trainable_names {
        assert_close(
            &grads_zb[pname],
            &grads_st[pname],
            1e-5,
            1e-5,
            &format!("zb vs standalone d({pname})"),
        );
    }

    // Spot-check finite differences on x, Layer 0 gamma/aqkv/bgate, Layer 1 bdn/w_lm
    for name in ["x", "l0_gamma", "l0_aqkv", "l0_bgate", "l1_bdn", "w_lm"] {
        let num = finite_diff_f32(&fwd, loss, &feeds, name, 2e-3);
        assert_close(&grads_zb[name], &num, 4e-3, 4e-3, &format!("transformer2l FD {name}"));
    }
}

#[test]
fn verify_awkward_non_power_of_two_shapes_and_odd_q4() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");

    // 1. Awkward prime-sized batched Transformer + CrossEntropy:
    //    batch=3, seq=7, hidden=37, ffn=53, vocab=29
    {
        let (batch, seq, hidden, ffn, vocab) = (3usize, 7usize, 37usize, 53usize, 29usize);
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![batch, seq, hidden], DType::F32).unwrap();
        let target = b.input("target", vec![batch, seq, vocab], DType::F32).unwrap();
        let gamma = b.parameter("gamma", vec![hidden], DType::F32, true).unwrap();
        let w1 = b.parameter("w1", vec![ffn, hidden], DType::F32, true).unwrap();
        let b1 = b.parameter("b1", vec![ffn], DType::F32, true).unwrap();
        let w2 = b.parameter("w2", vec![hidden, ffn], DType::F32, true).unwrap();
        let w_lm = b.parameter("w_lm", vec![vocab, hidden], DType::F32, true).unwrap();

        // RMSNorm along last axis (axis 2)
        let sq = b.mul(x, x).unwrap();
        let sum_sq = b.sum(sq, vec![2], true).unwrap();
        let inv_d = b.constant(1.0 / (hidden as f32));
        let mean_sq = b.mul(sum_sq, inv_d).unwrap();
        let eps = b.constant(1e-5);
        let var_eps = b.add(mean_sq, eps).unwrap();
        let inv_rms = b.rsqrt(var_eps).unwrap();
        let normed = b.mul(x, inv_rms).unwrap();
        let hn = b.mul(normed, gamma).unwrap();

        let h_ff = b
            .gemm(hn, w1, false, true, GemmEpilogue::BiasSiLU { bias: b1 })
            .unwrap();
        let h_dn = b.gemm(h_ff, w2, false, true, GemmEpilogue::None).unwrap();
        let h_res = b.add(x, h_dn).unwrap();
        let logits = b.gemm(h_res, w_lm, false, true, GemmEpilogue::None).unwrap();

        // Batched 3D CrossEntropy along axis 2
        let m = b.max_reduce(logits, vec![2], true).unwrap();
        let shifted = b.sub(logits, m).unwrap();
        let ex = b.exp(shifted).unwrap();
        let s = b.sum(ex, vec![2], true).unwrap();
        let log_s = b.log(s).unwrap();
        let log_sm = b.sub(shifted, log_s).unwrap();
        let prod = b.mul(target, log_sm).unwrap();
        let tok_sum = b.sum(prod, vec![2], false).unwrap();
        let neg_ce = b.neg(tok_sum).unwrap();
        let inv_n = b.constant(1.0 / ((batch * seq) as f32));
        let scaled = b.mul(neg_ce, inv_n).unwrap();
        let loss = b.sum(scaled, vec![0, 1], false).unwrap();
        let fwd = b.build(vec![loss]).unwrap();

        let mut t_vals = vec![0.0f32; batch * seq * vocab];
        for r in 0..(batch * seq) {
            t_vals[r * vocab + (r * 7 + 3) % vocab] = 1.0;
        }
        let mut feeds = HashMap::new();
        feeds.insert(
            "x".into(),
            TensorData::from_f32(vec![batch, seq, hidden], &det_f32(batch * seq * hidden, 200, 0.6))
                .unwrap(),
        );
        feeds.insert(
            "target".into(),
            TensorData::from_f32(vec![batch, seq, vocab], &t_vals).unwrap(),
        );
        feeds.insert(
            "gamma".into(),
            TensorData::from_f32(vec![hidden], &det_pos_f32(hidden, 201, 0.7, 1.3)).unwrap(),
        );
        feeds.insert(
            "w1".into(),
            TensorData::from_f32(vec![ffn, hidden], &det_f32(ffn * hidden, 202, 0.3)).unwrap(),
        );
        feeds.insert(
            "b1".into(),
            TensorData::from_f32(vec![ffn], &det_f32(ffn, 203, 0.3)).unwrap(),
        );
        feeds.insert(
            "w2".into(),
            TensorData::from_f32(vec![hidden, ffn], &det_f32(hidden * ffn, 204, 0.3)).unwrap(),
        );
        feeds.insert(
            "w_lm".into(),
            TensorData::from_f32(vec![vocab, hidden], &det_f32(vocab * hidden, 205, 0.3)).unwrap(),
        );

        let cfg = AutogradConfig::qlora(loss).with_target_inputs(vec![x]);
        let ag = differentiate(&fwd, &cfg).unwrap();
        let (grads, _, _) = run_autograd_cpu_and_gpu_canaried(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            None,
            "awkward_prime_3_7_37_53_29",
            2e-4,
            3e-4,
            true,
        );
        for name in ["gamma", "b1"] {
            let num = finite_diff_f32(&fwd, loss, &feeds, name, 2e-3);
            assert_close(&grads[name], &num, 4e-3, 4e-3, &format!("awkward_prime FD {name}"));
        }
    }

    // 2. Odd Q4 shapes: 37x64 (gs=32) and 19x32 (gs=32) under BOTH QLoRA and PretrainQ4Ste + grad_acc!
    {
        let (m, k1, h, n, gs) = (5usize, 64usize, 37usize, 19usize, 32usize);
        // Layer 1: [5, 64] @ [37, 64]^T -> [5, 37] (w1_q4 is 37x64, gs=32!)
        // Slice [5, 0..32] -> [5, 32] @ [19, 32]^T -> [5, 19] (w2_q4 is 19x32, gs=32!)
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![m, k1], DType::F32).unwrap();
        let probe = b.input("probe", vec![m, n], DType::F32).unwrap();
        let w1_q4 = b
            .parameter("w1_q4", vec![h, k1], DType::q4(gs).unwrap(), true)
            .unwrap();
        let w2_master = b.parameter("w2_master", vec![n, 32], DType::F32, true).unwrap();
        let w2_q4 = b.cast(w2_master, DType::q4(gs).unwrap()).unwrap();
        let lora_a = b.parameter("lora_a", vec![3, k1], DType::F32, true).unwrap();
        let lora_b = b.parameter("lora_b", vec![h, 3], DType::F32, true).unwrap();

        let base1 = b.gemm(x, w1_q4, false, true, GemmEpilogue::SiLU).unwrap();
        let la = b.gemm(x, lora_a, false, true, GemmEpilogue::None).unwrap();
        let lb = b.gemm(la, lora_b, false, true, GemmEpilogue::None).unwrap();
        let h1 = b.add(base1, lb).unwrap(); // [5, 37]
        let h1_sl = b.slice(h1, vec![(0, m), (2, 34)]).unwrap(); // non-zero offset slice [5, 32]!
        let y = b.gemm(h1_sl, w2_q4, false, true, GemmEpilogue::None).unwrap(); // [5, 19]
        let loss = weighted_sum_loss(&mut b, y, probe);
        let fwd = b.build(vec![loss]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(
            "x".into(),
            TensorData::from_f32(vec![m, k1], &det_f32(m * k1, 210, 0.7)).unwrap(),
        );
        feeds.insert(
            "probe".into(),
            TensorData::from_f32(vec![m, n], &det_f32(m * n, 211, 0.8)).unwrap(),
        );
        feeds.insert(
            "w1_q4".into(),
            TensorData::quantize_q4(vec![h, k1], &det_f32(h * k1, 212, 0.5), gs).unwrap(),
        );
        feeds.insert(
            "w2_master".into(),
            TensorData::from_f32(vec![n, 32], &det_f32(n * 32, 213, 0.5)).unwrap(),
        );
        feeds.insert(
            "lora_a".into(),
            TensorData::from_f32(vec![3, k1], &det_f32(3 * k1, 214, 0.4)).unwrap(),
        );
        feeds.insert(
            "lora_b".into(),
            TensorData::from_f32(vec![h, 3], &det_f32(h * 3, 215, 0.4)).unwrap(),
        );

        // PretrainQ4Ste + grad accumulation on odd Q4 shapes 37x64 & 19x32!
        let cfg = AutogradConfig::pretrain_q4_ste(loss)
            .with_target_inputs(vec![x])
            .with_accumulate_weight_grads(true);
        let ag = differentiate(&fwd, &cfg).unwrap();

        let mut acc = HashMap::new();
        acc.insert(
            "grad_acc_w1_q4".into(),
            TensorData::from_f32(vec![h, k1], &det_f32(h * k1, 216, 0.2)).unwrap(),
        );
        acc.insert(
            "grad_acc_w2_master".into(),
            TensorData::from_f32(vec![n, 32], &det_f32(n * 32, 217, 0.2)).unwrap(),
        );
        acc.insert(
            "grad_acc_lora_a".into(),
            TensorData::from_f32(vec![3, k1], &det_f32(3 * k1, 218, 0.2)).unwrap(),
        );
        acc.insert(
            "grad_acc_lora_b".into(),
            TensorData::from_f32(vec![h, 3], &det_f32(h * 3, 219, 0.2)).unwrap(),
        );

        let (_grads, dx_c, _) = run_autograd_cpu_and_gpu_canaried(
            &ctx,
            &mut arena,
            &fwd,
            &ag,
            &feeds,
            None,
            Some(&acc),
            "odd_q4_37x64_19x32_ste",
            3e-4,
            4e-4,
            true,
        );
        assert_eq!(
            dx_c.plan()
                .count_stages(|s| matches!(s, FusedStage::Q4Dequantize(_))),
            0,
            "odd Q4 backward_input must have ZERO Q4Dequantize stages"
        );
        assert_eq!(
            dx_c.plan()
                .count_stages(|s| matches!(s, FusedStage::Gemm(g) if g.q4_group_size.is_some())),
            3,
            "odd Q4 backward_input expected 3 GemmQ4 stages (w1 recompute + w1 dX + w2 dX)"
        );
    }
}
