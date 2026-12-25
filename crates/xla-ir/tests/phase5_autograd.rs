//! Unit tests for Phase 5 IR additions: `Op::Pad`, Dead Code Elimination (`dce`),
//! and Decoupled Reverse-Mode Autograd (`autograd`).

use xla_ir::{
    differentiate, eliminate_dead_code, AutogradConfig, DType, DecoupleStrategy, GemmEpilogue,
    Graph, GraphBuilder, IrError, NodeId, Op, SeedGrad,
};

#[test]
fn pad_validation_and_metadata() {
    let mut b = GraphBuilder::new();
    let x = b.input("x", vec![2, 3], DType::F32).unwrap();
    let x_f16 = b.input("x_f16", vec![2, 3], DType::F16).unwrap();
    let x_i8 = b.input("x_i8", vec![2, 3], DType::I8).unwrap();
    let x_q4 = b
        .input("x_q4", vec![2, 4], DType::q4(4).unwrap())
        .unwrap();

    // Valid pads for F32, F16, I8
    let p_f32 = b.pad(x, vec![(1, 2), (0, 3)], -1.5).unwrap();
    let p_f16 = b.pad(x_f16, vec![(0, 1), (2, 0)], 0.0).unwrap();
    let p_i8 = b.pad(x_i8, vec![(1, 1), (1, 1)], 7.0).unwrap();

    // Error cases: Q4, wrong rank, non-finite value
    assert!(matches!(
        b.pad(x_q4, vec![(1, 1), (0, 0)], 0.0),
        Err(IrError::UnsupportedDType { op: "Pad", .. })
    ));
    assert!(matches!(
        b.pad(x, vec![(1, 1)], 0.0),
        Err(IrError::InvalidShape { .. })
    ));
    assert!(matches!(
        b.pad(x, vec![(1, 1), (0, 0)], f32::NAN),
        Err(IrError::ValidationError(_))
    ));
    assert!(matches!(
        b.pad(x, vec![(1, 1), (0, 0)], f32::INFINITY),
        Err(IrError::ValidationError(_))
    ));

    let g = b.build(vec![p_f32, p_f16, p_i8]).unwrap();
    g.validate().unwrap();
    assert_eq!(g.meta(p_f32).shape, vec![5, 6]);
    assert_eq!(g.meta(p_f32).dtype, DType::F32);
    assert!(g.meta(p_f32).is_contiguous());
    assert!(!g.node(p_f32).op.is_view());
    assert_eq!(g.node(p_f32).inputs(), vec![x]);
    assert_eq!(g.meta(p_f16).shape, vec![3, 5]);
    assert_eq!(g.meta(p_f16).dtype, DType::F16);
    assert_eq!(g.meta(p_i8).shape, vec![4, 5]);
    assert_eq!(g.meta(p_i8).dtype, DType::I8);
    let printed = format!("{g}");
    assert!(printed.contains("Pad("));
}

#[test]
fn dce_removes_dead_nodes_remaps_gemm_epilogues_and_handles_empty_outputs() {
    let mut b = GraphBuilder::new();
    let dead_in = b.input("dead_in", vec![4, 4], DType::F32).unwrap();
    let dead_op = b.exp(dead_in).unwrap();
    let _dead_op2 = b.neg(dead_op).unwrap();

    let x = b.input("x", vec![4, 8], DType::F32).unwrap();
    let w1 = b.parameter("w1", vec![6, 8], DType::F32, true).unwrap();
    let bias1 = b.parameter("bias1", vec![6], DType::F32, true).unwrap();
    let dead_bias = b.parameter("dead_bias", vec![6], DType::F32, true).unwrap();
    let _dead_gemm = b
        .gemm(x, w1, false, true, GemmEpilogue::Bias { bias: dead_bias })
        .unwrap();

    let y1 = b
        .gemm(x, w1, false, true, GemmEpilogue::BiasSiLU { bias: bias1 })
        .unwrap();
    let w2 = b.parameter("w2", vec![4, 6], DType::F32, true).unwrap();
    let bias2 = b.parameter("bias2", vec![4], DType::F32, true).unwrap();
    let y2 = b
        .gemm(
            y1,
            w2,
            false,
            true,
            GemmEpilogue::BiasCast {
                bias: bias2,
                to: DType::F16,
            },
        )
        .unwrap();

    let g = b.build(vec![y2]).unwrap();
    let dce = g.eliminate_dead_code().unwrap();
    dce.graph.validate().unwrap();

    // 5 dead nodes: dead_in, dead_op, dead_op2, dead_bias, dead_gemm
    assert_eq!(dce.removed_count, 5);
    assert_eq!(dce.graph.nodes().len(), g.nodes().len() - 5);
    assert!(dce.old_to_new[dead_in.0].is_none());
    assert!(dce.old_to_new[dead_bias.0].is_none());
    assert_eq!(dce.old_to_new[y2.0], Some(dce.graph.outputs()[0]));

    // Verify new_to_old inverse mapping
    for (new_idx, &old_id) in dce.new_to_old.iter().enumerate() {
        assert_eq!(dce.old_to_new[old_id.0], Some(NodeId(new_idx)));
    }

    // Verify empty outputs returns empty valid graph
    let g_empty = Graph::from_parts(g.nodes().to_vec(), vec![]).unwrap();
    let dce_empty = eliminate_dead_code(&g_empty).unwrap();
    dce_empty.graph.validate().unwrap();
    assert!(dce_empty.graph.nodes().is_empty());
    assert!(dce_empty.graph.outputs().is_empty());
    assert_eq!(dce_empty.removed_count, g.nodes().len());
}

#[test]
fn zero_bubble_qlora_decoupling_invariants() {
    // 2-layer QLoRA MLP:
    // h1 = Gemm(x, W1_q4, false, true, None) + Gemm(Gemm(x, A1), B1)
    // y  = Gemm(h1, W2_q4, false, true, BiasSiLU { bias2 }) + Gemm(Gemm(h1, A2), B2)
    // loss = Sum(y, [0, 1], false)
    let mut b = GraphBuilder::new();
    let x = b.input("x", vec![8, 16], DType::F32).unwrap();
    let w1_q4 = b
        .parameter("w1_q4", vec![32, 16], DType::q4(16).unwrap(), true)
        .unwrap();
    let a1 = b.parameter("a1", vec![4, 16], DType::F32, true).unwrap();
    let b1 = b.parameter("b1", vec![32, 4], DType::F32, true).unwrap();

    let base1 = b.gemm(x, w1_q4, false, true, GemmEpilogue::None).unwrap();
    let l1_mid = b.gemm(x, a1, false, true, GemmEpilogue::None).unwrap();
    let l1_out = b.gemm(l1_mid, b1, false, true, GemmEpilogue::None).unwrap();
    let h1 = b.add(base1, l1_out).unwrap();

    let w2_q4 = b
        .parameter("w2_q4", vec![16, 32], DType::q4(16).unwrap(), true)
        .unwrap();
    let bias2 = b.parameter("bias2", vec![16], DType::F32, true).unwrap();
    let a2 = b.parameter("a2", vec![4, 32], DType::F32, true).unwrap();
    let b2 = b.parameter("b2", vec![16, 4], DType::F32, true).unwrap();

    let base2 = b
        .gemm(h1, w2_q4, false, true, GemmEpilogue::BiasSiLU { bias: bias2 })
        .unwrap();
    let l2_mid = b.gemm(h1, a2, false, true, GemmEpilogue::None).unwrap();
    let l2_out = b.gemm(l2_mid, b2, false, true, GemmEpilogue::None).unwrap();
    let y = b.add(base2, l2_out).unwrap();
    let loss = b.sum(y, vec![0, 1], false).unwrap();

    let fwd = b.build(vec![loss]).unwrap();
    let ag = differentiate(&fwd, &AutogradConfig::qlora(loss)).unwrap();

    ag.backward_input.validate().unwrap();
    ag.backward_weight.validate().unwrap();
    let fwd_saved = ag.forward_with_saved_outputs(&fwd).unwrap();
    fwd_saved.validate().unwrap();

    // 1. Q4 base weights are frozen under QLoRA -> NOT in weight_grads!
    let wgrad_names: Vec<&str> = ag
        .weight_grads
        .iter()
        .map(|g| g.target_name.as_str())
        .collect();
    assert_eq!(wgrad_names, vec!["a1", "b1", "bias2", "a2", "b2"]);
    assert!(!wgrad_names.contains(&"w1_q4"));
    assert!(!wgrad_names.contains(&"w2_q4"));

    // 2. Q4 base weights ARE preserved natively as Q4Block rhs in backward_input dX GEMMs!
    let dx_q4_gemms = ag
        .backward_input
        .nodes()
        .iter()
        .filter(|n| {
            matches!(n.op, Op::Gemm { rhs, transpose_lhs: false, .. } if ag.backward_input.meta(rhs).dtype.is_q4())
        })
        .count();
    // w1_q4 dX + w2_q4 dX + w2_q4 recompute for BiasSiLU => >= 3 Q4 GEMMs in backward_input!
    assert!(
        dx_q4_gemms >= 3,
        "expected Q4 GEMMs preserved in backward_input, got {dx_q4_gemms}"
    );

    // 3. ZERO dW GEMMs in backward_input (no GEMM with transpose_lhs == true!)
    let dx_dw_gemms = ag
        .backward_input
        .nodes()
        .iter()
        .filter(|n| matches!(n.op, Op::Gemm { transpose_lhs: true, .. }))
        .count();
    assert_eq!(dx_dw_gemms, 0, "backward_input must contain 0 dW GEMMs");

    // 4. ZERO dX GEMMs in backward_weight (all GEMMs in backward_weight are dW with transpose_lhs == true!)
    let dw_gemms: Vec<_> = ag
        .backward_weight
        .nodes()
        .iter()
        .filter(|n| matches!(n.op, Op::Gemm { .. }))
        .collect();
    assert_eq!(
        dw_gemms.len(),
        4,
        "expected exactly 4 dW GEMMs (a1, b1, a2, b2)"
    );
    for gnode in dw_gemms {
        assert!(
            matches!(
                gnode.op,
                Op::Gemm {
                    transpose_lhs: true,
                    transpose_rhs: false,
                    ..
                }
            ),
            "unexpected non-dW GEMM in backward_weight: {}",
            gnode.op
        );
    }

    // 5. Bridge grads link backward_input -> backward_weight cleanly
    assert_eq!(ag.bridge_grads.len(), 5); // l1_mid, l1_out, base2 (for bias2), l2_mid, l2_out
    for bg in &ag.bridge_grads {
        assert_eq!(ag.backward_input.outputs()[bg.dx_output_idx], bg.dx_output_id);
        assert!(matches!(
            &ag.backward_weight.node(bg.dw_input_id).op,
            Op::Input { name } if name == &bg.bridge_name
        ));
    }

    // 6. Linear-layer dW-only activations (l1_mid, l2_mid) have used_by_dx == false, used_by_dw == true
    let l1_mid_saved = ag
        .saved_tensors
        .iter()
        .find(|s| s.forward_id == l1_mid)
        .expect("l1_mid should be saved");
    assert!(!l1_mid_saved.used_by_dx);
    assert!(l1_mid_saved.used_by_dw);
}

#[test]
fn pretrain_q4_ste_and_batched_2d_flatten_and_weight_tying_and_grad_acc() {
    // Batched [2, 4, 8] x tied Q4 weight [16, 8] (used twice!) with grad accumulation
    let mut b = GraphBuilder::new();
    let x = b.input("x", vec![2, 4, 8], DType::F32).unwrap();
    let w_master = b.parameter("w_master", vec![16, 8], DType::F32, true).unwrap();
    let w_q4 = b.cast(w_master, DType::q4(8).unwrap()).unwrap();
    let y1 = b.gemm(x, w_q4, false, true, GemmEpilogue::None).unwrap();
    let y2 = b.gemm(x, w_q4, false, true, GemmEpilogue::None).unwrap();
    let y = b.add(y1, y2).unwrap();
    let loss = b.sum(y, vec![0, 1, 2], false).unwrap();
    let fwd = b.build(vec![loss]).unwrap();

    let cfg = AutogradConfig::pretrain_q4_ste(loss).with_accumulate_weight_grads(true);
    let ag = differentiate(&fwd, &cfg).unwrap();

    ag.backward_input.validate().unwrap();
    ag.backward_weight.validate().unwrap();

    assert_eq!(ag.weight_grads.len(), 1);
    assert_eq!(ag.weight_grads[0].target_name, "w_master");
    assert!(ag.weight_grads[0].acc_input_id.is_some());
    assert_eq!(ag.bridge_grads.len(), 2); // y1 and y2 both feed tied w_q4 -> w_master!

    // Verify 2D flattened dW GEMMs (output shape [16, 8], NOT 3D [2, 16, 8]!)
    for node in ag.backward_weight.nodes() {
        if matches!(node.op, Op::Gemm { .. }) {
            assert_eq!(
                node.meta.shape,
                vec![16, 8],
                "batched 2D weight grad should flatten to single 2D GEMM [16, 8], got {:?}",
                node.meta.shape
            );
        }
    }

    // Verify saved w_q4 is used by dX (keeping Q4 GEMM) and NOT by dW
    let wq4_saved = ag
        .saved_tensors
        .iter()
        .find(|s| s.forward_id == w_q4)
        .expect("w_q4 saved for dX");
    assert!(wq4_saved.used_by_dx);
    assert!(!wq4_saved.used_by_dw);
    assert_eq!(wq4_saved.meta.dtype, DType::q4(8).unwrap());
}

#[test]
fn standalone_and_param_only_and_seed_input_edge_cases() {
    // 1. Pure parameter-only graph (NO Op::Input nodes!)
    let mut b = GraphBuilder::new();
    let w = b.parameter("w", vec![4, 4], DType::F32, true).unwrap();
    let sq = b.mul(w, w).unwrap();
    let loss = b.sum(sq, vec![0, 1], false).unwrap();
    let fwd = b.build(vec![loss]).unwrap();

    let ag = differentiate(&fwd, &AutogradConfig::qlora(loss)).unwrap();
    assert!(ag.backward_input.outputs().is_empty());
    assert!(ag.backward_input.nodes().is_empty());
    assert!(ag.bridge_grads.is_empty());
    assert_eq!(ag.weight_grads.len(), 1);
    assert_eq!(ag.weight_grads[0].target_name, "w");

    // 2. Standalone decoupling + SeedGrad::Input
    let mut b2 = GraphBuilder::new();
    let x = b2.input("x", vec![4, 8], DType::F32).unwrap();
    let w2 = b2.parameter("w2", vec![6, 8], DType::F32, true).unwrap();
    let y = b2.gemm(x, w2, false, true, GemmEpilogue::None).unwrap();
    let fwd2 = b2.build(vec![y]).unwrap();

    let cfg2 = AutogradConfig::qlora(y)
        .with_decouple(DecoupleStrategy::Standalone)
        .with_seed_grad(SeedGrad::Input {
            name: "d_y_upstream".into(),
        });
    let ag2 = differentiate(&fwd2, &cfg2).unwrap();
    assert!(ag2.bridge_grads.is_empty());
    assert_eq!(ag2.seed_input_name.as_deref(), Some("d_y_upstream"));
    assert!(ag2.backward_input.node_by_name("d_y_upstream").is_some());
    assert!(ag2.backward_weight.node_by_name("d_y_upstream").is_some());
    assert_eq!(ag2.input_grads.len(), 1);
    assert_eq!(ag2.weight_grads.len(), 1);
}
