//! Comprehensive Phase 3 correctness, memory-safety, and `sm_52` JIT verification suite
//! for `gemm_f32` and `gemm_q4_f32` against `xla-cpu-ref`.

use std::collections::HashMap;

use xla_codegen::{
    compute_occupancy, splitk_workspace_bytes, EpilogueKind, GemmF32Config, GemmF32Kernel,
    GemmF32LaunchArgs, GemmF32Variant, GemmQ4Config, GemmQ4Kernel, GemmQ4LaunchArgs,
    GemmQ4Variant, TargetArch,
};
use xla_cpu_ref::{allclose_f32, compare_f32, CpuEvaluator, ErrorStats, TensorData};
use xla_ir::{DType, GemmEpilogue, GraphBuilder, NodeId, TensorMeta};
use xla_runtime::{DeviceContext, VramArena};

const ALL_EPILOGUES: [EpilogueKind; 8] = [
    EpilogueKind::None,
    EpilogueKind::Bias,
    EpilogueKind::SiLU,
    EpilogueKind::BiasSiLU,
    EpilogueKind::CastF16,
    EpilogueKind::CastI8,
    EpilogueKind::BiasCastF16,
    EpilogueKind::BiasCastI8,
];

const ALL_TRANSPOSE_MODES: [(bool, bool, &str); 4] = [
    (false, false, "NN"),
    (false, true, "NT"),
    (true, false, "TN"),
    (true, true, "TT"),
];

#[derive(Default, Debug, Clone, Copy)]
struct AggStats {
    max_abs: f32,
    max_rel: f32,
    sq_sum: f64,
    total_elems: usize,
    cases: usize,
}

impl AggStats {
    fn record(&mut self, s: ErrorStats) {
        assert!(
            !s.has_nan_or_inf_mismatch,
            "NaN/Inf mismatch detected: {s:?}"
        );
        self.max_abs = self.max_abs.max(s.max_abs_err);
        self.max_rel = self.max_rel.max(s.max_rel_err);
        self.sq_sum += f64::from(s.rmse) * f64::from(s.rmse) * (s.num_elements as f64);
        self.total_elems += s.num_elements;
        self.cases += 1;
    }

    fn rmse(&self) -> f32 {
        if self.total_elems == 0 {
            0.0
        } else {
            (self.sq_sum / self.total_elems as f64).sqrt() as f32
        }
    }
}

fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            // Deterministic pseudo-random spread without exact cancellation patterns
            let x = i
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(1_013_904_223))
                ^ (i >> 3);
            let u = ((x % 2003) as f32) / 1001.0 - 1.0;
            u * scale
        })
        .collect()
}

fn f32_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

fn decode_output_to_f32(bytes: &[u8], shape: Vec<usize>, dtype: DType) -> Vec<f32> {
    TensorData::from_raw(TensorMeta::contiguous(shape, dtype), bytes.to_vec())
        .expect("decode output tensor")
        .to_f32_vec()
}

fn ir_epilogue(ep: EpilogueKind, bias_id: Option<NodeId>) -> GemmEpilogue {
    match ep {
        EpilogueKind::None | EpilogueKind::Accumulate => GemmEpilogue::None,
        EpilogueKind::Bias => GemmEpilogue::Bias {
            bias: bias_id.unwrap(),
        },
        EpilogueKind::SiLU => GemmEpilogue::SiLU,
        EpilogueKind::BiasSiLU => GemmEpilogue::BiasSiLU {
            bias: bias_id.unwrap(),
        },
        EpilogueKind::CastF16 => GemmEpilogue::Cast { to: DType::F16 },
        EpilogueKind::CastI8 => GemmEpilogue::Cast { to: DType::I8 },
        EpilogueKind::BiasCastF16 => GemmEpilogue::BiasCast {
            bias: bias_id.unwrap(),
            to: DType::F16,
        },
        EpilogueKind::BiasCastI8 => GemmEpilogue::BiasCast {
            bias: bias_id.unwrap(),
            to: DType::I8,
        },
    }
}

fn assert_epilogue_stats(ctx_label: &str, ep: EpilogueKind, stats: ErrorStats) {
    assert!(
        !stats.has_nan_or_inf_mismatch,
        "{ctx_label}: NaN/Inf mismatch: {stats:?}"
    );
    match ep.output_dtype() {
        DType::F32 => {
            let (atol, rtol) = if ep.has_silu() {
                (1e-4, 1e-4)
            } else {
                (1e-5, 1e-5)
            };
            assert!(
                stats.within_tol(atol, rtol),
                "{ctx_label}: exceeded F32 tol ({atol}, {rtol}): {stats:?}"
            );
        }
        DType::F16 => {
            assert!(
                stats.within_tol(2e-2, 2e-3),
                "{ctx_label}: exceeded F16 tol: {stats:?}"
            );
        }
        DType::I8 => {
            // Exact or at most 1 LSB at FP32 .5 rounding tie
            assert!(
                stats.max_abs_err <= 1.0,
                "{ctx_label}: exceeded I8 tol (<=1 LSB): {stats:?}"
            );
        }
        DType::Q4Block { .. } => unreachable!(),
    }
}

fn assert_epilogue_values(
    ctx_label: &str,
    ep: EpilogueKind,
    actual: &[f32],
    expected: &[f32],
    stats: ErrorStats,
    k_reassoc: bool,
) {
    assert!(
        !stats.has_nan_or_inf_mismatch,
        "{ctx_label}: NaN/Inf mismatch: {stats:?}"
    );
    match ep.output_dtype() {
        DType::F32 => {
            if !k_reassoc && !ep.has_silu() {
                assert!(
                    stats.within_tol(1e-5, 1e-5),
                    "{ctx_label}: exceeded strict F32 tol (1e-5, 1e-5): {stats:?}"
                );
            } else {
                // Elementwise allclose: |a - e| <= atol + rtol * |e|
                // Accounts for FP32 parallel K-reduction reassociation (Gemv/GemvBatch) and SiLU rcp/ex2.approx.
                let (rtol, atol) = (1e-5, 2e-4);
                assert!(
                    allclose_f32(actual, expected, rtol, atol),
                    "{ctx_label}: failed allclose(rtol={rtol}, atol={atol}): {stats:?}; max_abs_pair=({}, {}), max_rel_pair=({}, {})",
                    actual[stats.max_abs_idx],
                    expected[stats.max_abs_idx],
                    actual[stats.max_rel_idx],
                    expected[stats.max_rel_idx],
                );
            }
        }
        DType::F16 => {
            let (rtol, atol) = (2e-3, 2e-2);
            assert!(
                allclose_f32(actual, expected, rtol, atol),
                "{ctx_label}: exceeded F16 allclose(rtol={rtol}, atol={atol}): {stats:?}"
            );
        }
        DType::I8 => {
            assert!(
                stats.max_abs_err <= 1.0,
                "{ctx_label}: exceeded I8 tol (<=1 LSB): {stats:?}"
            );
        }
        DType::Q4Block { .. } => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gemm_f32_case(
    ctx: &DeviceContext,
    arena: &mut VramArena,
    kernel: &GemmF32Kernel,
    t_lhs: bool,
    t_rhs: bool,
    ep: EpilogueKind,
    m: u32,
    n: u32,
    k: u32,
    seed: usize,
) -> ErrorStats {
    let a_shape = if t_lhs {
        vec![k as usize, m as usize]
    } else {
        vec![m as usize, k as usize]
    };
    let b_shape = if t_rhs {
        vec![n as usize, k as usize]
    } else {
        vec![k as usize, n as usize]
    };
    let scale = if ep.output_dtype() == DType::I8 {
        2.0
    } else {
        1.0
    };
    let a_vals = det_f32((m * k) as usize, seed, scale);
    let b_vals = det_f32((k * n) as usize, seed + 17, scale);
    let bias_vals = det_f32(n as usize, seed + 37, 3.0);

    let mut gb = GraphBuilder::new();
    let a_id = gb.input("a", a_shape.clone(), DType::F32).unwrap();
    let b_id = gb.input("b", b_shape.clone(), DType::F32).unwrap();
    let bias_id = ep
        .has_bias()
        .then(|| gb.input("bias", vec![n as usize], DType::F32).unwrap());
    let c_id = gb
        .gemm(a_id, b_id, t_lhs, t_rhs, ir_epilogue(ep, bias_id))
        .unwrap();
    let graph = gb.build(vec![c_id]).unwrap();

    let mut feeds = HashMap::new();
    feeds.insert(a_id, TensorData::from_f32(a_shape, &a_vals).unwrap());
    feeds.insert(b_id, TensorData::from_f32(b_shape, &b_vals).unwrap());
    if let Some(bid) = bias_id {
        feeds.insert(
            bid,
            TensorData::from_f32(vec![n as usize], &bias_vals).unwrap(),
        );
    }
    let expected = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();

    arena.reset();
    let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
    let b_dev = arena.alloc_aligned(b_vals.len() * 4).unwrap();
    let out_bytes_len = (m * n) as usize * ep.output_elem_bytes();
    let c_dev = arena.alloc_aligned(out_bytes_len).unwrap();
    let bias_dev = if ep.has_bias() {
        let s = arena.alloc_aligned(bias_vals.len() * 4).unwrap();
        unsafe {
            arena
                .copy_htod_async(s, f32_as_bytes(&bias_vals), ctx.compute_stream())
                .unwrap();
        }
        Some(s)
    } else {
        None
    };

    unsafe {
        arena
            .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
            .unwrap();
        arena
            .copy_htod_async(b_dev, f32_as_bytes(&b_vals), ctx.compute_stream())
            .unwrap();
    }

    let args = GemmF32LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, bias_dev, m, n, k);
    kernel.launch(arena, ctx.compute_stream(), &args).unwrap();

    let mut out_bytes = vec![0u8; out_bytes_len];
    unsafe {
        arena
            .copy_dtoh_async(&mut out_bytes, c_dev, ctx.compute_stream())
            .unwrap();
    }
    ctx.compute_stream().synchronize().unwrap();

    let actual = decode_output_to_f32(&out_bytes, vec![m as usize, n as usize], ep.output_dtype());
    let stats = compare_f32(&actual, &expected);
    assert_epilogue_stats(
        &format!("gemm_f32(tl={t_lhs},tr={t_rhs},ep={ep:?},{m}x{n}x{k})"),
        ep,
        stats,
    );
    stats
}

#[allow(clippy::too_many_arguments)]
fn run_gemm_q4_case(
    ctx: &DeviceContext,
    arena: &mut VramArena,
    kernel: &GemmQ4Kernel,
    t_rhs: bool,
    gs: u32,
    ep: EpilogueKind,
    m: u32,
    n: u32,
    k: u32,
    a_vals: &[f32],
    b_td: &TensorData,
    bias_vals: Option<&[f32]>,
) -> ErrorStats {
    let b_shape = b_td.shape().to_vec();
    let mut gb = GraphBuilder::new();
    let a_id = gb
        .input("a", vec![m as usize, k as usize], DType::F32)
        .unwrap();
    let b_id = gb
        .input("b", b_shape, DType::q4(gs as usize).unwrap())
        .unwrap();
    let bias_id = ep
        .has_bias()
        .then(|| gb.input("bias", vec![n as usize], DType::F32).unwrap());
    let c_id = gb
        .gemm(a_id, b_id, false, t_rhs, ir_epilogue(ep, bias_id))
        .unwrap();
    let graph = gb.build(vec![c_id]).unwrap();

    let mut feeds = HashMap::new();
    feeds.insert(
        a_id,
        TensorData::from_f32(vec![m as usize, k as usize], a_vals).unwrap(),
    );
    feeds.insert(b_id, b_td.clone());
    if let Some(bid) = bias_id {
        let bv = bias_vals.expect("bias slice required");
        feeds.insert(bid, TensorData::from_f32(vec![n as usize], bv).unwrap());
    }
    let expected = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();

    arena.reset();
    let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
    let b_dev = arena.alloc_aligned(b_td.as_bytes().len()).unwrap();
    let out_bytes_len = (m * n) as usize * ep.output_elem_bytes();
    let c_dev = arena.alloc_aligned(out_bytes_len).unwrap();
    let bias_dev = if ep.has_bias() {
        let bv = bias_vals.expect("bias slice required");
        let s = arena.alloc_aligned(bv.len() * 4).unwrap();
        unsafe {
            arena
                .copy_htod_async(s, f32_as_bytes(bv), ctx.compute_stream())
                .unwrap();
        }
        Some(s)
    } else {
        None
    };

    unsafe {
        arena
            .copy_htod_async(a_dev, f32_as_bytes(a_vals), ctx.compute_stream())
            .unwrap();
        arena
            .copy_htod_async(b_dev, b_td.as_bytes(), ctx.compute_stream())
            .unwrap();
    }

    let args = GemmQ4LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, bias_dev, m, n, k);
    kernel.launch(arena, ctx.compute_stream(), &args).unwrap();

    let mut out_bytes = vec![0u8; out_bytes_len];
    unsafe {
        arena
            .copy_dtoh_async(&mut out_bytes, c_dev, ctx.compute_stream())
            .unwrap();
    }
    ctx.compute_stream().synchronize().unwrap();

    let actual = decode_output_to_f32(&out_bytes, vec![m as usize, n as usize], ep.output_dtype());
    let stats = compare_f32(&actual, &expected);
    let variant = kernel.select_variant(m, n, k);
    let k_reassoc = matches!(
        variant,
        GemmQ4Variant::Gemv | GemmQ4Variant::GemvBatch | GemmQ4Variant::Skinny
    );
    assert_epilogue_values(
        &format!("gemm_q4_f32(tr={t_rhs},g={gs},ep={ep:?},var={variant:?},{m}x{n}x{k})"),
        ep,
        &actual,
        &expected,
        stats,
        k_reassoc,
    );
    stats
}

#[test]
fn verify_gemm_f32_all_transposes_regular_and_awkward() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 32 * 1024 * 1024).expect("arena");

    let shapes: &[(u32, u32, u32)] = &[
        // Regular Large shapes (M > 32)
        (128, 128, 128),
        (256, 256, 256),
        (512, 384, 256),
        // Skinny16 shapes (M <= 16: aligned fast, fast+K-tail, and awkward prime)
        (1, 1, 1),
        (1, 128, 128),
        (13, 37, 19),
        (16, 128, 64),
        (16, 132, 68),
        (7, 13, 259),
        (3, 513, 9),
        // Skinny32 shapes (17 <= M <= 32: aligned fast, fast+K-tail, and awkward prime)
        (17, 37, 19),
        (19, 131, 65),
        (31, 68, 36),
        (32, 64, 64),
        (32, 129, 97),
        // Awkward Large shapes (M > 32)
        (33, 37, 19),
        (129, 257, 65),
        (131, 127, 17),
    ];

    for (mode_idx, &(t_lhs, t_rhs, mode_name)) in ALL_TRANSPOSE_MODES.iter().enumerate() {
        let cfg = GemmF32Config::baseline(t_lhs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
        let kernel = GemmF32Kernel::compile(&ctx, cfg).expect("compile gemm_f32");
        let mut agg = AggStats::default();
        let mut saw_s16 = false;
        let mut saw_s32 = false;
        let mut saw_large = false;

        for (shape_idx, &(m, n, k)) in shapes.iter().enumerate() {
            match kernel.select_variant(m, n, k, 1) {
                GemmF32Variant::Skinny16 => {
                    assert!(m <= 16);
                    saw_s16 = true;
                }
                GemmF32Variant::Skinny32 => {
                    assert!((17..=32).contains(&m));
                    saw_s32 = true;
                }
                GemmF32Variant::Large => {
                    assert!(m > 32);
                    saw_large = true;
                }
                GemmF32Variant::LargeBk32 => unreachable!("small arena shapes stay below 64MB B"),
            }
            let stats = run_gemm_f32_case(
                &ctx,
                &mut arena,
                &kernel,
                t_lhs,
                t_rhs,
                EpilogueKind::None,
                m,
                n,
                k,
                100 + mode_idx * 31 + shape_idx * 7,
            );
            agg.record(stats);
        }
        assert!(
            saw_s16 && saw_s32 && saw_large,
            "expected Skinny16, Skinny32, and Large coverage for {mode_name}"
        );

        println!(
            "[METRIC] gemm_f32_{mode_name}: cases={} elems={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
            agg.cases,
            agg.total_elems,
            agg.max_abs,
            agg.max_rel,
            agg.rmse()
        );
    }
}

#[test]
fn verify_gemm_f32_batched_3d_awkward() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

    // Cover Skinny16 (odd & fast+K-tail), Skinny32 (odd & fast+K-tail), and Large (odd & aligned)
    let batched_shapes: &[(u32, u32, u32, u32, GemmF32Variant)] = &[
        (3, 13, 37, 19, GemmF32Variant::Skinny16),
        (3, 16, 132, 68, GemmF32Variant::Skinny16),
        (3, 19, 23, 31, GemmF32Variant::Skinny32),
        (3, 32, 68, 36, GemmF32Variant::Skinny32),
        (2, 37, 41, 29, GemmF32Variant::Large),
    ];
    let mut agg = AggStats::default();

    for (mode_idx, &(t_lhs, t_rhs, _)) in ALL_TRANSPOSE_MODES.iter().enumerate() {
        for &ep in &[
            EpilogueKind::None,
            EpilogueKind::BiasSiLU,
            EpilogueKind::CastF16,
            EpilogueKind::BiasCastI8,
        ] {
            let cfg = GemmF32Config::baseline(t_lhs, t_rhs, ep, TargetArch::Sm61);
            let kernel = GemmF32Kernel::compile(&ctx, cfg).expect("compile batched gemm_f32");

            for (s_idx, &(batch, m, n, k, expected_var)) in batched_shapes.iter().enumerate() {
                assert_eq!(kernel.select_variant(m, n, k, batch), expected_var);

                let a_shape = if t_lhs {
                    vec![batch as usize, k as usize, m as usize]
                } else {
                    vec![batch as usize, m as usize, k as usize]
                };
                let b_shape = if t_rhs {
                    vec![batch as usize, n as usize, k as usize]
                } else {
                    vec![batch as usize, k as usize, n as usize]
                };
                let a_vals =
                    det_f32((batch * m * k) as usize, 50 + mode_idx * 13 + s_idx * 3, 1.5);
                let b_vals =
                    det_f32((batch * k * n) as usize, 70 + mode_idx * 17 + s_idx * 5, 1.5);
                let bias_vals = det_f32(n as usize, 91 + mode_idx + s_idx, 2.0);

                let mut gb = GraphBuilder::new();
                let a_id = gb.input("a", a_shape.clone(), DType::F32).unwrap();
                let b_id = gb.input("b", b_shape.clone(), DType::F32).unwrap();
                let bias_id = ep
                    .has_bias()
                    .then(|| gb.input("bias", vec![n as usize], DType::F32).unwrap());
                let c_id = gb
                    .gemm(a_id, b_id, t_lhs, t_rhs, ir_epilogue(ep, bias_id))
                    .unwrap();
                let graph = gb.build(vec![c_id]).unwrap();

                let mut feeds = HashMap::new();
                feeds.insert(a_id, TensorData::from_f32(a_shape, &a_vals).unwrap());
                feeds.insert(b_id, TensorData::from_f32(b_shape, &b_vals).unwrap());
                if let Some(bid) = bias_id {
                    feeds.insert(
                        bid,
                        TensorData::from_f32(vec![n as usize], &bias_vals).unwrap(),
                    );
                }
                let expected = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();

                arena.reset();
                let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
                let b_dev = arena.alloc_aligned(b_vals.len() * 4).unwrap();
                let out_len = (batch * m * n) as usize * ep.output_elem_bytes();
                let c_dev = arena.alloc_aligned(out_len).unwrap();
                let bias_dev = if ep.has_bias() {
                    let s = arena.alloc_aligned(bias_vals.len() * 4).unwrap();
                    unsafe {
                        arena
                            .copy_htod_async(s, f32_as_bytes(&bias_vals), ctx.compute_stream())
                            .unwrap();
                    }
                    Some(s)
                } else {
                    None
                };
                unsafe {
                    arena
                        .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                        .unwrap();
                    arena
                        .copy_htod_async(b_dev, f32_as_bytes(&b_vals), ctx.compute_stream())
                        .unwrap();
                }

                let args = GemmF32LaunchArgs::gemm_batched(
                    a_dev, b_dev, c_dev, bias_dev, batch, m, n, k, ep,
                );
                kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();

                let mut out_bytes = vec![0u8; out_len];
                unsafe {
                    arena
                        .copy_dtoh_async(&mut out_bytes, c_dev, ctx.compute_stream())
                        .unwrap();
                }
                ctx.compute_stream().synchronize().unwrap();

                let actual = decode_output_to_f32(
                    &out_bytes,
                    vec![batch as usize, m as usize, n as usize],
                    ep.output_dtype(),
                );
                let stats = compare_f32(&actual, &expected);
                assert_epilogue_stats(
                    &format!(
                        "gemm_f32_batched(tl={t_lhs},tr={t_rhs},ep={ep:?},{expected_var:?},{batch}x{m}x{n}x{k})"
                    ),
                    ep,
                    stats,
                );
                agg.record(stats);
            }
        }
    }

    println!(
        "[METRIC] gemm_f32_batched: cases={} elems={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg.cases,
        agg.total_elems,
        agg.max_abs,
        agg.max_rel,
        agg.rmse()
    );
}

#[test]
fn verify_gemm_f32_all_epilogues() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

    // Cover Skinny16, Skinny32, and Large (both aligned/fast+tail and awkward prime) across ALL 4 transposes
    let shapes: &[(u32, u32, u32, GemmF32Variant)] = &[
        (13, 37, 19, GemmF32Variant::Skinny16),
        (16, 132, 68, GemmF32Variant::Skinny16),
        (17, 37, 19, GemmF32Variant::Skinny32),
        (32, 68, 36, GemmF32Variant::Skinny32),
        (128, 128, 64, GemmF32Variant::Large),
        (129, 257, 65, GemmF32Variant::Large),
    ];
    let mut agg_f32 = AggStats::default();
    let mut agg_silu = AggStats::default();
    let mut agg_f16 = AggStats::default();
    let mut agg_i8 = AggStats::default();

    for (ep_idx, &ep) in ALL_EPILOGUES.iter().enumerate() {
        for &(t_lhs, t_rhs, _) in &ALL_TRANSPOSE_MODES {
            let cfg = GemmF32Config::baseline(t_lhs, t_rhs, ep, TargetArch::Sm61);
            let kernel = GemmF32Kernel::compile(&ctx, cfg).expect("compile gemm_f32 epilogue");
            for (s_idx, &(m, n, k, expected_var)) in shapes.iter().enumerate() {
                assert_eq!(kernel.select_variant(m, n, k, 1), expected_var);
                let stats = run_gemm_f32_case(
                    &ctx,
                    &mut arena,
                    &kernel,
                    t_lhs,
                    t_rhs,
                    ep,
                    m,
                    n,
                    k,
                    200 + ep_idx * 19 + s_idx * 5 + usize::from(t_lhs) * 2 + usize::from(t_rhs),
                );
                match ep {
                    EpilogueKind::None | EpilogueKind::Bias | EpilogueKind::Accumulate => agg_f32.record(stats),
                    EpilogueKind::SiLU | EpilogueKind::BiasSiLU => agg_silu.record(stats),
                    EpilogueKind::CastF16 | EpilogueKind::BiasCastF16 => agg_f16.record(stats),
                    EpilogueKind::CastI8 | EpilogueKind::BiasCastI8 => agg_i8.record(stats),
                }
            }
        }
    }

    println!(
        "[METRIC] gemm_f32_ep_f32: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_f32.cases,
        agg_f32.max_abs,
        agg_f32.max_rel,
        agg_f32.rmse()
    );
    println!(
        "[METRIC] gemm_f32_ep_silu: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_silu.cases,
        agg_silu.max_abs,
        agg_silu.max_rel,
        agg_silu.rmse()
    );
    println!(
        "[METRIC] gemm_f32_ep_f16: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_f16.cases,
        agg_f16.max_abs,
        agg_f16.max_rel,
        agg_f16.rmse()
    );
    println!(
        "[METRIC] gemm_f32_ep_i8: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_i8.cases,
        agg_i8.max_abs,
        agg_i8.max_rel,
        agg_i8.rmse()
    );
}

#[test]
fn verify_gemm_q4_f32_nt_and_nn_group_sizes_and_shapes() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

    let group_sizes: &[u32] = &[2, 6, 32, 64, 128];
    let shapes: &[(u32, u32, u32)] = &[
        (1, 1, 1),
        (1, 128, 128),
        (13, 37, 19),
        (129, 257, 65),
        (7, 13, 259),
        (17, 131, 127),
        (256, 256, 256),
    ];

    for &(t_rhs, mode_name) in &[(true, "NT"), (false, "NN")] {
        let mut agg = AggStats::default();
        for &gs in group_sizes {
            let cfg = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
            let kernel = GemmQ4Kernel::compile(&ctx, cfg)
                .unwrap_or_else(|e| panic!("compile q4 {mode_name} g={gs}: {e}"));

            for (s_idx, &(m, n, k)) in shapes.iter().enumerate() {
                let a_vals = det_f32((m * k) as usize, 300 + gs as usize + s_idx * 7, 1.0);
                let b_vals = det_f32((k * n) as usize, 400 + gs as usize + s_idx * 11, 1.0);
                let b_shape = if t_rhs {
                    vec![n as usize, k as usize]
                } else {
                    vec![k as usize, n as usize]
                };
                let b_td = TensorData::quantize_q4(b_shape, &b_vals, gs as usize).unwrap();

                let stats = run_gemm_q4_case(
                    &ctx,
                    &mut arena,
                    &kernel,
                    t_rhs,
                    gs,
                    EpilogueKind::None,
                    m,
                    n,
                    k,
                    &a_vals,
                    &b_td,
                    None,
                );
                agg.record(stats);
            }
        }
        println!(
            "[METRIC] gemm_q4_{mode_name}: cases={} elems={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
            agg.cases,
            agg.total_elems,
            agg.max_abs,
            agg.max_rel,
            agg.rmse()
        );
    }
}

#[test]
fn verify_gemm_q4_f32_all_epilogues_and_edge_values() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

    let mut agg_ep_f32 = AggStats::default();
    let mut agg_ep_silu = AggStats::default();
    let mut agg_ep_f16 = AggStats::default();
    let mut agg_ep_i8 = AggStats::default();

    // 1. All 8 epilogues across BOTH NT and NN on awkward shapes & non-pow2/pow2 group sizes
    let ep_shapes: &[(u32, u32, u32, u32)] = &[(13, 37, 19, 6), (129, 257, 65, 32)];
    for &(m, n, k, gs) in ep_shapes {
        for &t_rhs in &[true, false] {
            let a_vals = det_f32((m * k) as usize, 500 + gs as usize, 1.5);
            let b_vals = det_f32((k * n) as usize, 600 + gs as usize, 1.5);
            let bias_vals = det_f32(n as usize, 700 + gs as usize, 2.5);
            let b_shape = if t_rhs {
                vec![n as usize, k as usize]
            } else {
                vec![k as usize, n as usize]
            };
            let b_td = TensorData::quantize_q4(b_shape, &b_vals, gs as usize).unwrap();

            for &ep in &ALL_EPILOGUES {
                let cfg = GemmQ4Config::baseline(gs, t_rhs, ep, TargetArch::Sm61);
                let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile q4 epilogue");
                let stats = run_gemm_q4_case(
                    &ctx,
                    &mut arena,
                    &kernel,
                    t_rhs,
                    gs,
                    ep,
                    m,
                    n,
                    k,
                    &a_vals,
                    &b_td,
                    ep.has_bias().then_some(bias_vals.as_slice()),
                );
                match ep {
                    EpilogueKind::None | EpilogueKind::Bias | EpilogueKind::Accumulate => agg_ep_f32.record(stats),
                    EpilogueKind::SiLU | EpilogueKind::BiasSiLU => agg_ep_silu.record(stats),
                    EpilogueKind::CastF16 | EpilogueKind::BiasCastF16 => agg_ep_f16.record(stats),
                    EpilogueKind::CastI8 | EpilogueKind::BiasCastI8 => agg_ep_i8.record(stats),
                }
            }
        }
    }

    // 2. Edge values: all-zero Q4 weights, negative/positive extremes, non-multiple-of-group-size N*K
    let mut agg_edge = AggStats::default();
    let edge_cases: &[(u32, u32, u32, u32)] = &[
        (13, 37, 19, 32), // N*K = 703 (prime, 703 % 32 = 31)
        (5, 3, 11, 32),   // N*K = 33 (33 % 32 = 1 trailing element)
        (5, 3, 21, 64),   // N*K = 63 (63 % 64 = 63, < 1 full group)
        (7, 13, 19, 128), // N*K = 247 (247 % 128 = 119)
        (9, 11, 13, 6),   // N*K = 143 (143 % 6 = 5)
        (7, 9, 11, 2),    // N*K = 99 (odd with g=2)
    ];

    for &(m, n, k, gs) in edge_cases {
        for &t_rhs in &[true, false] {
            let b_shape = if t_rhs {
                vec![n as usize, k as usize]
            } else {
                vec![k as usize, n as usize]
            };

            // (a) All-zero Q4 weights (None & Bias)
            let a_vals = det_f32((m * k) as usize, 801, 5.0);
            let b_zeros = vec![0.0f32; (k * n) as usize];
            let b_td_zero = TensorData::quantize_q4(b_shape.clone(), &b_zeros, gs as usize).unwrap();
            let k_none = GemmQ4Kernel::compile(
                &ctx,
                GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm61),
            )
            .unwrap();
            let st_z0 = run_gemm_q4_case(
                &ctx,
                &mut arena,
                &k_none,
                t_rhs,
                gs,
                EpilogueKind::None,
                m,
                n,
                k,
                &a_vals,
                &b_td_zero,
                None,
            );
            assert_eq!(st_z0.max_abs_err, 0.0, "all-zero Q4 weights must produce exact 0");
            agg_edge.record(st_z0);

            let bias_vals = det_f32(n as usize, 802, 7.0);
            let k_bias = GemmQ4Kernel::compile(
                &ctx,
                GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::Bias, TargetArch::Sm61),
            )
            .unwrap();
            let st_zb = run_gemm_q4_case(
                &ctx,
                &mut arena,
                &k_bias,
                t_rhs,
                gs,
                EpilogueKind::Bias,
                m,
                n,
                k,
                &a_vals,
                &b_td_zero,
                Some(&bias_vals),
            );
            assert_eq!(
                st_zb.max_abs_err, 0.0,
                "all-zero Q4 weights + bias must produce exact bias"
            );
            agg_edge.record(st_zb);

            // (b) Extreme positive/negative weights exercising q=0 (-8*s), q=8 (0), q=15 (+7*s)
            let pattern = [-700.0f32, 700.0, -800.0, 0.0, 1e-3, -1e-3, 350.0, -450.0];
            let b_ext: Vec<f32> = (0..(k * n) as usize)
                .map(|i| pattern[i % pattern.len()])
                .collect();
            let a_ext: Vec<f32> = (0..(m * k) as usize)
                .map(|i| if i % 2 == 0 { 0.5 } else { -0.25 })
                .collect();
            let b_td_ext = TensorData::quantize_q4(b_shape, &b_ext, gs as usize).unwrap();
            let st_ext = run_gemm_q4_case(
                &ctx,
                &mut arena,
                &k_none,
                t_rhs,
                gs,
                EpilogueKind::None,
                m,
                n,
                k,
                &a_ext,
                &b_td_ext,
                None,
            );
            agg_edge.record(st_ext);
        }
    }

    println!(
        "[METRIC] gemm_q4_ep_f32: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_ep_f32.cases,
        agg_ep_f32.max_abs,
        agg_ep_f32.max_rel,
        agg_ep_f32.rmse()
    );
    println!(
        "[METRIC] gemm_q4_ep_silu: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_ep_silu.cases,
        agg_ep_silu.max_abs,
        agg_ep_silu.max_rel,
        agg_ep_silu.rmse()
    );
    println!(
        "[METRIC] gemm_q4_ep_f16: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_ep_f16.cases,
        agg_ep_f16.max_abs,
        agg_ep_f16.max_rel,
        agg_ep_f16.rmse()
    );
    println!(
        "[METRIC] gemm_q4_ep_i8: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_ep_i8.cases,
        agg_ep_i8.max_abs,
        agg_ep_i8.max_rel,
        agg_ep_i8.rmse()
    );
    println!(
        "[METRIC] gemm_q4_edge: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_edge.cases,
        agg_edge.max_abs,
        agg_edge.max_rel,
        agg_edge.rmse()
    );
}

fn build_canary_pattern(len: usize) -> Vec<u8> {
    const WORD: [u8; 4] = 0xDEAD_BEEFu32.to_le_bytes();
    (0..len).map(|i| WORD[i & 3]).collect()
}

#[test]
fn verify_memory_safety_canary_no_oob_writes() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

    // 512 bytes directly before and directly after the exact output byte range (no gap!)
    const CANARY_BYTES: usize = 512;
    let lead_expected = build_canary_pattern(CANARY_BYTES);
    let trail_expected = build_canary_pattern(CANARY_BYTES);

    let shapes: &[(u32, u32, u32)] = &[
        (1, 1, 1),     // Skinny16 edge M=1
        (1, 132, 68),  // Skinny16 fast+K-tail M=1
        (13, 37, 19),  // Skinny16 awkward prime M=13
        (16, 129, 64), // Skinny16 boundary M=16
        (17, 65, 33),  // Skinny32 boundary M=17
        (31, 68, 36),  // Skinny32 fast+K-tail M=31
        (32, 129, 64), // Skinny32 boundary M=32
        (129, 257, 65),// Large awkward prime M=129
    ];
    let epilogues = [
        EpilogueKind::None,
        EpilogueKind::BiasSiLU,
        EpilogueKind::CastF16,
        EpilogueKind::CastI8,
        EpilogueKind::BiasCastI8,
    ];

    let mut total_checks = 0usize;
    let mut saw_f32_variants = [false; 3]; // Skinny16, Skinny32, Large (LargeBk32 tested in dedicated 64MB+ canary test)

    // 1. gemm_f32 canary checks across all 4 transposes, Skinny16/Skinny32/Large, and F32/F16/I8 outputs
    for &(t_lhs, t_rhs, mode_name) in &ALL_TRANSPOSE_MODES {
        for &ep in &epilogues {
            let cfg = GemmF32Config::baseline(t_lhs, t_rhs, ep, TargetArch::Sm61);
            let kernel = GemmF32Kernel::compile(&ctx, cfg).expect("compile gemm_f32 canary");

            for &(m, n, k) in shapes {
                match kernel.select_variant(m, n, k, 1) {
                    GemmF32Variant::Skinny16 => saw_f32_variants[0] = true,
                    GemmF32Variant::Skinny32 => saw_f32_variants[1] = true,
                    GemmF32Variant::Large => saw_f32_variants[2] = true,
                    GemmF32Variant::LargeBk32 => unreachable!(),
                }
                let a_vals = det_f32((m * k) as usize, 901, 1.0);
                let b_vals = det_f32((k * n) as usize, 902, 1.0);
                let bias_vals = det_f32(n as usize, 903, 1.5);

                let a_shape = if t_lhs {
                    vec![k as usize, m as usize]
                } else {
                    vec![m as usize, k as usize]
                };
                let b_shape = if t_rhs {
                    vec![n as usize, k as usize]
                } else {
                    vec![k as usize, n as usize]
                };

                let mut gb = GraphBuilder::new();
                let a_id = gb.input("a", a_shape.clone(), DType::F32).unwrap();
                let b_id = gb.input("b", b_shape.clone(), DType::F32).unwrap();
                let bias_id = ep
                    .has_bias()
                    .then(|| gb.input("bias", vec![n as usize], DType::F32).unwrap());
                let c_id = gb
                    .gemm(a_id, b_id, t_lhs, t_rhs, ir_epilogue(ep, bias_id))
                    .unwrap();
                let graph = gb.build(vec![c_id]).unwrap();
                let mut feeds = HashMap::new();
                feeds.insert(a_id, TensorData::from_f32(a_shape, &a_vals).unwrap());
                feeds.insert(b_id, TensorData::from_f32(b_shape, &b_vals).unwrap());
                if let Some(bid) = bias_id {
                    feeds.insert(
                        bid,
                        TensorData::from_f32(vec![n as usize], &bias_vals).unwrap(),
                    );
                }
                let expected = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();

                let out_bytes_len = (m * n) as usize * ep.output_elem_bytes();
                let total_c_bytes = CANARY_BYTES + out_bytes_len + CANARY_BYTES;
                let mut host_init = Vec::with_capacity(total_c_bytes);
                host_init.extend_from_slice(&lead_expected);
                host_init.resize(CANARY_BYTES + out_bytes_len, 0xA5);
                host_init.extend_from_slice(&trail_expected);

                arena.reset();
                let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
                let b_dev = arena.alloc_aligned(b_vals.len() * 4).unwrap();
                let c_full = arena.alloc_aligned(total_c_bytes).unwrap();
                let c_inner = c_full.subslice(CANARY_BYTES, out_bytes_len).unwrap();
                let bias_dev = if ep.has_bias() {
                    let s = arena.alloc_aligned(bias_vals.len() * 4).unwrap();
                    unsafe {
                        arena
                            .copy_htod_async(s, f32_as_bytes(&bias_vals), ctx.compute_stream())
                            .unwrap();
                    }
                    Some(s)
                } else {
                    None
                };

                unsafe {
                    arena
                        .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                        .unwrap();
                    arena
                        .copy_htod_async(b_dev, f32_as_bytes(&b_vals), ctx.compute_stream())
                        .unwrap();
                    arena
                        .copy_htod_async(c_full, &host_init, ctx.compute_stream())
                        .unwrap();
                }

                let args = GemmF32LaunchArgs::gemm_2d(a_dev, b_dev, c_inner, bias_dev, m, n, k);
                kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();

                let mut host_out = vec![0u8; total_c_bytes];
                unsafe {
                    arena
                        .copy_dtoh_async(&mut host_out, c_full, ctx.compute_stream())
                        .unwrap();
                }
                ctx.compute_stream().synchronize().unwrap();

                assert_eq!(
                    &host_out[..CANARY_BYTES],
                    lead_expected.as_slice(),
                    "OOB leading canary corruption in gemm_f32 {mode_name} {ep:?} ({m}x{n}x{k})"
                );
                assert_eq!(
                    &host_out[CANARY_BYTES + out_bytes_len..],
                    trail_expected.as_slice(),
                    "OOB trailing canary corruption in gemm_f32 {mode_name} {ep:?} ({m}x{n}x{k})"
                );

                let actual = decode_output_to_f32(
                    &host_out[CANARY_BYTES..CANARY_BYTES + out_bytes_len],
                    vec![m as usize, n as usize],
                    ep.output_dtype(),
                );
                let stats = compare_f32(&actual, &expected);
                assert_epilogue_stats(
                    &format!("canary_gemm_f32({mode_name},{ep:?},{m}x{n}x{k})"),
                    ep,
                    stats,
                );
                total_checks += 1;
            }
        }
    }

    // 2. gemm_q4_f32 canary checks across NT & NN, gs in {6, 32}, all dispatch tiers
    //    (M=1 Gemv/tiny_m, M=3/8 GemvBatch/tiny_m, M=17/32 Skinny, M=129 Large), and F32/F16/I8 outputs
    let q4_canary_shapes: &[(u32, u32, u32)] = &[
        (1, 1, 1),
        (1, 37, 256),  // M=1 NT Gemv (tail N cols)
        (1, 288, 256), // M=1 NN Gemv (N=288 non-pow2, non-mult of 256)
        (1, 257, 259), // M=1 awkward prime (tiny_m fallback)
        (3, 129, 256), // M=3 NT GemvBatch / NN tiny_m
        (3, 129, 257), // M=3 awkward prime (tiny_m)
        (8, 259, 256), // M=8 NT GemvBatch (tail N) / NN tiny_m
        (13, 37, 19),  // M=13 Skinny awkward prime
        (17, 131, 127),// M=17 Skinny awkward prime
        (32, 259, 128),// M=32 Skinny tail N
        (129, 257, 65),// M=129 Large awkward prime
    ];
    let q4_canary_epilogues = [
        EpilogueKind::None,
        EpilogueKind::BiasSiLU,
        EpilogueKind::CastF16,
        EpilogueKind::CastI8,
        EpilogueKind::BiasCastI8,
    ];
    let mut saw_variants = [false; 4];
    for &(t_rhs, mode_name) in &[(true, "NT"), (false, "NN")] {
        for &gs in &[6u32, 32u32] {
            for &ep in &q4_canary_epilogues {
                let cfg = GemmQ4Config::baseline(gs, t_rhs, ep, TargetArch::Sm61);
                let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile gemm_q4 canary");

                for &(m, n, k) in q4_canary_shapes {
                    match kernel.select_variant(m, n, k) {
                        GemmQ4Variant::Gemv => saw_variants[0] = true,
                        GemmQ4Variant::GemvBatch => saw_variants[1] = true,
                        GemmQ4Variant::Skinny => saw_variants[2] = true,
                        GemmQ4Variant::Large => saw_variants[3] = true,
                    }
                    let a_vals = det_f32((m * k) as usize, 911, 1.0);
                    let b_vals = det_f32((k * n) as usize, 912, 1.0);
                    let bias_vals = det_f32(n as usize, 913, 1.5);
                    let b_shape = if t_rhs {
                        vec![n as usize, k as usize]
                    } else {
                        vec![k as usize, n as usize]
                    };
                    let b_td = TensorData::quantize_q4(b_shape.clone(), &b_vals, gs as usize).unwrap();

                    let mut gb = GraphBuilder::new();
                    let a_id = gb
                        .input("a", vec![m as usize, k as usize], DType::F32)
                        .unwrap();
                    let b_id = gb
                        .input("b", b_shape, DType::q4(gs as usize).unwrap())
                        .unwrap();
                    let bias_id = ep
                        .has_bias()
                        .then(|| gb.input("bias", vec![n as usize], DType::F32).unwrap());
                    let c_id = gb
                        .gemm(a_id, b_id, false, t_rhs, ir_epilogue(ep, bias_id))
                        .unwrap();
                    let graph = gb.build(vec![c_id]).unwrap();
                    let mut feeds = HashMap::new();
                    feeds.insert(
                        a_id,
                        TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
                    );
                    feeds.insert(b_id, b_td.clone());
                    if let Some(bid) = bias_id {
                        feeds.insert(
                            bid,
                            TensorData::from_f32(vec![n as usize], &bias_vals).unwrap(),
                        );
                    }
                    let expected = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();

                    let out_bytes_len = (m * n) as usize * ep.output_elem_bytes();
                    let total_c_bytes = CANARY_BYTES + out_bytes_len + CANARY_BYTES;
                    let mut host_init = Vec::with_capacity(total_c_bytes);
                    host_init.extend_from_slice(&lead_expected);
                    host_init.resize(CANARY_BYTES + out_bytes_len, 0xA5);
                    host_init.extend_from_slice(&trail_expected);

                    arena.reset();
                    let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
                    let b_dev = arena.alloc_aligned(b_td.as_bytes().len()).unwrap();
                    let c_full = arena.alloc_aligned(total_c_bytes).unwrap();
                    let c_inner = c_full.subslice(CANARY_BYTES, out_bytes_len).unwrap();
                    let bias_dev = if ep.has_bias() {
                        let s = arena.alloc_aligned(bias_vals.len() * 4).unwrap();
                        unsafe {
                            arena
                                .copy_htod_async(s, f32_as_bytes(&bias_vals), ctx.compute_stream())
                                .unwrap();
                        }
                        Some(s)
                    } else {
                        None
                    };

                    unsafe {
                        arena
                            .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                            .unwrap();
                        arena
                            .copy_htod_async(b_dev, b_td.as_bytes(), ctx.compute_stream())
                            .unwrap();
                        arena
                            .copy_htod_async(c_full, &host_init, ctx.compute_stream())
                            .unwrap();
                    }

                    let args = GemmQ4LaunchArgs::gemm_2d(a_dev, b_dev, c_inner, bias_dev, m, n, k);
                    kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();

                    let mut host_out = vec![0u8; total_c_bytes];
                    unsafe {
                        arena
                            .copy_dtoh_async(&mut host_out, c_full, ctx.compute_stream())
                            .unwrap();
                    }
                    ctx.compute_stream().synchronize().unwrap();

                    assert_eq!(
                        &host_out[..CANARY_BYTES],
                        lead_expected.as_slice(),
                        "OOB leading canary corruption in gemm_q4 {mode_name} g={gs} {ep:?} ({m}x{n}x{k})"
                    );
                    assert_eq!(
                        &host_out[CANARY_BYTES + out_bytes_len..],
                        trail_expected.as_slice(),
                        "OOB trailing canary corruption in gemm_q4 {mode_name} g={gs} {ep:?} ({m}x{n}x{k})"
                    );

                    let actual = decode_output_to_f32(
                        &host_out[CANARY_BYTES..CANARY_BYTES + out_bytes_len],
                        vec![m as usize, n as usize],
                        ep.output_dtype(),
                    );
                    let stats = compare_f32(&actual, &expected);
                    let k_reassoc = matches!(
                        kernel.select_variant(m, n, k),
                        GemmQ4Variant::Gemv | GemmQ4Variant::GemvBatch | GemmQ4Variant::Skinny
                    );
                    assert_epilogue_values(
                        &format!("canary_gemm_q4({mode_name},g={gs},{ep:?},{m}x{n}x{k})"),
                        ep,
                        &actual,
                        &expected,
                        stats,
                        k_reassoc,
                    );
                    total_checks += 1;
                }
            }
        }
    }
    assert!(
        saw_f32_variants.iter().all(|&v| v),
        "canary checks must cover Skinny16, Skinny32, Large, got {saw_f32_variants:?}"
    );
    assert!(
        saw_variants.iter().all(|&v| v),
        "canary checks must cover all 4 Q4 dispatch variants, got {saw_variants:?}"
    );

    println!(
        "[METRIC] canary_oob_checks: passed={total_checks} corrupted=0 f32_tiers=3(+LargeBk32_test) all_4_q4_tiers=true"
    );
}

fn apply_cpu_epilogue_from_raw(
    raw_c: &[f32],
    shape: Vec<usize>,
    bias: Option<&[f32]>,
    ep: EpilogueKind,
) -> Vec<f32> {
    let n = *shape.last().expect("rank >= 2");
    let mut vals = raw_c.to_vec();
    if ep.has_bias() {
        let b = bias.expect("bias slice required");
        assert_eq!(b.len(), n);
        for (idx, v) in vals.iter_mut().enumerate() {
            *v += b[idx % n];
        }
    }
    if ep.has_silu() {
        for v in &mut vals {
            *v = *v / (1.0 + (-*v).exp());
        }
    }
    TensorData::from_f32_as_dtype(shape, &vals, ep.output_dtype())
        .expect("cast cpu epilogue")
        .to_f32_vec()
}

#[test]
fn verify_gemm_f32_large_bk32_real_dispatch_epilogues_batched_and_canary() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    // Needs ~175 MB for batched 2x(36x132x127140) A+B+C+canaries
    let mut arena = VramArena::new(&ctx, 224 * 1024 * 1024).expect("arena 224MB");
    const CANARY_BYTES: usize = 512;
    let lead_expected = build_canary_pattern(CANARY_BYTES);
    let trail_expected = build_canary_pattern(CANARY_BYTES);

    // 1. Verify NN and TN stay on Large even when B > 64MB and ctas < 40
    for &(t_lhs, t_rhs) in &[(false, false), (true, false)] {
        let k = GemmF32Kernel::compile(
            &ctx,
            GemmF32Config::baseline(t_lhs, t_rhs, EpilogueKind::None, TargetArch::Sm61),
        )
        .unwrap();
        assert_eq!(k.select_variant(36, 132, 127_140, 1), GemmF32Variant::Large);
    }

    let mut agg_f32 = AggStats::default();
    let mut agg_silu = AggStats::default();
    let mut agg_f16 = AggStats::default();
    let mut agg_i8 = AggStats::default();
    let mut agg_batched = AggStats::default();
    let mut canary_checks = 0usize;

    // 2. Real LargeBk32 dispatch on NT & TT:
    //    (a) (36, 132, 127140): ctas=2 < 40, B=67.13MB > 64MB; hits FAST_K_LOOP (stream_a + single_buf_smem)
    //        + OOB M/N tile guards + K-tail (127140 % 32 == 4) -> FALLBACK_ENTRY across ALL 8 epilogues + canaries
    //    (b) (33, 129, 131073): ctas=2 < 40, B=67.63MB > 64MB; pure awkward odd fallback under LargeBk32 + canary
    for &(t_lhs, mode_name) in &[(false, "NT"), (true, "TT")] {
        let (m, n, k) = (36u32, 132u32, 127_140u32);
        let a_shape = if t_lhs {
            vec![k as usize, m as usize]
        } else {
            vec![m as usize, k as usize]
        };
        let b_shape = vec![n as usize, k as usize];
        // Scale 0.05 keeps K=127140 dot products well-conditioned in [-3, +3] for F32/SiLU/F16/I8
        let a_vals = det_f32((m * k) as usize, 2001 + usize::from(t_lhs) * 7, 0.05);
        let b_vals = det_f32((n * k) as usize, 2011 + usize::from(t_lhs) * 11, 0.05);
        let bias_vals = det_f32(n as usize, 2021 + usize::from(t_lhs), 1.5);

        // Compute exact xla-cpu-ref base matmul once per transpose mode
        let mut gb = GraphBuilder::new();
        let a_id = gb.input("a", a_shape.clone(), DType::F32).unwrap();
        let b_id = gb.input("b", b_shape.clone(), DType::F32).unwrap();
        let c_id = gb
            .gemm(a_id, b_id, t_lhs, true, GemmEpilogue::None)
            .unwrap();
        let graph = gb.build(vec![c_id]).unwrap();
        let mut feeds = HashMap::new();
        feeds.insert(a_id, TensorData::from_f32(a_shape, &a_vals).unwrap());
        feeds.insert(b_id, TensorData::from_f32(b_shape, &b_vals).unwrap());
        let cpu_raw_c = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();

        // Upload A, B, bias once for all 8 epilogues
        arena.reset();
        let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
        let b_dev = arena.alloc_aligned(b_vals.len() * 4).unwrap();
        let bias_dev = arena.alloc_aligned(bias_vals.len() * 4).unwrap();
        unsafe {
            arena
                .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(b_dev, f32_as_bytes(&b_vals), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(bias_dev, f32_as_bytes(&bias_vals), ctx.compute_stream())
                .unwrap();
        }
        let cp = arena.checkpoint();

        for &ep in &ALL_EPILOGUES {
            arena.restore(cp);
            let cfg = GemmF32Config::baseline(t_lhs, true, ep, TargetArch::Sm61);
            let kernel = GemmF32Kernel::compile(&ctx, cfg).expect("compile LargeBk32 epilogue");
            assert_eq!(
                kernel.select_variant(m, n, k, 1),
                GemmF32Variant::LargeBk32,
                "{mode_name} {ep:?} must dispatch to LargeBk32"
            );

            let out_bytes_len = (m * n) as usize * ep.output_elem_bytes();
            let total_c_bytes = CANARY_BYTES + out_bytes_len + CANARY_BYTES;
            let mut host_init = Vec::with_capacity(total_c_bytes);
            host_init.extend_from_slice(&lead_expected);
            host_init.resize(CANARY_BYTES + out_bytes_len, 0xA5);
            host_init.extend_from_slice(&trail_expected);

            let c_full = arena.alloc_aligned(total_c_bytes).unwrap();
            let c_inner = c_full.subslice(CANARY_BYTES, out_bytes_len).unwrap();
            unsafe {
                arena
                    .copy_htod_async(c_full, &host_init, ctx.compute_stream())
                    .unwrap();
            }

            let args = GemmF32LaunchArgs::gemm_2d(
                a_dev,
                b_dev,
                c_inner,
                ep.has_bias().then_some(bias_dev),
                m,
                n,
                k,
            );
            kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();

            let mut host_out = vec![0u8; total_c_bytes];
            unsafe {
                arena
                    .copy_dtoh_async(&mut host_out, c_full, ctx.compute_stream())
                    .unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();

            assert_eq!(
                &host_out[..CANARY_BYTES],
                lead_expected.as_slice(),
                "OOB leading canary corruption in LargeBk32 {mode_name} {ep:?} ({m}x{n}x{k})"
            );
            assert_eq!(
                &host_out[CANARY_BYTES + out_bytes_len..],
                trail_expected.as_slice(),
                "OOB trailing canary corruption in LargeBk32 {mode_name} {ep:?} ({m}x{n}x{k})"
            );
            canary_checks += 1;

            let actual = decode_output_to_f32(
                &host_out[CANARY_BYTES..CANARY_BYTES + out_bytes_len],
                vec![m as usize, n as usize],
                ep.output_dtype(),
            );
            let expected = apply_cpu_epilogue_from_raw(
                &cpu_raw_c,
                vec![m as usize, n as usize],
                ep.has_bias().then_some(bias_vals.as_slice()),
                ep,
            );
            let stats = compare_f32(&actual, &expected);
            let k_reassoc = kernel.select_split_k(m, n, k, 1, false) > 1;
            assert_epilogue_values(
                &format!("large_bk32({mode_name},{ep:?},{m}x{n}x{k})"),
                ep,
                &actual,
                &expected,
                stats,
                k_reassoc,
            );
            match ep {
                EpilogueKind::None | EpilogueKind::Bias | EpilogueKind::Accumulate => agg_f32.record(stats),
                EpilogueKind::SiLU | EpilogueKind::BiasSiLU => agg_silu.record(stats),
                EpilogueKind::CastF16 | EpilogueKind::BiasCastF16 => agg_f16.record(stats),
                EpilogueKind::CastI8 | EpilogueKind::BiasCastI8 => agg_i8.record(stats),
            }
        }

        // 3. Batched 3D LargeBk32 (batch=2, ctas=4 < 40, distinct A/B/C slices per batch):
        //    Batch 0 = (A, B) -> C0; Batch 1 = (row-reversed A, -B) -> bit-exact -row_rev(C0)
        let batch = 2u32;
        let mut a_b1 = vec![0.0f32; a_vals.len()];
        if !t_lhs {
            for r in 0..m as usize {
                let src = (m as usize - 1 - r) * (k as usize);
                let dst = r * (k as usize);
                a_b1[dst..dst + k as usize].copy_from_slice(&a_vals[src..src + k as usize]);
            }
        } else {
            for p in 0..k as usize {
                for r in 0..m as usize {
                    a_b1[p * (m as usize) + r] =
                        a_vals[p * (m as usize) + (m as usize - 1 - r)];
                }
            }
        }
        let b_b1: Vec<f32> = b_vals.iter().map(|&v| -v).collect();
        let mut expected_batched_raw = Vec::with_capacity(2 * cpu_raw_c.len());
        expected_batched_raw.extend_from_slice(&cpu_raw_c);
        for r in 0..m as usize {
            let src = (m as usize - 1 - r) * (n as usize);
            for c in 0..n as usize {
                expected_batched_raw.push(-cpu_raw_c[src + c]);
            }
        }

        arena.reset();
        let a_b_dev = arena.alloc_aligned(2 * a_vals.len() * 4).unwrap();
        let b_b_dev = arena.alloc_aligned(2 * b_vals.len() * 4).unwrap();
        let bias_b_dev = arena.alloc_aligned(bias_vals.len() * 4).unwrap();
        unsafe {
            arena
                .copy_htod_async(
                    a_b_dev.subslice(0, a_vals.len() * 4).unwrap(),
                    f32_as_bytes(&a_vals),
                    ctx.compute_stream(),
                )
                .unwrap();
            arena
                .copy_htod_async(
                    a_b_dev.subslice(a_vals.len() * 4, a_b1.len() * 4).unwrap(),
                    f32_as_bytes(&a_b1),
                    ctx.compute_stream(),
                )
                .unwrap();
            arena
                .copy_htod_async(
                    b_b_dev.subslice(0, b_vals.len() * 4).unwrap(),
                    f32_as_bytes(&b_vals),
                    ctx.compute_stream(),
                )
                .unwrap();
            arena
                .copy_htod_async(
                    b_b_dev.subslice(b_vals.len() * 4, b_b1.len() * 4).unwrap(),
                    f32_as_bytes(&b_b1),
                    ctx.compute_stream(),
                )
                .unwrap();
            arena
                .copy_htod_async(bias_b_dev, f32_as_bytes(&bias_vals), ctx.compute_stream())
                .unwrap();
        }
        let bcp = arena.checkpoint();
        for &ep in &[EpilogueKind::None, EpilogueKind::BiasSiLU] {
            arena.restore(bcp);
            let cfg = GemmF32Config::baseline(t_lhs, true, ep, TargetArch::Sm61);
            let kernel = GemmF32Kernel::compile(&ctx, cfg).unwrap();
            assert_eq!(
                kernel.select_variant(m, n, k, batch),
                GemmF32Variant::LargeBk32
            );
            let out_len = (batch * m * n) as usize * ep.output_elem_bytes();
            let c_b_dev = arena.alloc_aligned(out_len).unwrap();
            let args = GemmF32LaunchArgs::gemm_batched(
                a_b_dev,
                b_b_dev,
                c_b_dev,
                ep.has_bias().then_some(bias_b_dev),
                batch,
                m,
                n,
                k,
                ep,
            );
            kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();
            let mut out_bytes = vec![0u8; out_len];
            unsafe {
                arena
                    .copy_dtoh_async(&mut out_bytes, c_b_dev, ctx.compute_stream())
                    .unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();
            let actual = decode_output_to_f32(
                &out_bytes,
                vec![batch as usize, m as usize, n as usize],
                ep.output_dtype(),
            );
            let expected = apply_cpu_epilogue_from_raw(
                &expected_batched_raw,
                vec![batch as usize, m as usize, n as usize],
                ep.has_bias().then_some(bias_vals.as_slice()),
                ep,
            );
            let stats = compare_f32(&actual, &expected);
            let k_reassoc = kernel.select_split_k(m, n, k, batch, false) > 1;
            assert_epilogue_values(
                &format!("large_bk32_batched({mode_name},{ep:?},{batch}x{m}x{n}x{k})"),
                ep,
                &actual,
                &expected,
                stats,
                k_reassoc,
            );
            agg_batched.record(stats);
        }

        // 4. Awkward pure-odd shape under LargeBk32 dispatch: (33, 129, 131073) + VRAM canary
        let (om, on, ok) = (33u32, 129u32, 131_073u32);
        let oa_shape = if t_lhs {
            vec![ok as usize, om as usize]
        } else {
            vec![om as usize, ok as usize]
        };
        let ob_shape = vec![on as usize, ok as usize];
        let oa_vals = det_f32((om * ok) as usize, 2101 + usize::from(t_lhs) * 5, 0.05);
        let ob_vals = det_f32((on * ok) as usize, 2111 + usize::from(t_lhs) * 9, 0.05);

        let mut ogb = GraphBuilder::new();
        let oa_id = ogb.input("a", oa_shape.clone(), DType::F32).unwrap();
        let ob_id = ogb.input("b", ob_shape.clone(), DType::F32).unwrap();
        let oc_id = ogb
            .gemm(oa_id, ob_id, t_lhs, true, GemmEpilogue::None)
            .unwrap();
        let ograph = ogb.build(vec![oc_id]).unwrap();
        let mut ofeeds = HashMap::new();
        ofeeds.insert(oa_id, TensorData::from_f32(oa_shape, &oa_vals).unwrap());
        ofeeds.insert(ob_id, TensorData::from_f32(ob_shape, &ob_vals).unwrap());
        let expected_odd = CpuEvaluator::eval(&ograph, &ofeeds).unwrap()[0].to_f32_vec();

        let cfg = GemmF32Config::baseline(t_lhs, true, EpilogueKind::None, TargetArch::Sm61);
        let kernel = GemmF32Kernel::compile(&ctx, cfg).unwrap();
        assert_eq!(
            kernel.select_variant(om, on, ok, 1),
            GemmF32Variant::LargeBk32
        );

        let out_bytes_len = (om * on) as usize * 4;
        let total_c_bytes = CANARY_BYTES + out_bytes_len + CANARY_BYTES;
        let mut host_init = Vec::with_capacity(total_c_bytes);
        host_init.extend_from_slice(&lead_expected);
        host_init.resize(CANARY_BYTES + out_bytes_len, 0xA5);
        host_init.extend_from_slice(&trail_expected);

        arena.reset();
        let da = arena.alloc_aligned(oa_vals.len() * 4).unwrap();
        let db = arena.alloc_aligned(ob_vals.len() * 4).unwrap();
        let dc_full = arena.alloc_aligned(total_c_bytes).unwrap();
        let dc_inner = dc_full.subslice(CANARY_BYTES, out_bytes_len).unwrap();
        unsafe {
            arena
                .copy_htod_async(da, f32_as_bytes(&oa_vals), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(db, f32_as_bytes(&ob_vals), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(dc_full, &host_init, ctx.compute_stream())
                .unwrap();
        }
        let args = GemmF32LaunchArgs::gemm_2d(da, db, dc_inner, None, om, on, ok);
        kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();

        let mut host_out = vec![0u8; total_c_bytes];
        unsafe {
            arena
                .copy_dtoh_async(&mut host_out, dc_full, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();

        assert_eq!(
            &host_out[..CANARY_BYTES],
            lead_expected.as_slice(),
            "OOB leading canary corruption in LargeBk32 odd {mode_name} ({om}x{on}x{ok})"
        );
        assert_eq!(
            &host_out[CANARY_BYTES + out_bytes_len..],
            trail_expected.as_slice(),
            "OOB trailing canary corruption in LargeBk32 odd {mode_name} ({om}x{on}x{ok})"
        );
        canary_checks += 1;

        let actual_odd = decode_output_to_f32(
            &host_out[CANARY_BYTES..CANARY_BYTES + out_bytes_len],
            vec![om as usize, on as usize],
            DType::F32,
        );
        let stats_odd = compare_f32(&actual_odd, &expected_odd);
        let k_reassoc_odd = kernel.select_split_k(om, on, ok, 1, false) > 1;
        assert_epilogue_values(
            &format!("large_bk32_odd({mode_name},{om}x{on}x{ok})"),
            EpilogueKind::None,
            &actual_odd,
            &expected_odd,
            stats_odd,
            k_reassoc_odd,
        );
        agg_f32.record(stats_odd);
    }

    println!(
        "[METRIC] gemm_f32_large_bk32_f32: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_f32.cases,
        agg_f32.max_abs,
        agg_f32.max_rel,
        agg_f32.rmse()
    );
    println!(
        "[METRIC] gemm_f32_large_bk32_silu: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_silu.cases,
        agg_silu.max_abs,
        agg_silu.max_rel,
        agg_silu.rmse()
    );
    println!(
        "[METRIC] gemm_f32_large_bk32_f16: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_f16.cases,
        agg_f16.max_abs,
        agg_f16.max_rel,
        agg_f16.rmse()
    );
    println!(
        "[METRIC] gemm_f32_large_bk32_i8: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_i8.cases,
        agg_i8.max_abs,
        agg_i8.max_rel,
        agg_i8.rmse()
    );
    println!(
        "[METRIC] gemm_f32_large_bk32_batched: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e} canary_passed={canary_checks}",
        agg_batched.cases,
        agg_batched.max_abs,
        agg_batched.max_rel,
        agg_batched.rmse()
    );
}

#[test]
fn verify_gemm_q4_f32_all_dispatch_tiers_and_awkward_shapes() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");

    let group_sizes: &[u32] = &[2, 6, 32, 64, 128];
    let shapes: &[(u32, u32, u32)] = &[
        (1, 257, 259),
        (1, 300, 513),
        (1, 257, 256),
        (1, 288, 300),
        (1, 4096, 4096),
        (3, 129, 257),
        (3, 129, 256),
        (7, 13, 259),
        (8, 256, 256),
        (17, 131, 127),
        (32, 256, 256),
        (64, 128, 128),
        (65, 129, 131),
    ];

    let mut agg_gemv = AggStats::default();
    let mut agg_gemvb = AggStats::default();
    let mut agg_skinny = AggStats::default();
    let mut agg_large = AggStats::default();

    for &t_rhs in &[true, false] {
        for &gs in group_sizes {
            let cfg = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
            let kernel = GemmQ4Kernel::compile(&ctx, cfg)
                .unwrap_or_else(|e| panic!("compile q4 tr={t_rhs} g={gs}: {e}"));

            for (s_idx, &(m, n, k)) in shapes.iter().enumerate() {
                let variant = kernel.select_variant(m, n, k);
                // Verify dispatch tier invariants for standard baseline configs
                if m == 1 {
                    let expect_gemv = gs >= 32
                        && if t_rhs {
                            k.is_multiple_of(gs)
                        } else {
                            n >= 256 && k >= 256 && n.is_multiple_of(gs)
                        };
                    assert_eq!(
                        variant,
                        if expect_gemv {
                            GemmQ4Variant::Gemv
                        } else {
                            GemmQ4Variant::GemvBatch
                        }
                    );
                } else if m <= 8 {
                    assert_eq!(variant, GemmQ4Variant::GemvBatch);
                } else if m <= 64 {
                    assert_eq!(variant, GemmQ4Variant::Skinny);
                } else {
                    assert_eq!(variant, GemmQ4Variant::Large);
                }

                let a_vals = det_f32((m * k) as usize, 1100 + gs as usize + s_idx * 7, 1.0);
                let b_vals = det_f32((k * n) as usize, 1200 + gs as usize + s_idx * 11, 1.0);
                let b_shape = if t_rhs {
                    vec![n as usize, k as usize]
                } else {
                    vec![k as usize, n as usize]
                };
                let b_td = TensorData::quantize_q4(b_shape, &b_vals, gs as usize).unwrap();

                let stats = run_gemm_q4_case(
                    &ctx,
                    &mut arena,
                    &kernel,
                    t_rhs,
                    gs,
                    EpilogueKind::None,
                    m,
                    n,
                    k,
                    &a_vals,
                    &b_td,
                    None,
                );
                match variant {
                    GemmQ4Variant::Gemv => agg_gemv.record(stats),
                    GemmQ4Variant::GemvBatch => agg_gemvb.record(stats),
                    GemmQ4Variant::Skinny => agg_skinny.record(stats),
                    GemmQ4Variant::Large => agg_large.record(stats),
                }
            }
        }
    }

    assert!(agg_gemv.cases > 0);
    assert!(agg_gemvb.cases > 0);
    assert!(agg_skinny.cases > 0);
    assert!(agg_large.cases > 0);

    println!(
        "[METRIC] q4_tier_gemv: cases={} elems={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_gemv.cases,
        agg_gemv.total_elems,
        agg_gemv.max_abs,
        agg_gemv.max_rel,
        agg_gemv.rmse()
    );
    println!(
        "[METRIC] q4_tier_gemv_batch: cases={} elems={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_gemvb.cases,
        agg_gemvb.total_elems,
        agg_gemvb.max_abs,
        agg_gemvb.max_rel,
        agg_gemvb.rmse()
    );
    println!(
        "[METRIC] q4_tier_skinny: cases={} elems={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_skinny.cases,
        agg_skinny.total_elems,
        agg_skinny.max_abs,
        agg_skinny.max_rel,
        agg_skinny.rmse()
    );
    println!(
        "[METRIC] q4_tier_large: cases={} elems={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_large.cases,
        agg_large.total_elems,
        agg_large.max_abs,
        agg_large.max_rel,
        agg_large.rmse()
    );
}

#[test]
fn verify_gemm_q4_f32_all_epilogues_across_all_tiers_and_silu_sweep() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

    // Shapes covering EVERY compiled Q4 sub-kernel across all 8 epilogues:
    // (t_rhs, gs, m, n, k, expected_variant)
    let tier_cases: &[(bool, u32, u32, u32, u32, GemmQ4Variant)] = &[
        (true, 32, 1, 37, 256, GemmQ4Variant::Gemv),         // NT M==1 Gemv
        (false, 32, 1, 288, 300, GemmQ4Variant::Gemv),       // NN M==1 Gemv
        (true, 128, 1, 257, 1024, GemmQ4Variant::Gemv),      // NT M==1 Gemv g128
        (false, 128, 1, 512, 300, GemmQ4Variant::Gemv),      // NN M==1 Gemv g128
        (true, 32, 3, 129, 256, GemmQ4Variant::GemvBatch),   // NT GemvBatch (gemv_batch_nt)
        (true, 32, 3, 129, 257, GemmQ4Variant::GemvBatch),   // NT GemvBatch (tiny_m fallback)
        (false, 32, 8, 256, 256, GemmQ4Variant::GemvBatch),  // NN GemvBatch (tiny_m)
        (false, 6, 7, 13, 259, GemmQ4Variant::GemvBatch),    // NN GemvBatch g6 awkward
        (true, 32, 17, 131, 127, GemmQ4Variant::Skinny),     // NT Skinny awkward
        (false, 64, 32, 256, 128, GemmQ4Variant::Skinny),    // NN Skinny g64
        (true, 32, 65, 129, 131, GemmQ4Variant::Large),      // NT Large awkward
        (false, 32, 65, 129, 131, GemmQ4Variant::Large),     // NN Large awkward
    ];

    let mut agg_f32 = AggStats::default();
    let mut agg_silu = AggStats::default();
    let mut agg_f16 = AggStats::default();
    let mut agg_i8 = AggStats::default();

    for &(t_rhs, gs, m, n, k, expected_var) in tier_cases {
        let a_vals = det_f32((m * k) as usize, 1500 + m as usize + gs as usize, 1.5);
        let b_vals = det_f32((k * n) as usize, 1600 + n as usize + gs as usize, 1.5);
        let bias_vals = det_f32(n as usize, 1700 + k as usize, 2.5);
        let b_shape = if t_rhs {
            vec![n as usize, k as usize]
        } else {
            vec![k as usize, n as usize]
        };
        let b_td = TensorData::quantize_q4(b_shape, &b_vals, gs as usize).unwrap();

        for &ep in &ALL_EPILOGUES {
            let cfg = GemmQ4Config::baseline(gs, t_rhs, ep, TargetArch::Sm61);
            let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile q4 tier epilogue");
            assert_eq!(kernel.select_variant(m, n, k), expected_var);
            let stats = run_gemm_q4_case(
                &ctx,
                &mut arena,
                &kernel,
                t_rhs,
                gs,
                ep,
                m,
                n,
                k,
                &a_vals,
                &b_td,
                ep.has_bias().then_some(bias_vals.as_slice()),
            );
            match ep {
                EpilogueKind::None | EpilogueKind::Bias | EpilogueKind::Accumulate => agg_f32.record(stats),
                EpilogueKind::SiLU | EpilogueKind::BiasSiLU => agg_silu.record(stats),
                EpilogueKind::CastF16 | EpilogueKind::BiasCastF16 => agg_f16.record(stats),
                EpilogueKind::CastI8 | EpilogueKind::BiasCastI8 => agg_i8.record(stats),
            }
        }
    }

    // Wide-range SiLU / BiasSiLU sweep ([-16, +16] + near-zero) on gemm_f32 to stress rcp.approx.f32
    let mut agg_f32_silu_sweep = AggStats::default();
    for &ep in &[EpilogueKind::SiLU, EpilogueKind::BiasSiLU] {
        for &(t_lhs, t_rhs) in &[(false, false), (false, true), (true, false), (true, true)] {
            let cfg = GemmF32Config::baseline(t_lhs, t_rhs, ep, TargetArch::Sm61);
            let kernel = GemmF32Kernel::compile(&ctx, cfg).expect("compile gemm_f32 silu sweep");
            let stats = run_gemm_f32_case(
                &ctx,
                &mut arena,
                &kernel,
                t_lhs,
                t_rhs,
                ep,
                129,
                257,
                65,
                1800 + usize::from(t_lhs) * 4 + usize::from(t_rhs),
            );
            agg_f32_silu_sweep.record(stats);
        }
    }

    println!(
        "[METRIC] q4_all_tiers_ep_f32: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_f32.cases,
        agg_f32.max_abs,
        agg_f32.max_rel,
        agg_f32.rmse()
    );
    println!(
        "[METRIC] q4_all_tiers_ep_silu: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_silu.cases,
        agg_silu.max_abs,
        agg_silu.max_rel,
        agg_silu.rmse()
    );
    println!(
        "[METRIC] q4_all_tiers_ep_f16: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_f16.cases,
        agg_f16.max_abs,
        agg_f16.max_rel,
        agg_f16.rmse()
    );
    println!(
        "[METRIC] q4_all_tiers_ep_i8: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_i8.cases,
        agg_i8.max_abs,
        agg_i8.max_rel,
        agg_i8.rmse()
    );
    println!(
        "[METRIC] gemm_f32_silu_all_transposes: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg_f32_silu_sweep.cases,
        agg_f32_silu_sweep.max_abs,
        agg_f32_silu_sweep.max_rel,
        agg_f32_silu_sweep.rmse()
    );
}

#[test]
fn verify_sm52_ptx_jit_all_variants() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut f32_variants = 0usize;
    let mut q4_variants = 0usize;
    let mut max_q4_large_silu_regs = 0u32;
    let mut max_f32_large_regs = 0u32;
    let mut max_f32_bk32_regs = 0u32;
    let mut max_f32_s16_regs = 0u32;
    let mut max_f32_s32_regs = 0u32;

    // 1. Every gemm_f32 variant (Large, Skinny16, Skinny32, and LargeBk32 for NT/TT):
    //    4 transpose modes x 8 epilogues on sm_52 and sm_61
    for &(t_lhs, t_rhs, mode_name) in &ALL_TRANSPOSE_MODES {
        for &ep in &ALL_EPILOGUES {
            for target in [TargetArch::Sm52, TargetArch::Sm61] {
                let cfg = GemmF32Config::baseline(t_lhs, t_rhs, ep, target);
                let kernel = GemmF32Kernel::compile(&ctx, cfg).unwrap_or_else(|e| {
                    panic!("{target} JIT failed for gemm_f32 {mode_name} {ep:?}: {e}")
                });
                assert!(
                    kernel.ptx_source().contains(target.ptx_target()),
                    "expected {} in generated PTX",
                    target.ptx_target()
                );

                for variant in [
                    GemmF32Variant::Large,
                    GemmF32Variant::Skinny16,
                    GemmF32Variant::Skinny32,
                    GemmF32Variant::LargeBk32,
                ] {
                    if variant == GemmF32Variant::LargeBk32 && !t_rhs {
                        continue;
                    }
                    let (stats, threads, smem) = kernel.variant_jit_stats(variant);
                    let regs = stats.registers.unwrap_or(0);
                    let spills = stats.spill_stores_bytes.unwrap_or(0)
                        + stats.spill_loads_bytes.unwrap_or(0);
                    let stack = stats.stack_frame_bytes.unwrap_or(0);
                    let occ = compute_occupancy(target, threads, regs, smem);
                    assert!(
                        regs > 0 && regs <= 128,
                        "{target} gemm_f32 {variant:?} {mode_name} {ep:?} regs={regs} out of (0, 128]"
                    );
                    assert_eq!(
                        spills, 0,
                        "{target} gemm_f32 {variant:?} {mode_name} {ep:?} spilled={spills}"
                    );
                    assert_eq!(
                        stack, 0,
                        "{target} gemm_f32 {variant:?} {mode_name} {ep:?} stack={stack}"
                    );
                    assert!(
                        occ.active_blocks_per_sm >= 2,
                        "{target} gemm_f32 {variant:?} {mode_name} {ep:?} occupancy < 2 CTAs/SM ({occ:?})"
                    );
                    match variant {
                        GemmF32Variant::Large => max_f32_large_regs = max_f32_large_regs.max(regs),
                        GemmF32Variant::LargeBk32 => {
                            max_f32_bk32_regs = max_f32_bk32_regs.max(regs)
                        }
                        GemmF32Variant::Skinny16 => max_f32_s16_regs = max_f32_s16_regs.max(regs),
                        GemmF32Variant::Skinny32 => max_f32_s32_regs = max_f32_s32_regs.max(regs),
                    }
                    if target == TargetArch::Sm52 {
                        f32_variants += 1;
                    }
                    // Also verify Split-K Pass-1 variant (0 spills, 0 stack, <= 128 regs, >= 2 CTAs/SM)
                    let (sk_st, sk_t, sk_sm) = kernel.variant_splitk_jit_stats(variant);
                    let sk_regs = sk_st.registers.unwrap_or(0);
                    let sk_spills = sk_st.spill_stores_bytes.unwrap_or(0)
                        + sk_st.spill_loads_bytes.unwrap_or(0);
                    let sk_stack = sk_st.stack_frame_bytes.unwrap_or(0);
                    let sk_occ = compute_occupancy(target, sk_t, sk_regs, sk_sm);
                    assert!(
                        sk_regs > 0 && sk_regs <= 128,
                        "{target} gemm_f32_sk {variant:?} {mode_name} {ep:?} regs={sk_regs} > 128"
                    );
                    assert_eq!(
                        sk_spills, 0,
                        "{target} gemm_f32_sk {variant:?} {mode_name} {ep:?} spilled={sk_spills}"
                    );
                    assert_eq!(
                        sk_stack, 0,
                        "{target} gemm_f32_sk {variant:?} {mode_name} {ep:?} stack={sk_stack}"
                    );
                    assert!(
                        sk_occ.active_blocks_per_sm >= 2,
                        "{target} gemm_f32_sk {variant:?} {mode_name} {ep:?} occ < 2 CTAs/SM ({sk_occ:?})"
                    );
                }
                let red_st = kernel.splitk_reduce_jit_stats();
                assert_eq!(
                    red_st.spill_stores_bytes.unwrap_or(0) + red_st.spill_loads_bytes.unwrap_or(0),
                    0,
                    "{target} splitk_reduce {ep:?} spilled"
                );
                assert_eq!(
                    red_st.stack_frame_bytes.unwrap_or(0),
                    0,
                    "{target} splitk_reduce {ep:?} stack != 0"
                );
            }
        }
    }

    // 2. Every gemm_q4_f32 variant:
    //    - NT & NN x all 8 epilogues (gs=32) on sm_52 & sm_61, checking all 5 sub-kernels
    //      (Large, Skinny, Gemv, GemvBatch NT, tiny_m)
    //    - TN & TT (transpose_lhs=true) x all 8 epilogues (gs=32) on sm_52
    //    - All other group sizes {2, 6, 64, 128} x {NT, NN} x None on sm_52
    for &(t_lhs, t_rhs, mode_name) in &ALL_TRANSPOSE_MODES {
        for &ep in &ALL_EPILOGUES {
            let targets: &[TargetArch] = if !t_lhs {
                &[TargetArch::Sm52, TargetArch::Sm61]
            } else {
                &[TargetArch::Sm52]
            };
            for &target in targets {
                let cfg = GemmQ4Config {
                    group_size: 32,
                    transpose_lhs: t_lhs,
                    transpose_rhs: t_rhs,
                    epilogue: ep,
                    target,
                    ..GemmQ4Config::default()
                };
                let kernel = GemmQ4Kernel::compile(&ctx, cfg).unwrap_or_else(|e| {
                    panic!("{target} JIT failed for gemm_q4_f32 {mode_name} g=32 {ep:?}: {e}")
                });
                assert!(
                    kernel.ptx_source().contains(target.ptx_target()),
                    "expected {} in generated PTX",
                    target.ptx_target()
                );
                let stats = kernel.jit_stats();
                let regs = stats.registers.unwrap_or(0);
                let spills =
                    stats.spill_stores_bytes.unwrap_or(0) + stats.spill_loads_bytes.unwrap_or(0);
                let stack = stats.stack_frame_bytes.unwrap_or(0);
                assert!(
                    regs > 0 && regs <= 128,
                    "{target} gemm_q4_f32 {mode_name} {ep:?} regs={regs} out of (0, 128]"
                );
                assert_eq!(spills, 0, "{target} gemm_q4_f32 {mode_name} {ep:?} spilled");
                assert_eq!(stack, 0, "{target} gemm_q4_f32 {mode_name} {ep:?} stack={stack}");

                if !t_lhs {
                    let occ = kernel.occupancy().expect("q4 large occupancy");
                    assert_eq!(
                        occ.active_blocks_per_sm, 2,
                        "{target} gemm_q4_f32 {mode_name} {ep:?} large lost 25% occ"
                    );
                    if ep.has_silu() {
                        max_q4_large_silu_regs = max_q4_large_silu_regs.max(regs);
                    }
                    // Verify companion sub-kernels via jit_stats_for (hits Gemv, gemv_batch NT/NN, tiny_m, Skinny)
                    let probe_shapes = [
                        (1u32, 256u32, 256u32), // Gemv
                        (3, 129, 256),          // gemv_batch_nt (NT) / tiny_m (NN)
                        (3, 256, 256),          // gemv_batch_nt (NT) / gemv_batch_nn (NN)
                        (3, 129, 257),          // tiny_m (NT & NN)
                        (17, 131, 127),         // Skinny
                    ];
                    for (pm, pn, pk) in probe_shapes {
                        let (s, _, _, v) = kernel.jit_stats_for(pm, pn, pk);
                        let sr = s.registers.unwrap_or(0);
                        let ss =
                            s.spill_stores_bytes.unwrap_or(0) + s.spill_loads_bytes.unwrap_or(0);
                        let sstack = s.stack_frame_bytes.unwrap_or(0);
                        let max_regs = match v {
                            GemmQ4Variant::GemvBatch => 96,
                            GemmQ4Variant::Skinny => 128,
                            _ => 64,
                        };
                        assert!(
                            sr > 0 && sr <= max_regs,
                            "{target} gemm_q4_f32 {mode_name} {ep:?} {v:?}({pm}x{pn}x{pk}) regs={sr} > {max_regs}"
                        );
                        assert_eq!(
                            ss, 0,
                            "{target} gemm_q4_f32 {mode_name} {ep:?} {v:?}({pm}x{pn}x{pk}) spilled"
                        );
                        assert_eq!(
                            sstack, 0,
                            "{target} gemm_q4_f32 {mode_name} {ep:?} {v:?}({pm}x{pn}x{pk}) stack={sstack}"
                        );
                    }
                    // Verify Q4 Split-K Pass-1 (Large & Skinny) + Pass-2 reduce
                    let expected_skinny_ctas = if t_rhs { 2u32 } else { 4u32 };
                    for (sk_var, reg_cap, min_ctas) in [
                        (GemmQ4Variant::Large, 128u32, 2u32),
                        (GemmQ4Variant::Skinny, 128u32, expected_skinny_ctas),
                    ] {
                        let (sk_st, sk_t, sk_sm) = kernel.variant_splitk_jit_stats(sk_var);
                        let sk_regs = sk_st.registers.unwrap_or(0);
                        let sk_spills = sk_st.spill_stores_bytes.unwrap_or(0)
                            + sk_st.spill_loads_bytes.unwrap_or(0);
                        let sk_stack = sk_st.stack_frame_bytes.unwrap_or(0);
                        let sk_occ = compute_occupancy(target, sk_t, sk_regs, sk_sm);
                        assert!(
                            sk_regs > 0 && sk_regs <= reg_cap,
                            "{target} gemm_q4_sk {sk_var:?} {mode_name} {ep:?} regs={sk_regs} > {reg_cap}"
                        );
                        assert_eq!(sk_spills, 0);
                        assert_eq!(sk_stack, 0);
                        assert!(
                            sk_occ.active_blocks_per_sm >= min_ctas,
                            "{target} gemm_q4_sk {sk_var:?} {mode_name} {ep:?} ctas={} < {min_ctas}",
                            sk_occ.active_blocks_per_sm
                        );
                    }
                    let red_st = kernel.splitk_reduce_jit_stats();
                    assert_eq!(
                        red_st.spill_stores_bytes.unwrap_or(0)
                            + red_st.spill_loads_bytes.unwrap_or(0),
                        0
                    );
                    assert_eq!(red_st.stack_frame_bytes.unwrap_or(0), 0);
                }
                if target == TargetArch::Sm52 {
                    q4_variants += 1;
                }
            }
        }
    }

    for &gs in &[2u32, 6, 64, 128] {
        for &t_rhs in &[true, false] {
            let cfg = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm52);
            let kernel = GemmQ4Kernel::compile(&ctx, cfg).unwrap_or_else(|e| {
                panic!("sm_52 JIT failed for gemm_q4_f32 tr={t_rhs} g={gs}: {e}")
            });
            assert!(kernel.ptx_source().contains(".target sm_52"));
            let regs = kernel.jit_stats().registers.unwrap_or(0);
            assert!(regs > 0 && regs <= 128);
            q4_variants += 1;
        }
    }

    println!(
        "[METRIC] sm52_ptx_jit: gemm_f32_variants={f32_variants} gemm_q4_variants={q4_variants} total={} max_f32_regs(L={max_f32_large_regs},Bk32={max_f32_bk32_regs},S16={max_f32_s16_regs},S32={max_f32_s32_regs}) max_q4_large_silu_regs={max_q4_large_silu_regs}",
        f32_variants + q4_variants
    );
}

#[test]
fn verify_gemm_q4_small_m_decode_splitk_canaries_and_edge_cases() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");
    let mut agg = AggStats::default();

    // 1. Edge cases for M=1 and M=2..8 (odd M=3,5,7, odd N, odd K, g32 & g128, NT & NN)
    //    Includes Split-K > 1 NN shapes (k >= 1024, n >= 256) with adjacent VRAM OOB canaries!
    let cases: &[(bool, u32, u32, u32, u32)] = &[
        // NT g32: M=1,3,5,7,8 + odd N/K + multi-tile K
        (true, 32, 1, 7, 32),
        (true, 32, 1, 33, 1056),
        (true, 32, 1, 257, 1152),
        (true, 32, 3, 1, 32),
        (true, 32, 3, 31, 512),
        (true, 32, 5, 33, 640),
        (true, 32, 7, 129, 1056),
        (true, 32, 8, 257, 1024),
        (true, 32, 5, 65, 257), // odd K -> tiny_m fallback
        // NT g128
        (true, 128, 1, 33, 1152),
        (true, 128, 3, 35, 640),
        (true, 128, 7, 129, 1152),
        (true, 128, 8, 256, 1024),
        // NN g32: Split-K > 1 (k >= 1024) + Split-K == 1 + odd N/K fallback
        (false, 32, 1, 256, 1024),
        (false, 32, 1, 512, 1152),
        (false, 32, 1, 288, 1056),
        (false, 32, 2, 256, 1024),
        (false, 32, 3, 256, 1024),
        (false, 32, 5, 288, 1056),
        (false, 32, 7, 384, 1152),
        (false, 32, 8, 256, 1024),
        (false, 32, 8, 512, 1280),
        (false, 32, 3, 33, 129), // odd N & K -> tiny_m fallback
        // NN g128: Split-K > 1 (k >= 1024) + odd M=3,5,7
        (false, 128, 1, 256, 1024),
        (false, 128, 1, 384, 1152),
        (false, 128, 3, 256, 1024),
        (false, 128, 5, 384, 1152),
        (false, 128, 7, 512, 1280),
        (false, 128, 8, 256, 1024),
    ];

    let canary_bytes = 256usize;
    let canary_byte = 0xA5u8;

    for (idx, &(t_rhs, gs, m, n, k)) in cases.iter().enumerate() {
        let cfg = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
        let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile q4 small-m edge");

        let a_vals = det_f32((m * k) as usize, 4100 + idx, 0.75);
        let b_vals = det_f32((k * n) as usize, 4200 + idx, 0.75);
        let b_shape = if t_rhs {
            vec![n as usize, k as usize]
        } else {
            vec![k as usize, n as usize]
        };
        let b_td = TensorData::quantize_q4(b_shape.clone(), &b_vals, gs as usize).unwrap();

        let mut gb = GraphBuilder::new();
        let a_id = gb.input("a", vec![m as usize, k as usize], DType::F32).unwrap();
        let b_id = gb.input("b", b_shape, DType::q4(gs as usize).unwrap()).unwrap();
        let c_id = gb.gemm(a_id, b_id, false, t_rhs, GemmEpilogue::None).unwrap();
        let graph = gb.build(vec![c_id]).unwrap();
        let mut feeds = HashMap::new();
        feeds.insert(
            a_id,
            TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
        );
        feeds.insert(b_id, b_td.clone());
        let expected = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();

        // Surround C directly with leading & trailing canaries to verify exact memset_zero_async
        // and red.global.add.f32 bounds under Split-K > 1 and Split-K == 1.
        arena.reset();
        let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
        let b_dev = arena.alloc_aligned(b_td.as_bytes().len()).unwrap();
        let mat_c_bytes = (m * n) as usize * 4;
        let c_guard = arena.alloc_aligned(canary_bytes * 2 + mat_c_bytes).unwrap();
        let c_dev = c_guard.subslice(canary_bytes, mat_c_bytes).unwrap();
        let guard_init = vec![canary_byte; canary_bytes * 2 + mat_c_bytes];

        unsafe {
            arena
                .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(b_dev, b_td.as_bytes(), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                .unwrap();
        }

        let args = GemmQ4LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, None, m, n, k);
        kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();

        let mut guard_out = vec![0u8; canary_bytes * 2 + mat_c_bytes];
        unsafe {
            arena
                .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();

        assert!(
            guard_out[..canary_bytes].iter().all(|&b| b == canary_byte),
            "leading canary corrupted for t_rhs={t_rhs} g={gs} ({m}x{n}x{k})"
        );
        assert!(
            guard_out[canary_bytes + mat_c_bytes..]
                .iter()
                .all(|&b| b == canary_byte),
            "trailing canary corrupted for t_rhs={t_rhs} g={gs} ({m}x{n}x{k})"
        );

        let actual = decode_output_to_f32(
            &guard_out[canary_bytes..canary_bytes + mat_c_bytes],
            vec![m as usize, n as usize],
            DType::F32,
        );
        let stats = compare_f32(&actual, &expected);
        assert_epilogue_values(
            &format!("small_m_decode tr={t_rhs} g={gs} ({m}x{n}x{k})"),
            EpilogueKind::None,
            &actual,
            &expected,
            stats,
            true,
        );
        agg.record(stats);
    }

    // 2. Batched (batch > 1) contiguous AND strided C slices with per-slice gap canaries
    //    under Split-K > 1 (NN) and NT for M=1 and M=5.
    for &(t_rhs, gs, m, n, k, extra_c_gap) in &[
        (true, 32u32, 1u32, 65u32, 512u32, 0usize),
        (true, 128, 5, 65, 640, 128),
        (false, 32, 1, 256, 1024, 0),
        (false, 32, 1, 256, 1024, 128),
        (false, 32, 5, 256, 1024, 0),
        (false, 128, 5, 256, 1024, 128),
    ] {
        let batch = 3u32;
        let cfg = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
        let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile q4 batched small-m");

        let mat_a_elems = (m * k) as usize;
        let mat_a_bytes = mat_a_elems * 4;
        let mat_c_elems = (m * n) as usize;
        let mat_c_bytes = mat_c_elems * 4;
        let bs_c = mat_c_bytes + extra_c_gap;

        let mut a_all = Vec::with_capacity(batch as usize * mat_a_elems);
        let mut b_all_bytes = Vec::new();
        let mut expected_all = Vec::with_capacity(batch as usize * mat_c_elems);
        let mut b_stride_bytes = 0usize;

        for b in 0..batch {
            let a_vals = det_f32(mat_a_elems, 4500 + b as usize * 17, 0.7);
            let b_vals = det_f32((k * n) as usize, 4600 + b as usize * 19, 0.7);
            let b_shape = if t_rhs {
                vec![n as usize, k as usize]
            } else {
                vec![k as usize, n as usize]
            };
            let b_td = TensorData::quantize_q4(b_shape.clone(), &b_vals, gs as usize).unwrap();
            b_stride_bytes = b_td.as_bytes().len();

            let mut gb = GraphBuilder::new();
            let a_id = gb.input("a", vec![m as usize, k as usize], DType::F32).unwrap();
            let b_id = gb.input("b", b_shape, DType::q4(gs as usize).unwrap()).unwrap();
            let c_id = gb.gemm(a_id, b_id, false, t_rhs, GemmEpilogue::None).unwrap();
            let graph = gb.build(vec![c_id]).unwrap();
            let mut feeds = HashMap::new();
            feeds.insert(
                a_id,
                TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
            );
            feeds.insert(b_id, b_td.clone());
            expected_all.extend(CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec());
            a_all.extend(a_vals);
            b_all_bytes.extend_from_slice(b_td.as_bytes());
        }

        let total_c_span = (batch as usize - 1) * bs_c + mat_c_bytes;
        arena.reset();
        let a_dev = arena.alloc_aligned(a_all.len() * 4).unwrap();
        let b_dev = arena.alloc_aligned(b_all_bytes.len()).unwrap();
        let c_guard = arena.alloc_aligned(canary_bytes * 2 + total_c_span).unwrap();
        let c_dev = c_guard.subslice(canary_bytes, total_c_span).unwrap();
        let guard_init = vec![canary_byte; canary_bytes * 2 + total_c_span];

        unsafe {
            arena
                .copy_htod_async(a_dev, f32_as_bytes(&a_all), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(b_dev, &b_all_bytes, ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                .unwrap();
        }

        let args = GemmQ4LaunchArgs {
            a: a_dev,
            b_q4: b_dev,
            c: c_dev,
            bias: None,
            m,
            n,
            k,
            batch,
            batch_stride_a_bytes: mat_a_bytes as u64,
            batch_stride_b_bytes: b_stride_bytes as u64,
            batch_stride_c_bytes: bs_c as u64,
        };
        kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();

        let mut guard_out = vec![0u8; canary_bytes * 2 + total_c_span];
        unsafe {
            arena
                .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();

        assert!(guard_out[..canary_bytes].iter().all(|&b| b == canary_byte));
        assert!(
            guard_out[canary_bytes + total_c_span..]
                .iter()
                .all(|&b| b == canary_byte)
        );
        for b in 0..(batch as usize) {
            let slice_off = canary_bytes + b * bs_c;
            if extra_c_gap > 0 && b + 1 < batch as usize {
                let gap = &guard_out[slice_off + mat_c_bytes..slice_off + bs_c];
                assert!(
                    gap.iter().all(|&byte| byte == canary_byte),
                    "strided batch gap canary corrupted at batch={b} tr={t_rhs} g={gs} ({m}x{n}x{k})"
                );
            }
            let actual = decode_output_to_f32(
                &guard_out[slice_off..slice_off + mat_c_bytes],
                vec![m as usize, n as usize],
                DType::F32,
            );
            let exp_slice = &expected_all[b * mat_c_elems..(b + 1) * mat_c_elems];
            let stats = compare_f32(&actual, exp_slice);
            assert_epilogue_values(
                &format!("batched_small_m b={b} tr={t_rhs} g={gs} ({m}x{n}x{k})"),
                EpilogueKind::None,
                &actual,
                exp_slice,
                stats,
                true,
            );
            agg.record(stats);
        }
    }

    // 3. All 8 epilogues with Split-K == 1 forced on K >= 1024 for M=1 & M=5 (NT & NN)
    for &(t_rhs, gs, m, n, k) in &[
        (true, 32u32, 1u32, 256u32, 1024u32),
        (true, 128, 5, 256, 1024),
        (false, 32, 1, 256, 1024),
        (false, 128, 5, 256, 1024),
    ] {
        let a_vals = det_f32((m * k) as usize, 4800 + m as usize, 0.5);
        let b_vals = det_f32((k * n) as usize, 4900 + gs as usize, 0.5);
        let bias_vals = det_f32(n as usize, 4950, 1.0);
        let b_shape = if t_rhs {
            vec![n as usize, k as usize]
        } else {
            vec![k as usize, n as usize]
        };
        let b_td = TensorData::quantize_q4(b_shape, &b_vals, gs as usize).unwrap();
        for &ep in &ALL_EPILOGUES {
            let cfg = GemmQ4Config::baseline(gs, t_rhs, ep, TargetArch::Sm61);
            let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile small-m epilogue");
            let stats = run_gemm_q4_case(
                &ctx,
                &mut arena,
                &kernel,
                t_rhs,
                gs,
                ep,
                m,
                n,
                k,
                &a_vals,
                &b_td,
                ep.has_bias().then_some(bias_vals.as_slice()),
            );
            agg.record(stats);
        }
    }

    println!(
        "[METRIC] q4_small_m_decode_edge_cases: cases={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        agg.cases,
        agg.max_abs,
        agg.max_rel,
        agg.rmse()
    );
}

#[test]
fn verify_gemm_f32_splitk_atomic_workspace_and_canaries() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");
    let canary_bytes = 256usize;
    let canary_byte = 0x5Cu8;
    let mut agg_atomic = AggStats::default();
    let mut agg_ws = AggStats::default();

    // 1. Atomic Split-K (epilogue == None, ws == None) across ALL 4 transpose modes,
    //    aligned, tail-K, odd prime, empty-split (K < BK * split_k), and K == 0, covering
    //    Skinny16, Skinny32, and Large with leading/trailing OOB canaries.
    let shapes: &[(u32, u32, u32, u32)] = &[
        (16, 128, 128, 5), // Skinny16 aligned
        (13, 37, 19, 5),   // Skinny16 odd + empty splits
        (32, 64, 160, 4),  // Skinny32 aligned
        (29, 67, 69, 3),   // Skinny32 odd + tail
        (128, 128, 256, 5), // Large aligned
        (129, 131, 97, 5), // Large odd + tail
        (37, 53, 29, 5),   // Large small odd + empty splits
        (37, 53, 0, 4),    // K == 0
    ];

    for (m_idx, &(t_lhs, t_rhs, mode_name)) in ALL_TRANSPOSE_MODES.iter().enumerate() {
        let cfg = GemmF32Config::baseline(t_lhs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
        let kernel = GemmF32Kernel::compile(&ctx, cfg).expect("compile f32 splitk");

        for (s_idx, &(m, n, k, sk)) in shapes.iter().enumerate() {
            let a_shape = if t_lhs {
                vec![k as usize, m as usize]
            } else {
                vec![m as usize, k as usize]
            };
            let b_shape = if t_rhs {
                vec![n as usize, k as usize]
            } else {
                vec![k as usize, n as usize]
            };
            let a_vals = det_f32((m * k) as usize, 6000 + m_idx * 17 + s_idx, 0.75);
            let b_vals = det_f32((k * n) as usize, 6100 + m_idx * 19 + s_idx, 0.75);

            let expected = if k == 0 {
                vec![0.0f32; (m * n) as usize]
            } else {
                let mut gb = GraphBuilder::new();
                let a_id = gb.input("a", a_shape.clone(), DType::F32).unwrap();
                let b_id = gb.input("b", b_shape.clone(), DType::F32).unwrap();
                let c_id = gb.gemm(a_id, b_id, t_lhs, t_rhs, GemmEpilogue::None).unwrap();
                let graph = gb.build(vec![c_id]).unwrap();
                let mut feeds = HashMap::new();
                feeds.insert(a_id, TensorData::from_f32(a_shape, &a_vals).unwrap());
                feeds.insert(b_id, TensorData::from_f32(b_shape, &b_vals).unwrap());
                CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec()
            };

            arena.reset();
            let a_dev = arena.alloc_aligned((a_vals.len() * 4).max(4)).unwrap();
            let b_dev = arena.alloc_aligned((b_vals.len() * 4).max(4)).unwrap();
            let mat_c_bytes = (m * n) as usize * 4;
            let c_guard = arena.alloc_aligned(canary_bytes * 2 + mat_c_bytes).unwrap();
            let c_dev = c_guard.subslice(canary_bytes, mat_c_bytes).unwrap();
            let guard_init = vec![canary_byte; canary_bytes * 2 + mat_c_bytes];
            unsafe {
                if !a_vals.is_empty() {
                    arena
                        .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                        .unwrap();
                }
                if !b_vals.is_empty() {
                    arena
                        .copy_htod_async(b_dev, f32_as_bytes(&b_vals), ctx.compute_stream())
                        .unwrap();
                }
                arena
                    .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                    .unwrap();
            }

            let args = GemmF32LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, None, m, n, k);
            kernel
                .launch_with_split_k(&arena, ctx.compute_stream(), &args, sk, None)
                .unwrap();

            let mut guard_out = vec![0u8; canary_bytes * 2 + mat_c_bytes];
            unsafe {
                arena
                    .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                    .unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();

            assert!(
                guard_out[..canary_bytes].iter().all(|&b| b == canary_byte),
                "f32 splitk atomic leading canary corrupted {mode_name} {m}x{n}x{k} sk={sk}"
            );
            assert!(
                guard_out[canary_bytes + mat_c_bytes..]
                    .iter()
                    .all(|&b| b == canary_byte),
                "f32 splitk atomic trailing canary corrupted {mode_name} {m}x{n}x{k} sk={sk}"
            );
            let actual = decode_output_to_f32(
                &guard_out[canary_bytes..canary_bytes + mat_c_bytes],
                vec![m as usize, n as usize],
                DType::F32,
            );
            let stats = compare_f32(&actual, &expected);
            assert_epilogue_values(
                &format!("f32_splitk_atomic({mode_name},{m}x{n}x{k},sk={sk})"),
                EpilogueKind::None,
                &actual,
                &expected,
                stats,
                true,
            );
            agg_atomic.record(stats);
        }
    }

    // 2. Workspace 2-pass Split-K across ALL 8 epilogues (including empty-split, odd dims,
    //    batch = 3 strided with gap canaries, and verifying ws == None fallback for ep != None).
    for (ep_idx, &ep) in ALL_EPILOGUES.iter().enumerate() {
        for &(t_lhs, t_rhs, mode_name) in &[(false, false, "NN"), (false, true, "NT"), (true, true, "TT")] {
            let cfg = GemmF32Config::baseline(t_lhs, t_rhs, ep, TargetArch::Sm61);
            let kernel = GemmF32Kernel::compile(&ctx, cfg).expect("compile f32 splitk ws");

            // Odd shape with batch = 3, strided C with 128B inter-batch gap canaries, sk = 5
            let (batch, m, n, k, sk) = (3u32, 37u32, 43u32, 53u32, 5u32);
            let a_shape = if t_lhs {
                vec![batch as usize, k as usize, m as usize]
            } else {
                vec![batch as usize, m as usize, k as usize]
            };
            let b_shape = if t_rhs {
                vec![batch as usize, n as usize, k as usize]
            } else {
                vec![batch as usize, k as usize, n as usize]
            };
            let a_vals = det_f32((batch * m * k) as usize, 6300 + ep_idx * 7, 1.2);
            let b_vals = det_f32((batch * k * n) as usize, 6400 + ep_idx * 11, 1.2);
            let bias_vals = det_f32(n as usize, 6500 + ep_idx * 13, 2.0);

            let mut gb = GraphBuilder::new();
            let a_id = gb.input("a", a_shape.clone(), DType::F32).unwrap();
            let b_id = gb.input("b", b_shape.clone(), DType::F32).unwrap();
            let bias_id = ep
                .has_bias()
                .then(|| gb.input("bias", vec![n as usize], DType::F32).unwrap());
            let c_id = gb
                .gemm(a_id, b_id, t_lhs, t_rhs, ir_epilogue(ep, bias_id))
                .unwrap();
            let graph = gb.build(vec![c_id]).unwrap();
            let mut feeds = HashMap::new();
            feeds.insert(a_id, TensorData::from_f32(a_shape, &a_vals).unwrap());
            feeds.insert(b_id, TensorData::from_f32(b_shape, &b_vals).unwrap());
            if let Some(bid) = bias_id {
                feeds.insert(
                    bid,
                    TensorData::from_f32(vec![n as usize], &bias_vals).unwrap(),
                );
            }
            let expected = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();

            let mat_c_bytes = (m * n) as usize * ep.output_elem_bytes();
            let gap_bytes = 128usize;
            let bs_c = mat_c_bytes + gap_bytes;
            let total_c_span = (batch as usize - 1) * bs_c + mat_c_bytes;
            let ws_bytes = splitk_workspace_bytes(batch, m, n, sk);

            arena.reset();
            let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
            let b_dev = arena.alloc_aligned(b_vals.len() * 4).unwrap();
            let c_guard = arena.alloc_aligned(canary_bytes * 2 + total_c_span).unwrap();
            let c_dev = c_guard.subslice(canary_bytes, total_c_span).unwrap();
            let ws_dev = arena.alloc_aligned(ws_bytes).unwrap();
            let bias_dev = if ep.has_bias() {
                let s = arena.alloc_aligned(bias_vals.len() * 4).unwrap();
                unsafe {
                    arena
                        .copy_htod_async(s, f32_as_bytes(&bias_vals), ctx.compute_stream())
                        .unwrap();
                }
                Some(s)
            } else {
                None
            };
            let guard_init = vec![canary_byte; canary_bytes * 2 + total_c_span];
            // Fill workspace with garbage NaN-like bytes to verify empty splits still write 0.0!
            arena.memset_u8_async(ws_dev, 0xFF, ctx.compute_stream()).unwrap();
            unsafe {
                arena
                    .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(b_dev, f32_as_bytes(&b_vals), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                    .unwrap();
            }

            let args = GemmF32LaunchArgs {
                a: a_dev,
                b: b_dev,
                c: c_dev,
                bias: bias_dev,
                m,
                n,
                k,
                batch,
                batch_stride_a_bytes: u64::from(m) * u64::from(k) * 4,
                batch_stride_b_bytes: u64::from(k) * u64::from(n) * 4,
                batch_stride_c_bytes: bs_c as u64,
            };
            // Launch 2-pass workspace Split-K
            kernel
                .launch_with_split_k(&arena, ctx.compute_stream(), &args, sk, Some(ws_dev))
                .unwrap();

            let mut guard_out = vec![0u8; canary_bytes * 2 + total_c_span];
            unsafe {
                arena
                    .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                    .unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();

            assert!(guard_out[..canary_bytes].iter().all(|&b| b == canary_byte));
            assert!(
                guard_out[canary_bytes + total_c_span..]
                    .iter()
                    .all(|&b| b == canary_byte)
            );
            let mat_elems = (m * n) as usize;
            for b in 0..(batch as usize) {
                let off = canary_bytes + b * bs_c;
                if b + 1 < batch as usize {
                    assert!(
                        guard_out[off + mat_c_bytes..off + bs_c]
                            .iter()
                            .all(|&byte| byte == canary_byte),
                        "f32 splitk ws gap canary corrupted ep={ep:?} {mode_name} b={b}"
                    );
                }
                let actual = decode_output_to_f32(
                    &guard_out[off..off + mat_c_bytes],
                    vec![m as usize, n as usize],
                    ep.output_dtype(),
                );
                let exp_b = &expected[b * mat_elems..(b + 1) * mat_elems];
                let stats = compare_f32(&actual, exp_b);
                assert_epilogue_values(
                    &format!("f32_splitk_ws({mode_name},ep={ep:?},b={b},{m}x{n}x{k},sk={sk})"),
                    ep,
                    &actual,
                    exp_b,
                    stats,
                    true,
                );
                agg_ws.record(stats);
            }

            // Verify ep != None && ws == None cleanly falls back to split_k == 1
            if ep != EpilogueKind::None {
                assert_eq!(kernel.select_split_k(128, 4096, 11008, 1, false), 1);
                assert!(kernel.select_split_k(128, 4096, 11008, 1, true) > 1);
                kernel
                    .launch_with_split_k(&arena, ctx.compute_stream(), &args, sk, None)
                    .unwrap();
                ctx.compute_stream().synchronize().unwrap();
            }
        }
    }

    println!(
        "[METRIC] gemm_f32_splitk: atomic_cases={} atomic_max_abs={:.3e} ws_cases={} ws_max_abs={:.3e}",
        agg_atomic.cases, agg_atomic.max_abs, agg_ws.cases, agg_ws.max_abs
    );
}

#[test]
fn verify_gemm_q4_splitk_atomic_workspace_and_canaries() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");
    let canary_bytes = 256usize;
    let canary_byte = 0x6Du8;
    let mut agg_atomic = AggStats::default();
    let mut agg_ws = AggStats::default();

    // 1. Atomic tiled Split-K across NT & NN, group sizes {2, 6, 32, 64, 128}, Skinny (M<=64)
    //    & Large (M>64), aligned / tail-K / odd prime / empty-split / K == 0, with OOB canaries.
    let cases: &[(bool, u32, u32, u32, u32, u32)] = &[
        (true, 32, 32, 256, 256, 5),   // Skinny NT g32 v4-scale fast path
        (true, 32, 32, 131, 128, 5),   // Skinny NT g32 empty splits (K=128, chunk=128)
        (true, 32, 29, 133, 96, 4),    // Skinny NT g32 fallback (K % 128 != 0)
        (true, 128, 32, 256, 512, 5),  // Skinny NT g128 fast path
        (true, 32, 128, 256, 256, 5),  // Large NT g32 fast path
        (true, 128, 65, 131, 256, 5),  // Large NT g128 odd M/N + empty splits
        (true, 6, 37, 53, 55, 4),      // Skinny NT non-pow2 g6 odd
        (true, 2, 67, 71, 35, 5),      // Large NT tiny g2 odd
        (false, 32, 32, 256, 256, 5),  // Skinny NN g32 fast path
        (false, 32, 31, 256, 133, 5),  // Skinny NN g32 fast + K-tail
        (false, 128, 32, 256, 512, 5), // Skinny NN g128 fast path
        (false, 32, 128, 256, 256, 5), // Large NN g32 fast path
        (false, 128, 67, 256, 261, 4), // Large NN g128 fast + K-tail
        (false, 6, 37, 53, 55, 4),     // Skinny NN non-pow2 g6 odd
        (true, 32, 32, 128, 0, 4),     // K == 0
    ];

    for (idx, &(t_rhs, gs, m, n, k, sk)) in cases.iter().enumerate() {
        let cfg = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
        let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile q4 splitk");

        let a_vals = det_f32((m * k) as usize, 7000 + idx * 7, 0.75);
        let b_vals = det_f32((k * n) as usize, 7100 + idx * 11, 0.75);
        let b_shape = if t_rhs {
            vec![n as usize, k as usize]
        } else {
            vec![k as usize, n as usize]
        };
        let (b_bytes, expected) = if k == 0 {
            (vec![0u8; 64], vec![0.0f32; (m * n) as usize])
        } else {
            let b_td = TensorData::quantize_q4(b_shape.clone(), &b_vals, gs as usize).unwrap();
            let mut gb = GraphBuilder::new();
            let a_id = gb
                .input("a", vec![m as usize, k as usize], DType::F32)
                .unwrap();
            let b_id = gb
                .input("b", b_shape, DType::q4(gs as usize).unwrap())
                .unwrap();
            let c_id = gb.gemm(a_id, b_id, false, t_rhs, GemmEpilogue::None).unwrap();
            let graph = gb.build(vec![c_id]).unwrap();
            let mut feeds = HashMap::new();
            feeds.insert(
                a_id,
                TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
            );
            feeds.insert(b_id, b_td.clone());
            let exp = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();
            (b_td.as_bytes().to_vec(), exp)
        };

        arena.reset();
        let a_dev = arena.alloc_aligned((a_vals.len() * 4).max(4)).unwrap();
        let b_dev = arena.alloc_aligned(b_bytes.len().max(64)).unwrap();
        let mat_c_bytes = (m * n) as usize * 4;
        let c_guard = arena.alloc_aligned(canary_bytes * 2 + mat_c_bytes).unwrap();
        let c_dev = c_guard.subslice(canary_bytes, mat_c_bytes).unwrap();
        let guard_init = vec![canary_byte; canary_bytes * 2 + mat_c_bytes];
        unsafe {
            if !a_vals.is_empty() {
                arena
                    .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                    .unwrap();
            }
            arena
                .copy_htod_async(b_dev, &b_bytes, ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                .unwrap();
        }

        let args = GemmQ4LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, None, m, n, k);
        kernel
            .launch_with_split_k(&arena, ctx.compute_stream(), &args, sk, None)
            .unwrap();

        let mut guard_out = vec![0u8; canary_bytes * 2 + mat_c_bytes];
        unsafe {
            arena
                .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();

        assert!(
            guard_out[..canary_bytes].iter().all(|&b| b == canary_byte),
            "q4 splitk atomic leading canary corrupted tr={t_rhs} g={gs} {m}x{n}x{k} sk={sk}"
        );
        assert!(
            guard_out[canary_bytes + mat_c_bytes..]
                .iter()
                .all(|&b| b == canary_byte),
            "q4 splitk atomic trailing canary corrupted tr={t_rhs} g={gs} {m}x{n}x{k} sk={sk}"
        );
        let actual = decode_output_to_f32(
            &guard_out[canary_bytes..canary_bytes + mat_c_bytes],
            vec![m as usize, n as usize],
            DType::F32,
        );
        let stats = compare_f32(&actual, &expected);
        assert_epilogue_values(
            &format!("q4_splitk_atomic(tr={t_rhs},g={gs},{m}x{n}x{k},sk={sk})"),
            EpilogueKind::None,
            &actual,
            &expected,
            stats,
            true,
        );
        agg_atomic.record(stats);
    }

    // 2. Workspace 2-pass Split-K across ALL 8 epilogues, NT & NN, Skinny & Large, batch = 3
    //    strided C with gap canaries + garbage-initialized workspace (verifies empty splits write 0.0).
    let ws_configs: &[(bool, u32, u32, u32, u32, u32)] = &[
        (true, 32, 32, 131, 256, 5),  // Skinny NT g32
        (false, 32, 31, 256, 133, 5), // Skinny NN g32 + tail
        (true, 128, 67, 131, 256, 5), // Large NT g128 + empty splits
        (false, 6, 65, 73, 55, 4),    // Large NN g6 fallback
    ];

    for (ep_idx, &ep) in ALL_EPILOGUES.iter().enumerate() {
        for &(t_rhs, gs, m, n, k, sk) in ws_configs {
            let batch = 3u32;
            let cfg = GemmQ4Config::baseline(gs, t_rhs, ep, TargetArch::Sm61);
            let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile q4 splitk ws");

            let mat_a_elems = (m * k) as usize;
            let mat_c_elems = (m * n) as usize;
            let mat_c_bytes = mat_c_elems * ep.output_elem_bytes();
            let gap_bytes = 128usize;
            let bs_c = mat_c_bytes + gap_bytes;
            let bias_vals = det_f32(n as usize, 7500 + ep_idx * 5, 2.0);

            let mut a_all = Vec::with_capacity(batch as usize * mat_a_elems);
            let mut b_all_bytes = Vec::new();
            let mut expected_all = Vec::with_capacity(batch as usize * mat_c_elems);
            let mut b_stride = 0usize;

            for b in 0..batch {
                let a_vals = det_f32(mat_a_elems, 7600 + ep_idx * 13 + b as usize, 1.0);
                let b_vals = det_f32((k * n) as usize, 7700 + ep_idx * 17 + b as usize, 1.0);
                let b_shape = if t_rhs {
                    vec![n as usize, k as usize]
                } else {
                    vec![k as usize, n as usize]
                };
                let b_td = TensorData::quantize_q4(b_shape.clone(), &b_vals, gs as usize).unwrap();
                b_stride = b_td.as_bytes().len();

                let mut gb = GraphBuilder::new();
                let a_id = gb
                    .input("a", vec![m as usize, k as usize], DType::F32)
                    .unwrap();
                let b_id = gb
                    .input("b", b_shape, DType::q4(gs as usize).unwrap())
                    .unwrap();
                let bias_id = ep
                    .has_bias()
                    .then(|| gb.input("bias", vec![n as usize], DType::F32).unwrap());
                let c_id = gb
                    .gemm(a_id, b_id, false, t_rhs, ir_epilogue(ep, bias_id))
                    .unwrap();
                let graph = gb.build(vec![c_id]).unwrap();
                let mut feeds = HashMap::new();
                feeds.insert(
                    a_id,
                    TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
                );
                feeds.insert(b_id, b_td.clone());
                if let Some(bid) = bias_id {
                    feeds.insert(
                        bid,
                        TensorData::from_f32(vec![n as usize], &bias_vals).unwrap(),
                    );
                }
                expected_all.extend(CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec());
                a_all.extend(a_vals);
                b_all_bytes.extend_from_slice(b_td.as_bytes());
            }

            let total_c_span = (batch as usize - 1) * bs_c + mat_c_bytes;
            let ws_bytes = splitk_workspace_bytes(batch, m, n, sk);

            arena.reset();
            let a_dev = arena.alloc_aligned(a_all.len() * 4).unwrap();
            let b_dev = arena.alloc_aligned(b_all_bytes.len()).unwrap();
            let c_guard = arena.alloc_aligned(canary_bytes * 2 + total_c_span).unwrap();
            let c_dev = c_guard.subslice(canary_bytes, total_c_span).unwrap();
            let ws_dev = arena.alloc_aligned(ws_bytes).unwrap();
            let bias_dev = if ep.has_bias() {
                let s = arena.alloc_aligned(bias_vals.len() * 4).unwrap();
                unsafe {
                    arena
                        .copy_htod_async(s, f32_as_bytes(&bias_vals), ctx.compute_stream())
                        .unwrap();
                }
                Some(s)
            } else {
                None
            };
            let guard_init = vec![canary_byte; canary_bytes * 2 + total_c_span];
            arena
                .memset_u8_async(ws_dev, 0xFF, ctx.compute_stream())
                .unwrap();
            unsafe {
                arena
                    .copy_htod_async(a_dev, f32_as_bytes(&a_all), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(b_dev, &b_all_bytes, ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                    .unwrap();
            }

            let args = GemmQ4LaunchArgs {
                a: a_dev,
                b_q4: b_dev,
                c: c_dev,
                bias: bias_dev,
                m,
                n,
                k,
                batch,
                batch_stride_a_bytes: (mat_a_elems * 4) as u64,
                batch_stride_b_bytes: b_stride as u64,
                batch_stride_c_bytes: bs_c as u64,
            };
            kernel
                .launch_with_split_k(&arena, ctx.compute_stream(), &args, sk, Some(ws_dev))
                .unwrap();

            let mut guard_out = vec![0u8; canary_bytes * 2 + total_c_span];
            unsafe {
                arena
                    .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                    .unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();

            assert!(guard_out[..canary_bytes].iter().all(|&b| b == canary_byte));
            assert!(
                guard_out[canary_bytes + total_c_span..]
                    .iter()
                    .all(|&b| b == canary_byte)
            );
            for b in 0..(batch as usize) {
                let off = canary_bytes + b * bs_c;
                if b + 1 < batch as usize {
                    assert!(
                        guard_out[off + mat_c_bytes..off + bs_c]
                            .iter()
                            .all(|&byte| byte == canary_byte),
                        "q4 splitk ws gap canary corrupted tr={t_rhs} g={gs} ep={ep:?} b={b}"
                    );
                }
                let actual = decode_output_to_f32(
                    &guard_out[off..off + mat_c_bytes],
                    vec![m as usize, n as usize],
                    ep.output_dtype(),
                );
                let exp_b = &expected_all[b * mat_c_elems..(b + 1) * mat_c_elems];
                let stats = compare_f32(&actual, exp_b);
                assert_epilogue_values(
                    &format!("q4_splitk_ws(tr={t_rhs},g={gs},ep={ep:?},b={b},{m}x{n}x{k},sk={sk})"),
                    ep,
                    &actual,
                    exp_b,
                    stats,
                    true,
                );
                agg_ws.record(stats);
            }

            // Verify ep != None && ws == None cleanly falls back to split_k == 1
            if ep != EpilogueKind::None {
                assert_eq!(kernel.select_split_k(128, 4096, 4096, 1, false), 1);
                assert!(kernel.select_split_k(128, 4096, 4096, 1, true) > 1);
                kernel
                    .launch_with_split_k(&arena, ctx.compute_stream(), &args, sk, None)
                    .unwrap();
                ctx.compute_stream().synchronize().unwrap();
            }
        }
    }

    println!(
        "[METRIC] gemm_q4_splitk: atomic_cases={} atomic_max_abs={:.3e} ws_cases={} ws_max_abs={:.3e}",
        agg_atomic.cases, agg_atomic.max_abs, agg_ws.cases, agg_ws.max_abs
    );
}

#[test]
fn verify_gemm_f32_streamk_full_split_odd_batched_and_canaries() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 128 * 1024 * 1024).expect("arena");
    let canary_bytes = 256usize;
    let canary_byte = 0x7Au8;
    let mut agg_2d = AggStats::default();
    let mut agg_batched = AggStats::default();

    // Shapes exercising every Hybrid DP + Stream-K regime:
    // - (896, 896, 128): 7x7 = 49 tiles = 40 DP full tiles + 9 Stream-K split tiles
    // - (899, 897, 133): odd M/N/K with 8x8 = 64 tiles (40 DP + 24 SK) and K % 16 != 0
    // - (128, 256, 256): pure Stream-K (2 tiles < 40 CTAs, every tile split across many CTAs)
    // - (131, 259, 67):  pure Stream-K odd M/N/K + K-tail
    // - (128, 256, 7):   K < chunk_k (k_chunks = 1, total_work = 2 < 40 CTAs, 0 split tiles)
    // - (128, 128, 0):   K == 0
    let shapes: &[(u32, u32, u32)] = &[
        (896, 896, 128),
        (899, 897, 133),
        (128, 256, 256),
        (131, 259, 67),
        (128, 256, 7),
        (128, 128, 0),
    ];

    for (mode_idx, &(t_lhs, t_rhs, mode_name)) in ALL_TRANSPOSE_MODES.iter().enumerate() {
        // Verify sm_52 PTX JIT compilation & register/SMEM limits for Stream-K + ZeroSplits
        let k_sm52 = GemmF32Kernel::compile(
            &ctx,
            GemmF32Config::baseline(t_lhs, t_rhs, EpilogueKind::None, TargetArch::Sm52),
        )
        .expect("compile f32 sm_52 streamk");
        let (st52, t52, sm52) = k_sm52.streamk_jit_stats().expect("sm52 streamk");
        assert!(st52.registers.unwrap() <= 128);
        assert_eq!(
            st52.spill_stores_bytes.unwrap_or(0) + st52.spill_loads_bytes.unwrap_or(0),
            0
        );
        assert_eq!(st52.stack_frame_bytes.unwrap_or(0), 0);
        assert_eq!(sm52, 33_856);
        assert_eq!(
            compute_occupancy(TargetArch::Sm52, t52, st52.registers.unwrap(), sm52)
                .active_blocks_per_sm,
            2
        );
        if t_rhs {
            let (b52, bt52, bsm52) = k_sm52.streamk_bk32_jit_stats().expect("sm52 bk32 streamk");
            assert!(b52.registers.unwrap() <= 128);
            assert_eq!(
                b52.spill_stores_bytes.unwrap_or(0) + b52.spill_loads_bytes.unwrap_or(0),
                0
            );
            assert_eq!(b52.stack_frame_bytes.unwrap_or(0), 0);
            assert_eq!(bsm52, 42_304);
            assert_eq!(
                compute_occupancy(TargetArch::Sm52, bt52, b52.registers.unwrap(), bsm52)
                    .active_blocks_per_sm,
                2
            );
        }

        let cfg = GemmF32Config::baseline(t_lhs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
        let kernel = GemmF32Kernel::compile(&ctx, cfg).expect("compile f32 sm_61 streamk");

        // Verify dispatch heuristic expectations
        assert!(kernel.uses_stream_k(512, 4096, 4096, 1, false));
        assert!(kernel.uses_stream_k(128, 4096, 11008, 1, false));
        assert!(!kernel.uses_stream_k(4096, 4096, 4096, 1, false));
        assert!(!kernel.uses_stream_k(512, 4096, 4096, 1, true));
        assert_eq!(
            kernel.uses_stream_k(2048, 2048, 5504, 1, false),
            !t_rhs
        );

        for (s_idx, &(m, n, k)) in shapes.iter().enumerate() {
            let a_shape = if t_lhs {
                vec![k as usize, m as usize]
            } else {
                vec![m as usize, k as usize]
            };
            let b_shape = if t_rhs {
                vec![n as usize, k as usize]
            } else {
                vec![k as usize, n as usize]
            };
            let a_vals = det_f32((m * k) as usize, 8100 + mode_idx * 19 + s_idx * 7, 0.75);
            let b_vals = det_f32((k * n) as usize, 8200 + mode_idx * 23 + s_idx * 11, 0.75);
            let expected = if k == 0 {
                vec![0.0f32; (m * n) as usize]
            } else {
                let mut gb = GraphBuilder::new();
                let a_id = gb.input("a", a_shape.clone(), DType::F32).unwrap();
                let b_id = gb.input("b", b_shape.clone(), DType::F32).unwrap();
                let c_id = gb
                    .gemm(a_id, b_id, t_lhs, t_rhs, GemmEpilogue::None)
                    .unwrap();
                let graph = gb.build(vec![c_id]).unwrap();
                let mut feeds = HashMap::new();
                feeds.insert(a_id, TensorData::from_f32(a_shape, &a_vals).unwrap());
                feeds.insert(b_id, TensorData::from_f32(b_shape, &b_vals).unwrap());
                CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec()
            };

            arena.reset();
            let a_dev = arena.alloc_aligned((a_vals.len() * 4).max(4)).unwrap();
            let b_dev = arena.alloc_aligned((b_vals.len() * 4).max(4)).unwrap();
            let mat_c_bytes = (m * n) as usize * 4;
            let c_guard = arena.alloc_aligned(canary_bytes * 2 + mat_c_bytes).unwrap();
            let c_dev = c_guard.subslice(canary_bytes, mat_c_bytes).unwrap();
            // Fill ENTIRE c_guard (including active C!) with non-zero garbage 0x7A to prove
            // full tiles overwrite directly AND split tiles are zeroed by StreamKZeroSplitsKernel.
            let guard_init = vec![canary_byte; canary_bytes * 2 + mat_c_bytes];
            unsafe {
                if !a_vals.is_empty() {
                    arena
                        .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                        .unwrap();
                }
                if !b_vals.is_empty() {
                    arena
                        .copy_htod_async(b_dev, f32_as_bytes(&b_vals), ctx.compute_stream())
                        .unwrap();
                }
                arena
                    .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                    .unwrap();
            }

            let args = GemmF32LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, None, m, n, k);
            kernel
                .launch_with_stream_k(&arena, ctx.compute_stream(), &args)
                .unwrap();

            let mut guard_out = vec![0u8; canary_bytes * 2 + mat_c_bytes];
            unsafe {
                arena
                    .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                    .unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();

            assert!(
                guard_out[..canary_bytes].iter().all(|&b| b == canary_byte),
                "f32 streamk leading canary corrupted {mode_name} {m}x{n}x{k}"
            );
            assert!(
                guard_out[canary_bytes + mat_c_bytes..]
                    .iter()
                    .all(|&b| b == canary_byte),
                "f32 streamk trailing canary corrupted {mode_name} {m}x{n}x{k}"
            );
            let actual = decode_output_to_f32(
                &guard_out[canary_bytes..canary_bytes + mat_c_bytes],
                vec![m as usize, n as usize],
                DType::F32,
            );
            let stats = compare_f32(&actual, &expected);
            assert_epilogue_values(
                &format!("f32_streamk({mode_name},{m}x{n}x{k})"),
                EpilogueKind::None,
                &actual,
                &expected,
                stats,
                true,
            );
            agg_2d.record(stats);
        }

        // Batched 3D Stream-K (batch = 3) with odd dims + 128B inter-batch gap canaries (strided C)
        let (batch, m, n, k) = (3u32, 261u32, 259u32, 133u32);
        let a_shape = if t_lhs {
            vec![batch as usize, k as usize, m as usize]
        } else {
            vec![batch as usize, m as usize, k as usize]
        };
        let b_shape = if t_rhs {
            vec![batch as usize, n as usize, k as usize]
        } else {
            vec![batch as usize, k as usize, n as usize]
        };
        let a_vals = det_f32((batch * m * k) as usize, 8300 + mode_idx * 7, 0.8);
        let b_vals = det_f32((batch * k * n) as usize, 8400 + mode_idx * 11, 0.8);
        let mut gb = GraphBuilder::new();
        let a_id = gb.input("a", a_shape.clone(), DType::F32).unwrap();
        let b_id = gb.input("b", b_shape.clone(), DType::F32).unwrap();
        let c_id = gb
            .gemm(a_id, b_id, t_lhs, t_rhs, GemmEpilogue::None)
            .unwrap();
        let graph = gb.build(vec![c_id]).unwrap();
        let mut feeds = HashMap::new();
        feeds.insert(a_id, TensorData::from_f32(a_shape, &a_vals).unwrap());
        feeds.insert(b_id, TensorData::from_f32(b_shape, &b_vals).unwrap());
        let expected = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();

        let mat_c_bytes = (m * n) as usize * 4;
        let gap_bytes = 128usize;
        let bs_c = mat_c_bytes + gap_bytes;
        let total_c_span = (batch as usize - 1) * bs_c + mat_c_bytes;

        arena.reset();
        let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
        let b_dev = arena.alloc_aligned(b_vals.len() * 4).unwrap();
        let c_guard = arena.alloc_aligned(canary_bytes * 2 + total_c_span).unwrap();
        let c_dev = c_guard.subslice(canary_bytes, total_c_span).unwrap();
        let guard_init = vec![canary_byte; canary_bytes * 2 + total_c_span];
        unsafe {
            arena
                .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(b_dev, f32_as_bytes(&b_vals), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                .unwrap();
        }
        let args = GemmF32LaunchArgs {
            a: a_dev,
            b: b_dev,
            c: c_dev,
            bias: None,
            m,
            n,
            k,
            batch,
            batch_stride_a_bytes: u64::from(m) * u64::from(k) * 4,
            batch_stride_b_bytes: u64::from(k) * u64::from(n) * 4,
            batch_stride_c_bytes: bs_c as u64,
        };
        kernel
            .launch_with_stream_k(&arena, ctx.compute_stream(), &args)
            .unwrap();

        let mut guard_out = vec![0u8; canary_bytes * 2 + total_c_span];
        unsafe {
            arena
                .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();

        assert!(guard_out[..canary_bytes].iter().all(|&b| b == canary_byte));
        assert!(
            guard_out[canary_bytes + total_c_span..]
                .iter()
                .all(|&b| b == canary_byte)
        );
        let mat_elems = (m * n) as usize;
        for b in 0..(batch as usize) {
            let off = canary_bytes + b * bs_c;
            if b + 1 < batch as usize {
                assert!(
                    guard_out[off + mat_c_bytes..off + bs_c]
                        .iter()
                        .all(|&byte| byte == canary_byte),
                    "f32 streamk gap canary corrupted {mode_name} b={b}"
                );
            }
            let actual = decode_output_to_f32(
                &guard_out[off..off + mat_c_bytes],
                vec![m as usize, n as usize],
                DType::F32,
            );
            let exp_b = &expected[b * mat_elems..(b + 1) * mat_elems];
            let stats = compare_f32(&actual, exp_b);
            assert_epilogue_values(
                &format!("f32_streamk_batched({mode_name},b={b},{m}x{n}x{k})"),
                EpilogueKind::None,
                &actual,
                exp_b,
                stats,
                true,
            );
            agg_batched.record(stats);
        }

        // For NT/TT, also verify LargeBk32 (SplitStageBk32) Stream-K real dispatch (B >= 64 MB, CTAs < 40)
        // on both aligned (K%32==0) and odd-K (K%32!=0) shapes against sk=1 GPU ref
        if t_rhs {
            for &(lm, ln, lk) in &[(128u32, 4096u32, 4128u32), (128, 4096, 4115)] {
                assert_eq!(
                    kernel.select_variant(lm, ln, lk, 1),
                    GemmF32Variant::LargeBk32
                );
                assert!(kernel.uses_stream_k(lm, ln, lk, 1, false));
                let a_vals = det_f32((lm * lk) as usize, 8500 + mode_idx + lk as usize, 0.125);
                let b_vals = det_f32((lk * ln) as usize, 8600 + mode_idx + lk as usize, 0.125);
                arena.reset();
                let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
                let b_dev = arena.alloc_aligned(b_vals.len() * 4).unwrap();
                let c_bytes = (lm * ln) as usize * 4;
                let c_ref = arena.alloc_aligned(c_bytes).unwrap();
                let c_guard = arena.alloc_aligned(canary_bytes * 2 + c_bytes).unwrap();
                let c_sk = c_guard.subslice(canary_bytes, c_bytes).unwrap();
                unsafe {
                    arena
                        .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                        .unwrap();
                    arena
                        .copy_htod_async(b_dev, f32_as_bytes(&b_vals), ctx.compute_stream())
                        .unwrap();
                }
                arena
                    .memset_u8_async(c_guard, canary_byte, ctx.compute_stream())
                    .unwrap();
                let args_ref = GemmF32LaunchArgs::gemm_2d(a_dev, b_dev, c_ref, None, lm, ln, lk);
                let args_sk = GemmF32LaunchArgs::gemm_2d(a_dev, b_dev, c_sk, None, lm, ln, lk);
                kernel
                    .launch_with_split_k(&arena, ctx.compute_stream(), &args_ref, 1, None)
                    .unwrap();
                kernel.launch(&arena, ctx.compute_stream(), &args_sk).unwrap();
                let mut ref_bytes = vec![0u8; c_bytes];
                let mut guard_out = vec![0u8; canary_bytes * 2 + c_bytes];
                unsafe {
                    arena
                        .copy_dtoh_async(&mut ref_bytes, c_ref, ctx.compute_stream())
                        .unwrap();
                    arena
                        .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                        .unwrap();
                }
                ctx.compute_stream().synchronize().unwrap();
                assert!(guard_out[..canary_bytes].iter().all(|&b| b == canary_byte));
                assert!(
                    guard_out[canary_bytes + c_bytes..]
                        .iter()
                        .all(|&b| b == canary_byte)
                );
                let ref_f32 =
                    decode_output_to_f32(&ref_bytes, vec![lm as usize, ln as usize], DType::F32);
                let sk_f32 = decode_output_to_f32(
                    &guard_out[canary_bytes..canary_bytes + c_bytes],
                    vec![lm as usize, ln as usize],
                    DType::F32,
                );
                let stats = compare_f32(&sk_f32, &ref_f32);
                assert_epilogue_values(
                    &format!("f32_streamk_bk32({mode_name},{lm}x{ln}x{lk})"),
                    EpilogueKind::None,
                    &sk_f32,
                    &ref_f32,
                    stats,
                    true,
                );
                agg_2d.record(stats);
            }
        }
    }

    println!(
        "[METRIC] gemm_f32_streamk: cases_2d={} max_abs_2d={:.3e} cases_batched={} max_abs_batched={:.3e}",
        agg_2d.cases, agg_2d.max_abs, agg_batched.cases, agg_batched.max_abs
    );
}

#[test]
fn verify_gemm_q4_streamk_full_split_odd_batched_and_canaries() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");
    let canary_bytes = 256usize;
    let canary_byte = 0x6Du8;
    let mut agg_2d = AggStats::default();
    let mut agg_batched = AggStats::default();

    // 1. Verify sm_52 PTX JIT compilation & register/SMEM limits for Q4 Stream-K (NT & NN, g32 & g128)
    for &t_rhs in &[true, false] {
        for &gs in &[32u32, 128u32] {
            let k_sm52 = GemmQ4Kernel::compile(
                &ctx,
                GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm52),
            )
            .expect("compile q4 sm_52 streamk");
            let (st52, t52, sm52) = k_sm52.streamk_jit_stats().expect("q4 sm52 streamk");
            assert!(
                st52.registers.unwrap() <= 120,
                "q4 sm_52 streamk tr={t_rhs} g={gs} regs={} > 120",
                st52.registers.unwrap()
            );
            assert_eq!(
                st52.spill_stores_bytes.unwrap_or(0) + st52.spill_loads_bytes.unwrap_or(0),
                0
            );
            assert_eq!(st52.stack_frame_bytes.unwrap_or(0), 0);
            assert_eq!(sm52, 33_856);
            assert_eq!(
                compute_occupancy(TargetArch::Sm52, t52, st52.registers.unwrap(), sm52)
                    .active_blocks_per_sm,
                2
            );
        }
    }

    // 2. 2D Q4 Stream-K cases: full+split tiles, odd dims, K < chunk_k, non-pow2 g6 / tiny g2, K == 0
    let cases: &[(bool, u32, u32, u32, u32)] = &[
        (true, 32, 896, 896, 256),   // NT g32: 49 tiles (40 DP full + 9 SK split)
        (true, 32, 899, 897, 133),   // NT g32: odd M/N/K (fallback) with 64 tiles
        (true, 128, 896, 896, 512),  // NT g128: 49 tiles (40 DP + 9 SK)
        (true, 128, 128, 256, 512),  // NT g128: pure SK (2 tiles < 40 CTAs)
        (true, 32, 128, 256, 19),    // NT g32: K < chunk_k (k_chunks=1, total_work=2 < 40)
        (true, 16, 128, 256, 48),    // NT g16: BK=16 fast path (K = 3 * 16)
        (true, 128, 128, 256, 65),   // NT g128: K < chunk_k
        (true, 6, 131, 137, 97),     // NT non-pow2 g6 odd
        (true, 2, 129, 131, 35),     // NT tiny g2 odd
        (false, 32, 896, 896, 256),  // NN g32: 49 tiles (40 DP + 9 SK)
        (false, 32, 899, 896, 133),  // NN g32: fast + K-tail with 64 tiles
        (false, 32, 128, 256, 48),   // NN g32: BK=16 fast path (K = 3 * 16)
        (false, 16, 131, 256, 80),   // NN g16: BK=16 fast path + odd M
        (false, 8, 128, 256, 48),    // NN g8: BK=16 fast path (K = 3 * 16)
        (false, 128, 896, 896, 512), // NN g128: 49 tiles (40 DP + 9 SK)
        (false, 128, 128, 256, 512), // NN g128: pure SK
        (false, 32, 128, 256, 19),   // NN g32: K < chunk_k
        (false, 6, 131, 137, 97),    // NN non-pow2 g6 odd
        (true, 32, 128, 128, 0),     // K == 0
    ];

    for (idx, &(t_rhs, gs, m, n, k)) in cases.iter().enumerate() {
        let cfg = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
        let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile q4 streamk");
        if gs == 32 || gs == 128 {
            assert!(kernel.uses_stream_k(128, 4096, 4096, 1, false));
            assert!(kernel.uses_stream_k(512, 4096, 4096, 1, false));
            assert!(kernel.uses_stream_k(2048, 2048, 5504, 1, false));
            assert!(!kernel.uses_stream_k(4096, 4096, 4096, 1, false));
            assert!(!kernel.uses_stream_k(512, 4096, 4096, 1, true));
        }

        let a_vals = det_f32((m * k) as usize, 9000 + idx * 7, 0.75);
        let b_vals = det_f32((k * n) as usize, 9100 + idx * 11, 0.75);
        let b_shape = if t_rhs {
            vec![n as usize, k as usize]
        } else {
            vec![k as usize, n as usize]
        };
        let (b_bytes, expected) = if k == 0 {
            (vec![0u8; 64], vec![0.0f32; (m * n) as usize])
        } else {
            let b_td = TensorData::quantize_q4(b_shape.clone(), &b_vals, gs as usize).unwrap();
            let mut gb = GraphBuilder::new();
            let a_id = gb
                .input("a", vec![m as usize, k as usize], DType::F32)
                .unwrap();
            let b_id = gb
                .input("b", b_shape, DType::q4(gs as usize).unwrap())
                .unwrap();
            let c_id = gb
                .gemm(a_id, b_id, false, t_rhs, GemmEpilogue::None)
                .unwrap();
            let graph = gb.build(vec![c_id]).unwrap();
            let mut feeds = HashMap::new();
            feeds.insert(
                a_id,
                TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
            );
            feeds.insert(b_id, b_td.clone());
            let exp = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();
            (b_td.as_bytes().to_vec(), exp)
        };

        arena.reset();
        let a_dev = arena.alloc_aligned((a_vals.len() * 4).max(4)).unwrap();
        let b_dev = arena.alloc_aligned(b_bytes.len().max(64)).unwrap();
        let mat_c_bytes = (m * n) as usize * 4;
        let c_guard = arena.alloc_aligned(canary_bytes * 2 + mat_c_bytes).unwrap();
        let c_dev = c_guard.subslice(canary_bytes, mat_c_bytes).unwrap();
        let guard_init = vec![canary_byte; canary_bytes * 2 + mat_c_bytes];
        unsafe {
            if !a_vals.is_empty() {
                arena
                    .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                    .unwrap();
            }
            arena
                .copy_htod_async(b_dev, &b_bytes, ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                .unwrap();
        }

        let args = GemmQ4LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, None, m, n, k);
        kernel
            .launch_with_stream_k(&arena, ctx.compute_stream(), &args)
            .unwrap();

        let mut guard_out = vec![0u8; canary_bytes * 2 + mat_c_bytes];
        unsafe {
            arena
                .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();

        assert!(
            guard_out[..canary_bytes].iter().all(|&b| b == canary_byte),
            "q4 streamk leading canary corrupted tr={t_rhs} g={gs} {m}x{n}x{k}"
        );
        assert!(
            guard_out[canary_bytes + mat_c_bytes..]
                .iter()
                .all(|&b| b == canary_byte),
            "q4 streamk trailing canary corrupted tr={t_rhs} g={gs} {m}x{n}x{k}"
        );
        let actual = decode_output_to_f32(
            &guard_out[canary_bytes..canary_bytes + mat_c_bytes],
            vec![m as usize, n as usize],
            DType::F32,
        );
        let stats = compare_f32(&actual, &expected);
        assert_epilogue_values(
            &format!("q4_streamk(tr={t_rhs},g={gs},{m}x{n}x{k})"),
            EpilogueKind::None,
            &actual,
            &expected,
            stats,
            true,
        );
        agg_2d.record(stats);
    }

    // 3. Batched 3D Q4 Stream-K (batch = 3) with strided C gap canaries across NT/NN x g32/g128
    for &(t_rhs, gs) in &[(true, 32u32), (false, 32u32), (true, 128u32), (false, 128u32)] {
        let (batch, m, n, k) = (3u32, 261u32, 256u32, 256u32);
        let cfg = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
        let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile q4 batched streamk");

        let mat_a_elems = (m * k) as usize;
        let mat_c_elems = (m * n) as usize;
        let mat_c_bytes = mat_c_elems * 4;
        let gap_bytes = 128usize;
        let bs_c = mat_c_bytes + gap_bytes;
        let mut a_all = Vec::with_capacity(batch as usize * mat_a_elems);
        let mut b_all_bytes = Vec::new();
        let mut expected_all = Vec::with_capacity(batch as usize * mat_c_elems);
        let mut b_stride = 0usize;

        for b in 0..batch {
            let a_vals = det_f32(mat_a_elems, 9400 + gs as usize + b as usize, 0.8);
            let b_vals = det_f32((k * n) as usize, 9500 + gs as usize + b as usize, 0.8);
            let b_shape = if t_rhs {
                vec![n as usize, k as usize]
            } else {
                vec![k as usize, n as usize]
            };
            let b_td = TensorData::quantize_q4(b_shape.clone(), &b_vals, gs as usize).unwrap();
            b_stride = b_td.as_bytes().len();

            let mut gb = GraphBuilder::new();
            let a_id = gb
                .input("a", vec![m as usize, k as usize], DType::F32)
                .unwrap();
            let b_id = gb
                .input("b", b_shape, DType::q4(gs as usize).unwrap())
                .unwrap();
            let c_id = gb
                .gemm(a_id, b_id, false, t_rhs, GemmEpilogue::None)
                .unwrap();
            let graph = gb.build(vec![c_id]).unwrap();
            let mut feeds = HashMap::new();
            feeds.insert(
                a_id,
                TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
            );
            feeds.insert(b_id, b_td.clone());
            expected_all.extend(CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec());
            a_all.extend(a_vals);
            b_all_bytes.extend_from_slice(b_td.as_bytes());
        }

        let total_c_span = (batch as usize - 1) * bs_c + mat_c_bytes;
        arena.reset();
        let a_dev = arena.alloc_aligned(a_all.len() * 4).unwrap();
        let b_dev = arena.alloc_aligned(b_all_bytes.len()).unwrap();
        let c_guard = arena.alloc_aligned(canary_bytes * 2 + total_c_span).unwrap();
        let c_dev = c_guard.subslice(canary_bytes, total_c_span).unwrap();
        let guard_init = vec![canary_byte; canary_bytes * 2 + total_c_span];
        unsafe {
            arena
                .copy_htod_async(a_dev, f32_as_bytes(&a_all), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(b_dev, &b_all_bytes, ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                .unwrap();
        }
        let args = GemmQ4LaunchArgs {
            a: a_dev,
            b_q4: b_dev,
            c: c_dev,
            bias: None,
            m,
            n,
            k,
            batch,
            batch_stride_a_bytes: (mat_a_elems * 4) as u64,
            batch_stride_b_bytes: b_stride as u64,
            batch_stride_c_bytes: bs_c as u64,
        };
        kernel
            .launch_with_stream_k(&arena, ctx.compute_stream(), &args)
            .unwrap();

        let mut guard_out = vec![0u8; canary_bytes * 2 + total_c_span];
        unsafe {
            arena
                .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();

        assert!(guard_out[..canary_bytes].iter().all(|&b| b == canary_byte));
        assert!(
            guard_out[canary_bytes + total_c_span..]
                .iter()
                .all(|&b| b == canary_byte)
        );
        for b in 0..(batch as usize) {
            let off = canary_bytes + b * bs_c;
            if b + 1 < batch as usize {
                assert!(
                    guard_out[off + mat_c_bytes..off + bs_c]
                        .iter()
                        .all(|&byte| byte == canary_byte),
                    "q4 streamk gap canary corrupted tr={t_rhs} g={gs} b={b}"
                );
            }
            let actual = decode_output_to_f32(
                &guard_out[off..off + mat_c_bytes],
                vec![m as usize, n as usize],
                DType::F32,
            );
            let exp_b = &expected_all[b * mat_c_elems..(b + 1) * mat_c_elems];
            let stats = compare_f32(&actual, exp_b);
            assert_epilogue_values(
                &format!("q4_streamk_batched(tr={t_rhs},g={gs},b={b},{m}x{n}x{k})"),
                EpilogueKind::None,
                &actual,
                exp_b,
                stats,
                true,
            );
            agg_batched.record(stats);
        }
    }

    println!(
        "[METRIC] gemm_q4_streamk: cases_2d={} max_abs_2d={:.3e} cases_batched={} max_abs_batched={:.3e}",
        agg_2d.cases, agg_2d.max_abs, agg_batched.cases, agg_batched.max_abs
    );
}

#[test]
fn verify_gemm_q4_skinny_streamk_odd_batched_canaries_and_sm52() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");
    let canary_bytes = 256usize;
    let canary_byte = 0x5Bu8;
    let mut agg_2d = AggStats::default();
    let mut agg_batched = AggStats::default();

    // 1. Verify sm_52 & sm_61 JIT limits for Skinny Stream-K (NN 4-warp 4 CTAs/SM & NT 8-warp 2 CTAs/SM, both 25% occ)
    for &t_rhs in &[true, false] {
        for &gs in &[32u32, 128u32] {
            for &target in &[TargetArch::Sm52, TargetArch::Sm61] {
                let k_jit = GemmQ4Kernel::compile(
                    &ctx,
                    GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, target),
                )
                .expect("compile q4 skinny streamk");
                let (st, threads, smem) = k_jit
                    .skinny_streamk_jit_stats()
                    .expect("skinny_streamk compiled");
                let regs = st.registers.unwrap();
                let spills =
                    st.spill_stores_bytes.unwrap_or(0) + st.spill_loads_bytes.unwrap_or(0);
                let stack = st.stack_frame_bytes.unwrap_or(0);
                let occ = compute_occupancy(target, threads, regs, smem);
                assert!(
                    regs <= 128,
                    "q4 skinny_streamk {target} tr={t_rhs} g={gs} regs={regs} > 128"
                );
                assert_eq!(spills, 0);
                assert_eq!(stack, 0);
                let expected_ctas = if t_rhs { 2u32 } else { 4u32 };
                let expected_threads = if t_rhs { 256u32 } else { 128u32 };
                let expected_smem = if t_rhs { 43_072u32 } else { 21_568u32 };
                assert_eq!(
                    occ.active_blocks_per_sm, expected_ctas,
                    "q4 skinny_streamk {target} tr={t_rhs} g={gs} lost {expected_ctas} CTAs/SM ({occ:?})"
                );
                assert_eq!(threads, expected_threads);
                assert_eq!(smem, expected_smem);
                assert!((occ.percent() - 25.0).abs() < 1e-3);
                let zst = k_jit
                    .skinny_streamk_zero_jit_stats()
                    .expect("skinny_streamk_zero compiled");
                assert_eq!(
                    zst.spill_stores_bytes.unwrap_or(0) + zst.spill_loads_bytes.unwrap_or(0),
                    0
                );
                assert_eq!(zst.stack_frame_bytes.unwrap_or(0), 0);
                if target == TargetArch::Sm61 {
                    assert!(k_jit.uses_stream_k(32, 4096, 4096, 1, false));
                    assert!(k_jit.uses_stream_k(64, 4096, 4096, 1, false));
                    assert!(!k_jit.uses_stream_k(32, 4096, 4096, 1, true));
                    if t_rhs {
                        // Batched and non-multiple-of-gs fall back cleanly to DP/Split-K
                        assert!(!k_jit.uses_stream_k(32, 4096, 4096, 2, false));
                        assert!(!k_jit.uses_stream_k(32, 4096, 1025, 1, false));
                    }
                }
            }
        }
    }

    // 2. 2D Skinny Stream-K (M in 9..=64): odd M/N/K, N < 128, N < 256, K < chunk_k, K == 0,
    //    g32, g128, g16, g8, g6, g2 across BOTH NN (4-warp Split-K-in-CTA) and NT (2-warp)
    let cases: &[(bool, u32, u32, u32, u32)] = &[
        (false, 32, 32, 512, 256),  // NN g32 aligned fast
        (false, 32, 64, 512, 256),  // NN g32 2 M-tiles
        (false, 32, 9, 37, 19),     // NN g32 odd M=9, N<128, K odd
        (false, 32, 31, 131, 133),  // NN g32 fast + K-tail + odd M/N
        (false, 32, 63, 259, 13),   // NN g32 K < BK
        (false, 128, 32, 512, 512), // NN g128 aligned fast
        (false, 128, 17, 256, 133), // NN g128 fast + K-tail
        (false, 16, 32, 256, 128),  // NN g16 fast
        (false, 8, 32, 256, 128),   // NN g8 fast
        (false, 6, 37, 53, 55),     // NN non-pow2 g6 odd fallback
        (false, 2, 29, 67, 35),     // NN tiny g2 odd fallback
        (false, 32, 32, 128, 0),    // NN K == 0
        (true, 32, 32, 512, 256),   // NT g32 8-warp 4-way Split-K-in-CTA fast
        (true, 32, 64, 512, 256),   // NT g32 2 M-tiles
        (true, 32, 32, 512, 16),    // NT g32 K < 32 tail
        (true, 32, 13, 37, 64),     // NT g32 N<128, K=64 fast
        (true, 32, 31, 131, 133),   // NT g32 odd M/N/K fallback
        (true, 128, 32, 512, 512),  // NT g128 aligned fast
        (true, 128, 32, 512, 1024), // NT g128 chunk_k=32 splits mid-group (kstart % 128 != 0)
        (true, 128, 33, 259, 65),   // NT g128 K < chunk_k
        (true, 16, 32, 256, 128),   // NT g16 fallback
        (true, 6, 37, 53, 55),      // NT non-pow2 g6 odd fallback
        (true, 2, 29, 67, 35),      // NT tiny g2 odd fallback
        (true, 32, 32, 128, 0),     // NT K == 0
    ];

    for (idx, &(t_rhs, gs, m, n, k)) in cases.iter().enumerate() {
        let cfg = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
        let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile q4 skinny streamk");
        let a_vals = det_f32((m * k) as usize, 9600 + idx * 7, 0.75);
        let b_vals = det_f32((k * n) as usize, 9700 + idx * 11, 0.75);
        let b_shape = if t_rhs {
            vec![n as usize, k as usize]
        } else {
            vec![k as usize, n as usize]
        };
        let (b_bytes, expected) = if k == 0 {
            (vec![0u8; 64], vec![0.0f32; (m * n) as usize])
        } else {
            let b_td = TensorData::quantize_q4(b_shape.clone(), &b_vals, gs as usize).unwrap();
            let mut gb = GraphBuilder::new();
            let a_id = gb
                .input("a", vec![m as usize, k as usize], DType::F32)
                .unwrap();
            let b_id = gb
                .input("b", b_shape, DType::q4(gs as usize).unwrap())
                .unwrap();
            let c_id = gb
                .gemm(a_id, b_id, false, t_rhs, GemmEpilogue::None)
                .unwrap();
            let graph = gb.build(vec![c_id]).unwrap();
            let mut feeds = HashMap::new();
            feeds.insert(
                a_id,
                TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
            );
            feeds.insert(b_id, b_td.clone());
            let exp = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();
            (b_td.as_bytes().to_vec(), exp)
        };

        arena.reset();
        let a_dev = arena.alloc_aligned((a_vals.len() * 4).max(4)).unwrap();
        let b_dev = arena.alloc_aligned(b_bytes.len().max(64)).unwrap();
        let mat_c_bytes = (m * n) as usize * 4;
        let c_guard = arena.alloc_aligned(canary_bytes * 2 + mat_c_bytes).unwrap();
        let c_dev = c_guard.subslice(canary_bytes, mat_c_bytes).unwrap();
        let guard_init = vec![canary_byte; canary_bytes * 2 + mat_c_bytes];
        unsafe {
            if !a_vals.is_empty() {
                arena
                    .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                    .unwrap();
            }
            arena
                .copy_htod_async(b_dev, &b_bytes, ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                .unwrap();
        }

        let args = GemmQ4LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, None, m, n, k);
        kernel
            .launch_with_stream_k(&arena, ctx.compute_stream(), &args)
            .unwrap();

        let mut guard_out = vec![0u8; canary_bytes * 2 + mat_c_bytes];
        unsafe {
            arena
                .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();

        assert!(
            guard_out[..canary_bytes].iter().all(|&b| b == canary_byte),
            "q4 skinny streamk leading canary corrupted tr={t_rhs} g={gs} {m}x{n}x{k}"
        );
        assert!(
            guard_out[canary_bytes + mat_c_bytes..]
                .iter()
                .all(|&b| b == canary_byte),
            "q4 skinny streamk trailing canary corrupted tr={t_rhs} g={gs} {m}x{n}x{k}"
        );
        let actual = decode_output_to_f32(
            &guard_out[canary_bytes..canary_bytes + mat_c_bytes],
            vec![m as usize, n as usize],
            DType::F32,
        );
        let stats = compare_f32(&actual, &expected);
        assert_epilogue_values(
            &format!("q4_skinny_streamk(tr={t_rhs},g={gs},{m}x{n}x{k})"),
            EpilogueKind::None,
            &actual,
            &expected,
            stats,
            true,
        );
        agg_2d.record(stats);
    }

    // 3. Batched 3D Skinny Stream-K (batch = 3) with 128B strided C gap canaries
    for &(t_rhs, gs, m, n, k) in &[
        (false, 32u32, 33u32, 259u32, 133u32),
        (false, 128, 32, 256, 256),
        (true, 32, 33, 259, 133),
        (true, 128, 32, 256, 256),
    ] {
        let batch = 3u32;
        let cfg = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
        let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile q4 skinny batched streamk");

        let mat_a_elems = (m * k) as usize;
        let mat_c_elems = (m * n) as usize;
        let mat_c_bytes = mat_c_elems * 4;
        let gap_bytes = 128usize;
        let bs_c = mat_c_bytes + gap_bytes;
        let mut a_all = Vec::with_capacity(batch as usize * mat_a_elems);
        let mut b_all_bytes = Vec::new();
        let mut expected_all = Vec::with_capacity(batch as usize * mat_c_elems);
        let mut b_stride = 0usize;

        for b in 0..batch {
            let a_vals = det_f32(mat_a_elems, 9800 + gs as usize + b as usize, 0.8);
            let b_vals = det_f32((k * n) as usize, 9900 + gs as usize + b as usize, 0.8);
            let b_shape = if t_rhs {
                vec![n as usize, k as usize]
            } else {
                vec![k as usize, n as usize]
            };
            let b_td = TensorData::quantize_q4(b_shape.clone(), &b_vals, gs as usize).unwrap();
            b_stride = b_td.as_bytes().len();

            let mut gb = GraphBuilder::new();
            let a_id = gb
                .input("a", vec![m as usize, k as usize], DType::F32)
                .unwrap();
            let b_id = gb
                .input("b", b_shape, DType::q4(gs as usize).unwrap())
                .unwrap();
            let c_id = gb
                .gemm(a_id, b_id, false, t_rhs, GemmEpilogue::None)
                .unwrap();
            let graph = gb.build(vec![c_id]).unwrap();
            let mut feeds = HashMap::new();
            feeds.insert(
                a_id,
                TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
            );
            feeds.insert(b_id, b_td.clone());
            expected_all.extend(CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec());
            a_all.extend(a_vals);
            b_all_bytes.extend_from_slice(b_td.as_bytes());
        }

        let total_c_span = (batch as usize - 1) * bs_c + mat_c_bytes;
        arena.reset();
        let a_dev = arena.alloc_aligned(a_all.len() * 4).unwrap();
        let b_dev = arena.alloc_aligned(b_all_bytes.len()).unwrap();
        let c_guard = arena.alloc_aligned(canary_bytes * 2 + total_c_span).unwrap();
        let c_dev = c_guard.subslice(canary_bytes, total_c_span).unwrap();
        let guard_init = vec![canary_byte; canary_bytes * 2 + total_c_span];
        unsafe {
            arena
                .copy_htod_async(a_dev, f32_as_bytes(&a_all), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(b_dev, &b_all_bytes, ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                .unwrap();
        }
        let args = GemmQ4LaunchArgs {
            a: a_dev,
            b_q4: b_dev,
            c: c_dev,
            bias: None,
            m,
            n,
            k,
            batch,
            batch_stride_a_bytes: (mat_a_elems * 4) as u64,
            batch_stride_b_bytes: b_stride as u64,
            batch_stride_c_bytes: bs_c as u64,
        };
        kernel
            .launch_with_stream_k(&arena, ctx.compute_stream(), &args)
            .unwrap();

        let mut guard_out = vec![0u8; canary_bytes * 2 + total_c_span];
        unsafe {
            arena
                .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();

        assert!(guard_out[..canary_bytes].iter().all(|&b| b == canary_byte));
        assert!(
            guard_out[canary_bytes + total_c_span..]
                .iter()
                .all(|&b| b == canary_byte)
        );
        for b in 0..(batch as usize) {
            let off = canary_bytes + b * bs_c;
            if b + 1 < batch as usize {
                assert!(
                    guard_out[off + mat_c_bytes..off + bs_c]
                        .iter()
                        .all(|&byte| byte == canary_byte),
                    "q4 skinny streamk gap canary corrupted tr={t_rhs} g={gs} b={b}"
                );
            }
            let actual = decode_output_to_f32(
                &guard_out[off..off + mat_c_bytes],
                vec![m as usize, n as usize],
                DType::F32,
            );
            let exp_b = &expected_all[b * mat_c_elems..(b + 1) * mat_c_elems];
            let stats = compare_f32(&actual, exp_b);
            assert_epilogue_values(
                &format!("q4_skinny_streamk_batched(tr={t_rhs},g={gs},b={b},{m}x{n}x{k})"),
                EpilogueKind::None,
                &actual,
                exp_b,
                stats,
                true,
            );
            agg_batched.record(stats);
        }
    }

    println!(
        "[METRIC] gemm_q4_skinny_streamk: cases_2d={} max_abs_2d={:.3e} cases_batched={} max_abs_batched={:.3e}",
        agg_2d.cases, agg_2d.max_abs, agg_batched.cases, agg_batched.max_abs
    );
}

#[test]
fn verify_gemm_q4_gemv_batch_streamk_and_dp_variants() {
    let ctx = DeviceContext::new(0).expect("CUDA device 0");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("64 MiB arena");
    let canary_bytes = 256usize;
    let canary_byte = 0xA5u8;

    let mut agg_sk = AggStats::default();
    let mut agg_batched = AggStats::default();
    let mut agg_ep = AggStats::default();

    // 1. Strict JIT & occupancy gates on sm_61 & sm_52 for BOTH NT and NN GemvBatch (DP + Stream-K)
    for target in [TargetArch::Sm61, TargetArch::Sm52] {
        for &t_rhs in &[true, false] {
            for &gs in &[32u32, 128] {
                let cfg = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, target);
                let k_jit = GemmQ4Kernel::compile(&ctx, cfg).expect("compile q4 gemvb");
                let (dp_st, dp_threads, dp_smem) = k_jit.variant_jit_stats(GemmQ4Variant::GemvBatch);
                let (sk_st, sk_threads, sk_smem) = k_jit
                    .gemv_batch_streamk_jit_stats()
                    .expect("gemv_batch_streamk compiled");
                for (label, st, threads, smem) in [
                    ("dp", dp_st, dp_threads, dp_smem),
                    ("streamk", sk_st, sk_threads, sk_smem),
                ] {
                    let regs = st.registers.unwrap();
                    let spills =
                        st.spill_stores_bytes.unwrap_or(0) + st.spill_loads_bytes.unwrap_or(0);
                    let stack = st.stack_frame_bytes.unwrap_or(0);
                    let occ = compute_occupancy(target, threads, regs, smem);
                    assert_eq!(threads, 128);
                    assert_eq!(
                        spills, 0,
                        "q4 gemvb {label} {target} tr={t_rhs} g={gs} spills={spills}"
                    );
                    assert_eq!(
                        stack, 0,
                        "q4 gemvb {label} {target} tr={t_rhs} g={gs} stack={stack}"
                    );
                    if t_rhs {
                        assert!(
                            regs <= 72,
                            "q4 gemvb NT {label} {target} g={gs} regs={regs} > 72"
                        );
                        assert!(smem <= 8256, "NT smem={smem} > 8256");
                        assert_eq!(
                            occ.active_blocks_per_sm, 7,
                            "q4 gemvb NT {label} {target} g={gs} expected 7 CTAs/SM ({occ:?})"
                        );
                    } else {
                        assert!(
                            regs <= 96,
                            "q4 gemvb NN {label} {target} g={gs} regs={regs} > 96"
                        );
                        assert!(smem <= 16704, "NN smem={smem} > 16704");
                        assert_eq!(
                            occ.active_blocks_per_sm, 5,
                            "q4 gemvb NN {label} {target} g={gs} expected 5 CTAs/SM ({occ:?})"
                        );
                    }
                }
                let zst = k_jit
                    .gemv_batch_streamk_zero_jit_stats()
                    .expect("gemv_batch_streamk_zero compiled");
                assert_eq!(
                    zst.spill_stores_bytes.unwrap_or(0) + zst.spill_loads_bytes.unwrap_or(0),
                    0
                );
                assert_eq!(zst.stack_frame_bytes.unwrap_or(0), 0);

                if target == TargetArch::Sm61 {
                    if t_rhs {
                        // Single-wave 128/140 tiles -> DP; narrow & multi-wave tail -> Stream-K
                        assert!(!k_jit.uses_stream_k(8, 4096, 4096, 1, false));
                        assert!(k_jit.uses_stream_k(8, 1024, 4096, 1, false));
                        assert!(k_jit.uses_stream_k(8, 4608, 4096, 1, false));
                        assert!(!k_jit.uses_stream_k(8, 1024, 4096, 1, true));
                    } else {
                        // N/256 < 80 -> Stream-K; N/256 >= 80 -> DP
                        assert!(k_jit.uses_stream_k(8, 4096, 4096, 1, false));
                        assert!(k_jit.uses_stream_k(4, 512, 512, 1, false));
                        assert!(!k_jit.uses_stream_k(8, 20480, 256, 1, false));
                        assert!(!k_jit.uses_stream_k(8, 4096, 4096, 1, true));
                    }
                }
            }
        }
    }

    // 2. 2D GemvBatch Stream-K & DP (M in 2..=8): partial K-tails, odd/narrow/multi-wave N, K == 0
    let cases_2d: &[(bool, u32, u32, u32, u32, bool)] = &[
        // (transpose_rhs, gs, m, n, k, explicit_streamk)
        (true, 32, 2, 33, 288, true),     // NT g32 M=2 odd N partial K-tail Stream-K
        (true, 32, 4, 512, 544, true),    // NT g32 M=4 boundary partial K-tail Stream-K
        (true, 32, 5, 129, 32, true),     // NT g32 M=5 K < 256 Stream-K
        (true, 32, 7, 4608, 512, true),   // NT g32 M=7 144 tiles (>140 DP+SK hybrid!)
        (true, 32, 8, 4096, 512, false),  // NT g32 M=8 single-wave DP auto-dispatch
        (true, 128, 3, 65, 384, true),    // NT g128 M=3 partial K-tail Stream-K
        (true, 128, 8, 4608, 512, true),  // NT g128 M=8 multi-wave hybrid DP+SK
        (true, 128, 8, 4096, 512, false), // NT g128 M=8 single-wave DP
        (true, 32, 4, 64, 0, true),       // NT K == 0
        (false, 32, 2, 256, 68, true),    // NN g32 M=2 partial K-tail Stream-K
        (false, 32, 4, 288, 260, true),   // NN g32 M=4 non-256 N partial K-tail Stream-K
        (false, 32, 5, 384, 300, true),   // NN g32 M=5 partial K-tail Stream-K
        (false, 32, 7, 512, 512, true),   // NN g32 M=7 multi-tile Stream-K
        (false, 32, 8, 4096, 256, false), // NN g32 M=8 auto-dispatched Stream-K
        (false, 128, 3, 384, 132, true),  // NN g128 M=3 partial K-tail Stream-K
        (false, 128, 8, 512, 300, true),  // NN g128 M=8 partial K-tail Stream-K
        (false, 128, 8, 4096, 256, false),// NN g128 M=8 auto-dispatched Stream-K
        (false, 32, 4, 256, 0, true),     // NN K == 0
    ];

    for (idx, &(t_rhs, gs, m, n, k, explicit_sk)) in cases_2d.iter().enumerate() {
        let cfg = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
        let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile q4 gemvb 2d");
        let a_vals = det_f32((m * k) as usize, 10200 + idx * 7, 0.75);
        let b_vals = det_f32((k * n) as usize, 10300 + idx * 11, 0.75);
        let b_shape = if t_rhs {
            vec![n as usize, k as usize]
        } else {
            vec![k as usize, n as usize]
        };
        let (b_bytes, expected) = if k == 0 {
            (vec![0u8; 64], vec![0.0f32; (m * n) as usize])
        } else {
            let b_td = TensorData::quantize_q4(b_shape.clone(), &b_vals, gs as usize).unwrap();
            let mut gb = GraphBuilder::new();
            let a_id = gb
                .input("a", vec![m as usize, k as usize], DType::F32)
                .unwrap();
            let b_id = gb
                .input("b", b_shape, DType::q4(gs as usize).unwrap())
                .unwrap();
            let c_id = gb
                .gemm(a_id, b_id, false, t_rhs, GemmEpilogue::None)
                .unwrap();
            let graph = gb.build(vec![c_id]).unwrap();
            let mut feeds = HashMap::new();
            feeds.insert(
                a_id,
                TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
            );
            feeds.insert(b_id, b_td.clone());
            let exp = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();
            (b_td.as_bytes().to_vec(), exp)
        };

        arena.reset();
        let a_dev = arena.alloc_aligned((a_vals.len() * 4).max(16)).unwrap();
        let b_dev = arena.alloc_aligned(b_bytes.len().max(64)).unwrap();
        let mat_c_bytes = (m * n) as usize * 4;
        let c_guard = arena.alloc_aligned(canary_bytes * 2 + mat_c_bytes).unwrap();
        let c_dev = c_guard.subslice(canary_bytes, mat_c_bytes).unwrap();
        let guard_init = vec![canary_byte; canary_bytes * 2 + mat_c_bytes];
        unsafe {
            if !a_vals.is_empty() {
                arena
                    .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                    .unwrap();
            }
            arena
                .copy_htod_async(b_dev, &b_bytes, ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                .unwrap();
        }

        let args = GemmQ4LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, None, m, n, k);
        if explicit_sk {
            kernel
                .launch_with_stream_k(&arena, ctx.compute_stream(), &args)
                .unwrap();
        } else {
            kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();
        }

        let mut guard_out = vec![0u8; canary_bytes * 2 + mat_c_bytes];
        unsafe {
            arena
                .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();

        assert!(
            guard_out[..canary_bytes].iter().all(|&b| b == canary_byte),
            "q4 gemvb leading canary corrupted tr={t_rhs} g={gs} {m}x{n}x{k}"
        );
        assert!(
            guard_out[canary_bytes + mat_c_bytes..]
                .iter()
                .all(|&b| b == canary_byte),
            "q4 gemvb trailing canary corrupted tr={t_rhs} g={gs} {m}x{n}x{k}"
        );
        let actual = decode_output_to_f32(
            &guard_out[canary_bytes..canary_bytes + mat_c_bytes],
            vec![m as usize, n as usize],
            DType::F32,
        );
        let stats = compare_f32(&actual, &expected);
        assert_epilogue_values(
            &format!("q4_gemvb(tr={t_rhs},g={gs},sk={explicit_sk},{m}x{n}x{k})"),
            EpilogueKind::None,
            &actual,
            &expected,
            stats,
            true,
        );
        agg_sk.record(stats);
    }

    // 3. Batched 3D GemvBatch Stream-K (batch = 3) with 128B strided C inter-batch gap canaries
    for &(t_rhs, gs, m, n, k) in &[
        (true, 32u32, 3u32, 129u32, 288u32),
        (true, 128, 7, 256, 384),
        (false, 32, 3, 288, 260),
        (false, 128, 7, 384, 300),
    ] {
        let batch = 3u32;
        let cfg = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
        let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile q4 gemvb batched");

        let mat_a_elems = (m * k) as usize;
        let mat_c_elems = (m * n) as usize;
        let mat_c_bytes = mat_c_elems * 4;
        let gap_bytes = 128usize;
        let bs_c = mat_c_bytes + gap_bytes;
        let mut a_all = Vec::with_capacity(batch as usize * mat_a_elems);
        let mut b_all_bytes = Vec::new();
        let mut expected_all = Vec::with_capacity(batch as usize * mat_c_elems);
        let mut b_stride = 0usize;

        for b in 0..batch {
            let a_vals = det_f32(mat_a_elems, 10500 + gs as usize + b as usize, 0.8);
            let b_vals = det_f32((k * n) as usize, 10600 + gs as usize + b as usize, 0.8);
            let b_shape = if t_rhs {
                vec![n as usize, k as usize]
            } else {
                vec![k as usize, n as usize]
            };
            let b_td = TensorData::quantize_q4(b_shape.clone(), &b_vals, gs as usize).unwrap();
            b_stride = b_td.as_bytes().len();

            let mut gb = GraphBuilder::new();
            let a_id = gb
                .input("a", vec![m as usize, k as usize], DType::F32)
                .unwrap();
            let b_id = gb
                .input("b", b_shape, DType::q4(gs as usize).unwrap())
                .unwrap();
            let c_id = gb
                .gemm(a_id, b_id, false, t_rhs, GemmEpilogue::None)
                .unwrap();
            let graph = gb.build(vec![c_id]).unwrap();
            let mut feeds = HashMap::new();
            feeds.insert(
                a_id,
                TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
            );
            feeds.insert(b_id, b_td.clone());
            expected_all.extend(CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec());
            a_all.extend(a_vals);
            b_all_bytes.extend_from_slice(b_td.as_bytes());
        }

        let total_c_span = (batch as usize - 1) * bs_c + mat_c_bytes;
        arena.reset();
        let a_dev = arena.alloc_aligned(a_all.len() * 4).unwrap();
        let b_dev = arena.alloc_aligned(b_all_bytes.len()).unwrap();
        let c_guard = arena.alloc_aligned(canary_bytes * 2 + total_c_span).unwrap();
        let c_dev = c_guard.subslice(canary_bytes, total_c_span).unwrap();
        let guard_init = vec![canary_byte; canary_bytes * 2 + total_c_span];
        unsafe {
            arena
                .copy_htod_async(a_dev, f32_as_bytes(&a_all), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(b_dev, &b_all_bytes, ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                .unwrap();
        }
        let args = GemmQ4LaunchArgs {
            a: a_dev,
            b_q4: b_dev,
            c: c_dev,
            bias: None,
            m,
            n,
            k,
            batch,
            batch_stride_a_bytes: (mat_a_elems * 4) as u64,
            batch_stride_b_bytes: b_stride as u64,
            batch_stride_c_bytes: bs_c as u64,
        };
        kernel
            .launch_with_stream_k(&arena, ctx.compute_stream(), &args)
            .unwrap();

        let mut guard_out = vec![0u8; canary_bytes * 2 + total_c_span];
        unsafe {
            arena
                .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();

        assert!(guard_out[..canary_bytes].iter().all(|&b| b == canary_byte));
        assert!(
            guard_out[canary_bytes + total_c_span..]
                .iter()
                .all(|&b| b == canary_byte)
        );
        for b in 0..(batch as usize) {
            let off = canary_bytes + b * bs_c;
            if b + 1 < batch as usize {
                assert!(
                    guard_out[off + mat_c_bytes..off + bs_c]
                        .iter()
                        .all(|&byte| byte == canary_byte),
                    "q4 gemvb streamk gap canary corrupted tr={t_rhs} g={gs} b={b}"
                );
            }
            let actual = decode_output_to_f32(
                &guard_out[off..off + mat_c_bytes],
                vec![m as usize, n as usize],
                DType::F32,
            );
            let exp_b = &expected_all[b * mat_c_elems..(b + 1) * mat_c_elems];
            let stats = compare_f32(&actual, exp_b);
            assert_epilogue_values(
                &format!("q4_gemvb_streamk_batched(tr={t_rhs},g={gs},b={b},{m}x{n}x{k})"),
                EpilogueKind::None,
                &actual,
                exp_b,
                stats,
                true,
            );
            agg_batched.record(stats);
        }
    }

    // 4. All 8 epilogues on GemvBatch DP path (M <= 4 and M > 4, NT & NN, g32 & g128)
    for &ep in &[
        EpilogueKind::None,
        EpilogueKind::Bias,
        EpilogueKind::SiLU,
        EpilogueKind::BiasSiLU,
        EpilogueKind::CastF16,
        EpilogueKind::CastI8,
        EpilogueKind::BiasCastF16,
        EpilogueKind::BiasCastI8,
    ] {
        for &(t_rhs, gs, m, n, k) in &[
            (true, 32u32, 3u32, 97u32, 288u32),
            (true, 128, 8, 128, 384),
            (false, 32, 3, 288, 132),
            (false, 128, 8, 384, 300),
        ] {
            let cfg = GemmQ4Config::baseline(gs, t_rhs, ep, TargetArch::Sm61);
            let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile q4 gemvb ep");
            let a_vals = det_f32((m * k) as usize, 10800 + m as usize, 0.7);
            let b_vals = det_f32((k * n) as usize, 10900 + n as usize, 0.7);
            let bias_vals = det_f32(n as usize, 11000 + gs as usize, 0.5);
            let b_shape = if t_rhs {
                vec![n as usize, k as usize]
            } else {
                vec![k as usize, n as usize]
            };
            let b_td = TensorData::quantize_q4(b_shape.clone(), &b_vals, gs as usize).unwrap();
            let mut gb = GraphBuilder::new();
            let a_id = gb
                .input("a", vec![m as usize, k as usize], DType::F32)
                .unwrap();
            let b_id = gb
                .input("b", b_shape, DType::q4(gs as usize).unwrap())
                .unwrap();
            let bias_id = if ep.has_bias() {
                Some(gb.input("bias", vec![n as usize], DType::F32).unwrap())
            } else {
                None
            };
            let c_id = gb
                .gemm(a_id, b_id, false, t_rhs, ir_epilogue(ep, bias_id))
                .unwrap();
            let graph = gb.build(vec![c_id]).unwrap();
            let mut feeds = HashMap::new();
            feeds.insert(
                a_id,
                TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
            );
            feeds.insert(b_id, b_td.clone());
            if let Some(bid) = bias_id {
                feeds.insert(
                    bid,
                    TensorData::from_f32(vec![n as usize], &bias_vals).unwrap(),
                );
            }
            let expected = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();

            arena.reset();
            let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
            let b_dev = arena.alloc_aligned(b_td.as_bytes().len()).unwrap();
            let bias_dev = if ep.has_bias() {
                let s = arena.alloc_aligned(bias_vals.len() * 4).unwrap();
                unsafe {
                    arena
                        .copy_htod_async(s, f32_as_bytes(&bias_vals), ctx.compute_stream())
                        .unwrap();
                }
                Some(s)
            } else {
                None
            };
            let mat_c_bytes = (m * n) as usize * ep.output_elem_bytes();
            let c_guard = arena.alloc_aligned(canary_bytes * 2 + mat_c_bytes).unwrap();
            let c_dev = c_guard.subslice(canary_bytes, mat_c_bytes).unwrap();
            let guard_init = vec![canary_byte; canary_bytes * 2 + mat_c_bytes];
            unsafe {
                arena
                    .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(b_dev, b_td.as_bytes(), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                    .unwrap();
            }

            let args = GemmQ4LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, bias_dev, m, n, k);
            kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();

            let mut guard_out = vec![0u8; canary_bytes * 2 + mat_c_bytes];
            unsafe {
                arena
                    .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                    .unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();

            assert!(guard_out[..canary_bytes].iter().all(|&b| b == canary_byte));
            assert!(
                guard_out[canary_bytes + mat_c_bytes..]
                    .iter()
                    .all(|&b| b == canary_byte)
            );
            let actual = decode_output_to_f32(
                &guard_out[canary_bytes..canary_bytes + mat_c_bytes],
                vec![m as usize, n as usize],
                ep.output_dtype(),
            );
            let stats = compare_f32(&actual, &expected);
            assert_epilogue_values(
                &format!("q4_gemvb_ep(ep={ep:?},tr={t_rhs},g={gs},{m}x{n}x{k})"),
                ep,
                &actual,
                &expected,
                stats,
                true,
            );
            agg_ep.record(stats);
        }
    }

    println!(
        "[METRIC] gemm_q4_gemv_batch: cases_2d={} max_abs_2d={:.3e} cases_batched={} max_abs_batched={:.3e} cases_ep={} max_abs_ep={:.3e}",
        agg_sk.cases, agg_sk.max_abs, agg_batched.cases, agg_batched.max_abs, agg_ep.cases, agg_ep.max_abs
    );
}

#[test]
fn verify_gemm_f32_split_dp_tail_streamk_2d_batched_odd_and_canaries() {
    let ctx = DeviceContext::new(0).expect("init CUDA device 0");
    let mut arena = VramArena::new(&ctx, 192 * 1024 * 1024).expect("alloc 192MB arena");

    let cfg_nt = GemmF32Config::baseline(false, true, EpilogueKind::None, TargetArch::Sm61);
    let kern_nt = GemmF32Kernel::compile(&ctx, cfg_nt).expect("compile f32 NT");
    let cfg_nn = GemmF32Config::baseline(false, false, EpilogueKind::None, TargetArch::Sm61);
    let kern_nn = GemmF32Kernel::compile(&ctx, cfg_nn).expect("compile f32 NN");
    let cfg_nt_relu = GemmF32Config::baseline(false, true, EpilogueKind::Bias, TargetArch::Sm61);
    let kern_nt_relu = GemmF32Kernel::compile(&ctx, cfg_nt_relu).expect("compile f32 NT Bias");

    // 1. Dispatch predicate checks
    assert!(kern_nt.uses_split_dp_stream_k(2048, 2048, 5504, 1, false));
    assert!(kern_nt.uses_split_dp_stream_k(4096, 4096, 4096, 1, false));
    assert!(kern_nt.uses_split_dp_stream_k(1408, 1920, 4096, 1, false)); // 165 = 160 + 5 (Tail-Stream-K)
    assert!(!kern_nt.uses_split_dp_stream_k(2048, 2048, 2048, 1, false)); // k < 4096
    assert!(!kern_nt.uses_split_dp_stream_k(1280, 1024, 4096, 1, false)); // 80 <= 128 tiles
    assert!(!kern_nt.uses_split_dp_stream_k(2560, 2560, 4096, 1, false)); // 400 % 40 == 0
    assert!(!kern_nt.uses_split_dp_stream_k(2048, 2048, 5504, 1, true)); // has_workspace
    assert!(!kern_nn.uses_split_dp_stream_k(2048, 2048, 5504, 1, false)); // NN
    assert!(!kern_nt_relu.uses_split_dp_stream_k(2048, 2048, 5504, 1, false)); // non-None epilogue

    let canary_bytes = 128usize;
    let canary_byte = 0x5Au8;
    let mut agg_2d = AggStats::default();
    let mut agg_batched = AggStats::default();
    let mut agg_auto = AggStats::default();

    // 2. Explicit 2D Split-DP + Tail-Lockstep-SK / Tail-Stream-K (CpuEvaluator for k <= 256,
    //    pure 1-launch DP sk=1 GPU ref for k >= 1024) + leading/trailing 128B OOB canaries.
    let cases_2d: &[(bool, u32, u32, u32)] = &[
        // (transpose_rhs, m, n, k)
        (true, 640, 1280, 1024),   // 50 = 40 + 10 -> Lockstep Tail-SK (tail_sk=4)
        (true, 1152, 1280, 1024),  // 90 = 80 + 10 -> Lockstep Tail-SK (tail_sk=4)
        (true, 1157, 1283, 1029),  // odd 110 = 80 + 30 -> Lockstep Tail-SK (tail_sk=4)
        (true, 640, 1152, 1024),   // 45 = 40 + 5 -> Tail-Stream-K (tail_tiles < 8)
        (true, 515, 1027, 1031),   // odd 45 = 40 + 5 -> Tail-Stream-K
        (true, 1024, 1152, 256),   // 72 = 40 + 32, k < 1024 -> Tail-Stream-K (CpuEvaluator)
        (true, 1408, 1536, 96),    // 132 = 120 + 12, k < 1024 -> Tail-Stream-K (CpuEvaluator)
        (true, 640, 1152, 0),      // K == 0
        (false, 640, 1280, 1024),  // NN Lockstep Tail-SK parity check
        (false, 515, 1027, 256),   // NN odd Tail-Stream-K parity check (CpuEvaluator)
    ];

    for (idx, &(t_rhs, m, n, k)) in cases_2d.iter().enumerate() {
        let kernel = if t_rhs { &kern_nt } else { &kern_nn };
        let a_vals = det_f32((m * k) as usize, 20100 + idx * 13, 0.5);
        let b_vals = det_f32((k * n) as usize, 20200 + idx * 17, 0.5);
        let b_shape = if t_rhs {
            vec![n as usize, k as usize]
        } else {
            vec![k as usize, n as usize]
        };

        arena.reset();
        let a_dev = arena.alloc_aligned((a_vals.len() * 4).max(16)).unwrap();
        let b_dev = arena.alloc_aligned((b_vals.len() * 4).max(16)).unwrap();
        let mat_c_bytes = (m * n) as usize * 4;
        let c_ref_dev = arena.alloc_aligned(mat_c_bytes.max(16)).unwrap();
        let c_guard = arena.alloc_aligned(canary_bytes * 2 + mat_c_bytes).unwrap();
        let c_dev = c_guard.subslice(canary_bytes, mat_c_bytes).unwrap();
        let guard_init = vec![canary_byte; canary_bytes * 2 + mat_c_bytes];
        unsafe {
            if !a_vals.is_empty() {
                arena
                    .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(b_dev, f32_as_bytes(&b_vals), ctx.compute_stream())
                    .unwrap();
            }
            arena
                .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                .unwrap();
        }

        let expected = if k == 0 {
            vec![0.0f32; (m * n) as usize]
        } else if k <= 256 {
            let mut gb = GraphBuilder::new();
            let a_id = gb
                .input("a", vec![m as usize, k as usize], DType::F32)
                .unwrap();
            let b_id = gb.input("b", b_shape.clone(), DType::F32).unwrap();
            let c_id = gb
                .gemm(a_id, b_id, false, t_rhs, GemmEpilogue::None)
                .unwrap();
            let graph = gb.build(vec![c_id]).unwrap();
            let mut feeds = HashMap::new();
            feeds.insert(
                a_id,
                TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
            );
            feeds.insert(b_id, TensorData::from_f32(b_shape, &b_vals).unwrap());
            CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec()
        } else {
            let ref_args = GemmF32LaunchArgs::gemm_2d(a_dev, b_dev, c_ref_dev, None, m, n, k);
            kernel
                .launch_with_split_k(&arena, ctx.compute_stream(), &ref_args, 1, None)
                .unwrap();
            let mut ref_out = vec![0u8; mat_c_bytes];
            unsafe {
                arena
                    .copy_dtoh_async(&mut ref_out, c_ref_dev, ctx.compute_stream())
                    .unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();
            decode_output_to_f32(&ref_out, vec![m as usize, n as usize], DType::F32)
        };

        let args = GemmF32LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, None, m, n, k);
        kernel
            .launch_with_split_dp_stream_k(&arena, ctx.compute_stream(), &args)
            .unwrap();

        let mut guard_out = vec![0u8; canary_bytes * 2 + mat_c_bytes];
        unsafe {
            arena
                .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();

        assert!(
            guard_out[..canary_bytes].iter().all(|&b| b == canary_byte),
            "f32 split_dp leading canary corrupted tr={t_rhs} {m}x{n}x{k}"
        );
        assert!(
            guard_out[canary_bytes + mat_c_bytes..]
                .iter()
                .all(|&b| b == canary_byte),
            "f32 split_dp trailing canary corrupted tr={t_rhs} {m}x{n}x{k}"
        );
        let actual = decode_output_to_f32(
            &guard_out[canary_bytes..canary_bytes + mat_c_bytes],
            vec![m as usize, n as usize],
            DType::F32,
        );
        let stats = compare_f32(&actual, &expected);
        assert_epilogue_values(
            &format!("f32_split_dp_2d(tr={t_rhs},{m}x{n}x{k})"),
            EpilogueKind::None,
            &actual,
            &expected,
            stats,
            true,
        );
        agg_2d.record(stats);
    }

    // 3. Batched 3D Split-DP + Tail-SK/Stream-K with 128B inter-batch gap canaries
    for (idx, &(batch, m, n, k)) in [
        (3u32, 640u32, 1280u32, 1024u32), // Lockstep Tail-SK (50 = 40 + 10, tail_sk=4)
        (3, 640, 1152, 256),              // Tail-Stream-K (45 = 40 + 5, k < 1024, CpuEvaluator)
        (2, 515, 1027, 1031),             // Odd + Tail-Stream-K (45 = 40 + 5)
        (2, 643, 1285, 1029),             // Odd + Lockstep Tail-SK (66 = 40 + 26, tail_sk=3)
    ]
    .iter()
    .enumerate()
    {
        let mat_a_elems = (m * k) as usize;
        let mat_b_elems = (k * n) as usize;
        let mat_c_elems = (m * n) as usize;
        let mat_c_bytes = mat_c_elems * 4;
        let gap_bytes = 128usize;
        let bs_c = mat_c_bytes + gap_bytes;
        let total_c_bytes = (batch as usize - 1) * bs_c + mat_c_bytes;

        let a_all = det_f32(batch as usize * mat_a_elems, 20400 + idx * 19, 0.5);
        let b_all = det_f32(batch as usize * mat_b_elems, 20500 + idx * 23, 0.5);

        arena.reset();
        let a_dev = arena.alloc_aligned(a_all.len() * 4).unwrap();
        let b_dev = arena.alloc_aligned(b_all.len() * 4).unwrap();
        let c_ref_dev = arena.alloc_aligned(total_c_bytes).unwrap();
        let c_guard = arena.alloc_aligned(canary_bytes * 2 + total_c_bytes).unwrap();
        let c_dev = c_guard.subslice(canary_bytes, total_c_bytes).unwrap();
        let guard_init = vec![canary_byte; canary_bytes * 2 + total_c_bytes];
        unsafe {
            arena
                .copy_htod_async(a_dev, f32_as_bytes(&a_all), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(b_dev, f32_as_bytes(&b_all), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                .unwrap();
        }

        let expected_batches: Vec<Vec<f32>> = if k <= 256 {
            let mut out = Vec::with_capacity(batch as usize);
            for bi in 0..batch as usize {
                let mut gb = GraphBuilder::new();
                let a_id = gb
                    .input("a", vec![m as usize, k as usize], DType::F32)
                    .unwrap();
                let b_id = gb
                    .input("b", vec![n as usize, k as usize], DType::F32)
                    .unwrap();
                let c_id = gb
                    .gemm(a_id, b_id, false, true, GemmEpilogue::None)
                    .unwrap();
                let graph = gb.build(vec![c_id]).unwrap();
                let mut feeds = HashMap::new();
                feeds.insert(
                    a_id,
                    TensorData::from_f32(
                        vec![m as usize, k as usize],
                        &a_all[bi * mat_a_elems..(bi + 1) * mat_a_elems],
                    )
                    .unwrap(),
                );
                feeds.insert(
                    b_id,
                    TensorData::from_f32(
                        vec![n as usize, k as usize],
                        &b_all[bi * mat_b_elems..(bi + 1) * mat_b_elems],
                    )
                    .unwrap(),
                );
                out.push(CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec());
            }
            out
        } else {
            let ref_args = GemmF32LaunchArgs {
                a: a_dev,
                b: b_dev,
                c: c_ref_dev,
                bias: None,
                m,
                n,
                k,
                batch,
                batch_stride_a_bytes: (mat_a_elems * 4) as u64,
                batch_stride_b_bytes: (mat_b_elems * 4) as u64,
                batch_stride_c_bytes: bs_c as u64,
            };
            kern_nt
                .launch_with_split_k(&arena, ctx.compute_stream(), &ref_args, 1, None)
                .unwrap();
            let mut ref_out = vec![0u8; total_c_bytes];
            unsafe {
                arena
                    .copy_dtoh_async(&mut ref_out, c_ref_dev, ctx.compute_stream())
                    .unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();
            (0..batch as usize)
                .map(|bi| {
                    decode_output_to_f32(
                        &ref_out[bi * bs_c..bi * bs_c + mat_c_bytes],
                        vec![m as usize, n as usize],
                        DType::F32,
                    )
                })
                .collect()
        };

        let args = GemmF32LaunchArgs {
            a: a_dev,
            b: b_dev,
            c: c_dev,
            bias: None,
            m,
            n,
            k,
            batch,
            batch_stride_a_bytes: (mat_a_elems * 4) as u64,
            batch_stride_b_bytes: (mat_b_elems * 4) as u64,
            batch_stride_c_bytes: bs_c as u64,
        };
        kern_nt
            .launch_with_split_dp_stream_k(&arena, ctx.compute_stream(), &args)
            .unwrap();

        let mut guard_out = vec![0u8; canary_bytes * 2 + total_c_bytes];
        unsafe {
            arena
                .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();

        assert!(guard_out[..canary_bytes].iter().all(|&b| b == canary_byte));
        assert!(
            guard_out[canary_bytes + total_c_bytes..]
                .iter()
                .all(|&b| b == canary_byte)
        );
        for (bi, exp) in expected_batches.iter().enumerate() {
            let start = canary_bytes + bi * bs_c;
            let actual = decode_output_to_f32(
                &guard_out[start..start + mat_c_bytes],
                vec![m as usize, n as usize],
                DType::F32,
            );
            let stats = compare_f32(&actual, exp);
            assert_epilogue_values(
                &format!("f32_split_dp_batched(b={bi}/{batch},{m}x{n}x{k})"),
                EpilogueKind::None,
                &actual,
                exp,
                stats,
                true,
            );
            agg_batched.record(stats);
            if bi + 1 < batch as usize {
                let gap = &guard_out[start + mat_c_bytes..start + bs_c];
                assert!(
                    gap.iter().all(|&b| b == canary_byte),
                    "f32 split_dp inter-batch gap canary corrupted b={bi} {m}x{n}x{k}"
                );
            }
        }
    }

    // 4. Real auto-dispatched `kernel.launch(...)` on deep-K NT shapes (>128 tiles, k >= 4096)
    //    verified against pure 1-launch DP (`sk = 1`) reference + OOB canaries.
    for (idx, &(m, n, k)) in [
        (2048u32, 2048u32, 5504u32), // 256 = 240 + 16 (Lockstep Tail-SK tail_sk=5)
        (1408, 1920, 4096),          // 165 = 160 + 5 (Tail-Stream-K)
        (1411, 1539, 4103),          // odd 156 = 120 + 36 (Lockstep Tail-SK tail_sk=2)
    ]
    .iter()
    .enumerate()
    {
        assert!(
            kern_nt.uses_split_dp_stream_k(m, n, k, 1, false),
            "expected auto-dispatch Split-DP+Tail for {m}x{n}x{k}"
        );
        let a_vals = det_f32((m * k) as usize, 20700 + idx * 29, 0.25);
        let b_vals = det_f32((k * n) as usize, 20800 + idx * 31, 0.25);
        let mat_c_bytes = (m * n) as usize * 4;

        arena.reset();
        let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
        let b_dev = arena.alloc_aligned(b_vals.len() * 4).unwrap();
        let c_ref_dev = arena.alloc_aligned(mat_c_bytes).unwrap();
        let c_guard = arena.alloc_aligned(canary_bytes * 2 + mat_c_bytes).unwrap();
        let c_dev = c_guard.subslice(canary_bytes, mat_c_bytes).unwrap();
        let guard_init = vec![canary_byte; canary_bytes * 2 + mat_c_bytes];
        unsafe {
            arena
                .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(b_dev, f32_as_bytes(&b_vals), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(c_guard, &guard_init, ctx.compute_stream())
                .unwrap();
        }

        let ref_args = GemmF32LaunchArgs::gemm_2d(a_dev, b_dev, c_ref_dev, None, m, n, k);
        kern_nt
            .launch_with_split_k(&arena, ctx.compute_stream(), &ref_args, 1, None)
            .unwrap();

        let auto_args = GemmF32LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, None, m, n, k);
        kern_nt
            .launch(&arena, ctx.compute_stream(), &auto_args)
            .unwrap();

        let mut ref_out = vec![0u8; mat_c_bytes];
        let mut guard_out = vec![0u8; canary_bytes * 2 + mat_c_bytes];
        unsafe {
            arena
                .copy_dtoh_async(&mut ref_out, c_ref_dev, ctx.compute_stream())
                .unwrap();
            arena
                .copy_dtoh_async(&mut guard_out, c_guard, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();

        assert!(
            guard_out[..canary_bytes].iter().all(|&b| b == canary_byte),
            "f32 split_dp auto leading canary corrupted {m}x{n}x{k}"
        );
        assert!(
            guard_out[canary_bytes + mat_c_bytes..]
                .iter()
                .all(|&b| b == canary_byte),
            "f32 split_dp auto trailing canary corrupted {m}x{n}x{k}"
        );
        let expected = decode_output_to_f32(&ref_out, vec![m as usize, n as usize], DType::F32);
        let actual = decode_output_to_f32(
            &guard_out[canary_bytes..canary_bytes + mat_c_bytes],
            vec![m as usize, n as usize],
            DType::F32,
        );
        let stats = compare_f32(&actual, &expected);
        assert_epilogue_values(
            &format!("f32_split_dp_auto({m}x{n}x{k})"),
            EpilogueKind::None,
            &actual,
            &expected,
            stats,
            true,
        );
        agg_auto.record(stats);
    }

    println!(
        "[METRIC] gemm_f32_split_dp_tail: cases_2d={} max_abs_2d={:.3e} cases_batched={} max_abs_batched={:.3e} cases_auto={} max_abs_auto={:.3e}",
        agg_2d.cases, agg_2d.max_abs, agg_batched.cases, agg_batched.max_abs, agg_auto.cases, agg_auto.max_abs
    );
}
