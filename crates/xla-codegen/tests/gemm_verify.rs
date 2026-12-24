//! Comprehensive Phase 3 correctness, memory-safety, and `sm_52` JIT verification suite
//! for `gemm_f32` and `gemm_q4_f32` against `xla-cpu-ref`.

use std::collections::HashMap;

use xla_codegen::{
    EpilogueKind, GemmF32Config, GemmF32Kernel, GemmF32LaunchArgs, GemmQ4Config, GemmQ4Kernel,
    GemmQ4LaunchArgs, TargetArch,
};
use xla_cpu_ref::{compare_f32, CpuEvaluator, ErrorStats, TensorData};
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
        EpilogueKind::None => GemmEpilogue::None,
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
    assert_epilogue_stats(
        &format!("gemm_q4_f32(tr={t_rhs},g={gs},ep={ep:?},{m}x{n}x{k})"),
        ep,
        stats,
    );
    stats
}

#[test]
fn verify_gemm_f32_all_transposes_regular_and_awkward() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 32 * 1024 * 1024).expect("arena");

    let shapes: &[(u32, u32, u32)] = &[
        // Regular shapes
        (128, 128, 128),
        (256, 256, 256),
        (512, 384, 256),
        // Awkward prime / non-power-of-two / edge shapes
        (1, 1, 1),
        (1, 128, 128),
        (13, 37, 19),
        (129, 257, 65),
        (7, 13, 259),
        (131, 127, 17),
        (3, 513, 9),
    ];

    for (mode_idx, &(t_lhs, t_rhs, mode_name)) in ALL_TRANSPOSE_MODES.iter().enumerate() {
        let cfg = GemmF32Config::baseline(t_lhs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
        let kernel = GemmF32Kernel::compile(&ctx, cfg).expect("compile gemm_f32");
        let mut agg = AggStats::default();

        for (shape_idx, &(m, n, k)) in shapes.iter().enumerate() {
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

    let (batch, m, n, k) = (3u32, 19u32, 23u32, 31u32);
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
            let a_vals = det_f32((batch * m * k) as usize, 50 + mode_idx * 13, 1.5);
            let b_vals = det_f32((batch * k * n) as usize, 70 + mode_idx * 17, 1.5);
            let bias_vals = det_f32(n as usize, 91 + mode_idx, 2.0);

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
                &format!("gemm_f32_batched(tl={t_lhs},tr={t_rhs},ep={ep:?})"),
                ep,
                stats,
            );
            agg.record(stats);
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

    let shapes = [(128u32, 128u32, 64u32), (13, 37, 19), (129, 257, 65)];
    let mut agg_f32 = AggStats::default();
    let mut agg_silu = AggStats::default();
    let mut agg_f16 = AggStats::default();
    let mut agg_i8 = AggStats::default();

    for (ep_idx, &ep) in ALL_EPILOGUES.iter().enumerate() {
        for &(t_lhs, t_rhs) in &[(false, false), (false, true)] {
            let cfg = GemmF32Config::baseline(t_lhs, t_rhs, ep, TargetArch::Sm61);
            let kernel = GemmF32Kernel::compile(&ctx, cfg).expect("compile gemm_f32 epilogue");
            for (s_idx, &(m, n, k)) in shapes.iter().enumerate() {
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
                    200 + ep_idx * 19 + s_idx * 5 + usize::from(t_rhs),
                );
                match ep {
                    EpilogueKind::None | EpilogueKind::Bias => agg_f32.record(stats),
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
                    EpilogueKind::None | EpilogueKind::Bias => agg_ep_f32.record(stats),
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

    let shapes: &[(u32, u32, u32)] = &[(13, 37, 19), (129, 257, 65), (1, 1, 1)];
    let epilogues = [
        EpilogueKind::None,
        EpilogueKind::CastF16,
        EpilogueKind::CastI8,
        EpilogueKind::BiasCastI8,
    ];

    let mut total_checks = 0usize;

    // 1. gemm_f32 canary checks across all 4 transposes and F32/F16/I8 outputs
    for &(t_lhs, t_rhs, mode_name) in &ALL_TRANSPOSE_MODES {
        for &ep in &epilogues {
            let cfg = GemmF32Config::baseline(t_lhs, t_rhs, ep, TargetArch::Sm61);
            let kernel = GemmF32Kernel::compile(&ctx, cfg).expect("compile gemm_f32 canary");

            for &(m, n, k) in shapes {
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

    // 2. gemm_q4_f32 canary checks across NT & NN, gs in {6, 32}, and F32/F16/I8 outputs
    for &(t_rhs, mode_name) in &[(true, "NT"), (false, "NN")] {
        for &gs in &[6u32, 32u32] {
            for &ep in &epilogues {
                let cfg = GemmQ4Config::baseline(gs, t_rhs, ep, TargetArch::Sm61);
                let kernel = GemmQ4Kernel::compile(&ctx, cfg).expect("compile gemm_q4 canary");

                for &(m, n, k) in shapes {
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
                    assert_epilogue_stats(
                        &format!("canary_gemm_q4({mode_name},g={gs},{ep:?},{m}x{n}x{k})"),
                        ep,
                        stats,
                    );
                    total_checks += 1;
                }
            }
        }
    }

    println!("[METRIC] canary_oob_checks: passed={total_checks} corrupted=0");
}

#[test]
fn verify_sm52_ptx_jit_all_variants() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut f32_variants = 0usize;
    let mut q4_variants = 0usize;

    // 1. Every gemm_f32 variant: 4 transpose modes x 8 epilogues = 32 sm_52 PTX JIT compiles
    for &(t_lhs, t_rhs, mode_name) in &ALL_TRANSPOSE_MODES {
        for &ep in &ALL_EPILOGUES {
            let cfg = GemmF32Config::baseline(t_lhs, t_rhs, ep, TargetArch::Sm52);
            let kernel = GemmF32Kernel::compile(&ctx, cfg)
                .unwrap_or_else(|e| panic!("sm_52 JIT failed for gemm_f32 {mode_name} {ep:?}: {e}"));
            assert!(
                kernel.ptx_source().contains(".target sm_52"),
                "expected .target sm_52 in generated PTX"
            );
            let regs = kernel.jit_stats().registers.unwrap_or(0);
            assert!(
                regs > 0,
                "expected positive register count for sm_52 gemm_f32 {mode_name} {ep:?}"
            );
            f32_variants += 1;
        }
    }

    // 2. Every gemm_q4_f32 variant:
    //    - NT & NN x all 8 epilogues (gs=32) = 16
    //    - TN & TT (transpose_lhs=true) x all 8 epilogues (gs=32) = 16
    //    - All other group sizes {2, 6, 64, 128} x {NT, NN} x None = 8
    for &(t_lhs, t_rhs, mode_name) in &ALL_TRANSPOSE_MODES {
        for &ep in &ALL_EPILOGUES {
            let cfg = GemmQ4Config {
                group_size: 32,
                transpose_lhs: t_lhs,
                transpose_rhs: t_rhs,
                epilogue: ep,
                target: TargetArch::Sm52,
                ..GemmQ4Config::default()
            };
            let kernel = GemmQ4Kernel::compile(&ctx, cfg).unwrap_or_else(|e| {
                panic!("sm_52 JIT failed for gemm_q4_f32 {mode_name} g=32 {ep:?}: {e}")
            });
            assert!(
                kernel.ptx_source().contains(".target sm_52"),
                "expected .target sm_52 in generated PTX"
            );
            let regs = kernel.jit_stats().registers.unwrap_or(0);
            assert!(
                regs > 0,
                "expected positive register count for sm_52 gemm_q4_f32 {mode_name} {ep:?}"
            );
            q4_variants += 1;
        }
    }

    for &gs in &[2u32, 6, 64, 128] {
        for &t_rhs in &[true, false] {
            let cfg = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm52);
            let kernel = GemmQ4Kernel::compile(&ctx, cfg)
                .unwrap_or_else(|e| panic!("sm_52 JIT failed for gemm_q4_f32 tr={t_rhs} g={gs}: {e}"));
            assert!(kernel.ptx_source().contains(".target sm_52"));
            assert!(kernel.jit_stats().registers.unwrap_or(0) > 0);
            q4_variants += 1;
        }
    }

    println!(
        "[METRIC] sm52_ptx_jit: gemm_f32_variants={f32_variants} gemm_q4_variants={q4_variants} total={}",
        f32_variants + q4_variants
    );
}
