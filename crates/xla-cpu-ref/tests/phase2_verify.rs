//! Comprehensive Phase 2 verification suite for `xla-ir` + `xla-cpu-ref`.
//!
//! Covers every `Op`, every `GemmEpilogue`, awkward prime/non-power-of-two shapes,
//! chained zero-copy non-contiguous views, mixed-dtype & batched GEMM with all transpose
//! combinations (including `Q4Block` with `transpose_rhs`), `Q4Block` layout/error bounds
//! and IEEE-754 magic-float-bias identity, pipeline boundary round-trips, composite
//! Transformer blocks (RMSNorm, Softmax, SwiGLU) vs direct `f64` math, and error paths.

use std::collections::HashMap;
use xla_cpu_ref::{
    allclose_f32, compare_f32, dequantize_q4_bytes, f16_to_f32, f32_to_f16, max_abs_err,
    max_rel_err, quantize_q4_bytes, read_q4_element, CpuEvaluator, CpuRefError, TensorData,
};
use xla_ir::{q4_layout, DType, GemmEpilogue, GraphBuilder, TensorMeta, Q4_SCALES_ALIGN};

/// Deterministic xorshift64* PRNG so all randomized sweeps are 100% reproducible.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform float in `[lo, hi)`.
    fn f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }

    fn vec_f32(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32_range(lo, hi)).collect()
    }

    fn vec_i8(&mut self, n: usize, lo: i8, hi: i8) -> Vec<i8> {
        let span = (i16::from(hi) - i16::from(lo) + 1) as u64;
        (0..n)
            .map(|_| (i16::from(lo) + (self.next_u64() % span) as i16) as i8)
            .collect()
    }
}

/// Direct `f64` reference batched/2D GEMM matching `Op::Gemm` semantics.
fn ref_gemm_f64(
    lhs: &[f32],
    lhs_shape: &[usize],
    rhs: &[f32],
    rhs_shape: &[usize],
    transpose_lhs: bool,
    transpose_rhs: bool,
) -> (Vec<usize>, Vec<f64>) {
    let lr = lhs_shape.len();
    let rr = rhs_shape.len();
    let (m, k_l) = if transpose_lhs {
        (lhs_shape[lr - 1], lhs_shape[lr - 2])
    } else {
        (lhs_shape[lr - 2], lhs_shape[lr - 1])
    };
    let (k_r, n) = if transpose_rhs {
        (rhs_shape[rr - 1], rhs_shape[rr - 2])
    } else {
        (rhs_shape[rr - 2], rhs_shape[rr - 1])
    };
    assert_eq!(k_l, k_r);
    let k = k_l;

    let out_batch = xla_ir::broadcast_shape(&lhs_shape[..lr - 2], &rhs_shape[..rr - 2]).unwrap();
    let mut out_shape = out_batch.clone();
    out_shape.push(m);
    out_shape.push(n);

    let batch_rank = out_batch.len();
    let num_batches: usize = out_batch.iter().product();
    let lhs_mat = lhs_shape[lr - 2] * lhs_shape[lr - 1];
    let rhs_mat = rhs_shape[rr - 2] * rhs_shape[rr - 1];

    let make_bstrides = |bs: &[usize], mat: usize| -> Vec<usize> {
        let raw = xla_ir::contiguous_strides(bs);
        let pad = batch_rank - bs.len();
        let mut s = vec![0usize; batch_rank];
        for i in 0..bs.len() {
            s[pad + i] = if bs[i] == 1 { 0 } else { raw[i] * mat };
        }
        s
    };
    let l_bstrides = make_bstrides(&lhs_shape[..lr - 2], lhs_mat);
    let r_bstrides = make_bstrides(&rhs_shape[..rr - 2], rhs_mat);

    let mut out = vec![0.0f64; num_batches * m * n];
    let mut bcoords = vec![0usize; batch_rank];
    for b in 0..num_batches {
        let l_base: usize = bcoords.iter().zip(&l_bstrides).map(|(&c, &s)| c * s).sum();
        let r_base: usize = bcoords.iter().zip(&r_bstrides).map(|(&c, &s)| c * s).sum();
        let o_base = b * m * n;
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k {
                    let a_off = if transpose_lhs { p * m + i } else { i * k + p };
                    let b_off = if transpose_rhs { j * k + p } else { p * n + j };
                    acc += f64::from(lhs[l_base + a_off]) * f64::from(rhs[r_base + b_off]);
                }
                out[o_base + i * n + j] = acc;
            }
        }
        for d in (0..batch_rank).rev() {
            bcoords[d] += 1;
            if bcoords[d] < out_batch[d] {
                break;
            }
            bcoords[d] = 0;
        }
    }
    (out_shape, out)
}

fn ref_silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn assert_f32_vs_f64(label: &str, actual: &[f32], expected_f64: &[f64], abs_tol: f32, rel_tol: f32) {
    let expected: Vec<f32> = expected_f64.iter().map(|&v| v as f32).collect();
    let stats = compare_f32(actual, &expected);
    assert!(
        !stats.has_nan_or_inf_mismatch,
        "{label}: unexpected NaN/Inf mismatch"
    );
    assert!(
        stats.max_abs_err <= abs_tol || stats.max_rel_err <= rel_tol,
        "{label}: max_abs={:.3e} (tol {abs_tol:.3e}) at idx {}, max_rel={:.3e} (tol {rel_tol:.3e}) at idx {}",
        stats.max_abs_err,
        stats.max_abs_idx,
        stats.max_rel_err,
        stats.max_rel_idx
    );
    eprintln!(
        "[verify] {label}: n={} max_abs={:.3e} max_rel={:.3e} rmse={:.3e}",
        stats.num_elements, stats.max_abs_err, stats.max_rel_err, stats.rmse
    );
}

// ============================================================================
// GATE 1a: All Elementwise Ops, All Cast Pairs, and Broadcast Where
// ============================================================================

#[test]
fn gate1_elementwise_ops_f32_f16_and_broadcasting() {
    let mut rng = Rng::new(0x1080_A001);
    let shapes = [vec![13, 17], vec![7, 19, 11], vec![3, 5, 7]];

    for shape in &shapes {
        let n: usize = shape.iter().product();
        let a_vals = rng.vec_f32(n, -4.0, 4.0);
        let b_vals = rng.vec_f32(n, -4.0, 4.0);
        // Strictly positive inputs for Recip, Log, Rsqrt
        let pos_vals = rng.vec_f32(n, 0.25, 6.0);

        let mut gb = GraphBuilder::new();
        let a = gb.input("a", shape.clone(), DType::F32).unwrap();
        let b = gb.input("b", shape.clone(), DType::F32).unwrap();
        let p = gb.input("p", shape.clone(), DType::F32).unwrap();

        let o_add = gb.add(a, b).unwrap();
        let o_mul = gb.mul(a, b).unwrap();
        let o_max = gb.max(a, b).unwrap();
        let o_neg = gb.neg(a).unwrap();
        let o_recip = gb.recip(p).unwrap();
        let o_exp = gb.exp(a).unwrap();
        let o_log = gb.log(p).unwrap();
        let o_rsqrt = gb.rsqrt(p).unwrap();
        let o_sub = gb.sub(a, b).unwrap();
        let o_div = gb.div(a, p).unwrap();

        let g = gb
            .build(vec![
                o_add, o_mul, o_max, o_neg, o_recip, o_exp, o_log, o_rsqrt, o_sub, o_div,
            ])
            .unwrap();

        let mut feeds = HashMap::new();
        feeds.insert("a".into(), TensorData::from_f32(shape.clone(), &a_vals).unwrap());
        feeds.insert("b".into(), TensorData::from_f32(shape.clone(), &b_vals).unwrap());
        feeds.insert("p".into(), TensorData::from_f32(shape.clone(), &pos_vals).unwrap());
        let outs = CpuEvaluator::eval_by_name(&g, &feeds).unwrap();

        let ref_add: Vec<f64> = a_vals.iter().zip(&b_vals).map(|(&x, &y)| f64::from(x) + f64::from(y)).collect();
        let ref_mul: Vec<f64> = a_vals.iter().zip(&b_vals).map(|(&x, &y)| f64::from(x) * f64::from(y)).collect();
        let ref_max: Vec<f64> = a_vals.iter().zip(&b_vals).map(|(&x, &y)| f64::from(x).max(f64::from(y))).collect();
        let ref_neg: Vec<f64> = a_vals.iter().map(|&x| -f64::from(x)).collect();
        let ref_recip: Vec<f64> = pos_vals.iter().map(|&x| 1.0 / f64::from(x)).collect();
        let ref_exp: Vec<f64> = a_vals.iter().map(|&x| f64::from(x).exp()).collect();
        let ref_log: Vec<f64> = pos_vals.iter().map(|&x| f64::from(x).ln()).collect();
        let ref_rsqrt: Vec<f64> = pos_vals.iter().map(|&x| 1.0 / f64::from(x).sqrt()).collect();
        let ref_sub: Vec<f64> = a_vals.iter().zip(&b_vals).map(|(&x, &y)| f64::from(x) - f64::from(y)).collect();
        let ref_div: Vec<f64> = a_vals.iter().zip(&pos_vals).map(|(&x, &y)| f64::from(x) / f64::from(y)).collect();

        assert_f32_vs_f64(&format!("Add{shape:?}"), &outs[0].to_f32_vec(), &ref_add, 1e-6, 1e-6);
        assert_f32_vs_f64(&format!("Mul{shape:?}"), &outs[1].to_f32_vec(), &ref_mul, 1e-6, 1e-6);
        assert_f32_vs_f64(&format!("Max{shape:?}"), &outs[2].to_f32_vec(), &ref_max, 0.0, 0.0);
        assert_f32_vs_f64(&format!("Neg{shape:?}"), &outs[3].to_f32_vec(), &ref_neg, 0.0, 0.0);
        assert_f32_vs_f64(&format!("Recip{shape:?}"), &outs[4].to_f32_vec(), &ref_recip, 1e-6, 1e-6);
        assert_f32_vs_f64(&format!("Exp{shape:?}"), &outs[5].to_f32_vec(), &ref_exp, 1e-5, 1e-6);
        assert_f32_vs_f64(&format!("Log{shape:?}"), &outs[6].to_f32_vec(), &ref_log, 1e-6, 1e-6);
        assert_f32_vs_f64(&format!("Rsqrt{shape:?}"), &outs[7].to_f32_vec(), &ref_rsqrt, 1e-6, 1e-6);
        assert_f32_vs_f64(&format!("Sub{shape:?}"), &outs[8].to_f32_vec(), &ref_sub, 1e-6, 1e-6);
        assert_f32_vs_f64(&format!("Div{shape:?}"), &outs[9].to_f32_vec(), &ref_div, 1e-5, 1e-6);
    }

    // F16 elementwise compute (computed in FP32, stored back in F16) + broadcast pairs
    let mut gb = GraphBuilder::new();
    let x = gb.input("x", vec![13, 1], DType::F16).unwrap();
    let y = gb.input("y", vec![1, 17], DType::F16).unwrap();
    let s = gb.add(x, y).unwrap();
    let m = gb.mul(x, y).unwrap();
    let g = gb.build(vec![s, m]).unwrap();

    let xv = rng.vec_f32(13, -2.0, 2.0);
    let yv = rng.vec_f32(17, -2.0, 2.0);
    let xt = TensorData::from_f32_as_f16(vec![13, 1], &xv).unwrap();
    let yt = TensorData::from_f32_as_f16(vec![1, 17], &yv).unwrap();
    let x_f16 = xt.to_f32_vec();
    let y_f16 = yt.to_f32_vec();
    let mut feeds = HashMap::new();
    feeds.insert("x".into(), xt);
    feeds.insert("y".into(), yt);
    let outs = CpuEvaluator::eval_by_name(&g, &feeds).unwrap();
    assert_eq!(outs[0].dtype(), DType::F16);
    assert_eq!(outs[0].shape(), &[13, 17]);
    let mut exp_s = Vec::with_capacity(13 * 17);
    let mut exp_m = Vec::with_capacity(13 * 17);
    for &a in &x_f16 {
        for &b in &y_f16 {
            exp_s.push(f16_to_f32(f32_to_f16(a + b)));
            exp_m.push(f16_to_f32(f32_to_f16(a * b)));
        }
    }
    assert_eq!(outs[0].to_f32_vec(), exp_s);
    assert_eq!(outs[1].to_f32_vec(), exp_m);

    // NaN propagation in Max
    let mut gb = GraphBuilder::new();
    let a = gb.input("a", vec![3], DType::F32).unwrap();
    let b = gb.input("b", vec![3], DType::F32).unwrap();
    let o = gb.max(a, b).unwrap();
    let g = gb.build(vec![o]).unwrap();
    let mut feeds = HashMap::new();
    feeds.insert("a".into(), TensorData::from_f32(vec![3], &[f32::NAN, 2.0, -5.0]).unwrap());
    feeds.insert("b".into(), TensorData::from_f32(vec![3], &[1.0, f32::NAN, -2.0]).unwrap());
    let out = CpuEvaluator::eval_by_name(&g, &feeds).unwrap()[0].to_f32_vec();
    assert!(out[0].is_nan());
    assert!(out[1].is_nan());
    assert_eq!(out[2], -2.0);
}

#[test]
fn gate1_cast_all_valid_dtype_pairs_and_where_broadcast() {
    let mut rng = Rng::new(0x1080_A002);
    let shape = vec![13, 17]; // 221 elements (prime x prime)
    let n = 13 * 17;
    let base_vals = rng.vec_f32(n, -12.0, 12.0);

    let dtypes = [
        DType::F32,
        DType::F16,
        DType::I8,
        DType::q4(32).unwrap(),
        DType::q4(64).unwrap(),
    ];

    // Exhaustively test every (src_dtype, dst_dtype) pair among all 5 dtypes (25 pairs)
    for &src_dt in &dtypes {
        let src_tensor = TensorData::from_f32_as_dtype(shape.clone(), &base_vals, src_dt).unwrap();
        let src_f32 = src_tensor.to_f32_vec();

        for &dst_dt in &dtypes {
            let mut gb = GraphBuilder::new();
            let inp = gb.input("x", shape.clone(), src_dt).unwrap();
            let c = gb.cast(inp, dst_dt).unwrap();
            let g = gb.build(vec![c]).unwrap();

            let mut feeds = HashMap::new();
            feeds.insert("x".into(), src_tensor.clone());
            let out = CpuEvaluator::eval_by_name(&g, &feeds).unwrap().pop().unwrap();
            assert_eq!(out.dtype(), dst_dt);
            assert_eq!(out.shape(), shape.as_slice());

            let expected =
                TensorData::from_f32_as_dtype(shape.clone(), &src_f32, dst_dt).unwrap();
            assert_eq!(
                out.as_bytes(),
                expected.as_bytes(),
                "Cast {src_dt} -> {dst_dt} byte mismatch"
            );
        }
    }

    // Where with 3-way broadcasting across cond dtypes (I8, F16, F32) and branch dtypes (F32, F16, I8)
    let cond_dtypes = [DType::I8, DType::F16, DType::F32];
    let branch_dtypes = [DType::F32, DType::F16, DType::I8];

    for &cdt in &cond_dtypes {
        for &bdt in &branch_dtypes {
            let mut gb = GraphBuilder::new();
            let cond = gb.input("cond", vec![7, 1, 1], cdt).unwrap();
            let on_true = gb.input("on_true", vec![1, 5, 1], bdt).unwrap();
            let on_false = gb.input("on_false", vec![1, 1, 11], bdt).unwrap();
            let w = gb.where_op(cond, on_true, on_false).unwrap();
            let g = gb.build(vec![w]).unwrap();
            assert_eq!(g.meta(w).shape, vec![7, 5, 11]);
            assert_eq!(g.meta(w).dtype, bdt);

            let c_raw = [0.0f32, 1.0, -2.0, 0.0, 3.0, 0.0, -1.0];
            let t_raw = [-5.0f32, 2.0, 7.0, -1.0, 4.0];
            let f_raw: Vec<f32> = (0..11).map(|i| (i as f32) - 5.0).collect();

            let ct = TensorData::from_f32_as_dtype(vec![7, 1, 1], &c_raw, cdt).unwrap();
            let tt = TensorData::from_f32_as_dtype(vec![1, 5, 1], &t_raw, bdt).unwrap();
            let ft = TensorData::from_f32_as_dtype(vec![1, 1, 11], &f_raw, bdt).unwrap();
            let cv = ct.to_f32_vec();
            let tv = tt.to_f32_vec();
            let fv = ft.to_f32_vec();

            let mut feeds = HashMap::new();
            feeds.insert("cond".into(), ct);
            feeds.insert("on_true".into(), tt);
            feeds.insert("on_false".into(), ft);
            let out = CpuEvaluator::eval_by_name(&g, &feeds).unwrap()[0].to_f32_vec();

            let mut expected = Vec::with_capacity(7 * 5 * 11);
            for &c_val in &cv {
                for &t_val in &tv {
                    for &f_val in &fv {
                        expected.push(if c_val != 0.0 { t_val } else { f_val });
                    }
                }
            }
            assert_eq!(out, expected, "Where mismatch for cond={cdt}, branch={bdt}");
        }
    }
}

// ============================================================================
// GATE 1b: Reductions (Sum, MaxReduce) — Contiguous & Non-Contiguous vs f64
// ============================================================================

#[test]
fn gate1_reductions_contiguous_and_strided_vs_f64() {
    let mut rng = Rng::new(0x1080_B001);
    let base_shape = [9usize, 13, 15];
    let n_base: usize = base_shape.iter().product();
    // Mix negative and positive values; also test all-negative separately for MaxReduce
    let base_vals = rng.vec_f32(n_base, -5.0, 5.0);

    // Non-contiguous view: Slice [(1,8), (2,13), (3,12)] -> [7, 11, 9], Permute [2, 0, 1] -> [9, 7, 11]
    let base_t = TensorData::from_f32(base_shape.to_vec(), &base_vals).unwrap();
    let dense_view = base_t
        .slice(&[(1, 8), (2, 13), (3, 12)])
        .unwrap()
        .permute(&[2, 0, 1])
        .unwrap();
    let view_shape = [9usize, 7, 11];
    assert_eq!(dense_view.shape(), &view_shape);
    assert!(!dense_view.meta().is_contiguous());
    let view_flat = dense_view.to_f32_vec();

    let axis_cases: &[&[usize]] = &[
        &[0],
        &[1],
        &[2],
        &[0, 2],
        &[2, 0], // unsorted multi-axis
        &[1, 2],
        &[0, 1, 2], // all axes
    ];

    for &strided in &[false, true] {
        for &axes in axis_cases {
            for &keep_dims in &[false, true] {
                let mut gb = GraphBuilder::new();
                let inp = if strided {
                    let raw = gb.input("x", base_shape.to_vec(), DType::F32).unwrap();
                    let sl = gb.slice(raw, vec![(1, 8), (2, 13), (3, 12)]).unwrap();
                    gb.permute(sl, vec![2, 0, 1]).unwrap()
                } else {
                    gb.input("x", view_shape.to_vec(), DType::F32).unwrap()
                };
                let s = gb.sum(inp, axes.to_vec(), keep_dims).unwrap();
                let m = gb.max_reduce(inp, axes.to_vec(), keep_dims).unwrap();
                let g = gb.build(vec![s, m]).unwrap();

                let mut feeds = HashMap::new();
                if strided {
                    feeds.insert("x".into(), base_t.clone());
                } else {
                    feeds.insert(
                        "x".into(),
                        TensorData::from_f32(view_shape.to_vec(), &view_flat).unwrap(),
                    );
                }
                let outs = CpuEvaluator::eval_by_name(&g, &feeds).unwrap();

                // Direct f64 reference
                let mut reduced = [false; 3];
                for &ax in axes {
                    reduced[ax] = true;
                }
                let mut exp_shape = Vec::new();
                for (d, &sz) in view_shape.iter().enumerate() {
                    if reduced[d] {
                        if keep_dims {
                            exp_shape.push(1);
                        }
                    } else {
                        exp_shape.push(sz);
                    }
                }
                assert_eq!(outs[0].shape(), exp_shape.as_slice());
                assert_eq!(outs[1].shape(), exp_shape.as_slice());

                let out_strides = xla_ir::contiguous_strides(&exp_shape);
                let out_numel: usize = exp_shape.iter().product();
                let mut ref_sum = vec![0.0f64; out_numel];
                let mut ref_max = vec![f64::NEG_INFINITY; out_numel];

                for i in 0..view_shape[0] {
                    for j in 0..view_shape[1] {
                        for k in 0..view_shape[2] {
                            let coords = [i, j, k];
                            let v = f64::from(
                                view_flat[(i * view_shape[1] + j) * view_shape[2] + k],
                            );
                            let mut oi = 0usize;
                            let mut od = 0usize;
                            for d in 0..3 {
                                if reduced[d] {
                                    if keep_dims {
                                        od += 1;
                                    }
                                } else {
                                    oi += coords[d] * out_strides[od];
                                    od += 1;
                                }
                            }
                            ref_sum[oi] += v;
                            if v > ref_max[oi] {
                                ref_max[oi] = v;
                            }
                        }
                    }
                }

                let tag = format!("strided={strided},axes={axes:?},keep={keep_dims}");
                assert_f32_vs_f64(&format!("Sum({tag})"), &outs[0].to_f32_vec(), &ref_sum, 1e-4, 1e-5);
                assert_f32_vs_f64(&format!("MaxReduce({tag})"), &outs[1].to_f32_vec(), &ref_max, 0.0, 0.0);
            }
        }
    }

    // All-negative MaxReduce + NaN propagation
    let mut gb = GraphBuilder::new();
    let x = gb.input("x", vec![3, 5], DType::F32).unwrap();
    let m = gb.max_reduce(x, vec![1], false).unwrap();
    let g = gb.build(vec![m]).unwrap();
    let mut feeds = HashMap::new();
    feeds.insert(
        "x".into(),
        TensorData::from_f32(
            vec![3, 5],
            &[
                -10.0, -3.5, -7.0, -4.0, -9.0, // max = -3.5
                -100.0, -200.0, -50.0, -75.0, -60.0, // max = -50.0
                -1.0, f32::NAN, -2.0, -3.0, -4.0, // max = NaN
            ],
        )
        .unwrap(),
    );
    let out = CpuEvaluator::eval_by_name(&g, &feeds).unwrap()[0].to_f32_vec();
    assert_eq!(out[0], -3.5);
    assert_eq!(out[1], -50.0);
    assert!(out[2].is_nan());
}

// ============================================================================
// GATE 1c: Zero-Copy Views & Chained Non-Contiguous Views into Add/Sum/Gemm
// ============================================================================

#[test]
fn gate1_zero_copy_chained_views_into_add_sum_gemm() {
    let mut rng = Rng::new(0x1080_C001);
    // Input x: [5, 9, 7]
    // Slice [(1, 2), (2, 7), (1, 5)] -> [1, 5, 4]
    // Permute [0, 2, 1] -> [1, 4, 5]
    // Broadcast [3, 4, 5] -> non-contiguous, offset != 0, stride-0 batch dim
    let x_vals = rng.vec_f32(5 * 9 * 7, -3.0, 3.0);
    let y_vals = rng.vec_f32(3 * 4 * 5, -2.0, 2.0);
    let w_vals = rng.vec_f32(3 * 5 * 7, -2.0, 2.0);

    let mut gb = GraphBuilder::new();
    let x = gb.input("x", vec![5, 9, 7], DType::F32).unwrap();
    let y = gb.input("y", vec![3, 4, 5], DType::F32).unwrap();
    let w = gb.input("w", vec![3, 5, 7], DType::F32).unwrap();

    let sl = gb.slice(x, vec![(1, 2), (2, 7), (1, 5)]).unwrap();
    let pm = gb.permute(sl, vec![0, 2, 1]).unwrap();
    let bc = gb.broadcast(pm, vec![3, 4, 5]).unwrap();
    let rs = gb.reshape(y, vec![12, 5]).unwrap();

    let added = gb.add(bc, y).unwrap();
    let summed = gb.sum(bc, vec![0, 2], false).unwrap();
    let gemmed = gb.matmul(bc, w).unwrap();

    // Also test Q4Block zero-copy reshape
    let q4_in = gb
        .parameter("q4_in", vec![7, 11], DType::q4(32).unwrap(), false)
        .unwrap();
    let q4_rs = gb.reshape(q4_in, vec![1, 77]).unwrap();

    let g = gb
        .build(vec![added, summed, gemmed, rs, q4_rs])
        .unwrap();

    let xt = TensorData::from_f32(vec![5, 9, 7], &x_vals).unwrap();
    let yt = TensorData::from_f32(vec![3, 4, 5], &y_vals).unwrap();
    let wt = TensorData::from_f32(vec![3, 5, 7], &w_vals).unwrap();
    let q4_raw = rng.vec_f32(77, -3.0, 3.0);
    let q4t = TensorData::quantize_q4(vec![7, 11], &q4_raw, 32).unwrap();

    let mut feeds = HashMap::new();
    feeds.insert("x".into(), xt.clone());
    feeds.insert("y".into(), yt.clone());
    feeds.insert("w".into(), wt.clone());
    feeds.insert("q4_in".into(), q4t.clone());

    let all = CpuEvaluator::eval_all_by_name(&g, &feeds).unwrap();

    // Verify genuine zero-copy backing buffer sharing for every view node
    assert!(all[&x].shares_storage(&all[&sl]), "Slice must be zero-copy");
    assert!(all[&x].shares_storage(&all[&pm]), "Permute must be zero-copy");
    assert!(all[&x].shares_storage(&all[&bc]), "Broadcast must be zero-copy");
    assert!(all[&y].shares_storage(&all[&rs]), "Reshape must be zero-copy");
    assert!(
        all[&q4_in].shares_storage(&all[&q4_rs]),
        "Q4Block Reshape must be zero-copy"
    );
    assert_eq!(all[&q4_in].to_f32_vec(), all[&q4_rs].to_f32_vec());

    // Materialize dense reference manually from x_vals
    let mut dense_bc = Vec::with_capacity(3 * 4 * 5);
    for _b in 0..3 {
        for j in 0..4 {
            for k in 0..5 {
                // In sliced [1, 5, 4] before permute [0, 2, 1]: index (0, k, j)
                // In original [5, 9, 7]: index (1 + 0, 2 + k, 1 + j)
                let orig_idx = (9 + (2 + k)) * 7 + (1 + j);
                dense_bc.push(x_vals[orig_idx]);
            }
        }
    }
    assert_eq!(all[&bc].to_f32_vec(), dense_bc);

    // Check Add against dense reference
    let ref_add: Vec<f64> = dense_bc
        .iter()
        .zip(&y_vals)
        .map(|(&a, &b)| f64::from(a) + f64::from(b))
        .collect();
    assert_f32_vs_f64("ChainedView->Add", &all[&added].to_f32_vec(), &ref_add, 1e-6, 1e-6);

    // Check Sum over axes [0, 2] -> shape [4]
    let mut ref_sum = vec![0.0f64; 4];
    for b in 0..3 {
        for j in 0..4 {
            for k in 0..5 {
                ref_sum[j] += f64::from(dense_bc[(b * 4 + j) * 5 + k]);
            }
        }
    }
    assert_f32_vs_f64("ChainedView->Sum", &all[&summed].to_f32_vec(), &ref_sum, 1e-5, 1e-5);

    // Check Gemm against f64 GEMM on materialized dense_bc
    let (g_shape, ref_gemm) = ref_gemm_f64(&dense_bc, &[3, 4, 5], &w_vals, &[3, 5, 7], false, false);
    assert_eq!(all[&gemmed].shape(), g_shape.as_slice());
    assert_f32_vs_f64("ChainedView->Gemm", &all[&gemmed].to_f32_vec(), &ref_gemm, 1e-5, 1e-5);
}

// ============================================================================
// GATE 1d: GEMM Exhaustive Sweep (2D, 3D/4D Batched, 4 Transposes, Mixed DTypes,
//          Q4Block transpose_rhs, and All 7 GemmEpilogue Variants)
// ============================================================================

#[test]
fn gate1_gemm_transposes_batched_mixed_dtypes_and_q4_transpose_rhs() {
    let mut rng = Rng::new(0x1080_D001);

    // 1. All 4 (transpose_lhs, transpose_rhs) combos on awkward 2D and broadcast-batched 4D shapes
    type GemmShapeCase = (Vec<usize>, Vec<usize>, usize, usize, usize);
    let shape_cases: &[GemmShapeCase] = &[
        // (lhs_batch, rhs_batch, M, K, N)
        (vec![], vec![], 13, 37, 19),
        (vec![], vec![], 1, 65, 3),
        (vec![], vec![], 17, 1, 11),
        (vec![2, 1], vec![1, 3], 7, 13, 11),
        (vec![2, 3], vec![], 5, 7, 11), // 4D x 2D broadcast
    ];

    for (lb, rb, m, k, n) in shape_cases {
        for &tl in &[false, true] {
            for &tr in &[false, true] {
                let mut l_shape = lb.clone();
                if tl {
                    l_shape.extend_from_slice(&[*k, *m]);
                } else {
                    l_shape.extend_from_slice(&[*m, *k]);
                }
                let mut r_shape = rb.clone();
                if tr {
                    r_shape.extend_from_slice(&[*n, *k]);
                } else {
                    r_shape.extend_from_slice(&[*k, *n]);
                }

                let l_vals = rng.vec_f32(l_shape.iter().product(), -1.5, 1.5);
                let r_vals = rng.vec_f32(r_shape.iter().product(), -1.5, 1.5);

                let mut gb = GraphBuilder::new();
                let a = gb.input("a", l_shape.clone(), DType::F32).unwrap();
                let b = gb.input("b", r_shape.clone(), DType::F32).unwrap();
                let out = gb.gemm(a, b, tl, tr, GemmEpilogue::None).unwrap();
                let g = gb.build(vec![out]).unwrap();

                let mut feeds = HashMap::new();
                feeds.insert("a".into(), TensorData::from_f32(l_shape.clone(), &l_vals).unwrap());
                feeds.insert("b".into(), TensorData::from_f32(r_shape.clone(), &r_vals).unwrap());
                let res = CpuEvaluator::eval_by_name(&g, &feeds).unwrap().pop().unwrap();

                let (exp_shape, exp_f64) =
                    ref_gemm_f64(&l_vals, &l_shape, &r_vals, &r_shape, tl, tr);
                assert_eq!(res.shape(), exp_shape.as_slice());
                assert_f32_vs_f64(
                    &format!("Gemm(M={m},K={k},N={n},tl={tl},tr={tr},lb={lb:?},rb={rb:?})"),
                    &res.to_f32_vec(),
                    &exp_f64,
                    1e-4,
                    1e-5,
                );
            }
        }
    }

    // 2. Mixed dtypes including Q4Block with transpose_rhs = true AND false
    let mixed_pairs: &[(DType, DType, bool, bool)] = &[
        (DType::F32, DType::F32, false, false),
        (DType::F32, DType::F16, false, false),
        (DType::F16, DType::F16, false, true),
        (DType::F32, DType::I8, false, false),
        (DType::F32, DType::q4(32).unwrap(), false, true),  // Canonical Linear y = x @ W_q4^T
        (DType::F32, DType::q4(32).unwrap(), false, false), // Untransposed Q4 rhs
        (DType::F16, DType::q4(64).unwrap(), false, true),  // F16 act x Q4_g64 weight^T
        (DType::F16, DType::q4(32).unwrap(), true, true),   // Both transposed with Q4 rhs
        (DType::q4(32).unwrap(), DType::F32, true, false),  // Q4 lhs transposed
    ];

    let (m, k, n) = (13usize, 37, 19);
    for &(ldt, rdt, tl, tr) in mixed_pairs {
        let l_shape = if tl { vec![2, k, m] } else { vec![2, m, k] };
        let r_shape = if tr { vec![1, n, k] } else { vec![1, k, n] };
        let l_raw = rng.vec_f32(l_shape.iter().product(), -3.0, 3.0);
        let r_raw = rng.vec_f32(r_shape.iter().product(), -3.0, 3.0);

        let lt = TensorData::from_f32_as_dtype(l_shape.clone(), &l_raw, ldt).unwrap();
        let rt = TensorData::from_f32_as_dtype(r_shape.clone(), &r_raw, rdt).unwrap();
        // Exact dequantized/stored operands fed to f64 reference
        let l_deq = lt.to_f32_vec();
        let r_deq = rt.to_f32_vec();

        let mut gb = GraphBuilder::new();
        let a = gb.input("a", l_shape.clone(), ldt).unwrap();
        let b = gb.parameter("b", r_shape.clone(), rdt, false).unwrap();
        let out = gb.gemm(a, b, tl, tr, GemmEpilogue::None).unwrap();
        let g = gb.build(vec![out]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert("a".into(), lt);
        feeds.insert("b".into(), rt);
        let res = CpuEvaluator::eval_by_name(&g, &feeds).unwrap().pop().unwrap();
        assert_eq!(res.dtype(), DType::F32);

        let (exp_shape, exp_f64) = ref_gemm_f64(&l_deq, &l_shape, &r_deq, &r_shape, tl, tr);
        assert_eq!(res.shape(), exp_shape.as_slice());
        assert_f32_vs_f64(
            &format!("MixedGemm({ldt}x{rdt},tl={tl},tr={tr})"),
            &res.to_f32_vec(),
            &exp_f64,
            1e-4,
            1e-5,
        );
    }
}

#[test]
fn gate1_gemm_all_seven_epilogues_vs_f64() {
    let mut rng = Rng::new(0x1080_D002);
    let (m, k, n) = (13usize, 37, 19);
    let a_vals = rng.vec_f32(m * k, -1.0, 1.0);
    let w_vals = rng.vec_f32(n * k, -1.0, 1.0);
    let bias_vals = rng.vec_f32(n, -0.5, 0.5);
    let bias_f16_vals = rng.vec_f32(n, -0.5, 0.5);
    let i8_scale = 0.05f32;

    let mut gb = GraphBuilder::new();
    let a = gb.input("a", vec![m, k], DType::F32).unwrap();
    let w = gb
        .parameter("w", vec![n, k], DType::q4(32).unwrap(), false)
        .unwrap();
    let bias = gb.parameter("bias", vec![n], DType::F32, true).unwrap();
    let bias_f16 = gb.parameter("bias_f16", vec![n], DType::F16, true).unwrap();

    // All 7 GemmEpilogue variants
    let e_none = gb.gemm(a, w, false, true, GemmEpilogue::None).unwrap();
    let e_bias = gb
        .gemm(a, w, false, true, GemmEpilogue::Bias { bias })
        .unwrap();
    let e_bias_f16 = gb
        .gemm(a, w, false, true, GemmEpilogue::Bias { bias: bias_f16 })
        .unwrap();
    let e_silu = gb.gemm(a, w, false, true, GemmEpilogue::SiLU).unwrap();
    let e_bias_silu = gb
        .gemm(a, w, false, true, GemmEpilogue::BiasSiLU { bias })
        .unwrap();
    let e_cast_f16 = gb
        .gemm(a, w, false, true, GemmEpilogue::Cast { to: DType::F16 })
        .unwrap();
    let e_cast_q4 = gb
        .gemm(
            a,
            w,
            false,
            true,
            GemmEpilogue::Cast {
                to: DType::q4(32).unwrap(),
            },
        )
        .unwrap();
    let e_bcast_f16 = gb
        .gemm(
            a,
            w,
            false,
            true,
            GemmEpilogue::BiasCast {
                bias,
                to: DType::F16,
            },
        )
        .unwrap();
    let e_bcast_i8 = gb
        .gemm(
            a,
            w,
            false,
            true,
            GemmEpilogue::BiasCast {
                bias,
                to: DType::I8,
            },
        )
        .unwrap();
    let e_bexp_i8 = gb
        .gemm(
            a,
            w,
            false,
            true,
            GemmEpilogue::BoundaryExport {
                compress_to: DType::I8,
                scale: i8_scale,
            },
        )
        .unwrap();
    let e_bexp_q4 = gb
        .gemm(
            a,
            w,
            false,
            true,
            GemmEpilogue::BoundaryExport {
                compress_to: DType::q4(32).unwrap(),
                scale: 1.0,
            },
        )
        .unwrap();

    let g = gb
        .build(vec![
            e_none,
            e_bias,
            e_bias_f16,
            e_silu,
            e_bias_silu,
            e_cast_f16,
            e_cast_q4,
            e_bcast_f16,
            e_bcast_i8,
            e_bexp_i8,
            e_bexp_q4,
        ])
        .unwrap();

    let wt = TensorData::quantize_q4(vec![n, k], &w_vals, 32).unwrap();
    let w_deq = wt.to_f32_vec();
    let bf16_t = TensorData::from_f32_as_f16(vec![n], &bias_f16_vals).unwrap();
    let bf16_deq = bf16_t.to_f32_vec();

    let mut feeds = HashMap::new();
    feeds.insert("a".into(), TensorData::from_f32(vec![m, k], &a_vals).unwrap());
    feeds.insert("w".into(), wt);
    feeds.insert("bias".into(), TensorData::from_f32(vec![n], &bias_vals).unwrap());
    feeds.insert("bias_f16".into(), bf16_t);

    let outs = CpuEvaluator::eval_by_name(&g, &feeds).unwrap();
    let (_, raw_f64) = ref_gemm_f64(&a_vals, &[m, k], &w_deq, &[n, k], false, true);

    let bias_f64: Vec<f64> = raw_f64
        .iter()
        .enumerate()
        .map(|(idx, &v)| v + f64::from(bias_vals[idx % n]))
        .collect();
    let bias_f16_ref: Vec<f64> = raw_f64
        .iter()
        .enumerate()
        .map(|(idx, &v)| v + f64::from(bf16_deq[idx % n]))
        .collect();
    let silu_f64: Vec<f64> = raw_f64.iter().map(|&v| ref_silu_f64(v)).collect();
    let bias_silu_f64: Vec<f64> = bias_f64.iter().map(|&v| ref_silu_f64(v)).collect();

    assert_f32_vs_f64("Epilogue::None", &outs[0].to_f32_vec(), &raw_f64, 1e-5, 1e-5);
    assert_f32_vs_f64("Epilogue::Bias", &outs[1].to_f32_vec(), &bias_f64, 1e-5, 1e-5);
    assert_f32_vs_f64("Epilogue::Bias(F16)", &outs[2].to_f32_vec(), &bias_f16_ref, 1e-5, 1e-5);
    assert_f32_vs_f64("Epilogue::SiLU", &outs[3].to_f32_vec(), &silu_f64, 1e-5, 1e-5);
    assert_f32_vs_f64("Epilogue::BiasSiLU", &outs[4].to_f32_vec(), &bias_silu_f64, 1e-5, 1e-5);

    // Cast(F16) & BiasCast(F16): check against f16-rounded raw/bias
    assert_eq!(outs[5].dtype(), DType::F16);
    assert_f32_vs_f64("Epilogue::Cast(F16)", &outs[5].to_f32_vec(), &raw_f64, 2e-3, 1e-3);
    assert_eq!(outs[6].dtype(), DType::q4(32).unwrap());
    let raw_f32: Vec<f32> = raw_f64.iter().map(|&v| v as f32).collect();
    let max_raw = raw_f32.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(max_abs_err(&outs[6].to_f32_vec(), &raw_f32) <= (max_raw / 7.0) * 0.5 + 1e-4);

    assert_eq!(outs[7].dtype(), DType::F16);
    assert_f32_vs_f64("Epilogue::BiasCast(F16)", &outs[7].to_f32_vec(), &bias_f64, 2e-3, 1e-3);

    assert_eq!(outs[8].dtype(), DType::I8);
    let exp_bcast_i8: Vec<f32> = bias_f64
        .iter()
        .map(|&v| (v as f32).round().clamp(-128.0, 127.0))
        .collect();
    assert_eq!(outs[8].to_f32_vec(), exp_bcast_i8);

    // BoundaryExport(I8) dequantized by scale
    assert_eq!(outs[9].dtype(), DType::I8);
    let exp_bexp_i8: Vec<f32> = outs[9].to_f32_vec().into_iter().map(|q| q * i8_scale).collect();
    let i8_err = max_abs_err(&exp_bexp_i8, &raw_f32);
    assert!(
        i8_err <= 0.5 * i8_scale + 1e-5,
        "BoundaryExport(I8) error {i8_err} exceeds 0.5*scale"
    );

    // BoundaryExport(Q4) matches Cast(Q4)
    assert_eq!(outs[10].dtype(), DType::q4(32).unwrap());
    assert_eq!(outs[10].as_bytes(), outs[6].as_bytes());
}

// ============================================================================
// GATE 1e: Pipeline Boundary Export -> Import Round-Trips
// ============================================================================

#[test]
fn gate1_boundary_export_import_roundtrips() {
    let mut rng = Rng::new(0x1080_E001);
    let shape = vec![7, 19, 11];
    let n: usize = shape.iter().product();

    // 1. F16 roundtrip (F32 -> F16 -> F32 and F32 -> F16 -> F16)
    let x_f16_vals = rng.vec_f32(n, -10.0, 10.0);
    {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", shape.clone(), DType::F32).unwrap();
        let exp = gb.boundary_export(x, DType::F16, 1.0).unwrap();
        let imp_f32 = gb.boundary_import(exp, DType::F16, DType::F32, 1.0).unwrap();
        let imp_f16 = gb.boundary_import(exp, DType::F16, DType::F16, 1.0).unwrap();
        let g = gb.build(vec![imp_f32, imp_f16]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert("x".into(), TensorData::from_f32(shape.clone(), &x_f16_vals).unwrap());
        let outs = CpuEvaluator::eval_by_name(&g, &feeds).unwrap();
        let expected: Vec<f32> = x_f16_vals.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect();
        assert_eq!(outs[0].to_f32_vec(), expected);
        assert_eq!(outs[1].to_f32_vec(), expected);
        assert!(max_rel_err(&outs[0].to_f32_vec(), &x_f16_vals) < 1e-3);
    }

    // 2. I8 roundtrip with non-unit scales: 1.0/127.0, 0.05, 0.125, 2.5 (including clamping check)
    for &scale in &[1.0f32 / 127.0, 0.05, 0.125, 2.5] {
        // Keep values within [-126*scale, 126*scale] for exact bound test
        let limit = 126.0 * scale;
        let vals = rng.vec_f32(n, -limit, limit);

        let mut gb = GraphBuilder::new();
        let x = gb.input("x", shape.clone(), DType::F32).unwrap();
        let exp = gb.boundary_export(x, DType::I8, scale).unwrap();
        let imp = gb.boundary_import(exp, DType::I8, DType::F32, scale).unwrap();
        let g = gb.build(vec![exp, imp]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert("x".into(), TensorData::from_f32(shape.clone(), &vals).unwrap());
        let outs = CpuEvaluator::eval_by_name(&g, &feeds).unwrap();
        assert_eq!(outs[0].dtype(), DType::I8);
        assert_eq!(outs[1].dtype(), DType::F32);
        let err = max_abs_err(&outs[1].to_f32_vec(), &vals);
        assert!(
            err <= 0.5 * scale + 1e-5,
            "I8 boundary roundtrip scale={scale}: max_abs_err={err} > 0.5*scale"
        );
        eprintln!("[verify] BoundaryI8(scale={scale:.5}): max_abs={err:.3e} (bound {:.3e})", 0.5 * scale);
    }

    // 3. Q4Block { group_size: 32 } and { group_size: 64 } roundtrips
    for &gs in &[32usize, 64] {
        let vals = rng.vec_f32(n, -5.0, 5.0);
        let q4_dt = DType::q4(gs).unwrap();
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", shape.clone(), DType::F32).unwrap();
        let exp = gb.boundary_export(x, q4_dt, 1.0).unwrap();
        let imp_f32 = gb.boundary_import(exp, q4_dt, DType::F32, 1.0).unwrap();
        let imp_f16 = gb.boundary_import(exp, q4_dt, DType::F16, 1.0).unwrap();
        let g = gb.build(vec![exp, imp_f32, imp_f16]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert("x".into(), TensorData::from_f32(shape.clone(), &vals).unwrap());
        let outs = CpuEvaluator::eval_by_name(&g, &feeds).unwrap();
        assert_eq!(outs[0].dtype(), q4_dt);
        let deq = outs[1].to_f32_vec();
        // Verify per-block bound: |deq[i] - vals[i]| <= 0.5 * block_scale + 1e-5
        for chunk_idx in 0..n.div_ceil(gs) {
            let start = chunk_idx * gs;
            let end = (start + gs).min(n);
            let max_abs = vals[start..end].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let scale = max_abs / 7.0;
            let blk_err = max_abs_err(&deq[start..end], &vals[start..end]);
            assert!(
                blk_err <= 0.5 * scale + 1e-5,
                "BoundaryQ4(gs={gs}) block {chunk_idx}: err={blk_err} > 0.5*scale={}",
                0.5 * scale
            );
        }
        assert!(allclose_f32(&outs[2].to_f32_vec(), &deq, 1e-3, 1e-3));
    }
}

// ============================================================================
// GATE 2: Q4Block Edge Lengths, Alignment, Error Bounds, Zero Preservation,
//         Magic-Float-Bias Identity & Deterministic Property Sweep
// ============================================================================

#[test]
fn gate2_q4_edge_lengths_bounds_zeros_and_magic_float_bias() {
    // 1. Exact IEEE-754 magic-float-bias identity for ALL 16 nibble values q in 0..=15
    for q in 0u32..=15 {
        let magic = f32::from_bits(0x4B00_0000 | q) - 8_388_616.0;
        let exact = (q as f32) - 8.0;
        assert_eq!(
            magic.to_bits(),
            exact.to_bits(),
            "IEEE-754 magic-float-bias mismatch for q={q}: magic={magic} vs exact={exact}"
        );
    }

    // 2. Edge lengths x group sizes sweep
    let lengths = [1usize, 2, 3, 15, 16, 17, 31, 32, 33, 65, 221];
    let group_sizes = [2usize, 16, 32, 64, 128];
    let mut rng = Rng::new(0x1080_F001);

    for &gs in &group_sizes {
        for &len in &lengths {
            let mut vals = rng.vec_f32(len, -8.0, 8.0);
            // Force exact zeros (both +0.0 and -0.0) at deterministic positions
            vals[0] = 0.0;
            if len > 1 {
                vals[len - 1] = -0.0;
            }
            if len > 7 {
                vals[len / 2] = 0.0;
            }

            let layout = q4_layout(len, gs).unwrap();
            assert_eq!(layout.scales_offset % Q4_SCALES_ALIGN, 0);

            let bytes = quantize_q4_bytes(&vals, gs).unwrap();
            assert_eq!(bytes.len(), layout.total_bytes);

            let deq = dequantize_q4_bytes(&bytes, len, gs).unwrap();
            assert_eq!(deq.len(), len);

            // Exact zero preservation
            assert_eq!(deq[0], 0.0);
            if len > 1 {
                assert_eq!(deq[len - 1], 0.0);
            }
            if len > 7 {
                assert_eq!(deq[len / 2], 0.0);
            }

            // Element-by-element verification:
            // (a) read_q4_element == dequantize_q4_bytes
            // (b) magic-float-bias dequant == dequantize_q4_bytes bit-for-bit
            // (c) quantization error <= 0.5 * block_scale + 1e-6
            for b in 0..layout.num_blocks {
                let scale_off = layout.scales_offset + b * 4;
                let scale =
                    f32::from_le_bytes(bytes[scale_off..scale_off + 4].try_into().unwrap());
                let start = b * gs;
                let end = (start + gs).min(len);
                for (i, &orig) in vals.iter().enumerate().take(end).skip(start) {
                    assert_eq!(read_q4_element(&bytes, layout, i), deq[i]);

                    let byte = bytes[i / 2];
                    let q = u32::from(if i % 2 == 0 {
                        byte & 0x0F
                    } else {
                        (byte >> 4) & 0x0F
                    });
                    let magic_val = (f32::from_bits(0x4B00_0000 | q) - 8_388_616.0) * scale;
                    assert_eq!(magic_val.to_bits(), deq[i].to_bits());

                    let err = (deq[i] - orig).abs();
                    assert!(
                        err <= scale * 0.5 + 1e-6,
                        "Q4 bound violated: len={len}, gs={gs}, idx={i}, orig={orig}, deq={}, scale={scale}, err={err}",
                        deq[i]
                    );
                }
            }
        }
    }

    // 3. Randomized property sweep (50 trials with varied scales, all-zero blocks, negative-only)
    for trial in 0..50 {
        let gs = group_sizes[(rng.next_u64() as usize) % group_sizes.len()];
        let len = 1 + ((rng.next_u64() as usize) % 300);
        let mag = 10.0f32.powf(rng.f32_range(-3.0, 3.0));
        let mut vals = rng.vec_f32(len, -mag, mag);
        if trial % 5 == 0 {
            // Make entire first block zero
            for v in vals.iter_mut().take(gs.min(len)) {
                *v = 0.0;
            }
        }
        let layout = q4_layout(len, gs).unwrap();
        let bytes = quantize_q4_bytes(&vals, gs).unwrap();
        let deq = dequantize_q4_bytes(&bytes, len, gs).unwrap();
        for b in 0..layout.num_blocks {
            let scale_off = layout.scales_offset + b * 4;
            let scale = f32::from_le_bytes(bytes[scale_off..scale_off + 4].try_into().unwrap());
            let start = b * gs;
            let end = (start + gs).min(len);
            for (i, &orig) in vals.iter().enumerate().take(end).skip(start) {
                if orig == 0.0 {
                    assert_eq!(deq[i], 0.0);
                }
                let bound = scale * 0.5 + (scale * 1e-5).max(1e-6);
                assert!(
                    (deq[i] - orig).abs() <= bound,
                    "trial={trial} len={len} gs={gs} idx={i}: err={} > {bound}",
                    (deq[i] - orig).abs()
                );
            }
        }
    }
}

// ============================================================================
// GATE 3: Composite Transformer Building Blocks vs Direct f64 Math
//         (RMSNorm, Softmax, SwiGLU with Q4Block + BoundaryExport/Import)
// ============================================================================

#[test]
fn gate3_composite_rmsnorm_and_softmax_vs_f64() {
    let mut rng = Rng::new(0x1080_3001);

    // --- 1. RMSNorm on [5, 13, 37] ---
    let (b_sz, s_len, d_model) = (5usize, 13, 37);
    let eps = 1e-5f32;
    let x_vals = rng.vec_f32(b_sz * s_len * d_model, -3.0, 3.0);
    let gamma_vals = rng.vec_f32(d_model, 0.5, 1.5);

    let mut gb = GraphBuilder::new();
    let x = gb.input("x", vec![b_sz, s_len, d_model], DType::F32).unwrap();
    let gamma = gb.parameter("gamma", vec![d_model], DType::F32, true).unwrap();
    let inv_d = gb.constant(1.0 / d_model as f32);
    let c_eps = gb.constant(eps);

    let x_sq = gb.mul(x, x).unwrap();
    let sum_sq = gb.sum(x_sq, vec![2], true).unwrap();
    let mean_sq = gb.mul(sum_sq, inv_d).unwrap();
    let var_eps = gb.add(mean_sq, c_eps).unwrap();
    let inv_rms = gb.rsqrt(var_eps).unwrap();
    let inv_rms_b = gb.broadcast(inv_rms, vec![b_sz, s_len, d_model]).unwrap();
    let normed = gb.mul(x, inv_rms_b).unwrap();
    let out = gb.mul(normed, gamma).unwrap();
    let g_rms = gb.build(vec![out]).unwrap();

    let mut feeds = HashMap::new();
    feeds.insert(
        "x".into(),
        TensorData::from_f32(vec![b_sz, s_len, d_model], &x_vals).unwrap(),
    );
    feeds.insert(
        "gamma".into(),
        TensorData::from_f32(vec![d_model], &gamma_vals).unwrap(),
    );
    let rms_out = CpuEvaluator::eval_by_name(&g_rms, &feeds).unwrap()[0].to_f32_vec();

    let mut rms_ref = vec![0.0f64; x_vals.len()];
    for row in 0..(b_sz * s_len) {
        let base = row * d_model;
        let mean_sq: f64 = x_vals[base..base + d_model]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (d_model as f64);
        let inv_r = 1.0 / (mean_sq + f64::from(eps)).sqrt();
        for j in 0..d_model {
            rms_ref[base + j] = f64::from(x_vals[base + j]) * inv_r * f64::from(gamma_vals[j]);
        }
    }
    assert_f32_vs_f64("RMSNorm[5,13,37]", &rms_out, &rms_ref, 1e-5, 1e-5);

    // --- 2. Numerically Stable Softmax on [7, 19, 11] with large dynamic range logits ---
    let (sb, ss, sd) = (7usize, 19, 11);
    let logits = rng.vec_f32(sb * ss * sd, -80.0, 80.0);

    let mut gb = GraphBuilder::new();
    let inp = gb.input("logits", vec![sb, ss, sd], DType::F32).unwrap();
    let row_max = gb.max_reduce(inp, vec![2], true).unwrap();
    let neg_max = gb.neg(row_max).unwrap();
    let shifted = gb.add(inp, neg_max).unwrap();
    let exps = gb.exp(shifted).unwrap();
    let sum_exp = gb.sum(exps, vec![2], true).unwrap();
    let inv_sum = gb.recip(sum_exp).unwrap();
    let probs = gb.mul(exps, inv_sum).unwrap();
    let g_sm = gb.build(vec![probs]).unwrap();

    let mut feeds = HashMap::new();
    feeds.insert(
        "logits".into(),
        TensorData::from_f32(vec![sb, ss, sd], &logits).unwrap(),
    );
    let sm_out = CpuEvaluator::eval_by_name(&g_sm, &feeds).unwrap()[0].to_f32_vec();

    let mut sm_ref = vec![0.0f64; logits.len()];
    for row in 0..(sb * ss) {
        let base = row * sd;
        let max_v = logits[base..base + sd]
            .iter()
            .map(|&v| f64::from(v))
            .fold(f64::NEG_INFINITY, f64::max);
        let mut exps_row = vec![0.0f64; sd];
        let mut s = 0.0f64;
        for j in 0..sd {
            exps_row[j] = (f64::from(logits[base + j]) - max_v).exp();
            s += exps_row[j];
        }
        let actual_row_sum: f64 = sm_out[base..base + sd].iter().map(|&v| f64::from(v)).sum();
        assert!(
            (actual_row_sum - 1.0).abs() < 1e-5,
            "Softmax row {row} sum={actual_row_sum}"
        );
        for j in 0..sd {
            sm_ref[base + j] = exps_row[j] / s;
        }
    }
    assert_f32_vs_f64("Softmax[7,19,11]", &sm_out, &sm_ref, 1e-6, 1e-5);
}

#[test]
fn gate3_composite_swiglu_q4_with_pipeline_boundary_vs_f64() {
    let mut rng = Rng::new(0x1080_3002);
    let (batch, d_in, d_hidden, d_out) = (7usize, 37, 53, 29);
    let i8_scale = 0.05f32;
    let q4_dt = DType::q4(32).unwrap();

    let x_vals = rng.vec_f32(batch * d_in, -0.8, 0.8);
    let wg_vals = rng.vec_f32(d_hidden * d_in, -0.5, 0.5);
    let wu_vals = rng.vec_f32(d_hidden * d_in, -0.5, 0.5);
    let wd_vals = rng.vec_f32(d_out * d_hidden, -0.5, 0.5);
    let bg_vals = rng.vec_f32(d_hidden, -0.2, 0.2);
    let bu_vals = rng.vec_f32(d_hidden, -0.2, 0.2);

    let mut gb = GraphBuilder::new();
    let x = gb.input("x", vec![batch, d_in], DType::F32).unwrap();
    let wg = gb
        .parameter("wg", vec![d_hidden, d_in], q4_dt, false)
        .unwrap();
    let wu = gb
        .parameter("wu", vec![d_hidden, d_in], q4_dt, false)
        .unwrap();
    let wd = gb
        .parameter("wd", vec![d_out, d_hidden], q4_dt, false)
        .unwrap();
    let bg = gb.parameter("bg", vec![d_hidden], DType::F32, true).unwrap();
    let bu = gb.parameter("bu", vec![d_hidden], DType::F32, true).unwrap();

    // SwiGLU: silu(x @ wg^T + bg) * (x @ wu^T + bu)
    let gate = gb
        .gemm(x, wg, false, true, GemmEpilogue::BiasSiLU { bias: bg })
        .unwrap();
    let up = gb
        .gemm(x, wu, false, true, GemmEpilogue::Bias { bias: bu })
        .unwrap();
    let hidden = gb.mul(gate, up).unwrap();

    // Simulated pipeline stage 0 -> stage 1 boundary (I8 activation compression)
    let hidden_exp = gb.boundary_export(hidden, DType::I8, i8_scale).unwrap();
    let hidden_imp = gb
        .boundary_import(hidden_exp, DType::I8, DType::F32, i8_scale)
        .unwrap();

    // Down projection with fused BoundaryExport(Q4) -> BoundaryImport(F32)
    let down_exp = gb
        .gemm(
            hidden_imp,
            wd,
            false,
            true,
            GemmEpilogue::BoundaryExport {
                compress_to: q4_dt,
                scale: 1.0,
            },
        )
        .unwrap();
    let out = gb.boundary_import(down_exp, q4_dt, DType::F32, 1.0).unwrap();
    let g = gb.build(vec![hidden, hidden_imp, out]).unwrap();

    let wg_t = TensorData::quantize_q4(vec![d_hidden, d_in], &wg_vals, 32).unwrap();
    let wu_t = TensorData::quantize_q4(vec![d_hidden, d_in], &wu_vals, 32).unwrap();
    let wd_t = TensorData::quantize_q4(vec![d_out, d_hidden], &wd_vals, 32).unwrap();
    let wg_deq = wg_t.to_f32_vec();
    let wu_deq = wu_t.to_f32_vec();
    let wd_deq = wd_t.to_f32_vec();

    let mut feeds = HashMap::new();
    feeds.insert("x".into(), TensorData::from_f32(vec![batch, d_in], &x_vals).unwrap());
    feeds.insert("wg".into(), wg_t);
    feeds.insert("wu".into(), wu_t);
    feeds.insert("wd".into(), wd_t);
    feeds.insert("bg".into(), TensorData::from_f32(vec![d_hidden], &bg_vals).unwrap());
    feeds.insert("bu".into(), TensorData::from_f32(vec![d_hidden], &bu_vals).unwrap());

    let outs = CpuEvaluator::eval_by_name(&g, &feeds).unwrap();

    // Direct f64 reference using dequantized Q4 weights
    let (_, g_raw) = ref_gemm_f64(&x_vals, &[batch, d_in], &wg_deq, &[d_hidden, d_in], false, true);
    let (_, u_raw) = ref_gemm_f64(&x_vals, &[batch, d_in], &wu_deq, &[d_hidden, d_in], false, true);
    let mut ref_hidden = vec![0.0f64; batch * d_hidden];
    for idx in 0..ref_hidden.len() {
        let j = idx % d_hidden;
        let g_val = ref_silu_f64(g_raw[idx] + f64::from(bg_vals[j]));
        let u_val = u_raw[idx] + f64::from(bu_vals[j]);
        ref_hidden[idx] = g_val * u_val;
    }
    assert_f32_vs_f64("SwiGLU::hidden", &outs[0].to_f32_vec(), &ref_hidden, 1e-4, 1e-5);

    // Check I8 boundary error bound on hidden_imp vs ref_hidden
    let ref_hidden_f32: Vec<f32> = ref_hidden.iter().map(|&v| v as f32).collect();
    let bnd_err = max_abs_err(&outs[1].to_f32_vec(), &ref_hidden_f32);
    assert!(
        bnd_err <= 0.5 * i8_scale + 1e-4,
        "SwiGLU I8 boundary error {bnd_err} > 0.5*scale"
    );

    // Check down-proj output vs f64 down-proj (bounded by Q4 quantization of down-proj output)
    let hidden_imp_vec = outs[1].to_f32_vec();
    let (_, ref_down) = ref_gemm_f64(
        &hidden_imp_vec,
        &[batch, d_hidden],
        &wd_deq,
        &[d_out, d_hidden],
        false,
        true,
    );
    let ref_down_f32: Vec<f32> = ref_down.iter().map(|&v| v as f32).collect();
    let down_out = outs[2].to_f32_vec();
    // Per-block Q4 error check
    let n_down = ref_down_f32.len();
    for b in 0..n_down.div_ceil(32) {
        let s = b * 32;
        let e = (s + 32).min(n_down);
        let max_a = ref_down_f32[s..e].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let scale = max_a / 7.0;
        let blk_err = max_abs_err(&down_out[s..e], &ref_down_f32[s..e]);
        assert!(
            blk_err <= 0.5 * scale + 1e-4,
            "SwiGLU down Q4 block {b} err={blk_err} > 0.5*scale={}",
            0.5 * scale
        );
    }
    eprintln!(
        "[verify] SwiGLU(Q4+Boundary): hidden_i8_err={bnd_err:.3e}, down_q4_err={:.3e}",
        max_abs_err(&down_out, &ref_down_f32)
    );
}

// ============================================================================
// GATE 4: Evaluator & TensorData Error Paths + Compare Utilities
// ============================================================================

#[test]
fn gate4_evaluator_errors_and_compare_edge_cases() {
    let mut gb = GraphBuilder::new();
    let x = gb.input("x", vec![3, 5], DType::F32).unwrap();
    let y = gb.neg(x).unwrap();
    let g = gb.build(vec![y]).unwrap();

    // Missing feed
    let empty: HashMap<String, TensorData> = HashMap::new();
    assert!(matches!(
        CpuEvaluator::eval_by_name(&g, &empty),
        Err(CpuRefError::MissingFeed { .. })
    ));

    // Feed shape mismatch
    let mut bad_shape = HashMap::new();
    bad_shape.insert(
        "x".into(),
        TensorData::from_f32(vec![5, 3], &[0.0; 15]).unwrap(),
    );
    assert!(matches!(
        CpuEvaluator::eval_by_name(&g, &bad_shape),
        Err(CpuRefError::FeedShapeMismatch { .. })
    ));

    // Feed dtype mismatch
    let mut bad_dtype = HashMap::new();
    bad_dtype.insert(
        "x".into(),
        TensorData::from_f32_as_f16(vec![3, 5], &[0.0; 15]).unwrap(),
    );
    assert!(matches!(
        CpuEvaluator::eval_by_name(&g, &bad_dtype),
        Err(CpuRefError::FeedDTypeMismatch { .. })
    ));

    // TensorData construction errors
    assert!(matches!(
        TensorData::from_f32(vec![3, 5], &[0.0; 14]),
        Err(CpuRefError::ElementCountMismatch {
            expected: 15,
            actual: 14,
            ..
        })
    ));
    assert!(matches!(
        TensorData::from_raw(TensorMeta::contiguous(vec![4], DType::F32), vec![0u8; 12]),
        Err(CpuRefError::BufferTooSmall {
            expected: 16,
            actual: 12
        })
    ));
    assert!(matches!(
        dequantize_q4_bytes(&[0u8; 10], 32, 32),
        Err(CpuRefError::BufferTooSmall {
            expected: 20,
            actual: 10
        })
    ));

    // compare_f32 / allclose_f32 edge cases
    let empty_stats = compare_f32(&[], &[]);
    assert_eq!(empty_stats.num_elements, 0);
    assert_eq!(empty_stats.rmse, 0.0);
    assert!(empty_stats.within_tol(0.0, 0.0));

    let inf_match = compare_f32(&[f32::INFINITY, f32::NEG_INFINITY], &[f32::INFINITY, f32::NEG_INFINITY]);
    assert!(!inf_match.has_nan_or_inf_mismatch);
    assert!(allclose_f32(&[f32::INFINITY], &[f32::INFINITY], 0.0, 0.0));

    let inf_mismatch = compare_f32(&[f32::INFINITY], &[f32::NEG_INFINITY]);
    assert!(inf_mismatch.has_nan_or_inf_mismatch);
    assert!(max_abs_err(&[f32::INFINITY], &[f32::NEG_INFINITY]).is_nan());
    assert!(max_rel_err(&[f32::NAN], &[1.0]).is_nan());
    assert!(!allclose_f32(&[f32::NAN], &[f32::NAN], 1.0, 1.0));
    assert!(!allclose_f32(&[1.0], &[1.0, 2.0], 1.0, 1.0));

    // Verify Rng::vec_i8 helper, I8 TensorData roundtrip, read_f32_at, and GraphBuilder::full
    let mut rng = Rng::new(42);
    let i8_vals = rng.vec_i8(19, -128, 127);
    let i8_t = TensorData::from_i8(vec![19], &i8_vals).unwrap();
    let expected_f32: Vec<f32> = i8_vals.iter().map(|&v| f32::from(v)).collect();
    assert_eq!(i8_t.to_f32_vec(), expected_f32);
    assert_eq!(i8_t.read_f32_at(&[7]), f32::from(i8_vals[7]));

    let mut gb_full = GraphBuilder::new();
    let f_scalar = gb_full.full(3.25, vec![]).unwrap();
    let f_mat = gb_full.full(-1.5, vec![3, 5]).unwrap();
    let g_full = gb_full.build(vec![f_scalar, f_mat]).unwrap();
    let full_outs = CpuEvaluator::eval_by_name(&g_full, &HashMap::new()).unwrap();
    assert_eq!(full_outs[0].shape(), &[] as &[usize]);
    assert_eq!(full_outs[0].to_f32_vec(), vec![3.25]);
    assert_eq!(full_outs[1].shape(), &[3, 5]);
    assert_eq!(full_outs[1].to_f32_vec(), vec![-1.5; 15]);
}
