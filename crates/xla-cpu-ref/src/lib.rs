//! Pure-Rust CPU reference evaluator for numerical verification of XLA-for-1080 graphs and GPU kernels.
//!
//! Provides:
//! - Bit-accurate IEEE 754 `f32 <-> f16` conversions ([`f32_to_f16`], [`f16_to_f32`])
//! - Canonical planar `Q4Block` quantization/dequantization ([`quantize_q4_bytes`], [`dequantize_q4_bytes`])
//! - Zero-copy strided [`TensorData`] container
//! - Complete [`CpuEvaluator`] supporting every [`xla_ir::Op`] and [`xla_ir::GemmEpilogue`]
//! - Numerical verification helpers ([`ErrorStats`], [`compare_f32`], [`max_abs_err`], [`max_rel_err`], [`allclose_f32`])

pub mod compare;
pub mod error;
pub mod eval;
pub mod f16;
pub mod q4;
pub mod tensor_data;

pub use compare::{allclose_f32, compare_f32, max_abs_err, max_rel_err, ErrorStats, REL_ERR_EPS};
pub use error::{CpuRefError, Result};
pub use eval::CpuEvaluator;
pub use f16::{f16_to_f32, f32_to_f16};
pub use q4::{dequantize_q4_bytes, quantize_q4_bytes, read_q4_element};
pub use tensor_data::TensorData;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use xla_ir::{DType, GemmEpilogue, GraphBuilder};

    #[test]
    fn f16_exhaustive_roundtrip_and_rounding() {
        // Every finite and infinite f16 value must round-trip losslessly through f32.
        for bits in 0u16..=u16::MAX {
            let f = f16_to_f32(bits);
            let back = f32_to_f16(f);
            if f.is_nan() {
                assert!(f16_to_f32(back).is_nan());
            } else {
                assert_eq!(back, bits, "roundtrip mismatch for f16 0x{bits:04X} (f32={f})");
            }
        }

        // Ties-to-even checks around 1.0 (ulp at 1.0 in f16 is 2^-10)
        let ulp = 2.0f32.powi(-10);
        // 1.0 + 0.5*ulp -> ties to even (1.0, mantissa 0)
        assert_eq!(f32_to_f16(1.0 + 0.5 * ulp), 0x3C00);
        // 1.0 + 1.5*ulp -> ties to even (1.0 + 2*ulp, mantissa 2)
        assert_eq!(f32_to_f16(1.0 + 1.5 * ulp), 0x3C02);
        // Largest f16 normal = 65504.0 (0x7BFF); 65520.0 overflows to +Inf (0x7C00)
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(65519.0), 0x7BFF);
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        // Smallest positive subnormal = 2^-24 (0x0001); exact half 2^-25 ties to even (0)
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(2.0f32.powi(-25) * 1.001), 0x0001);
        // Signed zero preservation
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert!(f16_to_f32(0x8000).is_sign_negative());
        // Subnormal overflow into smallest normal (2^-14 = 0x0400)
        assert_eq!(f32_to_f16(2.0f32.powi(-14) - 2.0f32.powi(-26)), 0x0400);
    }

    #[test]
    fn q4_quantize_dequantize_and_all_zeros_and_odd_length() {
        // Non-power-of-two length (35) across 2 blocks with group_size=32, plus all-zero block
        let mut vals = vec![0.0f32; 67];
        for (i, v) in vals.iter_mut().take(32).enumerate() {
            *v = (i as f32 - 16.0) * 0.25;
        }
        // Block 1 (indices 32..64): all zeros
        // Block 2 (indices 64..67): 3 elements
        vals[64] = -7.0;
        vals[65] = 3.5;
        vals[66] = 7.0;

        let bytes = quantize_q4_bytes(&vals, 32).unwrap();
        let layout = xla_ir::q4_layout(67, 32).unwrap();
        assert_eq!(bytes.len(), layout.total_bytes);
        let deq = dequantize_q4_bytes(&bytes, 67, 32).unwrap();

        // All-zero block decodes to exact 0.0
        for &v in &deq[32..64] {
            assert_eq!(v, 0.0);
        }
        // Last block exact multiples of scale = 1.0
        assert_eq!(deq[64], -7.0);
        assert!((deq[65] - 4.0).abs() <= 0.51);
        assert_eq!(deq[66], 7.0);

        // First block max_abs = 4.0 -> scale = 4/7 (~0.5714), max quant error <= 0.5*scale
        let stats = compare_f32(&deq[..32], &vals[..32]);
        assert!(stats.max_abs_err <= (4.0 / 7.0) * 0.5 + 1e-5);
    }

    #[test]
    fn zero_copy_views_and_strided_read() {
        let vals: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let t = TensorData::from_f32(vec![2, 3, 4], &vals).unwrap();
        let p = t.permute(&[2, 0, 1]).unwrap();
        assert!(t.shares_storage(&p));
        let s = p.slice(&[(1, 3), (0, 2), (1, 3)]).unwrap();
        assert!(t.shares_storage(&s));

        // Expected elements: for c in 1..3, a in 0..2, b in 1..3 -> a*12 + b*4 + c
        let mut expected = Vec::new();
        for c in 1..3 {
            for a in 0..2 {
                for b in 1..3 {
                    expected.push((a * 12 + b * 4 + c) as f32);
                }
            }
        }
        assert_eq!(s.to_f32_vec(), expected);
    }

    #[test]
    fn eval_all_ops_and_non_power_of_two_shapes() {
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![3, 5], DType::F32).unwrap();
        let w = b
            .parameter("w", vec![7, 5], DType::q4(32).unwrap(), false)
            .unwrap();
        let bias = b.parameter("bias", vec![7], DType::F32, true).unwrap();

        // GEMM with transpose_rhs + BiasSiLU epilogue -> [3, 7]
        let h = b
            .gemm(x, w, false, true, GemmEpilogue::BiasSiLU { bias })
            .unwrap();
        // Numerically stable softmax via MaxReduce, Sub, Exp, Sum, Div
        let row_max = b.max_reduce(h, vec![1], true).unwrap();
        let shifted = b.sub(h, row_max).unwrap();
        let exps = b.exp(shifted).unwrap();
        let denom = b.sum(exps, vec![1], true).unwrap();
        let probs = b.div(exps, denom).unwrap();
        // Also test Log, Rsqrt, Max, Where
        let eps = b.constant(1e-5);
        let safe_p = b.max(probs, eps).unwrap();
        let log_p = b.log(safe_p).unwrap();
        let inv_sqrt = b.rsqrt(safe_p).unwrap();
        let mask = b.input("mask", vec![3, 7], DType::I8).unwrap();
        let selected = b.where_op(mask, log_p, inv_sqrt).unwrap();

        let g = b.build(vec![probs, selected]).unwrap();

        let x_data: Vec<f32> = (0..15).map(|i| (i as f32 - 7.0) * 0.2).collect();
        let w_data: Vec<f32> = (0..35).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6).collect();
        let bias_data: Vec<f32> = (0..7).map(|i| i as f32 * 0.05 - 0.15).collect();
        let mask_data: Vec<i8> = (0..21).map(|i| if i % 2 == 0 { 1 } else { 0 }).collect();

        let mut feeds = HashMap::new();
        feeds.insert("x".into(), TensorData::from_f32(vec![3, 5], &x_data).unwrap());
        feeds.insert(
            "w".into(),
            TensorData::quantize_q4(vec![7, 5], &w_data, 32).unwrap(),
        );
        feeds.insert(
            "bias".into(),
            TensorData::from_f32(vec![7], &bias_data).unwrap(),
        );
        feeds.insert(
            "mask".into(),
            TensorData::from_i8(vec![3, 7], &mask_data).unwrap(),
        );

        let outs = CpuEvaluator::eval_by_name(&g, &feeds).unwrap();
        let probs_vec = outs[0].to_f32_vec();
        // Each softmax row sums to 1.0
        for row in 0..3 {
            let s: f32 = probs_vec[row * 7..(row + 1) * 7].iter().sum();
            assert!((s - 1.0).abs() < 1e-5, "row {row} sum={s}");
        }
        let sel_vec = outs[1].to_f32_vec();
        for (i, &v) in sel_vec.iter().enumerate() {
            let p = probs_vec[i].max(1e-5);
            let exp_v = if mask_data[i] != 0 {
                p.ln()
            } else {
                1.0 / p.sqrt()
            };
            assert!((v - exp_v).abs() < 1e-5);
        }
    }

    #[test]
    fn eval_batched_gemm_mixed_dtypes_and_boundary_roundtrip() {
        let mut b = GraphBuilder::new();
        // Batched GEMM: [2, 1, 3, 5] (F16) x [1, 3, 5, 4] (I8) -> [2, 3, 3, 4] via BoundaryExport(I8)
        let a = b.input("a", vec![2, 1, 3, 5], DType::F16).unwrap();
        let w = b.input("w", vec![1, 3, 5, 4], DType::I8).unwrap();
        let scale = 0.25f32;
        let exported = b
            .gemm(
                a,
                w,
                false,
                false,
                GemmEpilogue::BoundaryExport {
                    compress_to: DType::I8,
                    scale,
                },
            )
            .unwrap();
        let imported = b
            .boundary_import(exported, DType::I8, DType::F32, scale)
            .unwrap();

        // Also standalone BoundaryExport(Q4) -> BoundaryImport(F16)
        let q4_exp = b
            .boundary_export(imported, DType::q4(16).unwrap(), 1.0)
            .unwrap();
        let q4_imp = b
            .boundary_import(q4_exp, DType::q4(16).unwrap(), DType::F16, 1.0)
            .unwrap();

        let g = b.build(vec![imported, q4_imp]).unwrap();

        let a_vals: Vec<f32> = (0..30).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let w_vals: Vec<i8> = (0..60).map(|i| ((i as i8) % 5) - 2).collect();
        let mut feeds = HashMap::new();
        feeds.insert(
            "a".into(),
            TensorData::from_f32_as_f16(vec![2, 1, 3, 5], &a_vals).unwrap(),
        );
        feeds.insert(
            "w".into(),
            TensorData::from_i8(vec![1, 3, 5, 4], &w_vals).unwrap(),
        );

        let outs = CpuEvaluator::eval_by_name(&g, &feeds).unwrap();
        assert_eq!(outs[0].shape(), &[2, 3, 3, 4]);
        assert_eq!(outs[0].dtype(), DType::F32);
        assert_eq!(outs[1].shape(), &[2, 3, 3, 4]);
        assert_eq!(outs[1].dtype(), DType::F16);

        // Verify I8 quantization error bound (<= 0.5 * scale) vs raw FP32 GEMM
        let mut b_ref = GraphBuilder::new();
        let ar = b_ref.input("a", vec![2, 1, 3, 5], DType::F16).unwrap();
        let wr = b_ref.input("w", vec![1, 3, 5, 4], DType::I8).unwrap();
        let mr = b_ref.matmul(ar, wr).unwrap();
        let g_ref = b_ref.build(vec![mr]).unwrap();
        let ref_out = CpuEvaluator::eval_by_name(&g_ref, &feeds).unwrap();

        let err = max_abs_err(&outs[0].to_f32_vec(), &ref_out[0].to_f32_vec());
        assert!(err <= 0.5 * scale + 1e-5, "I8 boundary error too high: {err}");
    }

    #[test]
    fn eval_all_gemm_epilogues_and_views() {
        let mut b = GraphBuilder::new();
        let x = b.input("x", vec![4, 3], DType::F32).unwrap();
        let w = b.input("w", vec![3, 2], DType::F32).unwrap();
        let bias = b.input("bias", vec![2], DType::F32).unwrap();

        let e_none = b.gemm(x, w, false, false, GemmEpilogue::None).unwrap();
        let e_bias = b
            .gemm(x, w, false, false, GemmEpilogue::Bias { bias })
            .unwrap();
        let e_silu = b.gemm(x, w, false, false, GemmEpilogue::SiLU).unwrap();
        let e_cast = b
            .gemm(x, w, false, false, GemmEpilogue::Cast { to: DType::F16 })
            .unwrap();
        let e_bcast = b
            .gemm(
                x,
                w,
                false,
                false,
                GemmEpilogue::BiasCast {
                    bias,
                    to: DType::F16,
                },
            )
            .unwrap();

        // Views: Permute -> Slice -> Add(constant)
        let perm = b.permute(e_bias, vec![1, 0]).unwrap();
        let sliced = b.slice(perm, vec![(0, 2), (1, 3)]).unwrap();
        let reshaped = b.reshape(e_none, vec![2, 4]).unwrap();

        let g = b
            .build(vec![e_none, e_bias, e_silu, e_cast, e_bcast, sliced, reshaped])
            .unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(
            "x".into(),
            TensorData::from_f32(
                vec![4, 3],
                &[1.0, 2.0, 3.0, -1.0, 0.5, 2.0, 0.0, -2.0, 1.0, 3.0, 1.0, -1.0],
            )
            .unwrap(),
        );
        feeds.insert(
            "w".into(),
            TensorData::from_f32(vec![3, 2], &[0.5, -1.0, 2.0, 0.5, -0.5, 1.5]).unwrap(),
        );
        feeds.insert(
            "bias".into(),
            TensorData::from_f32(vec![2], &[0.25, -0.75]).unwrap(),
        );

        let outs = CpuEvaluator::eval_by_name(&g, &feeds).unwrap();
        let raw = outs[0].to_f32_vec();
        let with_bias = outs[1].to_f32_vec();
        let with_silu = outs[2].to_f32_vec();
        let cast_f16 = outs[3].to_f32_vec();
        let bcast_f16 = outs[4].to_f32_vec();
        let sliced_v = outs[5].to_f32_vec();
        let reshaped_v = outs[6].to_f32_vec();

        assert_eq!(reshaped_v, raw);
        for i in 0..8 {
            let b_val = if i % 2 == 0 { 0.25 } else { -0.75 };
            assert!((with_bias[i] - (raw[i] + b_val)).abs() < 1e-6);
            let exp_silu = raw[i] / (1.0 + (-raw[i]).exp());
            assert!((with_silu[i] - exp_silu).abs() < 1e-6);
        }
        assert!(allclose_f32(&cast_f16, &raw, 1e-3, 1e-3));
        assert!(allclose_f32(&bcast_f16, &with_bias, 1e-3, 1e-3));
        // perm of [4,2] is [2,4], slice [(0,2),(1,3)] -> rows 0..2, cols 1..3
        assert_eq!(
            sliced_v,
            vec![with_bias[2], with_bias[4], with_bias[3], with_bias[5]]
        );
    }
}
