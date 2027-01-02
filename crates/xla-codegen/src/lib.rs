//! Direct PTX `.version 7.8` code generator targeting NVIDIA Pascal (`sm_61`, GTX 1080)
//! and Maxwell (`sm_52`).
//!
//! Provides Phase 3 baseline SIMT GEMM kernels:
//! - [`GemmF32Kernel`] (`gemm_f32`): 2D register-blocked double-buffered FP32 GEMM supporting
//!   NN/NT/TN/TT, batched 3D GEMM, vectorized `ld.global.v4.f32` with scalar fallback, and all
//!   fused epilogues.
//! - [`GemmQ4Kernel`] (`gemm_q4_f32`): fused `Q4Block` dequantize + FP32 GEMM loading packed
//!   nibbles and scales directly into shared memory and unpacking in registers right before FMA.

pub mod arch;
pub mod checkpoint;
pub mod decode_kv;
pub mod decode_session;
pub mod elementwise;
pub mod embedding_q4;
pub mod epilogue;
pub mod error;
pub mod executor;
pub mod flash_attention;
pub mod fusion;
pub mod gemm_f32;
pub mod gemm_q4_f32;
pub mod gguf;
pub mod grad_accum;
pub mod offload;
pub mod optimizer;
pub mod optimizer_adafactor;
pub mod optimizer_quant;
pub mod planner;
pub mod reduction;
pub mod rl_loss;
pub mod safetensors;
pub mod splitk;
pub mod transformer;

pub use arch::{compute_occupancy, occupancy_from_jit_stats, OccupancyInfo, TargetArch};
pub use checkpoint::{
    crc32, q4_expected_bytes, read_checkpoint_header, verify_checkpoint_file,
    CheckpointArchConfig, CheckpointHeader, CheckpointMode, CheckpointTensorEntry,
    LoadCheckpointOptions, LoadedCheckpoint, TrainingCheckpointMeta, TransformerTensorDesc,
    TransformerTensorRole, CHECKPOINT_DATA_ALIGN, CHECKPOINT_MAGIC, CHECKPOINT_VERSION,
};
pub use decode_kv::{
    chunked_causal_attn_gqa_f16kv_cpu_ref, decode_attn_gqa_f16kv_cpu_ref, decode_attn_smem_bytes,
    emit_chunked_causal_attn_gqa_f16kv_ptx, emit_decode_attn_gqa_f16kv_ptx,
    emit_packed_qkv_qk_norm_ptx, emit_rope_split_kv_append_f16_ptx, kv_cache_bytes,
    packed_qkv_qk_norm_cpu_ref, rope_split_kv_append_f16_cpu_ref, ChunkedCausalAttnGqaF16KvKernel,
    ChunkedCausalAttnGqaF16KvLaunchArgs, DecodeAttnGqaF16KvKernel, DecodeAttnGqaF16KvLaunchArgs,
    PackedQkvQkNormKernel, PackedQkvQkNormLaunchArgs, RopeSplitKvAppendF16Kernel,
    RopeSplitKvAppendLaunchArgs, DECODE_ATTN_THREADS, DECODE_THREADS, QK_NORM_THREADS,
};
pub use decode_session::{
    sample_from_logits, DecodeSession, DecodeStepOutput, PrefillStats, SampleConfig,
};
pub use elementwise::{
    emit_elementwise_ptx, emit_q4_dequantize_ptx, emit_q4_quantize_ptx, ElementwiseKernel,
    Q4DequantizeKernel, Q4QuantizeKernel, ELEMENTWISE_THREADS,
};
pub use embedding_q4::{
    embedding_fwd_q4_cpu_ref, emit_embedding_fwd_q4_ptx, EmbeddingFwdQ4F16Kernel,
    EmbeddingFwdQ4Kernel, EMBEDDING_Q4_THREADS,
};
pub use epilogue::EpilogueKind;
pub use error::{CodegenError, Result};
pub use executor::{CompiledGraph, CompiledKernelStat, FusedMemoryPlan, FusedMemoryPlanOptions};
pub use flash_attention::{
    emit_flash_attn_bwd_preprocess_ptx, emit_flash_attn_bwd_ptx, emit_flash_attn_fwd_ptx,
    emit_zero_strided_dq_ptx, flash_attn_bwd_cpu_ref, flash_attn_fwd_cpu_ref,
    flash_attn_lse_bytes, flash_attn_packed_qkv_views, flash_attn_workspace_bytes,
    FlashAttnBwdKernel, FlashAttnBwdLaunchArgs, FlashAttnConfig, FlashAttnFwdKernel,
    FlashAttnFwdLaunchArgs, FlashAttnLayout, FlashAttnQkvStrides, ZeroStridedDqKernel,
    FLASH_ATTN_THREADS,
};
pub use fusion::{
    fuse_graph, CrossEntropyStage, ElementwiseOutput, ExternalInput, FusedElementwiseStage,
    FusedPlan, FusedStage, GemmStage, GeneralReductionStage, LogSoftmaxStage, OutputEpilogue,
    PadSpec, Q4DequantizeStage, Q4QuantizeStage, ReduceKind, ResolvedView, RmsNormStage, ScalarDag,
    ScalarOp, SoftmaxStage,
};
pub use gemm_f32::{
    emit_gemm_f32_ptx, GemmF32Config, GemmF32Kernel, GemmF32LaunchArgs, GemmF32Variant,
};
pub use gemm_q4_f32::{
    emit_gemm_q4_f32_ptx, GemmQ4Config, GemmQ4Kernel, GemmQ4LaunchArgs, GemmQ4Variant,
};
pub use gguf::{
    dequantize_ggml_tensor_to_f32, dequantize_gguf_q4_0_to_f32, ggml_type_block_info,
    ggml_type_storage_bytes, quantize_f32_to_gguf_q4_0, read_gguf_info, repack_gguf_q4_0_to_q4,
    repack_q4_to_gguf_q4_0, GgufExportDType, GgufExportOptions, GgufFileInfo, GgufMetadataValue,
    GgufTensorInfo, GgufTokenizerMeta, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32,
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
    GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_Q4_0_BLOCK_BYTES, GGUF_Q4_0_BLOCK_SIZE,
    GGUF_QUANTIZATION_VERSION, GGUF_VERSION,
};
pub use grad_accum::{
    accumulate_f16_bits_slice, emit_f16_to_f32_scale_ptx, emit_f32_to_f16_ptx, f16_bits_to_f32,
    f32_to_f16_bits_clamped, global_l2_norm_f16_params, grad_accum_disk_host_bytes,
    grad_accum_host_bytes, grad_accum_staging_bytes, F16ToF32ScaleKernel, F32ToF16Kernel,
    HostFp16GradAccum, F16_MAX_FINITE, GRAD_ACCUM_MAX_STAGING_BYTES, GRAD_ACCUM_THREADS,
};
pub use offload::{
    offload_host_staging_bytes, offload_param_host_bytes, offload_state_layout,
    offload_vram_staging_bytes, CpuOffloadOptimizer, OFFLOAD_CHUNK_ELEMS,
};
pub use optimizer::{
    adamw_f32_cpu_ref, adamw_q4_expected_fp32_cpu_ref, emit_adamw_f32_ptx,
    emit_adamw_q4_stochastic_ptx, AdamWF32Kernel, AdamWF32LaunchArgs, AdamWParams, AdamWQ4Config,
    AdamWQ4Expected, AdamWQ4LaunchArgs, AdamWQ4StochasticKernel, OptimizerKind, OPTIMIZER_THREADS,
};
pub use optimizer_adafactor::{
    adafactor_1d_f32_cpu_ref, adafactor_1d_state_bytes, adafactor_2d_f32_cpu_ref,
    adafactor_2d_layout, adafactor_2d_q4_expected_fp32_cpu_ref, adafactor_beta2_eff,
    adafactor_scratch_bytes, emit_adafactor_1d_f32_ptx, emit_adafactor_2d_f32_ptx,
    emit_adafactor_2d_q4_ptx, emit_adafactor_finalize_2d_ptx, emit_adafactor_reduce_2d_ptx,
    Adafactor1DLaunchArgs, Adafactor2DF32LaunchArgs, Adafactor2DLayout, Adafactor2DQ4LaunchArgs,
    AdafactorF32MatrixKernel, AdafactorF32VectorKernel, AdafactorFactors2DKernel,
    AdafactorFactors2DLaunchArgs, AdafactorQ4Kernel, ADAFACTOR_EPS1,
};
pub use optimizer_quant::{
    adamw_4bit_f32_cpu_ref, adamw_4bit_q4_expected_fp32_cpu_ref, adamw_8bit_f32_cpu_ref,
    adamw_8bit_q4_expected_fp32_cpu_ref, decode_q4_signed_host, decode_q4_unsigned_sqrt_host,
    decode_q8_signed_host, decode_q8_unsigned_sqrt_host, emit_adamw_4bit_f32_ptx,
    emit_adamw_4bit_q4_ptx, emit_adamw_8bit_f32_ptx, emit_adamw_8bit_q4_ptx,
    encode_q4_signed_host, encode_q4_unsigned_sqrt_host, encode_q8_signed_host,
    encode_q8_unsigned_sqrt_host, quant4_layout, quant8_layout, AdamW4BitF32Kernel,
    AdamW4BitQ4Kernel, AdamW8BitF32Kernel, AdamW8BitQ4Kernel, AdamWQuantF32LaunchArgs,
    AdamWQuantQ4LaunchArgs, QuantStateLayout, ADAMW_4BIT_BLOCK_SIZE, ADAMW_8BIT_BLOCK_SIZE,
};
pub use planner::{PlannedTrainingStats, PlannedTrainingStep, TrainingPlanConfig};
pub use reduction::{
    emit_cross_entropy_ptx, emit_general_reduction_ptx, emit_log_softmax_ptx, emit_rmsnorm_ptx,
    emit_softmax_ptx, CrossEntropyKernel, GeneralReductionKernel, GeneralReductionMode,
    LogSoftmaxKernel, RmsNormKernel, SoftmaxKernel, REDUCTION_THREADS,
};
pub use rl_loss::{
    emit_sparse_weighted_ce_ptx, sparse_weighted_ce_cpu_ref, SparseWeightedCeFwdBwdKernel,
    IGNORE_TARGET_ID, RL_LOSS_THREADS,
};
pub use safetensors::{
    permute_rope_hf_to_interleaved, permute_rope_interleaved_to_hf, read_safetensors_header,
    SafetensorsDType, SafetensorsExportOptions, SafetensorsHeader, SafetensorsTensorInfo,
    MAX_SAFETENSORS_HEADER_BYTES,
};
pub use splitk::{emit_splitk_reduce_ptx, splitk_reduce_kernel_name, splitk_workspace_bytes};
pub use transformer::{
    emit_add_inplace_ptx, emit_embedding_bwd_ptx, emit_embedding_fwd_f16_ptx,
    emit_embedding_fwd_ptx, emit_residual_rmsnorm_fwd_inv_f16_ptx,
    emit_residual_rmsnorm_fwd_inv_ptx, emit_rmsnorm_bwd_f16_ptx, emit_rmsnorm_bwd_ptx,
    emit_rmsnorm_fwd_inv_f16_ptx, emit_rmsnorm_fwd_inv_ptx, emit_sparse_ce_fwd_bwd_ptx,
    emit_swiglu_bwd_f16_ptx, emit_swiglu_bwd_ptx, emit_swiglu_fwd_f16_ptx, emit_swiglu_fwd_ptx,
    quantize_q4_host, dequantize_q4_host, validate_q4_bytes, plan_transformer_memory, AddInplaceKernel, EmbeddingBwdKernel, EmbeddingFwdF16Kernel,
    EmbeddingFwdKernel, RematPolicy, ResidualRmsNormFwdInvF16Kernel, ResidualRmsNormFwdInvKernel,
    RmsNormBwdF16Kernel, RmsNormBwdKernel, RmsNormFwdInvF16Kernel, RmsNormFwdInvKernel,
    SparseCrossEntropyFwdBwdKernel, StepProfile, SwiGluBwdF16Kernel, SwiGluBwdKernel,
    SwiGluFwdF16Kernel, SwiGluFwdKernel, Transformer4BitConfig, Transformer4BitEngine,
    TransformerKernelStat, TransformerMemoryStats, TransformerVramStats, WeightedStepResult,
    ApplyGradsResult, EvalLogprobsResult, GenerateBatchResult, GenerateConfig,
    TRANSFORMER_HELPER_THREADS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use xla_cpu_ref::{allclose_f32, compare_f32, CpuEvaluator, TensorData};
    use xla_ir::{DType, GemmEpilogue, GraphBuilder};
    use xla_runtime::{DeviceContext, VramArena};

    fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(37).wrapping_add(seed * 101)) % 1009) as f32;
                (x / 504.0 - 1.0) * scale
            })
            .collect()
    }

    fn f32_as_bytes(s: &[f32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
    }

    fn bytes_to_f32_by_dtype(bytes: &[u8], shape: Vec<usize>, dtype: DType) -> Vec<f32> {
        let td = TensorData::from_raw(xla_ir::TensorMeta::contiguous(shape, dtype), bytes.to_vec())
            .expect("decode output tensor");
        td.to_f32_vec()
    }

    fn ir_epilogue(ep: EpilogueKind, bias_id: Option<xla_ir::NodeId>) -> GemmEpilogue {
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
            EpilogueKind::Accumulate => GemmEpilogue::None,
        }
    }

    #[test]
    fn occupancy_math_sm61_matches_hardware_limits() {
        let occ = compute_occupancy(TargetArch::Sm61, 256, 120, 16_896);
        assert_eq!(occ.active_blocks_per_sm, 2);
        assert_eq!(occ.active_warps_per_sm, 16);
        assert!((occ.percent() - 25.0).abs() < 1e-6);

        let occ_low = compute_occupancy(TargetArch::Sm61, 256, 64, 16_896);
        assert_eq!(occ_low.active_blocks_per_sm, 4);
        assert!((occ_low.percent() - 50.0).abs() < 1e-6);
    }

    #[test]
    fn gemm_f32_all_transposes_aligned_and_odd() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

        let shapes = [(128u32, 128u32, 64u32), (37, 53, 29), (131, 129, 19), (1, 17, 13)];

        for (t_lhs, t_rhs) in [(false, false), (false, true), (true, false), (true, true)] {
            let cfg = GemmF32Config::baseline(t_lhs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
            let kernel = GemmF32Kernel::compile(&ctx, cfg).expect("compile gemm_f32");
            assert!(
                kernel.jit_stats().registers.is_some(),
                "expected JitStats registers for {}",
                cfg.kernel_name()
            );

            for &(m, n, k) in &shapes {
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
                let a_vals = det_f32((m * k) as usize, 1 + (t_lhs as usize), 1.0);
                let b_vals = det_f32((k * n) as usize, 5 + (t_rhs as usize), 1.0);

                // CPU reference via xla-ir + xla-cpu-ref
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

                arena.reset();
                let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
                let b_dev = arena.alloc_aligned(b_vals.len() * 4).unwrap();
                let c_dev = arena.alloc_aligned((m * n) as usize * 4).unwrap();
                unsafe {
                    arena
                        .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                        .unwrap();
                    arena
                        .copy_htod_async(b_dev, f32_as_bytes(&b_vals), ctx.compute_stream())
                        .unwrap();
                }

                let args = GemmF32LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, None, m, n, k);
                kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();

                let mut out_bytes = vec![0u8; (m * n) as usize * 4];
                unsafe {
                    arena
                        .copy_dtoh_async(&mut out_bytes, c_dev, ctx.compute_stream())
                        .unwrap();
                }
                ctx.compute_stream().synchronize().unwrap();

                let actual =
                    bytes_to_f32_by_dtype(&out_bytes, vec![m as usize, n as usize], DType::F32);
                let stats = compare_f32(&actual, &expected);
                assert!(
                    stats.within_tol(1e-4, 1e-4),
                    "gemm_f32 t_lhs={t_lhs} t_rhs={t_rhs} ({m}x{n}x{k}) failed: {stats:?}"
                );
            }
        }
    }

    #[test]
    fn gemm_f32_all_epilogues_and_sm52_compat_and_batched() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

        let all_epilogues = [
            EpilogueKind::None,
            EpilogueKind::Bias,
            EpilogueKind::SiLU,
            EpilogueKind::BiasSiLU,
            EpilogueKind::CastF16,
            EpilogueKind::CastI8,
            EpilogueKind::BiasCastF16,
            EpilogueKind::BiasCastI8,
        ];

        let (m, n, k) = (41u32, 37u32, 25u32);
        let a_vals = det_f32((m * k) as usize, 11, 2.5);
        let b_vals = det_f32((k * n) as usize, 23, 2.5);
        let bias_vals = det_f32(n as usize, 31, 4.0);

        for &ep in &all_epilogues {
            // Test both sm_61 and sm_52
            for target in [TargetArch::Sm61, TargetArch::Sm52] {
                let cfg = GemmF32Config::baseline(false, true, ep, target);
                let kernel = GemmF32Kernel::compile(&ctx, cfg)
                    .unwrap_or_else(|e| panic!("compile {ep:?} {target} failed: {e}"));

                let mut gb = GraphBuilder::new();
                let a_id = gb
                    .input("a", vec![m as usize, k as usize], DType::F32)
                    .unwrap();
                let b_id = gb
                    .input("b", vec![n as usize, k as usize], DType::F32)
                    .unwrap();
                let bias_id = ep
                    .has_bias()
                    .then(|| gb.input("bias", vec![n as usize], DType::F32).unwrap());
                let c_id = gb
                    .gemm(a_id, b_id, false, true, ir_epilogue(ep, bias_id))
                    .unwrap();
                let graph = gb.build(vec![c_id]).unwrap();

                let mut feeds = HashMap::new();
                feeds.insert(
                    a_id,
                    TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
                );
                feeds.insert(
                    b_id,
                    TensorData::from_f32(vec![n as usize, k as usize], &b_vals).unwrap(),
                );
                if let Some(bid) = bias_id {
                    feeds.insert(bid, TensorData::from_f32(vec![n as usize], &bias_vals).unwrap());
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
                kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();

                let mut out_bytes = vec![0u8; out_bytes_len];
                unsafe {
                    arena
                        .copy_dtoh_async(&mut out_bytes, c_dev, ctx.compute_stream())
                        .unwrap();
                }
                ctx.compute_stream().synchronize().unwrap();

                let actual = bytes_to_f32_by_dtype(
                    &out_bytes,
                    vec![m as usize, n as usize],
                    ep.output_dtype(),
                );
                let stats = compare_f32(&actual, &expected);
                let (atol, rtol) = match ep.output_dtype() {
                    DType::F32 => (1e-4, 2e-4),
                    DType::F16 => (2e-2, 2e-3),
                    DType::I8 => (1.0, 1.0), // FP32 FMA rounding near .5 tie can differ by at most 1 LSB
                    DType::Q4Block { .. } => unreachable!(),
                };
                assert!(
                    stats.within_tol(atol, rtol),
                    "gemm_f32 epilogue={ep:?} target={target} failed: {stats:?}"
                );
            }
        }

        // Exact I8 round-half-away-from-zero & clamp check using exact identity matrix
        let ties = [
            0.5f32, -0.5, 2.5, -2.5, 0.49999997, -0.49999997, 127.6, -128.6, 200.0, -200.0,
        ];
        let n_t = ties.len() as u32;
        let cfg_i8 =
            GemmF32Config::baseline(false, false, EpilogueKind::CastI8, TargetArch::Sm61);
        let k_i8 = GemmF32Kernel::compile(&ctx, cfg_i8).unwrap();
        let a_one = vec![1.0f32];
        arena.reset();
        let a_dev = arena.alloc_aligned(4).unwrap();
        let b_dev = arena.alloc_aligned(ties.len() * 4).unwrap();
        let c_dev = arena.alloc_aligned(ties.len()).unwrap();
        unsafe {
            arena
                .copy_htod_async(a_dev, f32_as_bytes(&a_one), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(b_dev, f32_as_bytes(&ties), ctx.compute_stream())
                .unwrap();
        }
        k_i8.launch(
            &arena,
            ctx.compute_stream(),
            &GemmF32LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, None, 1, n_t, 1),
        )
        .unwrap();
        let mut out_i8 = vec![0u8; ties.len()];
        unsafe {
            arena
                .copy_dtoh_async(&mut out_i8, c_dev, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();
        let got_i8: Vec<i8> = out_i8.into_iter().map(|b| b as i8).collect();
        let exp_i8: Vec<i8> = ties
            .iter()
            .map(|&v| v.round().clamp(-128.0, 127.0) as i8)
            .collect();
        assert_eq!(got_i8, exp_i8, "I8 round-half-away-from-zero mismatch");

        // Batched 3D GEMM test (B=3, odd dims)
        let (batch, bm, bn, bk) = (3u32, 29u32, 31u32, 17u32);
        let a_b = det_f32((batch * bm * bk) as usize, 7, 1.0);
        let b_b = det_f32((batch * bk * bn) as usize, 13, 1.0);
        let mut gb = GraphBuilder::new();
        let a_id = gb
            .input(
                "a",
                vec![batch as usize, bm as usize, bk as usize],
                DType::F32,
            )
            .unwrap();
        let b_id = gb
            .input(
                "b",
                vec![batch as usize, bk as usize, bn as usize],
                DType::F32,
            )
            .unwrap();
        let c_id = gb
            .gemm(a_id, b_id, false, false, GemmEpilogue::None)
            .unwrap();
        let graph = gb.build(vec![c_id]).unwrap();
        let mut feeds = HashMap::new();
        feeds.insert(
            a_id,
            TensorData::from_f32(vec![batch as usize, bm as usize, bk as usize], &a_b).unwrap(),
        );
        feeds.insert(
            b_id,
            TensorData::from_f32(vec![batch as usize, bk as usize, bn as usize], &b_b).unwrap(),
        );
        let expected = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();

        let k_batched = GemmF32Kernel::compile(
            &ctx,
            GemmF32Config::baseline(false, false, EpilogueKind::None, TargetArch::Sm61),
        )
        .unwrap();
        arena.reset();
        let a_dev = arena.alloc_aligned(a_b.len() * 4).unwrap();
        let b_dev = arena.alloc_aligned(b_b.len() * 4).unwrap();
        let c_dev = arena.alloc_aligned((batch * bm * bn) as usize * 4).unwrap();
        unsafe {
            arena
                .copy_htod_async(a_dev, f32_as_bytes(&a_b), ctx.compute_stream())
                .unwrap();
            arena
                .copy_htod_async(b_dev, f32_as_bytes(&b_b), ctx.compute_stream())
                .unwrap();
        }
        let args = GemmF32LaunchArgs::gemm_batched(
            a_dev,
            b_dev,
            c_dev,
            None,
            batch,
            bm,
            bn,
            bk,
            EpilogueKind::None,
        );
        k_batched
            .launch(&arena, ctx.compute_stream(), &args)
            .unwrap();
        let mut out_bytes = vec![0u8; (batch * bm * bn) as usize * 4];
        unsafe {
            arena
                .copy_dtoh_async(&mut out_bytes, c_dev, ctx.compute_stream())
                .unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();
        let actual = bytes_to_f32_by_dtype(
            &out_bytes,
            vec![batch as usize, bm as usize, bn as usize],
            DType::F32,
        );
        let stats = compare_f32(&actual, &expected);
        assert!(stats.within_tol(1e-4, 1e-4), "batched gemm_f32 failed: {stats:?}");
    }

    #[test]
    fn gemm_q4_f32_nt_and_nn_group_sizes_odd_shapes_and_epilogues() {
        let ctx = DeviceContext::new(0).expect("CUDA init");
        let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

        // Test NT & NN across aligned + awkward shapes and group sizes (including non-pow2 & tiny g=2)
        let cases: &[(bool, u32, u32, u32, u32)] = &[
            (true, 32, 128, 128, 128),
            (true, 128, 1, 256, 256),
            (true, 32, 37, 53, 29),
            (true, 6, 19, 23, 31),
            (true, 2, 13, 17, 19),
            (false, 32, 128, 128, 128),
            (false, 128, 8, 256, 256),
            (false, 32, 37, 53, 29),
            (false, 6, 19, 23, 31),
            (false, 2, 13, 17, 19),
        ];

        for &(t_rhs, gs, m, n, k) in cases {
            let cfg = GemmQ4Config::baseline(gs, t_rhs, EpilogueKind::None, TargetArch::Sm61);
            let kernel = GemmQ4Kernel::compile(&ctx, cfg)
                .unwrap_or_else(|e| panic!("compile q4 t_rhs={t_rhs} g={gs} failed: {e}"));
            assert!(kernel.jit_stats().registers.is_some());

            let a_vals = det_f32((m * k) as usize, 3 + gs as usize, 1.0);
            let b_vals = det_f32((k * n) as usize, 9 + gs as usize, 1.0);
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
            let expected = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();

            arena.reset();
            let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
            let b_dev = arena.alloc_aligned(b_td.as_bytes().len()).unwrap();
            let c_dev = arena.alloc_aligned((m * n) as usize * 4).unwrap();
            unsafe {
                arena
                    .copy_htod_async(a_dev, f32_as_bytes(&a_vals), ctx.compute_stream())
                    .unwrap();
                arena
                    .copy_htod_async(b_dev, b_td.as_bytes(), ctx.compute_stream())
                    .unwrap();
            }

            let args = GemmQ4LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, None, m, n, k);
            kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();

            let mut out_bytes = vec![0u8; (m * n) as usize * 4];
            unsafe {
                arena
                    .copy_dtoh_async(&mut out_bytes, c_dev, ctx.compute_stream())
                    .unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();

            let actual =
                bytes_to_f32_by_dtype(&out_bytes, vec![m as usize, n as usize], DType::F32);
            let stats = compare_f32(&actual, &expected);
            assert!(
                !stats.has_nan_or_inf_mismatch && allclose_f32(&actual, &expected, 1e-4, 1e-4),
                "gemm_q4_f32 t_rhs={t_rhs} g={gs} ({m}x{n}x{k}) failed: {stats:?}"
            );
        }

        // Verify all 8 epilogues + sm_52 compatibility on gemm_q4_f32
        let (m, n, k, gs) = (35u32, 43u32, 64u32, 32u32);
        let a_vals = det_f32((m * k) as usize, 17, 1.5);
        let b_vals = det_f32((k * n) as usize, 29, 1.5);
        let bias_vals = det_f32(n as usize, 41, 2.0);
        let b_td = TensorData::quantize_q4(vec![n as usize, k as usize], &b_vals, gs as usize)
            .unwrap();

        for ep in [
            EpilogueKind::None,
            EpilogueKind::Bias,
            EpilogueKind::SiLU,
            EpilogueKind::BiasSiLU,
            EpilogueKind::CastF16,
            EpilogueKind::CastI8,
            EpilogueKind::BiasCastF16,
            EpilogueKind::BiasCastI8,
        ] {
            for target in [TargetArch::Sm61, TargetArch::Sm52] {
                let cfg = GemmQ4Config::baseline(gs, true, ep, target);
                let kernel = GemmQ4Kernel::compile(&ctx, cfg)
                    .unwrap_or_else(|e| panic!("compile q4 ep={ep:?} {target} failed: {e}"));

                let mut gb = GraphBuilder::new();
                let a_id = gb
                    .input("a", vec![m as usize, k as usize], DType::F32)
                    .unwrap();
                let b_id = gb
                    .input(
                        "b",
                        vec![n as usize, k as usize],
                        DType::q4(gs as usize).unwrap(),
                    )
                    .unwrap();
                let bias_id = ep
                    .has_bias()
                    .then(|| gb.input("bias", vec![n as usize], DType::F32).unwrap());
                let c_id = gb
                    .gemm(a_id, b_id, false, true, ir_epilogue(ep, bias_id))
                    .unwrap();
                let graph = gb.build(vec![c_id]).unwrap();
                let mut feeds = HashMap::new();
                feeds.insert(
                    a_id,
                    TensorData::from_f32(vec![m as usize, k as usize], &a_vals).unwrap(),
                );
                feeds.insert(b_id, b_td.clone());
                if let Some(bid) = bias_id {
                    feeds.insert(bid, TensorData::from_f32(vec![n as usize], &bias_vals).unwrap());
                }
                let expected = CpuEvaluator::eval(&graph, &feeds).unwrap()[0].to_f32_vec();

                arena.reset();
                let a_dev = arena.alloc_aligned(a_vals.len() * 4).unwrap();
                let b_dev = arena.alloc_aligned(b_td.as_bytes().len()).unwrap();
                let out_len = (m * n) as usize * ep.output_elem_bytes();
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
                        .copy_htod_async(b_dev, b_td.as_bytes(), ctx.compute_stream())
                        .unwrap();
                }
                let args = GemmQ4LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, bias_dev, m, n, k);
                kernel.launch(&arena, ctx.compute_stream(), &args).unwrap();

                let mut out_bytes = vec![0u8; out_len];
                unsafe {
                    arena
                        .copy_dtoh_async(&mut out_bytes, c_dev, ctx.compute_stream())
                        .unwrap();
                }
                ctx.compute_stream().synchronize().unwrap();

                let actual = bytes_to_f32_by_dtype(
                    &out_bytes,
                    vec![m as usize, n as usize],
                    ep.output_dtype(),
                );
                let stats = compare_f32(&actual, &expected);
                let (atol, rtol) = match ep.output_dtype() {
                    DType::F32 => (1e-4, 2e-4),
                    DType::F16 => (2e-2, 2e-3),
                    DType::I8 => (1.0, 1.0),
                    DType::Q4Block { .. } => unreachable!(),
                };
                assert!(
                    stats.within_tol(atol, rtol),
                    "gemm_q4_f32 ep={ep:?} target={target} failed: {stats:?}"
                );
            }
        }
    }
}
