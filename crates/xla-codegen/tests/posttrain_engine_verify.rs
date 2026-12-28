use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use xla_codegen::{
    kv_cache_bytes, plan_transformer_memory, read_gguf_info, sparse_weighted_ce_cpu_ref,
    AdamWParams, DecodeAttnGqaF16KvKernel, F16ToF32ScaleKernel, F32ToF16Kernel, GenerateConfig,
    GgufExportDType, GgufExportOptions, GgufMetadataValue, GgufTokenizerMeta, OptimizerKind,
    RematPolicy, RopeSplitKvAppendF16Kernel, SafetensorsDType, SafetensorsExportOptions,
    SparseWeightedCeFwdBwdKernel, TargetArch, TrainingCheckpointMeta, Transformer4BitConfig,
    Transformer4BitEngine, IGNORE_TARGET_ID,
};
use xla_runtime::{DeviceContext, VramArena};

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("xla1080_{tag}_{nanos}_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn tiny_smollm3_cfg(
    vocab_size: usize,
    seq_len: usize,
    lm_head_chunk_tokens: usize,
    lm_head_vocab_tile: usize,
) -> Transformer4BitConfig {
    Transformer4BitConfig {
        vocab_size,
        n_layers: 4,
        d_model: 128,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 64,
        d_ffn: 256,
        q4_group_size: 32,
        batch_size: 1,
        seq_len,
        lm_head_chunk_tokens,
        lm_head_vocab_tile,
        num_slots: 1,
        rms_eps: 1e-6,
        rope_theta: 5_000_000.0,
        no_rope_layer_interval: Some(2),
        checkpoint_layers: true,
        remat_policy: Some(RematPolicy::Full),
        streaming_optimizer: true,
        f16_residual: true,
        f16_gate_up: false,
        optimizer_kind: OptimizerKind::AdamW4Bit,
        q4_embeddings: true,
        tie_embeddings: true,
        max_host_ram_bytes: None,
        arch: TargetArch::Sm61,
        inference_only: false,
        skip_weight_init: false,
        qk_norm: false,
    }
}

#[test]
fn test_new_kernels_zero_spills_sm61_and_sm52() {
    let ctx = DeviceContext::new(0).expect("CUDA device 0");
    for target in [TargetArch::Sm61, TargetArch::Sm52] {
        let sw_ce = SparseWeightedCeFwdBwdKernel::compile(&ctx, target).unwrap();
        let st = sw_ce.jit_stats();
        assert_eq!(st.spill_stores_bytes, Some(0), "sw_ce stores {target:?}");
        assert_eq!(st.spill_loads_bytes, Some(0), "sw_ce loads {target:?}");
        assert_eq!(st.stack_frame_bytes, Some(0), "sw_ce stack {target:?}");

        let f32_f16 = F32ToF16Kernel::compile(&ctx, target).unwrap();
        let st = f32_f16.jit_stats();
        assert_eq!(st.spill_stores_bytes, Some(0), "f32_to_f16 stores {target:?}");
        assert_eq!(st.spill_loads_bytes, Some(0), "f32_to_f16 loads {target:?}");
        assert_eq!(st.stack_frame_bytes, Some(0), "f32_to_f16 stack {target:?}");

        let f16_f32 = F16ToF32ScaleKernel::compile(&ctx, target).unwrap();
        let st = f16_f32.jit_stats();
        assert_eq!(st.spill_stores_bytes, Some(0), "f16_to_f32 stores {target:?}");
        assert_eq!(st.spill_loads_bytes, Some(0), "f16_to_f32 loads {target:?}");
        assert_eq!(st.stack_frame_bytes, Some(0), "f16_to_f32 stack {target:?}");

        let rope_kv = RopeSplitKvAppendF16Kernel::compile(&ctx, target).unwrap();
        let st = rope_kv.jit_stats();
        assert_eq!(st.spill_stores_bytes, Some(0), "rope_kv stores {target:?}");
        assert_eq!(st.spill_loads_bytes, Some(0), "rope_kv loads {target:?}");
        assert_eq!(st.stack_frame_bytes, Some(0), "rope_kv stack {target:?}");

        for hd in [64u32, 128u32] {
            let dec = DecodeAttnGqaF16KvKernel::compile(&ctx, target, hd).unwrap();
            let st = dec.jit_stats();
            assert_eq!(st.spill_stores_bytes, Some(0), "decode d={hd} stores {target:?}");
            assert_eq!(st.spill_loads_bytes, Some(0), "decode d={hd} loads {target:?}");
            assert_eq!(st.stack_frame_bytes, Some(0), "decode d={hd} stack {target:?}");
        }
    }
}

#[test]
fn test_sparse_weighted_ce_gpu_vs_cpu_ref() {
    let ctx = DeviceContext::new(0).expect("CUDA device 0");
    let stream = ctx.compute_stream();
    let kernel = SparseWeightedCeFwdBwdKernel::compile(&ctx, TargetArch::Sm61).unwrap();

    for vocab in [256usize, 259usize] {
        let t = 8usize;
        let logits_init: Vec<f32> = (0..t * vocab)
            .map(|i| (((i * 37 + 11) % 211) as f32 / 105.0 - 1.0) * 3.0)
            .collect();
        let targets: Vec<u32> = vec![
            0,
            IGNORE_TARGET_ID,
            (vocab - 1) as u32,
            17,
            IGNORE_TARGET_ID,
            42,
            5,
            123,
        ];
        let weights: Vec<f32> = vec![0.25, 0.9, -0.5, 0.0, -1.2, 0.75, -0.125, 0.5];

        let mut ref_dlogits = logits_init.clone();
        let (ref_loss, ref_lps, ref_ents) =
            sparse_weighted_ce_cpu_ref(&mut ref_dlogits, &targets, &weights, vocab, true);

        let mut arena = VramArena::new(&ctx, 1024 * 1024).unwrap();
        let s_logits = arena.alloc_aligned(logits_init.len() * 4).unwrap();
        let s_targets = arena.alloc_aligned(t * 4).unwrap();
        let s_weights = arena.alloc_aligned(t * 4).unwrap();
        let s_lps = arena.alloc_aligned(t * 4).unwrap();
        let s_ents = arena.alloc_aligned(t * 4).unwrap();
        let s_loss = arena.alloc_aligned(4).unwrap();

        let logits_bytes: Vec<u8> = logits_init.iter().flat_map(|x| x.to_le_bytes()).collect();
        let tgt_bytes: Vec<u8> = targets.iter().flat_map(|x| x.to_le_bytes()).collect();
        let w_bytes: Vec<u8> = weights.iter().flat_map(|x| x.to_le_bytes()).collect();

        arena.memset_zero_async(s_loss, stream).unwrap();
        unsafe {
            arena.copy_htod_async(s_logits, &logits_bytes, stream).unwrap();
            arena.copy_htod_async(s_targets, &tgt_bytes, stream).unwrap();
            arena.copy_htod_async(s_weights, &w_bytes, stream).unwrap();
        }

        kernel
            .launch(
                &arena,
                stream,
                s_logits,
                s_targets,
                s_weights,
                s_lps,
                s_ents,
                s_loss,
                t as u32,
                vocab as u32,
                true,
            )
            .unwrap();

        let mut out_loss = [0u8; 4];
        let mut out_lps = vec![0u8; t * 4];
        let mut out_ents = vec![0u8; t * 4];
        let mut out_dlogits = vec![0u8; logits_init.len() * 4];
        unsafe {
            arena.copy_dtoh_async(&mut out_loss, s_loss, stream).unwrap();
            arena.copy_dtoh_async(&mut out_lps, s_lps, stream).unwrap();
            arena.copy_dtoh_async(&mut out_ents, s_ents, stream).unwrap();
            arena
                .copy_dtoh_async(&mut out_dlogits, s_logits, stream)
                .unwrap();
        }
        stream.synchronize().unwrap();

        let gpu_loss = f32::from_le_bytes(out_loss);
        assert!(
            (gpu_loss - ref_loss).abs() < 1e-4,
            "vocab={vocab} loss mismatch: gpu={gpu_loss} cpu={ref_loss}"
        );
        for i in 0..t {
            let lp = f32::from_le_bytes(out_lps[i * 4..i * 4 + 4].try_into().unwrap());
            let ent = f32::from_le_bytes(out_ents[i * 4..i * 4 + 4].try_into().unwrap());
            assert!(
                (lp - ref_lps[i]).abs() < 1e-4,
                "vocab={vocab} lp[{i}] gpu={lp} cpu={}",
                ref_lps[i]
            );
            assert!(
                (ent - ref_ents[i]).abs() < 1e-4,
                "vocab={vocab} ent[{i}] gpu={ent} cpu={}",
                ref_ents[i]
            );
        }
        let max_dl_err = out_dlogits
            .as_chunks::<4>()
            .0
            .iter()
            .zip(ref_dlogits.iter())
            .map(|(b, &r)| (f32::from_le_bytes(*b) - r).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_dl_err < 1e-4,
            "vocab={vocab} max d_logits err {max_dl_err}"
        );
    }
}

#[test]
fn test_eval_logprobs_and_masked_sft_and_host_accum_tiled() {
    let ctx = DeviceContext::new(0).expect("CUDA device 0");

    // Verify SmolLM3-3B CPU planner first
    let smol = Transformer4BitConfig::preset_smollm3_3b(1, 1024, TargetArch::Sm61);
    let mem = plan_transformer_memory(&smol).unwrap();
    let (total_p, _, _) = smol.param_count();
    assert!(total_p > 3_000_000_000 && total_p < 3_150_000_000, "params={total_p}");
    assert!(
        mem.vram.total_vram_bytes < 6_000_000_000,
        "SmolLM3-3B VRAM too high: {} bytes",
        mem.vram.total_vram_bytes
    );

    // Check untiled vs tiled Region 3 VRAM savings on SmolLM3-3B (where Phase_LM dominates)
    let smol_untiled = smol.with_lm_head_vocab_tile(0);
    let mem_smol_untiled = plan_transformer_memory(&smol_untiled).unwrap();
    assert!(
        mem.vram.region3_transient_bytes + 600_000_000 < mem_smol_untiled.vram.region3_transient_bytes,
        "expected >600 MB Region 3 savings from lm_head_vocab_tile: tiled={} vs untiled={}",
        mem.vram.region3_transient_bytes,
        mem_smol_untiled.vram.region3_transient_bytes
    );

    // Tiled vocab + chunked tokens + HostFp16GradAccum + tied Q4 embeddings
    let cfg = tiny_smollm3_cfg(256, 16, 8, 64);
    let mut engine = Transformer4BitEngine::new(&ctx, cfg).unwrap();

    let tokens: Vec<u32> = (0..16).map(|i| (i * 7 + 3) % 256).collect();
    let targets_full: Vec<u32> = (0..16).map(|i| ((i + 1) * 7 + 3) % 256).collect();

    // 1. eval_token_logprobs unmasked == eval_loss
    let loss_std = engine.eval_loss(&ctx, &tokens, &targets_full).unwrap();
    let lp_res = engine
        .eval_token_logprobs(&ctx, &tokens, &targets_full)
        .unwrap();
    assert_eq!(lp_res.valid_tokens, 16);
    assert!(
        (lp_res.mean_loss - loss_std).abs() < 1e-4,
        "eval_token_logprobs {} vs eval_loss {}",
        lp_res.mean_loss,
        loss_std
    );

    // 2. Masked targets (prompt 0..8 ignored, assistant 8..16 trained)
    let mut targets_masked = targets_full.clone();
    for slot in targets_masked.iter_mut().take(8) {
        *slot = IGNORE_TARGET_ID;
    }
    let masked_eval = engine
        .eval_token_logprobs(&ctx, &tokens, &targets_masked)
        .unwrap();
    assert_eq!(masked_eval.valid_tokens, 8);
    for i in 0..8 {
        assert_eq!(masked_eval.logprobs[i], 0.0);
        assert_eq!(masked_eval.entropies[i], 0.0);
    }
    let manual_masked_loss: f32 = -masked_eval.logprobs[8..16].iter().sum::<f32>() / 8.0;
    assert!((masked_eval.mean_loss - manual_masked_loss).abs() < 1e-4);

    // 3. HostFp16GradAccum multi-microbatch training with global L2 clipping & tiled w_lm
    let host_bytes = engine.init_host_grad_accum(&ctx, Some(64 * 1024 * 1024)).unwrap();
    assert!(host_bytes > 0);
    assert!(engine.has_host_grad_accum());

    let init_masked_loss = engine
        .eval_loss_masked(&ctx, &tokens, &targets_masked)
        .unwrap();
    let mut saw_clip = false;
    for step in 1..=20u32 {
        let r1 = engine
            .accumulate_microbatch(&ctx, &tokens, &targets_masked, None)
            .unwrap();
        let r2 = engine
            .accumulate_microbatch(&ctx, &tokens, &targets_masked, None)
            .unwrap();
        assert_eq!(engine.accumulated_microbatches(), 2);
        assert!(r1.loss.is_finite() && r2.loss.is_finite());

        let opt = AdamWParams {
            lr: 3e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            step,
            grad_scale: 1.0,
            rng_seed: step.wrapping_mul(997),
        };
        let apply = engine
            .apply_accumulated_grads(&ctx, opt, 0.5, Some(1.0))
            .unwrap();
        assert_eq!(apply.microbatches, 2);
        assert_eq!(engine.accumulated_microbatches(), 0);
        assert!(apply.raw_grad_norm.is_finite() && apply.raw_grad_norm > 0.0);
        if apply.clipped {
            saw_clip = true;
            assert!(apply.scaled_grad_norm > 1.0);
        }
    }
    let final_masked_loss = engine
        .eval_loss_masked(&ctx, &tokens, &targets_masked)
        .unwrap();
    assert!(
        final_masked_loss < init_masked_loss - 0.5,
        "masked SFT host-accum failed to converge: {init_masked_loss} -> {final_masked_loss}"
    );
    assert!(saw_clip, "expected global L2 norm clipping to engage at least once");

    // 4. Verify single-step train_step_weighted works cleanly when T <= chunk_t
    let cfg_single = tiny_smollm3_cfg(256, 8, 8, 64);
    let mut eng_single = Transformer4BitEngine::new(&ctx, cfg_single).unwrap();
    let rl_weights = vec![0.0, 0.0, 0.0, 0.0, 0.25, -0.1, 0.25, 0.25];
    let res = eng_single
        .train_step_weighted(
            &ctx,
            &tokens[..8],
            &targets_masked[4..12],
            &rl_weights,
            AdamWParams {
                lr: 1e-3,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.0,
                step: 1,
                grad_scale: 1.0,
                rng_seed: 77,
            },
        )
        .unwrap();
    assert!(res.loss.is_finite());
    assert_eq!(res.valid_tokens, 4);

    // 5. Verify all newly compiled lazy kernels on engine have 0 spills
    for st in engine.jit_kernel_stats() {
        assert_eq!(st.jit_stats.spill_stores_bytes, Some(0), "spill stores in {}", st.name);
        assert_eq!(st.jit_stats.spill_loads_bytes, Some(0), "spill loads in {}", st.name);
        assert_eq!(st.jit_stats.stack_frame_bytes, Some(0), "stack bytes in {}", st.name);
    }
}

#[test]
fn test_decode_kv_cache_parity_rope_and_nope() {
    let ctx = DeviceContext::new(0).expect("CUDA device 0");
    // 4 layers, alternating RoPE (0, 2) and NoPE (1, 3), head_dim = 128, GQA 4Q/2KV
    let cfg = Transformer4BitConfig {
        vocab_size: 128,
        n_layers: 4,
        d_model: 256,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 128,
        d_ffn: 512,
        q4_group_size: 32,
        batch_size: 1,
        seq_len: 16,
        lm_head_chunk_tokens: 16,
        lm_head_vocab_tile: 0,
        num_slots: 1,
        rms_eps: 1e-6,
        rope_theta: 5_000_000.0,
        no_rope_layer_interval: Some(2),
        checkpoint_layers: true,
        remat_policy: Some(RematPolicy::Full),
        streaming_optimizer: true,
        f16_residual: false, // FP32 residual so eval_token_logprobs and decode match tightly!
        f16_gate_up: false,
        optimizer_kind: OptimizerKind::AdamW4Bit,
        q4_embeddings: true,
        tie_embeddings: true,
        max_host_ram_bytes: None,
        arch: TargetArch::Sm61,
        inference_only: false,
        skip_weight_init: false,
        qk_norm: false,
    };
    let mut engine = Transformer4BitEngine::new(&ctx, cfg).unwrap();

    // Two prompts of DIFFERENT lengths (5 and 9), greedy decode 6 tokens
    let p0: Vec<u32> = vec![1, 17, 42, 99, 5];
    let p1: Vec<u32> = vec![3, 8, 12, 77, 100, 14, 65, 2, 19];
    let gen_cfg = GenerateConfig {
        max_new_tokens: 6,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        stop_token_ids: Vec::new(),
        seed: 123,
        max_kv_len: 0,
    };
    let out = engine
        .generate_batch(&ctx, &[&p0, &p1], &gen_cfg)
        .unwrap();
    assert_eq!(out.sequences.len(), 2);
    assert_eq!(out.sequences[0].len(), 6);
    assert_eq!(out.sequences[1].len(), 6);
    assert!(out.kv_cache_bytes >= kv_cache_bytes(4, 2, 15, 1, 128));

    // Compare each generated token's returned KV-cache logprob against full-sequence eval_token_logprobs!
    for (b, prompt) in [&p0, &p1].iter().enumerate() {
        let mut full_seq = (*prompt).clone();
        full_seq.extend_from_slice(&out.sequences[b]);
        // Pad to engine.seq_len = 16 for eval_token_logprobs (masked beyond full_seq.len() - 1)
        let mut tok_in = vec![0u32; 16];
        let mut tgt_in = vec![IGNORE_TARGET_ID; 16];
        let n = full_seq.len() - 1;
        tok_in[..n].copy_from_slice(&full_seq[..n]);
        tgt_in[..n].copy_from_slice(&full_seq[1..=n]);
        let eval = engine.eval_token_logprobs(&ctx, &tok_in, &tgt_in).unwrap();
        for (k, &gen_lp) in out.token_logprobs[b].iter().enumerate() {
            let pos = prompt.len() - 1 + k;
            let eval_lp = eval.logprobs[pos];
            assert!(
                (gen_lp - eval_lp).abs() < 5e-3,
                "seq {b} gen step {k} (pos {pos}): kv_decode lp={gen_lp} vs full_eval lp={eval_lp}"
            );
        }
    }

    // Overflow prefill test: prompt length 20 > engine.seq_len (16)!
    let long_prompt: Vec<u32> = (0..20).map(|i| (i * 5 + 1) % 128).collect();
    let stoch_cfg = GenerateConfig {
        max_new_tokens: 5,
        temperature: 0.8,
        top_k: 20,
        top_p: 0.9,
        repetition_penalty: 1.15,
        stop_token_ids: vec![127],
        seed: 999,
        max_kv_len: 32,
    };
    let out_long = engine
        .generate_batch(&ctx, &[&long_prompt], &stoch_cfg)
        .unwrap();
    assert!(!out_long.sequences[0].is_empty() && out_long.sequences[0].len() <= 5);
    assert!(out_long.token_logprobs[0].iter().all(|x| x.is_finite() && *x <= 0.0));
}

#[test]
fn test_smollm3_checkpoint_v2_bf16_sharded_import_and_gguf_export() {
    let ctx = DeviceContext::new(0).expect("CUDA device 0");
    let dir = unique_tmp_dir("smollm3_interop");
    let cfg = tiny_smollm3_cfg(256, 8, 8, 0);
    let mut engine = Transformer4BitEngine::new(&ctx, cfg).unwrap();

    let tokens: Vec<u32> = (0..8).map(|i| (i * 11 + 2) % 256).collect();
    let targets: Vec<u32> = (0..8).map(|i| ((i + 1) * 11 + 2) % 256).collect();
    let orig_loss = engine.eval_loss(&ctx, &tokens, &targets).unwrap();

    let stream = ctx.compute_stream();

    // 1. Checkpoint v2 roundtrip preserves no_rope_layer_interval!
    let ckpt_path = dir.join("smol.ckpt");
    let meta = TrainingCheckpointMeta::new(1, 42);
    engine.save_checkpoint(&ckpt_path, &meta, stream).unwrap();
    let mut engine2 = Transformer4BitEngine::new(&ctx, cfg).unwrap();
    let loaded = engine2.load_checkpoint(&ckpt_path, stream).unwrap();
    assert_eq!(loaded.header.arch.no_rope_layer_interval, Some(2));
    let ckpt_loss = engine2.eval_loss(&ctx, &tokens, &targets).unwrap();
    assert!((ckpt_loss - orig_loss).abs() < 1e-6);

    // 2. BF16 Safetensors export -> split into 2 HF shards + index.json -> import_safetensors_dir
    let st_dir = dir.join("hf_bf16");
    fs::create_dir_all(&st_dir).unwrap();
    let single_path = st_dir.join("model.safetensors");
    let opts = SafetensorsExportOptions::new(SafetensorsDType::BF16);
    engine
        .export_safetensors(&single_path, &opts, stream)
        .unwrap();
    let cfg_json = engine.hf_config_json();
    assert!(cfg_json.contains("SmolLM3ForCausalLM"));
    assert!(cfg_json.contains("\"no_rope_layer_interval\": 2"));

    // Read single model.safetensors and repackage into 2 shards + model.safetensors.index.json
    let single_bytes = fs::read(&single_path).unwrap();
    let hdr_len = u64::from_le_bytes(single_bytes[0..8].try_into().unwrap()) as usize;
    let hdr_info = xla_codegen::read_safetensors_header(&single_path).unwrap();
    let data_base = 8 + hdr_len;

    let sharded_dir = dir.join("hf_bf16_sharded");
    fs::create_dir_all(&sharded_dir).unwrap();
    let names: Vec<String> = hdr_info.tensors.keys().cloned().collect();
    let mid = names.len() / 2;
    let shard_names = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ];
    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    for (si, slice) in [&names[..mid], &names[mid..]].iter().enumerate() {
        let mut payload = Vec::new();
        let mut meta_parts = Vec::new();
        for name in *slice {
            let info = &hdr_info.tensors[name];
            let s = data_base + info.data_offsets.0 as usize;
            let e = data_base + info.data_offsets.1 as usize;
            let new_s = payload.len();
            payload.extend_from_slice(&single_bytes[s..e]);
            let new_e = payload.len();
            let shape_str = info
                .shape
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(",");
            meta_parts.push(format!(
                "\"{name}\":{{\"dtype\":\"{}\",\"shape\":[{shape_str}],\"data_offsets\":[{new_s},{new_e}]}}",
                info.dtype
            ));
            weight_map.insert(name.clone(), shard_names[si].to_string());
        }
        let mut shard_hdr = format!("{{{}}}", meta_parts.join(","));
        while !shard_hdr.len().is_multiple_of(8) {
            shard_hdr.push(' ');
        }
        let mut out_bytes = Vec::with_capacity(8 + shard_hdr.len() + payload.len());
        out_bytes.extend_from_slice(&(shard_hdr.len() as u64).to_le_bytes());
        out_bytes.extend_from_slice(shard_hdr.as_bytes());
        out_bytes.extend_from_slice(&payload);
        fs::write(sharded_dir.join(shard_names[si]), &out_bytes).unwrap();
    }
    let wm_entries: Vec<String> = weight_map
        .iter()
        .map(|(k, v)| format!("\"{k}\":\"{v}\""))
        .collect();
    let index_json = format!(
        "{{\"metadata\":{{\"total_size\":{}}},\"weight_map\":{{{}}}}}",
        single_bytes.len(),
        wm_entries.join(",")
    );
    fs::write(sharded_dir.join("model.safetensors.index.json"), index_json).unwrap();

    let mut engine3 = Transformer4BitEngine::new(&ctx, cfg).unwrap();
    engine3
        .import_safetensors_dir(&sharded_dir, true, stream)
        .unwrap();
    let imported_loss = engine3.eval_loss(&ctx, &tokens, &targets).unwrap();
    assert!(
        (imported_loss - orig_loss).abs() < 0.05,
        "sharded BF16 import loss {imported_loss} drifted from orig {orig_loss}"
    );

    // 3. GGUF v3 smollm3 + BPE tokenizer metadata export
    let gguf_path = dir.join("smollm3_tiny.gguf");
    let tokens_vocab: Vec<String> = (0..256).map(|i| format!("tok_{i}")).collect();
    let token_types = vec![1i32; 256];
    let bpe_tok = GgufTokenizerMeta::from_bpe(
        tokens_vocab,
        vec!["a b".to_string()],
        Some(token_types),
        Some(0),
        Some(1),
        Some(2),
        Some("llama-bpe".to_string()),
        None,
    );
    let gguf_opts = GgufExportOptions::new(GgufExportDType::Q4_0)
        .with_model_name("smollm3-tiny-test")
        .with_tokenizer(bpe_tok);
    engine.export_gguf(&gguf_path, &gguf_opts, stream).unwrap();

    let info = read_gguf_info(&gguf_path).unwrap();
    let get_meta = |k: &str| {
        info.metadata
            .iter()
            .find(|(mk, _)| mk == k)
            .map(|(_, mv)| mv)
    };
    assert_eq!(
        get_meta("general.architecture"),
        Some(&GgufMetadataValue::String("smollm3".into()))
    );
    assert_eq!(
        get_meta("smollm3.rope.no_rope_layer_step"),
        Some(&GgufMetadataValue::UInt32(2))
    );
    assert_eq!(
        get_meta("tokenizer.ggml.model"),
        Some(&GgufMetadataValue::String("gpt2".into()))
    );

    let _ = fs::remove_dir_all(&dir);
}
