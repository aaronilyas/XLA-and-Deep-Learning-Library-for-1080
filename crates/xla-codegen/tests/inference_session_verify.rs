//! GPU integration verification for:
//! 1. `ChunkedCausalAttnGqaF16KvKernel` (sm_61 & sm_52 zero-spill JIT + CPU-ref numerical parity)
//! 2. True zero-optimizer `inference_only` mode on `Transformer4BitEngine`
//! 3. Persistent prefix-cached streaming `DecodeSession` (parity, LCP reuse, chunked prefill,
//!    pinned prefix `truncate` / `compact_suffix`, and `export_raw_weights` / `import_raw_weights`)

use xla_codegen::{
    chunked_causal_attn_gqa_f16kv_cpu_ref, plan_transformer_memory,
    rope_split_kv_append_f16_cpu_ref, AdamWParams, ChunkedCausalAttnGqaF16KvKernel,
    ChunkedCausalAttnGqaF16KvLaunchArgs, DecodeSession, GenerateConfig, LoadCheckpointOptions,
    OptimizerKind, RematPolicy, RopeSplitKvAppendF16Kernel, RopeSplitKvAppendLaunchArgs,
    SampleConfig, TargetArch, Transformer4BitConfig, Transformer4BitEngine,
};
use xla_runtime::{DeviceContext, VramArena};

fn tiny_nope_gqa_cfg(seq_len: usize, f16_residual: bool, f16_gate_up: bool) -> Transformer4BitConfig {
    Transformer4BitConfig {
        vocab_size: 128,
        n_layers: 4,
        d_model: 128,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 64,
        d_ffn: 256,
        q4_group_size: 32,
        batch_size: 1,
        seq_len,
        rope_theta: 5_000_000.0,
        rms_eps: 1e-6,
        checkpoint_layers: true,
        remat_policy: Some(RematPolicy::Full),
        streaming_optimizer: true,
        f16_gate_up,
        f16_residual,
        optimizer_kind: OptimizerKind::AdamW4Bit,
        q4_embeddings: true,
        tie_embeddings: true,
        max_host_ram_bytes: None,
        no_rope_layer_interval: Some(2),
        lm_head_vocab_tile: 0,
        lm_head_chunk_tokens: seq_len,
        num_slots: 1,
        arch: TargetArch::Sm61,
        inference_only: false,
        skip_weight_init: false,
        qk_norm: false,
    }
}

fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i.wrapping_mul(37).wrapping_add(seed * 101 + 13)) % 1009) as f32;
            (x / 504.0 - 1.0) * scale
        })
        .collect()
}

fn f32_to_le_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u16_to_le_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn test_chunked_causal_attn_jit_zero_spills_and_gpu_parity() {
    let ctx = DeviceContext::new(0).expect("CUDA device 0");
    let stream = ctx.compute_stream();

    // 1. Audit zero spills and zero stack frame on BOTH sm_61 and sm_52 for D=64 and D=128
    for target in [TargetArch::Sm61, TargetArch::Sm52] {
        for head_dim in [64u32, 128u32] {
            let k = ChunkedCausalAttnGqaF16KvKernel::compile(&ctx, target, head_dim)
                .unwrap_or_else(|e| panic!("compile chunked_attn {target} D={head_dim}: {e}"));
            let st = k.jit_stats();
            assert_eq!(
                st.spill_stores_bytes,
                Some(0),
                "chunked_attn {target} D={head_dim} spill stores"
            );
            assert_eq!(
                st.spill_loads_bytes,
                Some(0),
                "chunked_attn {target} D={head_dim} spill loads"
            );
            assert_eq!(
                st.stack_frame_bytes,
                Some(0),
                "chunked_attn {target} D={head_dim} stack frame"
            );
        }
    }

    // 2. Numerical parity vs pure-CPU ref for D=64 and D=128 with GQA 16Q/4KV,
    //    both at pos_offset == 0 (initial chunk) and pos_offset > 0 (continuation chunk)
    let rope_k = RopeSplitKvAppendF16Kernel::compile(&ctx, TargetArch::Sm61).unwrap();
    let n_heads = 16usize;
    let n_kv_heads = 4usize;
    let max_seq = 32usize;
    let rope_theta = 500_000.0f32;

    for &head_dim in &[64usize, 128usize] {
        let chunk_k =
            ChunkedCausalAttnGqaF16KvKernel::compile(&ctx, TargetArch::Sm61, head_dim as u32)
                .unwrap();
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let qkv_dim = (n_heads + 2 * n_kv_heads) * head_dim;
        let total_t = 13usize;
        let full_qkv = det_f32(total_t * qkv_dim, head_dim + 7, 0.9);

        let mut work_arena = VramArena::new(&ctx, 16 * 1024 * 1024).unwrap();
        let kv_tensor_bytes = max_seq * n_kv_heads * head_dim * 2;
        let mut kv_arena = VramArena::new(&ctx, 4 * 1024 * 1024).unwrap();
        let s_k_cache = kv_arena.alloc_aligned(kv_tensor_bytes).unwrap();
        let s_v_cache = kv_arena.alloc_aligned(kv_tensor_bytes).unwrap();

        // Poison KV caches with NaN (0x7E00) so any causal mask / bounds bug fails loudly
        let poison = u16_to_le_bytes(&vec![0x7E00u16; max_seq * n_kv_heads * head_dim]);
        unsafe {
            kv_arena.copy_htod_async(s_k_cache, &poison, stream).unwrap();
            kv_arena.copy_htod_async(s_v_cache, &poison, stream).unwrap();
        }
        stream.synchronize().unwrap();

        let mut cpu_k = vec![0x7E00u16; max_seq * n_kv_heads * head_dim];
        let mut cpu_v = vec![0x7E00u16; max_seq * n_kv_heads * head_dim];

        // Prefill in 3 uneven chunks: [0..5), [5..10), [10..13)
        for &(pos_offset, cur_t) in &[(0usize, 5usize), (5, 5), (10, 3)] {
            let chunk_qkv = &full_qkv[pos_offset * qkv_dim..(pos_offset + cur_t) * qkv_dim];
            let cpu_q = rope_split_kv_append_f16_cpu_ref(
                chunk_qkv,
                &mut cpu_k,
                &mut cpu_v,
                1,
                cur_t,
                pos_offset,
                None,
                max_seq,
                n_heads,
                n_kv_heads,
                head_dim,
                rope_theta,
                true,
            )
            .unwrap();
            let cpu_out = chunked_causal_attn_gqa_f16kv_cpu_ref(
                &cpu_q,
                &cpu_k,
                &cpu_v,
                cur_t,
                pos_offset,
                max_seq,
                n_heads,
                n_kv_heads,
                head_dim,
                scale,
            )
            .unwrap();

            work_arena.reset();
            let s_qkv = work_arena.alloc_aligned(chunk_qkv.len() * 4).unwrap();
            let s_q = work_arena
                .alloc_aligned(cur_t * n_heads * head_dim * 4)
                .unwrap();
            let s_out = work_arena
                .alloc_aligned(cur_t * n_heads * head_dim * 4)
                .unwrap();
            let qkv_bytes = f32_to_le_bytes(chunk_qkv);
            unsafe {
                work_arena
                    .copy_htod_async(s_qkv, &qkv_bytes, stream)
                    .unwrap();
            }

            let mut rope_args = RopeSplitKvAppendLaunchArgs::new(
                s_qkv,
                s_q,
                s_k_cache,
                s_v_cache,
                1,
                cur_t as u32,
                pos_offset as u32,
                max_seq as u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
            );
            rope_args.rope_theta = rope_theta;
            rope_args.apply_rope = 1;
            rope_k
                .launch_split_arenas(&work_arena, &kv_arena, stream, &rope_args)
                .unwrap();

            let ca_args = ChunkedCausalAttnGqaF16KvLaunchArgs::new(
                s_q,
                s_k_cache,
                s_v_cache,
                s_out,
                cur_t as u32,
                pos_offset as u32,
                max_seq as u32,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
            );
            chunk_k
                .launch_split_arenas(&work_arena, &kv_arena, stream, &ca_args)
                .unwrap();

            let mut out_bytes = vec![0u8; cur_t * n_heads * head_dim * 4];
            unsafe {
                work_arena
                    .copy_dtoh_async(&mut out_bytes, s_out, stream)
                    .unwrap();
            }
            stream.synchronize().unwrap();

            let gpu_out: Vec<f32> = out_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();

            let mut max_err = 0.0f32;
            for (&g, &c) in gpu_out.iter().zip(cpu_out.iter()) {
                assert!(g.is_finite(), "non-finite GPU output D={head_dim}");
                max_err = max_err.max((g - c).abs());
            }
            assert!(
                max_err < 2e-3,
                "chunked_causal_attn D={head_dim} pos_offset={pos_offset} cur_t={cur_t} max_err={max_err:.3e}"
            );
        }
    }
}

#[test]
fn test_inference_only_vram_guards_and_bulk_weight_roundtrip() {
    let ctx = DeviceContext::new(0).expect("CUDA device 0");
    let stream = ctx.compute_stream();

    let train_cfg = tiny_nope_gqa_cfg(16, true, true);
    let inf_cfg = train_cfg.with_inference_only(true);

    let planned_inf = plan_transformer_memory(&inf_cfg).unwrap();
    let mut train_eng = Transformer4BitEngine::new(&ctx, train_cfg).unwrap();
    let mut inf_eng = Transformer4BitEngine::new(&ctx, inf_cfg).unwrap();

    // 1. Exact VRAM stats match planner & zero grads/optimizer
    assert_eq!(planned_inf, inf_eng.memory_stats());
    let st_inf = inf_eng.vram_stats();
    let st_train = train_eng.vram_stats();
    assert_eq!(st_inf.region1_weights_bytes, st_train.region1_weights_bytes);
    assert_eq!(inf_eng.region1_weights_bytes(), st_train.region1_weights_bytes);
    assert_eq!(st_inf.region1_grad_bytes, 0);
    assert_eq!(st_inf.region1_opt_bytes, 0);
    assert_eq!(inf_eng.memory_stats().host_opt_bytes, 0);
    assert_eq!(inf_eng.memory_stats().host_staging_bytes, 0);
    assert!(st_inf.region2_saved_bytes < st_train.region2_saved_bytes);
    assert!(st_inf.region3_transient_bytes < st_train.region3_transient_bytes);
    assert!(!inf_eng.has_persistent_grads());

    // 2. Zero spills & zero stack on all compiled kernels in inference_only engine
    for ks in inf_eng.jit_kernel_stats() {
        assert_eq!(ks.jit_stats.spill_stores_bytes, Some(0), "spill_stores {}", ks.name);
        assert_eq!(ks.jit_stats.spill_loads_bytes, Some(0), "spill_loads {}", ks.name);
        assert_eq!(ks.jit_stats.stack_frame_bytes, Some(0), "stack {}", ks.name);
    }

    // 3. Guarded training / optimizer methods reject cleanly
    let tokens: Vec<u32> = (0..16).map(|i| (i * 5 + 1) % 128).collect();
    let targets: Vec<u32> = (0..16).map(|i| ((i + 1) * 5 + 1) % 128).collect();
    let weights_one = vec![1.0f32 / 16.0; 16];
    let opt = AdamWParams {
        lr: 2e-3,
        step: 1,
        rng_seed: 17,
        ..AdamWParams::default()
    };
    assert!(inf_eng.train_step(&ctx, &tokens, &targets, opt).is_err());
    assert!(inf_eng.train_step_profiled(&ctx, &tokens, &targets, opt).is_err());
    assert!(inf_eng
        .train_step_weighted(&ctx, &tokens, &targets, &weights_one, opt)
        .is_err());
    assert!(inf_eng.forward_backward(&ctx, &tokens, &targets).is_err());
    assert!(inf_eng.init_host_grad_accum(&ctx, None).is_err());
    assert!(inf_eng.upload_optimizer_state("w_lm", &[], &[], stream).is_err());
    assert!(inf_eng.download_optimizer_state("w_lm", stream).is_err());

    // 4. eval_loss and eval_token_logprobs match training engine bit-for-bit!
    let loss_train = train_eng.eval_loss(&ctx, &tokens, &targets).unwrap();
    let loss_inf = inf_eng.eval_loss(&ctx, &tokens, &targets).unwrap();
    assert!(
        (loss_train - loss_inf).abs() < 1e-6,
        "eval_loss mismatch train={loss_train} vs inf={loss_inf}"
    );
    let lp_train = train_eng
        .eval_token_logprobs(&ctx, &tokens, &targets)
        .unwrap();
    let lp_inf = inf_eng
        .eval_token_logprobs(&ctx, &tokens, &targets)
        .unwrap();
    assert!((lp_train.mean_loss - lp_inf.mean_loss).abs() < 1e-6);
    for (a, b) in lp_train.logprobs.iter().zip(lp_inf.logprobs.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    // 5. Mutate training weights by running 3 train steps, then verify bit-exact bulk weight
    //    roundtrip via export_raw_weights -> import_raw_weights (with skip_weight_init=true)
    //    into BOTH inference_only and training engines!
    for step in 1..=3u32 {
        let mut s_opt = opt;
        s_opt.step = step;
        s_opt.rng_seed = step * 99;
        let _ = train_eng.train_step(&ctx, &tokens, &targets, s_opt).unwrap();
    }
    let trained_loss = train_eng.eval_loss(&ctx, &tokens, &targets).unwrap();
    let raw_weights = train_eng.export_raw_weights(stream).unwrap();
    assert_eq!(raw_weights.len(), train_eng.region1_weights_bytes());

    // Wrong length rejected
    assert!(inf_eng
        .import_raw_weights(&raw_weights[..raw_weights.len() - 4], stream)
        .is_err());

    // Roundtrip into fresh skip_weight_init inference_only engine
    let mut inf_fast =
        Transformer4BitEngine::new(&ctx, inf_cfg.with_skip_weight_init(true)).unwrap();
    inf_fast.import_raw_weights(&raw_weights, stream).unwrap();
    assert_eq!(inf_fast.export_raw_weights(stream).unwrap(), raw_weights);
    let inf_fast_loss = inf_fast.eval_loss(&ctx, &tokens, &targets).unwrap();
    assert!(
        (inf_fast_loss - trained_loss).abs() < 1e-6,
        "bulk weight roundtrip into inference_only mismatch: {inf_fast_loss} vs {trained_loss}"
    );

    // Roundtrip into fresh skip_weight_init training engine
    let mut train_fast =
        Transformer4BitEngine::new(&ctx, train_cfg.with_skip_weight_init(true)).unwrap();
    train_fast.import_raw_weights(&raw_weights, stream).unwrap();
    assert_eq!(train_fast.export_raw_weights(stream).unwrap(), raw_weights);
    let train_fast_loss = train_fast.eval_loss(&ctx, &tokens, &targets).unwrap();
    assert!((train_fast_loss - trained_loss).abs() < 1e-6);
    // Optimizer state on imported training engine must be zeroed
    let (m_bytes, v_bytes) = train_fast
        .download_optimizer_state("layers.0.gamma1", stream)
        .unwrap();
    assert!(m_bytes.iter().all(|&b| b == 0));
    assert!(v_bytes.iter().all(|&b| b == 0));

    // 6. save_weights / load_weights / load_checkpoint_with_options(weights_only) work on inference_only
    let tmp_path = std::env::temp_dir().join(format!(
        "xla_inf_only_weights_{}.xla1080c",
        std::process::id()
    ));
    let _hdr = inf_fast.save_weights(&tmp_path, stream).unwrap();
    let mut inf_from_disk =
        Transformer4BitEngine::new(&ctx, inf_cfg.with_skip_weight_init(true)).unwrap();
    let loaded = inf_from_disk
        .load_checkpoint_with_options(&tmp_path, LoadCheckpointOptions::weights_only(), stream)
        .unwrap();
    assert!(!loaded.loaded_optimizer_state);
    assert_eq!(
        inf_from_disk.export_raw_weights(stream).unwrap(),
        raw_weights
    );
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn test_decode_session_parity_lcp_chunked_and_pinned_compaction() {
    let ctx = DeviceContext::new(0).expect("CUDA device 0");
    // Use f16_residual=false, f16_gate_up=false for tightest cross-check vs generate_batch
    let cfg = tiny_nope_gqa_cfg(16, false, false).with_inference_only(true);
    let mut engine = Transformer4BitEngine::new(&ctx, cfg).unwrap();

    let prompt: Vec<u32> = vec![3, 17, 42, 99, 5, 11, 23, 64, 7, 19, 88, 12];
    let greedy = SampleConfig::greedy();

    // 1. Greedy token parity vs generate_batch
    let gen_cfg = GenerateConfig {
        max_new_tokens: 6,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        stop_token_ids: Vec::new(),
        seed: 42,
        max_kv_len: 32,
    };
    let batch_res = engine.generate_batch(&ctx, &[&prompt], &gen_cfg).unwrap();

    let mut session = DecodeSession::new(&ctx, &engine, 32).unwrap();
    assert!(session.kv_cache_bytes() > 0);
    let pf_full = session.prefill(&mut engine, &ctx, &prompt, None).unwrap();
    assert_eq!(pf_full.prompt_tokens, prompt.len());
    assert_eq!(pf_full.reused_tokens, 0);
    assert_eq!(pf_full.prefilled_tokens, prompt.len());
    assert_eq!(pf_full.kv_len, prompt.len());
    let full_logits = session.last_logits().unwrap().to_vec();

    let mut sess_tokens = Vec::new();
    let mut sess_lps = Vec::new();
    for _ in 0..6 {
        let out = session.step(&mut engine, &ctx, &greedy).unwrap();
        assert!(out.logprob.is_finite() && out.logprob <= 0.0);
        assert!(out.entropy.is_finite() && out.entropy >= 0.0);
        assert!(!out.is_stop);
        sess_tokens.push(out.token_id);
        sess_lps.push(out.logprob);
    }
    assert_eq!(
        sess_tokens, batch_res.sequences[0],
        "DecodeSession greedy tokens must match generate_batch"
    );
    for (i, (&lp_s, &lp_b)) in sess_lps
        .iter()
        .zip(batch_res.token_logprobs[0].iter())
        .enumerate()
    {
        assert!(
            (lp_s - lp_b).abs() < 2e-2,
            "step {i} logprob mismatch: session={lp_s} vs generate_batch={lp_b}"
        );
    }

    // 2. Chunked prefill (chunk_size = 4) vs full prefill exact logit & token parity!
    let mut chunk_session = DecodeSession::new(&ctx, &engine, 32).unwrap();
    let pf_chunk = chunk_session
        .prefill(&mut engine, &ctx, &prompt, Some(4))
        .unwrap();
    assert_eq!(pf_chunk.prefilled_tokens, prompt.len());
    assert_eq!(pf_chunk.kv_len, prompt.len());
    let chunk_logits = chunk_session.last_logits().unwrap();
    let max_logit_diff = full_logits
        .iter()
        .zip(chunk_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_logit_diff < 1e-4,
        "chunk_size=4 vs full prefill logit diff too large: {max_logit_diff:.3e}"
    );
    let mut chunk_tokens = Vec::new();
    for _ in 0..6 {
        chunk_tokens.push(chunk_session.step(&mut engine, &ctx, &greedy).unwrap().token_id);
    }
    assert_eq!(chunk_tokens, sess_tokens);

    // 3. LCP prefix cache hit: 100% hit and partial suffix extension!
    let mut lcp_session = DecodeSession::new(&ctx, &engine, 32).unwrap();
    let _ = lcp_session.prefill(&mut engine, &ctx, &prompt, None).unwrap();

    // 3a. 100% cache hit -> prefilled_tokens == 0, identical logits!
    let pf_hit = lcp_session.prefill(&mut engine, &ctx, &prompt, None).unwrap();
    assert_eq!(pf_hit.reused_tokens, prompt.len());
    assert_eq!(pf_hit.prefilled_tokens, 0);
    assert_eq!(lcp_session.last_logits().unwrap(), &full_logits[..]);

    // 3b. Extend prompt by 3 tokens -> reuses all `prompt.len()` tokens, matches fresh full prefill!
    let mut extended = prompt.clone();
    extended.extend_from_slice(&[31, 45, 72]);
    let pf_ext = lcp_session
        .prefill(&mut engine, &ctx, &extended, Some(4))
        .unwrap();
    assert_eq!(pf_ext.reused_tokens, prompt.len());
    assert_eq!(pf_ext.prefilled_tokens, 3);
    assert_eq!(pf_ext.kv_len, extended.len());
    let ext_cached_logits = lcp_session.last_logits().unwrap().to_vec();
    let ext_cached_tok = lcp_session.step(&mut engine, &ctx, &greedy).unwrap().token_id;

    let mut fresh_ext = DecodeSession::new(&ctx, &engine, 32).unwrap();
    let _ = fresh_ext.prefill(&mut engine, &ctx, &extended, None).unwrap();
    let ext_fresh_logits = fresh_ext.last_logits().unwrap().to_vec();
    let ext_fresh_tok = fresh_ext.step(&mut engine, &ctx, &greedy).unwrap().token_id;
    let ext_diff = ext_cached_logits
        .iter()
        .zip(ext_fresh_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(ext_diff < 1e-4, "LCP extension logit diff={ext_diff:.3e}");
    assert_eq!(ext_cached_tok, ext_fresh_tok);

    // 4. truncate() & compact_suffix() with pinned prefix!
    let mut pin_session = DecodeSession::new(&ctx, &engine, 32).unwrap();
    let _ = pin_session.prefill(&mut engine, &ctx, &extended, None).unwrap();
    pin_session.set_pinned_prefix_len(5);
    assert_eq!(pin_session.pinned_prefix_len(), 5);

    // Truncating below pinned prefix is rejected
    assert!(pin_session.truncate(4).is_err());
    // Truncating above kv_len is rejected
    assert!(pin_session.truncate(extended.len() + 1).is_err());
    // Truncating to >= pinned_prefix_len succeeds
    pin_session.truncate(8).unwrap();
    assert_eq!(pin_session.kv_len(), 8);
    assert_eq!(pin_session.cached_tokens(), &extended[..8]);
    assert!(!pin_session.has_last_logits());

    // compact_suffix preserves [0..5) and replaces suffix with new_suffix
    let new_suffix = [101u32, 22, 63, 9];
    let pf_comp = pin_session
        .compact_suffix(&mut engine, &ctx, &new_suffix, Some(4))
        .unwrap();
    assert_eq!(pf_comp.reused_tokens, 5);
    assert_eq!(pf_comp.prefilled_tokens, new_suffix.len());
    assert_eq!(pf_comp.kv_len, 5 + new_suffix.len());

    let mut expected_comp = extended[..5].to_vec();
    expected_comp.extend_from_slice(&new_suffix);
    assert_eq!(pin_session.cached_tokens(), &expected_comp[..]);

    let comp_logits = pin_session.last_logits().unwrap().to_vec();
    let mut fresh_comp = DecodeSession::new(&ctx, &engine, 32).unwrap();
    let _ = fresh_comp
        .prefill(&mut engine, &ctx, &expected_comp, None)
        .unwrap();
    let comp_diff = comp_logits
        .iter()
        .zip(fresh_comp.last_logits().unwrap().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        comp_diff < 1e-4,
        "compact_suffix logit diff vs fresh prefill={comp_diff:.3e}"
    );

    // 5. Verify all lazily compiled kernels (rope_kv, decode_attn, chunked_attn) have 0 spills!
    for ks in engine.jit_kernel_stats() {
        assert_eq!(ks.jit_stats.spill_stores_bytes, Some(0), "spill_stores {}", ks.name);
        assert_eq!(ks.jit_stats.spill_loads_bytes, Some(0), "spill_loads {}", ks.name);
        assert_eq!(ks.jit_stats.stack_frame_bytes, Some(0), "stack {}", ks.name);
    }
}

#[test]
fn test_packed_qkv_qk_norm_jit_zero_spills_and_gpu_parity() {
    use xla_codegen::{
        packed_qkv_qk_norm_cpu_ref, PackedQkvQkNormKernel, PackedQkvQkNormLaunchArgs,
    };

    let ctx = DeviceContext::new(0).expect("CUDA device 0");
    let stream = ctx.compute_stream();

    // 1. Audit zero spills and zero stack on sm_61 & sm_52 for D=64 and D=128
    for target in [TargetArch::Sm61, TargetArch::Sm52] {
        for head_dim in [64u32, 128u32] {
            let k = PackedQkvQkNormKernel::compile(&ctx, target, head_dim)
                .unwrap_or_else(|e| panic!("compile qk_norm {target} D={head_dim}: {e}"));
            let st = k.jit_stats();
            assert_eq!(
                st.spill_stores_bytes,
                Some(0),
                "qk_norm {target} D={head_dim} spill stores"
            );
            assert_eq!(
                st.spill_loads_bytes,
                Some(0),
                "qk_norm {target} D={head_dim} spill loads"
            );
            assert_eq!(
                st.stack_frame_bytes,
                Some(0),
                "qk_norm {target} D={head_dim} stack frame"
            );
        }
    }

    // 2. GPU vs pure-CPU reference parity for D=64 and D=128 (Q normalized, K normalized, V untouched)
    let mut arena = VramArena::new(&ctx, 8 * 1024 * 1024).unwrap();
    for &head_dim in &[64usize, 128usize] {
        let k = PackedQkvQkNormKernel::compile(&ctx, TargetArch::Sm61, head_dim as u32).unwrap();
        let num_tokens = 7usize;
        let n_heads = 6usize;
        let n_kv_heads = 2usize;
        let d_qkv = (n_heads + 2 * n_kv_heads) * head_dim;
        let eps = 1e-6_f32;

        let qkv_init = det_f32(num_tokens * d_qkv, 101 + head_dim, 2.5);
        let q_norm = det_f32(head_dim, 17, 1.8);
        let k_norm = det_f32(head_dim, 29, 1.8);

        let mut cpu_qkv = qkv_init.clone();
        packed_qkv_qk_norm_cpu_ref(
            &mut cpu_qkv,
            &q_norm,
            &k_norm,
            num_tokens,
            n_heads,
            n_kv_heads,
            head_dim,
            eps,
        )
        .unwrap();

        arena.reset();
        let s_qkv = arena.alloc_aligned(qkv_init.len() * 4).unwrap();
        let s_qn = arena.alloc_aligned(q_norm.len() * 4).unwrap();
        let s_kn = arena.alloc_aligned(k_norm.len() * 4).unwrap();
        let qkv_b = f32_to_le_bytes(&qkv_init);
        let qn_b = f32_to_le_bytes(&q_norm);
        let kn_b = f32_to_le_bytes(&k_norm);
        unsafe {
            arena.copy_htod_async(s_qkv, &qkv_b, stream).unwrap();
            arena.copy_htod_async(s_qn, &qn_b, stream).unwrap();
            arena.copy_htod_async(s_kn, &kn_b, stream).unwrap();
        }
        k.launch(
            &arena,
            stream,
            &PackedQkvQkNormLaunchArgs {
                qkv: s_qkv,
                q_norm: s_qn,
                k_norm: s_kn,
                num_tokens: num_tokens as u32,
                n_heads: n_heads as u32,
                n_kv_heads: n_kv_heads as u32,
                head_dim: head_dim as u32,
                rms_eps: eps,
            },
        )
        .unwrap();

        let mut out_bytes = vec![0u8; qkv_init.len() * 4];
        unsafe {
            arena.copy_dtoh_async(&mut out_bytes, s_qkv, stream).unwrap();
        }
        stream.synchronize().unwrap();
        let gpu_qkv: Vec<f32> = out_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();

        let mut max_err = 0.0f32;
        for (&g, &c) in gpu_qkv.iter().zip(cpu_qkv.iter()) {
            assert!(g.is_finite(), "non-finite qk_norm output D={head_dim}");
            max_err = max_err.max((g - c).abs());
        }
        assert!(
            max_err < 1e-5,
            "packed_qkv_qk_norm D={head_dim} max_err={max_err:.3e}"
        );
        // Verify V heads are bit-for-bit identical to input
        for tok in 0..num_tokens {
            let v_start = tok * d_qkv + (n_heads + n_kv_heads) * head_dim;
            let v_end = v_start + n_kv_heads * head_dim;
            assert_eq!(&gpu_qkv[v_start..v_end], &qkv_init[v_start..v_end]);
        }
    }
}

#[test]
fn test_qwen3_decoupled_dq_qk_norm_decode_session_and_q6k_gguf_import() {
    use xla_codegen::{
        dequantize_ggml_tensor_to_f32, dequantize_q4_host, permute_rope_hf_to_interleaved,
        GGML_TYPE_BF16, GGML_TYPE_F32, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGUF_DEFAULT_ALIGNMENT,
        GGUF_MAGIC, GGUF_VERSION,
    };

    let ctx = DeviceContext::new(0).expect("CUDA device 0");
    let stream = ctx.compute_stream();

    // Qwen3-style decoupled d_q != d_model:
    // d_model = 128, n_heads = 4, n_kv_heads = 2, head_dim = 64 -> d_q = 256, d_kv = 128, d_qkv = 512
    let cfg = Transformer4BitConfig {
        vocab_size: 128,
        n_layers: 2,
        d_model: 128,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        d_ffn: 256,
        q4_group_size: 32,
        batch_size: 1,
        seq_len: 16,
        rope_theta: 1_000_000.0,
        rms_eps: 1e-6,
        checkpoint_layers: true,
        remat_policy: Some(RematPolicy::Full),
        streaming_optimizer: true,
        f16_gate_up: false,
        f16_residual: false,
        optimizer_kind: OptimizerKind::AdamW4Bit,
        q4_embeddings: true,
        tie_embeddings: true,
        max_host_ram_bytes: None,
        no_rope_layer_interval: None,
        lm_head_vocab_tile: 0,
        lm_head_chunk_tokens: 16,
        num_slots: 1,
        arch: TargetArch::Sm61,
        inference_only: true,
        skip_weight_init: false,
        qk_norm: true,
    };
    assert_eq!(cfg.d_q(), 256);
    assert_eq!(cfg.d_kv(), 128);
    assert_eq!(cfg.d_qkv(), 512);

    let planned = plan_transformer_memory(&cfg).unwrap();
    let mut engine = Transformer4BitEngine::new(&ctx, cfg).unwrap();
    assert_eq!(planned, engine.memory_stats());

    // 1. Verify weight descriptors expose q_norm, k_norm, and [d_model, d_q] w_o
    assert_eq!(
        engine.weight_descriptor("layers.0.q_norm").unwrap().shape,
        vec![64]
    );
    assert_eq!(
        engine.weight_descriptor("layers.0.k_norm").unwrap().shape,
        vec![64]
    );
    assert_eq!(
        engine.weight_descriptor("layers.0.w_o").unwrap().shape,
        vec![128, 256]
    );
    assert_eq!(
        engine.weight_descriptor("layers.0.w_qkv").unwrap().shape,
        vec![512, 128]
    );

    // 2. DecodeSession greedy & chunked prefill parity vs generate_batch
    let prompt = vec![2u32, 9, 41, 73, 15, 62, 111, 4, 28];
    let gen_cfg = GenerateConfig {
        max_new_tokens: 5,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        stop_token_ids: Vec::new(),
        seed: 7,
        max_kv_len: 32,
    };
    let batch_res = engine.generate_batch(&ctx, &[&prompt], &gen_cfg).unwrap();

    let mut session = DecodeSession::new(&ctx, &engine, 32).unwrap();
    let _ = session.prefill(&mut engine, &ctx, &prompt, Some(4)).unwrap();
    let greedy = SampleConfig::greedy();
    let mut sess_toks = Vec::new();
    for _ in 0..5 {
        let out = session.step(&mut engine, &ctx, &greedy).unwrap();
        assert!(out.logprob.is_finite() && out.entropy.is_finite());
        sess_toks.push(out.token_id);
    }
    assert_eq!(
        sess_toks, batch_res.sequences[0],
        "Qwen3 decoupled d_q + qk_norm DecodeSession must match generate_batch"
    );

    // 3. save_weights / load_weights roundtrip with qk_norm=true
    let ckpt_path = std::env::temp_dir().join(format!(
        "xla_qwen3_qknorm_{}.xla1080c",
        std::process::id()
    ));
    let _ = engine.save_weights(&ckpt_path, stream).unwrap();
    let mut eng_reloaded =
        Transformer4BitEngine::new(&ctx, cfg.with_skip_weight_init(true)).unwrap();
    let _ = eng_reloaded
        .load_checkpoint_with_options(&ckpt_path, LoadCheckpointOptions::weights_only(), stream)
        .unwrap();
    assert_eq!(
        eng_reloaded.export_raw_weights(stream).unwrap(),
        engine.export_raw_weights(stream).unwrap()
    );
    let _ = std::fs::remove_file(&ckpt_path);

    // 4. Synthetic Qwen3 GGUF import exercising Q6_K (attn_output, ffn_down), Q8_0 (q/k/v/gate/up),
    //    BF16 (token_embd), F32 (norms + q_norm/k_norm), tied embeddings, and NEOX RoPE permutation!
    let gguf_path = std::env::temp_dir().join(format!(
        "xla_qwen3_q6k_import_{}.gguf",
        std::process::id()
    ));
    let make_q6k_payload = |numel: usize, seed: usize| -> Vec<u8> {
        let n_blk = numel / 256;
        let mut raw = vec![0u8; n_blk * 210];
        for b in 0..n_blk {
            let off = b * 210;
            for i in 0..128 {
                raw[off + i] = ((i * 19 + b * 7 + seed) & 0xFF) as u8;
            }
            for i in 0..64 {
                raw[off + 128 + i] = ((i * 31 + b * 13 + seed) & 0xFF) as u8;
            }
            for i in 0..16 {
                raw[off + 192 + i] = (((i as i8) * 3 - 20) as i8) as u8;
            }
            // f16(0.00390625 = 2^-8) = 0x1C00
            raw[off + 208..off + 210].copy_from_slice(&0x1C00u16.to_le_bytes());
        }
        raw
    };
    let make_q8_0_payload = |numel: usize, seed: usize| -> Vec<u8> {
        let n_blk = numel / 32;
        let mut raw = vec![0u8; n_blk * 34];
        for b in 0..n_blk {
            let off = b * 34;
            // f16(0.0078125 = 2^-7) = 0x2000
            raw[off..off + 2].copy_from_slice(&0x2000u16.to_le_bytes());
            for j in 0..32 {
                let q = (((j + b * 5 + seed) % 63) as i8) - 31;
                raw[off + 2 + j] = q as u8;
            }
        }
        raw
    };
    let make_bf16_payload = |numel: usize, seed: usize| -> Vec<u8> {
        let vals = det_f32(numel, seed, 0.25);
        let mut raw = Vec::with_capacity(numel * 2);
        for v in vals {
            let hi = (v.to_bits() >> 16) as u16;
            raw.extend_from_slice(&hi.to_le_bytes());
        }
        raw
    };

    let write_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let align_up = |v: u64, a: u64| (v + a - 1) & !(a - 1);

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    tensors.push((
        "token_embd.weight".into(),
        vec![128, 128],
        GGML_TYPE_BF16,
        make_bf16_payload(128 * 128, 1),
    ));
    let mut expected_l0_qn_neox = Vec::new();
    let mut expected_l0_wo_q6k = Vec::new();
    for l in 0..2usize {
        tensors.push((
            format!("blk.{l}.attn_norm.weight"),
            vec![128],
            GGML_TYPE_F32,
            f32_to_le_bytes(&vec![1.0f32; 128]),
        ));
        tensors.push((
            format!("blk.{l}.attn_q.weight"),
            vec![128, 256],
            GGML_TYPE_Q8_0,
            make_q8_0_payload(256 * 128, 10 + l),
        ));
        tensors.push((
            format!("blk.{l}.attn_k.weight"),
            vec![128, 128],
            GGML_TYPE_Q8_0,
            make_q8_0_payload(128 * 128, 20 + l),
        ));
        tensors.push((
            format!("blk.{l}.attn_v.weight"),
            vec![128, 128],
            GGML_TYPE_Q8_0,
            make_q8_0_payload(128 * 128, 30 + l),
        ));
        let qn_vals = det_f32(64, 40 + l, 1.5);
        if l == 0 {
            expected_l0_qn_neox = qn_vals.clone();
        }
        tensors.push((
            format!("blk.{l}.attn_q_norm.weight"),
            vec![64],
            GGML_TYPE_F32,
            f32_to_le_bytes(&qn_vals),
        ));
        tensors.push((
            format!("blk.{l}.attn_k_norm.weight"),
            vec![64],
            GGML_TYPE_F32,
            f32_to_le_bytes(&det_f32(64, 50 + l, 1.5)),
        ));
        let wo_raw = make_q6k_payload(128 * 256, 60 + l);
        if l == 0 {
            expected_l0_wo_q6k = wo_raw.clone();
        }
        tensors.push((
            format!("blk.{l}.attn_output.weight"),
            vec![256, 128],
            GGML_TYPE_Q6_K,
            wo_raw,
        ));
        tensors.push((
            format!("blk.{l}.ffn_norm.weight"),
            vec![128],
            GGML_TYPE_F32,
            f32_to_le_bytes(&vec![1.0f32; 128]),
        ));
        tensors.push((
            format!("blk.{l}.ffn_gate.weight"),
            vec![128, 256],
            GGML_TYPE_Q8_0,
            make_q8_0_payload(256 * 128, 70 + l),
        ));
        tensors.push((
            format!("blk.{l}.ffn_up.weight"),
            vec![128, 256],
            GGML_TYPE_Q8_0,
            make_q8_0_payload(256 * 128, 80 + l),
        ));
        tensors.push((
            format!("blk.{l}.ffn_down.weight"),
            vec![256, 128],
            GGML_TYPE_Q6_K,
            make_q6k_payload(128 * 256, 90 + l),
        ));
    }
    tensors.push((
        "output_norm.weight".into(),
        vec![128],
        GGML_TYPE_F32,
        f32_to_le_bytes(&vec![1.0f32; 128]),
    ));

    let kvs: Vec<(&str, u32, Vec<u8>)> = vec![
        ("general.architecture", 8, {
            let mut b = Vec::new();
            write_str(&mut b, "qwen3");
            b
        }),
        ("qwen3.embedding_length", 4, 128u32.to_le_bytes().to_vec()),
        ("qwen3.block_count", 4, 2u32.to_le_bytes().to_vec()),
        ("qwen3.feed_forward_length", 4, 256u32.to_le_bytes().to_vec()),
        ("qwen3.attention.head_count", 4, 4u32.to_le_bytes().to_vec()),
        ("qwen3.attention.head_count_kv", 4, 2u32.to_le_bytes().to_vec()),
        ("qwen3.attention.key_length", 4, 64u32.to_le_bytes().to_vec()),
        ("qwen3.attention.value_length", 4, 64u32.to_le_bytes().to_vec()),
        ("qwen3.vocab_size", 4, 128u32.to_le_bytes().to_vec()),
    ];

    let align = GGUF_DEFAULT_ALIGNMENT as u64;
    let mut rel_off = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for (_, _, _, payload) in &tensors {
        rel_off = align_up(rel_off, align);
        offsets.push(rel_off);
        rel_off += payload.len() as u64;
    }

    let mut file_bytes = Vec::new();
    file_bytes.extend_from_slice(&GGUF_MAGIC);
    file_bytes.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    file_bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, tag, val_bytes) in &kvs {
        write_str(&mut file_bytes, k);
        file_bytes.extend_from_slice(&tag.to_le_bytes());
        file_bytes.extend_from_slice(val_bytes);
    }
    for ((name, ne, gtype, _), &off) in tensors.iter().zip(offsets.iter()) {
        write_str(&mut file_bytes, name);
        file_bytes.extend_from_slice(&(ne.len() as u32).to_le_bytes());
        for &dim in ne {
            file_bytes.extend_from_slice(&dim.to_le_bytes());
        }
        file_bytes.extend_from_slice(&gtype.to_le_bytes());
        file_bytes.extend_from_slice(&off.to_le_bytes());
    }
    let data_start = align_up(file_bytes.len() as u64, align) as usize;
    file_bytes.resize(data_start, 0);
    for ((_, _, _, payload), &off) in tensors.iter().zip(offsets.iter()) {
        let abs = data_start + off as usize;
        if file_bytes.len() < abs {
            file_bytes.resize(abs, 0);
        }
        file_bytes.extend_from_slice(payload);
    }
    std::fs::write(&gguf_path, &file_bytes).unwrap();

    let mut imported_eng =
        Transformer4BitEngine::new(&ctx, cfg.with_skip_weight_init(true)).unwrap();
    let info = imported_eng.import_gguf(&gguf_path, stream).unwrap();
    let _ = std::fs::remove_file(&gguf_path);
    assert_eq!(info.tensors.len(), tensors.len());

    // Verify q_norm was permuted from NEOX half-split to interleaved
    let got_qn_bytes = imported_eng
        .download_weight_bytes("layers.0.q_norm", stream)
        .unwrap();
    let got_qn: Vec<f32> = got_qn_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    let exp_qn = permute_rope_hf_to_interleaved(&expected_l0_qn_neox, 1, 64, 1).unwrap();
    assert_eq!(got_qn, exp_qn, "q_norm NEOX->interleaved permutation mismatch");

    // Verify Q6_K attn_output dequantized & requantized to Q4 matches direct dequant closely
    let got_wo_q4 = imported_eng
        .download_weight_bytes("layers.0.w_o", stream)
        .unwrap();
    let got_wo_f32 = dequantize_q4_host(&got_wo_q4, 128 * 256, 32).unwrap();
    let exp_wo_f32 =
        dequantize_ggml_tensor_to_f32(GGML_TYPE_Q6_K, &expected_l0_wo_q6k, 128 * 256).unwrap();
    let mut max_q4_err = 0.0f32;
    for (&a, &b) in got_wo_f32.iter().zip(exp_wo_f32.iter()) {
        assert!(a.is_finite());
        max_q4_err = max_q4_err.max((a - b).abs());
    }
    assert!(max_q4_err < 0.25, "Q6_K -> Q4 w_o error too high: {max_q4_err}");

    // Verify imported Qwen3 engine runs DecodeSession cleanly with finite logits
    let mut imp_sess = DecodeSession::new(&ctx, &imported_eng, 32).unwrap();
    let _ = imp_sess
        .prefill(&mut imported_eng, &ctx, &prompt, Some(4))
        .unwrap();
    let step0 = imp_sess.step(&mut imported_eng, &ctx, &greedy).unwrap();
    assert!(step0.logprob.is_finite() && step0.entropy.is_finite());

    for ks in imported_eng.jit_kernel_stats() {
        assert_eq!(ks.jit_stats.spill_stores_bytes, Some(0), "spill_stores {}", ks.name);
        assert_eq!(ks.jit_stats.spill_loads_bytes, Some(0), "spill_loads {}", ks.name);
        assert_eq!(ks.jit_stats.stack_frame_bytes, Some(0), "stack {}", ks.name);
    }
}
