//! Comprehensive verification suite for native binary checkpointing, training-state resume,
//! zero-overhead weight/optimizer I/O API, host Q4 dequantization, and `PlannedTrainingStep`
//! parameter persistence.

use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use xla_codegen::{
    dequantize_q4_host, quantize_q4_host, read_checkpoint_header, validate_q4_bytes,
    verify_checkpoint_file, AdamWParams, CheckpointMode, CodegenError, LoadCheckpointOptions,
    PlannedTrainingStep, RematPolicy, TargetArch, TrainingCheckpointMeta, TrainingPlanConfig,
    Transformer4BitConfig, Transformer4BitEngine, TransformerTensorRole, CHECKPOINT_MAGIC,
    CHECKPOINT_VERSION,
};
use xla_cpu_ref::{dequantize_q4_bytes, quantize_q4_bytes};
use xla_ir::{AutogradConfig, DType, GemmEpilogue, GraphBuilder};
use xla_runtime::DeviceContext;

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("xla1080_ckpt_test_{label}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn small_cfg(arch: TargetArch) -> Transformer4BitConfig {
    Transformer4BitConfig {
        vocab_size: 256,
        n_layers: 2,
        d_model: 128,
        n_heads: 2,
        n_kv_heads: 2,
        head_dim: 64,
        d_ffn: 256,
        q4_group_size: 32,
        batch_size: 2,
        seq_len: 32,
        rope_theta: 10_000.0,
        rms_eps: 1e-5,
        checkpoint_layers: false,
        remat_policy: Some(RematPolicy::None),
        streaming_optimizer: false,
        f16_gate_up: false,
        f16_residual: false,
        optimizer_kind: xla_codegen::OptimizerKind::AdamWFp32,
        q4_embeddings: false,
        tie_embeddings: false,
        max_host_ram_bytes: None,
        lm_head_chunk_tokens: 64,
        num_slots: 1,
        arch,
    }
}

fn make_batch(batch_size: usize, seq_len: usize, vocab_size: usize, step: u32) -> (Vec<u32>, Vec<u32>) {
    let t = batch_size * seq_len;
    let mut tokens = Vec::with_capacity(t);
    let mut targets = Vec::with_capacity(t);
    for i in 0..t {
        let tok = ((i as u32)
            .wrapping_mul(17)
            .wrapping_add(step.wrapping_mul(31))
            .wrapping_add(5))
            % (vocab_size as u32);
        let tgt = (tok.wrapping_mul(3).wrapping_add(7)) % (vocab_size as u32);
        tokens.push(tok);
        targets.push(tgt);
    }
    (tokens, targets)
}

fn step_opt(step: u32) -> AdamWParams {
    AdamWParams {
        lr: 2e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
        step,
        grad_scale: 1.0,
        rng_seed: 0x1357_9BDFu32.wrapping_add(step.wrapping_mul(0x0101_0101)),
    }
}

fn snapshot_all_weights(engine: &Transformer4BitEngine, ctx: &DeviceContext) -> Vec<(String, Vec<u8>)> {
    let stream = ctx.compute_stream();
    engine
        .weight_descriptors()
        .into_iter()
        .map(|d| {
            let bytes = engine
                .download_weight_bytes(&d.name, stream)
                .expect("download weight");
            (d.name, bytes)
        })
        .collect()
}

fn snapshot_all_opt(
    engine: &Transformer4BitEngine,
    ctx: &DeviceContext,
) -> Vec<(String, Vec<u8>, Vec<u8>)> {
    let stream = ctx.compute_stream();
    engine
        .weight_descriptors()
        .into_iter()
        .map(|d| {
            let (m, v) = engine
                .download_optimizer_state(&d.name, stream)
                .expect("download opt");
            (d.name, m, v)
        })
        .collect()
}

// ============================================================================
// 1. Host Q4 Quantize / Dequantize & Validation Parity
// ============================================================================

#[test]
fn host_q4_dequantize_matches_cpu_ref_bit_exact_and_validates_scales() {
    for &gs in &[2usize, 6, 32, 64, 128] {
        for &n in &[1usize, 13, 32, 65, 257, 1024] {
            let vals: Vec<f32> = (0..n)
                .map(|i| {
                    let x = ((i.wrapping_mul(41).wrapping_add(gs * 19)) % 1009) as f32;
                    (x / 504.0 - 1.0) * 3.5
                })
                .collect();
            let q_host = quantize_q4_host(&vals, gs).expect("quantize_q4_host");
            let q_ref = quantize_q4_bytes(&vals, gs).expect("quantize_q4_bytes");
            assert_eq!(q_host, q_ref, "quantize mismatch gs={gs} n={n}");

            validate_q4_bytes(&q_host, n, gs).expect("valid q4 bytes");

            let dq_host = dequantize_q4_host(&q_host, n, gs).expect("dequantize_q4_host");
            let dq_ref = dequantize_q4_bytes(&q_ref, n, gs).expect("dequantize_q4_bytes");
            assert_eq!(dq_host.len(), dq_ref.len());
            for (i, (&a, &b)) in dq_host.iter().zip(dq_ref.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "dequant bit mismatch gs={gs} n={n} idx={i}: {a} vs {b}"
                );
            }
        }
    }

    // Invalid scale checks (negative, NaN, +Inf, wrong length)
    let base = quantize_q4_host(&vec![1.0f32; 64], 32).unwrap();
    let layout = xla_ir::q4_layout(64, 32).unwrap();
    assert!(validate_q4_bytes(&base[..base.len() - 1], 64, 32).is_err());

    for bad_scale in [-0.01f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut corrupted = base.clone();
        corrupted[layout.scales_offset..layout.scales_offset + 4]
            .copy_from_slice(&bad_scale.to_le_bytes());
        assert!(
            validate_q4_bytes(&corrupted, 64, 32).is_err(),
            "expected validate_q4_bytes to reject scale={bad_scale}"
        );
    }
}

// ============================================================================
// 2. Weight, Optimizer & Gradient Public Accessor API
// ============================================================================

#[test]
fn weight_optimizer_and_grad_accessors_roundtrip_and_validate() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();

    let cfg = small_cfg(TargetArch::Sm61);
    let mut eng = Transformer4BitEngine::new(&ctx, cfg).expect("engine");

    // Verify canonical descriptor list and order
    let descs = eng.weight_descriptors();
    assert_eq!(descs.len(), 3 + 6 * cfg.n_layers);
    assert_eq!(descs[0].name, "w_emb");
    assert_eq!(descs[0].shape, vec![cfg.vocab_size, cfg.d_model]);
    assert_eq!(descs[0].dtype, DType::F32);
    assert_eq!(descs[0].role, TransformerTensorRole::Weight);

    assert_eq!(descs[1].name, "layers.0.gamma1");
    assert_eq!(descs[2].name, "layers.0.w_qkv");
    assert_eq!(descs[2].shape, vec![cfg.d_qkv(), cfg.d_model]);
    assert_eq!(
        descs[2].dtype,
        DType::Q4Block {
            group_size: cfg.q4_group_size
        }
    );
    assert_eq!(descs[3].name, "layers.0.w_o");
    assert_eq!(descs[4].name, "layers.0.gamma2");
    assert_eq!(descs[5].name, "layers.0.w_gate_up");
    assert_eq!(descs[5].shape, vec![2 * cfg.d_ffn, cfg.d_model]);
    assert_eq!(descs[6].name, "layers.0.w_down");
    assert_eq!(descs[6].shape, vec![cfg.d_model, cfg.d_ffn]);
    assert_eq!(descs[descs.len() - 2].name, "gamma_final");
    assert_eq!(descs[descs.len() - 1].name, "w_lm");
    assert!(eng.weight_descriptor("layers.0.w_qkv").is_some());
    assert!(eng.weight_descriptor("layers.99.w_qkv").is_none());

    // Download/upload round-trip with download_weight_into
    let orig_qkv = eng.download_weight_bytes("layers.0.w_qkv", stream).unwrap();
    let mut into_buf = vec![0u8; orig_qkv.len()];
    eng.download_weight_into("layers.0.w_qkv", &mut into_buf, stream)
        .unwrap();
    assert_eq!(orig_qkv, into_buf);

    // Reject bad byte length & negative Q4 scale without mutating VRAM
    assert!(eng
        .upload_weight_bytes("layers.0.w_qkv", &orig_qkv[..orig_qkv.len() - 4], stream)
        .is_err());
    let qkv_layout = xla_ir::q4_layout(cfg.d_qkv() * cfg.d_model, cfg.q4_group_size).unwrap();
    let mut bad_qkv = orig_qkv.clone();
    bad_qkv[qkv_layout.scales_offset..qkv_layout.scales_offset + 4]
        .copy_from_slice(&(-1.0f32).to_le_bytes());
    assert!(eng
        .upload_weight_bytes("layers.0.w_qkv", &bad_qkv, stream)
        .is_err());
    assert_eq!(
        eng.download_weight_bytes("layers.0.w_qkv", stream).unwrap(),
        orig_qkv,
        "failed upload must not mutate live GPU weights"
    );

    // Run forward_backward to populate persistent grads and verify grad accessors
    let (toks, tgts) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, 1);
    let _loss = eng.forward_backward(&ctx, &toks, &tgts).unwrap();
    assert!(eng.has_persistent_grads());
    let g_emb = eng
        .download_grad_bytes("w_emb", stream)
        .unwrap()
        .expect("persistent grad present");
    assert!(g_emb.iter().any(|&b| b != 0), "expected non-zero grad");

    let mut g_into = vec![0u8; g_emb.len()];
    assert!(eng.download_grad_into("w_emb", &mut g_into, stream).unwrap());
    assert_eq!(g_emb, g_into);

    eng.zero_grads(stream).unwrap();
    let g_zero = eng.download_grad_bytes("w_emb", stream).unwrap().unwrap();
    assert!(g_zero.iter().all(|&b| b == 0));

    eng.upload_grad_bytes("w_emb", &g_emb, stream).unwrap();
    assert_eq!(
        eng.download_grad_bytes("w_emb", stream).unwrap().unwrap(),
        g_emb
    );

    // Streaming optimizer engine returns None on download_grad_bytes and Err on upload_grad_bytes
    let mut stream_eng =
        Transformer4BitEngine::new(&ctx, cfg.with_streaming_optimizer(true)).unwrap();
    assert!(!stream_eng.has_persistent_grads());
    assert!(stream_eng
        .download_grad_bytes("w_emb", stream)
        .unwrap()
        .is_none());
    assert!(stream_eng
        .upload_grad_bytes("w_emb", &g_emb, stream)
        .is_err());
}

// ============================================================================
// 3. Bit-Exact Training Resume Test (10 steps uninterrupted vs 5 + save/load + 5)
// ============================================================================

#[test]
fn bit_exact_training_resume_after_checkpoint_save_and_load() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let dir = TempDir::new("bit_exact_resume");
    let ckpt_path = dir.file("step5_full.xla1080c");

    // Part A: Strict bit-exact (0.0 loss diff, 0 byte diff across ALL final Q4 weights, FP32
    // weights, and AdamW m/v states) across 10 steps on 2L, D=128, F=256, 2Hx64D, V=256, g=32.
    // Using B=1, N=1 guarantees single-CTA execution in atomic-accumulating kernels
    // (`SparseCrossEntropy`, `RmsNormBwd`, `EmbeddingBwd`, `FlashAttnBwd`), eliminating
    // hardware `red.global.add.f32` CTA-scheduling variance so the entire 10-step trajectory
    // is 100% deterministic down to every last bit.
    for streaming in [false, true] {
        let mut cfg = small_cfg(TargetArch::Sm61).with_streaming_optimizer(streaming);
        cfg.batch_size = 1;
        cfg.seq_len = 1;
        cfg.lm_head_chunk_tokens = 1;

        // Reference engine: uninterrupted steps 1..=10
        let mut ref_eng = Transformer4BitEngine::new(&ctx, cfg).expect("ref engine");
        let mut ref_losses = Vec::with_capacity(10);
        for step in 1..=10u32 {
            let (toks, tgts) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, step);
            let loss = ref_eng
                .train_step(&ctx, &toks, &tgts, step_opt(step))
                .expect("ref train_step");
            ref_losses.push(loss);
        }
        let ref_weights = snapshot_all_weights(&ref_eng, &ctx);
        let ref_opt = snapshot_all_opt(&ref_eng, &ctx);

        // Split engine: steps 1..=5 -> save_checkpoint -> fresh engine -> load_checkpoint -> steps 6..=10
        let mut first_half = Transformer4BitEngine::new(&ctx, cfg).expect("first_half engine");
        let mut last_loss = 0.0f32;
        for step in 1..=5u32 {
            let (toks, tgts) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, step);
            let loss = first_half
                .train_step(&ctx, &toks, &tgts, step_opt(step))
                .expect("first_half train_step");
            assert_eq!(
                loss.to_bits(),
                ref_losses[(step - 1) as usize].to_bits(),
                "streaming={streaming} step={step} pre-checkpoint loss diverged"
            );
            last_loss = loss;
        }
        let step5_weights = snapshot_all_weights(&first_half, &ctx);
        let step5_opt = snapshot_all_opt(&first_half, &ctx);

        let opt5 = step_opt(5);
        let meta = TrainingCheckpointMeta::new(5, opt5.rng_seed)
            .with_last_loss(last_loss)
            .with_adamw(opt5);
        let saved_header = first_half
            .save_checkpoint(&ckpt_path, &meta, stream)
            .expect("save_checkpoint");
        assert_eq!(saved_header.version, CHECKPOINT_VERSION);
        assert_eq!(saved_header.mode(), CheckpointMode::FullTraining);

        // Construct a completely fresh engine and load the checkpoint
        let mut resumed = Transformer4BitEngine::new(&ctx, cfg).expect("resumed engine");
        let loaded = resumed
            .load_checkpoint(&ckpt_path, stream)
            .expect("load_checkpoint");
        assert_eq!(loaded.mode, CheckpointMode::FullTraining);
        assert!(loaded.loaded_optimizer_state);
        assert!(!loaded.loaded_grads);
        assert_eq!(loaded.header.meta.step, 5);
        assert_eq!(loaded.header.meta.rng_seed, opt5.rng_seed);
        assert_eq!(
            loaded.header.meta.last_loss.map(f32::to_bits),
            Some(last_loss.to_bits())
        );
        assert_eq!(loaded.header.meta.adamw, Some(opt5));

        // Immediate post-load GPU state is byte-exact with step 5
        assert_eq!(snapshot_all_weights(&resumed, &ctx), step5_weights);
        assert_eq!(snapshot_all_opt(&resumed, &ctx), step5_opt);

        // Resume steps 6..=10 using saved metadata
        for step in (loaded.header.meta.step + 1)..=10u32 {
            let (toks, tgts) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, step);
            let loss = resumed
                .train_step(&ctx, &toks, &tgts, step_opt(step))
                .expect("resumed train_step");
            let expected = ref_losses[(step - 1) as usize];
            assert_eq!(
                loss.to_bits(),
                expected.to_bits(),
                "streaming={streaming} step={step} resumed loss not bit-exact: got {loss} vs expected {expected}"
            );
        }

        // Verify byte-exact final weights (Q4 + FP32) and AdamW m/v states
        let resumed_weights = snapshot_all_weights(&resumed, &ctx);
        let resumed_opt = snapshot_all_opt(&resumed, &ctx);
        for ((rn, rw), (en, ew)) in resumed_weights.iter().zip(ref_weights.iter()) {
            assert_eq!(rn, en);
            assert_eq!(
                rw, ew,
                "streaming={streaming} final weight '{rn}' not byte-exact after resume"
            );
        }
        for ((rn, rm, rv), (en, em, ev)) in resumed_opt.iter().zip(ref_opt.iter()) {
            assert_eq!(rn, en);
            assert_eq!(
                rm, em,
                "streaming={streaming} final AdamW m '{rn}' not byte-exact after resume"
            );
            assert_eq!(
                rv, ev,
                "streaming={streaming} final AdamW v '{rn}' not byte-exact after resume"
            );
        }
    }

    // Part B: Multi-token (B=2, N=32, T=64) 10-step resume on the same 2L architecture.
    // Confirms byte-exact restoration of all weights & AdamW moments at step 5 and tight
    // trajectory parity for steps 6..=10 within multi-CTA `red.global.add.f32` ULP tolerance.
    {
        let cfg = small_cfg(TargetArch::Sm61);
        let mut ref_eng = Transformer4BitEngine::new(&ctx, cfg).expect("ref multi engine");
        let mut ref_losses = Vec::with_capacity(10);
        for step in 1..=10u32 {
            let (toks, tgts) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, step);
            ref_losses.push(ref_eng.train_step(&ctx, &toks, &tgts, step_opt(step)).unwrap());
        }

        let mut split = Transformer4BitEngine::new(&ctx, cfg).expect("split multi engine");
        for step in 1..=5u32 {
            let (toks, tgts) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, step);
            let _ = split.train_step(&ctx, &toks, &tgts, step_opt(step)).unwrap();
        }
        let step5_w = snapshot_all_weights(&split, &ctx);
        let step5_opt = snapshot_all_opt(&split, &ctx);
        let multi_path = dir.file("step5_multi.xla1080c");
        split
            .save_checkpoint(&multi_path, &TrainingCheckpointMeta::new(5, step_opt(5).rng_seed), stream)
            .unwrap();

        let mut resumed = Transformer4BitEngine::new(&ctx, cfg).expect("resumed multi engine");
        resumed.load_checkpoint(&multi_path, stream).unwrap();
        assert_eq!(snapshot_all_weights(&resumed, &ctx), step5_w);
        assert_eq!(snapshot_all_opt(&resumed, &ctx), step5_opt);

        for step in 6..=10u32 {
            let (toks, tgts) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, step);
            let loss = resumed.train_step(&ctx, &toks, &tgts, step_opt(step)).unwrap();
            let diff = (loss - ref_losses[(step - 1) as usize]).abs();
            assert!(
                diff <= 1e-4,
                "multi-token step {step} resumed loss diff too large: got {loss} vs ref {} (diff={diff:.3e})",
                ref_losses[(step - 1) as usize]
            );
        }
    }
}

// ============================================================================
// 4. Cross-Execution-Config Resume Test
// ============================================================================

#[test]
fn cross_execution_config_resume_and_eval_parity() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let dir = TempDir::new("cross_config");
    let ckpt_path = dir.file("cross_cfg.xla1080c");

    // Source config: RematPolicy::None, streaming_optimizer=false, f16_gate_up=false,
    // f16_residual=false, B=2, N=32, num_slots=1, chunk=64, Sm61
    let src_cfg = small_cfg(TargetArch::Sm61);
    let mut src_eng = Transformer4BitEngine::new(&ctx, src_cfg).expect("src engine");
    for step in 1..=4u32 {
        let (toks, tgts) = make_batch(src_cfg.batch_size, src_cfg.seq_len, src_cfg.vocab_size, step);
        let _ = src_eng.train_step(&ctx, &toks, &tgts, step_opt(step)).unwrap();
    }
    let (eval_toks, eval_tgts) =
        make_batch(src_cfg.batch_size, src_cfg.seq_len, src_cfg.vocab_size, 99);
    let src_eval_loss = src_eng.eval_loss(&ctx, &eval_toks, &eval_tgts).unwrap();

    // Also include persistent grads in the saved file to test graceful grad skip on streaming=true
    let _ = src_eng
        .forward_backward(&ctx, &eval_toks, &eval_tgts)
        .unwrap();
    let meta = TrainingCheckpointMeta::new(4, step_opt(4).rng_seed).with_include_grads(true);
    src_eng.save_checkpoint(&ckpt_path, &meta, stream).unwrap();

    // Target 1: Same F32 activation precision, different RematPolicy::Full + streaming_optimizer=true + Sm52 + chunk=16 + slots=2
    let mut dst_fp32_cfg = small_cfg(TargetArch::Sm52)
        .with_streaming_optimizer(true)
        .with_f16_gate_up(false)
        .with_f16_residual(false);
    dst_fp32_cfg.remat_policy = Some(RematPolicy::Full);
    dst_fp32_cfg.checkpoint_layers = true;
    dst_fp32_cfg.lm_head_chunk_tokens = 16;
    dst_fp32_cfg.num_slots = 2;

    let mut dst_fp32 = Transformer4BitEngine::new(&ctx, dst_fp32_cfg).expect("dst fp32 engine");
    let loaded1 = dst_fp32.load_checkpoint(&ckpt_path, stream).unwrap();
    assert!(loaded1.loaded_optimizer_state);
    assert!(
        !loaded1.loaded_grads,
        "streaming_optimizer=true engine should gracefully skip saved grads"
    );
    let dst_fp32_eval = dst_fp32.eval_loss(&ctx, &eval_toks, &eval_tgts).unwrap();
    assert!(
        (dst_fp32_eval - src_eval_loss).abs() < 5e-6,
        "cross-config eval_loss mismatch: src={src_eval_loss} dst={dst_fp32_eval}"
    );

    // Target 2: Full cross-config matrix: RematPolicy::Full + streaming_optimizer=true +
    // f16_gate_up=true + f16_residual=true + different batch_size=4, seq_len=16, slots=2, chunk=16, Sm52
    let mut dst_f16_cfg = small_cfg(TargetArch::Sm52)
        .with_streaming_optimizer(true)
        .with_f16_gate_up(true)
        .with_f16_residual(true);
    dst_f16_cfg.remat_policy = Some(RematPolicy::Full);
    dst_f16_cfg.checkpoint_layers = true;
    dst_f16_cfg.batch_size = 4;
    dst_f16_cfg.seq_len = 16;
    dst_f16_cfg.lm_head_chunk_tokens = 16;
    dst_f16_cfg.num_slots = 2;

    let mut dst_f16 = Transformer4BitEngine::new(&ctx, dst_f16_cfg).expect("dst f16 engine");
    let loaded2 = dst_f16.load_checkpoint(&ckpt_path, stream).unwrap();
    assert!(loaded2.loaded_optimizer_state);
    assert!(!loaded2.loaded_grads);

    // Verify F16 activation eval_loss matches FP32 on the same (B=4, N=16) batch closely
    let mut dst_f16_same_shape = dst_fp32_cfg;
    dst_f16_same_shape.batch_size = 4;
    dst_f16_same_shape.seq_len = 16;
    let mut ref_b4n16 =
        Transformer4BitEngine::new(&ctx, dst_f16_same_shape).expect("ref b4n16 engine");
    ref_b4n16.load_checkpoint(&ckpt_path, stream).unwrap();
    let (b4_toks, b4_tgts) = make_batch(4, 16, src_cfg.vocab_size, 77);
    let loss_ref_b4 = ref_b4n16.eval_loss(&ctx, &b4_toks, &b4_tgts).unwrap();
    let loss_f16_b4 = dst_f16.eval_loss(&ctx, &b4_toks, &b4_tgts).unwrap();
    assert!(
        (loss_f16_b4 - loss_ref_b4).abs() < 2e-3,
        "F16 cross-config eval_loss delta too large: ref={loss_ref_b4} f16={loss_f16_b4}"
    );

    // Verify resumed training converges cleanly on a fixed structured batch
    let first_loss = dst_f16
        .train_step(&ctx, &b4_toks, &b4_tgts, step_opt(5))
        .unwrap();
    let mut final_loss = first_loss;
    for step in 6..=15u32 {
        final_loss = dst_f16
            .train_step(&ctx, &b4_toks, &b4_tgts, step_opt(step))
            .unwrap();
    }
    assert!(
        final_loss.is_finite() && final_loss < first_loss,
        "expected resumed cross-config training to converge: first={first_loss} final={final_loss}"
    );
}

// ============================================================================
// 5. Weights-Only Save/Load Test
// ============================================================================

#[test]
fn weights_only_checkpoint_is_smaller_preserves_eval_loss_and_zeroes_optimizer() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let dir = TempDir::new("weights_only");
    let full_path = dir.file("full.xla1080c");
    let weights_path = dir.file("weights.xla1080c");

    let cfg = small_cfg(TargetArch::Sm61);
    let mut src = Transformer4BitEngine::new(&ctx, cfg).expect("src");
    for step in 1..=5u32 {
        let (toks, tgts) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, step);
        let _ = src.train_step(&ctx, &toks, &tgts, step_opt(step)).unwrap();
    }
    let src_weights = snapshot_all_weights(&src, &ctx);
    let (eval_toks, eval_tgts) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, 42);
    let expected_loss = src.eval_loss(&ctx, &eval_toks, &eval_tgts).unwrap();

    // Also capture bit-exact single-token eval_loss (zero multi-CTA atomicAdd variance)
    let mut single_cfg = cfg;
    single_cfg.batch_size = 1;
    single_cfg.seq_len = 1;
    single_cfg.lm_head_chunk_tokens = 1;
    let mut single_ref = Transformer4BitEngine::new(&ctx, single_cfg).expect("single_ref");
    let mut single_dst = Transformer4BitEngine::new(&ctx, single_cfg).expect("single_dst");

    src.save_checkpoint(&full_path, &TrainingCheckpointMeta::new(5, 123), stream)
        .unwrap();
    let w_header = src.save_weights(&weights_path, stream).unwrap();
    assert_eq!(w_header.mode(), CheckpointMode::WeightsOnly);
    assert!(!w_header.meta.include_optimizer_state);
    assert_eq!(w_header.tensors.len(), 3 + 6 * cfg.n_layers);

    let full_size = fs::metadata(&full_path).unwrap().len();
    let weights_size = fs::metadata(&weights_path).unwrap().len();
    assert!(
        weights_size < full_size / 3,
        "expected weights-only checkpoint ({weights_size} B) to be much smaller than full checkpoint ({full_size} B)"
    );

    // Dirty destination engine (non-zero m/v and different weights)
    let mut dst = Transformer4BitEngine::new(&ctx, cfg).expect("dst");
    let (d_toks, d_tgts) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, 777);
    let _ = dst.train_step(&ctx, &d_toks, &d_tgts, step_opt(1)).unwrap();
    let (dirty_m, _) = dst.download_optimizer_state("layers.0.w_qkv", stream).unwrap();
    assert!(dirty_m.iter().any(|&b| b != 0), "expected dirty non-zero m");

    // Loading weights-only file restores byte-exact weights, identical eval_loss, and zeroed m/v
    let loaded = dst.load_checkpoint(&weights_path, stream).unwrap();
    assert_eq!(loaded.mode, CheckpointMode::WeightsOnly);
    assert!(!loaded.loaded_optimizer_state);
    assert_eq!(snapshot_all_weights(&dst, &ctx), src_weights);

    let actual_loss = dst.eval_loss(&ctx, &eval_toks, &eval_tgts).unwrap();
    assert!(
        (actual_loss - expected_loss).abs() <= 1e-6,
        "weights-only multi-token eval_loss mismatch: got {actual_loss} vs expected {expected_loss}"
    );
    for desc in dst.weight_descriptors() {
        let (m, v) = dst.download_optimizer_state(&desc.name, stream).unwrap();
        assert!(
            m.iter().all(|&b| b == 0) && v.iter().all(|&b| b == 0),
            "expected zeroed optimizer state for '{}'",
            desc.name
        );
    }

    // Strict bit-exact (0.0 diff) eval_loss check on single-CTA engine
    single_ref.load_checkpoint(&full_path, stream).unwrap();
    single_dst.load_checkpoint(&weights_path, stream).unwrap();
    let (s_toks, s_tgts) = make_batch(1, 1, cfg.vocab_size, 42);
    let single_expected = single_ref.eval_loss(&ctx, &s_toks, &s_tgts).unwrap();
    let single_actual = single_dst.eval_loss(&ctx, &s_toks, &s_tgts).unwrap();
    assert_eq!(
        single_actual.to_bits(),
        single_expected.to_bits(),
        "weights-only single-token eval_loss not bit-exact: {single_actual} vs {single_expected}"
    );

    // Also verify load_weights() on a full checkpoint loads byte-exact weights and zeroes m/v
    let _ = dst.train_step(&ctx, &d_toks, &d_tgts, step_opt(2)).unwrap();
    let loaded_w = dst.load_weights(&full_path, stream).unwrap();
    assert!(!loaded_w.loaded_optimizer_state);
    assert_eq!(snapshot_all_weights(&dst, &ctx), src_weights);
    assert!(
        (dst.eval_loss(&ctx, &eval_toks, &eval_tgts).unwrap() - expected_loss).abs() <= 1e-6
    );
    single_dst.load_weights(&full_path, stream).unwrap();
    assert_eq!(
        single_dst.eval_loss(&ctx, &s_toks, &s_tgts).unwrap().to_bits(),
        single_expected.to_bits()
    );
    for desc in dst.weight_descriptors() {
        let (m, v) = dst.download_optimizer_state(&desc.name, stream).unwrap();
        assert!(m.iter().all(|&b| b == 0) && v.iter().all(|&b| b == 0));
    }

    // Verify LoadCheckpointOptions::weights_only().with_zero_optimizer_if_missing(false) preserves m/v
    let _ = dst.train_step(&ctx, &d_toks, &d_tgts, step_opt(3)).unwrap();
    let saved_opt = snapshot_all_opt(&dst, &ctx);
    dst.load_checkpoint_with_options(
        &weights_path,
        LoadCheckpointOptions::weights_only().with_zero_optimizer_if_missing(false),
        stream,
    )
    .unwrap();
    assert_eq!(snapshot_all_opt(&dst, &ctx), saved_opt);
}

// ============================================================================
// 6. Corruption, Error & Atomic GPU Preservation Tests
// ============================================================================

#[test]
fn corrupted_or_mismatched_checkpoints_fail_cleanly_without_corrupting_gpu_state() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let dir = TempDir::new("corruption");
    let valid_path = dir.file("valid.xla1080c");

    let cfg = small_cfg(TargetArch::Sm61);
    let mut src = Transformer4BitEngine::new(&ctx, cfg).expect("src");
    let (toks, tgts) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, 1);
    let _ = src.train_step(&ctx, &toks, &tgts, step_opt(1)).unwrap();
    src.save_checkpoint(&valid_path, &TrainingCheckpointMeta::new(1, 7), stream)
        .unwrap();

    // Standalone header + full file verification passes on valid file
    let hdr = read_checkpoint_header(&valid_path).expect("read_checkpoint_header");
    assert_eq!(hdr.arch.n_layers, cfg.n_layers);
    verify_checkpoint_file(&valid_path).expect("verify_checkpoint_file");

    let valid_bytes = fs::read(&valid_path).unwrap();

    // Live target engine with distinct weights so any partial mutation is detectable
    let mut live = Transformer4BitEngine::new(&ctx, cfg).expect("live");
    let (t2, y2) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, 9);
    let _ = live.train_step(&ctx, &t2, &y2, step_opt(2)).unwrap();
    let before_weights = snapshot_all_weights(&live, &ctx);
    let before_opt = snapshot_all_opt(&live, &ctx);

    let assert_unchanged = |eng: &Transformer4BitEngine, label: &str| {
        assert_eq!(
            snapshot_all_weights(eng, &ctx),
            before_weights,
            "{label}: live GPU weights were corrupted on failed load!"
        );
        assert_eq!(
            snapshot_all_opt(eng, &ctx),
            before_opt,
            "{label}: live GPU optimizer state was corrupted on failed load!"
        );
    };

    // (a) Truncated file (empty, partial preamble, mid-header, mid-payload)
    for (name, cut) in [
        ("empty", 0usize),
        ("partial_preamble", 16),
        ("mid_header", 48),
        ("mid_payload", valid_bytes.len() - 17),
    ] {
        let p = dir.file(&format!("trunc_{name}.bin"));
        fs::write(&p, &valid_bytes[..cut]).unwrap();
        let err = live.load_checkpoint(&p, stream).unwrap_err();
        assert!(
            matches!(err, CodegenError::Checkpoint(_)),
            "trunc_{name}: expected CodegenError::Checkpoint, got {err:?}"
        );
        assert_unchanged(&live, name);
    }

    // (b) Bad magic
    {
        let p = dir.file("bad_magic.bin");
        let mut b = valid_bytes.clone();
        b[0..8].copy_from_slice(b"NOTXLA!!");
        assert_ne!(&b[0..8], &CHECKPOINT_MAGIC);
        fs::write(&p, &b).unwrap();
        let err = live.load_checkpoint(&p, stream).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("magic"), "expected magic error, got: {msg}");
        assert_unchanged(&live, "bad_magic");
    }

    // (c) Unsupported version
    {
        let p = dir.file("bad_version.bin");
        let mut b = valid_bytes.clone();
        b[8..12].copy_from_slice(&99u32.to_le_bytes());
        fs::write(&p, &b).unwrap();
        let err = live.load_checkpoint(&p, stream).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("version"),
            "expected version error, got: {msg}"
        );
        assert_unchanged(&live, "bad_version");
    }

    // (d) Flipped byte in header -> header CRC32 mismatch
    {
        let p = dir.file("flip_header.bin");
        let mut b = valid_bytes.clone();
        b[40] ^= 0x01;
        fs::write(&p, &b).unwrap();
        let err = live.load_checkpoint(&p, stream).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("CRC32"),
            "expected header CRC32 error, got: {msg}"
        );
        assert_unchanged(&live, "flip_header");
    }

    // (e) Flipped byte in very last byte of payload -> payload CRC32 mismatch, ZERO GPU mutation
    {
        let p = dir.file("flip_last_payload_byte.bin");
        let mut b = valid_bytes.clone();
        let last_idx = b.len() - 1;
        b[last_idx] ^= 0x80;
        fs::write(&p, &b).unwrap();
        let err = live.load_checkpoint(&p, stream).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("CRC32"),
            "expected payload CRC32 error, got: {msg}"
        );
        assert!(verify_checkpoint_file(&p).is_err());
        assert_unchanged(&live, "flip_last_payload_byte");
    }

    // (f) Architectural mismatches: n_layers, d_model, q4_group_size, d_ffn, vocab_size
    let bad_configs: Vec<(&str, Transformer4BitConfig)> = vec![
        ("n_layers", {
            let mut c = cfg;
            c.n_layers = 3;
            c
        }),
        ("d_model", {
            let mut c = cfg;
            c.d_model = 256;
            c.n_heads = 4;
            c.n_kv_heads = 4;
            c
        }),
        ("q4_group_size", {
            let mut c = cfg;
            c.q4_group_size = 64;
            c
        }),
        ("d_ffn", {
            let mut c = cfg;
            c.d_ffn = 512;
            c
        }),
        ("vocab_size", {
            let mut c = cfg;
            c.vocab_size = 512;
            c
        }),
    ];

    for (field, bad_cfg) in bad_configs {
        let mut bad_eng = Transformer4BitEngine::new(&ctx, bad_cfg).expect("bad_eng");
        let snap = snapshot_all_weights(&bad_eng, &ctx);
        let err = bad_eng.load_checkpoint(&valid_path, stream).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains(field),
            "expected mismatch error mentioning '{field}', got: {msg}"
        );
        assert_eq!(
            snapshot_all_weights(&bad_eng, &ctx),
            snap,
            "architectural mismatch ({field}) must not mutate GPU weights"
        );
    }
}

// ============================================================================
// 7. PlannedTrainingStep Parameter Save/Load Round-Trip
// ============================================================================

#[test]
fn planned_training_step_parameter_save_and_load_roundtrip() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let dir = TempDir::new("planned_params");
    let path = dir.file("planned_params.xla1080p");

    let mut gb = GraphBuilder::new();
    let x = gb.input("x", vec![8, 64], DType::F32).unwrap();
    let w1 = gb
        .parameter("w1", vec![64, 64], DType::q4(32).unwrap(), true)
        .unwrap();
    let bias = gb.parameter("bias", vec![64], DType::F32, true).unwrap();
    let y = gb.gemm(x, w1, false, true, GemmEpilogue::None).unwrap();
    let out = gb.add(y, bias).unwrap();
    let loss = gb.sum(out, vec![0, 1], false).unwrap();
    let graph = gb.build(vec![loss]).unwrap();

    let cfg = TrainingPlanConfig::new(
        AutogradConfig::pretrain_q4_ste(loss),
        64 * 1024 * 1024,
        TargetArch::Sm61,
    );
    let step_a = PlannedTrainingStep::compile(&ctx, &graph, cfg.clone()).unwrap();
    let step_b = PlannedTrainingStep::compile(&ctx, &graph, cfg).unwrap();

    let w1_vals: Vec<f32> = (0..64 * 64).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
    let w1_bytes = quantize_q4_host(&w1_vals, 32).unwrap();
    let bias_vals: Vec<f32> = (0..64).map(|i| (i as f32) * 0.125 - 4.0).collect();
    let bias_bytes: Vec<u8> = bias_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    step_a.upload_parameter("w1", &w1_bytes, stream).unwrap();
    step_a.upload_parameter("bias", &bias_bytes, stream).unwrap();
    assert_eq!(step_a.param_names(), vec!["bias", "w1"]);

    step_a.save_parameters(&path, stream).unwrap();
    step_b.load_parameters(&path, stream).unwrap();

    assert_eq!(step_b.download_parameter("w1", stream).unwrap(), w1_bytes);
    assert_eq!(
        step_b.download_parameter("bias", stream).unwrap(),
        bias_bytes
    );

    // Corrupted parameter checkpoint fails cleanly without overwriting VRAM
    let mut f = OpenOptions::new().read(true).write(true).open(&path).unwrap();
    let mut last = [0u8; 1];
    f.seek(SeekFrom::End(-1)).unwrap();
    f.read_exact(&mut last).unwrap();
    f.seek(SeekFrom::End(-1)).unwrap();
    f.write_all(&[last[0] ^ 0xFF]).unwrap();
    f.sync_all().unwrap();

    assert!(step_b.load_parameters(&path, stream).is_err());
    assert_eq!(step_b.download_parameter("w1", stream).unwrap(), w1_bytes);
}
