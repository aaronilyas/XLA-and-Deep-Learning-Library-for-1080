//! Comprehensive unit and GPU integration verification suite for GGUF v3 (`Q4_0`/`F16`/`F32`)
//! and HuggingFace Safetensors (`F32`/`F16`) export/import on [`Transformer4BitEngine`].

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use xla_codegen::{
    dequantize_gguf_q4_0_to_f32, dequantize_q4_host, permute_rope_hf_to_interleaved,
    permute_rope_interleaved_to_hf, quantize_f32_to_gguf_q4_0, quantize_q4_host, read_gguf_info,
    read_safetensors_header, repack_gguf_q4_0_to_q4, repack_q4_to_gguf_q4_0, validate_q4_bytes,
    AdamWParams, CodegenError, GgufExportDType, GgufExportOptions, GgufMetadataValue,
    GgufTokenizerMeta, RematPolicy, SafetensorsDType, SafetensorsExportOptions, TargetArch,
    Transformer4BitConfig, Transformer4BitEngine, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_0,
    GGUF_MAGIC, GGUF_Q4_0_BLOCK_BYTES, GGUF_QUANTIZATION_VERSION, GGUF_VERSION,
};
use xla_cpu_ref::f16::{f16_to_f32, f32_to_f16};
use xla_ir::q4_layout;
use xla_runtime::DeviceContext;

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("xla1080_export_test_{label}_{pid}_{id}"));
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

fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i.wrapping_mul(37).wrapping_add(seed * 101)) % 1009) as f32;
            (x / 504.0 - 1.0) * scale
        })
        .collect()
}

fn mha_cfg(arch: TargetArch, q4_group_size: usize) -> Transformer4BitConfig {
    Transformer4BitConfig {
        vocab_size: 256,
        n_layers: 2,
        d_model: 128,
        n_heads: 2,
        n_kv_heads: 2,
        head_dim: 64,
        d_ffn: 256,
        q4_group_size,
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
        no_rope_layer_interval: None,
        lm_head_vocab_tile: 0,
        lm_head_chunk_tokens: 64,
        num_slots: 1,
        arch,
        inference_only: false,
        skip_weight_init: false,
        qk_norm: false,
    }
}

fn gqa_cfg(arch: TargetArch) -> Transformer4BitConfig {
    Transformer4BitConfig {
        vocab_size: 256,
        n_layers: 2,
        d_model: 256,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        d_ffn: 512,
        q4_group_size: 32,
        batch_size: 2,
        seq_len: 32,
        rope_theta: 500_000.0,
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
        no_rope_layer_interval: None,
        lm_head_vocab_tile: 0,
        lm_head_chunk_tokens: 64,
        num_slots: 1,
        arch,
        inference_only: false,
        skip_weight_init: false,
        qk_norm: false,
    }
}

fn make_batch(
    batch_size: usize,
    seq_len: usize,
    vocab_size: usize,
    step: u32,
) -> (Vec<u32>, Vec<u32>) {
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

fn snapshot_weights(engine: &Transformer4BitEngine, ctx: &DeviceContext) -> Vec<(String, Vec<u8>)> {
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

fn snapshot_opt(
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

fn assert_all_opt_zero(engine: &Transformer4BitEngine, ctx: &DeviceContext) {
    for (name, m, v) in snapshot_opt(engine, ctx) {
        assert!(
            m.iter().all(|&b| b == 0),
            "expected zero Adam m for '{name}'"
        );
        assert!(
            v.iter().all(|&b| b == 0),
            "expected zero Adam v for '{name}'"
        );
    }
}

fn apply_interleaved_rope_f64(x: &[f64], pos: usize, rope_theta: f64) -> Vec<f64> {
    let hd = x.len();
    let mut dst = vec![0.0f64; hd];
    for i in 0..(hd / 2) {
        let freq = rope_theta.powf(-2.0 * (i as f64) / (hd as f64));
        let (s, c) = ((pos as f64) * freq).sin_cos();
        dst[2 * i] = x[2 * i] * c - x[2 * i + 1] * s;
        dst[2 * i + 1] = x[2 * i] * s + x[2 * i + 1] * c;
    }
    dst
}

fn apply_hf_half_split_rope_f64(x: &[f64], pos: usize, rope_theta: f64) -> Vec<f64> {
    let hd = x.len();
    let half = hd / 2;
    let mut dst = vec![0.0f64; hd];
    for i in 0..half {
        let freq = rope_theta.powf(-2.0 * (i as f64) / (hd as f64));
        let (s, c) = ((pos as f64) * freq).sin_cos();
        dst[i] = x[i] * c - x[i + half] * s;
        dst[i + half] = x[i] * s + x[i + half] * c;
    }
    dst
}

fn matvec_f64(w: &[f32], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; rows];
    for r in 0..rows {
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += f64::from(w[r * cols + c]) * x[c];
        }
        out[r] = acc;
    }
    out
}

// ============================================================================
// 1. Binary Codec & Math Unit Tests
// ============================================================================

#[test]
fn q4_block_to_gguf_q4_0_repack_exact_nibbles_and_fallbacks() {
    // 1. Direct g=32 repack: exact nibble mapping + f16 scale bit-match with xla_cpu_ref::f16
    let numel = 32 * 7;
    let vals = det_f32(numel, 42, 3.7);
    let q4 = quantize_q4_host(&vals, 32).expect("quantize q4");
    let q4_0 = repack_q4_to_gguf_q4_0(&q4, numel, 32).expect("repack to Q4_0");
    assert_eq!(q4_0.len(), 7 * GGUF_Q4_0_BLOCK_BYTES);

    // Manually verify every block's f16 scale and GGML Q4_0 nibble layout:
    // low nibble of qs[j] = elem j (0..15), high nibble of qs[j] = elem j+16 (16..31)
    let layout = q4_layout(numel, 32).unwrap();
    for b in 0..7 {
        let scale_off = layout.scales_offset + b * 4;
        let orig_scale = f32::from_le_bytes(q4[scale_off..scale_off + 4].try_into().unwrap());
        let expected_d_bits = f32_to_f16(orig_scale);
        let blk = &q4_0[b * 18..(b + 1) * 18];
        let got_d_bits = u16::from_le_bytes([blk[0], blk[1]]);
        assert_eq!(got_d_bits, expected_d_bits, "block {b} f16 scale mismatch");

        for j in 0..16 {
            let e_lo = b * 32 + j;
            let e_hi = b * 32 + j + 16;
            let xla_lo = if e_lo % 2 == 0 {
                q4[e_lo / 2] & 0x0F
            } else {
                (q4[e_lo / 2] >> 4) & 0x0F
            };
            let xla_hi = if e_hi % 2 == 0 {
                q4[e_hi / 2] & 0x0F
            } else {
                (q4[e_hi / 2] >> 4) & 0x0F
            };
            assert_eq!(blk[2 + j] & 0x0F, xla_lo, "block {b} low nibble j={j}");
            assert_eq!(
                (blk[2 + j] >> 4) & 0x0F,
                xla_hi,
                "block {b} high nibble j={j}"
            );
        }
    }

    // Round-trip Q4_0 -> Q4Block(g=32): nibbles bit-identical, scales match f16_to_f32(f32_to_f16(s))
    let q4_rt = repack_gguf_q4_0_to_q4(&q4_0, numel, 32).expect("repack back to Q4Block");
    validate_q4_bytes(&q4_rt, numel, 32).expect("valid Q4Block");
    assert_eq!(
        &q4_rt[..layout.nibble_bytes],
        &q4[..layout.nibble_bytes],
        "nibbles must round-trip bit-for-bit"
    );
    let deq_orig = dequantize_q4_host(&q4, numel, 32).unwrap();
    let deq_q4_0 = dequantize_gguf_q4_0_to_f32(&q4_0, numel).unwrap();
    let deq_rt = dequantize_q4_host(&q4_rt, numel, 32).unwrap();
    assert_eq!(deq_q4_0, deq_rt, "Q4_0 and repacked Q4Block must dequant identically");
    let max_diff = deq_orig
        .iter()
        .zip(&deq_rt)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 2e-3,
        "f16 scale rounding diff too large: {max_diff}"
    );

    // 2. External llama.cpp Q4_0 block with NEGATIVE scale `d < 0`
    let mut neg_q4_0 = vec![0u8; GGUF_Q4_0_BLOCK_BYTES];
    let neg_d = f32_to_f16(-0.25f32);
    neg_q4_0[0..2].copy_from_slice(&neg_d.to_le_bytes());
    for j in 0..16 {
        let q0 = (j as u8) & 0x0F;
        let q1 = ((15 - j) as u8) & 0x0F;
        neg_q4_0[2 + j] = q0 | (q1 << 4);
    }
    let expected_neg = dequantize_gguf_q4_0_to_f32(&neg_q4_0, 32).unwrap();
    let q4_from_neg = repack_gguf_q4_0_to_q4(&neg_q4_0, 32, 32).expect("import negative d Q4_0");
    validate_q4_bytes(&q4_from_neg, 32, 32).expect("repacked negative d must have scale >= 0");
    let got_neg = dequantize_q4_host(&q4_from_neg, 32, 32).unwrap();
    let max_neg_err = expected_neg
        .iter()
        .zip(&got_neg)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_neg_err <= 0.16,
        "negative-scale Q4_0 requant error too large: {max_neg_err}"
    );

    // 3. Fallback when group_size != 32 (g=64 and g=128)
    for gs in [64usize, 128usize] {
        let n = 256;
        let v = det_f32(n, gs, 2.0);
        let q4_g = quantize_q4_host(&v, gs).unwrap();
        let ref_vals = dequantize_q4_host(&q4_g, n, gs).unwrap();
        let packed = repack_q4_to_gguf_q4_0(&q4_g, n, gs).expect("repack non-32 gs to Q4_0");
        assert_eq!(packed.len(), (n / 32) * GGUF_Q4_0_BLOCK_BYTES);
        let unpacked_f32 = dequantize_gguf_q4_0_to_f32(&packed, n).unwrap();
        let max_err = ref_vals
            .iter()
            .zip(&unpacked_f32)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 0.25,
            "g={gs} -> Q4_0 dequant mismatch too large: {max_err}"
        );
        let back_q4 = repack_gguf_q4_0_to_q4(&packed, n, gs).expect("repack Q4_0 back to non-32");
        validate_q4_bytes(&back_q4, n, gs).expect("valid Q4Block after non-32 round-trip");
    }

    // 4. Verify direct quantize_f32_to_gguf_q4_0 handles all-zero block cleanly
    let zeros = vec![0.0f32; 64];
    let z_q4_0 = quantize_f32_to_gguf_q4_0(&zeros).unwrap();
    let z_deq = dequantize_gguf_q4_0_to_f32(&z_q4_0, 64).unwrap();
    assert!(z_deq.iter().all(|&x| x == 0.0));
    assert_eq!(f16_to_f32(u16::from_le_bytes([z_q4_0[0], z_q4_0[1]])), 0.0);
}

#[test]
fn rope_permutation_involution_and_dot_product_equivalence() {
    for &(n_heads, n_kv_heads, head_dim, d_model, rope_theta) in &[
        (2usize, 2usize, 64usize, 128usize, 10_000.0f64),
        (4usize, 2usize, 128usize, 512usize, 500_000.0f64),
    ] {
        let w_q = det_f32(n_heads * head_dim * d_model, 7, 0.8);
        let w_k = det_f32(n_kv_heads * head_dim * d_model, 13, 0.8);

        // Exact inverse in both directions
        let w_q_hf = permute_rope_interleaved_to_hf(&w_q, n_heads, head_dim, d_model).unwrap();
        let w_q_back = permute_rope_hf_to_interleaved(&w_q_hf, n_heads, head_dim, d_model).unwrap();
        assert_eq!(w_q, w_q_back, "q_proj RoPE perm must be exact inverse");

        let w_k_hf = permute_rope_interleaved_to_hf(&w_k, n_kv_heads, head_dim, d_model).unwrap();
        let w_k_back =
            permute_rope_hf_to_interleaved(&w_k_hf, n_kv_heads, head_dim, d_model).unwrap();
        assert_eq!(w_k, w_k_back, "k_proj RoPE perm must be exact inverse");

        // Mathematical RoPE equivalence: Q·K dot product under interleaved RoPE on (W_q, W_k)
        // MUST equal Q·K dot product under HuggingFace half-split RoPE on (perm(W_q), perm(W_k))
        let h_q: Vec<f64> = det_f32(d_model, 19, 1.0)
            .into_iter()
            .map(f64::from)
            .collect();
        let h_k: Vec<f64> = det_f32(d_model, 29, 1.0)
            .into_iter()
            .map(f64::from)
            .collect();

        let q_xla_all = matvec_f64(&w_q, n_heads * head_dim, d_model, &h_q);
        let k_xla_all = matvec_f64(&w_k, n_kv_heads * head_dim, d_model, &h_k);
        let q_hf_all = matvec_f64(&w_q_hf, n_heads * head_dim, d_model, &h_q);
        let k_hf_all = matvec_f64(&w_k_hf, n_kv_heads * head_dim, d_model, &h_k);

        let group_ratio = n_heads / n_kv_heads;
        let mut max_dot_err = 0.0f64;
        let mut max_unpermuted_diff = 0.0f64;

        for &(pos_q, pos_k) in &[(0usize, 0usize), (7, 3), (137, 42)] {
            for h in 0..n_heads {
                let kvh = h / group_ratio;
                let q_xla_r = apply_interleaved_rope_f64(
                    &q_xla_all[h * head_dim..(h + 1) * head_dim],
                    pos_q,
                    rope_theta,
                );
                let k_xla_r = apply_interleaved_rope_f64(
                    &k_xla_all[kvh * head_dim..(kvh + 1) * head_dim],
                    pos_k,
                    rope_theta,
                );
                let dot_xla: f64 = q_xla_r.iter().zip(&k_xla_r).map(|(a, b)| a * b).sum();

                let q_hf_r = apply_hf_half_split_rope_f64(
                    &q_hf_all[h * head_dim..(h + 1) * head_dim],
                    pos_q,
                    rope_theta,
                );
                let k_hf_r = apply_hf_half_split_rope_f64(
                    &k_hf_all[kvh * head_dim..(kvh + 1) * head_dim],
                    pos_k,
                    rope_theta,
                );
                let dot_hf: f64 = q_hf_r.iter().zip(&k_hf_r).map(|(a, b)| a * b).sum();

                max_dot_err = max_dot_err.max((dot_xla - dot_hf).abs());

                // Compare against unpermuted HF RoPE to prove permutation is non-trivial
                let q_wrong = apply_hf_half_split_rope_f64(
                    &q_xla_all[h * head_dim..(h + 1) * head_dim],
                    pos_q,
                    rope_theta,
                );
                let k_wrong = apply_hf_half_split_rope_f64(
                    &k_xla_all[kvh * head_dim..(kvh + 1) * head_dim],
                    pos_k,
                    rope_theta,
                );
                let dot_wrong: f64 = q_wrong.iter().zip(&k_wrong).map(|(a, b)| a * b).sum();
                max_unpermuted_diff = max_unpermuted_diff.max((dot_xla - dot_wrong).abs());
            }
        }

        assert!(
            max_dot_err < 1e-6,
            "permuted HF RoPE Q·K dot product must match interleaved RoPE: max_err={max_dot_err}"
        );
        assert!(
            max_unpermuted_diff > 1e-1,
            "expected unpermuted HF RoPE to diverge meaningfully, got {max_unpermuted_diff}"
        );
    }
}

// ============================================================================
// 2. End-to-End GPU Round-Trip Tests (MHA, GQA, Non-32 Q4, Tokenizer Transplant)
// ============================================================================

#[test]
fn gguf_v3_mha_roundtrip_f32_f16_q4_0_and_tokenizer_transplant() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let dir = TempDir::new("gguf_mha");
    let cfg = mha_cfg(TargetArch::Sm61, 32);

    let mut engine = Transformer4BitEngine::new(&ctx, cfg).expect("init engine");

    // Train a few steps so weights, norms, and AdamW moments are non-trivial
    for step in 1..=4u32 {
        let (tok, tgt) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, step);
        engine
            .train_step(&ctx, &tok, &tgt, step_opt(step))
            .expect("train step");
    }

    let (eval_tok, eval_tgt) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, 99);
    let ref_loss = engine.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
    assert!(ref_loss.is_finite() && ref_loss > 0.0);

    // Build rich tokenizer metadata including chat_template, merges, pad_token_id, and extra_kv
    let mut tok_meta = GgufTokenizerMeta::synthetic_for_vocab(cfg.vocab_size);
    tok_meta.pad_token_id = Some(0);
    tok_meta.merges = Some(vec!["a b".into(), "c d".into()]);
    tok_meta.chat_template = Some("{% for m in messages %}{{ m.content }}{% endfor %}".into());
    tok_meta.extra_kv.push((
        "tokenizer.ggml.add_bos_token".into(),
        GgufMetadataValue::Bool(true),
    ));

    // A) GGUF F32 with custom 64-byte alignment + tokenizer
    let f32_path = dir.file("model_f32.gguf");
    let f32_opts = GgufExportOptions::new(GgufExportDType::F32)
        .with_model_name("xla1080-mha-f32")
        .with_context_length(512)
        .with_alignment(64)
        .with_tokenizer(tok_meta.clone());
    let f32_info = engine.export_gguf(&f32_path, &f32_opts, stream).unwrap();

    // Verify raw binary header magic & version
    let mut head_bytes = [0u8; 8];
    File::open(&f32_path)
        .unwrap()
        .read_exact(&mut head_bytes)
        .unwrap();
    assert_eq!(&head_bytes[0..4], &GGUF_MAGIC);
    assert_eq!(
        u32::from_le_bytes(head_bytes[4..8].try_into().unwrap()),
        GGUF_VERSION
    );

    // Verify read_gguf_info and all required llama metadata + alignment + reversed ne dims
    let parsed_f32 = read_gguf_info(&f32_path).unwrap();
    assert_eq!(parsed_f32.version, GGUF_VERSION);
    assert_eq!(parsed_f32.alignment, 64);
    assert_eq!(parsed_f32.tensor_data_offset % 64, 0);
    assert_eq!(parsed_f32.file_size, f32_info.file_size);
    assert_eq!(parsed_f32.tensors.len(), 3 + 9 * cfg.n_layers);
    assert_eq!(
        parsed_f32
            .get_metadata("general.architecture")
            .and_then(GgufMetadataValue::as_str),
        Some("llama")
    );
    assert_eq!(
        parsed_f32
            .get_metadata("general.file_type")
            .and_then(GgufMetadataValue::as_u32),
        Some(0)
    );
    assert_eq!(
        parsed_f32
            .get_metadata("general.quantization_version")
            .and_then(GgufMetadataValue::as_u32),
        Some(GGUF_QUANTIZATION_VERSION)
    );
    assert_eq!(
        parsed_f32
            .get_metadata("llama.context_length")
            .and_then(GgufMetadataValue::as_u32),
        Some(512)
    );
    assert_eq!(
        parsed_f32.get_tensor("token_embd.weight").unwrap().dimensions,
        vec![cfg.d_model as u64, cfg.vocab_size as u64]
    );
    assert_eq!(
        parsed_f32
            .get_tensor("blk.0.ffn_down.weight")
            .unwrap()
            .dimensions,
        vec![cfg.d_ffn as u64, cfg.d_model as u64]
    );
    for t in &parsed_f32.tensors {
        assert_eq!(t.offset % 64, 0, "tensor '{}' offset misaligned", t.name);
        assert_eq!(t.ggml_type, GGML_TYPE_F32);
    }

    // Verify tokenizer transplant round-trip via GgufTokenizerMeta::from_gguf
    let transplanted_tok = GgufTokenizerMeta::from_gguf(&f32_path).unwrap();
    assert_eq!(transplanted_tok, tok_meta);

    // Import F32 GGUF into fresh engine (with dirty optimizer state first to verify zeroing)
    let mut imported = Transformer4BitEngine::new(&ctx, cfg).unwrap();
    imported
        .train_step(&ctx, &eval_tok, &eval_tgt, step_opt(1))
        .unwrap();
    imported.import_gguf(&f32_path, stream).unwrap();
    assert_all_opt_zero(&imported, &ctx);
    let loss_f32 = imported.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
    assert!(
        (loss_f32 - ref_loss).abs() < 5e-6,
        "GGUF F32 round-trip eval_loss mismatch: ref={ref_loss}, got={loss_f32}"
    );

    // B) GGUF F16
    let f16_path = dir.file("model_f16.gguf");
    let f16_opts = GgufExportOptions::new(GgufExportDType::F16).with_tokenizer(transplanted_tok.clone());
    engine.export_gguf(&f16_path, &f16_opts, stream).unwrap();
    let parsed_f16 = read_gguf_info(&f16_path).unwrap();
    assert_eq!(
        parsed_f16
            .get_metadata("general.file_type")
            .and_then(GgufMetadataValue::as_u32),
        Some(1)
    );
    assert_eq!(
        parsed_f16.get_tensor("blk.0.attn_norm.weight").unwrap().ggml_type,
        GGML_TYPE_F32
    );
    assert_eq!(
        parsed_f16.get_tensor("blk.0.attn_q.weight").unwrap().ggml_type,
        GGML_TYPE_F16
    );
    imported.import_gguf(&f16_path, stream).unwrap();
    let loss_f16 = imported.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
    assert!(
        (loss_f16 - ref_loss).abs() < 2e-3,
        "GGUF F16 round-trip eval_loss mismatch: ref={ref_loss}, got={loss_f16}"
    );

    // C) GGUF Q4_0 (default F16 embd, Q4_0 linears + output, F32 norms)
    let q4_path = dir.file("model_q4_0.gguf");
    let q4_opts = GgufExportOptions::new(GgufExportDType::Q4_0)
        .with_model_name("xla1080-mha-q4_0")
        .with_tokenizer(transplanted_tok);
    engine.export_gguf(&q4_path, &q4_opts, stream).unwrap();
    let parsed_q4 = read_gguf_info(&q4_path).unwrap();
    assert_eq!(
        parsed_q4
            .get_metadata("general.file_type")
            .and_then(GgufMetadataValue::as_u32),
        Some(2)
    );
    assert_eq!(
        parsed_q4.get_tensor("token_embd.weight").unwrap().ggml_type,
        GGML_TYPE_F16
    );
    assert_eq!(
        parsed_q4.get_tensor("blk.0.attn_q.weight").unwrap().ggml_type,
        GGML_TYPE_Q4_0
    );
    assert_eq!(
        parsed_q4.get_tensor("output.weight").unwrap().ggml_type,
        GGML_TYPE_Q4_0
    );
    assert_eq!(
        parsed_q4.get_tensor("output_norm.weight").unwrap().ggml_type,
        GGML_TYPE_F32
    );
    imported.import_gguf(&q4_path, stream).unwrap();
    let loss_q4 = imported.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
    assert!(
        (loss_q4 - ref_loss).abs() < 2e-3,
        "GGUF Q4_0 round-trip eval_loss mismatch: ref={ref_loss}, got={loss_q4}"
    );

    // D) GGUF Q4_0 with explicit Q4_0 embeddings too
    let q4_all_path = dir.file("model_q4_0_embd.gguf");
    let q4_all_opts = GgufExportOptions::new(GgufExportDType::Q4_0)
        .with_embd_dtype(GgufExportDType::Q4_0);
    engine
        .export_gguf(&q4_all_path, &q4_all_opts, stream)
        .unwrap();
    assert_eq!(
        read_gguf_info(&q4_all_path)
            .unwrap()
            .get_tensor("token_embd.weight")
            .unwrap()
            .ggml_type,
        GGML_TYPE_Q4_0
    );
    imported.import_gguf(&q4_all_path, stream).unwrap();
    let loss_q4_embd = imported.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
    assert!(
        (loss_q4_embd - ref_loss).abs() < 5e-2,
        "GGUF Q4_0 (with Q4_0 embd) eval_loss drift too large: ref={ref_loss}, got={loss_q4_embd}"
    );
}

#[test]
fn safetensors_mha_roundtrip_f32_f16_and_rope_permutation_proof() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let dir = TempDir::new("safetensors_mha");
    let cfg = mha_cfg(TargetArch::Sm61, 32);

    let mut engine = Transformer4BitEngine::new(&ctx, cfg).unwrap();
    for step in 1..=4u32 {
        let (tok, tgt) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, step);
        engine
            .train_step(&ctx, &tok, &tgt, step_opt(step))
            .unwrap();
    }

    let (eval_tok, eval_tgt) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, 77);
    let ref_loss = engine.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();

    // Verify hf_config_json contains exact architecture fields
    let hf_cfg = engine.hf_config_json();
    assert!(hf_cfg.contains("\"LlamaForCausalLM\""));
    assert!(hf_cfg.contains("\"hidden_size\": 128"));
    assert!(hf_cfg.contains("\"intermediate_size\": 256"));
    assert!(hf_cfg.contains("\"num_hidden_layers\": 2"));
    assert!(hf_cfg.contains("\"num_attention_heads\": 2"));
    assert!(hf_cfg.contains("\"num_key_value_heads\": 2"));
    assert!(hf_cfg.contains("\"vocab_size\": 256"));
    assert!(hf_cfg.contains("\"tie_word_embeddings\": false"));

    // A) Safetensors F32 with HF RoPE permutation + escaped custom metadata
    let st_f32_path = dir.file("model_f32.safetensors");
    let st_f32_opts = SafetensorsExportOptions::new(SafetensorsDType::F32)
        .with_permute_rope_for_hf(true)
        .with_metadata("note", "line1\n\"quoted\"\\slash");
    let hdr_f32 = engine
        .export_safetensors(&st_f32_path, &st_f32_opts, stream)
        .unwrap();

    // Verify raw file layout and parsed header
    let parsed_f32 = read_safetensors_header(&st_f32_path).unwrap();
    assert_eq!(parsed_f32, hdr_f32);
    assert_eq!(parsed_f32.tensors.len(), 3 + 9 * cfg.n_layers);
    assert_eq!(
        parsed_f32.metadata.get("note").map(String::as_str),
        Some("line1\n\"quoted\"\\slash")
    );
    assert_eq!(
        parsed_f32.metadata.get("format").map(String::as_str),
        Some("pt")
    );
    assert_eq!(
        parsed_f32
            .metadata
            .get("xla1080.rope_layout")
            .map(String::as_str),
        Some("half_split")
    );

    // Verify contiguous non-overlapping offsets cover exact payload bytes
    let mut ranges: Vec<(u64, u64)> = parsed_f32
        .tensors
        .values()
        .map(|t| t.data_offsets)
        .collect();
    ranges.sort_by_key(|&(s, _)| s);
    assert_eq!(ranges[0].0, 0);
    for w in ranges.windows(2) {
        assert_eq!(w[0].1, w[1].0, "Safetensors payloads must be tightly contiguous");
    }
    assert_eq!(
        parsed_f32.data_start + ranges.last().unwrap().1,
        parsed_f32.file_size
    );

    // Import with permute_rope_from_hf = true -> exact eval_loss match
    let mut imported = Transformer4BitEngine::new(&ctx, cfg).unwrap();
    imported
        .train_step(&ctx, &eval_tok, &eval_tgt, step_opt(1))
        .unwrap();
    imported
        .import_safetensors(&st_f32_path, true, stream)
        .unwrap();
    assert_all_opt_zero(&imported, &ctx);
    let loss_st_f32 = imported.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
    assert!(
        (loss_st_f32 - ref_loss).abs() < 5e-6,
        "Safetensors F32 round-trip eval_loss mismatch: ref={ref_loss}, got={loss_st_f32}"
    );

    // Proof that RoPE permutation actually took effect on GPU: importing HF-permuted weights
    // WITHOUT inverse permutation MUST produce a noticeably different loss!
    imported
        .import_safetensors(&st_f32_path, false, stream)
        .unwrap();
    let loss_wrong_rope = imported.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
    assert!(
        (loss_wrong_rope - ref_loss).abs() > 1e-4,
        "expected mismatched RoPE layout to alter eval_loss: ref={ref_loss}, got={loss_wrong_rope}"
    );

    // B) Safetensors F16 (with norms kept F32 and also norms in F16)
    let st_f16_path = dir.file("model_f16.safetensors");
    let st_f16_opts = SafetensorsExportOptions::new(SafetensorsDType::F16)
        .with_keep_norms_f32(true)
        .with_permute_rope_for_hf(true);
    engine
        .export_safetensors(&st_f16_path, &st_f16_opts, stream)
        .unwrap();
    let parsed_f16 = read_safetensors_header(&st_f16_path).unwrap();
    assert_eq!(
        parsed_f16.tensors["model.layers.0.input_layernorm.weight"].dtype,
        "F32"
    );
    assert_eq!(
        parsed_f16.tensors["model.layers.0.self_attn.q_proj.weight"].dtype,
        "F16"
    );
    imported
        .import_safetensors(&st_f16_path, true, stream)
        .unwrap();
    let loss_st_f16 = imported.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
    assert!(
        (loss_st_f16 - ref_loss).abs() < 2e-3,
        "Safetensors F16 round-trip eval_loss mismatch: ref={ref_loss}, got={loss_st_f16}"
    );
}

#[test]
fn gqa_and_non32_group_size_gpu_roundtrip() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let dir = TempDir::new("gqa_roundtrip");

    // 1. GQA model: 2L, D=256, F=512, 4Hx64D, 2KV, V=256, g=32
    let cfg = gqa_cfg(TargetArch::Sm61);
    let mut engine = Transformer4BitEngine::new(&ctx, cfg).unwrap();
    for step in 1..=3u32 {
        let (tok, tgt) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, step);
        engine
            .train_step(&ctx, &tok, &tgt, step_opt(step))
            .unwrap();
    }
    let (eval_tok, eval_tgt) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, 55);
    let ref_loss = engine.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();

    // GGUF Q4_0 & F32 on GQA
    let gguf_f32 = dir.file("gqa_f32.gguf");
    let gguf_q4 = dir.file("gqa_q4_0.gguf");
    engine
        .export_gguf(&gguf_f32, &GgufExportOptions::new(GgufExportDType::F32), stream)
        .unwrap();
    engine
        .export_gguf(
            &gguf_q4,
            &GgufExportOptions::new(GgufExportDType::Q4_0)
                .with_tokenizer(GgufTokenizerMeta::synthetic_for_vocab(cfg.vocab_size)),
            stream,
        )
        .unwrap();

    let info_q4 = read_gguf_info(&gguf_q4).unwrap();
    assert_eq!(
        info_q4
            .get_metadata("llama.attention.head_count")
            .and_then(GgufMetadataValue::as_u32),
        Some(4)
    );
    assert_eq!(
        info_q4
            .get_metadata("llama.attention.head_count_kv")
            .and_then(GgufMetadataValue::as_u32),
        Some(2)
    );
    assert_eq!(
        info_q4.get_tensor("blk.0.attn_q.weight").unwrap().dimensions,
        vec![256, 256]
    );
    assert_eq!(
        info_q4.get_tensor("blk.0.attn_k.weight").unwrap().dimensions,
        vec![256, 128]
    );
    assert_eq!(
        info_q4.get_tensor("blk.0.attn_v.weight").unwrap().dimensions,
        vec![256, 128]
    );

    let mut fresh_gqa = Transformer4BitEngine::new(&ctx, cfg).unwrap();
    fresh_gqa.import_gguf(&gguf_f32, stream).unwrap();
    let gqa_f32_weights = snapshot_weights(&fresh_gqa, &ctx);
    let gqa_f32_loss = fresh_gqa.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
    assert!(
        (gqa_f32_loss - ref_loss).abs() < 5e-6,
        "GQA GGUF F32 mismatch: ref={ref_loss}, got={gqa_f32_loss}"
    );

    fresh_gqa.import_gguf(&gguf_q4, stream).unwrap();
    let gqa_q4_loss = fresh_gqa.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
    assert!(
        (gqa_q4_loss - ref_loss).abs() < 2e-3,
        "GQA GGUF Q4_0 mismatch: ref={ref_loss}, got={gqa_q4_loss}"
    );

    // Safetensors F32 & F16 on GQA
    let st_f32 = dir.file("gqa_f32.safetensors");
    let st_f16 = dir.file("gqa_f16.safetensors");
    engine
        .export_safetensors(&st_f32, &SafetensorsExportOptions::new(SafetensorsDType::F32), stream)
        .unwrap();
    engine
        .export_safetensors(&st_f16, &SafetensorsExportOptions::new(SafetensorsDType::F16), stream)
        .unwrap();

    let st_hdr = read_safetensors_header(&st_f32).unwrap();
    assert_eq!(
        st_hdr.tensors["model.layers.0.self_attn.k_proj.weight"].shape,
        vec![128, 256]
    );
    assert_eq!(
        st_hdr.tensors["model.layers.0.self_attn.v_proj.weight"].shape,
        vec![128, 256]
    );

    fresh_gqa.import_safetensors(&st_f32, true, stream).unwrap();
    let gqa_st_f32_weights = snapshot_weights(&fresh_gqa, &ctx);
    assert_eq!(
        gqa_st_f32_weights, gqa_f32_weights,
        "GQA Safetensors F32 (with RoPE inverse perm) must match GGUF F32 weights bit-for-bit"
    );
    let gqa_st_f32_loss = fresh_gqa.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
    assert!(
        (gqa_st_f32_loss - ref_loss).abs() < 5e-6,
        "GQA Safetensors F32 mismatch: ref={ref_loss}, got={gqa_st_f32_loss}"
    );

    fresh_gqa.import_safetensors(&st_f16, true, stream).unwrap();
    let gqa_st_f16_loss = fresh_gqa.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
    assert!(
        (gqa_st_f16_loss - ref_loss).abs() < 2e-3,
        "GQA Safetensors F16 mismatch: ref={ref_loss}, got={gqa_st_f16_loss}"
    );

    // 2. Non-32 group size (g=64) GGUF Q4_0 fallback GPU round-trip
    let cfg_g64 = mha_cfg(TargetArch::Sm61, 64);
    let mut eng64 = Transformer4BitEngine::new(&ctx, cfg_g64).unwrap();
    let (tok64, tgt64) = make_batch(cfg_g64.batch_size, cfg_g64.seq_len, cfg_g64.vocab_size, 1);
    eng64.train_step(&ctx, &tok64, &tgt64, step_opt(1)).unwrap();
    let loss64_ref = eng64.eval_loss(&ctx, &tok64, &tgt64).unwrap();
    let g64_path = dir.file("mha_g64_q4_0.gguf");
    eng64
        .export_gguf(&g64_path, &GgufExportOptions::new(GgufExportDType::Q4_0), stream)
        .unwrap();
    let mut eng64_rt = Transformer4BitEngine::new(&ctx, cfg_g64).unwrap();
    eng64_rt.import_gguf(&g64_path, stream).unwrap();
    let loss64_rt = eng64_rt.eval_loss(&ctx, &tok64, &tgt64).unwrap();
    assert!(
        (loss64_rt - loss64_ref).abs() < 0.15,
        "g=64 Q4_0 fallback round-trip drift too large: ref={loss64_ref}, got={loss64_rt}"
    );
}

// ============================================================================
// 3. Error Handling & Atomic GPU Preservation Tests
// ============================================================================

#[test]
fn gguf_error_handling_and_atomic_gpu_preservation() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let dir = TempDir::new("gguf_errors");
    let cfg = mha_cfg(TargetArch::Sm61, 32);

    let mut engine = Transformer4BitEngine::new(&ctx, cfg).unwrap();
    let (tok, tgt) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, 1);
    engine.train_step(&ctx, &tok, &tgt, step_opt(1)).unwrap();

    let good_path = dir.file("good_q4_0.gguf");
    engine
        .export_gguf(
            &good_path,
            &GgufExportOptions::new(GgufExportDType::Q4_0)
                .with_tokenizer(GgufTokenizerMeta::synthetic_for_vocab(cfg.vocab_size)),
            stream,
        )
        .unwrap();

    // Snapshot live GPU state of `target_engine` and verify every failed import leaves it
    // byte-for-byte untouched!
    let mut target_engine = Transformer4BitEngine::new(&ctx, cfg).unwrap();
    let (tok2, tgt2) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, 7);
    target_engine
        .train_step(&ctx, &tok2, &tgt2, step_opt(2))
        .unwrap();
    let orig_weights = snapshot_weights(&target_engine, &ctx);
    let orig_opt = snapshot_opt(&target_engine, &ctx);

    let assert_preserved = |eng: &Transformer4BitEngine| {
        assert_eq!(snapshot_weights(eng, &ctx), orig_weights, "GPU weights were mutated on error!");
        assert_eq!(snapshot_opt(eng, &ctx), orig_opt, "GPU optimizer state was mutated on error!");
    };

    // 1. Bad magic
    let bad_magic = dir.file("bad_magic.gguf");
    fs::copy(&good_path, &bad_magic).unwrap();
    {
        let mut f = OpenOptions::new().write(true).open(&bad_magic).unwrap();
        f.write_all(b"NOPE").unwrap();
    }
    assert!(matches!(
        target_engine.import_gguf(&bad_magic, stream),
        Err(CodegenError::Export(_))
    ));
    assert_preserved(&target_engine);

    // 2. Unsupported GGUF version (v2)
    let bad_ver = dir.file("bad_ver.gguf");
    fs::copy(&good_path, &bad_ver).unwrap();
    {
        let mut f = OpenOptions::new().write(true).open(&bad_ver).unwrap();
        f.seek(SeekFrom::Start(4)).unwrap();
        f.write_all(&2u32.to_le_bytes()).unwrap();
    }
    assert!(matches!(
        target_engine.import_gguf(&bad_ver, stream),
        Err(CodegenError::Export(_))
    ));
    assert_preserved(&target_engine);

    // 3. Truncated GGUF payload
    let truncated = dir.file("truncated.gguf");
    let raw = fs::read(&good_path).unwrap();
    fs::write(&truncated, &raw[..raw.len() - 64]).unwrap();
    assert!(matches!(
        target_engine.import_gguf(&truncated, stream),
        Err(CodegenError::Export(_))
    ));
    assert_preserved(&target_engine);

    // 4. Unsupported ggml_type (patch last tensor's ggml_type to 12 = Q4_K)
    let bad_type = dir.file("bad_type.gguf");
    let info = read_gguf_info(&good_path).unwrap();
    let mut bytes = fs::read(&good_path).unwrap();
    // Locate "output.weight" in header (name_len=13, "output.weight", ndim=2, ne=[128,256], type=2)
    let needle = b"output.weight";
    let pos = bytes
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("find output.weight");
    let type_pos = pos + needle.len() + 4 + 16; // n_dims(4) + 2*u64(16)
    assert_eq!(
        u32::from_le_bytes(bytes[type_pos..type_pos + 4].try_into().unwrap()),
        GGML_TYPE_Q4_0
    );
    bytes[type_pos..type_pos + 4].copy_from_slice(&12u32.to_le_bytes()); // GGML_TYPE_Q4_K
    fs::write(&bad_type, &bytes).unwrap();
    // Tokenizer extraction from third-party Q4_K GGUF MUST still succeed!
    let tok_from_q4k = GgufTokenizerMeta::from_gguf(&bad_type).unwrap();
    assert_eq!(tok_from_q4k.tokens.len(), cfg.vocab_size);
    // Importing unsupported Q4_K into Transformer4BitEngine MUST fail cleanly without GPU mutation!
    assert!(matches!(
        target_engine.import_gguf(&bad_type, stream),
        Err(CodegenError::Export(_))
    ));
    assert_preserved(&target_engine);

    // 5. NaN scale injected into the LAST tensor (`output.weight`) -> atomic preservation!
    let nan_scale = dir.file("nan_scale.gguf");
    let mut bytes_nan = fs::read(&good_path).unwrap();
    let out_t = info.get_tensor("output.weight").unwrap();
    let abs_off = (info.tensor_data_offset + out_t.offset) as usize;
    bytes_nan[abs_off..abs_off + 2].copy_from_slice(&0x7E00u16.to_le_bytes()); // f16 qNaN
    fs::write(&nan_scale, &bytes_nan).unwrap();
    assert!(matches!(
        target_engine.import_gguf(&nan_scale, stream),
        Err(CodegenError::Export(_))
    ));
    assert_preserved(&target_engine);

    // 6. Architecture mismatches: n_layers, d_model, n_kv_heads
    let mut cfg_layers = cfg;
    cfg_layers.n_layers = 1;
    let mut eng_layers = Transformer4BitEngine::new(&ctx, cfg_layers).unwrap();
    assert!(matches!(
        eng_layers.import_gguf(&good_path, stream),
        Err(CodegenError::Export(_))
    ));

    let mut cfg_dmodel = cfg;
    cfg_dmodel.d_model = 256;
    cfg_dmodel.n_heads = 4;
    cfg_dmodel.n_kv_heads = 4;
    let mut eng_dmodel = Transformer4BitEngine::new(&ctx, cfg_dmodel).unwrap();
    assert!(matches!(
        eng_dmodel.import_gguf(&good_path, stream),
        Err(CodegenError::Export(_))
    ));

    let mut cfg_kv = cfg;
    cfg_kv.n_kv_heads = 1;
    let mut eng_kv = Transformer4BitEngine::new(&ctx, cfg_kv).unwrap();
    assert!(matches!(
        eng_kv.import_gguf(&good_path, stream),
        Err(CodegenError::Export(_))
    ));
}

#[test]
fn safetensors_error_handling_and_atomic_gpu_preservation() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let dir = TempDir::new("st_errors");
    let cfg = mha_cfg(TargetArch::Sm61, 32);

    let engine = Transformer4BitEngine::new(&ctx, cfg).unwrap();

    let good_path = dir.file("good.safetensors");
    engine
        .export_safetensors(
            &good_path,
            &SafetensorsExportOptions::new(SafetensorsDType::F32),
            stream,
        )
        .unwrap();

    let (tok, tgt) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, 1);
    let mut target_engine = Transformer4BitEngine::new(&ctx, cfg).unwrap();
    target_engine
        .train_step(&ctx, &tok, &tgt, step_opt(1))
        .unwrap();
    let orig_weights = snapshot_weights(&target_engine, &ctx);
    let orig_opt = snapshot_opt(&target_engine, &ctx);

    let assert_preserved = |eng: &Transformer4BitEngine| {
        assert_eq!(snapshot_weights(eng, &ctx), orig_weights, "GPU weights were mutated on error!");
        assert_eq!(snapshot_opt(eng, &ctx), orig_opt, "GPU optimizer state was mutated on error!");
    };

    // 1. Truncated header & truncated payload
    let trunc_hdr = dir.file("trunc_hdr.safetensors");
    fs::write(&trunc_hdr, [20u8, 0, 0, 0, 0, 0, 0, 0, b'{', b'"']).unwrap();
    assert!(matches!(
        target_engine.import_safetensors(&trunc_hdr, true, stream),
        Err(CodegenError::Export(_))
    ));
    assert_preserved(&target_engine);

    let trunc_data = dir.file("trunc_data.safetensors");
    let raw = fs::read(&good_path).unwrap();
    fs::write(&trunc_data, &raw[..raw.len() - 16]).unwrap();
    assert!(matches!(
        target_engine.import_safetensors(&trunc_data, true, stream),
        Err(CodegenError::Export(_))
    ));
    assert_preserved(&target_engine);

    // 2. Overlapping offsets in Safetensors header
    let overlap_path = dir.file("overlap.safetensors");
    let overlap_json = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
    let mut ov_bytes = Vec::new();
    ov_bytes.extend_from_slice(&(overlap_json.len() as u64).to_le_bytes());
    ov_bytes.extend_from_slice(overlap_json.as_bytes());
    ov_bytes.extend_from_slice(&[0u8; 12]);
    fs::write(&overlap_path, &ov_bytes).unwrap();
    assert!(matches!(
        read_safetensors_header(&overlap_path),
        Err(CodegenError::Export(_))
    ));

    // 3. NaN injected into the LAST tensor (`lm_head.weight`) -> atomic GPU preservation!
    let hdr = read_safetensors_header(&good_path).unwrap();
    let lm_info = &hdr.tensors["lm_head.weight"];
    let mut nan_bytes = fs::read(&good_path).unwrap();
    let nan_off = (hdr.data_start + lm_info.data_offsets.0) as usize;
    nan_bytes[nan_off..nan_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    let nan_path = dir.file("nan_lm.safetensors");
    fs::write(&nan_path, &nan_bytes).unwrap();
    assert!(matches!(
        target_engine.import_safetensors(&nan_path, true, stream),
        Err(CodegenError::Export(_))
    ));
    assert_preserved(&target_engine);

    // 4. Architecture mismatches (n_layers, d_model, n_kv_heads)
    let mut cfg_kv = cfg;
    cfg_kv.n_kv_heads = 1;
    let mut eng_kv = Transformer4BitEngine::new(&ctx, cfg_kv).unwrap();
    assert!(matches!(
        eng_kv.import_safetensors(&good_path, true, stream),
        Err(CodegenError::Export(_))
    ));

    let mut cfg_layers = cfg;
    cfg_layers.n_layers = 3;
    let mut eng_layers = Transformer4BitEngine::new(&ctx, cfg_layers).unwrap();
    assert!(matches!(
        eng_layers.import_safetensors(&good_path, true, stream),
        Err(CodegenError::Export(_))
    ));
}

#[test]
fn gguf_llama_cli_load_and_infer_smoke() {
    use std::process::{Command, Stdio};

    // Only invoke external llama-cli if installed in PATH.
    let has_llama_cli = Command::new("llama-cli")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !has_llama_cli {
        eprintln!("llama-cli not installed; skipping external llama.cpp smoke test");
        return;
    }

    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let dir = TempDir::new("llama_cli_smoke");
    let mut cfg = gqa_cfg(TargetArch::Sm61);
    // Use vocab_size >= 259 so synthetic_for_vocab populates the full 256 SPM byte-fallback table
    // (<0x00>..<0xFF>), allowing llama-cli to tokenize arbitrary prompts and chat templates.
    cfg.vocab_size = 320;

    let engine = Transformer4BitEngine::new(&ctx, cfg).unwrap();
    let tok = GgufTokenizerMeta::synthetic_for_vocab(cfg.vocab_size);

    for (label, dt) in [("q4_0", GgufExportDType::Q4_0), ("f16", GgufExportDType::F16)] {
        let path = dir.file(&format!("gqa_{label}.gguf"));
        let opts = GgufExportOptions::new(dt)
            .with_model_name(format!("xla1080-smoke-{label}"))
            .with_context_length(64)
            .with_tokenizer(tok.clone());
        engine.export_gguf(&path, &opts, stream).unwrap();

        let output = Command::new("llama-cli")
            .args([
                "-m",
                path.to_str().unwrap(),
                "--check-tensors",
                "-st",
                "-p",
                "tok3",
                "-n",
                "2",
                "-ngl",
                "0",
            ])
            .stdin(Stdio::null())
            .output()
            .expect("spawn llama-cli");

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && !stdout.contains("Error:") && !stderr.contains("Error:"),
            "llama-cli failed to load/run exported GGUF ({label}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        );
    }
}

// ============================================================================
// 4. Q4 Embeddings, Tied Embeddings, & q4_group_size=128 Export/Import Tests
// ============================================================================

#[test]
fn gguf_and_safetensors_q4_embeddings_tie_embeddings_and_g128_roundtrip() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let dir = TempDir::new("q4_emb_tied_g128");

    // Case 1: Untied q4_embeddings=true with q4_group_size=128
    {
        let cfg = mha_cfg(TargetArch::Sm61, 128).with_q4_embeddings(true);
        let mut engine = Transformer4BitEngine::new(&ctx, cfg).unwrap();
        for step in 1..=3u32 {
            let (tok, tgt) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, step);
            engine.train_step(&ctx, &tok, &tgt, step_opt(step)).unwrap();
        }
        let (eval_tok, eval_tgt) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, 88);
        let ref_loss = engine.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();

        // GGUF F32, F16, and Q4_0 (including Q4_0 embeddings)
        let gguf_f32 = dir.file("q4emb_g128_f32.gguf");
        let gguf_q4 = dir.file("q4emb_g128_q4_0.gguf");
        engine
            .export_gguf(&gguf_f32, &GgufExportOptions::new(GgufExportDType::F32), stream)
            .unwrap();
        engine
            .export_gguf(
                &gguf_q4,
                &GgufExportOptions::new(GgufExportDType::Q4_0)
                    .with_embd_dtype(GgufExportDType::Q4_0),
                stream,
            )
            .unwrap();

        let info_f32 = read_gguf_info(&gguf_f32).unwrap();
        assert_eq!(info_f32.tensors.len(), 3 + 9 * cfg.n_layers);
        assert!(info_f32.get_tensor("token_embd.weight").is_some());
        assert!(info_f32.get_tensor("output.weight").is_some());

        let mut fresh = Transformer4BitEngine::new(&ctx, cfg).unwrap();
        fresh.import_gguf(&gguf_f32, stream).unwrap();
        let loss_f32 = fresh.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
        assert!(
            (loss_f32 - ref_loss).abs() < 5e-6,
            "q4_embeddings g=128 GGUF F32 roundtrip mismatch: ref={ref_loss}, got={loss_f32}"
        );

        fresh.import_gguf(&gguf_q4, stream).unwrap();
        let loss_q4 = fresh.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
        assert!(
            (loss_q4 - ref_loss).abs() < 0.25,
            "q4_embeddings g=128 GGUF Q4_0 roundtrip drift too large: ref={ref_loss}, got={loss_q4}"
        );

        // Safetensors F32 & F16
        assert!(engine.hf_config_json().contains("\"tie_word_embeddings\": false"));
        let st_f32 = dir.file("q4emb_g128_f32.safetensors");
        let st_f16 = dir.file("q4emb_g128_f16.safetensors");
        engine
            .export_safetensors(&st_f32, &SafetensorsExportOptions::new(SafetensorsDType::F32), stream)
            .unwrap();
        engine
            .export_safetensors(&st_f16, &SafetensorsExportOptions::new(SafetensorsDType::F16), stream)
            .unwrap();

        let st_hdr = read_safetensors_header(&st_f32).unwrap();
        assert_eq!(st_hdr.tensors.len(), 3 + 9 * cfg.n_layers);
        assert!(st_hdr.tensors.contains_key("model.embed_tokens.weight"));
        assert!(st_hdr.tensors.contains_key("lm_head.weight"));

        fresh.import_safetensors(&st_f32, true, stream).unwrap();
        let loss_st_f32 = fresh.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
        assert!(
            (loss_st_f32 - ref_loss).abs() < 5e-6,
            "q4_embeddings g=128 Safetensors F32 roundtrip mismatch: ref={ref_loss}, got={loss_st_f32}"
        );

        fresh.import_safetensors(&st_f16, true, stream).unwrap();
        let loss_st_f16 = fresh.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
        assert!(
            (loss_st_f16 - ref_loss).abs() < 5e-3,
            "q4_embeddings g=128 Safetensors F16 roundtrip mismatch: ref={ref_loss}, got={loss_st_f16}"
        );
    }

    // Case 2: Tied embeddings (tie_embeddings=true, q4_embeddings=true) with q4_group_size=128
    {
        let cfg = mha_cfg(TargetArch::Sm61, 128).with_tie_embeddings(true);
        let mut engine = Transformer4BitEngine::new(&ctx, cfg).unwrap();
        for step in 1..=3u32 {
            let (tok, tgt) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, step);
            engine.train_step(&ctx, &tok, &tgt, step_opt(step)).unwrap();
        }
        let (eval_tok, eval_tgt) = make_batch(cfg.batch_size, cfg.seq_len, cfg.vocab_size, 91);
        let ref_loss = engine.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();

        // hf_config_json MUST emit tie_word_embeddings: true
        assert!(
            engine.hf_config_json().contains("\"tie_word_embeddings\": true"),
            "hf_config_json must set tie_word_embeddings=true when tie_embeddings=true"
        );

        // GGUF F32 & Q4_0: must emit single token_embd.weight and omit output.weight
        let gguf_f32 = dir.file("tied_g128_f32.gguf");
        let gguf_q4 = dir.file("tied_g128_q4_0.gguf");
        engine
            .export_gguf(&gguf_f32, &GgufExportOptions::new(GgufExportDType::F32), stream)
            .unwrap();
        engine
            .export_gguf(&gguf_q4, &GgufExportOptions::new(GgufExportDType::Q4_0), stream)
            .unwrap();

        let info_tied = read_gguf_info(&gguf_f32).unwrap();
        assert_eq!(info_tied.tensors.len(), 2 + 9 * cfg.n_layers);
        assert!(info_tied.get_tensor("token_embd.weight").is_some());
        assert!(
            info_tied.get_tensor("output.weight").is_none(),
            "tied GGUF export must omit duplicate output.weight"
        );

        let mut fresh = Transformer4BitEngine::new(&ctx, cfg).unwrap();
        fresh.import_gguf(&gguf_f32, stream).unwrap();
        let loss_gguf_f32 = fresh.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
        assert!(
            (loss_gguf_f32 - ref_loss).abs() < 5e-6,
            "tied g=128 GGUF F32 roundtrip mismatch: ref={ref_loss}, got={loss_gguf_f32}"
        );

        fresh.import_gguf(&gguf_q4, stream).unwrap();
        let loss_gguf_q4 = fresh.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
        assert!(
            (loss_gguf_q4 - ref_loss).abs() < 0.25,
            "tied g=128 GGUF Q4_0 roundtrip drift too large: ref={ref_loss}, got={loss_gguf_q4}"
        );

        // Importing an untied GGUF (having BOTH token_embd.weight and output.weight) into a
        // tied engine must also succeed cleanly.
        let untied_gguf = dir.file("q4emb_g128_f32.gguf");
        fresh.import_gguf(&untied_gguf, stream).unwrap();

        // Safetensors F32 & F16: must emit model.embed_tokens.weight and omit lm_head.weight
        let st_f32 = dir.file("tied_g128_f32.safetensors");
        let st_f16 = dir.file("tied_g128_f16.safetensors");
        engine
            .export_safetensors(&st_f32, &SafetensorsExportOptions::new(SafetensorsDType::F32), stream)
            .unwrap();
        engine
            .export_safetensors(&st_f16, &SafetensorsExportOptions::new(SafetensorsDType::F16), stream)
            .unwrap();

        let st_hdr = read_safetensors_header(&st_f32).unwrap();
        assert_eq!(st_hdr.tensors.len(), 2 + 9 * cfg.n_layers);
        assert!(st_hdr.tensors.contains_key("model.embed_tokens.weight"));
        assert!(
            !st_hdr.tensors.contains_key("lm_head.weight"),
            "tied Safetensors export must omit duplicate lm_head.weight"
        );

        fresh.import_safetensors(&st_f32, true, stream).unwrap();
        let loss_st_f32 = fresh.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
        assert!(
            (loss_st_f32 - ref_loss).abs() < 5e-6,
            "tied g=128 Safetensors F32 roundtrip mismatch: ref={ref_loss}, got={loss_st_f32}"
        );

        fresh.import_safetensors(&st_f16, true, stream).unwrap();
        let loss_st_f16 = fresh.eval_loss(&ctx, &eval_tok, &eval_tgt).unwrap();
        assert!(
            (loss_st_f16 - ref_loss).abs() < 5e-3,
            "tied g=128 Safetensors F16 roundtrip mismatch: ref={ref_loss}, got={loss_st_f16}"
        );

        // Importing an untied Safetensors file (with both model.embed_tokens.weight and
        // lm_head.weight) into a tied engine must also succeed cleanly.
        let untied_st = dir.file("q4emb_g128_f32.safetensors");
        fresh.import_safetensors(&untied_st, true, stream).unwrap();
    }
}
