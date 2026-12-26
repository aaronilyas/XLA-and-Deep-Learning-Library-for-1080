# Checkpoints, Ollama (GGUF v3) & HuggingFace Safetensors Interop

`XLA-for-1080` supports three persistence and interoperability formats, all implemented in pure Rust with streaming host-side I/O and **zero VRAM overhead** during training:

| Format | Module | Primary Use Case | Includes Optimizer State? |
| --- | --- | --- | --- |
| **Native Binary v2 (`XLA1080C`)** | [`checkpoint.rs`](../crates/xla-codegen/src/checkpoint.rs) | Bit-exact training resume, cross-config & VRAM ↔ CPU-offload resume, fast weight snapshots | Yes (`AdamWFp32`, `AdamW8Bit`, `AdamW4Bit`, `Adafactor`, CPU-offload + optional grads + step/RNG) |
| **GGUF v3 (`Q4_0`, `F16`, `F32`)** | [`gguf.rs`](../crates/xla-codegen/src/gguf.rs) | Deploying trained models to **Ollama** & **`llama.cpp`**, or importing GGUF weights | No (weights + architecture + tokenizer metadata; supports `q4_embeddings`, `tie_embeddings`, `g=32/64/128`) |
| **Safetensors (`F32`, `F16`)** | [`safetensors.rs`](../crates/xla-codegen/src/safetensors.rs) | Exporting/importing **HuggingFace `LlamaForCausalLM`** checkpoints & `config.json` | No (weights + metadata; sets `"tie_word_embeddings"` automatically) |

All three loaders enforce an **atomicity guarantee**: headers, architectural compatibility, shapes, dtypes, checksums/finiteness, and file bounds are verified **before** mutating any live GPU VRAM.

---

## 1. Native Binary Checkpoints v2 (`XLA1080C`)

### File Layout (Little-Endian)
1. **Preamble:** 8-byte magic `b"XLA1080C"`, `version: u32 = 2` (v1 files with `version = 1` are still read transparently, defaulting `q4_embeddings = false`, `tie_embeddings = false`, `optimizer_kind = AdamWFp32`), `flags: u32`, `header_len: u32`, `header_crc32: u32`.
2. **Header:**
   * `CheckpointArchConfig`: v1 fields (`vocab_size`, `n_layers`, `d_model`, `n_heads`, `n_kv_heads`, `head_dim`, `d_ffn`, `q4_group_size`, `rope_theta`, `rms_eps`) plus the 4-byte v2 extension (`q4_embeddings: u8`, `tie_embeddings: u8`, `optimizer_kind: u8`, `reserved: u8 = 0`).
   * `TrainingCheckpointMeta` (`step`, `rng_seed`, optional `last_loss`, optional `AdamWParams`, `include_optimizer_state`, `include_grads`).
   * Tensor table: `(name, role, dtype, shape, byte_offset, byte_len, payload_crc32)` with 64-byte payload alignment (`CHECKPOINT_DATA_ALIGN`).
   * `TransformerTensorRole` tags: `Weight (0)`, `Grad (1)`, `AdamM (2)`, `AdamV (3)`, `Quant8M (4)`, `Quant8V (5)`, `Quant4M (6)`, `Quant4V (7)`, `AdafactorVr (8)`, `AdafactorVc (9)`, `AdafactorV (10)`. CPU-offloaded multi-chunk states are stitched into canonical full-tensor planar layouts on save and re-split on load.
3. **Payloads:** Streamed tensor-by-tensor through a single bounded host staging buffer (`O(max_single_tensor_bytes)`) and written atomically via temp file + `sync_all` + `rename`.

### Cross-Execution-Config & Cross-Placement Resume Rules
Because tensors are addressed logically by canonical name and canonical planar layout rather than raw `Region 1` byte offsets:
* **Free to change on resume:** `batch_size`, `seq_len`, `num_slots`, `lm_head_chunk_tokens`, `RematPolicy`, `streaming_optimizer` (`false` ↔ `true`), `f16_gate_up`, `f16_residual`, `TargetArch` (`Sm61` ↔ `Sm52`), and **optimizer placement within the same quantization family** (`AdamW8Bit` ↔ `AdamW8BitCpuOffload` and `AdamW4Bit` ↔ `AdamW4BitCpuOffload` preserve full optimizer state seamlessly).
* **Must match exactly:** `vocab_size`, `n_layers`, `d_model`, `n_heads`, `n_kv_heads`, `head_dim`, `d_ffn`, `q4_group_size`, `rope_theta`, `rms_eps`, `q4_embeddings`, `tie_embeddings`, and (when loading optimizer state) the optimizer state family (`AdamWFp32` vs `8-bit` vs `4-bit` vs `Adafactor`; weights-only `load_weights` works across optimizer families).

---

## 2. Exporting to Ollama & `llama.cpp` (GGUF v3)

### Exporting a `Q4_0`, `F16`, or `F32` GGUF File

```rust
use xla_codegen::{GgufExportDType, GgufExportOptions, GgufTokenizerMeta};

// Option A (recommended for real LLMs): transplant real Llama tokenizer metadata
// directly from any existing Llama GGUF file (even a different quantization like Q4_K_M).
let tokenizer = GgufTokenizerMeta::from_gguf("/path/to/reference-llama.gguf")?;

// Option B (testing / synthetic vocabularies): generate a valid SentencePiece byte-fallback vocab
// let tokenizer = GgufTokenizerMeta::synthetic_for_vocab(engine.config().vocab_size);

let opts = GgufExportOptions::new(GgufExportDType::Q4_0) // or F16 / F32
    .with_model_name("xla1080-llama-134m")
    .with_context_length(2048)
    .with_tokenizer(tokenizer);
// Optional overrides:
// .with_embd_dtype(GgufExportDType::F16)   // defaults to F16 for Q4_0/F16, F32 for F32
// .with_output_dtype(GgufExportDType::Q4_0) // defaults to weight_dtype

engine.export_gguf("model-q4_0.gguf", &opts, ctx.compute_stream())?;
```

### Loading in Ollama

Create a `Modelfile` pointing at the exported `.gguf`:

```dockerfile
FROM ./model-q4_0.gguf
PARAMETER temperature 0.7
```

Then register and run the model:

```bash
ollama create xla1080-134m -f Modelfile
ollama run xla1080-134m
```

### Verifying with `llama.cpp` (`llama-cli`)

```bash
llama-cli -m model-q4_0.gguf --check-tensors -p "Hello" -n 32
```

### Importing a GGUF Model into `Transformer4BitEngine`

```rust
use xla_codegen::read_gguf_info;

// Inspect header & tensor metadata without loading payloads
let info = read_gguf_info("model-q4_0.gguf")?;
println!("GGUF v{} tensors={}", info.version, info.tensors.len());

// Import Q4_0 / F16 / F32 weights into a matching Transformer4BitEngine
// (fuses attn_q/k/v -> w_qkv, ffn_gate/up -> w_gate_up, repacks Q4_0 -> Q4Block, zeroes AdamW m/v)
engine.import_gguf("model-q4_0.gguf", ctx.compute_stream())?;
```

### How `Q4Block` Maps to GGUF `Q4_0`

Both formats use symmetric biased 4-bit quantization (`val = (q - 8) * scale`, `q ∈ 0..=15`) with group size `32`:

| Property | `XLA-for-1080` `Q4Block { group_size: 32 }` | GGUF `Q4_0` (`ggml_type = 2`) |
| --- | --- | --- |
| **Layout** | **Planar:** all packed nibbles `[0..N/2)` first, then 16B-aligned `f32` scales | **Interleaved:** 18-byte blocks of `[d: f16 (2 B LE), qs: [u8; 16]]` |
| **Scale type** | IEEE-754 `f32` (4 bytes/block) | IEEE-754 `f16` (2 bytes/block) |
| **Nibble order** | `byte[i]` low = `2*i`, high = `2*i + 1` | `qs[j]` low = `j` (`0..15`), high = `j + 16` (`16..31`) |

* When `q4_group_size == 32` and `numel % 32 == 0`, `repack_q4_to_gguf_q4_0` / `repack_gguf_q4_0_to_q4` performs a **direct block-level nibble reorder + `f32 <-> f16` scale conversion** (zero re-quantization drift beyond the `f32 -> f16` scale cast).
* When `q4_group_size != 32` (e.g., `64` or `128`), it cleanly falls back to dequantize + `quantize_f32_to_gguf_q4_0` (and vice versa).

---

## 3. Exporting & Importing HuggingFace Safetensors (`LlamaForCausalLM`)

```rust
use std::fs;
use xla_codegen::{SafetensorsDType, SafetensorsExportOptions};

// Export HuggingFace directory: model.safetensors + config.json
fs::create_dir_all("hf_export")?;
fs::write("hf_export/config.json", engine.hf_config_json())?;

let opts = SafetensorsExportOptions::new(SafetensorsDType::F16) // or F32
    .with_keep_norms_f32(true)
    .with_permute_rope_for_hf(true) // default true: converts interleaved -> HF half-split RoPE
    .with_metadata("format", "pt");

engine.export_safetensors("hf_export/model.safetensors", &opts, ctx.compute_stream())?;

// Import back from HuggingFace Safetensors (applies exact inverse RoPE permutation)
engine.import_safetensors("hf_export/model.safetensors", true, ctx.compute_stream())?;
```

### RoPE Convention & Permutation Details

`XLA-for-1080`'s `flash_attention.rs` rotates **interleaved adjacent pairs** `(2i, 2i + 1)` with `freq = rope_theta^(-2i / head_dim)`:

```
x'[2i]     = x[2i] * cos(θ) - x[2i + 1] * sin(θ)
x'[2i + 1] = x[2i] * sin(θ) + x[2i + 1] * cos(θ)
```

* **GGUF (`llama.cpp` / Ollama):** Uses the exact same interleaved convention (`LLAMA_ROPE_TYPE_NORM`), so **no row permutation** is applied to `attn_q` or `attn_k`.
* **HuggingFace `LlamaForCausalLM`:** Uses **half-split (NeoX) pairs** `(i, i + head_dim / 2)`. When `permute_rope_for_hf == true` (the default), `export_safetensors` permutes the output rows of each head in `q_proj` and `k_proj` via `permute_rope_interleaved_to_hf`, and `import_safetensors(..., true, ...)` applies the exact inverse `permute_rope_hf_to_interleaved`. This ensures `Q · K` dot products and logits match HuggingFace Transformers to floating-point precision.

---

## 4. Complete Tensor Name & Shape Mapping

Let `V = vocab_size`, `D = d_model`, `D_q = n_heads * head_dim (= D)`, `D_kv = n_kv_heads * head_dim`, and `F = d_ffn`.

| `Transformer4BitEngine` (Internal / Native Checkpoint) | GGUF v3 (`llama`) Name & `ne` (reversed dims) | HuggingFace Safetensors Name & Shape |
| --- | --- | --- |
| `w_emb` `[V, D]` (`F32` or `Q4` when `q4_embeddings = true`) | `token_embd.weight` `ne=[D, V]` | `model.embed_tokens.weight` `[V, D]` |
| `layers.{i}.gamma1` `[D]` (`F32`) | `blk.{i}.attn_norm.weight` `ne=[D]` (`F32`) | `model.layers.{i}.input_layernorm.weight` `[D]` |
| `layers.{i}.w_qkv` `[D_q + 2*D_kv, D]` (`Q4`) | Split into:<br>`blk.{i}.attn_q.weight` `ne=[D, D_q]`<br>`blk.{i}.attn_k.weight` `ne=[D, D_kv]`<br>`blk.{i}.attn_v.weight` `ne=[D, D_kv]` | Split (+ RoPE permute Q/K):<br>`model.layers.{i}.self_attn.q_proj.weight` `[D_q, D]`<br>`model.layers.{i}.self_attn.k_proj.weight` `[D_kv, D]`<br>`model.layers.{i}.self_attn.v_proj.weight` `[D_kv, D]` |
| `layers.{i}.w_o` `[D, D]` (`Q4`) | `blk.{i}.attn_output.weight` `ne=[D, D]` | `model.layers.{i}.self_attn.o_proj.weight` `[D, D]` |
| `layers.{i}.gamma2` `[D]` (`F32`) | `blk.{i}.ffn_norm.weight` `ne=[D]` (`F32`) | `model.layers.{i}.post_attention_layernorm.weight` `[D]` |
| `layers.{i}.w_gate_up` `[2*F, D]` (`Q4`) | Split into:<br>`blk.{i}.ffn_gate.weight` `ne=[D, F]`<br>`blk.{i}.ffn_up.weight` `ne=[D, F]` | Split into:<br>`model.layers.{i}.mlp.gate_proj.weight` `[F, D]`<br>`model.layers.{i}.mlp.up_proj.weight` `[F, D]` |
| `layers.{i}.w_down` `[D, F]` (`Q4`) | `blk.{i}.ffn_down.weight` `ne=[F, D]` | `model.layers.{i}.mlp.down_proj.weight` `[D, F]` |
| `gamma_final` `[D]` (`F32`) | `output_norm.weight` `ne=[D]` (`F32`) | `model.norm.weight` `[D]` |
| `w_lm` `[V, D]` (`Q4`; omitted & aliased to `w_emb` when `tie_embeddings = true`) | `output.weight` `ne=[D, V]` (omitted when `tie_embeddings = true`) | `lm_head.weight` `[V, D]` (omitted when `tie_embeddings = true`, with `"tie_word_embeddings": true` in `config.json`) |
