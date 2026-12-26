# XLA-for-1080

A pure-Rust + direct-PTX (`.version 7.8`) XLA compiler, zero-allocation CUDA Driver runtime, SIMT FlashAttention-2 engine, and 4-bit Transformer trainer built from first principles for **NVIDIA Pascal (`sm_61`, GTX 1000 series)** and **Maxwell (`sm_52`, GTX 900 series)** GPUs.

> **Zero cuBLAS. Zero cuDNN. Zero `nvcc` / NVRTC.**  
> `XLA-for-1080` dynamically loads only `libcuda.so` via `cudarc` and JIT-compiles hand-tuned PTX directly on the NVIDIA driver—allowing Pascal and Maxwell cards (which lack Tensor Cores, have 1/64-rate FP16 math, and were dropped from CUDA 13 / `cu128+` wheels) to train and run modern 4-bit Transformer workloads near the hardware roofline inside 8 GiB of VRAM.

---

## Key Features

* **4-Bit Storage, FP32 SIMT Compute:** Stores linear weights in canonical planar `Q4Block` (4-bit nibbles + per-group `f32` scales) and unpacks them **inside the register file** via zero-shift `lop3.b32` magic-float instructions right before `fma.rn.f32`—never materializing FP32 weights in VRAM.
* **Zero-Allocation `ThreeRegionArena` Runtime:** Single upfront contiguous VRAM allocation divided into `Weights & Optimizer`, indexable `K`-slot `Saved Activations` (ready for 1F1B / Zero-Bubble pipeline parallelism), and `Transient Scratchpad`. Zero `cudaMalloc`/`cudaFree` during training.
* **Pascal/Maxwell SIMT FlashAttention-2:** Forward and backward kernels (`D=64` and `D=128`) with exact causal block skipping, fused in-register RoPE / inverse RoPE, MHA & GQA, zero-copy packed QKV views, and strictly $O(N)$ VRAM.
* **Fused 4-Bit Stochastic-Rounding Optimizers & Async CPU Offload:** Single-pass PTX `.version 7.8` optimizers (`OptimizerKind`: `AdamWFp32`, `AdamW8Bit` `~2.03 B/param`, `AdamW4Bit` `~1.06 B/param`, factored `Adafactor` `~0.02 B/param`, and double-buffered `Rx`/`Compute`/`Tx` `AdamW8BitCpuOffload` / `AdamW4BitCpuOffload`) update `Q4Block` and `F32` parameters in-place with zero FP32 weight or full-tensor moment materialization. Streaming mode eliminates the entire FP32 gradient region (`R1_grad = 0 MiB`), unlocking **`2.5B–10.1B` live training on an 8 GiB desktop GTX 1080 (up to `12.7B` headless)**.
* **High-Capacity Embeddings & Zero-Duplicate `dW_lm`:** Supports `q4_embeddings` (fused `EmbeddingFwdQ4` / `F16` kernels), `tie_embeddings` (shared `Q4Block [V, D]` parameter saving `>1.25 GiB` at `D=4096, V=32k`), first-class `q4_group_size=128`, in-place `EpilogueKind::Accumulate` eliminating Region 3's duplicate `dw_lm_chunk` (`-93.75 MiB` on 134M, `-500 MiB` at `D=4096`), and upfront `plan_transformer_memory` + `max_host_ram_bytes` budget guards.
* **Static DAG Compiler (`xla-ir` + `xla-codegen`):** Decoupled reverse-mode autograd (`dX` vs `dW`, supporting both `QLoRA` and 4-bit STE pre-training), greedy elementwise & 1-pass warp-shuffle reduction fusion (`RMSNorm`, `Softmax`, `CrossEntropy`), static `[first_write, last_read]` interval packing, and budget-driven auto-rematerialization.
* **Checkpointing v2 & Ecosystem Interop:** Atomic CRC32-verified native training checkpoints (v2 with full v1 read compatibility, quantized/Adafactor/offloaded state persistence, and seamless VRAM ↔ CPU-offload cross-placement resume), **Ollama / `llama.cpp`-compatible GGUF v3 (`Q4_0`, `F16`, `F32`)** export/import, and **HuggingFace Safetensors (`LlamaForCausalLM`)** export/import with `q4_embeddings`, `tie_embeddings`, `g=128`, and automatic RoPE permutation.

---

## Verified Performance on GTX 1080 (`sm_61`, 8 GiB GDDR5X)

Hardware reference: `8.87 TFLOPS` FP32 base peak (`~10.3` boost), `320 GB/s` peak GDDR5X (`~238 GB/s` P2 / `~255 GB/s` P0 sustained STREAM). All emitted kernels compile with **0 register spills and 0 stack bytes** on both `sm_61` and `sm_52`.

| Workload / Kernel | GTX 1080 Result | Roofline / Notes |
| --- | --- | --- |
| **FP32 GEMM (`4096³` NN / NT)** | **8.66 / 8.55 TFLOPS** | **97.7% / 96.4%** of FP32 base peak (`<=128r`, 25% occ) |
| **4-Bit Q4 GEMM (`4096³` NT / NN, `g32`)** | **8.29 / 8.10 TFLOPS** | **93.5% / 91.3%** of FP32 peak at ~7.5x less weight VRAM |
| **4-Bit Q4 `M=1` Decode (`1×4096×11008`)** | **251.3 P0 / 236.0 P2 GB/s** | **95–99.2%** sustained GDDR5X STREAM (NN & NT) |
| **Fused Elementwise (`SiLU(x)*y+z`)** | **239.0 GB/s** | **100.4%** P2 STREAM (3.29x vs unfused, 100% occ) |
| **1-Pass `RMSNorm` / `Softmax` / `CrossEntropy`** | **233.3 / 235.0 / 244.2 GB/s** | **98–102.6%** P2 STREAM (0 `[T, V]` temp buffer) |
| **Fused `AdamWF32` / `AdamWQ4` (`g32` / `g128`)** | **234.5 / 224.8–231.8 GB/s** | **94.5–98.5%** P2 STREAM (`20–28r`, 100% occ, 0 spills) |
| **Fused `AdamW8Bit` / `AdamW4Bit` / `Adafactor`** | **226.1 / 220.9 / 205.9 GB/s** (`F32`)<br>**148.3 / 95.4 / 149.9 GB/s** (`Q4`) | Single-pass stochastic rounding (`24–32r`, 100% occ, 0 spills) |
| **SIMT FlashAttention-2 Fwd (`D=64` / `D=128`)** | **5.79 / 5.00 TFLOPS** | Causal + fused RoPE, **2,048x** $O(N)$ VRAM at `N=4096` |
| **SIMT FlashAttention-2 Bwd (`D=64` / `D=128`)** | **4.51 / 3.83 TFLOPS** | Causal + inverse RoPE, `48 KB` SMEM, 0 spills |
| **134.1M 4-Bit Llama (`B=16, N=512`, auto)** | **9,109.0 tok/s** (`6.29 TF`) | **5,417.3 MiB** (`-93.75 MiB` via in-place `dW_lm`), `R1_grad = 0 MiB` |
| **134.1M 4-Bit Llama (`B=4, N=1024`, full ckpt)** | **6,957.9 tok/s** (`5.03 TF`) | **1,640.0 MiB** (`20.2%` of 8 GiB) |

### High-Capacity 4-Bit Training on 8 GiB GTX 1080 (`B=1, N=512, Full remat, g=128, Q4 tied emb`)

Live verified on a desktop GTX 1080 (`~6.9 GiB` free VRAM, `15.6 GiB` physical DDR4) with `0` register spills, `0 B` stack, and finite training loss:

| Optimizer Mode | Opt State Footprint | Live Desktop Verified | Arena VRAM | Host Opt (`VmHWM`) | Step / tok/s (TF) | Projected Headless (`7.57 GiB` VRAM / `14 GiB` RAM) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AdamWFp32` (baseline) | `8.00 B/param` VRAM | `~0.75B` | — | `0 MiB` | — | **`0.82B`** |
| `AdamW8Bit` | `~2.03 B/param` VRAM | **`2.49B`** (`35L, D=2560`) | `6,567.0 MiB` | `0 MiB` (`242 MiB`) | `1.64 s` / `311.8` (`4.76 TF`) | **`2.77B`** (VRAM limit) |
| `AdamW4Bit` | `~1.06 B/param` VRAM | **`4.02B`** (`39L, D=3072`) | `6,693.1 MiB` | `0 MiB` (`242 MiB`) | `2.69 s` / `190.7` (`4.69 TF`) | **`4.43B`** (VRAM limit) |
| `AdamW8BitCpuOffload` | `~2.03 B/param` DDR4 | **`4.56B`** (`25L, D=4096`) | `3,067.3 MiB` | `8,966 MiB` (`9,248`) | `4.47 s` / `114.4` (`3.17 TF`) | **`6.51B`** (Host RAM limit) |
| `AdamW4BitCpuOffload` | `~1.06 B/param` DDR4 | **`9.52B`** (`53L, D=4096`) | `5,663.0 MiB` | `9,718 MiB` (`9,769`) | `13.06 s` / `39.2` (`2.27 TF`) | **`12.54B`** (Host RAM limit) |
| `Adafactor` | `~0.02 B/param` VRAM | **`10.06B`** (`56L, D=4096`) | `5,925.3 MiB` | `0 MiB` (`242 MiB`) | `6.40 s` / `80.0` (`4.89 TF`) | **`12.71B`** (VRAM limit) |

---

## Workspace Architecture

```mermaid
flowchart TB
    subgraph User["Application / Benchmarks"]
        BENCH["xla-bench<br/>(CLI Benchmarks & Telemetry)"]
    end

    subgraph Compiler["Static DAG Compiler Path"]
        IR["xla-ir<br/>Static DAG, Q4Block, Autograd (dX/dW),<br/>DCE, Interval Packing, Auto-Remat"]
        REF["xla-cpu-ref<br/>Bit-Accurate CPU Evaluator & F16/Q4 Ref"]
        FUSE["xla-codegen: fusion / executor / planner<br/>CompiledGraph & PlannedTrainingStep"]
    end

    subgraph Engine["Specialized 4-Bit Transformer, Offload & Interop"]
        TRANS["xla-codegen: transformer / offload<br/>Transformer4BitEngine + Async Rx/Compute/Tx CPU Offload"]
        IO["xla-codegen: checkpoint / gguf / safetensors<br/>Native Checkpoints v2, Ollama GGUF v3, HF Safetensors"]
    end

    subgraph Kernels["Direct PTX .version 7.8 Kernels (sm_61 / sm_52)"]
        PTX["gemm_f32 | gemm_q4_f32 | splitk | epilogue | embedding_q4<br/>elementwise | reduction | flash_attention | optimizer{_quant,_adafactor}"]
    end

    subgraph Runtime["Zero-Alloc CUDA Driver Layer"]
        RT["xla-runtime<br/>DeviceContext (3 Streams + Events + mem_info), VramArena,<br/>ThreeRegionArena (K-Slot), PinnedBufferPool, PtxModule"]
    end

    BENCH --> FUSE
    BENCH --> TRANS
    IR --> REF
    IR --> FUSE
    FUSE --> PTX
    TRANS --> PTX
    IO --> TRANS
    PTX --> RT
```

| Crate | Purpose |
| --- | --- |
| [`crates/xla-runtime`](crates/xla-runtime) | CUDA Driver context (`cudarc` dynamic loading), 3 async streams (`compute`, `tx`, `rx`), GPU events, `mem_info` / host RAM probes, `VramArena`, `ThreeRegionArena`, `PinnedBufferPool`, and PTX JIT loader/inspector. |
| [`crates/xla-ir`](crates/xla-ir) | Static SSA DAG IR, `DType::Q4Block`, strided `TensorMeta`, decoupled reverse-mode autograd (`QLoRA` & 4-bit STE), DCE, greedy interval memory planner, and budget-driven auto-rematerialization. |
| [`crates/xla-cpu-ref`](crates/xla-cpu-ref) | Pure-Rust IEEE-754 CPU reference evaluator for all IR ops, `f16`/`i8`/`Q4Block` codecs, and tolerance comparison utilities. |
| [`crates/xla-codegen`](crates/xla-codegen) | Direct PTX `.version 7.8` emitters (`sm_61` & `sm_52`), graph fusion, `CompiledGraph`, `PlannedTrainingStep`, SIMT FlashAttention-2, fused FP32/8-bit/4-bit/Adafactor optimizers, Q4 embeddings, async CPU offload, `Transformer4BitEngine`, native checkpoints v2, GGUF v3, and Safetensors. |
| [`crates/xla-bench`](crates/xla-bench) | Unified CLI benchmark suite covering GEMM, fusion, autograd, memory planning, FlashAttention-2, optimizer rooflines, 134.1M comparisons, and live multi-billion-parameter capacity proofs (`--filter highcap`). |

---

## Requirements

* **OS:** Linux (`x86_64`)
* **GPU:** NVIDIA Pascal (`sm_61`, e.g., GTX 1060 / 1070 / 1080 / 1080 Ti) or Maxwell (`sm_52`, e.g., GTX 970 / 980 / 980 Ti)
* **NVIDIA Driver:** `>= 525` (providing `libcuda.so.1` with PTX 7.8 JIT support; no CUDA Toolkit / `nvcc` required)
* **Rust:** Stable toolchain (`edition = "2021"`)

---

## Quick Start

### Build, Test, and Benchmark

```bash
# Build the workspace in release mode
cargo build --release --workspace

# Run the full release test suite (single-threaded for deterministic GPU memory)
cargo test --release --workspace -- --test-threads=1

# Strict cold-JIT verification on high-capacity optimizer, checkpoint v2, and export suites
CUDA_CACHE_DISABLE=1 cargo test --release -p xla-codegen --test optimizer_high_cap_verify --test checkpoint_verify --test export_verify -- --test-threads=1

# Run benchmarks
cargo run --release -p xla-bench -- --filter highcap  # Optimizer roofline, 134M optimizer comparison & 2.5B-10B capacity proofs
cargo run --release -p xla-bench -- --filter phase7   # FlashAttention-2 + Q4 AdamW + 134.1M Transformer
cargo run --release -p xla-bench -- --filter f32      # FP32 GEMM shapes
cargo run --release -p xla-bench -- --filter q4       # 4-bit Q4 GEMM & M=1..32 decode
cargo run --release -p xla-bench -- --filter phase4   # Fused elementwise & 1-pass reductions
cargo run --release -p xla-bench -- --filter phase5   # Decoupled dX/dW autograd (QLoRA & STE)
cargo run --release -p xla-bench -- --filter phase6   # Static memory packing & auto-remat
```

### Minimal Example: Train, Checkpoint, and Export to Ollama (GGUF)

```rust
use xla_codegen::{
    AdamWParams, GgufExportDType, GgufExportOptions, GgufTokenizerMeta, RematPolicy,
    TargetArch, TrainingCheckpointMeta, Transformer4BitConfig, Transformer4BitEngine,
};
use xla_runtime::DeviceContext;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = DeviceContext::new(0)?;
    let stream = ctx.compute_stream();

    // 134.1M-parameter 4-bit Llama Transformer sized to stay under a 6 GiB VRAM budget
    let cfg = Transformer4BitConfig::preset_100m_with_policy(
        8,   // batch_size
        512, // seq_len
        RematPolicy::AutoBudget { budget_bytes: 6 * 1024 * 1024 * 1024 },
        TargetArch::Sm61,
    )
    .with_streaming_optimizer(true); // R1_grad = 0 MiB

    let mut engine = Transformer4BitEngine::new(&ctx, cfg)?;
    let tokens = vec![1u32; cfg.num_tokens()];
    let targets = vec![2u32; cfg.num_tokens()];

    // Run training steps
    let mut opt = AdamWParams { lr: 1e-3, ..AdamWParams::default() };
    let mut last_loss = 0.0;
    for step in 1..=10 {
        opt.step = step;
        opt.rng_seed = step;
        last_loss = engine.train_step(&ctx, &tokens, &targets, opt)?;
    }

    // Save a full training checkpoint (weights + FP32 AdamW m/v + step/RNG metadata)
    let meta = TrainingCheckpointMeta::new(10, 10)
        .with_last_loss(last_loss)
        .with_adamw(opt);
    engine.save_checkpoint("checkpoints/step_10.xla1080", &meta, stream)?;

    // Export an Ollama / llama.cpp-compatible GGUF v3 (Q4_0) file
    // (For real text models, use GgufTokenizerMeta::from_gguf("base-llama.gguf")?)
    let gguf_opts = GgufExportOptions::new(GgufExportDType::Q4_0)
        .with_model_name("xla1080-llama-134m")
        .with_context_length(2048)
        .with_tokenizer(GgufTokenizerMeta::synthetic_for_vocab(cfg.vocab_size));
    engine.export_gguf("exports/model-q4_0.gguf", &gguf_opts, stream)?;

    Ok(())
}
```

---

## Choosing the Right Entry Point

This repository provides **three levels of abstraction**—pick the one that fits your task:

1. **End-to-End 4-Bit Llama Training (`Transformer4BitEngine`):** Best when you want peak GTX 1080 throughput and minimal VRAM for Pre-RMSNorm + RoPE + SwiGLU Llama-style training, native checkpointing, and GGUF/Safetensors export. *(Note: `Transformer4BitEngine` invokes PTX kernels directly rather than lowering through `xla-ir`, because `FlashAttention`, `Embedding`, `RoPE`, and `AdamW` are specialized kernel modules rather than IR ops.)*
2. **Custom Static Graphs (`xla-ir` + `CompiledGraph` + `PlannedTrainingStep`):** Best for custom MLP/FFN/LoRA/pipeline-stage DAGs where you want automatic graph fusion, decoupled `dX`/`dW` reverse-mode autograd, static interval VRAM packing, and budget-driven activation rematerialization.
3. **Standalone PTX Kernels (`GemmQ4Kernel`, `GemmF32Kernel`, `FlashAttnFwdKernel`/`BwdKernel`, `AdamWQ4StochasticKernel`, etc.):** Best when embedding Pascal/Maxwell-optimized 4-bit GEMM/GEMV, FlashAttention-2, or fused optimizer kernels into your own Rust CUDA engine.

---

## Documentation

* [**Architecture & Core Building Blocks**](docs/architecture.md) — Crate-by-crate breakdown of `xla-runtime`, `xla-ir`, `xla-cpu-ref`, `xla-codegen`, `Q4Block` layout, and Pascal/Maxwell microarchitectural design.
* [**Usage Guide & Recipes**](docs/usage-guide.md) — Concrete Rust examples for 4-bit Transformer training, checkpointing & cross-config resume, custom IR graphs + QLoRA/STE autograd, standalone PTX kernels, and benchmarking.
* [**Checkpoints, GGUF (Ollama) & Safetensors Interop**](docs/formats-and-interop.md) — Binary specifications, tensor name mappings, `Q4Block` ↔ `Q4_0` conversion, RoPE permutation details, and Ollama `Modelfile` workflows.
* [**Engineering Report & Experiment Log**](.agent/FINAL_REPORT.md) — Full 7-phase optimization history and roofline metrics ([`.agent/EXPERIMENTS.md`](.agent/EXPERIMENTS.md), [`MASTER_PROMPT.md`](MASTER_PROMPT.md)).

---

## License

MIT — see [`LICENSE`](LICENSE).
