# Usage Guide & Scenarios

This guide walks through the five main ways to use `XLA-for-1080`:

1. [Training a 4-Bit Llama Transformer on 8 GiB VRAM](#1-training-a-4-bit-llama-transformer)
2. [Checkpointing, Resuming & Weight Inspection](#2-checkpointing-resuming--weight-inspection)
3. [Compiling Custom Static Graphs (`xla-ir` + `CompiledGraph` + `PlannedTrainingStep`)](#3-compiling-custom-static-graphs-qlora-4-bit-ste--auto-remat)
4. [Calling Standalone PTX Kernels Directly (GEMM, Q4 Decode, FlashAttention-2, AdamW)](#4-calling-standalone-ptx-kernels-directly)
5. [Running Benchmarks & Verification Suites](#5-running-benchmarks--verification-suites)

For Ollama (GGUF) and HuggingFace (Safetensors) export/import, see [**Formats & Interop**](formats-and-interop.md).

---

## 1. Training a 4-Bit Llama Transformer

`Transformer4BitEngine` trains a Pre-RMSNorm + RoPE + SwiGLU + MHA/GQA Llama-style model with canonical 4-bit (`Q4Block`) linear weights and a single upfront `ThreeRegionArena` allocation.

### Choosing Memory & Speed Settings

| Setting | Trade-off | Recommendation on 8 GiB GTX 1080 |
| --- | --- | --- |
| `RematPolicy::None` | Zero recompute; maximum speed | Small/medium batches (`B=4, N=512`: `2.44 GiB`, `~8.6k tok/s`) |
| `RematPolicy::CheapRemat` | Recomputes only norms & SwiGLU (`~31%` less activation VRAM, ~0.5% time) | Great middle ground when `None` is slightly over budget |
| `RematPolicy::EveryK(k)` | Saves every `k`-th layer, checkpoints the rest | Fine-grained speed/VRAM dial |
| `RematPolicy::Full` | Saves only layer inputs; minimum VRAM (`~1.58–1.73 GiB`) | Long contexts or tight VRAM budgets |
| `RematPolicy::AutoBudget { budget_bytes }` | Automatically picks the fastest policy + Stream-K-optimal `lm_head_chunk_tokens` fitting under `budget_bytes` | **Default choice** (e.g., `6.5 GiB` unlocks `B=16, N=512` at `~9.1k tok/s` in `5.51 GiB`) |
| `.with_streaming_optimizer(true)` | Consumes `dW` inline post-`dX` (`R1_grad = 0 MiB`, saves `512 MiB` on 134M with bit-exact PRNG parity) | **Enable unless you need `forward_backward()` gradient accumulation across microbatches** |
| `.with_f16_gate_up(true)` & `.with_f16_residual(true)` | Compresses saved `gate_up` and residual stream to packed `F16` inside existing kernels (enabled by default in `preset_100m`) | **Keep enabled** — reduces VRAM and improves throughput simultaneously |
| `.with_optimizer_kind(...)` | Picks optimizer state compression & placement (`AdamWFp32`, `AdamW8Bit`, `AdamW4Bit`, `Adafactor`, `AdamW8BitCpuOffload`, `AdamW4BitCpuOffload`) | Use `AdamW8Bit` (`<=2.5B`), `AdamW4Bit` (`<=4B`), `AdamW8BitCpuOffload` (`<=6.5B`), `AdamW4BitCpuOffload` (`<=12.5B`), or `Adafactor` (`<=12.7B` all-VRAM) |
| `.with_q4_embeddings(true)` & `.with_tie_embeddings(true)` | Quantizes `w_emb` to `Q4Block` and shares a single `[V, D]` parameter with `w_lm` (`q4_embeddings` required for `tie_embeddings`) | **Enable for `>= 1B` models** — reclaims `>1.25 GiB` VRAM at `D=4096, V=32k` |
| `q4_group_size: 128` | Reduces per-group scale overhead from `0.625 B/param` (`g=32`) to `0.531 B/param` (`g=128`) | **Recommended for `>= 2B` models** (use `32` for direct zero-requant GGUF `Q4_0` repacking) |
| `.with_max_host_ram_bytes(Some(cap))` | Fails fast before allocating CPU-offloaded optimizer states if `total_host_bytes > cap` | Set to `host_mem_available_bytes() - 1.5 GiB` to prevent desktop host OOM |

### Dry-Run Memory Planning & High-Capacity Setup

Before allocating multi-gigabyte models, call `plan_transformer_memory(&cfg)` (pure CPU, zero GPU allocation) alongside `DeviceContext::mem_info()` and `host_mem_available_bytes()`:

```rust
use xla_codegen::{
    plan_transformer_memory, OptimizerKind, RematPolicy, TargetArch, Transformer4BitConfig,
    Transformer4BitEngine,
};
use xla_runtime::{host_mem_available_bytes, DeviceContext};

let cfg = Transformer4BitConfig {
    vocab_size: 32_000,
    n_layers: 35,
    d_model: 2560,
    n_heads: 20,
    n_kv_heads: 4,
    head_dim: 128,
    d_ffn: 6912,
    q4_group_size: 128,
    batch_size: 1,
    seq_len: 512,
    rope_theta: 10_000.0,
    rms_eps: 1e-5,
    checkpoint_layers: true,
    remat_policy: Some(RematPolicy::Full),
    streaming_optimizer: true,
    f16_gate_up: true,
    f16_residual: true,
    optimizer_kind: OptimizerKind::AdamW8Bit, // or AdamW4Bit / Adafactor / AdamW*CpuOffload
    q4_embeddings: true,
    tie_embeddings: true,
    max_host_ram_bytes: host_mem_available_bytes().map(|b| b.saturating_sub(1536 * 1024 * 1024)),
    lm_head_chunk_tokens: 512,
    num_slots: 1,
    arch: TargetArch::Sm61,
};

let est = plan_transformer_memory(&cfg)?;
println!(
    "Planned VRAM={:.1} MiB, HostOpt={:.1} MiB, HostStage={:.1} MiB",
    est.vram.total_vram_bytes as f64 / 1048576.0,
    est.host_opt_bytes as f64 / 1048576.0,
    est.host_staging_bytes as f64 / 1048576.0,
);
let ctx = DeviceContext::new(0)?;
let (free_vram, _total_vram) = ctx.mem_info()?;
assert!(est.vram.total_vram_bytes + 400 * 1024 * 1024 <= free_vram);
let _engine = Transformer4BitEngine::new(&ctx, cfg)?;
```

### Complete Training & Profiling Example

```rust
use xla_codegen::{
    AdamWParams, OptimizerKind, RematPolicy, TargetArch, Transformer4BitConfig,
    Transformer4BitEngine,
};
use xla_runtime::DeviceContext;

fn train_transformer() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = DeviceContext::new(0)?;

    // Either start from preset_100m_with_policy(...) or build a custom GQA/MHA config:
    let cfg = Transformer4BitConfig {
        vocab_size: 32_000,
        n_layers: 12,
        d_model: 768,
        n_heads: 12,
        n_kv_heads: 4, // 3:1 GQA (must divide n_heads; head_dim must be 64 or 128)
        head_dim: 64,
        d_ffn: 2048,
        q4_group_size: 32, // 32 matches GGUF Q4_0 directly
        batch_size: 8,
        seq_len: 512,
        rope_theta: 10_000.0,
        rms_eps: 1e-5,
        checkpoint_layers: false,
        remat_policy: Some(RematPolicy::AutoBudget {
            budget_bytes: 6 * 1024 * 1024 * 1024,
        }),
        streaming_optimizer: true,
        f16_gate_up: true,
        f16_residual: true,
        optimizer_kind: OptimizerKind::AdamWFp32,
        q4_embeddings: false,
        tie_embeddings: false,
        max_host_ram_bytes: None,
        lm_head_chunk_tokens: 2048,
        num_slots: 1,
        arch: TargetArch::Sm61, // Use TargetArch::Sm52 on Maxwell GPUs
    };

    let mut engine = Transformer4BitEngine::new(&ctx, cfg)?;
    let mem = engine.memory_stats();
    let vram = mem.vram;
    println!(
        "Allocated {:.1} MiB VRAM (weights={:.1}, grad={:.1}, opt={:.1}, saved={:.1}, tmp={:.1}) + {:.1} MiB host | policy={}",
        vram.total_vram_bytes as f64 / 1048576.0,
        vram.region1_weights_bytes as f64 / 1048576.0,
        vram.region1_grad_bytes as f64 / 1048576.0,
        vram.region1_opt_bytes as f64 / 1048576.0,
        vram.region2_saved_bytes as f64 / 1048576.0,
        vram.region3_transient_bytes as f64 / 1048576.0,
        mem.total_host_bytes as f64 / 1048576.0,
        engine.effective_remat_policy().label(),
    );

    // Flat token/target slices of length batch_size * seq_len
    let tokens: Vec<u32> = (0..cfg.num_tokens()).map(|i| (i % 1024) as u32).collect();
    let targets: Vec<u32> = (0..cfg.num_tokens()).map(|i| ((i + 1) % 1024) as u32).collect();

    let mut opt = AdamWParams {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
        step: 1,
        grad_scale: 1.0,
        rng_seed: 1,
    };

    // Fast step (no profiling overhead)
    let loss = engine.train_step(&ctx, &tokens, &targets, opt)?;
    println!("step 1 loss = {loss:.4}");

    // Profiled step with per-component GPU event timing
    opt.step = 2;
    opt.rng_seed = 2;
    let prof = engine.train_step_profiled(&ctx, &tokens, &targets, opt)?;
    println!(
        "step 2 loss={:.4} total={:.2}ms (fwd_gemm={:.1}, fwd_attn={:.1}, lm_ce={:.1}, bwd_attn={:.1}, bwd_dx={:.1}, bwd_dw={:.1}, norms_swi={:.1}, opt={:.1})",
        prof.loss, prof.total_ms, prof.fwd_gemm_ms, prof.fwd_attn_ms,
        prof.lm_head_ce_ms, prof.bwd_attn_ms, prof.bwd_dx_ms, prof.bwd_dw_ms,
        prof.norms_swiglu_ms, prof.optimizer_ms,
    );

    // Evaluation-only forward pass (no backward, no optimizer update)
    let eval_loss = engine.eval_loss(&ctx, &tokens, &targets)?;
    println!("eval loss = {eval_loss:.4}");

    Ok(())
}
```

---

## 2. Checkpointing, Resuming & Weight Inspection

All checkpoint and tensor I/O operations run strictly through ephemeral host RAM with zero added VRAM during training. Native checkpoints use **format v2** (strictly backward-compatible with reading **v1** checkpoints) and support all `OptimizerKind` variants—including seamless cross-placement resume between `AdamW8Bit <-> AdamW8BitCpuOffload` and `AdamW4Bit <-> AdamW4BitCpuOffload`.

### Full Training Save & Cross-Config Resume

```rust
use xla_codegen::{
    verify_checkpoint_file, AdamWParams, RematPolicy, TargetArch, TrainingCheckpointMeta,
    Transformer4BitConfig, Transformer4BitEngine,
};
use xla_runtime::DeviceContext;

fn checkpoint_and_resume(
    ctx: &DeviceContext,
    engine: &Transformer4BitEngine,
    step: u32,
    opt: AdamWParams,
    last_loss: f32,
) -> Result<(), Box<dyn std::error::Error>> {
    let stream = ctx.compute_stream();

    // 1. Save full training checkpoint (weights + AdamW m/v + step/RNG/AdamW metadata)
    let meta = TrainingCheckpointMeta::new(step, opt.rng_seed)
        .with_last_loss(last_loss)
        .with_adamw(opt);
    engine.save_checkpoint("ckpt_step5.xla1080", &meta, stream)?;

    // Optional: save a compact weights-only file (omits AdamW m/v)
    engine.save_weights("weights_step5.xla1080", stream)?;

    // 2. Verify header + every tensor's CRC32 offline without touching GPU VRAM
    let hdr = verify_checkpoint_file("ckpt_step5.xla1080")?;
    println!("Verified checkpoint at step {} ({} tensors)", hdr.training.step, hdr.tensors.len());

    // 3. Resume into a *different* execution configuration (e.g., Full checkpointing + streaming)
    let resumed_cfg = Transformer4BitConfig::preset_100m_with_policy(
        4,
        1024,
        RematPolicy::Full,
        TargetArch::Sm61,
    )
    .with_streaming_optimizer(true);

    let mut resumed = Transformer4BitEngine::new(ctx, resumed_cfg)?;
    let loaded = resumed.load_checkpoint("ckpt_step5.xla1080", stream)?;
    println!(
        "Resumed from step {} (loaded_opt={})",
        loaded.header.training.step, loaded.loaded_optimizer_state
    );

    // Continue at step = loaded.header.training.step + 1
    Ok(())
}
```

### Direct Weight & Optimizer Tensor Access

You can inspect or modify individual named tensors (`w_emb`, `layers.{i}.{gamma1, w_qkv, w_o, gamma2, w_gate_up, w_down}`, `gamma_final`, `w_lm`):

```rust
use xla_codegen::{dequantize_q4_host, quantize_q4_host};

for desc in engine.weight_descriptors() {
    println!("{} {:?} {:?} ({} bytes)", desc.name, desc.shape, desc.dtype, desc.byte_size);
}

// Download, dequantize, inspect, re-quantize, and upload a Q4 linear layer
let raw_q4 = engine.download_weight_bytes("layers.0.w_o", stream)?;
let desc = engine.weight_descriptor("layers.0.w_o").unwrap();
let f32_weights = dequantize_q4_host(&raw_q4, desc.numel, engine.config().q4_group_size)?;
let repacked_q4 = quantize_q4_host(&f32_weights, engine.config().q4_group_size)?;
engine.upload_weight_bytes("layers.0.w_o", &repacked_q4, stream)?;
```

---

## 3. Compiling Custom Static Graphs (QLoRA, 4-Bit STE & Auto-Remat)

When building custom subgraphs (FFNs, LoRA adapters, RMSNorm + quantized projection + pipeline boundary blocks), use `xla-ir` + `CompiledGraph` (inference) or `PlannedTrainingStep` (training).

### Scenario 3A: Inference Graph with Automatic Fusion & CPU Verification

```rust
use std::collections::HashMap;
use xla_codegen::{CompiledGraph, TargetArch};
use xla_cpu_ref::{compare_f32, CpuEvaluator, TensorData};
use xla_ir::{DType, GemmEpilogue, GraphBuilder};
use xla_runtime::{DeviceContext, VramArena};

fn run_fused_graph() -> Result<(), Box<dyn std::error::Error>> {
    // Build a static DAG: y = SiLU(x @ W^T) -> RMSNorm -> BoundaryExport(I8)
    let mut gb = GraphBuilder::new();
    let x = gb.input("x", vec![128, 512], DType::F32)?;
    let w = gb.parameter("w", vec![512, 512], DType::q4(32)?, false)?;
    let gamma = gb.parameter("gamma", vec![512], DType::F32, true)?;

    let h = gb.gemm(x, w, false, true, GemmEpilogue::SiLU)?;
    let sq = gb.mul(h, h)?;
    let mean_sq = gb.sum(sq, vec![1], true)?;
    let inv_d = gb.constant(1.0 / 512.0);
    let eps = gb.constant(1e-5);
    let var = gb.mul(mean_sq, inv_d)?;
    let var_eps = gb.add(var, eps)?;
    let inv_rms = gb.rsqrt(var_eps)?;
    let normed = gb.mul(h, inv_rms)?;
    let scaled = gb.mul(normed, gamma)?;
    let exported = gb.boundary_export(scaled, DType::I8, 0.05)?;
    let graph = gb.build(vec![exported])?;

    // Compile fused PTX stages (1 Q4 GEMM+SiLU kernel + 1 fused RMSNorm+BoundaryExport kernel)
    let ctx = DeviceContext::new(0)?;
    let compiled = CompiledGraph::compile(&ctx, &graph, TargetArch::Sm61)?;
    println!("Compiled {} IR nodes -> {} GPU stages", graph.nodes().len(), compiled.plan().stages.len());

    // Execute via static interval-packed scratchpad (zero bump growth)
    let mem_plan = compiled.plan_memory(256)?;
    let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024)?;
    // Upload feeds into arena slices and invoke compiled.execute_planned(...)
    let _ = (mem_plan, &mut arena, CpuEvaluator::eval, compare_f32, TensorData::from_f32);
    Ok(())
}
```

### Scenario 3B: Decoupled `dX`/`dW` Training with QLoRA or 4-Bit STE & Auto-Rematerialization

```rust
use std::collections::HashMap;
use xla_codegen::{PlannedTrainingStep, TargetArch, TrainingPlanConfig};
use xla_ir::{AutogradConfig, DType, DecoupleStrategy, GemmEpilogue, GraphBuilder};
use xla_runtime::DeviceContext;

fn compile_planned_training_step() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = DeviceContext::new(0)?;
    let stream = ctx.compute_stream();

    // Forward graph: QLoRA block (frozen Q4 base W + trainable FP32 LoRA A, B)
    let mut gb = GraphBuilder::new();
    let x = gb.input("x", vec![256, 1024], DType::F32)?;
    let w_q4 = gb.parameter("w_base", vec![1024, 1024], DType::q4(32)?, false)?;
    let lora_a = gb.parameter("lora_a", vec![16, 1024], DType::F32, true)?;
    let lora_b = gb.parameter("lora_b", vec![1024, 16], DType::F32, true)?;

    let base_out = gb.gemm(x, w_q4, false, true, GemmEpilogue::None)?;
    let mid = gb.gemm(x, lora_a, false, true, GemmEpilogue::None)?;
    let delta = gb.gemm(mid, lora_b, false, true, GemmEpilogue::None)?;
    let y = gb.add(base_out, delta)?;
    let loss = gb.sum(y, vec![0, 1], false)?;
    let forward = gb.build(vec![loss])?;

    // Differentiate (QLoRA mode, Zero-Bubble bridged dX/dW split) + pack into 3-region arena
    let ag_cfg = AutogradConfig::qlora(loss)
        .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
        .with_accumulate_weight_grads(true);

    let plan_cfg = TrainingPlanConfig::new(ag_cfg, 256 * 1024 * 1024, TargetArch::Sm61)
        .with_num_slots(4)       // 4 microbatch slots in Region 2 for 1F1B / Zero-Bubble
        .with_adamw_states(true) // Reserve FP32 m,v in Region 1
        .with_cheap_remat_threshold(Some(0.25));

    let step = PlannedTrainingStep::compile(&ctx, &forward, plan_cfg)?;
    println!(
        "Total VRAM: {:.2} MiB (remat decisions: {}, inplace grads: {})",
        step.stats().total_vram_bytes as f64 / 1048576.0,
        step.stats().remat_decisions_count,
        step.stats().inplace_grad_acc_count,
    );

    // Upload parameters (and optionally save/load them with step.save_parameters / load_parameters)
    step.zero_weight_grads(stream)?;
    let x_slice = step.upload_input_to_slot(0, "x", &vec![0u8; 256 * 1024 * 4], stream)?;
    let mut feeds = HashMap::new();
    feeds.insert("x".to_string(), x_slice);

    // Decoupled execution: F -> B (dX) -> W (dW)
    let _fwd_outs = step.run_forward(stream, 0, &feeds)?;
    let _dx_outs = step.run_backward_input(stream, 0, None)?;
    let _dw_outs = step.run_backward_weight(stream, 0, None)?;
    stream.synchronize()?;
    Ok(())
}
```

---

## 4. Calling Standalone PTX Kernels Directly

Every kernel module in `xla-codegen` can be compiled and launched independently against a `VramArena`:

### 4-Bit Q4 GEMM / `M=1` Decode (`GemmQ4Kernel`)

```rust
use xla_codegen::{EpilogueKind, GemmQ4Config, GemmQ4Kernel, GemmQ4LaunchArgs, TargetArch};
use xla_ir::q4_layout;
use xla_runtime::{DeviceContext, VramArena};

fn run_q4_decode() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = DeviceContext::new(0)?;
    let stream = ctx.compute_stream();

    // Compile NT Q4 GEMM (group_size=32, fused SiLU epilogue).
    // Internally compiles and auto-dispatches Gemv1 (M=1), GemvBatch (M=2..8),
    // Skinny (M=9..64), and Large/Stream-K (M>64).
    let cfg = GemmQ4Config::baseline(32, true, EpilogueKind::SiLU, TargetArch::Sm61);
    let kernel = GemmQ4Kernel::compile(&ctx, cfg)?;

    let (m, n, k) = (1u32, 4096u32, 11008u32);
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024)?;
    let a = arena.alloc_aligned((m * k) as usize * 4)?;
    let b_q4 = arena.alloc_aligned(q4_layout((n * k) as usize, 32)?.total_bytes)?;
    let c = arena.alloc_aligned((m * n) as usize * 4)?;

    let args = GemmQ4LaunchArgs::gemm_2d(a, b_q4, c, None, m, n, k);
    kernel.launch(&arena, stream, &args)?;
    stream.synchronize()?;
    Ok(())
}
```

### SIMT FlashAttention-2 (`FlashAttnFwdKernel` / `FlashAttnBwdKernel`)

```rust
use xla_codegen::{
    flash_attn_lse_bytes, FlashAttnConfig, FlashAttnFwdKernel, FlashAttnFwdLaunchArgs,
    FlashAttnLayout, TargetArch,
};
use xla_runtime::{DeviceContext, VramArena};

fn run_flash_attn() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = DeviceContext::new(0)?;
    let stream = ctx.compute_stream();

    let cfg = FlashAttnConfig {
        head_dim: 64,        // 64 or 128
        causal: true,        // skips upper-triangle future blocks (~2x faster)
        apply_rope: true,    // fused in-register interleaved RoPE
        layout: FlashAttnLayout::Bnhd,
        arch: TargetArch::Sm61,
    };
    let fwd = FlashAttnFwdKernel::compile(&ctx, cfg)?;

    let (b, hq, hkv, n, d) = (4u32, 12u32, 4u32, 1024u32, 64u32);
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024)?;
    let q = arena.alloc_aligned((b * n * hq * d) as usize * 4)?;
    let k = arena.alloc_aligned((b * n * hkv * d) as usize * 4)?;
    let v = arena.alloc_aligned((b * n * hkv * d) as usize * 4)?;
    let o = arena.alloc_aligned((b * n * hq * d) as usize * 4)?;
    let lse = arena.alloc_aligned(flash_attn_lse_bytes(b, hq, n))?;

    let args = FlashAttnFwdLaunchArgs {
        q, k, v, o, lse,
        batch: b,
        num_q_heads: hq,
        num_kv_heads: hkv,
        seq_len: n,
        scale: 1.0 / (d as f32).sqrt(),
        rope_theta: 10_000.0,
        pos_offset: 0,
    };
    fwd.launch(&arena, stream, &args)?;
    stream.synchronize()?;
    Ok(())
}
```

---

## 5. Running Benchmarks & Verification Suites

### Benchmark CLI (`xla-bench`)

```bash
# Usage:
# xla-bench [--filter f32|q4|phase4|phase5|phase6|phase7|highcap|opt_roofline|opt_134m|capacity|all|<substr>]
#           [--csv] [--warmup N] [--iters N] [--arch sm_61|sm_52]

# High-capacity suite: optimizer roofline, 134M optimizer comparison, and live 2.5B-10B capacity proofs
cargo run --release -p xla-bench -- --filter highcap

# Individual high-capacity sub-benchmarks
cargo run --release -p xla-bench -- --filter opt_roofline
cargo run --release -p xla-bench -- --filter opt_134m
cargo run --release -p xla-bench -- --filter capacity

# End-to-end 134.1M 4-bit Transformer (all 7 RematPolicy/batch/seq configs + 10-step loss curve)
cargo run --release -p xla-bench -- --filter 134m --warmup 1 --iters 3

# Standalone SIMT FlashAttention-2 (D=64 & D=128)
cargo run --release -p xla-bench -- --filter flash

# Standalone fused FP32 & Q4 Stochastic AdamW
cargo run --release -p xla-bench -- --filter adamw

# CSV output for plotting/logging
cargo run --release -p xla-bench -- --filter q4 --csv
```

### Test & Lint Gates

```bash
# Zero-warning lint gate across all crates and test binaries
cargo clippy --workspace --all-targets -- -D warnings

# Full workspace test suite (recommended in --release; single-threaded for GPU tests)
cargo test --release --workspace -- --test-threads=1

# Targeted cold-JIT verification (disables NVIDIA PTX cache to verify every JIT compile)
CUDA_CACHE_DISABLE=1 cargo test --release -p xla-codegen --test optimizer_high_cap_verify --test checkpoint_verify --test export_verify -- --test-threads=1
```
