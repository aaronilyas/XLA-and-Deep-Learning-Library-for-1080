# Architecture & Core Building Blocks

`XLA-for-1080` is organized as a five-crate Rust workspace with a strict layered design:

```
xla-bench      --> CLI benchmarks, thermal/roofline reporting
xla-codegen    --> Direct PTX .version 7.8 codegen, fusion, executor, planner,
                   FlashAttention-2, fused AdamW, Transformer4BitEngine,
                   native checkpoints, GGUF v3 & Safetensors I/O
xla-cpu-ref    --> Pure-Rust reference evaluator, F16/Q4 codecs, tolerance checks
xla-ir         --> Static SSA DAG IR, DType/Q4Block, decoupled autograd, DCE,
                   interval packing, budget-driven auto-rematerialization
xla-runtime    --> Zero-alloc CUDA Driver runtime (cudarc dynamic loading),
                   3 async streams, events, VramArena, ThreeRegionArena, PtxModule
```

Only two third-party runtime dependencies exist across the entire workspace: `cudarc` (Driver API + `dynamic-loading`) and `thiserror`.

---

## 1. `xla-runtime` — Zero-Allocation CUDA Driver Foundation

Located in [`crates/xla-runtime/src/`](../crates/xla-runtime/src/).

### `DeviceContext`, Streams, Events & Memory Probes ([`context.rs`](../crates/xla-runtime/src/context.rs))
* Initializes a CUDA Driver context on a chosen GPU ordinal and queries device properties (`DeviceProps`: SM version, SM count, VRAM size, warp size).
* Provides live resource telemetry: `DeviceContext::mem_info()` (`cuMemGetInfo_v2` free/total VRAM), `host_mem_available_bytes()` (`/proc/meminfo` `MemAvailable` physical DDR4), and `process_vm_hwm_bytes()` (`/proc/self/status` peak RSS).
* Creates **three dedicated non-blocking streams** (`StreamKind::Compute`, `StreamKind::Rx` for H2D prefetch, `StreamKind::Tx` for D2H writeback) to enable compute/transfer overlap for pipeline parallelism and CPU-offloaded optimizers.
* Provides lightweight `GpuEvent` (for GPU-side stream dependencies via `stream.wait_event(&ev)` without host stalls) and `TimingEvent` (for microsecond-accurate GPU kernel timing via `TimingEvent::elapsed_ms`).

### `VramArena` & `ThreeRegionArena` ([`arena.rs`](../crates/xla-runtime/src/arena.rs), [`layout.rs`](../crates/xla-runtime/src/layout.rs))
* **`VramArena`** allocates a **single contiguous VRAM block upfront** and hands out 256-byte-aligned `BufferSlice { offset, len }` handles. Zero `cudaMalloc` or `cudaFree` calls occur during execution.
* **`ThreeRegionArena`** partitions a single `VramArena` into three formally disjoint regions (`RegionLayout::verify_disjoint`):
  1. **Region 1 (`Weights & Optimizer`):** Persistent weights, optional persistent FP32 gradients, and AdamW `m`/`v` moments.
  2. **Region 2 (`Saved Activations`):** Structured as **`K` equal-sized indexable microbatch slots** (`arena.slot(slot_idx)`), enabling 1F1B and Zero-Bubble pipeline schedules with verified zero cross-slot aliasing.
  3. **Region 3 (`Transient Scratchpad`):** Reused intermediate workspace packed via liveness intervals or phase-disjoint overlays so peak scratchpad stays $O(1)$ in model depth.

### `PinnedBufferPool` & `PtxModule` ([`pinned.rs`](../crates/xla-runtime/src/pinned.rs), [`ptx.rs`](../crates/xla-runtime/src/ptx.rs))
* **`PinnedBufferPool`:** Power-of-two bucketed page-locked host RAM pool for asynchronous H2D/D2H transfers.
* **`PtxModule` / `PtxKernel`:** Loads raw PTX text via `cuModuleLoadDataEx`, captures driver JIT compilation diagnostics (`JitStats`: registers per thread, static shared memory bytes, spill loads/stores, stack frame bytes), and computes SM occupancy via `compute_occupancy`.

---

## 2. `xla-ir` & `xla-cpu-ref` — Static DAG IR, 4-Bit Types & Graph Passes

Located in [`crates/xla-ir/src/`](../crates/xla-ir/src/) and [`crates/xla-cpu-ref/src/`](../crates/xla-cpu-ref/src/).

### Storage Types & Canonical Planar `Q4Block` ([`dtype.rs`](../crates/xla-ir/src/dtype.rs))
`XLA-for-1080` decouples storage `DType` (`F32`, `F16`, `I8`, `Q4Block { group_size }`) from FP32 SIMT compute:

```
Canonical Planar Q4Block Buffer (q4_layout(num_elements, group_size)):
┌──────────────────────────────────────┬─────────┬──────────────────────────────┐
│ Packed 4-bit nibbles                 │ Padding │ Per-group f32 scales (LE)    │
│ [0 .. ceil(N / 2))                   │ to 16 B │ [scales_offset .. total)     │
│ low nibble  = elem 2*i               │         │ num_blocks = ceil(N / g)     │
│ high nibble = elem 2*i + 1           │         │ 4 bytes per block            │
└──────────────────────────────────────┴─────────┴──────────────────────────────┘
Dequantization: val = (q as f32 - 8.0) * scale   where q ∈ 0..=15
Quantization:   scale = max_abs(group) / 7.0
                q = clamp(round(val / scale), -8, 7) + 8   (or 8 if scale == 0)
```

Keeping nibbles and scales in separate 16-byte-aligned planar sections allows coalesced 128-bit (`ld.global.v4`) GPU loads without unaligned scalar reads.

### Orthogonal Static DAG IR ([`op.rs`](../crates/xla-ir/src/op.rs), [`graph.rs`](../crates/xla-ir/src/graph.rs), [`tensor.rs`](../crates/xla-ir/src/tensor.rs))
`GraphBuilder` builds validated SSA graphs with automatic NumPy-style broadcasting and strided `TensorMeta { shape, strides, offset, dtype }` views:
* **Sources:** `Input`, `Parameter { name, trainable }`, `Constant`
* **Matrix Multiplication:** `Gemm { lhs, rhs, transpose_lhs, transpose_rhs, epilogue }` with fused `GemmEpilogue` (`None`, `Bias`, `SiLU`, `BiasSiLU`, `Cast`, `BiasCast`, `BoundaryExport`)
* **Elementwise:** `Add`, `Mul`, `Max`, `Neg`, `Recip`, `Exp`, `Log`, `Rsqrt`, `Cast`, `Where`
* **Reductions:** `Sum`, `MaxReduce`
* **Zero-Copy Views & Padding:** `Reshape`, `Permute`, `Slice`, `Broadcast`, `Pad` (exact adjoint of `Slice`)
* **Pipeline Compression:** `BoundaryExport { compress_to, scale }`, `BoundaryImport { decompress_from, output_dtype, scale }`

### Decoupled Reverse-Mode Autograd & DCE ([`autograd.rs`](../crates/xla-ir/src/autograd.rs), [`dce.rs`](../crates/xla-ir/src/dce.rs))
`differentiate(&forward, &AutogradConfig)` produces **two separate backward DAGs**:
* **`backward_input` (`dX`):** Propagates activation gradients while keeping `Q4Block` weights natively on the `Gemm` RHS (zero VRAM dequantization).
* **`backward_weight` (`dW`):** Computes parameter gradients with optional in-graph accumulation (`grad_acc_*`).
* **Strategies:**
  * `DecoupleStrategy::ZeroBubbleBridged`: `dX` exports minimal `__bridge_grad_*` tensors so `dW` performs zero duplicated `dX` GEMMs.
  * `DecoupleStrategy::Standalone`: fully independent `dX` and `dW` graphs.
* **Training Modes:**
  * `AutogradMode::QLoRA`: freezes `Q4Block` base weights and differentiates only trainable FP32/adapter parameters.
  * `AutogradMode::PretrainQ4Ste`: Straight-Through Estimator (STE) producing FP32 `dW` gradients for trainable `Q4Block` parameters.

### Static Interval Memory Planner & Auto-Rematerialization ([`memory_plan.rs`](../crates/xla-ir/src/memory_plan.rs), [`remat.rs`](../crates/xla-ir/src/remat.rs))
* **`pack_intervals` / `plan_graph_memory`:** Computes exact `[first_write, last_read]` lifetimes and packs transient buffers using a dual-heuristic greedy allocator with a formal non-overlap verifier (`verify_no_overlap`).
* **`rematerialize_to_budget`:** Given a hard `vram_budget_bytes`, scores saved intermediates by `bytes_freed / marginal_recompute_flops` (plus fusion-blocker bonuses that restore 1-pass `RMSNorm` fusion), discarding and inserting CSE-preserving backward recompute nodes until the compiled 3-region footprint fits under budget.

### CPU Reference Evaluator ([`crates/xla-cpu-ref`](../crates/xla-cpu-ref/src/))
`CpuEvaluator::eval(&graph, &feeds)` evaluates every IR op on CPU with exact IEEE-754 `f16` (`f16.rs`) and `Q4Block` (`q4.rs`) semantics, paired with `compare_f32` / `allclose_f32` for GPU-vs-CPU verification.

---

## 3. `xla-codegen` — Direct PTX Kernels, Fusion, Transformer & I/O

Located in [`crates/xla-codegen/src/`](../crates/xla-codegen/src/).

### Master SIMT GEMM Kernels ([`gemm_f32.rs`](../crates/xla-codegen/src/gemm_f32.rs), [`gemm_q4_f32.rs`](../crates/xla-codegen/src/gemm_q4_f32.rs), [`splitk.rs`](../crates/xla-codegen/src/splitk.rs), [`epilogue.rs`](../crates/xla-codegen/src/epilogue.rs))
* **`GemmF32Kernel`:** Automatically dispatches across `Large` (`128×128×16`, 4×2 warp-tiled `ld.shared.v4.f32`, 2D L2 snake swizzle, double-buffered register fragments, `k=14..15` overlapped `STS`), `SplitStageBk32` (3-stage `Bs` ring buffer), Hybrid DP + Persistent Stream-K, 2-Launch Split-DP + Tail-SK, and `Skinny16`/`Skinny32` tiles.
* **`GemmQ4Kernel`:** Automatically dispatches by `M`:
  * **Large (`M > 64`):** Cooperative register-level zero-shift `lop3.b32` (`0xEA`) magic-float-bias nibble dequantization into shared memory followed by a pure FP32 `8×8` inner loop (reaching 91–94% of FP32 compute peak).
  * **Skinny (`M = 9..=64`):** 4-warp / 8-warp Split-K-in-CTA + full-CTA reduce-scatter epilogues (`<= 125` regs, L1-bypass `.cs.v4.u32` weight fetch).
  * **Batched Decode (`M = 2..=8`):** Register-double-buffered `BN=32` NT and pre-scaled SMEM `BN=256` NN kernels.
  * **Single-Token Decode (`M = 1`):** 3-stage async ring-buffer GEMV reaching 95–99% of GTX 1080 sustained GDDR5X STREAM bandwidth on both NN and NT.
* **9 Fused Epilogues (`EpilogueKind`):** `None`, `Bias`, `SiLU`, `BiasSiLU`, `CastF16`, `CastI8`, `BiasCastF16`, `BiasCastI8`, and `Accumulate` (`C += A @ B`, `beta = 1.0`, `<= 127` regs, 0 spills — used to accumulate chunked `dW_lm` in-place without a duplicate `[V, D]` Region 3 scratch buffer).

### Graph Fusion, Reductions & Planned Execution ([`fusion.rs`](../crates/xla-codegen/src/fusion.rs), [`elementwise.rs`](../crates/xla-codegen/src/elementwise.rs), [`reduction.rs`](../crates/xla-codegen/src/reduction.rs), [`executor.rs`](../crates/xla-codegen/src/executor.rs), [`planner.rs`](../crates/xla-codegen/src/planner.rs))
* **`fuse_graph`:** Collapses zero-copy view chains, matches high-level patterns largest-first (`CrossEntropy`, `LogSoftmax`, `Softmax`, `RMSNorm`), folds GEMM & `BoundaryExport` epilogues, fuses reduction prologues/epilogues, clusters elementwise DAGs into multi-output `v4` grid-stride PTX kernels, and applies consumer-first LIFO stage scheduling to collapse transient scratchpad to $O(1)$.
* **`CompiledGraph`:** JIT-compiles all stages in a `FusedPlan` and runs them via `execute` (bump arena) or `execute_planned` (pre-packed immutable scratchpad with verified in-place aliasing).
* **`PlannedTrainingStep`:** End-to-end static compiler tying `differentiate` + `rematerialize_to_budget` + `CompiledGraph` + `ThreeRegionArena` into zero-allocation `run_forward` / `run_backward_input` / `run_backward_weight` execution.

### SIMT FlashAttention-2 ([`flash_attention.rs`](../crates/xla-codegen/src/flash_attention.rs))
* Supports `head_dim` `64` and `128`, `Bhnd` and zero-transpose `Bnhd` layouts (plus arbitrary strided packed QKV views via `FlashAttnQkvStrides`), MHA and GQA (`num_q_heads % num_kv_heads == 0`), exact causal future-block skipping, and fused in-register interleaved RoPE (with 2-term Cody-Waite range reduction) + exact inverse RoPE in backward.
* Uses exact `48 KB` (`49,152 B`) bank-conflict-free XOR-swizzled shared memory (`2 CTAs/SM = 25%` occ, `<= 127` regs, 0 spills on `sm_61` and `sm_52`) and strictly $O(B \cdot H_q \cdot N)$ workspace (`L` + `D_vec`).

### Fused FP32, Quantized 8/4-Bit & Adafactor Optimizers ([`optimizer.rs`](../crates/xla-codegen/src/optimizer.rs), [`optimizer_quant.rs`](../crates/xla-codegen/src/optimizer_quant.rs), [`optimizer_adafactor.rs`](../crates/xla-codegen/src/optimizer_adafactor.rs))
All optimizer kernels compile at `<= 32` registers (`100%` occupancy, `0` spills, `0 B` stack) on both `sm_61` and `sm_52`, ship with exact CPU reference implementations, and update `Q4Block` weights in-place via Murmur3/xorshift32 unbiased stochastic rounding (zero FP32 weight materialization):
* **`OptimizerKind::AdamWFp32` (`8.0 B/param`):** `AdamWF32Kernel` (`v4` grid-stride) and `AdamWQ4StochasticKernel` (warp-cooperative for `g = 32, 64, 128` + general even `g >= 2`).
* **`OptimizerKind::AdamW8Bit` (`~2.03 B/param`, `block_size = 256`):** `AdamW8BitF32Kernel` & `AdamW8BitQ4Kernel` — signed linear 8-bit `m` and unsigned sqrt-space 8-bit `v` with per-block `f32` scales (`quant8_layout`), plus chunked `elem_offset` support for streaming CPU offload.
* **`OptimizerKind::AdamW4Bit` (`~1.06 B/param`, `block_size = 128`):** `AdamW4BitF32Kernel` & `AdamW4BitQ4Kernel` — packed 4-bit signed `m` and unsigned sqrt-space `v` with per-block `f32` scales (`quant4_layout`) and a non-zero `q_v >= 1` stability floor preventing tiny-variance blowup.
* **`OptimizerKind::Adafactor` (`~0.02 B/param`):** `AdafactorFactors2DKernel` (row/column reduction + bias-corrected `v_r [M]` / `v_c [N]` update), `AdafactorF32MatrixKernel`, `AdafactorQ4Kernel` (single-pass factored Q4 stochastic update, zero `m` buffer), and `AdafactorF32VectorKernel` (1D unfactored `v` for RMSNorm gammas).

### Async Double-Buffered CPU Offload ([`offload.rs`](../crates/xla-codegen/src/offload.rs))
* **`CpuOffloadOptimizer`** backs `OptimizerKind::AdamW8BitCpuOffload` (`~2.03 B/param` host DDR4) and `OptimizerKind::AdamW4BitCpuOffload` (`~1.06 B/param` host DDR4).
* Stores quantized `(m, v)` states in host RAM partitioned into fixed `OFFLOAD_CHUNK_ELEMS = 16M` chunks (with canonical full-tensor stitch/split for checkpoint interoperability) and streams them through double-buffered `PinnedBufferPool` host slices and bounded Region 3 VRAM staging slots using `StreamKind::Rx` (H2D prefetch), `StreamKind::Compute` (fused quantized AdamW), and `StreamKind::Tx` (D2H writeback) synchronized solely via `GpuEvent`s.

### Q4 Embeddings & End-to-End 4-Bit Transformer Engine ([`embedding_q4.rs`](../crates/xla-codegen/src/embedding_q4.rs), [`transformer.rs`](../crates/xla-codegen/src/transformer.rs))
* **`EmbeddingFwdQ4Kernel` & `EmbeddingFwdQ4F16Kernel`:** Directly gather and dequantize `Q4Block` embedding rows (`16` regs, `0 B` SMEM, `100%` occ, `0` spills) without ever materializing FP32 `W_emb`.
* **`Transformer4BitEngine`** implements a Pre-RMSNorm + RoPE + SwiGLU + MHA/GQA Llama-style Transformer backed by a single upfront `ThreeRegionArena` (with pre-allocation memory estimation via `plan_transformer_memory` returning `TransformerMemoryStats`, streaming block-by-block Q4 initialization, and optional `max_host_ram_bytes` fail-fast guard):
  * **Fused linear projections:** `w_qkv [D_q + 2*D_kv, D]` and `w_gate_up [2*F, D]` collapse 7 GEMMs/layer into 4 wide GEMMs.
  * **Memory optimizations:** `RematPolicy::{None, CheapRemat, EveryK(k), Full, AutoBudget { budget_bytes }}`, `streaming_optimizer` (`R1_grad = 0 MiB` via inline post-`dX` optimizer updates + phase-disjoint R3 scratchpad overlay), `f16_gate_up`, `f16_residual`, `q4_embeddings`, `tie_embeddings` (single shared `Q4Block [V, D]` parameter between `w_emb` and `w_lm`, deferring `dW_lm` accumulation into `Phase_Emb` when streaming), and first-class `q4_group_size = 128`.
  * **Chunked sparse cross-entropy with in-place `dW_lm`:** Computes LM head + loss + `d_logits` in token chunks (`lm_head_chunk_tokens`) and accumulates `dW_lm` directly in-place via `EpilogueKind::Accumulate`, completely eliminating the duplicate Region 3 `dw_lm_chunk` allocation (`-500 MiB` at `D=4096, V=32k`).

### Persistence & Interoperability ([`checkpoint.rs`](../crates/xla-codegen/src/checkpoint.rs), [`gguf.rs`](../crates/xla-codegen/src/gguf.rs), [`safetensors.rs`](../crates/xla-codegen/src/safetensors.rs))
* **Native checkpoints v2 (`checkpoint.rs`):** Atomic CRC32-verified binary format (`XLA1080C`, v2 with full v1 read compatibility) persisting FP32, 8-bit, 4-bit, Adafactor, and CPU-offloaded optimizer states, `q4_embeddings`/`tie_embeddings`, and supporting seamless VRAM ↔ CPU-offload cross-placement resume.
* **GGUF v3 (`gguf.rs`):** Spec-compliant `llama` GGUF v3 writer/reader (`Q4_0`, `F16`, `F32`) supporting `q4_embeddings`, `tie_embeddings`, `q4_group_size = 32/64/128`, direct `Q4Block(g=32)` ↔ `Q4_0` repacking, and tokenizer transplant.
* **Safetensors (`safetensors.rs`):** Spec-compliant HuggingFace `LlamaForCausalLM` (`F32`/`F16`) writer/reader + `config.json` generator (`tie_word_embeddings` support) with automatic `interleaved <-> half-split` RoPE row permutation.

---

## 4. Key Pascal (`sm_61`) & Maxwell (`sm_52`) Design Principles

All kernels in `xla-codegen` obey four empirical Pascal/Maxwell hardware rules discovered during the 33-iteration optimization campaign ([`.agent/EXPERIMENTS.md`](../.agent/EXPERIMENTS.md)):

1. **8 KB L1 Instruction Cache Discipline:** Over-unrolling inner loops past ~6–8 KB of SASS causes immediate I-cache stalls (2–8% slowdown). Compute inner loops stay compact and rolled by 2.
2. **Occupancy Sweet Spots (`<= 128` vs `<= 32` regs):** Compute-bound register-blocked `8×8` GEMM and FlashAttention-2 peak at `<= 128` regs (`2 CTAs/SM = 25%` occ, `<= 48 KB` SMEM, 0 spills), while memory-bandwidth-bound elementwise, norm, and optimizer kernels saturate GDDR5X STREAM at `<= 32` regs (`100%` occ).
3. **24 KB L1/Tex vs 2 MiB L2 Partitioning:** Streaming quantized weights use `.cs` (evict-first) loads while small reused scale tables and activations use `.nc`/`.cg`, preventing L1/Tex thrashing.
4. **Zero-Shift `lop3.b32` Magic-Float Dequant:** Unpacking 4-bit nibbles via `lop3.b32` bit-insertion into IEEE-754 float exponents + FP32 subtract eliminates slow `cvt.rn.f32.u32` XU instructions, lifting 4-bit GEMM to within ~3–6% of pure FP32 GEMM.
