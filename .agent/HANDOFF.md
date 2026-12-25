# Handoff: Phase 5 COMPLETE & VERIFIED -> Begin Phase 6 (Static Memory Planner & Auto-Rematerialization)

## 1. Current Phase & Git SHA
- **Completed:** Phases 1 (`xla-runtime`), 2 (`xla-ir`, `xla-cpu-ref`), 3 (`gemm_f32` & `gemm_q4_f32` — CLOSED at peak GTX 1080 roofline), 4 (`xla-codegen` graph fusion & warp-shuffle reductions), and **Phase 5 (`xla-ir` DCE, `Op::Pad`, decoupled `backward_input`/`backward_weight` autograd for QLoRA & 4-bit Pretrain STE, fused GPU verification)**.
- **Active Git SHA:** `8b4df6b` (Phase 5 commit; `.agent/*` handoff commit immediately follows).
- **Thread Rotation Trigger:** Full architectural phase (Phase 5) completed, independently verified, and profiled (per `MASTER_PROMPT.md` Section 2.D).
- **User Schedule Directive (`MASTER_PROMPT.md` Section 4):** Complete Phases 4 → 7 within 6–8h at full GTX 1080 quality/accuracy/efficiency; ALWAYS run heavy verification suites with **`cargo test --release`** + `cargo clippy --workspace --all-targets -- -D warnings`; do NOT edit `gemm_f32.rs` or `gemm_q4_f32.rs`.

## 2. Environment & Verified Workspace Status (Do Not Re-Probe)
- **GPU:** GTX 1080 (`sm_61`, 8192 MiB VRAM, 20 SMs, 8.87 TF FP32 base / ~10.3 boost, 320 GB/s peak / ~238 GB/s P2 or ~255 GB/s P0 sustained STREAM, 96 KB SMEM/SM, 48 KB/block, 64K regs/SM). Driver 580.196.11 (NO nvcc/ptxas/cuBLAS/PyTorch). Rust 1.99.1.
- **Gates:** `89/89` cold-JIT (`CUDA_CACHE_DISABLE=1 cargo test --release --workspace -- --test-threads=1`) PASS, `550+` OOB VRAM canary checks 0 corrupted, `sm_61` & `sm_52` JIT PASS across ALL kernels, `0` spills / `0` stack, `clippy --workspace --all-targets -- -D warnings` CLEAN.

## 3. Verified Roofline Metrics (Phases 3–5)
- **Phase 3 GEMM (`8a91932`):** `gemm_f32` `4096^3` NN **8.68 TF** (97.7%) / NT **8.63 TF** (96.4%); `gemm_q4_f32` `4096^3` NT g32 **8.29 TF** (93.5%) / NN **8.10 TF** (91.3%), `M=1` decode **95–99.2% sustained STREAM BW**.
- **Phase 4 Fusion (`6bdc48b`):** `FusedElementwise v4` **239.0 GB/s** (100.4% P2), `FusedRmsNorm` **233.3 GB/s** (98.0%), `FusedSoftmax` **235.0 GB/s** (98.7%), 1-pass `FusedCrossEntropy` **244.2 GB/s** (102.6%), `GeneralReduction` **245.2 GB/s** (103.0%).
- **Phase 5 Decoupled Autograd (`8b4df6b`, `xla-bench --filter phase5`, 83 kernels, 0 spills, 0 `Q4Dequantize` in `dX`):**
  - **4-bit Pretrain STE FFN (`[1024, 2048->5504->2048]`, Q4 g32, `ZeroBubbleBridged`, `grad_acc=true`)**: `fwd` 9.66 ms (`7.17 TF`), `dX` 10.17 ms (`6.81 TF`), `dW` 10.31 ms (`6.72 TF`), **`F+B+W` 97 IR -> 26 K, `30.23 ms` (`6.873 TF`, 77.5% peak)**, `712.7 MB` linear arena VRAM (before Phase 6 interval packing / remat!).
  - **QLoRA r=16 FFN**: `dW` **`0.754 ms`** (**13.66x vs STE**), `F+B+W` `23.33 ms`, `463.1 MB` VRAM (-35%).
  - **Pipeline Stage (`RMSNorm+Q4+BoundaryExport(I8)`, `[1024, 4096^2]`)**: `F+B+W` **`6.903 TF` (77.8% peak)**, `bnd_fused=1`.
  - **Key Phase 5 Bottleneck for Phase 6:** Currently `CompiledGraph::execute` bump-allocates every intermediate buffer linearly (`arena.alloc_aligned`) and saves 11–14 activations (splitting 1-pass `RmsNorm` into 4 kernels when `inv_rms`/`normed` are exported!). Phase 6's static lifetime packing + budget-driven rematerialization directly attacks BOTH peak VRAM and saved-activation overhead!

## 4. Concrete Next Action (Phase 6 — Static Memory Planner & Auto-Rematerialization)
Start **Phase 6** immediately across `crates/xla-ir`, `crates/xla-runtime`, and `crates/xla-codegen`:
1. **Exact Liveness Analysis & Greedy Interval Packing (`crates/xla-ir/src/memory_plan.rs` + `crates/xla-runtime` region/layout support):**
   - Compute exact `[first_write, last_read]` intervals over execution order (supporting both IR-level `Graph` analysis AND `FusedPlan`-level stage execution in `xla-codegen`!).
   - Greedy interval packer (sorted by size-descending or start-time with best-fit hole reuse, 256-byte aligned offsets matching `VramArena::DEFAULT_ALIGN`) producing a static `MemoryPlan { total_bytes, peak_live_bytes, naive_bytes, assignments: HashMap<NodeId, BufferOffset>, ... }` with a formal non-overlap invariant checker (`verify_no_overlap()`).
2. **3-Region `VramArena` Layout (`crates/xla-runtime/src/arena.rs` or `crates/xla-runtime/src/layout.rs`):**
   - Partition a single upfront `VramArena` into 3 cleanly separated, aligned regions (zero `cudaMalloc`/`cudaFree` during training):
     1. **`Weights & Optimizer`** region (persistent across steps: `Q4Block` weights, FP32 LoRA/norm params, gradient accumulators, Phase 7 AdamW `m`/`v` states).
     2. **`Saved Activations`** region — structured as **`num_slots: usize` identically sized, indexable activation slots (`slot(slot_idx)`)** so future Pipeline Parallelism (`1F1B` / Zero-Bubble) scales transparently from `num_slots = 1` (single-GPU) to `num_slots = K` (K in-flight microbatches) with `O(1)` slot lookup!
     3. **`Transient Scratchpad`** region — statically interval-packed scratch memory reused across stages within `forward`, `backward_input`, and `backward_weight` (including GEMM Split-K/Stream-K workspaces if needed!).
3. **Budget-Driven Automatic Activation Checkpointing / Rematerialization (`crates/xla-ir/src/remat.rs`):**
   - Given `(forward: &Graph, autograd: &AutogradGraphs, vram_budget_bytes: usize, num_activation_slots: usize)`:
   - Estimate/compute exact total peak VRAM across all 3 regions (`weights + num_slots * saved_slot_bytes + max(transient_fwd, transient_dx, transient_dw)`).
   - While `peak_vram > vram_budget_bytes` (or under an explicit remat policy):
     - Score every rematerializable saved activation by **remat benefit-to-cost ratio (`saved_bytes / recompute_flops`)**: cheap elementwise/norm/SiLU/Softmax/cast/view intermediates (very high `bytes / flops` — e.g. `inv_rms`, `normed`, `SiLU(z)`, `exp`, `x^2`) are discarded FIRST, followed by larger block intermediates (`Gemm` outputs if budget is ultra-tight), NEVER discarding graph `Input`s, `Parameter`s, or irreducible roots!
     - **Rematerialization graph rewrite**: remove the chosen saved node from `saved_tensors` / `forward_with_saved` outputs (which ALSO restores 1-pass `RmsNorm` fusion in `forward` when `inv_rms`/`normed` are no longer forced outputs!!), clone its minimal ancestor recompute subgraph cleanly into `backward_input` and/or `backward_weight` (using remaining saved checkpoints as roots), re-run `DCE`, and recompute exact 3-region peak VRAM until `<= vram_budget_bytes` (or return a clear `BudgetExceeded` diagnostic with minimum achievable VRAM)!
4. **Static Planned Execution in `xla-codegen` (`CompiledGraph::execute_planned` / `PlannedTrainingStep`):**
   - Execute `CompiledGraph` using pre-computed static `Transient Scratchpad` offsets inside `VramArena` (zero bump growth, zero `cudaMalloc`, reusable across infinite training steps!) + indexable `Saved Activations` slots (`slot_idx: 0..K`).
   - Support safe in-place buffer aliasing (e.g. `grad_acc_{p}` input aliased with `dW_{p}` output in `Weights & Optimizer` region when safe!).
5. **Verify-SubAgent & Profile-SubAgent Gates:**
   - Verify exact non-overlap of all packed intervals, multi-slot (`K=4`) pipeline isolation (4 distinct microbatches in flight in slots `0..4`, executed in `1F1B` order `F0, F1, F2, F3, B0, W0, B1, W1, ...`, matching single-slot reference bit-exact!), and auto-rematerialization accuracy (0 accuracy loss vs un-rematerialized `dX`/`dW` on BOTH `xla-cpu-ref` and GTX 1080 GPU across deep multi-layer 4-bit Transformer stacks!).
   - Benchmark in `xla-bench --filter phase6`: peak VRAM reduction (naive bump vs static interval packing vs budget-driven remat under tight VRAM budgets like 256 MB / 512 MB / 1 GB on deep 12-layer / 24-layer Transformer blocks) + throughput impact, append to `.agent/BENCHMARKS.csv`, pass `CUDA_CACHE_DISABLE=1 cargo test --release --workspace -- --test-threads=1`, `sm_52` JIT, 0 spills, and `clippy -D warnings`.
   - Commit Phase 6 cleanly and spawn the fresh **Phase 7a (SIMT FlashAttention + Fused 4-Bit AdamW + 100M Transformer Benchmark)** thread!
