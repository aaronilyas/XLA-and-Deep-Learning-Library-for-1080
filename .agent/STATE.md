STATUS: HANDOFF_REQUIRED

## Current State
- **Phase:** Phase 5 — Decoupled Reverse-Mode Autograd (`xla-ir` + `xla-cpu-ref` + `xla-codegen`) — **COMPLETE & VERIFIED** -> Rotating cleanly to **Phase 6 — Static Memory Planner & Auto-Rematerialization (`xla-ir`, `xla-runtime`, `xla-codegen`)**
- **Active Git SHA:** `8b4df6b` (Phase 5 complete, plus `.agent/*` handoff commit)
- **Hardware:** NVIDIA GeForce GTX 1080 (`sm_61`, 8192 MiB VRAM, 8.87 TFLOPS FP32 base / ~10.3 boost, 320 GB/s GDDR5X peak / ~255 GB/s P0 or ~238 GB/s P2 sustained STREAM, 20 SMs, 96 KB SMEM/SM, 64K regs/SM). Driver 580.196.11 (NO nvcc/ptxas/cuBLAS/PyTorch). Rust 1.99.1.
- **no_improve_streak:** 0

## Verified Metrics (89/89 Cold-JIT `--release` Tests PASS, 550+ OOB Canaries 0 Corrupted, `sm_61` + `sm_52` JIT PASS, 0 Spills, `clippy -D warnings` CLEAN)
- **Phase 3 GEMM (CLOSED at `8a91932`/`578e70c`):** `gemm_f32` `4096^3` NN **8.68 TF** (97.7%) / NT **8.63 TF** (96.4%); `gemm_q4_f32` `4096^3` NT g32 **8.29 TF** (93.5%) / NN **8.10 TF** (91.3%), `M=1` decode **95–99.2% sustained STREAM BW**.
- **Phase 4 Fusion & Reductions (`6bdc48b`):** `FusedElementwise v4` **239.0 GB/s** (100.4% P2), `FusedRmsNorm` **233.3 GB/s** (98.0%), `FusedSoftmax` **235.0 GB/s** (98.7%), 1-pass `FusedCrossEntropy` **244.2 GB/s** (102.6%), `GeneralReduction` **245.2 GB/s** (103.0%), 19–32r / 100% occ.
- **Phase 5 Decoupled Autograd (`8b4df6b`, `xla-bench --filter phase5`, 83 kernels, 0 spills, 0 `Q4Dequantize` in `dX`):**
  - 4-bit Pretrain STE FFN `[1024, 2048->5504->2048]` (`ZeroBubbleBridged`, `grad_acc=true`): `F+B+W` 97 IR -> 26 K, **`30.229 ms` (`6.873 TF`, 77.5% peak)** — 1:1:1 balance (`fwd 9.66ms / dX 10.17ms / dW 10.31ms`).
  - QLoRA r=16 FFN: `dW` **`0.754 ms`** (**13.66x speedup vs STE**), `F+B+W` `23.325 ms`, `463.1 MB` VRAM (**-35% vs STE**).
  - Pipeline `RMSNorm + Q4 + BoundaryExport(I8)` `[1024, 4096^2]`: `F+B+W` **`6.903 TF` (77.8% peak)**, `bnd_fused=1`.

## Immediate Next Task
Implement, verify (`CUDA_CACHE_DISABLE=1 cargo test --release --workspace -- --test-threads=1`, `sm_52` JIT, OOB canaries, `clippy -D warnings`), and benchmark **Phase 6 — Static Memory Planner & Auto-Rematerialization (`xla-ir`, `xla-runtime`, `xla-codegen`)**:
1. Exact `[first_write, last_read]` liveness analysis + greedy interval packing (with alignment & non-overlap proof) mapping every static graph / `FusedPlan` onto `VramArena` with zero `cudaMalloc`.
2. 3-region `VramArena` layout: `Weights & Optimizer`, `Saved Activations` (indexable `num_slots: usize` ring/table so Pipeline Parallelism scales cleanly from `1` slot to `K` microbatch slots!), and `Transient Scratchpad` (reused across stages via interval packing + safe in-place buffer aliasing for `grad_acc`).
3. Budget-driven automatic activation checkpointing (`vram_budget_bytes`): cost/benefit rematerialization pass discarding cheap saved intermediates (e.g., elementwise/norm/SiLU/softmax activations) and inserting backward recompute nodes (and updating `forward_with_saved`, `backward_input`, `backward_weight`) until total peak VRAM fits strictly under `vram_budget_bytes` — verified numerically bit-close on GPU & CPU with massive peak VRAM savings!
