STATUS: HANDOFF_REQUIRED

## Current State
- **Phase:** Phase 6 — Static Memory Planner & Auto-Rematerialization (`xla-runtime`, `xla-ir`, `xla-codegen`) — **COMPLETE & VERIFIED** -> Rotating cleanly to **Phase 7a — SIMT FlashAttention, Fused 4-Bit AdamW & End-to-End 100M 4-Bit Transformer Benchmark (`xla-codegen`, `xla-bench`)**
- **Active Git SHA:** `bc2ea1b` (Phase 6 complete, plus `.agent/*` handoff commit)
- **Hardware:** NVIDIA GeForce GTX 1080 (`sm_61`, 8192 MiB VRAM, 8.87 TFLOPS FP32 base / ~10.3 boost, 320 GB/s GDDR5X peak / ~255 GB/s P0 or ~238 GB/s P2 sustained STREAM, 20 SMs, 96 KB SMEM/SM, 64K regs/SM). Driver 580.196.11 (NO nvcc/ptxas/cuBLAS/PyTorch). Rust 1.99.1.
- **no_improve_streak:** 0

## Verified Metrics (112/112 Cold-JIT `--release` Tests PASS, 0 Spills, `sm_61` + `sm_52` JIT PASS, `clippy -D warnings` CLEAN)
- **Phase 3 GEMM (CLOSED at `8a91932`/`578e70c`):** `gemm_f32` `4096^3` NN **8.68 TF** (97.7%) / NT **8.63 TF** (96.4%); `gemm_q4_f32` `4096^3` NT g32 **8.29 TF** (93.5%) / NN **8.10 TF** (91.3%), `M=1` decode **95–99.2% sustained STREAM BW**.
- **Phase 4 Fusion (`6bdc48b`):** `FusedElementwise v4` **239.0 GB/s** (100.4% P2), `FusedRmsNorm` **233.3 GB/s** (98.0%), `FusedSoftmax` **235.0 GB/s** (98.7%), 1-pass `FusedCrossEntropy` **244.2 GB/s** (102.6%), `GeneralReduction` **245.2 GB/s** (103.0%).
- **Phase 5 Autograd (`8b4df6b`):** 4-bit STE FFN `F+B+W` **6.873 TF** (77.5% peak, 1:1:1 Zero-Bubble); QLoRA `dW` **13.66x speedup**; Pipeline `RMSNorm+Q4+BoundaryExport` **6.903 TF** (77.8% peak).
- **Phase 6 Static Memory Planner & Auto-Remat (`bc2ea1b`, `xla-bench --filter phase6`, `sm_61=206`/`sm_52=206` K, 0B spills):**
  - **O(1) Transient Scratchpad:** `11.0–18.5 MiB` across `L=6..12`, `K=1..4` (consumer-first LIFO scheduling collapsed `L=12` `dW` transient from 396 MiB -> 11.0 MiB).
  - **Cheap-Remat (`0.25`):** Restores 100% 1-pass `RmsNorm` (`RmsK==L`, Fwd kernels -43%), cuts VRAM **-42.3%..-43.4%** (`1552->878.5 MiB` on L=12) at **+0.5% ms** (0.17% recompute FLOPs).
  - **Tight Budget `L=6, K=4` 1F1B Pipeline:** `1827.1 -> 839.5 MiB` (**-54.1% vs naive / -48.8% vs packed**, saving 800.5 MiB) at `+9.7% ms` (`5.014 TF`); bit-exact `0.0` multi-slot isolation across 5 interleaved microbatches.

## Immediate Next Task
Implement, verify (`CUDA_CACHE_DISABLE=1 cargo test --release --workspace -- --test-threads=1`, `sm_52`+`sm_61` JIT, OOB canaries, 0 spills, `clippy -D warnings`), and benchmark **Phase 7a — SIMT FlashAttention, Fused 4-Bit AdamW & End-to-End 100M 4-Bit Transformer Benchmark**:
1. Roofline-first SIMT **FlashAttention Forward & Backward** (`crates/xla-codegen/src/flash_attention.rs`) tiled strictly inside `<=48 KB` SMEM with online softmax (`m`, `l` / `L`), causal block skip, fused in-register **RoPE**, and verified `O(N)` VRAM scaling (`D=64, 128`, MHA & GQA, odd `N`).
2. Single-pass fused **`AdamW`** (FP32 params) + **`Q4StochasticUpdate`** (`crates/xla-codegen/src/optimizer.rs`) updating 4-bit nibbles & per-group scales in-place via hardware-fast xorshift PRNG stochastic rounding with zero full-precision weight materialization in VRAM.
3. End-to-end **~100M-parameter 4-bit Transformer** training benchmark (`xla-bench --filter phase7`: tokens/sec, peak VRAM << 8 GB, O(N) FlashAttention VRAM scaling, and decreasing multi-step loss curve), then rotate cleanly to **Phase 7b** (full-stack optimization loop).
