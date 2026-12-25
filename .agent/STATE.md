STATUS: HANDOFF_REQUIRED

## Current State
- **Phase:** Phase 7a — SIMT FlashAttention, Fused 4-Bit AdamW & End-to-End 134M 4-Bit Transformer Benchmark — **COMPLETE & VERIFIED (`b939061`)** -> Rotating cleanly to **Phase 7b — Full-Stack Iterative Optimization Loop (`xla-codegen`, `xla-bench`) -> `STATUS: COMPLETE` + `.agent/FINAL_REPORT.md`**
- **Active Git SHA:** `b939061` (Phase 7a complete, plus `.agent/*` handoff commit)
- **Hardware:** NVIDIA GeForce GTX 1080 (`sm_61`, 8192 MiB VRAM, 8.87 TFLOPS FP32 base / ~10.3 boost, 320 GB/s GDDR5X peak / ~238 GB/s P2 or ~255 GB/s P0 sustained STREAM, 20 SMs, 96 KB SMEM/SM, 48 KB/block, 64K regs/SM). Driver 580.196.11 (NO nvcc/ptxas/cuBLAS/PyTorch). Rust 1.99.1.
- **no_improve_streak:** 0 (Phase 7b starts at Iter 1 / hard cap 8 iters; stopping requires `no_improve_streak >= 3` OR 8 iters, AND `>= 2` Tier 2 + `>= 2` Tier 3 optimizations, AND verified roofline + 100% `Verify-SubAgent` gates).

## Verified Metrics (130/130 Cold-JIT `--release` Tests PASS, 0 Spills, `sm_61` + `sm_52` JIT PASS, `clippy -D warnings` CLEAN)
- **Phase 3 GEMM (CLOSED at `8a91932`/`578e70c`):** `gemm_f32` `4096^3` NN **8.68 TF** (97.7%) / NT **8.63 TF** (96.4%); `gemm_q4_f32` `4096^3` NT g32 **8.29 TF** (93.5%) / NN **8.10 TF** (91.3%), `M=1` decode **95–99.2% STREAM**.
- **Phase 4–6:** Fusion **98–103% P2 STREAM**; Autograd **6.87–6.90 TF** (77.8% peak, 13.66x QLoRA dW); Static Planner O(1) **11–18.5 MiB** transient & **-43%..-54%** VRAM.
- **Phase 7a (`b939061`, `xla-bench --filter phase7 --warmup 3 --iters 10`):**
  - **Fused Optimizers (16M, 100% occ, 0 spills):** `AdamWF32` **236.2 GB/s (99.3% P2)**; `AdamWQ4Stochastic` `g32/g64/g128` **226.9 / 227.5 / 234.4 GB/s (95.3–98.5% P2)**; `|bias|/s <= 6.8e-4`.
  - **FlashAttention (causal+RoPE, 0 spills, `<=44.3 KB` SMEM):** `D64 B4_H12 N=4096` **1.50 vs 3072 MiB (2048x O(N) VRAM)**, fwd `3.85 TF` (43.4%) / bwd `2.57 TF` (29.0%); `D128 B4_H8 N=2048` fwd `2.86 TF` / bwd `1.69 TF`.
  - **134.1M 4-Bit Transformer (`12L, D=768, H=2048, 12Hx64D, V=32k, Q4 g32`):**
    - `134M_B4_N512_full`: **7,716.9 tok/s** (`265.39 ms`, **5.33 TF = 60.0% peak**), **2,820.0 MiB** (`34.4%` 8GB vs `4,478 MiB` FP32).
    - `134M_B4_N512_ckpt`: **6,474.8 tok/s** (`316.30 ms`), **2,136.8 MiB** (`26.1%` 8GB), 10-step loss **`10.3834 -> 2.3997`**.
    - `134M_B8_N512_ckpt`: **6,844.5 tok/s** (`598.43 ms`, `4.72 TF`), **2,361.0 MiB** (`28.8%` 8GB vs `6,910 MiB` FP32).
    - `134M_B4_N1024_ckpt`: **6,223.5 tok/s** (`658.15 ms`, `4.50 TF`), **2,361.0 MiB** (`28.8%` 8GB vs `8,062 MiB` FP32 = **3.41x**).

## Immediate Next Task
Execute **Phase 7b — Full-Stack Iterative Optimization Loop** (`MASTER_PROMPT.md` Section 4) on `flash_attention.rs` and `transformer.rs` (NEVER touch `gemm_f32.rs` or `gemm_q4_f32.rs`) targeting **>= 85% roofline / max tokens/sec under 8 GB VRAM**, then write `.agent/FINAL_REPORT.md` and set `STATUS: COMPLETE`.
