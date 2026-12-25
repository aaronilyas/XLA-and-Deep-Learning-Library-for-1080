STATUS: IN_PROGRESS

## Current State
- **Phase:** Phase 7b — Full-Stack Iterative Optimization Loop (`xla-codegen`, `xla-bench`) -> `STATUS: COMPLETE` + `.agent/FINAL_REPORT.md`
- **Active Git SHA:** 484f76f (Phase 7b Iter 2) (`OPT-27`, Tier 2)
- **Progress:** Iter 2/8 COMPLETE & ACCEPTED (`tier2=1`, `tier3=1`, `no_improve_streak=0`).
- **Hardware:** NVIDIA GeForce GTX 1080 (`sm_61`, 8192 MiB VRAM, 8.87 TFLOPS FP32 base / ~10.3 boost, 320 GB/s GDDR5X peak / ~238 P2 or ~255 P0 sustained STREAM, 20 SMs, 96 KB SMEM/SM, 48 KB/block, 64K regs/SM).

## Verified Metrics (0 Spills, `sm_61` + `sm_52`, `clippy -D warnings` CLEAN)
- **Phase 3–6 (CLOSED):** FP32 GEMM `8.68 TF` (97.7%), Q4 GEMM `8.29 TF` (93.5%), M=1 decode `95–99.2%` STREAM, Fusion `98–103%` P2, Optimizer `227–236 GB/s` (95–99.3% P2).
- **Phase 7b Iter 2 (`OPT-27`, SIMT FA2 Fwd Overhaul):**
  - **Standalone FA2 Fwd:** `D64 N=4096` **5.72 TF (64.4% peak, +45.9%)**, `D64 N=1024` **4.48 TF (+40.0%)**, `D128 N=2048` **5.00 TF (56.4% peak, +70.1%)**, `D128 N=1024` **4.60 TF (+62.5%)**.
  - `134M_B4_N512_full`: **8,076.6 tok/s** (`253.57 ms`, `+0.77%`, **5.57 TF = 62.8% peak**), `2,820.0 MiB` (`fwd_attn` `6.6->5.3ms`).
  - `134M_B4_N512_ckpt`: **6,768.1 tok/s** (`302.60 ms`, `+0.86%`), `2,136.8 MiB`, loss `10.3834 -> 2.3986`.
  - `134M_B8_N512_ckpt`: **7,033.9 tok/s** (`582.32 ms`, `+0.47%`), `2,361.0 MiB`.
  - `134M_B4_N1024_ckpt`: **6,454.0 tok/s** (`634.64 ms`, **+1.04%**), `2,361.0 MiB` (`fwd_attn` `46.8->33.8ms`).
  - Breakdown (`B4_N1024_ckpt` 634.6ms): `fwd_gemm` 179.5ms, `bwd_dx` 128.3ms, `bwd_dw` 121.8ms, `bwd_attn` **82.6ms (13%)**, `norms_swi` 39.7ms, `lm_head_ce` 35.8ms, `fwd_attn` 33.8ms, `optimizer` 13.2ms.

## Immediate Next Task
Execute **Phase 7b Iteration 3 (Tier 2 — SIMT FlashAttention-2 Backward Overhaul)** in `flash_attention.rs` (currently `bwd_attn` is 82.6ms / 13% on `B4_N1024_ckpt` and 22.8ms / 9% on `B4_N512_full`, running at only 1.63–2.83 TF vs 5.00–5.72 TF Fwd — a 2–3x speedup cuts ~40–50ms off `B4_N1024_ckpt` and ~11–13ms off `B4_N512_full`!), followed by Iter 4 (Fused Residual+RMSNorm + Selective Budget-Aware Checkpointing).
