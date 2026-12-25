STATUS: IN_PROGRESS

## Current State
- **Phase:** Phase 7b — Full-Stack Iterative Optimization Loop (`xla-codegen`, `xla-bench`) -> `STATUS: COMPLETE` + `.agent/FINAL_REPORT.md`
- **Active Git SHA:** 412a1d9 (Phase 7b Iter 4) (`OPT-29`, Tier 3)
- **Progress:** Iter 4/8 COMPLETE & ACCEPTED (`tier2=2`, `tier3=2`, `no_improve_streak=0`). Both Tier 2 (`>=2`) and Tier 3 (`>=2`) requirements are now MET!
- **Hardware:** NVIDIA GeForce GTX 1080 (`sm_61`, 8192 MiB VRAM, 8.87 TFLOPS FP32 base / ~10.3 boost, 320 GB/s GDDR5X peak / ~238 P2 or ~255 P0 sustained STREAM, 20 SMs, 96 KB SMEM/SM, 48 KB/block, 64K regs/SM).

## Verified Metrics (0 Spills, `sm_61` + `sm_52`, `clippy -D warnings` CLEAN)
- **Phase 3–6 (CLOSED):** FP32 GEMM `8.68 TF` (97.7%), Q4 GEMM `8.29 TF` (93.5%), M=1 decode `95–99.2%` STREAM, Fusion `98–103%` P2, Optimizer `227–236 GB/s` (95–99.3% P2).
- **Phase 7b Iter 4 (`OPT-29`, Residual+RMSNorm Fusion + AutoBudget Selective Ckpt):**
  - **Standalone FA2:** Fwd `D64 N=4096` **5.72 TF (64.4%, +45.9%)**, `D128 N=2048` **5.00 TF (56.4%, +70.1%)**; Bwd `D64 N=4096` **4.51 TF (50.8%, 1.59x)**, `D128 N=2048` **3.82 TF (43.1%, 2.22x)**.
  - **Optimizers:** `AdamWF32` **237.4 GB/s (99.7% P2)**, `AdamWQ4_g32` **227.5 GB/s (95.6% P2)**.
  - `134M_B4_N512_full`: **8,527.9 tok/s** (`240.15 ms`, **+3.4%**, **+10.5% vs Phase 7a**, `5.89 TF = 66.3%`), `3,187.2 MiB` (`norms_swi` `18.8->12.7ms`).
  - `134M_B4_N512_ckpt`: **6,969.9 tok/s** (`293.83 ms`, **+1.8%**), `2,168.0 MiB`, loss `10.3834 -> 2.3985`.
  - `134M_B8_N512_ckpt`: **7,325.9 tok/s** (`559.11 ms`, **+2.5%**), `2,486.0 MiB`.
  - `134M_B4_N1024_ckpt`: **6,853.7 tok/s** (`597.63 ms`, **+1.4%**, **+10.1% vs Phase 7a**), `2,486.0 MiB`.
  - `134M_B8_N512_auto`: **8,882.5 tok/s** (`461.13 ms`, **6.13 TF = 69.1% peak**), `4,680.7 MiB` (`57.1%` 8GB vs `6,910` FP32).
  - `134M_B4_N1024_auto`: **8,359.7 tok/s** (`489.97 ms`, **6.05 TF = 68.2% peak**), `4,680.7 MiB` (`57.1%` 8GB vs `8,062` FP32).

## Immediate Next Task
Execute **Phase 7b Iteration 5** (before hitting the 5-iter thread rotation cap): investigate the exact remaining ~15–20% gap in `bwd_dx` / `bwd_dw` / `fwd_gemm` & `lm_head_ce` (and `CheapRemat` / VRAM-optimal `B12`/`B16` batch scaling or `bwd_dw` / `lm_head` Q4 vs FP32 dispatch!) via `Algo-Research-SubAgent`, then implement the highest-ROI Tier 2/3 win for Iter 5!
