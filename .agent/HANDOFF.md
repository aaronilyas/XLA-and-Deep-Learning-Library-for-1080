# Handoff: Phase 3 Optimization Loop (10 Iterations Accepted -> Continue Iter 11+)

## 1. Current Phase & Git SHA
- **Phase:** Phase 3 (`gemm_f32` & `gemm_q4_f32`) — **Section 4 Optimization Loop IN PROGRESS**.
- **Active Git SHA:** `358d27f` (10/10 iterations accepted & verified; `.agent/*` state commit follows immediately).
- **Thread Rotation Trigger:** 5 optimization iterations completed in this thread (`[OPT-06]`..`[OPT-10]`, per `MASTER_PROMPT.md` Section 2.D).
- **Do NOT advance to Phase 4 yet** until Section 4 plateau criteria are satisfied (`no_improve_streak >= 10` consecutive failed attempts including `>= 3` distinct Tier 2 + `>= 2` distinct Tier 3 refactors AND `Profile-SubAgent` confirms `>= 85%` roofline or documents the exact physical wall).

## 2. Environment & Toolchain Facts (Do Not Re-Probe)
- **GPU:** GTX 1080 (`sm_61`, 8192 MiB VRAM, 20 SMs, 8.87 TFLOPS FP32 base / ~10.3 boost, 320 GB/s GDDR5X peak / ~255–260 GB/s sustained STREAM, 96 KB SMEM/SM, 48 KB/block, 64K regs/SM).
- **CUDA/Rust:** Driver 580.196.11 (CUDA Driver API 13.0, `/usr/lib/libcuda.so.1`; NO nvcc/ptxas/cuBLAS/PyTorch). Rust 1.99.1. PTX `.version 7.8`, `.target sm_61` / `sm_52`.
- **Workspace Status:** `64/64` tests PASS, `0` OOB VRAM canary corruptions across 600+ launches, all `sm_52` PTX JIT modules PASS (152 core + Split-K + Stream-K + ZeroSplits), `clippy --workspace --all-targets -- -D warnings` clean, **0 spills / 0 stack** across ALL kernels & epilogues.

## 3. Best Verified Metrics vs Roofline & Baseline (`c4a67ac`)
| Kernel / Shape | Baseline (`c4a67ac`) | Current Best (`358d27f`) | Gain | % Roofline |
|---|---|---|---|---|
| `gemm_f32` NN `4096^3` | 7.82 TF | **8.50–8.52 TF** (128r, 25% occ) | +9% | **96.0% base** |
| `gemm_f32` NT `4096^3` | 4.70 TF | **8.31–8.42 TF** (128r, 25% occ) | +79% | **94.9% base** |
| `gemm_f32` NN/NT `512x4096^2` | 7.05 / 5.16 TF | **8.44 / 8.14 TF** (Stream-K) | +20% / +58% | **95.1 / 91.7%** |
| `gemm_f32` NN/NT `128x4096x11008` | 6.48 / 2.54 TF | **8.44 / 7.35 TF** (Stream-K / `SplitStageBk32`) | +30% / **+189%** | **95.2 / 82.9%** |
| `gemm_f32` NN/NT `16x4096^2` | 106 / 84 GB/s | **245.5 / 239.6 GB/s** (`Skinny16`) | 2.31x / 2.85x | **76.7 / 74.9% (~94% sust)** |
| `gemm_q4` NT/NN g32 `4096^3` | 3.79 / 5.50 TF | **8.23–8.28 / 8.05–8.07 TF** (118/117r) | **2.19x / 1.47x** | **93.4 / 91.0% base** |
| `gemm_q4` NT/NN g32 `512x4096^2` | 3.57 / 4.54 TF | **8.27 / 8.12 TF** (Stream-K) | **2.32x / 1.79x** | **93.3 / 91.5% base** |
| `gemm_q4` NT/NN g32 `128x4096^2` | 3.08 / 4.37 TF | **7.76–7.82 / 7.74 TF** (Stream-K) | **2.54x / 1.77x** | **88.1 / 87.2% base** |
| `gemm_q4` NT/NN g32 `32x4096^2` | 0.79 / 1.12 TF | **5.63 (g128 5.98) / 6.61 (g128 6.64) TF** | **7.1x / 5.9x** | **63–67 / 75% base** |
| `gemm_q4` NT/NN g32 `8x4096^2` | 0.20 / 0.28 TF | **3.76 (g128 3.96) / 3.76 (g128 3.86) TF** | **18.9x / 13.4x** | **42–45% TF / 47% BW** |
| `gemm_q4` NT/NN `1x4096^2` | 7.8 / 11.0 GB/s | **233–235 / 222 GB/s** (`Gemv` 40/64r) | **30x / 20x** | **73.5 / 69.5% (~90% sust)** |
| `gemm_q4` NT/NN `1x4096x11008` | 7.8 / 11.0 GB/s | **230 / 236 GB/s** | **29.6x / 21.6x** | **72.0 / 73.8% (~91% sust)** |

## 4. Optimization Loop State & Completed/Exhausted Families
- **`no_improve_streak`:** `0` (`10/10` accepted: `[OPT-01]`..`[OPT-10]`).
- **Completed (do not repeat):**
  - `[OPT-01]`..`[OPT-02]` (Tier 1): `BK=16/32` coalesced loads, 2D L2 snake swizzle, `4x2` warp tiling, `<=128r`/`<=118r` (25% occ), dbl-buf frags, rolled-by-2 loop.
  - `[OPT-03]` (Tier 2): Cooperative zero-shift `lop3.b32` (`0xEA`) magic-float dequant-to-SMEM (0 `cvt`; `a_sum` bias-hoist rejected for `4.2e-5` cancellation).
  - `[OPT-04]`..`[OPT-05]` (Tier 2): Multi-tier small-M dispatch (`Gemv`, `GemvBatch`, `Skinny`, `Skinny16`, `Skinny32`, `LargeBk32`; `64x64` F32 rejected) + `rcp.approx.f32` SiLU fix.
  - `[OPT-06]` (Tier 2): Q4 `M=1..8` overhaul (NT `BN=32` `v2.u32`, NN reg-only `shfl`+Split-K, `cuMemsetD32Async`; 0-SMEM `M=1` NT rejected: 209.8 GB/s Tex tag serialization).
  - `[OPT-07]` (Tier 2): Unified Split-K (`splitk.rs`, atomic fast-path + 2-pass workspace for all 8 epilogues; `Skinny16` & `GEMV1_NN` `sk>1` rejected on <50us kernels).
  - `[OPT-08]` (Tier 2/3): Q4 `M=2..8` MLP/LDS overhaul (`%fa0..7` dbl-buf, 4-row K-unrolled NN) + 2-warp `32x128x16` `8x8` Skinny (1-warp `32x64x16` single-buf rejected: L2 thrashing).
  - `[OPT-09]` (Tier 3 #1): Hybrid DP + Persistent Stream-K (`40` CTAs, `+64 B` SMEM outer-state spill, `StreamKZeroSplitsKernel`).
  - `[OPT-10]` (Tier 3 #2): `SplitStageBk32` double-buf Stream-K (`128B/row` B + half-pingpong `fragA[8]`) + Q4 Skinny NN 4-warp **Split-K-in-CTA** (`1Mx2Nx2K`, 25% occ, `80`-CTA Stream-K; `32x256` single-buf ruled out on Pascal NT for 24KB L1/Tex thrashing).

## 5. Concrete Next Action (Start Immediately at Iter 11)
Define the 4 subagents (`Codegen-SubAgent`, `Verify-SubAgent`, `Profile-SubAgent`, `Algo-Research-SubAgent`) and execute **Iter 11**:
1. **Top Remaining Targets** (every `M>=128` F32 NN & Q4 shape is already at **87–96% base peak**, and `M=1`/`M=16` are at **~90–94% sustained GDDR5X BW**):
   - **Target 1 (Biggest Gap): Q4 `M=8` (`3.62–3.96 TF`, ~45% ridge roofline) + Q4 NT `M=32` (`5.60–5.98 TF`, 12.5% occ)**:
     - Evaluate porting 4-warp **Split-K-in-CTA** (`1Mx2Nx2K`, 25% occ, `80`-CTA Stream-K) cleanly to **Q4 NT `32x4096^2`** (matching NN's jump to `6.61–6.64 TF` -> +0.8–1.0 TF!).
     - Consult `Algo-Research-SubAgent` for a fundamentally faster **Q4 `M=8`** algorithm (breaking the ~150 GB/s / 3.9 TF wall toward `200+ GB/s` / `5.0+ TF` — e.g., cooperative `8x128x32`/`16x128x32` or planar/warp-cooperative dequant with fewer barriers & higher DRAM MLP).
   - **Target 2: `gemm_f32 NT` `128x4096x11008` (`7.35 TF`, 82.9%) & `2048^2x5504` (`7.65 TF`, 86.2%)**:
     - Test enabling Stream-K for `NT total_tiles <= 256` (`2048^2x5504`) and trimming `SplitStageBk32` barrier/half-pingpong overhead to push `128x4096x11008 NT` toward `7.8–8.1 TF`.
2. **Plateau Discipline:** Once all remaining targets hit diminishing returns (`< 1%` gain), systematically evaluate & log distinct Tier 2 (e.g., bit-interleaved/planar Q4 packing, `4096^3` `st.shared`/serpentine polish) and Tier 3 (e.g., persistent workspace Stream-K for all epilogues, cross-tile warp specialization) hypotheses until Section 4's exact plateau stopping criteria are met (`no_improve_streak >= 10` including >= 3 Tier 2 + >= 2 Tier 3 attempts + `Profile-SubAgent` roofline wall confirmation), then transition cleanly to **Phase 4 (Graph Fusion & Warp-Shuffle Reductions)**.
