# Handoff: Phase 3 Optimization Loop (15 Iterations Complete -> Continue Iter 16+)

## 1. Current Phase & Git SHA
- **Phase:** Phase 3 (`gemm_f32` & `gemm_q4_f32`) — **Section 4 Optimization Loop IN PROGRESS**.
- **Active Git SHA:** `b2869f4` (14 accepted `[OPT-01]`..`[OPT-10]`, `[OPT-12]`..`[OPT-15]`; 1 rejected `[OPT-11]`; `.agent/*` state commit follows immediately).
- **Thread Rotation Trigger:** 5 optimization iterations completed in this thread (`[OPT-11]`..`[OPT-15]`, per `MASTER_PROMPT.md` Section 2.D).
- **Do NOT advance to Phase 4 yet** until Section 4 plateau criteria are satisfied: (1) `no_improve_streak >= 10` consecutive failed verified attempts, (2) including `>= 3` distinct Tier 2 (algorithmic) and `>= 2` distinct Tier 3 (architectural) refactors, AND (3) `Profile-SubAgent` confirms `>= 85%` hardware roofline or documents exact physical walls.

## 2. Environment & Toolchain Facts (Do Not Re-Probe)
- **GPU:** GTX 1080 (`sm_61`, 8192 MiB VRAM, 20 SMs, 8.87 TFLOPS FP32 base / ~10.3 boost, 320 GB/s GDDR5X peak / ~255–260 GB/s sustained STREAM, 96 KB SMEM/SM, 48 KB/block, 64K regs/SM, 24 KB L1/Tex/SM, 2 MB L2).
- **CUDA/Rust:** Driver 580.196.11 (CUDA Driver API 13.0, `/usr/lib/libcuda.so.1`; NO nvcc/ptxas/cuBLAS/PyTorch). Rust 1.99.1. PTX `.version 7.8`, `.target sm_61` / `sm_52`.
- **Workspace Status:** `66/66` tests PASS, `0` OOB VRAM canary corruptions (380+ core + Split-DP/Tail-SK/Stream-K/Decode/LargeBk32 checks), `152/152`+ `sm_52` PTX JIT variants PASS, `clippy --workspace --all-targets -- -D warnings` CLEAN, **0 spills / 0 stack** across ALL kernels & epilogues.

## 3. Best Verified Metrics vs Roofline & Baseline (`c4a67ac`)
| Kernel / Shape | Baseline (`c4a67ac`) | Current Best (`b2869f4`) | Gain | % Roofline |
|---|---|---|---|---|
| `gemm_f32` NN/NT `4096^3` | 7.82 / 4.70 TF | **8.66 / 8.55 TF** (128r, 25% occ) | +11% / **+82%** | **97.7 / 96.4% base** |
| `gemm_f32` NN/NT `512x4096^2` | 7.05 / 5.16 TF | **8.65 / 8.55 TF** (Stream-K) | +23% / **+66%** | **97.5 / 96.4% base** |
| `gemm_f32` NN/NT `2048^2x5504` | 7.60 / 4.98 TF | **8.41 / 8.32 TF** (2-Launch Split-DP+Tail-SK) | +11% / **+67%** | **94.8 / 93.7% base** |
| `gemm_f32` NN/NT `128x4096x11008` | 6.48 / 2.54 TF | **8.60 / 7.37 TF** (Stream-K / 3-stage `Bs`) | +33% / **+189%** | **97.0 / 83.1% base** |
| `gemm_f32` NN/NT `16x4096^2` | 106 / 84 GB/s | **245.5 / 239.6 GB/s** (`Skinny16`) | 2.31x / 2.85x | **~95 / ~92% sust BW** |
| `gemm_q4` NT/NN g32 `4096^3` | 3.79 / 5.50 TF | **8.29 / 8.10 TF** (118/117r, 25% occ) | **2.19x / 1.47x** | **93.5 / 91.3% base** |
| `gemm_q4` NT/NN g32 `512x4096^2` | 3.57 / 4.54 TF | **8.27 / 8.13 TF** (Stream-K) | **2.32x / 1.79x** | **93.3 / 91.6% base** |
| `gemm_q4` NT/NN g32 `128x4096^2` | 3.08 / 4.37 TF | **7.86 / 7.74 TF** (Stream-K) | **2.55x / 1.77x** | **88.6 / 87.2% base** |
| `gemm_q4` NT/NN `32x4096^2` | 0.79 / 1.12 TF | **5.69(g32)-6.07(g128) / 6.66 TF** (25% occ) | **7.7x / 5.9x** | **64-68 / 75.1% base** |
| `gemm_q4` NT/NN `8x4096^2` | 0.20 / 0.28 TF | **4.18(g32)-4.22(g128) / 4.03-4.12 TF** | **21x / 14.7x** | **46-48% TF / 65% sust BW** |
| `gemm_q4` NT/NN `1x4096^2` | 7.8 / 11.0 GB/s | **235 / 222 GB/s** (`Gemv` 40/64r) | **30x / 20x** | **~91 / ~86% sust BW** |
| `gemm_q4` NT/NN `1x4096x11008` | 7.8 / 11.0 GB/s | **230 / 236 GB/s** | **29.6x / 21.6x** | **~89 / ~91% sust BW** |

## 4. Optimization Loop State & Exhausted/Ruled-Out Families (Do Not Repeat)
- **`no_improve_streak`:** `0` (`14/15` accepted: `[OPT-01]`..`[OPT-10]`, `[OPT-12]`..`[OPT-15]`; `1` rejected: `[OPT-11]`).
- **Completed / Shipped:**
  - `[OPT-01]`..`[OPT-10]`: Coalesced `BK=16/32`, L2 snake swizzle, `4x2` warp tiling, zero-shift `lop3` (`0xEA`) magic-float coop dequant, multi-tier small-M dispatch, unified Split-K, Hybrid DP + Persistent Stream-K, `SplitStageBk32`, Q4 Skinny NN 4-warp Split-K-in-CTA.
  - `[OPT-12]` (Tier 3): `gemm_f32` 3-stage `Bs` ring-buffer `SplitStageBk32` (`42.3 KB`) + `Large` `k=14/15` `STS` overlap (`4096^3` NN `8.66` / NT `8.55 TF`, `512x4096^2` NT `8.55 TF +5.3%`).
  - `[OPT-13]` (Tier 2/3): Q4 `GemvBatch` (`M=2..8`) `BN=32` NT (`72r/43.8%`) + zero-SHFL `BN=256` `As`-bcast NN (`96r/31.2%`) + Persistent Stream-K.
  - `[OPT-14]` (Tier 3): L1/Tex-safe 8-warp `32x128x32` Q4 `Skinny NT` 4-way Split-K-in-CTA + 40-CTA Stream-K (`119r/43.1KB/25%`, `256` strided cols/SM `<=24KB` L1/Tex; `g128 -> 6.07 TF`).
  - `[OPT-15]` (Tier 3): Q4 `GemvBatch` NT `C_t=4` zero-extra-reg `W(next)+S(next)` (`4.18–4.22 TF`) + NN dbl-buf `Ss[2][64][8]` + 4-const `lop3` (`4.03–4.12 TF`, `g32 +11.9%`) + `gemm_f32` NT 2-Launch Split-DP + Tail-Lockstep-SK (`2048^2x5504 NT -> 8.32 TF`).
- **Empirically Ruled Out (DO NOT REPEAT):**
  - `a_sum` bias-hoist (`4.2e-5` cancellation); F32 `64x64`; 0-SMEM `M=1` NT (209.8 GB/s Tex tag serialization); Split-K on `<50us` kernels; 1-warp single-buf `32x64x16` Q4 Skinny; `32x256` NT single-buf & 4-CTA/SM 4-warp `32x128` Q4 Skinny NT (`[OPT-11]`, 512 cols/SM > 24KB L1/Tex); persistent Stream-K on `2048^2x5504 NT` (`-7.7%` L2 drift); TLB `G=2` grouping on `128x4096x11008 NT` (`-5.6%`); `Q4 Large` Split-Stage `BK=32` + runtime `setp.eq` swizzle (`-3.3..-7.6%`) & `k=14` A-STS (`-1.6%` LSU contention); `GemvBatch` NT `C_t=2` (hits Pascal 4-cyc/warp `LDS.128` floor) & `140`-CTA SK on single-wave `8x4096^2` (`-5..6%` vs 128-CTA DP); rewriting `128x4096x11008 NT` (`7.37 TF` physical 1-M-tile wall).

## 5. Concrete Next Action (Start Immediately at Iter 16)
Define the 4 subagents (`Codegen-SubAgent`, `Verify-SubAgent`, `Profile-SubAgent`, `Algo-Research-SubAgent`) and execute **Iter 16+**:
1. **Almost every kernel is now at 88–97.7% of FP32 base peak or ~90–95% of sustained GDDR5X BW.** Evaluate the last few genuinely distinct Tier 2/3 algorithmic candidates (consult `Algo-Research-SubAgent` first):
   - **Q4 `M=8` (`4.03–4.22 TF`, 161–168 GB/s)**: e.g., `Q4` planar/bit-interleaved weight layout (`u32` low/high nibble planes or `prmt`/`lop3` 2x-density unpack), or register-tiled `16x128` / `8x64` / warp-specialized dequant-compute split.
   - **Q4 `M=1` NN `1x4096^2` (`222 GB/s` vs NT `235 GB/s`)** & **Q4 `M=32` NT `g32` (`5.65 TF` vs `g128 6.07 TF` & NN `6.66 TF`)**: e.g., `g32` scale-vectorization/eliminating 2-step reduction overhead or `M=1` NN `Ss` streaming cache / occupancy lift.
   - **Tier 3 Architectural Probes** (needed to satisfy Section 4's plateau criteria if gains stop clearing `>= 1.0%`): e.g., persistent workspace Stream-K supporting all 8 epilogues natively, warp-specialized producer/consumer DMA+FMA split on `Large`/`Skinny`, or planar Q4 memory layout (`Q4Block` planar storage format if it unlocks `>= 1%` across `M=1..4096`).
2. **Exit Phase 3 Cleanly Once Plateau Criteria Are Met:** As soon as `no_improve_streak >= 10` consecutive verified attempts fail to clear `>= 1.0%` (with `>= 3` distinct Tier 2 + `>= 2` distinct Tier 3 refactors logged in `EXPERIMENTS.md` AND `Profile-SubAgent` confirming hardware roofline walls), exit Phase 3 and immediately begin **Phase 4 — Graph Fusion & Warp-Shuffle Reductions (`xla-codegen`)**!
