# Handoff: Phase 3 Optimization Loop (25 Iterations Complete -> Continue Iter 26+)

## 1. Current Phase & Git SHA
- **Phase:** Phase 3 (`gemm_f32` & `gemm_q4_f32`) — **Section 4 Optimization Loop IN PROGRESS**.
- **Active Git SHA:** `8a91932` (`19` accepted `[OPT-01]`..`[OPT-10]`, `[OPT-12]`..`[OPT-18]`, `[OPT-21]`, `[OPT-25]`; `6` rejected `[OPT-11]`, `[OPT-19]`, `[OPT-20]`, `[OPT-22]`, `[OPT-23]`, `[OPT-24]`; `.agent/*` handoff commit follows immediately).
- **Thread Rotation Trigger:** 5 optimization iterations completed in this thread (`[OPT-21]`..`[OPT-25]`, per `MASTER_PROMPT.md` Section 2.D).
- **Do NOT advance to Phase 4 yet** until Section 4 plateau criteria are satisfied: (1) `no_improve_streak >= 10` consecutive failed verified attempts, (2) including `>= 3` distinct Tier 2 (algorithmic) and `>= 2` distinct Tier 3 (architectural) refactors within the streak, AND (3) `Profile-SubAgent` confirms `>= 85%` hardware roofline or documents exact physical walls.

## 2. Environment & Toolchain Facts (Do Not Re-Probe)
- **GPU:** GTX 1080 (`sm_61`, 8192 MiB VRAM, 20 SMs, 8.87 TFLOPS FP32 base / ~10.3 boost, 320 GB/s GDDR5X peak / ~255 GB/s P0 or ~238 GB/s P2 sustained STREAM, 96 KB SMEM/SM, 48 KB/block, 64K regs/SM, 24 KB L1/Tex/SM, 8 KB L1 I-cache, 2 MB L2). Note: live CUDA locks Pascal memory to P2 (4513 MHz) and desktop compositor uses ~259 MiB (~5% DRAM BW), so **ALWAYS use same-run clock-normalized ratios against an untouched reference kernel** (`f32 4096^3 NN`, `q4 4096^3 NT g32`, or `Gemv1 NN`) with `--warmup 200 --iters 500` FWD/REV passes!
- **CUDA/Rust:** Driver 580.196.11 (CUDA Driver API 13.0, `/usr/lib/libcuda.so.1`; NO nvcc/ptxas/cuBLAS/PyTorch). Rust 1.99.1. PTX `.version 7.8`, `.target sm_61` / `sm_52`.
- **Workspace Status:** `66/66` cold-JIT (`CUDA_CACHE_DISABLE=1`) tests PASS, `0` OOB VRAM canary corruptions (`380+18` + Split-K/Stream-K/decode), `152/152` `sm_52` PTX JIT variants PASS, `clippy --workspace --all-targets -- -D warnings` CLEAN, **0 spills / 0 stack** across ALL kernels & epilogues.

## 3. Best Verified Metrics vs Roofline & Baseline (`c4a67ac`)
| Kernel / Shape | Baseline (`c4a67ac`) | Current Best (`8a91932`) | Gain | % Roofline / Wall |
|---|---|---|---|---|
| `gemm_f32` NN/NT `4096^3` | 7.82 / 4.70 TF | **8.68 / 8.63 TF** (`128r`, 25% occ) | +11% / **+82%** | **97.7 / 96.4% base** |
| `gemm_f32` NN/NT `512x4096^2` | 7.05 / 5.16 TF | **8.65 / 8.55 TF** (Stream-K) | +23% / **+66%** | **97.5 / 96.4% base** |
| `gemm_f32` NN/NT `2048^2x5504` | 7.60 / 4.98 TF | **8.41 / 8.32 TF** (2-Launch Split-DP+Tail-SK) | +11% / **+67%** | **94.8 / 93.7% base** |
| `gemm_f32` NN/NT `128x4096x11008` | 6.48 / 2.54 TF | **8.60 / 7.37 TF** (SK / 3-stage `Bs`) | +33% / **+189%** | **97.0 / 83.1%** (TLB wall) |
| `gemm_f32` NN/NT `16x4096^2` | 106 / 84 GB/s | **245.5 / 239.6 GB/s** (`Skinny16`) | 2.31x / 2.85x | **~95 / ~92% sust BW** |
| `gemm_q4` NT/NN g32 `4096^3` | 3.79 / 5.50 TF | **8.29 / 8.10 TF** (`118/117r`, 25% occ) | **2.19x / 1.47x** | **93.5 / 91.3%** (~96-98% Q4 wall) |
| `gemm_q4` NT/NN g32 `512x4096^2` | 3.57 / 4.54 TF | **8.27 / 8.13 TF** (Stream-K) | **2.32x / 1.79x** | **93.3 / 91.6% base** |
| `gemm_q4` NT/NN g32 `128x4096^2` | 3.08 / 4.37 TF | **7.86 / 7.74 TF** (Stream-K) | **2.55x / 1.77x** | **88.6 / 87.2% base** |
| `gemm_q4` NT/NN `64x4096^2` | — | **0.796–0.814x / 0.868–0.874x** ref (`~6.6–7.2 TF`) | **+1.1% NN g32** | ~75–81% base |
| `gemm_q4` NT/NN `32x4096^2` | 0.79 / 1.12 TF | **0.729–0.764x / 0.824–0.834x** ref (`~6.0–6.9 TF`) | **+1.6–2.8% (`[OPT-21]`)** | ~68–78% base |
| `gemm_q4` NT/NN `8x4096^2` | 0.20 / 0.28 TF | **4.18–4.22 / 4.03–4.38 TF** | **21x / 15.6x** | **91–95% Pascal SP wall** |
| `gemm_q4` NT/NN `1x4096^2` | 7.8 / 11.0 GB/s | **NT `1.023/1.017x` NN** (`+6.3%` g128 `[OPT-25]`) | **30x / 22x** | **~95–98% sust BW** |
| `gemm_q4` NT/NN `1x4096x11008` | 7.8 / 11.0 GB/s | **NT `0.979/0.974x` NN** (`+1.4–2.7%` `[OPT-25]`) | **30x / 23x** | **~96–99.2% sust BW** |

## 4. Optimization Loop State & Exhausted/Ruled-Out Families (Do Not Repeat)
- **`no_improve_streak`:** `0` (reset by accepted `[OPT-25]`).
- **Shipped in Iter 21–25:**
  - `[OPT-21]` (Tier 2/3): Full-CTA reduce-scatter epilogues on Q4 `Skinny` NN (`128t`, `117/119r`, `21.5KB`) & NT (`256t`, `125/121r`, `43.1KB`) -> `32x4096^2` NT `+1.55%/+2.83%`, NN g32 `+2.49%`; `64x4096^2` NN g32 `+1.09%`.
  - `[OPT-25]` (Tier 2): Q4 `Gemv1 NT` 3-stage zero-`mov` async weight ring (`cs.v4.u32`), hoisted strides, XOR `8,192 B` `As`, `.cg.f32` L2-cached scales (`60r`, `0` spills, `50%` occ) -> `1x4096^2` NT g128 `+6.29%` / g32 `+0.78%` (now beating NN!), `1x4096x11008` `+2.72%/+1.35%`.
- **Empirically Ruled Out in Iter 21–25 (DO NOT REPEAT — see `EXPERIMENTS.md` for `[OPT-01]`..`[OPT-20]`):**
  - **Q4 Skinny**: `.cs.b32` evict-first B on NN (destroys 2-M-tile L2 reuse at `M=64`), early `k=4..5` A STS (stalls `LDG A` scoreboard), rolling `k=0..3` on NN/NT (`-2%` steady-state), `1t/col` `16B` `cs.v4.u32` (wastes 50% of 32B L2 sectors + `.cs` upper-half eviction).
  - **Q4 `Mid64` (`M=33..64`)**: `128t` `64x128x16` (`[OPT-22]`, `-11.2..-13.1%`: staggered A loads + commit storm + unpadded 8-way `STS.128` bank conflict + `16B` NT sectors) AND `256t` `64x256x16` (`[OPT-23]`, `-13.9..-16.1%`: single-step half-pingpong `fragA[8]+fragB[8]` exposes ~30-cyc `LDS.128` stalls behind 16 FMAs + `16` weights/t/tile B storm). **Sacred Pascal rule**: NEVER drop full double-buffered `fragA[2][8]+fragB[2][8]` (64-FMA LDS hiding) on compute-bound `25%`-occ kernels!
  - **Q4 `Large` (`128x128x16`)**: `2t/col` 4-tile `v4.u32` & 2-tile `v2.u32` NT (slower than `1t/col` `nc.b32`), peeling `k=12..15` / `k=14..15` + NN `LNN_B_LOAD` branch diamond & `shfl/prmt/selp` (`[OPT-24]`, `-0.4..-2.8%`: blows 8KB L1 I-cache + cuts 128–256 FMAs of LDG hiding on a kernel already at `93.6–95.7%` of `F32 Large` / `8.45 TF` irreducible SP ceiling).
  - **Q4 `Gemv1 NT`**: `K_chunk=4096` 4-slot, `Amort3k` `shfl.idx` scales, `BN=16`, `32t` zero-barrier, `48r/62.5%` occ (all ablated & lost in `[OPT-25]`).
  - **Proven Physical Walls**: `M=8` Q4 (`4.18–4.38 TF` = `91–95%` Pascal SP-pipe dequant+FMA wall); `f32 128x4096x11008 NT` (`7.35 TF` = L2-TLB + GDDR5X row-buffer wall); `Q4 Large` (`8.29 TF` vs `8.45 TF` irreducible `25/1024` `lop3+add+mul` floor).

## 5. Concrete Next Action (Start Immediately at Iter 26, `no_improve_streak = 0`)
Define the 4 subagents (`Codegen-SubAgent`, `Verify-SubAgent`, `Profile-SubAgent`, `Algo-Research-SubAgent`) and execute **Iter 26+** to either capture the last genuine wins OR cleanly satisfy Section 4's plateau stopping criterion and advance to **Phase 4 (Graph Fusion & Warp-Shuffle Reductions)**:
1. **High-ROI Check (`[OPT-26]`, Tier 1/2)**: Test **pure zero-peel, zero-branch 1.0x bank-conflict-free `As STS.32` (`row0 = (tid>>2) ^ ((tid&2)<<2)`) + `odd4` `Bs STS.128`** on `Q4 Large` (keeping the exact `1da0b4a` rolled-by-2 loop, 0 extra I-cache bytes, 0 extra LDG stalls!) AND/OR **`gemm_f32` `Skinny32` (`32x4096^2` F32)** Stream-K / `32x128x32` upgrade (untouched since `[OPT-05]`!).
2. **Drive Cleanly to Verified Plateau -> Phase 4**: Every major `gemm_f32` & `gemm_q4_f32` kernel is now at **88–99.2% of GTX 1080 roofline/physical wall**. Once remaining distinct Tier 2/3 hypotheses (e.g., planar/bit-interleaved Q4 layout, warp-specialized producer/consumer DMA+FMA split, `f32 Skinny32` / `f32 Large` swizzle/vectorization, `Q4 Skinny` `256t` `64x128` 2-way SK-in-CTA) are rigorously tested and `no_improve_streak >= 10` (with `>= 3` distinct Tier 2 + `>= 2` distinct Tier 3 in the streak + `Profile-SubAgent` roofline wall confirmation), **exit Phase 3 cleanly and begin Phase 4 immediately!**
