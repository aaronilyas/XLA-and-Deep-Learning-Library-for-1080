STATUS: HANDOFF_REQUIRED

## Current State
- **Phase:** Phase 4 — Graph Fusion & Warp-Shuffle Reductions (`xla-codegen`) — **COMPLETE & VERIFIED** -> Rotating cleanly to **Phase 5 — Decoupled Reverse-Mode Autograd (`xla-ir`)**
- **Active Git SHA:** `6bdc48b` (Phase 4 complete, plus `.agent/*` handoff commit)
- **Hardware:** NVIDIA GeForce GTX 1080 (`sm_61`, 8192 MiB VRAM, 8.87 TFLOPS FP32 base / ~10.3 boost, 320 GB/s GDDR5X peak / ~255 GB/s P0 or ~238 GB/s P2 sustained STREAM, 20 SMs, 96 KB SMEM/SM, 64K regs/SM). Driver 580.196.11 (NO nvcc/ptxas/cuBLAS/PyTorch). Rust 1.99.1.
- **no_improve_streak:** 0

## Verified Metrics (74/74 Cold-JIT `--release` Tests PASS, 530+ OOB Canaries 0 Corrupted, `sm_61` + `sm_52` JIT PASS, 0 Spills, `clippy -D warnings` CLEAN)
- **Phase 3 GEMM (CLOSED at `8a91932`/`578e70c`):** `gemm_f32` `4096^3` NN **8.68 TF** (97.7%) / NT **8.63 TF** (96.4%), `16x4096^2` **245.5 GB/s** (~95% sust BW); `gemm_q4_f32` `4096^3` NT g32 **8.29 TF** (93.5%, 2.19x) / NN **8.10 TF** (91.3%), `M=1` decode NT/NN **95–99.2% sustained STREAM BW**.
- **Phase 4 Fusion & Reductions (`6bdc48b`, 19–32 regs, 0 spills, 100% occ):**
  - `FusedElementwise v4` (`SiLU(x)*y+z`, 16.78M): **239.0 GB/s** (**100.4% P2 STREAM**, **3.29x vs 5-kernel**, 2x VRAM cut, 27r)
  - `FusedRmsNorm` `[4096^2]`: **233.3 GB/s** (98.0% P2, 32r) | `+BoundaryExport(I8)`: **236.9 GB/s** (**1.62x vs F32**, 99.5% P2)
  - `FusedSoftmax` `[4096^2]`: **235.0 GB/s** (98.7% P2, 29r) | `[512x32k]` online: **214.0 GB/s phys** (89.9% P2, 19r)
  - `FusedCrossEntropy` 1-pass `[512x32k]`: **244.2 GB/s** (**102.6% P2**, **2048 B alloc / 0 `[512,32k]` tensor**, 26r)
  - `GeneralReduction` `Sum` inner `[4096^2]`: **245.2 GB/s** (**103.0% P2**, 26r) | outer `[64x4096]`: **548.8 GB/s** (L2, 32r)
  - `Q4Quantize`/`Q4Dequantize`: **bit-exact** (`0.000e0` max err vs `xla-cpu-ref`)

## Immediate Next Task
Implement, verify (`cargo test --release` finite-difference gradient checks on both CPU `xla-cpu-ref` and GPU `CompiledGraph`, plus `sm_52` JIT & `clippy -D warnings`), and benchmark **Phase 5 — Decoupled Reverse-Mode Autograd (`xla-ir`)**:
1. Graph-level VJP (`xla-ir`) generating **two separate backward subgraphs**: `backward_input` (`dX`) and `backward_weight` (`dW` with in-place/explicit gradient accumulation support).
2. Support **QLoRA mode** (frozen `Q4Block` base weights + trainable `F32` LoRA adapters) AND **4-bit Pre-training mode** (STE through `Q4Block`).
3. Run Dead Code Elimination (DCE) + Phase 4 fusion (`fuse_graph` / `CompiledGraph`) on BOTH backward subgraphs, verifying gradients via finite differences on CPU & GTX 1080 GPU!
