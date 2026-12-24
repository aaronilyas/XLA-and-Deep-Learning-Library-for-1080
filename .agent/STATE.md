STATUS: IN_PROGRESS

## Current State
- **Phase:** Phase 4 — Graph Fusion & Warp-Shuffle Reductions (`xla-codegen`) — **IN_PROGRESS** (Phase 3 COMPLETE & CLOSED at `8a91932`/`578e70c` per 2026-12-24 17:32 EST User Directive)
- **Active Git SHA:** `578e70c` (+ Phase 3 closure commit)
- **Hardware:** NVIDIA GeForce GTX 1080 (`sm_61`, 8192 MiB VRAM, 8.87 TFLOPS FP32 base / ~10.3 boost, 320 GB/s GDDR5X peak / ~255 GB/s P0 or ~238 GB/s P2 sustained STREAM, 20 SMs, 96 KB SMEM/SM, 64K regs/SM). Driver 580.196.11 (NO nvcc/ptxas/cuBLAS/PyTorch). Rust 1.99.1.
- **no_improve_streak:** 0

## Phase 3 Verified Final Metrics (CLOSED: 66/66 Cold-JIT Tests PASS, 398 OOB Canaries 0 Corrupted, 152/152 `sm_52` JIT PASS, 0 Spills)
- **`gemm_f32`:** `4096^3` NN **8.61–8.68 TF** (97.7% base) / NT **8.54–8.63 TF** (96.4%); `512x4096^2` NN **8.65** / NT **8.55 TF**; `2048^2x5504` NN **8.41** / NT **8.32 TF**; `128x4096x11008` NN **8.60** / NT **7.37 TF**; `16x4096^2` NN **245.5** / NT **239.6 GB/s** (~95/92% sust BW).
- **`gemm_q4_f32`:** `4096^3` NT g32 **8.29 TF** (93.5%, 2.19x) / NN **8.10 TF** (91.3%); `512x4096^2` NT **8.27** / NN **8.13 TF**; `128x4096^2` NT **7.86** / NN **7.74 TF**; `32x4096^2` NT **6.03–6.40** / NN **6.84–6.86** boost-equiv TF; `8x4096^2` NT **4.22** / NN **4.38 TF** (91–95% SP wall); `1x4096^2` & `1x4096x11008` NT/NN **95–99.2% sustained GDDR5X STREAM BW**.

## Immediate Next Task
Implement, verify (`cargo test --release` + `sm_52` JIT + OOB canaries + `clippy -D warnings`), and benchmark **Phase 4 — Graph Fusion & Warp-Shuffle Reductions (`xla-codegen`)**:
1. Greedy fusion pass collapsing elementwise chains (and zero-copy views/broadcasts) into single grid-stride PTX kernels with `v4` (`ld.global.v4` / `st.global.v4`) vectorization (`<=64 regs`, 0 spills, `>=50%` occ).
2. Prologue/epilogue fusion into `shfl.sync.down.b32` warp reductions: fused single-pass/two-pass `RMSNorm`, `Softmax`, and `CrossEntropy` (plus general `Sum`/`MaxReduce` with fused elementwise prologue/epilogue) hitting GTX 1080 sustained DRAM BW roofline.
3. Fuse `BoundaryExport { compress_to }` compression (and `BoundaryImport { decompress_from }` decompression) directly into producer/consumer kernel epilogues (including GEMM epilogues, elementwise chains, and reductions).
4. Graph-level GPU executor (`CompiledGraph` / `GraphExecutor`) executing fused DAGs on `DeviceContext` (`compute` stream) with zero allocations during execution, verified bit-accurately/within strict tolerance against `xla-cpu-ref`.
