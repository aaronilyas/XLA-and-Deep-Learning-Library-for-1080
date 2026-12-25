# FINAL REPORT: Autonomous Rust + PTX XLA Compiler (`sm_52` / `sm_61`)

**Status:** `COMPLETE` — All 7 architectural phases built, verified, and optimized to a verified hardware roofline plateau on NVIDIA Pascal (`sm_61`, GeForce GTX 1080 8 GiB) with full Maxwell (`sm_52`) JIT & zero-spill parity.
**Final Code Commit:** `934f2bd` (Phase 7b Iter 8 / `OPT-33`)
**Hardware Target:** NVIDIA GeForce GTX 1080 (`sm_61`, 20 SMs, 8,192 MiB GDDR5X, 8.87 TFLOPS FP32 base / ~10.3 boost, 320 GB/s peak / ~238 GB/s P2 or ~255 GB/s P0 sustained STREAM, 96 KB SMEM/SM, 48 KB/block, 64K 32-bit regs/SM, 2 MiB L2, 24 KB L1/Tex, 8 KB L1 I-cache).
**Verification Gate:** `140 / 140` cold-JIT `--release` workspace tests PASS (`CUDA_CACHE_DISABLE=1`, 15 test binaries + 4 doc-tests, 0 failed, 0 ignored), `cargo clippy --workspace --all-targets -- -D warnings` 0 warnings, **0 register spills / 0 stack bytes** across every emitted PTX kernel on BOTH `sm_61` and `sm_52`.

---

## 1. Executive Summary & Headline Results

Over **7 architectural phases** and **33 rigorous hill-climbing optimization experiments** (`OPT-01..OPT-33`, 26 accepted, 7 reverted), this project built a zero-dependency-on-cuBLAS/cuDNN, pure-Rust + direct-PTX (`.version 7.8`) XLA compiler, autograd engine, static memory planner, SIMT FlashAttention-2 engine, fused 4-bit stochastic optimizer, and end-to-end 134.1M-parameter 4-bit Llama Transformer trainer (**75,141 lines of Rust + PTX** across 5 crates).

| Subsystem / Benchmark | Achieved Metric (GTX 1080 `sm_61`) | Hardware Roofline / Reference | Spills (`sm_61` / `sm_52`) |
|---|---|---|---|
| **FP32 GEMM (`4096^3` NN / NT)** | **8.66 / 8.55 TFLOPS** | **97.7% / 96.4%** of 8.87 TF base peak | `0 / 0` (`<=128r`, 25% occ) |
| **4-Bit Q4 GEMM (`4096^3` NT / NN)** | **8.29 / 8.10 TFLOPS** | **93.5% / 91.3%** of FP32 peak at 7.5x less weight VRAM | `0 / 0` (`117-126r`, 25% occ) |
| **4-Bit Q4 `M=1` Decode (`1x4096x11008`)** | **251.3 P0 / 236.0 P2 GB/s** (NN & NT) | **95.0–99.2%** sustained GDDR5X STREAM BW | `0 / 0` (`56-60r`, 50% occ) |
| **4-Bit Q4 `M=8` / `M=32` Decode** | **4.34 TF** (`M=8`) / **6.64 TF** (`M=32`) | **49% / 75%** FP32 peak on skinny decode | `0 / 0` (`72-125r`, 25-44% occ) |
| **Fused Elementwise (`SiLU(x)*y+z`)** | **239.0 GB/s** (3.29x vs unfused) | **100.4%** P2 STREAM | `0 / 0` (`27r`, 100% occ) |
| **1-Pass `RMSNorm` / `Softmax` / `CrossEntropy`** | **233.3 / 235.0 / 244.2 GB/s** | **98.0% / 98.7% / 102.6%** P2 STREAM (0 `[T,V]` temp) | `0 / 0` (`19-32r`, 100% occ) |
| **Fused `AdamWF32` / `AdamWQ4` (Stochastic)** | **237.6 / 227.6–234.4 GB/s** | **99.8% / 95.5–98.5%** P2 STREAM (0 FP32 weights) | `0 / 0` (`26-32r`, 100% occ) |
| **SIMT FlashAttention-2 Fwd (`D=64` / `D=128`)** | **5.79 / 5.00 TFLOPS** (causal+RoPE) | **65.3% / 56.4%** FP32 peak (**2,048x** O(N) VRAM) | `0 / 0` (`123-127r`, 25% occ) |
| **SIMT FlashAttention-2 Bwd (`D=64` / `D=128`)** | **4.51 / 3.83 TFLOPS** (causal+RoPE) | **50.8% / 43.2%** FP32 peak (**1.59–2.22x** vs 7a) | `0 / 0` (`123-127r`, 25% occ) |
| **134.1M 4-Bit Transformer (`B16, N=512, Auto`)** | **9,127.7 tok/s** (`6.30 TFLOPS`, `897.5 ms`) | **71.0%** raw peak / **87.2% cold / 92.4% P2 composite** | `0 / 0` (**5,511 MiB = 67.3% 8GB**, **2.14x** vs 11.8 GiB FP32) |
| **134.1M 4-Bit Transformer (`B4, N=1024, Ckpt`)** | **6,983.2 tok/s** (`586.6 ms`, `+12.2%` vs 7a) | **1,733.8 MiB** (`21.2%` of 8 GiB) | `0 / 0` (**4.65x** vs 8.06 GiB FP32) |
| **134.1M 4-Bit Transformer (`B4, N=512, Ckpt`)** | **7,075.7 tok/s** (`289.4 ms`, `+9.3%` vs 7a) | **1,583.0 MiB** (`19.3%` of 8 GiB), loss `10.3833->2.3984` | `0 / 0` (**2.83x** vs 4.48 GiB FP32) |

---

## 2. Workspace Architecture (75,141 LoC across 5 Crates)

| Crate | Source LoC | Test LoC | Total LoC | Cold-JIT Tests | Responsibilities |
|---|---:|---:|---:|---:|---|
| `xla-runtime` | 2,500 | 1,618 | 4,118 | 15 PASS | `DeviceContext` (`cudarc` 12.6 dynamic-loading), 3 async CUDA streams (`compute`, `tx`, `rx`), GPU-side `CudaEvent` sync, zero-`cudaMalloc` single-alloc `VramArena`, `ThreeRegionArena` (`Weights`, `K`-slot `Saved Activations`, `Transient Scratchpad`), `PinnedBufferPool`. |
| `xla-ir` | 5,441 | 1,792 | 7,233 | 25 PASS | Static DAG IR, `DType` (`F32`, `F16`, `I8`, `Q4Block { group_size }`), `TensorMeta`, 20+ orthogonal ops (incl. `Op::Pad`, `BoundaryExport`/`BoundaryImport`), decoupled reverse-mode autograd (`dX` vs `dW`, QLoRA & 4-bit STE), DCE, static `[first_write, last_read]` greedy interval packer with formal non-overlap proof, budget-driven auto-rematerialization. |
| `xla-cpu-ref` | 1,521 | 1,420 | 2,941 | 17 PASS | Complete bit-accurate / IEEE-754 CPU reference evaluator for every IR op, Q4 pack/unpack, F16/I8 casts, and boundary compression. |
| `xla-codegen` | 46,230 | 10,861 | 57,091 | 83 PASS | Direct `.version 7.8` PTX emitters targeting `sm_52`/`sm_61`: FP32 & Q4 GEMM (`gemm_f32.rs`, `gemm_q4_f32.rs`, `splitk.rs`, `epilogue.rs`), greedy graph fusion & `v4` elementwise (`fusion.rs`, `elementwise.rs`), 1-pass warp-shuffle reductions (`reduction.rs`), planned execution (`executor.rs`, `planner.rs`), SIMT FlashAttention-2 fwd/bwd (`flash_attention.rs`), fused FP32/Q4 stochastic AdamW (`optimizer.rs`), and 134.1M 4-bit Transformer engine (`transformer.rs`). |
| `xla-bench` | 3,758 | 0 | 3,758 | 0 (CLI) | Unified benchmark harness (`--filter gemm|phase4|phase5|phase6|phase7`) with thermal/clock telemetry, roofline analysis, VRAM comparisons, and 10-step loss convergence verification. |
| **Workspace Total** | **59,450** | **15,691** | **75,141** | **140 PASS** | **0 failed, 0 ignored, `clippy --workspace --all-targets -- -D warnings` clean.** |

---

## 3. Phase-by-Phase Engineering Milestones

### Phase 1 — Runtime & Memory Foundation (`6aff4a3`)
- Built `DeviceContext` with 3 dedicated CUDA streams (`compute`, `tx`, `rx`) and GPU-side `CudaEvent` synchronization (zero blocking host syncs in hot loops).
- Built single-allocation `VramArena` (`256 B`-aligned `BufferSlice`, zero runtime `cudaMalloc`/`cudaFree`) and `PinnedBufferPool` for async H2D/D2H overlap.

### Phase 2 — Minimal Static DAG IR, Native 4-Bit Types & CPU Reference (`7003318`)
- Defined `DType::Q4Block { group_size }`, `TensorMeta` (strided views), orthogonal `Op` set, `BoundaryExport`/`BoundaryImport` pipeline ops, and full `xla-cpu-ref` evaluator (37/37 tests PASS).

### Phase 3 — Master `sm_52`/`sm_61` Tiled GEMM (`8a91932` / `578e70c` — CLOSED)
- **25 optimization iterations (`OPT-01..OPT-25`, 19 accepted, 6 reverted)**, covering >10 Tier 2 and >8 Tier 3 refactors.
- **FP32 GEMM (`gemm_f32.rs`):** 128x128x16 warp-tiled `4x2` `ld.shared.v4.f32`, 2D L2 snake swizzle (`GROUP_M=8`), double-buffered register fragments, `k=14..15` overlapped `STS`, 3-stage `Bs` ring `SplitStageBk32`, Hybrid DP + Persistent Stream-K, 2-launch Split-DP + Tail-SK, and `Skinny16`/`Skinny32` -> **8.66 TFLOPS NN (97.7% base peak)** and **8.55 TFLOPS NT (96.4%)**.
- **4-Bit Q4 GEMM (`gemm_q4_f32.rs`):** Cooperative register-level zero-shift `lop3.b32` (`0xEA`) magic-float-bias nibble dequantization (eliminating 16x redundant dequant & all `cvt` XU ops -> **8.29 TFLOPS NT = 93.5% FP32 peak**), 8 fused epilogues (`None`, `Bias`, `SiLU`, `BiasSiLU`, `CastF16`, `CastI8`, `BiasCastF16`, `BiasCastI8`) all `<= 118` regs / `25%` occ, Split-K-in-CTA + full-CTA reduce-scatter for `M=32` (**6.64 TF**), `BN=32`/`BN=256` `M=2..8` batched decode (**4.34 TF**), and 3-stage `.cs.v4.u32` ring `M=1` GEMV (**251.3 P0 / 236.0 P2 GB/s = 95–99.2% sustained STREAM** on both NN & NT).
- Phase 3 GEMM files (`gemm_f32.rs`, `gemm_q4_f32.rs`) were locked after Phase 3 and verified **0 bytes modified** through Phase 7b completion.

### Phase 4 — Graph Fusion & Warp-Shuffle Reductions (`6bdc48b`)
- Greedy fusion pass collapsing elementwise chains into single `v4` grid-stride PTX kernels (`SiLU(x)*y+z`: **239.0 GB/s = 100.4% P2 STREAM**, 3.29x vs 5 kernels, `27` regs / `100%` occ).
- Single-pass register-cached `shfl.sync.down.b32` reductions: `RMSNorm` (**233.3 GB/s = 98.0% P2**, `32r`), `RMSNorm+BoundaryExport(I8)` (**236.9 GB/s**, 1.62x vs F32), `Softmax` (**235.0 GB/s = 98.7% P2**, `29r`), and shift-invariant 1-pass `(m, l, T, S)` `CrossEntropy` (**244.2 GB/s = 102.6% P2**, `2,048 B` alloc, zero `[512, 32k]` temp buffer, `26r`).

### Phase 5 — Decoupled Reverse-Mode Autograd & DCE (`8b4df6b`)
- Graph-level VJP emitting strictly decoupled `backward_input` (`dX`) and `backward_weight` (`dW` with `grad_acc_*`), supporting `ZeroBubbleBridged` and `Standalone` modes, `QLoRA` (frozen Q4 base + F32 adapters: **13.66x `dW` speedup**, `-35%` VRAM), and `PretrainQ4Ste` (4-bit STE keeping `Q4Block` natively on `dX` RHS with zero `Q4Dequantize`, hitting **6.87–6.90 TFLOPS** across `F+B+W` with 1:1:1 Zero-Bubble balance: `9.66 / 10.17 / 10.31 ms`).
- Added backward-reachability DCE and exact `Slice` adjoint `Op::Pad` with predicated elementwise PTX fusion. Verified via central finite differences and GPU-vs-CPU error `< 2.4e-6`.

### Phase 6 — Static Memory Planner, 3-Region K-Slot Arena & Auto-Rematerialization (`bc2ea1b`)
- Exact `[first_write, last_read]` liveness analysis + dual-heuristic greedy interval packing with formal non-overlap verification.
- Single-allocation `ThreeRegionArena`: `Region 1` (`Weights & Optimizer`), `Region 2` (indexable `K`-slot `Saved Activations` for 1F1B / Zero-Bubble pipeline parallelism, verified bit-exact `0.0` cross-slot isolation on `K=4`), and `Region 3` (`Transient Scratchpad`, collapsed to **O(1) `11.0–18.5 MiB`** across `L=6..12, K=1..4` via consumer-first LIFO stage scheduling).
- Budget-driven CSE-preserving auto-rematerialization with fusion-blocker scoring: `Cheap-Remat` restored 100% 1-pass `RMSNorm` and cut VRAM **-42.3%..-43.4%** at **+0.5%** latency; `Tight-Budget` `L=6/K=4` 1F1B cut VRAM **-54.1% vs naive** (`1,827 -> 839.5 MiB`).

### Phase 7a — SIMT FlashAttention-2, Fused 4-Bit Stochastic AdamW & 134.1M 4-Bit Transformer (`b939061`)
- Implemented causal + fused-RoPE + MHA/GQA SIMT FlashAttention-2 forward & backward (`D=64/128`, `Bhnd`/`Bnhd`, **2,048x O(N) VRAM reduction** at `N=4096`: `1.50 MiB` vs `3,072 MiB` explicit attention).
- Implemented single-pass fused `AdamWF32` (**237.6 GB/s = 99.8% P2**) and `AdamWQ4Stochastic` (**227.6–234.4 GB/s = 95.5–98.5% P2**, warp-shuffle group rescaling + unbiased Murmur/xorshift32 PRNG stochastic rounding updating Q4 nibbles & scales in-place with zero FP32 weight materialization; verified `|bias|/s <= 6.8e-4`).
- Built end-to-end 134.1M-parameter 4-bit Llama Transformer (`12L, D=768, F=2048, 12Hx64D, V=32,000, Q4 g32`) on `ThreeRegionArena`.

### Phase 7b — Full-Stack Iterative Optimization Loop (`OPT-26..OPT-33`, 8/8 Iterations, 7/8 Accepted)

| Iter | ID | Tier | Optimization | Key Result | Decision |
|---:|---|---|---|---|---|
| 1 | `OPT-26` | 3 | Fused QKV (`[D_q+2D_kv, D]`) & Gate+Up (`[2F, D]`) Q4 projections + zero-copy strided FlashAttn + interleaved-row `v4` SwiGLU (`4c54271`) | `B4_N512_full` `7,717 -> 8,015 tok/s (+3.86%)`, `-72` kernel launches/step | **KEEP** |
| 2 | `OPT-27` | 2 | SIMT FlashAttention-2 Fwd overhaul (`D=64` `128x64` `8x4` / `D=128` `64x128` `4x8` = `10.67 FMA/LDS`, pre-scaled `Q*LOG2E`, bank-conflict-free `K_T`/`P_T`, `<=8 KB` I-cache, `484f76f`) | Standalone Fwd `D64 N=4096` `3.92 -> 5.72 TF (+45.9%)`, `D128 N=2048` `2.94 -> 5.00 TF (+70.1%)` | **KEEP** |
| 3 | `OPT-28` | 2 | SIMT FlashAttention-2 Bwd overhaul (unified 5-matmul `64x64`, 3x16KB `c4^(r>>2)` XOR-swizzled SMEM, 100% `v4` `8.0 FMA/LDS`, cyclic `i_blk` anti-atomic-contention, `be8b0d9`) | Standalone Bwd `D64 N=4096` `2.84 -> 4.51 TF (1.59x)`, `D128 N=2048` `1.72 -> 3.82 TF (2.22x)`; `B4_N1024_ckpt +4.8%` | **KEEP** |
| 4 | `OPT-29` | 3 | Fused 1-pass `Residual+RMSNorm` fwd/bwd, persistent SMEM `d_gamma` (`13-26x` fewer atomics), wider LM chunk, `RematPolicy::AutoBudget` (`412a1d9`) | `B4_N512_full` `8,248 -> 8,528 tok/s (+3.4%)`, `norms_swi -32.4%`; unlocks `B8_N512_auto` `8,883 tok/s` | **KEEP** |
| 5 | `OPT-30` | 3 | Zero-grad-buffer streaming optimizer (`R1_grad` `511.6 -> 0.0 MiB`, bit-exact PRNG seed parity) + 256B-aligned phase-disjoint R3 overlay (`70fe0ff`) | VRAM **-11.8%..-27.1%** across ALL configs (`0` Q4 diffs); unlocks `B16_N512_auto` at `8,980 tok/s` in `6.18 GiB` | **KEEP** |
| 6 | `OPT-31` | 2 | Outer-block wave-tail CTA grid (`[H, B, blk]`) + `ZeroStridedDqKernel` + `v4` `L`/`D_vec` loads | Helped `N=512` (`+2.4..6.9%`) but thrashed 2 MiB L2 on long `N>=1024` (`-1.9..-5.8%`), E2E flat | **REVERT** |
| 7 | `OPT-32` | 3 | Fused `EpilogueKind::CastF16` `gate_up` saved activations + packed `v2.u32` `SwiGlu{Fwd,Bwd}F16` + `ZeroStridedDqKernel` (`8r`) + Stream-K-capped `AutoBudget` `lm_chunk` (`54b3f03`) | Shattered 9k tok/s: `B16_N512_auto` **`9,076 tok/s (+1.07%)`** & **`5,811 MiB (-8.2%)`**; `B8`/`N1024` **`-9.3%` VRAM** | **KEEP** |
| 8 | `OPT-33` | 3 | Fused F16 residual stream storage (`x_in`, `x_mid`, `x_final_in`) across 4 packed `v2.u32` 100%-occ kernels (`18-32r`, `0` spills, `min_grad_cos = 0.9999999`, `934f2bd`) | Improved BOTH tok/s & VRAM on ALL 7 configs: `B16_N512_auto` **`9,128 tok/s` (`6.30 TF`)** & **`5,511 MiB (-5.2%)`**; `norms_swi -9.2%` | **KEEP** |

---

## 4. Final 134.1M 4-Bit Transformer Training Results (`934f2bd`)

**Model:** 134.1M parameters (`12` layers, `D=768`, `F=2048`, `12` heads x `D_h=64`, `V=32,000`, `Q4 g32` weights + FP32 `w_emb`/norms, FP32 optimizer states in `Region 1`, streaming optimizer `R1_grad = 0.0 MiB`).

| Config | Policy / `lm_chunk` | Step Time (ms) | Throughput (tok/s) | vs Phase 7a | Raw TFLOPS (% Peak) | Peak VRAM (MiB) | % of 8 GiB | vs FP32 VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `134M_B4_N512_full` | `none` / `2048` | `239.18` | **8,562.7** | **+11.0%** | `5.91` (66.6%) | **2,436.3** | 29.7% | **1.84x** (vs 4,478) |
| `134M_B4_N512_ckpt` | `full` / `2048` | `289.44` | **7,075.7** | **+9.3%** | `4.88` (55.0%) | **1,583.0** | 19.3% | **2.83x** (vs 4,478) |
| `134M_B8_N512_ckpt` | `full` / `2048` | `552.27` | **7,416.6** | **+8.4%** | `5.12` (57.7%) | **1,733.8** | 21.2% | **3.99x** (vs 6,910) |
| `134M_B4_N1024_ckpt` | `full` / `2048` | `586.55` | **6,983.2** | **+12.2%** | `5.05` (56.9%) | **1,733.8** | 21.2% | **4.65x** (vs 8,062) |
| `134M_B8_N512_auto` | `none` / `4096` | `456.38` | **8,974.9** | — | `6.19` (69.8%) | **3,596.7** | 43.9% | **1.92x** (vs 6,910) |
| `134M_B4_N1024_auto` | `none` / `4096` | `483.21` | **8,476.6** | — | `6.13` (69.1%) | **3,596.7** | 43.9% | **2.24x** (vs 8,062) |
| **`134M_B16_N512_auto`** | **`none` / `4096`** | **`897.49`** | **9,127.7** | — | **6.30 (71.0% raw / 87.2% cold / 92.4% P2)** | **5,511.1** | **67.3%** | **2.14x** (vs 11,774) |

**Step-Time Breakdown (`134M_B16_N512_auto`, `897.5 ms` total):**
`bwd_dx` 262.0 ms (29%) | `bwd_dw` 236.8 ms (26%) | `fwd_gemm` 201.9 ms (22%) | `lm_ce` 72.2 ms (8%) | `bwd_attn` 55.9 ms (6%) | `norms_swi` 38.5 ms (4%) | `fwd_attn` 19.6 ms (2%) | `opt` 13.3 ms (1%).
Over **85% of wall-clock time** is spent directly in 91–98%-roofline GEMM & LM-head kernels, with norms/activations/optimizer compressed down to just **5% combined**.

**10-Step Loss Convergence (`134M_B4_N512_ckpt`, `lr=1e-3`, Q4 Stochastic AdamW):**
`step1 = 10.3833 -> step2 = 8.4856 -> step5 = 3.6780 -> step8 = 2.5085 -> step10 = 2.3984` (delta `-7.9849`, matching pure FP32 activations `10.3834 -> 2.3985` to `< 2e-4`, with `min_grad_cos = 0.9999999`).

---

## 5. Key Pascal (`sm_61`) & Maxwell (`sm_52`) Microarchitectural Lessons

1. **8 KB L1 Instruction Cache Discipline:** Unrolling past ~6–8 KB of SASS (e.g., peeling `k=12..15` in Q4 GEMM or splitting FA2 main loops) immediately drops compute throughput by 2–8% on Pascal. Compact rolled-by-2 inner loops are essential.
2. **25% Occupancy (`<= 128` regs, `2 CTAs/SM`) vs. 100% Occupancy (`<= 32` regs):** Compute-bound 8x8 register-blocked GEMM and FlashAttention-2 peak at `<= 128` regs (`25%` occ, `0` spills, `<= 49,152 B` SMEM), whereas bandwidth-bound elementwise/norm/optimizer/helper kernels hit `95–103%` sustained STREAM at `8–32` regs and `100%` occupancy.
3. **Zero-Shift `lop3.b32` Magic-Float Cooperative Dequantization:** Cooperatively unpacking Q4 nibbles once per tile in registers via `lop3.b32` (`0xEA`) + FP32 subtract eliminates 16x redundant dequant and all slow `cvt` XU ops, lifting 4-bit Q4 NT GEMM (8.29 TF) to 97% of FP32 NT GEMM (8.55 TF).
4. **24 KB L1/Tex vs. 2 MiB L2 Cache Partitioning:** Routing streaming 4-bit weights through `.cs` (evict-first) and scales through `.cg`/`.nc` prevents thrashing Pascal's 24 KB L1/Tex (`OPT-17`, `OPT-25`); similarly, keeping intra-head K/V blocks contiguous on the inner grid dim prevents thrashing the 2 MiB L2 (`OPT-31`), and capping `AutoBudget` `lm_chunk` to `m_tiles * n_tiles <= 256` keeps deep-K `LM Head Bwd dX` inside Stream-K (`OPT-32`).
5. **Fused Mixed-Precision Activation Storage Without Cast Kernels:** Emitting `F16` directly from existing GEMM epilogues (`EpilogueKind::CastF16` for `gate_up`) and 100%-occ norm/embedding kernels (`x_in`, `x_mid`, `x_final_in`) cuts VRAM by `-12..14%` AND improves wall-clock throughput simultaneously.

---

## 6. Pipeline-Parallelism Readiness & Reproducibility

Every pipeline-enabling primitive requested in `MASTER_PROMPT.md` Section 1 is baked into the core runtime & IR:
- **3 async CUDA streams** (`compute`, `tx`, `rx`) + GPU-side `CudaEvent` dependencies + `PinnedBufferPool` for non-blocking H2D/D2H overlap.
- **Fused `BoundaryExport` / `BoundaryImport`** compression (`F16` / `I8`) folded directly into producer epilogues (verified at 236.9 GB/s, 1.62x vs FP32).
- **Decoupled `dX` vs. `dW` backward subgraphs** (`ZeroBubbleBridged` + `Standalone`) with in-place `grad_acc_*` accumulation.
- **Indexable `K`-slot `Region 2` `Saved Activations`** in `ThreeRegionArena`, verified bit-exact across `K=4` 1F1B microbatches.

### Reproduction Commands
```bash
# Full cold-JIT release workspace verification (140 tests across all 5 crates)
CUDA_CACHE_DISABLE=1 cargo test --release --workspace -- --test-threads=1

# Zero-warning lint gate
cargo clippy --workspace --all-targets -- -D warnings

# Run full Phase 7 benchmark suite (FA2 + Fused Q4 AdamW + 134.1M 4-bit Transformer)
cargo run --release -p xla-bench -- --filter phase7

# Run Phase 3 GEMM, Phase 4 Fusion, Phase 5 Autograd, or Phase 6 Memory Planner suites
cargo run --release -p xla-bench -- --filter gemm
cargo run --release -p xla-bench -- --filter phase4
cargo run --release -p xla-bench -- --filter phase5
cargo run --release -p xla-bench -- --filter phase6
```
