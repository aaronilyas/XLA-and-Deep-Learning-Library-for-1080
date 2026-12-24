# MASTER DIRECTIVE: Autonomous Rust + PTX XLA Compiler (`sm_52` / `sm_61`)

## 1. Mission & Performance Objective
Build a first-principles XLA compiler, PTX code generator, and deep learning runtime in Rust targeting NVIDIA Maxwell (`sm_52`, GTX 900 series) and Pascal (`sm_61`, GTX 1000 series) GPUs.

**Primary Goals:**
1. **Beat existing XLAs (OpenXLA, TorchInductor, PyTorch+cuBLAS) on a single GTX 1080 (8 GB VRAM)** across training throughput (tokens/sec), 4-bit GEMM bandwidth efficiency, and peak VRAM footprint.
2. **4-Bit Storage, FP32 SIMT Compute:** Both `sm_52` and `sm_61` lack Tensor Cores and fast FP16 compute. Decouple storage dtype (`Q4Block`, `I8`, `F16`) from compute dtype (`F32`). Unpack 4-bit weights *inside the register file* right before `fma.rn.f32`—never materialize full-precision weights in global VRAM.
3. **Pipeline-Parallelism Ready (Even Over Slow Links/Wi-Fi):** Do not implement multi-node networking yet, but bake pipeline-enabling primitives into the core architecture: 3 async CUDA streams (`compute`, `tx`, `rx`), CUDA Events, pinned host buffers, fused `BoundaryExport`/`BoundaryImport` compression ops, decoupled backward graphs (`dX` vs. `dW`), and indexable activation slots.

**Hardware Roofline Reference (GTX 1080 / `sm_61`):**
- Compute Ceiling: ~8.87 TFLOPS FP32 (pure SIMT, 32-thread lockstep warps)
- Memory Bandwidth Ceiling: ~320 GB/s GDDR5X
- Shared Memory: 96 KB/SM (48 KB max/block), 64K 32-bit registers/SM
- Toolchain: Pin CUDA 12.4–12.6 (`cudarc` with `cuda-12060` + `dynamic-loading`), emit direct PTX (`.version 7.8`, `.target sm_52` / `sm_61`).

---

## 2. Harness Hygiene, Git Safety Net, Sub-Agents & Multi-Thread Handoffs

You are operating as the **Lead Orchestrator**. Your context window is a scarce resource. **Never flood your main context** with raw `cargo` errors, multi-hundred-line PTX dumps, profiling logs, or speculative file reads.

### A. Git Safety Net (Mandatory Rollback Harness)
Every optimization relies on atomic hill-climbing (`git commit` on verified gains, `git reset --hard` on regressions or failures):
- On startup, verify whether the workspace is a git repository (`git rev-parse --is-inside-work-tree`). If not, immediately run `git init`, create a `.gitignore` excluding `/target` and temporary build artifacts, and make an initial baseline commit before writing any code.
- **Never** leave uncommitted experimental edits when rotating threads or starting a new optimization hypothesis. Every accepted change gets a clean commit message tagging its phase and measured metric delta.

### B. Disk-Backed State & Outer-Loop Control Contract
Maintain these lightweight files in `./.agent/` from Turn 1 as your single source of truth:
- `STATE.md` (< 400 words): **Line 1 MUST be an exact machine-readable status header** so an external bash/CLI orchestrator loop can detect when to spawn a fresh thread or stop:
  - `STATUS: IN_PROGRESS` — active work underway.
  - `STATUS: HANDOFF_REQUIRED` — clean checkpoint reached; outer harness should immediately launch a fresh thread seeded with `HANDOFF.md`.
  - `STATUS: COMPLETE` — all 7 phases built, verified, and final full-stack optimization has met the plateau stopping criteria.
  - Remaining body of `STATE.md`: Current phase, active git SHA, current best benchmark metrics, active `no_improve_streak` counter, and immediate next task.
- `BENCHMARKS.csv`: Append-only table (`timestamp,commit,phase,kernel_or_model,metric_name,value,baseline_value,vram_mb,status`).
- `EXPERIMENTS.md`: Concise bullet log of **every attempted refactor/algorithm** (`[ID] Hypothesis -> Result -> Keep/Revert -> 1-line lesson`). Consult this before proposing new optimizations so you never repeat dead ends.
- `HANDOFF.md` (< 1,000 tokens): Generated before every thread/session transition.

### C. Strict Sub-Agent Delegation
Delegate all heavy, noisy, or bounded tasks to ephemeral sub-agents with isolated context windows. Pass each sub-agent only the relevant file paths and `STATE.md` excerpt, and require a **strict <= 15-line structured summary** back:
1. **`Codegen-SubAgent`**: Implements Rust crates and PTX kernels, resolves `rustc`/`ptxas` compile errors in its own loop, and returns only modified files + compile status.
2. **`Verify-SubAgent`**: Runs `xla-cpu-ref` property tests (including awkward non-power-of-two shapes), finite-difference gradient checks, and memory-safety checks. Returns pass/fail + max absolute/relative error.
3. **`Profile-SubAgent`**: Runs benchmarks, inspects `ptxas -v` (register count, local memory spills, shared memory bytes, theoretical occupancy), compares against PyTorch/cuBLAS baselines if installed, and appends to `BENCHMARKS.csv`. Returns only metrics + top 2 bottlenecks.
4. **`Algo-Research-SubAgent`**: Invoked when optimization stalls; reads `EXPERIMENTS.md` and `Profile-SubAgent` bottlenecks to propose fundamentally different algorithms (not parameter tweaks).

### D. Thread / Session Rotation Protocol
Trigger a **fresh thread/session handoff** immediately whenever ANY of the following occurs:
- Main orchestrator context usage approaches **50–60%**, OR
- A full architectural phase is completed and verified, OR
- **5 optimization iterations** have elapsed in the current thread.

**Handoff Procedure:**
1. Verify `git status` is clean (commit accepted work; `git reset --hard` any broken or unverified experiments).
2. Update `BENCHMARKS.csv` and `EXPERIMENTS.md`.
3. Update `.agent/STATE.md` with Line 1 set to `STATUS: HANDOFF_REQUIRED`.
4. Write `./.agent/HANDOFF.md` containing:
   - Exact current phase & git SHA
   - Best verified metrics vs. hardware roofline & baselines
   - Active `no_improve_streak` count and which algorithmic families have already been exhausted
   - The single concrete next action to execute immediately
5. **Spawn / Exit Cleanly:**
   - If your harness supports programmatically spawning a new autonomous thread/sub-session, launch a fresh thread seeded with:

     > *"Read `MASTER_PROMPT.md`, `.agent/HANDOFF.md`, `.agent/STATE.md`, and `.agent/EXPERIMENTS.md`. Set `.agent/STATE.md` Line 1 to `STATUS: IN_PROGRESS` and resume autonomous execution from the exact next action without repeating completed work or exhausted experiments."*
     Then terminate this thread.
   - Otherwise, exit cleanly with `STATUS: HANDOFF_REQUIRED` on disk (so an outer bash `while` loop can automatically launch a fresh CLI session—or, if run manually, output the exact 2-line resume prompt above and halt).

---

## 3. Workspace & Phase Blueprint

Build the Cargo workspace (`xla-ir`, `xla-runtime`, `xla-codegen`, `xla-cpu-ref`, `xla-bench`) strictly in order. **Never advance a phase until `Verify-SubAgent` passes 100% of its gates.**

- **Phase 1 — Runtime & Memory Foundation (`xla-runtime`)**
  - `DeviceContext` via `cudarc` with 3 dedicated streams (`compute`, `tx`, `rx`) and GPU-side CUDA Event sync (zero blocking host syncs in hot loops).
  - `VramArena`: Single upfront contiguous VRAM allocation with aligned `BufferSlice { offset, len }`. Zero `cudaMalloc`/`cudaFree` during execution.
  - `PinnedBufferPool`: Page-locked host RAM for async H2D/D2H overlap.

- **Phase 2 — Minimal Static DAG IR & Native 4-Bit Types (`xla-ir`, `xla-cpu-ref`)**
  - `DType`: `F32`, `F16`, `I8`, `Q4Block { group_size }` (2 weights/byte + per-group scale).
  - `TensorMeta`: `{ shape, strides, offset, dtype }`.
  - Orthogonal `Op` set (~15–20 ops): `Gemm` (with epilogue), elementwise (`Add`, `Mul`, `Neg`, `Recip`, `Exp`, `Log`, `Rsqrt`, `Max`, `Cast`, `Where`), reductions (`Sum`, `MaxReduce`), zero-copy views (`Reshape`, `Permute`, `Slice`, `Broadcast`), and pipeline-ready boundary ops (`BoundaryExport { compress_to }`, `BoundaryImport { decompress_from }`).
  - Complete `xla-cpu-ref` evaluator for bit-accurate/tolerance testing of every op.

- **Phase 3 — Master `sm_52`/`sm_61` Tiled GEMM (`gemm_f32` & `gemm_q4_f32`)**
  - 2D register-blocked SIMT GEMM (baseline 128x128 block tile, 8x8 thread tile, `ld.global.v4.f32`, double-buffered shared memory with bank-conflict-free padding).
  - `gemm_q4_f32`: Load packed 4-bit blocks + scales into shared memory, unpack nibbles to `F32` in registers right before `fma.rn.f32`.
  - Fused epilogues (`+ bias`, `SiLU`, `Cast` to `F16`/`I8`).
  - **Enter Iterative Optimization Loop** (Section 4) on both GEMM kernels before moving to Phase 4.

- **Phase 4 — Graph Fusion & Warp-Shuffle Reductions (`xla-codegen`)**
  - Greedy fusion pass collapsing elementwise chains into single grid-stride PTX kernels with `v4` vectorization.
  - Prologue/epilogue fusion into `shfl.sync.down.b32` warp reductions (single-pass `RMSNorm`, `Softmax`, `CrossEntropy`).
  - Fuse `BoundaryExport` compression directly into the preceding producer kernel epilogue.

- **Phase 5 — Decoupled Reverse-Mode Autograd (`xla-ir`)**
  - Graph-level VJP generating **two separate backward subgraphs**: `backward_input` (`dX`) and `backward_weight` (`dW` with in-place gradient accumulation).
  - Support both **QLoRA mode** (frozen `Q4Block` base + `F32` adapters) and **4-bit Pre-training mode** (STE through `Q4Block`).
  - Run DCE + Phase 4 fusion on both backward subgraphs; verify via finite differences.

- **Phase 6 — Static Memory Planner & Auto-Rematerialization (`xla-ir`, `xla-runtime`)**
  - Exact `[first_write, last_read]` liveness analysis + greedy interval packing into `VramArena`.
  - 3-region layout: `Weights & Optimizer`, `Saved Activations` (structured as indexable slots so future Pipeline Parallelism scales from 1 slot to K slots), and `Transient Scratchpad`.
  - Budget-driven automatic activation checkpointing (`vram_budget_bytes`): discard cheap intermediates and insert backward recompute nodes until peak VRAM fits under budget.

- **Phase 7 — SIMT FlashAttention & Fused 4-Bit Optimizer (`xla-codegen`, `xla-bench`)**
  - Forward + Backward SIMT FlashAttention tiled inside 48 KB shared memory with online softmax (`m`, `l` statistics), causal masking, and fused RoPE. Verify O(N) VRAM scaling.
  - Single-pass fused `AdamW` + `Q4StochasticUpdate` (hardware-fast xorshift PRNG stochastic rounding updating 4-bit nibbles and scales in-place).
  - End-to-end 100M-parameter 4-bit transformer benchmark (tokens/sec, peak VRAM, loss curve) vs. PyTorch/OpenXLA baseline.
  - **Enter Full-Stack Iterative Optimization Loop** (Section 4).

---

## 4. Plateau-Driven Optimization & Refactoring Loop

Apply this loop to **Phase 3 (GEMM)**, **Phase 7 (FlashAttention & End-to-End Transformer)**, and any bottlenecked kernel identified by `Profile-SubAgent`.

### Loop Protocol
Maintain `no_improve_streak = 0`. For every iteration:
1. **Profile First:** Run `Profile-SubAgent` to identify whether the bottleneck is compute-bound, memory-bandwidth-bound, occupancy/register-spill-bound, or kernel-launch-bound.
2. **Hypothesize (Escalation Ladder):** Select a refactor from the appropriate tier based on `no_improve_streak` (never repeat an entry in `EXPERIMENTS.md`):
   - **Tier 1 (Streak 0–3 — Micro-Optimizations):** Tile geometry tuning (`BM, BN, BK, TM, TN`), register-pressure reduction (`maxrregcount` / eliminating local memory spills), shared memory swizzling/padding, loop unrolling, PTX instruction interleaving (hiding `ld.shared` latency behind `fma`), vectorized load alignment.
   - **Tier 2 (Streak 4–7 — Algorithmic Changes):** Split-K / Stream-K GEMM for small-M/tall-skinny shapes, warp-level tiling & register-file double buffering, bit-interleaved / planar 4-bit memory layouts using fast bit-manipulation (`lop3` / `prmt` / magic float-bias unpacking instead of integer-to-float `cvt`), online-softmax register tiling rewrites, alternative rematerialization cost models.
   - **Tier 3 (Streak 8+ — Architectural Refactors):** Cross-op graph rewrites (fused QKV & Gate+Up projections, persistent kernels reducing launch overhead, layout-propagation passes avoiding transposes, custom mixed-granularity quantization formats, async software pipelining across stages).
3. **Implement & Verify:** Delegate implementation to `Codegen-SubAgent`, then correctness testing to `Verify-SubAgent`. If correctness fails after 2 fix attempts, revert immediately.
4. **Accept or Revert:**
   - **Accept** if primary metric improves by **>= 1.0%** (throughput/latency) OR peak VRAM drops by **>= 3.0%** with zero throughput regression and zero accuracy loss. Commit to git, log in `BENCHMARKS.csv` & `EXPERIMENTS.md`, and **reset `no_improve_streak = 0`**.
   - **Reject** otherwise: `git reset --hard` to last accepted commit, log the hypothesis and why it failed in `EXPERIMENTS.md`, and increment `no_improve_streak += 1`.

### Plateau Stopping Criterion (Anti-Local-Maximum Discipline — User-Calibrated 6–8h Schedule)
**User Directive Update (2026-12-24 17:32 EST):** Complete the full library (Phases 4 → 7) within **6–8 hours** WITHOUT reducing code quality, numerical accuracy, memory safety, or peak GTX 1080 compute/memory efficiency.

1. **Phase 3 (GEMM) — COMPLETE & CLOSED at `8a91932` / `578e70c`:** 25 iterations completed (`19` accepted, including >10 Tier 2 and >8 Tier 3 refactors, 0 spills, 66/66 cold-JIT tests + 380+ OOB canaries + 152/152 `sm_52` JIT PASS), reaching **96–97.7% FP32 compute roofline**, **91–93.5% Q4 Large compute roofline**, and **95–99.2% sustained GDDR5X STREAM bandwidth** on both NN and NT `M=1` Q4 decode. Advance immediately to **Phase 4**; do NOT run Iter 26+.
2. **Release-Mode Verification (Zero Quality Loss):** Always run heavy test/verification suites (`gemm_verify`, `xla-cpu-ref` property tests, finite-difference checks, FlashAttention & 100M model tests) with **`cargo test --release`** (cuts test runtime from ~13+ min to <30s with identical assertions, tolerances, OOB canaries, and `sm_52`/`sm_61` JIT gates) plus `cargo clippy --workspace --all-targets -- -D warnings`. Never weaken tolerances or skip verification gates.
3. **Roofline-First Implementation in Phases 4–7a:** Apply all proven GTX 1080 (`sm_61`) microarchitecture principles directly in the initial implementation (`<=128 regs` for 25% occ or `<=64 regs` for 50% occ, 0 spills, `v4` coalesced loads, `shfl.sync.down` warp reductions, bank-conflict-free SMEM, `<8 KB` I-cache discipline, fused epilogues, causal block skip in FlashAttention, vectorized fused Q4 AdamW) to avoid naive-baseline churn.
4. **Phase 7b (Full-Stack Optimization Loop) Stopping Criterion:** Focus directly on high-ROI Tier 2/3 full-stack wins (fused QKV & Gate+Up projections, FlashAttention register tiling & async staging, layout propagation, optimal rematerialization budget for max tokens/sec under 8 GB VRAM, launch-overhead reduction). Declare a verified plateau and exit Phase 7b when **ALL** of the following hold:
   - **`no_improve_streak >= 3`** consecutive verified attempts fail to clear the acceptance threshold (`>= 1.0%` tokens/sec OR `>= 3.0%` peak VRAM drop with zero throughput/accuracy regression) — OR a hard cap of **8 Phase 7b optimization iterations** is reached; AND
   - Phase 7b (together with Phase 7a) includes **at least 2 distinct Tier 2 (algorithmic) and at least 2 distinct Tier 3 (architectural) full-stack optimizations**; AND
   - `Profile-SubAgent` confirms all hot kernels & the end-to-end 100M 4-bit transformer training pipeline achieve **>= 85% of the GTX 1080 hardware roofline (compute or sustained bandwidth)** or documents the exact physical hardware ceiling, with peak VRAM efficiency well inside 8 GB and 100% passing `Verify-SubAgent` gates.

Once Phase 7 exits this loop at a verified plateau, set Line 1 of `.agent/STATE.md` to `STATUS: COMPLETE`, write a final summary report to `.agent/FINAL_REPORT.md`, commit everything cleanly, and terminate.
