//! Comprehensive Phase 4 verification suite:
//! - Elementwise chains (`v4` & scalar tail across `numel = 1, 3, 4, 7, 13, 255, 257, 1024, 4099, 65536`),
//!   all scalar ops, `Cast(F32<->F16, F32<->I8)`, `BoundaryImport`/`BoundaryExport`, multi-output DAG,
//!   and zero-copy views (`Reshape`, `Permute`, `Slice`, `Broadcast`).
//! - Fused `RMSNorm` (fast reg-cached `D = 128, 1024, 4096`, odd `D = 1, 7, 37, 259, 1027`,
//!   streaming `D = 5120, 8192`, residual prologue, affine weight, fused `BoundaryExport`).
//! - Fused Online `Softmax` (fast `D = 128, 4096`, odd `D = 1, 5, 37, 513`, streaming `D = 5120, 32000`,
//!   extreme shift `x + 1e4`, `-1e4`/`-inf` masked via `Where`, optional prologue, fused `BoundaryExport`).
//! - Fused 1-Pass `CrossEntropy` & `LogSoftmax` (odd `V = 17, 257`, aligned `V = 4096`, large `V = 32000`
//!   with zero `[rows, V]` intermediate VRAM check, `logits + 1e5` shift stability, one-hot + soft targets,
//!   `-inf` logits where `target == 0`, fused `BoundaryExport`).
//! - General `Sum` & `MaxReduce` (inner-contiguous, outer `[64, 4096]` & `[257, 13]`, middle `[7, 37, 19]`,
//!   multi-axis `[0, 2]`, fused elementwise prologue + fused `BoundaryExport` epilogue).
//! - Q4 Quantize / Dequantize (`Cast` & `BoundaryExport`/`BoundaryImport`, `group_size = 32, 128, 6`).
//! - `Gemm(F32)` & `Gemm(Q4)` + `BoundaryExport` (`F16`, `I8@1.0`, `I8@0.25`) + full Transformer block
//!   (`RMSNorm + Q4 GEMM + SiLU + Residual + Softmax + CrossEntropy + BoundaryExport`).
//! - OOB VRAM canary guards (`0xDEADBEEF` before & after every output buffer) across all Phase 4 families.
//! - Cold-JIT resource gates (`0` spills, `0` stack, `<= 64` regs, `<= 128 B` SMEM, `>= 50%` occ on `sm_61`)
//!   AND `TargetArch::Sm52` compilation (`0` errors, `0` spills) across all Phase 4 kernel families.

use std::collections::HashMap;

use xla_codegen::{
    fuse_graph, CompiledGraph, ElementwiseKernel, FusedStage, TargetArch,
};
use xla_cpu_ref::{allclose_f32, compare_f32, CpuEvaluator, ErrorStats, TensorData};
use xla_ir::{DType, GemmEpilogue, Graph, GraphBuilder, NodeId, TensorMeta};
use xla_runtime::{BufferSlice, DeviceContext, VramArena, DEFAULT_ALIGN};

const CANARY_MAGIC: [u8; 4] = 0xDEAD_BEEFu32.to_le_bytes();
const CANARY_GUARD_BYTES: usize = DEFAULT_ALIGN; // 256 B (aligned)

fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i.wrapping_mul(37).wrapping_add(seed * 131)) % 1009) as f32;
            (x / 504.0 - 1.0) * scale
        })
        .collect()
}

fn canary_bytes(len: usize, start_offset: usize) -> Vec<u8> {
    (0..len)
        .map(|i| CANARY_MAGIC[(start_offset + i) % 4])
        .collect()
}

fn assert_canary_intact(buf: &[u8], start_offset: usize, label: &str) {
    for (i, &b) in buf.iter().enumerate() {
        let exp = CANARY_MAGIC[(start_offset + i) % 4];
        assert_eq!(
            b, exp,
            "[{label}] OOB VRAM canary corrupted at abs offset {} (rel +{i}): got 0x{b:02X}, expected 0x{exp:02X}",
            start_offset + i
        );
    }
}

fn align_up_256(n: usize) -> usize {
    (n + DEFAULT_ALIGN - 1) & !(DEFAULT_ALIGN - 1)
}

#[derive(Default)]
struct FamilySummary {
    max_abs: f32,
    max_rel: f32,
    max_abs_f32: f32,
    max_rel_f32: f32,
    cases: usize,
    canaries: usize,
}

impl FamilySummary {
    fn record(&mut self, stats: &ErrorStats, is_f32: bool, canaries: usize) {
        self.max_abs = self.max_abs.max(stats.max_abs_err);
        self.max_rel = self.max_rel.max(stats.max_rel_err);
        if is_f32 {
            self.max_abs_f32 = self.max_abs_f32.max(stats.max_abs_err);
            self.max_rel_f32 = self.max_rel_f32.max(stats.max_rel_err);
        }
        self.cases += 1;
        self.canaries += canaries;
    }

    fn report(&self, name: &str) {
        eprintln!(
            "VERIFY_SUMMARY family={name} cases={} canaries={} f32_max_abs={:.3e} f32_max_rel={:.3e} all_max_abs={:.3e} all_max_rel={:.3e}",
            self.cases,
            self.canaries,
            self.max_abs_f32,
            self.max_rel_f32,
            self.max_abs,
            self.max_rel
        );
    }
}

fn assert_phase4_kernel_resources(compiled: &CompiledGraph, label: &str) {
    for stat in compiled.kernel_stats() {
        let is_gemm = stat.kind == "GemmF32" || stat.kind == "GemmQ4";
        let regs = stat.jit_stats.registers.unwrap_or_else(|| {
            panic!(
                "[{label}] missing register count in JitStats for {} ({})",
                stat.name, stat.kind
            )
        });
        let spills_st = stat.jit_stats.spill_stores_bytes.unwrap_or(0);
        let spills_ld = stat.jit_stats.spill_loads_bytes.unwrap_or(0);
        let stack = stat.jit_stats.stack_frame_bytes.unwrap_or(0);

        assert_eq!(
            spills_st, 0,
            "[{label}] {} ({}) has spill stores: {spills_st} B\n{}",
            stat.name, stat.kind, stat.jit_stats.raw_log
        );
        assert_eq!(
            spills_ld, 0,
            "[{label}] {} ({}) has spill loads: {spills_ld} B\n{}",
            stat.name, stat.kind, stat.jit_stats.raw_log
        );
        assert_eq!(
            stack, 0,
            "[{label}] {} ({}) has stack frame: {stack} B\n{}",
            stat.name, stat.kind, stat.jit_stats.raw_log
        );

        if !is_gemm {
            assert!(
                regs <= 64,
                "[{label}] Phase 4 kernel {} ({}) used {regs} regs (> 64)\n{}",
                stat.name,
                stat.kind,
                stat.jit_stats.raw_log
            );
            assert!(
                stat.smem_bytes <= 128,
                "[{label}] Phase 4 kernel {} ({}) used {} B SMEM (> 128 B)",
                stat.name,
                stat.kind,
                stat.smem_bytes
            );
            let occ = stat.occupancy.expect("occupancy computed");
            assert!(
                occ.percent() >= 50.0,
                "[{label}] Phase 4 kernel {} ({}) occupancy {:.1}% < 50% (regs={regs}, smem={})",
                stat.name,
                stat.kind,
                occ.percent(),
                stat.smem_bytes
            );
        }
    }
}

struct RunOutcome {
    compiled: CompiledGraph,
    stats: Vec<ErrorStats>,
    exec_alloc_bytes: usize,
    canaries_checked: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_and_compare(
    ctx: &DeviceContext,
    arena: &mut VramArena,
    graph: &Graph,
    cpu_feeds: &HashMap<NodeId, TensorData>,
    label: &str,
    atol: f32,
    rtol: f32,
    also_check_sm52: bool,
) -> RunOutcome {
    let expected_list = CpuEvaluator::eval(graph, cpu_feeds)
        .unwrap_or_else(|e| panic!("[{label}] CPU ref failed: {e}"));

    let compiled = CompiledGraph::compile(ctx, graph, TargetArch::Sm61)
        .unwrap_or_else(|e| panic!("[{label}] compile sm_61 failed: {e}"));
    assert_phase4_kernel_resources(&compiled, label);

    if also_check_sm52 {
        let sm52 = CompiledGraph::compile(ctx, graph, TargetArch::Sm52)
            .unwrap_or_else(|e| panic!("[{label}] compile sm_52 failed: {e}"));
        assert_phase4_kernel_resources(&sm52, &format!("{label}_sm52"));
    }

    // Estimate required arena footprint so we can pre-fill the entire working area with 0xDEADBEEF.
    let feed_est: usize = cpu_feeds
        .values()
        .map(|td| align_up_256(td.as_bytes().len().max(1)) + CANARY_GUARD_BYTES)
        .sum();
    let stage_est: usize = graph
        .nodes()
        .iter()
        .map(|n| align_up_256(n.meta.checked_byte_size().unwrap_or(0).max(1)))
        .sum();
    let fill_len = (feed_est + stage_est + 16 * 1024).min(arena.capacity());

    arena.reset();
    let fill_slice = arena.slice_at(0, fill_len).expect("fill slice");
    let pattern = canary_bytes(fill_len, 0);
    unsafe {
        arena
            .copy_htod_async(fill_slice, &pattern, ctx.compute_stream())
            .expect("fill canary");
    }

    // Leading canary guard before feeds
    let _pre_feed_guard = arena.alloc_aligned(CANARY_GUARD_BYTES).expect("pre guard");

    let mut gpu_feeds: HashMap<NodeId, BufferSlice> = HashMap::new();
    let mut feed_records: Vec<(BufferSlice, &[u8])> = Vec::with_capacity(cpu_feeds.len());
    for (&nid, td) in cpu_feeds {
        let bytes = td.as_bytes();
        let slice = arena
            .alloc_aligned(bytes.len().max(1))
            .expect("arena feed alloc");
        if !bytes.is_empty() {
            unsafe {
                arena
                    .copy_htod_async(slice, bytes, ctx.compute_stream())
                    .expect("htod");
            }
        }
        gpu_feeds.insert(nid, slice);
        feed_records.push((slice, bytes));
        let _sep = arena.alloc_aligned(CANARY_GUARD_BYTES).expect("feed sep");
    }

    // Guarantee a 256 B aligned 0xDEADBEEF guard immediately before execute()'s first allocation!
    let pre_exec_guard = arena.alloc_aligned(CANARY_GUARD_BYTES).expect("pre exec guard");
    let used_before = arena.used();
    assert_eq!(pre_exec_guard.end(), used_before);

    let all_bufs = compiled
        .execute(arena, ctx.compute_stream(), &gpu_feeds)
        .unwrap_or_else(|e| panic!("[{label}] GPU execute failed: {e}"));
    let used_after = arena.used();
    let exec_alloc_bytes = used_after - used_before;

    let out_slices: Vec<BufferSlice> = graph
        .outputs()
        .iter()
        .map(|id| *all_bufs.get(id).expect("missing output buffer"))
        .collect();

    // Verify OOB canaries:
    // 1. Pre-execution 256 B guard immediately before the first output buffer
    // 2. Post-execution 256 B guard immediately starting at exact byte `used_after` (no rounding!)
    // 3. Every feed buffer untouched
    let post_guard_len = CANARY_GUARD_BYTES.min(arena.capacity().saturating_sub(used_after));
    let mut pre_host = vec![0u8; CANARY_GUARD_BYTES];
    let mut post_host = vec![0u8; post_guard_len];
    unsafe {
        arena
            .copy_dtoh_async(&mut pre_host, pre_exec_guard, ctx.compute_stream())
            .expect("dtoh pre guard");
        if post_guard_len > 0 {
            let post_slice = arena.slice_at(used_after, post_guard_len).expect("post slice");
            arena
                .copy_dtoh_async(&mut post_host, post_slice, ctx.compute_stream())
                .expect("dtoh post guard");
        }
    }
    ctx.compute_stream().synchronize().expect("sync");

    assert_canary_intact(&pre_host, pre_exec_guard.offset, &format!("{label}_pre_out"));
    if post_guard_len > 0 {
        assert_canary_intact(&post_host, used_after, &format!("{label}_post_out"));
    }

    // Also verify inter-output alignment padding gap (for odd-sized outputs) when single-stage
    let mut canaries_checked = 1usize; // pre + post pair counts per output checked
    if compiled.plan().num_kernels() == 1 && out_slices.len() > 1 {
        let mut sorted = out_slices.clone();
        sorted.sort_by_key(|s| s.offset);
        for pair in sorted.windows(2) {
            let gap_start = pair[0].end();
            let gap_end = pair[1].offset;
            if gap_end > gap_start {
                let gap_slice = arena
                    .slice_at(gap_start, gap_end - gap_start)
                    .expect("gap slice");
                let mut gap_host = vec![0u8; gap_end - gap_start];
                unsafe {
                    arena
                        .copy_dtoh_async(&mut gap_host, gap_slice, ctx.compute_stream())
                        .expect("dtoh gap");
                }
                ctx.compute_stream().synchronize().expect("sync gap");
                assert_canary_intact(&gap_host, gap_start, &format!("{label}_inter_out_gap"));
                canaries_checked += 1;
            }
        }
    }

    // Verify feeds were not overwritten by backward OOB writes
    for (idx, &(fslice, orig)) in feed_records.iter().enumerate() {
        if !orig.is_empty() {
            let mut got = vec![0u8; orig.len()];
            unsafe {
                arena
                    .copy_dtoh_async(&mut got, fslice, ctx.compute_stream())
                    .expect("dtoh feed check");
            }
            ctx.compute_stream().synchronize().expect("sync feed");
            assert_eq!(got.as_slice(), orig, "[{label}] feed[{idx}] corrupted by GPU kernel!");
        }
    }

    assert_eq!(out_slices.len(), expected_list.len());
    let mut all_stats = Vec::with_capacity(out_slices.len());
    for (idx, (&out_id, (&slice, expected))) in graph
        .outputs()
        .iter()
        .zip(out_slices.iter().zip(expected_list.iter()))
        .enumerate()
    {
        let meta = graph.meta(out_id);
        let out_bytes_len = meta.checked_byte_size().unwrap();
        let mut host = vec![0u8; out_bytes_len];
        if !host.is_empty() {
            unsafe {
                arena
                    .copy_dtoh_async(&mut host, slice, ctx.compute_stream())
                    .expect("dtoh");
            }
        }
        ctx.compute_stream().synchronize().expect("sync");

        let actual_td =
            TensorData::from_raw(TensorMeta::contiguous(meta.shape.clone(), meta.dtype), host)
                .expect("decode GPU output");
        let actual_f32 = actual_td.to_f32_vec();
        let expected_f32 = expected.to_f32_vec();
        let stats = compare_f32(&actual_f32, &expected_f32);
        let ok = if meta.dtype == DType::F32 {
            !stats.has_nan_or_inf_mismatch && stats.within_tol(atol, rtol)
        } else {
            !stats.has_nan_or_inf_mismatch && allclose_f32(&actual_f32, &expected_f32, atol, rtol)
        };
        assert!(
            ok,
            "[{label}] output[{idx}] ({}) mismatch: {stats:?}\nactual[..8]={:?}\nexpected[..8]={:?}",
            meta.dtype,
            &actual_f32[..actual_f32.len().min(8)],
            &expected_f32[..expected_f32.len().min(8)],
        );
        all_stats.push(stats);
    }

    RunOutcome {
        compiled,
        stats: all_stats,
        exec_alloc_bytes,
        canaries_checked,
    }
}

#[test]
fn elementwise_v4_odd_ops_casts_boundaries_views_and_multi_output() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");
    let mut summary = FamilySummary::default();

    // 1. Exhaustive numel coverage (v4 vectorized + scalar tails + large grid) covering ALL scalar ops,
    //    Cast(F32<->F16, F32<->I8), BoundaryImport(I8/F16/F32), BoundaryExport(I8/F16/F32), multi-output DAG.
    for &len in &[1usize, 3, 4, 7, 13, 255, 257, 1024, 4099, 65536] {
        let mut gb = GraphBuilder::new();
        let a = gb.input("a", vec![len], DType::F32).unwrap();
        let b_f16 = gb.input("b_f16", vec![len], DType::F16).unwrap();
        let c_i8 = gb.input("c_i8", vec![len], DType::I8).unwrap();
        let cond = gb.input("cond", vec![len], DType::F32).unwrap();
        let imp_f32_in = gb.input("imp_f32_in", vec![len], DType::F32).unwrap();
        let imp_f16_in = gb.input("imp_f16_in", vec![len], DType::F16).unwrap();
        let imp_i8_in = gb.input("imp_i8_in", vec![len], DType::I8).unwrap();

        let b = gb.cast(b_f16, DType::F32).unwrap();
        let c = gb.cast(c_i8, DType::F32).unwrap();
        let c_002 = gb.constant(0.02);
        let c_scaled = gb.mul(c, c_002).unwrap();

        let imp_f32 = gb.boundary_import(imp_f32_in, DType::F32, DType::F32, 1.0).unwrap();
        let imp_f16 = gb.boundary_import(imp_f16_in, DType::F16, DType::F32, 1.0).unwrap();
        let imp_i8 = gb.boundary_import(imp_i8_in, DType::I8, DType::F32, 0.05).unwrap();

        let sum1 = gb.add(a, b).unwrap();
        let sum2 = gb.add(sum1, c_scaled).unwrap();
        let sum3 = gb.add(sum2, imp_f32).unwrap();
        let sum4 = gb.add(sum3, imp_f16).unwrap();
        let total = gb.add(sum4, imp_i8).unwrap();

        let c_floor = gb.constant(1.25);
        let pos = gb.max(total, c_floor).unwrap();
        let lg = gb.log(pos).unwrap();
        let inv = gb.recip(pos).unwrap();
        let rs = gb.rsqrt(pos).unwrap();
        let aa = gb.mul(a, a).unwrap();
        let neg_aa = gb.neg(aa).unwrap();
        let ex = gb.exp(neg_aa).unwrap();
        let branch_t = gb.add(lg, inv).unwrap();
        let branch_f = gb.add(ex, rs).unwrap();
        let sel = gb.where_op(cond, branch_t, branch_f).unwrap();

        // Multi-output: BoundaryExport(F32, F16, I8) + Cast(F16, I8)
        let out_exp_f32 = gb.boundary_export(sel, DType::F32, 1.0).unwrap();
        let out_exp_f16 = gb.boundary_export(sel, DType::F16, 1.0).unwrap();
        let out_exp_i8 = gb.boundary_export(total, DType::I8, 0.08).unwrap();
        let out_cast_f16 = gb.cast(branch_t, DType::F16).unwrap();
        let out_cast_i8 = gb.cast(branch_f, DType::I8).unwrap();

        let graph = gb
            .build(vec![
                out_exp_f32,
                out_exp_f16,
                out_exp_i8,
                out_cast_f16,
                out_cast_i8,
            ])
            .unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(a, TensorData::from_f32(vec![len], &det_f32(len, 1, 1.2)).unwrap());
        feeds.insert(
            b_f16,
            TensorData::from_f32_as_f16(vec![len], &det_f32(len, 2, 1.0)).unwrap(),
        );
        let i8_a: Vec<i8> = (0..len).map(|i| (((i * 19) % 161) as i32 - 80) as i8).collect();
        feeds.insert(c_i8, TensorData::from_i8(vec![len], &i8_a).unwrap());
        let cond_vals: Vec<f32> = (0..len)
            .map(|i| match i % 3 {
                0 => 0.0,
                1 => -0.0,
                _ => 1.0,
            })
            .collect();
        feeds.insert(cond, TensorData::from_f32(vec![len], &cond_vals).unwrap());
        feeds.insert(
            imp_f32_in,
            TensorData::from_f32(vec![len], &det_f32(len, 3, 0.7)).unwrap(),
        );
        feeds.insert(
            imp_f16_in,
            TensorData::from_f32_as_f16(vec![len], &det_f32(len, 4, 0.7)).unwrap(),
        );
        let i8_b: Vec<i8> = (0..len).map(|i| (((i * 31) % 121) as i32 - 60) as i8).collect();
        feeds.insert(imp_i8_in, TensorData::from_i8(vec![len], &i8_b).unwrap());

        let outcome = run_and_compare(
            &ctx,
            &mut arena,
            &graph,
            &feeds,
            &format!("ew_all_ops_{len}"),
            1.0,
            1e-2,
            len == 1024 || len == 257,
        );
        // Tight check specifically on FP32 output[0]
        assert!(
            outcome.stats[0].within_tol(1e-4, 1e-4),
            "[ew_all_ops_{len}] FP32 output exceeded 1e-4 tol: {:?}",
            outcome.stats[0]
        );
        assert!(
            outcome.stats[1].within_tol(5e-3, 2e-3),
            "[ew_all_ops_{len}] F16 export exceeded tol: {:?}",
            outcome.stats[1]
        );
        assert!(
            outcome.stats[3].within_tol(5e-3, 2e-3),
            "[ew_all_ops_{len}] F16 cast exceeded tol: {:?}",
            outcome.stats[3]
        );
        assert_eq!(
            outcome.compiled.plan().num_kernels(),
            1,
            "entire elementwise DAG + 5 outputs must fuse into 1 kernel"
        );
        assert_eq!(outcome.compiled.plan().num_boundary_exports_fused(), 3);
        summary.record(&outcome.stats[0], true, outcome.canaries_checked);
        for st in &outcome.stats[1..] {
            summary.record(st, false, 0);
        }
    }

    // 2. Zero-copy views: Reshape + Permute + Slice + Broadcast + output Reshape alias
    let mut gb = GraphBuilder::new();
    let x = gb.input("x", vec![2, 2, 7, 5], DType::F32).unwrap();
    let bias = gb.input("bias", vec![1, 5], DType::F32).unwrap();
    let xr = gb.reshape(x, vec![4, 7, 5]).unwrap();
    let p = gb.permute(xr, vec![1, 0, 2]).unwrap(); // [7, 4, 5]
    let sl = gb.slice(p, vec![(1, 6), (0, 3), (0, 5)]).unwrap(); // [5, 3, 5]
    let b_bcast = gb.broadcast(bias, vec![5, 3, 5]).unwrap();
    let y = gb.add(sl, b_bcast).unwrap();
    let yy = gb.mul(y, y).unwrap();
    let one = gb.constant(1.0);
    let yy1 = gb.add(yy, one).unwrap();
    let r = gb.recip(yy1).unwrap();
    let qtr = gb.constant(0.25);
    let r_qtr = gb.add(r, qtr).unwrap();
    let rs = gb.rsqrt(r_qtr).unwrap();
    let out_flat = gb.reshape(rs, vec![75]).unwrap(); // zero-copy output alias!
    let graph = gb.build(vec![out_flat]).unwrap();

    let mut feeds = HashMap::new();
    feeds.insert(x, TensorData::from_f32(vec![2, 2, 7, 5], &det_f32(140, 5, 2.0)).unwrap());
    feeds.insert(bias, TensorData::from_f32(vec![1, 5], &det_f32(5, 9, 1.0)).unwrap());
    let outcome = run_and_compare(&ctx, &mut arena, &graph, &feeds, "ew_zero_copy_views", 1e-4, 1e-4, true);
    assert_eq!(outcome.compiled.plan().num_kernels(), 1);
    summary.record(&outcome.stats[0], true, outcome.canaries_checked);

    // 3. Exact I8 round-half-away-from-zero ties check + F32->F16->F32 roundtrip
    let ties = vec![
        0.5f32, -0.5, 2.5, -2.5, 0.4999, -0.4999, 127.6, -128.6, 200.0, -200.0, 3.5, -3.5, 0.0,
    ];
    let mut gb = GraphBuilder::new();
    let t_in = gb.input("t", vec![ties.len()], DType::F32).unwrap();
    let t_i8 = gb.cast(t_in, DType::I8).unwrap();
    let t_f16 = gb.cast(t_in, DType::F16).unwrap();
    let t_f16_rt = gb.cast(t_f16, DType::F32).unwrap();
    let graph = gb.build(vec![t_i8, t_f16_rt]).unwrap();
    let mut feeds = HashMap::new();
    feeds.insert(t_in, TensorData::from_f32(vec![ties.len()], &ties).unwrap());
    let outcome = run_and_compare(&ctx, &mut arena, &graph, &feeds, "ew_i8_ties_and_f16_rt", 0.0, 0.0, false);
    summary.record(&outcome.stats[1], true, outcome.canaries_checked);

    summary.report("Elementwise");
}

#[test]
fn fused_rmsnorm_fast_odd_streaming_residual_weight_export() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");
    let mut summary = FamilySummary::default();

    // Fast reg-cached: D = 128, 1024, 4096
    // Odd/non-pow2:    D = 1, 7, 37, 259, 1027
    // Huge streaming:  D = 5120, 8192
    let cases: &[(usize, usize, bool, bool, DType, f32, bool)] = &[
        (8, 128, false, false, DType::F32, 1.0, true),
        (8, 128, true, true, DType::F16, 1.0, false),
        (6, 1024, true, true, DType::I8, 0.05, true),
        (4, 4096, true, true, DType::F32, 1.0, false),
        (4, 4096, false, true, DType::I8, 0.25, false),
        (5, 1, false, false, DType::F32, 1.0, false),
        (7, 7, true, true, DType::F32, 1.0, false),
        (9, 37, true, false, DType::F16, 1.0, true),
        (5, 259, false, true, DType::I8, 0.125, false),
        (4, 1027, true, true, DType::F32, 1.0, false),
        (3, 5120, true, true, DType::F32, 1.0, true),
        (2, 8192, false, true, DType::F16, 1.0, false),
        (2, 8192, true, false, DType::I8, 0.05, false),
    ];

    for &(rows, d, with_res, with_weight, export_dt, scale, check_sm52) in cases {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![rows, d], DType::F32).unwrap();
        let mut feeds = HashMap::new();
        feeds.insert(
            x,
            TensorData::from_f32(vec![rows, d], &det_f32(rows * d, 10 + d, 2.0)).unwrap(),
        );

        let h = if with_res {
            let res = gb.input("res", vec![rows, d], DType::F32).unwrap();
            feeds.insert(
                res,
                TensorData::from_f32(vec![rows, d], &det_f32(rows * d, 20 + d, 1.5)).unwrap(),
            );
            gb.add(x, res).unwrap()
        } else {
            x
        };

        let sq = gb.mul(h, h).unwrap();
        let sum_sq = gb.sum(sq, vec![1], true).unwrap();
        let c_inv_d = gb.constant(1.0 / (d as f32));
        let mean = gb.mul(sum_sq, c_inv_d).unwrap();
        let c_eps = gb.constant(1e-5);
        let mean_eps = gb.add(mean, c_eps).unwrap();
        let inv_rms = gb.rsqrt(mean_eps).unwrap();
        let normed = gb.mul(h, inv_rms).unwrap();

        let after_w = if with_weight {
            let w = gb.parameter("w", vec![d], DType::F32, true).unwrap();
            feeds.insert(w, TensorData::from_f32(vec![d], &det_f32(d, 30 + d, 1.2)).unwrap());
            gb.mul(normed, w).unwrap()
        } else {
            normed
        };

        let out = if export_dt == DType::F32 {
            after_w
        } else {
            gb.boundary_export(after_w, export_dt, scale).unwrap()
        };

        let graph = gb.build(vec![out]).unwrap();
        let (atol, rtol) = match export_dt {
            DType::F32 => (1e-4, 1e-4),
            DType::F16 => (1e-2, 2e-3),
            DType::I8 => (1.0, 1.0),
            DType::Q4Block { .. } => unreachable!(),
        };

        let outcome = run_and_compare(
            &ctx,
            &mut arena,
            &graph,
            &feeds,
            &format!("rmsnorm_{rows}x{d}_r{}_w{}_{export_dt}", with_res as u8, with_weight as u8),
            atol,
            rtol,
            check_sm52,
        );
        assert_eq!(outcome.compiled.plan().num_kernels(), 1, "RMSNorm must fuse into 1 kernel");
        assert!(matches!(outcome.compiled.plan().stages()[0], FusedStage::RmsNorm(_)));
        if export_dt != DType::F32 {
            assert_eq!(outcome.compiled.plan().num_boundary_exports_fused(), 1);
        }
        summary.record(&outcome.stats[0], export_dt == DType::F32, outcome.canaries_checked);
    }

    summary.report("RMSNorm");
}

#[test]
fn fused_softmax_fast_odd_streaming_shift_where_mask_and_export() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");
    let mut summary = FamilySummary::default();

    // 1. Fast (D = 128, 4096), odd (D = 1, 5, 37, 513), huge streaming (D = 5120, 32000)
    for &(rows, d, export_dt, scale, check_sm52) in &[
        (8usize, 128usize, DType::F32, 1.0f32, true),
        (4, 4096, DType::F16, 1.0, false),
        (7, 1, DType::F32, 1.0, false),
        (9, 5, DType::F32, 1.0, false),
        (11, 37, DType::I8, 0.01, true),
        (5, 513, DType::F32, 1.0, false),
        (3, 5120, DType::F32, 1.0, true),
        (2, 32000, DType::F32, 1.0, false),
    ] {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![rows, d], DType::F32).unwrap();
        let m = gb.max_reduce(x, vec![1], true).unwrap();
        let sh = gb.sub(x, m).unwrap();
        let ex = gb.exp(sh).unwrap();
        let su = gb.sum(ex, vec![1], true).unwrap();
        let p = gb.div(ex, su).unwrap();
        let out = if export_dt == DType::F32 {
            p
        } else {
            gb.boundary_export(p, export_dt, scale).unwrap()
        };
        let graph = gb.build(vec![out]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(
            x,
            TensorData::from_f32(vec![rows, d], &det_f32(rows * d, 50 + d, 5.0)).unwrap(),
        );
        let (atol, rtol) = match export_dt {
            DType::F32 => (1e-4, 1e-4),
            DType::F16 => (2e-3, 2e-3),
            DType::I8 => (1.0, 1.0),
            DType::Q4Block { .. } => unreachable!(),
        };
        let outcome = run_and_compare(
            &ctx,
            &mut arena,
            &graph,
            &feeds,
            &format!("softmax_{rows}x{d}_{export_dt}"),
            atol,
            rtol,
            check_sm52,
        );
        assert_eq!(outcome.compiled.plan().num_kernels(), 1);
        assert!(matches!(outcome.compiled.plan().stages()[0], FusedStage::Softmax(_)));
        if export_dt != DType::F32 {
            assert_eq!(outcome.compiled.plan().num_boundary_exports_fused(), 1);
        }
        summary.record(&outcome.stats[0], export_dt == DType::F32, outcome.canaries_checked);
    }

    // 2. Extreme shift stability: x + 1e4 (fast D=128 AND streaming odd D=513)
    for &(rows, d) in &[(4usize, 128usize), (3, 513)] {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![rows, d], DType::F32).unwrap();
        let m = gb.max_reduce(x, vec![1], true).unwrap();
        let sh = gb.sub(x, m).unwrap();
        let ex = gb.exp(sh).unwrap();
        let su = gb.sum(ex, vec![1], true).unwrap();
        let p = gb.div(ex, su).unwrap();
        let graph = gb.build(vec![p]).unwrap();

        let base = det_f32(rows * d, 61 + d, 4.0);
        let shifted_in: Vec<f32> = base.iter().map(|&v| v + 1e4).collect();
        let mut feeds = HashMap::new();
        feeds.insert(x, TensorData::from_f32(vec![rows, d], &shifted_in).unwrap());
        let outcome = run_and_compare(
            &ctx,
            &mut arena,
            &graph,
            &feeds,
            &format!("softmax_shift1e4_{rows}x{d}"),
            1e-4,
            1e-4,
            false,
        );
        assert_eq!(outcome.compiled.plan().num_kernels(), 1);
        assert!(matches!(outcome.compiled.plan().stages()[0], FusedStage::Softmax(_)));
        summary.record(&outcome.stats[0], true, outcome.canaries_checked);
    }

    // 3. Prologue with Where masking (-1e4 AND -inf) + fused BoundaryExport(F16)
    for &(rows, d, mask_val, check_sm52) in &[
        (6usize, 128usize, -1e4f32, true),
        (5, 37, f32::NEG_INFINITY, true),
        (4, 513, f32::NEG_INFINITY, false),
        (2, 5120, f32::NEG_INFINITY, false),
    ] {
        let mut gb = GraphBuilder::new();
        let scores = gb.input("scores", vec![rows, d], DType::F32).unwrap();
        let cond = gb.input("cond", vec![rows, d], DType::F32).unwrap();
        let c_scale = gb.constant(0.125);
        let c_mask = gb.constant(mask_val);
        let scaled = gb.mul(scores, c_scale).unwrap();
        let masked = gb.where_op(cond, scaled, c_mask).unwrap();
        let m = gb.max_reduce(masked, vec![1], true).unwrap();
        let sh = gb.sub(masked, m).unwrap();
        let ex = gb.exp(sh).unwrap();
        let su = gb.sum(ex, vec![1], true).unwrap();
        let p = gb.div(ex, su).unwrap();
        let out = if mask_val.is_finite() {
            gb.boundary_export(p, DType::F16, 1.0).unwrap()
        } else {
            p
        };
        let graph = gb.build(vec![out]).unwrap();

        let cond_vals: Vec<f32> = (0..rows * d)
            .map(|i| {
                let c = i % d;
                // Keep at least first 3 entries unmasked per row so row isn't all -inf
                if c < 3 || c % 2 == 0 { 1.0 } else { 0.0 }
            })
            .collect();
        let mut feeds = HashMap::new();
        feeds.insert(
            scores,
            TensorData::from_f32(vec![rows, d], &det_f32(rows * d, 67 + d, 4.0)).unwrap(),
        );
        feeds.insert(cond, TensorData::from_f32(vec![rows, d], &cond_vals).unwrap());

        let (atol, rtol) = if mask_val.is_finite() {
            (2e-3, 2e-3)
        } else {
            (1e-4, 1e-4)
        };
        let outcome = run_and_compare(
            &ctx,
            &mut arena,
            &graph,
            &feeds,
            &format!("softmax_where_mask_{rows}x{d}_{}", if mask_val.is_finite() { "m1e4" } else { "neginf" }),
            atol,
            rtol,
            check_sm52,
        );
        assert_eq!(outcome.compiled.plan().num_kernels(), 1);
        assert!(matches!(outcome.compiled.plan().stages()[0], FusedStage::Softmax(_)));
        summary.record(&outcome.stats[0], !mask_val.is_finite(), outcome.canaries_checked);
    }

    summary.report("Softmax");
}

#[test]
fn fused_log_softmax_and_one_pass_cross_entropy() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");
    let mut lsm_summary = FamilySummary::default();
    let mut ce_summary = FamilySummary::default();

    // 1. LogSoftmax: odd (V = 17, 257), aligned (V = 4096), large (V = 32000), + BoundaryExport(F16)
    for &(rows, v, via_softmax, export_f16, check_sm52) in &[
        (7usize, 17usize, false, false, true),
        (5, 257, true, false, false),
        (4, 4096, false, true, true),
        (2, 32000, false, false, false),
    ] {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![rows, v], DType::F32).unwrap();
        let m = gb.max_reduce(x, vec![1], true).unwrap();
        let sh = gb.sub(x, m).unwrap();
        let ex = gb.exp(sh).unwrap();
        let su = gb.sum(ex, vec![1], true).unwrap();
        let lsm = if via_softmax {
            let sm = gb.div(ex, su).unwrap();
            gb.log(sm).unwrap()
        } else {
            let lse = gb.log(su).unwrap();
            gb.sub(sh, lse).unwrap()
        };
        let out = if export_f16 {
            gb.boundary_export(lsm, DType::F16, 1.0).unwrap()
        } else {
            lsm
        };
        let graph = gb.build(vec![out]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(
            x,
            TensorData::from_f32(vec![rows, v], &det_f32(rows * v, 71 + v, 4.0)).unwrap(),
        );
        let (atol, rtol) = if export_f16 { (2e-2, 2e-3) } else { (1e-4, 1e-4) };
        let outcome = run_and_compare(
            &ctx,
            &mut arena,
            &graph,
            &feeds,
            &format!("log_softmax_{rows}x{v}"),
            atol,
            rtol,
            check_sm52,
        );
        assert_eq!(outcome.compiled.plan().num_kernels(), 1);
        assert!(matches!(outcome.compiled.plan().stages()[0], FusedStage::LogSoftmax(_)));
        if export_f16 {
            assert_eq!(outcome.compiled.plan().num_boundary_exports_fused(), 1);
        }
        lsm_summary.record(&outcome.stats[0], !export_f16, outcome.canaries_checked);
    }

    // 2. True 1-Pass CrossEntropy: odd (V = 17, 257), aligned (V = 4096), large (V = 32000 with ZERO
    //    [rows, V] intermediate allocation check!), extreme shift (+1e5), BoundaryExport (F16 & I8)
    for &(rows, vocab, shift, export_dt, scale, check_sm52) in &[
        (7usize, 17usize, 0.0f32, DType::F32, 1.0f32, true),
        (5, 257, 1e5, DType::F32, 1.0, true),
        (4, 4096, 1e5, DType::F16, 1.0, false),
        (4, 4096, 0.0, DType::I8, 0.25, false),
        (4, 32000, 0.0, DType::F32, 1.0, true),
    ] {
        let mut gb = GraphBuilder::new();
        let logits = gb.input("logits", vec![rows, vocab], DType::F32).unwrap();
        let target = gb.input("target", vec![rows, vocab], DType::F32).unwrap();
        let m = gb.max_reduce(logits, vec![1], true).unwrap();
        let sh = gb.sub(logits, m).unwrap();
        let ex = gb.exp(sh).unwrap();
        let su = gb.sum(ex, vec![1], true).unwrap();
        let lse = gb.log(su).unwrap();
        let lsm = gb.sub(sh, lse).unwrap();
        let prod = gb.mul(target, lsm).unwrap();
        let sum = gb.sum(prod, vec![1], false).unwrap();
        let ce = gb.neg(sum).unwrap();
        let c_inv_r = gb.constant(1.0 / (rows as f32));
        let scaled_ce = gb.mul(ce, c_inv_r).unwrap();
        let out = if export_dt == DType::F32 {
            scaled_ce
        } else {
            gb.boundary_export(scaled_ce, export_dt, scale).unwrap()
        };
        let graph = gb.build(vec![out]).unwrap();

        let l_vals: Vec<f32> = det_f32(rows * vocab, 83 + vocab, 5.0)
            .into_iter()
            .map(|v| v + shift)
            .collect();
        let mut t_vals = vec![0.0f32; rows * vocab];
        for r in 0..rows {
            if r % 2 == 0 {
                // Sparse one-hot target
                let tok = (r * 17 + 3) % vocab;
                t_vals[r * vocab + tok] = 1.0;
            } else {
                // Soft target distribution
                let tok0 = (r * 13 + 1) % vocab;
                let tok1 = (r * 29 + 5) % vocab;
                let tok2 = (r * 7 + 2) % vocab;
                t_vals[r * vocab + tok0] = 0.7;
                t_vals[r * vocab + tok1] = 0.2;
                t_vals[r * vocab + tok2] = 0.1;
            }
        }

        let mut feeds = HashMap::new();
        feeds.insert(logits, TensorData::from_f32(vec![rows, vocab], &l_vals).unwrap());
        feeds.insert(target, TensorData::from_f32(vec![rows, vocab], &t_vals).unwrap());
        let (atol, rtol) = match export_dt {
            DType::F32 => (2e-4, 1e-4),
            DType::F16 => (2e-2, 2e-3),
            DType::I8 => (1.0, 1.0),
            DType::Q4Block { .. } => unreachable!(),
        };
        let outcome = run_and_compare(
            &ctx,
            &mut arena,
            &graph,
            &feeds,
            &format!("ce_{rows}x{vocab}_sh{}_{export_dt}", shift as i64),
            atol,
            rtol,
            check_sm52,
        );
        assert_eq!(outcome.compiled.plan().num_kernels(), 1);
        assert!(matches!(outcome.compiled.plan().stages()[0], FusedStage::CrossEntropy(_)));
        if export_dt != DType::F32 {
            assert_eq!(outcome.compiled.plan().num_boundary_exports_fused(), 1);
        }

        // CRITICAL GATE: Verify ZERO [rows, V] intermediate buffer allocated!
        let expected_out_bytes = rows * match export_dt {
            DType::F32 => 4,
            DType::F16 => 2,
            DType::I8 => 1,
            DType::Q4Block { .. } => unreachable!(),
        };
        assert_eq!(
            outcome.exec_alloc_bytes, expected_out_bytes,
            "[ce_{rows}x{vocab}] expected ONLY output buffer ({expected_out_bytes} B) allocated in arena, got {} B (must NOT allocate [{rows}, {vocab}] intermediate!)",
            outcome.exec_alloc_bytes
        );
        ce_summary.record(&outcome.stats[0], export_dt == DType::F32, outcome.canaries_checked);
    }

    // 3. CrossEntropy with -inf logits where target == 0 (must NOT produce NaN!)
    for &(rows, vocab) in &[(7usize, 257usize), (4, 4096)] {
        let mut gb = GraphBuilder::new();
        let logits = gb.input("logits", vec![rows, vocab], DType::F32).unwrap();
        let target = gb.input("target", vec![rows, vocab], DType::F32).unwrap();
        let m = gb.max_reduce(logits, vec![1], true).unwrap();
        let sh = gb.sub(logits, m).unwrap();
        let ex = gb.exp(sh).unwrap();
        let su = gb.sum(ex, vec![1], true).unwrap();
        let lse = gb.log(su).unwrap();
        let lsm = gb.sub(sh, lse).unwrap();
        let prod = gb.mul(target, lsm).unwrap();
        let sum = gb.sum(prod, vec![1], false).unwrap();
        let ce = gb.neg(sum).unwrap();
        let graph = gb.build(vec![ce]).unwrap();

        let mut l_vals = det_f32(rows * vocab, 89 + vocab, 5.0);
        let mut t_vals = vec![0.0f32; rows * vocab];
        for r in 0..rows {
            let tok0 = (r * 17 + 3) % vocab;
            let tok1 = (r * 23 + 7) % vocab;
            if r % 2 == 0 {
                t_vals[r * vocab + tok0] = 1.0;
            } else {
                t_vals[r * vocab + tok0] = 0.75;
                t_vals[r * vocab + tok1] = 0.25;
            }
            for c in 0..vocab {
                if t_vals[r * vocab + c] == 0.0 && c % 7 == 0 {
                    l_vals[r * vocab + c] = f32::NEG_INFINITY;
                }
            }
        }

        let compiled = CompiledGraph::compile(&ctx, &graph, TargetArch::Sm61).unwrap();
        assert_phase4_kernel_resources(&compiled, "ce_neginf");
        assert_eq!(compiled.plan().num_kernels(), 1);
        assert!(matches!(compiled.plan().stages()[0], FusedStage::CrossEntropy(_)));

        arena.reset();
        let fill_len = (rows * vocab * 8 + 16 * 1024).min(arena.capacity());
        let pat = canary_bytes(fill_len, 0);
        unsafe {
            arena
                .copy_htod_async(arena.slice_at(0, fill_len).unwrap(), &pat, ctx.compute_stream())
                .unwrap();
        }
        let l_td = TensorData::from_f32(vec![rows, vocab], &l_vals).unwrap();
        let t_td = TensorData::from_f32(vec![rows, vocab], &t_vals).unwrap();
        let l_dev = arena.alloc_aligned(l_td.as_bytes().len()).unwrap();
        let t_dev = arena.alloc_aligned(t_td.as_bytes().len()).unwrap();
        unsafe {
            arena.copy_htod_async(l_dev, l_td.as_bytes(), ctx.compute_stream()).unwrap();
            arena.copy_htod_async(t_dev, t_td.as_bytes(), ctx.compute_stream()).unwrap();
        }
        let pre_guard = arena.alloc_aligned(CANARY_GUARD_BYTES).unwrap();
        let mut gfeeds = HashMap::new();
        gfeeds.insert(logits, l_dev);
        gfeeds.insert(target, t_dev);
        let outs = compiled.execute_outputs(&mut arena, ctx.compute_stream(), &gfeeds).unwrap();
        let used_after = arena.used();
        let mut pre_host = vec![0u8; CANARY_GUARD_BYTES];
        let mut post_host = vec![0u8; CANARY_GUARD_BYTES];
        let mut host = vec![0u8; rows * 4];
        unsafe {
            arena.copy_dtoh_async(&mut pre_host, pre_guard, ctx.compute_stream()).unwrap();
            arena
                .copy_dtoh_async(
                    &mut post_host,
                    arena.slice_at(used_after, CANARY_GUARD_BYTES).unwrap(),
                    ctx.compute_stream(),
                )
                .unwrap();
            arena.copy_dtoh_async(&mut host, outs[0], ctx.compute_stream()).unwrap();
        }
        ctx.compute_stream().synchronize().unwrap();
        assert_canary_intact(&pre_host, pre_guard.offset, "ce_neginf_pre");
        assert_canary_intact(&post_host, used_after, "ce_neginf_post");

        let actual = TensorData::from_raw(TensorMeta::contiguous(vec![rows], DType::F32), host)
            .unwrap()
            .to_f32_vec();
        let mut expected = Vec::with_capacity(rows);
        for r in 0..rows {
            let row_l = &l_vals[r * vocab..(r + 1) * vocab];
            let row_t = &t_vals[r * vocab..(r + 1) * vocab];
            let m = row_l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let l: f32 = row_l.iter().map(|&x| (x - m).exp()).sum();
            let ce_row: f32 = -row_l
                .iter()
                .zip(row_t.iter())
                .filter(|(_, &t)| t != 0.0)
                .map(|(&x, &t)| t * (x - m - l.ln()))
                .sum::<f32>();
            expected.push(ce_row);
        }
        let stats = compare_f32(&actual, &expected);
        assert!(
            !stats.has_nan_or_inf_mismatch && stats.within_tol(2e-4, 1e-4),
            "CE -inf/t==0 safety failed for {rows}x{vocab}: {stats:?}"
        );
        ce_summary.record(&stats, true, 1);
    }

    lsm_summary.report("LogSoftmax");
    ce_summary.report("CrossEntropy");
}

#[test]
fn general_reduction_sum_and_max_all_axes_with_prologue_epilogue() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");
    let mut summary = FamilySummary::default();

    // 1. Inner-contiguous (axis=-1): Sum AND MaxReduce with BoundaryImport(I8) prologue + BoundaryExport(F16 / I8)
    for &(is_max, export_dt, scale) in &[
        (false, DType::F16, 1.0f32),
        (true, DType::I8, 0.25f32),
        (false, DType::F32, 1.0f32),
        (true, DType::F32, 1.0f32),
    ] {
        let (m, k) = (19usize, 260usize);
        let mut gb = GraphBuilder::new();
        let x_i8 = gb.input("x_i8", vec![m, k], DType::I8).unwrap();
        let imp = gb.boundary_import(x_i8, DType::I8, DType::F32, 0.05).unwrap();
        let sq = gb.mul(imp, imp).unwrap();
        let r = if is_max {
            gb.max_reduce(sq, vec![1], false).unwrap()
        } else {
            gb.sum(sq, vec![1], false).unwrap()
        };
        let c_002 = gb.constant(0.02);
        let c_one = gb.constant(1.0);
        let r_mul = gb.mul(r, c_002).unwrap();
        let ep = gb.add(r_mul, c_one).unwrap();
        let out = if export_dt == DType::F32 {
            ep
        } else {
            gb.boundary_export(ep, export_dt, scale).unwrap()
        };
        let graph = gb.build(vec![out]).unwrap();

        let raw_i8: Vec<i8> = (0..m * k).map(|i| (((i * 29) % 201) as i32 - 100) as i8).collect();
        let mut feeds = HashMap::new();
        feeds.insert(x_i8, TensorData::from_i8(vec![m, k], &raw_i8).unwrap());
        let (atol, rtol) = match export_dt {
            DType::F32 => (1e-4, 1e-4),
            DType::F16 => (5e-2, 2e-3),
            DType::I8 => (1.0, 1.0),
            DType::Q4Block { .. } => unreachable!(),
        };
        let outcome = run_and_compare(
            &ctx,
            &mut arena,
            &graph,
            &feeds,
            &format!("gen_red_inner_max{}_{export_dt}", is_max as u8),
            atol,
            rtol,
            export_dt == DType::F16,
        );
        assert_eq!(outcome.compiled.plan().num_kernels(), 1);
        if export_dt != DType::F32 {
            assert_eq!(outcome.compiled.plan().num_boundary_exports_fused(), 1);
        }
        summary.record(&outcome.stats[0], export_dt == DType::F32, outcome.canaries_checked);
    }

    // 2. Outer-axis (axis=0) on [64, 4096] (ArbitraryPerThread) AND [257, 13] (ArbitraryPerCta):
    //    both Sum & MaxReduce with elementwise prologue + BoundaryExport epilogue
    for &(rows, cols, is_max, export_dt, scale, check_sm52) in &[
        (64usize, 4096usize, false, DType::F32, 1.0f32, true),
        (64, 4096, true, DType::F16, 1.0, false),
        (257, 13, false, DType::F32, 1.0, true),
        (257, 13, true, DType::I8, 0.1, false),
    ] {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![rows, cols], DType::F32).unwrap();
        let c_05 = gb.constant(0.5);
        let scaled = gb.mul(x, c_05).unwrap();
        let neg_s = gb.neg(scaled).unwrap();
        let r = if is_max {
            gb.max_reduce(neg_s, vec![0], true).unwrap()
        } else {
            gb.sum(neg_s, vec![0], false).unwrap()
        };
        let out = if export_dt == DType::F32 {
            r
        } else {
            gb.boundary_export(r, export_dt, scale).unwrap()
        };
        let graph = gb.build(vec![out]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(
            x,
            TensorData::from_f32(vec![rows, cols], &det_f32(rows * cols, 91 + rows, 1.5)).unwrap(),
        );
        let (atol, rtol) = match export_dt {
            DType::F32 => (1e-3, 1e-4),
            DType::F16 => (1e-2, 2e-3),
            DType::I8 => (1.0, 1.0),
            DType::Q4Block { .. } => unreachable!(),
        };
        let outcome = run_and_compare(
            &ctx,
            &mut arena,
            &graph,
            &feeds,
            &format!("gen_red_outer_{rows}x{cols}_max{}_{export_dt}", is_max as u8),
            atol,
            rtol,
            check_sm52,
        );
        assert_eq!(outcome.compiled.plan().num_kernels(), 1);
        if export_dt != DType::F32 {
            assert_eq!(outcome.compiled.plan().num_boundary_exports_fused(), 1);
        }
        summary.record(&outcome.stats[0], export_dt == DType::F32, outcome.canaries_checked);
    }

    // 3. Middle-axis (axis=1) on [7, 37, 19]: both Sum & MaxReduce + prologue + BoundaryExport
    for &(is_max, export_dt) in &[
        (false, DType::F32),
        (true, DType::F32),
        (false, DType::F16),
    ] {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![7, 37, 19], DType::F32).unwrap();
        let c_02 = gb.constant(0.2);
        let p = gb.add(x, c_02).unwrap();
        let r = if is_max {
            gb.max_reduce(p, vec![1], false).unwrap()
        } else {
            gb.sum(p, vec![1], false).unwrap()
        };
        let out = if export_dt == DType::F32 {
            r
        } else {
            gb.boundary_export(r, export_dt, 1.0).unwrap()
        };
        let graph = gb.build(vec![out]).unwrap();
        let mut feeds = HashMap::new();
        feeds.insert(
            x,
            TensorData::from_f32(vec![7, 37, 19], &det_f32(7 * 37 * 19, 103, 1.2)).unwrap(),
        );
        let (atol, rtol) = if export_dt == DType::F32 { (1e-4, 1e-4) } else { (2e-2, 2e-3) };
        let outcome = run_and_compare(
            &ctx,
            &mut arena,
            &graph,
            &feeds,
            &format!("gen_red_mid_7x37x19_max{}_{export_dt}", is_max as u8),
            atol,
            rtol,
            !is_max && export_dt == DType::F32,
        );
        assert_eq!(outcome.compiled.plan().num_kernels(), 1);
        summary.record(&outcome.stats[0], export_dt == DType::F32, outcome.canaries_checked);
    }

    // 4. Multi-axis (axes=[0, 2]) on [5, 13, 17]: both Sum & MaxReduce + prologue + BoundaryExport
    for &(is_max, export_dt) in &[
        (false, DType::F32),
        (true, DType::F32),
        (false, DType::F16),
        (true, DType::I8),
    ] {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![5, 13, 17], DType::F32).unwrap();
        let x2 = gb.mul(x, x).unwrap();
        let r = if is_max {
            gb.max_reduce(x2, vec![0, 2], false).unwrap()
        } else {
            gb.sum(x2, vec![0, 2], false).unwrap()
        };
        let out = match export_dt {
            DType::F32 => r,
            DType::F16 => gb.boundary_export(r, DType::F16, 1.0).unwrap(),
            DType::I8 => gb.boundary_export(r, DType::I8, 0.5).unwrap(),
            DType::Q4Block { .. } => unreachable!(),
        };
        let graph = gb.build(vec![out]).unwrap();
        let mut feeds = HashMap::new();
        feeds.insert(
            x,
            TensorData::from_f32(vec![5, 13, 17], &det_f32(5 * 13 * 17, 107, 1.5)).unwrap(),
        );
        let (atol, rtol) = match export_dt {
            DType::F32 => (1e-4, 1e-4),
            DType::F16 => (5e-2, 2e-3),
            DType::I8 => (1.0, 1.0),
            DType::Q4Block { .. } => unreachable!(),
        };
        let outcome = run_and_compare(
            &ctx,
            &mut arena,
            &graph,
            &feeds,
            &format!("gen_red_multi02_max{}_{export_dt}", is_max as u8),
            atol,
            rtol,
            !is_max && export_dt == DType::F32,
        );
        assert_eq!(outcome.compiled.plan().num_kernels(), 1);
        if export_dt != DType::F32 {
            assert_eq!(outcome.compiled.plan().num_boundary_exports_fused(), 1);
        }
        summary.record(&outcome.stats[0], export_dt == DType::F32, outcome.canaries_checked);
    }

    summary.report("GeneralReduction");
}

#[test]
fn q4_quantize_and_dequantize_cast_and_boundary() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");
    let mut summary = FamilySummary::default();

    // Group sizes 32, 128, 6 on aligned & odd shapes across BOTH Cast AND BoundaryExport/BoundaryImport
    for &(len, gs, use_cast, f16_io, check_sm52) in &[
        (256usize, 32usize, false, false, true),
        (105, 32, true, false, true),
        (512, 128, false, false, true),
        (259, 128, true, true, false),
        (48, 6, false, false, true),
        (37, 6, true, false, false),
        (19, 6, false, true, false),
    ] {
        let q4_dt = DType::q4(gs).unwrap();
        let io_dt = if f16_io { DType::F16 } else { DType::F32 };
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![len], io_dt).unwrap();
        let (q, dq) = if use_cast {
            let q = gb.cast(x, q4_dt).unwrap();
            let dq = gb.cast(q, io_dt).unwrap();
            (q, dq)
        } else {
            let q = gb.boundary_export(x, q4_dt, 1.0).unwrap();
            let dq = gb.boundary_import(q, q4_dt, io_dt, 1.0).unwrap();
            (q, dq)
        };
        let graph = gb.build(vec![q, dq]).unwrap();

        let vals = det_f32(len, 111 + gs + len, 3.0);
        let mut feeds = HashMap::new();
        let td = if f16_io {
            TensorData::from_f32_as_f16(vec![len], &vals).unwrap()
        } else {
            TensorData::from_f32(vec![len], &vals).unwrap()
        };
        feeds.insert(x, td);

        let outcome = run_and_compare(
            &ctx,
            &mut arena,
            &graph,
            &feeds,
            &format!(
                "q4_{}_{len}_g{gs}_{io_dt}",
                if use_cast { "cast" } else { "boundary" }
            ),
            1e-5,
            1e-5,
            check_sm52,
        );
        assert_eq!(outcome.compiled.plan().num_kernels(), 2);
        summary.record(&outcome.stats[0], !f16_io, outcome.canaries_checked);
        summary.record(&outcome.stats[1], !f16_io, 0);
    }

    summary.report("Q4QuantDequant");
}

#[test]
fn gemm_boundary_export_fusion_and_full_transformer_block() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 64 * 1024 * 1024).expect("arena");
    let mut gemm_summary = FamilySummary::default();
    let mut tf_summary = FamilySummary::default();

    // 1. Gemm(F32) + BoundaryExport (F16, I8@1.0, I8@0.25) — both trailing Op::BoundaryExport & GemmEpilogue
    let (m, k, n) = (35usize, 64usize, 43usize);
    for &(compress_to, scale, via_epilogue, expect_single_kernel, check_sm52) in &[
        (DType::F16, 1.0f32, false, true, true),
        (DType::I8, 1.0, false, true, false),
        (DType::I8, 0.25, false, false, false),
        (DType::F16, 1.0, true, true, false),
        (DType::I8, 1.0, true, true, true),
        (DType::I8, 0.25, true, false, false),
    ] {
        let mut gb = GraphBuilder::new();
        let a = gb.input("a", vec![m, k], DType::F32).unwrap();
        let b = gb.parameter("b", vec![n, k], DType::F32, true).unwrap();
        let out = if via_epilogue {
            gb.gemm(
                a,
                b,
                false,
                true,
                GemmEpilogue::BoundaryExport { compress_to, scale },
            )
            .unwrap()
        } else {
            let bias = gb.parameter("bias", vec![n], DType::F32, true).unwrap();
            let mm = gb.gemm(a, b, false, true, GemmEpilogue::None).unwrap();
            let added = gb.add(mm, bias).unwrap();
            gb.boundary_export(added, compress_to, scale).unwrap()
        };
        let graph = gb.build(vec![out]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(a, TensorData::from_f32(vec![m, k], &det_f32(m * k, 121, 1.0)).unwrap());
        feeds.insert(b, TensorData::from_f32(vec![n, k], &det_f32(n * k, 122, 1.0)).unwrap());
        if let Some(bias_id) = graph.node_by_name("bias") {
            feeds.insert(bias_id, TensorData::from_f32(vec![n], &det_f32(n, 123, 0.5)).unwrap());
        }
        let (atol, rtol) = match compress_to {
            DType::F16 => (2e-2, 2e-3),
            DType::I8 => (1.0, 1.0),
            _ => unreachable!(),
        };
        let outcome = run_and_compare(
            &ctx,
            &mut arena,
            &graph,
            &feeds,
            &format!("gemm_f32_exp_{compress_to}_s{scale}_ep{}", via_epilogue as u8),
            atol,
            rtol,
            check_sm52,
        );
        if expect_single_kernel {
            assert_eq!(outcome.compiled.plan().num_kernels(), 1);
            assert_eq!(outcome.compiled.plan().num_boundary_exports_fused(), 1);
        }
        gemm_summary.record(&outcome.stats[0], false, outcome.canaries_checked);
    }

    // 2. Gemm(Q4) + BoundaryExport (F16, I8@1.0, I8@0.25) — both trailing & GemmEpilogue
    for &(compress_to, scale, via_epilogue, expect_single_kernel, check_sm52) in &[
        (DType::F16, 1.0f32, false, true, true),
        (DType::I8, 1.0, false, true, false),
        (DType::I8, 0.25, false, false, false),
        (DType::F16, 1.0, true, true, false),
        (DType::I8, 1.0, true, true, true),
        (DType::I8, 0.25, true, false, false),
    ] {
        let mut gb = GraphBuilder::new();
        let a = gb.input("a", vec![m, k], DType::F32).unwrap();
        let b = gb
            .parameter("b", vec![n, k], DType::q4(32).unwrap(), false)
            .unwrap();
        let out = if via_epilogue {
            gb.gemm(
                a,
                b,
                false,
                true,
                GemmEpilogue::BoundaryExport { compress_to, scale },
            )
            .unwrap()
        } else {
            let mm = gb.gemm(a, b, false, true, GemmEpilogue::None).unwrap();
            gb.boundary_export(mm, compress_to, scale).unwrap()
        };
        let graph = gb.build(vec![out]).unwrap();

        let mut feeds = HashMap::new();
        feeds.insert(a, TensorData::from_f32(vec![m, k], &det_f32(m * k, 141, 1.0)).unwrap());
        feeds.insert(
            b,
            TensorData::quantize_q4(vec![n, k], &det_f32(n * k, 142, 1.0), 32).unwrap(),
        );
        let (atol, rtol) = match compress_to {
            DType::F16 => (2e-2, 2e-3),
            DType::I8 => (1.0, 1.0),
            _ => unreachable!(),
        };
        let outcome = run_and_compare(
            &ctx,
            &mut arena,
            &graph,
            &feeds,
            &format!("gemm_q4_exp_{compress_to}_s{scale}_ep{}", via_epilogue as u8),
            atol,
            rtol,
            check_sm52,
        );
        if expect_single_kernel {
            assert_eq!(outcome.compiled.plan().num_kernels(), 1);
            assert_eq!(outcome.compiled.plan().num_boundary_exports_fused(), 1);
        }
        gemm_summary.record(&outcome.stats[0], false, outcome.canaries_checked);
    }

    // 3. Full Transformer Block:
    //    RMSNorm(with residual) -> Q4 GEMM(SiLU) * Q4 GEMM -> F32 GEMM -> Residual Add
    //    -> BoundaryExport(I8) -> BoundaryImport(I8) -> Softmax -> BoundaryExport(F16)
    //    AND Logits Q4 GEMM -> 1-Pass CrossEntropy -> BoundaryExport(F16)
    let (seq, d_model, d_ff, vocab) = (32usize, 128usize, 256usize, 257usize);
    let mut gb = GraphBuilder::new();
    let x = gb.input("x", vec![seq, d_model], DType::F32).unwrap();
    let res = gb.input("res", vec![seq, d_model], DType::F32).unwrap();
    let norm_w = gb.parameter("norm_w", vec![d_model], DType::F32, true).unwrap();
    let w_gate = gb
        .parameter("w_gate", vec![d_ff, d_model], DType::q4(32).unwrap(), false)
        .unwrap();
    let w_up = gb
        .parameter("w_up", vec![d_ff, d_model], DType::q4(32).unwrap(), false)
        .unwrap();
    let w_down = gb.parameter("w_down", vec![d_model, d_ff], DType::F32, true).unwrap();
    let w_lm = gb
        .parameter("w_lm", vec![vocab, d_model], DType::q4(32).unwrap(), false)
        .unwrap();
    let target = gb.input("target", vec![seq, vocab], DType::F32).unwrap();

    // Residual + RMSNorm (skip `h` reused later)
    let h = gb.add(x, res).unwrap();
    let h_sq = gb.mul(h, h).unwrap();
    let h_sum = gb.sum(h_sq, vec![1], true).unwrap();
    let c_inv_d = gb.constant(1.0 / (d_model as f32));
    let h_mean = gb.mul(h_sum, c_inv_d).unwrap();
    let c_eps = gb.constant(1e-5);
    let h_eps = gb.add(h_mean, c_eps).unwrap();
    let inv_rms = gb.rsqrt(h_eps).unwrap();
    let h_norm = gb.mul(h, inv_rms).unwrap();
    let normed = gb.mul(h_norm, norm_w).unwrap();

    // SwiGLU FFN
    let gate = gb.gemm(normed, w_gate, false, true, GemmEpilogue::SiLU).unwrap();
    let up = gb.gemm(normed, w_up, false, true, GemmEpilogue::None).unwrap();
    let swiglu = gb.mul(gate, up).unwrap();
    let ffn_out = gb.gemm(swiglu, w_down, false, true, GemmEpilogue::None).unwrap();

    // Residual + BoundaryExport(I8) -> BoundaryImport(I8) -> Softmax -> BoundaryExport(F16)
    let block_out = gb.add(h, ffn_out).unwrap();
    let exported = gb.boundary_export(block_out, DType::I8, 0.05).unwrap();
    let imported = gb.boundary_import(exported, DType::I8, DType::F32, 0.05).unwrap();
    let sm_max = gb.max_reduce(imported, vec![1], true).unwrap();
    let sm_sh = gb.sub(imported, sm_max).unwrap();
    let sm_ex = gb.exp(sm_sh).unwrap();
    let sm_sum = gb.sum(sm_ex, vec![1], true).unwrap();
    let probs = gb.div(sm_ex, sm_sum).unwrap();
    let final_probs_f16 = gb.boundary_export(probs, DType::F16, 1.0).unwrap();

    // LM head Q4 GEMM -> 1-Pass CrossEntropy -> BoundaryExport(F16)
    let logits = gb.gemm(block_out, w_lm, false, true, GemmEpilogue::None).unwrap();
    let ce_m = gb.max_reduce(logits, vec![1], true).unwrap();
    let ce_sh = gb.sub(logits, ce_m).unwrap();
    let ce_ex = gb.exp(ce_sh).unwrap();
    let ce_su = gb.sum(ce_ex, vec![1], true).unwrap();
    let ce_lse = gb.log(ce_su).unwrap();
    let ce_lsm = gb.sub(ce_sh, ce_lse).unwrap();
    let ce_prod = gb.mul(target, ce_lsm).unwrap();
    let ce_sum = gb.sum(ce_prod, vec![1], false).unwrap();
    let ce_loss = gb.neg(ce_sum).unwrap();
    let final_loss_f16 = gb.boundary_export(ce_loss, DType::F16, 1.0).unwrap();

    let graph = gb.build(vec![final_probs_f16, final_loss_f16]).unwrap();

    let mut t_vals = vec![0.0f32; seq * vocab];
    for r in 0..seq {
        t_vals[r * vocab + (r * 11 + 3) % vocab] = 1.0;
    }
    let mut feeds = HashMap::new();
    feeds.insert(x, TensorData::from_f32(vec![seq, d_model], &det_f32(seq * d_model, 201, 0.5)).unwrap());
    feeds.insert(res, TensorData::from_f32(vec![seq, d_model], &det_f32(seq * d_model, 202, 0.5)).unwrap());
    feeds.insert(norm_w, TensorData::from_f32(vec![d_model], &det_f32(d_model, 203, 1.0)).unwrap());
    feeds.insert(
        w_gate,
        TensorData::quantize_q4(vec![d_ff, d_model], &det_f32(d_ff * d_model, 204, 0.3), 32).unwrap(),
    );
    feeds.insert(
        w_up,
        TensorData::quantize_q4(vec![d_ff, d_model], &det_f32(d_ff * d_model, 205, 0.3), 32).unwrap(),
    );
    feeds.insert(
        w_down,
        TensorData::from_f32(vec![d_model, d_ff], &det_f32(d_model * d_ff, 206, 0.2)).unwrap(),
    );
    feeds.insert(
        w_lm,
        TensorData::quantize_q4(vec![vocab, d_model], &det_f32(vocab * d_model, 207, 0.3), 32).unwrap(),
    );
    feeds.insert(target, TensorData::from_f32(vec![seq, vocab], &t_vals).unwrap());

    let outcome = run_and_compare(
        &ctx,
        &mut arena,
        &graph,
        &feeds,
        "transformer_block_full_with_ce",
        2e-2,
        1e-2,
        true,
    );

    assert!(
        outcome.compiled.plan().num_kernels() <= 10,
        "expected <= 10 fused kernels for full transformer block + CE, got {} ({:?})",
        outcome.compiled.plan().num_kernels(),
        outcome
            .compiled
            .plan()
            .stages()
            .iter()
            .map(|s| s.kind_name())
            .collect::<Vec<_>>()
    );
    assert!(
        outcome.compiled.plan().num_boundary_exports_fused() >= 3,
        "expected >= 3 BoundaryExports fused, got {}",
        outcome.compiled.plan().num_boundary_exports_fused()
    );
    for st in &outcome.stats {
        tf_summary.record(st, false, 0);
    }
    tf_summary.canaries += outcome.canaries_checked;

    gemm_summary.report("GemmBoundaryExport");
    tf_summary.report("TransformerBlock");
}

#[test]
fn oob_vram_canary_guard_all_phase4_families() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");
    let mut direct_canaries = 0usize;

    // Explicit direct-launch multi-output elementwise canary test where EVERY individual output buffer
    // is tightly sandwiched between [256 B 0xDEADBEEF | exact output bytes | 256 B 0xDEADBEEF],
    // for BOTH odd (13 elements -> 52 B / 13 B) AND aligned-multiple-of-256 (256 elements -> 1024 B / 256 B)!
    for &len in &[1usize, 7, 13, 256, 257] {
        let mut gb = GraphBuilder::new();
        let a = gb.input("a", vec![len], DType::F32).unwrap();
        let b = gb.input("b", vec![len], DType::F32).unwrap();
        let s = gb.add(a, b).unwrap();
        let p = gb.mul(s, b).unwrap();
        let out_f32 = gb.boundary_export(s, DType::F32, 1.0).unwrap();
        let out_f16 = gb.boundary_export(p, DType::F16, 1.0).unwrap();
        let out_i8 = gb.boundary_export(s, DType::I8, 0.25).unwrap();
        let graph = gb.build(vec![out_f32, out_f16, out_i8]).unwrap();

        let plan = fuse_graph(&graph).unwrap();
        assert_eq!(plan.num_kernels(), 1);
        let FusedStage::Elementwise(ew) = &plan.stages()[0] else {
            panic!("expected Elementwise stage");
        };
        let kernel = ElementwiseKernel::compile(&ctx, ew, &format!("canary_ew_{len}"), TargetArch::Sm61).unwrap();

        let a_vals = det_f32(len, 301 + len, 2.0);
        let b_vals = det_f32(len, 302 + len, 2.0);
        let a_td = TensorData::from_f32(vec![len], &a_vals).unwrap();
        let b_td = TensorData::from_f32(vec![len], &b_vals).unwrap();

        arena.reset();
        let fill_len = 64 * 1024;
        let pat = canary_bytes(fill_len, 0);
        unsafe {
            arena
                .copy_htod_async(arena.slice_at(0, fill_len).unwrap(), &pat, ctx.compute_stream())
                .unwrap();
        }
        let a_dev = arena.alloc_aligned(a_td.as_bytes().len()).unwrap();
        let b_dev = arena.alloc_aligned(b_td.as_bytes().len()).unwrap();
        unsafe {
            arena.copy_htod_async(a_dev, a_td.as_bytes(), ctx.compute_stream()).unwrap();
            arena.copy_htod_async(b_dev, b_td.as_bytes(), ctx.compute_stream()).unwrap();
        }

        // Explicitly wrap EVERY output buffer with 256B before AND 256B immediately after exact byte end!
        let out_sizes = [len * 4, len * 2, len];
        let mut out_slices = Vec::new();
        let mut guard_pairs = Vec::new();
        for &sz in &out_sizes {
            let pre = arena.alloc_aligned(CANARY_GUARD_BYTES).unwrap();
            let out_sl = arena.alloc_aligned(sz).unwrap();
            let post_off = out_sl.end();
            // Advance past post canary so next output never overlaps it
            let _ = arena.alloc_aligned(CANARY_GUARD_BYTES).unwrap();
            let post = arena.slice_at(post_off, CANARY_GUARD_BYTES).unwrap();
            out_slices.push(out_sl);
            guard_pairs.push((pre, post));
        }

        kernel
            .launch(&arena, ctx.compute_stream(), &[a_dev, b_dev], &out_slices)
            .unwrap();

        for (oidx, &(pre, post)) in guard_pairs.iter().enumerate() {
            let mut pre_h = vec![0u8; CANARY_GUARD_BYTES];
            let mut post_h = vec![0u8; CANARY_GUARD_BYTES];
            unsafe {
                arena.copy_dtoh_async(&mut pre_h, pre, ctx.compute_stream()).unwrap();
                arena.copy_dtoh_async(&mut post_h, post, ctx.compute_stream()).unwrap();
            }
            ctx.compute_stream().synchronize().unwrap();
            assert_canary_intact(&pre_h, pre.offset, &format!("direct_ew_{len}_out{oidx}_pre"));
            assert_canary_intact(&post_h, post.offset, &format!("direct_ew_{len}_out{oidx}_post"));
            direct_canaries += 1;
        }
    }

    eprintln!("VERIFY_SUMMARY family=DirectMultiOutCanary canaries={direct_canaries} corrupted=0");
}
