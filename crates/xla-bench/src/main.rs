//! GPU benchmark runner for XLA-for-1080 (`gemm_f32`, `gemm_q4_f32`, `phase4`, `phase5`, and `phase6`).
//!
//! Uses `xla-runtime::TimingEvent` on `StreamKind::Compute` with warmup iterations and
//! zero host synchronization inside the timed measurement window, plus a single upfront
//! `VramArena` / `ThreeRegionArena` allocation (zero hot-loop `cudaMalloc`).

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::process;

use xla_codegen::{
    compute_occupancy, CompiledGraph, EpilogueKind, FusedStage, GemmF32Config, GemmF32Kernel,
    GemmF32LaunchArgs, GemmQ4Config, GemmQ4Kernel, GemmQ4LaunchArgs, PlannedTrainingStep,
    TargetArch, TrainingPlanConfig,
};
use xla_ir::{
    differentiate, q4_layout, AutogradConfig, DType, DecoupleStrategy, GemmEpilogue, Graph,
    GraphBuilder, NodeId, Op,
};
use xla_runtime::{BufferSlice, DeviceContext, JitStats, StreamKind, TimingEvent, VramArena};

/// GTX 1080 base FP32 peak TFLOPS (2560 cores * 1.733 GHz * 2 FMA).
const GTX1080_PEAK_TFLOPS: f64 = 8.87;
/// GTX 1080 GDDR5X peak DRAM bandwidth (GB/s).
const GTX1080_PEAK_GBPS: f64 = 320.0;
/// GTX 1080 sustained DRAM STREAM bandwidth in CUDA P2 state (GB/s).
const GTX1080_P2_STREAM_GBPS: f64 = 238.0;
/// GTX 1080 sustained DRAM STREAM bandwidth in P0 state (GB/s).
const GTX1080_P0_STREAM_GBPS: f64 = 255.0;

const F32_SHAPES: &[(u32, u32, u32)] = &[
    (4096, 4096, 4096),
    (2048, 2048, 2048),
    (2048, 2048, 5504),
    (512, 4096, 4096),
    (128, 4096, 11008),
    (16, 4096, 4096),
];

const Q4_SHAPES: &[(u32, u32, u32)] = &[
    (4096, 4096, 4096),
    (2048, 2048, 2048),
    (2048, 2048, 5504),
    (512, 4096, 4096),
    (128, 4096, 4096),
    (32, 4096, 4096),
    (8, 4096, 4096),
    (1, 4096, 4096),
    (1, 4096, 11008),
];

#[derive(Debug, Clone)]
struct CliArgs {
    filter: String,
    csv: bool,
    warmup: u32,
    iters: u32,
    arch: Option<TargetArch>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            filter: "all".to_string(),
            csv: false,
            warmup: 5,
            iters: 20,
            arch: None,
        }
    }
}

fn parse_args() -> CliArgs {
    let mut cfg = CliArgs::default();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--filter" => {
                cfg.filter = args.next().unwrap_or_else(|| {
                    eprintln!("--filter requires a value (f32, q4, phase4, phase5, phase6, all, or substring)");
                    process::exit(2);
                });
            }
            "--csv" => cfg.csv = true,
            "--warmup" => {
                let v = args.next().unwrap_or_else(|| {
                    eprintln!("--warmup requires an integer");
                    process::exit(2);
                });
                cfg.warmup = v.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --warmup value: {v}");
                    process::exit(2);
                });
            }
            "--iters" => {
                let v = args.next().unwrap_or_else(|| {
                    eprintln!("--iters requires an integer");
                    process::exit(2);
                });
                cfg.iters = v.parse::<u32>().ok().filter(|&n| n > 0).unwrap_or_else(|| {
                    eprintln!("invalid --iters value (must be > 0): {v}");
                    process::exit(2);
                });
            }
            "--arch" => {
                let v = args.next().unwrap_or_else(|| {
                    eprintln!("--arch requires sm_61 or sm_52");
                    process::exit(2);
                });
                cfg.arch = Some(match v.as_str() {
                    "sm_61" => TargetArch::Sm61,
                    "sm_52" => TargetArch::Sm52,
                    other => {
                        eprintln!("unsupported --arch '{other}' (expected sm_61 or sm_52)");
                        process::exit(2);
                    }
                });
            }
            "-h" | "--help" => {
                println!(
                    "Usage: xla-bench [--filter f32|q4|phase4|phase5|phase6|all|<substr>] [--csv] [--warmup N] [--iters N] [--arch sm_61|sm_52]"
                );
                process::exit(0);
            }
            other => {
                eprintln!("unknown argument: {other}");
                process::exit(2);
            }
        }
    }
    cfg
}

#[derive(Debug, Clone)]
struct BenchRow {
    kernel: String,
    layout: &'static str,
    group_size: u32,
    m: u32,
    n: u32,
    k: u32,
    avg_ms: f64,
    tflops: f64,
    tflops_pct: f64,
    gbps: f64,
    gbps_pct: f64,
    vram_mb: f64,
    regs: u32,
    spills: u32,
    stack: u32,
    smem: u32,
    occ_pct: f64,
}

fn summarize_jit(
    stats: &JitStats,
    threads_per_block: u32,
    fallback_smem: u32,
) -> (u32, u32, u32, u32, f64) {
    let regs = stats.registers.unwrap_or(0);
    let spills = stats.spill_stores_bytes.unwrap_or(0) + stats.spill_loads_bytes.unwrap_or(0);
    let stack = stats.stack_frame_bytes.unwrap_or(0);
    let smem = stats.smem_bytes.unwrap_or(fallback_smem);
    let occ = compute_occupancy(TargetArch::Sm61, threads_per_block, regs, smem).percent();
    (regs, spills, stack, smem, occ)
}

fn matches_filter(filter: &str, category: &str, label: &str) -> bool {
    let f = filter.to_ascii_lowercase();
    f == "all" || f == category || label.to_ascii_lowercase().contains(&f)
}

fn fill_f32_bytes(num_elems: usize, val: f32) -> Vec<u8> {
    let bits = val.to_le_bytes();
    let mut buf = vec![0u8; num_elems * 4];
    let (chunks, _) = buf.as_chunks_mut::<4>();
    for chunk in chunks {
        chunk.copy_from_slice(&bits);
    }
    buf
}

fn fill_q4_bytes(num_elems: usize, group_size: usize) -> Vec<u8> {
    let layout = q4_layout(num_elems, group_size).expect("valid q4 layout");
    let mut buf = vec![0u8; layout.total_bytes];
    // Deterministic non-zero nibbles (low=10 => +2, high=5 => -3)
    for b in &mut buf[..layout.nibble_bytes] {
        *b = 0x5A;
    }
    let scale_bits = 0.0625f32.to_le_bytes();
    for blk in 0..layout.num_blocks {
        let off = layout.scales_offset + blk * 4;
        buf[off..off + 4].copy_from_slice(&scale_bits);
    }
    buf
}

fn run_f32_benchmarks(
    ctx: &DeviceContext,
    arena: &mut VramArena,
    arch: TargetArch,
    cli: &CliArgs,
    rows: &mut Vec<BenchRow>,
) -> Result<(), Box<dyn std::error::Error>> {
    let stream = ctx.stream(StreamKind::Compute);
    let start_ev = TimingEvent::new(ctx)?;
    let end_ev = TimingEvent::new(ctx)?;

    // Pre-allocate host fill buffer once for the largest F32 matrix (4096*11008 floats = 180 MB)
    let max_f32_elems: usize = F32_SHAPES
        .iter()
        .map(|&(m, n, k)| (m as usize * k as usize).max(k as usize * n as usize))
        .max()
        .unwrap_or(0);
    let host_init = fill_f32_bytes(max_f32_elems, 0.03125f32);

    for (transpose_rhs, layout) in [(false, "NN"), (true, "NT")] {
        let cfg = GemmF32Config::baseline(false, transpose_rhs, EpilogueKind::None, arch);
        let kernel = GemmF32Kernel::compile(ctx, cfg)?;

        for &(m, n, k) in F32_SHAPES {
            let label = format!("gemm_f32_{layout}_{m}x{n}x{k}");
            if !matches_filter(&cli.filter, "f32", &label) {
                continue;
            }
            let (jstats, threads_per_block, fallback_smem, _variant) =
                kernel.jit_stats_for(m, n, k, 1);
            let (regs, spills, stack, smem, occ_pct) =
                summarize_jit(jstats, threads_per_block, fallback_smem);

            arena.reset();
            let bytes_a = (m as usize) * (k as usize) * 4;
            let bytes_b = (k as usize) * (n as usize) * 4;
            let bytes_c = (m as usize) * (n as usize) * 4;

            let a_dev = arena.alloc_aligned(bytes_a)?;
            let b_dev = arena.alloc_aligned(bytes_b)?;
            let c_dev = arena.alloc_aligned(bytes_c)?;
            let peak_vram_mb = arena.used() as f64 / (1024.0 * 1024.0);

            unsafe {
                arena.copy_htod_async(a_dev, &host_init[..bytes_a], stream)?;
                arena.copy_htod_async(b_dev, &host_init[..bytes_b], stream)?;
            }
            arena.memset_zero_async(c_dev, stream)?;
            stream.synchronize()?;

            let args = GemmF32LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, None, m, n, k);

            for _ in 0..cli.warmup {
                kernel.launch(arena, stream, &args)?;
            }
            stream.synchronize()?;

            // Timed window: ZERO per-iteration host sync
            start_ev.record(stream)?;
            for _ in 0..cli.iters {
                kernel.launch(arena, stream, &args)?;
            }
            end_ev.record(stream)?;
            end_ev.synchronize()?;

            let total_ms = f64::from(TimingEvent::elapsed_ms(&start_ev, &end_ev)?);
            let avg_ms = total_ms / f64::from(cli.iters);
            let secs = avg_ms * 1e-3;
            let flops = 2.0 * f64::from(m) * f64::from(n) * f64::from(k);
            let tflops = flops / secs / 1e12;
            let total_bytes = (bytes_a + bytes_b + bytes_c) as f64;
            let gbps = total_bytes / secs / 1e9;

            rows.push(BenchRow {
                kernel: "gemm_f32".to_string(),
                layout,
                group_size: 0,
                m,
                n,
                k,
                avg_ms,
                tflops,
                tflops_pct: (tflops / GTX1080_PEAK_TFLOPS) * 100.0,
                gbps,
                gbps_pct: (gbps / GTX1080_PEAK_GBPS) * 100.0,
                vram_mb: peak_vram_mb,
                regs,
                spills,
                stack,
                smem,
                occ_pct,
            });
        }
    }

    Ok(())
}

fn run_q4_benchmarks(
    ctx: &DeviceContext,
    arena: &mut VramArena,
    arch: TargetArch,
    cli: &CliArgs,
    rows: &mut Vec<BenchRow>,
) -> Result<(), Box<dyn std::error::Error>> {
    let stream = ctx.stream(StreamKind::Compute);
    let start_ev = TimingEvent::new(ctx)?;
    let end_ev = TimingEvent::new(ctx)?;

    let max_a_elems: usize = Q4_SHAPES
        .iter()
        .map(|&(m, _, k)| (m as usize) * (k as usize))
        .max()
        .unwrap_or(0);
    let host_a = fill_f32_bytes(max_a_elems, 0.03125f32);

    for &group_size in &[32u32, 128u32] {
        for (transpose_rhs, layout) in [(true, "NT"), (false, "NN")] {
            let cfg = GemmQ4Config::baseline(group_size, transpose_rhs, EpilogueKind::None, arch);
            let kernel = GemmQ4Kernel::compile(ctx, cfg)?;

            for &(m, n, k) in Q4_SHAPES {
                let label = format!("gemm_q4_f32_{layout}_g{group_size}_{m}x{n}x{k}");
                if !matches_filter(&cli.filter, "q4", &label) {
                    continue;
                }
                let (jstats, threads_per_block, fallback_smem, _variant) =
                    kernel.jit_stats_for(m, n, k);
                let (regs, spills, stack, smem, occ_pct) =
                    summarize_jit(jstats, threads_per_block, fallback_smem);

                arena.reset();
                let bytes_a = (m as usize) * (k as usize) * 4;
                let b_elems = (k as usize) * (n as usize);
                let b_host = fill_q4_bytes(b_elems, group_size as usize);
                let bytes_b = b_host.len();
                let bytes_c = (m as usize) * (n as usize) * 4;

                let a_dev = arena.alloc_aligned(bytes_a)?;
                let b_dev = arena.alloc_aligned(bytes_b)?;
                let c_dev = arena.alloc_aligned(bytes_c)?;
                let peak_vram_mb = arena.used() as f64 / (1024.0 * 1024.0);

                unsafe {
                    arena.copy_htod_async(a_dev, &host_a[..bytes_a], stream)?;
                    arena.copy_htod_async(b_dev, &b_host, stream)?;
                }
                arena.memset_zero_async(c_dev, stream)?;
                stream.synchronize()?;

                let args = GemmQ4LaunchArgs::gemm_2d(a_dev, b_dev, c_dev, None, m, n, k);

                for _ in 0..cli.warmup {
                    kernel.launch(arena, stream, &args)?;
                }
                stream.synchronize()?;

                start_ev.record(stream)?;
                for _ in 0..cli.iters {
                    kernel.launch(arena, stream, &args)?;
                }
                end_ev.record(stream)?;
                end_ev.synchronize()?;

                let total_ms = f64::from(TimingEvent::elapsed_ms(&start_ev, &end_ev)?);
                let avg_ms = total_ms / f64::from(cli.iters);
                let secs = avg_ms * 1e-3;
                let flops = 2.0 * f64::from(m) * f64::from(n) * f64::from(k);
                let tflops = flops / secs / 1e12;
                let total_bytes = (bytes_a + bytes_b + bytes_c) as f64;
                let gbps = total_bytes / secs / 1e9;

                rows.push(BenchRow {
                    kernel: "gemm_q4_f32".to_string(),
                    layout,
                    group_size,
                    m,
                    n,
                    k,
                    avg_ms,
                    tflops,
                    tflops_pct: (tflops / GTX1080_PEAK_TFLOPS) * 100.0,
                    gbps,
                    gbps_pct: (gbps / GTX1080_PEAK_GBPS) * 100.0,
                    vram_mb: peak_vram_mb,
                    regs,
                    spills,
                    stack,
                    smem,
                    occ_pct,
                });
            }
        }
    }

    Ok(())
}

fn print_csv(rows: &[BenchRow]) {
    println!(
        "kernel,layout,group_size,m,n,k,latency_ms,tflops,pct_peak_tflops,dram_gbps,pct_peak_gbps,vram_mb,regs,spills_bytes,stack_bytes,smem_bytes,occ_sm61_pct"
    );
    for r in rows {
        println!(
            "{},{},{},{},{},{},{:.4},{:.4},{:.2},{:.2},{:.2},{:.2},{},{},{},{},{:.1}",
            r.kernel,
            r.layout,
            r.group_size,
            r.m,
            r.n,
            r.k,
            r.avg_ms,
            r.tflops,
            r.tflops_pct,
            r.gbps,
            r.gbps_pct,
            r.vram_mb,
            r.regs,
            r.spills,
            r.stack,
            r.smem,
            r.occ_pct
        );
    }
}

fn print_table(ctx: &DeviceContext, arch: TargetArch, cli: &CliArgs, rows: &[BenchRow]) {
    let props = ctx.props();
    println!(
        "XLA-for-1080 Benchmark | GPU: {} ({}, {} SMs, {:.1} GB VRAM) | target={} | warmup={} iters={}",
        props.name,
        props.target_arch(),
        props.sm_count,
        props.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        arch,
        cli.warmup,
        cli.iters
    );
    println!(
        "{:<11} {:<3} {:>4} {:<16} {:>9} {:>7} {:>6} {:>8} {:>6} {:>7} {:>4} {:>5} {:>5} {:>6} {:>6}",
        "Kernel",
        "Op",
        "Grp",
        "Shape (MxNxK)",
        "Time(ms)",
        "TFLOPS",
        "%Peak",
        "DRAM GB/s",
        "%BW",
        "VRAM MB",
        "Regs",
        "Spill",
        "Stack",
        "SMEM",
        "Occ%"
    );
    println!("{}", "-".repeat(122));
    for r in rows {
        let grp = if r.group_size == 0 {
            "-".to_string()
        } else {
            format!("g{}", r.group_size)
        };
        let shape = format!("{}x{}x{}", r.m, r.n, r.k);
        println!(
            "{:<11} {:<3} {:>4} {:<16} {:>9.4} {:>7.3} {:>5.1}% {:>8.1} {:>5.1}% {:>7.1} {:>4} {:>5} {:>5} {:>6} {:>5.1}%",
            r.kernel,
            r.layout,
            grp,
            shape,
            r.avg_ms,
            r.tflops,
            r.tflops_pct,
            r.gbps,
            r.gbps_pct,
            r.vram_mb,
            r.regs,
            r.spills,
            r.stack,
            r.smem,
            r.occ_pct
        );
    }
}

#[derive(Debug, Clone)]
struct Phase4Row {
    kernel: String,
    shape: String,
    num_kernels: usize,
    avg_ms: f64,
    eff_bytes: usize,
    eff_gbps: f64,
    pct_p2_stream: f64,
    pct_p0_stream: f64,
    pct_peak_gbps: f64,
    speedup: Option<f64>,
    vram_mb: f64,
    exec_alloc_bytes: usize,
    regs: u32,
    spills: u32,
    stack: u32,
    smem: u32,
    occ_pct: f64,
    note: String,
}

fn fill_f32_ramp_bytes(num_elems: usize, scale: f32, offset: f32) -> Vec<u8> {
    let mut buf = vec![0u8; num_elems * 4];
    let (chunks, _) = buf.as_chunks_mut::<4>();
    for (i, chunk) in chunks.iter_mut().enumerate() {
        let v = (((i.wrapping_mul(37)) % 1009) as f32 / 504.0 - 1.0) * scale + offset;
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    buf
}

fn fill_onehot_f32_bytes(rows: usize, cols: usize) -> Vec<u8> {
    let mut buf = vec![0u8; rows * cols * 4];
    let one = 1.0f32.to_le_bytes();
    for r in 0..rows {
        let tok = (r * 97 + 13) % cols;
        let off = (r * cols + tok) * 4;
        buf[off..off + 4].copy_from_slice(&one);
    }
    buf
}

fn time_single_stage_graph(
    ctx: &DeviceContext,
    arena: &mut VramArena,
    compiled: &CompiledGraph,
    feeds: &HashMap<NodeId, BufferSlice>,
    cli: &CliArgs,
) -> Result<(f64, usize, f64), Box<dyn std::error::Error>> {
    let stream = ctx.stream(StreamKind::Compute);
    let start_ev = TimingEvent::new(ctx)?;
    let end_ev = TimingEvent::new(ctx)?;

    let exec_mark = arena.checkpoint();
    compiled.execute(arena, stream, feeds)?;
    let exec_alloc_bytes = arena.used() - exec_mark;
    let peak_vram_mb = arena.used() as f64 / (1024.0 * 1024.0);

    for _ in 1..cli.warmup {
        arena.restore(exec_mark);
        compiled.execute(arena, stream, feeds)?;
    }
    stream.synchronize()?;

    // Timed window: ZERO per-iteration host sync
    start_ev.record(stream)?;
    for _ in 0..cli.iters {
        arena.restore(exec_mark);
        compiled.execute(arena, stream, feeds)?;
    }
    end_ev.record(stream)?;
    end_ev.synchronize()?;

    let total_ms = f64::from(TimingEvent::elapsed_ms(&start_ev, &end_ev)?);
    let avg_ms = total_ms / f64::from(cli.iters);
    Ok((avg_ms, exec_alloc_bytes, peak_vram_mb))
}

#[allow(clippy::too_many_arguments)]
fn phase4_row_from_compiled(
    kernel: String,
    shape: String,
    compiled: &CompiledGraph,
    avg_ms: f64,
    eff_bytes: usize,
    exec_alloc_bytes: usize,
    vram_mb: f64,
    speedup: Option<f64>,
    note: String,
) -> Phase4Row {
    let secs = avg_ms * 1e-3;
    let eff_gbps = (eff_bytes as f64) / secs / 1e9;
    let stat = &compiled.kernel_stats()[0];
    let (regs, spills, stack, smem, occ_pct) =
        summarize_jit(&stat.jit_stats, stat.threads_per_block, stat.smem_bytes);
    Phase4Row {
        kernel,
        shape,
        num_kernels: compiled.plan().num_kernels(),
        avg_ms,
        eff_bytes,
        eff_gbps,
        pct_p2_stream: (eff_gbps / GTX1080_P2_STREAM_GBPS) * 100.0,
        pct_p0_stream: (eff_gbps / GTX1080_P0_STREAM_GBPS) * 100.0,
        pct_peak_gbps: (eff_gbps / GTX1080_PEAK_GBPS) * 100.0,
        speedup,
        vram_mb,
        exec_alloc_bytes,
        regs,
        spills,
        stack,
        smem,
        occ_pct,
        note,
    }
}

fn run_phase4_benchmarks(
    ctx: &DeviceContext,
    arena: &mut VramArena,
    arch: TargetArch,
    cli: &CliArgs,
    rows: &mut Vec<Phase4Row>,
) -> Result<(), Box<dyn std::error::Error>> {
    let stream = ctx.stream(StreamKind::Compute);
    let start_ev = TimingEvent::new(ctx)?;
    let end_ev = TimingEvent::new(ctx)?;

    // Reusable 64 MiB host buffer (16,777,216 FP32 elements)
    const EW_ELEMS: usize = 16_777_216;
    let host_f32_a = fill_f32_ramp_bytes(EW_ELEMS, 2.0, 0.0);
    let host_f32_b = fill_f32_ramp_bytes(EW_ELEMS, 1.5, 0.25);

    // ------------------------------------------------------------------------
    // 1. Fused Elementwise Chain (v4): SiLU(x) * y + z (16,777,216 FP32 elems)
    //    Compare fused 1-kernel vs unfused 5-kernel (exp(-x), recip(1+t), x*t, *y, +z)
    // ------------------------------------------------------------------------
    let mut fused_ew_ms: Option<f64> = None;
    let mut unfused_ew_ms: Option<f64> = None;

    if matches_filter(&cli.filter, "phase4", "ew_silu_mul_add_unfused_5k") {
        let mut g1b = GraphBuilder::new();
        let x1 = g1b.input("x", vec![EW_ELEMS], DType::F32)?;
        let nx1 = g1b.neg(x1)?;
        let e1 = g1b.exp(nx1)?;
        let c1 = CompiledGraph::compile(ctx, &g1b.build(vec![e1])?, arch)?;

        let mut g2b = GraphBuilder::new();
        let t1_in = g2b.input("t1", vec![EW_ELEMS], DType::F32)?;
        let one = g2b.constant(1.0);
        let d2 = g2b.add(t1_in, one)?;
        let r2 = g2b.recip(d2)?;
        let c2 = CompiledGraph::compile(ctx, &g2b.build(vec![r2])?, arch)?;

        let mut g3b = GraphBuilder::new();
        let x3 = g3b.input("x", vec![EW_ELEMS], DType::F32)?;
        let t2_in = g3b.input("t2", vec![EW_ELEMS], DType::F32)?;
        let s3 = g3b.mul(x3, t2_in)?;
        let c3 = CompiledGraph::compile(ctx, &g3b.build(vec![s3])?, arch)?;

        let mut g4b = GraphBuilder::new();
        let t3_in = g4b.input("t3", vec![EW_ELEMS], DType::F32)?;
        let y4 = g4b.input("y", vec![EW_ELEMS], DType::F32)?;
        let p4 = g4b.mul(t3_in, y4)?;
        let c4 = CompiledGraph::compile(ctx, &g4b.build(vec![p4])?, arch)?;

        let mut g5b = GraphBuilder::new();
        let t4_in = g5b.input("t4", vec![EW_ELEMS], DType::F32)?;
        let z5 = g5b.input("z", vec![EW_ELEMS], DType::F32)?;
        let o5 = g5b.add(t4_in, z5)?;
        let c5 = CompiledGraph::compile(ctx, &g5b.build(vec![o5])?, arch)?;

        let stages = [&c1, &c2, &c3, &c4, &c5];
        for (i, st) in stages.iter().enumerate() {
            if st.plan().num_kernels() != 1 {
                return Err(format!("unfused stage {i} expected 1 kernel").into());
            }
        }

        arena.reset();
        let bytes = EW_ELEMS * 4;
        let x_dev = arena.alloc_aligned(bytes)?;
        let y_dev = arena.alloc_aligned(bytes)?;
        let z_dev = arena.alloc_aligned(bytes)?;
        unsafe {
            arena.copy_htod_async(x_dev, &host_f32_a, stream)?;
            arena.copy_htod_async(y_dev, &host_f32_b, stream)?;
            arena.copy_htod_async(z_dev, &host_f32_a, stream)?;
        }
        stream.synchronize()?;

        let exec_mark = arena.checkpoint();
        let f1 = HashMap::from([(x1, x_dev)]);
        let mut f2 = HashMap::new();
        let mut f3 = HashMap::from([(x3, x_dev)]);
        let mut f4 = HashMap::from([(y4, y_dev)]);
        let mut f5 = HashMap::from([(z5, z_dev)]);

        let mut run_once = |arena: &mut VramArena| -> Result<(), Box<dyn std::error::Error>> {
            arena.restore(exec_mark);
            let o1 = c1.execute_outputs(arena, stream, &f1)?[0];
            f2.insert(t1_in, o1);
            let o2 = c2.execute_outputs(arena, stream, &f2)?[0];
            f3.insert(t2_in, o2);
            let o3 = c3.execute_outputs(arena, stream, &f3)?[0];
            f4.insert(t3_in, o3);
            let o4 = c4.execute_outputs(arena, stream, &f4)?[0];
            f5.insert(t4_in, o4);
            let _o5 = c5.execute_outputs(arena, stream, &f5)?[0];
            Ok(())
        };

        run_once(arena)?;
        let exec_alloc_bytes = arena.used() - exec_mark;
        let peak_vram_mb = arena.used() as f64 / (1024.0 * 1024.0);

        for _ in 1..cli.warmup {
            run_once(arena)?;
        }
        stream.synchronize()?;

        start_ev.record(stream)?;
        for _ in 0..cli.iters {
            run_once(arena)?;
        }
        end_ev.record(stream)?;
        end_ev.synchronize()?;

        let avg_ms = f64::from(TimingEvent::elapsed_ms(&start_ev, &end_ev)?) / f64::from(cli.iters);
        unfused_ew_ms = Some(avg_ms);
        let secs = avg_ms * 1e-3;
        let eff_bytes = 4 * bytes; // Algorithmic 3R + 1W = 256 MiB
        let phys_bytes = (2 * 2 + 3 * 3) * bytes; // 2x(1R+1W) + 3x(2R+1W) = 13 * 64 MiB = 832 MiB
        let eff_gbps = (eff_bytes as f64) / secs / 1e9;
        let phys_gbps = (phys_bytes as f64) / secs / 1e9;

        let mut max_regs = 0u32;
        let mut tot_spills = 0u32;
        let mut max_stack = 0u32;
        let mut max_smem = 0u32;
        let mut min_occ = 100.0f64;
        for st in stages {
            let ks = &st.kernel_stats()[0];
            let (r, sp, stk, sm, occ) =
                summarize_jit(&ks.jit_stats, ks.threads_per_block, ks.smem_bytes);
            max_regs = max_regs.max(r);
            tot_spills += sp;
            max_stack = max_stack.max(stk);
            max_smem = max_smem.max(sm);
            min_occ = min_occ.min(occ);
        }

        rows.push(Phase4Row {
            kernel: "ew_silu_mul_add_5k".to_string(),
            shape: format!("{EW_ELEMS}"),
            num_kernels: 5,
            avg_ms,
            eff_bytes,
            eff_gbps,
            pct_p2_stream: (eff_gbps / GTX1080_P2_STREAM_GBPS) * 100.0,
            pct_p0_stream: (eff_gbps / GTX1080_P0_STREAM_GBPS) * 100.0,
            pct_peak_gbps: (eff_gbps / GTX1080_PEAK_GBPS) * 100.0,
            speedup: Some(1.0),
            vram_mb: peak_vram_mb,
            exec_alloc_bytes,
            regs: max_regs,
            spills: tot_spills,
            stack: max_stack,
            smem: max_smem,
            occ_pct: min_occ,
            note: format!("unfused 5k (phys={phys_gbps:.1}GB/s)"),
        });
    }

    if matches_filter(&cli.filter, "phase4", "ew_silu_mul_add_fused") {
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![EW_ELEMS], DType::F32)?;
        let y = gb.input("y", vec![EW_ELEMS], DType::F32)?;
        let z = gb.input("z", vec![EW_ELEMS], DType::F32)?;
        let neg_x = gb.neg(x)?;
        let exp_nx = gb.exp(neg_x)?;
        let one = gb.constant(1.0);
        let denom = gb.add(exp_nx, one)?;
        let sig = gb.recip(denom)?;
        let silu = gb.mul(x, sig)?;
        let prod = gb.mul(silu, y)?;
        let out = gb.add(prod, z)?;
        let graph = gb.build(vec![out])?;
        let compiled = CompiledGraph::compile(ctx, &graph, arch)?;
        if compiled.plan().num_kernels() != 1
            || !matches!(compiled.plan().stages()[0], FusedStage::Elementwise(_))
        {
            return Err("fused elementwise chain must compile to 1 Elementwise stage".into());
        }

        arena.reset();
        let bytes = EW_ELEMS * 4;
        let x_dev = arena.alloc_aligned(bytes)?;
        let y_dev = arena.alloc_aligned(bytes)?;
        let z_dev = arena.alloc_aligned(bytes)?;
        unsafe {
            arena.copy_htod_async(x_dev, &host_f32_a, stream)?;
            arena.copy_htod_async(y_dev, &host_f32_b, stream)?;
            arena.copy_htod_async(z_dev, &host_f32_a, stream)?;
        }
        stream.synchronize()?;

        let feeds = HashMap::from([(x, x_dev), (y, y_dev), (z, z_dev)]);
        let (avg_ms, exec_alloc_bytes, vram_mb) =
            time_single_stage_graph(ctx, arena, &compiled, &feeds, cli)?;
        fused_ew_ms = Some(avg_ms);
        let speedup = unfused_ew_ms.map(|u| u / avg_ms);
        let note = match speedup {
            Some(sp) => format!("v4 fused 1k ({sp:.2}x vs 5k)"),
            None => "v4 fused 1k".to_string(),
        };
        rows.push(phase4_row_from_compiled(
            "ew_silu_mul_add_1k".to_string(),
            format!("{EW_ELEMS}"),
            &compiled,
            avg_ms,
            4 * bytes,
            exec_alloc_bytes,
            vram_mb,
            speedup,
            note,
        ));
    }
    let _ = fused_ew_ms;

    // ------------------------------------------------------------------------
    // 2. Fused Single-Pass RMSNorm: [4096, 4096] FP32 & + BoundaryExport(I8)
    // ------------------------------------------------------------------------
    let mut rmsnorm_f32_ms: Option<f64> = None;
    for &(export_i8, name) in &[
        (false, "rmsnorm_f32"),
        (true, "rmsnorm_export_i8"),
    ] {
        if !matches_filter(&cli.filter, "phase4", name) {
            continue;
        }
        let (r, c) = (4096usize, 4096usize);
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![r, c], DType::F32)?;
        let w = gb.parameter("w", vec![c], DType::F32, true)?;
        let sq = gb.mul(x, x)?;
        let sum_sq = gb.sum(sq, vec![1], true)?;
        let c_inv_d = gb.constant(1.0 / (c as f32));
        let mean = gb.mul(sum_sq, c_inv_d)?;
        let c_eps = gb.constant(1e-5);
        let mean_eps = gb.add(mean, c_eps)?;
        let inv_rms = gb.rsqrt(mean_eps)?;
        let normed = gb.mul(x, inv_rms)?;
        let scaled = gb.mul(normed, w)?;
        let out = if export_i8 {
            gb.boundary_export(scaled, DType::I8, 0.05)?
        } else {
            scaled
        };
        let graph = gb.build(vec![out])?;
        let compiled = CompiledGraph::compile(ctx, &graph, arch)?;
        if compiled.plan().num_kernels() != 1
            || !matches!(compiled.plan().stages()[0], FusedStage::RmsNorm(_))
        {
            return Err(format!("{name} must compile to 1 RmsNorm stage").into());
        }

        arena.reset();
        let x_bytes = r * c * 4;
        let w_bytes = c * 4;
        let out_bytes = if export_i8 { r * c } else { r * c * 4 };
        let x_dev = arena.alloc_aligned(x_bytes)?;
        let w_dev = arena.alloc_aligned(w_bytes)?;
        unsafe {
            arena.copy_htod_async(x_dev, &host_f32_a[..x_bytes], stream)?;
            arena.copy_htod_async(w_dev, &host_f32_b[..w_bytes], stream)?;
        }
        stream.synchronize()?;

        let feeds = HashMap::from([(x, x_dev), (w, w_dev)]);
        let (avg_ms, exec_alloc_bytes, vram_mb) =
            time_single_stage_graph(ctx, arena, &compiled, &feeds, cli)?;
        let (speedup, note) = if export_i8 {
            let sp = rmsnorm_f32_ms.map(|base| base / avg_ms);
            let n = match sp {
                Some(s) => format!("1-pass+I8 ({s:.2}x vs F32)"),
                None => "1-pass+BoundaryExport(I8)".to_string(),
            };
            (sp, n)
        } else {
            rmsnorm_f32_ms = Some(avg_ms);
            (None, "1-pass reg-cached".to_string())
        };
        rows.push(phase4_row_from_compiled(
            name.to_string(),
            format!("{r}x{c}"),
            &compiled,
            avg_ms,
            x_bytes + w_bytes + out_bytes,
            exec_alloc_bytes,
            vram_mb,
            speedup,
            note,
        ));
    }

    // ------------------------------------------------------------------------
    // 3. Fused Online Softmax: [4096, 4096] (fast 1-pass) & [512, 32000] (stream)
    // ------------------------------------------------------------------------
    for &(r, c, name, is_streaming) in &[
        (4096usize, 4096usize, "softmax_fast_f32", false),
        (512usize, 32000usize, "softmax_stream_f32", true),
    ] {
        if !matches_filter(&cli.filter, "phase4", name) {
            continue;
        }
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![r, c], DType::F32)?;
        let m = gb.max_reduce(x, vec![1], true)?;
        let sh = gb.sub(x, m)?;
        let ex = gb.exp(sh)?;
        let su = gb.sum(ex, vec![1], true)?;
        let p = gb.div(ex, su)?;
        let graph = gb.build(vec![p])?;
        let compiled = CompiledGraph::compile(ctx, &graph, arch)?;
        if compiled.plan().num_kernels() != 1
            || !matches!(compiled.plan().stages()[0], FusedStage::Softmax(_))
        {
            return Err(format!("{name} must compile to 1 Softmax stage").into());
        }

        arena.reset();
        let bytes = r * c * 4;
        let x_dev = arena.alloc_aligned(bytes)?;
        unsafe {
            arena.copy_htod_async(x_dev, &host_f32_a[..bytes], stream)?;
        }
        stream.synchronize()?;

        let feeds = HashMap::from([(x, x_dev)]);
        let (avg_ms, exec_alloc_bytes, vram_mb) =
            time_single_stage_graph(ctx, arena, &compiled, &feeds, cli)?;
        let note = if is_streaming {
            let phys_gbps = (3.0 * bytes as f64) / (avg_ms * 1e-3) / 1e9;
            format!("2-pass online (phys={phys_gbps:.1}GB/s)")
        } else {
            "1-pass reg-cached".to_string()
        };
        rows.push(phase4_row_from_compiled(
            name.to_string(),
            format!("{r}x{c}"),
            &compiled,
            avg_ms,
            2 * bytes,
            exec_alloc_bytes,
            vram_mb,
            None,
            note,
        ));
    }

    // ------------------------------------------------------------------------
    // 4. Fused 1-Pass CrossEntropy: [512, 32000] logits + target (0 intermediate!)
    // ------------------------------------------------------------------------
    if matches_filter(&cli.filter, "phase4", "crossentropy_1pass") {
        let (r, v) = (512usize, 32000usize);
        let mut gb = GraphBuilder::new();
        let logits = gb.input("logits", vec![r, v], DType::F32)?;
        let target = gb.input("target", vec![r, v], DType::F32)?;
        let m = gb.max_reduce(logits, vec![1], true)?;
        let sh = gb.sub(logits, m)?;
        let ex = gb.exp(sh)?;
        let su = gb.sum(ex, vec![1], true)?;
        let lse = gb.log(su)?;
        let lsm = gb.sub(sh, lse)?;
        let prod = gb.mul(target, lsm)?;
        let sum = gb.sum(prod, vec![1], false)?;
        let ce = gb.neg(sum)?;
        let graph = gb.build(vec![ce])?;
        let compiled = CompiledGraph::compile(ctx, &graph, arch)?;
        if compiled.plan().num_kernels() != 1
            || !matches!(compiled.plan().stages()[0], FusedStage::CrossEntropy(_))
        {
            return Err("crossentropy_1pass must compile to 1 CrossEntropy stage".into());
        }

        arena.reset();
        let in_bytes = r * v * 4;
        let out_bytes = r * 4;
        let target_host = fill_onehot_f32_bytes(r, v);
        let l_dev = arena.alloc_aligned(in_bytes)?;
        let t_dev = arena.alloc_aligned(in_bytes)?;
        unsafe {
            arena.copy_htod_async(l_dev, &host_f32_a[..in_bytes], stream)?;
            arena.copy_htod_async(t_dev, &target_host, stream)?;
        }
        stream.synchronize()?;

        let feeds = HashMap::from([(logits, l_dev), (target, t_dev)]);
        let (avg_ms, exec_alloc_bytes, vram_mb) =
            time_single_stage_graph(ctx, arena, &compiled, &feeds, cli)?;
        if exec_alloc_bytes != out_bytes {
            return Err(format!(
                "CrossEntropy allocated {exec_alloc_bytes} B instead of {out_bytes} B (must have 0 [{r},{v}] intermediate!)"
            )
            .into());
        }
        rows.push(phase4_row_from_compiled(
            "crossentropy_1pass".to_string(),
            format!("{r}x{v}"),
            &compiled,
            avg_ms,
            2 * in_bytes + out_bytes,
            exec_alloc_bytes,
            vram_mb,
            None,
            format!("1-pass (m,l,T,S), alloc={exec_alloc_bytes}B"),
        ));
    }

    // ------------------------------------------------------------------------
    // 5. General Warp-Shuffle Sum: inner [4096, 4096] axis=-1 & outer [64, 4096] axis=0
    // ------------------------------------------------------------------------
    for &(r, c, axis, name, desc) in &[
        (4096usize, 4096usize, 1usize, "sum_inner_f32", "axis=-1 warp-shfl"),
        (64usize, 4096usize, 0usize, "sum_outer_f32", "axis=0 outer"),
    ] {
        if !matches_filter(&cli.filter, "phase4", name) {
            continue;
        }
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![r, c], DType::F32)?;
        let out = gb.sum(x, vec![axis], false)?;
        let graph = gb.build(vec![out])?;
        let compiled = CompiledGraph::compile(ctx, &graph, arch)?;
        if compiled.plan().num_kernels() != 1
            || !matches!(compiled.plan().stages()[0], FusedStage::GeneralReduction(_))
        {
            return Err(format!("{name} must compile to 1 GeneralReduction stage").into());
        }

        arena.reset();
        let in_bytes = r * c * 4;
        let out_bytes = (if axis == 1 { r } else { c }) * 4;
        let x_dev = arena.alloc_aligned(in_bytes)?;
        unsafe {
            arena.copy_htod_async(x_dev, &host_f32_a[..in_bytes], stream)?;
        }
        stream.synchronize()?;

        let feeds = HashMap::from([(x, x_dev)]);
        let (avg_ms, exec_alloc_bytes, vram_mb) =
            time_single_stage_graph(ctx, arena, &compiled, &feeds, cli)?;
        rows.push(phase4_row_from_compiled(
            name.to_string(),
            format!("{r}x{c}"),
            &compiled,
            avg_ms,
            in_bytes + out_bytes,
            exec_alloc_bytes,
            vram_mb,
            None,
            desc.to_string(),
        ));
    }

    Ok(())
}

fn print_phase4_csv(rows: &[Phase4Row]) {
    println!(
        "kernel,shape,num_kernels,latency_ms,eff_mb,eff_gbps,pct_p2_stream,pct_p0_stream,pct_peak_gbps,speedup,vram_mb,exec_alloc_bytes,regs,spills_bytes,stack_bytes,smem_bytes,occ_sm61_pct,note"
    );
    for r in rows {
        let sp = r
            .speedup
            .map_or_else(|| "-".to_string(), |v| format!("{v:.3}"));
        println!(
            "{},{},{},{:.4},{:.2},{:.2},{:.1},{:.1},{:.1},{},{:.2},{},{},{},{},{},{:.1},\"{}\"",
            r.kernel,
            r.shape,
            r.num_kernels,
            r.avg_ms,
            r.eff_bytes as f64 / 1e6,
            r.eff_gbps,
            r.pct_p2_stream,
            r.pct_p0_stream,
            r.pct_peak_gbps,
            sp,
            r.vram_mb,
            r.exec_alloc_bytes,
            r.regs,
            r.spills,
            r.stack,
            r.smem,
            r.occ_pct,
            r.note
        );
    }
}

fn print_phase4_table(ctx: &DeviceContext, arch: TargetArch, cli: &CliArgs, rows: &[Phase4Row]) {
    let props = ctx.props();
    println!(
        "XLA-for-1080 Phase 4 Benchmark | GPU: {} ({}, {} SMs, {:.1} GB VRAM) | target={} | warmup={} iters={}",
        props.name,
        props.target_arch(),
        props.sm_count,
        props.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        arch,
        cli.warmup,
        cli.iters
    );
    println!(
        "Ref BW: P2 sustained STREAM={:.0} GB/s | P0 STREAM={:.0} GB/s | GDDR5X peak={:.0} GB/s",
        GTX1080_P2_STREAM_GBPS, GTX1080_P0_STREAM_GBPS, GTX1080_PEAK_GBPS
    );
    println!(
        "{:<20} {:<11} {:>2} {:>8} {:>7} {:>8} {:>6} {:>6} {:>6} {:>7} {:>4} {:>5} {:>5} {:>5} {:>6}  Notes",
        "Kernel",
        "Shape",
        "K",
        "Time(ms)",
        "Eff MB",
        "Eff GB/s",
        "%P2",
        "%P0",
        "%Peak",
        "VRAM MB",
        "Regs",
        "Spill",
        "Stack",
        "SMEM",
        "Occ%"
    );
    println!("{}", "-".repeat(142));
    for r in rows {
        println!(
            "{:<20} {:<11} {:>2} {:>8.4} {:>7.2} {:>8.1} {:>5.1}% {:>5.1}% {:>5.1}% {:>7.1} {:>4} {:>5} {:>5} {:>5} {:>5.1}%  {}",
            r.kernel,
            r.shape,
            r.num_kernels,
            r.avg_ms,
            r.eff_bytes as f64 / 1e6,
            r.eff_gbps,
            r.pct_p2_stream,
            r.pct_p0_stream,
            r.pct_peak_gbps,
            r.vram_mb,
            r.regs,
            r.spills,
            r.stack,
            r.smem,
            r.occ_pct,
            r.note
        );
    }
}

fn is_phase4_filter(filter: &str) -> bool {
    let f = filter.to_ascii_lowercase();
    f == "phase4"
        || f.contains("phase4")
        || f.contains("ew_")
        || f.contains("silu")
        || f.contains("rmsnorm")
        || f.contains("softmax")
        || f.contains("crossentropy")
        || f.contains("sum_")
}

fn is_phase5_filter(filter: &str) -> bool {
    let f = filter.to_ascii_lowercase();
    f == "phase5"
        || f.contains("phase5")
        || f.contains("autograd")
        || f.contains("pretrain_ste")
        || f.contains("qlora")
        || f.contains("pipeline_stage")
}

fn is_phase6_filter(filter: &str) -> bool {
    let f = filter.to_ascii_lowercase();
    f == "phase6"
        || f.contains("phase6")
        || f.contains("remat")
        || f.contains("planned")
        || f.contains("3region")
}

// ============================================================================
// Phase 5: Decoupled Reverse-Mode Autograd Benchmarks (Zero-Bubble F / B / W)
// ============================================================================

#[derive(Debug, Clone, Default)]
struct StageTypeStat {
    count: usize,
    max_regs: u32,
    min_occ_pct: f64,
    total_spills: u32,
    max_stack: u32,
    max_smem: u32,
}

#[derive(Debug, Clone)]
struct Phase5Row {
    benchmark: String,
    phase_part: &'static str,
    shape: String,
    raw_ir_nodes: usize,
    dce_ir_nodes: usize,
    num_kernels: usize,
    q4_gemms: usize,
    f32_gemms: usize,
    q4_dequants: usize,
    boundary_fused: usize,
    median_ms: f64,
    gflops: f64,
    tflops: f64,
    pct_peak: f64,
    vram_mb: f64,
    max_regs: u32,
    min_occ_pct: f64,
    total_spills: u32,
    note: String,
}

#[derive(Debug, Clone)]
struct Phase5BenchSummary {
    name: String,
    stage_stats: BTreeMap<&'static str, StageTypeStat>,
    stage_list_fwd: Vec<String>,
    stage_list_dx: Vec<String>,
    stage_list_dw: Vec<String>,
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    if n % 2 == 1 {
        samples[n / 2]
    } else {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    }
}

fn build_rmsnorm(
    gb: &mut GraphBuilder,
    x: NodeId,
    gamma: NodeId,
    d: usize,
) -> Result<NodeId, Box<dyn std::error::Error>> {
    let sq = gb.mul(x, x)?;
    let sum_sq = gb.sum(sq, vec![1], true)?;
    let inv_d = gb.constant(1.0 / (d as f32));
    let mean = gb.mul(sum_sq, inv_d)?;
    let eps = gb.constant(1e-5);
    let mean_eps = gb.add(mean, eps)?;
    let inv_rms = gb.rsqrt(mean_eps)?;
    let normed = gb.mul(x, inv_rms)?;
    let out = gb.mul(normed, gamma)?;
    Ok(out)
}

fn build_silu(gb: &mut GraphBuilder, x: NodeId) -> Result<NodeId, Box<dyn std::error::Error>> {
    let neg_x = gb.neg(x)?;
    let exp_nx = gb.exp(neg_x)?;
    let one = gb.constant(1.0);
    let denom = gb.add(exp_nx, one)?;
    let sig = gb.recip(denom)?;
    let out = gb.mul(x, sig)?;
    Ok(out)
}

fn bind_graph_feeds(
    graph: &Graph,
    named: &HashMap<String, BufferSlice>,
) -> Result<HashMap<NodeId, BufferSlice>, Box<dyn std::error::Error>> {
    let mut out = HashMap::new();
    for node in graph.nodes() {
        if let Op::Input { name } | Op::Parameter { name, .. } = &node.op {
            let slice = named.get(name).copied().ok_or_else(|| {
                format!("missing device feed for '{}' (node {:?})", name, node.id)
            })?;
            out.insert(node.id, slice);
        }
    }
    Ok(out)
}

fn compiled_gemm_gflops(compiled: &CompiledGraph) -> f64 {
    let mut flops = 0.0f64;
    for stage in compiled.plan().stages() {
        if let FusedStage::Gemm(g) = stage {
            flops += 2.0 * f64::from(g.batch) * f64::from(g.m) * f64::from(g.n) * f64::from(g.k);
        }
    }
    flops / 1e9
}

fn collect_compiled_stats(
    compiled: &CompiledGraph,
    per_type: &mut BTreeMap<&'static str, StageTypeStat>,
) -> (u32, f64, u32, usize, usize, usize) {
    let mut max_regs = 0u32;
    let mut min_occ = 100.0f64;
    let mut total_spills = 0u32;

    for st in compiled.kernel_stats() {
        let (regs, spills, stack, smem, occ) =
            summarize_jit(&st.jit_stats, st.threads_per_block, st.smem_bytes);
        max_regs = max_regs.max(regs);
        min_occ = min_occ.min(occ);
        total_spills += spills + stack;

        let entry = per_type.entry(st.kind).or_insert_with(|| StageTypeStat {
            count: 0,
            max_regs: 0,
            min_occ_pct: 100.0,
            total_spills: 0,
            max_stack: 0,
            max_smem: 0,
        });
        entry.count += 1;
        entry.max_regs = entry.max_regs.max(regs);
        entry.min_occ_pct = entry.min_occ_pct.min(occ);
        entry.total_spills += spills;
        entry.max_stack = entry.max_stack.max(stack);
        entry.max_smem = entry.max_smem.max(smem);
    }

    let q4_gemms = compiled
        .plan()
        .count_stages(|s| matches!(s, FusedStage::Gemm(g) if g.q4_group_size.is_some()));
    let f32_gemms = compiled
        .plan()
        .count_stages(|s| matches!(s, FusedStage::Gemm(g) if g.q4_group_size.is_none()));
    let q4_dequants = compiled
        .plan()
        .count_stages(|s| matches!(s, FusedStage::Q4Dequantize(_)));
    (max_regs, min_occ, total_spills, q4_gemms, f32_gemms, q4_dequants)
}

fn describe_stages(compiled: &CompiledGraph) -> Vec<String> {
    compiled
        .plan()
        .stages()
        .iter()
        .zip(compiled.kernel_stats().iter())
        .map(|(st, ks)| {
            let (regs, spills, _stack, _smem, occ) =
                summarize_jit(&ks.jit_stats, ks.threads_per_block, ks.smem_bytes);
            match st {
                FusedStage::Gemm(g) => {
                    let layout = match (g.transpose_lhs, g.transpose_rhs) {
                        (false, false) => "NN",
                        (false, true) => "NT",
                        (true, false) => "TN",
                        (true, true) => "TT",
                    };
                    format!(
                        "{}({layout} {}x{}x{} ep={:?} {regs}r {occ:.1}% sp={spills})",
                        ks.kind, g.m, g.n, g.k, g.epilogue
                    )
                }
                FusedStage::Elementwise(ew) => format!(
                    "EW(shape={:?} in={} out={} ops={} {regs}r {occ:.1}% sp={spills})",
                    ew.shape,
                    ew.inputs.len(),
                    ew.outputs.len(),
                    ew.ops.len()
                ),
                FusedStage::RmsNorm(rn) => format!(
                    "RmsNorm({}x{} ep={:?} {regs}r {occ:.1}% sp={spills})",
                    rn.num_rows, rn.row_len, rn.epilogue
                ),
                FusedStage::GeneralReduction(gr) => format!(
                    "Reduce({:?} {:?}->{:?} {regs}r {occ:.1}% sp={spills})",
                    gr.kind, gr.in_shape, gr.out_shape
                ),
                _ => format!("{}({regs}r {occ:.1}% sp={spills})", ks.kind),
            }
        })
        .collect()
}

fn time_graph_median(
    ctx: &DeviceContext,
    arena: &mut VramArena,
    compiled: &CompiledGraph,
    feeds: &HashMap<NodeId, BufferSlice>,
    cli: &CliArgs,
) -> Result<(f64, f64), Box<dyn std::error::Error>> {
    let stream = ctx.stream(StreamKind::Compute);
    let iters = cli.iters as usize;
    let mut events = Vec::with_capacity(iters + 1);
    for _ in 0..=iters {
        events.push(TimingEvent::new(ctx)?);
    }

    let exec_mark = arena.checkpoint();
    compiled.execute(arena, stream, feeds)?;
    let peak_vram_mb = arena.used() as f64 / (1024.0 * 1024.0);
    for _ in 1..cli.warmup {
        arena.restore(exec_mark);
        compiled.execute(arena, stream, feeds)?;
    }
    stream.synchronize()?;

    // Timed window: ZERO per-iteration host sync!
    events[0].record(stream)?;
    for ev in &events[1..] {
        arena.restore(exec_mark);
        compiled.execute(arena, stream, feeds)?;
        ev.record(stream)?;
    }
    events[iters].synchronize()?;

    let mut samples = Vec::with_capacity(iters);
    for i in 0..iters {
        samples.push(f64::from(TimingEvent::elapsed_ms(&events[i], &events[i + 1])?));
    }
    arena.restore(exec_mark);
    Ok((median_ms(&mut samples), peak_vram_mb))
}

#[allow(clippy::too_many_arguments)]
fn benchmark_autograd_block(
    ctx: &DeviceContext,
    arena: &mut VramArena,
    arch: TargetArch,
    cli: &CliArgs,
    bench_name: &str,
    shape_desc: &str,
    fwd_graph: &Graph,
    cfg: AutogradConfig,
    expected_dx_q4_gemms: usize,
    expected_dw_q4_gemms: usize,
    require_boundary_fused: bool,
    rows: &mut Vec<Phase5Row>,
    summaries: &mut Vec<Phase5BenchSummary>,
) -> Result<f64, Box<dyn std::error::Error>> {
    let stream = ctx.stream(StreamKind::Compute);

    // 1. Differentiate with DCE disabled (for raw IR node count) and with DCE enabled (production).
    let ag_raw = differentiate(fwd_graph, &cfg.clone().with_dce(false))?;
    let ag = differentiate(fwd_graph, &cfg.with_dce(true))?;
    let fwd_saved = ag.forward_with_saved_outputs(fwd_graph)?;

    // Structural Zero-Bubble invariants:
    // 0 dW GEMMs (transpose_lhs == true) in backward_input
    let dx_dw_gemms = ag
        .backward_input
        .nodes()
        .iter()
        .filter(|n| matches!(n.op, Op::Gemm { transpose_lhs: true, .. }))
        .count();
    if dx_dw_gemms != 0 {
        return Err(format!("[{bench_name}] backward_input has {dx_dw_gemms} dW GEMMs (expected 0)").into());
    }
    // 0 dX GEMMs (transpose_lhs == false) in backward_weight
    let dw_dx_gemms = ag
        .backward_weight
        .nodes()
        .iter()
        .filter(|n| matches!(n.op, Op::Gemm { transpose_lhs: false, .. }))
        .count();
    if dw_dx_gemms != 0 {
        return Err(format!("[{bench_name}] backward_weight has {dw_dx_gemms} dX GEMMs (expected 0)").into());
    }

    // 2. Compile fwd_saved, backward_input (dX), and backward_weight (dW).
    let fwd_compiled = CompiledGraph::compile(ctx, &fwd_saved, arch)?;
    let dx_compiled = CompiledGraph::compile(ctx, &ag.backward_input, arch)?;
    let dw_compiled = CompiledGraph::compile(ctx, &ag.backward_weight, arch)?;

    let mut stage_stats = BTreeMap::new();
    let (fwd_max_r, fwd_min_occ, fwd_spills, fwd_q4, fwd_f32, fwd_dq) =
        collect_compiled_stats(&fwd_compiled, &mut stage_stats);
    let (dx_max_r, dx_min_occ, dx_spills, dx_q4, dx_f32, dx_dq) =
        collect_compiled_stats(&dx_compiled, &mut stage_stats);
    let (dw_max_r, dw_min_occ, dw_spills, dw_q4, dw_f32, dw_dq) =
        collect_compiled_stats(&dw_compiled, &mut stage_stats);

    if fwd_spills != 0 || dx_spills != 0 || dw_spills != 0 {
        return Err(format!(
            "[{bench_name}] non-zero spills/stack: fwd={fwd_spills} dx={dx_spills} dw={dw_spills}"
        )
        .into());
    }
    if dx_dq != 0 {
        return Err(format!("[{bench_name}] dX has {dx_dq} Q4Dequantize stages (expected 0)").into());
    }
    if dx_q4 != expected_dx_q4_gemms {
        return Err(format!(
            "[{bench_name}] dX has {dx_q4} GemmQ4 stages (expected {expected_dx_q4_gemms})"
        )
        .into());
    }
    if dw_q4 != expected_dw_q4_gemms || dw_dq != 0 {
        return Err(format!(
            "[{bench_name}] dW has q4_gemms={dw_q4} (expected {expected_dw_q4_gemms}), q4_dequants={dw_dq}"
        )
        .into());
    }
    let fwd_boundary_fused = fwd_compiled.plan().num_boundary_exports_fused();
    if require_boundary_fused && fwd_boundary_fused == 0 {
        return Err(format!(
            "[{bench_name}] BoundaryExport did not fuse into forward epilogue!"
        )
        .into());
    }

    // 3. Allocate all persistent input/parameter/seed/grad_acc buffers once in VramArena.
    arena.reset();
    let mut named_dev: HashMap<String, BufferSlice> = HashMap::new();
    let mut alloc_named =
        |arena: &mut VramArena, name: &str, dtype: DType, numel: usize| -> Result<(), Box<dyn std::error::Error>> {
            if named_dev.contains_key(name) {
                return Ok(());
            }
            let host_bytes = match dtype {
                DType::Q4Block { group_size } => fill_q4_bytes(numel, group_size),
                DType::F32 => fill_f32_bytes(numel, 0.03125f32),
                DType::F16 => vec![0u8; numel * 2],
                DType::I8 => vec![1u8; numel],
            };
            let slice = arena.alloc_aligned(host_bytes.len().max(4))?;
            if !host_bytes.is_empty() {
                unsafe {
                    arena.copy_htod_async(slice, &host_bytes, stream)?;
                }
            }
            named_dev.insert(name.to_string(), slice);
            Ok(())
        };

    for g in [&fwd_saved, &ag.backward_input, &ag.backward_weight] {
        for node in g.nodes() {
            if let Op::Input { name } | Op::Parameter { name, .. } = &node.op {
                if name.starts_with("__saved_") || name.starts_with("__bridge_grad_") {
                    continue;
                }
                alloc_named(arena, name, node.meta.dtype, node.meta.numel())?;
            }
        }
    }
    stream.synchronize()?;

    // 4. Time `fwd` individually (restoring arena each iter).
    let fwd_feeds = bind_graph_feeds(&fwd_saved, &named_dev)?;
    let (fwd_ms, fwd_vram_mb) = time_graph_median(ctx, arena, &fwd_compiled, &fwd_feeds, cli)?;

    // Run `fwd` once persistently so saved activations live in `arena` for `dX` and `dW`.
    let after_inputs_mark = arena.checkpoint();
    let fwd_outs = fwd_compiled.execute_outputs(arena, stream, &fwd_feeds)?;
    let mut fwd_out_map: HashMap<NodeId, BufferSlice> = HashMap::new();
    for (&oid, &slice) in fwd_saved.outputs().iter().zip(fwd_outs.iter()) {
        fwd_out_map.insert(oid, slice);
    }
    for s in &ag.saved_tensors {
        if let Some(&slice) = fwd_out_map.get(&s.forward_id) {
            named_dev.insert(s.backward_name.clone(), slice);
        }
    }
    stream.synchronize()?;

    // 5. Time `dX` individually.
    let dx_feeds = bind_graph_feeds(&ag.backward_input, &named_dev)?;
    let (dx_ms, dx_vram_mb) = time_graph_median(ctx, arena, &dx_compiled, &dx_feeds, cli)?;

    // Run `dX` once persistently so bridge gradients live in `arena` for `dW`.
    let dx_outs = dx_compiled.execute_outputs(arena, stream, &dx_feeds)?;
    for bg in &ag.bridge_grads {
        named_dev.insert(bg.bridge_name.clone(), dx_outs[bg.dx_output_idx]);
    }
    stream.synchronize()?;

    // 6. Time `dW` individually.
    let dw_feeds = bind_graph_feeds(&ag.backward_weight, &named_dev)?;
    let (dw_ms, dw_vram_mb) = time_graph_median(ctx, arena, &dw_compiled, &dw_feeds, cli)?;

    // 7. Time full end-to-end chained `F+B+W` step (zero host sync inside timed window!).
    // Pre-build static feed templates and NodeId wiring indices so zero HashMap string lookups run in the timed loop.
    let mut saved_dx_wiring: Vec<(usize, NodeId)> = Vec::new();
    let mut saved_dw_wiring: Vec<(usize, NodeId)> = Vec::new();
    let mut bridge_dw_wiring: Vec<(usize, NodeId)> = Vec::new();

    let fwd_out_index: HashMap<NodeId, usize> = fwd_saved
        .outputs()
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    let dx_name_to_id: HashMap<&str, NodeId> = ag
        .backward_input
        .nodes()
        .iter()
        .filter_map(|n| match &n.op {
            Op::Input { name } | Op::Parameter { name, .. } => Some((name.as_str(), n.id)),
            _ => None,
        })
        .collect();
    let dw_name_to_id: HashMap<&str, NodeId> = ag
        .backward_weight
        .nodes()
        .iter()
        .filter_map(|n| match &n.op {
            Op::Input { name } | Op::Parameter { name, .. } => Some((name.as_str(), n.id)),
            _ => None,
        })
        .collect();

    for s in &ag.saved_tensors {
        if let Some(&fwd_idx) = fwd_out_index.get(&s.forward_id) {
            if let Some(&dx_id) = dx_name_to_id.get(s.backward_name.as_str()) {
                saved_dx_wiring.push((fwd_idx, dx_id));
            }
            if let Some(&dw_id) = dw_name_to_id.get(s.backward_name.as_str()) {
                saved_dw_wiring.push((fwd_idx, dw_id));
            }
        }
    }
    for bg in &ag.bridge_grads {
        bridge_dw_wiring.push((bg.dx_output_idx, bg.dw_input_id));
    }

    let mut step_dx_feeds = dx_feeds.clone();
    let mut step_dw_feeds = dw_feeds.clone();

    let mut run_fbw_once = |arena: &mut VramArena| -> Result<f64, Box<dyn std::error::Error>> {
        arena.restore(after_inputs_mark);
        let f_outs = fwd_compiled.execute_outputs(arena, stream, &fwd_feeds)?;
        for &(f_idx, dx_id) in &saved_dx_wiring {
            step_dx_feeds.insert(dx_id, f_outs[f_idx]);
        }
        for &(f_idx, dw_id) in &saved_dw_wiring {
            step_dw_feeds.insert(dw_id, f_outs[f_idx]);
        }
        let b_outs = dx_compiled.execute_outputs(arena, stream, &step_dx_feeds)?;
        for &(b_idx, dw_id) in &bridge_dw_wiring {
            step_dw_feeds.insert(dw_id, b_outs[b_idx]);
        }
        let _w_outs = dw_compiled.execute_outputs(arena, stream, &step_dw_feeds)?;
        Ok(arena.used() as f64 / (1024.0 * 1024.0))
    };

    let iters = cli.iters as usize;
    let mut fbw_events = Vec::with_capacity(iters + 1);
    for _ in 0..=iters {
        fbw_events.push(TimingEvent::new(ctx)?);
    }
    let fbw_vram_mb = run_fbw_once(arena)?;
    for _ in 1..cli.warmup {
        let _ = run_fbw_once(arena)?;
    }
    stream.synchronize()?;

    fbw_events[0].record(stream)?;
    for ev in &fbw_events[1..] {
        let _ = run_fbw_once(arena)?;
        ev.record(stream)?;
    }
    fbw_events[iters].synchronize()?;
    let mut fbw_samples = Vec::with_capacity(iters);
    for i in 0..iters {
        fbw_samples.push(f64::from(TimingEvent::elapsed_ms(
            &fbw_events[i],
            &fbw_events[i + 1],
        )?));
    }
    let fbw_ms = median_ms(&mut fbw_samples);

    let fwd_gflops = compiled_gemm_gflops(&fwd_compiled);
    let dx_gflops = compiled_gemm_gflops(&dx_compiled);
    let dw_gflops = compiled_gemm_gflops(&dw_compiled);
    let fbw_gflops = fwd_gflops + dx_gflops + dw_gflops;

    let to_tflops = |gflops: f64, ms: f64| -> f64 { gflops / ms }; // GFLOP / ms == TFLOP / s
    let fwd_tflops = to_tflops(fwd_gflops, fwd_ms);
    let dx_tflops = to_tflops(dx_gflops, dx_ms);
    let dw_tflops = to_tflops(dw_gflops, dw_ms);
    let fbw_tflops = to_tflops(fbw_gflops, fbw_ms);

    let fwd_note = format!(
        "Q4={fwd_q4} F32={fwd_f32} deq={fwd_dq} bnd_fused={fwd_boundary_fused} saved={}",
        ag.saved_tensors.len()
    );
    let dx_note = format!(
        "Q4={dx_q4} F32={dx_f32} deq={dx_dq} dW_gemm={dx_dw_gemms} bridges={}",
        ag.bridge_grads.len()
    );
    let dw_note = format!(
        "Q4={dw_q4} F32={dw_f32} deq={dw_dq} dX_gemm={dw_dx_gemms} params={}",
        ag.weight_grads.len()
    );
    let fbw_note = format!(
        "sum={:.3}ms (chained={fbw_ms:.3}ms) 0-spills",
        fwd_ms + dx_ms + dw_ms
    );

    rows.push(Phase5Row {
        benchmark: bench_name.to_string(),
        phase_part: "fwd",
        shape: shape_desc.to_string(),
        raw_ir_nodes: fwd_saved.nodes().len(),
        dce_ir_nodes: fwd_saved.nodes().len(),
        num_kernels: fwd_compiled.plan().num_kernels(),
        q4_gemms: fwd_q4,
        f32_gemms: fwd_f32,
        q4_dequants: fwd_dq,
        boundary_fused: fwd_boundary_fused,
        median_ms: fwd_ms,
        gflops: fwd_gflops,
        tflops: fwd_tflops,
        pct_peak: (fwd_tflops / GTX1080_PEAK_TFLOPS) * 100.0,
        vram_mb: fwd_vram_mb,
        max_regs: fwd_max_r,
        min_occ_pct: fwd_min_occ,
        total_spills: fwd_spills,
        note: fwd_note,
    });
    rows.push(Phase5Row {
        benchmark: bench_name.to_string(),
        phase_part: "dX",
        shape: shape_desc.to_string(),
        raw_ir_nodes: ag_raw.backward_input.nodes().len(),
        dce_ir_nodes: ag.backward_input.nodes().len(),
        num_kernels: dx_compiled.plan().num_kernels(),
        q4_gemms: dx_q4,
        f32_gemms: dx_f32,
        q4_dequants: dx_dq,
        boundary_fused: 0,
        median_ms: dx_ms,
        gflops: dx_gflops,
        tflops: dx_tflops,
        pct_peak: (dx_tflops / GTX1080_PEAK_TFLOPS) * 100.0,
        vram_mb: dx_vram_mb,
        max_regs: dx_max_r,
        min_occ_pct: dx_min_occ,
        total_spills: dx_spills,
        note: dx_note,
    });
    rows.push(Phase5Row {
        benchmark: bench_name.to_string(),
        phase_part: "dW",
        shape: shape_desc.to_string(),
        raw_ir_nodes: ag_raw.backward_weight.nodes().len(),
        dce_ir_nodes: ag.backward_weight.nodes().len(),
        num_kernels: dw_compiled.plan().num_kernels(),
        q4_gemms: dw_q4,
        f32_gemms: dw_f32,
        q4_dequants: dw_dq,
        boundary_fused: 0,
        median_ms: dw_ms,
        gflops: dw_gflops,
        tflops: dw_tflops,
        pct_peak: (dw_tflops / GTX1080_PEAK_TFLOPS) * 100.0,
        vram_mb: dw_vram_mb,
        max_regs: dw_max_r,
        min_occ_pct: dw_min_occ,
        total_spills: dw_spills,
        note: dw_note,
    });
    rows.push(Phase5Row {
        benchmark: bench_name.to_string(),
        phase_part: "F+B+W",
        shape: shape_desc.to_string(),
        raw_ir_nodes: fwd_saved.nodes().len()
            + ag_raw.backward_input.nodes().len()
            + ag_raw.backward_weight.nodes().len(),
        dce_ir_nodes: fwd_saved.nodes().len()
            + ag.backward_input.nodes().len()
            + ag.backward_weight.nodes().len(),
        num_kernels: fwd_compiled.plan().num_kernels()
            + dx_compiled.plan().num_kernels()
            + dw_compiled.plan().num_kernels(),
        q4_gemms: fwd_q4 + dx_q4 + dw_q4,
        f32_gemms: fwd_f32 + dx_f32 + dw_f32,
        q4_dequants: fwd_dq + dx_dq + dw_dq,
        boundary_fused: fwd_boundary_fused,
        median_ms: fbw_ms,
        gflops: fbw_gflops,
        tflops: fbw_tflops,
        pct_peak: (fbw_tflops / GTX1080_PEAK_TFLOPS) * 100.0,
        vram_mb: fbw_vram_mb,
        max_regs: fwd_max_r.max(dx_max_r).max(dw_max_r),
        min_occ_pct: fwd_min_occ.min(dx_min_occ).min(dw_min_occ),
        total_spills: fwd_spills + dx_spills + dw_spills,
        note: fbw_note,
    });

    summaries.push(Phase5BenchSummary {
        name: bench_name.to_string(),
        stage_stats,
        stage_list_fwd: describe_stages(&fwd_compiled),
        stage_list_dx: describe_stages(&dx_compiled),
        stage_list_dw: describe_stages(&dw_compiled),
    });

    Ok(dw_ms)
}

fn run_phase5_benchmarks(
    ctx: &DeviceContext,
    arena: &mut VramArena,
    arch: TargetArch,
    cli: &CliArgs,
    rows: &mut Vec<Phase5Row>,
    summaries: &mut Vec<Phase5BenchSummary>,
) -> Result<Option<f64>, Box<dyn std::error::Error>> {
    let mut pretrain_dw_ms: Option<f64> = None;
    let mut qlora_dw_ms: Option<f64> = None;

    // ------------------------------------------------------------------------
    // Benchmark 1 — 4-bit Pretrain STE Transformer FFN Block
    // RMSNorm + SwiGLU [B=4, S=256 => M=1024, D=2048 -> FFN=5504 -> 2048], Q4Block g32
    // ------------------------------------------------------------------------
    if matches_filter(&cli.filter, "phase5", "pretrain_ste_ffn") {
        let (m, d, ffn, gs) = (1024usize, 2048usize, 5504usize, 32usize);
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![m, d], DType::F32)?;
        let gamma = gb.parameter("gamma", vec![d], DType::F32, true)?;
        let w_gate = gb.parameter("w_gate_q4", vec![ffn, d], DType::q4(gs)?, true)?;
        let w_up = gb.parameter("w_up_q4", vec![ffn, d], DType::q4(gs)?, true)?;
        let w_down = gb.parameter("w_down_q4", vec![d, ffn], DType::q4(gs)?, true)?;

        let h = build_rmsnorm(&mut gb, x, gamma, d)?;
        let gate_pre = gb.gemm(h, w_gate, false, true, GemmEpilogue::None)?;
        let up = gb.gemm(h, w_up, false, true, GemmEpilogue::None)?;
        let gate = build_silu(&mut gb, gate_pre)?;
        let swiglu = gb.mul(gate, up)?;
        let down = gb.gemm(swiglu, w_down, false, true, GemmEpilogue::None)?;
        let out = gb.add(x, down)?;
        let fwd = gb.build(vec![out])?;

        let cfg = AutogradConfig::pretrain_q4_ste(out)
            .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
            .with_seed_input("d_out")
            .with_accumulate_weight_grads(true)
            .with_target_inputs(vec![x]);

        let dw_ms = benchmark_autograd_block(
            ctx,
            arena,
            arch,
            cli,
            "pretrain_ste_ffn",
            "1024x2048->5504",
            &fwd,
            cfg,
            3,
            0,
            false,
            rows,
            summaries,
        )?;
        pretrain_dw_ms = Some(dw_ms);
    }

    // ------------------------------------------------------------------------
    // Benchmark 2 — QLoRA Transformer FFN Block
    // Same shape [1024, 2048 -> 5504 -> 2048], frozen Q4Block g32 base + F32 rank-16 LoRA A,B
    // on gate/up/down + trainable RMSNorm gamma, ZeroBubbleBridged
    // ------------------------------------------------------------------------
    if matches_filter(&cli.filter, "phase5", "qlora_ffn_r16") {
        let (m, d, ffn, r, gs) = (1024usize, 2048usize, 5504usize, 16usize, 32usize);
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![m, d], DType::F32)?;
        let gamma = gb.parameter("gamma", vec![d], DType::F32, true)?;
        let w_gate = gb.parameter("w_gate_q4", vec![ffn, d], DType::q4(gs)?, false)?;
        let a_gate = gb.parameter("a_gate", vec![r, d], DType::F32, true)?;
        let b_gate = gb.parameter("b_gate", vec![ffn, r], DType::F32, true)?;
        let w_up = gb.parameter("w_up_q4", vec![ffn, d], DType::q4(gs)?, false)?;
        let a_up = gb.parameter("a_up", vec![r, d], DType::F32, true)?;
        let b_up = gb.parameter("b_up", vec![ffn, r], DType::F32, true)?;
        let w_down = gb.parameter("w_down_q4", vec![d, ffn], DType::q4(gs)?, false)?;
        let a_down = gb.parameter("a_down", vec![r, ffn], DType::F32, true)?;
        let b_down = gb.parameter("b_down", vec![d, r], DType::F32, true)?;

        let h = build_rmsnorm(&mut gb, x, gamma, d)?;

        let gate_base = gb.gemm(h, w_gate, false, true, GemmEpilogue::None)?;
        let gate_la = gb.gemm(h, a_gate, false, true, GemmEpilogue::None)?;
        let gate_lb = gb.gemm(gate_la, b_gate, false, true, GemmEpilogue::None)?;
        let gate_pre = gb.add(gate_base, gate_lb)?;

        let up_base = gb.gemm(h, w_up, false, true, GemmEpilogue::None)?;
        let up_la = gb.gemm(h, a_up, false, true, GemmEpilogue::None)?;
        let up_lb = gb.gemm(up_la, b_up, false, true, GemmEpilogue::None)?;
        let up = gb.add(up_base, up_lb)?;

        let gate = build_silu(&mut gb, gate_pre)?;
        let swiglu = gb.mul(gate, up)?;

        let dn_base = gb.gemm(swiglu, w_down, false, true, GemmEpilogue::None)?;
        let dn_la = gb.gemm(swiglu, a_down, false, true, GemmEpilogue::None)?;
        let dn_lb = gb.gemm(dn_la, b_down, false, true, GemmEpilogue::None)?;
        let down = gb.add(dn_base, dn_lb)?;

        let out = gb.add(x, down)?;
        let fwd = gb.build(vec![out])?;

        let cfg = AutogradConfig::qlora(out)
            .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
            .with_seed_input("d_out")
            .with_accumulate_weight_grads(true)
            .with_target_inputs(vec![x]);

        let dw_ms = benchmark_autograd_block(
            ctx,
            arena,
            arch,
            cli,
            "qlora_ffn_r16",
            "1024x2048->5504",
            &fwd,
            cfg,
            3,
            0,
            false,
            rows,
            summaries,
        )?;
        qlora_dw_ms = Some(dw_ms);
    }

    // ------------------------------------------------------------------------
    // Benchmark 3 — Pipeline-Boundary Stage Backward
    // RMSNorm + Q4 Linear + BoundaryExport(I8) with SeedGrad::Input, [1024, 4096 -> 4096]
    // ------------------------------------------------------------------------
    if matches_filter(&cli.filter, "phase5", "pipeline_stage_i8") {
        let (m, d, gs) = (1024usize, 4096usize, 32usize);
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", vec![m, d], DType::F32)?;
        let gamma = gb.parameter("gamma", vec![d], DType::F32, true)?;
        let w_q4 = gb.parameter("w_q4", vec![d, d], DType::q4(gs)?, true)?;

        let h = build_rmsnorm(&mut gb, x, gamma, d)?;
        let y = gb.gemm(h, w_q4, false, true, GemmEpilogue::None)?;
        // scale=1.0 folds BoundaryExport(I8) directly into GemmQ4's CastI8 epilogue (0 extra kernel!).
        let stage_out = gb.boundary_export(y, DType::I8, 1.0)?;
        let fwd = gb.build(vec![stage_out])?;

        let cfg = AutogradConfig::pretrain_q4_ste(stage_out)
            .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
            .with_seed_input("d_stage_out")
            .with_accumulate_weight_grads(true)
            .with_target_inputs(vec![x]);

        let _ = benchmark_autograd_block(
            ctx,
            arena,
            arch,
            cli,
            "pipeline_stage_i8",
            "1024x4096->4096",
            &fwd,
            cfg,
            1,
            0,
            true,
            rows,
            summaries,
        )?;
    }

    let dw_speedup = match (pretrain_dw_ms, qlora_dw_ms) {
        (Some(pre), Some(ql)) if ql > 0.0 => Some(pre / ql),
        _ => None,
    };
    Ok(dw_speedup)
}

fn print_phase5_csv(rows: &[Phase5Row]) {
    println!(
        "benchmark,part,shape,raw_ir_nodes,dce_ir_nodes,num_kernels,q4_gemms,f32_gemms,q4_dequants,boundary_fused,median_ms,gflops,tflops,pct_peak,vram_mb,max_regs,min_occ_pct,spills_bytes,note"
    );
    for r in rows {
        println!(
            "{},{},{},{},{},{},{},{},{},{},{:.4},{:.3},{:.4},{:.2},{:.2},{},{:.1},{},\"{}\"",
            r.benchmark,
            r.phase_part,
            r.shape,
            r.raw_ir_nodes,
            r.dce_ir_nodes,
            r.num_kernels,
            r.q4_gemms,
            r.f32_gemms,
            r.q4_dequants,
            r.boundary_fused,
            r.median_ms,
            r.gflops,
            r.tflops,
            r.pct_peak,
            r.vram_mb,
            r.max_regs,
            r.min_occ_pct,
            r.total_spills,
            r.note
        );
    }
}

fn print_phase5_table(
    ctx: &DeviceContext,
    arch: TargetArch,
    cli: &CliArgs,
    rows: &[Phase5Row],
    summaries: &[Phase5BenchSummary],
    dw_speedup: Option<f64>,
) {
    let props = ctx.props();
    println!(
        "XLA-for-1080 Phase 5 Autograd Benchmark | GPU: {} ({}, {} SMs, {:.1} GB VRAM) | target={} | warmup={} iters={}",
        props.name,
        props.target_arch(),
        props.sm_count,
        props.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        arch,
        cli.warmup,
        cli.iters
    );
    println!(
        "{:<18} {:<5} {:<15} {:>6} {:>6} {:>3} {:>9} {:>7} {:>7} {:>6} {:>7} {:>4} {:>6} {:>5}  Notes",
        "Benchmark",
        "Part",
        "Shape",
        "RawIR",
        "DceIR",
        "K",
        "Med(ms)",
        "GFLOP",
        "TFLOPS",
        "%Peak",
        "VRAM MB",
        "MaxR",
        "MinOcc",
        "Spill"
    );
    println!("{}", "-".repeat(142));
    for r in rows {
        println!(
            "{:<18} {:<5} {:<15} {:>6} {:>6} {:>3} {:>9.4} {:>7.2} {:>7.3} {:>5.1}% {:>7.1} {:>4} {:>5.1}% {:>5}  {}",
            r.benchmark,
            r.phase_part,
            r.shape,
            r.raw_ir_nodes,
            r.dce_ir_nodes,
            r.num_kernels,
            r.median_ms,
            r.gflops,
            r.tflops,
            r.pct_peak,
            r.vram_mb,
            r.max_regs,
            r.min_occ_pct,
            r.total_spills,
            r.note
        );
    }
    if let Some(sp) = dw_speedup {
        println!("\nQLoRA r=16 vs 4-bit Pretrain STE dW Speedup: {sp:.2}x");
    }

    println!("\nPer-Stage-Type JIT Register / Occupancy / Spill Summary:");
    for s in summaries {
        println!("  [{}]", s.name);
        for (kind, st) in &s.stage_stats {
            println!(
                "    {:<18} count={:<2} max_regs={:<3} min_occ={:>5.1}% spills={}B stack={}B max_smem={}B",
                kind, st.count, st.max_regs, st.min_occ_pct, st.total_spills, st.max_stack, st.max_smem
            );
        }
        println!("    fwd stages: {}", s.stage_list_fwd.join(" | "));
        println!("    dX  stages: {}", s.stage_list_dx.join(" | "));
        println!("    dW  stages: {}", s.stage_list_dw.join(" | "));
    }
}

// ============================================================================
// Phase 6: Static 3-Region Memory Planner & Auto-Rematerialization Benchmarks
// ============================================================================

#[derive(Debug, Clone)]
struct Phase6Row {
    benchmark: String,
    layers: usize,
    slots: usize,
    naive_mb: f64,
    packed_mb: f64,
    weights_mb: f64,
    saved_mb: f64,
    transient_mb: f64,
    save_pct: f64,
    remat_count: usize,
    recomp_pct: f64,
    fwd_k: usize,
    dx_k: usize,
    dw_k: usize,
    rmsnorm_k: usize,
    fbw_ms: f64,
    tflops: f64,
    max_regs: u32,
    min_occ_pct: f64,
    spills: u32,
}

/// Builds an `L`-layer 4-bit Pretrain STE Transformer-FFN stack:
/// each layer applies `RMSNorm -> SwiGLU Q4 g32 (gate, up, down) + Residual`.
fn build_phase6_ffn_stack(
    num_layers: usize,
    batch_seq: usize,
    d_model: usize,
    d_ff: usize,
) -> Result<(Graph, NodeId), Box<dyn std::error::Error>> {
    let q4 = DType::q4(32)?;
    let mut gb = GraphBuilder::new();
    let mut h = gb.input("x", vec![batch_seq, d_model], DType::F32)?;

    for l in 0..num_layers {
        // RMSNorm(h) * rms_w
        let sq = gb.mul(h, h)?;
        let sum_sq = gb.sum(sq, vec![1], true)?;
        let c_inv_d = gb.constant(1.0 / (d_model as f32));
        let mean = gb.mul(sum_sq, c_inv_d)?;
        let c_eps = gb.constant(1e-5);
        let var_eps = gb.add(mean, c_eps)?;
        let inv_rms = gb.rsqrt(var_eps)?;
        let normed = gb.mul(h, inv_rms)?;
        let rms_w = gb.parameter(format!("l{l}_rms_w"), vec![d_model], DType::F32, true)?;
        let xn = gb.mul(normed, rms_w)?;

        // SwiGLU Q4 g32: gate = silu(xn @ W_gate^T), up = xn @ W_up^T, down = (gate * up) @ W_down^T
        let w_gate = gb.parameter(format!("l{l}_w_gate"), vec![d_ff, d_model], q4, true)?;
        let w_up = gb.parameter(format!("l{l}_w_up"), vec![d_ff, d_model], q4, true)?;
        let w_down = gb.parameter(format!("l{l}_w_down"), vec![d_model, d_ff], q4, true)?;

        let gate_pre = gb.gemm(xn, w_gate, false, true, GemmEpilogue::None)?;
        let neg_g = gb.neg(gate_pre)?;
        let exp_neg_g = gb.exp(neg_g)?;
        let one = gb.constant(1.0);
        let denom = gb.add(one, exp_neg_g)?;
        let sig = gb.recip(denom)?;
        let gate = gb.mul(gate_pre, sig)?;

        let up = gb.gemm(xn, w_up, false, true, GemmEpilogue::None)?;
        let swiglu = gb.mul(gate, up)?;
        let down = gb.gemm(swiglu, w_down, false, true, GemmEpilogue::None)?;

        // Residual connection
        h = gb.add(h, down)?;
    }

    let graph = gb.build(vec![h])?;
    Ok((graph, h))
}

fn collect_step_jit_metrics(step: &PlannedTrainingStep) -> (u32, f64, u32, usize) {
    let mut max_regs = 0u32;
    let mut min_occ = 100.0f64;
    let mut total_spills = 0u32;
    let mut any_kernel = false;

    for cg in [
        step.forward_graph(),
        step.backward_input_graph(),
        step.backward_weight_graph(),
    ] {
        for ks in cg.kernel_stats() {
            any_kernel = true;
            let (regs, spills, _stack, _smem, occ) =
                summarize_jit(&ks.jit_stats, ks.threads_per_block, ks.smem_bytes);
            max_regs = max_regs.max(regs);
            min_occ = min_occ.min(occ);
            total_spills += spills;
        }
    }
    if !any_kernel {
        min_occ = 0.0;
    }

    let rmsnorm_k = step
        .forward_graph()
        .plan()
        .stages()
        .iter()
        .filter(|s| matches!(s, FusedStage::RmsNorm(_)))
        .count();

    (max_regs, min_occ, total_spills, rmsnorm_k)
}

#[allow(clippy::too_many_arguments)]
fn benchmark_phase6_case(
    ctx: &DeviceContext,
    forward: &Graph,
    label: &str,
    layers: usize,
    slots: usize,
    config: TrainingPlanConfig,
    baseline_naive_bytes_override: Option<usize>,
    host_x: &[u8],
    host_dy: &[u8],
    host_f32_w: &[u8],
    host_q4_w: &[u8],
    cli: &CliArgs,
) -> Result<(Phase6Row, usize, usize), Box<dyn std::error::Error>> {
    let stream = ctx.stream(StreamKind::Compute);
    let step = PlannedTrainingStep::compile(ctx, forward, config)?;
    let stats = step.stats().clone();

    // Initialize parameters once inside Region 1.
    for pid in forward.parameters() {
        if let Op::Parameter { name, .. } = &forward.node(pid).op {
            let sz = forward.meta(pid).checked_byte_size()?;
            let src = if forward.meta(pid).dtype.is_q4() {
                &host_q4_w[..sz]
            } else {
                &host_f32_w[..sz]
            };
            step.upload_parameter(name, src, stream)?;
        }
    }

    // Upload per-slot inputs & seed gradients inside Region 2.
    let mut slot_inputs: Vec<HashMap<String, BufferSlice>> = Vec::with_capacity(slots);
    for s in 0..slots {
        let x_slice = step.upload_input_to_slot(s, "x", host_x, stream)?;
        let _ = step.upload_seed_grad_to_slot(s, host_dy, stream)?;
        slot_inputs.push(HashMap::from([("x".to_string(), x_slice)]));
    }

    let used_before = step.arena().arena().used();

    let run_full_step = || -> Result<(), Box<dyn std::error::Error>> {
        step.zero_weight_grads(stream)?;
        // Pipeline schedule: F0..F{K-1}, then B0,W0, B1,W1, ...
        for (s, inp) in slot_inputs.iter().enumerate() {
            let _ = step.run_forward(stream, s, inp)?;
        }
        for s in 0..slots {
            let _ = step.run_backward_input(stream, s, None)?;
            let _ = step.run_backward_weight(stream, s, None)?;
        }
        Ok(())
    };

    for _ in 0..cli.warmup {
        run_full_step()?;
    }
    stream.synchronize()?;

    let start_ev = TimingEvent::new(ctx)?;
    let end_ev = TimingEvent::new(ctx)?;
    let mut samples_ms = Vec::with_capacity(cli.iters as usize);
    for _ in 0..cli.iters {
        start_ev.record(stream)?;
        run_full_step()?;
        end_ev.record(stream)?;
        end_ev.synchronize()?;
        samples_ms.push(f64::from(TimingEvent::elapsed_ms(&start_ev, &end_ev)?));
    }

    if step.arena().arena().used() != used_before {
        return Err(format!(
            "{label}: VRAM arena grew during execution ({used_before} -> {})",
            step.arena().arena().used()
        )
        .into());
    }

    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let median_ms = samples_ms[samples_ms.len() / 2];

    let naive_bytes = baseline_naive_bytes_override.unwrap_or(stats.naive_total_bytes);
    let packed_bytes = stats.total_vram_bytes;
    let weights_bytes = stats.weights_bytes + stats.grad_acc_bytes + stats.optimizer_bytes;
    let saved_bytes = stats.saved_total_bytes;
    let transient_bytes = stats.transient_peak_bytes;

    let mib = 1024.0 * 1024.0;
    let save_pct = if naive_bytes > 0 {
        (1.0 - (packed_bytes as f64) / (naive_bytes as f64)) * 100.0
    } else {
        0.0
    };
    let recomp_pct = if stats.forward_flops > 0.0 {
        (stats.recompute_flops / stats.forward_flops) * 100.0
    } else {
        0.0
    };
    // Useful F+B+W FLOPs = 3x forward FLOPs per microbatch (F + dX + dW).
    let useful_flops = (slots as f64) * 3.0 * stats.forward_flops;
    let tflops = useful_flops / (median_ms * 1e-3) / 1e12;
    let (max_regs, min_occ_pct, spills, rmsnorm_k) = collect_step_jit_metrics(&step);

    // Compute total discardable saved-tensor bytes across all slots for tight-budget targeting.
    let discardable_saved_bytes: usize = step
        .autograd()
        .saved_tensors
        .iter()
        .map(|s| {
            let sz = s.meta.checked_byte_size().unwrap_or(0);
            ((sz + 255) & !255) * slots
        })
        .sum();

    let row = Phase6Row {
        benchmark: label.to_string(),
        layers,
        slots,
        naive_mb: naive_bytes as f64 / mib,
        packed_mb: packed_bytes as f64 / mib,
        weights_mb: weights_bytes as f64 / mib,
        saved_mb: saved_bytes as f64 / mib,
        transient_mb: transient_bytes as f64 / mib,
        save_pct,
        remat_count: stats.remat_decisions_count,
        recomp_pct,
        fwd_k: stats.fwd_kernels,
        dx_k: stats.dx_kernels,
        dw_k: stats.dw_kernels,
        rmsnorm_k,
        fbw_ms: median_ms,
        tflops,
        max_regs,
        min_occ_pct,
        spills,
    };

    Ok((row, stats.naive_total_bytes, discardable_saved_bytes))
}

fn run_phase6_benchmarks(
    ctx: &DeviceContext,
    arch: TargetArch,
    cli: &CliArgs,
    rows: &mut Vec<Phase6Row>,
) -> Result<(), Box<dyn std::error::Error>> {
    const B: usize = 512;
    const D: usize = 1024;
    const H: usize = 2816;
    const UNCONSTRAINED_BUDGET: usize = 6 * 1024 * 1024 * 1024;

    let host_x = fill_f32_bytes(B * D, 0.03125);
    let host_dy = fill_f32_bytes(B * D, 0.015625);
    let host_f32_w = fill_f32_bytes(D, 1.0);
    let host_q4_w = fill_q4_bytes(D * H, 32);

    // (a) L=6, K=1: Unconstrained vs Cheap-Remat vs Tight Budget
    // (b) L=12, K=1: Unconstrained vs Cheap-Remat vs Tight Budget
    // (c) L=6, K=4 (4-microbatch 1F1B Pipeline): Unconstrained vs Tight Budget
    let groups: &[(usize, usize, bool)] = &[(6, 1, true), (12, 1, true), (6, 4, false)];

    for &(layers, slots, include_cheap) in groups {
        let (forward, out_id) = build_phase6_ffn_stack(layers, B, D, H)?;
        let ag_cfg = AutogradConfig::pretrain_q4_ste(out_id)
            .with_decouple(DecoupleStrategy::ZeroBubbleBridged)
            .with_seed_input("dy")
            .with_accumulate_weight_grads(true);

        // 1. Unconstrained baseline
        let label_unc = format!("L{layers}_K{slots}_unconstrained");
        let cfg_unc = TrainingPlanConfig::new(ag_cfg.clone(), UNCONSTRAINED_BUDGET, arch)
            .with_num_slots(slots);
        let (row_unc, base_naive_bytes, discardable_saved) = benchmark_phase6_case(
            ctx,
            &forward,
            &label_unc,
            layers,
            slots,
            cfg_unc,
            None,
            &host_x,
            &host_dy,
            &host_f32_w,
            &host_q4_w,
            cli,
        )?;
        let base_packed_bytes = (row_unc.packed_mb * 1024.0 * 1024.0).round() as usize;
        rows.push(row_unc);

        // 2. Cheap-Remat (threshold = 0.25 bytes/FLOP -> restores 1-pass RmsNorm fusion!)
        if include_cheap {
            let label_cheap = format!("L{layers}_K{slots}_cheap_remat");
            let cfg_cheap = TrainingPlanConfig::new(ag_cfg.clone(), UNCONSTRAINED_BUDGET, arch)
                .with_num_slots(slots)
                .with_cheap_remat_threshold(Some(0.25));
            let (row_cheap, _, _) = benchmark_phase6_case(
                ctx,
                &forward,
                &label_cheap,
                layers,
                slots,
                cfg_cheap,
                Some(base_naive_bytes),
                &host_x,
                &host_dy,
                &host_f32_w,
                &host_q4_w,
                cli,
            )?;
            rows.push(row_cheap);
        }

        // 3. Tight Budget (forces aggressive layer / GEMM checkpointing: ~75% of discardable saved)
        let target_reduction = (discardable_saved * 3) / 4;
        let tight_budget = base_packed_bytes.saturating_sub(target_reduction);
        let tight_mb = tight_budget / (1024 * 1024);
        let label_tight = format!("L{layers}_K{slots}_tight_{tight_mb}MB");
        let cfg_tight = TrainingPlanConfig::new(ag_cfg.clone(), tight_budget, arch)
            .with_num_slots(slots)
            .with_cheap_remat_threshold(Some(0.25));
        let (row_tight, _, _) = benchmark_phase6_case(
            ctx,
            &forward,
            &label_tight,
            layers,
            slots,
            cfg_tight,
            Some(base_naive_bytes),
            &host_x,
            &host_dy,
            &host_f32_w,
            &host_q4_w,
            cli,
        )?;
        rows.push(row_tight);
    }

    Ok(())
}

fn print_phase6_csv(rows: &[Phase6Row]) {
    println!(
        "benchmark,layers,slots,naive_mb,packed_mb,weights_mb,saved_mb,transient_mb,save_pct,remat_count,recomp_pct,fwd_k,dx_k,dw_k,rmsnorm_k,fbw_ms,tflops,max_regs,min_occ_pct,spills_bytes"
    );
    for r in rows {
        println!(
            "{},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.1},{},{:.2},{},{},{},{},{:.4},{:.3},{},{:.1},{}",
            r.benchmark,
            r.layers,
            r.slots,
            r.naive_mb,
            r.packed_mb,
            r.weights_mb,
            r.saved_mb,
            r.transient_mb,
            r.save_pct,
            r.remat_count,
            r.recomp_pct,
            r.fwd_k,
            r.dx_k,
            r.dw_k,
            r.rmsnorm_k,
            r.fbw_ms,
            r.tflops,
            r.max_regs,
            r.min_occ_pct,
            r.spills
        );
    }
}

fn print_phase6_table(ctx: &DeviceContext, arch: TargetArch, cli: &CliArgs, rows: &[Phase6Row]) {
    let props = ctx.props();
    println!(
        "XLA-for-1080 Phase 6 Static Memory Planner & Remat Benchmark | GPU: {} ({}, {} SMs, {:.1} GB VRAM) | target={} | warmup={} iters={}",
        props.name,
        props.target_arch(),
        props.sm_count,
        props.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        arch,
        cli.warmup,
        cli.iters
    );
    println!("Stack: L layers of RMSNorm + SwiGLU Q4(g32) + Residual | B=512 D=1024 H=2816 | ZeroBubbleBridged + in-place grad_acc");
    println!(
        "{:<24} {:>8} {:>8} {:>8} {:>8} {:>7} {:>6} {:>5} {:>7} {:>11} {:>4} {:>9} {:>6} {:>4} {:>6} {:>5}",
        "Benchmark",
        "NaiveMB",
        "PackMB",
        "WgtMB",
        "SavMB",
        "TrnMB",
        "Save%",
        "Remat",
        "Recmp%",
        "Fwd/dX/dW",
        "RmsK",
        "F+B+W(ms)",
        "TFLOPS",
        "MaxR",
        "MinOcc",
        "Spill"
    );
    println!("{}", "-".repeat(144));
    for r in rows {
        let kernels = format!("{}/{}/{}", r.fwd_k, r.dx_k, r.dw_k);
        println!(
            "{:<24} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>7.1} {:>5.1}% {:>5} {:>6.1}% {:>11} {:>4} {:>9.3} {:>6.2} {:>4} {:>5.1}% {:>5}",
            r.benchmark,
            r.naive_mb,
            r.packed_mb,
            r.weights_mb,
            r.saved_mb,
            r.transient_mb,
            r.save_pct,
            r.remat_count,
            r.recomp_pct,
            kernels,
            r.rmsnorm_k,
            r.fbw_ms,
            r.tflops,
            r.max_regs,
            r.min_occ_pct,
            r.spills
        );
    }
}

fn main() {
    let cli = parse_args();
    let ctx = DeviceContext::new(0).unwrap_or_else(|e| {
        eprintln!("failed to initialize CUDA device 0: {e}");
        process::exit(1);
    });
    let arch = cli
        .arch
        .unwrap_or_else(|| TargetArch::from_device_props(ctx.props()));

    if is_phase6_filter(&cli.filter) {
        let mut p6_rows = Vec::new();
        if let Err(e) = run_phase6_benchmarks(&ctx, arch, &cli, &mut p6_rows) {
            eprintln!("phase6 benchmark failed: {e}");
            process::exit(1);
        }
        if cli.csv {
            print_phase6_csv(&p6_rows);
        } else {
            print_phase6_table(&ctx, arch, &cli, &p6_rows);
        }
        return;
    }

    if is_phase5_filter(&cli.filter) {
        // Single upfront 1024 MB VRAM arena (zero hot-loop cudaMalloc across F+B+W steps).
        let mut arena = VramArena::new(&ctx, 1024 * 1024 * 1024).unwrap_or_else(|e| {
            eprintln!("failed to allocate 1024 MB VramArena: {e}");
            process::exit(1);
        });
        let mut p5_rows = Vec::new();
        let mut p5_summaries = Vec::new();
        let dw_speedup = match run_phase5_benchmarks(
            &ctx,
            &mut arena,
            arch,
            &cli,
            &mut p5_rows,
            &mut p5_summaries,
        ) {
            Ok(sp) => sp,
            Err(e) => {
                eprintln!("phase5 benchmark failed: {e}");
                process::exit(1);
            }
        };
        if cli.csv {
            print_phase5_csv(&p5_rows);
        } else {
            print_phase5_table(&ctx, arch, &cli, &p5_rows, &p5_summaries, dw_speedup);
        }
        return;
    }

    if is_phase4_filter(&cli.filter) {
        // Single upfront 576 MB VRAM arena (unfused 5-kernel 16M-elem chain needs 3*64 + 5*64 = 512 MiB)
        let mut arena = VramArena::new(&ctx, 576 * 1024 * 1024).unwrap_or_else(|e| {
            eprintln!("failed to allocate 576 MB VramArena: {e}");
            process::exit(1);
        });
        let mut p4_rows = Vec::new();
        if let Err(e) = run_phase4_benchmarks(&ctx, &mut arena, arch, &cli, &mut p4_rows) {
            eprintln!("phase4 benchmark failed: {e}");
            process::exit(1);
        }
        if cli.csv {
            print_phase4_csv(&p4_rows);
        } else {
            print_phase4_table(&ctx, arch, &cli, &p4_rows);
        }
        return;
    }

    // Single upfront 256 MB VRAM arena (largest shape is ~192 MB)
    let mut arena = VramArena::new(&ctx, 256 * 1024 * 1024).unwrap_or_else(|e| {
        eprintln!("failed to allocate 256 MB VramArena: {e}");
        process::exit(1);
    });

    let mut rows = Vec::new();
    let run_f32 = cli.filter.eq_ignore_ascii_case("all")
        || cli.filter.eq_ignore_ascii_case("f32")
        || cli.filter.to_ascii_lowercase().contains("f32");
    let run_q4 = cli.filter.eq_ignore_ascii_case("all")
        || cli.filter.eq_ignore_ascii_case("q4")
        || cli.filter.to_ascii_lowercase().contains("q4");
    // If user passed an arbitrary shape/layout substring (e.g. "4096x4096" or "NT"), scan both.
    let scan_both = !run_f32 && !run_q4;

    if run_f32 || scan_both {
        if let Err(e) = run_f32_benchmarks(&ctx, &mut arena, arch, &cli, &mut rows) {
            eprintln!("f32 benchmark failed: {e}");
            process::exit(1);
        }
    }
    if run_q4 || scan_both {
        if let Err(e) = run_q4_benchmarks(&ctx, &mut arena, arch, &cli, &mut rows) {
            eprintln!("q4 benchmark failed: {e}");
            process::exit(1);
        }
    }

    if cli.csv {
        print_csv(&rows);
    } else {
        print_table(&ctx, arch, &cli, &rows);
    }
}
