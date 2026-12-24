//! GPU benchmark runner for XLA-for-1080 (`gemm_f32`, `gemm_q4_f32`, and `phase4`).
//!
//! Uses `xla-runtime::TimingEvent` on `StreamKind::Compute` with warmup iterations and
//! zero host synchronization inside the timed measurement window, plus a single upfront
//! `VramArena` allocation (zero hot-loop `cudaMalloc`).

use std::collections::HashMap;
use std::env;
use std::process;

use xla_codegen::{
    compute_occupancy, CompiledGraph, EpilogueKind, FusedStage, GemmF32Config, GemmF32Kernel,
    GemmF32LaunchArgs, GemmQ4Config, GemmQ4Kernel, GemmQ4LaunchArgs, TargetArch,
};
use xla_ir::{q4_layout, DType, GraphBuilder, NodeId};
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
                    eprintln!("--filter requires a value (f32, q4, phase4, all, or substring)");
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
                    "Usage: xla-bench [--filter f32|q4|phase4|all|<substr>] [--csv] [--warmup N] [--iters N] [--arch sm_61|sm_52]"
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

fn main() {
    let cli = parse_args();
    let ctx = DeviceContext::new(0).unwrap_or_else(|e| {
        eprintln!("failed to initialize CUDA device 0: {e}");
        process::exit(1);
    });
    let arch = cli
        .arch
        .unwrap_or_else(|| TargetArch::from_device_props(ctx.props()));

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
