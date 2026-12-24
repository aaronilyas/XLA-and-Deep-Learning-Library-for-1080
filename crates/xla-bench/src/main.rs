//! GPU benchmark runner for XLA-for-1080 (`gemm_f32` and `gemm_q4_f32`).
//!
//! Uses `xla-runtime::TimingEvent` on `StreamKind::Compute` with warmup iterations and
//! zero host synchronization inside the timed measurement window, plus a single upfront
//! `VramArena` allocation (zero hot-loop `cudaMalloc`).

use std::env;
use std::process;

use xla_codegen::{
    compute_occupancy, EpilogueKind, GemmF32Config, GemmF32Kernel, GemmF32LaunchArgs, GemmQ4Config,
    GemmQ4Kernel, GemmQ4LaunchArgs, TargetArch,
};
use xla_ir::q4_layout;
use xla_runtime::{DeviceContext, JitStats, StreamKind, TimingEvent, VramArena};

/// GTX 1080 base FP32 peak TFLOPS (2560 cores * 1.733 GHz * 2 FMA).
const GTX1080_PEAK_TFLOPS: f64 = 8.87;
/// GTX 1080 GDDR5X peak DRAM bandwidth (GB/s).
const GTX1080_PEAK_GBPS: f64 = 320.0;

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
                    eprintln!("--filter requires a value (f32, q4, all, or substring)");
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
                    "Usage: xla-bench [--filter f32|q4|all|<substr>] [--csv] [--warmup N] [--iters N] [--arch sm_61|sm_52]"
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

fn main() {
    let cli = parse_args();
    let ctx = DeviceContext::new(0).unwrap_or_else(|e| {
        eprintln!("failed to initialize CUDA device 0: {e}");
        process::exit(1);
    });
    let arch = cli
        .arch
        .unwrap_or_else(|| TargetArch::from_device_props(ctx.props()));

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
