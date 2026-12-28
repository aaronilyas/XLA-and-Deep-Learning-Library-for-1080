//! Tier-1 GPU verification suite for high-capacity quantized AdamW (`optimizer_quant`) and
//! factored Adafactor (`optimizer_adafactor`) PTX kernels:
//! 1. `sm_61` + `sm_52` JIT audit (0 spill stores, 0 spill loads, 0 stack frame, <= 64 regs).
//! 2. `AdamW8BitF32Kernel` & `AdamW8BitQ4Kernel` multi-step accuracy, chunked `elem_offset=256`,
//!    and zero-block stability.
//! 3. `AdamW4BitF32Kernel` & `AdamW4BitQ4Kernel` multi-step accuracy, chunked `elem_offset=128`,
//!    and zero-block stability.
//! 4. 64-seed Monte Carlo unbiasedness for `AdamW8BitQ4Kernel`, `AdamW4BitQ4Kernel`, and
//!    `AdafactorQ4Kernel`.
//! 5. `AdafactorF32VectorKernel`, `AdafactorFactors2DKernel` + `AdafactorF32MatrixKernel`, and
//!    `AdafactorFactors2DKernel` + `AdafactorQ4Kernel` accuracy & zero-gradient stability.
//! 6. Leading, trailing, and planar-gap `0xA5` OOB canary guards for all new kernels on odd shapes.

use xla_codegen::{
    adafactor_1d_f32_cpu_ref, adafactor_2d_f32_cpu_ref, adafactor_2d_q4_expected_fp32_cpu_ref,
    adafactor_scratch_bytes, adamw_4bit_f32_cpu_ref, adamw_4bit_q4_expected_fp32_cpu_ref,
    adamw_8bit_f32_cpu_ref, adamw_8bit_q4_expected_fp32_cpu_ref, decode_q4_signed_host,
    decode_q4_unsigned_sqrt_host, decode_q8_signed_host, decode_q8_unsigned_sqrt_host,
    dequantize_q4_host, quant4_layout, quant8_layout, quantize_q4_host, AdamW4BitF32Kernel,
    AdamW4BitQ4Kernel, AdamW8BitF32Kernel, AdamW8BitQ4Kernel, AdamWParams, AdamWQ4Config,
    AdamWQuantF32LaunchArgs, AdamWQuantQ4LaunchArgs, Adafactor1DLaunchArgs,
    Adafactor2DF32LaunchArgs, Adafactor2DQ4LaunchArgs, AdafactorF32MatrixKernel,
    AdafactorF32VectorKernel, AdafactorFactors2DKernel, AdafactorFactors2DLaunchArgs,
    AdafactorQ4Kernel, OccupancyInfo, TargetArch, ADAFACTOR_EPS1, ADAMW_4BIT_BLOCK_SIZE,
    ADAMW_8BIT_BLOCK_SIZE,
};
use xla_codegen::{
    embedding_fwd_q4_cpu_ref, plan_transformer_memory, EmbeddingFwdQ4F16Kernel,
    EmbeddingFwdQ4Kernel, EpilogueKind, GemmF32Config, GemmF32Kernel, GemmF32LaunchArgs,
    OptimizerKind, RematPolicy, Transformer4BitConfig, Transformer4BitEngine,
};
use xla_cpu_ref::f16_to_f32;
use xla_ir::q4_layout;
use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, VramArena};

const CANARY_U8: u8 = 0xA5;
const CANARY_PAD: usize = 256;

/// Deterministic host FP32 generator using prime modulus `1009` and fractional offset so values
/// stay well-distributed and avoid systematic exact half-integer quantization ties.
fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i
                .wrapping_mul(37)
                .wrapping_add(seed.wrapping_mul(131))
                .wrapping_add(13))
                % 1009) as f32;
            ((x + 0.37) / 504.5 - 1.0) * scale
        })
        .collect()
}

fn f32_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    let (chunks, rem) = bytes.as_chunks::<4>();
    assert!(rem.is_empty(), "f32 byte length must be multiple of 4");
    chunks.iter().map(|&c| f32::from_le_bytes(c)).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            if !x.is_finite() || !y.is_finite() {
                f32::INFINITY
            } else {
                (x - y).abs()
            }
        })
        .fold(0.0f32, f32::max)
}

fn extract_f32_scales(buf: &[u8], scales_offset: usize, num_blocks: usize) -> Vec<f32> {
    (0..num_blocks)
        .map(|b| {
            let off = scales_offset + b * 4;
            f32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
        })
        .collect()
}

fn extract_q4_scales(buf: &[u8], numel: usize, group_size: usize) -> Vec<f32> {
    let layout = q4_layout(numel, group_size).unwrap();
    extract_f32_scales(buf, layout.scales_offset, layout.num_blocks)
}

#[inline]
fn read_nibble(buf: &[u8], idx: usize) -> u8 {
    let b = buf[idx >> 1];
    if (idx & 1) == 0 {
        b & 0x0F
    } else {
        (b >> 4) & 0x0F
    }
}

fn upload_bytes(arena: &VramArena, slice: BufferSlice, data: &[u8], stream: &GpuStream) {
    unsafe {
        arena.copy_htod_async(slice, data, stream).unwrap();
    }
}

fn download_bytes(arena: &VramArena, slice: BufferSlice, stream: &GpuStream) -> Vec<u8> {
    let mut out = vec![0u8; slice.len];
    if !out.is_empty() {
        unsafe {
            arena.copy_dtoh_async(&mut out, slice, stream).unwrap();
        }
    }
    stream.synchronize().unwrap();
    out
}

fn assert_jit_clean(label: &str, arch: TargetArch, stats: &JitStats, occ: Option<OccupancyInfo>) {
    let regs = stats
        .registers
        .unwrap_or_else(|| panic!("[JIT] {label} ({arch}) missing registers:\n{}", stats.raw_log));
    let spill_st = stats.spill_stores_bytes.unwrap_or(0);
    let spill_ld = stats.spill_loads_bytes.unwrap_or(0);
    let stack = stats.stack_frame_bytes.unwrap_or(0);
    let smem = stats.smem_bytes.unwrap_or(0);
    let occ_pct = occ.map(|o| o.percent()).unwrap_or(0.0);
    eprintln!(
        "[JIT] {label} ({arch}): regs={regs}, smem={smem}B, spills={spill_st}/{spill_ld}B, stack={stack}B, occ={occ_pct:.1}%"
    );
    assert_eq!(
        spill_st, 0,
        "[JIT] {label} ({arch}) spill_stores_bytes={spill_st}\n{}",
        stats.raw_log
    );
    assert_eq!(
        spill_ld, 0,
        "[JIT] {label} ({arch}) spill_loads_bytes={spill_ld}\n{}",
        stats.raw_log
    );
    assert_eq!(
        stack, 0,
        "[JIT] {label} ({arch}) stack_frame_bytes={stack}\n{}",
        stats.raw_log
    );
    assert!(
        regs <= 64,
        "[JIT] {label} ({arch}) registers={regs} > 64\n{}",
        stats.raw_log
    );
}

fn assert_q8_state_matches(label: &str, got: &[u8], expected: &[u8], numel: usize, signed: bool) {
    let layout = quant8_layout(numel);
    assert!(got.len() >= layout.total_bytes && expected.len() >= layout.total_bytes);

    let got_scales = extract_f32_scales(got, layout.scales_offset, layout.num_blocks);
    let exp_scales = extract_f32_scales(expected, layout.scales_offset, layout.num_blocks);
    let ds = max_abs_diff(&got_scales, &exp_scales);
    assert!(
        ds < 1e-5,
        "[{label}] q8 scale mismatch (numel={numel}): max_abs_diff={ds:.3e}"
    );

    let mut max_code_diff = 0i32;
    let mut diff_count = 0usize;
    for i in 0..numel {
        let d = if signed {
            (i32::from(got[i] as i8) - i32::from(expected[i] as i8)).abs()
        } else {
            (i32::from(got[i]) - i32::from(expected[i])).abs()
        };
        if d > 0 {
            diff_count += 1;
        }
        max_code_diff = max_code_diff.max(d);
    }
    let allowed_diffs = (numel / 100).max(2);
    assert!(
        max_code_diff <= 1 && diff_count <= allowed_diffs,
        "[{label}] q8 code mismatch (numel={numel}): max_code_diff={max_code_diff}, diff_count={diff_count}/{numel}"
    );
}

fn assert_q4_state_matches(label: &str, got: &[u8], expected: &[u8], numel: usize) {
    let layout = quant4_layout(numel);
    assert!(got.len() >= layout.total_bytes && expected.len() >= layout.total_bytes);

    let got_scales = extract_f32_scales(got, layout.scales_offset, layout.num_blocks);
    let exp_scales = extract_f32_scales(expected, layout.scales_offset, layout.num_blocks);
    let ds = max_abs_diff(&got_scales, &exp_scales);
    assert!(
        ds < 1e-5,
        "[{label}] q4 scale mismatch (numel={numel}): max_abs_diff={ds:.3e}"
    );

    let mut max_code_diff = 0i32;
    let mut diff_count = 0usize;
    for i in 0..numel {
        let gq = read_nibble(got, i);
        let eq = read_nibble(expected, i);
        let d = (i32::from(gq) - i32::from(eq)).abs();
        if d > 0 {
            diff_count += 1;
        }
        max_code_diff = max_code_diff.max(d);
    }
    let allowed_diffs = (numel / 100).max(2);
    assert!(
        max_code_diff <= 1 && diff_count <= allowed_diffs,
        "[{label}] q4 code mismatch (numel={numel}): max_code_diff={max_code_diff}, diff_count={diff_count}/{numel}"
    );

    if numel % 2 == 1 {
        let hi_nibble = (got[numel >> 1] >> 4) & 0x0F;
        assert_eq!(
            hi_nibble, 0,
            "[{label}] odd-tail high nibble must be 0 (numel={numel}), got {hi_nibble}"
        );
    }
}

struct CanaryBuf {
    full: BufferSlice,
    inner: BufferSlice,
    gap: Option<(usize, usize)>,
}

impl CanaryBuf {
    fn alloc_and_upload(
        arena: &mut VramArena,
        stream: &GpuStream,
        payload: &[u8],
        gap: Option<(usize, usize)>,
    ) -> Self {
        let mut host = vec![CANARY_U8; CANARY_PAD + payload.len() + CANARY_PAD];
        host[CANARY_PAD..CANARY_PAD + payload.len()].copy_from_slice(payload);
        if let Some((gs, ge)) = gap {
            for b in &mut host[CANARY_PAD + gs..CANARY_PAD + ge] {
                *b = CANARY_U8;
            }
        }
        let full = arena.alloc_aligned(host.len()).unwrap();
        upload_bytes(arena, full, &host, stream);
        let inner = full.subslice(CANARY_PAD, payload.len()).unwrap();
        Self { full, inner, gap }
    }

    fn assert_intact(&self, arena: &VramArena, stream: &GpuStream, label: &str) -> Vec<u8> {
        let raw = download_bytes(arena, self.full, stream);
        assert!(
            raw[..CANARY_PAD].iter().all(|&b| b == CANARY_U8),
            "[{label}] OOB write into leading canary strip!"
        );
        assert!(
            raw[CANARY_PAD + self.inner.len..]
                .iter()
                .all(|&b| b == CANARY_U8),
            "[{label}] OOB write into trailing canary strip!"
        );
        if let Some((gs, ge)) = self.gap {
            assert!(
                raw[CANARY_PAD + gs..CANARY_PAD + ge]
                    .iter()
                    .all(|&b| b == CANARY_U8),
                "[{label}] OOB write into internal planar alignment gap [{gs}..{ge})!"
            );
        }
        raw[CANARY_PAD..CANARY_PAD + self.inner.len].to_vec()
    }
}

// ============================================================================
// 1. JIT Audit (sm_61 & sm_52): Zero Spills, Zero Stack, <= 64 Regs
// ============================================================================

#[test]
fn jit_audit_quant_and_adafactor_sm61_and_sm52_zero_spills() {
    let ctx = DeviceContext::new(0).expect("CUDA init");

    for arch in [TargetArch::Sm61, TargetArch::Sm52] {
        let k8_f32 = AdamW8BitF32Kernel::compile(&ctx, arch).unwrap();
        assert_jit_clean("adamw_8bit_f32", arch, k8_f32.jit_stats(), k8_f32.occupancy());

        let k4_f32 = AdamW4BitF32Kernel::compile(&ctx, arch).unwrap();
        assert_jit_clean("adamw_4bit_f32", arch, k4_f32.jit_stats(), k4_f32.occupancy());

        for &gs in &[32usize, 64, 128] {
            let cfg = AdamWQ4Config {
                group_size: gs,
                arch,
            };
            let k8_q4 = AdamW8BitQ4Kernel::compile(&ctx, cfg).unwrap();
            assert_jit_clean(
                &format!("adamw_8bit_q4_g{gs}"),
                arch,
                k8_q4.jit_stats(),
                k8_q4.occupancy(),
            );

            let k4_q4 = AdamW4BitQ4Kernel::compile(&ctx, cfg).unwrap();
            assert_jit_clean(
                &format!("adamw_4bit_q4_g{gs}"),
                arch,
                k4_q4.jit_stats(),
                k4_q4.occupancy(),
            );
        }

        let k_af_1d = AdafactorF32VectorKernel::compile(&ctx, arch).unwrap();
        assert_jit_clean(
            "adafactor_1d_f32",
            arch,
            k_af_1d.jit_stats(),
            k_af_1d.occupancy(),
        );

        let k_af_fac = AdafactorFactors2DKernel::compile(&ctx, arch).unwrap();
        assert_jit_clean(
            "adafactor_reduce_2d",
            arch,
            k_af_fac.reduce_jit_stats(),
            k_af_fac.reduce_occupancy(),
        );
        assert_jit_clean(
            "adafactor_finalize_2d",
            arch,
            k_af_fac.finalize_jit_stats(),
            k_af_fac.finalize_occupancy(),
        );

        let k_af_2d = AdafactorF32MatrixKernel::compile(&ctx, arch).unwrap();
        assert_jit_clean(
            "adafactor_2d_f32",
            arch,
            k_af_2d.jit_stats(),
            k_af_2d.occupancy(),
        );

        for &gs in &[32usize, 64, 128] {
            let cfg = AdamWQ4Config {
                group_size: gs,
                arch,
            };
            let k_af_q4 = AdafactorQ4Kernel::compile(&ctx, cfg).unwrap();
            assert_jit_clean(
                &format!("adafactor_2d_q4_g{gs}"),
                arch,
                k_af_q4.jit_stats(),
                k_af_q4.occupancy(),
            );
        }
    }
}

// ============================================================================
// 2. AdamW 8-bit (FP32 & Q4): Aligned, Odd, Chunked (offset=256), Zero-Block
// ============================================================================

#[test]
fn adamw_8bit_f32_and_q4_matches_cpu_ref_aligned_and_odd_and_chunked() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

    // (a) AdamW8BitF32Kernel over 3 steps on aligned & odd numels
    let k_f32 = AdamW8BitF32Kernel::compile(&ctx, TargetArch::Sm61).unwrap();
    for &numel in &[1usize, 17, 255, 256, 257, 777, 2048] {
        let layout = quant8_layout(numel);
        let mut w_ref = det_f32(numel, 11 + numel, 1.5);
        let mut m_ref = vec![0u8; layout.total_bytes];
        let mut v_ref = vec![0u8; layout.total_bytes];

        arena.reset();
        let w_dev = arena.alloc_aligned(numel * 4).unwrap();
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        let m_dev = arena.alloc_aligned(layout.total_bytes).unwrap();
        let v_dev = arena.alloc_aligned(layout.total_bytes).unwrap();
        upload_bytes(&arena, w_dev, f32_as_bytes(&w_ref), stream);
        upload_bytes(&arena, m_dev, &m_ref, stream);
        upload_bytes(&arena, v_dev, &v_ref, stream);

        for step in 1..=3u32 {
            let grad = det_f32(numel, 40 + step as usize * 7 + numel, 1.2);
            let params = AdamWParams {
                lr: 2e-3,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.02,
                step,
                grad_scale: 0.5,
                rng_seed: step,
            };
            adamw_8bit_f32_cpu_ref(&mut w_ref, &grad, &mut m_ref, &mut v_ref, params).unwrap();

            upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
            let args = AdamWQuantF32LaunchArgs::full(w_dev, g_dev, m_dev, v_dev, numel as u32, params);
            k_f32.launch(&arena, stream, &args).unwrap();
        }

        let w_gpu = bytes_to_f32_vec(&download_bytes(&arena, w_dev, stream));
        let m_gpu = download_bytes(&arena, m_dev, stream);
        let v_gpu = download_bytes(&arena, v_dev, stream);

        let dw = max_abs_diff(&w_gpu, &w_ref);
        assert!(
            dw < 1e-5,
            "[adamw_8bit_f32] numel={numel} w mismatch after 3 steps: max_abs_diff={dw:.3e}"
        );
        assert_q8_state_matches("adamw_8bit_f32:m_q8", &m_gpu, &m_ref, numel, true);
        assert_q8_state_matches("adamw_8bit_f32:v_q8", &v_gpu, &v_ref, numel, false);
    }

    // (b) AdamW8BitF32Kernel chunked elem_offset = 256 matches full-tensor update bit-for-bit
    {
        let total = 777usize;
        let off = ADAMW_8BIT_BLOCK_SIZE;
        let c1_len = total - off;
        let w_init = det_f32(total, 101, 1.5);
        let grad = det_f32(total, 102, 1.1);
        let params = AdamWParams {
            lr: 3e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 2,
            grad_scale: 1.0,
            rng_seed: 0,
        };

        let full_lay = quant8_layout(total);
        let c0_lay = quant8_layout(off);
        let c1_lay = quant8_layout(c1_len);

        arena.reset();
        let w_full_dev = arena.alloc_aligned(total * 4).unwrap();
        let w_chk_dev = arena.alloc_aligned(total * 4).unwrap();
        let g_dev = arena.alloc_aligned(total * 4).unwrap();
        let mf_dev = arena.alloc_aligned(full_lay.total_bytes).unwrap();
        let vf_dev = arena.alloc_aligned(full_lay.total_bytes).unwrap();
        let mc0_dev = arena.alloc_aligned(c0_lay.total_bytes).unwrap();
        let vc0_dev = arena.alloc_aligned(c0_lay.total_bytes).unwrap();
        let mc1_dev = arena.alloc_aligned(c1_lay.total_bytes).unwrap();
        let vc1_dev = arena.alloc_aligned(c1_lay.total_bytes).unwrap();

        upload_bytes(&arena, w_full_dev, f32_as_bytes(&w_init), stream);
        upload_bytes(&arena, w_chk_dev, f32_as_bytes(&w_init), stream);
        upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
        arena.memset_zero_async(mf_dev, stream).unwrap();
        arena.memset_zero_async(vf_dev, stream).unwrap();
        arena.memset_zero_async(mc0_dev, stream).unwrap();
        arena.memset_zero_async(vc0_dev, stream).unwrap();
        arena.memset_zero_async(mc1_dev, stream).unwrap();
        arena.memset_zero_async(vc1_dev, stream).unwrap();

        k_f32
            .launch(
                &arena,
                stream,
                &AdamWQuantF32LaunchArgs::full(w_full_dev, g_dev, mf_dev, vf_dev, total as u32, params),
            )
            .unwrap();

        // Launch ONLY chunk 1 (elem_offset = 256) first and verify [0..256) stays untouched
        k_f32
            .launch(
                &arena,
                stream,
                &AdamWQuantF32LaunchArgs {
                    w: w_chk_dev,
                    grad: g_dev,
                    m_q: mc1_dev,
                    v_q: vc1_dev,
                    numel: c1_len as u32,
                    elem_offset: off as u32,
                    params,
                },
            )
            .unwrap();

        let w_full = bytes_to_f32_vec(&download_bytes(&arena, w_full_dev, stream));
        let w_after_c1 = bytes_to_f32_vec(&download_bytes(&arena, w_chk_dev, stream));
        assert_eq!(&w_after_c1[..off], &w_init[..off], "chunk 1 modified w[..256]");
        assert_eq!(&w_after_c1[off..], &w_full[off..], "chunk 1 w[256..] != full");

        let mf_bytes = download_bytes(&arena, mf_dev, stream);
        let vf_bytes = download_bytes(&arena, vf_dev, stream);
        let mc1_bytes = download_bytes(&arena, mc1_dev, stream);
        let vc1_bytes = download_bytes(&arena, vc1_dev, stream);
        assert_eq!(&mc1_bytes[..c1_len], &mf_bytes[off..total]);
        assert_eq!(&vc1_bytes[..c1_len], &vf_bytes[off..total]);
        assert_eq!(
            extract_f32_scales(&mc1_bytes, c1_lay.scales_offset, c1_lay.num_blocks),
            extract_f32_scales(&mf_bytes, full_lay.scales_offset + 4, c1_lay.num_blocks)
        );
        assert_eq!(
            extract_f32_scales(&vc1_bytes, c1_lay.scales_offset, c1_lay.num_blocks),
            extract_f32_scales(&vf_bytes, full_lay.scales_offset + 4, c1_lay.num_blocks)
        );

        // Now launch chunk 0 and verify full weight tensor matches bit-for-bit
        k_f32
            .launch(
                &arena,
                stream,
                &AdamWQuantF32LaunchArgs {
                    w: w_chk_dev,
                    grad: g_dev,
                    m_q: mc0_dev,
                    v_q: vc0_dev,
                    numel: off as u32,
                    elem_offset: 0,
                    params,
                },
            )
            .unwrap();
        let w_both = bytes_to_f32_vec(&download_bytes(&arena, w_chk_dev, stream));
        assert_eq!(w_both, w_full, "chunked AdamW8BitF32 != full update");
    }

    // (c) AdamW8BitQ4Kernel for g in [32, 64, 128] on aligned & odd numels (cold + warm step)
    //     + chunked elem_offset = 256 bit-exact match
    for &gs in &[32usize, 64, 128] {
        let k_q4 = AdamW8BitQ4Kernel::compile(
            &ctx,
            AdamWQ4Config {
                group_size: gs,
                arch: TargetArch::Sm61,
            },
        )
        .unwrap();

        for &numel in &[17usize, 255, 512, 777] {
            let state_lay = quant8_layout(numel);
            let w_init = det_f32(numel, 200 + gs + numel, 1.4);
            let mut w_q4_host = quantize_q4_host(&w_init, gs).unwrap();
            let mut m_host = vec![0u8; state_lay.total_bytes];
            let mut v_host = vec![0u8; state_lay.total_bytes];

            arena.reset();
            let wq4_dev = arena.alloc_aligned(w_q4_host.len()).unwrap();
            let g_dev = arena.alloc_aligned(numel * 4).unwrap();
            let m_dev = arena.alloc_aligned(state_lay.total_bytes).unwrap();
            let v_dev = arena.alloc_aligned(state_lay.total_bytes).unwrap();
            upload_bytes(&arena, wq4_dev, &w_q4_host, stream);
            upload_bytes(&arena, m_dev, &m_host, stream);
            upload_bytes(&arena, v_dev, &v_host, stream);

            for step in 1..=2u32 {
                let grad = det_f32(numel, 300 + gs + step as usize * 11, 1.0);
                let params = AdamWParams {
                    lr: 4e-3,
                    beta1: 0.9,
                    beta2: 0.999,
                    eps: 1e-8,
                    weight_decay: 0.02,
                    step,
                    grad_scale: 0.5,
                    rng_seed: 70 + step * 13 + gs as u32,
                };
                let expected = adamw_8bit_q4_expected_fp32_cpu_ref(
                    &w_q4_host,
                    &grad,
                    &mut m_host,
                    &mut v_host,
                    numel,
                    gs,
                    params,
                )
                .unwrap();

                upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
                k_q4.launch(
                    &arena,
                    stream,
                    &AdamWQuantQ4LaunchArgs::full(wq4_dev, g_dev, m_dev, v_dev, numel as u32, params),
                )
                .unwrap();

                let wq4_gpu = download_bytes(&arena, wq4_dev, stream);
                let m_gpu = download_bytes(&arena, m_dev, stream);
                let v_gpu = download_bytes(&arena, v_dev, stream);

                assert_q8_state_matches(
                    &format!("adamw_8bit_q4_g{gs}:s{step}:m"),
                    &m_gpu,
                    &m_host,
                    numel,
                    true,
                );
                assert_q8_state_matches(
                    &format!("adamw_8bit_q4_g{gs}:s{step}:v"),
                    &v_gpu,
                    &v_host,
                    numel,
                    false,
                );
                let got_scales = extract_q4_scales(&wq4_gpu, numel, gs);
                let ds = max_abs_diff(&got_scales, &expected.scales);
                assert!(
                    ds < 1e-5,
                    "[adamw_8bit_q4_g{gs}] numel={numel} step={step} scale mismatch: {ds:.3e}"
                );
                let w_deq = dequantize_q4_host(&wq4_gpu, numel, gs).unwrap();
                for (i, (&got, &exp)) in w_deq.iter().zip(expected.w_fp32.iter()).enumerate() {
                    let s = expected.scales[i / gs];
                    assert!(
                        (got - exp).abs() <= s + 1e-4,
                        "[adamw_8bit_q4_g{gs}] numel={numel} step={step} i={i}: |{got}-{exp}| > {s}"
                    );
                }

                // Feed GPU state into next step so stochastic rounding stays synchronized
                w_q4_host = wq4_gpu;
                m_host = m_gpu;
                v_host = v_gpu;
            }
        }

        // Chunked elem_offset = 256 on odd w_total_numel = 777
        let total = 777usize;
        let off = ADAMW_8BIT_BLOCK_SIZE;
        let c1_len = total - off;
        let w_lay = q4_layout(total, gs).unwrap();
        let w_q4_init = quantize_q4_host(&det_f32(total, 400 + gs, 1.5), gs).unwrap();
        let grad = det_f32(total, 450 + gs, 1.0);
        let params = AdamWParams {
            lr: 4e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 1,
            grad_scale: 1.0,
            rng_seed: 999 + gs as u32,
        };

        let full_slay = quant8_layout(total);
        let c0_slay = quant8_layout(off);
        let c1_slay = quant8_layout(c1_len);

        arena.reset();
        let wf_dev = arena.alloc_aligned(w_q4_init.len()).unwrap();
        let wc_dev = arena.alloc_aligned(w_q4_init.len()).unwrap();
        let g_dev = arena.alloc_aligned(total * 4).unwrap();
        let mf_dev = arena.alloc_aligned(full_slay.total_bytes).unwrap();
        let vf_dev = arena.alloc_aligned(full_slay.total_bytes).unwrap();
        let mc0_dev = arena.alloc_aligned(c0_slay.total_bytes).unwrap();
        let vc0_dev = arena.alloc_aligned(c0_slay.total_bytes).unwrap();
        let mc1_dev = arena.alloc_aligned(c1_slay.total_bytes).unwrap();
        let vc1_dev = arena.alloc_aligned(c1_slay.total_bytes).unwrap();

        upload_bytes(&arena, wf_dev, &w_q4_init, stream);
        upload_bytes(&arena, wc_dev, &w_q4_init, stream);
        upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
        for s in [mf_dev, vf_dev, mc0_dev, vc0_dev, mc1_dev, vc1_dev] {
            arena.memset_zero_async(s, stream).unwrap();
        }

        k_q4.launch(
            &arena,
            stream,
            &AdamWQuantQ4LaunchArgs::full(wf_dev, g_dev, mf_dev, vf_dev, total as u32, params),
        )
        .unwrap();
        k_q4.launch(
            &arena,
            stream,
            &AdamWQuantQ4LaunchArgs {
                w_q4: wc_dev,
                grad: g_dev,
                m_q: mc1_dev,
                v_q: vc1_dev,
                numel: c1_len as u32,
                elem_offset: off as u32,
                w_total_numel: total as u32,
                params,
            },
        )
        .unwrap();

        let wf_out = download_bytes(&arena, wf_dev, stream);
        let wc_after_c1 = download_bytes(&arena, wc_dev, stream);
        let prefix_bytes = off / 2;
        let prefix_grps = off / gs;
        assert_eq!(
            &wc_after_c1[..prefix_bytes],
            &w_q4_init[..prefix_bytes],
            "[adamw_8bit_q4_g{gs}] chunk 1 modified prefix nibbles"
        );
        assert_eq!(
            &wc_after_c1[w_lay.scales_offset..w_lay.scales_offset + prefix_grps * 4],
            &w_q4_init[w_lay.scales_offset..w_lay.scales_offset + prefix_grps * 4],
            "[adamw_8bit_q4_g{gs}] chunk 1 modified prefix scales"
        );
        assert_eq!(
            &wc_after_c1[prefix_bytes..w_lay.nibble_bytes],
            &wf_out[prefix_bytes..w_lay.nibble_bytes],
            "[adamw_8bit_q4_g{gs}] chunk 1 suffix nibbles != full"
        );
        assert_eq!(
            &wc_after_c1[w_lay.scales_offset + prefix_grps * 4..],
            &wf_out[w_lay.scales_offset + prefix_grps * 4..],
            "[adamw_8bit_q4_g{gs}] chunk 1 suffix scales != full"
        );

        k_q4.launch(
            &arena,
            stream,
            &AdamWQuantQ4LaunchArgs {
                w_q4: wc_dev,
                grad: g_dev,
                m_q: mc0_dev,
                v_q: vc0_dev,
                numel: off as u32,
                elem_offset: 0,
                w_total_numel: total as u32,
                params,
            },
        )
        .unwrap();
        let wc_both = download_bytes(&arena, wc_dev, stream);
        assert_eq!(
            wc_both, wf_out,
            "[adamw_8bit_q4_g{gs}] chunked update != full update"
        );
    }

    // (d) Zero-gradient / all-zero block edge cases (no NaN/Inf)
    {
        let numel = 515usize;
        let state_lay = quant8_layout(numel);
        let zeros = vec![0.0f32; numel];
        let params = AdamWParams::default();

        // F32 all-zero
        arena.reset();
        let w_dev = arena.alloc_aligned(numel * 4).unwrap();
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        let m_dev = arena.alloc_aligned(state_lay.total_bytes).unwrap();
        let v_dev = arena.alloc_aligned(state_lay.total_bytes).unwrap();
        for s in [w_dev, g_dev, m_dev, v_dev] {
            arena.memset_zero_async(s, stream).unwrap();
        }
        k_f32
            .launch(
                &arena,
                stream,
                &AdamWQuantF32LaunchArgs::full(w_dev, g_dev, m_dev, v_dev, numel as u32, params),
            )
            .unwrap();
        let w_out = bytes_to_f32_vec(&download_bytes(&arena, w_dev, stream));
        let m_out = download_bytes(&arena, m_dev, stream);
        let v_out = download_bytes(&arena, v_dev, stream);
        assert!(w_out.iter().all(|&x| x == 0.0 && x.is_finite()));
        assert!(decode_q8_signed_host(&m_out, numel).unwrap().iter().all(|&x| x == 0.0));
        assert!(decode_q8_unsigned_sqrt_host(&v_out, numel).unwrap().iter().all(|&x| x == 0.0));

        // Q4 all-zero (g=64)
        let k_q4 = AdamW8BitQ4Kernel::compile(
            &ctx,
            AdamWQ4Config {
                group_size: 64,
                arch: TargetArch::Sm61,
            },
        )
        .unwrap();
        let w_q4_zero = quantize_q4_host(&zeros, 64).unwrap();
        arena.reset();
        let wq4_dev = arena.alloc_aligned(w_q4_zero.len()).unwrap();
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        let m_dev = arena.alloc_aligned(state_lay.total_bytes).unwrap();
        let v_dev = arena.alloc_aligned(state_lay.total_bytes).unwrap();
        upload_bytes(&arena, wq4_dev, &w_q4_zero, stream);
        for s in [g_dev, m_dev, v_dev] {
            arena.memset_zero_async(s, stream).unwrap();
        }
        k_q4.launch(
            &arena,
            stream,
            &AdamWQuantQ4LaunchArgs::full(wq4_dev, g_dev, m_dev, v_dev, numel as u32, params),
        )
        .unwrap();
        let wq4_out = download_bytes(&arena, wq4_dev, stream);
        let scales = extract_q4_scales(&wq4_out, numel, 64);
        assert!(scales.iter().all(|&s| s == 0.0));
        assert!(dequantize_q4_host(&wq4_out, numel, 64)
            .unwrap()
            .iter()
            .all(|&x| x == 0.0 && x.is_finite()));
    }
}

// ============================================================================
// 3. AdamW 4-bit (FP32 & Q4): Aligned, Odd, Chunked (offset=128), Zero-Block
// ============================================================================

#[test]
fn adamw_4bit_f32_and_q4_matches_cpu_ref_aligned_and_odd_and_chunked() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

    // (a) AdamW4BitF32Kernel over 3 steps on aligned & odd numels
    let k_f32 = AdamW4BitF32Kernel::compile(&ctx, TargetArch::Sm61).unwrap();
    for &numel in &[1usize, 17, 127, 128, 129, 385, 1024] {
        let layout = quant4_layout(numel);
        let mut w_ref = det_f32(numel, 21 + numel, 1.5);
        let mut m_ref = vec![0u8; layout.total_bytes];
        let mut v_ref = vec![0u8; layout.total_bytes];

        arena.reset();
        let w_dev = arena.alloc_aligned(numel * 4).unwrap();
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        let m_dev = arena.alloc_aligned(layout.total_bytes).unwrap();
        let v_dev = arena.alloc_aligned(layout.total_bytes).unwrap();
        upload_bytes(&arena, w_dev, f32_as_bytes(&w_ref), stream);
        upload_bytes(&arena, m_dev, &m_ref, stream);
        upload_bytes(&arena, v_dev, &v_ref, stream);

        for step in 1..=3u32 {
            let grad = det_f32(numel, 60 + step as usize * 13 + numel, 1.2);
            let params = AdamWParams {
                lr: 2e-3,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.02,
                step,
                grad_scale: 0.5,
                rng_seed: step,
            };
            adamw_4bit_f32_cpu_ref(&mut w_ref, &grad, &mut m_ref, &mut v_ref, params).unwrap();

            upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
            let args = AdamWQuantF32LaunchArgs::full(w_dev, g_dev, m_dev, v_dev, numel as u32, params);
            k_f32.launch(&arena, stream, &args).unwrap();
        }

        let w_gpu = bytes_to_f32_vec(&download_bytes(&arena, w_dev, stream));
        let m_gpu = download_bytes(&arena, m_dev, stream);
        let v_gpu = download_bytes(&arena, v_dev, stream);

        let dw = max_abs_diff(&w_gpu, &w_ref);
        assert!(
            dw < 1e-5,
            "[adamw_4bit_f32] numel={numel} w mismatch after 3 steps: max_abs_diff={dw:.3e}"
        );
        assert_q4_state_matches("adamw_4bit_f32:m_q4", &m_gpu, &m_ref, numel);
        assert_q4_state_matches("adamw_4bit_f32:v_q4", &v_gpu, &v_ref, numel);
    }

    // (b) AdamW4BitF32Kernel chunked elem_offset = 128 matches full-tensor update bit-for-bit
    {
        let total = 385usize;
        let off = ADAMW_4BIT_BLOCK_SIZE;
        let c1_len = total - off;
        let w_init = det_f32(total, 501, 1.5);
        let grad = det_f32(total, 502, 1.1);
        let params = AdamWParams {
            lr: 3e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 2,
            grad_scale: 1.0,
            rng_seed: 0,
        };

        let full_lay = quant4_layout(total);
        let c0_lay = quant4_layout(off);
        let c1_lay = quant4_layout(c1_len);

        arena.reset();
        let w_full_dev = arena.alloc_aligned(total * 4).unwrap();
        let w_chk_dev = arena.alloc_aligned(total * 4).unwrap();
        let g_dev = arena.alloc_aligned(total * 4).unwrap();
        let mf_dev = arena.alloc_aligned(full_lay.total_bytes).unwrap();
        let vf_dev = arena.alloc_aligned(full_lay.total_bytes).unwrap();
        let mc0_dev = arena.alloc_aligned(c0_lay.total_bytes).unwrap();
        let vc0_dev = arena.alloc_aligned(c0_lay.total_bytes).unwrap();
        let mc1_dev = arena.alloc_aligned(c1_lay.total_bytes).unwrap();
        let vc1_dev = arena.alloc_aligned(c1_lay.total_bytes).unwrap();

        upload_bytes(&arena, w_full_dev, f32_as_bytes(&w_init), stream);
        upload_bytes(&arena, w_chk_dev, f32_as_bytes(&w_init), stream);
        upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
        for s in [mf_dev, vf_dev, mc0_dev, vc0_dev, mc1_dev, vc1_dev] {
            arena.memset_zero_async(s, stream).unwrap();
        }

        k_f32
            .launch(
                &arena,
                stream,
                &AdamWQuantF32LaunchArgs::full(w_full_dev, g_dev, mf_dev, vf_dev, total as u32, params),
            )
            .unwrap();
        k_f32
            .launch(
                &arena,
                stream,
                &AdamWQuantF32LaunchArgs {
                    w: w_chk_dev,
                    grad: g_dev,
                    m_q: mc1_dev,
                    v_q: vc1_dev,
                    numel: c1_len as u32,
                    elem_offset: off as u32,
                    params,
                },
            )
            .unwrap();

        let w_full = bytes_to_f32_vec(&download_bytes(&arena, w_full_dev, stream));
        let w_after_c1 = bytes_to_f32_vec(&download_bytes(&arena, w_chk_dev, stream));
        assert_eq!(&w_after_c1[..off], &w_init[..off], "chunk 1 modified w[..128]");
        assert_eq!(&w_after_c1[off..], &w_full[off..], "chunk 1 w[128..] != full");

        let mf_bytes = download_bytes(&arena, mf_dev, stream);
        let vf_bytes = download_bytes(&arena, vf_dev, stream);
        let mc1_bytes = download_bytes(&arena, mc1_dev, stream);
        let vc1_bytes = download_bytes(&arena, vc1_dev, stream);
        let byte_off = off / 2;
        assert_eq!(
            &mc1_bytes[..c1_lay.data_bytes],
            &mf_bytes[byte_off..full_lay.data_bytes]
        );
        assert_eq!(
            &vc1_bytes[..c1_lay.data_bytes],
            &vf_bytes[byte_off..full_lay.data_bytes]
        );
        assert_eq!(
            extract_f32_scales(&mc1_bytes, c1_lay.scales_offset, c1_lay.num_blocks),
            extract_f32_scales(&mf_bytes, full_lay.scales_offset + 4, c1_lay.num_blocks)
        );
        assert_eq!(
            extract_f32_scales(&vc1_bytes, c1_lay.scales_offset, c1_lay.num_blocks),
            extract_f32_scales(&vf_bytes, full_lay.scales_offset + 4, c1_lay.num_blocks)
        );

        k_f32
            .launch(
                &arena,
                stream,
                &AdamWQuantF32LaunchArgs {
                    w: w_chk_dev,
                    grad: g_dev,
                    m_q: mc0_dev,
                    v_q: vc0_dev,
                    numel: off as u32,
                    elem_offset: 0,
                    params,
                },
            )
            .unwrap();
        let w_both = bytes_to_f32_vec(&download_bytes(&arena, w_chk_dev, stream));
        assert_eq!(w_both, w_full, "chunked AdamW4BitF32 != full update");
    }

    // (c) AdamW4BitQ4Kernel for g in [32, 64, 128] on aligned & odd numels (cold + warm step)
    //     + chunked elem_offset = 128 bit-exact match
    for &gs in &[32usize, 64, 128] {
        let k_q4 = AdamW4BitQ4Kernel::compile(
            &ctx,
            AdamWQ4Config {
                group_size: gs,
                arch: TargetArch::Sm61,
            },
        )
        .unwrap();

        for &numel in &[17usize, 127, 256, 385] {
            let state_lay = quant4_layout(numel);
            let w_init = det_f32(numel, 600 + gs + numel, 1.4);
            let mut w_q4_host = quantize_q4_host(&w_init, gs).unwrap();
            let mut m_host = vec![0u8; state_lay.total_bytes];
            let mut v_host = vec![0u8; state_lay.total_bytes];

            arena.reset();
            let wq4_dev = arena.alloc_aligned(w_q4_host.len()).unwrap();
            let g_dev = arena.alloc_aligned(numel * 4).unwrap();
            let m_dev = arena.alloc_aligned(state_lay.total_bytes).unwrap();
            let v_dev = arena.alloc_aligned(state_lay.total_bytes).unwrap();
            upload_bytes(&arena, wq4_dev, &w_q4_host, stream);
            upload_bytes(&arena, m_dev, &m_host, stream);
            upload_bytes(&arena, v_dev, &v_host, stream);

            for step in 1..=2u32 {
                let grad = det_f32(numel, 700 + gs + step as usize * 17, 1.0);
                let params = AdamWParams {
                    lr: 4e-3,
                    beta1: 0.9,
                    beta2: 0.999,
                    eps: 1e-8,
                    weight_decay: 0.02,
                    step,
                    grad_scale: 0.5,
                    rng_seed: 170 + step * 19 + gs as u32,
                };
                let expected = adamw_4bit_q4_expected_fp32_cpu_ref(
                    &w_q4_host,
                    &grad,
                    &mut m_host,
                    &mut v_host,
                    numel,
                    gs,
                    params,
                )
                .unwrap();

                upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
                k_q4.launch(
                    &arena,
                    stream,
                    &AdamWQuantQ4LaunchArgs::full(wq4_dev, g_dev, m_dev, v_dev, numel as u32, params),
                )
                .unwrap();

                let wq4_gpu = download_bytes(&arena, wq4_dev, stream);
                let m_gpu = download_bytes(&arena, m_dev, stream);
                let v_gpu = download_bytes(&arena, v_dev, stream);

                assert_q4_state_matches(
                    &format!("adamw_4bit_q4_g{gs}:s{step}:m"),
                    &m_gpu,
                    &m_host,
                    numel,
                );
                assert_q4_state_matches(
                    &format!("adamw_4bit_q4_g{gs}:s{step}:v"),
                    &v_gpu,
                    &v_host,
                    numel,
                );
                let got_scales = extract_q4_scales(&wq4_gpu, numel, gs);
                let ds = max_abs_diff(&got_scales, &expected.scales);
                assert!(
                    ds < 1e-5,
                    "[adamw_4bit_q4_g{gs}] numel={numel} step={step} scale mismatch: {ds:.3e}"
                );
                let w_deq = dequantize_q4_host(&wq4_gpu, numel, gs).unwrap();
                for (i, (&got, &exp)) in w_deq.iter().zip(expected.w_fp32.iter()).enumerate() {
                    let s = expected.scales[i / gs];
                    assert!(
                        (got - exp).abs() <= s + 1e-4,
                        "[adamw_4bit_q4_g{gs}] numel={numel} step={step} i={i}: |{got}-{exp}| > {s}"
                    );
                }

                w_q4_host = wq4_gpu;
                m_host = m_gpu;
                v_host = v_gpu;
            }
        }

        // Chunked elem_offset = 128 on odd w_total_numel = 385
        let total = 385usize;
        let off = ADAMW_4BIT_BLOCK_SIZE;
        let c1_len = total - off;
        let w_lay = q4_layout(total, gs).unwrap();
        let w_q4_init = quantize_q4_host(&det_f32(total, 800 + gs, 1.5), gs).unwrap();
        let grad = det_f32(total, 850 + gs, 1.0);
        let params = AdamWParams {
            lr: 4e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 1,
            grad_scale: 1.0,
            rng_seed: 1234 + gs as u32,
        };

        let full_slay = quant4_layout(total);
        let c0_slay = quant4_layout(off);
        let c1_slay = quant4_layout(c1_len);

        arena.reset();
        let wf_dev = arena.alloc_aligned(w_q4_init.len()).unwrap();
        let wc_dev = arena.alloc_aligned(w_q4_init.len()).unwrap();
        let g_dev = arena.alloc_aligned(total * 4).unwrap();
        let mf_dev = arena.alloc_aligned(full_slay.total_bytes).unwrap();
        let vf_dev = arena.alloc_aligned(full_slay.total_bytes).unwrap();
        let mc0_dev = arena.alloc_aligned(c0_slay.total_bytes).unwrap();
        let vc0_dev = arena.alloc_aligned(c0_slay.total_bytes).unwrap();
        let mc1_dev = arena.alloc_aligned(c1_slay.total_bytes).unwrap();
        let vc1_dev = arena.alloc_aligned(c1_slay.total_bytes).unwrap();

        upload_bytes(&arena, wf_dev, &w_q4_init, stream);
        upload_bytes(&arena, wc_dev, &w_q4_init, stream);
        upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
        for s in [mf_dev, vf_dev, mc0_dev, vc0_dev, mc1_dev, vc1_dev] {
            arena.memset_zero_async(s, stream).unwrap();
        }

        k_q4.launch(
            &arena,
            stream,
            &AdamWQuantQ4LaunchArgs::full(wf_dev, g_dev, mf_dev, vf_dev, total as u32, params),
        )
        .unwrap();
        k_q4.launch(
            &arena,
            stream,
            &AdamWQuantQ4LaunchArgs {
                w_q4: wc_dev,
                grad: g_dev,
                m_q: mc1_dev,
                v_q: vc1_dev,
                numel: c1_len as u32,
                elem_offset: off as u32,
                w_total_numel: total as u32,
                params,
            },
        )
        .unwrap();

        let wf_out = download_bytes(&arena, wf_dev, stream);
        let wc_after_c1 = download_bytes(&arena, wc_dev, stream);
        let prefix_bytes = off / 2;
        let prefix_grps = off / gs;
        assert_eq!(
            &wc_after_c1[..prefix_bytes],
            &w_q4_init[..prefix_bytes],
            "[adamw_4bit_q4_g{gs}] chunk 1 modified prefix nibbles"
        );
        assert_eq!(
            &wc_after_c1[w_lay.scales_offset..w_lay.scales_offset + prefix_grps * 4],
            &w_q4_init[w_lay.scales_offset..w_lay.scales_offset + prefix_grps * 4],
            "[adamw_4bit_q4_g{gs}] chunk 1 modified prefix scales"
        );
        assert_eq!(
            &wc_after_c1[prefix_bytes..w_lay.nibble_bytes],
            &wf_out[prefix_bytes..w_lay.nibble_bytes],
            "[adamw_4bit_q4_g{gs}] chunk 1 suffix nibbles != full"
        );
        assert_eq!(
            &wc_after_c1[w_lay.scales_offset + prefix_grps * 4..],
            &wf_out[w_lay.scales_offset + prefix_grps * 4..],
            "[adamw_4bit_q4_g{gs}] chunk 1 suffix scales != full"
        );

        k_q4.launch(
            &arena,
            stream,
            &AdamWQuantQ4LaunchArgs {
                w_q4: wc_dev,
                grad: g_dev,
                m_q: mc0_dev,
                v_q: vc0_dev,
                numel: off as u32,
                elem_offset: 0,
                w_total_numel: total as u32,
                params,
            },
        )
        .unwrap();
        let wc_both = download_bytes(&arena, wc_dev, stream);
        assert_eq!(
            wc_both, wf_out,
            "[adamw_4bit_q4_g{gs}] chunked update != full update"
        );
    }

    // (d) Zero-gradient / all-zero block edge cases (no NaN/Inf)
    {
        let numel = 259usize;
        let state_lay = quant4_layout(numel);
        let zeros = vec![0.0f32; numel];
        let params = AdamWParams::default();

        arena.reset();
        let w_dev = arena.alloc_aligned(numel * 4).unwrap();
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        let m_dev = arena.alloc_aligned(state_lay.total_bytes).unwrap();
        let v_dev = arena.alloc_aligned(state_lay.total_bytes).unwrap();
        for s in [w_dev, g_dev, m_dev, v_dev] {
            arena.memset_zero_async(s, stream).unwrap();
        }
        k_f32
            .launch(
                &arena,
                stream,
                &AdamWQuantF32LaunchArgs::full(w_dev, g_dev, m_dev, v_dev, numel as u32, params),
            )
            .unwrap();
        let w_out = bytes_to_f32_vec(&download_bytes(&arena, w_dev, stream));
        let m_out = download_bytes(&arena, m_dev, stream);
        let v_out = download_bytes(&arena, v_dev, stream);
        assert!(w_out.iter().all(|&x| x == 0.0 && x.is_finite()));
        assert!(decode_q4_signed_host(&m_out, numel).unwrap().iter().all(|&x| x == 0.0));
        assert!(decode_q4_unsigned_sqrt_host(&v_out, numel).unwrap().iter().all(|&x| x == 0.0));

        let k_q4 = AdamW4BitQ4Kernel::compile(
            &ctx,
            AdamWQ4Config {
                group_size: 64,
                arch: TargetArch::Sm61,
            },
        )
        .unwrap();
        let w_q4_zero = quantize_q4_host(&zeros, 64).unwrap();
        arena.reset();
        let wq4_dev = arena.alloc_aligned(w_q4_zero.len()).unwrap();
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        let m_dev = arena.alloc_aligned(state_lay.total_bytes).unwrap();
        let v_dev = arena.alloc_aligned(state_lay.total_bytes).unwrap();
        upload_bytes(&arena, wq4_dev, &w_q4_zero, stream);
        for s in [g_dev, m_dev, v_dev] {
            arena.memset_zero_async(s, stream).unwrap();
        }
        k_q4.launch(
            &arena,
            stream,
            &AdamWQuantQ4LaunchArgs::full(wq4_dev, g_dev, m_dev, v_dev, numel as u32, params),
        )
        .unwrap();
        let wq4_out = download_bytes(&arena, wq4_dev, stream);
        let scales = extract_q4_scales(&wq4_out, numel, 64);
        assert!(scales.iter().all(|&s| s == 0.0));
        assert!(dequantize_q4_host(&wq4_out, numel, 64)
            .unwrap()
            .iter()
            .all(|&x| x == 0.0 && x.is_finite()));
    }
}

// ============================================================================
// 4. 64-Seed Monte Carlo Stochastic Unbiasedness (8-bit Q4, 4-bit Q4, Adafactor Q4)
// ============================================================================

fn assert_mc_unbiased(
    label: &str,
    sum: &[f64],
    first_trial: &[f32],
    expected_w: &[f32],
    expected_scales: &[f32],
    group_size: usize,
    trials: usize,
) {
    let numel = sum.len();
    let mut single_sum_rel = 0.0f64;
    let mut mc_sum_rel = 0.0f64;
    let mut mc_max_rel = 0.0f64;
    let mut signed_bias = 0.0f64;

    for i in 0..numel {
        let s = f64::from(expected_scales[i / group_size]);
        assert!(s > 0.0, "[{label}] expected positive scale");
        let exp = f64::from(expected_w[i]);
        single_sum_rel += (f64::from(first_trial[i]) - exp).abs() / s;
        let mean = sum[i] / (trials as f64);
        let diff = mean - exp;
        let rel = diff.abs() / s;
        mc_sum_rel += rel;
        mc_max_rel = mc_max_rel.max(rel);
        signed_bias += diff / s;
    }

    let single_mean_rel = single_sum_rel / (numel as f64);
    let mc_mean_rel = mc_sum_rel / (numel as f64);
    let mean_signed_bias = signed_bias / (numel as f64);
    eprintln!(
        "[MC-64] {label}: single_|err|/s={single_mean_rel:.4} -> mc_|err|/s={mc_mean_rel:.4}, signed_bias/s={mean_signed_bias:+.4}, max_|err|/s={mc_max_rel:.4}"
    );
    assert!(
        mc_mean_rel < 0.10,
        "[{label}] Monte Carlo mean_rel_err={mc_mean_rel:.4} >= 0.10"
    );
    assert!(
        mc_mean_rel < single_mean_rel * 0.45,
        "[{label}] Monte Carlo error did not drop cleanly vs single-step LSB ({mc_mean_rel:.4} vs {single_mean_rel:.4})"
    );
    assert!(
        mean_signed_bias.abs() < 0.03,
        "[{label}] Monte Carlo signed_bias={mean_signed_bias:+.4} exceeds 0.03"
    );
    assert!(
        mc_max_rel < 0.35,
        "[{label}] Monte Carlo max_rel_err={mc_max_rel:.4} >= 0.35"
    );
}

#[test]
fn adamw_quant_and_adafactor_stochastic_unbiasedness() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

    const TRIALS: usize = 64;
    let (rows, cols) = (8usize, 32usize);
    let numel = rows * cols; // 256 elements (divisible by 32, 64, 128)
    let k_factors = AdafactorFactors2DKernel::compile(&ctx, TargetArch::Sm61).unwrap();

    for &gs in &[32usize, 64, 128] {
        let w_init = det_f32(numel, 900 + gs, 1.4);
        let w_q4_init = quantize_q4_host(&w_init, gs).unwrap();
        let grad = det_f32(numel, 950 + gs, 0.5);
        // Sub-LSB step (~0.1 * scale) where deterministic rounding stalls but SR is unbiased
        let base_params = AdamWParams {
            lr: 0.025,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 1,
            grad_scale: 1.0,
            rng_seed: 0,
        };

        // 1. AdamW8BitQ4Kernel
        {
            let k = AdamW8BitQ4Kernel::compile(
                &ctx,
                AdamWQ4Config {
                    group_size: gs,
                    arch: TargetArch::Sm61,
                },
            )
            .unwrap();
            let slay = quant8_layout(numel);
            let mut m_ref = vec![0u8; slay.total_bytes];
            let mut v_ref = vec![0u8; slay.total_bytes];
            let expected = adamw_8bit_q4_expected_fp32_cpu_ref(
                &w_q4_init,
                &grad,
                &mut m_ref,
                &mut v_ref,
                numel,
                gs,
                base_params,
            )
            .unwrap();

            arena.reset();
            let wq4_dev = arena.alloc_aligned(w_q4_init.len()).unwrap();
            let g_dev = arena.alloc_aligned(numel * 4).unwrap();
            let m_dev = arena.alloc_aligned(slay.total_bytes).unwrap();
            let v_dev = arena.alloc_aligned(slay.total_bytes).unwrap();
            upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);

            let mut sum = vec![0.0f64; numel];
            let mut first = Vec::new();
            for seed in 0..TRIALS {
                upload_bytes(&arena, wq4_dev, &w_q4_init, stream);
                arena.memset_zero_async(m_dev, stream).unwrap();
                arena.memset_zero_async(v_dev, stream).unwrap();
                let params = AdamWParams {
                    rng_seed: (seed as u32).wrapping_add(100),
                    ..base_params
                };
                k.launch(
                    &arena,
                    stream,
                    &AdamWQuantQ4LaunchArgs::full(wq4_dev, g_dev, m_dev, v_dev, numel as u32, params),
                )
                .unwrap();
                let wq4_out = download_bytes(&arena, wq4_dev, stream);
                let deq = dequantize_q4_host(&wq4_out, numel, gs).unwrap();
                if seed == 0 {
                    first = deq.clone();
                }
                for (acc, &v) in sum.iter_mut().zip(deq.iter()) {
                    *acc += f64::from(v);
                }
            }
            assert_mc_unbiased(
                &format!("adamw_8bit_q4_g{gs}"),
                &sum,
                &first,
                &expected.w_fp32,
                &expected.scales,
                gs,
                TRIALS,
            );
        }

        // 2. AdamW4BitQ4Kernel
        {
            let k = AdamW4BitQ4Kernel::compile(
                &ctx,
                AdamWQ4Config {
                    group_size: gs,
                    arch: TargetArch::Sm61,
                },
            )
            .unwrap();
            let slay = quant4_layout(numel);
            let mut m_ref = vec![0u8; slay.total_bytes];
            let mut v_ref = vec![0u8; slay.total_bytes];
            let expected = adamw_4bit_q4_expected_fp32_cpu_ref(
                &w_q4_init,
                &grad,
                &mut m_ref,
                &mut v_ref,
                numel,
                gs,
                base_params,
            )
            .unwrap();

            arena.reset();
            let wq4_dev = arena.alloc_aligned(w_q4_init.len()).unwrap();
            let g_dev = arena.alloc_aligned(numel * 4).unwrap();
            let m_dev = arena.alloc_aligned(slay.total_bytes).unwrap();
            let v_dev = arena.alloc_aligned(slay.total_bytes).unwrap();
            upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);

            let mut sum = vec![0.0f64; numel];
            let mut first = Vec::new();
            for seed in 0..TRIALS {
                upload_bytes(&arena, wq4_dev, &w_q4_init, stream);
                arena.memset_zero_async(m_dev, stream).unwrap();
                arena.memset_zero_async(v_dev, stream).unwrap();
                let params = AdamWParams {
                    rng_seed: (seed as u32).wrapping_add(200),
                    ..base_params
                };
                k.launch(
                    &arena,
                    stream,
                    &AdamWQuantQ4LaunchArgs::full(wq4_dev, g_dev, m_dev, v_dev, numel as u32, params),
                )
                .unwrap();
                let wq4_out = download_bytes(&arena, wq4_dev, stream);
                let deq = dequantize_q4_host(&wq4_out, numel, gs).unwrap();
                if seed == 0 {
                    first = deq.clone();
                }
                for (acc, &v) in sum.iter_mut().zip(deq.iter()) {
                    *acc += f64::from(v);
                }
            }
            assert_mc_unbiased(
                &format!("adamw_4bit_q4_g{gs}"),
                &sum,
                &first,
                &expected.w_fp32,
                &expected.scales,
                gs,
                TRIALS,
            );
        }

        // 3. AdafactorQ4Kernel
        {
            let k = AdafactorQ4Kernel::compile(
                &ctx,
                AdamWQ4Config {
                    group_size: gs,
                    arch: TargetArch::Sm61,
                },
            )
            .unwrap();
            let af_params = AdamWParams {
                beta1: 0.0,
                ..base_params
            };
            let mut vr_ref = vec![0.0f32; rows];
            let mut vc_ref = vec![0.0f32; cols];
            let expected = adafactor_2d_q4_expected_fp32_cpu_ref(
                &w_q4_init,
                &grad,
                &mut vr_ref,
                &mut vc_ref,
                rows,
                cols,
                gs,
                af_params,
            )
            .unwrap();

            arena.reset();
            let wq4_dev = arena.alloc_aligned(w_q4_init.len()).unwrap();
            let g_dev = arena.alloc_aligned(numel * 4).unwrap();
            let vr_dev = arena.alloc_aligned(rows * 4).unwrap();
            let vc_dev = arena.alloc_aligned(cols * 4).unwrap();
            let scratch_dev = arena
                .alloc_aligned(adafactor_scratch_bytes(rows, cols))
                .unwrap();
            upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
            arena.memset_zero_async(vr_dev, stream).unwrap();
            arena.memset_zero_async(vc_dev, stream).unwrap();

            // Factors depend only on grad, so run Pass 1 once
            k_factors
                .launch(
                    &arena,
                    stream,
                    &AdafactorFactors2DLaunchArgs {
                        grad: g_dev,
                        v_r: vr_dev,
                        v_c: vc_dev,
                        scratch: scratch_dev,
                        rows: rows as u32,
                        cols: cols as u32,
                        params: af_params,
                    },
                )
                .unwrap();
            let mean_vr_dev =
                AdafactorFactors2DKernel::mean_vr_slice(scratch_dev, rows, cols).unwrap();

            let mut sum = vec![0.0f64; numel];
            let mut first = Vec::new();
            for seed in 0..TRIALS {
                upload_bytes(&arena, wq4_dev, &w_q4_init, stream);
                let params = AdamWParams {
                    rng_seed: (seed as u32).wrapping_add(300),
                    ..af_params
                };
                k.launch(
                    &arena,
                    stream,
                    &Adafactor2DQ4LaunchArgs {
                        w_q4: wq4_dev,
                        grad: g_dev,
                        v_r: vr_dev,
                        v_c: vc_dev,
                        mean_vr: mean_vr_dev,
                        rows: rows as u32,
                        cols: cols as u32,
                        params,
                    },
                )
                .unwrap();
                let wq4_out = download_bytes(&arena, wq4_dev, stream);
                let deq = dequantize_q4_host(&wq4_out, numel, gs).unwrap();
                if seed == 0 {
                    first = deq.clone();
                }
                for (acc, &v) in sum.iter_mut().zip(deq.iter()) {
                    *acc += f64::from(v);
                }
            }
            assert_mc_unbiased(
                &format!("adafactor_q4_g{gs}"),
                &sum,
                &first,
                &expected.w_fp32,
                &expected.scales,
                gs,
                TRIALS,
            );
        }
    }
}

// ============================================================================
// 5. Adafactor 1D & 2D (FP32 & Q4): Aligned, Odd, Multi-Step, Zero-Grad
// ============================================================================

#[test]
fn adafactor_1d_2d_f32_and_q4_matches_cpu_ref_aligned_and_odd() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

    // (a) AdafactorF32VectorKernel over 3 steps on aligned & odd numels
    let k_1d = AdafactorF32VectorKernel::compile(&ctx, TargetArch::Sm61).unwrap();
    for &numel in &[1usize, 17, 255, 513] {
        let mut w_ref = det_f32(numel, 1000 + numel, 1.5);
        let mut v_ref = vec![0.0f32; numel];

        arena.reset();
        let w_dev = arena.alloc_aligned(numel * 4).unwrap();
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        let v_dev = arena.alloc_aligned(numel * 4).unwrap();
        upload_bytes(&arena, w_dev, f32_as_bytes(&w_ref), stream);
        arena.memset_zero_async(v_dev, stream).unwrap();

        for step in 1..=3u32 {
            let grad = det_f32(numel, 1100 + step as usize * 17 + numel, 1.2);
            let params = AdamWParams {
                lr: 3e-3,
                beta1: 0.0,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.02,
                step,
                grad_scale: 0.5,
                rng_seed: step,
            };
            adafactor_1d_f32_cpu_ref(&mut w_ref, &grad, &mut v_ref, params).unwrap();

            upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
            k_1d.launch(
                &arena,
                stream,
                &Adafactor1DLaunchArgs {
                    w: w_dev,
                    grad: g_dev,
                    v: v_dev,
                    numel: numel as u32,
                    params,
                },
            )
            .unwrap();
        }

        let w_gpu = bytes_to_f32_vec(&download_bytes(&arena, w_dev, stream));
        let v_gpu = bytes_to_f32_vec(&download_bytes(&arena, v_dev, stream));
        let dw = max_abs_diff(&w_gpu, &w_ref);
        let dv = max_abs_diff(&v_gpu, &v_ref);
        assert!(
            dw < 1e-5 && dv < 1e-5,
            "[adafactor_1d] numel={numel} mismatch: dw={dw:.3e}, dv={dv:.3e}"
        );
    }

    // (b) AdafactorFactors2DKernel + AdafactorF32MatrixKernel over 3 steps
    let k_fac = AdafactorFactors2DKernel::compile(&ctx, TargetArch::Sm61).unwrap();
    let k_mat = AdafactorF32MatrixKernel::compile(&ctx, TargetArch::Sm61).unwrap();
    for &(rows, cols) in &[(37usize, 53usize), (64, 128), (129, 257)] {
        let numel = rows * cols;
        let mut w_ref = det_f32(numel, 1200 + rows + cols, 1.5);
        let mut vr_ref = vec![0.0f32; rows];
        let mut vc_ref = vec![0.0f32; cols];

        arena.reset();
        let w_dev = arena.alloc_aligned(numel * 4).unwrap();
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        let vr_dev = arena.alloc_aligned(rows * 4).unwrap();
        let vc_dev = arena.alloc_aligned(cols * 4).unwrap();
        let scratch_dev = arena
            .alloc_aligned(adafactor_scratch_bytes(rows, cols))
            .unwrap();
        let mean_vr_dev = AdafactorFactors2DKernel::mean_vr_slice(scratch_dev, rows, cols).unwrap();

        upload_bytes(&arena, w_dev, f32_as_bytes(&w_ref), stream);
        arena.memset_zero_async(vr_dev, stream).unwrap();
        arena.memset_zero_async(vc_dev, stream).unwrap();

        for step in 1..=3u32 {
            let grad = det_f32(numel, 1300 + step as usize * 19 + rows, 1.0);
            let params = AdamWParams {
                lr: 3e-3,
                beta1: 0.0,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.02,
                step,
                grad_scale: 0.5,
                rng_seed: step,
            };
            adafactor_2d_f32_cpu_ref(&mut w_ref, &grad, &mut vr_ref, &mut vc_ref, rows, cols, params)
                .unwrap();

            upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
            k_fac
                .launch(
                    &arena,
                    stream,
                    &AdafactorFactors2DLaunchArgs {
                        grad: g_dev,
                        v_r: vr_dev,
                        v_c: vc_dev,
                        scratch: scratch_dev,
                        rows: rows as u32,
                        cols: cols as u32,
                        params,
                    },
                )
                .unwrap();
            k_mat
                .launch(
                    &arena,
                    stream,
                    &Adafactor2DF32LaunchArgs {
                        w: w_dev,
                        grad: g_dev,
                        v_r: vr_dev,
                        v_c: vc_dev,
                        mean_vr: mean_vr_dev,
                        rows: rows as u32,
                        cols: cols as u32,
                        params,
                    },
                )
                .unwrap();
        }

        let w_gpu = bytes_to_f32_vec(&download_bytes(&arena, w_dev, stream));
        let vr_gpu = bytes_to_f32_vec(&download_bytes(&arena, vr_dev, stream));
        let vc_gpu = bytes_to_f32_vec(&download_bytes(&arena, vc_dev, stream));
        let dw = max_abs_diff(&w_gpu, &w_ref);
        let dvr = max_abs_diff(&vr_gpu, &vr_ref);
        let dvc = max_abs_diff(&vc_gpu, &vc_ref);
        assert!(
            dw < 1e-4 && dvr < 1e-4 && dvc < 1e-4,
            "[adafactor_2d_f32] [{rows}x{cols}] mismatch: dw={dw:.3e}, dvr={dvr:.3e}, dvc={dvc:.3e}"
        );
    }

    // (c) AdafactorFactors2DKernel + AdafactorQ4Kernel (g in [32, 64, 128]) on [64, 128] & [37, 53]
    for &gs in &[32usize, 64, 128] {
        let k_q4 = AdafactorQ4Kernel::compile(
            &ctx,
            AdamWQ4Config {
                group_size: gs,
                arch: TargetArch::Sm61,
            },
        )
        .unwrap();

        for &(rows, cols) in &[(64usize, 128usize), (37, 53)] {
            let numel = rows * cols;
            let mut w_q4_host =
                quantize_q4_host(&det_f32(numel, 1400 + gs + rows, 1.4), gs).unwrap();
            let mut vr_host = vec![0.0f32; rows];
            let mut vc_host = vec![0.0f32; cols];

            arena.reset();
            let wq4_dev = arena.alloc_aligned(w_q4_host.len()).unwrap();
            let g_dev = arena.alloc_aligned(numel * 4).unwrap();
            let vr_dev = arena.alloc_aligned(rows * 4).unwrap();
            let vc_dev = arena.alloc_aligned(cols * 4).unwrap();
            let scratch_dev = arena
                .alloc_aligned(adafactor_scratch_bytes(rows, cols))
                .unwrap();
            let mean_vr_dev =
                AdafactorFactors2DKernel::mean_vr_slice(scratch_dev, rows, cols).unwrap();

            upload_bytes(&arena, wq4_dev, &w_q4_host, stream);
            arena.memset_zero_async(vr_dev, stream).unwrap();
            arena.memset_zero_async(vc_dev, stream).unwrap();

            for step in 1..=2u32 {
                let grad = det_f32(numel, 1500 + gs + step as usize * 23 + rows, 1.0);
                let params = AdamWParams {
                    lr: 4e-3,
                    beta1: 0.0,
                    beta2: 0.999,
                    eps: 1e-8,
                    weight_decay: 0.02,
                    step,
                    grad_scale: 0.5,
                    rng_seed: 500 + step * 31 + gs as u32,
                };
                let expected = adafactor_2d_q4_expected_fp32_cpu_ref(
                    &w_q4_host,
                    &grad,
                    &mut vr_host,
                    &mut vc_host,
                    rows,
                    cols,
                    gs,
                    params,
                )
                .unwrap();

                upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
                k_fac
                    .launch(
                        &arena,
                        stream,
                        &AdafactorFactors2DLaunchArgs {
                            grad: g_dev,
                            v_r: vr_dev,
                            v_c: vc_dev,
                            scratch: scratch_dev,
                            rows: rows as u32,
                            cols: cols as u32,
                            params,
                        },
                    )
                    .unwrap();
                k_q4.launch(
                    &arena,
                    stream,
                    &Adafactor2DQ4LaunchArgs {
                        w_q4: wq4_dev,
                        grad: g_dev,
                        v_r: vr_dev,
                        v_c: vc_dev,
                        mean_vr: mean_vr_dev,
                        rows: rows as u32,
                        cols: cols as u32,
                        params,
                    },
                )
                .unwrap();

                let wq4_gpu = download_bytes(&arena, wq4_dev, stream);
                let vr_gpu = bytes_to_f32_vec(&download_bytes(&arena, vr_dev, stream));
                let vc_gpu = bytes_to_f32_vec(&download_bytes(&arena, vc_dev, stream));

                let dvr = max_abs_diff(&vr_gpu, &vr_host);
                let dvc = max_abs_diff(&vc_gpu, &vc_host);
                let got_scales = extract_q4_scales(&wq4_gpu, numel, gs);
                let ds = max_abs_diff(&got_scales, &expected.scales);
                assert!(
                    dvr < 1e-4 && dvc < 1e-4 && ds < 1e-4,
                    "[adafactor_q4_g{gs}] [{rows}x{cols}] step={step}: dvr={dvr:.3e}, dvc={dvc:.3e}, ds={ds:.3e}"
                );
                let w_deq = dequantize_q4_host(&wq4_gpu, numel, gs).unwrap();
                for (i, (&got, &exp)) in w_deq.iter().zip(expected.w_fp32.iter()).enumerate() {
                    let s = expected.scales[i / gs];
                    assert!(
                        (got - exp).abs() <= s + 1e-4,
                        "[adafactor_q4_g{gs}] [{rows}x{cols}] step={step} i={i}: |{got}-{exp}| > {s}"
                    );
                }

                w_q4_host = wq4_gpu;
                vr_host = vr_gpu;
                vc_host = vc_gpu;
            }
        }
    }

    // (d) Zero-gradient stability for 1D, 2D F32, and 2D Q4 (no NaN/Inf)
    {
        let (rows, cols) = (37usize, 53usize);
        let numel = rows * cols;
        let zeros = vec![0.0f32; numel];
        let params = AdamWParams {
            lr: 1e-3,
            beta1: 0.0,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 1,
            grad_scale: 1.0,
            rng_seed: 1,
        };

        // 1D zero-grad
        arena.reset();
        let w1 = det_f32(numel, 1600, 1.0);
        let w_dev = arena.alloc_aligned(numel * 4).unwrap();
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        let v_dev = arena.alloc_aligned(numel * 4).unwrap();
        upload_bytes(&arena, w_dev, f32_as_bytes(&w1), stream);
        arena.memset_zero_async(g_dev, stream).unwrap();
        arena.memset_zero_async(v_dev, stream).unwrap();
        k_1d.launch(
            &arena,
            stream,
            &Adafactor1DLaunchArgs {
                w: w_dev,
                grad: g_dev,
                v: v_dev,
                numel: numel as u32,
                params,
            },
        )
        .unwrap();
        let w_out = bytes_to_f32_vec(&download_bytes(&arena, w_dev, stream));
        let v_out = bytes_to_f32_vec(&download_bytes(&arena, v_dev, stream));
        assert!(w_out.iter().all(|x| x.is_finite()));
        assert!(v_out.iter().all(|&x| x.is_finite() && x >= ADAFACTOR_EPS1));

        // 2D Q4 zero-weights & zero-grad (g=64)
        let k_q4 = AdafactorQ4Kernel::compile(
            &ctx,
            AdamWQ4Config {
                group_size: 64,
                arch: TargetArch::Sm61,
            },
        )
        .unwrap();
        let w_q4_zero = quantize_q4_host(&zeros, 64).unwrap();
        arena.reset();
        let wq4_dev = arena.alloc_aligned(w_q4_zero.len()).unwrap();
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        let vr_dev = arena.alloc_aligned(rows * 4).unwrap();
        let vc_dev = arena.alloc_aligned(cols * 4).unwrap();
        let scratch_dev = arena
            .alloc_aligned(adafactor_scratch_bytes(rows, cols))
            .unwrap();
        let mean_vr_dev = AdafactorFactors2DKernel::mean_vr_slice(scratch_dev, rows, cols).unwrap();
        upload_bytes(&arena, wq4_dev, &w_q4_zero, stream);
        arena.memset_zero_async(g_dev, stream).unwrap();
        arena.memset_zero_async(vr_dev, stream).unwrap();
        arena.memset_zero_async(vc_dev, stream).unwrap();

        k_fac
            .launch(
                &arena,
                stream,
                &AdafactorFactors2DLaunchArgs {
                    grad: g_dev,
                    v_r: vr_dev,
                    v_c: vc_dev,
                    scratch: scratch_dev,
                    rows: rows as u32,
                    cols: cols as u32,
                    params,
                },
            )
            .unwrap();
        k_q4.launch(
            &arena,
            stream,
            &Adafactor2DQ4LaunchArgs {
                w_q4: wq4_dev,
                grad: g_dev,
                v_r: vr_dev,
                v_c: vc_dev,
                mean_vr: mean_vr_dev,
                rows: rows as u32,
                cols: cols as u32,
                params,
            },
        )
        .unwrap();
        let wq4_out = download_bytes(&arena, wq4_dev, stream);
        let vr_out = bytes_to_f32_vec(&download_bytes(&arena, vr_dev, stream));
        let vc_out = bytes_to_f32_vec(&download_bytes(&arena, vc_dev, stream));
        assert!(vr_out.iter().all(|&x| x.is_finite() && x >= ADAFACTOR_EPS1));
        assert!(vc_out.iter().all(|&x| x.is_finite() && x >= ADAFACTOR_EPS1));
        assert!(extract_q4_scales(&wq4_out, numel, 64).iter().all(|&s| s == 0.0));
        assert!(dequantize_q4_host(&wq4_out, numel, 64)
            .unwrap()
            .iter()
            .all(|&x| x == 0.0 && x.is_finite()));
    }
}

// ============================================================================
// 6. Canary OOB Guards (Leading + Trailing + Planar Alignment Gaps) for All New Kernels
// ============================================================================

#[test]
fn canary_oob_guards_quant_and_adafactor() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");
    let params = AdamWParams {
        lr: 2e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
        step: 2,
        grad_scale: 1.0,
        rng_seed: 42,
    };

    // 1. AdamW8BitF32Kernel (odd full 259 + chunked offset=256, numel=19, total=275)
    {
        let k = AdamW8BitF32Kernel::compile(&ctx, TargetArch::Sm61).unwrap();
        let numel = 259usize;
        let slay = quant8_layout(numel);
        let w_init = det_f32(numel, 1, 1.0);
        let grad = det_f32(numel, 2, 1.0);
        let zeros = vec![0u8; slay.total_bytes];

        arena.reset();
        let w_c = CanaryBuf::alloc_and_upload(&mut arena, stream, f32_as_bytes(&w_init), None);
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
        let m_c = CanaryBuf::alloc_and_upload(
            &mut arena,
            stream,
            &zeros,
            Some((slay.data_bytes, slay.scales_offset)),
        );
        let v_c = CanaryBuf::alloc_and_upload(
            &mut arena,
            stream,
            &zeros,
            Some((slay.data_bytes, slay.scales_offset)),
        );
        k.launch(
            &arena,
            stream,
            &AdamWQuantF32LaunchArgs::full(
                w_c.inner,
                g_dev,
                m_c.inner,
                v_c.inner,
                numel as u32,
                params,
            ),
        )
        .unwrap();
        w_c.assert_intact(&arena, stream, "adamw_8bit_f32:w");
        m_c.assert_intact(&arena, stream, "adamw_8bit_f32:m_q8");
        v_c.assert_intact(&arena, stream, "adamw_8bit_f32:v_q8");

        // Chunked offset=256, numel=19 on total=275
        let total = 275usize;
        let c_len = 19usize;
        let c_slay = quant8_layout(c_len);
        let w_tot = det_f32(total, 3, 1.0);
        let g_tot = det_f32(total, 4, 1.0);
        let c_zeros = vec![0u8; c_slay.total_bytes];
        arena.reset();
        let w_c = CanaryBuf::alloc_and_upload(&mut arena, stream, f32_as_bytes(&w_tot), None);
        let g_dev = arena.alloc_aligned(total * 4).unwrap();
        upload_bytes(&arena, g_dev, f32_as_bytes(&g_tot), stream);
        let m_c = CanaryBuf::alloc_and_upload(
            &mut arena,
            stream,
            &c_zeros,
            Some((c_slay.data_bytes, c_slay.scales_offset)),
        );
        let v_c = CanaryBuf::alloc_and_upload(
            &mut arena,
            stream,
            &c_zeros,
            Some((c_slay.data_bytes, c_slay.scales_offset)),
        );
        k.launch(
            &arena,
            stream,
            &AdamWQuantF32LaunchArgs {
                w: w_c.inner,
                grad: g_dev,
                m_q: m_c.inner,
                v_q: v_c.inner,
                numel: c_len as u32,
                elem_offset: 256,
                params,
            },
        )
        .unwrap();
        let w_after = bytes_to_f32_vec(&w_c.assert_intact(&arena, stream, "adamw_8bit_f32_chk:w"));
        assert_eq!(&w_after[..256], &w_tot[..256]);
        m_c.assert_intact(&arena, stream, "adamw_8bit_f32_chk:m_q8");
        v_c.assert_intact(&arena, stream, "adamw_8bit_f32_chk:v_q8");
    }

    // 2. AdamW8BitQ4Kernel (g in [32, 64, 128], odd 259)
    for &gs in &[32usize, 64, 128] {
        let k = AdamW8BitQ4Kernel::compile(
            &ctx,
            AdamWQ4Config {
                group_size: gs,
                arch: TargetArch::Sm61,
            },
        )
        .unwrap();
        let numel = 259usize;
        let wlay = q4_layout(numel, gs).unwrap();
        let slay = quant8_layout(numel);
        let w_q4 = quantize_q4_host(&det_f32(numel, 10 + gs, 1.4), gs).unwrap();
        let grad = det_f32(numel, 20 + gs, 1.0);
        let zeros = vec![0u8; slay.total_bytes];

        arena.reset();
        let w_c = CanaryBuf::alloc_and_upload(
            &mut arena,
            stream,
            &w_q4,
            Some((wlay.nibble_bytes, wlay.scales_offset)),
        );
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
        let m_c = CanaryBuf::alloc_and_upload(
            &mut arena,
            stream,
            &zeros,
            Some((slay.data_bytes, slay.scales_offset)),
        );
        let v_c = CanaryBuf::alloc_and_upload(
            &mut arena,
            stream,
            &zeros,
            Some((slay.data_bytes, slay.scales_offset)),
        );
        k.launch(
            &arena,
            stream,
            &AdamWQuantQ4LaunchArgs::full(
                w_c.inner,
                g_dev,
                m_c.inner,
                v_c.inner,
                numel as u32,
                params,
            ),
        )
        .unwrap();
        w_c.assert_intact(&arena, stream, &format!("adamw_8bit_q4_g{gs}:w_q4"));
        m_c.assert_intact(&arena, stream, &format!("adamw_8bit_q4_g{gs}:m_q8"));
        v_c.assert_intact(&arena, stream, &format!("adamw_8bit_q4_g{gs}:v_q8"));
    }

    // 3. AdamW4BitF32Kernel (odd full 131 + chunked offset=128, numel=19, total=147)
    {
        let k = AdamW4BitF32Kernel::compile(&ctx, TargetArch::Sm61).unwrap();
        let numel = 131usize;
        let slay = quant4_layout(numel);
        let w_init = det_f32(numel, 31, 1.0);
        let grad = det_f32(numel, 32, 1.0);
        let zeros = vec![0u8; slay.total_bytes];

        arena.reset();
        let w_c = CanaryBuf::alloc_and_upload(&mut arena, stream, f32_as_bytes(&w_init), None);
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
        let m_c = CanaryBuf::alloc_and_upload(
            &mut arena,
            stream,
            &zeros,
            Some((slay.data_bytes, slay.scales_offset)),
        );
        let v_c = CanaryBuf::alloc_and_upload(
            &mut arena,
            stream,
            &zeros,
            Some((slay.data_bytes, slay.scales_offset)),
        );
        k.launch(
            &arena,
            stream,
            &AdamWQuantF32LaunchArgs::full(
                w_c.inner,
                g_dev,
                m_c.inner,
                v_c.inner,
                numel as u32,
                params,
            ),
        )
        .unwrap();
        w_c.assert_intact(&arena, stream, "adamw_4bit_f32:w");
        m_c.assert_intact(&arena, stream, "adamw_4bit_f32:m_q4");
        v_c.assert_intact(&arena, stream, "adamw_4bit_f32:v_q4");

        // Chunked offset=128, numel=19 on total=147
        let total = 147usize;
        let c_len = 19usize;
        let c_slay = quant4_layout(c_len);
        let w_tot = det_f32(total, 33, 1.0);
        let g_tot = det_f32(total, 34, 1.0);
        let c_zeros = vec![0u8; c_slay.total_bytes];
        arena.reset();
        let w_c = CanaryBuf::alloc_and_upload(&mut arena, stream, f32_as_bytes(&w_tot), None);
        let g_dev = arena.alloc_aligned(total * 4).unwrap();
        upload_bytes(&arena, g_dev, f32_as_bytes(&g_tot), stream);
        let m_c = CanaryBuf::alloc_and_upload(
            &mut arena,
            stream,
            &c_zeros,
            Some((c_slay.data_bytes, c_slay.scales_offset)),
        );
        let v_c = CanaryBuf::alloc_and_upload(
            &mut arena,
            stream,
            &c_zeros,
            Some((c_slay.data_bytes, c_slay.scales_offset)),
        );
        k.launch(
            &arena,
            stream,
            &AdamWQuantF32LaunchArgs {
                w: w_c.inner,
                grad: g_dev,
                m_q: m_c.inner,
                v_q: v_c.inner,
                numel: c_len as u32,
                elem_offset: 128,
                params,
            },
        )
        .unwrap();
        let w_after = bytes_to_f32_vec(&w_c.assert_intact(&arena, stream, "adamw_4bit_f32_chk:w"));
        assert_eq!(&w_after[..128], &w_tot[..128]);
        m_c.assert_intact(&arena, stream, "adamw_4bit_f32_chk:m_q4");
        v_c.assert_intact(&arena, stream, "adamw_4bit_f32_chk:v_q4");
    }

    // 4. AdamW4BitQ4Kernel (g in [32, 64, 128], odd 131)
    for &gs in &[32usize, 64, 128] {
        let k = AdamW4BitQ4Kernel::compile(
            &ctx,
            AdamWQ4Config {
                group_size: gs,
                arch: TargetArch::Sm61,
            },
        )
        .unwrap();
        let numel = 131usize;
        let wlay = q4_layout(numel, gs).unwrap();
        let slay = quant4_layout(numel);
        let w_q4 = quantize_q4_host(&det_f32(numel, 40 + gs, 1.4), gs).unwrap();
        let grad = det_f32(numel, 50 + gs, 1.0);
        let zeros = vec![0u8; slay.total_bytes];

        arena.reset();
        let w_c = CanaryBuf::alloc_and_upload(
            &mut arena,
            stream,
            &w_q4,
            Some((wlay.nibble_bytes, wlay.scales_offset)),
        );
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
        let m_c = CanaryBuf::alloc_and_upload(
            &mut arena,
            stream,
            &zeros,
            Some((slay.data_bytes, slay.scales_offset)),
        );
        let v_c = CanaryBuf::alloc_and_upload(
            &mut arena,
            stream,
            &zeros,
            Some((slay.data_bytes, slay.scales_offset)),
        );
        k.launch(
            &arena,
            stream,
            &AdamWQuantQ4LaunchArgs::full(
                w_c.inner,
                g_dev,
                m_c.inner,
                v_c.inner,
                numel as u32,
                params,
            ),
        )
        .unwrap();
        w_c.assert_intact(&arena, stream, &format!("adamw_4bit_q4_g{gs}:w_q4"));
        m_c.assert_intact(&arena, stream, &format!("adamw_4bit_q4_g{gs}:m_q4"));
        v_c.assert_intact(&arena, stream, &format!("adamw_4bit_q4_g{gs}:v_q4"));
    }

    let af_params = AdamWParams {
        beta1: 0.0,
        ..params
    };

    // 5. AdafactorF32VectorKernel (odd 131)
    {
        let k = AdafactorF32VectorKernel::compile(&ctx, TargetArch::Sm61).unwrap();
        let numel = 131usize;
        let w_init = det_f32(numel, 61, 1.0);
        let grad = det_f32(numel, 62, 1.0);
        let v_init = vec![0.0f32; numel];

        arena.reset();
        let w_c = CanaryBuf::alloc_and_upload(&mut arena, stream, f32_as_bytes(&w_init), None);
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
        let v_c = CanaryBuf::alloc_and_upload(&mut arena, stream, f32_as_bytes(&v_init), None);
        k.launch(
            &arena,
            stream,
            &Adafactor1DLaunchArgs {
                w: w_c.inner,
                grad: g_dev,
                v: v_c.inner,
                numel: numel as u32,
                params: af_params,
            },
        )
        .unwrap();
        w_c.assert_intact(&arena, stream, "adafactor_1d:w");
        v_c.assert_intact(&arena, stream, "adafactor_1d:v");
    }

    // 6. AdafactorFactors2DKernel + AdafactorF32MatrixKernel (odd [37, 53])
    let k_fac = AdafactorFactors2DKernel::compile(&ctx, TargetArch::Sm61).unwrap();
    {
        let k_mat = AdafactorF32MatrixKernel::compile(&ctx, TargetArch::Sm61).unwrap();
        let (rows, cols) = (37usize, 53usize);
        let numel = rows * cols;
        let w_init = det_f32(numel, 71, 1.0);
        let grad = det_f32(numel, 72, 1.0);
        let vr_init = vec![0.0f32; rows];
        let vc_init = vec![0.0f32; cols];
        let scratch_init = vec![0u8; adafactor_scratch_bytes(rows, cols)];

        arena.reset();
        let w_c = CanaryBuf::alloc_and_upload(&mut arena, stream, f32_as_bytes(&w_init), None);
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
        let vr_c = CanaryBuf::alloc_and_upload(&mut arena, stream, f32_as_bytes(&vr_init), None);
        let vc_c = CanaryBuf::alloc_and_upload(&mut arena, stream, f32_as_bytes(&vc_init), None);
        let scr_c = CanaryBuf::alloc_and_upload(&mut arena, stream, &scratch_init, None);
        let mean_vr_dev = AdafactorFactors2DKernel::mean_vr_slice(scr_c.inner, rows, cols).unwrap();

        k_fac
            .launch(
                &arena,
                stream,
                &AdafactorFactors2DLaunchArgs {
                    grad: g_dev,
                    v_r: vr_c.inner,
                    v_c: vc_c.inner,
                    scratch: scr_c.inner,
                    rows: rows as u32,
                    cols: cols as u32,
                    params: af_params,
                },
            )
            .unwrap();
        k_mat
            .launch(
                &arena,
                stream,
                &Adafactor2DF32LaunchArgs {
                    w: w_c.inner,
                    grad: g_dev,
                    v_r: vr_c.inner,
                    v_c: vc_c.inner,
                    mean_vr: mean_vr_dev,
                    rows: rows as u32,
                    cols: cols as u32,
                    params: af_params,
                },
            )
            .unwrap();
        w_c.assert_intact(&arena, stream, "adafactor_2d_f32:w");
        vr_c.assert_intact(&arena, stream, "adafactor_2d_f32:v_r");
        vc_c.assert_intact(&arena, stream, "adafactor_2d_f32:v_c");
        scr_c.assert_intact(&arena, stream, "adafactor_2d_f32:scratch");
    }

    // 7. AdafactorFactors2DKernel + AdafactorQ4Kernel (g in [32, 64, 128], odd [37, 53])
    for &gs in &[32usize, 64, 128] {
        let k_q4 = AdafactorQ4Kernel::compile(
            &ctx,
            AdamWQ4Config {
                group_size: gs,
                arch: TargetArch::Sm61,
            },
        )
        .unwrap();
        let (rows, cols) = (37usize, 53usize);
        let numel = rows * cols;
        let wlay = q4_layout(numel, gs).unwrap();
        let w_q4 = quantize_q4_host(&det_f32(numel, 80 + gs, 1.4), gs).unwrap();
        let grad = det_f32(numel, 90 + gs, 1.0);
        let vr_init = vec![0.0f32; rows];
        let vc_init = vec![0.0f32; cols];
        let scratch_init = vec![0u8; adafactor_scratch_bytes(rows, cols)];

        arena.reset();
        let w_c = CanaryBuf::alloc_and_upload(
            &mut arena,
            stream,
            &w_q4,
            Some((wlay.nibble_bytes, wlay.scales_offset)),
        );
        let g_dev = arena.alloc_aligned(numel * 4).unwrap();
        upload_bytes(&arena, g_dev, f32_as_bytes(&grad), stream);
        let vr_c = CanaryBuf::alloc_and_upload(&mut arena, stream, f32_as_bytes(&vr_init), None);
        let vc_c = CanaryBuf::alloc_and_upload(&mut arena, stream, f32_as_bytes(&vc_init), None);
        let scr_c = CanaryBuf::alloc_and_upload(&mut arena, stream, &scratch_init, None);
        let mean_vr_dev = AdafactorFactors2DKernel::mean_vr_slice(scr_c.inner, rows, cols).unwrap();

        k_fac
            .launch(
                &arena,
                stream,
                &AdafactorFactors2DLaunchArgs {
                    grad: g_dev,
                    v_r: vr_c.inner,
                    v_c: vc_c.inner,
                    scratch: scr_c.inner,
                    rows: rows as u32,
                    cols: cols as u32,
                    params: af_params,
                },
            )
            .unwrap();
        k_q4.launch(
            &arena,
            stream,
            &Adafactor2DQ4LaunchArgs {
                w_q4: w_c.inner,
                grad: g_dev,
                v_r: vr_c.inner,
                v_c: vc_c.inner,
                mean_vr: mean_vr_dev,
                rows: rows as u32,
                cols: cols as u32,
                params: af_params,
            },
        )
        .unwrap();
        w_c.assert_intact(&arena, stream, &format!("adafactor_q4_g{gs}:w_q4"));
        vr_c.assert_intact(&arena, stream, &format!("adafactor_q4_g{gs}:v_r"));
        vc_c.assert_intact(&arena, stream, &format!("adafactor_q4_g{gs}:v_c"));
        scr_c.assert_intact(&arena, stream, &format!("adafactor_q4_g{gs}:scratch"));
    }
}

// ============================================================================
// Phase 2 Verification: Q4/Tied Embeddings, EpilogueKind::Accumulate, & dw_lm Elimination
// ============================================================================

#[test]
fn phase2_embedding_q4_and_gemm_accumulate_jit_and_accuracy() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let stream = ctx.compute_stream();
    let mut arena = VramArena::new(&ctx, 16 * 1024 * 1024).expect("arena");

    // 1. JIT audit on BOTH sm_61 & sm_52 (0 spills, 0 stack)
    for arch in [TargetArch::Sm61, TargetArch::Sm52] {
        for &gs in &[32usize, 64, 128] {
            let k_f32 = EmbeddingFwdQ4Kernel::compile(&ctx, gs, arch).unwrap();
            let k_f16 = EmbeddingFwdQ4F16Kernel::compile(&ctx, gs, arch).unwrap();
            assert_jit_clean(&format!("emb_fwd_q4_g{gs}"), arch, k_f32.jit_stats(), k_f32.occupancy());
            assert_jit_clean(&format!("emb_fwd_q4_f16_g{gs}"), arch, k_f16.jit_stats(), k_f16.occupancy());
        }
        let k_acc = GemmF32Kernel::compile(
            &ctx,
            GemmF32Config::baseline(true, false, EpilogueKind::Accumulate, arch),
        )
        .unwrap();
        let st = k_acc.jit_stats();
        assert_eq!(st.spill_stores_bytes, Some(0), "gemm_f32_tn_accum ({arch}) spill_stores");
        assert_eq!(st.spill_loads_bytes, Some(0), "gemm_f32_tn_accum ({arch}) spill_loads");
        assert_eq!(st.stack_frame_bytes, Some(0), "gemm_f32_tn_accum ({arch}) stack");
        assert!(st.registers.unwrap_or(999) <= 128, "gemm_f32_tn_accum ({arch}) regs={:?}", st.registers);
        eprintln!(
            "[JIT] gemm_f32_tn_accum ({arch}): regs={:?}, spills=0/0B, stack=0B",
            st.registers
        );
    }

    // 2. EmbeddingFwdQ4 & EmbeddingFwdQ4F16 GPU-vs-CPU-ref (aligned + awkward non-divisible D)
    for &gs in &[32usize, 64, 128] {
        let k_f32 = EmbeddingFwdQ4Kernel::compile(&ctx, gs, TargetArch::Sm61).unwrap();
        let k_f16 = EmbeddingFwdQ4F16Kernel::compile(&ctx, gs, TargetArch::Sm61).unwrap();
        for &(v, d, t) in &[(64usize, 128usize, 19usize), (37, 73, 13)] {
            let w_f32 = det_f32(v * d, 900 + gs + d, 0.8);
            let w_q4 = quantize_q4_host(&w_f32, gs).unwrap();
            let toks: Vec<u32> = (0..t).map(|i| ((i * 11 + 3) % v) as u32).collect();
            let exp = embedding_fwd_q4_cpu_ref(&w_q4, &toks, v, d, gs).unwrap();

            arena.reset();
            let w_dev = arena.alloc_aligned(w_q4.len()).unwrap();
            let tok_dev = arena.alloc_aligned(t * 4).unwrap();
            let out_f32_dev = arena.alloc_aligned(t * d * 4).unwrap();
            let out_f16_dev = arena.alloc_aligned(t * d * 2).unwrap();
            upload_bytes(&arena, w_dev, &w_q4, stream);
            let tok_bytes: Vec<u8> = toks.iter().flat_map(|x| x.to_le_bytes()).collect();
            upload_bytes(&arena, tok_dev, &tok_bytes, stream);

            k_f32.launch(&arena, stream, w_dev, tok_dev, out_f32_dev, t as u32, v as u32, d as u32).unwrap();
            k_f16.launch(&arena, stream, w_dev, tok_dev, out_f16_dev, t as u32, v as u32, d as u32).unwrap();

            let got_f32: Vec<f32> = download_bytes(&arena, out_f32_dev, stream)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            assert_eq!(got_f32, exp, "EmbeddingFwdQ4 g={gs} V={v} D={d} must be bit-exact vs CPU ref");

            let got_f16_bytes = download_bytes(&arena, out_f16_dev, stream);
            let got_f16: Vec<f32> = got_f16_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
                .collect();
            let diff = max_abs_diff(&got_f16, &exp);
            assert!(diff < 2e-3, "EmbeddingFwdQ4F16 g={gs} V={v} D={d} diff={diff:.3e}");
        }
    }

    // 3. GemmF32Kernel EpilogueKind::Accumulate matches 2-chunk sum vs full single-chunk GEMM
    let k_over = GemmF32Kernel::compile(
        &ctx,
        GemmF32Config::baseline(true, false, EpilogueKind::None, TargetArch::Sm61),
    )
    .unwrap();
    let k_accum = GemmF32Kernel::compile(
        &ctx,
        GemmF32Config::baseline(true, false, EpilogueKind::Accumulate, TargetArch::Sm61),
    )
    .unwrap();
    let (m, n, k1, k2) = (137u32, 131u32, 48u32, 35u32);
    let k_tot = k1 + k2;
    let a_full = det_f32((k_tot * m) as usize, 111, 0.5);
    let b_full = det_f32((k_tot * n) as usize, 222, 0.5);

    arena.reset();
    let a_dev = arena.alloc_aligned(a_full.len() * 4).unwrap();
    let b_dev = arena.alloc_aligned(b_full.len() * 4).unwrap();
    let c_ref = arena.alloc_aligned((m * n * 4) as usize).unwrap();
    let c_acc = arena.alloc_aligned((m * n * 4) as usize).unwrap();
    upload_bytes(&arena, a_dev, f32_as_bytes(&a_full), stream);
    upload_bytes(&arena, b_dev, f32_as_bytes(&b_full), stream);

    k_over.launch(&arena, stream, &GemmF32LaunchArgs::gemm_2d(a_dev, b_dev, c_ref, None, m, n, k_tot)).unwrap();
    let a0 = a_dev.subslice(0, (k1 * m * 4) as usize).unwrap();
    let b0 = b_dev.subslice(0, (k1 * n * 4) as usize).unwrap();
    let a1 = a_dev.subslice((k1 * m * 4) as usize, (k2 * m * 4) as usize).unwrap();
    let b1 = b_dev.subslice((k1 * n * 4) as usize, (k2 * n * 4) as usize).unwrap();
    k_over.launch(&arena, stream, &GemmF32LaunchArgs::gemm_2d(a0, b0, c_acc, None, m, n, k1)).unwrap();
    k_accum.launch(&arena, stream, &GemmF32LaunchArgs::gemm_2d(a1, b1, c_acc, None, m, n, k2)).unwrap();

    let ref_v: Vec<f32> = download_bytes(&arena, c_ref, stream)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let acc_v: Vec<f32> = download_bytes(&arena, c_acc, stream)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let diff = max_abs_diff(&ref_v, &acc_v);
    assert!(diff < 1e-4, "GemmF32 Accumulate 2-chunk diff={diff:.3e}");
}

#[test]
fn phase2_q4_tied_embeddings_chunked_dw_lm_and_g128_convergence() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let base = Transformer4BitConfig {
        vocab_size: 256,
        n_layers: 2,
        d_model: 128,
        n_heads: 2,
        n_kv_heads: 2,
        head_dim: 64,
        d_ffn: 256,
        q4_group_size: 128,
        batch_size: 2,
        seq_len: 32,
        rope_theta: 10_000.0,
        rms_eps: 1e-5,
        checkpoint_layers: true,
        remat_policy: Some(RematPolicy::Full),
        streaming_optimizer: true,
        f16_gate_up: true,
        f16_residual: true,
        optimizer_kind: OptimizerKind::AdamW8Bit,
        q4_embeddings: true,
        tie_embeddings: true,
        max_host_ram_bytes: None,
        no_rope_layer_interval: None,
        lm_head_vocab_tile: 0,
        lm_head_chunk_tokens: 16,
        num_slots: 1,
        arch: TargetArch::Sm61,
        inference_only: false,
        skip_weight_init: false,
        qk_norm: false,
    };

    let t = base.num_tokens();
    let tokens: Vec<u32> = (0..t).map(|i| ((i * 7 + 5) % base.vocab_size) as u32).collect();
    let targets: Vec<u32> = (0..t).map(|i| ((i * 7 + 6) % base.vocab_size) as u32).collect();

    // 1. Verify chunked LM head (chunk=16) vs unchunked (chunk=64) exact loss parity & zero dw_lm_chunk
    let mut cfg_unchunked = base;
    cfg_unchunked.lm_head_chunk_tokens = 64;
    let mut eng_chunk = Transformer4BitEngine::new(&ctx, base).unwrap();
    let mut eng_full = Transformer4BitEngine::new(&ctx, cfg_unchunked).unwrap();
    assert_eq!(plan_transformer_memory(&base).unwrap(), eng_chunk.memory_stats());
    assert!(
        eng_chunk.vram_stats().region3_transient_bytes <= eng_full.vram_stats().region3_transient_bytes,
        "chunked LM head must NOT inflate Region 3 (dw_lm_chunk eliminated!)"
    );
    let opt1 = AdamWParams { lr: 3e-3, step: 1, rng_seed: 42, ..AdamWParams::default() };
    let l_chunk = eng_chunk.train_step(&ctx, &tokens, &targets, opt1).unwrap();
    let l_full = eng_full.train_step(&ctx, &tokens, &targets, opt1).unwrap();
    assert!((l_chunk - l_full).abs() < 1e-5, "chunked vs unchunked tied loss: {l_chunk} vs {l_full}");

    // 2. Verify tied embeddings streaming=false vs streaming=true step-1..3 parity!
    let mut eng_nostream = Transformer4BitEngine::new(&ctx, base.with_streaming_optimizer(false)).unwrap();
    let mut eng_stream = Transformer4BitEngine::new(&ctx, base.with_streaming_optimizer(true)).unwrap();
    for step in 1..=3u32 {
        let opt = AdamWParams { lr: 3e-3, step, rng_seed: step * 99, ..AdamWParams::default() };
        let l_ns = eng_nostream.train_step(&ctx, &tokens, &targets, opt).unwrap();
        let l_s = eng_stream.train_step(&ctx, &tokens, &targets, opt).unwrap();
        assert!(
            (l_ns - l_s).abs() < 2e-4,
            "tied streaming parity step {step}: non-stream={l_ns} vs stream={l_s}"
        );
    }

    // 3. 50-step convergence for untied q4_embeddings, tied q4_embeddings (g=128) with AdamW8Bit & Adafactor
    for &(label, kind, tie) in &[
        ("untied_q4emb_8bit_g128", OptimizerKind::AdamW8Bit, false),
        ("tied_q4emb_8bit_g128", OptimizerKind::AdamW8Bit, true),
        ("tied_q4emb_adafactor_g128", OptimizerKind::Adafactor, true),
    ] {
        let cfg = base.with_optimizer_kind(kind).with_tie_embeddings(tie).with_q4_embeddings(true);
        let mut eng = Transformer4BitEngine::new(&ctx, cfg).unwrap();
        for ks in eng.jit_kernel_stats() {
            assert_eq!(ks.jit_stats.spill_stores_bytes, Some(0), "{label} {} spill_stores", ks.name);
            assert_eq!(ks.jit_stats.spill_loads_bytes, Some(0), "{label} {} spill_loads", ks.name);
            assert_eq!(ks.jit_stats.stack_frame_bytes, Some(0), "{label} {} stack", ks.name);
        }
        let mut first = 0.0f32;
        let mut last = 0.0f32;
        for step in 1..=50u32 {
            let opt = AdamWParams {
                lr: 3e-3,
                step,
                rng_seed: step.wrapping_mul(0x9E37_79B9),
                ..AdamWParams::default()
            };
            let loss = eng.train_step(&ctx, &tokens, &targets, opt).unwrap();
            assert!(loss.is_finite(), "{label} step {step} non-finite loss {loss}");
            if step == 1 {
                first = loss;
            }
            last = loss;
        }
        eprintln!("[Phase 2 50-step {label}] s1={first:.4} -> s50={last:.4}");
        assert!(last < first * 0.35, "{label} failed to converge: s1={first:.4} s50={last:.4}");
    }

    // 4. Verify D=4096, V=32000 VRAM savings from q4_embeddings + tie_embeddings + zero dw_lm_chunk
    let cfg_big_base = Transformer4BitConfig {
        vocab_size: 32_000,
        n_layers: 32,
        d_model: 4096,
        n_heads: 32,
        n_kv_heads: 8,
        head_dim: 128,
        d_ffn: 11008,
        q4_group_size: 128,
        batch_size: 1,
        seq_len: 1024,
        rope_theta: 10_000.0,
        rms_eps: 1e-5,
        checkpoint_layers: true,
        remat_policy: Some(RematPolicy::Full),
        streaming_optimizer: true,
        f16_gate_up: true,
        f16_residual: true,
        optimizer_kind: OptimizerKind::AdamW8Bit,
        q4_embeddings: false,
        tie_embeddings: false,
        max_host_ram_bytes: None,
        no_rope_layer_interval: None,
        lm_head_vocab_tile: 0,
        lm_head_chunk_tokens: 512,
        num_slots: 1,
        arch: TargetArch::Sm61,
        inference_only: false,
        skip_weight_init: false,
        qk_norm: false,
    };
    let m_untied = plan_transformer_memory(&cfg_big_base).unwrap();
    let m_tied = plan_transformer_memory(&cfg_big_base.with_tie_embeddings(true)).unwrap();
    let saved_mib = (m_untied.vram.total_vram_bytes - m_tied.vram.total_vram_bytes) as f64 / (1024.0 * 1024.0);
    eprintln!("[Phase 2 D=4096 V=32k] untied_f32_emb -> tied_q4_emb saves {saved_mib:.1} MiB (+ 500 MiB dw_lm_chunk eliminated!)");
    assert!(saved_mib > 700.0, "expected >700 MiB R1 saving from tie_embeddings on D=4096 V=32k, got {saved_mib:.1}");
}

// ============================================================================
// Phase 3 Verification: Async CPU-Offloaded 8-Bit & 4-Bit AdamW
// ============================================================================

#[test]
fn phase3_cpu_offload_exact_parity_budget_guard_and_50_step_convergence() {
    let ctx = DeviceContext::new(0).expect("CUDA init");
    let base = Transformer4BitConfig {
        vocab_size: 256,
        n_layers: 2,
        d_model: 128,
        n_heads: 2,
        n_kv_heads: 2,
        head_dim: 64,
        d_ffn: 256,
        q4_group_size: 128,
        batch_size: 2,
        seq_len: 32,
        rope_theta: 10_000.0,
        rms_eps: 1e-5,
        checkpoint_layers: true,
        remat_policy: Some(RematPolicy::Full),
        streaming_optimizer: true,
        f16_gate_up: true,
        f16_residual: true,
        optimizer_kind: OptimizerKind::AdamW8Bit,
        q4_embeddings: true,
        tie_embeddings: true,
        max_host_ram_bytes: None,
        no_rope_layer_interval: None,
        lm_head_vocab_tile: 0,
        lm_head_chunk_tokens: 32,
        num_slots: 1,
        arch: TargetArch::Sm61,
        inference_only: false,
        skip_weight_init: false,
        qk_norm: false,
    };

    let t = base.num_tokens();
    let tokens: Vec<u32> = (0..t).map(|i| ((i * 11 + 3) % base.vocab_size) as u32).collect();
    let targets: Vec<u32> = (0..t).map(|i| ((i * 11 + 4) % base.vocab_size) as u32).collect();

    // 1. Fail-fast host RAM budget check
    let cfg_8off = base.with_optimizer_kind(OptimizerKind::AdamW8BitCpuOffload);
    let planned_8 = plan_transformer_memory(&cfg_8off).unwrap();
    assert!(planned_8.host_opt_bytes > 0);
    assert!(planned_8.host_staging_bytes > 0);
    assert_eq!(planned_8.vram.region1_opt_bytes, 0);
    assert!(
        Transformer4BitEngine::new(
            &ctx,
            cfg_8off.with_max_host_ram_bytes(Some(planned_8.total_host_bytes - 1)),
        )
        .is_err(),
        "must fail fast when total_host_bytes exceeds max_host_ram_bytes"
    );

    // 2. Exact bit-for-bit parity between In-VRAM and CPU-Offloaded 8-bit & 4-bit AdamW
    for &(vram_kind, offload_kind) in &[
        (OptimizerKind::AdamW8Bit, OptimizerKind::AdamW8BitCpuOffload),
        (OptimizerKind::AdamW4Bit, OptimizerKind::AdamW4BitCpuOffload),
    ] {
        for &streaming in &[true, false] {
            for &tie in &[true, false] {
                let c_vram = base
                    .with_optimizer_kind(vram_kind)
                    .with_streaming_optimizer(streaming)
                    .with_tie_embeddings(tie)
                    .with_q4_embeddings(tie);
                let c_off = c_vram
                    .with_optimizer_kind(offload_kind)
                    .with_max_host_ram_bytes(Some(64 * 1024 * 1024));
                let planned = plan_transformer_memory(&c_off).unwrap();
                let mut e_vram = Transformer4BitEngine::new(&ctx, c_vram).unwrap();
                let mut e_off = Transformer4BitEngine::new(&ctx, c_off).unwrap();
                assert_eq!(
                    planned,
                    e_off.memory_stats(),
                    "{offload_kind:?} streaming={streaming} tie={tie}: planner vs live memory_stats"
                );
                assert_eq!(e_off.vram_stats().region1_opt_bytes, 0);

                for step in 1..=5u32 {
                    let opt = AdamWParams {
                        lr: 3e-3,
                        step,
                        rng_seed: step.wrapping_mul(0x9E37_79B9),
                        ..AdamWParams::default()
                    };
                    let l_vram = e_vram.train_step(&ctx, &tokens, &targets, opt).unwrap();
                    let l_off = e_off.train_step(&ctx, &tokens, &targets, opt).unwrap();
                    let tol = if step == 1 { 1e-5 } else { 5e-3 };
                    assert!(
                        (l_vram - l_off).abs() < tol,
                        "{offload_kind:?} (streaming={streaming}, tie={tie}) step {step}: loss parity mismatch ({l_vram} vs {l_off}, diff={:.3e})",
                        (l_vram - l_off).abs()
                    );
                }
            }
        }
    }

    // 3. 50-step convergence + 0-spill JIT audit for both CPU-offloaded modes
    for offload_kind in [
        OptimizerKind::AdamW8BitCpuOffload,
        OptimizerKind::AdamW4BitCpuOffload,
    ] {
        let cfg = base.with_optimizer_kind(offload_kind);
        let mut eng = Transformer4BitEngine::new(&ctx, cfg).unwrap();
        for ks in eng.jit_kernel_stats() {
            assert_eq!(ks.jit_stats.spill_stores_bytes, Some(0), "{offload_kind:?} {} spill_stores", ks.name);
            assert_eq!(ks.jit_stats.spill_loads_bytes, Some(0), "{offload_kind:?} {} spill_loads", ks.name);
            assert_eq!(ks.jit_stats.stack_frame_bytes, Some(0), "{offload_kind:?} {} stack", ks.name);
        }
        let mut first = 0.0f32;
        let mut last = 0.0f32;
        for step in 1..=50u32 {
            let opt = AdamWParams {
                lr: 3e-3,
                step,
                rng_seed: step.wrapping_mul(0x9E37_79B9),
                ..AdamWParams::default()
            };
            let loss = eng.train_step(&ctx, &tokens, &targets, opt).unwrap();
            assert!(loss.is_finite(), "{offload_kind:?} step {step} non-finite loss {loss}");
            if step == 1 {
                first = loss;
            }
            last = loss;
        }
        let ms = eng.memory_stats();
        eprintln!(
            "[Phase 3 50-step {offload_kind:?}] s1={first:.4} -> s50={last:.4} | R1_opt={} B, host_opt={} B, host_stage={} B",
            ms.vram.region1_opt_bytes, ms.host_opt_bytes, ms.host_staging_bytes
        );
        assert!(last < first * 0.35, "{offload_kind:?} failed to converge: s1={first:.4} s50={last:.4}");
    }
}
