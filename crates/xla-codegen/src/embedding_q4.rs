//! Fused 4-bit (`Q4Block`) Embedding Lookup PTX kernels (`F32` and `F16` output)
//! targeting NVIDIA Pascal (`sm_61`, GTX 1080) and Maxwell (`sm_52`).
//!
//! Reads canonical planar `Q4Block` embedding tables (`xla_ir::q4_layout`) directly in VRAM
//! without materializing an FP32 embedding matrix, dequantizing each requested token row on the
//! fly via `val = (q as f32 - 8.0) * scale`.
//!
//! Both kernels use `256` threads per CTA (`1` CTA per token), `0 B` shared memory, `<= 32`
//! registers (`<= 24` typical), `0` spills, `0` stack, `100%` theoretical occupancy on `sm_61`
//! and `sm_52`, and 64-bit element/byte indexing supporting arbitrary `d_model` (including odd
//! dimensions not divisible by `group_size`) and multi-billion-element vocabularies.

use std::ffi::c_void;
use std::fmt::Write;

use xla_ir::q4_layout;
use xla_runtime::{BufferSlice, DeviceContext, GpuStream, JitStats, PtxKernel, PtxModule, VramArena};

use crate::arch::{occupancy_from_jit_stats, OccupancyInfo, TargetArch};
use crate::error::{CodegenError, Result};

/// Threads per block for Q4 embedding lookup kernels (`8` warps = `256` threads).
pub const EMBEDDING_Q4_THREADS: u32 = 256;

#[inline]
fn embedding_q4_kernel_name(group_size: usize, f16_out: bool) -> String {
    if f16_out {
        format!("embedding_fwd_q4_f16_g{group_size}")
    } else {
        format!("embedding_fwd_q4_g{group_size}")
    }
}

/// CPU reference implementation of fused `Q4Block` embedding lookup (`out[t, d] = dequant(w_q4[tok[t], d])`).
///
/// Validates:
/// - `group_size >= 2 && group_size % 2 == 0` (via [`xla_ir::q4_layout`])
/// - `w_q4_bytes.len() >= q4_layout(vocab_size * d_model, group_size)?.total_bytes`
/// - Every `tok` in `tokens` satisfies `(tok as usize) < vocab_size`
pub fn embedding_fwd_q4_cpu_ref(
    w_q4_bytes: &[u8],
    tokens: &[u32],
    vocab_size: usize,
    d_model: usize,
    group_size: usize,
) -> Result<Vec<f32>> {
    let total_elems = vocab_size
        .checked_mul(d_model)
        .ok_or_else(|| CodegenError::InvalidLaunch("vocab_size * d_model overflow".into()))?;
    let layout = q4_layout(total_elems, group_size)?;
    if w_q4_bytes.len() < layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "Q4 embedding buffer too small for vocab_size={vocab_size}, d_model={d_model}, group_size={group_size}: need at least {} bytes, got {}",
            layout.total_bytes,
            w_q4_bytes.len()
        )));
    }

    for (t, &tok) in tokens.iter().enumerate() {
        if (tok as usize) >= vocab_size {
            return Err(CodegenError::InvalidLaunch(format!(
                "token index out of range at position {t}: tok={tok} >= vocab_size={vocab_size}"
            )));
        }
    }

    let out_elems = tokens
        .len()
        .checked_mul(d_model)
        .ok_or_else(|| CodegenError::InvalidLaunch("tokens.len() * d_model overflow".into()))?;
    let mut out = Vec::with_capacity(out_elems);

    for &tok in tokens {
        let row_base = (tok as usize) * d_model;
        for d in 0..d_model {
            let elem_idx = row_base + d;
            let byte = w_q4_bytes[elem_idx >> 1];
            let q = if (elem_idx & 1) == 0 {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let blk = elem_idx / group_size;
            let scale_off = layout.scales_offset + blk * 4;
            let scale = f32::from_le_bytes(
                w_q4_bytes[scale_off..scale_off + 4]
                    .try_into()
                    .expect("4-byte scale slice"),
            );
            out.push((f32::from(q) - 8.0) * scale);
        }
    }

    Ok(out)
}

/// Emit PTX `.version 7.8` for fused `Q4Block` embedding lookup targeting `sm_61` or `sm_52`.
///
/// - Entry name: `embedding_fwd_q4_g{group_size}` (`f16_out = false`) or
///   `embedding_fwd_q4_f16_g{group_size}` (`f16_out = true`).
/// - Parameters: `(p_emb_q4: u64, p_tok: u64, p_out: u64, p_scales_off: u64, p_d_model: u32)`.
/// - Grid: `[num_tokens, 1, 1]`, Block: `[256, 1, 1]`.
/// - Uses `0 B` SMEM, `<= 32` regs, `0` spills, `0` stack, coalesced read-only `ld.global.nc`
///   nibble & scale loads, and coalesced `F32`/`F16` stores for any `d_model`.
pub fn emit_embedding_fwd_q4_ptx(
    group_size: usize,
    f16_out: bool,
    target: TargetArch,
) -> Result<String> {
    // Validates `group_size >= 2 && group_size % 2 == 0`.
    let _ = q4_layout(0, group_size)?;

    let entry_name = embedding_q4_kernel_name(group_size, f16_out);
    let out_shift: u32 = if f16_out { 1 } else { 2 };
    let out_elem_bytes: u32 = if f16_out { 2 } else { 4 };

    let mut out = String::with_capacity(2048);
    writeln!(out, ".version 7.8").unwrap();
    writeln!(out, ".target {}", target.ptx_target()).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();
    writeln!(out, ".visible .entry {entry_name}(").unwrap();
    writeln!(out, "    .param .u64 p_emb_q4,").unwrap();
    writeln!(out, "    .param .u64 p_tok,").unwrap();
    writeln!(out, "    .param .u64 p_out,").unwrap();
    writeln!(out, "    .param .u64 p_scales_off,").unwrap();
    writeln!(out, "    .param .u32 p_d_model").unwrap();
    writeln!(out, ") {{").unwrap();

    writeln!(
        out,
        "    .reg .u32 %r_tid, %r_bid, %r_d, %r_tok, %r_c, %r_byte, %r_sh, %r_q;"
    )
    .unwrap();
    writeln!(
        out,
        "    .reg .u64 %rd_emb, %rd_scales, %rd_tok, %rd_out, %rd_row_elem, %rd_elem, %rd_tmp, %rd_blk, %rd_addr;"
    )
    .unwrap();
    writeln!(out, "    .reg .f32 %f0, %f_scale;").unwrap();
    if f16_out {
        writeln!(out, "    .reg .b16 %h0;").unwrap();
    }
    writeln!(out, "    .reg .pred %p0;").unwrap();

    writeln!(out, "    mov.u32 %r_tid, %tid.x;").unwrap();
    writeln!(out, "    mov.u32 %r_bid, %ctaid.x;").unwrap();
    writeln!(out, "    ld.param.u64 %rd_emb, [p_emb_q4];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tok, [p_tok];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_out, [p_out];").unwrap();
    writeln!(out, "    ld.param.u64 %rd_tmp, [p_scales_off];").unwrap();
    writeln!(out, "    ld.param.u32 %r_d, [p_d_model];").unwrap();

    // scales_base = p_emb_q4 + p_scales_off
    writeln!(out, "    add.u64 %rd_scales, %rd_emb, %rd_tmp;").unwrap();

    // tok = p_tok[bid]
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_bid, 4;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_tok, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.u32 %r_tok, [%rd_addr];").unwrap();

    // row_base_elem = (u64)tok * (u64)d_model
    writeln!(out, "    mul.wide.u32 %rd_row_elem, %r_tok, %r_d;").unwrap();

    // out_row = p_out + ((u64)bid * (u64)d_model) * out_elem_bytes
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_bid, %r_d;").unwrap();
    writeln!(out, "    shl.b64 %rd_tmp, %rd_tmp, {out_shift};").unwrap();
    writeln!(out, "    add.u64 %rd_out, %rd_out, %rd_tmp;").unwrap();

    writeln!(out, "    mov.u32 %r_c, %r_tid;").unwrap();
    writeln!(out, "LOOP:").unwrap();
    writeln!(out, "    setp.ge.u32 %p0, %r_c, %r_d;").unwrap();
    writeln!(out, "    @%p0 bra DONE;").unwrap();

    // elem_idx64 = row_base_elem + (u64)c
    writeln!(out, "    cvt.u64.u32 %rd_tmp, %r_c;").unwrap();
    writeln!(out, "    add.u64 %rd_elem, %rd_row_elem, %rd_tmp;").unwrap();

    // Load packed nibble byte via read-only cache: byte = p_emb_q4[elem_idx64 >> 1]
    writeln!(out, "    shr.u64 %rd_tmp, %rd_elem, 1;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_emb, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.u8 %r_byte, [%rd_addr];").unwrap();

    // Load per-group scale via read-only cache: scale = scales[elem_idx64 / group_size]
    if group_size.is_power_of_two() {
        let log2_gs = group_size.trailing_zeros();
        writeln!(out, "    shr.u64 %rd_blk, %rd_elem, {log2_gs};").unwrap();
    } else {
        writeln!(out, "    div.u64 %rd_blk, %rd_elem, {group_size};").unwrap();
    }
    writeln!(out, "    shl.b64 %rd_tmp, %rd_blk, 2;").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_scales, %rd_tmp;").unwrap();
    writeln!(out, "    ld.global.nc.f32 %f_scale, [%rd_addr];").unwrap();

    // Extract 4-bit nibble: shift = (elem_idx64 & 1) << 2; q = (byte >> shift) & 15
    writeln!(out, "    cvt.u32.u64 %r_sh, %rd_elem;").unwrap();
    writeln!(out, "    and.b32 %r_sh, %r_sh, 1;").unwrap();
    writeln!(out, "    shl.b32 %r_sh, %r_sh, 2;").unwrap();
    writeln!(out, "    shr.u32 %r_q, %r_byte, %r_sh;").unwrap();
    writeln!(out, "    and.b32 %r_q, %r_q, 15;").unwrap();

    // val = ((f32)q - 8.0) * scale
    writeln!(out, "    cvt.rn.f32.u32 %f0, %r_q;").unwrap();
    writeln!(out, "    sub.rn.f32 %f0, %f0, 0f41000000;").unwrap();
    writeln!(out, "    mul.rn.f32 %f0, %f0, %f_scale;").unwrap();

    // Coalesced store to out[bid * d_model + c]
    writeln!(out, "    mul.wide.u32 %rd_tmp, %r_c, {out_elem_bytes};").unwrap();
    writeln!(out, "    add.u64 %rd_addr, %rd_out, %rd_tmp;").unwrap();
    if f16_out {
        writeln!(out, "    cvt.rn.f16.f32 %h0, %f0;").unwrap();
        writeln!(out, "    st.global.b16 [%rd_addr], %h0;").unwrap();
    } else {
        writeln!(out, "    st.global.f32 [%rd_addr], %f0;").unwrap();
    }

    writeln!(out, "    add.u32 %r_c, %r_c, {EMBEDDING_Q4_THREADS};").unwrap();
    writeln!(out, "    bra LOOP;").unwrap();

    writeln!(out, "DONE:").unwrap();
    writeln!(out, "    ret;").unwrap();
    writeln!(out, "}}").unwrap();

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn launch_embedding_fwd_q4(
    kernel: &PtxKernel,
    group_size: usize,
    elem_bytes: usize,
    arena: &VramArena,
    stream: &GpuStream,
    w_q4: BufferSlice,
    tokens: BufferSlice,
    out: BufferSlice,
    num_tokens: u32,
    vocab_size: u32,
    d_model: u32,
) -> Result<()> {
    let vocab_usize = vocab_size as usize;
    let d_usize = d_model as usize;
    let num_tokens_usize = num_tokens as usize;

    let total_elems = vocab_usize
        .checked_mul(d_usize)
        .ok_or_else(|| CodegenError::InvalidLaunch("vocab_size * d_model overflow".into()))?;
    let layout = q4_layout(total_elems, group_size)?;

    if w_q4.len < layout.total_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "w_q4 buffer too small for vocab_size={vocab_size}, d_model={d_model}, group_size={group_size}: need at least {} bytes, got {}",
            layout.total_bytes, w_q4.len
        )));
    }

    let tokens_bytes = num_tokens_usize
        .checked_mul(4)
        .ok_or_else(|| CodegenError::InvalidLaunch("num_tokens * 4 overflow".into()))?;
    if tokens.len < tokens_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "tokens buffer too small for num_tokens={num_tokens}: need at least {tokens_bytes} bytes, got {}",
            tokens.len
        )));
    }

    let out_bytes = num_tokens_usize
        .checked_mul(d_usize)
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or_else(|| {
            CodegenError::InvalidLaunch("num_tokens * d_model * elem_bytes overflow".into())
        })?;
    if out.len < out_bytes {
        return Err(CodegenError::InvalidLaunch(format!(
            "output buffer too small for num_tokens={num_tokens}, d_model={d_model}, elem_bytes={elem_bytes}: need at least {out_bytes} bytes, got {}",
            out.len
        )));
    }

    if num_tokens == 0 || d_model == 0 {
        return Ok(());
    }
    if vocab_size == 0 {
        return Err(CodegenError::InvalidLaunch(
            "vocab_size must be > 0 when num_tokens > 0 and d_model > 0".into(),
        ));
    }

    let mut p_emb_q4 = arena.device_ptr(w_q4)?;
    let mut p_tok = arena.device_ptr(tokens)?;
    let mut p_out = arena.device_ptr(out)?;
    let mut p_scales_off = layout.scales_offset as u64;
    let mut p_d_model = d_model;

    let mut params: [*mut c_void; 5] = [
        &mut p_emb_q4 as *mut u64 as *mut c_void,
        &mut p_tok as *mut u64 as *mut c_void,
        &mut p_out as *mut u64 as *mut c_void,
        &mut p_scales_off as *mut u64 as *mut c_void,
        &mut p_d_model as *mut u32 as *mut c_void,
    ];
    unsafe {
        kernel.launch(
            stream,
            [num_tokens, 1, 1],
            [EMBEDDING_Q4_THREADS, 1, 1],
            0,
            &mut params,
        )?;
    }
    Ok(())
}

/// Compiled `EmbeddingFwdQ4Kernel` (`out_f32[t, d] = dequant_q4(w_q4[tok[t], d])`).
#[derive(Debug, Clone)]
pub struct EmbeddingFwdQ4Kernel {
    kernel: PtxKernel,
    group_size: usize,
    target: TargetArch,
}

impl EmbeddingFwdQ4Kernel {
    /// Compile the `F32`-output fused Q4 embedding lookup kernel for `(group_size, target)`.
    pub fn compile(ctx: &DeviceContext, group_size: usize, target: TargetArch) -> Result<Self> {
        let ptx = emit_embedding_fwd_q4_ptx(group_size, false, target)?;
        let entry = embedding_q4_kernel_name(group_size, false);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(&entry)?;
        Ok(Self {
            kernel,
            group_size,
            target,
        })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, EMBEDDING_Q4_THREADS, self.jit_stats(), 0)
    }

    #[inline]
    pub fn group_size(&self) -> usize {
        self.group_size
    }

    #[inline]
    pub fn target(&self) -> TargetArch {
        self.target
    }

    /// Launch `out_f32[t, d] = dequant_q4(w_q4[tok[t], d])` after validating buffer sizes.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        w_q4: BufferSlice,
        tokens: BufferSlice,
        out_f32: BufferSlice,
        num_tokens: u32,
        vocab_size: u32,
        d_model: u32,
    ) -> Result<()> {
        launch_embedding_fwd_q4(
            &self.kernel,
            self.group_size,
            4,
            arena,
            stream,
            w_q4,
            tokens,
            out_f32,
            num_tokens,
            vocab_size,
            d_model,
        )
    }
}

/// Compiled `EmbeddingFwdQ4F16Kernel` (`out_f16[t, d] = f16(dequant_q4(w_q4[tok[t], d]))`).
#[derive(Debug, Clone)]
pub struct EmbeddingFwdQ4F16Kernel {
    kernel: PtxKernel,
    group_size: usize,
    target: TargetArch,
}

impl EmbeddingFwdQ4F16Kernel {
    /// Compile the `F16`-output fused Q4 embedding lookup kernel for `(group_size, target)`.
    pub fn compile(ctx: &DeviceContext, group_size: usize, target: TargetArch) -> Result<Self> {
        let ptx = emit_embedding_fwd_q4_ptx(group_size, true, target)?;
        let entry = embedding_q4_kernel_name(group_size, true);
        let module = PtxModule::load(ctx, &ptx, None)?;
        let kernel = module.kernel(&entry)?;
        Ok(Self {
            kernel,
            group_size,
            target,
        })
    }

    #[inline]
    pub fn jit_stats(&self) -> &JitStats {
        self.kernel.jit_stats()
    }

    #[inline]
    pub fn occupancy(&self) -> Option<OccupancyInfo> {
        occupancy_from_jit_stats(self.target, EMBEDDING_Q4_THREADS, self.jit_stats(), 0)
    }

    #[inline]
    pub fn group_size(&self) -> usize {
        self.group_size
    }

    #[inline]
    pub fn target(&self) -> TargetArch {
        self.target
    }

    /// Launch `out_f16[t, d] = f16(dequant_q4(w_q4[tok[t], d]))` after validating buffer sizes.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        arena: &VramArena,
        stream: &GpuStream,
        w_q4: BufferSlice,
        tokens: BufferSlice,
        out_f16: BufferSlice,
        num_tokens: u32,
        vocab_size: u32,
        d_model: u32,
    ) -> Result<()> {
        launch_embedding_fwd_q4(
            &self.kernel,
            self.group_size,
            2,
            arena,
            stream,
            w_q4,
            tokens,
            out_f16,
            num_tokens,
            vocab_size,
            d_model,
        )
    }
}

#[cfg(test)]
mod cpu_tests {
    use super::*;
    use crate::transformer::{dequantize_q4_host, quantize_q4_host};

    fn det_table(numel: usize, seed: usize) -> Vec<f32> {
        (0..numel)
            .map(|i| {
                // Include an all-zero span to exercise scale == 0.0 handling as well.
                if (i / 17) % 11 == 5 {
                    0.0
                } else {
                    let v = ((i.wrapping_mul(41).wrapping_add(seed * 97 + 13)) % 1009) as f32;
                    (v / 504.0 - 1.0) * 1.75
                }
            })
            .collect()
    }

    #[test]
    fn cpu_ref_matches_dequantize_q4_host_aligned_and_awkward() {
        let group_sizes = [2usize, 6, 32, 64, 128];
        let shapes = [
            (16usize, 64usize),
            (8, 256),
            (7, 1),
            (11, 3),
            (9, 5),
            (13, 17),
            (6, 33),
            (5, 65),
            (4, 131),
            (7, 300),
        ];

        for (g_idx, &group_size) in group_sizes.iter().enumerate() {
            for (s_idx, &(vocab_size, d_model)) in shapes.iter().enumerate() {
                let numel = vocab_size * d_model;
                let table = det_table(numel, g_idx * 31 + s_idx + 1);
                let q4_bytes = quantize_q4_host(&table, group_size).expect("quantize_q4_host");
                let deq_full =
                    dequantize_q4_host(&q4_bytes, numel, group_size).expect("dequantize_q4_host");

                let tokens: Vec<u32> = vec![
                    0,
                    (vocab_size - 1) as u32,
                    (vocab_size / 2) as u32,
                    0,
                    ((s_idx * 5 + 3) % vocab_size) as u32,
                    (vocab_size - 1) as u32,
                ];

                let got = embedding_fwd_q4_cpu_ref(
                    &q4_bytes,
                    &tokens,
                    vocab_size,
                    d_model,
                    group_size,
                )
                .expect("embedding_fwd_q4_cpu_ref");

                assert_eq!(got.len(), tokens.len() * d_model);
                for (t, &tok) in tokens.iter().enumerate() {
                    let expected_row =
                        &deq_full[(tok as usize) * d_model..(tok as usize + 1) * d_model];
                    let got_row = &got[t * d_model..(t + 1) * d_model];
                    for d in 0..d_model {
                        assert_eq!(
                            got_row[d].to_bits(),
                            expected_row[d].to_bits(),
                            "mismatch for group_size={group_size}, vocab={vocab_size}, d_model={d_model}, t={t}, tok={tok}, d={d}: got {}, expected {}",
                            got_row[d],
                            expected_row[d]
                        );
                    }
                }

                // Trailing padding in w_q4_bytes (>= total_bytes) must also be accepted.
                let mut padded = q4_bytes.clone();
                padded.extend_from_slice(&[0xAB; 19]);
                let got_padded = embedding_fwd_q4_cpu_ref(
                    &padded,
                    &tokens,
                    vocab_size,
                    d_model,
                    group_size,
                )
                .expect("padded embedding_fwd_q4_cpu_ref");
                assert_eq!(got_padded, got);
            }
        }
    }

    #[test]
    fn cpu_ref_validation_and_empty_cases() {
        let q4 = quantize_q4_host(&det_table(8 * 13, 7), 6).expect("quantize");

        // Empty tokens & zero d_model.
        let empty_tok = embedding_fwd_q4_cpu_ref(&q4, &[], 8, 13, 6).expect("empty tokens");
        assert!(empty_tok.is_empty());

        let zero_d = embedding_fwd_q4_cpu_ref(&[], &[0, 3], 8, 0, 6).expect("zero d_model");
        assert!(zero_d.is_empty());

        // Out-of-range token rejected.
        let err = embedding_fwd_q4_cpu_ref(&q4, &[0, 8], 8, 13, 6).unwrap_err();
        assert!(matches!(err, CodegenError::InvalidLaunch(_)));

        // Truncated Q4 buffer rejected.
        let err = embedding_fwd_q4_cpu_ref(&q4[..q4.len() - 1], &[0], 8, 13, 6).unwrap_err();
        assert!(matches!(err, CodegenError::InvalidLaunch(_)));

        // Invalid group sizes rejected.
        for bad_gs in [0usize, 1, 3, 33] {
            let err = embedding_fwd_q4_cpu_ref(&q4, &[0], 8, 13, bad_gs).unwrap_err();
            assert!(matches!(err, CodegenError::Ir(_)));
        }
    }

    #[test]
    fn ptx_emission_sm61_and_sm52() {
        let group_sizes = [2usize, 6, 32, 64, 128];

        for target in [TargetArch::Sm61, TargetArch::Sm52] {
            for &group_size in &group_sizes {
                for f16_out in [false, true] {
                    let ptx = emit_embedding_fwd_q4_ptx(group_size, f16_out, target)
                        .expect("emit_embedding_fwd_q4_ptx");

                    assert!(ptx.contains(".version 7.8"));
                    assert!(ptx.contains(&format!(".target {}", target.ptx_target())));
                    assert!(ptx.contains(".address_size 64"));
                    assert!(!ptx.contains(".shared"), "kernel must use 0 B SMEM");

                    let expected_entry = if f16_out {
                        format!(".visible .entry embedding_fwd_q4_f16_g{group_size}(")
                    } else {
                        format!(".visible .entry embedding_fwd_q4_g{group_size}(")
                    };
                    assert!(
                        ptx.contains(&expected_entry),
                        "missing entry {expected_entry} in:\n{ptx}"
                    );

                    for param in ["p_emb_q4", "p_tok", "p_out", "p_scales_off", "p_d_model"] {
                        assert!(ptx.contains(param), "missing param {param}");
                    }

                    assert!(ptx.contains("ld.global.nc.u32"));
                    assert!(ptx.contains("ld.global.nc.u8"));
                    assert!(ptx.contains("ld.global.nc.f32"));
                    assert!(ptx.contains("mul.wide.u32 %rd_row_elem, %r_tok, %r_d;"));

                    if group_size.is_power_of_two() {
                        let shift = group_size.trailing_zeros();
                        assert!(ptx.contains(&format!("shr.u64 %rd_blk, %rd_elem, {shift};")));
                        assert!(!ptx.contains("div.u64"));
                    } else {
                        assert!(ptx.contains(&format!("div.u64 %rd_blk, %rd_elem, {group_size};")));
                    }

                    if f16_out {
                        assert!(ptx.contains("cvt.rn.f16.f32 %h0, %f0;"));
                        assert!(ptx.contains("st.global.b16 [%rd_addr], %h0;"));
                        assert!(!ptx.contains("st.global.f32"));
                    } else {
                        assert!(ptx.contains("st.global.f32 [%rd_addr], %f0;"));
                        assert!(!ptx.contains("cvt.rn.f16.f32"));
                        assert!(!ptx.contains("st.global.b16"));
                    }
                }
            }

            for bad_gs in [0usize, 1, 3, 15] {
                let err = emit_embedding_fwd_q4_ptx(bad_gs, false, target).unwrap_err();
                assert!(matches!(err, CodegenError::Ir(_)));
            }
        }
    }
}
