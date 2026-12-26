//! Fused GEMM epilogue kinds and shared PTX epilogue code emission.

use std::fmt::Write;
use xla_ir::{DType, GemmEpilogue};

use crate::error::{CodegenError, Result};

/// Codegen-level fused epilogue matching [`xla_ir::GemmEpilogue`] (without IR `NodeId`s).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum EpilogueKind {
    /// Store raw FP32 accumulators directly.
    #[default]
    None,
    /// Add 1-D broadcast bias `[N]` (F32) and store F32.
    Bias,
    /// Apply `SiLU(x) = x / (1 + exp(-x))` and store F32.
    SiLU,
    /// Add 1-D broadcast bias `[N]`, apply `SiLU`, and store F32.
    BiasSiLU,
    /// Cast FP32 accumulator to IEEE 754 `F16` (round-to-nearest-even).
    CastF16,
    /// Cast FP32 accumulator to `I8` (`round_half_away_from_zero(x).clamp(-128, 127)`).
    CastI8,
    /// Add 1-D broadcast bias `[N]`, then cast to `F16`.
    BiasCastF16,
    /// Add 1-D broadcast bias `[N]`, then cast to `I8`.
    BiasCastI8,
    /// Accumulate FP32 result in-place onto existing output (`C = C + A @ B`, beta = 1.0).
    Accumulate,
}

impl EpilogueKind {
    /// Returns `true` if this epilogue reads a `[N]` F32 bias buffer.
    #[inline]
    pub const fn has_bias(self) -> bool {
        matches!(
            self,
            EpilogueKind::Bias
                | EpilogueKind::BiasSiLU
                | EpilogueKind::BiasCastF16
                | EpilogueKind::BiasCastI8
        )
    }

    /// Returns `true` if this epilogue applies `SiLU`.
    #[inline]
    pub const fn has_silu(self) -> bool {
        matches!(self, EpilogueKind::SiLU | EpilogueKind::BiasSiLU)
    }

    /// Output storage [`DType`] written by this epilogue.
    #[inline]
    pub const fn output_dtype(self) -> DType {
        match self {
            EpilogueKind::None
            | EpilogueKind::Bias
            | EpilogueKind::SiLU
            | EpilogueKind::BiasSiLU
            | EpilogueKind::Accumulate => DType::F32,
            EpilogueKind::CastF16 | EpilogueKind::BiasCastF16 => DType::F16,
            EpilogueKind::CastI8 | EpilogueKind::BiasCastI8 => DType::I8,
        }
    }

    /// Output element size in bytes (`4` for F32, `2` for F16, `1` for I8).
    #[inline]
    pub const fn output_elem_bytes(self) -> usize {
        match self.output_dtype() {
            DType::F32 => 4,
            DType::F16 => 2,
            DType::I8 => 1,
            DType::Q4Block { .. } => unreachable!(),
        }
    }

    /// Short identifier suffix safe for PTX kernel symbol names.
    #[inline]
    pub const fn symbol_suffix(self) -> &'static str {
        match self {
            EpilogueKind::None => "none",
            EpilogueKind::Bias => "bias",
            EpilogueKind::SiLU => "silu",
            EpilogueKind::BiasSiLU => "bias_silu",
            EpilogueKind::CastF16 => "cast_f16",
            EpilogueKind::CastI8 => "cast_i8",
            EpilogueKind::BiasCastF16 => "bias_cast_f16",
            EpilogueKind::BiasCastI8 => "bias_cast_i8",
            EpilogueKind::Accumulate => "accum",
        }
    }
}

impl TryFrom<&GemmEpilogue> for EpilogueKind {
    type Error = CodegenError;

    fn try_from(ep: &GemmEpilogue) -> Result<Self> {
        match *ep {
            GemmEpilogue::None => Ok(EpilogueKind::None),
            GemmEpilogue::Bias { .. } => Ok(EpilogueKind::Bias),
            GemmEpilogue::SiLU => Ok(EpilogueKind::SiLU),
            GemmEpilogue::BiasSiLU { .. } => Ok(EpilogueKind::BiasSiLU),
            GemmEpilogue::Cast { to: DType::F32 } => Ok(EpilogueKind::None),
            GemmEpilogue::Cast { to: DType::F16 } => Ok(EpilogueKind::CastF16),
            GemmEpilogue::Cast { to: DType::I8 } => Ok(EpilogueKind::CastI8),
            GemmEpilogue::BiasCast { to: DType::F32, .. } => Ok(EpilogueKind::Bias),
            GemmEpilogue::BiasCast { to: DType::F16, .. } => Ok(EpilogueKind::BiasCastF16),
            GemmEpilogue::BiasCast { to: DType::I8, .. } => Ok(EpilogueKind::BiasCastI8),
            GemmEpilogue::Cast { to } | GemmEpilogue::BiasCast { to, .. } => {
                Err(CodegenError::UnsupportedEpilogue(format!(
                    "GEMM epilogue cast to {to} is not supported"
                )))
            }
            GemmEpilogue::BoundaryExport { .. } => Err(CodegenError::UnsupportedEpilogue(
                "BoundaryExport epilogue is not supported in Phase 3 GEMM kernels".into(),
            )),
        }
    }
}

/// Emits PTX instructions to apply `epilogue` to FP32 register `val_reg` (adding optional
/// `bias_reg` if `epilogue.has_bias()`), then store the result to `[addr_reg]`.
///
/// Scratch registers assumed declared in the calling kernel:
/// - `%f_ep0`, `%f_ep1`, `%f_ep2` (`.reg .f32`)
/// - `%h_ep0` (`.reg .b16`, when output is `F16`)
/// - `%r_ep0` (`.reg .s32`, when output is `I8`)
/// - `%p_ep0` (`.reg .pred`, when output is `I8`)
pub(crate) fn emit_epilogue_store(
    out: &mut String,
    epilogue: EpilogueKind,
    val_reg: &str,
    bias_reg: Option<&str>,
    addr_reg: &str,
) {
    if let Some(b_reg) = bias_reg {
        if epilogue.has_bias() {
            writeln!(out, "    add.rn.f32 {val_reg}, {val_reg}, {b_reg};").unwrap();
        }
    }

    if epilogue.has_silu() {
        // SiLU(x) = x / (1.0 + exp(-x)) = x * rcp(1.0 + 2^(-x * log2(e)))
        // -log2(e) = -1.4426950408889634f32 = 0fBFB8AA3B.
        // Since 1.0 + ex2.approx(...) >= 1.0, rcp.approx.f32 is safe (never divides by zero or
        // denormal), matches ex2.approx accuracy (~22-23 bits), and avoids div.rn.f32's multi-reg
        // software expansion that otherwise pushes SiLU epilogues over 128 registers.
        writeln!(out, "    mul.rn.f32 %f_ep0, {val_reg}, 0fBFB8AA3B;").unwrap();
        writeln!(out, "    ex2.approx.f32 %f_ep0, %f_ep0;").unwrap();
        writeln!(out, "    add.rn.f32 %f_ep0, %f_ep0, 0f3F800000;").unwrap();
        writeln!(out, "    rcp.approx.f32 %f_ep0, %f_ep0;").unwrap();
        writeln!(out, "    mul.rn.f32 {val_reg}, {val_reg}, %f_ep0;").unwrap();
    }

    match epilogue.output_dtype() {
        DType::F32 => {
            if matches!(epilogue, EpilogueKind::Accumulate) {
                writeln!(out, "    ld.global.f32 %f_ep0, [{addr_reg}];").unwrap();
                writeln!(out, "    add.rn.f32 {val_reg}, {val_reg}, %f_ep0;").unwrap();
            }
            writeln!(out, "    st.global.f32 [{addr_reg}], {val_reg};").unwrap();
        }
        DType::F16 => {
            // Exact IEEE 754 round-to-nearest-ties-to-even matching xla_cpu_ref::f32_to_f16.
            writeln!(out, "    cvt.rn.f16.f32 %h_ep0, {val_reg};").unwrap();
            writeln!(out, "    st.global.b16 [{addr_reg}], %h_ep0;").unwrap();
        }
        DType::I8 => {
            // Match Rust `v.round().clamp(-128.0, 127.0) as i8` (round-half-away-from-zero):
            //   t = trunc(v);
            //   frac = |v - t|;
            //   if frac >= 0.5: t += copysign(1.0, v);
            //   t = clamp(t, -128.0, 127.0);
            //   q = (s32)t;
            writeln!(out, "    cvt.rzi.f32.f32 %f_ep0, {val_reg};").unwrap();
            writeln!(out, "    sub.rn.f32 %f_ep1, {val_reg}, %f_ep0;").unwrap();
            writeln!(out, "    abs.f32 %f_ep1, %f_ep1;").unwrap();
            writeln!(out, "    setp.ge.f32 %p_ep0, %f_ep1, 0f3F000000;").unwrap();
            writeln!(out, "    copysign.f32 %f_ep2, {val_reg}, 0f3F800000;").unwrap();
            writeln!(out, "    selp.f32 %f_ep2, %f_ep2, 0f00000000, %p_ep0;").unwrap();
            writeln!(out, "    add.rn.f32 %f_ep0, %f_ep0, %f_ep2;").unwrap();
            writeln!(out, "    min.f32 %f_ep0, %f_ep0, 0f42FE0000;").unwrap();
            writeln!(out, "    max.f32 %f_ep0, %f_ep0, 0fC3000000;").unwrap();
            writeln!(out, "    cvt.rni.s32.f32 %r_ep0, %f_ep0;").unwrap();
            writeln!(out, "    st.global.s8 [{addr_reg}], %r_ep0;").unwrap();
        }
        DType::Q4Block { .. } => unreachable!(),
    }
}
