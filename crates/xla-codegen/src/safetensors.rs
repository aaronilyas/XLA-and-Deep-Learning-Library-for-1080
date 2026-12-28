//! Spec-compliant HuggingFace Safetensors exporter & importer (`F32` and `F16`) for
//! [`Transformer4BitEngine`], including exact RoPE head-row permutation for `LlamaForCausalLM`
//! compatibility and a `config.json` generator.
//!
//! # RoPE Compatibility (`interleaved` <-> `half-split`)
//! - `XLA-for-1080` rotates interleaved pairs `(2*i, 2*i + 1)` (matching `llama.cpp` GGUF).
//! - HuggingFace `LlamaForCausalLM` rotates half-split (NeoX) pairs `(i, i + head_dim/2)`.
//! - When `permute_rope_for_hf == true` (the default), [`Transformer4BitEngine::export_safetensors`]
//!   permutes `q_proj` and `k_proj` rows from interleaved to half-split layout, and
//!   [`Transformer4BitEngine::import_safetensors`] with `permute_rope_from_hf == true` applies
//!   the exact inverse permutation so `Q · K` attention logits are mathematically identical.
//!
//! # Zero Training & VRAM Overhead
//! All conversion buffers live strictly in ephemeral host RAM, streamed tensor-by-tensor.
//! Exports write atomically via temp file + `sync_all` + rename. Imports fully validate the
//! JSON header, offsets, bounds, overlaps, shapes, dtypes, and payload finiteness **before**
//! mutating any live GPU VRAM.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use xla_runtime::GpuStream;

use crate::checkpoint::atomic_temp_path;
use crate::error::{CodegenError, Result};
use crate::gguf::{
    f16_le_bytes_to_f32_vec, f16_to_f32, f32_slice_from_le_bytes, f32_slice_to_f16_le_bytes,
    f32_slice_to_le_bytes, slice_q4_block_bytes,
};
use crate::transformer::{
    dequantize_q4_host, quantize_q4_host, Transformer4BitConfig, Transformer4BitEngine,
};

/// Maximum permitted Safetensors JSON header length (`100 MB`, matching HuggingFace spec).
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100_000_000;

// ============================================================================
// Public Types
// ============================================================================

/// Supported tensor floating-point storage dtypes for Safetensors export & import.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SafetensorsDType {
    /// 32-bit IEEE 754 float (`"F32"`).
    F32,
    /// 16-bit IEEE 754 float (`"F16"`).
    F16,
    /// 16-bit bfloat16 (`"BF16"`).
    BF16,
}

#[inline]
pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
pub(crate) fn f32_to_bf16(val: f32) -> Result<u16> {
    if !val.is_finite() {
        return Err(CodegenError::Export(format!(
            "cannot encode non-finite f32 value {val} to BF16"
        )));
    }
    let bits = val.to_bits();
    // IEEE round-to-nearest-even from f32 to bf16
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    let rounded = bits.wrapping_add(rounding_bias);
    Ok((rounded >> 16) as u16)
}

fn bf16_le_bytes_to_f32_vec(raw: &[u8]) -> Result<Vec<f32>> {
    if !raw.len().is_multiple_of(2) {
        return Err(CodegenError::Export(format!(
            "BF16 byte buffer length {} is not a multiple of 2",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    for &chunk in raw.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(chunk);
        let v = bf16_to_f32(bits);
        if !v.is_finite() {
            return Err(CodegenError::Export(format!(
                "Safetensors BF16 payload contains non-finite value 0x{bits:04X}"
            )));
        }
        out.push(v);
    }
    Ok(out)
}

fn f32_slice_to_bf16_le_bytes(vals: &[f32]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v)?.to_le_bytes());
    }
    Ok(out)
}

impl SafetensorsDType {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            SafetensorsDType::F32 => "F32",
            SafetensorsDType::F16 => "F16",
            SafetensorsDType::BF16 => "BF16",
        }
    }

    #[inline]
    pub const fn element_bytes(self) -> usize {
        match self {
            SafetensorsDType::F32 => 4,
            SafetensorsDType::F16 | SafetensorsDType::BF16 => 2,
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "F32" => Ok(SafetensorsDType::F32),
            "F16" => Ok(SafetensorsDType::F16),
            "BF16" => Ok(SafetensorsDType::BF16),
            other => Err(CodegenError::Export(format!(
                "unsupported Safetensors dtype '{other}' (supported: \"F32\", \"F16\", \"BF16\")"
            ))),
        }
    }
}

/// Configuration options for [`Transformer4BitEngine::export_safetensors`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsExportOptions {
    /// Target dtype (`F32` or `F16`) for embeddings, linear projections, and LM head.
    pub dtype: SafetensorsDType,
    /// Keep RMSNorm weights (`input_layernorm`, `post_attention_layernorm`, `model.norm`) in
    /// `F32` even when `dtype == F16` (default: `true`).
    pub keep_norms_f32: bool,
    /// Permute `q_proj` and `k_proj` rows from XLA-for-1080 interleaved RoPE `(2i, 2i+1)` to
    /// HuggingFace `LlamaForCausalLM` half-split RoPE `(i, i + head_dim/2)` (default: `true`).
    pub permute_rope_for_hf: bool,
    /// Additional key-value pairs merged into the Safetensors `"__metadata__"` header object.
    pub extra_metadata: BTreeMap<String, String>,
}

impl Default for SafetensorsExportOptions {
    fn default() -> Self {
        Self::new(SafetensorsDType::F32)
    }
}

impl SafetensorsExportOptions {
    pub fn new(dtype: SafetensorsDType) -> Self {
        Self {
            dtype,
            keep_norms_f32: true,
            permute_rope_for_hf: true,
            extra_metadata: BTreeMap::new(),
        }
    }

    pub fn with_keep_norms_f32(mut self, keep: bool) -> Self {
        self.keep_norms_f32 = keep;
        self
    }

    pub fn with_permute_rope_for_hf(mut self, permute: bool) -> Self {
        self.permute_rope_for_hf = permute;
        self
    }

    pub fn with_metadata(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_metadata.insert(key.into(), value.into());
        self
    }
}

/// Parsed tensor directory entry inside a Safetensors JSON header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsTensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Half-open byte range `[start, end)` relative to [`SafetensorsHeader::data_start`].
    pub data_offsets: (u64, u64),
}

impl SafetensorsTensorInfo {
    pub fn supported_dtype(&self) -> Result<SafetensorsDType> {
        SafetensorsDType::parse(&self.dtype)
    }

    #[inline]
    pub const fn byte_len(&self) -> u64 {
        self.data_offsets.1 - self.data_offsets.0
    }
}

/// Parsed and validated Safetensors file header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsHeader {
    /// Byte length of the UTF-8 JSON header section (`u64` prefix).
    pub header_len: u64,
    /// Absolute byte offset where raw tensor payload data begins (`8 + header_len`).
    pub data_start: u64,
    /// Total file size in bytes.
    pub file_size: u64,
    /// Optional `"__metadata__"` string key-value map.
    pub metadata: BTreeMap<String, String>,
    /// Deterministically sorted tensor directory entries keyed by tensor name.
    pub tensors: BTreeMap<String, SafetensorsTensorInfo>,
}

// ============================================================================
// RoPE Row Permutation (Interleaved <-> HuggingFace Half-Split)
// ============================================================================

/// Permutes a `[n_heads * head_dim, d_model]` row-major projection matrix (`q_proj` or `k_proj`)
/// from XLA-for-1080 / `llama.cpp` **interleaved** RoPE layout `(2*i, 2*i + 1)` to HuggingFace
/// `LlamaForCausalLM` **half-split (NeoX)** RoPE layout `(i, i + head_dim/2)`.
///
/// Exact inverse of [`permute_rope_hf_to_interleaved`].
pub fn permute_rope_interleaved_to_hf(
    weights: &[f32],
    n_heads: usize,
    head_dim: usize,
    d_model: usize,
) -> Result<Vec<f32>> {
    validate_rope_perm_dims(weights.len(), n_heads, head_dim, d_model)?;
    let half = head_dim / 2;
    let mut out = vec![0.0f32; weights.len()];
    for h in 0..n_heads {
        let base_row = h * head_dim;
        for i in 0..half {
            let src_even = (base_row + 2 * i) * d_model;
            let src_odd = (base_row + 2 * i + 1) * d_model;
            let dst_first = (base_row + i) * d_model;
            let dst_second = (base_row + half + i) * d_model;
            out[dst_first..dst_first + d_model]
                .copy_from_slice(&weights[src_even..src_even + d_model]);
            out[dst_second..dst_second + d_model]
                .copy_from_slice(&weights[src_odd..src_odd + d_model]);
        }
    }
    Ok(out)
}

/// Permutes a `[n_heads * head_dim, d_model]` row-major projection matrix (`q_proj` or `k_proj`)
/// from HuggingFace `LlamaForCausalLM` **half-split (NeoX)** RoPE layout `(i, i + head_dim/2)`
/// back to XLA-for-1080 / `llama.cpp` **interleaved** RoPE layout `(2*i, 2*i + 1)`.
///
/// Exact inverse of [`permute_rope_interleaved_to_hf`].
pub fn permute_rope_hf_to_interleaved(
    weights: &[f32],
    n_heads: usize,
    head_dim: usize,
    d_model: usize,
) -> Result<Vec<f32>> {
    validate_rope_perm_dims(weights.len(), n_heads, head_dim, d_model)?;
    let half = head_dim / 2;
    let mut out = vec![0.0f32; weights.len()];
    for h in 0..n_heads {
        let base_row = h * head_dim;
        for i in 0..half {
            let src_first = (base_row + i) * d_model;
            let src_second = (base_row + half + i) * d_model;
            let dst_even = (base_row + 2 * i) * d_model;
            let dst_odd = (base_row + 2 * i + 1) * d_model;
            out[dst_even..dst_even + d_model]
                .copy_from_slice(&weights[src_first..src_first + d_model]);
            out[dst_odd..dst_odd + d_model]
                .copy_from_slice(&weights[src_second..src_second + d_model]);
        }
    }
    Ok(out)
}

fn validate_rope_perm_dims(
    len: usize,
    n_heads: usize,
    head_dim: usize,
    d_model: usize,
) -> Result<()> {
    if head_dim < 2 || !head_dim.is_multiple_of(2) {
        return Err(CodegenError::Export(format!(
            "RoPE permutation requires even head_dim >= 2, got {head_dim}"
        )));
    }
    let expected = n_heads
        .checked_mul(head_dim)
        .and_then(|v| v.checked_mul(d_model))
        .ok_or_else(|| CodegenError::Export("RoPE weight dimensions overflow".into()))?;
    if len != expected {
        return Err(CodegenError::Export(format!(
            "RoPE weight length mismatch: expected {expected} ({n_heads} * {head_dim} * {d_model}), got {len}"
        )));
    }
    Ok(())
}

// ============================================================================
// Pure-Rust JSON Serializer & Parser for Safetensors Headers
// ============================================================================

fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn serialize_safetensors_header(
    metadata: &BTreeMap<String, String>,
    tensors: &BTreeMap<String, SafetensorsTensorInfo>,
) -> String {
    use std::fmt::Write as _;

    let mut json = String::with_capacity(256 + tensors.len() * 96);
    json.push('{');
    let mut first_top = true;

    if !metadata.is_empty() {
        first_top = false;
        json.push_str("\"__metadata__\":{");
        for (idx, (k, v)) in metadata.iter().enumerate() {
            if idx > 0 {
                json.push(',');
            }
            push_json_escaped(&mut json, k);
            json.push(':');
            push_json_escaped(&mut json, v);
        }
        json.push('}');
    }

    for (name, info) in tensors {
        if !first_top {
            json.push(',');
        }
        first_top = false;
        push_json_escaped(&mut json, name);
        json.push_str(":{\"dtype\":");
        push_json_escaped(&mut json, &info.dtype);
        json.push_str(",\"shape\":[");
        for (i, &dim) in info.shape.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let _ = write!(json, "{dim}");
        }
        let _ = write!(
            json,
            "],\"data_offsets\":[{},{}]}}",
            info.data_offsets.0, info.data_offsets.1
        );
    }

    json.push('}');
    json
}

fn safetensors_dtype_elem_bytes(dtype: &str) -> Result<u64> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" => Ok(1),
        "I16" | "U16" | "F16" | "BF16" => Ok(2),
        "I32" | "U32" | "F32" => Ok(4),
        "I64" | "U64" | "F64" => Ok(8),
        other => Err(CodegenError::Export(format!(
            "unknown Safetensors dtype '{other}'"
        ))),
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<()> {
        self.skip_ws();
        match self.bytes.get(self.pos).copied() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(other) => Err(CodegenError::Export(format!(
                "Safetensors JSON syntax error at byte {}: expected '{}', got '{}'",
                self.pos, expected as char, other as char
            ))),
            None => Err(CodegenError::Export(format!(
                "unexpected EOF in Safetensors JSON header (expected '{}')",
                expected as char
            ))),
        }
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        if self.pos + 4 > self.bytes.len() {
            return Err(CodegenError::Export(
                "truncated \\uXXXX escape in Safetensors JSON header".into(),
            ));
        }
        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| CodegenError::Export("invalid UTF-8 in \\uXXXX escape".into()))?;
        let val = u16::from_str_radix(hex, 16).map_err(|_| {
            CodegenError::Export(format!("invalid hex escape '\\u{hex}' in JSON header"))
        })?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos).ok_or_else(|| {
                    CodegenError::Export("unterminated escape sequence in JSON string".into())
                })?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // High surrogate: must be followed by \uXXXX low surrogate
                            if self.pos + 2 > self.bytes.len()
                                || self.bytes[self.pos] != b'\\'
                                || self.bytes[self.pos + 1] != b'u'
                            {
                                return Err(CodegenError::Export(
                                    "unpaired UTF-16 high surrogate in JSON string".into(),
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(CodegenError::Export(
                                    "invalid UTF-16 low surrogate in JSON string".into(),
                                ));
                            }
                            let cp = 0x10000
                                + (((u32::from(code) - 0xD800) << 10)
                                    | (u32::from(low) - 0xDC00));
                            let ch = char::from_u32(cp).ok_or_else(|| {
                                CodegenError::Export("invalid Unicode code point in JSON".into())
                            })?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                                CodegenError::Export("invalid Unicode scalar in JSON string".into())
                            })?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(CodegenError::Export(format!(
                            "invalid JSON escape '\\{}'",
                            other as char
                        )));
                    }
                }
            } else if b < 0x20 {
                return Err(CodegenError::Export(format!(
                    "unescaped control byte 0x{b:02X} in JSON string"
                )));
            } else {
                // Copy maximal contiguous unescaped UTF-8 run
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && self.bytes[self.pos] != b'"'
                    && self.bytes[self.pos] != b'\\'
                    && self.bytes[self.pos] >= 0x20
                {
                    self.pos += 1;
                }
                let run = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| CodegenError::Export(format!("invalid UTF-8 in JSON: {e}")))?;
                out.push_str(run);
            }
        }
        Err(CodegenError::Export(
            "unterminated JSON string in Safetensors header".into(),
        ))
    }

    fn parse_u64(&mut self) -> Result<u64> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(CodegenError::Export(format!(
                "expected unsigned integer at byte {} in Safetensors JSON header",
                self.pos
            )));
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap();
        if s.len() > 1 && s.starts_with('0') {
            return Err(CodegenError::Export(format!(
                "invalid leading zero in JSON integer '{s}'"
            )));
        }
        s.parse::<u64>().map_err(|e| {
            CodegenError::Export(format!("invalid integer '{s}' in Safetensors JSON: {e}"))
        })
    }

    fn parse_u64_array(&mut self) -> Result<Vec<u64>> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_u64()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                other => {
                    return Err(CodegenError::Export(format!(
                        "expected ',' or ']' in Safetensors JSON array at byte {}, got {:?}",
                        self.pos,
                        other.map(|b| b as char)
                    )));
                }
            }
        }
    }

    fn parse_metadata_object(&mut self) -> Result<BTreeMap<String, String>> {
        self.expect_byte(b'{')?;
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(map);
        }
        loop {
            let k = self.parse_string()?;
            self.expect_byte(b':')?;
            let v = self.parse_string()?;
            if map.insert(k.clone(), v).is_some() {
                return Err(CodegenError::Export(format!(
                    "duplicate key '{k}' in Safetensors __metadata__"
                )));
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(map);
                }
                other => {
                    return Err(CodegenError::Export(format!(
                        "expected ',' or '}}' in __metadata__ at byte {}, got {:?}",
                        self.pos,
                        other.map(|b| b as char)
                    )));
                }
            }
        }
    }

    fn parse_tensor_entry(&mut self, name: String) -> Result<SafetensorsTensorInfo> {
        self.expect_byte(b'{')?;
        let mut dtype: Option<String> = None;
        let mut shape: Option<Vec<usize>> = None;
        let mut offsets: Option<(u64, u64)> = None;

        if self.peek() == Some(b'}') {
            return Err(CodegenError::Export(format!(
                "empty Safetensors tensor entry for '{name}'"
            )));
        }

        loop {
            let field = self.parse_string()?;
            self.expect_byte(b':')?;
            match field.as_str() {
                "dtype" => {
                    if dtype.is_some() {
                        return Err(CodegenError::Export(format!(
                            "duplicate 'dtype' field in Safetensors tensor '{name}'"
                        )));
                    }
                    dtype = Some(self.parse_string()?);
                }
                "shape" => {
                    if shape.is_some() {
                        return Err(CodegenError::Export(format!(
                            "duplicate 'shape' field in Safetensors tensor '{name}'"
                        )));
                    }
                    let raw = self.parse_u64_array()?;
                    let dims: Result<Vec<usize>> = raw
                        .into_iter()
                        .map(|d| {
                            usize::try_from(d).map_err(|_| {
                                CodegenError::Export(format!(
                                    "Safetensors tensor '{name}' dimension {d} exceeds usize"
                                ))
                            })
                        })
                        .collect();
                    shape = Some(dims?);
                }
                "data_offsets" => {
                    if offsets.is_some() {
                        return Err(CodegenError::Export(format!(
                            "duplicate 'data_offsets' field in Safetensors tensor '{name}'"
                        )));
                    }
                    let raw = self.parse_u64_array()?;
                    if raw.len() != 2 {
                        return Err(CodegenError::Export(format!(
                            "Safetensors tensor '{name}' data_offsets must have length 2, got {}",
                            raw.len()
                        )));
                    }
                    offsets = Some((raw[0], raw[1]));
                }
                other => {
                    return Err(CodegenError::Export(format!(
                        "unexpected field '{other}' in Safetensors tensor '{name}'"
                    )));
                }
            }

            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                other => {
                    return Err(CodegenError::Export(format!(
                        "expected ',' or '}}' in tensor '{name}' at byte {}, got {:?}",
                        self.pos,
                        other.map(|b| b as char)
                    )));
                }
            }
        }

        let dtype = dtype.ok_or_else(|| {
            CodegenError::Export(format!("Safetensors tensor '{name}' missing 'dtype'"))
        })?;
        let shape = shape.ok_or_else(|| {
            CodegenError::Export(format!("Safetensors tensor '{name}' missing 'shape'"))
        })?;
        let data_offsets = offsets.ok_or_else(|| {
            CodegenError::Export(format!(
                "Safetensors tensor '{name}' missing 'data_offsets'"
            ))
        })?;

        Ok(SafetensorsTensorInfo {
            name,
            dtype,
            shape,
            data_offsets,
        })
    }

    fn skip_json_value(&mut self) -> Result<()> {
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect_byte(b':')?;
                    self.skip_json_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        other => {
                            return Err(CodegenError::Export(format!(
                                "expected ',' or '}}' skipping JSON object at byte {}, got {:?}",
                                self.pos,
                                other.map(|b| b as char)
                            )));
                        }
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_json_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        other => {
                            return Err(CodegenError::Export(format!(
                                "expected ',' or ']' skipping JSON array at byte {}, got {:?}",
                                self.pos,
                                other.map(|b| b as char)
                            )));
                        }
                    }
                }
            }
            Some(_) => {
                while self.pos < self.bytes.len()
                    && !matches!(
                        self.bytes[self.pos],
                        b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'
                    )
                {
                    self.pos += 1;
                }
                Ok(())
            }
            None => Err(CodegenError::Export("unexpected EOF in JSON value".into())),
        }
    }

    fn parse_top_level(
        &mut self,
    ) -> Result<(BTreeMap<String, String>, BTreeMap<String, SafetensorsTensorInfo>)> {
        self.expect_byte(b'{')?;
        let mut metadata = BTreeMap::new();
        let mut saw_metadata = false;
        let mut tensors = BTreeMap::new();

        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.skip_ws();
            if self.pos != self.bytes.len() {
                return Err(CodegenError::Export(
                    "trailing bytes after Safetensors JSON header".into(),
                ));
            }
            return Ok((metadata, tensors));
        }

        loop {
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            if key == "__metadata__" {
                if saw_metadata {
                    return Err(CodegenError::Export(
                        "duplicate '__metadata__' key in Safetensors header".into(),
                    ));
                }
                saw_metadata = true;
                metadata = self.parse_metadata_object()?;
            } else {
                let entry = self.parse_tensor_entry(key.clone())?;
                if tensors.insert(key.clone(), entry).is_some() {
                    return Err(CodegenError::Export(format!(
                        "duplicate tensor key '{key}' in Safetensors header"
                    )));
                }
            }

            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                other => {
                    return Err(CodegenError::Export(format!(
                        "expected ',' or '}}' in Safetensors header at byte {}, got {:?}",
                        self.pos,
                        other.map(|b| b as char)
                    )));
                }
            }
        }

        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(CodegenError::Export(format!(
                "trailing bytes in Safetensors JSON header starting at byte {}",
                self.pos
            )));
        }

        Ok((metadata, tensors))
    }
}

fn read_safetensors_header_from_file(file: &mut File, file_len: u64) -> Result<SafetensorsHeader> {
    if file_len < 8 {
        return Err(CodegenError::Export(format!(
            "truncated Safetensors file: expected at least 8-byte header length, got {file_len} bytes"
        )));
    }
    file.seek(SeekFrom::Start(0))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 {
        return Err(CodegenError::Export(
            "invalid Safetensors header_len=0".into(),
        ));
    }
    if header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(CodegenError::Export(format!(
            "Safetensors header_len {header_len} exceeds safety limit {MAX_SAFETENSORS_HEADER_BYTES}"
        )));
    }
    let data_start = 8u64
        .checked_add(header_len)
        .ok_or_else(|| CodegenError::Export("Safetensors header_len overflow".into()))?;
    if data_start > file_len {
        return Err(CodegenError::Export(format!(
            "truncated Safetensors file in header: header ends at byte {data_start}, file size is {file_len}"
        )));
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)?;
    let header_str = std::str::from_utf8(&header_bytes)
        .map_err(|e| CodegenError::Export(format!("Safetensors header is not valid UTF-8: {e}")))?;

    let mut parser = JsonParser::new(header_str);
    let (metadata, tensors) = parser.parse_top_level()?;

    // Strict offset, size, bounds, and non-overlap validation
    let data_len = file_len - data_start;
    let mut ranges: Vec<(u64, u64, &str)> = Vec::with_capacity(tensors.len());

    for (name, info) in &tensors {
        let (start, end) = info.data_offsets;
        if start > end {
            return Err(CodegenError::Export(format!(
                "Safetensors tensor '{name}' has inverted data_offsets [{start}, {end}]"
            )));
        }
        if end > data_len {
            return Err(CodegenError::Export(format!(
                "truncated Safetensors file in tensor '{name}': data_offsets [{start}, {end}] exceed payload size {data_len}"
            )));
        }
        let elem_bytes = safetensors_dtype_elem_bytes(&info.dtype)?;
        let numel = info.shape.iter().try_fold(1u64, |acc, &d| {
            acc.checked_mul(d as u64).ok_or_else(|| {
                CodegenError::Export(format!("Safetensors tensor '{name}' shape numel overflow"))
            })
        })?;
        let expected_bytes = numel.checked_mul(elem_bytes).ok_or_else(|| {
            CodegenError::Export(format!("Safetensors tensor '{name}' byte length overflow"))
        })?;
        let actual_bytes = end - start;
        if actual_bytes != expected_bytes {
            return Err(CodegenError::Export(format!(
                "Safetensors tensor '{name}' byte length mismatch: data_offsets span {actual_bytes} bytes, shape {:?} with dtype {} requires {expected_bytes} bytes",
                info.shape, info.dtype
            )));
        }
        ranges.push((start, end, name.as_str()));
    }

    ranges.sort_by_key(|&(start, _, _)| start);
    for pair in ranges.windows(2) {
        let (_, prev_end, prev_name) = pair[0];
        let (cur_start, _, cur_name) = pair[1];
        if prev_end > cur_start {
            return Err(CodegenError::Export(format!(
                "overlapping Safetensors offsets: '{prev_name}' ends at {prev_end} > '{cur_name}' starts at {cur_start}"
            )));
        }
    }

    Ok(SafetensorsHeader {
        header_len,
        data_start,
        file_size: file_len,
        metadata,
        tensors,
    })
}

/// Parses and validates a Safetensors file's JSON header, tensor shapes, offsets, bounds, and
/// non-overlap invariants without loading tensor payloads into memory.
pub fn read_safetensors_header(path: impl AsRef<Path>) -> Result<SafetensorsHeader> {
    let mut file = File::open(path.as_ref())?;
    let file_len = file.metadata()?.len();
    read_safetensors_header_from_file(&mut file, file_len)
}

// ============================================================================
// HuggingFace Llama Tensor Plan & Engine Export / Import
// ============================================================================

struct ExpectedHfTensor {
    name: String,
    shape: Vec<usize>,
    is_norm: bool,
}

fn expected_hf_llama_tensors(cfg: &Transformer4BitConfig) -> Vec<ExpectedHfTensor> {
    let d = cfg.d_model;
    let d_q = cfg.d_q();
    let d_kv = cfg.d_kv();
    let hd = cfg.head_dim;
    let f = cfg.d_ffn;
    let v = cfg.vocab_size;

    let mut out = Vec::with_capacity(3 + (if cfg.qk_norm { 11 } else { 9 }) * cfg.n_layers);
    out.push(ExpectedHfTensor {
        name: "model.embed_tokens.weight".into(),
        shape: vec![v, d],
        is_norm: false,
    });
    for i in 0..cfg.n_layers {
        out.push(ExpectedHfTensor {
            name: format!("model.layers.{i}.input_layernorm.weight"),
            shape: vec![d],
            is_norm: true,
        });
        out.push(ExpectedHfTensor {
            name: format!("model.layers.{i}.self_attn.q_proj.weight"),
            shape: vec![d_q, d],
            is_norm: false,
        });
        out.push(ExpectedHfTensor {
            name: format!("model.layers.{i}.self_attn.k_proj.weight"),
            shape: vec![d_kv, d],
            is_norm: false,
        });
        out.push(ExpectedHfTensor {
            name: format!("model.layers.{i}.self_attn.v_proj.weight"),
            shape: vec![d_kv, d],
            is_norm: false,
        });
        if cfg.qk_norm {
            out.push(ExpectedHfTensor {
                name: format!("model.layers.{i}.self_attn.q_norm.weight"),
                shape: vec![hd],
                is_norm: true,
            });
            out.push(ExpectedHfTensor {
                name: format!("model.layers.{i}.self_attn.k_norm.weight"),
                shape: vec![hd],
                is_norm: true,
            });
        }
        out.push(ExpectedHfTensor {
            name: format!("model.layers.{i}.self_attn.o_proj.weight"),
            shape: vec![d, d_q],
            is_norm: false,
        });
        out.push(ExpectedHfTensor {
            name: format!("model.layers.{i}.post_attention_layernorm.weight"),
            shape: vec![d],
            is_norm: true,
        });
        out.push(ExpectedHfTensor {
            name: format!("model.layers.{i}.mlp.gate_proj.weight"),
            shape: vec![f, d],
            is_norm: false,
        });
        out.push(ExpectedHfTensor {
            name: format!("model.layers.{i}.mlp.up_proj.weight"),
            shape: vec![f, d],
            is_norm: false,
        });
        out.push(ExpectedHfTensor {
            name: format!("model.layers.{i}.mlp.down_proj.weight"),
            shape: vec![d, f],
            is_norm: false,
        });
    }
    out.push(ExpectedHfTensor {
        name: "model.norm.weight".into(),
        shape: vec![d],
        is_norm: true,
    });
    if !cfg.tie_embeddings {
        out.push(ExpectedHfTensor {
            name: "lm_head.weight".into(),
            shape: vec![v, d],
            is_norm: false,
        });
    }
    out
}

fn encode_f32_for_safetensors(vals: &[f32], dtype: SafetensorsDType) -> Result<Vec<u8>> {
    match dtype {
        SafetensorsDType::F32 => Ok(f32_slice_to_le_bytes(vals)),
        SafetensorsDType::F16 => f32_slice_to_f16_le_bytes(vals),
        SafetensorsDType::BF16 => f32_slice_to_bf16_le_bytes(vals),
    }
}

fn read_safetensors_tensor_f32(
    file: &mut File,
    header: &SafetensorsHeader,
    name: &str,
) -> Result<Vec<f32>> {
    let info = header.tensors.get(name).ok_or_else(|| {
        CodegenError::Export(format!("Safetensors file missing required tensor '{name}'"))
    })?;
    let dt = info.supported_dtype()?;
    let byte_len = info.byte_len() as usize;
    let abs_off = header
        .data_start
        .checked_add(info.data_offsets.0)
        .ok_or_else(|| CodegenError::Export("Safetensors data offset overflow".into()))?;
    file.seek(SeekFrom::Start(abs_off))?;
    let mut raw = vec![0u8; byte_len];
    file.read_exact(&mut raw)?;
    match dt {
        SafetensorsDType::F32 => {
            let vals = f32_slice_from_le_bytes(&raw)?;
            for &v in &vals {
                if !v.is_finite() {
                    return Err(CodegenError::Export(format!(
                        "Safetensors tensor '{name}' contains non-finite F32 value {v}"
                    )));
                }
            }
            Ok(vals)
        }
        SafetensorsDType::F16 => f16_le_bytes_to_f32_vec(&raw),
        SafetensorsDType::BF16 => bf16_le_bytes_to_f32_vec(&raw),
    }
}

fn validate_safetensors_tensor_payload(
    file: &mut File,
    header: &SafetensorsHeader,
    info: &SafetensorsTensorInfo,
) -> Result<()> {
    let dt = info.supported_dtype()?;
    let byte_len = info.byte_len() as usize;
    let abs_off = header
        .data_start
        .checked_add(info.data_offsets.0)
        .ok_or_else(|| CodegenError::Export("Safetensors data offset overflow".into()))?;
    file.seek(SeekFrom::Start(abs_off))?;
    let mut raw = vec![0u8; byte_len];
    file.read_exact(&mut raw)?;
    match dt {
        SafetensorsDType::F32 => {
            for &chunk in raw.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                if !v.is_finite() {
                    return Err(CodegenError::Export(format!(
                        "Safetensors tensor '{}' contains non-finite F32 value {v}",
                        info.name
                    )));
                }
            }
        }
        SafetensorsDType::F16 => {
            for &chunk in raw.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                if !f16_to_f32(bits).is_finite() {
                    return Err(CodegenError::Export(format!(
                        "Safetensors tensor '{}' contains non-finite F16 value 0x{bits:04X}",
                        info.name
                    )));
                }
            }
        }
        SafetensorsDType::BF16 => {
            for &chunk in raw.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                if !bf16_to_f32(bits).is_finite() {
                    return Err(CodegenError::Export(format!(
                        "Safetensors tensor '{}' contains non-finite BF16 value 0x{bits:04X}",
                        info.name
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Minimal zero-dependency parser extracting `"weight_map": { "<tensor>": "<shard.safetensors>" }`
/// from a HuggingFace `model.safetensors.index.json` file.
fn parse_safetensors_index_weight_map(bytes: &[u8]) -> Result<BTreeMap<String, String>> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| CodegenError::Export(format!("safetensors index JSON is not UTF-8: {e}")))?;
    let mut cur = JsonParser::new(text);
    cur.expect_byte(b'{')?;
    let mut weight_map: Option<BTreeMap<String, String>> = None;
    if cur.peek() == Some(b'}') {
        return Err(CodegenError::Export(
            "safetensors index JSON is empty (missing 'weight_map')".into(),
        ));
    }
    loop {
        let key = cur.parse_string()?;
        cur.expect_byte(b':')?;
        if key == "weight_map" {
            weight_map = Some(cur.parse_metadata_object()?);
        } else {
            cur.skip_json_value()?;
        }
        match cur.peek() {
            Some(b',') => cur.pos += 1,
            Some(b'}') => break,
            other => {
                return Err(CodegenError::Export(format!(
                    "expected ',' or '}}' in safetensors index JSON at byte {}, got {:?}",
                    cur.pos,
                    other.map(|b| b as char)
                )));
            }
        }
    }
    weight_map.ok_or_else(|| {
        CodegenError::Export("safetensors index JSON missing required 'weight_map' object".into())
    })
}

fn format_json_float(val: f32) -> String {
    let s = format!("{val}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}

impl Transformer4BitEngine {
    /// Generates a HuggingFace `LlamaForCausalLM`-compatible `config.json` string matching this
    /// engine's architecture so `transformers` or `llama.cpp`'s `convert_hf_to_gguf.py` can
    /// consume an exported Safetensors directory directly.
    pub fn hf_config_json(&self) -> String {
        let cfg = self.config();
        let rms_eps = format_json_float(cfg.rms_eps);
        let rope_theta = format_json_float(cfg.rope_theta);
        let (arch_name, model_type, nope_line) = match cfg.no_rope_layer_interval {
            Some(k) => (
                "SmolLM3ForCausalLM",
                "smollm3",
                format!("  \"no_rope_layer_interval\": {k},\n"),
            ),
            None => ("LlamaForCausalLM", "llama", String::new()),
        };
        format!(
            concat!(
                "{{\n",
                "  \"architectures\": [\n",
                "    \"{}\"\n",
                "  ],\n",
                "  \"attention_bias\": false,\n",
                "  \"attention_dropout\": 0.0,\n",
                "  \"head_dim\": {},\n",
                "  \"hidden_act\": \"silu\",\n",
                "  \"hidden_size\": {},\n",
                "  \"intermediate_size\": {},\n",
                "  \"max_position_embeddings\": {},\n",
                "  \"mlp_bias\": false,\n",
                "  \"model_type\": \"{}\",\n",
                "{}",
                "  \"num_attention_heads\": {},\n",
                "  \"num_hidden_layers\": {},\n",
                "  \"num_key_value_heads\": {},\n",
                "  \"rms_norm_eps\": {},\n",
                "  \"rope_theta\": {},\n",
                "  \"tie_word_embeddings\": {},\n",
                "  \"torch_dtype\": \"float32\",\n",
                "  \"vocab_size\": {}\n",
                "}}\n"
            ),
            arch_name,
            cfg.head_dim,
            cfg.d_model,
            cfg.d_ffn,
            cfg.seq_len,
            model_type,
            nope_line,
            cfg.n_heads,
            cfg.n_layers,
            cfg.n_kv_heads,
            rms_eps,
            rope_theta,
            cfg.tie_embeddings,
            cfg.vocab_size,
        )
    }

    /// Exports all model weights in HuggingFace Safetensors format (`F32` or `F16`), streaming
    /// tensor-by-tensor through ephemeral host RAM and atomically renaming into `path`.
    ///
    /// When `opts.permute_rope_for_hf == true`, permutes `q_proj` and `k_proj` rows from
    /// interleaved `(2*i, 2*i + 1)` to HuggingFace half-split `(i, i + head_dim/2)`.
    pub fn export_safetensors(
        &self,
        path: impl AsRef<Path>,
        opts: &SafetensorsExportOptions,
        stream: &GpuStream,
    ) -> Result<SafetensorsHeader> {
        let cfg = self.config();
        let expected = expected_hf_llama_tensors(&cfg);

        // Assign contiguous physical data offsets in emission order while building a
        // deterministically sorted BTreeMap for JSON header serialization.
        let mut tensors = BTreeMap::new();
        let mut cursor = 0u64;
        for exp in &expected {
            let dt = if exp.is_norm && opts.keep_norms_f32 {
                SafetensorsDType::F32
            } else {
                opts.dtype
            };
            let numel: u64 = exp.shape.iter().try_fold(1u64, |acc, &d| {
                acc.checked_mul(d as u64)
                    .ok_or_else(|| CodegenError::Export("Safetensors shape numel overflow".into()))
            })?;
            let byte_len = numel
                .checked_mul(dt.element_bytes() as u64)
                .ok_or_else(|| CodegenError::Export("Safetensors byte length overflow".into()))?;
            let end = cursor
                .checked_add(byte_len)
                .ok_or_else(|| CodegenError::Export("Safetensors file offset overflow".into()))?;
            tensors.insert(
                exp.name.clone(),
                SafetensorsTensorInfo {
                    name: exp.name.clone(),
                    dtype: dt.as_str().to_string(),
                    shape: exp.shape.clone(),
                    data_offsets: (cursor, end),
                },
            );
            cursor = end;
        }

        let mut metadata = opts.extra_metadata.clone();
        metadata
            .entry("format".to_string())
            .or_insert_with(|| "pt".to_string());
        metadata
            .entry("xla1080.rope_layout".to_string())
            .or_insert_with(|| {
                if opts.permute_rope_for_hf {
                    "half_split".to_string()
                } else {
                    "interleaved".to_string()
                }
            });

        let header_json = serialize_safetensors_header(&metadata, &tensors);
        let header_bytes = header_json.as_bytes();
        let header_len = header_bytes.len() as u64;
        if header_len > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(CodegenError::Export(format!(
                "generated Safetensors header ({header_len} bytes) exceeds limit"
            )));
        }
        let data_start = 8 + header_len;

        let target_path = path.as_ref();
        if let Some(parent) = target_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp_path = atomic_temp_path(target_path);

        let norm_dt = if opts.keep_norms_f32 {
            SafetensorsDType::F32
        } else {
            opts.dtype
        };
        let weight_dt = opts.dtype;

        let write_result = (|| -> Result<u64> {
            let file = File::create(&tmp_path)?;
            let mut writer = BufWriter::with_capacity(256 * 1024, file);
            writer.write_all(&header_len.to_le_bytes())?;
            writer.write_all(header_bytes)?;

            let mut written_data = 0u64;
            let mut write_tensor =
                |w: &mut BufWriter<File>, name: &str, payload: &[u8]| -> Result<()> {
                    let info = &tensors[name];
                    debug_assert_eq!(written_data, info.data_offsets.0);
                    let expected_len = info.byte_len() as usize;
                    if payload.len() != expected_len {
                        return Err(CodegenError::Export(format!(
                            "internal Safetensors size mismatch for '{name}': expected {expected_len}, got {}",
                            payload.len()
                        )));
                    }
                    w.write_all(payload)?;
                    written_data += payload.len() as u64;
                    Ok(())
                };

            let max_gpu_weight_bytes = self
                .weight_descriptors()
                .iter()
                .map(|d| d.byte_size)
                .max()
                .unwrap_or(0);
            let mut gpu_buf = vec![0u8; max_gpu_weight_bytes];

            let d = cfg.d_model;
            let d_q = cfg.d_q();
            let d_kv = cfg.d_kv();
            let d_qkv = cfg.d_qkv();
            let f = cfg.d_ffn;
            let v = cfg.vocab_size;
            let gs = cfg.q4_group_size;

            // model.embed_tokens.weight ([V, D]: Q4Block when q4_embeddings/tie_embeddings, else F32)
            {
                let src_name = if cfg.tie_embeddings { "w_lm" } else { "w_emb" };
                let desc = self.weight_descriptor(src_name).unwrap();
                let raw = &mut gpu_buf[..desc.byte_size];
                self.download_weight_into(src_name, raw, stream)?;
                let payload = if cfg.q4_embeddings || cfg.tie_embeddings {
                    let vals = dequantize_q4_host(raw, v * d, gs)?;
                    encode_f32_for_safetensors(&vals, weight_dt)?
                } else {
                    match weight_dt {
                        SafetensorsDType::F32 => raw.to_vec(),
                        SafetensorsDType::F16 => {
                            let vals = f32_slice_from_le_bytes(raw)?;
                            f32_slice_to_f16_le_bytes(&vals)?
                        }
                        SafetensorsDType::BF16 => {
                            let vals = f32_slice_from_le_bytes(raw)?;
                            f32_slice_to_bf16_le_bytes(&vals)?
                        }
                    }
                };
                write_tensor(&mut writer, "model.embed_tokens.weight", &payload)?;
            }

            // Per-layer weights
            for i in 0..cfg.n_layers {
                // input_layernorm
                {
                    let name = format!("layers.{i}.gamma1");
                    let desc = self.weight_descriptor(&name).unwrap();
                    let raw = &mut gpu_buf[..desc.byte_size];
                    self.download_weight_into(&name, raw, stream)?;
                    let payload = match norm_dt {
                        SafetensorsDType::F32 => raw.to_vec(),
                        SafetensorsDType::F16 => {
                            let vals = f32_slice_from_le_bytes(raw)?;
                            f32_slice_to_f16_le_bytes(&vals)?
                        }
                        SafetensorsDType::BF16 => {
                            let vals = f32_slice_from_le_bytes(raw)?;
                            f32_slice_to_bf16_le_bytes(&vals)?
                        }
                    };
                    write_tensor(
                        &mut writer,
                        &format!("model.layers.{i}.input_layernorm.weight"),
                        &payload,
                    )?;
                }

                // Fused w_qkv -> q_proj, k_proj, v_proj
                {
                    let name = format!("layers.{i}.w_qkv");
                    let desc = self.weight_descriptor(&name).unwrap();
                    let raw = &mut gpu_buf[..desc.byte_size];
                    self.download_weight_into(&name, raw, stream)?;

                    let q_numel = d_q * d;
                    let kv_numel = d_kv * d;
                    let total_qkv = d_qkv * d;

                    let q_q4 = slice_q4_block_bytes(raw, total_qkv, gs, 0, q_numel)?;
                    let mut q_vals = dequantize_q4_host(&q_q4, q_numel, gs)?;
                    if opts.permute_rope_for_hf {
                        q_vals = permute_rope_interleaved_to_hf(
                            &q_vals,
                            cfg.n_heads,
                            cfg.head_dim,
                            d,
                        )?;
                    }
                    let q_payload = encode_f32_for_safetensors(&q_vals, weight_dt)?;
                    write_tensor(
                        &mut writer,
                        &format!("model.layers.{i}.self_attn.q_proj.weight"),
                        &q_payload,
                    )?;

                    let k_q4 = slice_q4_block_bytes(raw, total_qkv, gs, q_numel, kv_numel)?;
                    let mut k_vals = dequantize_q4_host(&k_q4, kv_numel, gs)?;
                    if opts.permute_rope_for_hf {
                        k_vals = permute_rope_interleaved_to_hf(
                            &k_vals,
                            cfg.n_kv_heads,
                            cfg.head_dim,
                            d,
                        )?;
                    }
                    let k_payload = encode_f32_for_safetensors(&k_vals, weight_dt)?;
                    write_tensor(
                        &mut writer,
                        &format!("model.layers.{i}.self_attn.k_proj.weight"),
                        &k_payload,
                    )?;

                    let v_q4 =
                        slice_q4_block_bytes(raw, total_qkv, gs, q_numel + kv_numel, kv_numel)?;
                    let v_vals = dequantize_q4_host(&v_q4, kv_numel, gs)?;
                    let v_payload = encode_f32_for_safetensors(&v_vals, weight_dt)?;
                    write_tensor(
                        &mut writer,
                        &format!("model.layers.{i}.self_attn.v_proj.weight"),
                        &v_payload,
                    )?;
                }

                // Optional Qwen3 q_norm / k_norm
                if cfg.qk_norm {
                    for (local_field, hf_field) in [
                        ("q_norm", "self_attn.q_norm.weight"),
                        ("k_norm", "self_attn.k_norm.weight"),
                    ] {
                        let name = format!("layers.{i}.{local_field}");
                        let desc = self.weight_descriptor(&name).unwrap();
                        let raw = &mut gpu_buf[..desc.byte_size];
                        self.download_weight_into(&name, raw, stream)?;
                        let mut vals = f32_slice_from_le_bytes(raw)?;
                        if opts.permute_rope_for_hf {
                            vals = permute_rope_interleaved_to_hf(&vals, 1, cfg.head_dim, 1)?;
                        }
                        let payload = encode_f32_for_safetensors(&vals, norm_dt)?;
                        write_tensor(
                            &mut writer,
                            &format!("model.layers.{i}.{hf_field}"),
                            &payload,
                        )?;
                    }
                }

                // o_proj
                {
                    let name = format!("layers.{i}.w_o");
                    let desc = self.weight_descriptor(&name).unwrap();
                    let raw = &mut gpu_buf[..desc.byte_size];
                    self.download_weight_into(&name, raw, stream)?;
                    let vals = dequantize_q4_host(raw, d * d_q, gs)?;
                    let payload = encode_f32_for_safetensors(&vals, weight_dt)?;
                    write_tensor(
                        &mut writer,
                        &format!("model.layers.{i}.self_attn.o_proj.weight"),
                        &payload,
                    )?;
                }

                // post_attention_layernorm
                {
                    let name = format!("layers.{i}.gamma2");
                    let desc = self.weight_descriptor(&name).unwrap();
                    let raw = &mut gpu_buf[..desc.byte_size];
                    self.download_weight_into(&name, raw, stream)?;
                    let payload = match norm_dt {
                        SafetensorsDType::F32 => raw.to_vec(),
                        SafetensorsDType::F16 => {
                            let vals = f32_slice_from_le_bytes(raw)?;
                            f32_slice_to_f16_le_bytes(&vals)?
                        }
                        SafetensorsDType::BF16 => {
                            let vals = f32_slice_from_le_bytes(raw)?;
                            f32_slice_to_bf16_le_bytes(&vals)?
                        }
                    };
                    write_tensor(
                        &mut writer,
                        &format!("model.layers.{i}.post_attention_layernorm.weight"),
                        &payload,
                    )?;
                }

                // Fused w_gate_up -> gate_proj, up_proj
                {
                    let name = format!("layers.{i}.w_gate_up");
                    let desc = self.weight_descriptor(&name).unwrap();
                    let raw = &mut gpu_buf[..desc.byte_size];
                    self.download_weight_into(&name, raw, stream)?;

                    let part_numel = f * d;
                    let total_gu = 2 * part_numel;

                    let gate_q4 = slice_q4_block_bytes(raw, total_gu, gs, 0, part_numel)?;
                    let gate_vals = dequantize_q4_host(&gate_q4, part_numel, gs)?;
                    let gate_payload = encode_f32_for_safetensors(&gate_vals, weight_dt)?;
                    write_tensor(
                        &mut writer,
                        &format!("model.layers.{i}.mlp.gate_proj.weight"),
                        &gate_payload,
                    )?;

                    let up_q4 = slice_q4_block_bytes(raw, total_gu, gs, part_numel, part_numel)?;
                    let up_vals = dequantize_q4_host(&up_q4, part_numel, gs)?;
                    let up_payload = encode_f32_for_safetensors(&up_vals, weight_dt)?;
                    write_tensor(
                        &mut writer,
                        &format!("model.layers.{i}.mlp.up_proj.weight"),
                        &up_payload,
                    )?;
                }

                // down_proj
                {
                    let name = format!("layers.{i}.w_down");
                    let desc = self.weight_descriptor(&name).unwrap();
                    let raw = &mut gpu_buf[..desc.byte_size];
                    self.download_weight_into(&name, raw, stream)?;
                    let vals = dequantize_q4_host(raw, d * f, gs)?;
                    let payload = encode_f32_for_safetensors(&vals, weight_dt)?;
                    write_tensor(
                        &mut writer,
                        &format!("model.layers.{i}.mlp.down_proj.weight"),
                        &payload,
                    )?;
                }
            }

            // model.norm.weight
            {
                let desc = self.weight_descriptor("gamma_final").unwrap();
                let raw = &mut gpu_buf[..desc.byte_size];
                self.download_weight_into("gamma_final", raw, stream)?;
                let payload = match norm_dt {
                    SafetensorsDType::F32 => raw.to_vec(),
                    SafetensorsDType::F16 | SafetensorsDType::BF16 => {
                        let vals = f32_slice_from_le_bytes(raw)?;
                        encode_f32_for_safetensors(&vals, norm_dt)?
                    }
                };
                write_tensor(&mut writer, "model.norm.weight", &payload)?;
            }

            // lm_head.weight (omitted when tie_embeddings == true per HF tie_word_embeddings convention)
            if !cfg.tie_embeddings {
                let desc = self.weight_descriptor("w_lm").unwrap();
                let raw = &mut gpu_buf[..desc.byte_size];
                self.download_weight_into("w_lm", raw, stream)?;
                let vals = dequantize_q4_host(raw, v * d, gs)?;
                let payload = encode_f32_for_safetensors(&vals, weight_dt)?;
                write_tensor(&mut writer, "lm_head.weight", &payload)?;
            }

            debug_assert_eq!(written_data, cursor);
            writer.flush()?;
            let file = writer.into_inner().map_err(|e| e.into_error())?;
            file.sync_all()?;
            Ok(data_start + written_data)
        })();

        match write_result {
            Ok(file_size) => {
                if let Err(e) = fs::rename(&tmp_path, target_path) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(CodegenError::Io(e));
                }
                Ok(SafetensorsHeader {
                    header_len,
                    data_start,
                    file_size,
                    metadata,
                    tensors,
                })
            }
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                Err(err)
            }
        }
    }

    /// Validates and imports HuggingFace `LlamaForCausalLM` Safetensors weights (`F32` or `F16`)
    /// into this engine, optionally inverse-permuting `q_proj`/`k_proj` rows from half-split to
    /// interleaved RoPE, fusing `q/k/v -> w_qkv` and `gate/up -> w_gate_up`, quantizing linear
    /// projections to canonical `Q4Block`, and zeroing optimizer states (and persistent grads if
    /// present).
    ///
    /// **Atomicity guarantee:** JSON header, offsets, bounds, non-overlap, required tensor names,
    /// exact shapes, supported dtypes, and every required tensor's payload finiteness are verified
    /// completely **before** mutating any live GPU VRAM.
    pub fn import_safetensors(
        &mut self,
        path: impl AsRef<Path>,
        permute_rope_from_hf: bool,
        stream: &GpuStream,
    ) -> Result<SafetensorsHeader> {
        let mut file = File::open(path.as_ref())?;
        let file_len = file.metadata()?.len();
        let header = read_safetensors_header_from_file(&mut file, file_len)?;

        let cfg = self.config();
        let expected = expected_hf_llama_tensors(&cfg);

        // 1. Validate all required tensors exist with exact shapes and supported dtypes
        for exp in &expected {
            let info = header.tensors.get(&exp.name).ok_or_else(|| {
                CodegenError::Export(format!(
                    "Safetensors file missing required tensor '{}'",
                    exp.name
                ))
            })?;
            let _ = info.supported_dtype()?;
            if info.shape != exp.shape {
                return Err(CodegenError::Export(format!(
                    "Safetensors tensor '{}' shape mismatch: file has {:?}, engine expects {:?}",
                    exp.name, info.shape, exp.shape
                )));
            }
        }

        // 2. Pre-validate all required payloads BEFORE mutating live GPU VRAM
        for exp in &expected {
            let info = &header.tensors[&exp.name];
            validate_safetensors_tensor_payload(&mut file, &header, info)?;
        }

        // 3. Streaming upload pass
        let d = cfg.d_model;
        let d_q = cfg.d_q();
        let d_kv = cfg.d_kv();
        let f = cfg.d_ffn;
        let gs = cfg.q4_group_size;

        // model.embed_tokens.weight -> w_lm (tied Q4Block), w_emb (Q4Block when q4_embeddings), or w_emb (F32)
        {
            let emb = read_safetensors_tensor_f32(&mut file, &header, "model.embed_tokens.weight")?;
            if cfg.tie_embeddings {
                let emb_q4 = quantize_q4_host(&emb, gs)?;
                self.upload_weight_bytes("w_lm", &emb_q4, stream)?;
            } else if cfg.q4_embeddings {
                let emb_q4 = quantize_q4_host(&emb, gs)?;
                self.upload_weight_bytes("w_emb", &emb_q4, stream)?;
            } else {
                self.upload_weight_bytes("w_emb", &f32_slice_to_le_bytes(&emb), stream)?;
            }
        }

        // Per-layer weights
        for i in 0..cfg.n_layers {
            // input_layernorm -> gamma1 (F32)
            {
                let g1 = read_safetensors_tensor_f32(
                    &mut file,
                    &header,
                    &format!("model.layers.{i}.input_layernorm.weight"),
                )?;
                self.upload_weight_bytes(
                    &format!("layers.{i}.gamma1"),
                    &f32_slice_to_le_bytes(&g1),
                    stream,
                )?;
            }

            // q_proj + k_proj + v_proj -> fused w_qkv (Q4Block)
            {
                let mut q = read_safetensors_tensor_f32(
                    &mut file,
                    &header,
                    &format!("model.layers.{i}.self_attn.q_proj.weight"),
                )?;
                if permute_rope_from_hf {
                    q = permute_rope_hf_to_interleaved(&q, cfg.n_heads, cfg.head_dim, d)?;
                }
                let mut k = read_safetensors_tensor_f32(
                    &mut file,
                    &header,
                    &format!("model.layers.{i}.self_attn.k_proj.weight"),
                )?;
                if permute_rope_from_hf {
                    k = permute_rope_hf_to_interleaved(&k, cfg.n_kv_heads, cfg.head_dim, d)?;
                }
                let v = read_safetensors_tensor_f32(
                    &mut file,
                    &header,
                    &format!("model.layers.{i}.self_attn.v_proj.weight"),
                )?;

                let mut fused_f32 = Vec::with_capacity((d_q + 2 * d_kv) * d);
                fused_f32.extend_from_slice(&q);
                fused_f32.extend_from_slice(&k);
                fused_f32.extend_from_slice(&v);
                let qkv_q4 = quantize_q4_host(&fused_f32, gs)?;
                self.upload_weight_bytes(&format!("layers.{i}.w_qkv"), &qkv_q4, stream)?;
            }

            if cfg.qk_norm {
                for (local_field, hf_field) in [
                    ("q_norm", "self_attn.q_norm.weight"),
                    ("k_norm", "self_attn.k_norm.weight"),
                ] {
                    let mut vals = read_safetensors_tensor_f32(
                        &mut file,
                        &header,
                        &format!("model.layers.{i}.{hf_field}"),
                    )?;
                    if permute_rope_from_hf {
                        vals = permute_rope_hf_to_interleaved(&vals, 1, cfg.head_dim, 1)?;
                    }
                    self.upload_weight_bytes(
                        &format!("layers.{i}.{local_field}"),
                        &f32_slice_to_le_bytes(&vals),
                        stream,
                    )?;
                }
            }

            // o_proj -> w_o (Q4Block)
            {
                let wo = read_safetensors_tensor_f32(
                    &mut file,
                    &header,
                    &format!("model.layers.{i}.self_attn.o_proj.weight"),
                )?;
                let wo_q4 = quantize_q4_host(&wo, gs)?;
                self.upload_weight_bytes(&format!("layers.{i}.w_o"), &wo_q4, stream)?;
            }

            // post_attention_layernorm -> gamma2 (F32)
            {
                let g2 = read_safetensors_tensor_f32(
                    &mut file,
                    &header,
                    &format!("model.layers.{i}.post_attention_layernorm.weight"),
                )?;
                self.upload_weight_bytes(
                    &format!("layers.{i}.gamma2"),
                    &f32_slice_to_le_bytes(&g2),
                    stream,
                )?;
            }

            // gate_proj + up_proj -> fused w_gate_up (Q4Block)
            {
                let gate = read_safetensors_tensor_f32(
                    &mut file,
                    &header,
                    &format!("model.layers.{i}.mlp.gate_proj.weight"),
                )?;
                let up = read_safetensors_tensor_f32(
                    &mut file,
                    &header,
                    &format!("model.layers.{i}.mlp.up_proj.weight"),
                )?;
                let mut fused_f32 = Vec::with_capacity(2 * f * d);
                fused_f32.extend_from_slice(&gate);
                fused_f32.extend_from_slice(&up);
                let gu_q4 = quantize_q4_host(&fused_f32, gs)?;
                self.upload_weight_bytes(&format!("layers.{i}.w_gate_up"), &gu_q4, stream)?;
            }

            // down_proj -> w_down (Q4Block)
            {
                let wd = read_safetensors_tensor_f32(
                    &mut file,
                    &header,
                    &format!("model.layers.{i}.mlp.down_proj.weight"),
                )?;
                let wd_q4 = quantize_q4_host(&wd, gs)?;
                self.upload_weight_bytes(&format!("layers.{i}.w_down"), &wd_q4, stream)?;
            }
        }

        // model.norm.weight -> gamma_final (F32)
        {
            let gf = read_safetensors_tensor_f32(&mut file, &header, "model.norm.weight")?;
            self.upload_weight_bytes("gamma_final", &f32_slice_to_le_bytes(&gf), stream)?;
        }

        // lm_head.weight -> w_lm (Q4Block; skipped when tie_embeddings == true)
        if !cfg.tie_embeddings {
            let wlm = read_safetensors_tensor_f32(&mut file, &header, "lm_head.weight")?;
            let wlm_q4 = quantize_q4_host(&wlm, gs)?;
            self.upload_weight_bytes("w_lm", &wlm_q4, stream)?;
        }

        // Zero optimizer state (and persistent grads if present)
        self.zero_optimizer_states(stream)?;
        if self.has_persistent_grads() {
            self.zero_grads(stream)?;
        }

        Ok(header)
    }

    /// Imports HuggingFace Safetensors weights (`F32`, `F16`, or `BF16`) from a model directory
    /// containing either a single `model.safetensors` file or a sharded
    /// `model.safetensors.index.json` + shard files, streaming tensor-by-tensor with low host RAM.
    ///
    /// Returns the total number of imported HuggingFace tensors.
    pub fn import_safetensors_dir(
        &mut self,
        dir: impl AsRef<Path>,
        permute_rope_from_hf: bool,
        stream: &GpuStream,
    ) -> Result<usize> {
        let dir = dir.as_ref();
        let single_path = dir.join("model.safetensors");
        if single_path.is_file() {
            let hdr = self.import_safetensors(&single_path, permute_rope_from_hf, stream)?;
            return Ok(hdr.tensors.len());
        }
        let index_path = dir.join("model.safetensors.index.json");
        if !index_path.is_file() {
            return Err(CodegenError::Export(format!(
                "directory '{}' contains neither model.safetensors nor model.safetensors.index.json",
                dir.display()
            )));
        }
        let index_bytes = fs::read(&index_path)?;
        let weight_map = parse_safetensors_index_weight_map(&index_bytes)?;

        let cfg = self.config();
        let expected = expected_hf_llama_tensors(&cfg);

        // Open and parse headers for every referenced shard once.
        let mut shard_files: BTreeMap<String, (File, SafetensorsHeader)> = BTreeMap::new();
        for exp in &expected {
            let shard_rel = weight_map.get(&exp.name).ok_or_else(|| {
                CodegenError::Export(format!(
                    "model.safetensors.index.json weight_map missing required tensor '{}'",
                    exp.name
                ))
            })?;
            if !shard_files.contains_key(shard_rel) {
                let shard_path = dir.join(shard_rel);
                let mut f = File::open(&shard_path)?;
                let flen = f.metadata()?.len();
                let hdr = read_safetensors_header_from_file(&mut f, flen)?;
                shard_files.insert(shard_rel.clone(), (f, hdr));
            }
            let (_, hdr) = &shard_files[shard_rel];
            let info = hdr.tensors.get(&exp.name).ok_or_else(|| {
                CodegenError::Export(format!(
                    "shard '{shard_rel}' missing tensor '{}' declared in index",
                    exp.name
                ))
            })?;
            let _ = info.supported_dtype()?;
            if info.shape != exp.shape {
                return Err(CodegenError::Export(format!(
                    "Safetensors tensor '{}' shape mismatch: shard has {:?}, engine expects {:?}",
                    exp.name, info.shape, exp.shape
                )));
            }
        }

        // Pre-validate payload finiteness across all required tensors BEFORE mutating GPU VRAM.
        for exp in &expected {
            let shard_rel = &weight_map[&exp.name];
            let (f, hdr) = shard_files.get_mut(shard_rel).unwrap();
            let info = hdr.tensors[&exp.name].clone();
            validate_safetensors_tensor_payload(f, hdr, &info)?;
        }

        let mut read_tensor = |name: &str| -> Result<Vec<f32>> {
            let shard_rel = weight_map.get(name).ok_or_else(|| {
                CodegenError::Export(format!("weight_map missing tensor '{name}'"))
            })?;
            let (f, hdr) = shard_files.get_mut(shard_rel).unwrap();
            read_safetensors_tensor_f32(f, hdr, name)
        };

        let d = cfg.d_model;
        let d_q = cfg.d_q();
        let d_kv = cfg.d_kv();
        let f_dim = cfg.d_ffn;
        let gs = cfg.q4_group_size;

        // model.embed_tokens.weight
        {
            let emb = read_tensor("model.embed_tokens.weight")?;
            if cfg.tie_embeddings {
                let emb_q4 = quantize_q4_host(&emb, gs)?;
                self.upload_weight_bytes("w_lm", &emb_q4, stream)?;
            } else if cfg.q4_embeddings {
                let emb_q4 = quantize_q4_host(&emb, gs)?;
                self.upload_weight_bytes("w_emb", &emb_q4, stream)?;
            } else {
                self.upload_weight_bytes("w_emb", &f32_slice_to_le_bytes(&emb), stream)?;
            }
        }

        for i in 0..cfg.n_layers {
            {
                let g1 = read_tensor(&format!("model.layers.{i}.input_layernorm.weight"))?;
                self.upload_weight_bytes(
                    &format!("layers.{i}.gamma1"),
                    &f32_slice_to_le_bytes(&g1),
                    stream,
                )?;
            }
            {
                let mut q = read_tensor(&format!("model.layers.{i}.self_attn.q_proj.weight"))?;
                if permute_rope_from_hf {
                    q = permute_rope_hf_to_interleaved(&q, cfg.n_heads, cfg.head_dim, d)?;
                }
                let mut k = read_tensor(&format!("model.layers.{i}.self_attn.k_proj.weight"))?;
                if permute_rope_from_hf {
                    k = permute_rope_hf_to_interleaved(&k, cfg.n_kv_heads, cfg.head_dim, d)?;
                }
                let v = read_tensor(&format!("model.layers.{i}.self_attn.v_proj.weight"))?;
                let mut fused_f32 = Vec::with_capacity((d_q + 2 * d_kv) * d);
                fused_f32.extend_from_slice(&q);
                fused_f32.extend_from_slice(&k);
                fused_f32.extend_from_slice(&v);
                let qkv_q4 = quantize_q4_host(&fused_f32, gs)?;
                self.upload_weight_bytes(&format!("layers.{i}.w_qkv"), &qkv_q4, stream)?;
            }
            if cfg.qk_norm {
                for (local_field, hf_field) in [
                    ("q_norm", "self_attn.q_norm.weight"),
                    ("k_norm", "self_attn.k_norm.weight"),
                ] {
                    let mut vals = read_tensor(&format!("model.layers.{i}.{hf_field}"))?;
                    if permute_rope_from_hf {
                        vals = permute_rope_hf_to_interleaved(&vals, 1, cfg.head_dim, 1)?;
                    }
                    self.upload_weight_bytes(
                        &format!("layers.{i}.{local_field}"),
                        &f32_slice_to_le_bytes(&vals),
                        stream,
                    )?;
                }
            }
            {
                let wo = read_tensor(&format!("model.layers.{i}.self_attn.o_proj.weight"))?;
                let wo_q4 = quantize_q4_host(&wo, gs)?;
                self.upload_weight_bytes(&format!("layers.{i}.w_o"), &wo_q4, stream)?;
            }
            {
                let g2 =
                    read_tensor(&format!("model.layers.{i}.post_attention_layernorm.weight"))?;
                self.upload_weight_bytes(
                    &format!("layers.{i}.gamma2"),
                    &f32_slice_to_le_bytes(&g2),
                    stream,
                )?;
            }
            {
                let gate = read_tensor(&format!("model.layers.{i}.mlp.gate_proj.weight"))?;
                let up = read_tensor(&format!("model.layers.{i}.mlp.up_proj.weight"))?;
                let mut fused_f32 = Vec::with_capacity(2 * f_dim * d);
                fused_f32.extend_from_slice(&gate);
                fused_f32.extend_from_slice(&up);
                let gu_q4 = quantize_q4_host(&fused_f32, gs)?;
                self.upload_weight_bytes(&format!("layers.{i}.w_gate_up"), &gu_q4, stream)?;
            }
            {
                let wd = read_tensor(&format!("model.layers.{i}.mlp.down_proj.weight"))?;
                let wd_q4 = quantize_q4_host(&wd, gs)?;
                self.upload_weight_bytes(&format!("layers.{i}.w_down"), &wd_q4, stream)?;
            }
        }

        {
            let gf = read_tensor("model.norm.weight")?;
            self.upload_weight_bytes("gamma_final", &f32_slice_to_le_bytes(&gf), stream)?;
        }
        if !cfg.tie_embeddings {
            let wlm = read_tensor("lm_head.weight")?;
            let wlm_q4 = quantize_q4_host(&wlm, gs)?;
            self.upload_weight_bytes("w_lm", &wlm_q4, stream)?;
        }

        self.zero_optimizer_states(stream)?;
        if self.has_persistent_grads() {
            self.zero_grads(stream)?;
        }

        Ok(expected.len())
    }
}
