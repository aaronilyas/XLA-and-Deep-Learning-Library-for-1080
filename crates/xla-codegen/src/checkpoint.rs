//! Native versioned binary checkpointing, training-state resume, and zero-overhead weight I/O
//! for [`Transformer4BitEngine`].
//!
//! # Design & Zero-Regression Guarantees
//! - **Zero VRAM overhead:** All staging buffers are ephemeral host-side RAM sized to a single
//!   largest tensor (`O(max_single_tensor_bytes)`), streamed tensor-by-tensor through the
//!   existing [`xla_runtime::ThreeRegionArena`] with zero device allocations.
//! - **Zero training-loop overhead:** No state, branches, or syncs are added to forward,
//!   backward, or optimizer execution paths.
//! - **Atomic writes & atomic GPU loads:** Saves write to a sibling temporary file, flush and
//!   `sync_all`, and atomically rename into place. Loads validate the preamble, header CRC32,
//!   architectural compatibility, tensor table completeness, per-tensor payload CRC32s, and
//!   planar `Q4Block` scale invariants **before** modifying a single byte of live GPU VRAM.
//! - **Cross-execution-config resume:** Tensors are addressed by canonical logical name and
//!   [`TransformerTensorRole`] rather than raw Region 1 offsets, allowing seamless resume across
//!   different `batch_size`, `seq_len`, `num_slots`, `lm_head_chunk_tokens`, `RematPolicy`,
//!   `streaming_optimizer`, `f16_gate_up`, `f16_residual`, and target GPU architectures
//!   (`Sm61` <-> `Sm52`).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use xla_ir::{q4_layout, DType};
use xla_runtime::{BufferSlice, GpuStream};

use crate::error::{CodegenError, Result};
use crate::optimizer::{AdamWParams, OptimizerKind};
use crate::optimizer_adafactor::{adafactor_1d_state_bytes, adafactor_2d_layout};
use crate::optimizer_quant::{quant4_layout, quant8_layout};
use crate::transformer::{
    validate_q4_bytes, ParamBuffers, Transformer4BitConfig, Transformer4BitEngine,
};

/// 8-byte file magic identifying an XLA-for-1080 native binary Transformer checkpoint.
pub const CHECKPOINT_MAGIC: [u8; 8] = *b"XLA1080C";

/// Legacy binary checkpoint format version 1 (fully supported by all readers).
pub const CHECKPOINT_VERSION_V1: u32 = 1;

/// Current binary checkpoint format version.
pub const CHECKPOINT_VERSION: u32 = 2;

/// Byte alignment of tensor payloads within a checkpoint file (preserves 16-byte Q4 scale
/// alignment and 64-byte cache-line alignment).
pub const CHECKPOINT_DATA_ALIGN: u64 = 64;

const PREAMBLE_BYTES: usize = 32;
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

const FLAG_INCLUDE_OPTIMIZER: u32 = 1 << 0;
const FLAG_INCLUDE_GRADS: u32 = 1 << 1;
const FLAG_HAS_LAST_LOSS: u32 = 1 << 2;
const FLAG_HAS_ADAMW_PARAMS: u32 = 1 << 3;
const KNOWN_FLAGS_MASK: u32 =
    FLAG_INCLUDE_OPTIMIZER | FLAG_INCLUDE_GRADS | FLAG_HAS_LAST_LOSS | FLAG_HAS_ADAMW_PARAMS;

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// Pure-Rust IEEE 802.3 CRC32 (zero external dependencies)
// ============================================================================

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = make_crc32_table();

/// Computes the standard IEEE 802.3 CRC32 checksum of `bytes`.
#[inline]
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = CRC32_TABLE[idx] ^ (crc >> 8);
    }
    !crc
}

// ============================================================================
// Atomic File Write Utility
// ============================================================================

pub(crate) fn atomic_temp_path(target: &Path) -> PathBuf {
    let pid = std::process::id();
    let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "checkpoint".to_string());
    let tmp_name = format!(".{file_name}.tmp.{pid}.{seq}");
    match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

pub(crate) fn align_up_u64(val: u64, align: u64) -> Result<u64> {
    debug_assert!(align > 0 && align.is_power_of_two());
    let mask = align - 1;
    val.checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| CodegenError::Checkpoint("checkpoint file offset overflow".into()))
}

// ============================================================================
// Public Tensor Descriptors & Checkpoint Metadata Types
// ============================================================================

/// Logical role of a persistent tensor inside [`Transformer4BitEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransformerTensorRole {
    /// Model parameter weight (`F32` or canonical planar `Q4Block`).
    Weight,
    /// Persistent FP32 weight gradient accumulator (present only when `streaming_optimizer == false`).
    Grad,
    /// Persistent FP32 AdamW first moment (`m`).
    AdamM,
    /// Persistent FP32 AdamW second moment (`v`).
    AdamV,
    /// Blockwise 8-bit quantized AdamW first moment (`m`, `I8` planar byte layout).
    Quant8M,
    /// Blockwise 8-bit quantized AdamW second moment (`v`, `I8` planar byte layout).
    Quant8V,
    /// Blockwise 4-bit quantized AdamW first moment (`m`, `I8` planar byte layout).
    Quant4M,
    /// Blockwise 4-bit quantized AdamW second moment (`v`, `I8` planar byte layout).
    Quant4V,
    /// Factored 2D Adafactor row second moment (`v_r`, `F32` `[rows]`).
    AdafactorVr,
    /// Factored 2D Adafactor column second moment (`v_c`, `F32` `[cols]`).
    AdafactorVc,
    /// Unfactored 1D Adafactor second moment (`v`, `F32` `[numel]`).
    AdafactorV,
}

impl TransformerTensorRole {
    #[inline]
    const fn to_tag(self) -> u8 {
        match self {
            TransformerTensorRole::Weight => 0,
            TransformerTensorRole::Grad => 1,
            TransformerTensorRole::AdamM => 2,
            TransformerTensorRole::AdamV => 3,
            TransformerTensorRole::Quant8M => 4,
            TransformerTensorRole::Quant8V => 5,
            TransformerTensorRole::Quant4M => 6,
            TransformerTensorRole::Quant4V => 7,
            TransformerTensorRole::AdafactorVr => 8,
            TransformerTensorRole::AdafactorVc => 9,
            TransformerTensorRole::AdafactorV => 10,
        }
    }

    fn from_tag(tag: u8) -> Result<Self> {
        match tag {
            0 => Ok(TransformerTensorRole::Weight),
            1 => Ok(TransformerTensorRole::Grad),
            2 => Ok(TransformerTensorRole::AdamM),
            3 => Ok(TransformerTensorRole::AdamV),
            4 => Ok(TransformerTensorRole::Quant8M),
            5 => Ok(TransformerTensorRole::Quant8V),
            6 => Ok(TransformerTensorRole::Quant4M),
            7 => Ok(TransformerTensorRole::Quant4V),
            8 => Ok(TransformerTensorRole::AdafactorVr),
            9 => Ok(TransformerTensorRole::AdafactorVc),
            10 => Ok(TransformerTensorRole::AdafactorV),
            other => Err(CodegenError::Checkpoint(format!(
                "unknown tensor role tag {other}"
            ))),
        }
    }
}

/// Returns `true` when optimizer state serialized under `ckpt_kind` can be loaded directly into
/// an engine configured with `engine_kind`.
///
/// Supports seamless cross-placement resume between in-VRAM and CPU-offloaded 8-bit/4-bit AdamW
/// (`AdamW8Bit <-> AdamW8BitCpuOffload` and `AdamW4Bit <-> AdamW4BitCpuOffload`).
#[inline]
pub const fn optimizer_state_compatible(
    ckpt_kind: OptimizerKind,
    engine_kind: OptimizerKind,
) -> bool {
    matches!(
        (ckpt_kind, engine_kind),
        (OptimizerKind::AdamWFp32, OptimizerKind::AdamWFp32)
            | (OptimizerKind::Adafactor, OptimizerKind::Adafactor)
            | (
                OptimizerKind::AdamW8Bit | OptimizerKind::AdamW8BitCpuOffload,
                OptimizerKind::AdamW8Bit | OptimizerKind::AdamW8BitCpuOffload,
            )
            | (
                OptimizerKind::AdamW4Bit | OptimizerKind::AdamW4BitCpuOffload,
                OptimizerKind::AdamW4Bit | OptimizerKind::AdamW4BitCpuOffload,
            )
    )
}

/// Canonical metadata descriptor for a logical tensor in [`Transformer4BitEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransformerTensorDesc {
    /// Canonical logical tensor name (e.g. `"w_emb"`, `"layers.0.w_qkv"`, `"gamma_final"`, `"w_lm"`).
    pub name: String,
    /// Logical tensor role (`Weight`, `Grad`, `AdamM`, or `AdamV`).
    pub role: TransformerTensorRole,
    /// Logical row-major tensor shape.
    pub shape: Vec<usize>,
    /// Storage data type (`DType::F32` or `DType::Q4Block { group_size }`).
    pub dtype: DType,
    /// Total logical scalar elements (`shape.iter().product()`).
    pub numel: usize,
    /// Exact raw storage size in bytes on host and device.
    pub byte_size: usize,
}

/// Checkpoint serialization mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointMode {
    /// Saves all model weights (`F32` + planar `Q4Block`), FP32 AdamW `m`/`v` moments,
    /// training metadata, and optional FP32 gradients (when requested via `meta.include_grads`).
    FullTraining,
    /// Saves only model weights and architectural metadata (omits optimizer moments & gradients).
    WeightsOnly,
}

/// Execution-independent architectural configuration persisted in a checkpoint header.
///
/// Runtime execution settings (`batch_size`, `seq_len`, `num_slots`, `lm_head_chunk_tokens`,
/// `RematPolicy`, `streaming_optimizer`, `f16_gate_up`, `f16_residual`, `arch`) are intentionally
/// excluded so checkpoints can be resumed across any compatible execution configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CheckpointArchConfig {
    pub vocab_size: usize,
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_ffn: usize,
    pub q4_group_size: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub q4_embeddings: bool,
    pub tie_embeddings: bool,
    pub optimizer_kind: OptimizerKind,
    /// Optional NoPE layer interval (e.g., `Some(4)` for SmolLM3 where layers `3,7,11,...`
    /// skip RoPE). Stored in the v2 header's 4th extension byte (`0 => None`).
    pub no_rope_layer_interval: Option<usize>,
}

impl CheckpointArchConfig {
    /// Extracts the architectural fields from a [`Transformer4BitConfig`].
    #[inline]
    pub const fn from_engine_config(cfg: &Transformer4BitConfig) -> Self {
        Self {
            vocab_size: cfg.vocab_size,
            n_layers: cfg.n_layers,
            d_model: cfg.d_model,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            d_ffn: cfg.d_ffn,
            q4_group_size: cfg.q4_group_size,
            rope_theta: cfg.rope_theta,
            rms_eps: cfg.rms_eps,
            q4_embeddings: cfg.q4_embeddings,
            tie_embeddings: cfg.tie_embeddings,
            optimizer_kind: cfg.optimizer_kind,
            no_rope_layer_interval: cfg.no_rope_layer_interval,
        }
    }

    /// Validates that `self` matches the architectural fields of `cfg`.
    ///
    /// Intentionally does not reject differing `optimizer_kind` so weights-only loads and
    /// cross-placement optimizer resumes (`AdamW8Bit <-> AdamW8BitCpuOffload`,
    /// `AdamW4Bit <-> AdamW4BitCpuOffload`) remain permitted; optimizer compatibility is enforced
    /// separately when `load_optimizer_state == true`.
    pub fn validate_compatible(&self, cfg: &Transformer4BitConfig) -> Result<()> {
        let mut mismatches = Vec::new();
        if self.vocab_size != cfg.vocab_size {
            mismatches.push(format!(
                "vocab_size (checkpoint={}, engine={})",
                self.vocab_size, cfg.vocab_size
            ));
        }
        if self.n_layers != cfg.n_layers {
            mismatches.push(format!(
                "n_layers (checkpoint={}, engine={})",
                self.n_layers, cfg.n_layers
            ));
        }
        if self.d_model != cfg.d_model {
            mismatches.push(format!(
                "d_model (checkpoint={}, engine={})",
                self.d_model, cfg.d_model
            ));
        }
        if self.n_heads != cfg.n_heads {
            mismatches.push(format!(
                "n_heads (checkpoint={}, engine={})",
                self.n_heads, cfg.n_heads
            ));
        }
        if self.n_kv_heads != cfg.n_kv_heads {
            mismatches.push(format!(
                "n_kv_heads (checkpoint={}, engine={})",
                self.n_kv_heads, cfg.n_kv_heads
            ));
        }
        if self.head_dim != cfg.head_dim {
            mismatches.push(format!(
                "head_dim (checkpoint={}, engine={})",
                self.head_dim, cfg.head_dim
            ));
        }
        if self.d_ffn != cfg.d_ffn {
            mismatches.push(format!(
                "d_ffn (checkpoint={}, engine={})",
                self.d_ffn, cfg.d_ffn
            ));
        }
        if self.q4_group_size != cfg.q4_group_size {
            mismatches.push(format!(
                "q4_group_size (checkpoint={}, engine={})",
                self.q4_group_size, cfg.q4_group_size
            ));
        }
        if self.rope_theta.to_bits() != cfg.rope_theta.to_bits() {
            mismatches.push(format!(
                "rope_theta (checkpoint={}, engine={})",
                self.rope_theta, cfg.rope_theta
            ));
        }
        if self.rms_eps.to_bits() != cfg.rms_eps.to_bits() {
            mismatches.push(format!(
                "rms_eps (checkpoint={}, engine={})",
                self.rms_eps, cfg.rms_eps
            ));
        }
        if self.q4_embeddings != cfg.q4_embeddings {
            mismatches.push(format!(
                "q4_embeddings (checkpoint={}, engine={})",
                self.q4_embeddings, cfg.q4_embeddings
            ));
        }
        if self.tie_embeddings != cfg.tie_embeddings {
            mismatches.push(format!(
                "tie_embeddings (checkpoint={}, engine={})",
                self.tie_embeddings, cfg.tie_embeddings
            ));
        }
        if self.no_rope_layer_interval != cfg.no_rope_layer_interval {
            mismatches.push(format!(
                "no_rope_layer_interval (checkpoint={:?}, engine={:?})",
                self.no_rope_layer_interval, cfg.no_rope_layer_interval
            ));
        }
        if !mismatches.is_empty() {
            return Err(CodegenError::Checkpoint(format!(
                "checkpoint architectural mismatch: {}",
                mismatches.join(", ")
            )));
        }
        Ok(())
    }
}

/// Training-state metadata persisted in a native checkpoint header.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainingCheckpointMeta {
    /// Completed training step index (e.g., `5` after steps `1..=5`; resume at `step + 1`).
    pub step: u32,
    /// Last or next stochastic-rounding PRNG seed tracked by the training loop.
    pub rng_seed: u32,
    /// Optional most recent training loss value.
    pub last_loss: Option<f32>,
    /// Optional snapshot of [`AdamWParams`] used when saving.
    pub adamw: Option<AdamWParams>,
    /// Whether AdamW `m` and `v` tensors are included in the checkpoint.
    pub include_optimizer_state: bool,
    /// Whether persistent FP32 gradient buffers are included in the checkpoint.
    pub include_grads: bool,
}

impl Default for TrainingCheckpointMeta {
    fn default() -> Self {
        Self {
            step: 0,
            rng_seed: 0,
            last_loss: None,
            adamw: None,
            include_optimizer_state: true,
            include_grads: false,
        }
    }
}

impl TrainingCheckpointMeta {
    /// Creates metadata for a full training checkpoint at `(step, rng_seed)`.
    #[inline]
    pub const fn new(step: u32, rng_seed: u32) -> Self {
        Self {
            step,
            rng_seed,
            last_loss: None,
            adamw: None,
            include_optimizer_state: true,
            include_grads: false,
        }
    }

    /// Creates metadata for a weights-only checkpoint.
    #[inline]
    pub const fn weights_only() -> Self {
        Self {
            step: 0,
            rng_seed: 0,
            last_loss: None,
            adamw: None,
            include_optimizer_state: false,
            include_grads: false,
        }
    }

    /// Attaches the most recent observed loss value.
    #[inline]
    pub const fn with_last_loss(mut self, loss: f32) -> Self {
        self.last_loss = Some(loss);
        self
    }

    /// Attaches an [`AdamWParams`] hyperparameter snapshot.
    #[inline]
    pub const fn with_adamw(mut self, params: AdamWParams) -> Self {
        self.adamw = Some(params);
        self
    }

    /// Requests saving persistent FP32 gradients (requires `streaming_optimizer == false`).
    #[inline]
    pub const fn with_include_grads(mut self, include: bool) -> Self {
        self.include_grads = include;
        self
    }
}

/// Entry in a checkpoint file's tensor directory table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointTensorEntry {
    pub name: String,
    pub role: TransformerTensorRole,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub crc32: u32,
}

/// Parsed, CRC32-verified header of a native checkpoint file.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointHeader {
    pub version: u32,
    pub flags: u32,
    pub arch: CheckpointArchConfig,
    pub meta: TrainingCheckpointMeta,
    pub tensors: Vec<CheckpointTensorEntry>,
}

impl CheckpointHeader {
    /// Returns [`CheckpointMode::FullTraining`] if optimizer state is included, else
    /// [`CheckpointMode::WeightsOnly`].
    #[inline]
    pub const fn mode(&self) -> CheckpointMode {
        if self.meta.include_optimizer_state {
            CheckpointMode::FullTraining
        } else {
            CheckpointMode::WeightsOnly
        }
    }
}

/// Options controlling how [`Transformer4BitEngine::load_checkpoint_with_options`] restores state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadCheckpointOptions {
    /// Load AdamW `m` and `v` tensors if present in the checkpoint.
    pub load_optimizer_state: bool,
    /// Load persistent FP32 gradient buffers if present in the checkpoint and supported by engine.
    pub load_grads: bool,
    /// Zero engine optimizer states (`m`, `v`) when optimizer state is not loaded.
    pub zero_optimizer_if_missing: bool,
    /// Zero engine persistent gradient buffers when gradients are not loaded.
    pub zero_grads_if_missing: bool,
}

impl Default for LoadCheckpointOptions {
    fn default() -> Self {
        Self {
            load_optimizer_state: true,
            load_grads: true,
            zero_optimizer_if_missing: true,
            zero_grads_if_missing: true,
        }
    }
}

impl LoadCheckpointOptions {
    /// Loads only weights and zeroes optimizer states (and persistent gradients if present).
    #[inline]
    pub const fn weights_only() -> Self {
        Self {
            load_optimizer_state: false,
            load_grads: false,
            zero_optimizer_if_missing: true,
            zero_grads_if_missing: true,
        }
    }

    /// Configures whether optimizer states are zeroed if not loaded from the checkpoint.
    #[inline]
    pub const fn with_zero_optimizer_if_missing(mut self, zero: bool) -> Self {
        self.zero_optimizer_if_missing = zero;
        self
    }

    /// Configures whether persistent gradients are zeroed if not loaded from the checkpoint.
    #[inline]
    pub const fn with_zero_grads_if_missing(mut self, zero: bool) -> Self {
        self.zero_grads_if_missing = zero;
        self
    }
}

/// Summary returned after loading a checkpoint into [`Transformer4BitEngine`].
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedCheckpoint {
    pub header: CheckpointHeader,
    pub mode: CheckpointMode,
    pub loaded_optimizer_state: bool,
    pub loaded_grads: bool,
}

// ============================================================================
// Binary Encoding / Decoding Helpers (Little-Endian)
// ============================================================================

fn dtype_to_wire(dtype: DType) -> (u8, u32) {
    match dtype {
        DType::F32 => (0, 0),
        DType::F16 => (1, 0),
        DType::I8 => (2, 0),
        DType::Q4Block { group_size } => (3, group_size as u32),
    }
}

fn dtype_from_wire(tag: u8, group_size: u32) -> Result<DType> {
    match tag {
        0 => Ok(DType::F32),
        1 => Ok(DType::F16),
        2 => Ok(DType::I8),
        3 => {
            let dt = DType::q4(group_size as usize).map_err(|e| {
                CodegenError::Checkpoint(format!("invalid Q4 group_size {group_size}: {e}"))
            })?;
            Ok(dt)
        }
        other => Err(CodegenError::Checkpoint(format!(
            "unknown dtype tag {other}"
        ))),
    }
}

struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| CodegenError::Checkpoint("header read overflow".into()))?;
        if end > self.buf.len() {
            return Err(CodegenError::Checkpoint(format!(
                "truncated checkpoint header at byte {} (needed {n} more bytes, {} remaining)",
                self.pos,
                self.buf.len() - self.pos
            )));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b: [u8; 2] = self.read_exact(2)?.try_into().unwrap();
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b: [u8; 4] = self.read_exact(4)?.try_into().unwrap();
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b: [u8; 8] = self.read_exact(8)?.try_into().unwrap();
        Ok(u64::from_le_bytes(b))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_usize(&mut self) -> Result<usize> {
        let v = self.read_u64()?;
        usize::try_from(v)
            .map_err(|_| CodegenError::Checkpoint(format!("integer {v} exceeds usize range")))
    }

    fn finish(self) -> Result<()> {
        if self.pos != self.buf.len() {
            return Err(CodegenError::Checkpoint(format!(
                "trailing bytes in checkpoint header: consumed {}, total {}",
                self.pos,
                self.buf.len()
            )));
        }
        Ok(())
    }
}

fn serialize_header(
    arch: &CheckpointArchConfig,
    meta: &TrainingCheckpointMeta,
    tensors: &[CheckpointTensorEntry],
) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(256 + tensors.len() * 64);

    // Architectural config (v1 fields + 4-byte v2 extension)
    buf.extend_from_slice(&(arch.vocab_size as u64).to_le_bytes());
    buf.extend_from_slice(&(arch.n_layers as u64).to_le_bytes());
    buf.extend_from_slice(&(arch.d_model as u64).to_le_bytes());
    buf.extend_from_slice(&(arch.n_heads as u64).to_le_bytes());
    buf.extend_from_slice(&(arch.n_kv_heads as u64).to_le_bytes());
    buf.extend_from_slice(&(arch.head_dim as u64).to_le_bytes());
    buf.extend_from_slice(&(arch.d_ffn as u64).to_le_bytes());
    buf.extend_from_slice(&(arch.q4_group_size as u64).to_le_bytes());
    buf.extend_from_slice(&arch.rope_theta.to_bits().to_le_bytes());
    buf.extend_from_slice(&arch.rms_eps.to_bits().to_le_bytes());
    buf.push(u8::from(arch.q4_embeddings));
    buf.push(u8::from(arch.tie_embeddings));
    buf.push(arch.optimizer_kind.to_tag());
    let no_rope_byte = match arch.no_rope_layer_interval {
        None => 0u8,
        Some(k) => u8::try_from(k).map_err(|_| {
            CodegenError::Checkpoint(format!(
                "no_rope_layer_interval ({k}) exceeds u8::MAX in checkpoint v2 header"
            ))
        })?,
    };
    buf.push(no_rope_byte);

    // Training metadata
    buf.extend_from_slice(&meta.step.to_le_bytes());
    buf.extend_from_slice(&meta.rng_seed.to_le_bytes());
    buf.extend_from_slice(&meta.last_loss.unwrap_or(0.0).to_bits().to_le_bytes());
    let adamw = meta.adamw.unwrap_or_default();
    buf.extend_from_slice(&adamw.lr.to_bits().to_le_bytes());
    buf.extend_from_slice(&adamw.beta1.to_bits().to_le_bytes());
    buf.extend_from_slice(&adamw.beta2.to_bits().to_le_bytes());
    buf.extend_from_slice(&adamw.eps.to_bits().to_le_bytes());
    buf.extend_from_slice(&adamw.weight_decay.to_bits().to_le_bytes());
    buf.extend_from_slice(&adamw.step.to_le_bytes());
    buf.extend_from_slice(&adamw.grad_scale.to_bits().to_le_bytes());
    buf.extend_from_slice(&adamw.rng_seed.to_le_bytes());

    // Tensor table
    let num_tensors = u32::try_from(tensors.len())
        .map_err(|_| CodegenError::Checkpoint("tensor table exceeds u32::MAX entries".into()))?;
    buf.extend_from_slice(&num_tensors.to_le_bytes());

    for entry in tensors {
        let name_bytes = entry.name.as_bytes();
        let name_len = u16::try_from(name_bytes.len()).map_err(|_| {
            CodegenError::Checkpoint(format!("tensor name '{}' exceeds 65535 bytes", entry.name))
        })?;
        let ndim = u16::try_from(entry.shape.len()).map_err(|_| {
            CodegenError::Checkpoint(format!("tensor '{}' rank exceeds 65535", entry.name))
        })?;
        let (dtype_tag, q4_gs) = dtype_to_wire(entry.dtype);

        buf.extend_from_slice(&name_len.to_le_bytes());
        buf.extend_from_slice(name_bytes);
        buf.push(entry.role.to_tag());
        buf.push(dtype_tag);
        buf.extend_from_slice(&q4_gs.to_le_bytes());
        buf.extend_from_slice(&ndim.to_le_bytes());
        for &dim in &entry.shape {
            buf.extend_from_slice(&(dim as u64).to_le_bytes());
        }
        buf.extend_from_slice(&entry.byte_offset.to_le_bytes());
        buf.extend_from_slice(&entry.byte_len.to_le_bytes());
        buf.extend_from_slice(&entry.crc32.to_le_bytes());
    }

    Ok(buf)
}

fn serialize_preamble(flags: u32, header_len: u64, header_crc: u32) -> [u8; PREAMBLE_BYTES] {
    let mut preamble = [0u8; PREAMBLE_BYTES];
    preamble[0..8].copy_from_slice(&CHECKPOINT_MAGIC);
    preamble[8..12].copy_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
    preamble[12..16].copy_from_slice(&flags.to_le_bytes());
    preamble[16..24].copy_from_slice(&header_len.to_le_bytes());
    preamble[24..28].copy_from_slice(&header_crc.to_le_bytes());
    let preamble_crc = crc32(&preamble[0..28]);
    preamble[28..32].copy_from_slice(&preamble_crc.to_le_bytes());
    preamble
}

fn read_and_verify_header_from_file(file: &mut File, file_len: u64) -> Result<CheckpointHeader> {
    if file_len < PREAMBLE_BYTES as u64 {
        return Err(CodegenError::Checkpoint(format!(
            "checkpoint file truncated: expected at least {PREAMBLE_BYTES}-byte preamble, got {file_len} bytes"
        )));
    }
    file.seek(SeekFrom::Start(0))?;
    let mut preamble = [0u8; PREAMBLE_BYTES];
    file.read_exact(&mut preamble)?;

    if preamble[0..8] != CHECKPOINT_MAGIC {
        return Err(CodegenError::Checkpoint(format!(
            "invalid checkpoint magic: expected {:?}, got {:?}",
            CHECKPOINT_MAGIC,
            &preamble[0..8]
        )));
    }

    let version = u32::from_le_bytes(preamble[8..12].try_into().unwrap());
    if version != CHECKPOINT_VERSION_V1 && version != CHECKPOINT_VERSION {
        return Err(CodegenError::Checkpoint(format!(
            "unsupported checkpoint format version {version} (expected {CHECKPOINT_VERSION_V1} or {CHECKPOINT_VERSION})"
        )));
    }

    let stored_preamble_crc = u32::from_le_bytes(preamble[28..32].try_into().unwrap());
    let actual_preamble_crc = crc32(&preamble[0..28]);
    if stored_preamble_crc != actual_preamble_crc {
        return Err(CodegenError::Checkpoint(format!(
            "checkpoint preamble CRC32 mismatch: expected 0x{stored_preamble_crc:08X}, computed 0x{actual_preamble_crc:08X}"
        )));
    }

    let flags = u32::from_le_bytes(preamble[12..16].try_into().unwrap());
    if (flags & !KNOWN_FLAGS_MASK) != 0 {
        return Err(CodegenError::Checkpoint(format!(
            "unsupported checkpoint flags 0x{flags:08X}"
        )));
    }

    let header_len = u64::from_le_bytes(preamble[16..24].try_into().unwrap());
    if header_len > MAX_HEADER_BYTES {
        return Err(CodegenError::Checkpoint(format!(
            "checkpoint header size {header_len} exceeds safety limit {MAX_HEADER_BYTES}"
        )));
    }
    let header_end = (PREAMBLE_BYTES as u64)
        .checked_add(header_len)
        .ok_or_else(|| CodegenError::Checkpoint("checkpoint header_len overflow".into()))?;
    if header_end > file_len {
        return Err(CodegenError::Checkpoint(format!(
            "checkpoint file truncated in header: header ends at byte {header_end}, file length is {file_len}"
        )));
    }

    let stored_header_crc = u32::from_le_bytes(preamble[24..28].try_into().unwrap());
    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)?;
    let actual_header_crc = crc32(&header_bytes);
    if stored_header_crc != actual_header_crc {
        return Err(CodegenError::Checkpoint(format!(
            "checkpoint header CRC32 mismatch: expected 0x{stored_header_crc:08X}, computed 0x{actual_header_crc:08X}"
        )));
    }

    let mut r = WireReader::new(&header_bytes);
    let vocab_size = r.read_usize()?;
    let n_layers = r.read_usize()?;
    let d_model = r.read_usize()?;
    let n_heads = r.read_usize()?;
    let n_kv_heads = r.read_usize()?;
    let head_dim = r.read_usize()?;
    let d_ffn = r.read_usize()?;
    let q4_group_size = r.read_usize()?;
    let rope_theta = r.read_f32()?;
    let rms_eps = r.read_f32()?;

    let (q4_embeddings, tie_embeddings, optimizer_kind, no_rope_layer_interval) =
        if version == CHECKPOINT_VERSION_V1 {
            (false, false, OptimizerKind::AdamWFp32, None)
        } else {
            let q4_emb_raw = r.read_u8()?;
            let tie_emb_raw = r.read_u8()?;
            let opt_tag = r.read_u8()?;
            let no_rope_raw = r.read_u8()?;
            let q4_embeddings = match q4_emb_raw {
                0 => false,
                1 => true,
                other => {
                    return Err(CodegenError::Checkpoint(format!(
                        "invalid q4_embeddings bool byte {other} in checkpoint v2 header"
                    )));
                }
            };
            let tie_embeddings = match tie_emb_raw {
                0 => false,
                1 => true,
                other => {
                    return Err(CodegenError::Checkpoint(format!(
                        "invalid tie_embeddings bool byte {other} in checkpoint v2 header"
                    )));
                }
            };
            let optimizer_kind = OptimizerKind::from_tag(opt_tag)?;
            let no_rope_layer_interval = if no_rope_raw == 0 {
                None
            } else {
                Some(no_rope_raw as usize)
            };
            (
                q4_embeddings,
                tie_embeddings,
                optimizer_kind,
                no_rope_layer_interval,
            )
        };

    let arch = CheckpointArchConfig {
        vocab_size,
        n_layers,
        d_model,
        n_heads,
        n_kv_heads,
        head_dim,
        d_ffn,
        q4_group_size,
        rope_theta,
        rms_eps,
        q4_embeddings,
        tie_embeddings,
        optimizer_kind,
        no_rope_layer_interval,
    };

    let step = r.read_u32()?;
    let rng_seed = r.read_u32()?;
    let last_loss_raw = r.read_f32()?;
    let adamw_raw = AdamWParams {
        lr: r.read_f32()?,
        beta1: r.read_f32()?,
        beta2: r.read_f32()?,
        eps: r.read_f32()?,
        weight_decay: r.read_f32()?,
        step: r.read_u32()?,
        grad_scale: r.read_f32()?,
        rng_seed: r.read_u32()?,
    };

    let meta = TrainingCheckpointMeta {
        step,
        rng_seed,
        last_loss: if (flags & FLAG_HAS_LAST_LOSS) != 0 {
            Some(last_loss_raw)
        } else {
            None
        },
        adamw: if (flags & FLAG_HAS_ADAMW_PARAMS) != 0 {
            Some(adamw_raw)
        } else {
            None
        },
        include_optimizer_state: (flags & FLAG_INCLUDE_OPTIMIZER) != 0,
        include_grads: (flags & FLAG_INCLUDE_GRADS) != 0,
    };

    let num_tensors = r.read_u32()? as usize;
    let mut tensors = Vec::with_capacity(num_tensors);
    let data_start = align_up_u64(header_end, CHECKPOINT_DATA_ALIGN)?;

    for _ in 0..num_tensors {
        let name_len = r.read_u16()? as usize;
        let name_bytes = r.read_exact(name_len)?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|e| CodegenError::Checkpoint(format!("invalid UTF-8 tensor name: {e}")))?
            .to_string();
        let role = TransformerTensorRole::from_tag(r.read_u8()?)?;
        let dtype_tag = r.read_u8()?;
        let q4_gs = r.read_u32()?;
        let dtype = dtype_from_wire(dtype_tag, q4_gs)?;
        let ndim = r.read_u16()? as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(r.read_usize()?);
        }
        let byte_offset = r.read_u64()?;
        let byte_len = r.read_u64()?;
        let entry_crc = r.read_u32()?;

        if byte_offset < data_start {
            return Err(CodegenError::Checkpoint(format!(
                "tensor '{name}' ({role:?}) byte_offset {byte_offset} overlaps header (data_start={data_start})"
            )));
        }
        let end = byte_offset.checked_add(byte_len).ok_or_else(|| {
            CodegenError::Checkpoint(format!("tensor '{name}' ({role:?}) byte range overflow"))
        })?;
        if end > file_len {
            return Err(CodegenError::Checkpoint(format!(
                "checkpoint file truncated in tensor '{name}' ({role:?}): range {byte_offset}..{end} exceeds file length {file_len}"
            )));
        }

        let numel = checked_shape_numel(&shape)?;
        let expected_bytes = dtype.storage_bytes(numel)? as u64;
        if byte_len != expected_bytes {
            return Err(CodegenError::Checkpoint(format!(
                "tensor '{name}' ({role:?}) byte_len mismatch: header has {byte_len}, dtype {dtype} with shape {shape:?} requires {expected_bytes}"
            )));
        }

        tensors.push(CheckpointTensorEntry {
            name,
            role,
            dtype,
            shape,
            byte_offset,
            byte_len,
            crc32: entry_crc,
        });
    }

    r.finish()?;

    Ok(CheckpointHeader {
        version,
        flags,
        arch,
        meta,
        tensors,
    })
}

fn checked_shape_numel(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| CodegenError::Checkpoint(format!("tensor shape {shape:?} overflow")))
    })
}

/// Reads and verifies the preamble and header CRC32 of a native checkpoint file without
/// touching GPU VRAM or reading tensor payloads.
pub fn read_checkpoint_header(path: impl AsRef<Path>) -> Result<CheckpointHeader> {
    let mut file = File::open(path.as_ref())?;
    let file_len = file.metadata()?.len();
    read_and_verify_header_from_file(&mut file, file_len)
}

/// Fully verifies a native checkpoint file on disk: preamble, header CRC32, tensor table,
/// every tensor payload's CRC32, and planar `Q4Block` scale invariants, streaming through a
/// bounded host staging buffer (`O(max_single_tensor_bytes)`).
pub fn verify_checkpoint_file(path: impl AsRef<Path>) -> Result<CheckpointHeader> {
    let mut file = File::open(path.as_ref())?;
    let file_len = file.metadata()?.len();
    let header = read_and_verify_header_from_file(&mut file, file_len)?;
    verify_all_payloads(&mut file, &header)?;
    Ok(header)
}

fn verify_all_payloads(file: &mut File, header: &CheckpointHeader) -> Result<()> {
    let max_len = header
        .tensors
        .iter()
        .map(|t| t.byte_len as usize)
        .max()
        .unwrap_or(0);
    let mut staging = vec![0u8; max_len];

    for entry in &header.tensors {
        let len = entry.byte_len as usize;
        let buf = &mut staging[..len];
        file.seek(SeekFrom::Start(entry.byte_offset))?;
        file.read_exact(buf)?;
        let actual_crc = crc32(buf);
        if actual_crc != entry.crc32 {
            return Err(CodegenError::Checkpoint(format!(
                "CRC32 checksum mismatch for tensor '{}' ({:?}): expected 0x{:08X}, computed 0x{:08X}",
                entry.name, entry.role, entry.crc32, actual_crc
            )));
        }
        if entry.role == TransformerTensorRole::Weight {
            if let DType::Q4Block { group_size } = entry.dtype {
                let numel = checked_shape_numel(&entry.shape)?;
                validate_q4_bytes(buf, numel, group_size)?;
            }
        }
    }
    Ok(())
}

// ============================================================================
// Transformer4BitEngine Weight / State Accessor & Checkpoint API
// ============================================================================

impl Transformer4BitEngine {
    /// Resolves a canonical logical parameter name to its internal [`ParamBuffers`] and
    /// [`TransformerTensorDesc`] (with role [`TransformerTensorRole::Weight`]).
    fn resolve_param(&self, name: &str) -> Result<(ParamBuffers, TransformerTensorDesc)> {
        let cfg = self.cfg;
        let d = cfg.d_model;
        let d_q = cfg.d_q();
        let d_qkv = cfg.d_qkv();
        let hd = cfg.head_dim;
        let f = cfg.d_ffn;
        let v = cfg.vocab_size;
        let q4 = DType::Q4Block {
            group_size: cfg.q4_group_size,
        };

        let make_desc = |bufs: ParamBuffers, shape: Vec<usize>, dtype: DType| TransformerTensorDesc {
            name: name.to_string(),
            role: TransformerTensorRole::Weight,
            shape,
            dtype,
            numel: bufs.numel,
            byte_size: bufs.w.len,
        };

        match name {
            "w_emb" => {
                let bufs = if cfg.tie_embeddings {
                    self.w_lm
                } else {
                    self.w_emb
                };
                let emb_dtype = if cfg.q4_embeddings || cfg.tie_embeddings {
                    q4
                } else {
                    DType::F32
                };
                Ok((bufs, make_desc(bufs, vec![v, d], emb_dtype)))
            }
            "gamma_final" => Ok((
                self.gamma_final,
                make_desc(self.gamma_final, vec![d], DType::F32),
            )),
            "w_lm" => Ok((self.w_lm, make_desc(self.w_lm, vec![v, d], q4))),
            _ => {
                if let Some(rest) = name.strip_prefix("layers.") {
                    if let Some((idx_str, field)) = rest.split_once('.') {
                        if let Ok(layer_idx) = idx_str.parse::<usize>() {
                            if let Some(lp) = self.layers.get(layer_idx) {
                                return match field {
                                    "gamma1" => Ok((
                                        lp.gamma1,
                                        make_desc(lp.gamma1, vec![d], DType::F32),
                                    )),
                                    "w_qkv" => Ok((
                                        lp.w_qkv,
                                        make_desc(lp.w_qkv, vec![d_qkv, d], q4),
                                    )),
                                    "q_norm" => {
                                        let p = lp.q_norm.ok_or_else(|| {
                                            CodegenError::InvalidLaunch(format!(
                                                "weight tensor '{name}' is unavailable when qk_norm=false"
                                            ))
                                        })?;
                                        Ok((p, make_desc(p, vec![hd], DType::F32)))
                                    }
                                    "k_norm" => {
                                        let p = lp.k_norm.ok_or_else(|| {
                                            CodegenError::InvalidLaunch(format!(
                                                "weight tensor '{name}' is unavailable when qk_norm=false"
                                            ))
                                        })?;
                                        Ok((p, make_desc(p, vec![hd], DType::F32)))
                                    }
                                    "w_o" => Ok((lp.w_o, make_desc(lp.w_o, vec![d, d_q], q4))),
                                    "gamma2" => Ok((
                                        lp.gamma2,
                                        make_desc(lp.gamma2, vec![d], DType::F32),
                                    )),
                                    "w_gate_up" => Ok((
                                        lp.w_gate_up,
                                        make_desc(lp.w_gate_up, vec![2 * f, d], q4),
                                    )),
                                    "w_down" => {
                                        Ok((lp.w_down, make_desc(lp.w_down, vec![d, f], q4)))
                                    }
                                    _ => Err(CodegenError::InvalidLaunch(format!(
                                        "unknown Transformer weight tensor '{name}'"
                                    ))),
                                };
                            }
                        }
                    }
                }
                Err(CodegenError::InvalidLaunch(format!(
                    "unknown Transformer weight tensor '{name}'"
                )))
            }
        }
    }

    /// Returns descriptors for all logical weight tensors in deterministic canonical order:
    /// `w_emb`, `layers.{0..n_layers}.{gamma1, w_qkv, w_o, gamma2, w_gate_up, w_down}`,
    /// `gamma_final`, `w_lm`.
    pub fn weight_descriptors(&self) -> Vec<TransformerTensorDesc> {
        let cfg = self.cfg;
        let d = cfg.d_model;
        let d_q = cfg.d_q();
        let d_qkv = cfg.d_qkv();
        let hd = cfg.head_dim;
        let f = cfg.d_ffn;
        let v = cfg.vocab_size;
        let q4 = DType::Q4Block {
            group_size: cfg.q4_group_size,
        };

        let per_layer_count = if cfg.qk_norm { 8 } else { 6 };
        let mut descs = Vec::with_capacity(3 + per_layer_count * cfg.n_layers);
        let push = |out: &mut Vec<TransformerTensorDesc>,
                    name: String,
                    bufs: ParamBuffers,
                    shape: Vec<usize>,
                    dtype: DType| {
            out.push(TransformerTensorDesc {
                name,
                role: TransformerTensorRole::Weight,
                shape,
                dtype,
                numel: bufs.numel,
                byte_size: bufs.w.len,
            });
        };

        if !cfg.tie_embeddings {
            let emb_dtype = if cfg.q4_embeddings { q4 } else { DType::F32 };
            push(&mut descs, "w_emb".into(), self.w_emb, vec![v, d], emb_dtype);
        }
        for (i, lp) in self.layers.iter().enumerate() {
            push(
                &mut descs,
                format!("layers.{i}.gamma1"),
                lp.gamma1,
                vec![d],
                DType::F32,
            );
            push(
                &mut descs,
                format!("layers.{i}.w_qkv"),
                lp.w_qkv,
                vec![d_qkv, d],
                q4,
            );
            if let Some(qn) = lp.q_norm {
                push(
                    &mut descs,
                    format!("layers.{i}.q_norm"),
                    qn,
                    vec![hd],
                    DType::F32,
                );
            }
            if let Some(kn) = lp.k_norm {
                push(
                    &mut descs,
                    format!("layers.{i}.k_norm"),
                    kn,
                    vec![hd],
                    DType::F32,
                );
            }
            push(
                &mut descs,
                format!("layers.{i}.w_o"),
                lp.w_o,
                vec![d, d_q],
                q4,
            );
            push(
                &mut descs,
                format!("layers.{i}.gamma2"),
                lp.gamma2,
                vec![d],
                DType::F32,
            );
            push(
                &mut descs,
                format!("layers.{i}.w_gate_up"),
                lp.w_gate_up,
                vec![2 * f, d],
                q4,
            );
            push(
                &mut descs,
                format!("layers.{i}.w_down"),
                lp.w_down,
                vec![d, f],
                q4,
            );
        }
        push(
            &mut descs,
            "gamma_final".into(),
            self.gamma_final,
            vec![d],
            DType::F32,
        );
        push(&mut descs, "w_lm".into(), self.w_lm, vec![v, d], q4);

        descs
    }

    /// Looks up the weight [`TransformerTensorDesc`] for canonical tensor `name`.
    pub fn weight_descriptor(&self, name: &str) -> Option<TransformerTensorDesc> {
        self.resolve_param(name).ok().map(|(_, desc)| desc)
    }

    /// Returns `true` if this engine maintains persistent FP32 gradient buffers in Region 1
    /// (`streaming_optimizer == false && inference_only == false`).
    #[inline]
    pub fn has_persistent_grads(&self) -> bool {
        !self.cfg.streaming_optimizer && !self.cfg.inference_only
    }

    /// Downloads raw weight bytes for `name` directly into caller-provided `dst` (enabling
    /// bounded-RAM streaming with a reusable host buffer), synchronizing `stream` before return.
    pub fn download_weight_into(
        &self,
        name: &str,
        dst: &mut [u8],
        stream: &GpuStream,
    ) -> Result<()> {
        let (bufs, desc) = self.resolve_param(name)?;
        if dst.len() != desc.byte_size {
            return Err(CodegenError::InvalidLaunch(format!(
                "download_weight_into('{name}'): expected {} bytes, got {}",
                desc.byte_size,
                dst.len()
            )));
        }
        // SAFETY: `stream.synchronize()` completes before returning so `dst` remains valid
        // throughout the async DMA transfer.
        unsafe {
            self.arena.arena().copy_dtoh_async(dst, bufs.w, stream)?;
        }
        stream.synchronize()?;
        Ok(())
    }

    /// Downloads raw weight bytes for `name` (`F32` little-endian bytes or canonical planar
    /// `Q4Block` bytes) into a newly allocated host `Vec<u8>`.
    pub fn download_weight_bytes(&self, name: &str, stream: &GpuStream) -> Result<Vec<u8>> {
        let (bufs, desc) = self.resolve_param(name)?;
        let mut out = vec![0u8; desc.byte_size];
        // SAFETY: `stream.synchronize()` completes before `out` is returned.
        unsafe {
            self.arena
                .arena()
                .copy_dtoh_async(&mut out, bufs.w, stream)?;
        }
        stream.synchronize()?;
        Ok(out)
    }

    /// Validates and uploads raw weight bytes for `name` into GPU Region 1, synchronizing `stream`
    /// before return.
    ///
    /// For `Q4Block` weights, validates exact planar [`q4_layout`] byte size and verifies that
    /// every per-group scale is finite and non-negative before touching GPU memory.
    pub fn upload_weight_bytes(
        &mut self,
        name: &str,
        bytes: &[u8],
        stream: &GpuStream,
    ) -> Result<()> {
        let (bufs, desc) = self.resolve_param(name)?;
        if bytes.len() != desc.byte_size {
            return Err(CodegenError::InvalidLaunch(format!(
                "upload_weight_bytes('{name}'): expected {} bytes, got {}",
                desc.byte_size,
                bytes.len()
            )));
        }
        if let DType::Q4Block { group_size } = desc.dtype {
            validate_q4_bytes(bytes, desc.numel, group_size)?;
        }
        // SAFETY: `stream.synchronize()` completes before `bytes` borrow ends.
        unsafe {
            self.arena.arena().copy_htod_async(bufs.w, bytes, stream)?;
        }
        stream.synchronize()?;
        Ok(())
    }

    /// Downloads optimizer state `(m, v)` (or Adafactor `(v_r, v_c)` / `(v, [])`) bytes for `name`
    /// into caller-owned buffers, synchronizing `stream` before return.
    ///
    /// Supports all [`OptimizerKind`] variants, including 1D Adafactor (`v_dst` empty) and
    /// CPU-offloaded 8-bit/4-bit AdamW (reads canonical full-tensor host state).
    pub fn download_optimizer_state_into(
        &self,
        name: &str,
        m_dst: &mut [u8],
        v_dst: &mut [u8],
        stream: &GpuStream,
    ) -> Result<()> {
        if self.cfg.inference_only {
            return Err(CodegenError::InvalidConfig(format!(
                "download_optimizer_state_into('{name}') is unavailable when inference_only=true"
            )));
        }
        let (bufs, _) = self.resolve_param(name)?;
        if self.cfg.optimizer_kind.is_cpu_offloaded() {
            let offload = self.offload().ok_or_else(|| {
                CodegenError::InvalidLaunch(format!(
                    "download_optimizer_state_into('{name}'): CPU-offloaded optimizer unavailable"
                ))
            })?;
            let (m_bytes, v_bytes) = offload.read_canonical_state(bufs.param_id)?;
            if m_dst.len() != m_bytes.len() || v_dst.len() != v_bytes.len() {
                return Err(CodegenError::InvalidLaunch(format!(
                    "download_optimizer_state_into('{name}'): expected ({}, {}) bytes, got ({}, {})",
                    m_bytes.len(),
                    v_bytes.len(),
                    m_dst.len(),
                    v_dst.len()
                )));
            }
            m_dst.copy_from_slice(&m_bytes);
            v_dst.copy_from_slice(&v_bytes);
            return Ok(());
        }
        if m_dst.len() != bufs.m.len || v_dst.len() != bufs.v.len {
            return Err(CodegenError::InvalidLaunch(format!(
                "download_optimizer_state_into('{name}'): expected ({}, {}) bytes, got ({}, {})",
                bufs.m.len,
                bufs.v.len,
                m_dst.len(),
                v_dst.len()
            )));
        }
        let a = self.arena.arena();
        // SAFETY: `stream.synchronize()` completes before returning.
        unsafe {
            if bufs.m.len > 0 {
                a.copy_dtoh_async(m_dst, bufs.m, stream)?;
            }
            if bufs.v.len > 0 {
                a.copy_dtoh_async(v_dst, bufs.v, stream)?;
            }
        }
        if bufs.m.len > 0 || bufs.v.len > 0 {
            stream.synchronize()?;
        }
        Ok(())
    }

    /// Downloads optimizer state `(m, v)` (or Adafactor `(v_r, v_c)` / `(v, [])`) bytes for `name`.
    pub fn download_optimizer_state(
        &self,
        name: &str,
        stream: &GpuStream,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        if self.cfg.inference_only {
            return Err(CodegenError::InvalidConfig(format!(
                "download_optimizer_state('{name}') is unavailable when inference_only=true"
            )));
        }
        let (bufs, _) = self.resolve_param(name)?;
        if self.cfg.optimizer_kind.is_cpu_offloaded() {
            let offload = self.offload().ok_or_else(|| {
                CodegenError::InvalidLaunch(format!(
                    "download_optimizer_state('{name}'): CPU-offloaded optimizer unavailable"
                ))
            })?;
            return offload.read_canonical_state(bufs.param_id);
        }
        let mut m_bytes = vec![0u8; bufs.m.len];
        let mut v_bytes = vec![0u8; bufs.v.len];
        self.download_optimizer_state_into(name, &mut m_bytes, &mut v_bytes, stream)?;
        Ok((m_bytes, v_bytes))
    }

    /// Validates byte sizes and uploads optimizer state `(m, v)` (or Adafactor `(v_r, v_c)` /
    /// `(v, [])`) bytes for `name` into VRAM or CPU-offloaded host state, synchronizing `stream`
    /// before return.
    pub fn upload_optimizer_state(
        &mut self,
        name: &str,
        m_bytes: &[u8],
        v_bytes: &[u8],
        stream: &GpuStream,
    ) -> Result<()> {
        if self.cfg.inference_only {
            return Err(CodegenError::InvalidConfig(format!(
                "upload_optimizer_state('{name}') is unavailable when inference_only=true"
            )));
        }
        let (bufs, _) = self.resolve_param(name)?;
        if self.cfg.optimizer_kind.is_cpu_offloaded() {
            let offload = self.offload_mut().ok_or_else(|| {
                CodegenError::InvalidLaunch(format!(
                    "upload_optimizer_state('{name}'): CPU-offloaded optimizer unavailable"
                ))
            })?;
            return offload.upload_canonical_state(bufs.param_id, m_bytes, v_bytes);
        }
        if m_bytes.len() != bufs.m.len || v_bytes.len() != bufs.v.len {
            return Err(CodegenError::InvalidLaunch(format!(
                "upload_optimizer_state('{name}'): expected ({}, {}) bytes, got ({}, {})",
                bufs.m.len,
                bufs.v.len,
                m_bytes.len(),
                v_bytes.len()
            )));
        }
        let a = self.arena.arena();
        // SAFETY: `stream.synchronize()` completes before `m_bytes`/`v_bytes` borrows end.
        unsafe {
            if bufs.m.len > 0 {
                a.copy_htod_async(bufs.m, m_bytes, stream)?;
            }
            if bufs.v.len > 0 {
                a.copy_htod_async(bufs.v, v_bytes, stream)?;
            }
        }
        if bufs.m.len > 0 || bufs.v.len > 0 {
            stream.synchronize()?;
        }
        Ok(())
    }

    /// Zeroes all optimizer state buffers (in Region 1 VRAM and/or CPU-offloaded host RAM),
    /// synchronizing `stream` before return.
    pub fn zero_optimizer_states(&mut self, stream: &GpuStream) -> Result<()> {
        if let Some(offload) = self.offload_mut() {
            offload.zero_all_states();
        }
        let opt_off = self.vram_stats.region1_weights_bytes + self.vram_stats.region1_grad_bytes;
        let opt_len = self.vram_stats.region1_opt_bytes;
        if opt_len > 0 {
            let slice = self.arena.layout().weight_subslice(opt_off, opt_len)?;
            self.arena.arena().memset_zero_async(slice, stream)?;
            stream.synchronize()?;
        }
        Ok(())
    }

    /// Zeroes all persistent Region 1 FP32 gradient buffers (no-op when `streaming_optimizer == true`),
    /// synchronizing `stream` before return.
    pub fn zero_grads(&mut self, stream: &GpuStream) -> Result<()> {
        let grad_off = self.vram_stats.region1_weights_bytes;
        let grad_len = self.vram_stats.region1_grad_bytes;
        if grad_len > 0 {
            let slice = self.arena.layout().weight_subslice(grad_off, grad_len)?;
            self.arena.arena().memset_zero_async(slice, stream)?;
            stream.synchronize()?;
        }
        Ok(())
    }

    /// Downloads the persistent FP32 gradient buffer for `name` into `dst` when
    /// `streaming_optimizer == false`, returning `Ok(true)`. Returns `Ok(false)` when
    /// `streaming_optimizer == true` (after validating that `name` is a known parameter).
    pub fn download_grad_into(
        &self,
        name: &str,
        dst: &mut [u8],
        stream: &GpuStream,
    ) -> Result<bool> {
        let (bufs, _) = self.resolve_param(name)?;
        let Some(grad_slice) = bufs.grad else {
            return Ok(false);
        };
        if dst.len() != grad_slice.len {
            return Err(CodegenError::InvalidLaunch(format!(
                "download_grad_into('{name}'): expected {} bytes, got {}",
                grad_slice.len,
                dst.len()
            )));
        }
        // SAFETY: `stream.synchronize()` completes before returning.
        unsafe {
            self.arena
                .arena()
                .copy_dtoh_async(dst, grad_slice, stream)?;
        }
        stream.synchronize()?;
        Ok(true)
    }

    /// Downloads the persistent FP32 gradient bytes for `name` when `streaming_optimizer == false`,
    /// or returns `Ok(None)` when `streaming_optimizer == true`.
    pub fn download_grad_bytes(&self, name: &str, stream: &GpuStream) -> Result<Option<Vec<u8>>> {
        let (bufs, _) = self.resolve_param(name)?;
        let Some(grad_slice) = bufs.grad else {
            return Ok(None);
        };
        let mut out = vec![0u8; grad_slice.len];
        // SAFETY: `stream.synchronize()` completes before `out` is returned.
        unsafe {
            self.arena
                .arena()
                .copy_dtoh_async(&mut out, grad_slice, stream)?;
        }
        stream.synchronize()?;
        Ok(Some(out))
    }

    /// Uploads persistent FP32 gradient bytes for `name` into Region 1.
    ///
    /// Returns an error if `streaming_optimizer == true` (no persistent Region 1 gradient buffer).
    pub fn upload_grad_bytes(
        &mut self,
        name: &str,
        bytes: &[u8],
        stream: &GpuStream,
    ) -> Result<()> {
        let (bufs, _) = self.resolve_param(name)?;
        let grad_slice = bufs.grad.ok_or_else(|| {
            CodegenError::InvalidLaunch(format!(
                "upload_grad_bytes('{name}') is unavailable when streaming_optimizer=true"
            ))
        })?;
        if bytes.len() != grad_slice.len {
            return Err(CodegenError::InvalidLaunch(format!(
                "upload_grad_bytes('{name}'): expected {} bytes, got {}",
                grad_slice.len,
                bytes.len()
            )));
        }
        // SAFETY: `stream.synchronize()` completes before `bytes` borrow ends.
        unsafe {
            self.arena
                .arena()
                .copy_htod_async(grad_slice, bytes, stream)?;
        }
        stream.synchronize()?;
        Ok(())
    }

    /// Internal helper resolving an in-VRAM `(name, role)` pair to its GPU [`BufferSlice`].
    fn resolve_slice(&self, name: &str, role: TransformerTensorRole) -> Result<BufferSlice> {
        let (bufs, _) = self.resolve_param(name)?;
        match role {
            TransformerTensorRole::Weight => Ok(bufs.w),
            TransformerTensorRole::AdamM
            | TransformerTensorRole::Quant8M
            | TransformerTensorRole::Quant4M
            | TransformerTensorRole::AdafactorVr
            | TransformerTensorRole::AdafactorV => Ok(bufs.m),
            TransformerTensorRole::AdamV
            | TransformerTensorRole::Quant8V
            | TransformerTensorRole::Quant4V
            | TransformerTensorRole::AdafactorVc => Ok(bufs.v),
            TransformerTensorRole::Grad => bufs.grad.ok_or_else(|| {
                CodegenError::InvalidLaunch(format!(
                    "persistent gradient buffer for '{name}' is unavailable when streaming_optimizer=true"
                ))
            }),
        }
    }

    /// Saves a native binary checkpoint atomically to `path` using the specified [`CheckpointMode`],
    /// streaming tensor-by-tensor through a single bounded host staging buffer.
    pub fn save_checkpoint_with_mode(
        &self,
        path: impl AsRef<Path>,
        mode: CheckpointMode,
        meta: &TrainingCheckpointMeta,
        stream: &GpuStream,
    ) -> Result<CheckpointHeader> {
        enum SaveSource {
            GpuSlice(BufferSlice),
            CpuOffloadM { param_id: usize },
            CpuOffloadV { param_id: usize },
        }

        let target_path = path.as_ref();
        let include_opt = matches!(mode, CheckpointMode::FullTraining);
        let include_grads = matches!(mode, CheckpointMode::FullTraining) && meta.include_grads;

        if include_opt && self.cfg.inference_only {
            return Err(CodegenError::InvalidConfig(
                "cannot save FullTraining checkpoint when inference_only=true; use save_weights() or CheckpointMode::WeightsOnly"
                    .into(),
            ));
        }

        if include_grads && !self.has_persistent_grads() {
            return Err(CodegenError::InvalidLaunch(
                "cannot save persistent gradients in checkpoint when streaming_optimizer=true"
                    .into(),
            ));
        }

        let effective_meta = TrainingCheckpointMeta {
            step: meta.step,
            rng_seed: meta.rng_seed,
            last_loss: meta.last_loss,
            adamw: meta.adamw,
            include_optimizer_state: include_opt,
            include_grads,
        };

        let mut flags = 0u32;
        if include_opt {
            flags |= FLAG_INCLUDE_OPTIMIZER;
        }
        if include_grads {
            flags |= FLAG_INCLUDE_GRADS;
        }
        if effective_meta.last_loss.is_some() {
            flags |= FLAG_HAS_LAST_LOSS;
        }
        if effective_meta.adamw.is_some() {
            flags |= FLAG_HAS_ADAMW_PARAMS;
        }

        let arch = CheckpointArchConfig::from_engine_config(&self.cfg);
        let weight_descs = self.weight_descriptors();

        // Build deterministic tensor plan: all Weights, then (if FullTraining) all active
        // optimizer state tensors, then (if include_grads) all Grads.
        let mut planned: Vec<(CheckpointTensorEntry, SaveSource)> = Vec::new();
        for wd in &weight_descs {
            let slice = self.resolve_slice(&wd.name, TransformerTensorRole::Weight)?;
            planned.push((
                CheckpointTensorEntry {
                    name: wd.name.clone(),
                    role: TransformerTensorRole::Weight,
                    dtype: wd.dtype,
                    shape: wd.shape.clone(),
                    byte_offset: 0,
                    byte_len: wd.byte_size as u64,
                    crc32: 0,
                },
                SaveSource::GpuSlice(slice),
            ));
        }
        if include_opt {
            for wd in &weight_descs {
                let (bufs, _) = self.resolve_param(&wd.name)?;
                match self.cfg.optimizer_kind {
                    OptimizerKind::AdamWFp32 => {
                        planned.push((
                            CheckpointTensorEntry {
                                name: wd.name.clone(),
                                role: TransformerTensorRole::AdamM,
                                dtype: DType::F32,
                                shape: wd.shape.clone(),
                                byte_offset: 0,
                                byte_len: bufs.m.len as u64,
                                crc32: 0,
                            },
                            SaveSource::GpuSlice(bufs.m),
                        ));
                        planned.push((
                            CheckpointTensorEntry {
                                name: wd.name.clone(),
                                role: TransformerTensorRole::AdamV,
                                dtype: DType::F32,
                                shape: wd.shape.clone(),
                                byte_offset: 0,
                                byte_len: bufs.v.len as u64,
                                crc32: 0,
                            },
                            SaveSource::GpuSlice(bufs.v),
                        ));
                    }
                    OptimizerKind::AdamW8Bit => {
                        planned.push((
                            CheckpointTensorEntry {
                                name: wd.name.clone(),
                                role: TransformerTensorRole::Quant8M,
                                dtype: DType::I8,
                                shape: vec![bufs.m.len],
                                byte_offset: 0,
                                byte_len: bufs.m.len as u64,
                                crc32: 0,
                            },
                            SaveSource::GpuSlice(bufs.m),
                        ));
                        planned.push((
                            CheckpointTensorEntry {
                                name: wd.name.clone(),
                                role: TransformerTensorRole::Quant8V,
                                dtype: DType::I8,
                                shape: vec![bufs.v.len],
                                byte_offset: 0,
                                byte_len: bufs.v.len as u64,
                                crc32: 0,
                            },
                            SaveSource::GpuSlice(bufs.v),
                        ));
                    }
                    OptimizerKind::AdamW4Bit => {
                        planned.push((
                            CheckpointTensorEntry {
                                name: wd.name.clone(),
                                role: TransformerTensorRole::Quant4M,
                                dtype: DType::I8,
                                shape: vec![bufs.m.len],
                                byte_offset: 0,
                                byte_len: bufs.m.len as u64,
                                crc32: 0,
                            },
                            SaveSource::GpuSlice(bufs.m),
                        ));
                        planned.push((
                            CheckpointTensorEntry {
                                name: wd.name.clone(),
                                role: TransformerTensorRole::Quant4V,
                                dtype: DType::I8,
                                shape: vec![bufs.v.len],
                                byte_offset: 0,
                                byte_len: bufs.v.len as u64,
                                crc32: 0,
                            },
                            SaveSource::GpuSlice(bufs.v),
                        ));
                    }
                    OptimizerKind::AdamW8BitCpuOffload | OptimizerKind::AdamW4BitCpuOffload => {
                        let offload = self.offload().ok_or_else(|| {
                            CodegenError::Checkpoint(
                                "CPU-offloaded optimizer unavailable during save".into(),
                            )
                        })?;
                        let byte_len = offload.canonical_state_len(bufs.param_id)?;
                        let (m_role, v_role) = if self.cfg.optimizer_kind.is_8bit() {
                            (
                                TransformerTensorRole::Quant8M,
                                TransformerTensorRole::Quant8V,
                            )
                        } else {
                            (
                                TransformerTensorRole::Quant4M,
                                TransformerTensorRole::Quant4V,
                            )
                        };
                        planned.push((
                            CheckpointTensorEntry {
                                name: wd.name.clone(),
                                role: m_role,
                                dtype: DType::I8,
                                shape: vec![byte_len],
                                byte_offset: 0,
                                byte_len: byte_len as u64,
                                crc32: 0,
                            },
                            SaveSource::CpuOffloadM {
                                param_id: bufs.param_id,
                            },
                        ));
                        planned.push((
                            CheckpointTensorEntry {
                                name: wd.name.clone(),
                                role: v_role,
                                dtype: DType::I8,
                                shape: vec![byte_len],
                                byte_offset: 0,
                                byte_len: byte_len as u64,
                                crc32: 0,
                            },
                            SaveSource::CpuOffloadV {
                                param_id: bufs.param_id,
                            },
                        ));
                    }
                    OptimizerKind::Adafactor => {
                        if bufs.v.len > 0 {
                            planned.push((
                                CheckpointTensorEntry {
                                    name: wd.name.clone(),
                                    role: TransformerTensorRole::AdafactorVr,
                                    dtype: DType::F32,
                                    shape: vec![bufs.rows],
                                    byte_offset: 0,
                                    byte_len: bufs.m.len as u64,
                                    crc32: 0,
                                },
                                SaveSource::GpuSlice(bufs.m),
                            ));
                            planned.push((
                                CheckpointTensorEntry {
                                    name: wd.name.clone(),
                                    role: TransformerTensorRole::AdafactorVc,
                                    dtype: DType::F32,
                                    shape: vec![bufs.cols],
                                    byte_offset: 0,
                                    byte_len: bufs.v.len as u64,
                                    crc32: 0,
                                },
                                SaveSource::GpuSlice(bufs.v),
                            ));
                        } else {
                            planned.push((
                                CheckpointTensorEntry {
                                    name: wd.name.clone(),
                                    role: TransformerTensorRole::AdafactorV,
                                    dtype: DType::F32,
                                    shape: vec![bufs.numel],
                                    byte_offset: 0,
                                    byte_len: bufs.m.len as u64,
                                    crc32: 0,
                                },
                                SaveSource::GpuSlice(bufs.m),
                            ));
                        }
                    }
                }
            }
        }
        if include_grads {
            for wd in &weight_descs {
                let g_slice = self.resolve_slice(&wd.name, TransformerTensorRole::Grad)?;
                planned.push((
                    CheckpointTensorEntry {
                        name: wd.name.clone(),
                        role: TransformerTensorRole::Grad,
                        dtype: DType::F32,
                        shape: wd.shape.clone(),
                        byte_offset: 0,
                        byte_len: g_slice.len as u64,
                        crc32: 0,
                    },
                    SaveSource::GpuSlice(g_slice),
                ));
            }
        }

        // Compute exact header size (constant regardless of byte_offset/crc32 values) and assign
        // aligned payload offsets before writing a single byte.
        let dummy_entries: Vec<CheckpointTensorEntry> =
            planned.iter().map(|(e, _)| e.clone()).collect();
        let placeholder_header = serialize_header(&arch, &effective_meta, &dummy_entries)?;
        let header_len = placeholder_header.len() as u64;
        let data_start = align_up_u64(PREAMBLE_BYTES as u64 + header_len, CHECKPOINT_DATA_ALIGN)?;

        let mut cursor = data_start;
        let mut max_tensor_bytes = 0usize;
        for (entry, _) in &mut planned {
            cursor = align_up_u64(cursor, CHECKPOINT_DATA_ALIGN)?;
            entry.byte_offset = cursor;
            cursor = cursor.checked_add(entry.byte_len).ok_or_else(|| {
                CodegenError::Checkpoint("checkpoint total file size overflow".into())
            })?;
            max_tensor_bytes = max_tensor_bytes.max(entry.byte_len as usize);
        }

        // Atomic write via sibling temp file
        if let Some(parent) = target_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp_path = atomic_temp_path(target_path);

        let write_result = (|| -> Result<CheckpointHeader> {
            let file = File::create(&tmp_path)?;
            let mut writer = BufWriter::with_capacity(256 * 1024, file);

            // Reserve space for preamble + header + initial alignment padding
            writer.write_all(&[0u8; PREAMBLE_BYTES])?;
            writer.write_all(&placeholder_header)?;
            let mut file_pos = PREAMBLE_BYTES as u64 + header_len;
            let zero_pad = [0u8; CHECKPOINT_DATA_ALIGN as usize];

            // Single bounded host staging buffer reused across all tensors
            let mut staging = vec![0u8; max_tensor_bytes];
            let arena = self.arena.arena();
            let mut offload_cache: Option<(usize, Vec<u8>, Vec<u8>)> = None;

            for (entry, src) in &mut planned {
                if entry.byte_offset > file_pos {
                    let pad_len = (entry.byte_offset - file_pos) as usize;
                    writer.write_all(&zero_pad[..pad_len])?;
                    file_pos = entry.byte_offset;
                }
                let len = entry.byte_len as usize;
                let buf = &mut staging[..len];
                match *src {
                    SaveSource::GpuSlice(slice) => {
                        // SAFETY: `stream.synchronize()` completes before `buf` is read or reused.
                        unsafe {
                            arena.copy_dtoh_async(buf, slice, stream)?;
                        }
                        stream.synchronize()?;
                    }
                    SaveSource::CpuOffloadM { param_id } => {
                        let offload = self.offload().ok_or_else(|| {
                            CodegenError::Checkpoint(
                                "CPU-offloaded optimizer unavailable during save".into(),
                            )
                        })?;
                        let (m_bytes, v_bytes) = offload.read_canonical_state(param_id)?;
                        buf.copy_from_slice(&m_bytes);
                        offload_cache = Some((param_id, m_bytes, v_bytes));
                    }
                    SaveSource::CpuOffloadV { param_id } => {
                        if let Some((cached_pid, _, v_bytes)) = offload_cache.take() {
                            if cached_pid == param_id {
                                buf.copy_from_slice(&v_bytes);
                            } else {
                                let offload = self.offload().ok_or_else(|| {
                                    CodegenError::Checkpoint(
                                        "CPU-offloaded optimizer unavailable during save".into(),
                                    )
                                })?;
                                let (_, fresh_v) = offload.read_canonical_state(param_id)?;
                                buf.copy_from_slice(&fresh_v);
                            }
                        } else {
                            let offload = self.offload().ok_or_else(|| {
                                CodegenError::Checkpoint(
                                    "CPU-offloaded optimizer unavailable during save".into(),
                                )
                            })?;
                            let (_, fresh_v) = offload.read_canonical_state(param_id)?;
                            buf.copy_from_slice(&fresh_v);
                        }
                    }
                }
                entry.crc32 = crc32(buf);
                writer.write_all(buf)?;
                file_pos += entry.byte_len;
            }

            // Finalize header with exact offsets & CRC32s and write at byte 0
            writer.flush()?;
            let mut file = writer.into_inner().map_err(|e| e.into_error())?;

            let final_entries: Vec<CheckpointTensorEntry> =
                planned.into_iter().map(|(e, _)| e).collect();
            let final_header = serialize_header(&arch, &effective_meta, &final_entries)?;
            debug_assert_eq!(final_header.len() as u64, header_len);
            let header_crc = crc32(&final_header);
            let preamble = serialize_preamble(flags, header_len, header_crc);

            file.seek(SeekFrom::Start(0))?;
            file.write_all(&preamble)?;
            file.write_all(&final_header)?;
            file.sync_all()?;

            Ok(CheckpointHeader {
                version: CHECKPOINT_VERSION,
                flags,
                arch,
                meta: effective_meta,
                tensors: final_entries,
            })
        })();

        match write_result {
            Ok(header) => {
                if let Err(e) = fs::rename(&tmp_path, target_path) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(CodegenError::Io(e));
                }
                Ok(header)
            }
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                Err(err)
            }
        }
    }

    /// Saves a full training checkpoint (weights + AdamW `m`/`v` moments + metadata + optional
    /// persistent grads if `meta.include_grads == true`) atomically to `path`.
    pub fn save_checkpoint(
        &self,
        path: impl AsRef<Path>,
        meta: &TrainingCheckpointMeta,
        stream: &GpuStream,
    ) -> Result<CheckpointHeader> {
        self.save_checkpoint_with_mode(path, CheckpointMode::FullTraining, meta, stream)
    }

    /// Saves a weights-only checkpoint (weights + architectural metadata, omitting AdamW moments
    /// and gradients) atomically to `path`.
    pub fn save_weights(
        &self,
        path: impl AsRef<Path>,
        stream: &GpuStream,
    ) -> Result<CheckpointHeader> {
        let meta = TrainingCheckpointMeta::weights_only();
        self.save_checkpoint_with_mode(path, CheckpointMode::WeightsOnly, &meta, stream)
    }

    /// Validates and loads a native binary checkpoint from `path` into this engine according to
    /// `options`.
    ///
    /// **Atomicity guarantee:** Preamble, header CRC32, architectural compatibility, tensor table
    /// completeness, every tensor's payload CRC32, and planar `Q4Block` scale invariants are
    /// verified completely **before** overwriting any live GPU VRAM.
    pub fn load_checkpoint_with_options(
        &mut self,
        path: impl AsRef<Path>,
        options: LoadCheckpointOptions,
        stream: &GpuStream,
    ) -> Result<LoadedCheckpoint> {
        let mut file = File::open(path.as_ref())?;
        let file_len = file.metadata()?.len();
        let header = read_and_verify_header_from_file(&mut file, file_len)?;

        // 1. Validate architectural compatibility (execution settings are free to differ!)
        header.arch.validate_compatible(&self.cfg)?;
        let ckpt_has_qk_norm = header
            .tensors
            .iter()
            .any(|t| t.role == TransformerTensorRole::Weight && t.name.ends_with(".q_norm"));
        if ckpt_has_qk_norm != self.cfg.qk_norm {
            return Err(CodegenError::Checkpoint(format!(
                "checkpoint architectural mismatch: qk_norm (checkpoint={ckpt_has_qk_norm}, engine={})",
                self.cfg.qk_norm
            )));
        }

        // 1b. Validate optimizer state compatibility only when loading optimizer state
        let will_load_opt = options.load_optimizer_state && header.meta.include_optimizer_state;
        if will_load_opt && self.cfg.inference_only {
            return Err(CodegenError::InvalidConfig(
                "cannot load optimizer state into an inference_only=true engine (use load_weights() or LoadCheckpointOptions::weights_only())"
                    .into(),
            ));
        }
        if will_load_opt
            && !optimizer_state_compatible(header.arch.optimizer_kind, self.cfg.optimizer_kind)
        {
            return Err(CodegenError::Checkpoint(format!(
                "checkpoint optimizer_kind mismatch: checkpoint has {:?}, engine expects {:?} (use LoadCheckpointOptions::weights_only() to load weights only)",
                header.arch.optimizer_kind, self.cfg.optimizer_kind
            )));
        }

        // 2. Validate tensor table completeness & exact dtype/shape/size matching
        let expected_weights = self.weight_descriptors();
        let mut seen: HashSet<(String, TransformerTensorRole)> =
            HashSet::with_capacity(header.tensors.len());
        let mut index: HashMap<(String, TransformerTensorRole), usize> =
            HashMap::with_capacity(header.tensors.len());

        for (idx, entry) in header.tensors.iter().enumerate() {
            let key = (entry.name.clone(), entry.role);
            if !seen.insert(key.clone()) {
                return Err(CodegenError::Checkpoint(format!(
                    "duplicate tensor entry '{}' ({:?}) in checkpoint",
                    entry.name, entry.role
                )));
            }
            index.insert(key, idx);
        }

        let check_entry = |name: &str,
                           role: TransformerTensorRole,
                           expected_dtype: DType,
                           expected_shape: &[usize],
                           alt_shape: Option<&[usize]>,
                           expected_bytes: usize|
         -> Result<&CheckpointTensorEntry> {
            let idx = *index.get(&(name.to_string(), role)).ok_or_else(|| {
                CodegenError::Checkpoint(format!(
                    "missing required tensor '{name}' ({role:?}) in checkpoint"
                ))
            })?;
            let entry = &header.tensors[idx];
            if entry.dtype != expected_dtype {
                return Err(CodegenError::Checkpoint(format!(
                    "tensor '{name}' ({role:?}) dtype mismatch: checkpoint has {}, engine expects {expected_dtype}",
                    entry.dtype
                )));
            }
            let shape_ok = entry.shape == expected_shape
                || alt_shape.is_some_and(|alt| entry.shape == alt);
            if !shape_ok {
                return Err(CodegenError::Checkpoint(format!(
                    "tensor '{name}' ({role:?}) shape mismatch: checkpoint has {:?}, engine expects {expected_shape:?}",
                    entry.shape
                )));
            }
            if entry.byte_len != expected_bytes as u64 {
                return Err(CodegenError::Checkpoint(format!(
                    "tensor '{name}' ({role:?}) byte length mismatch: checkpoint has {}, engine expects {expected_bytes}",
                    entry.byte_len
                )));
            }
            Ok(entry)
        };

        for wd in &expected_weights {
            check_entry(
                &wd.name,
                TransformerTensorRole::Weight,
                wd.dtype,
                &wd.shape,
                None,
                wd.byte_size,
            )?;
            if header.meta.include_optimizer_state {
                let (bufs, _) = self.resolve_param(&wd.name)?;
                match header.arch.optimizer_kind {
                    OptimizerKind::AdamWFp32 => {
                        let f32_bytes = wd.numel * 4;
                        let flat_shape = [wd.numel];
                        check_entry(
                            &wd.name,
                            TransformerTensorRole::AdamM,
                            DType::F32,
                            &wd.shape,
                            Some(&flat_shape),
                            f32_bytes,
                        )?;
                        check_entry(
                            &wd.name,
                            TransformerTensorRole::AdamV,
                            DType::F32,
                            &wd.shape,
                            Some(&flat_shape),
                            f32_bytes,
                        )?;
                    }
                    OptimizerKind::AdamW8Bit | OptimizerKind::AdamW8BitCpuOffload => {
                        let q8_bytes = quant8_layout(wd.numel).total_bytes;
                        let q8_shape = [q8_bytes];
                        check_entry(
                            &wd.name,
                            TransformerTensorRole::Quant8M,
                            DType::I8,
                            &q8_shape,
                            None,
                            q8_bytes,
                        )?;
                        check_entry(
                            &wd.name,
                            TransformerTensorRole::Quant8V,
                            DType::I8,
                            &q8_shape,
                            None,
                            q8_bytes,
                        )?;
                    }
                    OptimizerKind::AdamW4Bit | OptimizerKind::AdamW4BitCpuOffload => {
                        let q4_bytes = quant4_layout(wd.numel).total_bytes;
                        let q4_shape = [q4_bytes];
                        check_entry(
                            &wd.name,
                            TransformerTensorRole::Quant4M,
                            DType::I8,
                            &q4_shape,
                            None,
                            q4_bytes,
                        )?;
                        check_entry(
                            &wd.name,
                            TransformerTensorRole::Quant4V,
                            DType::I8,
                            &q4_shape,
                            None,
                            q4_bytes,
                        )?;
                    }
                    OptimizerKind::Adafactor => {
                        if wd.shape.len() == 2 {
                            let lay = adafactor_2d_layout(bufs.rows, bufs.cols);
                            let vr_shape = [bufs.rows];
                            let vc_shape = [bufs.cols];
                            check_entry(
                                &wd.name,
                                TransformerTensorRole::AdafactorVr,
                                DType::F32,
                                &vr_shape,
                                None,
                                lay.vr_bytes,
                            )?;
                            check_entry(
                                &wd.name,
                                TransformerTensorRole::AdafactorVc,
                                DType::F32,
                                &vc_shape,
                                None,
                                lay.vc_bytes,
                            )?;
                        } else {
                            let v_bytes = adafactor_1d_state_bytes(wd.numel);
                            let v_shape = [wd.numel];
                            check_entry(
                                &wd.name,
                                TransformerTensorRole::AdafactorV,
                                DType::F32,
                                &v_shape,
                                None,
                                v_bytes,
                            )?;
                        }
                    }
                }
            }
            if header.meta.include_grads {
                let f32_bytes = wd.numel * 4;
                check_entry(
                    &wd.name,
                    TransformerTensorRole::Grad,
                    DType::F32,
                    &wd.shape,
                    None,
                    f32_bytes,
                )?;
            }
        }

        // 3. Verify every payload CRC32 and Q4 scale invariant BEFORE mutating GPU state!
        verify_all_payloads(&mut file, &header)?;

        // 4. Upload pass using a single reusable bounded host staging buffer
        let max_len = header
            .tensors
            .iter()
            .map(|t| t.byte_len as usize)
            .max()
            .unwrap_or(0);
        let mut staging = vec![0u8; max_len];

        let upload_entry = |arena: &xla_runtime::VramArena,
                            file: &mut File,
                            staging: &mut [u8],
                            entry: &CheckpointTensorEntry,
                            slice: BufferSlice|
         -> Result<()> {
            let len = entry.byte_len as usize;
            let buf = &mut staging[..len];
            file.seek(SeekFrom::Start(entry.byte_offset))?;
            file.read_exact(buf)?;
            // SAFETY: `stream.synchronize()` completes before `buf` is overwritten or dropped.
            unsafe {
                arena.copy_htod_async(slice, buf, stream)?;
            }
            stream.synchronize()?;
            Ok(())
        };

        // Upload weights
        for wd in &expected_weights {
            let idx = index[&(wd.name.clone(), TransformerTensorRole::Weight)];
            let slice = self.resolve_slice(&wd.name, TransformerTensorRole::Weight)?;
            upload_entry(
                self.arena.arena(),
                &mut file,
                &mut staging,
                &header.tensors[idx],
                slice,
            )?;
        }

        // Upload or zero optimizer state
        let loaded_optimizer_state = if will_load_opt {
            match self.cfg.optimizer_kind {
                OptimizerKind::AdamWFp32 => {
                    for wd in &expected_weights {
                        let m_idx = index[&(wd.name.clone(), TransformerTensorRole::AdamM)];
                        let v_idx = index[&(wd.name.clone(), TransformerTensorRole::AdamV)];
                        let m_slice = self.resolve_slice(&wd.name, TransformerTensorRole::AdamM)?;
                        let v_slice = self.resolve_slice(&wd.name, TransformerTensorRole::AdamV)?;
                        upload_entry(
                            self.arena.arena(),
                            &mut file,
                            &mut staging,
                            &header.tensors[m_idx],
                            m_slice,
                        )?;
                        upload_entry(
                            self.arena.arena(),
                            &mut file,
                            &mut staging,
                            &header.tensors[v_idx],
                            v_slice,
                        )?;
                    }
                }
                OptimizerKind::AdamW8Bit => {
                    for wd in &expected_weights {
                        let m_idx = index[&(wd.name.clone(), TransformerTensorRole::Quant8M)];
                        let v_idx = index[&(wd.name.clone(), TransformerTensorRole::Quant8V)];
                        let m_slice =
                            self.resolve_slice(&wd.name, TransformerTensorRole::Quant8M)?;
                        let v_slice =
                            self.resolve_slice(&wd.name, TransformerTensorRole::Quant8V)?;
                        upload_entry(
                            self.arena.arena(),
                            &mut file,
                            &mut staging,
                            &header.tensors[m_idx],
                            m_slice,
                        )?;
                        upload_entry(
                            self.arena.arena(),
                            &mut file,
                            &mut staging,
                            &header.tensors[v_idx],
                            v_slice,
                        )?;
                    }
                }
                OptimizerKind::AdamW4Bit => {
                    for wd in &expected_weights {
                        let m_idx = index[&(wd.name.clone(), TransformerTensorRole::Quant4M)];
                        let v_idx = index[&(wd.name.clone(), TransformerTensorRole::Quant4V)];
                        let m_slice =
                            self.resolve_slice(&wd.name, TransformerTensorRole::Quant4M)?;
                        let v_slice =
                            self.resolve_slice(&wd.name, TransformerTensorRole::Quant4V)?;
                        upload_entry(
                            self.arena.arena(),
                            &mut file,
                            &mut staging,
                            &header.tensors[m_idx],
                            m_slice,
                        )?;
                        upload_entry(
                            self.arena.arena(),
                            &mut file,
                            &mut staging,
                            &header.tensors[v_idx],
                            v_slice,
                        )?;
                    }
                }
                OptimizerKind::AdamW8BitCpuOffload | OptimizerKind::AdamW4BitCpuOffload => {
                    let (m_role, v_role) = if self.cfg.optimizer_kind.is_8bit() {
                        (
                            TransformerTensorRole::Quant8M,
                            TransformerTensorRole::Quant8V,
                        )
                    } else {
                        (
                            TransformerTensorRole::Quant4M,
                            TransformerTensorRole::Quant4V,
                        )
                    };
                    let mut v_staging = vec![0u8; max_len];
                    for wd in &expected_weights {
                        let (bufs, _) = self.resolve_param(&wd.name)?;
                        let m_entry = &header.tensors[index[&(wd.name.clone(), m_role)]];
                        let v_entry = &header.tensors[index[&(wd.name.clone(), v_role)]];
                        let m_len = m_entry.byte_len as usize;
                        let v_len = v_entry.byte_len as usize;
                        file.seek(SeekFrom::Start(m_entry.byte_offset))?;
                        file.read_exact(&mut staging[..m_len])?;
                        file.seek(SeekFrom::Start(v_entry.byte_offset))?;
                        file.read_exact(&mut v_staging[..v_len])?;
                        let offload = self.offload_mut().ok_or_else(|| {
                            CodegenError::Checkpoint(
                                "CPU-offloaded optimizer unavailable during load".into(),
                            )
                        })?;
                        offload.upload_canonical_state(
                            bufs.param_id,
                            &staging[..m_len],
                            &v_staging[..v_len],
                        )?;
                    }
                }
                OptimizerKind::Adafactor => {
                    for wd in &expected_weights {
                        let (bufs, _) = self.resolve_param(&wd.name)?;
                        if bufs.v.len > 0 {
                            let vr_idx =
                                index[&(wd.name.clone(), TransformerTensorRole::AdafactorVr)];
                            let vc_idx =
                                index[&(wd.name.clone(), TransformerTensorRole::AdafactorVc)];
                            upload_entry(
                                self.arena.arena(),
                                &mut file,
                                &mut staging,
                                &header.tensors[vr_idx],
                                bufs.m,
                            )?;
                            upload_entry(
                                self.arena.arena(),
                                &mut file,
                                &mut staging,
                                &header.tensors[vc_idx],
                                bufs.v,
                            )?;
                        } else {
                            let v_idx =
                                index[&(wd.name.clone(), TransformerTensorRole::AdafactorV)];
                            upload_entry(
                                self.arena.arena(),
                                &mut file,
                                &mut staging,
                                &header.tensors[v_idx],
                                bufs.m,
                            )?;
                        }
                    }
                }
            }
            true
        } else {
            if options.zero_optimizer_if_missing {
                self.zero_optimizer_states(stream)?;
            }
            false
        };

        // Upload or zero persistent grads (gracefully skipped when streaming_optimizer == true)
        let loaded_grads =
            if options.load_grads && header.meta.include_grads && self.has_persistent_grads() {
                for wd in &expected_weights {
                    let g_idx = index[&(wd.name.clone(), TransformerTensorRole::Grad)];
                    let g_slice = self.resolve_slice(&wd.name, TransformerTensorRole::Grad)?;
                    upload_entry(
                        self.arena.arena(),
                        &mut file,
                        &mut staging,
                        &header.tensors[g_idx],
                        g_slice,
                    )?;
                }
                true
            } else {
                if options.zero_grads_if_missing && self.has_persistent_grads() {
                    self.zero_grads(stream)?;
                }
                false
            };

        let mode = header.mode();
        Ok(LoadedCheckpoint {
            header,
            mode,
            loaded_optimizer_state,
            loaded_grads,
        })
    }

    /// Loads a native binary checkpoint from `path` using default options (restores weights,
    /// AdamW `m`/`v` if present else zeroes them, and grads if present and supported).
    pub fn load_checkpoint(
        &mut self,
        path: impl AsRef<Path>,
        stream: &GpuStream,
    ) -> Result<LoadedCheckpoint> {
        self.load_checkpoint_with_options(path, LoadCheckpointOptions::default(), stream)
    }

    /// Loads only weights from a native checkpoint (weights-only or full training checkpoint) and
    /// zeroes optimizer states (and persistent gradients if present).
    pub fn load_weights(
        &mut self,
        path: impl AsRef<Path>,
        stream: &GpuStream,
    ) -> Result<LoadedCheckpoint> {
        self.load_checkpoint_with_options(path, LoadCheckpointOptions::weights_only(), stream)
    }
}

/// Validates that `bytes` can be decoded as a planar `Q4Block` tensor of `(numel, group_size)` and
/// returns its [`xla_ir::Q4Layout`].
pub fn q4_expected_bytes(numel: usize, group_size: usize) -> Result<usize> {
    Ok(q4_layout(numel, group_size)?.total_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_ieee_standard_test_vector() {
        assert_eq!(crc32(b""), 0x0000_0000);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_ne!(crc32(b"XLA1080C"), crc32(b"XLA1080D"));
    }
}
