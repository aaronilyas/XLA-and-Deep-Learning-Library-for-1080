//! Double-buffered asynchronous CPU-offloaded quantized AdamW optimizer engine
//! (`AdamW8BitCpuOffload` and `AdamW4BitCpuOffload`) over dedicated `Rx` (H2D),
//! `Compute`, and `Tx` (D2H) CUDA streams.
//!
//! # Architecture
//! - **Host DDR4 state ([`HostQuantParamState`])**: Stores each parameter's block-quantized
//!   `(m, v)` moments split into chunks of at most [`OFFLOAD_CHUNK_ELEMS`] (`16 Mi` elements,
//!   a multiple of both `256` and `128`). Every non-final chunk boundary is aligned to `256`
//!   elements (and therefore `128` elements and byte-aligned nibble pairs), enabling zero-shift
//!   stitching to/from canonical full-tensor [`QuantStateLayout`] buffers for checkpointing.
//! - **VRAM staging (Region 3)**: Two double-buffered `(m, v)` slots (`m_slot0`, `v_slot0`,
//!   `m_slot1`, `v_slot1`), each 256-byte aligned and sized for at most
//!   `min(max_param_numel, OFFLOAD_CHUNK_ELEMS)`.
//! - **Pinned host DMA staging**: Four pairs of page-locked buffers (`h2d_m[2]`, `h2d_v[2]`,
//!   `d2h_m[2]`, `d2h_v[2]`) acquired from a [`PinnedBufferPool`] for zero-copy PCIe DMA overlap.
//! - **3-stream event synchronization**:
//!   - `Rx` (`ctx.rx_stream()`): H2D prefetch into `vram_{m,v}[slot]`, records `rx_done[slot]`.
//!   - `Compute` (`ctx.compute_stream()`): waits `rx_done[slot]`, executes the fused 8-bit or
//!     4-bit AdamW kernel in-place on `[elem_offset .. elem_offset + chunk_numel)`, records
//!     `comp_done[slot]`.
//!   - `Tx` (`ctx.tx_stream()`): waits `comp_done[slot]`, D2H writeback into `d2h_{m,v}[slot]`,
//!     records `tx_done[slot]`.

use xla_runtime::{
    BufferSlice, DeviceContext, GpuEvent, JitStats, PinnedBufferPool, PooledPinnedBuffer,
    VramArena, DEFAULT_ALIGN,
};

use crate::arch::{OccupancyInfo, TargetArch};
use crate::error::{CodegenError, Result};
use crate::optimizer::{AdamWParams, AdamWQ4Config, OptimizerKind};
use crate::optimizer_quant::{
    quant4_layout, quant8_layout, AdamW4BitF32Kernel, AdamW4BitQ4Kernel, AdamW8BitF32Kernel,
    AdamW8BitQ4Kernel, AdamWQuantF32LaunchArgs, AdamWQuantQ4LaunchArgs, QuantStateLayout,
};

/// Maximum number of scalar elements per offloaded optimizer chunk (`16,777,216` elements).
///
/// A multiple of both `256` (8-bit block size) and `128` (4-bit block size), as well as all
/// supported Q4 weight group sizes (`2..=128`). Occupies ~32.5 MiB per `(m, v)` slot for 8-bit
/// states and ~17.0 MiB per `(m, v)` slot for 4-bit states.
pub const OFFLOAD_CHUNK_ELEMS: usize = 16 * 1024 * 1024;

// ============================================================================
// Layout & Byte-Budget Helpers
// ============================================================================

#[inline]
fn align_up_256(bytes: usize) -> Result<usize> {
    let mask = DEFAULT_ALIGN - 1;
    bytes
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| CodegenError::InvalidConfig("256B alignment byte size overflow".into()))
}

/// Returns the planar quantized state layout for a CPU-offloaded [`OptimizerKind`] and `numel`.
///
/// Accepts only [`OptimizerKind::AdamW8BitCpuOffload`] and [`OptimizerKind::AdamW4BitCpuOffload`].
pub fn offload_state_layout(kind: OptimizerKind, numel: usize) -> Result<QuantStateLayout> {
    match kind {
        OptimizerKind::AdamW8BitCpuOffload => Ok(quant8_layout(numel)),
        OptimizerKind::AdamW4BitCpuOffload => Ok(quant4_layout(numel)),
        other => Err(CodegenError::InvalidConfig(format!(
            "expected CPU-offloaded optimizer kind (AdamW8BitCpuOffload or AdamW4BitCpuOffload), got {other:?}"
        ))),
    }
}

/// Exact host DDR4 bytes allocated by [`HostQuantParamState`] for a parameter of `numel` elements
/// across chunks of [`OFFLOAD_CHUNK_ELEMS`].
pub fn offload_param_host_bytes(kind: OptimizerKind, numel: usize) -> Result<usize> {
    // Validate `kind` even when `numel == 0`.
    let _ = offload_state_layout(kind, 0)?;
    let mut total = 0usize;
    let mut offset = 0usize;
    while offset < numel {
        let chunk_numel = (numel - offset).min(OFFLOAD_CHUNK_ELEMS);
        let lay = offload_state_layout(kind, chunk_numel)?;
        let chunk_bytes = lay.total_bytes.checked_mul(2).ok_or_else(|| {
            CodegenError::InvalidConfig("offload_param_host_bytes chunk overflow".into())
        })?;
        total = total.checked_add(chunk_bytes).ok_or_else(|| {
            CodegenError::InvalidConfig("offload_param_host_bytes total overflow".into())
        })?;
        offset += chunk_numel;
    }
    Ok(total)
}

/// Exact 256-byte-aligned VRAM staging bytes required in Region 3 for 2 double-buffered staging
/// slots `(m_slot0, v_slot0, m_slot1, v_slot1)`, each holding up to
/// `min(max_param_numel, OFFLOAD_CHUNK_ELEMS)` elements.
pub fn offload_vram_staging_bytes(kind: OptimizerKind, max_param_numel: usize) -> Result<usize> {
    let chunk_elems = max_param_numel.min(OFFLOAD_CHUNK_ELEMS);
    let one_layout = offload_state_layout(kind, chunk_elems)?;
    let slot_stride = align_up_256(one_layout.total_bytes)?;
    slot_stride.checked_mul(4).ok_or_else(|| {
        CodegenError::InvalidConfig("offload_vram_staging_bytes total overflow".into())
    })
}

/// Exact logical pinned host staging bytes for 4 `(m, v)` staging buffer pairs (2 H2D + 2 D2H),
/// i.e. `4 * 2 * offload_state_layout(kind, min(max_param_numel, OFFLOAD_CHUNK_ELEMS))?.total_bytes`.
///
/// Note: [`PinnedBufferPool`] rounds each underlying `cuMemHostAlloc` bucket up to the next
/// power of two (minimum `4096` bytes), so physical page-locked memory may exceed this logical
/// total by up to ~2x.
pub fn offload_host_staging_bytes(kind: OptimizerKind, max_param_numel: usize) -> Result<usize> {
    let chunk_elems = max_param_numel.min(OFFLOAD_CHUNK_ELEMS);
    let one_layout = offload_state_layout(kind, chunk_elems)?;
    let pair_bytes = one_layout.total_bytes.checked_mul(2).ok_or_else(|| {
        CodegenError::InvalidConfig("offload_host_staging_bytes pair overflow".into())
    })?;
    pair_bytes.checked_mul(4).ok_or_else(|| {
        CodegenError::InvalidConfig("offload_host_staging_bytes total overflow".into())
    })
}

// ============================================================================
// Chunked Host Quantized State
// ============================================================================

/// Single chunk of host-resident quantized `(m, v)` optimizer state covering
/// `[elem_offset .. elem_offset + chunk_numel)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostQuantChunk {
    /// Starting scalar element index within the parent parameter (aligned to `block_size`).
    pub elem_offset: usize,
    /// Number of logical elements in this chunk.
    pub chunk_numel: usize,
    /// Planar quantized first-moment buffer (`offload_state_layout(kind, chunk_numel).total_bytes`).
    pub m: Vec<u8>,
    /// Planar quantized second-moment buffer (`offload_state_layout(kind, chunk_numel).total_bytes`).
    pub v: Vec<u8>,
}

/// Host-resident quantized `(m, v)` optimizer state for one parameter, partitioned into chunks
/// of at most [`OFFLOAD_CHUNK_ELEMS`] elements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostQuantParamState {
    /// Total logical element count of the parameter.
    pub numel: usize,
    /// Contiguous non-overlapping chunks covering `0..numel`.
    pub chunks: Vec<HostQuantChunk>,
}

impl HostQuantParamState {
    /// Creates a zero-initialized [`HostQuantParamState`] split into [`OFFLOAD_CHUNK_ELEMS`] chunks.
    pub fn new(kind: OptimizerKind, numel: usize) -> Result<Self> {
        Self::new_with_chunk_elems(kind, numel, OFFLOAD_CHUNK_ELEMS)
    }

    /// Creates a zero-initialized [`HostQuantParamState`] with a custom `chunk_elems` ceiling
    /// (must be non-zero and a multiple of the optimizer's quantization block size).
    pub fn new_with_chunk_elems(
        kind: OptimizerKind,
        numel: usize,
        chunk_elems: usize,
    ) -> Result<Self> {
        let block_size = offload_state_layout(kind, 0)?.block_size;
        if chunk_elems == 0 || !chunk_elems.is_multiple_of(block_size) {
            return Err(CodegenError::InvalidConfig(format!(
                "HostQuantParamState chunk_elems ({chunk_elems}) must be > 0 and a multiple of block_size ({block_size})"
            )));
        }

        let num_chunks = numel.div_ceil(chunk_elems);
        let mut chunks = Vec::with_capacity(num_chunks);
        let mut offset = 0usize;
        while offset < numel {
            let chunk_numel = (numel - offset).min(chunk_elems);
            let lay = offload_state_layout(kind, chunk_numel)?;
            chunks.push(HostQuantChunk {
                elem_offset: offset,
                chunk_numel,
                m: vec![0u8; lay.total_bytes],
                v: vec![0u8; lay.total_bytes],
            });
            offset += chunk_numel;
        }
        Ok(Self { numel, chunks })
    }

    /// Total heap bytes owned by this parameter's host `(m, v)` chunks.
    #[inline]
    pub fn host_bytes(&self) -> usize {
        self.chunks.iter().map(|c| c.m.len() + c.v.len()).sum()
    }

    /// Zeroes all chunk `(m, v)` buffers in-place without reallocating.
    pub fn zero(&mut self) {
        for chunk in &mut self.chunks {
            chunk.m.fill(0);
            chunk.v.fill(0);
        }
    }

    /// Stitches all chunked planar `(m, v)` buffers into a single canonical full-tensor
    /// `quant8_layout(self.numel)` or `quant4_layout(self.numel)` `(m, v)` byte pair.
    pub fn to_canonical_bytes(&self, kind: OptimizerKind) -> (Vec<u8>, Vec<u8>) {
        let is_4bit = match kind {
            OptimizerKind::AdamW8Bit | OptimizerKind::AdamW8BitCpuOffload => false,
            OptimizerKind::AdamW4Bit | OptimizerKind::AdamW4BitCpuOffload => true,
            other => panic!(
                "HostQuantParamState::to_canonical_bytes requires 8-bit or 4-bit AdamW kind, got {other:?}"
            ),
        };
        let full_lay = if is_4bit {
            quant4_layout(self.numel)
        } else {
            quant8_layout(self.numel)
        };

        let mut full_m = vec![0u8; full_lay.total_bytes];
        let mut full_v = vec![0u8; full_lay.total_bytes];

        for chunk in &self.chunks {
            let c_lay = if is_4bit {
                quant4_layout(chunk.chunk_numel)
            } else {
                quant8_layout(chunk.chunk_numel)
            };
            debug_assert!(chunk.elem_offset.is_multiple_of(c_lay.block_size));
            debug_assert_eq!(chunk.m.len(), c_lay.total_bytes);
            debug_assert_eq!(chunk.v.len(), c_lay.total_bytes);

            let data_off = if is_4bit {
                debug_assert!(chunk.elem_offset.is_multiple_of(2));
                chunk.elem_offset / 2
            } else {
                chunk.elem_offset
            };
            full_m[data_off..data_off + c_lay.data_bytes]
                .copy_from_slice(&chunk.m[..c_lay.data_bytes]);
            full_v[data_off..data_off + c_lay.data_bytes]
                .copy_from_slice(&chunk.v[..c_lay.data_bytes]);

            let scale_byte_off = full_lay.scales_offset + (chunk.elem_offset / c_lay.block_size) * 4;
            let scale_bytes = c_lay.num_blocks * 4;
            full_m[scale_byte_off..scale_byte_off + scale_bytes]
                .copy_from_slice(&chunk.m[c_lay.scales_offset..c_lay.scales_offset + scale_bytes]);
            full_v[scale_byte_off..scale_byte_off + scale_bytes]
                .copy_from_slice(&chunk.v[c_lay.scales_offset..c_lay.scales_offset + scale_bytes]);
        }

        (full_m, full_v)
    }

    /// Splits a canonical full-tensor `(m_full, v_full)` byte pair into this parameter's chunks.
    pub fn from_canonical_bytes(
        &mut self,
        kind: OptimizerKind,
        m_full: &[u8],
        v_full: &[u8],
    ) -> Result<()> {
        let full_lay = offload_state_layout(kind, self.numel)?;
        if m_full.len() != full_lay.total_bytes || v_full.len() != full_lay.total_bytes {
            return Err(CodegenError::InvalidLaunch(format!(
                "HostQuantParamState::from_canonical_bytes length mismatch for numel={}: expected {} bytes, got m={}, v={}",
                self.numel,
                full_lay.total_bytes,
                m_full.len(),
                v_full.len()
            )));
        }

        let is_4bit = kind.is_4bit();
        for chunk in &mut self.chunks {
            let c_lay = offload_state_layout(kind, chunk.chunk_numel)?;
            if chunk.m.len() != c_lay.total_bytes || chunk.v.len() != c_lay.total_bytes {
                return Err(CodegenError::InvalidConfig(format!(
                    "HostQuantParamState chunk buffer length mismatch: expected {}, got m={}, v={}",
                    c_lay.total_bytes,
                    chunk.m.len(),
                    chunk.v.len()
                )));
            }
            if !chunk.elem_offset.is_multiple_of(c_lay.block_size) {
                return Err(CodegenError::InvalidConfig(format!(
                    "HostQuantParamState chunk elem_offset ({}) not aligned to block_size ({})",
                    chunk.elem_offset, c_lay.block_size
                )));
            }

            let data_off = if is_4bit {
                chunk.elem_offset / 2
            } else {
                chunk.elem_offset
            };
            chunk.m[..c_lay.data_bytes]
                .copy_from_slice(&m_full[data_off..data_off + c_lay.data_bytes]);
            chunk.v[..c_lay.data_bytes]
                .copy_from_slice(&v_full[data_off..data_off + c_lay.data_bytes]);

            // Zero inter-region 16B alignment padding bytes.
            chunk.m[c_lay.data_bytes..c_lay.scales_offset].fill(0);
            chunk.v[c_lay.data_bytes..c_lay.scales_offset].fill(0);

            let scale_byte_off = full_lay.scales_offset + (chunk.elem_offset / c_lay.block_size) * 4;
            let scale_bytes = c_lay.num_blocks * 4;
            chunk.m[c_lay.scales_offset..c_lay.scales_offset + scale_bytes]
                .copy_from_slice(&m_full[scale_byte_off..scale_byte_off + scale_bytes]);
            chunk.v[c_lay.scales_offset..c_lay.scales_offset + scale_bytes]
                .copy_from_slice(&v_full[scale_byte_off..scale_byte_off + scale_bytes]);
        }

        Ok(())
    }
}

// ============================================================================
// Double-Buffered Async CPU Offload Optimizer Engine
// ============================================================================

#[derive(Debug)]
enum OffloadKernels {
    Bit8 {
        f32_k: AdamW8BitF32Kernel,
        q4_k: AdamW8BitQ4Kernel,
    },
    Bit4 {
        f32_k: AdamW4BitF32Kernel,
        q4_k: AdamW4BitQ4Kernel,
    },
}

/// Double-buffered asynchronous CPU-offloaded quantized AdamW engine operating across
/// `ctx.rx_stream()` (H2D), `ctx.compute_stream()` (kernel), and `ctx.tx_stream()` (D2H).
#[derive(Debug)]
pub struct CpuOffloadOptimizer {
    kind: OptimizerKind,
    chunk_elems: usize,
    one_buf_bytes: usize,
    vram_m: [BufferSlice; 2],
    vram_v: [BufferSlice; 2],
    // Pinned buffers are declared before `_pool` so they return to the pool on Drop before
    // `_pool` drops.
    h2d_m: [PooledPinnedBuffer; 2],
    h2d_v: [PooledPinnedBuffer; 2],
    d2h_m: [PooledPinnedBuffer; 2],
    d2h_v: [PooledPinnedBuffer; 2],
    _pool: PinnedBufferPool,
    rx_done: [GpuEvent; 2],
    comp_done: [GpuEvent; 2],
    tx_done: [GpuEvent; 2],
    slot_tx_in_flight: [bool; 2],
    slot_rx_in_flight: [bool; 2],
    slot_pending_writeback: [Option<(usize, usize)>; 2],
    prefetched: Option<(usize, usize, usize)>,
    next_slot: usize,
    params: Vec<HostQuantParamState>,
    host_opt_bytes: usize,
    host_staging_bytes: usize,
    kernels: OffloadKernels,
}

impl CpuOffloadOptimizer {
    /// Creates a new double-buffered CPU-offloaded quantized AdamW engine.
    ///
    /// - Validates `kind.is_cpu_offloaded()`, host RAM cap (`max_host_ram_bytes`) before
    ///   allocating any host state, and `staging_vram.len >= offload_vram_staging_bytes(...)`.
    /// - Acquires 4 pinned staging pairs (`h2d_m`, `h2d_v`, `d2h_m`, `d2h_v`) from a
    ///   [`PinnedBufferPool`], creates 6 lightweight [`GpuEvent`]s, compiles the 8-bit or 4-bit
    ///   FP32 + Q4 kernels, and allocates zero-initialized host states for every parameter.
    pub fn new(
        ctx: &DeviceContext,
        kind: OptimizerKind,
        q4_group_size: usize,
        arch: TargetArch,
        param_numels: &[usize],
        staging_vram: BufferSlice,
        max_host_ram_bytes: Option<usize>,
    ) -> Result<Self> {
        if !kind.is_cpu_offloaded() {
            return Err(CodegenError::InvalidConfig(format!(
                "CpuOffloadOptimizer requires AdamW8BitCpuOffload or AdamW4BitCpuOffload, got {kind:?}"
            )));
        }

        for (pid, &numel) in param_numels.iter().enumerate() {
            if u32::try_from(numel).is_err() {
                return Err(CodegenError::InvalidConfig(format!(
                    "CpuOffloadOptimizer param {pid} numel ({numel}) exceeds u32::MAX"
                )));
            }
        }

        let mut host_opt_bytes = 0usize;
        for &numel in param_numels {
            let p_bytes = offload_param_host_bytes(kind, numel)?;
            host_opt_bytes = host_opt_bytes.checked_add(p_bytes).ok_or_else(|| {
                CodegenError::InvalidConfig("CpuOffloadOptimizer host_opt_bytes overflow".into())
            })?;
        }

        let max_param_numel = param_numels.iter().copied().max().unwrap_or(0);
        let host_staging_bytes = offload_host_staging_bytes(kind, max_param_numel)?;
        if let Some(cap) = max_host_ram_bytes {
            let required = host_opt_bytes
                .checked_add(host_staging_bytes)
                .ok_or_else(|| {
                    CodegenError::InvalidConfig(
                        "CpuOffloadOptimizer total host RAM requirement overflow".into(),
                    )
                })?;
            if required > cap {
                return Err(CodegenError::InvalidConfig(format!(
                    "CpuOffloadOptimizer host RAM requirement ({required} bytes = {host_opt_bytes} state + {host_staging_bytes} staging) exceeds max_host_ram_bytes cap ({cap} bytes)"
                )));
            }
        }

        let need_vram = offload_vram_staging_bytes(kind, max_param_numel)?;
        if staging_vram.len < need_vram {
            return Err(CodegenError::InvalidConfig(format!(
                "CpuOffloadOptimizer staging_vram too small: need {need_vram} bytes, got {}",
                staging_vram.len
            )));
        }

        let eff_chunk_elems = max_param_numel.min(OFFLOAD_CHUNK_ELEMS);
        let chunk_elems = eff_chunk_elems.max(1);
        let one_buf_bytes = offload_state_layout(kind, eff_chunk_elems)?.total_bytes;
        let slot_stride = align_up_256(one_buf_bytes)?;

        let vram_m = [
            staging_vram.subslice(0, one_buf_bytes)?,
            staging_vram.subslice(slot_stride * 2, one_buf_bytes)?,
        ];
        let vram_v = [
            staging_vram.subslice(slot_stride, one_buf_bytes)?,
            staging_vram.subslice(slot_stride * 3, one_buf_bytes)?,
        ];

        let pool = PinnedBufferPool::new(ctx);
        let h2d_m = [pool.acquire(one_buf_bytes)?, pool.acquire(one_buf_bytes)?];
        let h2d_v = [pool.acquire(one_buf_bytes)?, pool.acquire(one_buf_bytes)?];
        let d2h_m = [pool.acquire(one_buf_bytes)?, pool.acquire(one_buf_bytes)?];
        let d2h_v = [pool.acquire(one_buf_bytes)?, pool.acquire(one_buf_bytes)?];

        let rx_done = [ctx.create_event()?, ctx.create_event()?];
        let comp_done = [ctx.create_event()?, ctx.create_event()?];
        let tx_done = [ctx.create_event()?, ctx.create_event()?];

        let q4_cfg = AdamWQ4Config {
            group_size: q4_group_size,
            arch,
        };
        let kernels = match kind {
            OptimizerKind::AdamW8BitCpuOffload => OffloadKernels::Bit8 {
                f32_k: AdamW8BitF32Kernel::compile(ctx, arch)?,
                q4_k: AdamW8BitQ4Kernel::compile(ctx, q4_cfg)?,
            },
            OptimizerKind::AdamW4BitCpuOffload => OffloadKernels::Bit4 {
                f32_k: AdamW4BitF32Kernel::compile(ctx, arch)?,
                q4_k: AdamW4BitQ4Kernel::compile(ctx, q4_cfg)?,
            },
            _ => unreachable!("kind validated as CPU-offloaded above"),
        };

        let mut params = Vec::with_capacity(param_numels.len());
        for &numel in param_numels {
            params.push(HostQuantParamState::new(kind, numel)?);
        }

        Ok(Self {
            kind,
            chunk_elems,
            one_buf_bytes,
            vram_m,
            vram_v,
            h2d_m,
            h2d_v,
            d2h_m,
            d2h_v,
            _pool: pool,
            rx_done,
            comp_done,
            tx_done,
            slot_tx_in_flight: [false, false],
            slot_rx_in_flight: [false, false],
            slot_pending_writeback: [None, None],
            prefetched: None,
            next_slot: 0,
            params,
            host_opt_bytes,
            host_staging_bytes,
            kernels,
        })
    }

    /// Optimizer variant (`AdamW8BitCpuOffload` or `AdamW4BitCpuOffload`).
    #[inline]
    pub fn kind(&self) -> OptimizerKind {
        self.kind
    }

    /// Number of parameters managed by this optimizer.
    #[inline]
    pub fn num_params(&self) -> usize {
        self.params.len()
    }

    /// Effective per-slot chunk element ceiling (`max_param_numel.min(OFFLOAD_CHUNK_ELEMS).max(1)`).
    #[inline]
    pub fn chunk_elems(&self) -> usize {
        self.chunk_elems
    }

    /// Exact byte size of one VRAM staging buffer (`m` or `v` for one slot).
    #[inline]
    pub fn one_buf_bytes(&self) -> usize {
        self.one_buf_bytes
    }

    /// Total host DDR4 bytes allocated for quantized `(m, v)` optimizer states across all parameters.
    #[inline]
    pub fn host_opt_bytes(&self) -> usize {
        self.host_opt_bytes
    }

    /// Exact logical pinned host staging bytes for the 4 `(m, v)` DMA buffer pairs.
    #[inline]
    pub fn host_staging_bytes(&self) -> usize {
        self.host_staging_bytes
    }

    /// Returns `(kernel_name, jit_stats, occupancy, smem_bytes)` for the compiled FP32 and Q4
    /// quantized-state AdamW kernels.
    pub fn kernel_jit_stats(&self) -> [(&'static str, &JitStats, Option<OccupancyInfo>, u32); 2] {
        match &self.kernels {
            OffloadKernels::Bit8 { f32_k, q4_k } => [
                ("adamw_8bit_f32", f32_k.jit_stats(), f32_k.occupancy(), 64),
                (
                    "adamw_8bit_q4",
                    q4_k.jit_stats(),
                    q4_k.occupancy(),
                    if q4_k.group_size() >= 64 { 96 } else { 64 },
                ),
            ],
            OffloadKernels::Bit4 { f32_k, q4_k } => [
                ("adamw_4bit_f32", f32_k.jit_stats(), f32_k.occupancy(), 64),
                (
                    "adamw_4bit_q4",
                    q4_k.jit_stats(),
                    q4_k.occupancy(),
                    if q4_k.group_size() >= 64 { 96 } else { 64 },
                ),
            ],
        }
    }

    fn validate_param_id(&self, param_id: usize) -> Result<()> {
        if param_id >= self.params.len() {
            return Err(CodegenError::InvalidLaunch(format!(
                "CpuOffloadOptimizer param_id {param_id} out of bounds (num_params={})",
                self.params.len()
            )));
        }
        Ok(())
    }

    /// Completes any pending D2H writeback in `slot`, copying updated `(m, v)` bytes from pinned
    /// host memory back into `self.params[param_id].chunks[chunk_idx]`.
    fn drain_slot_writeback(&mut self, slot: usize) -> Result<()> {
        if let Some((wb_pid, wb_cidx)) = self.slot_pending_writeback[slot] {
            self.tx_done[slot].synchronize()?;
            self.slot_tx_in_flight[slot] = false;
            self.slot_pending_writeback[slot] = None;
            let chunk = &mut self.params[wb_pid].chunks[wb_cidx];
            chunk.m.copy_from_slice(self.d2h_m[slot].as_slice());
            chunk.v.copy_from_slice(self.d2h_v[slot].as_slice());
        } else if self.slot_tx_in_flight[slot] {
            self.tx_done[slot].synchronize()?;
            self.slot_tx_in_flight[slot] = false;
        }
        Ok(())
    }

    /// Enqueues an asynchronous H2D prefetch of `(param_id, chunk_idx)` into `self.next_slot`
    /// on `ctx.rx_stream()` if it is not already prefetched.
    fn prefetch_chunk(
        &mut self,
        ctx: &DeviceContext,
        arena: &VramArena,
        param_id: usize,
        chunk_idx: usize,
    ) -> Result<()> {
        self.validate_param_id(param_id)?;
        if chunk_idx >= self.params[param_id].chunks.len() {
            return Err(CodegenError::InvalidLaunch(format!(
                "CpuOffloadOptimizer chunk_idx {chunk_idx} out of bounds for param {param_id} (num_chunks={})",
                self.params[param_id].chunks.len()
            )));
        }

        if let Some((p, c, _)) = self.prefetched {
            if p == param_id && c == chunk_idx {
                return Ok(());
            }
            // Discard stale unused prefetch; its `slot_rx_in_flight` flag remains armed so the
            // slot will be synchronized before reuse.
            self.prefetched = None;
        }

        let slot = self.next_slot;

        // 1. Ensure any previous H2D from `h2d_{m,v}[slot]` has completed before CPU overwrites it.
        if self.slot_rx_in_flight[slot] {
            self.rx_done[slot].synchronize()?;
            self.slot_rx_in_flight[slot] = false;
        }

        // 2. Drain any pending D2H writeback occupying `slot` (frees `vram_{m,v}[slot]` and
        //    commits updated bytes back to host DDR4).
        self.drain_slot_writeback(slot)?;

        // 3. If the *other* slot holds an uncommitted writeback for this exact `(param_id, chunk_idx)`
        //    (e.g., stepping the same single-chunk parameter twice without an intervening flush),
        //    commit it before reading from `self.params`.
        let other = slot ^ 1;
        if self.slot_pending_writeback[other] == Some((param_id, chunk_idx)) {
            self.drain_slot_writeback(other)?;
        }

        // 4. Defensive GPU-side guard if `slot_tx_in_flight[slot]` were ever still set.
        if self.slot_tx_in_flight[slot] {
            ctx.rx_stream().wait_event(&self.tx_done[slot])?;
        }

        let chunk_bytes = self.params[param_id].chunks[chunk_idx].m.len();
        debug_assert_eq!(chunk_bytes, self.params[param_id].chunks[chunk_idx].v.len());
        if chunk_bytes > self.one_buf_bytes {
            return Err(CodegenError::InvalidLaunch(format!(
                "chunk bytes ({chunk_bytes}) exceeds staging slot capacity ({})",
                self.one_buf_bytes
            )));
        }

        let dst_m = self.vram_m[slot].subslice(0, chunk_bytes)?;
        let dst_v = self.vram_v[slot].subslice(0, chunk_bytes)?;

        {
            let chunk = &self.params[param_id].chunks[chunk_idx];
            self.h2d_m[slot].copy_from_slice(&chunk.m)?;
            self.h2d_v[slot].copy_from_slice(&chunk.v)?;
        }

        let rx = ctx.rx_stream();
        // SAFETY: `h2d_m[slot]` and `h2d_v[slot]` remain owned by `self` and will not be mutated
        // or dropped until `rx_done[slot]` is synchronized (enforced on reuse, flush, and Drop).
        unsafe {
            arena.copy_htod_pinned_async(dst_m, &self.h2d_m[slot], rx)?;
            arena.copy_htod_pinned_async(dst_v, &self.h2d_v[slot], rx)?;
        }
        self.rx_done[slot].record(rx)?;
        self.slot_rx_in_flight[slot] = true;
        self.prefetched = Some((param_id, chunk_idx, slot));
        self.next_slot = slot ^ 1;
        Ok(())
    }

    /// Asynchronously prefetches chunk `0` of `param_id` onto `ctx.rx_stream()` into the next
    /// available VRAM staging slot (no-op if already prefetched or if `param_id` has 0 elements).
    pub fn prefetch_param(
        &mut self,
        ctx: &DeviceContext,
        arena: &VramArena,
        param_id: usize,
    ) -> Result<()> {
        self.validate_param_id(param_id)?;
        if self.params[param_id].chunks.is_empty() {
            return Ok(());
        }
        self.prefetch_chunk(ctx, arena, param_id, 0)
    }

    /// Executes an AdamW optimizer update for all chunks of `param_id` using double-buffered
    /// `Rx` (H2D) / `Compute` / `Tx` (D2H) pipelining.
    ///
    /// - Reuses an already-prefetched chunk `(param_id, chunk_idx, slot)` when available.
    /// - For multi-chunk parameters, overlaps `Rx` prefetch of `chunk_idx + 1` into `slot ^ 1`
    ///   with `Compute` and `Tx` of `chunk_idx` on `slot`.
    /// - After enqueueing the final chunk on `Compute` and `Tx`, starts an asynchronous `Rx`
    ///   prefetch of `next_prefetch_param_id` (if `Some`) to hide PCIe latency behind the next
    ///   backward GEMMs.
    #[allow(clippy::too_many_arguments)]
    pub fn step_param(
        &mut self,
        ctx: &DeviceContext,
        arena: &VramArena,
        param_id: usize,
        w: BufferSlice,
        grad: BufferSlice,
        is_q4: bool,
        opt: AdamWParams,
        next_prefetch_param_id: Option<usize>,
    ) -> Result<()> {
        self.validate_param_id(param_id)?;
        opt.validate()?;

        let total_numel = self.params[param_id].numel;
        let num_chunks = self.params[param_id].chunks.len();

        for chunk_idx in 0..num_chunks {
            let slot = match self.prefetched {
                Some((p, c, s)) if p == param_id && c == chunk_idx => {
                    self.prefetched = None;
                    s
                }
                _ => {
                    self.prefetch_chunk(ctx, arena, param_id, chunk_idx)?;
                    match self.prefetched.take() {
                        Some((p, c, s)) if p == param_id && c == chunk_idx => s,
                        _ => unreachable!("prefetch_chunk must populate prefetched slot"),
                    }
                }
            };
            self.next_slot = slot ^ 1;

            let (elem_offset, chunk_numel, chunk_bytes) = {
                let c = &self.params[param_id].chunks[chunk_idx];
                (c.elem_offset, c.chunk_numel, c.m.len())
            };

            let stage_m = self.vram_m[slot].subslice(0, chunk_bytes)?;
            let stage_v = self.vram_v[slot].subslice(0, chunk_bytes)?;

            // Compute stream waits for H2D on `slot`, updates `w` and `(m, v)` in-place, and
            // records `comp_done[slot]`.
            let compute = ctx.compute_stream();
            compute.wait_event(&self.rx_done[slot])?;

            if is_q4 {
                let args = AdamWQuantQ4LaunchArgs {
                    w_q4: w,
                    grad,
                    m_q: stage_m,
                    v_q: stage_v,
                    numel: chunk_numel as u32,
                    elem_offset: elem_offset as u32,
                    w_total_numel: total_numel as u32,
                    params: opt,
                };
                match &self.kernels {
                    OffloadKernels::Bit8 { q4_k, .. } => q4_k.launch(arena, compute, &args)?,
                    OffloadKernels::Bit4 { q4_k, .. } => q4_k.launch(arena, compute, &args)?,
                }
            } else {
                let args = AdamWQuantF32LaunchArgs {
                    w,
                    grad,
                    m_q: stage_m,
                    v_q: stage_v,
                    numel: chunk_numel as u32,
                    elem_offset: elem_offset as u32,
                    params: opt,
                };
                match &self.kernels {
                    OffloadKernels::Bit8 { f32_k, .. } => f32_k.launch(arena, compute, &args)?,
                    OffloadKernels::Bit4 { f32_k, .. } => f32_k.launch(arena, compute, &args)?,
                }
            }
            self.comp_done[slot].record(compute)?;

            // Tx stream waits for Compute on `slot`, copies updated `(m, v)` into `d2h_{m,v}[slot]`,
            // and records `tx_done[slot]`.
            self.d2h_m[slot].set_len(chunk_bytes)?;
            self.d2h_v[slot].set_len(chunk_bytes)?;
            let tx = ctx.tx_stream();
            tx.wait_event(&self.comp_done[slot])?;
            // SAFETY: `d2h_m[slot]` and `d2h_v[slot]` will not be read, modified, or dropped until
            // `tx_done[slot]` is synchronized in `drain_slot_writeback` / `flush_writebacks` / `Drop`.
            unsafe {
                arena.copy_dtoh_pinned_async(&mut self.d2h_m[slot], stage_m, tx)?;
                arena.copy_dtoh_pinned_async(&mut self.d2h_v[slot], stage_v, tx)?;
            }
            self.tx_done[slot].record(tx)?;
            self.slot_pending_writeback[slot] = Some((param_id, chunk_idx));
            self.slot_tx_in_flight[slot] = true;

            // Immediately prefetch the next chunk of this parameter into `slot ^ 1` while Compute
            // and Tx process `slot`.
            if chunk_idx + 1 < num_chunks {
                self.prefetch_chunk(ctx, arena, param_id, chunk_idx + 1)?;
            }
        }

        if let Some(next_pid) = next_prefetch_param_id {
            self.prefetch_param(ctx, arena, next_pid)?;
        }

        Ok(())
    }

    /// Synchronizes all in-flight D2H writebacks into host DDR4 state and waits for any unused
    /// in-flight H2D prefetches, leaving both staging slots idle.
    pub fn flush_writebacks(&mut self) -> Result<()> {
        for slot in 0..2 {
            self.drain_slot_writeback(slot)?;
            if self.slot_rx_in_flight[slot] {
                self.rx_done[slot].synchronize()?;
                self.slot_rx_in_flight[slot] = false;
            }
        }
        self.prefetched = None;
        Ok(())
    }

    /// Waits for any in-flight transfers, clears all pending pipeline flags, and zeroes every
    /// host `(m, v)` buffer in-place.
    pub fn zero_all_states(&mut self) {
        for slot in 0..2 {
            if self.slot_rx_in_flight[slot] {
                let _ = self.rx_done[slot].synchronize();
                self.slot_rx_in_flight[slot] = false;
            }
            if self.slot_tx_in_flight[slot] {
                let _ = self.tx_done[slot].synchronize();
                self.slot_tx_in_flight[slot] = false;
            }
            self.slot_pending_writeback[slot] = None;
        }
        self.prefetched = None;
        self.next_slot = 0;
        for state in &mut self.params {
            state.zero();
        }
    }

    /// Reads canonical full-tensor `(m, v)` planar bytes for `param_id` without requiring `&mut self`.
    ///
    /// Returns an error if asynchronous writebacks have not been flushed (all public
    /// `Transformer4BitEngine::train_step*` entrypoints flush writebacks before returning).
    pub fn read_canonical_state(&self, param_id: usize) -> Result<(Vec<u8>, Vec<u8>)> {
        self.validate_param_id(param_id)?;
        if self.slot_pending_writeback.iter().any(Option::is_some) {
            return Err(CodegenError::InvalidLaunch(
                "CpuOffloadOptimizer::read_canonical_state called with pending writebacks; call flush_writebacks() first".into(),
            ));
        }
        Ok(self.params[param_id].to_canonical_bytes(self.kind))
    }

    /// Flushes all pending writebacks and returns the canonical full-tensor `(m, v)` planar bytes
    /// for `param_id`.
    pub fn download_canonical_state(&mut self, param_id: usize) -> Result<(Vec<u8>, Vec<u8>)> {
        self.validate_param_id(param_id)?;
        self.flush_writebacks()?;
        Ok(self.params[param_id].to_canonical_bytes(self.kind))
    }

    /// Flushes all pending writebacks, validates exact canonical byte lengths, and splits
    /// `(m_bytes, v_bytes)` into `param_id`'s host chunks.
    pub fn upload_canonical_state(
        &mut self,
        param_id: usize,
        m_bytes: &[u8],
        v_bytes: &[u8],
    ) -> Result<()> {
        self.validate_param_id(param_id)?;
        self.flush_writebacks()?;
        self.params[param_id].from_canonical_bytes(self.kind, m_bytes, v_bytes)
    }

    /// Returns the canonical full-tensor byte length of `m` (or `v`) for `param_id`.
    pub fn canonical_state_len(&self, param_id: usize) -> Result<usize> {
        self.validate_param_id(param_id)?;
        Ok(offload_state_layout(self.kind, self.params[param_id].numel)?.total_bytes)
    }
}

impl Drop for CpuOffloadOptimizer {
    fn drop(&mut self) {
        // Ensure no GPU DMA still references `h2d_{m,v}` or `d2h_{m,v}` before pinned buffers drop.
        for slot in 0..2 {
            if self.slot_rx_in_flight[slot] {
                let _ = self.rx_done[slot].synchronize();
                self.slot_rx_in_flight[slot] = false;
            }
            if self.slot_tx_in_flight[slot] {
                let _ = self.tx_done[slot].synchronize();
                self.slot_tx_in_flight[slot] = false;
            }
        }
    }
}

// ============================================================================
// Pure-CPU Unit Tests
// ============================================================================

#[cfg(test)]
mod cpu_tests {
    use super::*;
    use crate::optimizer_quant::{
        decode_q4_signed_host, decode_q4_unsigned_sqrt_host, decode_q8_signed_host,
        decode_q8_unsigned_sqrt_host, encode_q4_signed_host, encode_q4_unsigned_sqrt_host,
        encode_q8_signed_host, encode_q8_unsigned_sqrt_host,
    };

    fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(37).wrapping_add(seed * 101)) % 1009) as f32;
                (x / 504.0 - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn offload_layout_and_byte_budget_helpers() {
        // Reject non-offloaded optimizer kinds
        for bad in [
            OptimizerKind::AdamWFp32,
            OptimizerKind::AdamW8Bit,
            OptimizerKind::AdamW4Bit,
            OptimizerKind::Adafactor,
        ] {
            assert!(offload_state_layout(bad, 256).is_err());
            assert!(offload_param_host_bytes(bad, 0).is_err());
            assert!(offload_vram_staging_bytes(bad, 256).is_err());
            assert!(offload_host_staging_bytes(bad, 256).is_err());
        }

        for kind in [
            OptimizerKind::AdamW8BitCpuOffload,
            OptimizerKind::AdamW4BitCpuOffload,
        ] {
            // Zero elements
            assert_eq!(offload_param_host_bytes(kind, 0).unwrap(), 0);
            assert_eq!(offload_vram_staging_bytes(kind, 0).unwrap(), 0);
            assert_eq!(offload_host_staging_bytes(kind, 0).unwrap(), 0);

            // Single-chunk parameter matches HostQuantParamState exact allocation
            for &numel in &[1usize, 128, 256, 513, 4096] {
                let state = HostQuantParamState::new(kind, numel).unwrap();
                let expected = 2 * offload_state_layout(kind, numel).unwrap().total_bytes;
                assert_eq!(offload_param_host_bytes(kind, numel).unwrap(), expected);
                assert_eq!(state.host_bytes(), expected);

                let vram = offload_vram_staging_bytes(kind, numel).unwrap();
                assert!(vram.is_multiple_of(DEFAULT_ALIGN));
                let one = offload_state_layout(kind, numel).unwrap().total_bytes;
                let expected_vram = 4 * ((one + DEFAULT_ALIGN - 1) & !(DEFAULT_ALIGN - 1));
                assert_eq!(vram, expected_vram);

                let host_stage = offload_host_staging_bytes(kind, numel).unwrap();
                assert_eq!(host_stage, 4 * 2 * one);
            }

            // Multi-chunk host byte sum and staging clamp at OFFLOAD_CHUNK_ELEMS
            let tail = 513usize;
            let big_numel = OFFLOAD_CHUNK_ELEMS + tail;
            let full_chunk = offload_state_layout(kind, OFFLOAD_CHUNK_ELEMS)
                .unwrap()
                .total_bytes;
            let tail_chunk = offload_state_layout(kind, tail).unwrap().total_bytes;
            assert_eq!(
                offload_param_host_bytes(kind, big_numel).unwrap(),
                2 * full_chunk + 2 * tail_chunk
            );
            assert_eq!(
                offload_vram_staging_bytes(kind, big_numel).unwrap(),
                offload_vram_staging_bytes(kind, OFFLOAD_CHUNK_ELEMS).unwrap()
            );
            assert_eq!(
                offload_host_staging_bytes(kind, big_numel).unwrap(),
                offload_host_staging_bytes(kind, OFFLOAD_CHUNK_ELEMS).unwrap()
            );
        }
    }

    #[test]
    fn host_quant_param_state_canonical_roundtrip_single_and_multi_chunk() {
        const TEST_CHUNK_ELEMS: usize = 512;

        // Invalid chunk_elems rejected
        assert!(
            HostQuantParamState::new_with_chunk_elems(OptimizerKind::AdamW8BitCpuOffload, 1024, 0)
                .is_err()
        );
        assert!(HostQuantParamState::new_with_chunk_elems(
            OptimizerKind::AdamW8BitCpuOffload,
            1024,
            128
        )
        .is_err());
        assert!(HostQuantParamState::new_with_chunk_elems(
            OptimizerKind::AdamW4BitCpuOffload,
            1024,
            64
        )
        .is_err());

        for kind in [
            OptimizerKind::AdamW8BitCpuOffload,
            OptimizerKind::AdamW4BitCpuOffload,
        ] {
            for &numel in &[0usize, 1, 127, 128, 256, 511, 512, 513, 1024, 1300, 1301] {
                let m_fp32 = det_f32(numel, 11, 3.0);
                let v_fp32: Vec<f32> = det_f32(numel, 29, 2.0).into_iter().map(|x| x * x).collect();

                let (m_canon, v_canon, m_dec_full, v_dec_full) = match kind {
                    OptimizerKind::AdamW8BitCpuOffload => {
                        let m = encode_q8_signed_host(&m_fp32);
                        let v = encode_q8_unsigned_sqrt_host(&v_fp32);
                        let md = decode_q8_signed_host(&m, numel).unwrap();
                        let vd = decode_q8_unsigned_sqrt_host(&v, numel).unwrap();
                        (m, v, md, vd)
                    }
                    OptimizerKind::AdamW4BitCpuOffload => {
                        let m = encode_q4_signed_host(&m_fp32);
                        let v = encode_q4_unsigned_sqrt_host(&v_fp32);
                        let md = decode_q4_signed_host(&m, numel).unwrap();
                        let vd = decode_q4_unsigned_sqrt_host(&v, numel).unwrap();
                        (m, v, md, vd)
                    }
                    _ => unreachable!(),
                };

                let mut state =
                    HostQuantParamState::new_with_chunk_elems(kind, numel, TEST_CHUNK_ELEMS)
                        .unwrap();
                assert_eq!(state.chunks.len(), numel.div_ceil(TEST_CHUNK_ELEMS));

                // Reject mismatched canonical lengths
                if !m_canon.is_empty() {
                    assert!(state
                        .from_canonical_bytes(kind, &m_canon[..m_canon.len() - 1], &v_canon)
                        .is_err());
                    assert!(state
                        .from_canonical_bytes(kind, &m_canon, &v_canon[..v_canon.len() - 1])
                        .is_err());
                }
                let mut too_long = m_canon.clone();
                too_long.push(0);
                assert!(state.from_canonical_bytes(kind, &too_long, &v_canon).is_err());

                // Split canonical -> chunks
                state
                    .from_canonical_bytes(kind, &m_canon, &v_canon)
                    .unwrap();

                // Every chunk independently decodes identically to the corresponding slice of full
                for chunk in &state.chunks {
                    let (cm, cv) = match kind {
                        OptimizerKind::AdamW8BitCpuOffload => (
                            decode_q8_signed_host(&chunk.m, chunk.chunk_numel).unwrap(),
                            decode_q8_unsigned_sqrt_host(&chunk.v, chunk.chunk_numel).unwrap(),
                        ),
                        OptimizerKind::AdamW4BitCpuOffload => (
                            decode_q4_signed_host(&chunk.m, chunk.chunk_numel).unwrap(),
                            decode_q4_unsigned_sqrt_host(&chunk.v, chunk.chunk_numel).unwrap(),
                        ),
                        _ => unreachable!(),
                    };
                    let end = chunk.elem_offset + chunk.chunk_numel;
                    assert_eq!(cm, m_dec_full[chunk.elem_offset..end]);
                    assert_eq!(cv, v_dec_full[chunk.elem_offset..end]);
                }

                // Stitch chunks -> canonical and verify bit-exact parity
                let (m_rt, v_rt) = state.to_canonical_bytes(kind);
                assert_eq!(
                    m_rt, m_canon,
                    "m canonical roundtrip mismatch for {kind:?} numel={numel}"
                );
                assert_eq!(
                    v_rt, v_canon,
                    "v canonical roundtrip mismatch for {kind:?} numel={numel}"
                );

                // Zero in-place and confirm canonical output is all zeroes
                state.zero();
                let (m_zero, v_zero) = state.to_canonical_bytes(kind);
                assert!(m_zero.iter().all(|&b| b == 0));
                assert!(v_zero.iter().all(|&b| b == 0));
            }
        }
    }
}
