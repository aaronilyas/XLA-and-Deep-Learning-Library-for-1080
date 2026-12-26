//! Zero-allocation CUDA Driver runtime for XLA-for-1080 targeting Maxwell (`sm_52`)
//! and Pascal (`sm_61`) GPUs.
//!
//! Provides:
//! - [`DeviceContext`], [`DeviceProps`], [`GpuStream`], [`StreamKind`], [`GpuEvent`], [`TimingEvent`]
//! - [`PtxModule`], [`PtxKernel`], [`JitStats`] via `cuModuleLoadDataEx`
//! - [`VramArena`], [`BufferSlice`] (single upfront VRAM allocation, zero hot-loop `cudaMalloc`)
//! - [`PinnedBuffer`], [`PinnedBufferPool`], [`PooledPinnedBuffer`] (page-locked DMA reuse)

pub mod arena;
pub mod context;
pub mod error;
pub mod layout;
pub mod pinned;
pub mod ptx;

pub use arena::{BufferSlice, VramArena, DEFAULT_ALIGN};
pub use context::{
    host_mem_available_bytes, process_vm_hwm_bytes, DeviceContext, DeviceProps, GpuEvent,
    GpuStream, StreamKind, TimingEvent,
};
pub use error::{Result, RuntimeError};
pub use layout::{RegionKind, RegionLayout, ThreeRegionArena, ThreeRegionSpec};
pub use pinned::{
    PinnedBuffer, PinnedBufferPool, PinnedPoolStats, PooledPinnedBuffer, MIN_BUCKET_BYTES,
};
pub use ptx::{JitStats, PtxKernel, PtxModule};

/// Re-export of raw `cudarc::driver::sys` types for low-level callers (e.g., `CUdeviceptr`).
pub use cudarc::driver::sys;
