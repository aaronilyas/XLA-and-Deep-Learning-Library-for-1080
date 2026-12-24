//! Single upfront contiguous VRAM arena with zero hot-loop allocations,
//! bump/checkpoint allocation, static pre-planned slicing, and async GPU memory operations.

use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::{sys, CudaContext};

use crate::context::{ensure_same_context, DeviceContext, GpuStream};
use crate::error::{check_cu, Result, RuntimeError};
use crate::pinned::PinnedBuffer;

/// Default VRAM buffer alignment in bytes (256B matches NVIDIA GPU global memory coalescing
/// and texture/kernel parameter alignment requirements).
pub const DEFAULT_ALIGN: usize = 256;

/// A logical byte range inside a [`VramArena`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BufferSlice {
    pub offset: usize,
    pub len: usize,
}

impl BufferSlice {
    /// Creates a new [`BufferSlice`] from raw offset and length.
    #[inline]
    pub const fn new(offset: usize, len: usize) -> Self {
        Self { offset, len }
    }

    /// Exclusive end byte offset (`offset + len`).
    #[inline]
    pub const fn end(&self) -> usize {
        self.offset + self.len
    }

    /// Returns `true` if `self.len == 0`.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns a bounds-checked sub-slice at `rel_offset` of length `len` within `self`.
    pub fn subslice(&self, rel_offset: usize, len: usize) -> Result<BufferSlice> {
        let rel_end = rel_offset
            .checked_add(len)
            .ok_or(RuntimeError::OutOfBounds {
                offset: rel_offset,
                len,
                capacity: self.len,
            })?;
        if rel_end > self.len {
            return Err(RuntimeError::OutOfBounds {
                offset: rel_offset,
                len,
                capacity: self.len,
            });
        }
        let abs_offset = self
            .offset
            .checked_add(rel_offset)
            .ok_or(RuntimeError::OutOfBounds {
                offset: self.offset,
                len: rel_offset,
                capacity: usize::MAX,
            })?;
        Ok(BufferSlice {
            offset: abs_offset,
            len,
        })
    }
}

/// Pre-allocated contiguous GPU VRAM arena backed by a single `cuMemAlloc_v2` call.
///
/// Guarantees ZERO `cuMemAlloc`/`cuMemFree` calls after construction; memory is freed once on
/// [`Drop`] via `cuMemFree_v2`.
#[derive(Debug)]
pub struct VramArena {
    base_ptr: sys::CUdeviceptr,
    capacity: usize,
    offset: usize,
    ctx: Arc<CudaContext>,
}

// SAFETY: `VramArena` owns its single device allocation; context binding is performed before
// every driver call.
unsafe impl Send for VramArena {}
unsafe impl Sync for VramArena {}

impl VramArena {
    /// Allocates a single contiguous VRAM region of `capacity` bytes (rounded up to
    /// [`DEFAULT_ALIGN`] = 256 bytes).
    pub fn new(ctx: &DeviceContext, capacity: usize) -> Result<Self> {
        let cuda_ctx = ctx.cuda_context();
        cuda_ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;

        let rounded_capacity = align_up(capacity, DEFAULT_ALIGN).ok_or(
            RuntimeError::ArenaOverflow {
                requested: capacity,
                align: DEFAULT_ALIGN,
                offset: 0,
                capacity: usize::MAX,
            },
        )?;

        let mut base_ptr: sys::CUdeviceptr = 0;
        if rounded_capacity > 0 {
            unsafe {
                check_cu(
                    "cuMemAlloc_v2",
                    sys::cuMemAlloc_v2(&mut base_ptr, rounded_capacity),
                )?;
            }
        }

        Ok(Self {
            base_ptr,
            capacity: rounded_capacity,
            offset: 0,
            ctx: cuda_ctx,
        })
    }

    /// Total capacity of the arena in bytes.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Current bump-allocator cursor in bytes.
    #[inline]
    pub fn used(&self) -> usize {
        self.offset
    }

    /// Remaining bytes available from the bump cursor to the end of the arena.
    #[inline]
    pub fn remaining(&self) -> usize {
        self.capacity - self.offset
    }

    /// Bump-allocates `bytes` aligned to `align` (must be a non-zero power of two).
    pub fn alloc(&mut self, bytes: usize, align: usize) -> Result<BufferSlice> {
        if align == 0 || !align.is_power_of_two() {
            return Err(RuntimeError::InvalidAlignment { align });
        }

        let aligned_offset = align_up(self.offset, align).ok_or(RuntimeError::ArenaOverflow {
            requested: bytes,
            align,
            offset: self.offset,
            capacity: self.capacity,
        })?;

        let end = aligned_offset
            .checked_add(bytes)
            .ok_or(RuntimeError::ArenaOverflow {
                requested: bytes,
                align,
                offset: self.offset,
                capacity: self.capacity,
            })?;

        if end > self.capacity {
            return Err(RuntimeError::ArenaOverflow {
                requested: bytes,
                align,
                offset: self.offset,
                capacity: self.capacity,
            });
        }

        self.offset = end;
        Ok(BufferSlice {
            offset: aligned_offset,
            len: bytes,
        })
    }

    /// Bump-allocates `bytes` aligned to [`DEFAULT_ALIGN`] (256 bytes).
    pub fn alloc_aligned(&mut self, bytes: usize) -> Result<BufferSlice> {
        self.alloc(bytes, DEFAULT_ALIGN)
    }

    /// Saves the current bump offset so temporary allocations can be rewound with [`Self::restore`].
    #[inline]
    pub fn checkpoint(&self) -> usize {
        self.offset
    }

    /// Restores the bump offset to a previously saved `mark`.
    ///
    /// # Panics
    /// Panics if `mark > self.capacity()`.
    #[inline]
    pub fn restore(&mut self, mark: usize) {
        assert!(
            mark <= self.capacity,
            "VramArena::restore mark ({mark}) exceeds arena capacity ({})",
            self.capacity
        );
        self.offset = mark;
    }

    /// Resets the bump cursor back to `0` (does not free VRAM).
    #[inline]
    pub fn reset(&mut self) {
        self.offset = 0;
    }

    /// Creates a bounds-checked [`BufferSlice`] at a static pre-planned `(offset, len)`.
    pub fn slice_at(&self, offset: usize, len: usize) -> Result<BufferSlice> {
        let end = offset.checked_add(len).ok_or(RuntimeError::OutOfBounds {
            offset,
            len,
            capacity: self.capacity,
        })?;
        if end > self.capacity {
            return Err(RuntimeError::OutOfBounds {
                offset,
                len,
                capacity: self.capacity,
            });
        }
        Ok(BufferSlice { offset, len })
    }

    /// Resolves a bounds-checked [`BufferSlice`] into its raw CUDA `CUdeviceptr`.
    pub fn device_ptr(&self, slice: BufferSlice) -> Result<sys::CUdeviceptr> {
        let end = slice
            .offset
            .checked_add(slice.len)
            .ok_or(RuntimeError::OutOfBounds {
                offset: slice.offset,
                len: slice.len,
                capacity: self.capacity,
            })?;
        if end > self.capacity {
            return Err(RuntimeError::OutOfBounds {
                offset: slice.offset,
                len: slice.len,
                capacity: self.capacity,
            });
        }
        Ok(self.base_ptr + slice.offset as u64)
    }

    /// Enqueues an asynchronous host-to-device copy (`cuMemcpyHtoDAsync_v2`).
    ///
    /// Does not block the host thread; use [`Self::copy_htod_pinned_async`] for true DMA overlap.
    ///
    /// # Safety
    /// - The host memory backing `src` must remain valid, allocated, and unmutated until `stream`
    ///   completes this transfer (e.g., via `stream.synchronize()` or a recorded event).
    pub unsafe fn copy_htod_async(
        &self,
        dst: BufferSlice,
        src: &[u8],
        stream: &GpuStream,
    ) -> Result<()> {
        ensure_same_context(&self.ctx, stream.context(), "VramArena::copy_htod_async")?;
        if dst.len != src.len() {
            return Err(RuntimeError::SizeMismatch {
                expected: dst.len,
                actual: src.len(),
            });
        }
        let dst_ptr = self.device_ptr(dst)?;
        if src.is_empty() {
            return Ok(());
        }
        self.ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        check_cu(
            "cuMemcpyHtoDAsync_v2",
            sys::cuMemcpyHtoDAsync_v2(
                dst_ptr,
                src.as_ptr() as *const c_void,
                src.len(),
                stream.raw(),
            ),
        )
    }

    /// Enqueues an asynchronous device-to-host copy (`cuMemcpyDtoHAsync_v2`).
    ///
    /// Does not block the host thread; use [`Self::copy_dtoh_pinned_async`] for true DMA overlap.
    ///
    /// # Safety
    /// - The host memory backing `dst` must remain valid, allocated, and neither read nor written
    ///   by the host until `stream` completes this transfer.
    pub unsafe fn copy_dtoh_async(
        &self,
        dst: &mut [u8],
        src: BufferSlice,
        stream: &GpuStream,
    ) -> Result<()> {
        ensure_same_context(&self.ctx, stream.context(), "VramArena::copy_dtoh_async")?;
        if dst.len() != src.len {
            return Err(RuntimeError::SizeMismatch {
                expected: src.len,
                actual: dst.len(),
            });
        }
        let src_ptr = self.device_ptr(src)?;
        if dst.is_empty() {
            return Ok(());
        }
        self.ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        check_cu(
            "cuMemcpyDtoHAsync_v2",
            sys::cuMemcpyDtoHAsync_v2(
                dst.as_mut_ptr() as *mut c_void,
                src_ptr,
                dst.len(),
                stream.raw(),
            ),
        )
    }

    /// Enqueues an asynchronous host-to-device DMA transfer from a page-locked [`PinnedBuffer`].
    ///
    /// # Safety
    /// - `src` must remain alive, unmutated, and not returned to a [`crate::PinnedBufferPool`]
    ///   until `stream` completes this transfer.
    pub unsafe fn copy_htod_pinned_async(
        &self,
        dst: BufferSlice,
        src: &PinnedBuffer,
        stream: &GpuStream,
    ) -> Result<()> {
        self.copy_htod_async(dst, src.as_slice(), stream)
    }

    /// Enqueues an asynchronous device-to-host DMA transfer into a page-locked [`PinnedBuffer`].
    ///
    /// # Safety
    /// - `dst` must remain alive, unaccessed by the host, and not returned to a
    ///   [`crate::PinnedBufferPool`] until `stream` completes this transfer.
    pub unsafe fn copy_dtoh_pinned_async(
        &self,
        dst: &mut PinnedBuffer,
        src: BufferSlice,
        stream: &GpuStream,
    ) -> Result<()> {
        self.copy_dtoh_async(dst.as_mut_slice(), src, stream)
    }

    /// Enqueues an asynchronous device-to-device copy (`cuMemcpyDtoDAsync_v2`).
    ///
    /// Rejects non-empty overlapping `dst` and `src` ranges with
    /// [`RuntimeError::OverlappingCopy`].
    pub fn copy_dtod_async(
        &self,
        dst: BufferSlice,
        src: BufferSlice,
        stream: &GpuStream,
    ) -> Result<()> {
        ensure_same_context(&self.ctx, stream.context(), "VramArena::copy_dtod_async")?;
        if dst.len != src.len {
            return Err(RuntimeError::SizeMismatch {
                expected: src.len,
                actual: dst.len,
            });
        }
        let dst_ptr = self.device_ptr(dst)?;
        let src_ptr = self.device_ptr(src)?;
        if src.len == 0 {
            return Ok(());
        }
        if dst.offset < src.end() && src.offset < dst.end() {
            return Err(RuntimeError::OverlappingCopy {
                dst_offset: dst.offset,
                src_offset: src.offset,
                len: src.len,
            });
        }
        self.ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        unsafe {
            check_cu(
                "cuMemcpyDtoDAsync_v2",
                sys::cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, src.len, stream.raw()),
            )
        }
    }

    /// Enqueues an asynchronous zero-fill (`cuMemsetD32Async` when 4-byte aligned, else
    /// `cuMemsetD8Async`) for `dst`.
    pub fn memset_zero_async(&self, dst: BufferSlice, stream: &GpuStream) -> Result<()> {
        ensure_same_context(&self.ctx, stream.context(), "VramArena::memset_zero_async")?;
        let dst_ptr = self.device_ptr(dst)?;
        if dst.len == 0 {
            return Ok(());
        }
        if dst_ptr.is_multiple_of(4) && dst.len.is_multiple_of(4) {
            self.ctx
                .bind_to_thread()
                .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
            unsafe {
                check_cu(
                    "cuMemsetD32Async",
                    sys::cuMemsetD32Async(dst_ptr, 0, dst.len / 4, stream.raw()),
                )
            }
        } else {
            self.memset_u8_async(dst, 0, stream)
        }
    }

    /// Enqueues an asynchronous byte-fill (`cuMemsetD8Async`) for `dst`.
    pub fn memset_u8_async(&self, dst: BufferSlice, value: u8, stream: &GpuStream) -> Result<()> {
        ensure_same_context(&self.ctx, stream.context(), "VramArena::memset_u8_async")?;
        let dst_ptr = self.device_ptr(dst)?;
        if dst.len == 0 {
            return Ok(());
        }
        self.ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        unsafe {
            check_cu(
                "cuMemsetD8Async",
                sys::cuMemsetD8Async(dst_ptr, value, dst.len, stream.raw()),
            )
        }
    }
}

impl Drop for VramArena {
    fn drop(&mut self) {
        if self.base_ptr != 0 {
            let _ = self.ctx.bind_to_thread();
            unsafe {
                let _ = sys::cuMemFree_v2(self.base_ptr);
            }
            self.base_ptr = 0;
        }
    }
}

#[inline]
fn align_up(value: usize, align: usize) -> Option<usize> {
    debug_assert!(align > 0 && align.is_power_of_two());
    let mask = align - 1;
    value.checked_add(mask).map(|v| v & !mask)
}
