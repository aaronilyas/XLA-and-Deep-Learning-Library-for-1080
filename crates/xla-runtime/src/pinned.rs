//! Page-locked (pinned) host memory buffers and power-of-two reusable buffer pool.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use cudarc::driver::{sys, CudaContext};

use crate::context::DeviceContext;
use crate::error::{check_cu, Result, RuntimeError};

/// Minimum bucket allocation size (4 KiB) used by [`PinnedBufferPool`].
pub const MIN_BUCKET_BYTES: usize = 4096;

/// Page-locked host memory allocated via `cuMemHostAlloc` (`CU_MEMHOSTALLOC_PORTABLE`)
/// and freed on drop via `cuMemFreeHost`.
///
/// The entire backing capacity is zero-initialized on allocation so slicing any prefix
/// `0..len` (with `len <= capacity`) is always sound.
#[derive(Debug)]
pub struct PinnedBuffer {
    ptr: NonNull<u8>,
    capacity: usize,
    len: usize,
    ctx: Arc<CudaContext>,
}

// SAFETY: `PinnedBuffer` has unique ownership of its page-locked host allocation.
unsafe impl Send for PinnedBuffer {}
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    /// Allocates a new page-locked host buffer of `capacity` bytes (if `capacity == 0`, no
    /// driver allocation is performed and a dangling non-null pointer is stored with
    /// `capacity() == 0` and `len() == 0`).
    pub fn new(ctx: &DeviceContext, capacity: usize) -> Result<Self> {
        Self::new_with_ctx(ctx.cuda_context(), capacity)
    }

    pub(crate) fn new_with_ctx(ctx: Arc<CudaContext>, capacity: usize) -> Result<Self> {
        ctx.bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;

        if capacity == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                capacity: 0,
                len: 0,
                ctx,
            });
        }

        let mut raw_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            check_cu(
                "cuMemHostAlloc",
                sys::cuMemHostAlloc(&mut raw_ptr, capacity, sys::CU_MEMHOSTALLOC_PORTABLE),
            )?;
            let ptr = NonNull::new(raw_ptr as *mut u8).ok_or_else(|| {
                RuntimeError::from_cu_result(
                    "cuMemHostAlloc",
                    sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY,
                )
            })?;
            // Zero-initialize so reading any slice up to `capacity` is always sound in safe Rust.
            std::ptr::write_bytes(ptr.as_ptr(), 0, capacity);
            Ok(Self {
                ptr,
                capacity,
                len: capacity,
                ctx,
            })
        }
    }

    /// Returns the active byte slice `&self[..self.len()]`.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    /// Returns the active mutable byte slice `&mut self[..self.len()]`.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }

    /// Raw const pointer to the start of the pinned host allocation.
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Raw mutable pointer to the start of the pinned host allocation.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Total allocated capacity in bytes.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Active logical length in bytes (`<= capacity()`).
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `self.len() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Updates the logical active length (`new_len <= capacity()`).
    pub fn set_len(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.capacity {
            return Err(RuntimeError::OutOfBounds {
                offset: 0,
                len: new_len,
                capacity: self.capacity,
            });
        }
        self.len = new_len;
        Ok(())
    }

    /// Copies `src` into the start of this buffer and sets `len` to `src.len()`.
    pub fn copy_from_slice(&mut self, src: &[u8]) -> Result<()> {
        self.set_len(src.len())?;
        self.as_mut_slice().copy_from_slice(src);
        Ok(())
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if self.capacity > 0 {
            let _ = self.ctx.bind_to_thread();
            unsafe {
                let _ = sys::cuMemFreeHost(self.ptr.as_ptr() as *mut c_void);
            }
            self.capacity = 0;
            self.len = 0;
        }
    }
}

/// Snapshot of [`PinnedBufferPool`] reuse statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PinnedPoolStats {
    /// Total number of `cuMemHostAlloc` allocations performed by this pool.
    pub allocations_total: usize,
    /// Number of `acquire()` calls satisfied from pooled buffers (zero driver allocation).
    pub pool_hits: usize,
    /// Number of `acquire()` calls that required a fresh `cuMemHostAlloc`.
    pub pool_misses: usize,
    /// Total bytes currently held idle inside the pool.
    pub pooled_bytes: usize,
    /// Total buffers currently held idle inside the pool.
    pub pooled_buffers: usize,
}

#[derive(Debug, Default)]
struct PoolInner {
    buckets: BTreeMap<usize, Vec<PinnedBuffer>>,
    allocations_total: usize,
    pool_hits: usize,
    pool_misses: usize,
    pooled_bytes: usize,
    pooled_buffers: usize,
}

/// Reusable pool of page-locked host buffers bucketed by power-of-two capacity
/// (minimum [`MIN_BUCKET_BYTES`] = 4096 bytes).
#[derive(Debug, Clone)]
pub struct PinnedBufferPool {
    inner: Arc<Mutex<PoolInner>>,
    ctx: Arc<CudaContext>,
}

impl PinnedBufferPool {
    /// Creates an empty pinned buffer pool associated with `ctx`.
    pub fn new(ctx: &DeviceContext) -> Self {
        Self {
            inner: Arc::new(Mutex::new(PoolInner::default())),
            ctx: ctx.cuda_context(),
        }
    }

    /// Acquires a pooled pinned buffer with capacity at least `min_bytes` (rounded up to a
    /// power-of-two bucket >= 4096 bytes) and logical `len() == min_bytes`.
    ///
    /// When the returned [`PooledPinnedBuffer`] is dropped, it is automatically returned to the pool.
    pub fn acquire(&self, min_bytes: usize) -> Result<PooledPinnedBuffer> {
        let bucket_cap = bucket_capacity(min_bytes)?;

        let existing = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(buf) = guard.buckets.get_mut(&bucket_cap).and_then(Vec::pop) {
                guard.pool_hits += 1;
                guard.pooled_bytes -= buf.capacity();
                guard.pooled_buffers -= 1;
                Some(buf)
            } else {
                guard.pool_misses += 1;
                None
            }
        };

        let mut buf = match existing {
            Some(buf) => buf,
            None => {
                let buf = PinnedBuffer::new_with_ctx(Arc::clone(&self.ctx), bucket_cap)?;
                let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                guard.allocations_total += 1;
                buf
            }
        };

        buf.set_len(min_bytes)?;

        Ok(PooledPinnedBuffer {
            buf: Some(buf),
            pool: Arc::clone(&self.inner),
        })
    }

    /// Returns a snapshot of allocation and cache-hit statistics.
    pub fn stats(&self) -> PinnedPoolStats {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        PinnedPoolStats {
            allocations_total: guard.allocations_total,
            pool_hits: guard.pool_hits,
            pool_misses: guard.pool_misses,
            pooled_bytes: guard.pooled_bytes,
            pooled_buffers: guard.pooled_buffers,
        }
    }

    /// Frees all currently idle buffers stored in the pool.
    pub fn clear(&self) {
        let drained = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.pooled_bytes = 0;
            guard.pooled_buffers = 0;
            std::mem::take(&mut guard.buckets)
        };
        drop(drained);
    }
}

/// RAII handle to a [`PinnedBuffer`] checked out from a [`PinnedBufferPool`].
///
/// Automatically returns its buffer to the pool on [`Drop`].
#[derive(Debug)]
pub struct PooledPinnedBuffer {
    buf: Option<PinnedBuffer>,
    pool: Arc<Mutex<PoolInner>>,
}

impl Deref for PooledPinnedBuffer {
    type Target = PinnedBuffer;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.buf
            .as_ref()
            .expect("PooledPinnedBuffer accessed after drop")
    }
}

impl DerefMut for PooledPinnedBuffer {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buf
            .as_mut()
            .expect("PooledPinnedBuffer accessed after drop")
    }
}

impl Drop for PooledPinnedBuffer {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            let cap = buf.capacity();
            let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            guard.pooled_bytes += cap;
            guard.pooled_buffers += 1;
            guard.buckets.entry(cap).or_default().push(buf);
        }
    }
}

fn bucket_capacity(min_bytes: usize) -> Result<usize> {
    let clamped = min_bytes.max(MIN_BUCKET_BYTES);
    clamped
        .checked_next_power_of_two()
        .ok_or(RuntimeError::OutOfBounds {
            offset: 0,
            len: min_bytes,
            capacity: usize::MAX,
        })
}
