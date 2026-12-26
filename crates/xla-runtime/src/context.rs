//! CUDA Driver context, device properties, non-blocking streams, and GPU events.

use std::sync::Arc;

use cudarc::driver::{sys, CudaContext};

use crate::error::{check_cu, Result, RuntimeError};

/// Logical purpose of each dedicated non-blocking stream in a [`DeviceContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamKind {
    /// Kernel execution stream.
    Compute,
    /// Device-to-host (D2H) copy stream.
    Tx,
    /// Host-to-device (H2D) copy stream.
    Rx,
}

/// Hardware capabilities and limits queried from the CUDA Driver API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceProps {
    pub ordinal: usize,
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub total_vram_bytes: usize,
    pub sm_count: i32,
    pub warp_size: i32,
    pub max_threads_per_block: i32,
    pub max_smem_per_block: i32,
    pub max_smem_per_sm: i32,
    pub max_regs_per_block: i32,
    pub max_regs_per_sm: i32,
    pub async_engine_count: i32,
}

impl DeviceProps {
    /// Returns the compute capability as `(major, minor)`, e.g. `(6, 1)` for GTX 1080.
    #[inline]
    pub fn sm_version(&self) -> (i32, i32) {
        (self.compute_major, self.compute_minor)
    }

    /// Returns the PTX target string, e.g. `"sm_61"`.
    #[inline]
    pub fn target_arch(&self) -> String {
        format!("sm_{}{}", self.compute_major, self.compute_minor)
    }

    fn query(ctx: &CudaContext) -> Result<Self> {
        let name = ctx
            .name()
            .map_err(|e| RuntimeError::from_driver("cuDeviceGetName", e))?;
        let total_vram_bytes = ctx
            .total_mem()
            .map_err(|e| RuntimeError::from_driver("cuDeviceTotalMem_v2", e))?;

        let attr = |a: sys::CUdevice_attribute, op: &'static str| -> Result<i32> {
            ctx.attribute(a)
                .map_err(|e| RuntimeError::from_driver(op, e))
        };

        use sys::CUdevice_attribute_enum as A;
        Ok(Self {
            ordinal: ctx.ordinal(),
            name,
            compute_major: attr(
                A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)",
            )?,
            compute_minor: attr(
                A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MINOR)",
            )?,
            total_vram_bytes,
            sm_count: attr(
                A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
            )?,
            warp_size: attr(
                A::CU_DEVICE_ATTRIBUTE_WARP_SIZE,
                "cuDeviceGetAttribute(WARP_SIZE)",
            )?,
            max_threads_per_block: attr(
                A::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                "cuDeviceGetAttribute(MAX_THREADS_PER_BLOCK)",
            )?,
            max_smem_per_block: attr(
                A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_BLOCK)",
            )?,
            max_smem_per_sm: attr(
                A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
                "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)",
            )?,
            max_regs_per_block: attr(
                A::CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK,
                "cuDeviceGetAttribute(MAX_REGISTERS_PER_BLOCK)",
            )?,
            max_regs_per_sm: attr(
                A::CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
                "cuDeviceGetAttribute(MAX_REGISTERS_PER_MULTIPROCESSOR)",
            )?,
            async_engine_count: attr(
                A::CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT,
                "cuDeviceGetAttribute(ASYNC_ENGINE_COUNT)",
            )?,
        })
    }
}

/// A dedicated non-blocking CUDA stream (`CU_STREAM_NON_BLOCKING`).
#[derive(Debug)]
pub struct GpuStream {
    raw: sys::CUstream,
    kind: StreamKind,
    ctx: Arc<CudaContext>,
}

// SAFETY: CUDA stream handles are safe to send and share across threads as long as
// the owning CUDA context is bound to the calling thread before driver API calls.
unsafe impl Send for GpuStream {}
unsafe impl Sync for GpuStream {}

impl GpuStream {
    fn new(ctx: Arc<CudaContext>, kind: StreamKind) -> Result<Self> {
        ctx.bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        let mut raw: sys::CUstream = std::ptr::null_mut();
        let flags = sys::CUstream_flags_enum::CU_STREAM_NON_BLOCKING as u32;
        unsafe {
            check_cu("cuStreamCreate", sys::cuStreamCreate(&mut raw, flags))?;
        }
        Ok(Self { raw, kind, ctx })
    }

    /// Raw CUDA driver stream handle.
    #[inline]
    pub fn raw(&self) -> sys::CUstream {
        self.raw
    }

    /// Logical kind of this stream (`Compute`, `Tx`, or `Rx`).
    #[inline]
    pub fn kind(&self) -> StreamKind {
        self.kind
    }

    /// Underlying `cudarc` CUDA context.
    #[inline]
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Blocks the host thread until all work enqueued on this stream has completed.
    pub fn synchronize(&self) -> Result<()> {
        self.ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        unsafe { check_cu("cuStreamSynchronize", sys::cuStreamSynchronize(self.raw)) }
    }

    /// Non-blocking query returning `true` if all enqueued work on this stream has completed.
    pub fn is_idle(&self) -> Result<bool> {
        self.ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        let res = unsafe { sys::cuStreamQuery(self.raw) };
        match res {
            sys::CUresult::CUDA_SUCCESS => Ok(true),
            sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            other => Err(RuntimeError::from_cu_result("cuStreamQuery", other)),
        }
    }

    /// Makes this stream wait on the GPU for `event` without blocking the host thread.
    pub fn wait_event(&self, event: &GpuEvent) -> Result<()> {
        event.stream_wait(self)
    }

    /// Makes this stream wait on the GPU for `event` without blocking the host thread.
    pub fn wait_timing_event(&self, event: &TimingEvent) -> Result<()> {
        event.stream_wait(self)
    }
}

impl Drop for GpuStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.bind_to_thread();
            unsafe {
                let _ = sys::cuStreamDestroy_v2(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Lightweight GPU-side synchronization event created with `CU_EVENT_DISABLE_TIMING`.
///
/// Designed for zero host-blocking cross-stream ordering (`compute` <-> `tx` <-> `rx`).
#[derive(Debug)]
pub struct GpuEvent {
    raw: sys::CUevent,
    ctx: Arc<CudaContext>,
}

// SAFETY: CUDA event handles are thread-safe when the owning context is bound prior to calls.
unsafe impl Send for GpuEvent {}
unsafe impl Sync for GpuEvent {}

impl GpuEvent {
    /// Creates a new lightweight event (`CU_EVENT_DISABLE_TIMING`) bound to `ctx`.
    pub fn new(ctx: &DeviceContext) -> Result<Self> {
        Self::new_with_ctx(ctx.cuda_context())
    }

    pub(crate) fn new_with_ctx(ctx: Arc<CudaContext>) -> Result<Self> {
        ctx.bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        let mut raw: sys::CUevent = std::ptr::null_mut();
        let flags = sys::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING as u32;
        unsafe {
            check_cu("cuEventCreate", sys::cuEventCreate(&mut raw, flags))?;
        }
        Ok(Self { raw, ctx })
    }

    /// Raw CUDA driver event handle.
    #[inline]
    pub fn raw(&self) -> sys::CUevent {
        self.raw
    }

    /// Records this event into `stream` (non-blocking on host).
    pub fn record(&self, stream: &GpuStream) -> Result<()> {
        ensure_same_context(&self.ctx, stream.context(), "GpuEvent::record")?;
        self.ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        unsafe { check_cu("cuEventRecord", sys::cuEventRecord(self.raw, stream.raw())) }
    }

    /// Instructs `stream` to wait on the GPU until this event has been signaled (`cuStreamWaitEvent`).
    pub fn stream_wait(&self, stream: &GpuStream) -> Result<()> {
        ensure_same_context(&self.ctx, stream.context(), "GpuEvent::stream_wait")?;
        self.ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        unsafe {
            check_cu(
                "cuStreamWaitEvent",
                sys::cuStreamWaitEvent(stream.raw(), self.raw, 0),
            )
        }
    }

    /// Non-blocking status check (`cuEventQuery`). Returns `true` if the event has completed.
    pub fn is_complete(&self) -> Result<bool> {
        self.ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        let res = unsafe { sys::cuEventQuery(self.raw) };
        match res {
            sys::CUresult::CUDA_SUCCESS => Ok(true),
            sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            other => Err(RuntimeError::from_cu_result("cuEventQuery", other)),
        }
    }

    /// Blocks the host thread until this event has completed (`cuEventSynchronize`).
    pub fn synchronize(&self) -> Result<()> {
        self.ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        unsafe { check_cu("cuEventSynchronize", sys::cuEventSynchronize(self.raw)) }
    }
}

impl Drop for GpuEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.bind_to_thread();
            unsafe {
                let _ = sys::cuEventDestroy_v2(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Timing-enabled CUDA event created with `CU_EVENT_DEFAULT` for GPU-side latency measurement.
#[derive(Debug)]
pub struct TimingEvent {
    raw: sys::CUevent,
    ctx: Arc<CudaContext>,
}

// SAFETY: CUDA event handles are thread-safe when the owning context is bound prior to calls.
unsafe impl Send for TimingEvent {}
unsafe impl Sync for TimingEvent {}

impl TimingEvent {
    /// Creates a new timing-enabled event (`CU_EVENT_DEFAULT`) bound to `ctx`.
    pub fn new(ctx: &DeviceContext) -> Result<Self> {
        Self::new_with_ctx(ctx.cuda_context())
    }

    pub(crate) fn new_with_ctx(ctx: Arc<CudaContext>) -> Result<Self> {
        ctx.bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        let mut raw: sys::CUevent = std::ptr::null_mut();
        let flags = sys::CUevent_flags_enum::CU_EVENT_DEFAULT as u32;
        unsafe {
            check_cu("cuEventCreate", sys::cuEventCreate(&mut raw, flags))?;
        }
        Ok(Self { raw, ctx })
    }

    /// Raw CUDA driver event handle.
    #[inline]
    pub fn raw(&self) -> sys::CUevent {
        self.raw
    }

    /// Records this timing event into `stream`.
    pub fn record(&self, stream: &GpuStream) -> Result<()> {
        ensure_same_context(&self.ctx, stream.context(), "TimingEvent::record")?;
        self.ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        unsafe { check_cu("cuEventRecord", sys::cuEventRecord(self.raw, stream.raw())) }
    }

    /// Instructs `stream` to wait on the GPU for this event.
    pub fn stream_wait(&self, stream: &GpuStream) -> Result<()> {
        ensure_same_context(&self.ctx, stream.context(), "TimingEvent::stream_wait")?;
        self.ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        unsafe {
            check_cu(
                "cuStreamWaitEvent",
                sys::cuStreamWaitEvent(stream.raw(), self.raw, 0),
            )
        }
    }

    /// Non-blocking status check (`cuEventQuery`).
    pub fn is_complete(&self) -> Result<bool> {
        self.ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        let res = unsafe { sys::cuEventQuery(self.raw) };
        match res {
            sys::CUresult::CUDA_SUCCESS => Ok(true),
            sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            other => Err(RuntimeError::from_cu_result("cuEventQuery", other)),
        }
    }

    /// Blocks the host thread until this event has completed.
    pub fn synchronize(&self) -> Result<()> {
        self.ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        unsafe { check_cu("cuEventSynchronize", sys::cuEventSynchronize(self.raw)) }
    }

    /// Computes elapsed GPU time in milliseconds between `start` and `end` (`cuEventElapsedTime`).
    ///
    /// Both events must have been recorded and completed prior to calling this method.
    pub fn elapsed_ms(start: &TimingEvent, end: &TimingEvent) -> Result<f32> {
        if start.ctx != end.ctx {
            return Err(RuntimeError::InvalidEventOp(
                "TimingEvent::elapsed_ms called with events from different CUDA contexts"
                    .to_string(),
            ));
        }
        start
            .ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))?;
        let mut ms: f32 = 0.0;
        unsafe {
            check_cu(
                "cuEventElapsedTime",
                sys::cuEventElapsedTime(&mut ms, start.raw, end.raw),
            )?;
        }
        Ok(ms)
    }
}

impl Drop for TimingEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.bind_to_thread();
            unsafe {
                let _ = sys::cuEventDestroy_v2(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Primary CUDA device context owning three dedicated non-blocking streams (`compute`, `tx`, `rx`).
#[derive(Debug)]
pub struct DeviceContext {
    // Streams are declared before `ctx` so they are always dropped before `ctx`.
    compute: GpuStream,
    tx: GpuStream,
    rx: GpuStream,
    props: DeviceProps,
    ctx: Arc<CudaContext>,
}

impl DeviceContext {
    /// Initializes the CUDA driver context on GPU `ordinal` and creates the 3 non-blocking streams.
    pub fn new(ordinal: usize) -> Result<Self> {
        let ctx = CudaContext::new(ordinal)
            .map_err(|e| RuntimeError::from_driver("CudaContext::new", e))?;
        let props = DeviceProps::query(&ctx)?;
        let compute = GpuStream::new(Arc::clone(&ctx), StreamKind::Compute)?;
        let tx = GpuStream::new(Arc::clone(&ctx), StreamKind::Tx)?;
        let rx = GpuStream::new(Arc::clone(&ctx), StreamKind::Rx)?;
        Ok(Self {
            compute,
            tx,
            rx,
            props,
            ctx,
        })
    }

    /// Binds this device's CUDA context to the calling host thread.
    pub fn bind_to_thread(&self) -> Result<()> {
        self.ctx
            .bind_to_thread()
            .map_err(|e| RuntimeError::from_driver("cuCtxSetCurrent", e))
    }

    /// Returns a cloned handle to the underlying `cudarc::driver::CudaContext`.
    #[inline]
    pub fn cuda_context(&self) -> Arc<CudaContext> {
        Arc::clone(&self.ctx)
    }

    /// Returns hardware properties queried for this device.
    #[inline]
    pub fn props(&self) -> &DeviceProps {
        &self.props
    }

    /// Returns the dedicated non-blocking stream for `kind`.
    #[inline]
    pub fn stream(&self, kind: StreamKind) -> &GpuStream {
        match kind {
            StreamKind::Compute => &self.compute,
            StreamKind::Tx => &self.tx,
            StreamKind::Rx => &self.rx,
        }
    }

    /// Returns the dedicated compute stream.
    #[inline]
    pub fn compute_stream(&self) -> &GpuStream {
        &self.compute
    }

    /// Returns the dedicated D2H (transmit) stream.
    #[inline]
    pub fn tx_stream(&self) -> &GpuStream {
        &self.tx
    }

    /// Returns the dedicated H2D (receive) stream.
    #[inline]
    pub fn rx_stream(&self) -> &GpuStream {
        &self.rx
    }

    /// Synchronizes the selected stream on the host.
    pub fn sync_stream(&self, kind: StreamKind) -> Result<()> {
        self.stream(kind).synchronize()
    }

    /// Synchronizes all three dedicated streams (`compute`, `tx`, `rx`).
    pub fn sync_all(&self) -> Result<()> {
        self.compute.synchronize()?;
        self.tx.synchronize()?;
        self.rx.synchronize()?;
        Ok(())
    }

    /// Convenience helper to create a lightweight [`GpuEvent`] on this context.
    pub fn create_event(&self) -> Result<GpuEvent> {
        GpuEvent::new(self)
    }

    /// Convenience helper to create a timing-enabled [`TimingEvent`] on this context.
    pub fn create_timing_event(&self) -> Result<TimingEvent> {
        TimingEvent::new(self)
    }

    /// Queries live `(free_bytes, total_bytes)` of CUDA-visible VRAM via `cuMemGetInfo_v2`.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        self.bind_to_thread()?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        unsafe {
            check_cu("cuMemGetInfo_v2", sys::cuMemGetInfo_v2(&mut free, &mut total))?;
        }
        Ok((free, total))
    }
}

/// Reads Linux `/proc/meminfo` (`MemAvailable`) and returns available physical RAM in bytes.
///
/// Intentionally ignores swap/zram because zram lives inside physical RAM and high-entropy
/// optimizer floats compress poorly (~1.0–1.2x). Returns `None` on non-Linux or parse failure.
pub fn host_mem_available_bytes() -> Option<usize> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

/// Reads Linux `/proc/self/status` (`VmHWM`) and returns peak process resident set size in bytes.
pub fn process_vm_hwm_bytes() -> Option<usize> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

#[inline]
pub(crate) fn ensure_same_context(
    a: &Arc<CudaContext>,
    b: &Arc<CudaContext>,
    op: &'static str,
) -> Result<()> {
    if a != b {
        return Err(RuntimeError::InvalidStreamOp(format!(
            "{op}: resource and stream belong to different CUDA contexts"
        )));
    }
    Ok(())
}
