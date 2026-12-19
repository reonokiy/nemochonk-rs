// Safe Rust wrappers around ROCm HIP runtime objects and memory allocations

use crate::ffi::*;
use std::ffi::{c_void, CStr};
use std::fmt;
use std::marker::PhantomData;
use std::ptr;

#[derive(Debug, Clone)]
pub struct HipError {
    pub code: i32,
    pub context: &'static str,
    pub message: String,
}

impl fmt::Display for HipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HIP error {} in {}: {}", self.code, self.context, self.message)
    }
}

impl std::error::Error for HipError {}

#[inline]
pub(crate) fn hip_check(code: hipError_t, context: &'static str) -> Result<(), HipError> {
    if code == HIP_SUCCESS {
        return Ok(());
    }
    let msg = unsafe {
        let p = hipGetErrorString(code);
        if p.is_null() {
            format!("unknown hipError_t ({code})")
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    Err(HipError {
        code,
        context,
        message: msg,
    })
}

#[derive(Debug, Clone)]
pub struct HipDevice {
    device_id: i32,
    name: String,
    gcn_arch: String,
    total_vram_bytes: usize,
    cu_count: i32,
    warp_size: i32,
    can_map_host: bool,
    host_register_supported: bool,
}

impl HipDevice {
    /// Initialize and validate RDNA4 discrete GPU device (defaults to device 0, rejects iGPU `gfx1036`).
    pub fn init(device_id: i32) -> Result<Self, HipError> {
        let mut count: i32 = 0;
        hip_check(unsafe { hipGetDeviceCount(&mut count) }, "hipGetDeviceCount")?;
        if count <= 0 {
            return Err(HipError {
                code: -1,
                context: "HipDevice::init",
                message: "No HIP devices available".to_string(),
            });
        }
        let dev = if device_id < 0 || device_id >= count {
            return Err(HipError {
                code: -1,
                context: "HipDevice::init",
                message: format!(
                    "Requested device {device_id} out of range (count={count}); set HIP_VISIBLE_DEVICES=0"
                ),
            });
        } else {
            device_id
        };

        hip_check(unsafe { hipSetDevice(dev) }, "hipSetDevice")?;
        let mut prop = HipDevicePropR0600::default();
        hip_check(
            unsafe { hipGetDevicePropertiesR0600(&mut prop, dev) },
            "hipGetDevicePropertiesR0600",
        )?;

        let name = prop.name();
        let gcn_arch = prop.gcn_arch_name();
        let integrated = prop.integrated();
        if gcn_arch.contains("gfx1036") || integrated != 0 {
            return Err(HipError {
                code: -1,
                context: "HipDevice::init",
                message: format!(
                    "Refusing integrated/non-RDNA4 GPU '{name}' (arch='{gcn_arch}', integrated={integrated}); enforce HIP_VISIBLE_DEVICES=0 for RX 9070 XT (gfx1201)"
                ),
            });
        }
        if !gcn_arch.starts_with("gfx1201") {
            return Err(HipError {
                code: -1,
                context: "HipDevice::init",
                message: format!(
                    "Expected RDNA4 gfx1201 GPU, got '{name}' (arch='{gcn_arch}'); enforce HIP_VISIBLE_DEVICES=0"
                ),
            });
        }

        Ok(Self {
            device_id: dev,
            name,
            gcn_arch,
            total_vram_bytes: prop.total_global_mem(),
            cu_count: prop.multi_processor_count(),
            warp_size: prop.warp_size(),
            can_map_host: prop.can_map_host_memory() != 0,
            host_register_supported: prop.host_register_supported() != 0,
        })
    }

    pub fn new() -> Result<Self, HipError> {
        Self::init(0)
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn gcn_arch(&self) -> &str {
        &self.gcn_arch
    }

    pub fn total_vram_bytes(&self) -> usize {
        self.total_vram_bytes
    }

    pub fn cu_count(&self) -> i32 {
        self.cu_count
    }

    pub fn warp_size(&self) -> i32 {
        self.warp_size
    }

    pub fn can_map_host(&self) -> bool {
        self.can_map_host
    }

    pub fn host_register_supported(&self) -> bool {
        self.host_register_supported
    }

    pub fn set_current(&self) -> Result<(), HipError> {
        hip_check(unsafe { hipSetDevice(self.device_id) }, "hipSetDevice")
    }

    /// Returns `(free_bytes, total_bytes)` of GPU VRAM.
    pub fn mem_info(&self) -> Result<(usize, usize), HipError> {
        self.set_current()?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        hip_check(unsafe { hipMemGetInfo(&mut free, &mut total) }, "hipMemGetInfo")?;
        Ok((free, total))
    }

    pub fn memcpy_h2d_async(
        &self,
        dst_dev: u64,
        src_host: *const u8,
        bytes: usize,
        stream: &HipStream,
    ) -> Result<(), HipError> {
        if bytes == 0 {
            return Ok(());
        }
        hip_check(
            unsafe {
                hipMemcpyAsync(
                    dst_dev as *mut c_void,
                    src_host as *const c_void,
                    bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    stream.raw(),
                )
            },
            "hipMemcpyAsync(H2D)",
        )
    }

    pub fn memcpy_d2h_async(
        &self,
        dst_host: *mut u8,
        src_dev: u64,
        bytes: usize,
        stream: &HipStream,
    ) -> Result<(), HipError> {
        if bytes == 0 {
            return Ok(());
        }
        hip_check(
            unsafe {
                hipMemcpyAsync(
                    dst_host as *mut c_void,
                    src_dev as *const c_void,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    stream.raw(),
                )
            },
            "hipMemcpyAsync(D2H)",
        )
    }

    pub fn memcpy_d2d_async(
        &self,
        dst_dev: u64,
        src_dev: u64,
        bytes: usize,
        stream: &HipStream,
    ) -> Result<(), HipError> {
        if bytes == 0 {
            return Ok(());
        }
        hip_check(
            unsafe {
                hipMemcpyAsync(
                    dst_dev as *mut c_void,
                    src_dev as *const c_void,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream.raw(),
                )
            },
            "hipMemcpyAsync(D2D)",
        )
    }

    pub fn memcpy_2d_d2d_async(
        &self,
        dst_dev: u64,
        dst_pitch: usize,
        src_dev: u64,
        src_pitch: usize,
        width_bytes: usize,
        height: usize,
        stream: &HipStream,
    ) -> Result<(), HipError> {
        if width_bytes == 0 || height == 0 {
            return Ok(());
        }
        hip_check(
            unsafe {
                hipMemcpy2DAsync(
                    dst_dev as *mut c_void,
                    dst_pitch,
                    src_dev as *const c_void,
                    src_pitch,
                    width_bytes,
                    height,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream.raw(),
                )
            },
            "hipMemcpy2DAsync(D2D)",
        )
    }

    pub fn memset_async(
        &self,
        dst_dev: u64,
        value: u8,
        bytes: usize,
        stream: &HipStream,
    ) -> Result<(), HipError> {
        if bytes == 0 {
            return Ok(());
        }
        hip_check(
            unsafe { hipMemsetAsync(dst_dev as *mut c_void, value as i32, bytes, stream.raw()) },
            "hipMemsetAsync",
        )
    }

    pub fn stream_synchronize(&self, stream: &HipStream) -> Result<(), HipError> {
        stream.synchronize()
    }

    pub fn event_record(&self, event: &HipEvent, stream: &HipStream) -> Result<(), HipError> {
        event.record(stream)
    }

    pub fn stream_wait_event(&self, stream: &HipStream, event: &HipEvent) -> Result<(), HipError> {
        stream.wait_event(event)
    }
}

pub struct HipStream {
    raw: hipStream_t,
}

unsafe impl Send for HipStream {}
unsafe impl Sync for HipStream {}

impl HipStream {
    pub fn new() -> Result<Self, HipError> {
        let mut raw: hipStream_t = ptr::null_mut();
        hip_check(unsafe { hipStreamCreate(&mut raw) }, "hipStreamCreate")?;
        Ok(Self { raw })
    }

    pub fn new_nonblocking() -> Result<Self, HipError> {
        let mut raw: hipStream_t = ptr::null_mut();
        hip_check(
            unsafe { hipStreamCreateWithFlags(&mut raw, HIP_STREAM_NON_BLOCKING) },
            "hipStreamCreateWithFlags",
        )?;
        Ok(Self { raw })
    }

    pub fn raw(&self) -> hipStream_t {
        self.raw
    }

    pub fn synchronize(&self) -> Result<(), HipError> {
        hip_check(unsafe { hipStreamSynchronize(self.raw) }, "hipStreamSynchronize")
    }

    pub fn query(&self) -> Result<bool, HipError> {
        let code = unsafe { hipStreamQuery(self.raw) };
        if code == HIP_SUCCESS {
            Ok(true)
        } else if code == HIP_ERROR_NOT_READY {
            Ok(false)
        } else {
            hip_check(code, "hipStreamQuery")?;
            unreachable!()
        }
    }

    pub fn record(&self, event: &HipEvent) -> Result<(), HipError> {
        event.record(self)
    }

    pub fn wait_event(&self, event: &HipEvent) -> Result<(), HipError> {
        hip_check(
            unsafe { hipStreamWaitEvent(self.raw, event.raw(), 0) },
            "hipStreamWaitEvent",
        )
    }

    pub fn memcpy_h2d_async<T: Copy>(
        &self,
        dst: &mut DevBuf<T>,
        src: &[T],
    ) -> Result<(), HipError> {
        assert!(src.len() <= dst.len(), "H2D overflow: {} > {}", src.len(), dst.len());
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        hip_check(
            unsafe {
                hipMemcpyAsync(
                    dst.as_u64() as *mut c_void,
                    src.as_ptr() as *const c_void,
                    bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    self.raw,
                )
            },
            "hipMemcpyAsync(H2D)",
        )
    }

    pub fn memcpy_d2h_async<T: Copy>(
        &self,
        dst: &mut [T],
        src: &DevBuf<T>,
    ) -> Result<(), HipError> {
        assert!(dst.len() <= src.len(), "D2H overflow: {} > {}", dst.len(), src.len());
        let bytes = std::mem::size_of_val(dst);
        if bytes == 0 {
            return Ok(());
        }
        hip_check(
            unsafe {
                hipMemcpyAsync(
                    dst.as_mut_ptr() as *mut c_void,
                    src.as_u64() as *const c_void,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    self.raw,
                )
            },
            "hipMemcpyAsync(D2H)",
        )
    }

    pub fn memcpy_d2d_async<T: Copy>(
        &self,
        dst: &mut DevBuf<T>,
        src: &DevBuf<T>,
        count: usize,
    ) -> Result<(), HipError> {
        assert!(count <= dst.len() && count <= src.len());
        let bytes = count * std::mem::size_of::<T>();
        if bytes == 0 {
            return Ok(());
        }
        hip_check(
            unsafe {
                hipMemcpyAsync(
                    dst.as_u64() as *mut c_void,
                    src.as_u64() as *const c_void,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    self.raw,
                )
            },
            "hipMemcpyAsync(D2D)",
        )
    }

    pub fn memset_async<T>(&self, dst: &mut DevBuf<T>, val: u8, count: usize) -> Result<(), HipError> {
        assert!(count <= dst.len());
        let bytes = count * std::mem::size_of::<T>();
        if bytes == 0 {
            return Ok(());
        }
        hip_check(
            unsafe { hipMemsetAsync(dst.as_u64() as *mut c_void, val as i32, bytes, self.raw) },
            "hipMemsetAsync",
        )
    }

    pub fn begin_capture(&self, mode: hipStreamCaptureMode) -> Result<(), HipError> {
        hip_check(unsafe { hipStreamBeginCapture(self.raw, mode) }, "hipStreamBeginCapture")
    }

    pub fn begin_capture_relaxed(&self) -> Result<(), HipError> {
        self.begin_capture(HIP_STREAM_CAPTURE_MODE_RELAXED)
    }

    pub fn end_capture(&self) -> Result<HipGraph, HipError> {
        let mut graph: hipGraph_t = ptr::null_mut();
        hip_check(unsafe { hipStreamEndCapture(self.raw, &mut graph) }, "hipStreamEndCapture")?;
        Ok(HipGraph { raw: graph })
    }

    pub fn end_capture_instantiate(&self) -> Result<HipGraphExec, HipError> {
        let graph = self.end_capture()?;
        graph.instantiate()
    }
}

pub struct HipGraph {
    raw: hipGraph_t,
}

unsafe impl Send for HipGraph {}
unsafe impl Sync for HipGraph {}

impl HipGraph {
    pub fn raw(&self) -> hipGraph_t {
        self.raw
    }

    pub fn instantiate(&self) -> Result<HipGraphExec, HipError> {
        let mut exec: hipGraphExec_t = ptr::null_mut();
        hip_check(
            unsafe { hipGraphInstantiate(&mut exec, self.raw, ptr::null_mut(), ptr::null_mut(), 0) },
            "hipGraphInstantiate",
        )?;
        Ok(HipGraphExec { raw: exec })
    }
}

impl Drop for HipGraph {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = hipGraphDestroy(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

pub struct HipGraphExec {
    raw: hipGraphExec_t,
}

unsafe impl Send for HipGraphExec {}
unsafe impl Sync for HipGraphExec {}

impl HipGraphExec {
    pub fn raw(&self) -> hipGraphExec_t {
        self.raw
    }

    pub fn launch(&self, stream: &HipStream) -> Result<(), HipError> {
        hip_check(unsafe { hipGraphLaunch(self.raw, stream.raw()) }, "hipGraphLaunch")
    }
}

impl Drop for HipGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = hipGraphExecDestroy(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = hipStreamSynchronize(self.raw);
                let _ = hipStreamDestroy(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

pub struct HipEvent {
    raw: hipEvent_t,
}

unsafe impl Send for HipEvent {}
unsafe impl Sync for HipEvent {}

impl HipEvent {
    pub fn new() -> Result<Self, HipError> {
        let mut raw: hipEvent_t = ptr::null_mut();
        hip_check(
            unsafe { hipEventCreateWithFlags(&mut raw, HIP_EVENT_DEFAULT) },
            "hipEventCreateWithFlags",
        )?;
        Ok(Self { raw })
    }

    pub fn new_disable_timing() -> Result<Self, HipError> {
        let mut raw: hipEvent_t = ptr::null_mut();
        hip_check(
            unsafe { hipEventCreateWithFlags(&mut raw, HIP_EVENT_DISABLE_TIMING) },
            "hipEventCreateWithFlags(DISABLE_TIMING)",
        )?;
        Ok(Self { raw })
    }

    pub fn raw(&self) -> hipEvent_t {
        self.raw
    }

    pub fn record(&self, stream: &HipStream) -> Result<(), HipError> {
        hip_check(
            unsafe { hipEventRecord(self.raw, stream.raw()) },
            "hipEventRecord",
        )
    }

    pub fn synchronize(&self) -> Result<(), HipError> {
        hip_check(unsafe { hipEventSynchronize(self.raw) }, "hipEventSynchronize")
    }

    pub fn query(&self) -> Result<bool, HipError> {
        let code = unsafe { hipEventQuery(self.raw) };
        if code == HIP_SUCCESS {
            Ok(true)
        } else if code == HIP_ERROR_NOT_READY {
            Ok(false)
        } else {
            hip_check(code, "hipEventQuery")?;
            unreachable!()
        }
    }

    pub fn elapsed_ms(&self, start: &HipEvent) -> Result<f32, HipError> {
        let mut ms = 0.0f32;
        hip_check(
            unsafe { hipEventElapsedTime(&mut ms, start.raw, self.raw) },
            "hipEventElapsedTime",
        )?;
        Ok(ms)
    }
}

impl Drop for HipEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = hipEventDestroy(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

/// Owned GPU device buffer (`hipMalloc` / `hipFree`).
pub struct DevBuf<T> {
    ptr: *mut c_void,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send> Send for DevBuf<T> {}
unsafe impl<T: Sync> Sync for DevBuf<T> {}

impl<T> DevBuf<T> {
    pub fn alloc(len: usize) -> Result<Self, HipError> {
        let alloc_bytes = len.max(1) * std::mem::size_of::<T>().max(1);
        let mut ptr: *mut c_void = ptr::null_mut();
        hip_check(unsafe { hipMalloc(&mut ptr, alloc_bytes) }, "hipMalloc")?;
        Ok(Self {
            ptr,
            len,
            _marker: PhantomData,
        })
    }

    pub fn alloc_zeroed(len: usize) -> Result<Self, HipError> {
        let buf = Self::alloc(len)?;
        let bytes = len.max(1) * std::mem::size_of::<T>().max(1);
        hip_check(unsafe { hipMemset(buf.ptr, 0, bytes) }, "hipMemset")?;
        Ok(buf)
    }

    pub fn from_slice(src: &[T]) -> Result<Self, HipError>
    where
        T: Copy,
    {
        let mut buf = Self::alloc(src.len())?;
        buf.copy_from_host(src)?;
        Ok(buf)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn byte_len(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    pub fn as_u64(&self) -> u64 {
        self.ptr as usize as u64
    }

    pub fn dev_ptr(&self) -> u64 {
        self.as_u64()
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr as *mut T
    }

    pub fn copy_from_host(&mut self, src: &[T]) -> Result<(), HipError>
    where
        T: Copy,
    {
        assert!(src.len() <= self.len, "H2D overflow: {} > {}", src.len(), self.len());
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        hip_check(
            unsafe {
                hipMemcpy(
                    self.ptr,
                    src.as_ptr() as *const c_void,
                    bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                )
            },
            "hipMemcpy(H2D)",
        )
    }

    pub fn copy_from_host_at(&mut self, elem_offset: usize, src: &[T]) -> Result<(), HipError>
    where
        T: Copy,
    {
        assert!(
            elem_offset + src.len() <= self.len,
            "H2D offset overflow: {}+{} > {}",
            elem_offset,
            src.len(),
            self.len
        );
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        let dst_ptr = (self.ptr as usize + elem_offset * std::mem::size_of::<T>()) as *mut c_void;
        hip_check(
            unsafe {
                hipMemcpy(
                    dst_ptr,
                    src.as_ptr() as *const c_void,
                    bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                )
            },
            "hipMemcpy(H2D at)",
        )
    }

    pub fn copy_to_host(&self, dst: &mut [T]) -> Result<(), HipError>
    where
        T: Copy,
    {
        assert!(dst.len() <= self.len, "D2H overflow: {} > {}", dst.len(), self.len());
        let bytes = std::mem::size_of_val(dst);
        if bytes == 0 {
            return Ok(());
        }
        hip_check(
            unsafe {
                hipMemcpy(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "hipMemcpy(D2H)",
        )
    }

    pub fn copy_from_host_async(&mut self, src: &[T], stream: &HipStream) -> Result<(), HipError>
    where
        T: Copy,
    {
        stream.memcpy_h2d_async(self, src)
    }

    pub fn copy_to_host_async(&self, dst: &mut [T], stream: &HipStream) -> Result<(), HipError>
    where
        T: Copy,
    {
        stream.memcpy_d2h_async(dst, self)
    }

    pub fn zero(&mut self) -> Result<(), HipError> {
        let bytes = self.byte_len();
        if bytes == 0 {
            return Ok(());
        }
        hip_check(unsafe { hipMemset(self.ptr, 0, bytes) }, "hipMemset")
    }

    pub fn zero_async(&mut self, stream: &HipStream) -> Result<(), HipError> {
        let bytes = self.byte_len();
        if bytes == 0 {
            return Ok(());
        }
        hip_check(
            unsafe { hipMemsetAsync(self.ptr, 0, bytes, stream.raw()) },
            "hipMemsetAsync",
        )
    }
}

impl<T> Drop for DevBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = hipFree(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

/// Pinned & optionally device-mapped coherent host buffer (`hipHostMalloc` / `hipHostFree`).
pub struct PinnedMappedBuf<T> {
    host_ptr: *mut c_void,
    dev_ptr: *mut c_void,
    len: usize,
    coherent: bool,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send> Send for PinnedMappedBuf<T> {}
unsafe impl<T: Sync> Sync for PinnedMappedBuf<T> {}

impl<T> PinnedMappedBuf<T> {
    /// Allocate coherent mapped host memory (`hipHostMallocMapped | hipHostMallocCoherent`, fallback `hipHostMallocMapped`).
    pub fn alloc_mapped(len: usize) -> Result<Self, HipError> {
        let bytes = len.max(1) * std::mem::size_of::<T>().max(1);
        let mut host_ptr: *mut c_void = ptr::null_mut();
        let mut coherent = true;
        let rc = unsafe {
            hipHostMalloc(
                &mut host_ptr,
                bytes,
                HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT,
            )
        };
        if rc != HIP_SUCCESS || host_ptr.is_null() {
            coherent = false;
            host_ptr = ptr::null_mut();
            hip_check(
                unsafe { hipHostMalloc(&mut host_ptr, bytes, HIP_HOST_MALLOC_MAPPED) },
                "hipHostMalloc(MAPPED)",
            )?;
        }
        let mut dev_ptr: *mut c_void = ptr::null_mut();
        if let Err(e) = hip_check(
            unsafe { hipHostGetDevicePointer(&mut dev_ptr, host_ptr, 0) },
            "hipHostGetDevicePointer",
        ) {
            unsafe {
                let _ = hipHostFree(host_ptr);
            }
            return Err(e);
        }
        unsafe {
            ptr::write_bytes(host_ptr as *mut u8, 0, bytes);
        }
        Ok(Self {
            host_ptr,
            dev_ptr,
            len,
            coherent,
            _marker: PhantomData,
        })
    }

    /// Allocate standard pinned host staging memory (`hipHostMallocDefault`).
    pub fn alloc_pinned(len: usize) -> Result<Self, HipError> {
        let bytes = len.max(1) * std::mem::size_of::<T>().max(1);
        let mut host_ptr: *mut c_void = ptr::null_mut();
        hip_check(
            unsafe { hipHostMalloc(&mut host_ptr, bytes, HIP_HOST_MALLOC_DEFAULT) },
            "hipHostMalloc(DEFAULT)",
        )?;
        unsafe {
            ptr::write_bytes(host_ptr as *mut u8, 0, bytes);
        }
        Ok(Self {
            host_ptr,
            dev_ptr: ptr::null_mut(),
            len,
            coherent: false,
            _marker: PhantomData,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_coherent(&self) -> bool {
        self.coherent
    }

    pub fn host_ptr(&self) -> *const T {
        self.host_ptr as *const T
    }

    pub fn host_mut_ptr(&mut self) -> *mut T {
        self.host_ptr as *mut T
    }

    pub fn dev_ptr(&self) -> u64 {
        self.dev_ptr as usize as u64
    }

    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.host_ptr as *const T, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr as *mut T, self.len) }
    }
}

impl<T> Drop for PinnedMappedBuf<T> {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe {
                let _ = hipHostFree(self.host_ptr);
            }
            self.host_ptr = ptr::null_mut();
            self.dev_ptr = ptr::null_mut();
        }
    }
}

/// RAII wrapper for `hipHostRegister(..., hipHostRegisterMapped)` + `hipHostGetDevicePointer`
/// enabling zero-copy GPU access to host `tok_embeddings` memory.
pub struct RegisteredMappedHost {
    reg_base: *mut c_void,
    dev_ptr: u64,
    byte_len: usize,
}

unsafe impl Send for RegisteredMappedHost {}
unsafe impl Sync for RegisteredMappedHost {}

impl RegisteredMappedHost {
    /// Register a host byte buffer (`ptr`, `byte_len`) for mapped GPU access.
    /// Automatically page-aligns the registered span to 4 KiB boundaries.
    ///
    /// # Safety
    /// The caller must guarantee the underlying memory `[ptr .. ptr + byte_len)` remains valid and
    /// unfreed for the lifetime of this `RegisteredMappedHost`.
    pub unsafe fn register(ptr: *const u8, byte_len: usize) -> Result<Self, HipError> {
        if ptr.is_null() || byte_len == 0 {
            return Err(HipError {
                code: -1,
                context: "RegisteredMappedHost::register",
                message: "Cannot register null or zero-length host buffer".to_string(),
            });
        }
        const PAGE: usize = 4096;
        let addr = ptr as usize;
        let aligned_start = addr & !(PAGE - 1);
        let offset = addr - aligned_start;
        let aligned_end = (addr + byte_len + PAGE - 1) & !(PAGE - 1);
        let aligned_len = aligned_end - aligned_start;
        let reg_base = aligned_start as *mut c_void;

        let mut rc = hipHostRegister(
            reg_base,
            aligned_len,
            HIP_HOST_REGISTER_MAPPED | HIP_HOST_REGISTER_READ_ONLY,
        );
        if rc != HIP_SUCCESS {
            rc = hipHostRegister(reg_base, aligned_len, HIP_HOST_REGISTER_MAPPED);
        }
        hip_check(rc, "hipHostRegister")?;

        let mut dev_base: *mut c_void = ptr::null_mut();
        if let Err(e) = hip_check(
            hipHostGetDevicePointer(&mut dev_base, reg_base, 0),
            "hipHostGetDevicePointer(registered)",
        ) {
            let _ = hipHostUnregister(reg_base);
            return Err(e);
        }

        Ok(Self {
            reg_base,
            dev_ptr: (dev_base as usize + offset) as u64,
            byte_len,
        })
    }

    pub fn dev_ptr(&self) -> u64 {
        self.dev_ptr
    }

    pub fn byte_len(&self) -> usize {
        self.byte_len
    }
}

impl Drop for RegisteredMappedHost {
    fn drop(&mut self) {
        if !self.reg_base.is_null() {
            unsafe {
                let _ = hipHostUnregister(self.reg_base);
            }
            self.reg_base = ptr::null_mut();
            self.dev_ptr = 0;
        }
    }
}
