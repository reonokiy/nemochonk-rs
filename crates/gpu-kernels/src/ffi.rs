// Raw FFI bindings to ROCm libamdhip64.so (zero external dependencies)
#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void};

pub type hipError_t = c_int;
pub type hipMemcpyKind = c_int;
pub type hipStream_t = *mut c_void;
pub type hipEvent_t = *mut c_void;
pub type hipModule_t = *mut c_void;
pub type hipFunction_t = *mut c_void;
pub type hipGraph_t = *mut c_void;
pub type hipGraphExec_t = *mut c_void;
pub type hipGraphNode_t = *mut c_void;
pub type hipStreamCaptureMode = c_uint;

pub const HIP_STREAM_CAPTURE_MODE_GLOBAL: hipStreamCaptureMode = 0;
pub const HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL: hipStreamCaptureMode = 1;
pub const HIP_STREAM_CAPTURE_MODE_RELAXED: hipStreamCaptureMode = 2;

pub const HIP_SUCCESS: hipError_t = 0;
pub const HIP_ERROR_NOT_READY: hipError_t = 600;

pub const HIP_MEMCPY_HOST_TO_HOST: hipMemcpyKind = 0;
pub const HIP_MEMCPY_HOST_TO_DEVICE: hipMemcpyKind = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: hipMemcpyKind = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: hipMemcpyKind = 3;
pub const HIP_MEMCPY_DEFAULT: hipMemcpyKind = 4;

pub const HIP_STREAM_DEFAULT: c_uint = 0x0;
pub const HIP_STREAM_NON_BLOCKING: c_uint = 0x1;

pub const HIP_EVENT_DEFAULT: c_uint = 0x0;
pub const HIP_EVENT_BLOCKING_SYNC: c_uint = 0x1;
pub const HIP_EVENT_DISABLE_TIMING: c_uint = 0x2;

pub const HIP_HOST_MALLOC_DEFAULT: c_uint = 0x0;
pub const HIP_HOST_MALLOC_PORTABLE: c_uint = 0x1;
pub const HIP_HOST_MALLOC_MAPPED: c_uint = 0x2;
pub const HIP_HOST_MALLOC_WRITE_COMBINED: c_uint = 0x4;
pub const HIP_HOST_MALLOC_COHERENT: c_uint = 0x4000_0000;

pub const HIP_HOST_REGISTER_DEFAULT: c_uint = 0x0;
pub const HIP_HOST_REGISTER_PORTABLE: c_uint = 0x1;
pub const HIP_HOST_REGISTER_MAPPED: c_uint = 0x2;
pub const HIP_HOST_REGISTER_READ_ONLY: c_uint = 0x8;

/// Exact 1472-byte layout of `hipDeviceProp_tR0600` on ROCm 7.15 x86_64.
#[repr(C, align(8))]
#[derive(Clone)]
pub struct HipDevicePropR0600 {
    pub raw: [u8; 1472],
}

const _: () = assert!(std::mem::size_of::<HipDevicePropR0600>() == 1472);

impl Default for HipDevicePropR0600 {
    fn default() -> Self {
        Self { raw: [0u8; 1472] }
    }
}

impl HipDevicePropR0600 {
    fn read_cstr(&self, off: usize, max_len: usize) -> String {
        let slice = &self.raw[off..off + max_len];
        let len = slice.iter().position(|&b| b == 0).unwrap_or(max_len);
        String::from_utf8_lossy(&slice[..len]).into_owned()
    }

    fn read_i32(&self, off: usize) -> i32 {
        i32::from_ne_bytes(self.raw[off..off + 4].try_into().unwrap())
    }

    fn read_usize(&self, off: usize) -> usize {
        usize::from_ne_bytes(self.raw[off..off + 8].try_into().unwrap())
    }

    pub fn name(&self) -> String {
        self.read_cstr(0, 256)
    }

    pub fn total_global_mem(&self) -> usize {
        self.read_usize(288)
    }

    pub fn warp_size(&self) -> i32 {
        self.read_i32(308)
    }

    pub fn multi_processor_count(&self) -> i32 {
        self.read_i32(388)
    }

    pub fn integrated(&self) -> i32 {
        self.read_i32(396)
    }

    pub fn can_map_host_memory(&self) -> i32 {
        self.read_i32(400)
    }

    pub fn can_use_host_ptr_for_registered_mem(&self) -> i32 {
        self.read_i32(684)
    }

    pub fn host_register_supported(&self) -> i32 {
        self.read_i32(728)
    }

    pub fn gcn_arch_name(&self) -> String {
        self.read_cstr(1160, 256)
    }
}

extern "C" {
    pub fn hipGetErrorString(hip_error: hipError_t) -> *const c_char;
    pub fn hipGetDeviceCount(count: *mut c_int) -> hipError_t;
    pub fn hipSetDevice(device_id: c_int) -> hipError_t;
    pub fn hipGetDevicePropertiesR0600(prop: *mut HipDevicePropR0600, device_id: c_int) -> hipError_t;
    pub fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> hipError_t;

    pub fn hipMalloc(dev_ptr: *mut *mut c_void, size: usize) -> hipError_t;
    pub fn hipFree(dev_ptr: *mut c_void) -> hipError_t;

    pub fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: c_uint) -> hipError_t;
    pub fn hipHostFree(ptr: *mut c_void) -> hipError_t;
    pub fn hipHostRegister(host_ptr: *mut c_void, size: usize, flags: c_uint) -> hipError_t;
    pub fn hipHostUnregister(host_ptr: *mut c_void) -> hipError_t;
    pub fn hipHostGetDevicePointer(
        dev_ptr: *mut *mut c_void,
        host_ptr: *mut c_void,
        flags: c_uint,
    ) -> hipError_t;

    pub fn hipStreamCreate(stream: *mut hipStream_t) -> hipError_t;
    pub fn hipStreamCreateWithFlags(stream: *mut hipStream_t, flags: c_uint) -> hipError_t;
    pub fn hipStreamDestroy(stream: hipStream_t) -> hipError_t;
    pub fn hipStreamSynchronize(stream: hipStream_t) -> hipError_t;
    pub fn hipStreamQuery(stream: hipStream_t) -> hipError_t;
    pub fn hipStreamWaitEvent(stream: hipStream_t, event: hipEvent_t, flags: c_uint) -> hipError_t;

    pub fn hipEventCreateWithFlags(event: *mut hipEvent_t, flags: c_uint) -> hipError_t;
    pub fn hipEventDestroy(event: hipEvent_t) -> hipError_t;
    pub fn hipEventRecord(event: hipEvent_t, stream: hipStream_t) -> hipError_t;
    pub fn hipEventSynchronize(event: hipEvent_t) -> hipError_t;
    pub fn hipEventQuery(event: hipEvent_t) -> hipError_t;
    pub fn hipEventElapsedTime(ms: *mut f32, start: hipEvent_t, stop: hipEvent_t) -> hipError_t;

    pub fn hipMemcpy(
        dst: *mut c_void,
        src: *const c_void,
        size_bytes: usize,
        kind: hipMemcpyKind,
    ) -> hipError_t;
    pub fn hipMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size_bytes: usize,
        kind: hipMemcpyKind,
        stream: hipStream_t,
    ) -> hipError_t;
    pub fn hipMemcpy2DAsync(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
        kind: hipMemcpyKind,
        stream: hipStream_t,
    ) -> hipError_t;
    pub fn hipMemset(dst: *mut c_void, value: c_int, size_bytes: usize) -> hipError_t;
    pub fn hipMemsetAsync(
        dst: *mut c_void,
        value: c_int,
        size_bytes: usize,
        stream: hipStream_t,
    ) -> hipError_t;

    pub fn hipModuleLoadData(module: *mut hipModule_t, image: *const c_void) -> hipError_t;
    pub fn hipModuleUnload(module: hipModule_t) -> hipError_t;
    pub fn hipModuleGetFunction(
        function: *mut hipFunction_t,
        module: hipModule_t,
        kname: *const c_char,
    ) -> hipError_t;
    pub fn hipModuleLaunchKernel(
        f: hipFunction_t,
        grid_dim_x: c_uint,
        grid_dim_y: c_uint,
        grid_dim_z: c_uint,
        block_dim_x: c_uint,
        block_dim_y: c_uint,
        block_dim_z: c_uint,
        shared_mem_bytes: c_uint,
        stream: hipStream_t,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> hipError_t;

    pub fn hipStreamBeginCapture(stream: hipStream_t, mode: hipStreamCaptureMode) -> hipError_t;
    pub fn hipStreamEndCapture(stream: hipStream_t, graph: *mut hipGraph_t) -> hipError_t;
    pub fn hipGraphInstantiate(
        graph_exec: *mut hipGraphExec_t,
        graph: hipGraph_t,
        error_node: *mut hipGraphNode_t,
        log_buffer: *mut c_char,
        buffer_size: usize,
    ) -> hipError_t;
    pub fn hipGraphLaunch(graph_exec: hipGraphExec_t, stream: hipStream_t) -> hipError_t;
    pub fn hipGraphDestroy(graph: hipGraph_t) -> hipError_t;
    pub fn hipGraphExecDestroy(graph_exec: hipGraphExec_t) -> hipError_t;
}
