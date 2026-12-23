//! The functions of the CUDA driver API that are used here, with the signatures of `cuda.h`.

use libloading::Library;
use std::ffi::{c_char, c_int, c_uchar, c_uint, c_void};

pub(super) type Status = c_int;
pub(super) type Pointer = u64;
pub(super) type Handle = *mut c_void;

pub(super) const OUT_OF_MEMORY: Status = 2; // CUDA_ERROR_OUT_OF_MEMORY
pub(super) const DEVICE: c_int = 2; // CU_MEMORYTYPE_DEVICE
pub(super) const MAX_PITCH: c_int = 11; // CU_DEVICE_ATTRIBUTE_MAX_PITCH
pub(super) const MAX_SHARED: c_int = 97; // CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
pub(super) const MAJOR: c_int = 75; // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
pub(super) const SET_SHARED: c_int = 8; // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
/// More dynamic shared memory than this has to be asked for.
pub(super) const PLAIN_SHARED: u32 = 48 << 10;

/// `CUDA_MEMCPY2D`.
#[repr(C)]
pub(super) struct Copy2d {
    pub(super) src_x: usize,
    pub(super) src_y: usize,
    pub(super) src_type: c_int,
    pub(super) src_host: *const c_void,
    pub(super) src: Pointer,
    pub(super) src_array: Handle,
    pub(super) src_pitch: usize,
    pub(super) dst_x: usize,
    pub(super) dst_y: usize,
    pub(super) dst_type: c_int,
    pub(super) dst_host: *mut c_void,
    pub(super) dst: Pointer,
    pub(super) dst_array: Handle,
    pub(super) dst_pitch: usize,
    pub(super) width: usize,
    pub(super) height: usize,
}

macro_rules! functions {
    ($($name:ident = $symbol:literal ($($arg:ty),*);)*) => {
        #[allow(non_snake_case)]
        pub(super) struct Functions { $(pub(super) $name: unsafe extern "C" fn($($arg),*) -> Status,)* }

        impl Functions {
            pub(super) fn new(library: &Library) -> Result<Functions, libloading::Error> {
                // SAFETY: the types are those of `cuda.h`, and `Gpu` keeps the library open as long as the functions
                unsafe { Ok(Functions { $($name: *library.get(concat!($symbol, "\0").as_bytes())?,)* }) }
            }
        }
    };
}

functions! {
    init = "cuInit"(c_uint);
    device = "cuDeviceGet"(*mut c_int, c_int);
    attribute = "cuDeviceGetAttribute"(*mut c_int, c_int, c_int);
    retain = "cuDevicePrimaryCtxRetain"(*mut Handle, c_int);
    release = "cuDevicePrimaryCtxRelease_v2"(c_int);
    set_current = "cuCtxSetCurrent"(Handle);
    stream = "cuStreamCreate"(*mut Handle, c_uint);
    destroy = "cuStreamDestroy_v2"(Handle);
    synchronize = "cuStreamSynchronize"(Handle);
    alloc = "cuMemAlloc_v2"(*mut Pointer, usize);
    free = "cuMemFree_v2"(Pointer);
    to_device = "cuMemcpyHtoDAsync_v2"(Pointer, *const c_void, usize, Handle);
    to_host = "cuMemcpyDtoHAsync_v2"(*mut c_void, Pointer, usize, Handle);
    copy = "cuMemcpyDtoDAsync_v2"(Pointer, Pointer, usize, Handle);
    fill = "cuMemsetD8Async"(Pointer, c_uchar, usize, Handle);
    fill_2d = "cuMemsetD2D8Async"(Pointer, usize, c_uchar, usize, usize, Handle);
    copy_2d = "cuMemcpy2DAsync_v2"(*const Copy2d, Handle);
    load = "cuModuleLoadData"(*mut Handle, *const c_void);
    unload = "cuModuleUnload"(Handle);
    function = "cuModuleGetFunction"(*mut Handle, Handle, *const c_char);
    param = "cuFuncGetParamInfo"(Handle, usize, *mut usize, *mut usize);
    set_attribute = "cuFuncSetAttribute"(Handle, c_int, c_int);
    launch = "cuLaunchKernel"(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void);
    error_text = "cuGetErrorString"(Status, *mut *const c_char);
}
