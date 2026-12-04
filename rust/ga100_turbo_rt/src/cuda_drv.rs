#![allow(non_camel_case_types, non_snake_case, dead_code)]
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 0x02;
pub const CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS: c_uint = 0x01;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH: c_int = 95;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUipcMemHandle {
    pub reserved: [u8; 64],
}

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;

pub struct CudaDrv {
    _lib: *mut c_void,
    pub cuCtxGetDevice: unsafe extern "C" fn(*mut CUdevice) -> CUresult,
    pub cuDeviceGetPCIBusId: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cuModuleLoadData: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub cuModuleGetFunction: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cuOccupancyMaxActiveBlocksPerMultiprocessor:
        unsafe extern "C" fn(*mut c_int, CUfunction, c_int, usize) -> CUresult,
    pub cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub cuLaunchCooperativeKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
    ) -> CUresult,
    pub cuMemAlloc_v2: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cuMemFree_v2: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cuMemsetD32_v2: unsafe extern "C" fn(CUdeviceptr, c_uint, usize) -> CUresult,
    pub cuMemcpyHtoD_v2: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cuMemHostRegister_v2: unsafe extern "C" fn(*mut c_void, usize, c_uint) -> CUresult,
    pub cuMemHostUnregister: unsafe extern "C" fn(*mut c_void) -> CUresult,
    pub cuMemHostGetDevicePointer_v2: unsafe extern "C" fn(*mut CUdeviceptr, *mut c_void, c_uint) -> CUresult,
    pub cuIpcGetMemHandle: unsafe extern "C" fn(*mut CUipcMemHandle, CUdeviceptr) -> CUresult,
    pub cuIpcOpenMemHandle_v2: unsafe extern "C" fn(*mut CUdeviceptr, CUipcMemHandle, c_uint) -> CUresult,
    pub cuIpcCloseMemHandle: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
}

unsafe impl Send for CudaDrv {}
unsafe impl Sync for CudaDrv {}

unsafe fn load_sym<T>(lib: *mut c_void, name: &[u8]) -> Result<T, String> {
    let ptr = dlsym(lib, name.as_ptr() as *const c_char);
    if ptr.is_null() {
        let s = CStr::from_bytes_with_nul(name).map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        return Err(format!("dlsym failed for {}", s));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

impl CudaDrv {
    pub fn load() -> Result<Self, String> {
        unsafe {
            let lib = dlopen(b"libcuda.so.1\0".as_ptr() as *const c_char, RTLD_NOW | RTLD_GLOBAL);
            if lib.is_null() {
                return Err("dlopen(libcuda.so.1) failed".into());
            }
            Ok(Self {
                _lib: lib,
                cuCtxGetDevice: load_sym(lib, b"cuCtxGetDevice\0")?,
                cuDeviceGetPCIBusId: load_sym(lib, b"cuDeviceGetPCIBusId\0")?,
                cuDeviceGetAttribute: load_sym(lib, b"cuDeviceGetAttribute\0")?,
                cuModuleLoadData: load_sym(lib, b"cuModuleLoadData\0")?,
                cuModuleUnload: load_sym(lib, b"cuModuleUnload\0")?,
                cuModuleGetFunction: load_sym(lib, b"cuModuleGetFunction\0")?,
                cuOccupancyMaxActiveBlocksPerMultiprocessor: load_sym(
                    lib,
                    b"cuOccupancyMaxActiveBlocksPerMultiprocessor\0",
                )?,
                cuLaunchKernel: load_sym(lib, b"cuLaunchKernel\0")?,
                cuLaunchCooperativeKernel: load_sym(lib, b"cuLaunchCooperativeKernel\0")?,
                cuMemAlloc_v2: load_sym(lib, b"cuMemAlloc_v2\0")?,
                cuMemFree_v2: load_sym(lib, b"cuMemFree_v2\0")?,
                cuMemsetD32_v2: load_sym(lib, b"cuMemsetD32_v2\0")?,
                cuMemcpyHtoD_v2: load_sym(lib, b"cuMemcpyHtoD_v2\0")?,
                cuMemHostRegister_v2: load_sym(lib, b"cuMemHostRegister_v2\0")?,
                cuMemHostUnregister: load_sym(lib, b"cuMemHostUnregister\0")?,
                cuMemHostGetDevicePointer_v2: load_sym(lib, b"cuMemHostGetDevicePointer_v2\0")?,
                cuIpcGetMemHandle: load_sym(lib, b"cuIpcGetMemHandle\0")?,
                cuIpcOpenMemHandle_v2: load_sym(lib, b"cuIpcOpenMemHandle_v2\0")?,
                cuIpcCloseMemHandle: load_sym(lib, b"cuIpcCloseMemHandle\0")?,
                cuStreamSynchronize: load_sym(lib, b"cuStreamSynchronize\0")?,
            })
        }
    }
}
