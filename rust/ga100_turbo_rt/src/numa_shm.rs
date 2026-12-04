#![allow(non_camel_case_types)]
use std::ffi::{c_char, c_int, c_long, c_ulong, c_void, CString};
use std::ptr;

use crate::cuda_drv::{
    CUdeviceptr, CudaDrv, CUDA_SUCCESS, CU_MEMHOSTREGISTER_DEVICEMAP, CU_MEMHOSTREGISTER_PORTABLE,
};

pub const SYSMEM_BUF_BYTES: usize = 68 * 1024 * 1024; // 68 MiB (64 MiB base + 4 MiB MCTA slots)

const SYS_SET_MEMPOLICY: c_long = 238; // x86_64 Linux
const MPOL_DEFAULT: c_int = 0;
const MPOL_BIND: c_int = 2;

const O_RDWR: c_int = 2;
const O_CREAT: c_int = 0x40;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_SHARED: c_int = 1;

extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
    fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn ftruncate(fd: c_int, length: i64) -> c_int;
    fn unlink(path: *const c_char) -> c_int;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
}

pub struct NumaShmBuffer {
    pub path: String,
    pub host_ptr: *mut c_void,
    pub dev_ptr: CUdeviceptr,
    pub size: usize,
    pub is_creator: bool,
    pub registered: bool,
}

unsafe impl Send for NumaShmBuffer {}
unsafe impl Sync for NumaShmBuffer {}

impl NumaShmBuffer {
    /// Allocate or open a 64 MiB shared memory buffer in /dev/shm.
    /// If `is_creator` is true, sets MPOL_BIND on `numa_node` before faulting all
    /// pages to guarantee physical residency on the target EPYC socket's DDR channels.
    pub fn open_or_create(name: &str, numa_node: i32, is_creator: bool) -> Result<Self, String> {
        let path = format!("/dev/shm/{}", name);
        let cpath = CString::new(path.clone()).map_err(|_| "invalid shm name")?;
        unsafe {
            let flags = if is_creator { O_RDWR | O_CREAT } else { O_RDWR };
            let fd = open(cpath.as_ptr(), flags, 0o600 as c_int);
            if fd < 0 {
                return Err(format!("open({}) failed (creator={})", path, is_creator));
            }
            if is_creator {
                if ftruncate(fd, SYSMEM_BUF_BYTES as i64) != 0 {
                    close(fd);
                    return Err(format!("ftruncate({}) failed", path));
                }
            }

            if is_creator && numa_node >= 0 && numa_node < 64 {
                let mask: c_ulong = 1u64 << (numa_node as u32);
                let _ = syscall(SYS_SET_MEMPOLICY, MPOL_BIND, &mask as *const c_ulong, 64 as c_ulong);
            }

            let ptr = mmap(ptr::null_mut(), SYSMEM_BUF_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            close(fd);
            if ptr == (-1isize) as *mut c_void || ptr.is_null() {
                if is_creator {
                    let _ = syscall(SYS_SET_MEMPOLICY, MPOL_DEFAULT, ptr::null::<c_ulong>(), 0 as c_ulong);
                }
                return Err(format!("mmap({}) failed", path));
            }

            if is_creator {
                // Fault and zero every 4 KiB page while MPOL_BIND is active!
                ptr::write_bytes(ptr as *mut u8, 0, SYSMEM_BUF_BYTES);
                let _ = syscall(SYS_SET_MEMPOLICY, MPOL_DEFAULT, ptr::null::<c_ulong>(), 0 as c_ulong);
            }

            Ok(Self {
                path,
                host_ptr: ptr,
                dev_ptr: 0,
                size: SYSMEM_BUF_BYTES,
                is_creator,
                registered: false,
            })
        }
    }

    pub fn register_cuda(&mut self, drv: &CudaDrv) -> Result<CUdeviceptr, String> {
        if self.registered {
            return Ok(self.dev_ptr);
        }
        unsafe {
            let rc = (drv.cuMemHostRegister_v2)(
                self.host_ptr,
                self.size,
                CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP,
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuMemHostRegister_v2({}) failed rc={}", self.path, rc));
            }
            let mut dptr: CUdeviceptr = 0;
            let rc2 = (drv.cuMemHostGetDevicePointer_v2)(&mut dptr, self.host_ptr, 0);
            if rc2 != CUDA_SUCCESS {
                let _ = (drv.cuMemHostUnregister)(self.host_ptr);
                return Err(format!("cuMemHostGetDevicePointer_v2({}) failed rc={}", self.path, rc2));
            }
            self.dev_ptr = dptr;
            self.registered = true;
            Ok(dptr)
        }
    }

    pub fn cleanup(&mut self, drv: &CudaDrv) {
        unsafe {
            if self.registered {
                let _ = (drv.cuMemHostUnregister)(self.host_ptr);
                self.registered = false;
            }
            if !self.host_ptr.is_null() {
                let _ = munmap(self.host_ptr, self.size);
                self.host_ptr = ptr::null_mut();
            }
            if self.is_creator {
                if let Ok(cpath) = CString::new(self.path.clone()) {
                    let _ = unlink(cpath.as_ptr());
                }
            }
        }
    }
}
