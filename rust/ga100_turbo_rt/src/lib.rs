mod cuda_drv;
mod numa_shm;
mod topology;

use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;

use cuda_drv::{
    CUdevice, CUdeviceptr, CUfunction, CUipcMemHandle, CUmodule, CUstream, CudaDrv, CUDA_SUCCESS,
    CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS,
};
use numa_shm::NumaShmBuffer;
use topology::probe_pci_topology;

const P2P_MAILBOX_BYTES: usize = 36 * 1024 * 1024; // 36 MiB BAR1 mailbox per rank (32 MiB + 4 MiB MCTA)
const MAX_CTAS: usize = 64;
const MCTA_CTAS: u32 = 8;
const MCTA_SEQ_COUNT: usize = 16 * 8; // 16 tokens * 8 CTAs
const MCTA_SCRATCH_BYTES: usize = 16 * 2 * 8 * 64; // 16 KiB local L2 partial-ss scratchpad
const MCTA_FLAG_OFF: u64 = 0x0002_0000;
const MCTA_FLAG_BYTES: usize = 128 * 512; // 16 tokens * 8 CTAs * 8 ranks * 64B = 64 KiB
const FLAG_MULTI_CTA: u32 = 0x10;
const FLAG_FORCE_1CTA: u32 = 0x20;
const DISPATCH_NONE: u32 = 0;
const DISPATCH_1CTA_SYSMEM: u32 = 1;
const DISPATCH_1CTA_P2P: u32 = 2;
const DISPATCH_MCTA_SYSMEM: u32 = 3;
const DISPATCH_MCTA_P2P: u32 = 4;

static EMBEDDED_SM80_CUBIN: &[u8] = include_bytes!("../../../build/ga100_turbo_sm80.cubin");
static CUDA_DRV: OnceLock<Result<CudaDrv, String>> = OnceLock::new();

fn drv() -> Result<&'static CudaDrv, String> {
    CUDA_DRV
        .get_or_init(CudaDrv::load)
        .as_ref()
        .map_err(|e| e.clone())
}

pub struct TurboComm {
    rank: u32,
    tp: u32,
    numa_mask: u32,
    my_numa: u32,
    dual_numa: bool,
    p2p_decode_max_tokens: u32,
    use_p2p_prefill: bool,
    mcta_fused: bool,
    mcta_ar: bool,
    mcta_max_coop_blocks_sys: u32,
    mcta_max_coop_blocks_p2p: u32,
    last_fused_path: AtomicU32,

    module: CUmodule,
    fn_1shot_sysmem: CUfunction,
    fn_1shot_p2p: CUfunction,
    fn_prefill_hier: CUfunction,
    fn_prefill_p2p: CUfunction,
    fn_mcta_sysmem: CUfunction,
    fn_mcta_p2p: CUfunction,

    shm_s0: Option<NumaShmBuffer>,
    shm_s1: Option<NumaShmBuffer>,
    ar_s0_va: CUdeviceptr,
    ar_s1_va: CUdeviceptr,

    ar_seq_va: CUdeviceptr,       // u32[64] in local VRAM (1-shot & prefill seq)
    ar_mcta_seq_va: CUdeviceptr,  // u32[2*128] in local VRAM (base: sysmem=[0..128), p2p=[128..256))
    ar_mcta_seq_sys_va: CUdeviceptr,
    ar_mcta_seq_p2p_va: CUdeviceptr,
    ar_mcta_va: CUdeviceptr,      // 2 * 16 KiB in local VRAM (base: sysmem + p2p partial-ss scratchpads)
    ar_mcta_sys_va: CUdeviceptr,
    ar_mcta_p2p_va: CUdeviceptr,
    my_mb_va: CUdeviceptr,        // 36 MiB local BAR1 mailbox (if P2P allocated)
    peer_table_va: CUdeviceptr,   // u64[8] device table of peer_mb_va[0..tp-1]
    opened_peers: Vec<CUdeviceptr>,
}

/// Probe the current CUDA context GPU PCIe topology (BDF, NUMA node, PCI device ID, root bridge hash).
#[no_mangle]
pub unsafe extern "C" fn ga100_turbo_probe_current_device(
    bdf_buf: *mut c_char,
    bdf_buf_len: c_int,
    numa_out: *mut i32,
    device_id_out: *mut u32,
    root_hash_out: *mut u64,
) -> c_int {
    let d = match drv() {
        Ok(x) => x,
        Err(_) => return -1,
    };
    let mut dev: CUdevice = 0;
    if (d.cuCtxGetDevice)(&mut dev) != CUDA_SUCCESS {
        return -2;
    }
    let mut raw_bdf = [0u8; 64];
    if (d.cuDeviceGetPCIBusId)(raw_bdf.as_mut_ptr() as *mut c_char, 64, dev) != CUDA_SUCCESS {
        return -3;
    }
    let bdf_str = CStr::from_ptr(raw_bdf.as_ptr() as *const c_char).to_string_lossy();
    let topo = probe_pci_topology(&bdf_str);
    if !bdf_buf.is_null() && bdf_buf_len > 1 {
        let bytes = topo.bdf.as_bytes();
        let n = bytes.len().min((bdf_buf_len - 1) as usize);
        ptr::copy_nonoverlapping(bytes.as_ptr(), bdf_buf as *mut u8, n);
        *bdf_buf.add(n) = 0;
    }
    if !numa_out.is_null() {
        *numa_out = topo.numa_node;
    }
    if !device_id_out.is_null() {
        *device_id_out = topo.device_id;
    }
    if !root_hash_out.is_null() {
        *root_hash_out = topo.root_bridge_hash;
    }
    0
}

/// Phase 1: Create local communicator state, load embedded SM80 SASS cubin, allocate VRAM seq/scratch buffers,
/// create NUMA-pinned shm(s) on creator ranks, and optionally allocate local 36 MiB BAR1 mailbox + IPC handle.
#[no_mangle]
pub unsafe extern "C" fn ga100_turbo_create(
    rank: u32,
    tp: u32,
    session_cstr: *const c_char,
    numa_mask: u32,
    my_numa: u32,
    dual_numa: u32,
    s0_numa_node: i32,
    s1_numa_node: i32,
    is_s0_creator: u32,
    is_s1_creator: u32,
    alloc_p2p: u32,
    ipc_handle_out: *mut u8, // 64 bytes
) -> *mut TurboComm {
    let d = match drv() {
        Ok(x) => x,
        Err(e) => {
            eprintln!("[ga100_turbo_rt] CUDA load failed: {}", e);
            return ptr::null_mut();
        }
    };
    let session = CStr::from_ptr(session_cstr).to_string_lossy().into_owned();

    let mut module: CUmodule = ptr::null_mut();
    let rc = (d.cuModuleLoadData)(&mut module, EMBEDDED_SM80_CUBIN.as_ptr() as *const c_void);
    if rc != CUDA_SUCCESS {
        eprintln!("[ga100_turbo_rt] cuModuleLoadData failed rc={}", rc);
        return ptr::null_mut();
    }

    let get_fn = |name: &[u8]| -> Option<CUfunction> {
        let mut f: CUfunction = ptr::null_mut();
        if (d.cuModuleGetFunction)(&mut f, module, name.as_ptr() as *const c_char) == CUDA_SUCCESS {
            Some(f)
        } else {
            None
        }
    };

    let (fn_1shot_sysmem, fn_1shot_p2p, fn_prefill_hier, fn_prefill_p2p, fn_mcta_sysmem, fn_mcta_p2p) = match (
        get_fn(b"ga100_ar_1shot_sysmem_bf16\0"),
        get_fn(b"ga100_ar_1shot_p2p_bf16\0"),
        get_fn(b"ga100_ar_prefill_hier_bf16\0"),
        get_fn(b"ga100_ar_prefill_p2p_bf16\0"),
        get_fn(b"ga100_ar_mcta_sysmem_bf16\0"),
        get_fn(b"ga100_ar_mcta_p2p_bf16\0"),
    ) {
        (Some(a), Some(b), Some(c), Some(e), Some(f), Some(g)) => (a, b, c, e, f, g),
        _ => {
            eprintln!("[ga100_turbo_rt] cuModuleGetFunction failed");
            let _ = (d.cuModuleUnload)(module);
            return ptr::null_mut();
        }
    };

    let mut ar_seq_va: CUdeviceptr = 0;
    if (d.cuMemAlloc_v2)(&mut ar_seq_va, MAX_CTAS * 4) != CUDA_SUCCESS {
        let _ = (d.cuModuleUnload)(module);
        return ptr::null_mut();
    }
    let _ = (d.cuMemsetD32_v2)(ar_seq_va, 0, MAX_CTAS);

    let mut ar_mcta_seq_va: CUdeviceptr = 0;
    if (d.cuMemAlloc_v2)(&mut ar_mcta_seq_va, 2 * MCTA_SEQ_COUNT * 4) != CUDA_SUCCESS {
        let _ = (d.cuMemFree_v2)(ar_seq_va);
        let _ = (d.cuModuleUnload)(module);
        return ptr::null_mut();
    }
    let _ = (d.cuMemsetD32_v2)(ar_mcta_seq_va, 0, 2 * MCTA_SEQ_COUNT);
    let ar_mcta_seq_sys_va = ar_mcta_seq_va;
    let ar_mcta_seq_p2p_va = ar_mcta_seq_va + (MCTA_SEQ_COUNT * 4) as u64;

    let mut ar_mcta_va: CUdeviceptr = 0;
    if (d.cuMemAlloc_v2)(&mut ar_mcta_va, 2 * MCTA_SCRATCH_BYTES) != CUDA_SUCCESS {
        let _ = (d.cuMemFree_v2)(ar_mcta_seq_va);
        let _ = (d.cuMemFree_v2)(ar_seq_va);
        let _ = (d.cuModuleUnload)(module);
        return ptr::null_mut();
    }
    let _ = (d.cuMemsetD32_v2)(ar_mcta_va, 0, (2 * MCTA_SCRATCH_BYTES) / 4);
    let ar_mcta_sys_va = ar_mcta_va;
    let ar_mcta_p2p_va = ar_mcta_va + MCTA_SCRATCH_BYTES as u64;

    let mut shm_s0 = None;
    if is_s0_creator != 0 {
        let name = format!("ga100_turbo_{}_s0", session);
        match NumaShmBuffer::open_or_create(&name, s0_numa_node, true) {
            Ok(buf) => shm_s0 = Some(buf),
            Err(e) => {
                eprintln!("[ga100_turbo_rt] {}", e);
                let _ = (d.cuMemFree_v2)(ar_mcta_va);
                let _ = (d.cuMemFree_v2)(ar_mcta_seq_va);
                let _ = (d.cuMemFree_v2)(ar_seq_va);
                let _ = (d.cuModuleUnload)(module);
                return ptr::null_mut();
            }
        }
    }
    let mut shm_s1 = None;
    if dual_numa != 0 && is_s1_creator != 0 {
        let name = format!("ga100_turbo_{}_s1", session);
        match NumaShmBuffer::open_or_create(&name, s1_numa_node, true) {
            Ok(buf) => shm_s1 = Some(buf),
            Err(e) => {
                eprintln!("[ga100_turbo_rt] {}", e);
                if let Some(mut b) = shm_s0 { b.cleanup(d); }
                let _ = (d.cuMemFree_v2)(ar_mcta_va);
                let _ = (d.cuMemFree_v2)(ar_mcta_seq_va);
                let _ = (d.cuMemFree_v2)(ar_seq_va);
                let _ = (d.cuModuleUnload)(module);
                return ptr::null_mut();
            }
        }
    }

    let mut my_mb_va: CUdeviceptr = 0;
    if alloc_p2p != 0 {
        if (d.cuMemAlloc_v2)(&mut my_mb_va, P2P_MAILBOX_BYTES) == CUDA_SUCCESS {
            let _ = (d.cuMemsetD32_v2)(my_mb_va, 0, P2P_MAILBOX_BYTES / 4);
            let mut h = CUipcMemHandle { reserved: [0u8; 64] };
            if (d.cuIpcGetMemHandle)(&mut h, my_mb_va) == CUDA_SUCCESS && !ipc_handle_out.is_null() {
                ptr::copy_nonoverlapping(h.reserved.as_ptr(), ipc_handle_out, 64);
            } else {
                let _ = (d.cuMemFree_v2)(my_mb_va);
                my_mb_va = 0;
            }
        }
    }

    let mut dev: CUdevice = 0;
    let mut coop_attr: c_int = 0;
    let mut sm_count: c_int = 0;
    let mut blk_sys: c_int = 0;
    let mut blk_p2p: c_int = 0;
    if (d.cuCtxGetDevice)(&mut dev) == CUDA_SUCCESS
        && (d.cuDeviceGetAttribute)(&mut coop_attr, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, dev) == CUDA_SUCCESS
        && coop_attr != 0
        && (d.cuDeviceGetAttribute)(&mut sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) == CUDA_SUCCESS
        && sm_count > 0
    {
        let _ = (d.cuOccupancyMaxActiveBlocksPerMultiprocessor)(&mut blk_sys, fn_mcta_sysmem, 128, 1024);
        let _ = (d.cuOccupancyMaxActiveBlocksPerMultiprocessor)(&mut blk_p2p, fn_mcta_p2p, 128, 1024);
    }
    let mcta_max_coop_blocks_sys = if sm_count > 0 && blk_sys > 0 {
        (sm_count as u32).saturating_mul(blk_sys as u32)
    } else {
        0
    };
    let mcta_max_coop_blocks_p2p = if sm_count > 0 && blk_p2p > 0 {
        (sm_count as u32).saturating_mul(blk_p2p as u32)
    } else {
        0
    };

    Box::into_raw(Box::new(TurboComm {
        rank,
        tp,
        numa_mask,
        my_numa,
        dual_numa: dual_numa != 0,
        p2p_decode_max_tokens: 0,
        use_p2p_prefill: false,
        mcta_fused: false,
        mcta_ar: false,
        mcta_max_coop_blocks_sys,
        mcta_max_coop_blocks_p2p,
        last_fused_path: AtomicU32::new(DISPATCH_NONE),
        module,
        fn_1shot_sysmem,
        fn_1shot_p2p,
        fn_prefill_hier,
        fn_prefill_p2p,
        fn_mcta_sysmem,
        fn_mcta_p2p,
        shm_s0,
        shm_s1,
        ar_s0_va: 0,
        ar_s1_va: 0,
        ar_seq_va,
        ar_mcta_seq_va,
        ar_mcta_seq_sys_va,
        ar_mcta_seq_p2p_va,
        ar_mcta_va,
        ar_mcta_sys_va,
        ar_mcta_p2p_va,
        my_mb_va,
        peer_table_va: 0,
        opened_peers: Vec::new(),
    }))
}

/// Phase 2 (after cpu_group.barrier()): Open & CUDA-register shm buffer(s),
/// and optionally open peer BAR1 IPC handles into device `peer_table_va`.
#[no_mangle]
pub unsafe extern "C" fn ga100_turbo_connect(
    comm_ptr: *mut TurboComm,
    session_cstr: *const c_char,
    s0_numa_node: i32,
    s1_numa_node: i32,
    all_ipc_handles: *const u8,
    p2p_decode_max_tokens: u32,
    enable_p2p_prefill: u32,
) -> c_int {
    if comm_ptr.is_null() {
        return -1;
    }
    let comm = &mut *comm_ptr;
    let d = match drv() {
        Ok(x) => x,
        Err(_) => return -2,
    };
    let session = CStr::from_ptr(session_cstr).to_string_lossy().into_owned();

    if comm.shm_s0.is_none() {
        let name = format!("ga100_turbo_{}_s0", session);
        match NumaShmBuffer::open_or_create(&name, s0_numa_node, false) {
            Ok(b) => comm.shm_s0 = Some(b),
            Err(e) => {
                eprintln!("[ga100_turbo_rt] {}", e);
                return -3;
            }
        }
    }
    match comm.shm_s0.as_mut().unwrap().register_cuda(d) {
        Ok(va) => comm.ar_s0_va = va,
        Err(e) => {
            eprintln!("[ga100_turbo_rt] {}", e);
            return -4;
        }
    }

    if comm.dual_numa {
        if comm.shm_s1.is_none() {
            let name = format!("ga100_turbo_{}_s1", session);
            match NumaShmBuffer::open_or_create(&name, s1_numa_node, false) {
                Ok(b) => comm.shm_s1 = Some(b),
                Err(e) => {
                    eprintln!("[ga100_turbo_rt] {}", e);
                    return -5;
                }
            }
        }
        match comm.shm_s1.as_mut().unwrap().register_cuda(d) {
            Ok(va) => comm.ar_s1_va = va,
            Err(e) => {
                eprintln!("[ga100_turbo_rt] {}", e);
                return -6;
            }
        }
    } else {
        comm.ar_s1_va = comm.ar_s0_va;
    }

    let want_p2p = (p2p_decode_max_tokens != 0 || enable_p2p_prefill != 0)
        && comm.my_mb_va != 0
        && !all_ipc_handles.is_null();

    if want_p2p {
        let mut table = [0u64; 8];
        let mut ok = true;
        for p in 0..(comm.tp as usize) {
            if p == comm.rank as usize {
                table[p] = comm.my_mb_va;
            } else {
                let mut h = CUipcMemHandle { reserved: [0u8; 64] };
                ptr::copy_nonoverlapping(all_ipc_handles.add(p * 64), h.reserved.as_mut_ptr(), 64);
                let mut peer_va: CUdeviceptr = 0;
                let rc = (d.cuIpcOpenMemHandle_v2)(&mut peer_va, h, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS);
                if rc != CUDA_SUCCESS || peer_va == 0 {
                    eprintln!("[ga100_turbo_rt] rank {} cuIpcOpenMemHandle peer {} failed rc={}, falling back to Dual-NUMA sysmem", comm.rank, p, rc);
                    ok = false;
                    break;
                }
                table[p] = peer_va;
                comm.opened_peers.push(peer_va);
            }
        }
        if ok {
            let mut tbl_va: CUdeviceptr = 0;
            if (d.cuMemAlloc_v2)(&mut tbl_va, 64) == CUDA_SUCCESS
                && (d.cuMemcpyHtoD_v2)(tbl_va, table.as_ptr() as *const c_void, 64) == CUDA_SUCCESS
            {
                comm.peer_table_va = tbl_va;
                comm.p2p_decode_max_tokens = p2p_decode_max_tokens;
                comm.use_p2p_prefill = enable_p2p_prefill != 0;
            } else {
                ok = false;
            }
        }
        if !ok {
            for va in comm.opened_peers.drain(..) {
                let _ = (d.cuIpcCloseMemHandle)(va);
            }
            comm.p2p_decode_max_tokens = 0;
            comm.use_p2p_prefill = false;
        }
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn ga100_turbo_set_p2p_mode(
    comm_ptr: *mut TurboComm,
    p2p_decode_max_tokens: u32,
    use_p2p_prefill: u32,
) {
    if comm_ptr.is_null() {
        return;
    }
    let comm = &mut *comm_ptr;
    if comm.peer_table_va != 0 {
        comm.p2p_decode_max_tokens = p2p_decode_max_tokens;
        comm.use_p2p_prefill = use_p2p_prefill != 0;
    } else {
        comm.p2p_decode_max_tokens = 0;
        comm.use_p2p_prefill = false;
    }
}

#[no_mangle]
pub unsafe extern "C" fn ga100_turbo_set_mcta_mode(
    comm_ptr: *mut TurboComm,
    mcta_fused: u32,
    mcta_ar: u32,
) {
    if comm_ptr.is_null() {
        return;
    }
    let comm = &mut *comm_ptr;
    comm.mcta_fused = mcta_fused != 0;
    comm.mcta_ar = mcta_ar != 0;
}

/// Apply TP-wide negotiated minimum cooperative block capacities so every rank makes the
/// exact same 8-CTA vs 1-CTA dispatch decision. Clamps against local hardware capacity.
#[no_mangle]
pub unsafe extern "C" fn ga100_turbo_set_coop_caps(
    comm_ptr: *mut TurboComm,
    max_coop_sys: u32,
    max_coop_p2p: u32,
) {
    if comm_ptr.is_null() {
        return;
    }
    let comm = &mut *comm_ptr;
    comm.mcta_max_coop_blocks_sys = comm.mcta_max_coop_blocks_sys.min(max_coop_sys);
    comm.mcta_max_coop_blocks_p2p = comm.mcta_max_coop_blocks_p2p.min(max_coop_p2p);
}

/// Query last dispatched fused AR+RMS kernel path and cooperative launch capacity.
/// last_path_out: 0=none, 1=1cta_sysmem, 2=1cta_p2p, 3=mcta_sysmem, 4=mcta_p2p.
#[no_mangle]
pub unsafe extern "C" fn ga100_turbo_get_dispatch_info(
    comm_ptr: *mut TurboComm,
    last_path_out: *mut u32,
    max_coop_sys_out: *mut u32,
    max_coop_p2p_out: *mut u32,
) -> c_int {
    if comm_ptr.is_null() {
        return -1;
    }
    let comm = &*comm_ptr;
    if !last_path_out.is_null() {
        *last_path_out = comm.last_fused_path.load(Ordering::Relaxed);
    }
    if !max_coop_sys_out.is_null() {
        *max_coop_sys_out = comm.mcta_max_coop_blocks_sys;
    }
    if !max_coop_p2p_out.is_null() {
        *max_coop_p2p_out = comm.mcta_max_coop_blocks_p2p;
    }
    0
}

/// Test helper: jump 8-CTA sequence counters, local partial-ss done_seq slots, and flag slots
/// independently for sysmem (`seq_sys`) and P2P (`seq_p2p`) domains so callers can exercise
/// 32-bit epoch rollover and cross-transport domain independence.
/// Callers must synchronize device and barrier all ranks before the next collective launch.
#[no_mangle]
pub unsafe extern "C" fn ga100_turbo_set_mcta_seq_for_test(
    comm_ptr: *mut TurboComm,
    seq_sys: u32,
    seq_p2p: u32,
) -> c_int {
    if comm_ptr.is_null() {
        return -1;
    }
    let comm = &*comm_ptr;
    let d = match drv() {
        Ok(x) => x,
        Err(_) => return -2,
    };

    // 1. Sysmem transport domain
    let rc = (d.cuMemsetD32_v2)(comm.ar_mcta_seq_sys_va, seq_sys, MCTA_SEQ_COUNT);
    if rc != CUDA_SUCCESS {
        return rc;
    }
    let mut scratch_sys = vec![0u32; MCTA_SCRATCH_BYTES / 4];
    for slot in 0..(MCTA_SCRATCH_BYTES / 64) {
        scratch_sys[slot * 16 + 1] = seq_sys;
    }
    let rc = (d.cuMemcpyHtoD_v2)(
        comm.ar_mcta_sys_va,
        scratch_sys.as_ptr() as *const c_void,
        MCTA_SCRATCH_BYTES,
    );
    if rc != CUDA_SUCCESS {
        return rc;
    }
    if let Some(ref b) = comm.shm_s0 {
        if !b.host_ptr.is_null() {
            let dst = (b.host_ptr as *mut u8).add(MCTA_FLAG_OFF as usize) as *mut u32;
            std::slice::from_raw_parts_mut(dst, MCTA_FLAG_BYTES / 4).fill(seq_sys);
        }
    }
    if comm.dual_numa {
        if let Some(ref b) = comm.shm_s1 {
            if !b.host_ptr.is_null() {
                let dst = (b.host_ptr as *mut u8).add(MCTA_FLAG_OFF as usize) as *mut u32;
                std::slice::from_raw_parts_mut(dst, MCTA_FLAG_BYTES / 4).fill(seq_sys);
            }
        }
    }

    // 2. BAR1 P2P transport domain
    let rc = (d.cuMemsetD32_v2)(comm.ar_mcta_seq_p2p_va, seq_p2p, MCTA_SEQ_COUNT);
    if rc != CUDA_SUCCESS {
        return rc;
    }
    let mut scratch_p2p = vec![0u32; MCTA_SCRATCH_BYTES / 4];
    for slot in 0..(MCTA_SCRATCH_BYTES / 64) {
        scratch_p2p[slot * 16 + 1] = seq_p2p;
    }
    let rc = (d.cuMemcpyHtoD_v2)(
        comm.ar_mcta_p2p_va,
        scratch_p2p.as_ptr() as *const c_void,
        MCTA_SCRATCH_BYTES,
    );
    if rc != CUDA_SUCCESS {
        return rc;
    }
    if comm.my_mb_va != 0 {
        let rc = (d.cuMemsetD32_v2)(comm.my_mb_va + MCTA_FLAG_OFF, seq_p2p, MCTA_FLAG_BYTES / 4);
        if rc != CUDA_SUCCESS {
            return rc;
        }
    }

    std::sync::atomic::fence(Ordering::SeqCst);
    0
}

/// Launch 1-shot/8-CTA decode OR 64-CTA hierarchical/P2P prefill BF16 AllReduce (CUDA-Graph capturable).
#[no_mangle]
pub unsafe extern "C" fn ga100_turbo_allreduce_bf16(
    comm_ptr: *mut TurboComm,
    src_va: u64,
    dst_va: u64,
    num_tokens: u32,
    dim: u32,
    stream: CUstream,
) -> c_int {
    if comm_ptr.is_null() {
        return -1;
    }
    let comm = &*comm_ptr;
    let d = match drv() {
        Ok(x) => x,
        Err(_) => return -2,
    };

    if num_tokens == 0 || dim == 0 || (dim & 7) != 0 {
        return -3;
    }

    if num_tokens <= 16 && dim <= 8192 {
        let fl = if comm.mcta_ar { FLAG_MULTI_CTA } else { 0 };
        return ga100_turbo_fused_ar_rms_bf16(comm_ptr, src_va, dst_va, 0, 0, num_tokens, dim, fl, 0.0, stream);
    }

    let total_elems = (num_tokens as u64) * (dim as u64);
    if (total_elems & 7) != 0 || total_elems > (u32::MAX as u64) * 8 {
        return -4;
    }
    let total_vecs = (total_elems / 8) as u32;
    let n_cta: u32 = ((total_vecs + 255) / 256).clamp(1, MAX_CTAS as u32);
    let n_cta = if comm.tp >= 4 && n_cta >= comm.tp {
        (n_cta / comm.tp) * comm.tp
    } else {
        n_cta
    };
    let q_vecs = total_vecs / n_cta;
    let r_vecs = total_vecs % n_cta;

    let mut p_src = src_va;
    let mut p_dst = dst_va;
    let mut p_seq = comm.ar_seq_va;
    let mut p_tvecs = total_vecs;
    let mut p_qvecs = q_vecs;
    let mut p_rvecs = r_vecs;
    let mut p_rank = comm.rank;
    let mut p_tp = comm.tp;

    if comm.use_p2p_prefill && comm.peer_table_va != 0 {
        let mut p_ptbl = comm.peer_table_va;
        let mut p_mymb = comm.my_mb_va;
        let mut p_cvecs: u32 = 1024;
        let mut args: [*mut c_void; 11] = [
            &mut p_src as *mut _ as *mut c_void,
            &mut p_dst as *mut _ as *mut c_void,
            &mut p_ptbl as *mut _ as *mut c_void,
            &mut p_mymb as *mut _ as *mut c_void,
            &mut p_seq as *mut _ as *mut c_void,
            &mut p_tvecs as *mut _ as *mut c_void,
            &mut p_qvecs as *mut _ as *mut c_void,
            &mut p_rvecs as *mut _ as *mut c_void,
            &mut p_cvecs as *mut _ as *mut c_void,
            &mut p_rank as *mut _ as *mut c_void,
            &mut p_tp as *mut _ as *mut c_void,
        ];
        return (d.cuLaunchKernel)(
            comm.fn_prefill_p2p,
            n_cta, 1, 1,
            256, 1, 1,
            1024,
            stream,
            args.as_mut_ptr(),
            ptr::null_mut(),
        );
    }

    let mut p_s0 = comm.ar_s0_va;
    let mut p_s1 = comm.ar_s1_va;
    let mut p_cvecs: u32 = 2048;
    let mut p_nmask = comm.numa_mask;
    let mut p_mnuma = comm.my_numa;
    let mut args: [*mut c_void; 13] = [
        &mut p_src as *mut _ as *mut c_void,
        &mut p_dst as *mut _ as *mut c_void,
        &mut p_s0 as *mut _ as *mut c_void,
        &mut p_s1 as *mut _ as *mut c_void,
        &mut p_seq as *mut _ as *mut c_void,
        &mut p_tvecs as *mut _ as *mut c_void,
        &mut p_qvecs as *mut _ as *mut c_void,
        &mut p_rvecs as *mut _ as *mut c_void,
        &mut p_cvecs as *mut _ as *mut c_void,
        &mut p_rank as *mut _ as *mut c_void,
        &mut p_tp as *mut _ as *mut c_void,
        &mut p_nmask as *mut _ as *mut c_void,
        &mut p_mnuma as *mut _ as *mut c_void,
    ];
    (d.cuLaunchKernel)(
        comm.fn_prefill_hier,
        n_cta, 1, 1,
        256, 1, 1,
        1024,
        stream,
        args.as_mut_ptr(),
        ptr::null_mut(),
    )
}

/// Launch 1-shot or 8-CTA Cooperative Fused AllReduce + optional Residual Add + RMSNorm (Std or Gemma +1).
/// flags: bit0=add_res, bit1=do_rms, bit2=gemma_plus1, bit3=write_ar_to_res,
///        bit4=force_multi_cta, bit5=force_1cta.
#[no_mangle]
pub unsafe extern "C" fn ga100_turbo_fused_ar_rms_bf16(
    comm_ptr: *mut TurboComm,
    src_va: u64,
    dst_va: u64,
    res_va: u64,
    gamma_va: u64,
    num_tokens: u32,
    dim: u32,
    flags: u32,
    eps: f32,
    stream: CUstream,
) -> c_int {
    if comm_ptr.is_null() {
        return -1;
    }
    let comm = &*comm_ptr;
    let d = match drv() {
        Ok(x) => x,
        Err(_) => return -2,
    };
    if num_tokens == 0 || num_tokens > 16 || dim == 0 || dim > 8192 || (dim & 7) != 0 {
        return -3;
    }

    let use_p2p = num_tokens <= comm.p2p_decode_max_tokens && comm.peer_table_va != 0;
    let want_mcta = if (flags & FLAG_FORCE_1CTA) != 0 {
        false
    } else if (flags & FLAG_MULTI_CTA) != 0 {
        true
    } else {
        (flags & 2) != 0 && comm.mcta_fused
    };
    let coop_cap = if use_p2p {
        comm.mcta_max_coop_blocks_p2p
    } else {
        comm.mcta_max_coop_blocks_sys
    };
    let use_mcta = want_mcta && coop_cap >= MCTA_CTAS.saturating_mul(num_tokens);

    let mut p_src = src_va;
    let mut p_dst = dst_va;
    let mut p_res = res_va;
    let mut p_gam = gamma_va;
    let mut p_dim = dim;
    let mut p_rank = comm.rank;
    let mut p_tp = comm.tp;
    let mut p_flags = flags & 0x0f;
    let mut p_eps = eps.to_bits();
    let mut p_invd = (1.0f32 / (dim as f32)).to_bits();

    if use_mcta {
        let total_vecs = dim / 8;
        let mut p_qvecs = total_vecs / MCTA_CTAS;
        let mut p_rvecs = total_vecs % MCTA_CTAS;

        if use_p2p {
            let mut p_mseq = comm.ar_mcta_seq_p2p_va;
            let mut p_mcta = comm.ar_mcta_p2p_va;
            let mut p_ptbl = comm.peer_table_va;
            let mut p_mymb = comm.my_mb_va;
            let mut args: [*mut c_void; 16] = [
                &mut p_src as *mut _ as *mut c_void,
                &mut p_dst as *mut _ as *mut c_void,
                &mut p_res as *mut _ as *mut c_void,
                &mut p_gam as *mut _ as *mut c_void,
                &mut p_ptbl as *mut _ as *mut c_void,
                &mut p_mymb as *mut _ as *mut c_void,
                &mut p_mseq as *mut _ as *mut c_void,
                &mut p_mcta as *mut _ as *mut c_void,
                &mut p_dim as *mut _ as *mut c_void,
                &mut p_qvecs as *mut _ as *mut c_void,
                &mut p_rvecs as *mut _ as *mut c_void,
                &mut p_rank as *mut _ as *mut c_void,
                &mut p_tp as *mut _ as *mut c_void,
                &mut p_flags as *mut _ as *mut c_void,
                &mut p_eps as *mut _ as *mut c_void,
                &mut p_invd as *mut _ as *mut c_void,
            ];
            comm.last_fused_path.store(DISPATCH_MCTA_P2P, Ordering::Relaxed);
            return (d.cuLaunchCooperativeKernel)(
                comm.fn_mcta_p2p,
                MCTA_CTAS, num_tokens, 1,
                128, 1, 1,
                1024,
                stream,
                args.as_mut_ptr(),
            );
        }

        let mut p_mseq = comm.ar_mcta_seq_sys_va;
        let mut p_mcta = comm.ar_mcta_sys_va;
        let mut p_s0 = comm.ar_s0_va;
        let mut p_s1 = comm.ar_s1_va;
        let mut p_nmask = comm.numa_mask;
        let mut p_mnuma = comm.my_numa;
        let mut args: [*mut c_void; 18] = [
            &mut p_src as *mut _ as *mut c_void,
            &mut p_dst as *mut _ as *mut c_void,
            &mut p_res as *mut _ as *mut c_void,
            &mut p_gam as *mut _ as *mut c_void,
            &mut p_s0 as *mut _ as *mut c_void,
            &mut p_s1 as *mut _ as *mut c_void,
            &mut p_mseq as *mut _ as *mut c_void,
            &mut p_mcta as *mut _ as *mut c_void,
            &mut p_dim as *mut _ as *mut c_void,
            &mut p_qvecs as *mut _ as *mut c_void,
            &mut p_rvecs as *mut _ as *mut c_void,
            &mut p_rank as *mut _ as *mut c_void,
            &mut p_tp as *mut _ as *mut c_void,
            &mut p_flags as *mut _ as *mut c_void,
            &mut p_nmask as *mut _ as *mut c_void,
            &mut p_eps as *mut _ as *mut c_void,
            &mut p_invd as *mut _ as *mut c_void,
            &mut p_mnuma as *mut _ as *mut c_void,
        ];
        comm.last_fused_path.store(DISPATCH_MCTA_SYSMEM, Ordering::Relaxed);
        return (d.cuLaunchCooperativeKernel)(
            comm.fn_mcta_sysmem,
            MCTA_CTAS, num_tokens, 1,
            128, 1, 1,
            1024,
            stream,
            args.as_mut_ptr(),
        );
    }

    let mut p_seq = comm.ar_seq_va;
    if use_p2p {
        let mut p_ptbl = comm.peer_table_va;
        let mut p_mymb = comm.my_mb_va;
        let mut p_unused: u32 = 0;
        let mut args: [*mut c_void; 14] = [
            &mut p_src as *mut _ as *mut c_void,
            &mut p_dst as *mut _ as *mut c_void,
            &mut p_res as *mut _ as *mut c_void,
            &mut p_gam as *mut _ as *mut c_void,
            &mut p_ptbl as *mut _ as *mut c_void,
            &mut p_mymb as *mut _ as *mut c_void,
            &mut p_seq as *mut _ as *mut c_void,
            &mut p_dim as *mut _ as *mut c_void,
            &mut p_rank as *mut _ as *mut c_void,
            &mut p_tp as *mut _ as *mut c_void,
            &mut p_flags as *mut _ as *mut c_void,
            &mut p_unused as *mut _ as *mut c_void,
            &mut p_eps as *mut _ as *mut c_void,
            &mut p_invd as *mut _ as *mut c_void,
        ];
        comm.last_fused_path.store(DISPATCH_1CTA_P2P, Ordering::Relaxed);
        return (d.cuLaunchKernel)(
            comm.fn_1shot_p2p,
            num_tokens, 1, 1,
            256, 1, 1,
            1024,
            stream,
            args.as_mut_ptr(),
            ptr::null_mut(),
        );
    }

    let mut p_s0 = comm.ar_s0_va;
    let mut p_s1 = comm.ar_s1_va;
    let mut p_nmask = comm.numa_mask;
    let mut p_mnuma = comm.my_numa;
    let mut args: [*mut c_void; 15] = [
        &mut p_src as *mut _ as *mut c_void,
        &mut p_dst as *mut _ as *mut c_void,
        &mut p_res as *mut _ as *mut c_void,
        &mut p_gam as *mut _ as *mut c_void,
        &mut p_s0 as *mut _ as *mut c_void,
        &mut p_s1 as *mut _ as *mut c_void,
        &mut p_seq as *mut _ as *mut c_void,
        &mut p_dim as *mut _ as *mut c_void,
        &mut p_rank as *mut _ as *mut c_void,
        &mut p_tp as *mut _ as *mut c_void,
        &mut p_flags as *mut _ as *mut c_void,
        &mut p_nmask as *mut _ as *mut c_void,
        &mut p_eps as *mut _ as *mut c_void,
        &mut p_invd as *mut _ as *mut c_void,
        &mut p_mnuma as *mut _ as *mut c_void,
    ];
    comm.last_fused_path.store(DISPATCH_1CTA_SYSMEM, Ordering::Relaxed);
    (d.cuLaunchKernel)(
        comm.fn_1shot_sysmem,
        num_tokens, 1, 1,
        256, 1, 1,
        1024,
        stream,
        args.as_mut_ptr(),
        ptr::null_mut(),
    )
}

#[no_mangle]
pub unsafe extern "C" fn ga100_turbo_destroy(comm_ptr: *mut TurboComm) {
    if comm_ptr.is_null() {
        return;
    }
    let mut comm = Box::from_raw(comm_ptr);
    if let Ok(d) = drv() {
        for va in comm.opened_peers.drain(..) {
            let _ = (d.cuIpcCloseMemHandle)(va);
        }
        if comm.peer_table_va != 0 {
            let _ = (d.cuMemFree_v2)(comm.peer_table_va);
        }
        if comm.my_mb_va != 0 {
            let _ = (d.cuMemFree_v2)(comm.my_mb_va);
        }
        if comm.ar_mcta_va != 0 {
            let _ = (d.cuMemFree_v2)(comm.ar_mcta_va);
        }
        if comm.ar_mcta_seq_va != 0 {
            let _ = (d.cuMemFree_v2)(comm.ar_mcta_seq_va);
        }
        if comm.ar_seq_va != 0 {
            let _ = (d.cuMemFree_v2)(comm.ar_seq_va);
        }
        if let Some(mut b) = comm.shm_s0.take() {
            b.cleanup(d);
        }
        if let Some(mut b) = comm.shm_s1.take() {
            b.cleanup(d);
        }
        if !comm.module.is_null() {
            let _ = (d.cuModuleUnload)(comm.module);
        }
    }
}
