#include <stdint.h>

// Skeleton CUDA signatures matching the exact c[0x0][0x160+...] constant-bank ABI
// of our hand-assembled SM80 SASS kernels in ga100_turbo_allreduce.asm.
// pack_sm80_cubin.py replaces .text.<name> with verified SM80 SASS bytes.

extern "C" __global__ __launch_bounds__(256, 2) void ga100_ar_1shot_sysmem_bf16(
    uint64_t src_va,       // 0x160
    uint64_t dst_va,       // 0x168
    uint64_t res_va,       // 0x170
    uint64_t gamma_va,     // 0x178
    uint64_t ar_s0_va,     // 0x180
    uint64_t ar_s1_va,     // 0x188
    uint64_t ar_seq_va,    // 0x190
    uint32_t dim,          // 0x198
    uint32_t rank,         // 0x19c
    uint32_t tp,           // 0x1a0
    uint32_t flags,        // 0x1a4
    uint32_t numa_mask,    // 0x1a8
    uint32_t eps_bits,     // 0x1ac
    uint32_t inv_dim_bits, // 0x1b0
    uint32_t my_numa       // 0x1b4
) {
    __shared__ uint32_t smem[256];
    smem[threadIdx.x] = dim + rank + tp + flags + numa_mask + eps_bits + inv_dim_bits + my_numa;
    __syncthreads();
    if (threadIdx.x == 99999) {
        *(volatile uint64_t*)dst_va = src_va ^ res_va ^ gamma_va ^ ar_s0_va ^ ar_s1_va ^ ar_seq_va ^ smem[0];
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ga100_ar_1shot_p2p_bf16(
    uint64_t src_va,        // 0x160
    uint64_t dst_va,        // 0x168
    uint64_t res_va,        // 0x170
    uint64_t gamma_va,      // 0x178
    uint64_t peer_table_va, // 0x180
    uint64_t my_mb_va,      // 0x188
    uint64_t ar_seq_va,     // 0x190
    uint32_t dim,           // 0x198
    uint32_t rank,          // 0x19c
    uint32_t tp,            // 0x1a0
    uint32_t flags,         // 0x1a4
    uint32_t _unused,       // 0x1a8
    uint32_t eps_bits,      // 0x1ac
    uint32_t inv_dim_bits   // 0x1b0
) {
    __shared__ uint32_t smem[256];
    smem[threadIdx.x] = dim + rank + tp + flags + _unused + eps_bits + inv_dim_bits;
    __syncthreads();
    if (threadIdx.x == 99999) {
        *(volatile uint64_t*)dst_va = src_va ^ res_va ^ gamma_va ^ peer_table_va ^ my_mb_va ^ ar_seq_va ^ smem[0];
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ga100_ar_prefill_hier_bf16(
    uint64_t src_va,       // 0x160
    uint64_t dst_va,       // 0x168
    uint64_t ar_s0_va,     // 0x170
    uint64_t ar_s1_va,     // 0x178
    uint64_t ar_seq_va,    // 0x180
    uint32_t total_vecs,   // 0x188 (total BF16 elems / 8)
    uint32_t q_vecs,       // 0x18c (floor(total_vecs / n_cta))
    uint32_t r_vecs,       // 0x190 (total_vecs % n_cta)
    uint32_t chunk_vecs,   // 0x194 (max vecs per chunk per CTA, <= 3072 = 48 KiB)
    uint32_t rank,         // 0x198
    uint32_t tp,           // 0x19c (2, 4, or 8)
    uint32_t numa_mask,    // 0x1a0
    uint32_t my_numa       // 0x1a4
) {
    __shared__ uint32_t smem[256];
    smem[threadIdx.x] = total_vecs + q_vecs + r_vecs + chunk_vecs + rank + tp + numa_mask + my_numa;
    __syncthreads();
    if (threadIdx.x == 99999) {
        *(volatile uint64_t*)dst_va = src_va ^ ar_s0_va ^ ar_s1_va ^ ar_seq_va ^ smem[0];
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ga100_ar_prefill_p2p_bf16(
    uint64_t src_va,        // 0x160
    uint64_t dst_va,        // 0x168
    uint64_t peer_table_va, // 0x170
    uint64_t my_mb_va,      // 0x178
    uint64_t ar_seq_va,     // 0x180
    uint32_t total_vecs,    // 0x188
    uint32_t q_vecs,        // 0x18c
    uint32_t r_vecs,        // 0x190
    uint32_t chunk_vecs,    // 0x194
    uint32_t rank,          // 0x198
    uint32_t tp             // 0x19c (2, 4, or 8)
) {
    __shared__ uint32_t smem[256];
    smem[threadIdx.x] = total_vecs + q_vecs + r_vecs + chunk_vecs + rank + tp;
    __syncthreads();
    if (threadIdx.x == 99999) {
        *(volatile uint64_t*)dst_va = src_va ^ peer_table_va ^ my_mb_va ^ ar_seq_va ^ smem[0];
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void ga100_ar_mcta_sysmem_bf16(
    uint64_t src_va,       // 0x160
    uint64_t dst_va,       // 0x168
    uint64_t res_va,       // 0x170
    uint64_t gamma_va,     // 0x178
    uint64_t ar_s0_va,     // 0x180
    uint64_t ar_s1_va,     // 0x188
    uint64_t ar_seq_va,    // 0x190
    uint64_t ar_mcta_va,   // 0x198
    uint32_t dim,          // 0x1a0
    uint32_t q_vecs,       // 0x1a4
    uint32_t r_vecs,       // 0x1a8
    uint32_t rank,         // 0x1ac
    uint32_t tp,           // 0x1b0
    uint32_t flags,        // 0x1b4
    uint32_t numa_mask,    // 0x1b8
    uint32_t eps_bits,     // 0x1bc
    uint32_t inv_dim_bits, // 0x1c0
    uint32_t my_numa       // 0x1c4
) {
    __shared__ uint32_t smem[256];
    smem[threadIdx.x] = dim + q_vecs + r_vecs + rank + tp + flags + numa_mask + eps_bits + inv_dim_bits + my_numa;
    __syncthreads();
    if (threadIdx.x == 99999) {
        *(volatile uint64_t*)dst_va = src_va ^ res_va ^ gamma_va ^ ar_s0_va ^ ar_s1_va ^ ar_seq_va ^ ar_mcta_va ^ smem[0];
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void ga100_ar_mcta_p2p_bf16(
    uint64_t src_va,        // 0x160
    uint64_t dst_va,        // 0x168
    uint64_t res_va,        // 0x170
    uint64_t gamma_va,      // 0x178
    uint64_t peer_table_va, // 0x180
    uint64_t my_mb_va,      // 0x188
    uint64_t ar_seq_va,     // 0x190
    uint64_t ar_mcta_va,    // 0x198
    uint32_t dim,           // 0x1a0
    uint32_t q_vecs,        // 0x1a4
    uint32_t r_vecs,        // 0x1a8
    uint32_t rank,          // 0x1ac
    uint32_t tp,            // 0x1b0
    uint32_t flags,         // 0x1b4
    uint32_t eps_bits,      // 0x1b8
    uint32_t inv_dim_bits   // 0x1bc
) {
    __shared__ uint32_t smem[256];
    smem[threadIdx.x] = dim + q_vecs + r_vecs + rank + tp + flags + eps_bits + inv_dim_bits;
    __syncthreads();
    if (threadIdx.x == 99999) {
        *(volatile uint64_t*)dst_va = src_va ^ res_va ^ gamma_va ^ peer_table_va ^ my_mb_va ^ ar_seq_va ^ ar_mcta_va ^ smem[0];
    }
}
