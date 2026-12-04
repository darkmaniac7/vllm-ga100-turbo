#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace ga100_turbo {

// Fast bit-exact unsigned 4-bit nibble -> float(nib - 8) using FP32 IEEE bit trick (zero I2F stalls!)
__device__ __forceinline__ float nib_to_f32_sym(uint32_t nib) {
    return __uint_as_float(0x4b000000u | (nib & 0xFu)) - 8388616.0f;
}

// Accumulate one 16x64 Marlin int4 tile for a single activation vector x[k0..k0+15]
// held in 4 floats (x_r0, x_r1, x_r2, x_r3) for this lane's rpair = lane & 3.
// acc[0..7] holds running unscaled group dot products for the 8 columns owned by col = lane >> 2:
//   acc[2*j + 0] -> col + j*16 + 0
//   acc[2*j + 1] -> col + j*16 + 8
__device__ __forceinline__ void marlin_tile_accum_1(
    uint4 qv, float x0, float x1, float x2, float x3, float acc[8]) {
    const uint32_t ws[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t w = ws[j];
        // interleave = [0, 2, 4, 6, 1, 3, 5, 7]:
        //   nib0: b0,r0  nib1: b0,r2  nib2: b1,r0  nib3: b1,r2
        //   nib4: b0,r1  nib5: b0,r3  nib6: b1,r1  nib7: b1,r3
        float a0 = acc[2 * j + 0];
        float a1 = acc[2 * j + 1];
        a0 = fmaf(nib_to_f32_sym(w),       x0, a0);
        a0 = fmaf(nib_to_f32_sym(w >> 4),  x2, a0);
        a1 = fmaf(nib_to_f32_sym(w >> 8),  x0, a1);
        a1 = fmaf(nib_to_f32_sym(w >> 12), x2, a1);
        a0 = fmaf(nib_to_f32_sym(w >> 16), x1, a0);
        a0 = fmaf(nib_to_f32_sym(w >> 20), x3, a0);
        a1 = fmaf(nib_to_f32_sym(w >> 24), x1, a1);
        a1 = fmaf(nib_to_f32_sym(w >> 28), x3, a1);
        acc[2 * j + 0] = a0;
        acc[2 * j + 1] = a1;
    }
}

__device__ __forceinline__ void load_scales_8(const __nv_bfloat16* s_ptr, int col, float s[8]) {
    uint4 sv = reinterpret_cast<const uint4*>(s_ptr)[col];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(b2[i]);
        s[2 * i + 0] = f.x;
        s[2 * i + 1] = f.y;
    }
}

// Marlin uses scale_perm_single (32-col chunks) whenever group_size >= size_k (num_groups == 1)!
__device__ __forceinline__ void load_scales_single_8(const __nv_bfloat16* s_ptr, int col, float s[8]) {
    const int base = ((col >> 1) << 3) + (col & 1);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        s[k]     = __bfloat162float(s_ptr[base + k * 2]);
        s[k + 4] = __bfloat162float(s_ptr[32 + base + k * 2]);
    }
}

__device__ __forceinline__ void load_scales_auto_8(
    const __nv_bfloat16* s_ptr, int col, int num_groups, float s[8]) {
    if (num_groups == 1) {
        load_scales_single_8(s_ptr, col, s);
    } else {
        load_scales_8(s_ptr, col, s);
    }
}

// ============================================================================
// 1. Fused Low-Batch (B=1..4) Marlin W4A16 MoE Gate+Up+SwiGLU Kernel
//    Directly reads vLLM Marlin-repacked w1 [E, K/16, 2*N*2] int32 and
//    w1_scale [E, K/128, 2*N] bf16 (group_size=128 symmetric uint4b8).
//    Eliminates moe_align_block_size + count_sort + Marlin M=16 waste + act_and_mul!
//
//    grid = (N / 64, B * top_k), block = (128, 1, 1) [4 warps split K]
// ============================================================================
__global__ void ga100_marlin_moe_w13_silu_kernel(
    const __nv_bfloat16* __restrict__ hidden_states, // [B, K]
    const int32_t* __restrict__ w1,                  // [E, K/16, 2*N*2]
    const __nv_bfloat16* __restrict__ w1_scale,      // [E, K/128, 2*N]
    const int32_t* __restrict__ topk_ids,            // [B, top_k]
    const float* __restrict__ topk_weights,          // [B, top_k] (used iff mul_input_weight)
    __nv_bfloat16* __restrict__ inter_out,           // [B * top_k, N]
    int K,
    int N,
    int top_k,
    float swiglu_limit,                              // 0.0f = no clamp (Qwen3.5); 10.0f = clamp (GLM-5.3)
    int mul_input_weight) {
    const int n_tile = blockIdx.x;       // 0 .. N/64 - 1
    const int slot = blockIdx.y;         // 0 .. B*top_k - 1
    const int b = slot / top_k;
    const int e = topk_ids[slot];
    if (e < 0) return;

    const int tid = threadIdx.x;         // 0..127
    const int warp_id = tid >> 5;        // 0..3
    const int lane = tid & 31;           // 0..31
    const int col = lane >> 2;           // 0..7
    const int rpair = lane & 3;          // 0..3

    const int rk0 = 2 * rpair;
    const int rk1 = rk0 + 1;
    const int rk2 = 2 * (rpair + 4);
    const int rk3 = rk2 + 1;

    const int num_groups = K >> 7;       // K / 128
    const int n2 = N * 2;
    const size_t w_e_stride = (size_t)(K >> 4) * (size_t)(n2 * 2);
    const size_t s_e_stride = (size_t)num_groups * (size_t)n2;

    const int32_t* W_e = w1 + (size_t)e * w_e_stride;
    const __nv_bfloat16* S_e = w1_scale + (size_t)e * s_e_stride;
    const __nv_bfloat16* X_b = hidden_states + (size_t)b * K;

    const int n_tiles_half = N >> 6;     // N / 64
    const int gate_tile = n_tile;
    const int up_tile = n_tile + n_tiles_half;

    float g_tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float u_tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    // 4 warps stripe across K-groups (128 elements = 8 k_tiles per group)
    for (int g = warp_id; g < num_groups; g += 4) {
        float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float u_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const int kt_base = g << 3;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k_tile = kt_base + kt;
            const int k0 = k_tile << 4;
            // Load 4 BF16 activations (cached in L1 across all 32 lanes)
            const float x0 = __bfloat162float(X_b[k0 + rk0]);
            const float x1 = __bfloat162float(X_b[k0 + rk1]);
            const float x2 = __bfloat162float(X_b[k0 + rk2]);
            const float x3 = __bfloat162float(X_b[k0 + rk3]);

            const int32_t* w_row = W_e + (size_t)k_tile * (size_t)(n2 * 2);
            uint4 qg = reinterpret_cast<const uint4*>(w_row + gate_tile * 128)[lane];
            uint4 qu = reinterpret_cast<const uint4*>(w_row + up_tile * 128)[lane];

            marlin_tile_accum_1(qg, x0, x1, x2, x3, g_acc);
            marlin_tile_accum_1(qu, x0, x1, x2, x3, u_acc);
        }
        // Apply group scales ONCE per 128 K-elements!
        const __nv_bfloat16* s_row = S_e + (size_t)g * n2;
        float sg[8], su[8];
        load_scales_auto_8(s_row + gate_tile * 64, col, num_groups, sg);
        load_scales_auto_8(s_row + up_tile * 64, col, num_groups, su);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            g_tot[i] = fmaf(g_acc[i], sg[i], g_tot[i]);
            u_tot[i] = fmaf(u_acc[i], su[i], u_tot[i]);
        }
    }

    // Reduce across the 4 rpair lanes within each warp
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        g_tot[i] += __shfl_xor_sync(0xffffffffu, g_tot[i], 1);
        g_tot[i] += __shfl_xor_sync(0xffffffffu, g_tot[i], 2);
        u_tot[i] += __shfl_xor_sync(0xffffffffu, u_tot[i], 1);
        u_tot[i] += __shfl_xor_sync(0xffffffffu, u_tot[i], 2);
    }

    // Reduce across the 4 warps via shared memory (4 * 64 * 2 floats = 2 KiB)
    __shared__ float smem_g[4][64];
    __shared__ float smem_u[4][64];
    if (rpair == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c0 = j * 16 + col;
            int c1 = c0 + 8;
            smem_g[warp_id][c0] = g_tot[2 * j + 0];
            smem_g[warp_id][c1] = g_tot[2 * j + 1];
            smem_u[warp_id][c0] = u_tot[2 * j + 0];
            smem_u[warp_id][c1] = u_tot[2 * j + 1];
        }
    }
    __syncthreads();

    // First 64 threads finalize SwiGLU and store 64 contiguous BF16 outputs!
    if (tid < 64) {
        float gv = smem_g[0][tid] + smem_g[1][tid] + smem_g[2][tid] + smem_g[3][tid];
        float uv = smem_u[0][tid] + smem_u[1][tid] + smem_u[2][tid] + smem_u[3][tid];
        if (mul_input_weight) {
            float rw = topk_weights[slot];
            gv *= rw;
            uv *= rw;
        }
        if (swiglu_limit > 0.0f) {
            gv = fminf(gv, swiglu_limit);
            uv = fmaxf(fminf(uv, swiglu_limit), -swiglu_limit);
        }
        float out_v = (gv / (1.0f + __expf(-gv))) * uv;
        inter_out[(size_t)slot * N + n_tile * 64 + tid] = __float2bfloat16_rn(out_v);
    }
}

// ============================================================================
// 2. Fused Low-Batch (B=1..4) Marlin W4A16 MoE Down + Weighted Sum Kernel
//    Directly reads inter_in [B * top_k, N] BF16, w2 [E, N/16, K*2] int32,
//    w2_scale [E, N/128, K] BF16, multiplies each expert by topk_weights[b, k],
//    and reduces all top_k experts into final_out [B, K] BF16 (ZERO moe_sum kernel!)
//
//    grid = (K / 64, B), block = (128, 1, 1) [4 warps stripe across top_k experts!]
// ============================================================================
__global__ void ga100_marlin_moe_w2_sum_kernel(
    const __nv_bfloat16* __restrict__ inter_in,      // [B * top_k, N]
    const int32_t* __restrict__ w2,                  // [E, N/16, K*2]
    const __nv_bfloat16* __restrict__ w2_scale,      // [E, N/128, K]
    const int32_t* __restrict__ topk_ids,            // [B, top_k]
    const float* __restrict__ topk_weights,          // [B, top_k]
    __nv_bfloat16* __restrict__ final_out,           // [B, K]
    int N,
    int K,
    int top_k,
    int mul_output_weight) {
    const int k_out_tile = blockIdx.x;   // 0 .. K/64 - 1
    const int b = blockIdx.y;            // 0 .. B - 1

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;        // 0..3
    const int lane = tid & 31;
    const int col = lane >> 2;           // 0..7
    const int rpair = lane & 3;          // 0..3

    const int rk0 = 2 * rpair;
    const int rk1 = rk0 + 1;
    const int rk2 = 2 * (rpair + 4);
    const int rk3 = rk2 + 1;

    const int num_groups = N >> 7;       // N / 128 (Note: handles N >= 128; if N == 64 see separate guard!)
    const size_t w_e_stride = (size_t)(N >> 4) * (size_t)(K * 2);
    const size_t s_e_stride = (size_t)num_groups * (size_t)K;

    float out_tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    // 4 warps stripe across the top_k active experts for token b (e.g. top_k=8 -> 2 experts/warp!)
    for (int tk = warp_id; tk < top_k; tk += 4) {
        const int slot = b * top_k + tk;
        const int e = topk_ids[slot];
        if (e < 0) continue;
        const float rw = mul_output_weight ? topk_weights[slot] : 1.0f;

        const int32_t* W_e = w2 + (size_t)e * w_e_stride;
        const __nv_bfloat16* S_e = w2_scale + (size_t)e * s_e_stride;
        const __nv_bfloat16* X_s = inter_in + (size_t)slot * N;

        float e_tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int g = 0; g < num_groups; ++g) {
            float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            const int kt_base = g << 3;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int k_tile = kt_base + kt;
                const int n0 = k_tile << 4;
                const float x0 = __bfloat162float(X_s[n0 + rk0]);
                const float x1 = __bfloat162float(X_s[n0 + rk1]);
                const float x2 = __bfloat162float(X_s[n0 + rk2]);
                const float x3 = __bfloat162float(X_s[n0 + rk3]);

                const int32_t* w_row = W_e + (size_t)k_tile * (size_t)(K * 2);
                uint4 qw = reinterpret_cast<const uint4*>(w_row + k_out_tile * 128)[lane];
                marlin_tile_accum_1(qw, x0, x1, x2, x3, g_acc);
            }
            float sw[8];
            load_scales_auto_8(S_e + (size_t)g * K + k_out_tile * 64, col, num_groups, sw);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                e_tot[i] = fmaf(g_acc[i], sw[i], e_tot[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out_tot[i] = fmaf(e_tot[i], rw, out_tot[i]);
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_tot[i] += __shfl_xor_sync(0xffffffffu, out_tot[i], 1);
        out_tot[i] += __shfl_xor_sync(0xffffffffu, out_tot[i], 2);
    }

    __shared__ float smem[4][64];
    if (rpair == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c0 = j * 16 + col;
            int c1 = c0 + 8;
            smem[warp_id][c0] = out_tot[2 * j + 0];
            smem[warp_id][c1] = out_tot[2 * j + 1];
        }
    }
    __syncthreads();

    if (tid < 64) {
        float sum = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
        final_out[(size_t)b * K + k_out_tile * 64 + tid] = __float2bfloat16_rn(sum);
    }
}

// ============================================================================
// 3. Low-Batch (B=1..4) Dense Marlin W4A16 Linear GEMV (for GLM-5.3-Flash!)
//    Directly reads Marlin-repacked W [K/16, N*2] int32 + S [K/128, N] BF16
//    Reuses every loaded 128-bit weight tile across all B=1..4 tokens!
//    grid = (N / 64, 1), block = (128, 1, 1) [4 warps split K]
// ============================================================================
template <int MAX_B>
__global__ void ga100_marlin_linear_decode_kernel(
    const __nv_bfloat16* __restrict__ X,         // [B, K]
    const int32_t* __restrict__ W,               // [K/16, N*2]
    const __nv_bfloat16* __restrict__ S,         // [K/128, N]
    const __nv_bfloat16* __restrict__ bias,      // [N] or nullptr
    __nv_bfloat16* __restrict__ Y,               // [B, N]
    int B,
    int K,
    int N) {
    const int n_tile = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int col = lane >> 2;
    const int rpair = lane & 3;

    const int rk0 = 2 * rpair;
    const int rk1 = rk0 + 1;
    const int rk2 = 2 * (rpair + 4);
    const int rk3 = rk2 + 1;

    const int num_groups = K >> 7;
    float tot[MAX_B][8];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b)
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[b][i] = 0.0f;

    for (int g = warp_id; g < num_groups; g += 4) {
        float g_acc[MAX_B][8];
#pragma unroll
        for (int b = 0; b < MAX_B; ++b)
#pragma unroll
            for (int i = 0; i < 8; ++i) g_acc[b][i] = 0.0f;

        const int kt_base = g << 3;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k_tile = kt_base + kt;
            const int k0 = k_tile << 4;
            const int32_t* w_row = W + (size_t)k_tile * (size_t)(N * 2);
            uint4 qw = reinterpret_cast<const uint4*>(w_row + n_tile * 128)[lane];
#pragma unroll
            for (int b = 0; b < MAX_B; ++b) {
                if (b < B) {
                    const __nv_bfloat16* X_b = X + (size_t)b * K + k0;
                    marlin_tile_accum_1(
                        qw,
                        __bfloat162float(X_b[rk0]),
                        __bfloat162float(X_b[rk1]),
                        __bfloat162float(X_b[rk2]),
                        __bfloat162float(X_b[rk3]),
                        g_acc[b]);
                }
            }
        }
        float sw[8];
        load_scales_auto_8(S + (size_t)g * N + n_tile * 64, col, num_groups, sw);
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    tot[b][i] = fmaf(g_acc[b][i], sw[i], tot[b][i]);
                }
            }
        }
    }

    __shared__ float smem[MAX_B][4][64];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < B) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                tot[b][i] += __shfl_xor_sync(0xffffffffu, tot[b][i], 1);
                tot[b][i] += __shfl_xor_sync(0xffffffffu, tot[b][i], 2);
            }
            if (rpair == 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int c0 = j * 16 + col;
                    int c1 = c0 + 8;
                    smem[b][warp_id][c0] = tot[b][2 * j + 0];
                    smem[b][warp_id][c1] = tot[b][2 * j + 1];
                }
            }
        }
    }
    __syncthreads();

    if (tid < 64) {
        float bv = bias ? __bfloat162float(bias[n_tile * 64 + tid]) : 0.0f;
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                float v = smem[b][0][tid] + smem[b][1][tid] + smem[b][2][tid] + smem[b][3][tid] + bv;
                Y[(size_t)b * N + n_tile * 64 + tid] = __float2bfloat16_rn(v);
            }
        }
    }
}

extern "C" void launch_ga100_marlin_moe_decode(
    const void* hidden_states,
    const void* w1,
    const void* w1_scale,
    const void* w2,
    const void* w2_scale,
    const void* topk_ids,
    const void* topk_weights,
    void* inter_buf,
    void* final_out,
    int B,
    int K,
    int N,
    int top_k,
    float swiglu_limit,
    int mul_input_weight,
    int mul_output_weight,
    cudaStream_t stream) {
    dim3 g1(N / 64, B * top_k);
    ga100_marlin_moe_w13_silu_kernel<<<g1, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hidden_states),
        reinterpret_cast<const int32_t*>(w1),
        reinterpret_cast<const __nv_bfloat16*>(w1_scale),
        reinterpret_cast<const int32_t*>(topk_ids),
        reinterpret_cast<const float*>(topk_weights),
        reinterpret_cast<__nv_bfloat16*>(inter_buf),
        K, N, top_k, swiglu_limit, mul_input_weight);

    dim3 g2(K / 64, B);
    ga100_marlin_moe_w2_sum_kernel<<<g2, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(inter_buf),
        reinterpret_cast<const int32_t*>(w2),
        reinterpret_cast<const __nv_bfloat16*>(w2_scale),
        reinterpret_cast<const int32_t*>(topk_ids),
        reinterpret_cast<const float*>(topk_weights),
        reinterpret_cast<__nv_bfloat16*>(final_out),
        N, K, top_k, mul_output_weight);
}

extern "C" void launch_ga100_marlin_linear_decode(
    const void* X,
    const void* W,
    const void* S,
    const void* bias,
    void* Y,
    int B,
    int K,
    int N,
    cudaStream_t stream) {
    dim3 grid(N / 64);
    if (B == 1) {
        ga100_marlin_linear_decode_kernel<1><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X),
            reinterpret_cast<const int32_t*>(W),
            reinterpret_cast<const __nv_bfloat16*>(S),
            reinterpret_cast<const __nv_bfloat16*>(bias),
            reinterpret_cast<__nv_bfloat16*>(Y),
            1, K, N);
    } else if (B <= 2) {
        ga100_marlin_linear_decode_kernel<2><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X),
            reinterpret_cast<const int32_t*>(W),
            reinterpret_cast<const __nv_bfloat16*>(S),
            reinterpret_cast<const __nv_bfloat16*>(bias),
            reinterpret_cast<__nv_bfloat16*>(Y),
            B, K, N);
    } else {
        ga100_marlin_linear_decode_kernel<4><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X),
            reinterpret_cast<const int32_t*>(W),
            reinterpret_cast<const __nv_bfloat16*>(S),
            reinterpret_cast<const __nv_bfloat16*>(bias),
            reinterpret_cast<__nv_bfloat16*>(Y),
            B, K, N);
    }
}


// ============================================================================
// v2 decode MoE for Marlin-repacked uint4b8 (group 128) experts, B = 1..8.
// Parallel over (n tile, slot, K split) instead of (n tile, slot) so a single
// token fills the GPU. Three launches total, buffers reset by the finalize.
//   A: gate/up split-K partial sums -> gu_acc [slots, 2N] fp32 (atomics)
//   B: SwiGLU from gu_acc, down projection per (out tile, slot) -> out_acc [B, K] fp32 (atomics, router weight)
//   C: out = bf16(out_acc); zero out_acc and gu_acc
// ============================================================================
__global__ void ga100_moe_v2_w13_kernel(
    const __nv_bfloat16* __restrict__ X, const int32_t* __restrict__ w1, const __nv_bfloat16* __restrict__ s1,
    const int32_t* __restrict__ ids, const float* __restrict__ wts, float* __restrict__ gu_acc,
    int K, int N, int top_k, int gpc, int mul_input_weight) {
    const int n_tile = blockIdx.x;
    const int slot = blockIdx.y;
    const int e = ids[slot];
    if (e < 0) return;
    const int b = slot / top_k;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = lane >> 2;
    const int rpair = lane & 3;
    const int rk0 = 2 * rpair, rk1 = rk0 + 1, rk2 = 2 * (rpair + 4), rk3 = rk2 + 1;
    const int num_groups = K >> 7;
    const int n2 = N * 2;
    const int32_t* W_e = w1 + (size_t)e * (size_t)(K >> 4) * (size_t)(n2 * 2);
    const __nv_bfloat16* S_e = s1 + (size_t)e * (size_t)num_groups * (size_t)n2;
    const __nv_bfloat16* X_b = X + (size_t)b * K;
    const int gate_tile = n_tile;
    const int up_tile = n_tile + (N >> 6);
    float g_tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float u_tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int g_begin = blockIdx.z * gpc;
    const int g_end = min(g_begin + gpc, num_groups);
    for (int g = g_begin + warp; g < g_end; g += nwarps) {
        float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float u_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k_tile = (g << 3) + kt;
            const int k0 = k_tile << 4;
            const float x0 = __bfloat162float(X_b[k0 + rk0]);
            const float x1 = __bfloat162float(X_b[k0 + rk1]);
            const float x2 = __bfloat162float(X_b[k0 + rk2]);
            const float x3 = __bfloat162float(X_b[k0 + rk3]);
            const int32_t* w_row = W_e + (size_t)k_tile * (size_t)(n2 * 2);
            const uint4 qg = __ldg(reinterpret_cast<const uint4*>(w_row + gate_tile * 128) + lane);
            const uint4 qu = __ldg(reinterpret_cast<const uint4*>(w_row + up_tile * 128) + lane);
            marlin_tile_accum_1(qg, x0, x1, x2, x3, g_acc);
            marlin_tile_accum_1(qu, x0, x1, x2, x3, u_acc);
        }
        const __nv_bfloat16* s_row = S_e + (size_t)g * n2;
        float sg[8], su[8];
        load_scales_auto_8(s_row + gate_tile * 64, col, num_groups, sg);
        load_scales_auto_8(s_row + up_tile * 64, col, num_groups, su);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            g_tot[i] = fmaf(g_acc[i], sg[i], g_tot[i]);
            u_tot[i] = fmaf(u_acc[i], su[i], u_tot[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        g_tot[i] += __shfl_xor_sync(0xffffffffu, g_tot[i], 1);
        g_tot[i] += __shfl_xor_sync(0xffffffffu, g_tot[i], 2);
        u_tot[i] += __shfl_xor_sync(0xffffffffu, u_tot[i], 1);
        u_tot[i] += __shfl_xor_sync(0xffffffffu, u_tot[i], 2);
    }
    __shared__ float sm_g[4][64];
    __shared__ float sm_u[4][64];
    if (rpair == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c0 = j * 16 + col;
            sm_g[warp][c0] = g_tot[2 * j];
            sm_g[warp][c0 + 8] = g_tot[2 * j + 1];
            sm_u[warp][c0] = u_tot[2 * j];
            sm_u[warp][c0 + 8] = u_tot[2 * j + 1];
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < 64; c += blockDim.x) {
        float gv = 0.0f, uv = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            gv += sm_g[w][c];
            uv += sm_u[w][c];
        }
        if (mul_input_weight) {
            const float rw = wts[slot];
            gv *= rw;
            uv *= rw;
        }
        float* row = gu_acc + (size_t)slot * n2;
        atomicAdd(row + n_tile * 64 + c, gv);
        atomicAdd(row + N + n_tile * 64 + c, uv);
    }
}

__global__ void ga100_moe_v2_w2_kernel(
    const float* __restrict__ gu_acc, const int32_t* __restrict__ w2, const __nv_bfloat16* __restrict__ s2,
    const int32_t* __restrict__ ids, const float* __restrict__ wts, float* __restrict__ out_acc,
    int N, int K, int top_k, float swiglu_limit, int mul_output_weight) {
    extern __shared__ float act[];
    const int k_out_tile = blockIdx.x;
    const int slot = blockIdx.y;
    const int e = ids[slot];
    if (e < 0) return;
    const int b = slot / top_k;
    const float* row = gu_acc + (size_t)slot * (2 * N);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float gv = row[i];
        float uv = row[N + i];
        if (swiglu_limit > 0.0f) {
            gv = fminf(gv, swiglu_limit);
            uv = fmaxf(fminf(uv, swiglu_limit), -swiglu_limit);
        }
        act[i] = (gv / (1.0f + __expf(-gv))) * uv;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = lane >> 2;
    const int rpair = lane & 3;
    const int rk0 = 2 * rpair, rk1 = rk0 + 1, rk2 = 2 * (rpair + 4), rk3 = rk2 + 1;
    const int num_groups = N >> 7;
    const int32_t* W_e = w2 + (size_t)e * (size_t)(N >> 4) * (size_t)(K * 2);
    const __nv_bfloat16* S_e = s2 + (size_t)e * (size_t)num_groups * (size_t)K;
    float tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int g = warp; g < num_groups; g += nwarps) {
        float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k_tile = (g << 3) + kt;
            const int n0 = k_tile << 4;
            const int32_t* w_row = W_e + (size_t)k_tile * (size_t)(K * 2);
            const uint4 q = __ldg(reinterpret_cast<const uint4*>(w_row + k_out_tile * 128) + lane);
            marlin_tile_accum_1(q, act[n0 + rk0], act[n0 + rk1], act[n0 + rk2], act[n0 + rk3], g_acc);
        }
        float sw[8];
        load_scales_auto_8(S_e + (size_t)g * K + k_out_tile * 64, col, num_groups, sw);
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[i] = fmaf(g_acc[i], sw[i], tot[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        tot[i] += __shfl_xor_sync(0xffffffffu, tot[i], 1);
        tot[i] += __shfl_xor_sync(0xffffffffu, tot[i], 2);
    }
    __shared__ float sm[4][64];
    if (rpair == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c0 = j * 16 + col;
            sm[warp][c0] = tot[2 * j];
            sm[warp][c0 + 8] = tot[2 * j + 1];
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < 64; c += blockDim.x) {
        float v = 0.0f;
        for (int w = 0; w < nwarps; ++w) v += sm[w][c];
        if (mul_output_weight) v *= wts[slot];
        atomicAdd(out_acc + (size_t)b * K + k_out_tile * 64 + c, v);
    }
}

__global__ void ga100_moe_v2_finalize_kernel(
    float* __restrict__ out_acc, __nv_bfloat16* __restrict__ out, int n_out, float* __restrict__ gu_acc, int n_gu) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_out; i += stride) {
        out[i] = __float2bfloat16_rn(out_acc[i]);
        out_acc[i] = 0.0f;
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_gu; i += stride) gu_acc[i] = 0.0f;
}

static inline int pick_gpc(int groups_available, int ctas_without_split) {
    int gpc = groups_available;
    while (gpc > 1 && ctas_without_split * ((groups_available + gpc - 1) / gpc) < 256) gpc >>= 1;
    return gpc > 4 ? 4 : gpc;
}

extern "C" void launch_ga100_moe_decode_v2(
    const void* hidden_states, const void* w1, const void* w1_scale, const void* w2, const void* w2_scale,
    const void* topk_ids, const void* topk_weights, void* gu_acc, void* out_acc, void* out,
    int B, int K, int N, int top_k, float swiglu_limit, int mul_input_weight, int mul_output_weight,
    cudaStream_t stream) {
    const int slots = B * top_k;
    const int num_groups_k = K >> 7;
    const int gpc = pick_gpc(num_groups_k, (N >> 6) * slots);
    dim3 ga(N >> 6, slots, (num_groups_k + gpc - 1) / gpc);
    ga100_moe_v2_w13_kernel<<<ga, 32 * gpc, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hidden_states), reinterpret_cast<const int32_t*>(w1),
        reinterpret_cast<const __nv_bfloat16*>(w1_scale), reinterpret_cast<const int32_t*>(topk_ids),
        reinterpret_cast<const float*>(topk_weights), reinterpret_cast<float*>(gu_acc), K, N, top_k, gpc,
        mul_input_weight);
    const int num_groups_n = N >> 7;
    const int w2_warps = num_groups_n >= 4 ? 4 : (num_groups_n > 0 ? num_groups_n : 1);
    dim3 gb(K >> 6, slots);
    ga100_moe_v2_w2_kernel<<<gb, 32 * w2_warps, (size_t)N * sizeof(float), stream>>>(
        reinterpret_cast<const float*>(gu_acc), reinterpret_cast<const int32_t*>(w2),
        reinterpret_cast<const __nv_bfloat16*>(w2_scale), reinterpret_cast<const int32_t*>(topk_ids),
        reinterpret_cast<const float*>(topk_weights), reinterpret_cast<float*>(out_acc), N, K, top_k,
        swiglu_limit, mul_output_weight);
    const int n_out = B * K;
    const int n_gu = slots * 2 * N;
    const int nmax = n_out > n_gu ? n_out : n_gu;
    const int fgrid = (nmax + 255) / 256 < 64 ? (nmax + 255) / 256 : 64;
    ga100_moe_v2_finalize_kernel<<<fgrid, 256, 0, stream>>>(
        reinterpret_cast<float*>(out_acc), reinterpret_cast<__nv_bfloat16*>(out), n_out,
        reinterpret_cast<float*>(gu_acc), n_gu);
}


// ============================================================================
// v3 decode MoE for Marlin-repacked uint4b8 (group 128) experts, B = 1..8.
// Uses Marlin's native half2 LOP3 dequant + HFMA2 (3.3x fewer ALU ops than
// scalar FP32), caches activations in shared memory, hoists SwiGLU+zero out of
// w2's 32 redundant CTAs, and uses a zero-atomic 8-warp w2 (1 warp per expert)
// eliminating BOTH global FP32 atomics AND the finalize kernel!
// ============================================================================
__device__ __forceinline__ void marlin_tile_accum_h2(
    uint4 qv, __half2 x01, __half2 x23, __half2 acc0[4], __half2 acc1[4]) {
    const uint32_t ws[4] = {qv.x, qv.y, qv.z, qv.w};
    const __half2 h_sub = __float2half2_rn(-1032.0f);
    const __half2 h_one = __float2half2_rn(1.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t w = ws[j];
        uint32_t i0, i1, i2, i3;
        asm("lop3.b32 %0, %1, 0x000f000f, 0x64006400, 0xea;" : "=r"(i0) : "r"(w));
        asm("lop3.b32 %0, %1, 0x000f000f, 0x64006400, 0xea;" : "=r"(i1) : "r"(w >> 4));
        asm("lop3.b32 %0, %1, 0x000f000f, 0x64006400, 0xea;" : "=r"(i2) : "r"(w >> 8));
        asm("lop3.b32 %0, %1, 0x000f000f, 0x64006400, 0xea;" : "=r"(i3) : "r"(w >> 12));
        __half2 h0 = __hfma2(*reinterpret_cast<const __half2*>(&i0), h_one, h_sub);
        __half2 h1 = __hfma2(*reinterpret_cast<const __half2*>(&i1), h_one, h_sub);
        __half2 h2 = __hfma2(*reinterpret_cast<const __half2*>(&i2), h_one, h_sub);
        __half2 h3 = __hfma2(*reinterpret_cast<const __half2*>(&i3), h_one, h_sub);
        acc0[j] = __hfma2(h0, x01, acc0[j]);
        acc0[j] = __hfma2(h1, x23, acc0[j]);
        acc1[j] = __hfma2(h2, x01, acc1[j]);
        acc1[j] = __hfma2(h3, x23, acc1[j]);
    }
}

__device__ __forceinline__ void h2_acc_add_scaled(
    const __half2 acc0[4], const __half2 acc1[4], const float s[8], float tot[8]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = __half22float2(acc0[j]);
        const float2 f1 = __half22float2(acc1[j]);
        tot[2 * j + 0] = fmaf(f0.x + f0.y, s[2 * j + 0], tot[2 * j + 0]);
        tot[2 * j + 1] = fmaf(f1.x + f1.y, s[2 * j + 1], tot[2 * j + 1]);
    }
}

__global__ void ga100_moe_v3_w13_kernel(
    const __nv_bfloat16* __restrict__ X, const int32_t* __restrict__ w1, const __nv_bfloat16* __restrict__ s1,
    const int32_t* __restrict__ ids, const float* __restrict__ wts, float* __restrict__ gu_acc,
    int K, int N, int top_k, int gpc, int mul_input_weight) {
    const int n_tile = blockIdx.x;
    const int slot = blockIdx.y;
    const int e = ids[slot];
    if (e < 0) return;
    const int b = slot / top_k;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = lane >> 2;
    const int rpair = lane & 3;
    const int rk0 = 2 * rpair, rk2 = 2 * (rpair + 4);
    const int num_groups = K >> 7;
    const int n2 = N * 2;
    const int g_begin = blockIdx.z * gpc;
    const int g_end = min(g_begin + gpc, num_groups);
    const int n_k_el = (g_end - g_begin) << 7;

    // Cache this CTA's slice of X_b (<= 512 elems = 1 KiB) as __half2 in shared memory!
    __shared__ __half x_sh[512];
    const __nv_bfloat16* X_slice = X + (size_t)b * K + (g_begin << 7);
    for (int i = threadIdx.x; i < n_k_el; i += blockDim.x) {
        x_sh[i] = __float2half_rn(__bfloat162float(X_slice[i]));
    }
    __syncthreads();

    const int32_t* W_e = w1 + (size_t)e * (size_t)(K >> 4) * (size_t)(n2 * 2);
    const __nv_bfloat16* S_e = s1 + (size_t)e * (size_t)num_groups * (size_t)n2;
    const int gate_tile = n_tile;
    const int up_tile = n_tile + (N >> 6);
    float g_tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float u_tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const __half2 hzero = __float2half2_rn(0.0f);

    for (int g = g_begin + warp; g < g_end; g += nwarps) {
        __half2 ga0[4] = {hzero, hzero, hzero, hzero};
        __half2 ga1[4] = {hzero, hzero, hzero, hzero};
        __half2 ua0[4] = {hzero, hzero, hzero, hzero};
        __half2 ua1[4] = {hzero, hzero, hzero, hzero};
        const int sh_gbase = (g - g_begin) << 7;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k_tile = (g << 3) + kt;
            const int sh0 = sh_gbase + (kt << 4);
            const __half2 x01 = *reinterpret_cast<const __half2*>(x_sh + sh0 + rk0);
            const __half2 x23 = *reinterpret_cast<const __half2*>(x_sh + sh0 + rk2);
            const int32_t* w_row = W_e + (size_t)k_tile * (size_t)(n2 * 2);
            const uint4 qg = __ldg(reinterpret_cast<const uint4*>(w_row + gate_tile * 128) + lane);
            const uint4 qu = __ldg(reinterpret_cast<const uint4*>(w_row + up_tile * 128) + lane);
            marlin_tile_accum_h2(qg, x01, x23, ga0, ga1);
            marlin_tile_accum_h2(qu, x01, x23, ua0, ua1);
        }
        const __nv_bfloat16* s_row = S_e + (size_t)g * n2;
        float sg[8], su[8];
        load_scales_auto_8(s_row + gate_tile * 64, col, num_groups, sg);
        load_scales_auto_8(s_row + up_tile * 64, col, num_groups, su);
        h2_acc_add_scaled(ga0, ga1, sg, g_tot);
        h2_acc_add_scaled(ua0, ua1, su, u_tot);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        g_tot[i] += __shfl_xor_sync(0xffffffffu, g_tot[i], 1);
        g_tot[i] += __shfl_xor_sync(0xffffffffu, g_tot[i], 2);
        u_tot[i] += __shfl_xor_sync(0xffffffffu, u_tot[i], 1);
        u_tot[i] += __shfl_xor_sync(0xffffffffu, u_tot[i], 2);
    }
    __shared__ float sm_g[4][64];
    __shared__ float sm_u[4][64];
    if (rpair == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c0 = j * 16 + col;
            sm_g[warp][c0] = g_tot[2 * j];
            sm_g[warp][c0 + 8] = g_tot[2 * j + 1];
            sm_u[warp][c0] = u_tot[2 * j];
            sm_u[warp][c0 + 8] = u_tot[2 * j + 1];
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < 64; c += blockDim.x) {
        float gv = 0.0f, uv = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            gv += sm_g[w][c];
            uv += sm_u[w][c];
        }
        if (mul_input_weight) {
            const float rw = wts[slot];
            gv *= rw;
            uv *= rw;
        }
        float* row = gu_acc + (size_t)slot * n2;
        atomicAdd(row + n_tile * 64 + c, gv);
        atomicAdd(row + N + n_tile * 64 + c, uv);
    }
}

// Hoisted SwiGLU + zero gu_acc in one tiny 1-CTA-per-slot launch (~1.5 us)!
__global__ void ga100_moe_v3_swiglu_zero_kernel(
    float* __restrict__ gu_acc, __half* __restrict__ inter_h, int N, float swiglu_limit) {
    const int slot = blockIdx.x;
    float* row = gu_acc + (size_t)slot * (2 * N);
    __half* dst = inter_h + (size_t)slot * N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float gv = row[i];
        float uv = row[N + i];
        row[i] = 0.0f;
        row[N + i] = 0.0f;
        if (swiglu_limit > 0.0f) {
            gv = fminf(gv, swiglu_limit);
            uv = fmaxf(fminf(uv, swiglu_limit), -swiglu_limit);
        }
        dst[i] = __float2half_rn((gv / (1.0f + __expf(-gv))) * uv);
    }
}

// Zero-atomic W2 + top-k weighted sum:
// grid = (K / 64, B, 2) -> 64 CTAs on K=2048 B=1, 128 CTAs on K=4096 B=1!
// block = 256 (8 warps = 1 warp per expert when top_k=8), zero atomics, zero finalize!
// half_idx = blockIdx.z (0 -> j in {0, 1}, cols 0..31; 1 -> j in {2, 3}, cols 32..63)
__global__ void ga100_moe_v3_w2_noatomic_kernel(
    const __half* __restrict__ inter_h,       // [B*top_k, N]
    const int32_t* __restrict__ w2,           // [E, N/16, K*2]
    const __nv_bfloat16* __restrict__ s2,     // [E, N/128, K]
    const int32_t* __restrict__ ids,          // [B, top_k]
    const float* __restrict__ wts,            // [B, top_k]
    __nv_bfloat16* __restrict__ out,          // [B, K]
    int N, int K, int top_k, int mul_output_weight) {
    extern __shared__ __half act_all[];       // [top_k * N]
    const int k_out_tile = blockIdx.x;
    const int b = blockIdx.y;
    const int half_idx = blockIdx.z;          // 0 or 1
    const int j_off = half_idx * 2;           // 0 or 2

    const int tid = threadIdx.x;
    const int warp = tid >> 5;                // 0..7
    const int lane = tid & 31;
    const int col = lane >> 2;                // 0..7
    const int rpair = lane & 3;               // 0..3
    const int rk0 = 2 * rpair, rk2 = 2 * (rpair + 4);
    const int num_groups = N >> 7;

    // Load all top_k * N half activations for token b into shared memory once!
    const int total_h = top_k * N;
    const __half* src_h = inter_h + (size_t)b * total_h;
    for (int i = tid; i < total_h; i += blockDim.x) act_all[i] = src_h[i];
    __syncthreads();

    const size_t w_e_stride = (size_t)(N >> 4) * (size_t)(K * 2);
    const size_t s_e_stride = (size_t)num_groups * (size_t)K;
    const __half2 h_sub = __float2half2_rn(-1032.0f);
    const __half2 h_one = __float2half2_rn(1.0f);
    const __half2 hzero = __float2half2_rn(0.0f);

    float out_tot[4] = {0, 0, 0, 0};

    for (int tk = warp; tk < top_k; tk += 8) {
        const int slot = b * top_k + tk;
        const int e = ids[slot];
        if (e < 0) continue;
        const float rw = mul_output_weight ? wts[slot] : 1.0f;
        const int32_t* W_e = w2 + (size_t)e * w_e_stride;
        const __nv_bfloat16* S_e = s2 + (size_t)e * s_e_stride;
        const __half* act_h = act_all + tk * N;

        float e_tot[4] = {0, 0, 0, 0};
        for (int g = 0; g < num_groups; ++g) {
            __half2 acc0[2] = {hzero, hzero};
            __half2 acc1[2] = {hzero, hzero};
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int k_tile = (g << 3) + kt;
                const int n0 = k_tile << 4;
                const __half2 x01 = *reinterpret_cast<const __half2*>(act_h + n0 + rk0);
                const __half2 x23 = *reinterpret_cast<const __half2*>(act_h + n0 + rk2);
                const int32_t* w_row = W_e + (size_t)k_tile * (size_t)(K * 2);
                const uint4 qw = __ldg(reinterpret_cast<const uint4*>(w_row + k_out_tile * 128) + lane);
                const uint32_t ws[2] = {
                    half_idx == 0 ? qw.x : qw.z,
                    half_idx == 0 ? qw.y : qw.w
                };
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const uint32_t w = ws[jj];
                    uint32_t i0, i1, i2, i3;
                    asm("lop3.b32 %0, %1, 0x000f000f, 0x64006400, 0xea;" : "=r"(i0) : "r"(w));
                    asm("lop3.b32 %0, %1, 0x000f000f, 0x64006400, 0xea;" : "=r"(i1) : "r"(w >> 4));
                    asm("lop3.b32 %0, %1, 0x000f000f, 0x64006400, 0xea;" : "=r"(i2) : "r"(w >> 8));
                    asm("lop3.b32 %0, %1, 0x000f000f, 0x64006400, 0xea;" : "=r"(i3) : "r"(w >> 12));
                    __half2 h0 = __hfma2(*reinterpret_cast<const __half2*>(&i0), h_one, h_sub);
                    __half2 h1 = __hfma2(*reinterpret_cast<const __half2*>(&i1), h_one, h_sub);
                    __half2 h2 = __hfma2(*reinterpret_cast<const __half2*>(&i2), h_one, h_sub);
                    __half2 h3 = __hfma2(*reinterpret_cast<const __half2*>(&i3), h_one, h_sub);
                    acc0[jj] = __hfma2(h0, x01, acc0[jj]);
                    acc0[jj] = __hfma2(h1, x23, acc0[jj]);
                    acc1[jj] = __hfma2(h2, x01, acc1[jj]);
                    acc1[jj] = __hfma2(h3, x23, acc1[jj]);
                }
            }
            float sw[8];
            load_scales_auto_8(S_e + (size_t)g * K + k_out_tile * 64, col, num_groups, sw);
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const float2 f0 = __half22float2(acc0[jj]);
                const float2 f1 = __half22float2(acc1[jj]);
                e_tot[2 * jj + 0] = fmaf(f0.x + f0.y, sw[2 * (j_off + jj) + 0], e_tot[2 * jj + 0]);
                e_tot[2 * jj + 1] = fmaf(f1.x + f1.y, sw[2 * (j_off + jj) + 1], e_tot[2 * jj + 1]);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) out_tot[i] = fmaf(e_tot[i], rw, out_tot[i]);
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out_tot[i] += __shfl_xor_sync(0xffffffffu, out_tot[i], 1);
        out_tot[i] += __shfl_xor_sync(0xffffffffu, out_tot[i], 2);
    }

    __shared__ float sm[8][32];
    if (rpair == 0) {
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int c0 = jj * 16 + col;
            sm[warp][c0] = out_tot[2 * jj];
            sm[warp][c0 + 8] = out_tot[2 * jj + 1];
        }
    }
    __syncthreads();

    if (tid < 32) {
        float sum = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid]
                  + sm[4][tid] + sm[5][tid] + sm[6][tid] + sm[7][tid];
        out[(size_t)b * K + k_out_tile * 64 + half_idx * 32 + tid] = __float2bfloat16_rn(sum);
    }
}

// Also keep atomic half2 W2 for comparison (256 CTAs vs 64 CTAs noatomic!)
__global__ void ga100_moe_v3_w2_atomic_kernel(
    const __half* __restrict__ inter_h, const int32_t* __restrict__ w2, const __nv_bfloat16* __restrict__ s2,
    const int32_t* __restrict__ ids, const float* __restrict__ wts, float* __restrict__ out_acc,
    int N, int K, int top_k, int mul_output_weight) {
    extern __shared__ __half act_h[];
    const int k_out_tile = blockIdx.x;
    const int slot = blockIdx.y;
    const int e = ids[slot];
    if (e < 0) return;
    const int b = slot / top_k;
    const __half* src = inter_h + (size_t)slot * N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) act_h[i] = src[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = lane >> 2;
    const int rpair = lane & 3;
    const int rk0 = 2 * rpair, rk2 = 2 * (rpair + 4);
    const int num_groups = N >> 7;
    const int32_t* W_e = w2 + (size_t)e * (size_t)(N >> 4) * (size_t)(K * 2);
    const __nv_bfloat16* S_e = s2 + (size_t)e * (size_t)num_groups * (size_t)K;
    const __half2 hzero = __float2half2_rn(0.0f);

    float tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int g = warp; g < num_groups; g += nwarps) {
        __half2 acc0[4] = {hzero, hzero, hzero, hzero};
        __half2 acc1[4] = {hzero, hzero, hzero, hzero};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k_tile = (g << 3) + kt;
            const int n0 = k_tile << 4;
            const __half2 x01 = *reinterpret_cast<const __half2*>(act_h + n0 + rk0);
            const __half2 x23 = *reinterpret_cast<const __half2*>(act_h + n0 + rk2);
            const int32_t* w_row = W_e + (size_t)k_tile * (size_t)(K * 2);
            const uint4 q = __ldg(reinterpret_cast<const uint4*>(w_row + k_out_tile * 128) + lane);
            marlin_tile_accum_h2(q, x01, x23, acc0, acc1);
        }
        float sw[8];
        load_scales_auto_8(S_e + (size_t)g * K + k_out_tile * 64, col, num_groups, sw);
        h2_acc_add_scaled(acc0, acc1, sw, tot);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        tot[i] += __shfl_xor_sync(0xffffffffu, tot[i], 1);
        tot[i] += __shfl_xor_sync(0xffffffffu, tot[i], 2);
    }
    __shared__ float sm[4][64];
    if (rpair == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c0 = j * 16 + col;
            sm[warp][c0] = tot[2 * j];
            sm[warp][c0 + 8] = tot[2 * j + 1];
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < 64; c += blockDim.x) {
        float v = 0.0f;
        for (int w = 0; w < nwarps; ++w) v += sm[w][c];
        if (mul_output_weight) v *= wts[slot];
        atomicAdd(out_acc + (size_t)b * K + k_out_tile * 64 + c, v);
    }
}

__global__ void ga100_moe_v3_finalize_out_kernel(
    float* __restrict__ out_acc, __nv_bfloat16* __restrict__ out, int n_out) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_out; i += stride) {
        out[i] = __float2bfloat16_rn(out_acc[i]);
        out_acc[i] = 0.0f;
    }
}

// Zero-atomic fused W13 + SwiGLU kernel for high-CTA decode (B=4..8, e.g. DFlash2 verify).
// Eliminates global gu_acc FP32 atomics AND the separate swiglu_zero launch when (N/64)*slots >= 256!
__global__ void __launch_bounds__(128) ga100_moe_v3_w13_nosplit_kernel(
    const __nv_bfloat16* __restrict__ X, const int32_t* __restrict__ w1, const __nv_bfloat16* __restrict__ s1,
    const int32_t* __restrict__ ids, const float* __restrict__ wts, __half* __restrict__ inter_h,
    int K, int N, int top_k, float swiglu_limit, int mul_input_weight) {
    extern __shared__ __half x_sh[]; // [K]
    const int n_tile = blockIdx.x;
    const int slot = blockIdx.y;
    const int e = ids[slot];
    if (e < 0) return;
    const int b = slot / top_k;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = lane >> 2;
    const int rpair = lane & 3;
    const int rk0 = 2 * rpair, rk2 = 2 * (rpair + 4);
    const int num_groups = K >> 7;
    const int n2 = N * 2;

    const __nv_bfloat16* X_row = X + (size_t)b * K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        x_sh[i] = __float2half_rn(__bfloat162float(X_row[i]));
    }
    __syncthreads();

    const int32_t* W_e = w1 + (size_t)e * (size_t)(K >> 4) * (size_t)(n2 * 2);
    const __nv_bfloat16* S_e = s1 + (size_t)e * (size_t)num_groups * (size_t)n2;
    const int gate_tile = n_tile;
    const int up_tile = n_tile + (N >> 6);
    float g_tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float u_tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const __half2 hzero = __float2half2_rn(0.0f);

    for (int g = warp; g < num_groups; g += nwarps) {
        __half2 ga0[4] = {hzero, hzero, hzero, hzero};
        __half2 ga1[4] = {hzero, hzero, hzero, hzero};
        __half2 ua0[4] = {hzero, hzero, hzero, hzero};
        __half2 ua1[4] = {hzero, hzero, hzero, hzero};
        const int sh_gbase = g << 7;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k_tile = (g << 3) + kt;
            const int sh0 = sh_gbase + (kt << 4);
            const __half2 x01 = *reinterpret_cast<const __half2*>(x_sh + sh0 + rk0);
            const __half2 x23 = *reinterpret_cast<const __half2*>(x_sh + sh0 + rk2);
            const int32_t* w_row = W_e + (size_t)k_tile * (size_t)(n2 * 2);
            const uint4 qg = __ldg(reinterpret_cast<const uint4*>(w_row + gate_tile * 128) + lane);
            const uint4 qu = __ldg(reinterpret_cast<const uint4*>(w_row + up_tile * 128) + lane);
            marlin_tile_accum_h2(qg, x01, x23, ga0, ga1);
            marlin_tile_accum_h2(qu, x01, x23, ua0, ua1);
        }
        const __nv_bfloat16* s_row = S_e + (size_t)g * n2;
        float sg[8], su[8];
        load_scales_auto_8(s_row + gate_tile * 64, col, num_groups, sg);
        load_scales_auto_8(s_row + up_tile * 64, col, num_groups, su);
        h2_acc_add_scaled(ga0, ga1, sg, g_tot);
        h2_acc_add_scaled(ua0, ua1, su, u_tot);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        g_tot[i] += __shfl_xor_sync(0xffffffffu, g_tot[i], 1);
        g_tot[i] += __shfl_xor_sync(0xffffffffu, g_tot[i], 2);
        u_tot[i] += __shfl_xor_sync(0xffffffffu, u_tot[i], 1);
        u_tot[i] += __shfl_xor_sync(0xffffffffu, u_tot[i], 2);
    }
    __shared__ float sm_g[4][64];
    __shared__ float sm_u[4][64];
    if (rpair == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c0 = j * 16 + col;
            sm_g[warp][c0] = g_tot[2 * j];
            sm_g[warp][c0 + 8] = g_tot[2 * j + 1];
            sm_u[warp][c0] = u_tot[2 * j];
            sm_u[warp][c0 + 8] = u_tot[2 * j + 1];
        }
    }
    __syncthreads();
    if (threadIdx.x < 64) {
        const int c = threadIdx.x;
        float gv = sm_g[0][c] + sm_g[1][c] + sm_g[2][c] + sm_g[3][c];
        float uv = sm_u[0][c] + sm_u[1][c] + sm_u[2][c] + sm_u[3][c];
        if (mul_input_weight) {
            const float rw = wts[slot];
            gv *= rw;
            uv *= rw;
        }
        if (swiglu_limit > 0.0f) {
            gv = fminf(gv, swiglu_limit);
            uv = fmaxf(fminf(uv, swiglu_limit), -swiglu_limit);
        }
        inter_h[(size_t)slot * N + n_tile * 64 + c] = __float2half_rn((gv / (1.0f + __expf(-gv))) * uv);
    }
}

extern "C" void launch_ga100_moe_decode_v3(
    const void* hidden_states, const void* w1, const void* w1_scale, const void* w2, const void* w2_scale,
    const void* topk_ids, const void* topk_weights, void* gu_acc, void* inter_h, void* out_acc, void* out,
    int B, int K, int N, int top_k, float swiglu_limit, int mul_input_weight, int mul_output_weight,
    int use_noatomic_w2, cudaStream_t stream) {
    const int slots = B * top_k;
    const int num_groups_k = K >> 7;
    if ((N >> 6) * slots >= 256 && K <= 8192) {
        dim3 ga(N >> 6, slots);
        ga100_moe_v3_w13_nosplit_kernel<<<ga, 128, (size_t)K * sizeof(__half), stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hidden_states), reinterpret_cast<const int32_t*>(w1),
            reinterpret_cast<const __nv_bfloat16*>(w1_scale), reinterpret_cast<const int32_t*>(topk_ids),
            reinterpret_cast<const float*>(topk_weights), reinterpret_cast<__half*>(inter_h),
            K, N, top_k, swiglu_limit, mul_input_weight);
    } else {
        const int gpc = pick_gpc(num_groups_k, (N >> 6) * slots);
        dim3 ga(N >> 6, slots, (num_groups_k + gpc - 1) / gpc);
        ga100_moe_v3_w13_kernel<<<ga, 32 * gpc, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hidden_states), reinterpret_cast<const int32_t*>(w1),
            reinterpret_cast<const __nv_bfloat16*>(w1_scale), reinterpret_cast<const int32_t*>(topk_ids),
            reinterpret_cast<const float*>(topk_weights), reinterpret_cast<float*>(gu_acc),
            K, N, top_k, gpc, mul_input_weight);

        ga100_moe_v3_swiglu_zero_kernel<<<slots, 256, 0, stream>>>(
            reinterpret_cast<float*>(gu_acc), reinterpret_cast<__half*>(inter_h), N, swiglu_limit);
    }

    if (use_noatomic_w2) {
        dim3 gb(K >> 6, B, 2);
        ga100_moe_v3_w2_noatomic_kernel<<<gb, 256, (size_t)top_k * N * sizeof(__half), stream>>>(
            reinterpret_cast<const __half*>(inter_h), reinterpret_cast<const int32_t*>(w2),
            reinterpret_cast<const __nv_bfloat16*>(w2_scale), reinterpret_cast<const int32_t*>(topk_ids),
            reinterpret_cast<const float*>(topk_weights), reinterpret_cast<__nv_bfloat16*>(out),
            N, K, top_k, mul_output_weight);
    } else {
        const int num_groups_n = N >> 7;
        const int w2_warps = num_groups_n >= 4 ? 4 : (num_groups_n > 0 ? num_groups_n : 1);
        dim3 gb(K >> 6, slots);
        ga100_moe_v3_w2_atomic_kernel<<<gb, 32 * w2_warps, (size_t)N * sizeof(__half), stream>>>(
            reinterpret_cast<const __half*>(inter_h), reinterpret_cast<const int32_t*>(w2),
            reinterpret_cast<const __nv_bfloat16*>(w2_scale), reinterpret_cast<const int32_t*>(topk_ids),
            reinterpret_cast<const float*>(topk_weights), reinterpret_cast<float*>(out_acc),
            N, K, top_k, mul_output_weight);
        const int n_out = B * K;
        const int fgrid = (n_out + 255) / 256 < 64 ? (n_out + 255) / 256 : 64;
        ga100_moe_v3_finalize_out_kernel<<<fgrid, 256, 0, stream>>>(
            reinterpret_cast<float*>(out_acc), reinterpret_cast<__nv_bfloat16*>(out), n_out);
    }
}

} // namespace ga100_turbo
