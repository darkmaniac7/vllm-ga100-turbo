#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace ga100_turbo {

// ============================================================================
// HBM-Saturating SM80 BF16 Skinny GEMV (B = 1..4)
// Replaces slow cuBLASLt dot_kernel + reduce_1Block_kernel (N<=32),
// internal::gemvx (B=1), and cublasLt::splitKreduce_kernel (B=4)!
// ============================================================================

__device__ __forceinline__ float dot8_bf16(uint4 wv, uint4 xv) {
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 wf = __bfloat1622float2(wb[i]);
        float2 xf = __bfloat1622float2(xb[i]);
        s = fmaf(wf.x, xf.x, s);
        s = fmaf(wf.y, xf.y, s);
    }
    return s;
}

// Path A: Tiny-N (N <= 64, e.g. shared_expert_gate N=1, in_proj_ba N=32)
// 1 CTA (256 threads = 8 warps) per output row n -> 1.5 us instead of 8.5 us dot+reduce!
template <int MAX_B>
__global__ void ga100_bf16_gemv_tinyn_kernel(
    const __nv_bfloat16* __restrict__ X,    // [B, K]
    const __nv_bfloat16* __restrict__ W,    // [N, K]
    const __nv_bfloat16* __restrict__ bias, // [N] or nullptr
    __nv_bfloat16* __restrict__ Y,          // [B, N]
    int B,
    int K,
    int N) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_vecs = K >> 3;

    const uint4* W_row = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    float acc[MAX_B];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    for (int v = tid; v < k_vecs; v += 256) {
        uint4 wv = W_row[v];
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)b * K)[v];
                acc[b] += dot8_bf16(wv, xv);
            }
        }
    }

    __shared__ float smem[MAX_B][8];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < B) {
            float v = acc[b];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) smem[b][warp_id] = v;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float bv = bias ? __bfloat162float(bias[n]) : 0.0f;
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                float s = bv;
#pragma unroll
                for (int w = 0; w < 8; ++w) s += smem[b][w];
                Y[(size_t)b * N + n] = __float2bfloat16_rn(s);
            }
        }
    }
}

// Path B: General N > 64 (shared_expert, qkv, o_proj, out_proj, router, lm_head)
// 4 warps/CTA, 1 warp per output row -> 128-bit coalesced HBM streaming, zero split-K reduce!
template <int MAX_B>
__global__ void ga100_bf16_gemv_warp_kernel(
    const __nv_bfloat16* __restrict__ X,    // [B, K]
    const __nv_bfloat16* __restrict__ W,    // [N, K]
    const __nv_bfloat16* __restrict__ bias, // [N] or nullptr
    __nv_bfloat16* __restrict__ Y,          // [B, N]
    int B,
    int K,
    int N) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp_in_cta;
    if (n >= N) return;

    const int k_vecs = K >> 3;
    const uint4* W_row = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    float acc[MAX_B];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    for (int v = lane; v < k_vecs; v += 32) {
        uint4 wv = W_row[v];
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)b * K)[v];
                acc[b] += dot8_bf16(wv, xv);
            }
        }
    }

    float bv = (lane == 0 && bias != nullptr) ? __bfloat162float(bias[n]) : 0.0f;
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < B) {
            float v = acc[b];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                Y[(size_t)b * N + n] = __float2bfloat16_rn(v + bv);
            }
        }
    }
}

extern "C" void launch_ga100_bf16_gemv(
    const void* X,
    const void* W,
    const void* bias,
    void* Y,
    int B,
    int K,
    int N,
    cudaStream_t stream) {
    if (N <= 64) {
        dim3 grid(N);
        if (B == 1) {
            ga100_bf16_gemv_tinyn_kernel<1><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X),
                reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<const __nv_bfloat16*>(bias),
                reinterpret_cast<__nv_bfloat16*>(Y), 1, K, N);
        } else if (B <= 2) {
            ga100_bf16_gemv_tinyn_kernel<2><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X),
                reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<const __nv_bfloat16*>(bias),
                reinterpret_cast<__nv_bfloat16*>(Y), B, K, N);
        } else {
            ga100_bf16_gemv_tinyn_kernel<4><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X),
                reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<const __nv_bfloat16*>(bias),
                reinterpret_cast<__nv_bfloat16*>(Y), B, K, N);
        }
        return;
    }

    dim3 grid((N + 3) / 4);
    if (B == 1) {
        ga100_bf16_gemv_warp_kernel<1><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X),
            reinterpret_cast<const __nv_bfloat16*>(W),
            reinterpret_cast<const __nv_bfloat16*>(bias),
            reinterpret_cast<__nv_bfloat16*>(Y), 1, K, N);
    } else if (B <= 2) {
        ga100_bf16_gemv_warp_kernel<2><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X),
            reinterpret_cast<const __nv_bfloat16*>(W),
            reinterpret_cast<const __nv_bfloat16*>(bias),
            reinterpret_cast<__nv_bfloat16*>(Y), B, K, N);
    } else {
        ga100_bf16_gemv_warp_kernel<4><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X),
            reinterpret_cast<const __nv_bfloat16*>(W),
            reinterpret_cast<const __nv_bfloat16*>(bias),
            reinterpret_cast<__nv_bfloat16*>(Y), B, K, N);
    }
}

} // namespace ga100_turbo
