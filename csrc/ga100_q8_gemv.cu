#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace ga100_turbo {

// ============================================================================
// 1. Q8_0 Weight Quantizer (32-element blocks, symmetric int8 + FP16 scale)
//    34 bytes per 32 weights = 1.0625 B/w (half the scale traffic of FP32 scales).
// ============================================================================
__global__ void q8_quantize_weight_kernel(
    const __nv_bfloat16* __restrict__ W, int8_t* __restrict__ Q, __half* __restrict__ S, int64_t nblk) {
    const int64_t blk = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= nblk) return;
    const int64_t base = blk * 32;
    const float v = __bfloat162float(W[base + lane]);
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float s = m * (1.0f / 127.0f);
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    Q[base + lane] = (int8_t)q;
    if (lane == 0) S[blk] = __float2half_rn(s);
}

// Helper: vectorized bf16 -> int8+fp32-scale activation quantization into shared memory.
__device__ __forceinline__ void quantize_x_to_smem(
    const __nv_bfloat16* __restrict__ X, int8_t* xq, float* sx, int B, int K) {
    const int kb = K >> 5;
    const int cpr = K >> 3;
    const int nchunk = B * cpr;
    for (int base = 0; base < nchunk; base += blockDim.x) {
        const int c = base + threadIdx.x;
        const bool valid = c < nchunk;
        float f[8];
        float m = 0.0f;
        int b = 0, e = 0;
        if (valid) {
            b = c / cpr;
            e = (c - b * cpr) << 3;
            const uint4 raw = *reinterpret_cast<const uint4*>(X + (size_t)b * K + e);
            const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 t = __bfloat1622float2(h[i]);
                f[2 * i] = t.x;
                f[2 * i + 1] = t.y;
                m = fmaxf(m, fmaxf(fabsf(t.x), fabsf(t.y)));
            }
        }
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        if (valid) {
            const float s = m * (1.0f / 127.0f);
            const float inv = s > 0.0f ? 1.0f / s : 0.0f;
            uint32_t pk[2];
#pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
                uint32_t w = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int q = __float2int_rn(f[h2 * 4 + i] * inv);
                    q = max(-127, min(127, q));
                    w |= (uint32_t)(q & 0xff) << (8 * i);
                }
                pk[h2] = w;
            }
            *reinterpret_cast<uint2*>(xq + b * K + e) = make_uint2(pk[0], pk[1]);
            if ((c & 3) == 0) sx[b * kb + (e >> 5)] = s;
        }
    }
    __syncthreads();
}

// ============================================================================
// 2. General Q8_0 Decode GEMV (FP16 scales, DP4A, B=1..8)
// ============================================================================
template <int MAXB>
__global__ void __launch_bounds__(256) q8_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ S,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,
    int B, int K, int N, int rows_per_cta) {
    extern __shared__ __align__(16) uint8_t smem[];
    int8_t* xq = reinterpret_cast<int8_t*>(smem);
    const int kb = K >> 5;
    float* sx = reinterpret_cast<float*>(smem + MAXB * K);

    quantize_x_to_smem(X, xq, sx, B, K);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nw = blockDim.x >> 5;
    const int nvec = K >> 4;
    const int row0 = blockIdx.x * rows_per_cta;

    for (int r = warp; r < rows_per_cta; r += nw) {
        const int n = row0 + r;
        if (n >= N) break;
        const int4* qrow = reinterpret_cast<const int4*>(Q + (size_t)n * K);
        const __half* srow = S + (size_t)n * kb;
        float acc[MAXB];
#pragma unroll
        for (int b = 0; b < MAXB; ++b) acc[b] = 0.0f;

#pragma unroll 4
        for (int v = lane; v < nvec; v += 32) {
            const int4 w = __ldg(qrow + v);
            const float ws = __half2float(__ldg(srow + (v >> 1)));
#pragma unroll
            for (int b = 0; b < MAXB; ++b) {
                if (b < B) {
                    const int4 xv = reinterpret_cast<const int4*>(xq + b * K)[v];
                    int d = __dp4a(w.x, xv.x, 0);
                    d = __dp4a(w.y, xv.y, d);
                    d = __dp4a(w.z, xv.z, d);
                    d = __dp4a(w.w, xv.w, d);
                    acc[b] = fmaf((float)d, ws * sx[b * kb + (v >> 1)], acc[b]);
                }
            }
        }
        const float bv = (bias != nullptr) ? __bfloat162float(bias[n]) : 0.0f;
#pragma unroll
        for (int b = 0; b < MAXB; ++b) {
            if (b < B) {
                float v = acc[b];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) Y[(size_t)b * N + n] = __float2bfloat16_rn(v + bv);
            }
        }
    }
}

// ============================================================================
// 3. Small-N Q8_0 Decode GEMV (N <= 512, e.g. router N=256 -> 128 CTAs x 2 warps/row)
// ============================================================================
template <int MAXB>
__global__ void __launch_bounds__(128) q8_gemv_smalln_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ S,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,
    int B, int K, int N, int rows_per_cta) {
    extern __shared__ __align__(16) uint8_t smem[];
    int8_t* xq = reinterpret_cast<int8_t*>(smem);
    const int kb = K >> 5;
    float* sx = reinterpret_cast<float*>(smem + MAXB * K);

    quantize_x_to_smem(X, xq, sx, B, K);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpr = (blockDim.x >> 5) / rows_per_cta;
    const int local_r = warp / wpr;
    const int split_w = warp % wpr;
    const int n = blockIdx.x * rows_per_cta + local_r;

    __shared__ float rbuf[4][4][MAXB];
    if (n < N) {
        const int nvec = K >> 4;
        const int4* qrow = reinterpret_cast<const int4*>(Q + (size_t)n * K);
        const __half* srow = S + (size_t)n * kb;
        float acc[MAXB];
#pragma unroll
        for (int b = 0; b < MAXB; ++b) acc[b] = 0.0f;

        for (int v = split_w * 32 + lane; v < nvec; v += wpr * 32) {
            const int4 w = __ldg(qrow + v);
            const float ws = __half2float(__ldg(srow + (v >> 1)));
#pragma unroll
            for (int b = 0; b < MAXB; ++b) {
                if (b < B) {
                    const int4 xv = reinterpret_cast<const int4*>(xq + b * K)[v];
                    int d = __dp4a(w.x, xv.x, 0);
                    d = __dp4a(w.y, xv.y, d);
                    d = __dp4a(w.z, xv.z, d);
                    d = __dp4a(w.w, xv.w, d);
                    acc[b] = fmaf((float)d, ws * sx[b * kb + (v >> 1)], acc[b]);
                }
            }
        }
#pragma unroll
        for (int b = 0; b < MAXB; ++b) {
            if (b < B) {
                float v = acc[b];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) rbuf[local_r][split_w][b] = v;
            }
        }
    }
    __syncthreads();
    if (n < N && split_w == 0 && lane < B) {
        float tot = (bias != nullptr) ? __bfloat162float(bias[n]) : 0.0f;
        for (int sw = 0; sw < wpr; ++sw) tot += rbuf[local_r][sw][lane];
        Y[(size_t)lane * N + n] = __float2bfloat16_rn(tot);
    }
}

// ============================================================================
// 4. Fused Shared-Expert Pipeline for Qwen3.5 (replaces 6 launches with 2!)
//    Kernel A: gate_up_proj (Q8) + SiLU(gate)*up + parallel sigmoid(X @ W_sg^T)
//    Kernel B: down_proj (Q8) * sg[b] in registers
// ============================================================================
template <int MAXB>
__global__ void __launch_bounds__(128) q8_shared_gu_swiglu_gate_kernel(
    const __nv_bfloat16* __restrict__ X,     // [B, K]
    const int8_t* __restrict__ Q_gu,         // [2*M, K]
    const __half* __restrict__ S_gu,         // [2*M, K/32]
    const __nv_bfloat16* __restrict__ W_sg,  // [1, K] or nullptr
    __nv_bfloat16* __restrict__ Mid,         // [B, M]
    float* __restrict__ Sg,                  // [B]
    int B, int K, int M, int rows_per_cta) {
    const int num_gu_ctas = (M + rows_per_cta - 1) / rows_per_cta;
    const int nw = blockDim.x >> 5;

    if (blockIdx.x == num_gu_ctas) {
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int k_vecs = K >> 3;
        float acc[MAXB];
#pragma unroll
        for (int b = 0; b < MAXB; ++b) acc[b] = 0.0f;
        const uint4* wv_ptr = reinterpret_cast<const uint4*>(W_sg);
        for (int v = tid; v < k_vecs; v += blockDim.x) {
            const uint4 wv = __ldg(wv_ptr + v);
            const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
            for (int b = 0; b < MAXB; ++b) {
                if (b < B) {
                    const uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)b * K)[v];
                    const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 wf = __bfloat1622float2(wh[i]);
                        float2 xf = __bfloat1622float2(xh[i]);
                        acc[b] = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc[b]));
                    }
                }
            }
        }
        __shared__ float ssm[MAXB][4];
#pragma unroll
        for (int b = 0; b < MAXB; ++b) {
            if (b < B) {
                float v = acc[b];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) ssm[b][warp] = v;
            }
        }
        __syncthreads();
        if (tid < B) {
            float dot = 0.0f;
            for (int w = 0; w < nw; ++w) dot += ssm[tid][w];
            Sg[tid] = 1.0f / (1.0f + __expf(-dot));
        }
        return;
    }

    extern __shared__ __align__(16) uint8_t smem[];
    int8_t* xq = reinterpret_cast<int8_t*>(smem);
    const int kb = K >> 5;
    float* sx = reinterpret_cast<float*>(smem + MAXB * K);
    quantize_x_to_smem(X, xq, sx, B, K);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nvec = K >> 4;
    const int row0 = blockIdx.x * rows_per_cta;

    for (int r = warp; r < rows_per_cta; r += nw) {
        const int m = row0 + r;
        if (m >= M) break;
        const int4* qg_row = reinterpret_cast<const int4*>(Q_gu + (size_t)m * K);
        const int4* qu_row = reinterpret_cast<const int4*>(Q_gu + (size_t)(m + M) * K);
        const __half* sg_row = S_gu + (size_t)m * kb;
        const __half* su_row = S_gu + (size_t)(m + M) * kb;
        float ga[MAXB], ua[MAXB];
#pragma unroll
        for (int b = 0; b < MAXB; ++b) { ga[b] = 0.0f; ua[b] = 0.0f; }

#pragma unroll 4
        for (int v = lane; v < nvec; v += 32) {
            const int4 wg = __ldg(qg_row + v);
            const int4 wu = __ldg(qu_row + v);
            const float wsg = __half2float(__ldg(sg_row + (v >> 1)));
            const float wsu = __half2float(__ldg(su_row + (v >> 1)));
#pragma unroll
            for (int b = 0; b < MAXB; ++b) {
                if (b < B) {
                    const int4 xv = reinterpret_cast<const int4*>(xq + b * K)[v];
                    const float xs = sx[b * kb + (v >> 1)];
                    int dg = __dp4a(wg.x, xv.x, 0);
                    dg = __dp4a(wg.y, xv.y, dg);
                    dg = __dp4a(wg.z, xv.z, dg);
                    dg = __dp4a(wg.w, xv.w, dg);
                    ga[b] = fmaf((float)dg, wsg * xs, ga[b]);

                    int du = __dp4a(wu.x, xv.x, 0);
                    du = __dp4a(wu.y, xv.y, du);
                    du = __dp4a(wu.z, xv.z, du);
                    du = __dp4a(wu.w, xv.w, du);
                    ua[b] = fmaf((float)du, wsu * xs, ua[b]);
                }
            }
        }
#pragma unroll
        for (int b = 0; b < MAXB; ++b) {
            if (b < B) {
                float gv = ga[b], uv = ua[b];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    gv += __shfl_xor_sync(0xffffffffu, gv, o);
                    uv += __shfl_xor_sync(0xffffffffu, uv, o);
                }
                if (lane == 0) {
                    const float yv = (gv / (1.0f + __expf(-gv))) * uv;
                    Mid[(size_t)b * M + m] = __float2bfloat16_rn(yv);
                }
            }
        }
    }
}

template <int MAXB>
__global__ void __launch_bounds__(256) q8_shared_down_mul_kernel(
    const __nv_bfloat16* __restrict__ Mid,   // [B, M]
    const int8_t* __restrict__ Q_dn,         // [K, M]
    const __half* __restrict__ S_dn,         // [K, M/32]
    const float* __restrict__ Sg,            // [B] or nullptr
    __nv_bfloat16* __restrict__ Y,           // [B, K]
    int B, int M, int K, int rows_per_cta) {
    extern __shared__ __align__(16) uint8_t smem[];
    int8_t* xq = reinterpret_cast<int8_t*>(smem);
    const int mb = M >> 5;
    float* sx = reinterpret_cast<float*>(smem + MAXB * M);
    quantize_x_to_smem(Mid, xq, sx, B, M);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nw = blockDim.x >> 5;
    const int mvec = M >> 4;
    const int row0 = blockIdx.x * rows_per_cta;

    for (int r = warp; r < rows_per_cta; r += nw) {
        const int k = row0 + r;
        if (k >= K) break;
        const int4* qrow = reinterpret_cast<const int4*>(Q_dn + (size_t)k * M);
        const __half* srow = S_dn + (size_t)k * mb;
        float acc[MAXB];
#pragma unroll
        for (int b = 0; b < MAXB; ++b) acc[b] = 0.0f;

        for (int v = lane; v < mvec; v += 32) {
            const int4 w = __ldg(qrow + v);
            const float ws = __half2float(__ldg(srow + (v >> 1)));
#pragma unroll
            for (int b = 0; b < MAXB; ++b) {
                if (b < B) {
                    const int4 xv = reinterpret_cast<const int4*>(xq + b * M)[v];
                    int d = __dp4a(w.x, xv.x, 0);
                    d = __dp4a(w.y, xv.y, d);
                    d = __dp4a(w.z, xv.z, d);
                    d = __dp4a(w.w, xv.w, d);
                    acc[b] = fmaf((float)d, ws * sx[b * mb + (v >> 1)], acc[b]);
                }
            }
        }
#pragma unroll
        for (int b = 0; b < MAXB; ++b) {
            if (b < B) {
                float v = acc[b];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) {
                    if (Sg != nullptr) v *= Sg[b];
                    Y[(size_t)b * K + k] = __float2bfloat16_rn(v);
                }
            }
        }
    }
}

extern "C" void launch_ga100_q8_quantize_weight(
    const void* W, void* Q, void* S, int64_t N, int64_t K, cudaStream_t stream) {
    const int64_t nblk = N * (K >> 5);
    const int warps = 8;
    const int64_t grid = (nblk + warps - 1) / warps;
    q8_quantize_weight_kernel<<<(unsigned)grid, warps * 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(W), reinterpret_cast<int8_t*>(Q),
        reinterpret_cast<__half*>(S), nblk);
}

template <int MAXB>
static void launch_q8_gemv_t(
    const void* X, const void* Q, const void* S, const void* bias, void* Y,
    int B, int K, int N, int rows_per_cta, cudaStream_t stream) {
    const size_t smem = (size_t)MAXB * K + (size_t)MAXB * (K >> 5) * sizeof(float);
    if (N <= 512 && rows_per_cta <= 4) {
        const int rpc = (N <= 64) ? 1 : 2;
        const int grid = (N + rpc - 1) / rpc;
        q8_gemv_smalln_kernel<MAXB><<<grid, 128, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const int8_t*>(Q),
            reinterpret_cast<const __half*>(S), reinterpret_cast<const __nv_bfloat16*>(bias),
            reinterpret_cast<__nv_bfloat16*>(Y), B, K, N, rpc);
        return;
    }
    const int grid = (N + rows_per_cta - 1) / rows_per_cta;
    if (smem > 48 * 1024) {
        cudaFuncSetAttribute(q8_gemv_kernel<MAXB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    }
    q8_gemv_kernel<MAXB><<<grid, 256, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const int8_t*>(Q),
        reinterpret_cast<const __half*>(S), reinterpret_cast<const __nv_bfloat16*>(bias),
        reinterpret_cast<__nv_bfloat16*>(Y), B, K, N, rows_per_cta);
}

extern "C" void launch_ga100_q8_gemv(
    const void* X, const void* Q, const void* S, const void* bias, void* Y,
    int B, int K, int N, int rows_per_cta, cudaStream_t stream) {
    if (B <= 1)      launch_q8_gemv_t<1>(X, Q, S, bias, Y, B, K, N, rows_per_cta, stream);
    else if (B <= 2) launch_q8_gemv_t<2>(X, Q, S, bias, Y, B, K, N, rows_per_cta, stream);
    else if (B <= 4) launch_q8_gemv_t<4>(X, Q, S, bias, Y, B, K, N, rows_per_cta, stream);
    else             launch_q8_gemv_t<8>(X, Q, S, bias, Y, B, K, N, rows_per_cta, stream);
}

template <int MAXB>
static void launch_shared_t(
    const void* X, const void* Q_gu, const void* S_gu, const void* W_sg,
    const void* Q_dn, const void* S_dn, void* Mid, void* Sg, void* Y,
    int B, int K, int M, cudaStream_t stream) {
    const int gu_rpc = (M >= 512) ? 4 : (M >= 256 ? 2 : 1);
    const int gu_thr = (gu_rpc == 4) ? 128 : (gu_rpc == 2 ? 64 : 32);
    const int gu_grid = (M + gu_rpc - 1) / gu_rpc + (W_sg != nullptr ? 1 : 0);
    const size_t sm1 = (size_t)MAXB * K + (size_t)MAXB * (K >> 5) * sizeof(float);
    q8_shared_gu_swiglu_gate_kernel<MAXB><<<gu_grid, gu_thr, sm1, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const int8_t*>(Q_gu),
        reinterpret_cast<const __half*>(S_gu), reinterpret_cast<const __nv_bfloat16*>(W_sg),
        reinterpret_cast<__nv_bfloat16*>(Mid), reinterpret_cast<float*>(Sg), B, K, M, gu_rpc);

    const int dn_rpc = 8;
    const int dn_grid = (K + dn_rpc - 1) / dn_rpc;
    const size_t sm2 = (size_t)MAXB * M + (size_t)MAXB * (M >> 5) * sizeof(float);
    q8_shared_down_mul_kernel<MAXB><<<dn_grid, 256, sm2, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Mid), reinterpret_cast<const int8_t*>(Q_dn),
        reinterpret_cast<const __half*>(S_dn), W_sg != nullptr ? reinterpret_cast<const float*>(Sg) : nullptr,
        reinterpret_cast<__nv_bfloat16*>(Y), B, M, K, dn_rpc);
}

extern "C" void launch_ga100_q8_shared_expert(
    const void* X, const void* Q_gu, const void* S_gu, const void* W_sg,
    const void* Q_dn, const void* S_dn, void* Mid, void* Sg, void* Y,
    int B, int K, int M, cudaStream_t stream) {
    if (B <= 1)      launch_shared_t<1>(X, Q_gu, S_gu, W_sg, Q_dn, S_dn, Mid, Sg, Y, B, K, M, stream);
    else if (B <= 2) launch_shared_t<2>(X, Q_gu, S_gu, W_sg, Q_dn, S_dn, Mid, Sg, Y, B, K, M, stream);
    else             launch_shared_t<4>(X, Q_gu, S_gu, W_sg, Q_dn, S_dn, Mid, Sg, Y, B, K, M, stream);
}

}  // namespace ga100_turbo
