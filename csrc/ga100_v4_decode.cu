#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace ga100_turbo {

// ============================================================================
// 1. Ultra-fast 1-CTA-per-token SM80 Softmax + Top-8 of 256 Router Kernel
//    Replaces vLLM's generic topkGating (4.9 us/layer -> ~1.6 us/layer = -130 us/tok!).
//    Matches exact tie-breaking (lower expert ID wins ties) and renormalize.
// ============================================================================
__global__ void __launch_bounds__(256) ga100_topk8_256_softmax_kernel(
    const __nv_bfloat16* __restrict__ gating, // [B, 256]
    float* __restrict__ topk_weights,         // [B, 8]
    int32_t* __restrict__ topk_ids,           // [B, 8]
    int renormalize) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;

    float g = __bfloat162float(gating[(size_t)b * 256 + tid]);

    // 1. Max across 256 threads
    float mx = g;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    __shared__ float sm_val[8];
    __shared__ int sm_idx[8];
    if (lane == 0) sm_val[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_val[lane] : -1e38f;
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
        if (lane == 0) sm_val[0] = v;
    }
    __syncthreads();
    const float row_max = sm_val[0];

    // 2. Softmax sum across 256 threads
    float p = __expf(g - row_max);
    float sp = p;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
    if (lane == 0) sm_val[warp] = sp;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_val[lane] : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) sm_val[0] = 1.0f / v;
    }
    __syncthreads();
    float prob = p * sm_val[0];

    // 3. 8-round deterministic argmax (lower ID wins ties)
    __shared__ float out_w[8];
    __shared__ int out_i[8];
    float my_v = prob;

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float wv = my_v;
        int wi = tid;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, o);
            int oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            sm_val[warp] = wv;
            sm_idx[warp] = wi;
        }
        __syncthreads();
        if (warp == 0) {
            float bv = (lane < 8) ? sm_val[lane] : -1e38f;
            int bi = (lane < 8) ? sm_idx[lane] : 1000000;
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                out_w[k] = bv;
                out_i[k] = bi;
            }
        }
        __syncthreads();
        if (tid == out_i[k]) my_v = -1e38f;
    }

    if (tid < 8) {
        float w = out_w[tid];
        if (renormalize) {
            float sum8 = out_w[0] + out_w[1] + out_w[2] + out_w[3]
                       + out_w[4] + out_w[5] + out_w[6] + out_w[7];
            w /= sum8;
        }
        topk_weights[(size_t)b * 8 + tid] = w;
        topk_ids[(size_t)b * 8 + tid] = out_i[tid];
    }
}

// ============================================================================
// 2. Q6_0 (6-bit per-32 symmetric, 26 bytes / 32 weights = 0.8125 B/w)
//    Dedicated LM-head quantizer + DP4A GEMV (1.31x fewer bytes than Q8_0!).
//    Layout per 16-element half-block (2 half-blocks per 32-element scale):
//      ql [N, K/2] uint8: 2 low-4-bit nibbles per byte (elements 2i, 2i+1) -> uint2 (8B) per 16 elems
//      qh [N, K/4] uint8: 4 high-2-bit pairs per byte  (elements 4i..4i+3) -> uint32 (4B) per 16 elems
//      S  [N, K/32] __half: scale = max(|w|) / 31.0f
//    Unsigned stored value u in [1..63], signed weight = int8(u - 32) in [-31..+31].
// ============================================================================
__global__ void q6_quantize_weight_kernel(
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ QL,   // [N, K/2]
    uint8_t* __restrict__ QH,   // [N, K/4]
    __half* __restrict__ S,     // [N, K/32]
    int64_t nblk) {
    const int64_t blk = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= nblk) return;
    const int64_t base = blk * 32;
    const float v = __bfloat162float(W[base + lane]);
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float s = m * (1.0f / 31.0f);
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-31, min(31, q));
    const uint32_t u = (uint32_t)(q + 32); // 1..63

    // Pack 2 low nibbles per byte via warp shuffle
    const uint32_t lo = u & 0xFu;
    const uint32_t lo_hi = __shfl_xor_sync(0xffffffffu, lo, 1);
    if ((lane & 1) == 0) {
        QL[blk * 16 + (lane >> 1)] = (uint8_t)(lo | (lo_hi << 4));
    }

    // Pack 4 high 2-bit pairs per byte via warp shuffle
    const uint32_t hi = (u >> 4) & 0x3u;
    const uint32_t h1 = __shfl_xor_sync(0xffffffffu, hi, 1);
    const uint32_t h2 = __shfl_xor_sync(0xffffffffu, hi, 2);
    const uint32_t h3 = __shfl_xor_sync(0xffffffffu, hi, 3);
    if ((lane & 3) == 0) {
        QH[blk * 8 + (lane >> 2)] = (uint8_t)(hi | (h1 << 2) | (h2 << 4) | (h3 << 6));
    }

    if (lane == 0) S[blk] = __float2half_rn(s);
}

// Unpack 4 elements from 2 bytes of ql (16 bits = 4 nibbles) + 1 byte of qh (8 bits = 4 2-bit highs)
// into 4 packed int8 values (u - 32) in a single int32 ready for __dp4a!
__device__ __forceinline__ int32_t unpack4_q6_to_s8x4(uint32_t ql16, uint32_t qh8) {
    const uint32_t b0 = ((ql16 & 0x0Fu) | ((qh8 & 0x03u) << 4)) - 32u;
    const uint32_t b1 = (((ql16 >> 4) & 0x0Fu) | (((qh8 >> 2) & 0x03u) << 4)) - 32u;
    const uint32_t b2 = (((ql16 >> 8) & 0x0Fu) | (((qh8 >> 4) & 0x03u) << 4)) - 32u;
    const uint32_t b3 = (((ql16 >> 12) & 0x0Fu) | (((qh8 >> 6) & 0x03u) << 4)) - 32u;
    return (int32_t)((b0 & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24));
}

template <int MAXB>
__global__ void __launch_bounds__(256, 4) q6_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ QL,
    const uint8_t* __restrict__ QH,
    const __half* __restrict__ S,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,
    int B, int K, int N, int rows_per_cta) {
    extern __shared__ __align__(16) uint8_t smem[];
    int8_t* xq = reinterpret_cast<int8_t*>(smem);
    const int kb = K >> 5;
    float* sx = reinterpret_cast<float*>(smem + MAXB * K);

    // Vectorized activation quant (identical to q8_gemv)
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

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nw = blockDim.x >> 5;
    const int nvec = K >> 4; // 16 weights per vector step
    const int row0 = blockIdx.x * rows_per_cta;

    for (int r = warp; r < rows_per_cta; r += nw) {
        const int n = row0 + r;
        if (n >= N) break;
        const uint2* ql_row = reinterpret_cast<const uint2*>(QL + (size_t)n * (K >> 1));
        const uint32_t* qh_row = reinterpret_cast<const uint32_t*>(QH + (size_t)n * (K >> 2));
        const __half* srow = S + (size_t)n * kb;
        float acc[MAXB];
#pragma unroll
        for (int b = 0; b < MAXB; ++b) acc[b] = 0.0f;

#pragma unroll 1
        for (int v = lane; v < nvec; v += 32) {
            const uint2 ql = __ldg(ql_row + v);
            const uint32_t qh = __ldg(qh_row + v);
            const float ws = __half2float(__ldg(srow + (v >> 1)));
            const int32_t w0 = unpack4_q6_to_s8x4(ql.x & 0xFFFFu, qh & 0xFFu);
            const int32_t w1 = unpack4_q6_to_s8x4(ql.x >> 16,     (qh >> 8) & 0xFFu);
            const int32_t w2 = unpack4_q6_to_s8x4(ql.y & 0xFFFFu, (qh >> 16) & 0xFFu);
            const int32_t w3 = unpack4_q6_to_s8x4(ql.y >> 16,     qh >> 24);
#pragma unroll
            for (int b = 0; b < MAXB; ++b) {
                if (b < B) {
                    const int4 xv = reinterpret_cast<const int4*>(xq + b * K)[v];
                    int d = __dp4a(w0, xv.x, 0);
                    d = __dp4a(w1, xv.y, d);
                    d = __dp4a(w2, xv.z, d);
                    d = __dp4a(w3, xv.w, d);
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

extern "C" void launch_ga100_topk8_256_softmax(
    const void* gating, void* topk_weights, void* topk_ids, int B, int renormalize, cudaStream_t stream) {
    ga100_topk8_256_softmax_kernel<<<B, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gating),
        reinterpret_cast<float*>(topk_weights),
        reinterpret_cast<int32_t*>(topk_ids),
        renormalize);
}

extern "C" void launch_ga100_q6_quantize_weight(
    const void* W, void* QL, void* QH, void* S, int64_t N, int64_t K, cudaStream_t stream) {
    const int64_t nblk = N * (K >> 5);
    const int warps = 8;
    const int64_t grid = (nblk + warps - 1) / warps;
    q6_quantize_weight_kernel<<<(unsigned)grid, warps * 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(W), reinterpret_cast<uint8_t*>(QL),
        reinterpret_cast<uint8_t*>(QH), reinterpret_cast<__half*>(S), nblk);
}

constexpr int kMaxCachedDevices = 16;
constexpr size_t kDefaultTotalSmem = 48 * 1024;

template <int MAXB>
static int launch_q6_gemv_t(
    const void* X, const void* QL, const void* QH, const void* S, const void* bias, void* Y,
    int B, int K, int N, int rows_per_cta, cudaStream_t stream) {
    const size_t smem = (size_t)MAXB * K + (size_t)MAXB * (K >> 5) * sizeof(float);
    static size_t q6_smem[kMaxCachedDevices] = {};
    if (smem > kDefaultTotalSmem) {
        int dev = -1;
        cudaError_t err = cudaGetDevice(&dev);
        if (err != cudaSuccess) return static_cast<int>(err);
        if (!(dev >= 0 && dev < kMaxCachedDevices && smem <= q6_smem[dev])) {
            err = cudaFuncSetAttribute(q6_gemv_kernel<MAXB>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
            if (err != cudaSuccess) return static_cast<int>(err);
            if (dev >= 0 && dev < kMaxCachedDevices) {
                q6_smem[dev] = smem;
            }
        }
    }
    const int grid = (N + rows_per_cta - 1) / rows_per_cta;
    q6_gemv_kernel<MAXB><<<grid, 256, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const uint8_t*>(QL),
        reinterpret_cast<const uint8_t*>(QH), reinterpret_cast<const __half*>(S),
        reinterpret_cast<const __nv_bfloat16*>(bias), reinterpret_cast<__nv_bfloat16*>(Y),
        B, K, N, rows_per_cta);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int launch_ga100_q6_gemv(
    const void* X, const void* QL, const void* QH, const void* S, const void* bias, void* Y,
    int B, int K, int N, int rows_per_cta, cudaStream_t stream) {
    if (B <= 1)      return launch_q6_gemv_t<1>(X, QL, QH, S, bias, Y, B, K, N, rows_per_cta, stream);
    else if (B <= 2) return launch_q6_gemv_t<2>(X, QL, QH, S, bias, Y, B, K, N, rows_per_cta, stream);
    else if (B <= 4) return launch_q6_gemv_t<4>(X, QL, QH, S, bias, Y, B, K, N, rows_per_cta, stream);
    else             return launch_q6_gemv_t<8>(X, QL, QH, S, bias, Y, B, K, N, rows_per_cta, stream);
}

}  // namespace ga100_turbo
