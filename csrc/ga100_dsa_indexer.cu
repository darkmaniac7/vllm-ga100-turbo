// SM80 (GA100 / A100 / CMP 170HX) CUDA kernels for Kimi K3.1 / DeepSeek Sparse Attention (DSA) Indexer:
//   1. ga100_fp8_paged_mqa_logits_f32:
//      Register-pinned Q + double-buffered 128-bit cp.async K-page loader (XOR-swizzled, 0 bank conflicts)
//      + ldmatrix.sync.aligned.x4.m8n8.shared.b16 (2 loads for full D=128)
//      + inline e4m3 -> bf16_raw (* 2^-120) PTX (prmt 0x4140 / 0x4342)
//      + mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//      + zero-smem intra-warp head reduction + exact kRowsPerCta specialization (1,2,3,4,5,6,8)
//      (zero NEXT_N_P2 padding waste, 1x K-cache read for up to next_n=8).
//   2. ga100_dsa_block_pruned_topk_i32:
//      Exact 32-bit order-preserving FP32 radix top-k using mathematical page_min/page_max pruning
//      with deterministic lowest-index boundary tie-breaking.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>
#include <type_traits>

namespace ga100_turbo {

namespace {

constexpr float kTwo60 = 1152921504606846976.0f;  // 2^60 exact in FP32
constexpr float kTwo120 = 1.3292279957849159e36f; // 2^120 exact in FP32

__device__ __forceinline__ float e4m3_byte_to_f32_fast(uint8_t b) {
  uint32_t xi = static_cast<uint32_t>(b);
  uint32_t bits = ((xi & 0x7Fu) << 20) | ((xi & 0x80u) << 24);
  return __uint_as_float(bits) * kTwo120;
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
  __nv_bfloat16 b = __float2bfloat16_rn(v);
  return *reinterpret_cast<const uint16_t*>(&b);
}

// Convert low 2 packed e4m3 bytes [b1, b0] -> 2 packed raw bf16 (val * 2^-120).
__device__ __forceinline__ uint32_t e4m3x2_lo_to_bf16x2_raw(uint32_t four_bytes) {
  uint32_t a;
  asm("prmt.b32 %0, %1, 0, 0x4140;" : "=r"(a) : "r"(four_bytes));
  uint32_t m = (a << 4) & 0x07F007F0u;
  uint32_t s = (a << 8) & 0x80008000u;
  return m | s;
}

// Convert high 2 packed e4m3 bytes [b3, b2] -> 2 packed raw bf16 (val * 2^-120).
__device__ __forceinline__ uint32_t e4m3x2_hi_to_bf16x2_raw(uint32_t four_bytes) {
  uint32_t a;
  asm("prmt.b32 %0, %1, 0, 0x4342;" : "=r"(a) : "r"(four_bytes));
  uint32_t m = (a << 4) & 0x07F007F0u;
  uint32_t s = (a << 8) & 0x80008000u;
  return m | s;
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* gmem_src) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
  asm volatile(
      "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// XOR swizzle for 16-byte chunks within a 128-byte K row (zero shared bank conflicts).
__device__ __forceinline__ int swizzle_128(int row, int byte_off) {
  int c = (byte_off >> 4) ^ (row & 7);
  return row * 128 + (c << 4) + (byte_off & 15);
}

// XOR swizzle for 16-byte chunks within a 64-byte K row.
__device__ __forceinline__ int swizzle_64(int row, int byte_off) {
  int c = (byte_off >> 4) ^ (row & 3);
  return row * 64 + (c << 4) + (byte_off & 15);
}

// Order-preserving uint32 representation of IEEE-754 float (monotonic: a < b <=> ord(a) < ord(b)).
__device__ __forceinline__ uint32_t f32_to_ord(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t mask = -static_cast<int32_t>(u >> 31) | 0x80000000u;
  return u ^ mask;
}

// ---------------------------------------------------------------------------
// Kernel 1: Paged FP8 MQA Logits with ldmatrix.x4 + exact kRowsPerCta
// ---------------------------------------------------------------------------
template <int H, int D, int BLOCK_SIZE, int kRowsPerCta>
__global__ void __launch_bounds__(kRowsPerCta * (H / 16) * 32, 2)
paged_mqa_logits_sm80_kernel(
    const uint8_t* __restrict__ q_ptr,      // [B, next_n, H, D] uint8 (e4m3)
    const uint8_t* __restrict__ kv_u8_ptr,  // paged uint8 cache (strided by page_bytes)
    const float* __restrict__ w_ptr,        // [B*next_n, H] fp32
    const int32_t* __restrict__ ctx_ptr,    // [B, next_n] int32
    const int32_t* __restrict__ bt_ptr,     // [B, max_blocks] int32
    float* __restrict__ out_ptr,            // [B*next_n, max_model_len] fp32
    float* __restrict__ page_max_ptr,       // optional [B*next_n, n_tiles_cap] fp32 (or nullptr)
    float* __restrict__ page_min_ptr,       // optional [B*next_n, n_tiles_cap] fp32 (or nullptr)
    int next_n,
    int max_model_len,
    int n_tiles_cap,
    int64_t stride_qb,
    int64_t stride_qt,
    int64_t stride_qh,
    int64_t stride_wm,
    int64_t stride_ctx_b,
    int64_t stride_ctx_t,
    int64_t stride_bt,
    int64_t page_bytes
) {
  constexpr int kWarpsPerRow = H / 16;                  // 1, 2, or 4
  constexpr int kNumThreads = kRowsPerCta * kWarpsPerRow * 32;
  constexpr int kKSteps = D / 16;                       // 4 or 8
  constexpr int kHalfSteps = kKSteps / 4;               // 1 (D=64) or 2 (D=128)
  constexpr int kPageKBytes = BLOCK_SIZE * D;           // 4096 or 8192

  const int b = static_cast<int>(blockIdx.x);
  const int pid_n = static_cast<int>(blockIdx.y);
  const int row_chunk = static_cast<int>(blockIdx.z);
  const int row_base = row_chunk * kRowsPerCta;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;        // 0..7
  const int tid_in_grp = lane & 3;       // 0..3

  const int r_local = warp_id / kWarpsPerRow;
  const int w_in_row = warp_id % kWarpsPerRow;
  const int t = row_base + r_local;
  const bool row_active = (t < next_n);

  __shared__ int32_t sh_ctx[kRowsPerCta];
  __shared__ int32_t sh_n_tiles;
  if (tid < kRowsPerCta) {
    int rr = row_base + tid;
    sh_ctx[tid] = (rr < next_n)
        ? ctx_ptr[b * stride_ctx_b + rr * stride_ctx_t]
        : 0;
  }
  __syncthreads();
  if (tid == 0) {
    int32_t mx = 0;
#pragma unroll
    for (int i = 0; i < kRowsPerCta; ++i) {
      if (sh_ctx[i] > mx) mx = sh_ctx[i];
    }
    int nt = (mx + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (nt > n_tiles_cap) nt = n_tiles_cap;
    sh_n_tiles = nt;
  }
  __syncthreads();
  const int n_tiles = sh_n_tiles;
  const int num_ctas_n = static_cast<int>(gridDim.y);
  if (pid_n >= n_tiles) return;

  // Pin Q [16, D] (scaled by 2^60, bf16) in ldmatrix-aligned [4*tid_in_grp + {0,1} | {2,3}] layout!
  uint32_t q_frag[kKSteps][4];
  float w0 = 0.0f;
  float w1 = 0.0f;
  const int h_base = w_in_row * 16;
  const int global_row = b * next_n + t;
  const int32_t my_ctx = row_active ? sh_ctx[r_local] : 0;

  if (row_active) {
    const uint8_t* q_row0 = q_ptr + b * stride_qb + t * stride_qt + (h_base + group_id) * stride_qh;
    const uint8_t* q_row1 = q_ptr + b * stride_qb + t * stride_qt + (h_base + group_id + 8) * stride_qh;
#pragma unroll
    for (int ks = 0; ks < kKSteps; ++ks) {
      const int c0 = ks * 16 + tid_in_grp * 4;
      uint16_t q00 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row0[c0 + 0]) * kTwo60);
      uint16_t q01 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row0[c0 + 1]) * kTwo60);
      uint16_t q10 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row1[c0 + 0]) * kTwo60);
      uint16_t q11 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row1[c0 + 1]) * kTwo60);
      uint16_t q20 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row0[c0 + 2]) * kTwo60);
      uint16_t q21 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row0[c0 + 3]) * kTwo60);
      uint16_t q30 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row1[c0 + 2]) * kTwo60);
      uint16_t q31 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row1[c0 + 3]) * kTwo60);
      q_frag[ks][0] = static_cast<uint32_t>(q00) | (static_cast<uint32_t>(q01) << 16);
      q_frag[ks][1] = static_cast<uint32_t>(q10) | (static_cast<uint32_t>(q11) << 16);
      q_frag[ks][2] = static_cast<uint32_t>(q20) | (static_cast<uint32_t>(q21) << 16);
      q_frag[ks][3] = static_cast<uint32_t>(q30) | (static_cast<uint32_t>(q31) << 16);
    }
    const float* wr = w_ptr + global_row * stride_wm + h_base;
    w0 = wr[group_id] * kTwo60;
    w1 = wr[group_id + 8] * kTwo60;
  }

  __shared__ __align__(16) uint8_t sh_k[2][kPageKBytes];
  __shared__ __align__(16) float sh_scale[2][BLOCK_SIZE];
  __shared__ float sh_red[kRowsPerCta][kWarpsPerRow][BLOCK_SIZE];

  const int32_t* bt_row = bt_ptr + b * stride_bt;

  auto issue_load_tile = [&](int tile_idx, int buf) {
    const int64_t blk = static_cast<int64_t>(bt_row[tile_idx]);
    const uint8_t* k_base = kv_u8_ptr + blk * page_bytes;
    constexpr int kChunks16 = kPageKBytes / 16; // 256 (D=64) or 512 (D=128)
#pragma unroll
    for (int idx = tid; idx < kChunks16; idx += kNumThreads) {
      const int byte_linear = idx * 16;
      const int k_row = byte_linear / D;
      const int k_col = byte_linear % D;
      const int dst_off = (D == 128) ? swizzle_128(k_row, k_col) : swizzle_64(k_row, k_col);
      cp_async_ca_16(&sh_k[buf][dst_off], k_base + byte_linear);
    }
    if (tid < 16) {
      cp_async_ca_16(&sh_scale[buf][tid * 4], k_base + kPageKBytes + tid * 16);
    }
    cp_async_commit();
  };

  // Precompute ldmatrix lane row/col components for zero-overhead address gen.
  const int ld_row_in_tile = lane & 7;
  const int ld_mat_idx = lane >> 3;  // 0..3

  int cur_tile = pid_n;
  int cur_buf = 0;
  issue_load_tile(cur_tile, cur_buf);

  for (; cur_tile < n_tiles; cur_tile += num_ctas_n) {
    const int next_tile = cur_tile + num_ctas_n;
    const int next_buf = cur_buf ^ 1;
    if (next_tile < n_tiles) {
      issue_load_tile(next_tile, next_buf);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    if (row_active) {
      const uint8_t* k_buf = sh_k[cur_buf];
#pragma unroll
      for (int nt = 0; nt < BLOCK_SIZE / 8; ++nt) {
        const int n_base = nt * 8;
        const int ld_row = n_base + ld_row_in_tile;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

#pragma unroll
        for (int half = 0; half < kHalfSteps; ++half) {
          const int ld_col = (half * 4 + ld_mat_idx) * 16;
          const int ld_off = (D == 128) ? swizzle_128(ld_row, ld_col) : swizzle_64(ld_row, ld_col);
          uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(k_buf + ld_off));
          uint32_t r0, r1, r2, r3;
          ldmatrix_x4(r0, r1, r2, r3, smem_addr);

          const int ks0 = half * 4;
          mma_m16n8k16_bf16_f32(
              c0, c1, c2, c3,
              q_frag[ks0 + 0][0], q_frag[ks0 + 0][1], q_frag[ks0 + 0][2], q_frag[ks0 + 0][3],
              e4m3x2_lo_to_bf16x2_raw(r0), e4m3x2_hi_to_bf16x2_raw(r0));
          mma_m16n8k16_bf16_f32(
              c0, c1, c2, c3,
              q_frag[ks0 + 1][0], q_frag[ks0 + 1][1], q_frag[ks0 + 1][2], q_frag[ks0 + 1][3],
              e4m3x2_lo_to_bf16x2_raw(r1), e4m3x2_hi_to_bf16x2_raw(r1));
          mma_m16n8k16_bf16_f32(
              c0, c1, c2, c3,
              q_frag[ks0 + 2][0], q_frag[ks0 + 2][1], q_frag[ks0 + 2][2], q_frag[ks0 + 2][3],
              e4m3x2_lo_to_bf16x2_raw(r2), e4m3x2_hi_to_bf16x2_raw(r2));
          mma_m16n8k16_bf16_f32(
              c0, c1, c2, c3,
              q_frag[ks0 + 3][0], q_frag[ks0 + 3][1], q_frag[ks0 + 3][2], q_frag[ks0 + 3][3],
              e4m3x2_lo_to_bf16x2_raw(r3), e4m3x2_hi_to_bf16x2_raw(r3));
        }

        float s_even = fmaxf(c0, 0.0f) * w0 + fmaxf(c2, 0.0f) * w1;
        float s_odd  = fmaxf(c1, 0.0f) * w0 + fmaxf(c3, 0.0f) * w1;
        s_even += __shfl_xor_sync(0xffffffffu, s_even, 4);
        s_even += __shfl_xor_sync(0xffffffffu, s_even, 8);
        s_even += __shfl_xor_sync(0xffffffffu, s_even, 16);
        s_odd  += __shfl_xor_sync(0xffffffffu, s_odd, 4);
        s_odd  += __shfl_xor_sync(0xffffffffu, s_odd, 8);
        s_odd  += __shfl_xor_sync(0xffffffffu, s_odd, 16);

        if (group_id == 0) {
          sh_red[r_local][w_in_row][n_base + tid_in_grp * 2 + 0] = s_even;
          sh_red[r_local][w_in_row][n_base + tid_in_grp * 2 + 1] = s_odd;
        }
      }
    }
    __syncthreads();

    if (row_active && w_in_row == 0) {
      const int k_tile_base = cur_tile * BLOCK_SIZE;
      float* out_row = out_ptr + static_cast<int64_t>(global_row) * max_model_len + k_tile_base;
      const int p0 = lane * 2;
      const int p1 = p0 + 1;
      float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
      for (int wr = 0; wr < kWarpsPerRow; ++wr) {
        v0 += sh_red[r_local][wr][p0];
        v1 += sh_red[r_local][wr][p1];
      }
      v0 *= sh_scale[cur_buf][p0];
      v1 *= sh_scale[cur_buf][p1];
      const int k0 = k_tile_base + p0;
      const int k1 = k_tile_base + p1;
      v0 = (k0 < my_ctx) ? v0 : -INFINITY;
      v1 = (k1 < my_ctx) ? v1 : -INFINITY;

      if (k1 < max_model_len) {
        *reinterpret_cast<float2*>(out_row + p0) = make_float2(v0, v1);
      } else if (k0 < max_model_len) {
        out_row[p0] = v0;
      }

      if (page_max_ptr != nullptr && page_min_ptr != nullptr) {
        float lmax = fmaxf(v0, v1);
        float lmin = fminf(v0, v1);
#pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
          lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, mask));
          lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, mask));
        }
        if (lane == 0) {
          page_max_ptr[static_cast<int64_t>(global_row) * n_tiles_cap + cur_tile] = lmax;
          page_min_ptr[static_cast<int64_t>(global_row) * n_tiles_cap + cur_tile] = lmin;
        }
      }
    }

    __syncthreads();
    cur_buf = next_buf;
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Exact Block-Pruned Radix Top-K with Deterministic Lowest-Index Tie-Break
// ---------------------------------------------------------------------------
constexpr int kMaxPages = 8192;
constexpr int kMaskWords = kMaxPages / 32;

__global__ void __launch_bounds__(512, 1)
dsa_block_pruned_topk_kernel(
    const float* __restrict__ logits_ptr,
    const float* __restrict__ page_max_ptr,
    const float* __restrict__ page_min_ptr,
    const int32_t* __restrict__ ctx_ptr,
    int32_t* __restrict__ out_idx_ptr,
    int max_model_len,
    int n_tiles_cap,
    int topk
) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int seq_len = min(static_cast<int>(ctx_ptr[row]), max_model_len);
  int32_t* out_row = out_idx_ptr + static_cast<int64_t>(row) * topk;

  if (seq_len <= 0) {
    for (int i = tid; i < topk; i += 512) out_row[i] = -1;
    return;
  }
  if (seq_len <= topk) {
    for (int i = tid; i < topk; i += 512) {
      out_row[i] = (i < seq_len) ? i : -1;
    }
    return;
  }

  const int n_pages = min((seq_len + 63) / 64, n_tiles_cap);
  const int full_pages = min(seq_len / 64, n_tiles_cap);
  const int k_pages = topk / 64;
  const float* logits_row = logits_ptr + static_cast<int64_t>(row) * max_model_len;
  const float* pmax_row = page_max_ptr + static_cast<int64_t>(row) * n_tiles_cap;
  const float* pmin_row = page_min_ptr + static_cast<int64_t>(row) * n_tiles_cap;

  __shared__ uint32_t sh_hist[2048];
  __shared__ uint32_t sh_surv_mask[kMaskWords];
  __shared__ uint16_t sh_surv_pages[kMaxPages];
  __shared__ uint32_t sh_num_surv;
  __shared__ uint32_t sh_lb_ord;

  if (tid == 0) sh_lb_ord = 0u;
  __syncthreads();

  if (k_pages > 0 && full_pages > k_pages && n_pages <= kMaxPages) {
    uint32_t prefix = 0u;
    int rem = k_pages;
    for (int pass = 0; pass < 3; ++pass) {
      const int shift = (pass == 0) ? 21 : (pass == 1 ? 10 : 0);
      const uint32_t bins = (pass == 2) ? 1024u : 2048u;
      const uint32_t bmask = bins - 1u;
      const uint32_t pmask = (pass == 0) ? 0u : (pass == 1 ? 0xFFE00000u : 0xFFFFFC00u);

      for (uint32_t i = tid; i < bins; i += 512) sh_hist[i] = 0u;
      __syncthreads();

      for (int p = tid; p < full_pages; p += 512) {
        uint32_t o = f32_to_ord(pmin_row[p]);
        if ((o & pmask) == prefix) {
          atomicAdd(&sh_hist[(o >> shift) & bmask], 1u);
        }
      }
      __syncthreads();

      if (tid == 0) {
        int acc = 0;
        uint32_t chosen = 0u;
        for (int b = static_cast<int>(bins) - 1; b >= 0; --b) {
          int c = static_cast<int>(sh_hist[b]);
          if (acc + c >= rem) {
            chosen = static_cast<uint32_t>(b);
            rem -= acc;
            break;
          }
          acc += c;
        }
        prefix |= (chosen << shift);
        sh_hist[0] = prefix;
        sh_hist[1] = static_cast<uint32_t>(rem);
      }
      __syncthreads();
      prefix = sh_hist[0];
      rem = static_cast<int>(sh_hist[1]);
    }
    if (tid == 0) sh_lb_ord = prefix;
    __syncthreads();
  }

  const uint32_t lb_ord = sh_lb_ord;

  const int n_words = (n_pages + 31) / 32;
  for (int w = tid; w < n_words; w += 512) sh_surv_mask[w] = 0u;
  if (tid == 0) sh_num_surv = 0u;
  __syncthreads();

  if (n_pages <= kMaxPages) {
    for (int p = tid; p < n_pages; p += 512) {
      bool keep = (p == n_pages - 1) || (f32_to_ord(pmax_row[p]) >= lb_ord);
      if (keep) {
        atomicOr(&sh_surv_mask[p >> 5], 1u << (p & 31));
      }
    }
    __syncthreads();

    if (tid == 0) {
      uint32_t cnt = 0u;
      for (int w = 0; w < n_words; ++w) {
        uint32_t m = sh_surv_mask[w];
        while (m) {
          int bit = __ffs(m) - 1;
          m &= (m - 1u);
          int p = (w << 5) | bit;
          if (p < n_pages) sh_surv_pages[cnt++] = static_cast<uint16_t>(p);
        }
      }
      sh_num_surv = cnt;
    }
    __syncthreads();
  } else {
    if (tid == 0) sh_num_surv = static_cast<uint32_t>(min(n_pages, kMaxPages));
    for (int p = tid; p < min(n_pages, kMaxPages); p += 512) {
      sh_surv_pages[p] = static_cast<uint16_t>(p);
    }
    __syncthreads();
  }

  const int num_surv = static_cast<int>(sh_num_surv);
  const int surv_elems = num_surv * 64;

  uint32_t prefix = 0u;
  int rem = topk;
  int gt_count = 0;

  for (int pass = 0; pass < 3; ++pass) {
    const int shift = (pass == 0) ? 21 : (pass == 1 ? 10 : 0);
    const uint32_t bins = (pass == 2) ? 1024u : 2048u;
    const uint32_t bmask = bins - 1u;
    const uint32_t pmask = (pass == 0) ? 0u : (pass == 1 ? 0xFFE00000u : 0xFFFFFC00u);

    for (uint32_t i = tid; i < bins; i += 512) sh_hist[i] = 0u;
    __syncthreads();

    for (int idx = tid; idx < surv_elems; idx += 512) {
      const int p = static_cast<int>(sh_surv_pages[idx >> 6]);
      const int kidx = (p << 6) | (idx & 63);
      if (kidx < seq_len) {
        uint32_t o = f32_to_ord(logits_row[kidx]);
        if ((o & pmask) == prefix) {
          atomicAdd(&sh_hist[(o >> shift) & bmask], 1u);
        }
      }
    }
    __syncthreads();

    if (tid == 0) {
      int acc = 0;
      uint32_t chosen = 0u;
      for (int b = static_cast<int>(bins) - 1; b >= 0; --b) {
        int c = static_cast<int>(sh_hist[b]);
        if (acc + c >= rem) {
          chosen = static_cast<uint32_t>(b);
          gt_count += acc;
          rem -= acc;
          break;
        }
        acc += c;
      }
      prefix |= (chosen << shift);
      sh_hist[0] = prefix;
      sh_hist[1] = static_cast<uint32_t>(rem);
      sh_hist[2] = static_cast<uint32_t>(gt_count);
    }
    __syncthreads();
    prefix = sh_hist[0];
    rem = static_cast<int>(sh_hist[1]);
    gt_count = static_cast<int>(sh_hist[2]);
  }

  const uint32_t thresh_ord = prefix;
  __shared__ uint32_t sh_write_gt;
  __shared__ uint32_t sh_write_eq;
  __shared__ uint32_t sh_tie_quota;
  if (tid == 0) {
    sh_write_gt = 0u;
    sh_write_eq = static_cast<uint32_t>(gt_count);
    sh_tie_quota = static_cast<uint32_t>(topk - gt_count);
  }
  __syncthreads();

  __shared__ uint32_t sh_warp_ties[16];
  __shared__ uint32_t sh_ties_emitted;
  if (tid == 0) sh_ties_emitted = 0u;
  __syncthreads();

  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const uint32_t tie_quota = sh_tie_quota;
  const uint32_t eq_base = sh_write_eq;

  for (int base = 0; base < surv_elems; base += 512) {
    const int idx = base + tid;
    bool is_gt = false;
    bool is_eq = false;
    int kidx = -1;
    if (idx < surv_elems) {
      const int p = static_cast<int>(sh_surv_pages[idx >> 6]);
      kidx = (p << 6) | (idx & 63);
      if (kidx < seq_len) {
        uint32_t o = f32_to_ord(logits_row[kidx]);
        is_gt = (o > thresh_ord);
        is_eq = (o == thresh_ord);
      }
    }
    if (is_gt) {
      uint32_t pos = atomicAdd(&sh_write_gt, 1u);
      if (pos < eq_base) out_row[pos] = kidx;
    }

    if (sh_ties_emitted < tie_quota) {
      uint32_t ballot = __ballot_sync(0xffffffffu, is_eq);
      uint32_t w_off = __popc(ballot & ((1u << lane) - 1u));
      if (lane == 31) sh_warp_ties[warp_id] = w_off + (is_eq ? 1u : 0u);
      __syncthreads();
      if (warp_id == 0 && lane < 16) {
        uint32_t val = sh_warp_ties[lane];
        uint32_t scan = val;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
          uint32_t n = __shfl_up_sync(0x0000ffffu, scan, d);
          if (lane >= d) scan += n;
        }
        sh_warp_ties[lane] = scan - val;
      }
      __syncthreads();
      uint32_t b_off = sh_warp_ties[warp_id] + w_off;
      uint32_t prev_emitted = sh_ties_emitted;
      if (is_eq && prev_emitted + b_off < tie_quota) {
        out_row[eq_base + prev_emitted + b_off] = kidx;
      }
      __syncthreads();
      if (lane == 0 && ballot != 0u) {
        atomicAdd(&sh_ties_emitted, static_cast<uint32_t>(__popc(ballot)));
      }
      __syncthreads();
    }
  }
}

template <int kH, int kD, int kRowsPerCta>
int launch_mqa_impl(
    const void* q_u8, const void* kv_u8, const void* weights_f32,
    const void* ctx_i32, const void* bt_i32, void* out_f32,
    void* page_max_f32, void* page_min_f32,
    int B, int next_n, int max_model_len, int n_tiles_cap,
    int64_t stride_qb, int64_t stride_qt, int64_t stride_qh,
    int64_t stride_wm, int64_t stride_ctx_b, int64_t stride_ctx_t,
    int64_t stride_bt, int64_t page_bytes, cudaStream_t stream
) {
  constexpr int kWarpsPerRow = kH / 16;
  constexpr int kThreads = kRowsPerCta * kWarpsPerRow * 32;
  const int row_chunks = (next_n + kRowsPerCta - 1) / kRowsPerCta;
  // Saturate all 108 SMs on A100/CMP: more CTAs for smaller thread counts (smem ~17-22 KiB).
  const int ctas_per_sm = (kThreads <= 64) ? 6 : (kThreads <= 256 ? 4 : (kThreads <= 320 ? 3 : 2));
  const int target_ctas = std::max(1, (108 * ctas_per_sm) / std::max(1, B * row_chunks));
  const int ctas_n = std::min(n_tiles_cap, std::max(1, target_ctas));
  dim3 grid(B, ctas_n, row_chunks);
  paged_mqa_logits_sm80_kernel<kH, kD, 64, kRowsPerCta><<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(q_u8),
      reinterpret_cast<const uint8_t*>(kv_u8),
      reinterpret_cast<const float*>(weights_f32),
      reinterpret_cast<const int32_t*>(ctx_i32),
      reinterpret_cast<const int32_t*>(bt_i32),
      reinterpret_cast<float*>(out_f32),
      reinterpret_cast<float*>(page_max_f32),
      reinterpret_cast<float*>(page_min_f32),
      next_n, max_model_len, n_tiles_cap,
      stride_qb, stride_qt, stride_qh, stride_wm,
      stride_ctx_b, stride_ctx_t, stride_bt, page_bytes);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" int ga100_fp8_paged_mqa_logits_f32(
    const void* q_u8,
    const void* kv_u8,
    const void* weights_f32,
    const void* ctx_i32,
    const void* bt_i32,
    void* out_f32,
    void* page_max_f32,
    void* page_min_f32,
    int B,
    int next_n,
    int H,
    int D,
    int block_size,
    int max_model_len,
    int n_tiles_cap,
    int64_t stride_qb,
    int64_t stride_qt,
    int64_t stride_qh,
    int64_t stride_wm,
    int64_t stride_ctx_b,
    int64_t stride_ctx_t,
    int64_t stride_bt,
    int64_t page_bytes,
    cudaStream_t stream
) {
  if (B <= 0 || next_n <= 0 || n_tiles_cap <= 0) return 0;
  if (block_size != 64) return -1;

#define DISPATCH_MQA(KH, KD, KR) \
  return launch_mqa_impl<KH, KD, KR>( \
      q_u8, kv_u8, weights_f32, ctx_i32, bt_i32, out_f32, page_max_f32, page_min_f32, \
      B, next_n, max_model_len, n_tiles_cap, \
      stride_qb, stride_qt, stride_qh, stride_wm, \
      stride_ctx_b, stride_ctx_t, stride_bt, page_bytes, stream)

  // Hot path: Kimi K3.1 Pro (H=32, D=128) exact row specializations (1..8 -> zero idle warps, 1x K read!)
  if (H == 32 && D == 128) {
    if (next_n == 1) DISPATCH_MQA(32, 128, 1);
    if (next_n == 2) DISPATCH_MQA(32, 128, 2);
    if (next_n == 3) DISPATCH_MQA(32, 128, 3);
    if (next_n == 4) DISPATCH_MQA(32, 128, 4);
    if (next_n == 5) DISPATCH_MQA(32, 128, 5);
    if (next_n == 6) DISPATCH_MQA(32, 128, 6);
    DISPATCH_MQA(32, 128, 8);
  }
  if (H == 16 && D == 64) {
    if (next_n == 1) DISPATCH_MQA(16, 64, 1);
    if (next_n <= 4) DISPATCH_MQA(16, 64, 4);
    DISPATCH_MQA(16, 64, 8);
  }
  if (H == 16 && D == 128) {
    if (next_n == 1) DISPATCH_MQA(16, 128, 1);
    if (next_n <= 4) DISPATCH_MQA(16, 128, 4);
    DISPATCH_MQA(16, 128, 8);
  }
  if (H == 32 && D == 64) {
    if (next_n == 1) DISPATCH_MQA(32, 64, 1);
    if (next_n <= 4) DISPATCH_MQA(32, 64, 4);
    DISPATCH_MQA(32, 64, 8);
  }
  if (H == 64 && D == 128) {
    if (next_n == 1) DISPATCH_MQA(64, 128, 1);
    if (next_n == 2) DISPATCH_MQA(64, 128, 2);
    DISPATCH_MQA(64, 128, 4);
  }
#undef DISPATCH_MQA
  return -2;
}

extern "C" int ga100_dsa_block_pruned_topk_i32(
    const void* logits_f32,
    const void* page_max_f32,
    const void* page_min_f32,
    const void* ctx_i32,
    void* out_idx_i32,
    int num_rows,
    int max_model_len,
    int n_tiles_cap,
    int topk,
    cudaStream_t stream
) {
  if (num_rows <= 0 || topk <= 0) return 0;
  if (n_tiles_cap > kMaxPages) return -1;
  dsa_block_pruned_topk_kernel<<<num_rows, 512, 0, stream>>>(
      reinterpret_cast<const float*>(logits_f32),
      reinterpret_cast<const float*>(page_max_f32),
      reinterpret_cast<const float*>(page_min_f32),
      reinterpret_cast<const int32_t*>(ctx_i32),
      reinterpret_cast<int32_t*>(out_idx_i32),
      max_model_len, n_tiles_cap, topk);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace ga100_turbo
