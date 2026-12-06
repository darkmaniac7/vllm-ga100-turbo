// SM80 (GA100 / A100 / CMP 170HX) CUDA kernels for Kimi K3.1 / DeepSeek Sparse Attention (DSA) Indexer (v5.2):
//   1. ga100_fp8_paged_mqa_logits_f32:
//      - Register-pinned Q [16, D] (bf16 * 2^60) and head weights [16] (fp32 * 2^60).
//      - Cooperative 1x e4m3 -> bf16_raw (* 2^-120) dequant per CTA into double-buffered XOR-swizzled
//        sh_k_bf16[2][64][D] (eliminates redundant per-warp ALU dequant inside the MMA loop).
//      - Zero-ALU inner MMA loop: pure ldmatrix.sync.aligned.x4.m8n8.shared.b16 -> mma.sync.aligned.m16n8k16.
//      - Single __syncthreads() per KV page (register-prefetched next K tile + double-buffered sh_red).
//      - Native on-device flattened auto-grouping for [B, 1, H, D] (B=2..8): checks per-tile physical page
//        equality in 1 warp ballot so single-request flattened decode shares 1x K-cache load & 1x dequant
//        while multi-request ragged batches remain 100% exact and CUDA-Graph-safe.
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

__device__ __forceinline__ uint32_t e4m3x2_lo_to_bf16x2_raw(uint32_t four_bytes) {
  uint32_t a;
  asm("prmt.b32 %0, %1, 0, 0x4140;" : "=r"(a) : "r"(four_bytes));
  uint32_t m = (a << 4) & 0x07F007F0u;
  uint32_t s = (a << 8) & 0x80008000u;
  return m | s;
}

__device__ __forceinline__ uint32_t e4m3x2_hi_to_bf16x2_raw(uint32_t four_bytes) {
  uint32_t a;
  asm("prmt.b32 %0, %1, 0, 0x4342;" : "=r"(a) : "r"(four_bytes));
  uint32_t m = (a << 4) & 0x07F007F0u;
  uint32_t s = (a << 8) & 0x80008000u;
  return m | s;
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

// XOR swizzle for 16-byte chunks within a 256-byte (D=128 bf16) or 128-byte (D=64 bf16) row.
// Zero shared bank conflicts for ldmatrix.x4 and 128-bit cooperative stores.
template <int D>
__device__ __forceinline__ int swizzle_bf16(int row, int byte_off) {
  constexpr int kRowBytes = D * 2;
  int c = (byte_off >> 4) ^ (row & 7);
  return row * kRowBytes + (c << 4) + (byte_off & 15);
}

__device__ __forceinline__ uint32_t f32_to_ord(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t mask = -static_cast<int32_t>(u >> 31) | 0x80000000u;
  return u ^ mask;
}

// ---------------------------------------------------------------------------
// Kernel 1: Cooperative 1x-Dequant sh_k_bf16 Paged FP8 MQA Logits
// ---------------------------------------------------------------------------
// kFlatAutoGroup=false: standard grouped [B, next_n, H, D] with grid=(B, ctas_n, row_chunks).
// kFlatAutoGroup=true:  flattened [rows, 1, H, D] packed across kRowsPerCta rows per CTA with
//                       grid=(1, ctas_n, row_chunks), checking per-tile bt[r, tile] equality on-device.
template <int H, int D, int BLOCK_SIZE, int kRowsPerCta, bool kFlatAutoGroup>
__global__ void __launch_bounds__(kRowsPerCta * (H / 16) * 32, (kRowsPerCta <= 4 ? 4 : 2))
paged_mqa_logits_v52_kernel(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ kv_u8_ptr,
    const float* __restrict__ w_ptr,
    const int32_t* __restrict__ ctx_ptr,
    const int32_t* __restrict__ bt_ptr,
    float* __restrict__ out_ptr,
    float* __restrict__ page_max_ptr,
    float* __restrict__ page_min_ptr,
    int total_rows_in_dim,   // next_n (grouped) or B (flattened)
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
  constexpr int kKPairSteps = kKSteps / 2;              // 2 (D=64) or 4 (D=128)
  constexpr int kPageU8Bytes = BLOCK_SIZE * D;          // 4096 or 8192
  constexpr int kPageBf16Bytes = BLOCK_SIZE * D * 2;    // 8192 or 16384
  constexpr int kChunks16 = kPageU8Bytes / 16;          // 256 (D=64) or 512 (D=128)
  constexpr int kLoadsPerThread = (kChunks16 + kNumThreads - 1) / kNumThreads;

  const int b = kFlatAutoGroup ? 0 : static_cast<int>(blockIdx.x);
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
  const int r_idx = row_base + r_local;
  const bool row_active = (r_idx < total_rows_in_dim);

  __shared__ int32_t sh_ctx[kRowsPerCta];
  __shared__ int32_t sh_n_tiles;
  if (tid < kRowsPerCta) {
    int rr = row_base + tid;
    if (rr < total_rows_in_dim) {
      sh_ctx[tid] = kFlatAutoGroup
          ? ctx_ptr[rr * stride_ctx_b]
          : ctx_ptr[b * stride_ctx_b + rr * stride_ctx_t];
    } else {
      sh_ctx[tid] = 0;
    }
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

  // Pin Q [16, D] (scaled by 2^60, bf16) in natural mma.m16n8k16 layout (matches ldmatrix.x4 on sh_k_bf16!).
  uint32_t q_frag[kKSteps][4];
  float w0 = 0.0f;
  float w1 = 0.0f;
  const int h_base = w_in_row * 16;
  const int global_row = kFlatAutoGroup ? r_idx : (b * total_rows_in_dim + r_idx);
  const int32_t my_ctx = row_active ? sh_ctx[r_local] : 0;

  if (row_active) {
    const uint8_t* q_row_base = kFlatAutoGroup
        ? (q_ptr + r_idx * stride_qb)
        : (q_ptr + b * stride_qb + r_idx * stride_qt);
    const uint8_t* q_row0 = q_row_base + (h_base + group_id) * stride_qh;
    const uint8_t* q_row1 = q_row_base + (h_base + group_id + 8) * stride_qh;
#pragma unroll
    for (int ks = 0; ks < kKSteps; ++ks) {
      const int c0 = ks * 16 + tid_in_grp * 2;
      const int c2 = c0 + 8;
      uint16_t q00 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row0[c0 + 0]) * kTwo60);
      uint16_t q01 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row0[c0 + 1]) * kTwo60);
      uint16_t q10 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row1[c0 + 0]) * kTwo60);
      uint16_t q11 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row1[c0 + 1]) * kTwo60);
      uint16_t q20 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row0[c2 + 0]) * kTwo60);
      uint16_t q21 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row0[c2 + 1]) * kTwo60);
      uint16_t q30 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row1[c2 + 0]) * kTwo60);
      uint16_t q31 = f32_to_bf16_bits(e4m3_byte_to_f32_fast(q_row1[c2 + 1]) * kTwo60);
      q_frag[ks][0] = static_cast<uint32_t>(q00) | (static_cast<uint32_t>(q01) << 16);
      q_frag[ks][1] = static_cast<uint32_t>(q10) | (static_cast<uint32_t>(q11) << 16);
      q_frag[ks][2] = static_cast<uint32_t>(q20) | (static_cast<uint32_t>(q21) << 16);
      q_frag[ks][3] = static_cast<uint32_t>(q30) | (static_cast<uint32_t>(q31) << 16);
    }
    const float* wr = w_ptr + global_row * stride_wm + h_base;
    w0 = wr[group_id] * kTwo60;
    w1 = wr[group_id + 8] * kTwo60;
  }

  // Double-buffered XOR-swizzled BF16 K-page (32 KiB for D=128) + scales + double-buffered sh_red.
  __shared__ __align__(16) uint8_t sh_k_bf16[2][kPageBf16Bytes];
  __shared__ __align__(16) float sh_scale[2][BLOCK_SIZE];
  __shared__ float sh_red[2][kRowsPerCta][kWarpsPerRow][BLOCK_SIZE];
  __shared__ int32_t sh_blk[kRowsPerCta];
  __shared__ int32_t sh_all_same_blk;

  // Precompute ldmatrix lane addressing constants.
  const int ld_row_in_tile = lane & 7;
  const int ld_mat_idx = lane >> 3;  // 0..3 -> 0, 16, 32, 48 bytes within 64-byte (32-bf16) pair

  auto load_gmem_regs = [&](int64_t blk, uint4 reg_k[kLoadsPerThread], float& reg_s) {
    const uint8_t* k_base = kv_u8_ptr + blk * page_bytes;
#pragma unroll
    for (int i = 0; i < kLoadsPerThread; ++i) {
      const int idx = tid + i * kNumThreads;
      if (idx < kChunks16) {
        reg_k[i] = *reinterpret_cast<const uint4*>(k_base + idx * 16);
      }
    }
    if (tid < BLOCK_SIZE) {
      reg_s = *reinterpret_cast<const float*>(k_base + kPageU8Bytes + tid * 4);
    }
  };

  auto dequant_store_smem = [&](int buf, const uint4 reg_k[kLoadsPerThread], float reg_s) {
    uint8_t* dst_buf = sh_k_bf16[buf];
#pragma unroll
    for (int i = 0; i < kLoadsPerThread; ++i) {
      const int idx = tid + i * kNumThreads;
      if (idx < kChunks16) {
        const uint4 raw = reg_k[i];
        const int byte_linear = idx * 16;
        const int k_row = byte_linear / D;
        const int k_col_u8 = byte_linear % D;
        const int bf16_off0 = k_col_u8 * 2;
        const int bf16_off1 = bf16_off0 + 16;

        uint4 bf_lo;
        bf_lo.x = e4m3x2_lo_to_bf16x2_raw(raw.x);
        bf_lo.y = e4m3x2_hi_to_bf16x2_raw(raw.x);
        bf_lo.z = e4m3x2_lo_to_bf16x2_raw(raw.y);
        bf_lo.w = e4m3x2_hi_to_bf16x2_raw(raw.y);
        *reinterpret_cast<uint4*>(dst_buf + swizzle_bf16<D>(k_row, bf16_off0)) = bf_lo;

        uint4 bf_hi;
        bf_hi.x = e4m3x2_lo_to_bf16x2_raw(raw.z);
        bf_hi.y = e4m3x2_hi_to_bf16x2_raw(raw.z);
        bf_hi.z = e4m3x2_lo_to_bf16x2_raw(raw.w);
        bf_hi.w = e4m3x2_hi_to_bf16x2_raw(raw.w);
        *reinterpret_cast<uint4*>(dst_buf + swizzle_bf16<D>(k_row, bf16_off1)) = bf_hi;
      }
    }
    if (tid < BLOCK_SIZE) {
      sh_scale[buf][tid] = reg_s;
    }
  };

  auto compute_mma_into_red = [&](int buf, int red_buf, bool active) {
    if (!active) return;
    const uint8_t* k_buf = sh_k_bf16[buf];
#pragma unroll
    for (int nt = 0; nt < BLOCK_SIZE / 8; ++nt) {
      const int n_base = nt * 8;
      const int ld_row = n_base + ld_row_in_tile;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

#pragma unroll
      for (int kp = 0; kp < kKPairSteps; ++kp) {
        const int byte_off = kp * 64 + ld_mat_idx * 16;
        const int smem_off = swizzle_bf16<D>(ld_row, byte_off);
        uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(k_buf + smem_off));
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4(b0, b1, b2, b3, smem_addr);

        const int ks0 = kp * 2;
        mma_m16n8k16_bf16_f32(
            c0, c1, c2, c3,
            q_frag[ks0][0], q_frag[ks0][1], q_frag[ks0][2], q_frag[ks0][3],
            b0, b1);
        mma_m16n8k16_bf16_f32(
            c0, c1, c2, c3,
            q_frag[ks0 + 1][0], q_frag[ks0 + 1][1], q_frag[ks0 + 1][2], q_frag[ks0 + 1][3],
            b2, b3);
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
        sh_red[red_buf][r_local][w_in_row][n_base + tid_in_grp * 2 + 0] = s_even;
        sh_red[red_buf][r_local][w_in_row][n_base + tid_in_grp * 2 + 1] = s_odd;
      }
    }
  };

  auto emit_tile_out = [&](int tile_idx, int red_buf, float sc0, float sc1, bool active) {
    if (!active || w_in_row != 0) return;
    const int k_tile_base = tile_idx * BLOCK_SIZE;
    float* out_row = out_ptr + static_cast<int64_t>(global_row) * max_model_len + k_tile_base;
    const int p0 = lane * 2;
    const int p1 = p0 + 1;
    float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
    for (int wr = 0; wr < kWarpsPerRow; ++wr) {
      v0 += sh_red[red_buf][r_local][wr][p0];
      v1 += sh_red[red_buf][r_local][wr][p1];
    }
    v0 *= sc0;
    v1 *= sc1;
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
        page_max_ptr[static_cast<int64_t>(global_row) * n_tiles_cap + tile_idx] = lmax;
        page_min_ptr[static_cast<int64_t>(global_row) * n_tiles_cap + tile_idx] = lmin;
      }
    }
  };

  if constexpr (!kFlatAutoGroup) {
    // Standard grouped path: 1 shared page table row per CTA -> 1 __syncthreads() per KV page!
    const int32_t* bt_row = bt_ptr + b * stride_bt;
    uint4 reg_k[kLoadsPerThread];
    float reg_s = 0.0f;

    int cur_tile = pid_n;
    int cur_buf = 0;
    load_gmem_regs(static_cast<int64_t>(bt_row[cur_tile]), reg_k, reg_s);
    dequant_store_smem(cur_buf, reg_k, reg_s);
    __syncthreads();

    for (; cur_tile < n_tiles; cur_tile += num_ctas_n) {
      const int next_tile = cur_tile + num_ctas_n;
      const int next_buf = cur_buf ^ 1;
      const float sc0 = sh_scale[cur_buf][lane * 2];
      const float sc1 = sh_scale[cur_buf][lane * 2 + 1];

      if (next_tile < n_tiles) {
        load_gmem_regs(static_cast<int64_t>(bt_row[next_tile]), reg_k, reg_s);
      }

      compute_mma_into_red(cur_buf, cur_buf, row_active);

      if (next_tile < n_tiles) {
        dequant_store_smem(next_buf, reg_k, reg_s);
      }

      __syncthreads();
      emit_tile_out(cur_tile, cur_buf, sc0, sc1, row_active);
      cur_buf = next_buf;
    }
  } else {
    // Flattened [rows, 1, H, D] auto-grouping path:
    // Checks once per CTA whether all active rows share identical page tables at tile 0 & last tile;
    // verifies per tile in shared memory so single-request speculative decode takes the fast 1x-load
    // 1-sync pipeline while multi-request ragged batches automatically stay 100% exact.
    // 100% exact parallel verification across every tile assigned to this CTA!
    if (tid == 0) sh_all_same_blk = 1;
    __syncthreads();
    bool local_same = true;
    for (int tchk = pid_n + tid * num_ctas_n; tchk < n_tiles; tchk += kNumThreads * num_ctas_n) {
      int32_t ref_b = bt_ptr[row_base * stride_bt + tchk];
      const int k_start = tchk * BLOCK_SIZE;
#pragma unroll
      for (int i = 1; i < kRowsPerCta; ++i) {
        int rr = row_base + i;
        if (rr < total_rows_in_dim && k_start < sh_ctx[i]) {
          if (bt_ptr[rr * stride_bt + tchk] != ref_b) {
            local_same = false;
          }
        }
      }
    }
    if (!local_same) sh_all_same_blk = 0;
    __syncthreads();

    uint4 reg_k[kLoadsPerThread];
    float reg_s = 0.0f;

    if (sh_all_same_blk) {
      // Speculative fast path with per-tile safety check (if any mid-tile diverges, handles cleanly).
      const int32_t* bt_row0 = bt_ptr + row_base * stride_bt;
      int cur_tile = pid_n;
      int cur_buf = 0;
      load_gmem_regs(static_cast<int64_t>(bt_row0[cur_tile]), reg_k, reg_s);
      dequant_store_smem(cur_buf, reg_k, reg_s);
      __syncthreads();

      for (; cur_tile < n_tiles; cur_tile += num_ctas_n) {
        const int next_tile = cur_tile + num_ctas_n;
        const int next_buf = cur_buf ^ 1;
        const float sc0 = sh_scale[cur_buf][lane * 2];
        const float sc1 = sh_scale[cur_buf][lane * 2 + 1];

        if (next_tile < n_tiles) {
          load_gmem_regs(static_cast<int64_t>(bt_row0[next_tile]), reg_k, reg_s);
        }

        compute_mma_into_red(cur_buf, cur_buf, row_active);

        if (next_tile < n_tiles) {
          dequant_store_smem(next_buf, reg_k, reg_s);
        }

        __syncthreads();
        emit_tile_out(cur_tile, cur_buf, sc0, sc1, row_active);
        cur_buf = next_buf;
      }
    } else {
      // Multi-request ragged batch: distinct page tables per row.
      for (int cur_tile = pid_n; cur_tile < n_tiles; cur_tile += num_ctas_n) {
        if (tid < kRowsPerCta) {
          int rr = row_base + tid;
          int32_t rctx = sh_ctx[tid];
          sh_blk[tid] = (rr < total_rows_in_dim && cur_tile * BLOCK_SIZE < rctx)
              ? bt_ptr[rr * stride_bt + cur_tile]
              : -1;
        }
        __syncthreads();
        for (int lead = 0; lead < kRowsPerCta; ++lead) {
          int32_t blk = sh_blk[lead];
          if (blk < 0) continue;
          bool already = false;
          for (int prev = 0; prev < lead; ++prev) {
            if (sh_blk[prev] == blk) { already = true; break; }
          }
          if (already) continue;
          load_gmem_regs(static_cast<int64_t>(blk), reg_k, reg_s);
          dequant_store_smem(0, reg_k, reg_s);
          __syncthreads();
          bool mine = row_active && (sh_blk[r_local] == blk);
          float sc0 = sh_scale[0][lane * 2];
          float sc1 = sh_scale[0][lane * 2 + 1];
          compute_mma_into_red(0, 0, mine);
          __syncthreads();
          emit_tile_out(cur_tile, 0, sc0, sc1, mine);
          __syncthreads();
        }
      }
    }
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

template <int kH, int kD, int kRowsPerCta, bool kFlatAutoGroup>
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
  const int grid_x = kFlatAutoGroup ? 1 : B;
  const int total_rows = kFlatAutoGroup ? B : next_n;
  const int row_chunks = (total_rows + kRowsPerCta - 1) / kRowsPerCta;
  // Unlock A100 164 KiB shared memory carveout so 36 KiB CTAs run 3-4 CTAs/SM (vs 1 CTA/SM at default 48 KiB!).
  static bool s_carveout_set = false;
  if (!s_carveout_set) {
    cudaFuncSetAttribute(
        paged_mqa_logits_v52_kernel<kH, kD, 64, kRowsPerCta, kFlatAutoGroup>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    s_carveout_set = true;
  }
  const int ctas_per_sm = (kRowsPerCta <= 4) ? 4 : (kRowsPerCta <= 5 ? 3 : 2);
  const int target_ctas = std::max(1, (108 * ctas_per_sm) / std::max(1, grid_x * row_chunks));
  const int ctas_n = std::min(n_tiles_cap, std::max(1, target_ctas));
  dim3 grid(grid_x, ctas_n, row_chunks);
  paged_mqa_logits_v52_kernel<kH, kD, 64, kRowsPerCta, kFlatAutoGroup><<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(q_u8),
      reinterpret_cast<const uint8_t*>(kv_u8),
      reinterpret_cast<const float*>(weights_f32),
      reinterpret_cast<const int32_t*>(ctx_i32),
      reinterpret_cast<const int32_t*>(bt_i32),
      reinterpret_cast<float*>(out_f32),
      reinterpret_cast<float*>(page_max_f32),
      reinterpret_cast<float*>(page_min_f32),
      total_rows, max_model_len, n_tiles_cap,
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

#define DISPATCH_MQA(KH, KD, KR, FLAT) \
  return launch_mqa_impl<KH, KD, KR, FLAT>( \
      q_u8, kv_u8, weights_f32, ctx_i32, bt_i32, out_f32, page_max_f32, page_min_f32, \
      B, next_n, max_model_len, n_tiles_cap, \
      stride_qb, stride_qt, stride_qh, stride_wm, \
      stride_ctx_b, stride_ctx_t, stride_bt, page_bytes, stream)

  // Hot path: Kimi K3.1 Pro (H=32, D=128)
  if (H == 32 && D == 128) {
    // Flattened [B, 1, 32, 128] auto-grouping (live Kimi use_flattening=True!)
    if (next_n == 1 && B >= 2) {
      if (B == 2) DISPATCH_MQA(32, 128, 2, true);
      if (B == 3) DISPATCH_MQA(32, 128, 3, true);
      if (B == 4) DISPATCH_MQA(32, 128, 4, true);
      if (B == 5) DISPATCH_MQA(32, 128, 5, true);
      if (B == 6) DISPATCH_MQA(32, 128, 6, true);
      DISPATCH_MQA(32, 128, 8, true);
    }
    if (next_n == 1) DISPATCH_MQA(32, 128, 1, false);
    if (next_n == 2) DISPATCH_MQA(32, 128, 2, false);
    if (next_n == 3) DISPATCH_MQA(32, 128, 3, false);
    if (next_n == 4) DISPATCH_MQA(32, 128, 4, false);
    if (next_n == 5) DISPATCH_MQA(32, 128, 5, false);
    if (next_n == 6) DISPATCH_MQA(32, 128, 6, false);
    DISPATCH_MQA(32, 128, 8, false);
  }
  if (H == 16 && D == 64) {
    if (next_n == 1) DISPATCH_MQA(16, 64, 1, false);
    if (next_n <= 4) DISPATCH_MQA(16, 64, 4, false);
    DISPATCH_MQA(16, 64, 8, false);
  }
  if (H == 16 && D == 128) {
    if (next_n == 1) DISPATCH_MQA(16, 128, 1, false);
    if (next_n <= 4) DISPATCH_MQA(16, 128, 4, false);
    DISPATCH_MQA(16, 128, 8, false);
  }
  if (H == 32 && D == 64) {
    if (next_n == 1) DISPATCH_MQA(32, 64, 1, false);
    if (next_n <= 4) DISPATCH_MQA(32, 64, 4, false);
    DISPATCH_MQA(32, 64, 8, false);
  }
  if (H == 64 && D == 128) {
    if (next_n == 1) DISPATCH_MQA(64, 128, 1, false);
    if (next_n == 2) DISPATCH_MQA(64, 128, 2, false);
    DISPATCH_MQA(64, 128, 4, false);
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
