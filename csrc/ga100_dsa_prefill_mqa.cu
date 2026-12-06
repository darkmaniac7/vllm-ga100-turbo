// SM80 / SM120 CUDA Tensor-Core Prefill MQA Logits Kernel for DSA Sparse Indexer (v5.3):
//   H=32, D=128 fast path (1warp-per-row):
//   - Each warp owns ALL 32 heads (2 m16 tiles) of 1 query row pinned in registers.
//   - Every ldmatrix.x4 of K feeds 4 mma.m16n8k16 instructions (2x SMEM reuse vs 16-head warps).
//   - Register-only 32-head reduction (half the SHFL.BFLY, ZERO sh_red SMEM, direct coalesced float2 stores).
//   - Cooperative 1x e4m3 -> bf16_raw (* 2^-120) dequant per CTA into double-buffered XOR-swizzled
//     sh_k_bf16[2][BLOCK_N][128] (BM=16 rows/CTA -> 8x less K traffic than Triton BM=2, 0 extra VRAM).
//   - Single __syncthreads() per BLOCK_N K-tile, exact [ks, ke) causal -inf masking.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace ga100_turbo {

namespace {

constexpr float kTwo60 = 1152921504606846976.0f;   // 2^60 exact in FP32
constexpr float kTwo120 = 1.3292279957849159e36f;  // 2^120 exact in FP32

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

template <int D>
__device__ __forceinline__ int swizzle_bf16(int row, int byte_off) {
  constexpr int kRowBytes = D * 2;
  int c = (byte_off >> 4) ^ (row & 7);
  return row * kRowBytes + (c << 4) + (byte_off & 15);
}

// ============================================================================
// High-throughput H=32, D=128 specialized kernel: 1 warp owns all 32 heads of
// 1 query row (2 m16 tiles), 2x ldmatrix reuse, zero sh_red, direct float2 stores.
// ============================================================================
template <int BLOCK_M, int BLOCK_N, int MIN_CTAS_PER_SM>
__global__ void __launch_bounds__(BLOCK_M * 32, MIN_CTAS_PER_SM)
prefill_mqa_logits_h32_1warp_kernel(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_ptr,
    const float* __restrict__ kscale_ptr,
    const float* __restrict__ w_ptr,
    const int32_t* __restrict__ ks_ptr,
    const int32_t* __restrict__ ke_ptr,
    float* __restrict__ out_ptr,
    int M,
    int N,
    int tiles_per_prog,
    int64_t stride_qm,
    int64_t stride_qh,
    int64_t stride_wm,
    int64_t stride_om
) {
  constexpr int D = 128;
  constexpr int kNumThreads = BLOCK_M * 32;
  constexpr int kTileU8Bytes = BLOCK_N * D;
  constexpr int kTileBf16Bytes = BLOCK_N * D * 2;
  constexpr int kChunks16 = kTileU8Bytes / 16;
  constexpr int kLoadsPerThread = (kChunks16 + kNumThreads - 1) / kNumThreads;
  constexpr int kN64Chunks = BLOCK_N / 64;

  const int pid_m = static_cast<int>(blockIdx.x);
  const int pid_n = static_cast<int>(blockIdx.y);
  const int row_base = pid_m * BLOCK_M;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;        // 0..7
  const int tid_in_grp = lane & 3;       // 0..3

  const int global_row = row_base + warp_id;
  const bool row_active = (global_row < M);

  __shared__ int32_t sh_ks[BLOCK_M];
  __shared__ int32_t sh_ke[BLOCK_M];
  __shared__ int32_t sh_t_range[2];

  if (tid < BLOCK_M) {
    const int gr = row_base + tid;
    sh_ks[tid] = (gr < M) ? ks_ptr[gr] : INT_MAX;
    sh_ke[tid] = (gr < M) ? ke_ptr[gr] : 0;
  }
  __syncthreads();

  if (tid == 0) {
    int32_t min_ks = INT_MAX;
    int32_t max_ke = 0;
#pragma unroll
    for (int i = 0; i < BLOCK_M; ++i) {
      if (sh_ks[i] < min_ks) min_ks = sh_ks[i];
      if (sh_ke[i] > max_ke) max_ke = sh_ke[i];
    }
    const int n_tiles = (N + BLOCK_N - 1) / BLOCK_N;
    int t_begin = pid_n * tiles_per_prog;
    const int min_tile = (min_ks > 0) ? (min_ks / BLOCK_N) : 0;
    if (min_tile > t_begin) t_begin = min_tile;
    int t_end = pid_n * tiles_per_prog + tiles_per_prog;
    if (t_end > n_tiles) t_end = n_tiles;
    const int max_tile = (max_ke > 0) ? ((max_ke + BLOCK_N - 1) / BLOCK_N) : 0;
    if (max_tile < t_end) t_end = max_tile;
    sh_t_range[0] = t_begin;
    sh_t_range[1] = t_end;
  }
  __syncthreads();

  const int t_begin = sh_t_range[0];
  const int t_end = sh_t_range[1];
  if (t_begin >= t_end) return;



  // Pin all 32 heads of this query row (2 m16 tiles x 8 k16 steps = 64 regs) + 4 weights.
  uint32_t q0_frag[8][4];
  uint32_t q1_frag[8][4];
  float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;

  if (row_active) {
    const uint8_t* q_row_base = q_ptr + static_cast<int64_t>(global_row) * stride_qm;
    const uint8_t* qr0 = q_row_base + static_cast<int64_t>(0  + group_id) * stride_qh;
    const uint8_t* qr1 = q_row_base + static_cast<int64_t>(8  + group_id) * stride_qh;
    const uint8_t* qr2 = q_row_base + static_cast<int64_t>(16 + group_id) * stride_qh;
    const uint8_t* qr3 = q_row_base + static_cast<int64_t>(24 + group_id) * stride_qh;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int c0 = ks * 16 + tid_in_grp * 2;
      const int c2 = c0 + 8;
      auto pack2 = [](uint8_t a, uint8_t b) -> uint32_t {
        uint16_t lo = f32_to_bf16_bits(e4m3_byte_to_f32_fast(a) * kTwo60);
        uint16_t hi = f32_to_bf16_bits(e4m3_byte_to_f32_fast(b) * kTwo60);
        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
      };
      q0_frag[ks][0] = pack2(qr0[c0], qr0[c0 + 1]);
      q0_frag[ks][1] = pack2(qr1[c0], qr1[c0 + 1]);
      q0_frag[ks][2] = pack2(qr0[c2], qr0[c2 + 1]);
      q0_frag[ks][3] = pack2(qr1[c2], qr1[c2 + 1]);

      q1_frag[ks][0] = pack2(qr2[c0], qr2[c0 + 1]);
      q1_frag[ks][1] = pack2(qr3[c0], qr3[c0 + 1]);
      q1_frag[ks][2] = pack2(qr2[c2], qr2[c2 + 1]);
      q1_frag[ks][3] = pack2(qr3[c2], qr3[c2 + 1]);
    }
    const float* wr = w_ptr + static_cast<int64_t>(global_row) * stride_wm;
    w0 = wr[0  + group_id] * kTwo60;
    w1 = wr[8  + group_id] * kTwo60;
    w2 = wr[16 + group_id] * kTwo60;
    w3 = wr[24 + group_id] * kTwo60;
  }

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  uint8_t* sh_k_base = dyn_smem;
  float* sh_scale_base = reinterpret_cast<float*>(dyn_smem + 2 * kTileBf16Bytes);

  const int ld_row_in_tile = lane & 7;
  const int ld_mat_idx = lane >> 3;


  auto load_gmem_regs = [&](int tile_idx, uint4 reg_k[kLoadsPerThread], float& reg_s) {
    const int col_base = tile_idx * BLOCK_N;
    const bool full_tile = (col_base + BLOCK_N <= N);
#pragma unroll
    for (int i = 0; i < kLoadsPerThread; ++i) {
      const int idx = tid + i * kNumThreads;
      if (idx < kChunks16) {
        const int byte_linear = idx * 16;
        const int k_row = byte_linear >> 7;
        const int k_col_u8 = byte_linear & 127;
        const int global_col = col_base + k_row;
        if (full_tile || global_col < N) {
          reg_k[i] = *reinterpret_cast<const uint4*>(
              k_ptr + static_cast<int64_t>(global_col) * D + k_col_u8);
        } else {
          reg_k[i] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    if (tid < BLOCK_N) {
      const int global_col = col_base + tid;
      reg_s = (global_col < N) ? kscale_ptr[global_col] : 0.0f;
    }
  };

  auto dequant_store_smem = [&](int k_buf, const uint4 reg_k[kLoadsPerThread], float reg_s) {
    uint8_t* dst_buf = sh_k_base + k_buf * kTileBf16Bytes;
#pragma unroll
    for (int i = 0; i < kLoadsPerThread; ++i) {
      const int idx = tid + i * kNumThreads;
      if (idx < kChunks16) {
        const uint4 raw = reg_k[i];
        const int byte_linear = idx * 16;
        const int k_row = byte_linear >> 7;
        const int k_col_u8 = byte_linear & 127;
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
    if (tid < BLOCK_N) {
      sh_scale_base[k_buf * BLOCK_N + tid] = reg_s;
    }
  };

  auto compute_and_store = [&](int tile_idx, int k_buf) {
    if (!row_active) return;
    const uint8_t* k_base = sh_k_base + k_buf * kTileBf16Bytes;
    const float* sc_base = sh_scale_base + k_buf * BLOCK_N;
    const int tile_col_base = tile_idx * BLOCK_N;

#pragma unroll
    for (int c64 = 0; c64 < kN64Chunks; ++c64) {
      float my_e = 0.0f;
      float my_o = 0.0f;
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        // 2 n8 tiles (16 cols) x 2 m16 tiles (32 heads) = 4 independent FP32 accumulators.
        float c00[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c01[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c10[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c11[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        const int r0 = c64 * 64 + np * 16 + 0 + ld_row_in_tile;
        const int r1 = c64 * 64 + np * 16 + 8 + ld_row_in_tile;

#pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
          const int byte_off = kp * 64 + ld_mat_idx * 16;
          const int ks0 = kp * 2;
          const int ks1 = ks0 + 1;

          uint32_t b0, b1, b2, b3;
          ldmatrix_x4(b0, b1, b2, b3, static_cast<uint32_t>(__cvta_generic_to_shared(k_base + swizzle_bf16<D>(r0, byte_off))));
          mma_m16n8k16_bf16_f32(c00[0], c00[1], c00[2], c00[3], q0_frag[ks0][0], q0_frag[ks0][1], q0_frag[ks0][2], q0_frag[ks0][3], b0, b1);
          mma_m16n8k16_bf16_f32(c10[0], c10[1], c10[2], c10[3], q1_frag[ks0][0], q1_frag[ks0][1], q1_frag[ks0][2], q1_frag[ks0][3], b0, b1);
          mma_m16n8k16_bf16_f32(c00[0], c00[1], c00[2], c00[3], q0_frag[ks1][0], q0_frag[ks1][1], q0_frag[ks1][2], q0_frag[ks1][3], b2, b3);
          mma_m16n8k16_bf16_f32(c10[0], c10[1], c10[2], c10[3], q1_frag[ks1][0], q1_frag[ks1][1], q1_frag[ks1][2], q1_frag[ks1][3], b2, b3);

          ldmatrix_x4(b0, b1, b2, b3, static_cast<uint32_t>(__cvta_generic_to_shared(k_base + swizzle_bf16<D>(r1, byte_off))));
          mma_m16n8k16_bf16_f32(c01[0], c01[1], c01[2], c01[3], q0_frag[ks0][0], q0_frag[ks0][1], q0_frag[ks0][2], q0_frag[ks0][3], b0, b1);
          mma_m16n8k16_bf16_f32(c11[0], c11[1], c11[2], c11[3], q1_frag[ks0][0], q1_frag[ks0][1], q1_frag[ks0][2], q1_frag[ks0][3], b0, b1);
          mma_m16n8k16_bf16_f32(c01[0], c01[1], c01[2], c01[3], q0_frag[ks1][0], q0_frag[ks1][1], q0_frag[ks1][2], q0_frag[ks1][3], b2, b3);
          mma_m16n8k16_bf16_f32(c11[0], c11[1], c11[2], c11[3], q1_frag[ks1][0], q1_frag[ks1][1], q1_frag[ks1][2], q1_frag[ks1][3], b2, b3);
        }

        // Reduce all 32 heads in registers -> half the warp shuffles, zero sh_red!
        float se0 = fmaxf(c00[0], 0.0f) * w0 + fmaxf(c00[2], 0.0f) * w1
                  + fmaxf(c10[0], 0.0f) * w2 + fmaxf(c10[2], 0.0f) * w3;
        float so0 = fmaxf(c00[1], 0.0f) * w0 + fmaxf(c00[3], 0.0f) * w1
                  + fmaxf(c10[1], 0.0f) * w2 + fmaxf(c10[3], 0.0f) * w3;
        float se1 = fmaxf(c01[0], 0.0f) * w0 + fmaxf(c01[2], 0.0f) * w1
                  + fmaxf(c11[0], 0.0f) * w2 + fmaxf(c11[2], 0.0f) * w3;
        float so1 = fmaxf(c01[1], 0.0f) * w0 + fmaxf(c01[3], 0.0f) * w1
                  + fmaxf(c11[1], 0.0f) * w2 + fmaxf(c11[3], 0.0f) * w3;

        se0 += __shfl_xor_sync(0xffffffffu, se0, 4);
        se0 += __shfl_xor_sync(0xffffffffu, se0, 8);
        se0 += __shfl_xor_sync(0xffffffffu, se0, 16);
        so0 += __shfl_xor_sync(0xffffffffu, so0, 4);
        so0 += __shfl_xor_sync(0xffffffffu, so0, 8);
        so0 += __shfl_xor_sync(0xffffffffu, so0, 16);

        se1 += __shfl_xor_sync(0xffffffffu, se1, 4);
        se1 += __shfl_xor_sync(0xffffffffu, se1, 8);
        se1 += __shfl_xor_sync(0xffffffffu, se1, 16);
        so1 += __shfl_xor_sync(0xffffffffu, so1, 4);
        so1 += __shfl_xor_sync(0xffffffffu, so1, 8);
        so1 += __shfl_xor_sync(0xffffffffu, so1, 16);

        if (group_id == np * 2) {
          my_e = se0;
          my_o = so0;
        }
        if (group_id == np * 2 + 1) {
          my_e = se1;
          my_o = so1;
        }
      }

      // Coalesced 64-col store directly from warp registers (lane l owns cols 2*l, 2*l+1)!
      const int32_t my_ks = sh_ks[warp_id];
      const int32_t my_ke = sh_ke[warp_id];
      float* out_row = out_ptr + static_cast<int64_t>(global_row) * stride_om;
      const int loc_c = c64 * 64 + lane * 2;
      const int gc0 = tile_col_base + loc_c;
      const int gc1 = gc0 + 1;
      if (gc1 < N) {
        const float v0 = (gc0 >= my_ks && gc0 < my_ke) ? (my_e * sc_base[loc_c + 0]) : -INFINITY;
        const float v1 = (gc1 >= my_ks && gc1 < my_ke) ? (my_o * sc_base[loc_c + 1]) : -INFINITY;
        if ((reinterpret_cast<uintptr_t>(out_row + gc0) & 7u) == 0u) {
          *reinterpret_cast<float2*>(out_row + gc0) = make_float2(v0, v1);
        } else {
          out_row[gc0] = v0;
          out_row[gc1] = v1;
        }
      } else if (gc0 < N) {
        out_row[gc0] = (gc0 >= my_ks && gc0 < my_ke) ? (my_e * sc_base[loc_c + 0]) : -INFINITY;
      }
    }
  };

  uint4 reg_k[kLoadsPerThread];
  float reg_s = 0.0f;
  load_gmem_regs(t_begin, reg_k, reg_s);
  dequant_store_smem(0, reg_k, reg_s);
  __syncthreads();

  const int num_steps = t_end - t_begin;
  for (int step = 0; step < num_steps; ++step) {
    const int t = t_begin + step;
    const int cur_k = step & 1;
    const int nxt_k = cur_k ^ 1;
    if (step + 1 < num_steps) {
      load_gmem_regs(t + 1, reg_k, reg_s);
    }
    compute_and_store(t, cur_k);
    if (step + 1 < num_steps) {
      dequant_store_smem(nxt_k, reg_k, reg_s);
    }
    __syncthreads();
  }
}

template <int BLOCK_M, int BLOCK_N, int MIN_CTAS_PER_SM>
void launch_prefill_h32_1warp(
    const uint8_t* q_ptr,
    const uint8_t* k_ptr,
    const float* kscale_ptr,
    const float* w_ptr,
    const int32_t* ks_ptr,
    const int32_t* ke_ptr,
    float* out_ptr,
    int M,
    int N,
    int tpp,
    int64_t stride_qm,
    int64_t stride_qh,
    int64_t stride_wm,
    int64_t stride_om,
    cudaStream_t stream
) {
  constexpr size_t kSmemBytes = static_cast<size_t>(2) * BLOCK_N * 128 * 2 + 2 * BLOCK_N * sizeof(float);
  constexpr int kThreads = BLOCK_M * 32;
  if constexpr (kSmemBytes > 48u * 1024u) {
    cudaFuncSetAttribute(
        prefill_mqa_logits_h32_1warp_kernel<BLOCK_M, BLOCK_N, MIN_CTAS_PER_SM>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytes));
  }
  const int n_tiles = (N + BLOCK_N - 1) / BLOCK_N;
  dim3 grid((M + BLOCK_M - 1) / BLOCK_M, (n_tiles + tpp - 1) / tpp, 1);
  prefill_mqa_logits_h32_1warp_kernel<BLOCK_M, BLOCK_N, MIN_CTAS_PER_SM>
      <<<grid, kThreads, kSmemBytes, stream>>>(
          q_ptr, k_ptr, kscale_ptr, w_ptr, ks_ptr, ke_ptr, out_ptr,
          M, N, tpp, stride_qm, stride_qh, stride_wm, stride_om);
}

// ============================================================================
// Generic H in {16, 32, 64}, D in {64, 128} kernel (multi-warp per row)
// ============================================================================
template <int H, int D, int BLOCK_M, int BLOCK_N>
struct PrefillSmemLayout {
  static constexpr int kWarpsPerRow = H / 16;
  static constexpr size_t kTileBf16Bytes = static_cast<size_t>(BLOCK_N) * D * 2;
  static constexpr size_t kOffK = 0;
  static constexpr size_t kOffScale = kOffK + 2 * kTileBf16Bytes;
  static constexpr size_t kOffRed = kOffScale + 3 * BLOCK_N * sizeof(float);
  static constexpr size_t kTotalBytes =
      kOffRed + static_cast<size_t>(2) * BLOCK_M * kWarpsPerRow * BLOCK_N * sizeof(float);
};

template <int H, int D, int BLOCK_M, int BLOCK_N, int MIN_CTAS_PER_SM>
__global__ void __launch_bounds__(BLOCK_M * (H / 16) * 32, MIN_CTAS_PER_SM)
prefill_mqa_logits_v53_kernel(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_ptr,
    const float* __restrict__ kscale_ptr,
    const float* __restrict__ w_ptr,
    const int32_t* __restrict__ ks_ptr,
    const int32_t* __restrict__ ke_ptr,
    float* __restrict__ out_ptr,
    int M,
    int N,
    int tiles_per_prog,
    int64_t stride_qm,
    int64_t stride_qh,
    int64_t stride_wm,
    int64_t stride_om
) {
  constexpr int kWarpsPerRow = H / 16;
  constexpr int kNumThreads = BLOCK_M * kWarpsPerRow * 32;
  constexpr int kKSteps = D / 16;
  constexpr int kKPairSteps = kKSteps / 2;
  constexpr int kTileU8Bytes = BLOCK_N * D;
  constexpr int kTileBf16Bytes = BLOCK_N * D * 2;
  constexpr int kChunks16 = kTileU8Bytes / 16;
  constexpr int kLoadsPerThread = (kChunks16 + kNumThreads - 1) / kNumThreads;
  constexpr int kStoreElems = BLOCK_M * BLOCK_N;
  constexpr int kStoresPerThread = (kStoreElems + kNumThreads - 1) / kNumThreads;
  constexpr int kNGroups = BLOCK_N / 32;
  using Smem = PrefillSmemLayout<H, D, BLOCK_M, BLOCK_N>;

  const int pid_m = static_cast<int>(blockIdx.x);
  const int pid_n = static_cast<int>(blockIdx.y);
  const int row_base = pid_m * BLOCK_M;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;

  const int r_local = warp_id / kWarpsPerRow;
  const int w_in_row = warp_id % kWarpsPerRow;
  const int global_row = row_base + r_local;
  const bool row_active = (global_row < M);

  __shared__ int32_t sh_ks[BLOCK_M];
  __shared__ int32_t sh_ke[BLOCK_M];
  __shared__ int32_t sh_t_range[2];

  if (tid < BLOCK_M) {
    const int gr = row_base + tid;
    sh_ks[tid] = (gr < M) ? ks_ptr[gr] : INT_MAX;
    sh_ke[tid] = (gr < M) ? ke_ptr[gr] : 0;
  }
  __syncthreads();

  if (tid == 0) {
    int32_t min_ks = INT_MAX;
    int32_t max_ke = 0;
#pragma unroll
    for (int i = 0; i < BLOCK_M; ++i) {
      if (sh_ks[i] < min_ks) min_ks = sh_ks[i];
      if (sh_ke[i] > max_ke) max_ke = sh_ke[i];
    }
    const int n_tiles = (N + BLOCK_N - 1) / BLOCK_N;
    int t_begin = pid_n * tiles_per_prog;
    const int min_tile = (min_ks > 0) ? (min_ks / BLOCK_N) : 0;
    if (min_tile > t_begin) t_begin = min_tile;
    int t_end = pid_n * tiles_per_prog + tiles_per_prog;
    if (t_end > n_tiles) t_end = n_tiles;
    const int max_tile = (max_ke > 0) ? ((max_ke + BLOCK_N - 1) / BLOCK_N) : 0;
    if (max_tile < t_end) t_end = max_tile;
    sh_t_range[0] = t_begin;
    sh_t_range[1] = t_end;
  }
  __syncthreads();

  const int t_begin = sh_t_range[0];
  const int t_end = sh_t_range[1];
  if (t_begin >= t_end) return;

  uint32_t q_frag[kKSteps][4];
  float w0 = 0.0f;
  float w1 = 0.0f;
  if (row_active) {
    const int h_base = w_in_row * 16;
    const uint8_t* q_row_base = q_ptr + static_cast<int64_t>(global_row) * stride_qm;
    const uint8_t* q_row0 = q_row_base + static_cast<int64_t>(h_base + group_id) * stride_qh;
    const uint8_t* q_row1 = q_row_base + static_cast<int64_t>(h_base + group_id + 8) * stride_qh;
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
    const float* wr = w_ptr + static_cast<int64_t>(global_row) * stride_wm + h_base;
    w0 = wr[group_id] * kTwo60;
    w1 = wr[group_id + 8] * kTwo60;
  }

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  uint8_t* sh_k_base = dyn_smem + Smem::kOffK;
  float* sh_scale_base = reinterpret_cast<float*>(dyn_smem + Smem::kOffScale);
  float* sh_red_base = reinterpret_cast<float*>(dyn_smem + Smem::kOffRed);

  auto sh_red_ptr = [&](int red_buf, int r, int w, int c) -> float* {
    return sh_red_base + (((red_buf * BLOCK_M + r) * kWarpsPerRow + w) * BLOCK_N + c);
  };

  const int ld_row_in_tile = lane & 7;
  const int ld_mat_idx = lane >> 3;

  auto load_gmem_regs = [&](int tile_idx, uint4 reg_k[kLoadsPerThread], float& reg_s) {
    const int col_base = tile_idx * BLOCK_N;
    const bool full_tile = (col_base + BLOCK_N <= N);
#pragma unroll
    for (int i = 0; i < kLoadsPerThread; ++i) {
      const int idx = tid + i * kNumThreads;
      if (idx < kChunks16) {
        const int byte_linear = idx * 16;
        const int k_row = byte_linear / D;
        const int k_col_u8 = byte_linear % D;
        const int global_col = col_base + k_row;
        if (full_tile || global_col < N) {
          reg_k[i] = *reinterpret_cast<const uint4*>(
              k_ptr + static_cast<int64_t>(global_col) * D + k_col_u8);
        } else {
          reg_k[i] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    if (tid < BLOCK_N) {
      const int global_col = col_base + tid;
      reg_s = (global_col < N) ? kscale_ptr[global_col] : 0.0f;
    }
  };

  auto dequant_store_smem = [&](int k_buf, int s_buf, const uint4 reg_k[kLoadsPerThread], float reg_s) {
    uint8_t* dst_buf = sh_k_base + k_buf * kTileBf16Bytes;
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
    if (tid < BLOCK_N) {
      sh_scale_base[s_buf * BLOCK_N + tid] = reg_s;
    }
  };

  auto compute_mma_into_red = [&](int k_buf, int red_buf) {
    if (!row_active) return;
    const uint8_t* k_base = sh_k_base + k_buf * kTileBf16Bytes;
#pragma unroll
    for (int ng = 0; ng < kNGroups; ++ng) {
      float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float c3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

      const int r0 = ng * 32 + 0  + ld_row_in_tile;
      const int r1 = ng * 32 + 8  + ld_row_in_tile;
      const int r2 = ng * 32 + 16 + ld_row_in_tile;
      const int r3 = ng * 32 + 24 + ld_row_in_tile;

#pragma unroll
      for (int kp = 0; kp < kKPairSteps; ++kp) {
        const int byte_off = kp * 64 + ld_mat_idx * 16;
        const int ks0 = kp * 2;
        const int ks1 = ks0 + 1;

        uint32_t b00, b01, b02, b03;
        uint32_t b10, b11, b12, b13;
        uint32_t b20, b21, b22, b23;
        uint32_t b30, b31, b32, b33;

        ldmatrix_x4(b00, b01, b02, b03, static_cast<uint32_t>(__cvta_generic_to_shared(k_base + swizzle_bf16<D>(r0, byte_off))));
        ldmatrix_x4(b10, b11, b12, b13, static_cast<uint32_t>(__cvta_generic_to_shared(k_base + swizzle_bf16<D>(r1, byte_off))));
        ldmatrix_x4(b20, b21, b22, b23, static_cast<uint32_t>(__cvta_generic_to_shared(k_base + swizzle_bf16<D>(r2, byte_off))));
        ldmatrix_x4(b30, b31, b32, b33, static_cast<uint32_t>(__cvta_generic_to_shared(k_base + swizzle_bf16<D>(r3, byte_off))));

        mma_m16n8k16_bf16_f32(c0[0], c0[1], c0[2], c0[3], q_frag[ks0][0], q_frag[ks0][1], q_frag[ks0][2], q_frag[ks0][3], b00, b01);
        mma_m16n8k16_bf16_f32(c1[0], c1[1], c1[2], c1[3], q_frag[ks0][0], q_frag[ks0][1], q_frag[ks0][2], q_frag[ks0][3], b10, b11);
        mma_m16n8k16_bf16_f32(c2[0], c2[1], c2[2], c2[3], q_frag[ks0][0], q_frag[ks0][1], q_frag[ks0][2], q_frag[ks0][3], b20, b21);
        mma_m16n8k16_bf16_f32(c3[0], c3[1], c3[2], c3[3], q_frag[ks0][0], q_frag[ks0][1], q_frag[ks0][2], q_frag[ks0][3], b30, b31);

        mma_m16n8k16_bf16_f32(c0[0], c0[1], c0[2], c0[3], q_frag[ks1][0], q_frag[ks1][1], q_frag[ks1][2], q_frag[ks1][3], b02, b03);
        mma_m16n8k16_bf16_f32(c1[0], c1[1], c1[2], c1[3], q_frag[ks1][0], q_frag[ks1][1], q_frag[ks1][2], q_frag[ks1][3], b12, b13);
        mma_m16n8k16_bf16_f32(c2[0], c2[1], c2[2], c2[3], q_frag[ks1][0], q_frag[ks1][1], q_frag[ks1][2], q_frag[ks1][3], b22, b23);
        mma_m16n8k16_bf16_f32(c3[0], c3[1], c3[2], c3[3], q_frag[ks1][0], q_frag[ks1][1], q_frag[ks1][2], q_frag[ks1][3], b32, b33);
      }

      auto reduce_and_write = [&](int n_off, float a0, float a1, float a2, float a3) {
        float se = fmaxf(a0, 0.0f) * w0 + fmaxf(a2, 0.0f) * w1;
        float so = fmaxf(a1, 0.0f) * w0 + fmaxf(a3, 0.0f) * w1;
        se += __shfl_xor_sync(0xffffffffu, se, 4);
        se += __shfl_xor_sync(0xffffffffu, se, 8);
        se += __shfl_xor_sync(0xffffffffu, se, 16);
        so += __shfl_xor_sync(0xffffffffu, so, 4);
        so += __shfl_xor_sync(0xffffffffu, so, 8);
        so += __shfl_xor_sync(0xffffffffu, so, 16);
        if (group_id == 0) {
          float* dst = sh_red_ptr(red_buf, r_local, w_in_row, n_off + tid_in_grp * 2);
          dst[0] = se;
          dst[1] = so;
        }
      };

      reduce_and_write(ng * 32 + 0,  c0[0], c0[1], c0[2], c0[3]);
      reduce_and_write(ng * 32 + 8,  c1[0], c1[1], c1[2], c1[3]);
      reduce_and_write(ng * 32 + 16, c2[0], c2[1], c2[2], c2[3]);
      reduce_and_write(ng * 32 + 24, c3[0], c3[1], c3[2], c3[3]);
    }
  };

  auto store_logits = [&](int tile_idx, int red_buf, int s_buf) {
    const int col_base = tile_idx * BLOCK_N;
    const float* sc_row = sh_scale_base + s_buf * BLOCK_N;
#pragma unroll
    for (int i = 0; i < kStoresPerThread; ++i) {
      const int e = tid + i * kNumThreads;
      if (e < kStoreElems) {
        const int rr = e / BLOCK_N;
        const int cc = e % BLOCK_N;
        const int gr = row_base + rr;
        const int gc = col_base + cc;
        if (gr < M && gc < N) {
          const bool valid = (gc >= sh_ks[rr]) && (gc < sh_ke[rr]);
          float val;
          if (valid) {
            float sum = *sh_red_ptr(red_buf, rr, 0, cc);
#pragma unroll
            for (int w = 1; w < kWarpsPerRow; ++w) {
              sum += *sh_red_ptr(red_buf, rr, w, cc);
            }
            val = sum * sc_row[cc];
          } else {
            val = -INFINITY;
          }
          out_ptr[static_cast<int64_t>(gr) * stride_om + gc] = val;
        }
      }
    }
  };

  uint4 reg_k[kLoadsPerThread];
  float reg_s = 0.0f;
  load_gmem_regs(t_begin, reg_k, reg_s);
  dequant_store_smem(0, 0, reg_k, reg_s);
  __syncthreads();

  const int num_steps = t_end - t_begin;
  for (int step = 0; step < num_steps; ++step) {
    const int t = t_begin + step;
    const int cur_k = step & 1;
    const int nxt_k = cur_k ^ 1;
    const int nxt_s = (step + 1) % 3;
    const int prv_s = (step + 2) % 3;
    const int cur_r = step & 1;
    const int prv_r = cur_r ^ 1;

    if (step + 1 < num_steps) {
      load_gmem_regs(t + 1, reg_k, reg_s);
    }
    if (step > 0) {
      store_logits(t - 1, prv_r, prv_s);
    }
    compute_mma_into_red(cur_k, cur_r);
    if (step + 1 < num_steps) {
      dequant_store_smem(nxt_k, nxt_s, reg_k, reg_s);
    }
    __syncthreads();
  }

  const int last_step = num_steps - 1;
  store_logits(t_end - 1, last_step & 1, last_step % 3);
}

template <int H, int D, int BLOCK_M, int BLOCK_N, int MIN_CTAS_PER_SM>
void launch_prefill_v53(
    const uint8_t* q_ptr,
    const uint8_t* k_ptr,
    const float* kscale_ptr,
    const float* w_ptr,
    const int32_t* ks_ptr,
    const int32_t* ke_ptr,
    float* out_ptr,
    int M,
    int N,
    int tpp,
    int64_t stride_qm,
    int64_t stride_qh,
    int64_t stride_wm,
    int64_t stride_om,
    cudaStream_t stream
) {
  constexpr size_t kSmemBytes = PrefillSmemLayout<H, D, BLOCK_M, BLOCK_N>::kTotalBytes;
  constexpr int kThreads = BLOCK_M * (H / 16) * 32;
  if constexpr (kSmemBytes > 48u * 1024u) {
    cudaFuncSetAttribute(
        prefill_mqa_logits_v53_kernel<H, D, BLOCK_M, BLOCK_N, MIN_CTAS_PER_SM>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytes));
  }
  const int n_tiles = (N + BLOCK_N - 1) / BLOCK_N;
  dim3 grid((M + BLOCK_M - 1) / BLOCK_M, (n_tiles + tpp - 1) / tpp, 1);
  prefill_mqa_logits_v53_kernel<H, D, BLOCK_M, BLOCK_N, MIN_CTAS_PER_SM>
      <<<grid, kThreads, kSmemBytes, stream>>>(
          q_ptr, k_ptr, kscale_ptr, w_ptr, ks_ptr, ke_ptr, out_ptr,
          M, N, tpp, stride_qm, stride_qh, stride_wm, stride_om);
}

}  // namespace

extern "C" int ga100_fp8_prefill_mqa_logits_f32(
    const uint8_t* q_ptr,
    const uint8_t* k_ptr,
    const float* kscale_ptr,
    const float* w_ptr,
    const int32_t* ks_ptr,
    const int32_t* ke_ptr,
    float* out_ptr,
    int M,
    int N,
    int H,
    int D,
    int64_t stride_qm,
    int64_t stride_qh,
    int64_t stride_wm,
    int64_t stride_om,
    int tiles_per_prog,
    int variant,  // 0=auto, 16=BM16_BN64_1W, 28=BM8_BN64_1W, 36=BM16_BN128_1W, 38=BM8_BN128_1W, 18=BM8_BN128_2W
    int num_sms,
    cudaStream_t stream
) {
  if (M <= 0 || N <= 0) return 0;

  auto pick_tiles = [&](int bm, int bn) -> int {
    if (tiles_per_prog > 0) return tiles_per_prog;
    const int row_blocks = (M + bm - 1) / bm;
    const int n_tiles = (N + bn - 1) / bn;
    const int target_progs = (num_sms > 0 ? num_sms : 108) * 8;
    int per = (row_blocks * n_tiles) / (target_progs > 0 ? target_progs : 1);
    if (per < 1) per = 1;
    if (per > 96) per = 96;
    return per;
  };

  if (H == 32 && D == 128) {
    int v = variant;
    if (v == 0) v = (M >= 64 ? 16 : 28);
    if (v == 36) {
      launch_prefill_h32_1warp<16, 128, 1>(
          q_ptr, k_ptr, kscale_ptr, w_ptr, ks_ptr, ke_ptr, out_ptr,
          M, N, pick_tiles(16, 128), stride_qm, stride_qh, stride_wm, stride_om, stream);
    } else if (v == 16) {
      launch_prefill_h32_1warp<16, 64, 1>(
          q_ptr, k_ptr, kscale_ptr, w_ptr, ks_ptr, ke_ptr, out_ptr,
          M, N, pick_tiles(16, 64), stride_qm, stride_qh, stride_wm, stride_om, stream);
    } else if (v == 38) {
      launch_prefill_h32_1warp<8, 128, 1>(
          q_ptr, k_ptr, kscale_ptr, w_ptr, ks_ptr, ke_ptr, out_ptr,
          M, N, pick_tiles(8, 128), stride_qm, stride_qh, stride_wm, stride_om, stream);
    } else if (v == 28) {
      launch_prefill_h32_1warp<8, 64, 2>(
          q_ptr, k_ptr, kscale_ptr, w_ptr, ks_ptr, ke_ptr, out_ptr,
          M, N, pick_tiles(8, 64), stride_qm, stride_qh, stride_wm, stride_om, stream);
    } else if (v == 18) {
      launch_prefill_v53<32, 128, 8, 128, 1>(
          q_ptr, k_ptr, kscale_ptr, w_ptr, ks_ptr, ke_ptr, out_ptr,
          M, N, pick_tiles(8, 128), stride_qm, stride_qh, stride_wm, stride_om, stream);
    } else {
      launch_prefill_v53<32, 128, 4, 64, 2>(
          q_ptr, k_ptr, kscale_ptr, w_ptr, ks_ptr, ke_ptr, out_ptr,
          M, N, pick_tiles(4, 64), stride_qm, stride_qh, stride_wm, stride_om, stream);
    }
    return 0;
  }
  if (H == 64 && D == 128) {
    launch_prefill_v53<64, 128, 4, 64, 1>(
        q_ptr, k_ptr, kscale_ptr, w_ptr, ks_ptr, ke_ptr, out_ptr,
        M, N, pick_tiles(4, 64), stride_qm, stride_qh, stride_wm, stride_om, stream);
    return 0;
  }
  if (H == 16 && D == 128) {
    launch_prefill_v53<16, 128, 8, 64, 2>(
        q_ptr, k_ptr, kscale_ptr, w_ptr, ks_ptr, ke_ptr, out_ptr,
        M, N, pick_tiles(8, 64), stride_qm, stride_qh, stride_wm, stride_om, stream);
    return 0;
  }
  if (H == 32 && D == 64) {
    if (M >= 32) {
      launch_prefill_v53<32, 64, 8, 64, 1>(
          q_ptr, k_ptr, kscale_ptr, w_ptr, ks_ptr, ke_ptr, out_ptr,
          M, N, pick_tiles(8, 64), stride_qm, stride_qh, stride_wm, stride_om, stream);
    } else {
      launch_prefill_v53<32, 64, 4, 64, 2>(
          q_ptr, k_ptr, kscale_ptr, w_ptr, ks_ptr, ke_ptr, out_ptr,
          M, N, pick_tiles(4, 64), stride_qm, stride_qh, stride_wm, stride_om, stream);
    }
    return 0;
  }
  if (H == 16 && D == 64) {
    launch_prefill_v53<16, 64, 8, 64, 2>(
        q_ptr, k_ptr, kscale_ptr, w_ptr, ks_ptr, ke_ptr, out_ptr,
        M, N, pick_tiles(8, 64), stride_qm, stride_qh, stride_wm, stride_om, stream);
    return 0;
  }
  return -1;
}

}  // namespace ga100_turbo
