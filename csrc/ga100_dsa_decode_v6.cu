// SM80 / SM120 decode DSA indexer for flattened speculative rows (v6):
//
//   1. ga100_dsa_decode_logits_v6: paged FP8 MQA logits for rows [B, 1, 32, 128].
//      - A warp pins all 32 heads of its query row (the v5.3 prefill core: every ldmatrix.x4 of K
//        feeds 4 mma.m16n8k16, register-only 32-head reduction, coalesced float2 stores); with few
//        rows several warps share a row and split the page's four 16-key groups between them.
//      - All rows of a CTA share ONE load and ONE e4m3 -> bf16 dequant of each 64-key page
//        (stock flattened Triton and v5.2 flat pay it once per row).
//      - Split-K, strided and context-driven: CTA c takes pages c, c + G, c + 2G, ... below the
//        device-side context, so a launch frozen at the worst-case grid (decode runs inside FULL
//        CUDA graphs captured with max_seq_len = max_model_len) stays balanced at any context.
//      - Exact for mixed batches: a per-CTA check compares every live row's page id with the
//        leader's; any difference takes a per-page leader loop that loads each distinct page once.
//   2. ga100_dsa_decode_topk_v6: exact top-k of the materialized decode logits in three launches
//      (sample gate -> many-CTA survivor compaction -> per-row exact radix select).
//      - Deterministic: the selected SET is the exact top-k with ties at the k-th value going to the
//        lowest indices, and the indices are written in ascending order (bitmap + prefix popcount).
//      - A row whose survivors fall outside [k, capacity] is selected exactly from its full logits
//        row inside the same launch, so no host branch and no approximation exists on any path.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

#include <algorithm>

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

// XOR swizzle of 16-byte chunks inside a 256-byte bf16 key row (D = 128).
__device__ __forceinline__ int swizzle_bf16_d128(int row, int byte_off) {
  int c = (byte_off >> 4) ^ (row & 7);
  return row * 256 + (c << 4) + (byte_off & 15);
}

// Order-preserving FP32 -> uint32 (larger float -> larger key; -0.0 sorts just below +0.0).
__device__ __forceinline__ uint32_t f32_to_ord(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(u >> 31)) | 0x80000000u;
  return u ^ mask;
}

// ---------------------------------------------------------------------------
// Kernel 1: shared-page, one-warp-per-row paged FP8 MQA logits
// ---------------------------------------------------------------------------
// BM rows per CTA, WPR warps per row. A page holds 4 groups of 16 keys; a row's warps split them
// (WPR = 4: one group per warp, WPR = 2: two, WPR = 1: all four), so few rows get a short MMA
// chain per page and every CTA has 4 to 16 warps to dequantize the page.
// kRegPrefetch: the next page waits in registers while this page's MMAs run (hides the global
// load behind tensor work at the cost of 4 * 512 / threads registers per thread).
template <int BM, int WPR, int MIN_CTAS_PER_SM, bool kRegPrefetch>
__global__ void __launch_bounds__(BM * WPR * 32, MIN_CTAS_PER_SM)
dsa_decode_logits_v6_kernel(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ kv_ptr,
    const float* __restrict__ w_ptr,
    const int32_t* __restrict__ ctx_ptr,
    const int32_t* __restrict__ bt_ptr,
    float* __restrict__ out_ptr,
    int num_rows,
    int max_model_len,
    int n_tiles_cap,
    int num_pages,
    int skip_ctx,
    int64_t stride_qb,
    int64_t stride_qh,
    int64_t stride_wm,
    int64_t stride_ctx,
    int64_t stride_bt,
    int64_t page_bytes
) {
  constexpr int D = 128;
  constexpr int BN = 64;                       // keys per page
  constexpr int kNumThreads = BM * WPR * 32;
  constexpr int kNpsPerWarp = 4 / WPR;         // 16-key groups of a page per warp
  static_assert(WPR == 1 || WPR == 2 || WPR == 4, "WPR must be 1, 2 or 4");
  constexpr int kPageU8Bytes = BN * D;         // 8192
  constexpr int kPageBf16Bytes = BN * D * 2;   // 16384
  constexpr int kChunks16 = kPageU8Bytes / 16; // 512
  constexpr int kLoads = kChunks16 / kNumThreads;
  static_assert(kLoads * kNumThreads == kChunks16, "threads per CTA must divide 512");

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int r_local = warp_id / WPR;                    // this warp's row inside the CTA
  const int np0 = (warp_id % WPR) * kNpsPerWarp;        // its first 16-key group of every page

  // Shared per-CTA state. Scalars that are only needed between pages live here, not in
  // registers: the MMA loop keeps 64 Q registers and 16 accumulators alive.
  __shared__ int32_t sh_ctx[BM];
  __shared__ int32_t sh_blk[BM];
  __shared__ int32_t sh_meta[3];  // n_tiles, leader, all live rows share the leader's pages
  __shared__ __align__(16) uint8_t sh_k[2][kPageBf16Bytes];
  __shared__ __align__(16) float sh_scale[2][BN];

  // The launch is sized for the longest context the graph may ever see, so most CTAs have no page
  // at short contexts: let them leave before any barrier, on a context maximum each thread reads
  // for itself (BM cached loads).
  {
    int32_t mx = 0;
#pragma unroll
    for (int i = 0; i < BM; ++i) {
      const int rr = static_cast<int>(blockIdx.y) * BM + i;
      int32_t c = (rr < num_rows) ? ctx_ptr[static_cast<int64_t>(rr) * stride_ctx] : 0;
      if (c > max_model_len) c = max_model_len;
      if (c <= skip_ctx) c = 0;
      if (c > mx) mx = c;
    }
    int32_t nt = (mx + BN - 1) / BN;
    if (nt > n_tiles_cap) nt = n_tiles_cap;
    if (static_cast<int>(blockIdx.x) >= nt) return;
  }
  if (tid < BM) {
    const int rr = static_cast<int>(blockIdx.y) * BM + tid;
    int32_t c = (rr < num_rows) ? ctx_ptr[static_cast<int64_t>(rr) * stride_ctx] : 0;
    if (c < 0) c = 0;
    if (c > max_model_len) c = max_model_len;
    // A row whose every key is selected anyway (context <= skip_ctx) needs no logits.
    if (c <= skip_ctx) c = 0;
    sh_ctx[tid] = c;
  }
  __syncthreads();
  if (tid == 0) {
    int32_t mx = 0;
    int32_t lead = 0;
#pragma unroll
    for (int i = 0; i < BM; ++i) {
      if (sh_ctx[i] > mx) {
        mx = sh_ctx[i];
        lead = i;
      }
    }
    int32_t nt = (mx + BN - 1) / BN;
    if (nt > n_tiles_cap) nt = n_tiles_cap;
    sh_meta[0] = nt;
    sh_meta[1] = lead;
    sh_meta[2] = 1;
  }
  __syncthreads();

  if (static_cast<int>(blockIdx.x) >= sh_meta[0]) return;

  // Does every live row of this CTA use the leader's page on every page this CTA owns?
  {
    const int n_tiles = sh_meta[0];
    const int leader = sh_meta[1];
    const int row_base = static_cast<int>(blockIdx.y) * BM;
    const int step = static_cast<int>(gridDim.x);
    const int32_t* bt_lead = bt_ptr + static_cast<int64_t>(row_base + leader) * stride_bt;
    bool same = true;
    for (int t = static_cast<int>(blockIdx.x) + tid * step; t < n_tiles; t += kNumThreads * step) {
      const int32_t ref = bt_lead[t];
      const int32_t k0 = t * BN;
#pragma unroll
      for (int i = 0; i < BM; ++i) {
        if (i != leader && k0 < sh_ctx[i]) {
          if (bt_ptr[static_cast<int64_t>(row_base + i) * stride_bt + t] != ref) same = false;
        }
      }
    }
    if (!same) sh_meta[2] = 0;
  }
  __syncthreads();

  // Pin all 32 heads of this query row (2 m16 tiles x 8 k16 steps = 64 regs) + 4 weights.
  uint32_t q0_frag[8][4];
  uint32_t q1_frag[8][4];
  float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
  {
    const int r_idx = static_cast<int>(blockIdx.y) * BM + r_local;
    const int group_id = lane >> 2;   // 0..7
    const int tid_in_grp = lane & 3;  // 0..3
    if (r_idx < num_rows) {
      const uint8_t* q_row_base = q_ptr + static_cast<int64_t>(r_idx) * stride_qb;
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
      const float* wr = w_ptr + static_cast<int64_t>(r_idx) * stride_wm;
      w0 = wr[0  + group_id] * kTwo60;
      w1 = wr[8  + group_id] * kTwo60;
      w2 = wr[16 + group_id] * kTwo60;
      w3 = wr[24 + group_id] * kTwo60;
    } else {
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          q0_frag[ks][j] = 0u;
          q1_frag[ks][j] = 0u;
        }
      }
    }
  }

  // The cache geometry only guarantees 4-byte alignment of a page; 128-bit loads need 16.
  auto load_page = [&](int32_t blk, uint4 reg_k[kLoads], float2& reg_s) {
    int32_t b = blk;
    if (b < 0) b = 0;
    if (b >= num_pages) b = num_pages - 1;
    const uint8_t* base = kv_ptr + static_cast<int64_t>(b) * page_bytes;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(kv_ptr) | static_cast<uintptr_t>(page_bytes)) & 15u) == 0u;
    if (aligned16) {
#pragma unroll
      for (int i = 0; i < kLoads; ++i) {
        reg_k[i] = *reinterpret_cast<const uint4*>(base + (tid + i * kNumThreads) * 16);
      }
    } else {
#pragma unroll
      for (int i = 0; i < kLoads; ++i) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(base + (tid + i * kNumThreads) * 16);
        reg_k[i] = make_uint4(p[0], p[1], p[2], p[3]);
      }
    }
    if (tid < BN / 2) {
      const float* sp = reinterpret_cast<const float*>(base + kPageU8Bytes) + tid * 2;
      reg_s = make_float2(sp[0], sp[1]);
    }
  };

  auto store_page = [&](int buf, const uint4 reg_k[kLoads], float2 reg_s) {
    uint8_t* dst_buf = sh_k[buf];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const uint4 raw = reg_k[i];
      const int byte_linear = (tid + i * kNumThreads) * 16;
      const int k_row = byte_linear >> 7;
      const int k_col_u8 = byte_linear & 127;
      const int bf16_off0 = k_col_u8 * 2;
      const int bf16_off1 = bf16_off0 + 16;

      uint4 bf_lo;
      bf_lo.x = e4m3x2_lo_to_bf16x2_raw(raw.x);
      bf_lo.y = e4m3x2_hi_to_bf16x2_raw(raw.x);
      bf_lo.z = e4m3x2_lo_to_bf16x2_raw(raw.y);
      bf_lo.w = e4m3x2_hi_to_bf16x2_raw(raw.y);
      *reinterpret_cast<uint4*>(dst_buf + swizzle_bf16_d128(k_row, bf16_off0)) = bf_lo;

      uint4 bf_hi;
      bf_hi.x = e4m3x2_lo_to_bf16x2_raw(raw.z);
      bf_hi.y = e4m3x2_hi_to_bf16x2_raw(raw.z);
      bf_hi.z = e4m3x2_lo_to_bf16x2_raw(raw.w);
      bf_hi.w = e4m3x2_hi_to_bf16x2_raw(raw.w);
      *reinterpret_cast<uint4*>(dst_buf + swizzle_bf16_d128(k_row, bf16_off1)) = bf_hi;
    }
    if (tid < BN / 2) {
      sh_scale[buf][tid * 2 + 0] = reg_s.x;
      sh_scale[buf][tid * 2 + 1] = reg_s.y;
    }
  };

  // Logits of this warp's row for its 16-key groups of page `tile_idx` (bf16 page in sh_k[k_buf]).
  auto compute_and_store = [&](int tile_idx, int k_buf) {
    // ldmatrix addresses: lane (row r = lane & 7, matrix m = lane >> 3) reads the 16-byte chunk
    // (4 * kp + m) ^ r of key row (16 * np + 8 * half + r). With x = m ^ r the chunk is
    // x, x ^ 4, 8 + x, 8 + (x ^ 4) for kp = 0..3: two lane-dependent bases, the rest constants.
    const uint32_t k_smem = static_cast<uint32_t>(__cvta_generic_to_shared(sh_k[k_buf]));
    const uint32_t lrow = static_cast<uint32_t>(lane & 7);
    const uint32_t x = static_cast<uint32_t>(lane >> 3) ^ lrow;
    const uint32_t a_even = k_smem + lrow * 256u + (x << 4);
    const uint32_t a_odd = k_smem + lrow * 256u + ((x ^ 4u) << 4);
    const int group_id = lane >> 2;

    float my_e = 0.0f;
    float my_o = 0.0f;
#pragma unroll
    for (int g = 0; g < kNpsPerWarp; ++g) {
      const int np = np0 + g;
      // 2 n8 tiles (16 keys) x 2 m16 tiles (32 heads) = 4 independent FP32 accumulators.
      float c00[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float c01[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float c10[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float c11[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
      for (int kp = 0; kp < 4; ++kp) {
        const uint32_t a0 = ((kp & 1) ? a_odd : a_even) + static_cast<uint32_t>((np * 16) * 256 + (kp >> 1) * 128);
        const uint32_t a1 = a0 + 8u * 256u;
        const int ks0 = kp * 2;
        const int ks1 = ks0 + 1;

        uint32_t b0, b1, b2, b3;
        ldmatrix_x4(b0, b1, b2, b3, a0);
        mma_m16n8k16_bf16_f32(c00[0], c00[1], c00[2], c00[3], q0_frag[ks0][0], q0_frag[ks0][1], q0_frag[ks0][2], q0_frag[ks0][3], b0, b1);
        mma_m16n8k16_bf16_f32(c10[0], c10[1], c10[2], c10[3], q1_frag[ks0][0], q1_frag[ks0][1], q1_frag[ks0][2], q1_frag[ks0][3], b0, b1);
        mma_m16n8k16_bf16_f32(c00[0], c00[1], c00[2], c00[3], q0_frag[ks1][0], q0_frag[ks1][1], q0_frag[ks1][2], q0_frag[ks1][3], b2, b3);
        mma_m16n8k16_bf16_f32(c10[0], c10[1], c10[2], c10[3], q1_frag[ks1][0], q1_frag[ks1][1], q1_frag[ks1][2], q1_frag[ks1][3], b2, b3);

        ldmatrix_x4(b0, b1, b2, b3, a1);
        mma_m16n8k16_bf16_f32(c01[0], c01[1], c01[2], c01[3], q0_frag[ks0][0], q0_frag[ks0][1], q0_frag[ks0][2], q0_frag[ks0][3], b0, b1);
        mma_m16n8k16_bf16_f32(c11[0], c11[1], c11[2], c11[3], q1_frag[ks0][0], q1_frag[ks0][1], q1_frag[ks0][2], q1_frag[ks0][3], b0, b1);
        mma_m16n8k16_bf16_f32(c01[0], c01[1], c01[2], c01[3], q0_frag[ks1][0], q0_frag[ks1][1], q0_frag[ks1][2], q0_frag[ks1][3], b2, b3);
        mma_m16n8k16_bf16_f32(c11[0], c11[1], c11[2], c11[3], q1_frag[ks1][0], q1_frag[ks1][1], q1_frag[ks1][2], q1_frag[ks1][3], b2, b3);
      }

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

    // Coalesced store straight from warp registers: lane l owns keys 2l, 2l + 1 of the page, and
    // this warp computed the groups [np0, np0 + kNpsPerWarp), i.e. lanes 8 np0 .. 8 (np0 + n) - 1.
    if ((lane >> 3) < np0 || (lane >> 3) >= np0 + kNpsPerWarp) return;
    const int r_idx = static_cast<int>(blockIdx.y) * BM + r_local;
    const int32_t my_ctx = sh_ctx[r_local];
    float* out_row = out_ptr + static_cast<int64_t>(r_idx) * max_model_len;
    const int loc_c = lane * 2;
    const int gc0 = tile_idx * BN + loc_c;
    const int gc1 = gc0 + 1;
    const float sc0 = sh_scale[k_buf][loc_c + 0];
    const float sc1 = sh_scale[k_buf][loc_c + 1];
    if (gc1 < max_model_len) {
      const float v0 = (gc0 < my_ctx) ? (my_e * sc0) : -INFINITY;
      const float v1 = (gc1 < my_ctx) ? (my_o * sc1) : -INFINITY;
      if ((reinterpret_cast<uintptr_t>(out_row + gc0) & 7u) == 0u) {
        *reinterpret_cast<float2*>(out_row + gc0) = make_float2(v0, v1);
      } else {
        out_row[gc0] = v0;
        out_row[gc1] = v1;
      }
    } else if (gc0 < max_model_len) {
      out_row[gc0] = (gc0 < my_ctx) ? (my_e * sc0) : -INFINITY;
    }
  };

  uint4 reg_k[kLoads];
  float2 reg_s = make_float2(0.0f, 0.0f);
  const bool all_same = (sh_meta[2] != 0);
  const int step = static_cast<int>(gridDim.x);
  int buf = 0;

  if (all_same) {
    const int32_t* bt_lead =
        bt_ptr + static_cast<int64_t>(static_cast<int>(blockIdx.y) * BM + sh_meta[1]) * stride_bt;
    load_page(bt_lead[blockIdx.x], reg_k, reg_s);
    store_page(0, reg_k, reg_s);
    __syncthreads();
  }
  for (int t = static_cast<int>(blockIdx.x); t < sh_meta[0]; t += step) {
    // One pass per distinct physical page of this logical page: exactly one when every live
    // row shares the leader's table (one request), else one per distinct page id.
    int num_leads = 1;
    if (!all_same) {
      // Leaders skipped at the end of the previous page run no barrier, so threads arrive here at
      // different times: nobody may rewrite sh_blk while another thread still reads it to decide
      // which leaders to skip (a disagreement would desynchronize the barriers below).
      __syncthreads();
      if (tid < BM) {
        const int rr = static_cast<int>(blockIdx.y) * BM + tid;
        sh_blk[tid] = (t * BN < sh_ctx[tid])
            ? bt_ptr[static_cast<int64_t>(rr) * stride_bt + t]
            : -1;
      }
      __syncthreads();
      num_leads = BM;
    }
    for (int lead = 0; lead < num_leads; ++lead) {
      bool mine;
      bool has_next = false;
      if (all_same) {
        // Fast path: next page prefetched while this one computes, a single barrier per page.
        const int nt = t + step;
        has_next = (nt < sh_meta[0]);
        if (has_next) {
          const int32_t* bt_lead =
              bt_ptr + static_cast<int64_t>(static_cast<int>(blockIdx.y) * BM + sh_meta[1]) * stride_bt;
          load_page(bt_lead[nt], reg_k, reg_s);
          if constexpr (!kRegPrefetch) store_page(buf ^ 1, reg_k, reg_s);
        }
        mine = (t * BN < sh_ctx[r_local]);
      } else {
        const int32_t blk = sh_blk[lead];
        bool skip = (blk < 0);
        for (int prev = 0; prev < lead; ++prev) {
          if (sh_blk[prev] == blk) skip = true;
        }
        if (skip) continue;
        load_page(blk, reg_k, reg_s);
        store_page(buf, reg_k, reg_s);
        __syncthreads();
        mine = (sh_blk[r_local] == blk);
      }
      if (mine) compute_and_store(t, buf);
      if (all_same) {
        if constexpr (kRegPrefetch) {
          if (has_next) store_page(buf ^ 1, reg_k, reg_s);
        }
        __syncthreads();
        buf ^= 1;
      } else {
        __syncthreads();
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernels 2-4: exact, deterministic decode top-k of materialized logits
// ---------------------------------------------------------------------------
// Threads per gate / selection CTA: 1024 (one CTA per SM, lowest latency per row) for the few rows
// of a decode step, 256 (four CTAs per SM) when a call has more rows than the device has SMs
// (prefill sub-calls). Both sizes run the same code: T / 32 warps, 2048 / T bins per thread.
constexpr int kTopkBins = 2048;
constexpr int kTopkCap = 8192;         // survivor slots per row (and the direct-row bound)
constexpr int kTopkMaxSamples = 8192;  // gate sample size bound (keys cached in shared memory)
constexpr int kTopkMinStride = 16;     // gate sample: every 16th logit up to 131,072 keys

struct TopkScan {
  uint32_t hist[kTopkBins];
  uint32_t wsum[32];
  uint32_t sel[2];  // selected bin, rank inside it
};

__device__ __forceinline__ uint32_t warp_inclusive_scan(uint32_t v, int lane) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t n = __shfl_up_sync(0xffffffffu, v, d);
    if (lane >= d) v += n;
  }
  return v;
}

// Elements counted by the threads before mine in block order (lower warps, then lower lanes of my
// warp), given my own count. Every thread of the T-thread block must call it; one barrier inside.
template <int T>
__device__ __forceinline__ uint32_t block_exclusive_scan(TopkScan& s, uint32_t loc) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const uint32_t incl = warp_inclusive_scan(loc, lane);
  if (lane == 31) s.wsum[warp] = incl;
  __syncthreads();
  const uint32_t w = (lane < T / 32) ? s.wsum[lane] : 0u;
  const uint32_t winc = warp_inclusive_scan(w, lane);
  const uint32_t before_warp = __shfl_sync(0xffffffffu, winc - w, warp);
  return before_warp + incl - loc;
}

// Largest bin b whose suffix count (elements in bins >= b) reaches `target` (1-based rank from
// the top). Writes (bin, rank inside the bin) to s.sel. Every thread of the T-thread block must
// call it. If fewer than `target` elements were counted, s.sel keeps what the caller preset.
template <int T>
__device__ __forceinline__ void block_select_bin(TopkScan& s, uint32_t target) {
  constexpr int kPer = kTopkBins / T;  // bins per thread, highest bins on the lowest threads
  const int tid = static_cast<int>(threadIdx.x);
  const int hi = kTopkBins - 1 - kPer * tid;
  uint32_t c[kPer];
  uint32_t loc = 0u;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    c[j] = s.hist[hi - j];
    loc += c[j];
  }
  uint32_t before = block_exclusive_scan<T>(s, loc);  // elements in bins above mine
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    if (before < target && before + c[j] >= target) {
      s.sel[0] = static_cast<uint32_t>(hi - j);
      s.sel[1] = target - before;
    }
    before += c[j];
  }
  __syncthreads();
}

template <int T>
__device__ __forceinline__ void block_clear_hist(TopkScan& s) {
  const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
  for (int j = 0; j < kTopkBins / T; ++j) s.hist[tid + j * T] = 0u;
}

// A row selects over logits[row, start:end): start is 0 for decode rows, the row's first visible
// key for prefill rows. Indices are relative to start.
__device__ __forceinline__ int row_start(const int32_t* starts_ptr, int row, int max_len) {
  int s = (starts_ptr != nullptr) ? starts_ptr[row] : 0;
  if (s < 0) s = 0;
  if (s > max_len) s = max_len;
  return s;
}

__device__ __forceinline__ int row_length(const int32_t* ends_ptr, int row, int start, int max_len) {
  int e = ends_ptr[row];
  if (e > max_len) e = max_len;
  return (e > start) ? (e - start) : 0;
}

// Gate: per long row, a threshold key that about 1.5 k (2.25 k for sparse samples) logits pass.
// The sample is every stride-th logit, at most kTopkMaxSamples of them; its keys stay in shared
// memory for the second histogram pass. The gate only has to be roughly right: the selection
// kernel takes the exact path over the full row whenever the survivors fall outside [k, capacity].
// Dynamic shared memory: one uint32 per sample (see topk_gate_sample_bytes).
template <int T, int MIN_CTAS_PER_SM>
__global__ void __launch_bounds__(T, MIN_CTAS_PER_SM)
dsa_decode_topk_gate_kernel(
    const float* __restrict__ logits_ptr,
    const int32_t* __restrict__ starts_ptr,
    const int32_t* __restrict__ ends_ptr,
    uint32_t* __restrict__ tau_ptr,
    int32_t* __restrict__ count_ptr,
    int64_t stride0,
    int max_len,
    int topk
) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int start = row_start(starts_ptr, row, max_len);
  const int n = row_length(ends_ptr, row, start, max_len);
  if (tid == 0) count_ptr[row] = 0;
  if (n <= kTopkCap) {
    if (tid == 0) tau_ptr[row] = 0u;
    return;
  }
  __shared__ TopkScan s;
  extern __shared__ uint32_t sh_keys[];
  const float* lrow = logits_ptr + static_cast<int64_t>(row) * stride0 + start;
  int stride = (n + kTopkMaxSamples - 1) / kTopkMaxSamples;
  if (stride < kTopkMinStride) stride = kTopkMinStride;
  const int num_samples = n / stride;   // 512 .. 8192
  const int64_t want = (stride == kTopkMinStride)
      ? (static_cast<int64_t>(topk) + (topk >> 1))
      : (2 * static_cast<int64_t>(topk) + (topk >> 2));
  uint32_t target = static_cast<uint32_t>((want * num_samples + n - 1) / n);
  if (target < 1u) target = 1u;
  if (target > static_cast<uint32_t>(num_samples)) target = static_cast<uint32_t>(num_samples);

  // Pass 1: top 11 key bits.
  block_clear_hist<T>(s);
  if (tid == 0) {
    s.sel[0] = 0u;
    s.sel[1] = target;
  }
  __syncthreads();
  for (int i = tid; i < num_samples; i += T) {
    const uint32_t o = f32_to_ord(lrow[i * stride + (stride >> 1)]);
    sh_keys[i] = o;
    atomicAdd(&s.hist[o >> 21], 1u);
  }
  __syncthreads();
  block_select_bin<T>(s, target);
  const uint32_t b1 = s.sel[0];
  const uint32_t rem = s.sel[1];
  __syncthreads();

  // Pass 2: next 11 bits inside the selected bin; the threshold is that sub-bin's lower edge.
  block_clear_hist<T>(s);
  if (tid == 0) {
    s.sel[0] = 0u;
    s.sel[1] = rem;
  }
  __syncthreads();
  for (int i = tid; i < num_samples; i += T) {
    const uint32_t o = sh_keys[i];
    if ((o >> 21) == b1) atomicAdd(&s.hist[(o >> 10) & 0x7FFu], 1u);
  }
  __syncthreads();
  block_select_bin<T>(s, rem);
  if (tid == 0) tau_ptr[row] = (b1 << 21) | (s.sel[0] << 10);
}

// Dynamic shared memory of the gate for rows of up to max_len keys.
inline size_t topk_gate_sample_bytes(int max_len) {
  const int samples = std::min(kTopkMaxSamples, max_len / kTopkMinStride + 1);
  return static_cast<size_t>(samples) * sizeof(uint32_t);
}

// Compaction: many CTAs per row append (key, index) of every logit at or above the row's gate.
__global__ void __launch_bounds__(256, 2)
dsa_decode_topk_compact_kernel(
    const float* __restrict__ logits_ptr,
    const int32_t* __restrict__ starts_ptr,
    const int32_t* __restrict__ ends_ptr,
    const uint32_t* __restrict__ tau_ptr,
    int32_t* __restrict__ count_ptr,
    uint32_t* __restrict__ cand_key_ptr,
    int32_t* __restrict__ cand_idx_ptr,
    int64_t stride0,
    int max_len
) {
  constexpr int kThreads = 256;
  const int row = static_cast<int>(blockIdx.y);
  const int chunk = static_cast<int>(blockIdx.x);
  const int chunks = static_cast<int>(gridDim.x);
  const int row_first = row_start(starts_ptr, row, max_len);
  const int n = row_length(ends_ptr, row, row_first, max_len);
  if (n <= kTopkCap) return;

  const int len = (((n + chunks - 1) / chunks) + 3) & ~3;
  const int start = chunk * len;
  if (start >= n) return;
  const int end = min(start + len, n);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp_first = tid - lane;
  const float* lrow = logits_ptr + static_cast<int64_t>(row) * stride0 + row_first;
  const uint32_t tau = tau_ptr[row];
  uint32_t* ckey = cand_key_ptr + static_cast<int64_t>(row) * kTopkCap;
  int32_t* cidx = cand_idx_ptr + static_cast<int64_t>(row) * kTopkCap;
  // 128-bit loads need a 16-byte aligned row start and room for the last vector.
  const bool vec = ((reinterpret_cast<uintptr_t>(lrow) & 15u) == 0u) && (((max_len - row_first) & 3) == 0);

  for (int base = start + warp_first * 4; base < end; base += kThreads * 4) {
    const int i = base + lane * 4;
    uint32_t o[4] = {0u, 0u, 0u, 0u};
    uint32_t flags = 0u;
    if (i < end) {
      float v[4];
      if (vec) {
        const float4 f = *reinterpret_cast<const float4*>(lrow + i);
        v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = (i + j < end) ? lrow[i + j] : 0.0f;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        o[j] = f32_to_ord(v[j]);
        if (i + j < end && o[j] >= tau) flags |= (1u << j);
      }
    }
    const uint32_t cnt = static_cast<uint32_t>(__popc(flags));
    const uint32_t incl = warp_inclusive_scan(cnt, lane);
    const uint32_t total = __shfl_sync(0xffffffffu, incl, 31);
    if (total == 0u) continue;
    int32_t slot0 = 0;
    if (lane == 0) slot0 = atomicAdd(&count_ptr[row], static_cast<int32_t>(total));
    slot0 = __shfl_sync(0xffffffffu, slot0, 0);
    int32_t pos = slot0 + static_cast<int32_t>(incl - cnt);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (flags & (1u << j)) {
        if (pos < kTopkCap) {
          ckey[pos] = o[j];
          cidx[pos] = i + j;
        }
        ++pos;
      }
    }
  }
}

// Selection: exact top-k of one row, ties at the k-th key to the lowest indices, ascending output.
template <int T, int MIN_CTAS_PER_SM>
__global__ void __launch_bounds__(T, MIN_CTAS_PER_SM)
dsa_decode_topk_select_kernel(
    const float* __restrict__ logits_ptr,
    const int32_t* __restrict__ starts_ptr,
    const int32_t* __restrict__ ends_ptr,
    const int32_t* __restrict__ count_ptr,
    const uint32_t* __restrict__ cand_key_ptr,
    const int32_t* __restrict__ cand_idx_ptr,
    uint32_t* __restrict__ bitmap_ptr,
    int32_t* __restrict__ out_ptr,
    int64_t stride0,
    int max_len,
    int bitmap_words,
    int smem_bitmap,
    int topk
) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int start = row_start(starts_ptr, row, max_len);
  const int n = row_length(ends_ptr, row, start, max_len);
  int32_t* out_row = out_ptr + static_cast<int64_t>(row) * topk;

  if (n <= topk) {
    for (int i = tid; i < topk; i += T) out_row[i] = (i < n) ? i : -1;
    return;
  }

  __shared__ TopkScan s;
  const float* lrow = logits_ptr + static_cast<int64_t>(row) * stride0 + start;
  const uint32_t* ckey = cand_key_ptr + static_cast<int64_t>(row) * kTopkCap;
  const int32_t* cidx = cand_idx_ptr + static_cast<int64_t>(row) * kTopkCap;
  // Selection bitmap (one bit per key of the row): shared memory when the launch reserved it,
  // else this row's slice of the global workspace.
  extern __shared__ uint32_t dyn_bitmap[];
  uint32_t* bm = smem_bitmap ? dyn_bitmap : (bitmap_ptr + static_cast<int64_t>(row) * bitmap_words);

  // Element source: the gated survivors, or the full row when it is short or the gate missed.
  const int cand = count_ptr[row];
  const bool direct = (n <= kTopkCap) || (cand < topk) || (cand > kTopkCap);
  const int num = direct ? n : cand;
  auto elem_key = [&](int i) -> uint32_t { return direct ? f32_to_ord(lrow[i]) : ckey[i]; };
  auto elem_idx = [&](int i) -> int32_t { return direct ? i : cidx[i]; };

  // Radix select of the k-th largest key: digits [31:21], [20:10], [9:0].
  uint32_t prefix = 0u;
  uint32_t pmask = 0u;
  uint32_t rem = static_cast<uint32_t>(topk);
  uint32_t ties = 0u;
#pragma unroll 1
  for (int pass = 0; pass < 3; ++pass) {
    const int shift = (pass == 0) ? 21 : (pass == 1 ? 10 : 0);
    const uint32_t dmask = (pass == 2) ? 0x3FFu : 0x7FFu;
    block_clear_hist<T>(s);
    if (tid == 0) {
      s.sel[0] = 0u;
      s.sel[1] = rem;
    }
    __syncthreads();
    for (int i = tid; i < num; i += T) {
      const uint32_t o = elem_key(i);
      if ((o & pmask) == prefix) atomicAdd(&s.hist[(o >> shift) & dmask], 1u);
    }
    __syncthreads();
    block_select_bin<T>(s, rem);
    const uint32_t bin = s.sel[0];
    rem = s.sel[1];
    ties = s.hist[bin];
    __syncthreads();
    prefix |= (bin << shift);
    pmask |= (dmask << shift);
  }
  const uint32_t kth = prefix;  // exact key of the k-th largest logit
  // `rem` of the `ties` elements equal to kth are selected: the ones with the lowest indices.
  int32_t idx_cut = INT_MAX;
  if (ties > rem) {
    // Smallest-index select among the ties: digits [19:9] and [8:0] of the index, inverted so the
    // top-rank scan finds the smallest.
    block_clear_hist<T>(s);
    if (tid == 0) {
      s.sel[0] = 0u;
      s.sel[1] = rem;
    }
    __syncthreads();
    for (int i = tid; i < num; i += T) {
      if (elem_key(i) == kth) {
        const uint32_t hi = static_cast<uint32_t>(elem_idx(i)) >> 9;
        atomicAdd(&s.hist[(kTopkBins - 1) - (hi & 0x7FFu)], 1u);
      }
    }
    __syncthreads();
    block_select_bin<T>(s, rem);
    const uint32_t hi_sel = (kTopkBins - 1) - s.sel[0];
    const uint32_t rem2 = s.sel[1];
    __syncthreads();
    block_clear_hist<T>(s);
    if (tid == 0) {
      s.sel[0] = 0u;
      s.sel[1] = rem2;
    }
    __syncthreads();
    for (int i = tid; i < num; i += T) {
      if (elem_key(i) == kth) {
        const uint32_t ix = static_cast<uint32_t>(elem_idx(i));
        if ((ix >> 9) == hi_sel) atomicAdd(&s.hist[(kTopkBins - 1) - (ix & 0x1FFu)], 1u);
      }
    }
    __syncthreads();
    block_select_bin<T>(s, rem2);
    const uint32_t lo_sel = (kTopkBins - 1) - s.sel[0];
    __syncthreads();
    idx_cut = static_cast<int32_t>((hi_sel << 9) | lo_sel);
  }

  // Mark the selected indices, then write them in ascending order.
  const int words = (n + 31) >> 5;
  for (int w = tid; w < words; w += T) bm[w] = 0u;
  __syncthreads();
  for (int i = tid; i < num; i += T) {
    const uint32_t o = elem_key(i);
    const int32_t ix = elem_idx(i);
    if (o > kth || (o == kth && ix <= idx_cut)) {
      atomicOr(&bm[ix >> 5], 1u << (ix & 31));
    }
  }
  __syncthreads();
  const int per = (words + T - 1) / T;
  const int w_begin = tid * per;
  uint32_t loc = 0u;
  for (int j = 0; j < per; ++j) {
    const int w = w_begin + j;
    if (w < words) loc += static_cast<uint32_t>(__popc(bm[w]));
  }
  int32_t pos = static_cast<int32_t>(block_exclusive_scan<T>(s, loc));
  for (int j = 0; j < per; ++j) {
    const int w = w_begin + j;
    if (w >= words) break;
    uint32_t m = bm[w];
    while (m != 0u) {
      const int bit = __ffs(static_cast<int>(m)) - 1;
      m &= (m - 1u);
      if (pos < topk) out_row[pos] = (w << 5) | bit;
      ++pos;
    }
  }
}

template <int BM, int WPR, int MIN_CTAS_PER_SM, bool kRegPrefetch>
int launch_decode_logits(
    const void* q_u8, const void* kv_u8, const void* weights_f32,
    const void* ctx_i32, const void* bt_i32, void* out_f32,
    int num_rows, int max_model_len, int n_tiles_cap, int num_pages, int skip_ctx,
    int64_t stride_qb, int64_t stride_qh, int64_t stride_wm,
    int64_t stride_ctx, int64_t stride_bt, int64_t page_bytes,
    int num_sms, int ctas_n_override, cudaStream_t stream
) {
  static bool s_carveout_set = false;
  if (!s_carveout_set) {
    cudaFuncSetAttribute(
        dsa_decode_logits_v6_kernel<BM, WPR, MIN_CTAS_PER_SM, kRegPrefetch>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    s_carveout_set = true;
  }
  const int row_chunks = (num_rows + BM - 1) / BM;
  const int sms = num_sms > 0 ? num_sms : 108;
  int ctas_n = (sms * MIN_CTAS_PER_SM) / std::max(1, row_chunks);
  if (ctas_n_override > 0) ctas_n = ctas_n_override;
  ctas_n = std::max(1, std::min(n_tiles_cap, ctas_n));
  dim3 grid(ctas_n, row_chunks, 1);
  dsa_decode_logits_v6_kernel<BM, WPR, MIN_CTAS_PER_SM, kRegPrefetch><<<grid, BM * WPR * 32, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(q_u8),
      reinterpret_cast<const uint8_t*>(kv_u8),
      reinterpret_cast<const float*>(weights_f32),
      reinterpret_cast<const int32_t*>(ctx_i32),
      reinterpret_cast<const int32_t*>(bt_i32),
      reinterpret_cast<float*>(out_f32),
      num_rows, max_model_len, n_tiles_cap, num_pages, skip_ctx,
      stride_qb, stride_qh, stride_wm, stride_ctx, stride_bt, page_bytes);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace

// Logits of flattened decode rows. q: [rows, 32, 128] e4m3 bytes through strides; kv: paged cache
// base, page p at kv + p * page_bytes (64 x 128 value bytes, then 64 fp32 scales); weights:
// [rows, 32] fp32; ctx: [rows] int32 context lengths; bt: [rows, >= n_tiles_cap] int32 page ids;
// out: [rows, max_model_len] fp32. Writes [0, 64 * ceil(ctx / 64)) of each row (-inf at and past
// ctx), like the stock paged kernel. Rows with ctx <= skip_ctx are left untouched: pass the top-k
// size when the caller selects every key of such rows anyway (0 computes every row).
// Returns 0, or a negative code for an unsupported shape.
extern "C" int ga100_dsa_decode_logits_v6(
    const void* q_u8,
    const void* kv_u8,
    const void* weights_f32,
    const void* ctx_i32,
    const void* bt_i32,
    void* out_f32,
    int num_rows,
    int H,
    int D,
    int block_size,
    int max_model_len,
    int n_tiles_cap,
    int num_pages,
    int skip_ctx,
    int64_t stride_qb,
    int64_t stride_qh,
    int64_t stride_wm,
    int64_t stride_ctx,
    int64_t stride_bt,
    int64_t page_bytes,
    int num_sms,
    int ctas_n_override,
    int variant,
    cudaStream_t stream
) {
  if (num_rows <= 0 || n_tiles_cap <= 0 || num_pages <= 0) return 0;
  if (H != 32 || D != 128 || block_size != 64) return -1;
#define GA100_DECODE_V6(BM, WPR, CPS, PF) \
  return launch_decode_logits<BM, WPR, CPS, PF>( \
      q_u8, kv_u8, weights_f32, ctx_i32, bt_i32, out_f32, num_rows, max_model_len, n_tiles_cap, \
      num_pages, skip_ctx, stride_qb, stride_qh, stride_wm, stride_ctx, stride_bt, page_bytes, \
      num_sms, ctas_n_override, stream)
  // variant 0 (auto): a row's warps split the page (4 warps per row up to 4 rows, 2 up to 8 rows),
  //   CTAs of 128 / 256 / 512 threads for 1 / 2 / 3+ rows.
  // variant 1: as auto with the register prefetch flipped on the 1- and 2-row CTAs.
  // variant 2: 512-thread CTAs (one per SM) for every row count.
  // variant 3: two warps per row up to 4 rows (128- and 256-thread CTAs, four and two per SM).
  // variant 10 / 11: one warp per row (4, 8 or 16 rows per CTA), prefetch on / off.
  if (variant == 10 || variant == 11) {
    const bool pf = (variant == 10);
    if (num_rows <= 4) { if (pf) GA100_DECODE_V6(4, 1, 4, true); GA100_DECODE_V6(4, 1, 4, false); }
    if (num_rows <= 8) { if (pf) GA100_DECODE_V6(8, 1, 2, true); GA100_DECODE_V6(8, 1, 2, false); }
    if (pf) GA100_DECODE_V6(16, 1, 1, true);
    GA100_DECODE_V6(16, 1, 1, false);
  }
  if (variant == 3) {
    if (num_rows <= 2) GA100_DECODE_V6(2, 2, 4, true);
    if (num_rows <= 4) GA100_DECODE_V6(4, 2, 2, true);
    if (num_rows <= 8) GA100_DECODE_V6(8, 1, 2, true);
    GA100_DECODE_V6(16, 1, 1, true);
  }
  if (variant != 2) {
    if (num_rows == 1) { if (variant == 1) GA100_DECODE_V6(1, 4, 4, true); GA100_DECODE_V6(1, 4, 4, false); }
    if (num_rows == 2) { if (variant == 1) GA100_DECODE_V6(2, 4, 2, true); GA100_DECODE_V6(2, 4, 2, false); }
  }
  if (num_rows <= 4) GA100_DECODE_V6(4, 4, 1, true);
  if (num_rows <= 8) GA100_DECODE_V6(8, 2, 1, true);
  GA100_DECODE_V6(16, 1, 1, true);
#undef GA100_DECODE_V6
}

namespace {

template <int T, int MIN_CTAS_PER_SM>
int launch_decode_topk(
    const float* logits, const int32_t* starts, const int32_t* ends, void* out_idx_i32,
    uint32_t* tau, int32_t* count, uint32_t* cand_key, int32_t* cand_idx, uint32_t* bitmap,
    int num_rows, int64_t stride0, int max_len, int bitmap_words, int topk, int sms,
    cudaStream_t stream
) {
  // Per device, once: shared-memory opt-in limit and carveout of this CTA size's kernels.
  static int s_dev = -1;
  static int s_smem_optin = 0;
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev != s_dev) {
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncSetAttribute(dsa_decode_topk_select_kernel<T, MIN_CTAS_PER_SM>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         std::max(0, optin - static_cast<int>(sizeof(TopkScan)) - 1024));
    cudaFuncSetAttribute(dsa_decode_topk_select_kernel<T, MIN_CTAS_PER_SM>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dsa_decode_topk_gate_kernel<T, MIN_CTAS_PER_SM>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    s_smem_optin = optin;
    s_dev = dev;
  }
  dsa_decode_topk_gate_kernel<T, MIN_CTAS_PER_SM><<<num_rows, T, topk_gate_sample_bytes(max_len), stream>>>(
      logits, starts, ends, tau, count, stride0, max_len, topk);
  const int chunks = std::max(1, std::min(64, (2 * sms) / num_rows));
  dsa_decode_topk_compact_kernel<<<dim3(chunks, num_rows, 1), 256, 0, stream>>>(
      logits, starts, ends, tau, count, cand_key, cand_idx, stride0, max_len);
  // The selection bitmap lives in shared memory when the device allows it (393,216 keys need
  // 48 KiB next to the 8 KiB scan state), else in the row's slice of the workspace.
  const size_t bitmap_bytes = static_cast<size_t>(bitmap_words) * sizeof(uint32_t);
  const bool smem_bitmap = bitmap_bytes + sizeof(TopkScan) + 1024 <= static_cast<size_t>(s_smem_optin);
  dsa_decode_topk_select_kernel<T, MIN_CTAS_PER_SM><<<num_rows, T, smem_bitmap ? bitmap_bytes : 0, stream>>>(
      logits, starts, ends, count, cand_key, cand_idx, bitmap,
      reinterpret_cast<int32_t*>(out_idx_i32), stride0, max_len, bitmap_words, smem_bitmap ? 1 : 0, topk);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace

// Workspace words per row for ga100_dsa_decode_topk_v6 (uint32/int32 units).
extern "C" int ga100_dsa_decode_topk_v6_workspace_words(int max_len) {
  return 2 + 2 * kTopkCap + ((max_len + 31) >> 5);
}

// Exact top-k (k <= 2048) of logits[r, starts[r]:ends[r]) for every row into out[r, 0:k]:
// indices relative to starts[r] (starts may be null: 0), ascending, -1 fill when a row has fewer
// than k keys. workspace: int32 [rows, words] laid out as tau | count | cand keys | cand indices |
// bitmap, one region per array across rows. mode: 0 picks the CTA size by row count, 1 forces
// 1024-thread CTAs, 2 forces 256-thread CTAs (same result, different throughput).
extern "C" int ga100_dsa_decode_topk_v6(
    const void* logits_f32,
    const void* starts_i32,
    const void* ends_i32,
    void* out_idx_i32,
    void* workspace_i32,
    int num_rows,
    int64_t stride0,
    int max_len,
    int topk,
    int num_sms,
    int mode,
    cudaStream_t stream
) {
  if (num_rows <= 0 || topk <= 0) return 0;
  if (topk > 2048 || max_len > (1 << 20) || max_len <= 0) return -1;
  const int bitmap_words = (max_len + 31) >> 5;
  uint32_t* ws = reinterpret_cast<uint32_t*>(workspace_i32);
  uint32_t* tau = ws;
  int32_t* count = reinterpret_cast<int32_t*>(ws + num_rows);
  uint32_t* cand_key = ws + 2 * static_cast<int64_t>(num_rows);
  int32_t* cand_idx = reinterpret_cast<int32_t*>(cand_key + static_cast<int64_t>(num_rows) * kTopkCap);
  uint32_t* bitmap = cand_key + 2 * static_cast<int64_t>(num_rows) * kTopkCap;

  const float* logits = reinterpret_cast<const float*>(logits_f32);
  const int32_t* starts = reinterpret_cast<const int32_t*>(starts_i32);
  const int32_t* ends = reinterpret_cast<const int32_t*>(ends_i32);
  const int sms = num_sms > 0 ? num_sms : 108;
  // More rows than SMs (prefill sub-calls): four 256-thread CTAs per SM; else one CTA per SM.
  const bool wide = (mode == 2) || (mode == 0 && num_rows > sms);
  if (wide) {
    return launch_decode_topk<256, 4>(logits, starts, ends, out_idx_i32, tau, count, cand_key, cand_idx,
                                      bitmap, num_rows, stride0, max_len, bitmap_words, topk, sms, stream);
  }
  return launch_decode_topk<1024, 1>(logits, starts, ends, out_idx_i32, tau, count, cand_key, cand_idx,
                                     bitmap, num_rows, stride0, max_len, bitmap_words, topk, sms, stream);
}

}  // namespace ga100_turbo
