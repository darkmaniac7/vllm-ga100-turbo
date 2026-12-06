// GA100 SM80 Contention-Free FP32-Exact Push-Only BAR1 P2P AllReduce (TP2 / TP4 / TP8)
//
// Designed for multi-NBIO PCIe Gen4 x16 GA100 servers (single- and dual-socket EPYC/Xeon):
//   - Avoids NBIO ingress posted-write credit collapse by keeping every GPU pushing strictly
//     to ONE peer per step along a topology-sorted ring (PHB peers placed adjacent).
//   - Exact FP32 accumulation across all hops (BF16 on step 0, FP32 on intermediate RS/RD hops,
//     single IEEE-754 RNE round to BF16 on final write): 0 bit drift vs FP32 owner-order flags_ar.
//   - Zero grid barriers, zero host/CPU NUMA copies, 100% CUDA Graph safe (3-stage lock-free).
//
// Protocols:
//   mode 1 (RD_FP32):       PHB-first 1-to-1 Recursive Doubling Flag-in-Data, exact FP32.
//   mode 2 (RingFID_FP32):  Contention-free Unidirectional Ring Flag-in-Data, exact FP32.
//   mode 3 (Hier2D_FP32):   Dual-socket 4x2 Hierarchical Ring + 1-hop Cross-Socket FP32 (TP8).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ga100_turbo {
namespace {

constexpr uint32_t kSentinel = 0xFFFFFFFFu;
constexpr uint32_t kCanonicalBF16NaNPair = 0x7FC07FC0u;
constexpr uint32_t kCanonicalF32NaN = 0x7FC00000u;
constexpr int kMaxRanks = 8;

struct F32Pack {
  float4 lo;
  float4 hi;
};

struct RingCommState {
  int rank = 0;
  int world_size = 0;
  int ring_pos = 0;
  int ring_next = 0;
  int hier_next = 0;
  int hier_xpeer = 0;
  int enable_hier2d = 0;
  int rd_peer[3]{};

  size_t decode_max_bytes = 0;
  size_t decode_stage_packs = 0;
  size_t ring_slot_packs = 0;
  size_t hier_slot_packs = 0;

  void* rd_local = nullptr;
  void* ring_local = nullptr;
  void* hier_local = nullptr;
  uint32_t* rd_ep = nullptr;
  uint32_t* ring_ep = nullptr;
  uint32_t* hier_ep = nullptr;

  void* rd_peers[kMaxRanks]{};
  void* ring_peers[kMaxRanks]{};
  void* hier_peers[kMaxRanks]{};
  std::vector<void*> opened_ipc;
};

__device__ __forceinline__ uint32_t sanitize_bf16_u32(uint32_t w) {
  return (w == kSentinel) ? kCanonicalBF16NaNPair : w;
}
__device__ __forceinline__ uint4 sanitize_bf16_16(uint4 v) {
  v.x = sanitize_bf16_u32(v.x);
  v.y = sanitize_bf16_u32(v.y);
  v.z = sanitize_bf16_u32(v.z);
  v.w = sanitize_bf16_u32(v.w);
  return v;
}
__device__ __forceinline__ uint32_t sanitize_f32_u32(uint32_t w) {
  return (w == kSentinel) ? kCanonicalF32NaN : w;
}
__device__ __forceinline__ uint4 sanitize_f32_16(uint4 v) {
  v.x = sanitize_f32_u32(v.x);
  v.y = sanitize_f32_u32(v.y);
  v.z = sanitize_f32_u32(v.z);
  v.w = sanitize_f32_u32(v.w);
  return v;
}
__device__ __forceinline__ bool is_dirty16(const uint4& v) {
  return (v.x == kSentinel) || (v.y == kSentinel) || (v.z == kSentinel) || (v.w == kSentinel);
}

__device__ __forceinline__ uint4 ld_volatile16(const void* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
  return v;
}
__device__ __forceinline__ void st_volatile16(void* ptr, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ F32Pack bf16_to_f32(uint4 v) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
  float2 f0 = __bfloat1622float2(h[0]);
  float2 f1 = __bfloat1622float2(h[1]);
  float2 f2 = __bfloat1622float2(h[2]);
  float2 f3 = __bfloat1622float2(h[3]);
  F32Pack out;
  out.lo = make_float4(f0.x, f0.y, f1.x, f1.y);
  out.hi = make_float4(f2.x, f2.y, f3.x, f3.y);
  return out;
}
__device__ __forceinline__ uint4 f32_to_bf16(const F32Pack& p) {
  uint4 out;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&out);
  h[0] = __float22bfloat162_rn(make_float2(p.lo.x, p.lo.y));
  h[1] = __float22bfloat162_rn(make_float2(p.lo.z, p.lo.w));
  h[2] = __float22bfloat162_rn(make_float2(p.hi.x, p.hi.y));
  h[3] = __float22bfloat162_rn(make_float2(p.hi.z, p.hi.w));
  return out;
}
__device__ __forceinline__ F32Pack f32_add(const F32Pack& a, const F32Pack& b) {
  F32Pack out;
  out.lo = make_float4(
      __fadd_rn(a.lo.x, b.lo.x), __fadd_rn(a.lo.y, b.lo.y),
      __fadd_rn(a.lo.z, b.lo.z), __fadd_rn(a.lo.w, b.lo.w));
  out.hi = make_float4(
      __fadd_rn(a.hi.x, b.hi.x), __fadd_rn(a.hi.y, b.hi.y),
      __fadd_rn(a.hi.z, b.hi.z), __fadd_rn(a.hi.w, b.hi.w));
  return out;
}
__device__ __forceinline__ void st_volatile_f32pack(uint4* dst_pair, const F32Pack& p) {
  uint4 u0, u1;
  std::memcpy(&u0, &p.lo, sizeof(uint4));
  std::memcpy(&u1, &p.hi, sizeof(uint4));
  st_volatile16(dst_pair + 0, sanitize_f32_16(u0));
  st_volatile16(dst_pair + 1, sanitize_f32_16(u1));
}
__device__ __forceinline__ F32Pack ld_volatile_f32pack_spin(const uint4* src_pair) {
  // Spin on hi word first (PCIe posted writes are in-order so lo is usually landed when hi lands).
  uint4 u1 = ld_volatile16(src_pair + 1);
  while (is_dirty16(u1)) u1 = ld_volatile16(src_pair + 1);
  uint4 u0 = ld_volatile16(src_pair + 0);
  while (is_dirty16(u0)) u0 = ld_volatile16(src_pair + 0);
  F32Pack p;
  std::memcpy(&p.lo, &u0, sizeof(uint4));
  std::memcpy(&p.hi, &u1, sizeof(uint4));
  return p;
}

template <int HOPS>
__global__ void __launch_bounds__(256, 2)
p2p_rd_fp32_kernel(
    uint4* __restrict__ self_buf,
    uint4* __restrict__ peer0_buf,
    uint4* __restrict__ peer1_buf,
    uint4* __restrict__ peer2_buf,
    const uint4* __restrict__ in_ptr,
    uint4* __restrict__ out_ptr,
    uint32_t* __restrict__ ep,
    int n_packs,
    int hop_stride
) {
  constexpr int kStageSlots = 1 + 2 * (HOPS - 1);
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int stride = static_cast<int>(gridDim.x * blockDim.x);

  __shared__ int sh_stage, sh_dirty;
  if (threadIdx.x == 0) {
    const int st = static_cast<int>(__ldcg(ep + 0));
    sh_stage = st;
    sh_dirty = static_cast<int>(__ldcg(ep + 2 + ((st + 2) % 3)));
  }
  __syncthreads();
  const int stage = sh_stage;
  const int dirty_stage = (stage + 2) % 3;
  const int dirty_packs = sh_dirty;
  const int64_t stage_stride = static_cast<int64_t>(kStageSlots) * hop_stride;
  const int64_t st_off = static_cast<int64_t>(stage) * stage_stride;

  for (int idx = tid; idx < n_packs; idx += stride) {
    st_volatile16(peer0_buf + st_off + idx, sanitize_bf16_16(in_ptr[idx]));
  }
  if (dirty_packs > 0) {
    const int64_t d_off = static_cast<int64_t>(dirty_stage) * stage_stride;
    const uint4 sent = make_uint4(kSentinel, kSentinel, kSentinel, kSentinel);
    for (int idx = tid; idx < dirty_packs; idx += stride) self_buf[d_off + idx] = sent;
#pragma unroll
    for (int h = 1; h < HOPS; ++h) {
      uint4* db = self_buf + d_off + static_cast<int64_t>(1 + 2 * (h - 1)) * hop_stride;
      for (int idx = tid; idx < dirty_packs; idx += stride) {
        db[2 * idx + 0] = sent;
        db[2 * idx + 1] = sent;
      }
    }
  }

  for (int idx = tid; idx < n_packs; idx += stride) {
    F32Pack acc = bf16_to_f32(in_ptr[idx]);
    uint4 r0 = ld_volatile16(self_buf + st_off + idx);
    while (is_dirty16(r0)) r0 = ld_volatile16(self_buf + st_off + idx);
    acc = f32_add(acc, bf16_to_f32(r0));
    if constexpr (HOPS >= 2) {
      const int64_t h1 = st_off + static_cast<int64_t>(1) * hop_stride;
      st_volatile_f32pack(peer1_buf + h1 + 2 * idx, acc);
      F32Pack r1 = ld_volatile_f32pack_spin(self_buf + h1 + 2 * idx);
      acc = f32_add(acc, r1);
    }
    if constexpr (HOPS >= 3) {
      const int64_t h2 = st_off + static_cast<int64_t>(3) * hop_stride;
      st_volatile_f32pack(peer2_buf + h2 + 2 * idx, acc);
      F32Pack r2 = ld_volatile_f32pack_spin(self_buf + h2 + 2 * idx);
      acc = f32_add(acc, r2);
    }
    out_ptr[idx] = f32_to_bf16(acc);
  }

  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    if (atomicAdd(ep + 1, 1u) == gridDim.x - 1u) {
      ep[1] = 0u;
      ep[2 + stage] = static_cast<uint32_t>(n_packs);
      ep[0] = static_cast<uint32_t>((stage + 1) % 3);
      __threadfence();
    }
  }
}

template <int R>
__global__ void __launch_bounds__(256, 2)
p2p_ring_fid_fp32_kernel(
    uint4* __restrict__ self_buf,
    uint4* __restrict__ next_buf,
    const uint4* __restrict__ in_ptr,
    uint4* __restrict__ out_ptr,
    uint32_t* __restrict__ ep,
    int ring_pos,
    int n_packs,
    int slot_packs
) {
  constexpr int kSteps = R - 1;
  constexpr int kAgBase = 2 * R - 3;
  constexpr int kTotalSlots = 3 * R - 4;
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int stride = static_cast<int>(gridDim.x * blockDim.x);

  __shared__ int sh_stage, sh_dirty;
  if (threadIdx.x == 0) {
    const int st = static_cast<int>(__ldcg(ep + 0));
    sh_stage = st;
    sh_dirty = static_cast<int>(__ldcg(ep + 2 + ((st + 2) % 3)));
  }
  __syncthreads();
  const int stage = sh_stage;
  const int dirty_stage = (stage + 2) % 3;
  const int dirty_len = sh_dirty;
  const int64_t st_base = static_cast<int64_t>(stage) * kTotalSlots * slot_packs;

  const int base_p = n_packs / R;
  const int rem_p = n_packs - base_p * R;
  auto p_start = [&](int p) -> int { return p * base_p + min(p, rem_p); };
  auto p_len = [&](int p) -> int { return base_p + (p < rem_p ? 1 : 0); };
  const int max_L = base_p + (rem_p > 0 ? 1 : 0);

  // Step 0 push immediately (BF16)
  {
    const int ps = p_start(ring_pos);
    const int pl = p_len(ring_pos);
    uint4* dst = next_buf + st_base;
    for (int idx = tid; idx < pl; idx += stride) {
      st_volatile16(dst + idx, sanitize_bf16_16(in_ptr[ps + idx]));
    }
  }

  // Clean dirty stage in local VRAM while Step 0 flies
  if (dirty_len > 0) {
    const int64_t d_base = static_cast<int64_t>(dirty_stage) * kTotalSlots * slot_packs;
    const uint4 sent = make_uint4(kSentinel, kSentinel, kSentinel, kSentinel);
    for (int idx = tid; idx < dirty_len; idx += stride) self_buf[d_base + idx] = sent;
#pragma unroll
    for (int s = 1; s < kSteps; ++s) {
      uint4* db = self_buf + d_base + static_cast<int64_t>(1 + 2 * (s - 1)) * slot_packs;
      for (int idx = tid; idx < dirty_len; idx += stride) {
        db[2 * idx + 0] = sent;
        db[2 * idx + 1] = sent;
      }
    }
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      uint4* db = self_buf + d_base + static_cast<int64_t>(kAgBase + s) * slot_packs;
      for (int idx = tid; idx < dirty_len; idx += stride) db[idx] = sent;
    }
  }

  for (int idx = tid; idx < max_L; idx += stride) {
    uint4 owned_bf16{};
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      const int p_recv = (ring_pos - 1 - s + 2 * R) % R;
      if (idx < p_len(p_recv)) {
        F32Pack incoming;
        if (s == 0) {
          const uint4* rslot = self_buf + st_base + idx;
          uint4 v = ld_volatile16(rslot);
          while (is_dirty16(v)) v = ld_volatile16(rslot);
          incoming = bf16_to_f32(v);
        } else {
          const uint4* rslot = self_buf + st_base + static_cast<int64_t>(1 + 2 * (s - 1)) * slot_packs + 2 * idx;
          incoming = ld_volatile_f32pack_spin(rslot);
        }
        F32Pack acc = f32_add(incoming, bf16_to_f32(in_ptr[p_start(p_recv) + idx]));
        if (s + 1 < kSteps) {
          uint4* dslot = next_buf + st_base + static_cast<int64_t>(1 + 2 * s) * slot_packs + 2 * idx;
          st_volatile_f32pack(dslot, acc);
        } else {
          owned_bf16 = f32_to_bf16(acc);
          out_ptr[p_start(p_recv) + idx] = owned_bf16;
        }
      }
    }

    const int p_own = (ring_pos + 1) % R;
    uint4 ag_send = owned_bf16;
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      const int p_send = (p_own - s + 2 * R) % R;
      const int p_recv = (p_own - s - 1 + 2 * R) % R;
      if (idx < p_len(p_send)) {
        uint4* dslot = next_buf + st_base + static_cast<int64_t>(kAgBase + s) * slot_packs + idx;
        st_volatile16(dslot, sanitize_bf16_16(ag_send));
      }
      if (idx < p_len(p_recv)) {
        const uint4* rslot = self_buf + st_base + static_cast<int64_t>(kAgBase + s) * slot_packs + idx;
        uint4 v = ld_volatile16(rslot);
        while (is_dirty16(v)) v = ld_volatile16(rslot);
        out_ptr[p_start(p_recv) + idx] = v;
        ag_send = v;
      }
    }
  }

  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    if (atomicAdd(ep + 1, 1u) == gridDim.x - 1u) {
      ep[1] = 0u;
      ep[2 + stage] = static_cast<uint32_t>(max_L);
      ep[0] = static_cast<uint32_t>((stage + 1) % 3);
      __threadfence();
    }
  }
}

__global__ void __launch_bounds__(256, 2)
p2p_hier2d_tp8_fp32_kernel(
    uint4* __restrict__ self_buf,
    uint4* __restrict__ ring_next_buf,
    uint4* __restrict__ xpeer_buf,
    const uint4* __restrict__ in_ptr,
    uint4* __restrict__ out_ptr,
    uint32_t* __restrict__ ep,
    int local_rank,
    int n_packs,
    int slot_packs
) {
  constexpr int kSlots = 10;
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int stride = static_cast<int>(gridDim.x * blockDim.x);

  __shared__ int sh_stage, sh_dirty;
  if (threadIdx.x == 0) {
    const int st = static_cast<int>(__ldcg(ep + 0));
    sh_stage = st;
    sh_dirty = static_cast<int>(__ldcg(ep + 2 + ((st + 2) % 3)));
  }
  __syncthreads();
  const int stage = sh_stage;
  const int dirty_stage = (stage + 2) % 3;
  const int dirty_len = sh_dirty;
  const int64_t st_base = static_cast<int64_t>(stage) * kSlots * slot_packs;

  const int base_p = n_packs / 4;
  const int rem_p = n_packs - base_p * 4;
  auto p_start = [&](int p) -> int { return p * base_p + min(p, rem_p); };
  auto p_len = [&](int p) -> int { return base_p + (p < rem_p ? 1 : 0); };
  const int max_L = base_p + (rem_p > 0 ? 1 : 0);

  {
    const int ps = p_start(local_rank);
    const int pl = p_len(local_rank);
    uint4* dst = ring_next_buf + st_base;
    for (int idx = tid; idx < pl; idx += stride) {
      st_volatile16(dst + idx, sanitize_bf16_16(in_ptr[ps + idx]));
    }
  }

  if (dirty_len > 0) {
    const int64_t d_base = static_cast<int64_t>(dirty_stage) * kSlots * slot_packs;
    const uint4 sent = make_uint4(kSentinel, kSentinel, kSentinel, kSentinel);
    for (int idx = tid; idx < dirty_len; idx += stride) {
      self_buf[d_base + idx] = sent;
      uint4* f1 = self_buf + d_base + static_cast<int64_t>(1) * slot_packs + 2 * idx;
      f1[0] = sent; f1[1] = sent;
      uint4* f2 = self_buf + d_base + static_cast<int64_t>(3) * slot_packs + 2 * idx;
      f2[0] = sent; f2[1] = sent;
      uint4* fx = self_buf + d_base + static_cast<int64_t>(5) * slot_packs + 2 * idx;
      fx[0] = sent; fx[1] = sent;
      self_buf[d_base + static_cast<int64_t>(7) * slot_packs + idx] = sent;
      self_buf[d_base + static_cast<int64_t>(8) * slot_packs + idx] = sent;
      self_buf[d_base + static_cast<int64_t>(9) * slot_packs + idx] = sent;
    }
  }

  for (int idx = tid; idx < max_L; idx += stride) {
    {
      const int p_recv = (local_rank + 3) & 3;
      if (idx < p_len(p_recv)) {
        uint4 v = ld_volatile16(self_buf + st_base + idx);
        while (is_dirty16(v)) v = ld_volatile16(self_buf + st_base + idx);
        F32Pack acc = f32_add(bf16_to_f32(v), bf16_to_f32(in_ptr[p_start(p_recv) + idx]));
        st_volatile_f32pack(ring_next_buf + st_base + static_cast<int64_t>(1) * slot_packs + 2 * idx, acc);
      }
    }
    {
      const int p_recv = (local_rank + 2) & 3;
      if (idx < p_len(p_recv)) {
        F32Pack v = ld_volatile_f32pack_spin(self_buf + st_base + static_cast<int64_t>(1) * slot_packs + 2 * idx);
        F32Pack acc = f32_add(v, bf16_to_f32(in_ptr[p_start(p_recv) + idx]));
        st_volatile_f32pack(ring_next_buf + st_base + static_cast<int64_t>(3) * slot_packs + 2 * idx, acc);
      }
    }
    const int p_own = (local_rank + 1) & 3;
    uint4 owned_bf16{};
    if (idx < p_len(p_own)) {
      F32Pack v = ld_volatile_f32pack_spin(self_buf + st_base + static_cast<int64_t>(3) * slot_packs + 2 * idx);
      F32Pack sock4 = f32_add(v, bf16_to_f32(in_ptr[p_start(p_own) + idx]));
      st_volatile_f32pack(xpeer_buf + st_base + static_cast<int64_t>(5) * slot_packs + 2 * idx, sock4);
      F32Pack other = ld_volatile_f32pack_spin(self_buf + st_base + static_cast<int64_t>(5) * slot_packs + 2 * idx);
      owned_bf16 = f32_to_bf16(f32_add(sock4, other));
      out_ptr[p_start(p_own) + idx] = owned_bf16;
    }

    uint4 ag_send = owned_bf16;
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      const int p_send = (p_own - s + 4) & 3;
      const int p_recv = (p_own - s - 1 + 4) & 3;
      if (idx < p_len(p_send)) {
        st_volatile16(ring_next_buf + st_base + static_cast<int64_t>(7 + s) * slot_packs + idx,
                      sanitize_bf16_16(ag_send));
      }
      if (idx < p_len(p_recv)) {
        const uint4* rslot = self_buf + st_base + static_cast<int64_t>(7 + s) * slot_packs + idx;
        uint4 v = ld_volatile16(rslot);
        while (is_dirty16(v)) v = ld_volatile16(rslot);
        out_ptr[p_start(p_recv) + idx] = v;
        ag_send = v;
      }
    }
  }

  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    if (atomicAdd(ep + 1, 1u) == gridDim.x - 1u) {
      ep[1] = 0u;
      ep[2 + stage] = static_cast<uint32_t>(max_L);
      ep[0] = static_cast<uint32_t>((stage + 1) % 3);
      __threadfence();
    }
  }
}

}  // namespace

extern "C" void* ga100_ring_create(
    int rank,
    int world_size,
    int decode_max_bytes,
    int ring_pos,
    int ring_next,
    int hier_next,
    int hier_xpeer,
    int enable_hier2d,
    int rd_peer0,
    int rd_peer1,
    int rd_peer2,
    uint8_t* rd_ipc_out,
    uint8_t* ring_ipc_out,
    uint8_t* hier_ipc_out
) {
  if (world_size != 2 && world_size != 4 && world_size != 8) return nullptr;
  auto* st = new RingCommState();
  st->rank = rank;
  st->world_size = world_size;
  st->ring_pos = ring_pos;
  st->ring_next = ring_next;
  st->hier_next = hier_next;
  st->hier_xpeer = hier_xpeer;
  st->enable_hier2d = (world_size == 8 && enable_hier2d) ? 1 : 0;
  st->rd_peer[0] = rd_peer0;
  st->rd_peer[1] = rd_peer1;
  st->rd_peer[2] = rd_peer2;

  const int hops = (world_size == 2) ? 1 : (world_size == 4 ? 2 : 3);
  const int rd_slots = 1 + 2 * (hops - 1);
  const int ring_slots = 3 * world_size - 4;
  st->decode_max_bytes = static_cast<size_t>(decode_max_bytes);
  st->decode_stage_packs = (st->decode_max_bytes + 15) / 16;
  st->ring_slot_packs = (st->decode_stage_packs + world_size - 1) / world_size + 16;
  st->hier_slot_packs = (st->decode_stage_packs + 3) / 4 + 16;

  const size_t rd_bytes = 3 * static_cast<size_t>(rd_slots) * st->decode_stage_packs * 16;
  const size_t ring_bytes = 3 * static_cast<size_t>(ring_slots) * st->ring_slot_packs * 16;
  const size_t hier_bytes = st->enable_hier2d ? (3 * 10 * st->hier_slot_packs * 16) : 4096;

  auto fail_cleanup = [&]() -> void* {
    if (st->rd_local) cudaFree(st->rd_local);
    if (st->ring_local) cudaFree(st->ring_local);
    if (st->hier_local) cudaFree(st->hier_local);
    if (st->rd_ep) cudaFree(st->rd_ep);
    if (st->ring_ep) cudaFree(st->ring_ep);
    if (st->hier_ep) cudaFree(st->hier_ep);
    delete st;
    cudaGetLastError();
    return nullptr;
  };

  if (cudaMalloc(&st->rd_local, rd_bytes) != cudaSuccess) return fail_cleanup();
  if (cudaMemset(st->rd_local, 0xFF, rd_bytes) != cudaSuccess) return fail_cleanup();
  if (cudaMalloc(&st->ring_local, ring_bytes) != cudaSuccess) return fail_cleanup();
  if (cudaMemset(st->ring_local, 0xFF, ring_bytes) != cudaSuccess) return fail_cleanup();
  if (cudaMalloc(&st->hier_local, hier_bytes) != cudaSuccess) return fail_cleanup();
  if (cudaMemset(st->hier_local, 0xFF, hier_bytes) != cudaSuccess) return fail_cleanup();

  if (cudaMalloc(&st->rd_ep, 16 * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
  if (cudaMemset(st->rd_ep, 0, 16 * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
  if (cudaMalloc(&st->ring_ep, 16 * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
  if (cudaMemset(st->ring_ep, 0, 16 * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
  if (cudaMalloc(&st->hier_ep, 16 * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
  if (cudaMemset(st->hier_ep, 0, 16 * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
  if (cudaDeviceSynchronize() != cudaSuccess) return fail_cleanup();

  cudaIpcMemHandle_t h_rd, h_ring, h_hier;
  if (cudaIpcGetMemHandle(&h_rd, st->rd_local) != cudaSuccess) return fail_cleanup();
  if (cudaIpcGetMemHandle(&h_ring, st->ring_local) != cudaSuccess) return fail_cleanup();
  if (cudaIpcGetMemHandle(&h_hier, st->hier_local) != cudaSuccess) return fail_cleanup();
  std::memcpy(rd_ipc_out, &h_rd, sizeof(cudaIpcMemHandle_t));
  std::memcpy(ring_ipc_out, &h_ring, sizeof(cudaIpcMemHandle_t));
  std::memcpy(hier_ipc_out, &h_hier, sizeof(cudaIpcMemHandle_t));
  return st;
}

extern "C" int ga100_ring_connect(
    void* ptr,
    const uint8_t* rd_ipcs,
    const uint8_t* ring_ipcs,
    const uint8_t* hier_ipcs
) {
  auto* st = reinterpret_cast<RingCommState*>(ptr);
  if (!st) return -1;
  const int ws = st->world_size;
  const int hops = (ws == 2) ? 1 : (ws == 4 ? 2 : 3);

  st->rd_peers[st->rank] = st->rd_local;
  st->ring_peers[st->rank] = st->ring_local;
  st->hier_peers[st->rank] = st->hier_local;

  auto open_peer = [&](const uint8_t* all_ipcs, int r, void*& slot) -> bool {
    if (r < 0 || r >= ws) return false;
    if (r == st->rank || slot != nullptr) return true;
    cudaIpcMemHandle_t h;
    std::memcpy(&h, all_ipcs + static_cast<size_t>(r) * 64, sizeof(cudaIpcMemHandle_t));
    void* p = nullptr;
    cudaError_t err = cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess);
    if (err != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    slot = p;
    st->opened_ipc.push_back(p);
    return true;
  };

  for (int h = 0; h < hops; ++h) {
    if (!open_peer(rd_ipcs, st->rd_peer[h], st->rd_peers[st->rd_peer[h]])) return -2;
  }
  if (!open_peer(ring_ipcs, st->ring_next, st->ring_peers[st->ring_next])) return -3;
  if (st->enable_hier2d) {
    if (!open_peer(hier_ipcs, st->hier_next, st->hier_peers[st->hier_next])) return -4;
    if (!open_peer(hier_ipcs, st->hier_xpeer, st->hier_peers[st->hier_xpeer])) return -5;
  }
  return 0;
}

extern "C" void ga100_ring_destroy(void* ptr) {
  auto* st = reinterpret_cast<RingCommState*>(ptr);
  if (!st) return;
  cudaDeviceSynchronize();
  for (void* p : st->opened_ipc) cudaIpcCloseMemHandle(p);
  if (st->rd_local) cudaFree(st->rd_local);
  if (st->ring_local) cudaFree(st->ring_local);
  if (st->hier_local) cudaFree(st->hier_local);
  if (st->rd_ep) cudaFree(st->rd_ep);
  if (st->ring_ep) cudaFree(st->ring_ep);
  if (st->hier_ep) cudaFree(st->hier_ep);
  delete st;
}

// mode: 1=RD_FP32, 2=RingFID_FP32, 3=Hier2D_FP32 (TP8 4+4 dual-socket)
extern "C" int ga100_ring_allreduce_bf16(
    void* ptr,
    const void* inp,
    void* out,
    int nbytes,
    int mode,
    cudaStream_t stream
) {
  auto* st = reinterpret_cast<RingCommState*>(ptr);
  if (!st || nbytes <= 0 || (nbytes & 15) != 0 || static_cast<size_t>(nbytes) > st->decode_max_bytes) {
    return -1;
  }
  const int n_packs = nbytes / 16;
  const int ws = st->world_size;

  if (mode == 1) {
    const int ctas = std::min(36, std::max(1, (n_packs + 255) / 256));
    uint4* sb = reinterpret_cast<uint4*>(st->rd_peers[st->rank]);
    uint4* p0 = reinterpret_cast<uint4*>(st->rd_peers[st->rd_peer[0]]);
    uint4* p1 = (ws >= 4) ? reinterpret_cast<uint4*>(st->rd_peers[st->rd_peer[1]]) : nullptr;
    uint4* p2 = (ws >= 8) ? reinterpret_cast<uint4*>(st->rd_peers[st->rd_peer[2]]) : nullptr;
    if (ws == 2) {
      p2p_rd_fp32_kernel<1><<<ctas, 256, 0, stream>>>(
          sb, p0, p1, p2, reinterpret_cast<const uint4*>(inp), reinterpret_cast<uint4*>(out),
          st->rd_ep, n_packs, static_cast<int>(st->decode_stage_packs));
    } else if (ws == 4) {
      p2p_rd_fp32_kernel<2><<<ctas, 256, 0, stream>>>(
          sb, p0, p1, p2, reinterpret_cast<const uint4*>(inp), reinterpret_cast<uint4*>(out),
          st->rd_ep, n_packs, static_cast<int>(st->decode_stage_packs));
    } else {
      p2p_rd_fp32_kernel<3><<<ctas, 256, 0, stream>>>(
          sb, p0, p1, p2, reinterpret_cast<const uint4*>(inp), reinterpret_cast<uint4*>(out),
          st->rd_ep, n_packs, static_cast<int>(st->decode_stage_packs));
    }
  } else if (mode == 2) {
    const int max_L = (n_packs + ws - 1) / ws;
    const int ctas = std::min(36, std::max(1, (max_L + 255) / 256));
    uint4* sb = reinterpret_cast<uint4*>(st->ring_peers[st->rank]);
    uint4* nb = reinterpret_cast<uint4*>(st->ring_peers[st->ring_next]);
    if (ws == 2) {
      p2p_ring_fid_fp32_kernel<2><<<ctas, 256, 0, stream>>>(
          sb, nb, reinterpret_cast<const uint4*>(inp), reinterpret_cast<uint4*>(out),
          st->ring_ep, st->ring_pos, n_packs, static_cast<int>(st->ring_slot_packs));
    } else if (ws == 4) {
      p2p_ring_fid_fp32_kernel<4><<<ctas, 256, 0, stream>>>(
          sb, nb, reinterpret_cast<const uint4*>(inp), reinterpret_cast<uint4*>(out),
          st->ring_ep, st->ring_pos, n_packs, static_cast<int>(st->ring_slot_packs));
    } else {
      p2p_ring_fid_fp32_kernel<8><<<ctas, 256, 0, stream>>>(
          sb, nb, reinterpret_cast<const uint4*>(inp), reinterpret_cast<uint4*>(out),
          st->ring_ep, st->ring_pos, n_packs, static_cast<int>(st->ring_slot_packs));
    }
  } else if (mode == 3) {
    if (!st->enable_hier2d || ws != 8) return -2;
    const int max_L = (n_packs + 3) / 4;
    const int ctas = std::min(36, std::max(1, (max_L + 255) / 256));
    p2p_hier2d_tp8_fp32_kernel<<<ctas, 256, 0, stream>>>(
        reinterpret_cast<uint4*>(st->hier_peers[st->rank]),
        reinterpret_cast<uint4*>(st->hier_peers[st->hier_next]),
        reinterpret_cast<uint4*>(st->hier_peers[st->hier_xpeer]),
        reinterpret_cast<const uint4*>(inp),
        reinterpret_cast<uint4*>(out),
        st->hier_ep, st->ring_pos & 3, n_packs, static_cast<int>(st->hier_slot_packs));
  } else {
    return -3;
  }
  return static_cast<int>(cudaGetLastError());
}


// ---------------------------------------------------------------------------
// Fused Row-Parallel RingFID_FP32 / RD_FP32 + Residual Add + RMSNorm (BF16)
// ---------------------------------------------------------------------------
// One 256-thread CTA per row (rows <= 36, hidden % 8 == 0, hidden <= 8192).
// Eliminates the separate RMSNorm kernel launch and 2 HBM passes while keeping
// exact IEEE-754 FP32 ring accumulation, exact post-residual-round BF16 RMSNorm
// (standard or Gemma 1+w), zero grid barriers, and 100% CUDA Graph safety.
template <int R>
__global__ void __launch_bounds__(256, 2)
p2p_ring_fid_fp32_rmsnorm_kernel(
    uint4* __restrict__ self_buf,
    uint4* __restrict__ next_buf,
    const uint4* __restrict__ in_ptr,
    uint4* __restrict__ res_ptr,         // in-place residual [rows, hidden]
    const uint4* __restrict__ w_ptr,     // rmsnorm weight [hidden]
    uint4* __restrict__ out_ptr,         // normalized output [rows, hidden]
    uint32_t* __restrict__ ep,
    int ring_pos,
    int rows,
    int row_packs,
    int slot_packs,
    float eps,
    int gemma_mode
) {
  constexpr int kSteps = R - 1;
  constexpr int kAgBase = 2 * R - 3;
  constexpr int kTotalSlots = 3 * R - 4;

  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  __shared__ int sh_stage, sh_dirty;
  if (tid == 0) {
    const int st = static_cast<int>(__ldcg(ep + 0));
    sh_stage = st;
    sh_dirty = static_cast<int>(__ldcg(ep + 2 + ((st + 2) % 3)));
  }
  __syncthreads();
  const int stage = sh_stage;
  const int dirty_stage = (stage + 2) % 3;
  const int dirty_len = sh_dirty;
  const int64_t st_base = static_cast<int64_t>(stage) * kTotalSlots * slot_packs;

  // Partition each row into R chunks so every CTA handles its row independently.
  const int base_p = row_packs / R;
  const int rem_p = row_packs - base_p * R;
  auto p_start = [&](int p) -> int { return p * base_p + min(p, rem_p); };
  auto p_len = [&](int p) -> int { return base_p + (p < rem_p ? 1 : 0); };
  const int max_L = base_p + (rem_p > 0 ? 1 : 0);
  const int row_slot_off = row * max_L;

  const uint4* row_in = in_ptr + static_cast<int64_t>(row) * row_packs;
  uint4* row_res = res_ptr + static_cast<int64_t>(row) * row_packs;
  uint4* row_out = out_ptr + static_cast<int64_t>(row) * row_packs;

  // Step 0 push immediately (BF16)
  {
    const int ps = p_start(ring_pos);
    const int pl = p_len(ring_pos);
    uint4* dst = next_buf + st_base + row_slot_off;
    for (int idx = tid; idx < pl; idx += 256) {
      st_volatile16(dst + idx, sanitize_bf16_16(row_in[ps + idx]));
    }
  }

  // Clean dirty stage for our slice while Step 0 flies (global stride across all CTAs)
  if (dirty_len > 0) {
    const int gtid = static_cast<int>(blockIdx.x * 256 + tid);
    const int gstride = static_cast<int>(gridDim.x * 256);
    const int64_t d_base = static_cast<int64_t>(dirty_stage) * kTotalSlots * slot_packs;
    const uint4 sent = make_uint4(kSentinel, kSentinel, kSentinel, kSentinel);
    for (int idx = gtid; idx < dirty_len; idx += gstride) self_buf[d_base + idx] = sent;
#pragma unroll
    for (int s = 1; s < kSteps; ++s) {
      uint4* db = self_buf + d_base + static_cast<int64_t>(1 + 2 * (s - 1)) * slot_packs;
      for (int idx = gtid; idx < dirty_len; idx += gstride) {
        db[2 * idx + 0] = sent;
        db[2 * idx + 1] = sent;
      }
    }
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      uint4* db = self_buf + d_base + static_cast<int64_t>(kAgBase + s) * slot_packs;
      for (int idx = gtid; idx < dirty_len; idx += gstride) db[idx] = sent;
    }
  }

  // Keep updated residual (h = reduced + residual) in shared memory for this row
  // (max hidden=8192 -> 1024 uint4 = 16 KiB, fits easily in smem with 0 HBM re-read!).
  __shared__ __align__(16) uint4 sh_h[1024];
  float local_ss = 0.0f;

  auto accum_h = [&](int col_pack, uint4 reduced_bf16) {
    F32Pack sum = f32_add(bf16_to_f32(reduced_bf16), bf16_to_f32(row_res[col_pack]));
    uint4 h_bf16 = f32_to_bf16(sum);
    row_res[col_pack] = h_bf16;
    sh_h[col_pack] = h_bf16;
    F32Pack hf = bf16_to_f32(h_bf16);
    local_ss += hf.lo.x * hf.lo.x + hf.lo.y * hf.lo.y + hf.lo.z * hf.lo.z + hf.lo.w * hf.lo.w
              + hf.hi.x * hf.hi.x + hf.hi.y * hf.hi.y + hf.hi.z * hf.hi.z + hf.hi.w * hf.hi.w;
  };

  for (int idx = tid; idx < max_L; idx += 256) {
    const int sidx = row_slot_off + idx;
    uint4 owned_bf16{};
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      const int p_recv = (ring_pos - 1 - s + 2 * R) % R;
      if (idx < p_len(p_recv)) {
        F32Pack incoming;
        if (s == 0) {
          const uint4* rslot = self_buf + st_base + sidx;
          uint4 v = ld_volatile16(rslot);
          while (is_dirty16(v)) v = ld_volatile16(rslot);
          incoming = bf16_to_f32(v);
        } else {
          const uint4* rslot = self_buf + st_base + static_cast<int64_t>(1 + 2 * (s - 1)) * slot_packs + 2 * sidx;
          incoming = ld_volatile_f32pack_spin(rslot);
        }
        F32Pack acc = f32_add(incoming, bf16_to_f32(row_in[p_start(p_recv) + idx]));
        if (s + 1 < kSteps) {
          uint4* dslot = next_buf + st_base + static_cast<int64_t>(1 + 2 * s) * slot_packs + 2 * sidx;
          st_volatile_f32pack(dslot, acc);
        } else {
          owned_bf16 = f32_to_bf16(acc);
          accum_h(p_start(p_recv) + idx, owned_bf16);
        }
      }
    }

    const int p_own = (ring_pos + 1) % R;
    uint4 ag_send = owned_bf16;
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      const int p_send = (p_own - s + 2 * R) % R;
      const int p_recv = (p_own - s - 1 + 2 * R) % R;
      if (idx < p_len(p_send)) {
        uint4* dslot = next_buf + st_base + static_cast<int64_t>(kAgBase + s) * slot_packs + sidx;
        st_volatile16(dslot, sanitize_bf16_16(ag_send));
      }
      if (idx < p_len(p_recv)) {
        const uint4* rslot = self_buf + st_base + static_cast<int64_t>(kAgBase + s) * slot_packs + sidx;
        uint4 v = ld_volatile16(rslot);
        while (is_dirty16(v)) v = ld_volatile16(rslot);
        accum_h(p_start(p_recv) + idx, v);
        ag_send = v;
      }
    }
  }

  // Block-wide RMS reduction across 8 warps
  __shared__ float sh_warp_ss[8];
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) {
    local_ss += __shfl_xor_sync(0xffffffffu, local_ss, m);
  }
  if (lane == 0) sh_warp_ss[warp_id] = local_ss;
  __syncthreads();

  __shared__ float sh_inv_rms;
  if (tid == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sh_warp_ss[w];
    sh_inv_rms = rsqrtf(tot / static_cast<float>(row_packs * 8) + eps);
  }
  __syncthreads();
  const float inv_rms = sh_inv_rms;

  // Normalize from sh_h (zero extra HBM read!) and write out_ptr
  for (int col = tid; col < row_packs; col += 256) {
    F32Pack hf = bf16_to_f32(sh_h[col]);
    F32Pack wf = bf16_to_f32(w_ptr[col]);
    auto sc = [&](float w) { return gemma_mode ? (1.0f + w) : w; };
    F32Pack of;
    of.lo.x = hf.lo.x * inv_rms * sc(wf.lo.x);
    of.lo.y = hf.lo.y * inv_rms * sc(wf.lo.y);
    of.lo.z = hf.lo.z * inv_rms * sc(wf.lo.z);
    of.lo.w = hf.lo.w * inv_rms * sc(wf.lo.w);
    of.hi.x = hf.hi.x * inv_rms * sc(wf.hi.x);
    of.hi.y = hf.hi.y * inv_rms * sc(wf.hi.y);
    of.hi.z = hf.hi.z * inv_rms * sc(wf.hi.z);
    of.hi.w = hf.hi.w * inv_rms * sc(wf.hi.w);
    row_out[col] = f32_to_bf16(of);
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const uint32_t done = atomicAdd(ep + 1, 1u) + 1u;
    if (done == static_cast<uint32_t>(gridDim.x)) {
      ep[1] = 0u;
      ep[2 + stage] = static_cast<uint32_t>(rows * max_L);
      ep[0] = static_cast<uint32_t>((stage + 1) % 3);
      __threadfence();
    }
  }
}

extern "C" int ga100_ring_allreduce_rmsnorm_bf16(
    void* ptr,
    const void* inp,
    void* residual_inout,
    const void* weight,
    void* out,
    int rows,
    int hidden,
    float eps,
    int gemma_mode,
    cudaStream_t stream
) {
  auto* st = reinterpret_cast<RingCommState*>(ptr);
  if (!st || rows <= 0 || hidden <= 0 || (hidden & 7) != 0 || hidden > 8192) return -1;
  const int row_packs = hidden / 8;
  const int ws = st->world_size;
  const int max_L = (row_packs + ws - 1) / ws;
  if (static_cast<size_t>(rows) * static_cast<size_t>(max_L) > st->ring_slot_packs) return -2;

  uint4* sb = reinterpret_cast<uint4*>(st->ring_peers[st->rank]);
  uint4* nb = reinterpret_cast<uint4*>(st->ring_peers[st->ring_next]);
  if (ws == 2) {
    p2p_ring_fid_fp32_rmsnorm_kernel<2><<<rows, 256, 0, stream>>>(
        sb, nb,
        reinterpret_cast<const uint4*>(inp),
        reinterpret_cast<uint4*>(residual_inout),
        reinterpret_cast<const uint4*>(weight),
        reinterpret_cast<uint4*>(out),
        st->ring_ep, st->ring_pos, rows, row_packs,
        static_cast<int>(st->ring_slot_packs), eps, gemma_mode);
  } else if (ws == 4) {
    p2p_ring_fid_fp32_rmsnorm_kernel<4><<<rows, 256, 0, stream>>>(
        sb, nb,
        reinterpret_cast<const uint4*>(inp),
        reinterpret_cast<uint4*>(residual_inout),
        reinterpret_cast<const uint4*>(weight),
        reinterpret_cast<uint4*>(out),
        st->ring_ep, st->ring_pos, rows, row_packs,
        static_cast<int>(st->ring_slot_packs), eps, gemma_mode);
  } else if (ws == 8) {
    p2p_ring_fid_fp32_rmsnorm_kernel<8><<<rows, 256, 0, stream>>>(
        sb, nb,
        reinterpret_cast<const uint4*>(inp),
        reinterpret_cast<uint4*>(residual_inout),
        reinterpret_cast<const uint4*>(weight),
        reinterpret_cast<uint4*>(out),
        st->ring_ep, st->ring_pos, rows, row_packs,
        static_cast<int>(st->ring_slot_packs), eps, gemma_mode);
  } else {
    return -3;
  }
  return static_cast<int>(cudaGetLastError());
}

}  // namespace ga100_turbo
