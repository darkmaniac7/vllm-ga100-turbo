# vllm-ga100-turbo

Zero-fork vLLM plugin bringing hand-assembled SM80 SASS collectives, a Rust NUMA/P2P runtime, and custom Ampere decode kernels to unmodified vLLM on PCIe GA100 GPUs (A100 80 GB PCIe and unlocked 80 GB CMP 170HX).

## Overview

PCIe-only GA100 rigs without NVLink lose substantial throughput in stock vLLM across three bottlenecks:

1. **Multi-GPU collectives over PCIe and dual-socket NUMA:** Stock PyNCCL all-reduce adds high latency at small decode batch sizes (`B=1..2`), while cross-type PCIe BAR1 P2P between mixed GA100 silicon (`0x20B5` A100 + `0x20C2` CMP 170HX) can fault or return zeros.
2. **BF16 dense and LM-head decode bandwidth:** In GPTQ/W4A16 MoE models such as `Qwen3.5-35B-A3B-GPTQ-Int4`, BF16 attention projections, shared-expert MLPs, and the vocabulary LM head dominate per-token HBM traffic (`>80%` of bytes read per decode step).
3. **Small-batch MoE and shared-expert launch overhead:** Generic W4A16 MoE and multi-op shared-expert paths under-utilize GA100 memory bandwidth at `B=1..4` inside CUDA Graphs.

`vllm-ga100-turbo` registers through vLLM's `vllm.general_plugins` entry point with zero patches to vLLM source files.

## Architecture

| Component | Path | Role |
|---|---|---|
| **SM80 SASS Collectives** | `sass/ga100_turbo_allreduce.asm`, `tools/pack_sm80_cubin.py` | 2,930 verified SM80 SASS instruction slots (0 hazards via `nvdisasm` + hazard checker) packed into a standalone SM80 `.cubin`: Push-Only BAR1 P2P (TP2 PHB), Hybrid P2P + Auto-NUMA Sysmem (TP4), Dual-NUMA Sysmem (TP8), `NUMA-Hier64` prefill all-reduce, 8-CTA cooperative AR, and fused 1-shot AR + RMSNorm (standard and Gemma `1+w`). |
| **Contention-Free FP32-Exact BAR1 P2P Ring Collectives** | `csrc/ga100_p2p_ring_ar.cu`, `vllm_ga100_turbo/kimi.py` | Zero-grid-barrier, 3-stage lock-free CUDA-Graph-safe BAR1 P2P kernels (`RD_FP32`, `RingFID_FP32`, `Hier2D_FP32`) ordered by `(numa, root_hash, bdf)` so each GPU writes to a single peer per step, preventing multi-NBIO PCIe posted-write credit collapse while keeping IEEE-754 FP32 accumulation exact (`0` diffs vs FP32 reference). |
| **Fused RingFID_FP32 + Residual Add + RMSNorm** | `csrc/ga100_p2p_ring_ar.cu` | Row-parallel 1-CTA/row BAR1 P2P FP32-exact Ring AllReduce fused with in-place residual add and zero-HBM-reread shared-memory RMSNorm (standard and Gemma `1+w`, CUDA-Graph-safe), `1.13x-1.28x` faster than separate `RingFID_FP32` + vLLM CUDA `fused_add_rms_norm` on single-socket TP4 (`4x7168`: `25.63 -> 20.77 us`). |
| **SM80/SM120 CUDA Prefill MQA Logits** | `csrc/ga100_dsa_prefill_mqa.cu`, `vllm_ga100_turbo/dsa_indexer.py` | 1-warp-per-row 32-head register-pinned `Q` + double-buffered XOR-swizzled `K` (`2x` `ldmatrix.x4` SMEM reuse, zero `sh_red`, coalesced `float2` stores, 0 register spills on SM80). Replaces Triton `_mqa_logits_kernel` at `1.43x-1.49x` (`229.3 TFLOP/s`) on A100 80 GB PCIe and `1.16x-1.31x` (`409.2 TFLOP/s`) on RTX PRO 6000 Blackwell (`max_diff = 3.8e-6`, `100%` top-2048 recall). |
| **SM80 CUDA DSA Sparse Indexer** | `csrc/ga100_dsa_indexer.cu`, `vllm_ga100_turbo/dsa_indexer.py` | Register-pinned `Q` + double-buffered 128-bit `cp.async` XOR-swizzled `K` pages + `ldmatrix.x4` + inline `e4m3 -> bf16` PTX + `mma.sync.m16n8k16` FP8 paged MQA logits with exact `kRowsPerCta` specialization (`1..8`, single K-cache pass up to `next_n=8`, zero `NEXT_N_P2` padding waste, strided BLHNC support) and an exact page-pruned radix Top-K kernel. Up to `4.56x` faster logits (`3.64x` full indexer) vs native multi-row Triton `RAW_K=1` (`[1, next_n, H, D]`) on A100 80 GB PCIe (engines using flattened `[rows, 1, H, D]` Triton stay on stock `RAW_K=1` by default). |
| **Rust Runtime** | `rust/ga100_turbo_rt/` | `libga100_turbo_rt.so` embeds the verified SM80 `.cubin`, probes PCIe switch/NUMA topology and PCI device IDs via sysfs, manages pinned NUMA-local shared memory (`mbind`), and enforces a **Mixed-GPU Device-ID Safety Guard** that automatically blocks direct BAR1 P2P whenever distinct GA100 PCI device IDs share a TP group (zero Xids on mixed A100 + CMP rigs). |
| **FP16-Scale `Q8_0` DP4A Dense + LM-Head GEMV** | `csrc/ga100_q8_gemv.cu` | On-load symmetric int8 quantization (32-element blocks, FP16 block scales, `34 B / 32 weights`) with a vectorized activation-quantization prologue and DP4A inner loop. Hits `1.95 TB/s` (97% of CMP 170HX HBM2e peak) on the Qwen3.5 LM head (`292.4 us`, `1.73x` vs BF16 cuBLAS) and `2.30x` on QKVZ TP1 (`14.58 us`). |
| **Fused 2-Launch Q8 Shared-Expert** | `csrc/ga100_q8_gemv.cu` | Collapses Qwen3.5's 6 shared-expert launches per layer (`gate_up`, `SiLU*mul`, `shared_expert_gate`, `sigmoid`, `down_proj`, scale multiply) into 2 CUDA Graph launches, computing `sigmoid(X @ W_gate^T)` in one extra parallel CTA at zero wall-clock cost (`10.94 vs 28.62 us`, `2.61x` at TP1 B=1; `1.55x-2.70x` across TP1..TP8, B=1..4). |
| **`half2` `LOP3` + `HFMA2` W4A16 MoE v3** | `csrc/ga100_marlin_moe_decode.cu` | Native Marlin `lop3.b32 (0xea)` + `__hfma2` int4-to-FP16 dequantization, shared-memory activation caching, hoisted `swiglu_zero`, `scale_perm_single` support for `N=128`, and automatic zero-atomic `w2` (`N<=128`) vs split-K atomic `w2` (`N>=256`). Beats stock `fused_marlin_moe` inside CUDA Graphs across all `B=1..4` (`2.09x` Qwen TP1, `2.33x` TP2, `2.81x` TP4, `1.84x` GLM-5.3 TP4 at B=1). |
| **BF16 Skinny GEMV** | `csrc/ga100_bf16_gemv.cu` | Low-overhead BF16 decode GEMV for small projections (`N<=64` at `B=2..4`, and `B=1` layers when `Q8_0` is off). |
| **vLLM Plugin & Hooks** | `vllm_ga100_turbo/` | Registers communicator override (`communicator.py`), decode hooks (`decode_hooks.py`), and Inductor AR+RMSNorm pass (`fusion_pass.py`). Supports both Py3.14 (vLLM 0.34) and Py3.12 (vLLM 0.32) ABIs. |

## Benchmark Methodology

All measurements were collected back-to-back on the same 8-GPU PCIe Gen4 x16 server (6x unlocked 80 GB CMP 170HX + 2x A100 80 GB PCIe, dual-socket EPYC, no NVLink) using `tests/bench_vllm_ab.py` against live vLLM OpenAI endpoints with prefix caching disabled (`--no-enable-prefix-caching`):

- **B1 Decode (`tok/s`):** Median of 3 sequential `128`-token generations at `temperature=0`, plus warm TTFT.
- **Cold Prefill (`pp512`, `pp2048`):** Unique-prefix prompts (~740 and ~2,810 tokens) to defeat caching.
- **Concurrent Decode (`B4`, `B8`):** 4 and 8 parallel `128`-token streams reporting aggregate end-to-end `tok/s` and mean per-user `tok/s`.
- **Parity & Quality:** 4 deterministic greedy prompts hashed per run (SHA-256), plus a 60-item deterministic accuracy suite (`tests/quality_gate.py`) for Qwen3.5.
- **Stability:** Zero new NVIDIA Xids across the entire matrix.

## Benchmarks: Qwen3.5-35B-A3B-GPTQ-Int4 (vLLM 0.34)

### Single-GPU Progression (1x CMP 170HX 80 GB)

| Stage | Attention | B1 Decode (`tok/s`) | Gain vs Stock | pp2816 (`tok/s`) | B4 Agg (`tok/s`) | B8 Agg (`tok/s`) | Quality Gate |
|---|---|---:|---:|---:|---:|---:|---:|
| Stock vLLM | `FLASH_ATTN` | 177.5 | baseline | 18,494.3 | 572.3 | 1,030.8 | 60/60 (100%) |
| + BF16 Skinny GEMV | `FLASH_ATTN` | 193.4 | +9.0% | 18,392.5 | 562.1 | 1,033.6 | - |
| + `Q8_0` Dense & LM-Head | `FLASH_ATTN` | 216.9 | +22.2% | 18,571.1 | 582.4 | 1,012.0 | 60/60 (100%) |
| + Split-K MoE v2 | `FLASH_ATTN` | 229.7 | +29.4% | 18,711.1 | 589.7 | 1,010.7 | - |
| **Turbo v3** (`half2-LOP3` MoE + Fused Shared-Expert + FP16-Scale Q8) | `FLASH_ATTN` | 253.7 | +42.9% | 18,597.0 | 594.1 | 1,022.6 | - |
| **Turbo v3** (best prefill + B8) | `FLASHINFER` | 259.5 | +46.2% | **19,203.0** | 593.9 | **1,035.4** | - |
| **Turbo v3** (peak B1 + B4) | `TRITON_ATTN` | **270.2** | **+52.2%** | 17,716.5 | **605.7** | 1,023.7 | **60/60 (100%)** |

### Full 5-Topology Stock vs Turbo v3 Matrix

| Topology | Configuration | B1 Decode (`tok/s`) | Gain vs Stock | pp2816 (`tok/s`) | B4 Agg (`user`) | B8 Agg (`user`) |
|---|---|---:|---:|---:|---:|---:|
| **TP1 A100 80GB** | Stock (`FLASH_ATTN`) | 161.5 | baseline | 16,414.3 | 527.9 (144.9) | 950.3 (129.7) |
| **TP1 A100 80GB** | **Turbo v3** (`FLASH_ATTN`) | **227.3** | **+40.7%** | 15,623.9 | **564.2** (156.4) | **962.7** (131.4) |
| **TP1 CMP 170HX** | Stock (`FLASH_ATTN`) | 177.5 | baseline | 18,494.3 | 572.3 (158.1) | 1,030.8 (141.2) |
| **TP1 CMP 170HX** | **Turbo v3** (`FLASHINFER`) | 259.5 | +46.2% | **19,203.0** | 593.9 (164.8) | **1,035.4** (142.8) |
| **TP1 CMP 170HX** | **Turbo v3** (`TRITON_ATTN`) | **270.2** | **+52.2%** | 17,716.5 | **605.7** (168.4) | 1,023.7 (141.1) |
| **TP2 PHB** (2x CMP) | Stock Custom AR (`CUSTOM, PYNCCL`) | 194.5 | baseline | 18,707.7 | 606.5 (170.6) | 1,124.5 (157.6) |
| **TP2 PHB** (2x CMP) | Stock FlashInfer PCIe IPC | 206.8 | +6.3% | 18,932.1 | 644.4 (180.0) | 1,210.1 (168.7) |
| **TP2 PHB** (2x CMP) | **Turbo v3** (`FLASH_ATTN`, Push-Only P2P + FI B>2) | **258.7** | **+33.0% / +25.1% vs FI** | **19,019.8** | **728.7** (208.0) | **1,230.0** (172.3) |
| **TP4 Single-Socket** (4x CMP) | Stock PyNCCL | 179.0 | baseline | 7,812.3 | 544.7 (150.3) | 858.6 (118.2) |
| **TP4 Single-Socket** (4x CMP) | Stock FlashInfer PCIe IPC | 209.2 | +16.9% | 7,864.7 | 604.5 (168.8) | 1,053.9 (145.4) |
| **TP4 Single-Socket** (4x CMP) | Turbo v3 (`FLASH_ATTN`, `EAGER_FUSE=1`) | 282.1 | +57.6% | **18,963.1**\* | 713.5 (203.9) | 1,080.7 (150.6) |
| **TP4 Single-Socket** (4x CMP) | Turbo v3 (`TRITON_ATTN`, `EAGER_FUSE=1`) | 271.5 | +51.7% | 18,933.9\* | **723.2** (208.1) | 1,100.8 (153.4) |
| **TP4 Single-Socket** (4x CMP) | **Turbo v3** (`TRITON_ATTN`, `EAGER_FUSE=0`, 4/4 exact SHAs) | **294.7** | **+64.6% / +40.9% vs FI** | 18,536.2\* | 714.7 (203.1) | **1,122.5** (156.8) |
| **TP8 Dual-Socket Mixed** (6x CMP + 2x A100) | Stock PyNCCL (`NCCL_P2P_DISABLE=1`) | 110.3 | baseline | 2,687.5 | 264.3 (77.2) | 404.1 (56.4) |
| **TP8 Dual-Socket Mixed** (6x CMP + 2x A100) | **Turbo v3** (Dual-NUMA Sysmem + Safety Guard) | **130.3** | **+18.1%** | **2,736.4** | **277.4** (78.5) | 397.2 (54.6) |

*\*Note on Qwen3.5 TP4 prefill: the jump from `7,864` to `~18,900 tok/s` comes from setting `NCCL_P2P_LEVEL=SYS` alongside Turbo, enabling PCIe switch P2P in NCCL during large prefill reductions rather than from Turbo decode kernels.*

## Benchmarks: GLM-5.3-Flash-TWIN-W4A16-MTP (vLLM 0.32)

| Topology & Mode | Configuration | B1 Decode (`tok/s`) | Gain vs Stock | pp737 (`tok/s`) | pp2807 (`tok/s`) | B4 Agg (`user`) | B8 Agg (`user`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **TP4 Single-Socket** (No Draft) | Stock PyNCCL | 93.7 | baseline | 2,469.9 | 2,276.6 | 203.1 (68.1) | 376.7 (52.5) |
| **TP4 Single-Socket** (No Draft) | Tuned FlashInfer PCIe IPC (`NCCL_P2P_LEVEL=SYS`) | 105.5 | +12.6% | 4,378.5 | 3,750.0 | 270.6 (85.1) | **510.5** (75.7) |
| **TP4 Single-Socket** (No Draft) | **Turbo v3** (Hybrid SASS AR + `NUMA-Hier64` Prefill + Q8 + MoE v3) | **108.7** | **+16.0% / +3.0% vs FI** | **4,381.5** | **5,762.0** (**2.53x** / +53.7% vs FI) | **282.0** (84.2, +38.8%) | 505.8 (75.3) |
| **TP4 Single-Socket** (DFlash2, `k=7`) | Tuned FlashInfer PCIe IPC + DFlash2 | **218.5** | baseline (spec) | 3,940.6 | **5,524.9** | 415.7 (145.3) | **652.5** (106.4) |
| **TP4 Single-Socket** (DFlash2, `k=7`) | **Turbo v3** + DFlash2 | 212.6 | -2.7% | **4,250.8** (+7.9%) | 5,508.5 | **500.6** (167.9, **+20.4%**) | 639.4 (109.6) |
| **TP8 Dual-Socket Mixed** (No Draft) | Stock PyNCCL (`NCCL_P2P_DISABLE=1`) | 89.6 | baseline | **1,167.5** | 1,002.6 | 222.0 (65.3) | 354.5 (50.4) |
| **TP8 Dual-Socket Mixed** (No Draft) | **Turbo v3** (Dual-NUMA Sysmem + Safety Guard + Q8 + MoE v3) | **107.6** | **+20.1%** | 1,137.1 | **1,187.3** (+18.4%) | **256.1** (75.1, +15.4%) | **378.3** (53.9, +6.7%) |

Both GLM-5.3 TP4 and TP8 Turbo v3 runs matched 3 of 4 deterministic greedy prompt hashes byte-for-byte against stock PyNCCL with zero Xids. On GLM-5.3 TP4 (where both FlashInfer and Turbo ran with identical `NCCL_P2P_LEVEL=SYS`), Turbo's `NUMA-Hier64` prefill all-reduce lifted `pp2807` from `3,750.0` to `5,762.0 tok/s` (`+53.7%`).

## In-Graph Kernel Microbenchmarks (CUDA Graph Timing)

All decode kernels were verified inside `torch.cuda.CUDAGraph` (never eager dispatch alone) to guarantee real wall-clock speedups under vLLM's full-graph decode capture:

| Kernel | Shape | Stock (`us`) | Turbo v3 (`us`) | Speedup |
|---|---|---:|---:|---:|
| `Q8_0` Dense GEMV (Qwen3.5 QKVZ TP1) | `B=1, K=2048, N=10240` | 33.5 | 14.58 | **2.30x** |
| `Q8_0` LM Head GEMV (Qwen3.5 vocab) | `B=1, K=2048, N=248320` | 505.8 | 292.4 | **1.73x** (`1.95 TB/s`) |
| Fused 2-Launch Q8 Shared-Expert (TP1) | `B=1, K=2048, I=512` | 28.62 | 10.94 | **2.61x** |
| `half2-LOP3` MoE v3 (Qwen3.5 TP1) | `B=1, K=2048, N=512, top_k=8` | 34.5 | 16.5 | **2.09x** |
| `half2-LOP3` MoE v3 (Qwen3.5 TP2) | `B=1, K=2048, N=256, top_k=8` | 32.6 | 14.0 | **2.33x** |
| `half2-LOP3` MoE v3 (Qwen3.5 TP4, zero-atomic) | `B=1, K=2048, N=128, top_k=8` | 32.4 | 11.5 | **2.81x** |
| `half2-LOP3` MoE v3 (GLM-5.3 TP4) | `B=1, K=4096, N=512, top_k=8` | 51.3 | 27.8 | **1.84x** |

## Turbo v4 Updates (B=1..8 Zero-Spill Kernels & 8-CTA Cooperative SASS AR)

- **8-CTA Cooperative SM80 SASS Fused AllReduce + RMSNorm (`VLLM_GA100_TURBO_MCTA_AR=1`):** Adds `ga100_ar_mcta_sysmem_bf16` and `ga100_ar_mcta_p2p_bf16` with TP-wide cooperative occupancy negotiation, wrap-safe per-transport epoch sequence domains, and RNE residual parity (`VLLM_GA100_TURBO_MCTA_AR=0` remains the default so 1-CTA sysmem stays selected at `B=4..8` on PCIe quads).
- **Zero-Spill `B=1..8` Decode Kernels:** Extends FP16-scale `Q8_0` dense/LM-head GEMV (`VLLM_GA100_TURBO_Q8_MAX_B=8`) and `half2-LOP3` Marlin MoE v3 (`VLLM_GA100_TURBO_MOE_MAX_B=8`) across `B=1..8`, adds Qwen3.5 GDN split-2 decode fusion (`VLLM_GA100_TURBO_GDN_FUSE=1`), adds GLM-5.3 `clamp_limit` and ungated shared-expert MLP support, and guards LoRA and vLLM 0.32/0.34 paths.
- **4x A100 80 GB PCIe Verification (`tests/test_sm80_allreduce_parity.py`, `tests/test_sm80_decode_kernels.py`):**
  - 4-GPU all-reduce parity (cancellation, dynamic CUDA Graph replay, dual-domain epoch wrap): `4.20x-4.81x` vs PyNCCL at `B=1`, `2.76x-3.90x` at `B=4`, `1.81x` at `B=8` (zero errors, zero Xids).
  - Single-GPU decode kernels on A100 80 GB PCIe: `half2-LOP3` MoE v3 up to `14.65x`, Marlin W4A16 `2.16x`, BF16 skinny GEMV `1.97x`, `Q8_0` LM head `1.95x`, and GDN split-2 `1.53x` (zero errors).

## Turbo v5 Updates (FP32-Exact Contention-Free BAR1 P2P Ring Collectives & Kimi Mode)

- **Multi-NBIO PCIe Credit-Collapse Fix:** On dual-socket EPYC PCIe rigs where GPUs span multiple root complexes/NBIOs, all-to-all mesh collectives (`flags_ar` / `CustomAllreduce`) suffer severe posted-write credit contention (`16.8x` slowdown on TP4 prefill, `18x-19x` on TP8). Turbo v5 sorts logical ranks by `(numa, root_hash, bdf)` so PHB pairs sit adjacent in ring order and runs three zero-grid-barrier, 3-stage lock-free, CUDA-Graph-safe BAR1 P2P kernels (`1.5-7.5 MiB` VRAM per GPU) that write strictly to one peer per step:
  - **`RD_FP32` (TP2 & small TP4 `<=16 KiB`):** 2-hop recursive doubling with PHB pairs matched in hop 0 and FP32 intermediate accumulation (`__fadd_rn`).
  - **`RingFID_FP32` (TP4 `16..256 KiB`):** Full-width 3-step FP32 reduce-scatter + 3-step BF16 all-gather ring (`1` peer per step, zero NBIO ingress contention).
  - **`Hier2D_FP32` (dual-socket 4+4 TP8 `<=24 KiB`):** Hierarchical 2D ring (local PHB reduce -> intra-socket ring -> cross-socket bridge -> broadcast) keeping FP32 precision end-to-end.
- **FP32-Exact Reduction Parity:** All three kernels pass adversarial BF16 cancellation (`[256, 1, -256, 0]`) across every rank at init and match FP32 reference reductions with `0` element mismatches (`max=0`, `rel_l2=0.000e+00`) on captured Kimi `q225` layer activations (`3`, `4`, `5`, and `8` rows at width `7168`) and `20/20` mutating CUDA Graph replays.
- **8x A100 80 GB PCIe Rank-Max CUDA Graph Latency (`VLLM_GA100_TURBO=kimi`, `Sm80CudaCommunicator` vs PyNCCL vs Turbo v5):**

| Topology | Shape (3-AR Decode Sum or Single AR) | Stock `Sm80Comm` (`us`) | PyNCCL (`us`) | **Turbo v5 (`us`)** | Speedup vs Stock / PyNCCL |
|---|---|---:|---:|---:|---:|
| **TP2 PHB** | `1x3584` / `4x3584` (`RD_FP32`) | 5.79 / 6.72 | 11.79 / 14.37 | **4.81 / 5.72** | **1.20x / 2.45x** |
| **TP4 Single-Socket** | `1x3584` / `1x7168` (`RD_FP32`) | 14.38 / 17.15 | 19.66 / 19.61 | **10.70 / 11.06** | **1.34x-1.55x / 1.77x-1.84x** |
| **TP4 Single-Socket** | 3-AR/layer, 3 rows (`1x3584 + 2x7168`) | 152.73 | 70.86 | **57.09** (`RingFID_FP32`) | **2.68x / 1.24x** |
| **TP4 Single-Socket** | 3-AR/layer, 4 rows (`1x3584 + 2x7168`) | 194.92 | 74.08 | **60.00** (`RingFID_FP32`) | **3.25x / 1.23x** |
| **TP4 Single-Socket** | 3-AR/layer, 5 rows (`1x3584 + 2x7168`) | 248.32 | 79.30 | **67.84** (`RingFID_FP32`) | **3.66x / 1.17x** |
| **TP4 Single-Socket** | 3-AR/layer, 8 rows (`1x3584 + 2x7168`) | 355.59 | 90.47 | **78.58** (`RingFID_FP32`) | **4.53x / 1.15x** |
| **TP4 Single-Socket** | 3-AR/layer, 12 rows (`1x3584 + 2x7168`) | 482.20 | 112.48 | **92.01** (`RingFID_FP32`) | **5.24x / 1.22x** |
| **TP4 Single-Socket** | `512x7168` prefill (`7 MiB`, direct PyNCCL) | 7,687.85 | 509.10 | **509.10** | **15.10x / 1.00x** |
| **TP8 Dual-Socket** | `1x3584` / `1x7168` / `3x3584` (`Hier2D_FP32`) | 183.0+ | 34.76 / 34.36 / 35.64 | **24.37 / 27.03 / 31.90** | **7.5x+ / 1.12x-1.43x** |

- **Standard `VLLM_GA100_TURBO=1` TP4 Speedups (4x A100 80 GB PCIe, `test_sm80_allreduce_parity.py`):** Automatically uses BAR1 P2P Ring on homogeneous single-socket quads (`VLLM_GA100_TURBO_P2P_RING=1`), reaching **`10.3 us`** (`7.16x` vs NCCL) at `B=1 dim=2048`, **`10.7 us`** (`8.40x`) at `B=1 dim=4096`, **`12.0 us`** (`6.04x` vs NCCL, `2.09x` vs v4 sysmem) at `B=4 dim=2048`, **`18.9 us`** (`6.22x` vs NCCL, `1.65x` vs v4) at `B=4 dim=4096`, and **`22.8 us`** (`3.93x` vs NCCL, `1.97x` vs v4) at `B=8 dim=4096`.
- **Open-Source Driver Parity:** Verified end-to-end on both proprietary NVIDIA drivers and the open-source Rust kernel driver ([nvdriver](https://github.com/darkmaniac7/nvdriver-ga100-cmp) `nvidia_rs.ko`) on 8x A100 80 GB PCIe (`11.06 us` at `1x3584`, `16.64 us` at `4x3584`, `21.35 us` at `4x7168`, `32.87 us` at `12x7168`, zero Xids).

### SM80 / SM120 Decode DSA Indexer: Shared-Page Logits and Exact Deterministic Top-K (`v6`)

- **Why:** a serving engine captures its decode CUDA graphs at the longest context, so the stock indexer always launches its worst-case grid, loads and dequantizes every 64-key page once per speculative row, and spends half of its time or more in the top-k. The stock top-k also hands out output slots with an atomic counter: the same logits give the same set in a different order on every call, the sparse attention sums its keys in that order, and a cold prompt longer than top-k tokens is not repeatable.
- **`dsa_decode_logits_v6` (`csrc/ga100_dsa_decode_v6.cu`), flattened rows `[rows, 1, 32, 128]` over 64-key FP8 pages:**
  - Every warp pins all 32 heads of its query row (the `v5.3` core: each `ldmatrix.x4` of K feeds 4 `mma.m16n8k16`, register-only 32-head reduction); all rows of a CTA share **one load and one `e4m3 -> bf16` dequant** of each page.
  - Strided split-K driven by the context read on the device, with an early exit for CTAs that own no page: a launch frozen at 393,216 keys stays balanced at 2K.
  - Exact for mixed batches: rows of different requests (including requests that share a cached prefix of pages) take a per-page leader loop that loads each distinct physical page once.
  - Rows whose every key is selected anyway (context `<=` top-k) are not computed. Pages that are only 4-byte aligned are read with 32-bit loads.
  - The CTA layout per row count comes from a measured per-architecture plan (`_DECODE_V6_PLAN`); `VLLM_GA100_TURBO_DSA_DECODE_V6_VARIANT` and `..._MIN_ROWS` override it.
- **`dsa_decode_topk_v6`:** exact top-k (`k <= 2048`) in three launches: a gate from at most 8,192 samples per row, a many-CTA survivor compaction, and a per-row radix select. The result is the exact top-k with **ties at the k-th value to the lowest indices, in ascending index order**. A row whose survivors fall outside `[k, 8192]` is selected exactly from its full logits row inside the same launch (no host branch, no approximate path). 1,024-thread CTAs serve the few rows of a decode step, 256-thread CTAs a call with more rows than SMs; optional per-row starts make it a drop-in for the prefill top-k.
- **Switches:** `VLLM_GA100_TURBO_DSA_DECODE_V6=1` (decode logits + top-k), `VLLM_GA100_TURBO_DSA_PREFILL_TOPK=v6` (prefill top-k through the same selection).
- **Verification:** `tests/test_dsa_decode_v6.py` on an A100 80 GB PCIe and an RTX PRO 6000 Blackwell: logits against a float64 reference and against stock flattened Triton (`max_rel <= 2.1e-7`), `-inf` tails, the 2,047 / 2,048 / 2,049 and 8,192 / 8,193 boundaries, 1 to 20 rows, mixed and shared-prefix page tables with a randomized stress of the leader loop, CUDA graph replay at contexts other than the captured one, gates that miss in both directions. The selection is bit-identical to the serving fork's tie fix + ascending sort on every shape tested, with both CTA sizes. `tests/model_dsa_decode_v6.py` checks the index logic of the data path, the page loop and the top-k on the CPU.

Per DSA layer, logits + top-k, microseconds, launched as a serving engine launches them (graph captured at 393,216 keys):

| GPU | Rows | 8K | 32K | 131K | 393K |
|---|---:|---:|---:|---:|---:|
| A100 80 GB PCIe (SM80) | 3 | `40.8 -> 30.5` (**1.34x**) | `66.2 -> 42.9` (**1.54x**) | `94.0 -> 67.2` (**1.40x**) | `151.4 -> 122.7` (**1.23x**) |
| A100 80 GB PCIe (SM80) | 4 | `41.2 -> 32.2` (**1.28x**) | `68.3 -> 46.6` (**1.47x**) | `104.3 -> 75.1` (**1.39x**) | `184.3 -> 140.3` (**1.31x**) |
| A100 80 GB PCIe (SM80) | 5 | `41.3 -> 35.7` (**1.16x**) | `70.1 -> 46.3` (**1.51x**) | `118.0 -> 85.4` (**1.38x**) | `212.0 -> 173.2` (**1.22x**) |
| A100 80 GB PCIe (SM80) | 8 | `49.8 -> 40.5` (**1.23x**) | `102.8 -> 53.3` (**1.93x**) | `173.3 -> 99.3` (**1.75x**) | `324.8 -> 210.8` (**1.54x**) |
| RTX PRO 6000 Blackwell (SM120) | 4 | `22.5 -> 20.5` (**1.10x**) | `36.9 -> 27.2` (**1.35x**) | `55.3 -> 41.0` (**1.35x**) | `104.3 -> 78.8` (**1.32x**) |
| RTX PRO 6000 Blackwell (SM120) | 8 | `22.5 -> 22.5` (1.00x) | `39.0 -> 32.8` (**1.19x**) | `73.7 -> 53.4` (**1.38x**) | `185.8 -> 124.6` (**1.49x**) |

At contexts up to top-k keys the logits are skipped and a layer costs `7.7 us` instead of `24.1 us` on the A100. With one or two rows the per-row Triton logits stay in use where they are as fast (the plan's `min_rows`); the selection serves every row count.

- **End-to-End 10-GPU Serving Impact (8x A100 80 GB PCIe + 2x RTX PRO 6000 Blackwell, Kimi K3.1 Pro, 384K context, 24 DSA layers):**
  - Decode, sum of the five stage forwards of a four-row step: `42.71 -> 42.63 ms` at 2K, `43.96 -> 43.45 ms` at 32K (`-1.2%`), `44.64 -> 44.26 ms` at 131K (`-0.8%`).
  - Cold prompts are repeatable: top-5 log probabilities bit-identical over 4 cold repeats at each of 20 prompt lengths from 1 to 32,768 tokens. With the stock top-k they differ from 2,049 tokens on (by up to `0.44`).
  - The prefill selection costs time: cold prefill about unchanged at 32K, about `+1%` at 131K and `+2%` at 380K. It has its own switch.

### SM80 / SM120 CUDA Prefill MQA Logits (`v5.3`)

- **Register-Pinned 1-Warp-Per-Row FP8 Prefill MQA Logits (`csrc/ga100_dsa_prefill_mqa.cu`):**
  - Each warp owns all 32 heads (`2` `m16` tiles) of one query row pinned in registers (`0` register spills on SM80, `16` query rows per CTA = `8x` less K-cache read traffic than Triton `BLOCK_M=2`), reusing every `ldmatrix.x4` load of K across 4 `mma.sync.m16n8k16` instructions (`2x` SMEM reuse), reducing all 32 heads in warp registers with zero shared-memory epilogue buffer, and writing coalesced `float2` logits with on-device `[ks, ke)` causal tile skipping.
  - Supports `(H, D)` in `{(32, 128), (64, 128), (16, 128), (32, 64), (16, 64)}` across both SM80 (A100 / CMP 170HX) and SM120 (RTX PRO 6000 Blackwell). Disable with `VLLM_GA100_TURBO_PREFILL_MQA=0`.
  - Exact numerical parity: `max_diff = 3.815e-6` vs FP32 Torch reference and Triton `_mqa_logits_kernel`, `100.0%` top-2048 recall on 32K prefill.

| GPU | Shape (`H=32, D=128`) | Stock Triton (`ms`) | **CUDA `1W_BM16_BN64` (`ms`)** | Throughput | Speedup |
|---|---|---:|---:|---:|---:|
| A100 80 GB PCIe (SM80) | `32K` (`M=1536, N=32768`) | 2.656 | **1.837** | **224.4 TFLOP/s** | **1.45x** |
| A100 80 GB PCIe (SM80) | `128K` (`M=768, N=129024`) | 5.266 | **3.541** | **229.3 TFLOP/s** | **1.49x** |
| A100 80 GB PCIe (SM80) | `380K` (`M=340, N=380000`) | 7.002 | **4.895** | **216.2 TFLOP/s** | **1.43x** |
| RTX PRO 6000 Blackwell (SM120) | `32K` (`M=1536, N=32768`) | 1.249 | **1.081** | **381.5 TFLOP/s** | **1.16x** |
| RTX PRO 6000 Blackwell (SM120) | `128K` (`M=768, N=129024`) | 3.375 | **2.573** | **315.4 TFLOP/s** | **1.31x** |
| RTX PRO 6000 Blackwell (SM120) | `380K` (`M=340, N=380000`) | 3.277 | **2.587** | **409.2 TFLOP/s** | **1.27x** |

  - **End-to-End 10-GPU Serving Impact (8x A100 80 GB PCIe + 2x RTX PRO 6000 Blackwell, 384K Context):** Deployed alongside fused dense prefill transforms and sparse prefill MLA, `15/15` exact prompt hash, output token ID, and prefix-cache matches across `32K`, `131K`, and `380K`:
    - Cold prefill: `32K` `9.63 -> 9.33 s` (`+3.3%`), `131K` `36.37 -> 34.81 s` (`+4.5%`), `380K` `118.85 -> 110.07 s` (`+8.0%`, `-8.79 s`).
    - Cached `380K` repeat / new question: `2.88 / 2.89 s -> 2.61 / 2.60 s` (`+10.1% / +11.3%`).
    - Matched 18-prompt short-context decode: `68.66 -> 70.13 tok/s` fresh (`+2.15%`), `78.83 -> 85.26 tok/s` warm (`+8.16%`, step latency `43.07 -> 42.59 ms`).
  - **Explicit Triton Tuning Preservation:** Both prefill and paged decode MQA hooks inspect extra positional/keyword tuning arguments and forward explicitly tuned calls directly to stock Triton while dispatching default calls to the CUDA operators.

### SM80 CUDA DSA Sparse Indexer & Fused RingFID + RMSNorm (`v5.1`)

- **SM80 CUDA FP8 Paged MQA Logits (`VLLM_GA100_TURBO=dsa` or `VLLM_GA100_TURBO=kimi` + `VLLM_GA100_TURBO_DSA_INDEXER=1`):**
  - Accelerates native multi-row (`[B, next_n, H, D]`, `next_n >= 3`) Triton `fp8_paged_mqa_logits` shapes where Triton pads `NEXT_N_P2` (`next_n >= 5` across all contexts; `next_n in {3, 4}` at `>= 64K`; `next_n <= 2` delegates to Triton `RAW_K=1`).
  - **Flattened serving layout (`[B, 1, H, D]`, `use_flattening=True`):** Cooperative 1x-dequant `sh_k_bf16` + on-device per-tile page-table auto-grouping beats stock flattened Triton `RAW_K=1` at `rows=8` (`168.5 vs 173.2 us` at `128K`, `293.5 vs 324.6 us` at `384K`; `0` index mismatches on both single-request and ragged shared-prefix multi-request batches), while smaller flattened batches (`rows < 8`) automatically stay on stock flattened Triton `RAW_K=1` (`104/117/184/212 us` vs `110/125/192/224 us`).
  - Exact numerical parity: `max_rel = 5.01e-07` across all 254 valid `e4m3` codes (including all 14 subnormals and `+-448.0`), `max_abs_diff = 3.052e-05` vs Triton `RAW_K=1` at `32K next_n=4`, and exact deterministic lowest-index boundary tie-breaking.
  - **A100 80 GB PCIe CUDA Graph Latency (`H=32, D=128, block=64, topk=2048`, `1,836 MHz` HBM2e, paired with vLLM `indexer_topk("persistent")`):**

| Context | `next_n` | Triton `RAW_K=1` Logits (`us`) | **CUDA `ldmatrix.x4` Logits (`us`)** | Logits Speedup | Full Logits + Top-K (`us`) | Full Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 32K | 5 | 76.70 | **36.00** | **2.13x** | 115.81 -> **66.38** | **1.74x** |
| 32K | 8 | 123.62 | **37.93** | **3.26x** | 152.64 -> **69.06** | **2.21x** |
| 128K | 3 | 67.50 | **54.60** | **1.24x** | 104.59 -> **91.83** | **1.14x** |
| 128K | 4 | 71.45 | **64.72** | **1.10x** | 108.83 -> **102.17** | **1.07x** |
| 128K | 5 | 246.93 | **81.94** | **3.01x** | 307.26 -> **121.22** | **2.53x** |
| 128K | 8 | 439.05 | **102.60** | **4.28x** | 484.35 -> **143.87** | **3.37x** |
| 384K | 3 | 187.02 | **154.99** | **1.21x** | 254.57 -> **222.39** | **1.14x** |
| 384K | 4 | 200.11 | **166.81** | **1.20x** | 268.23 -> **236.15** | **1.14x** |
| 384K | 5 | 702.14 | **208.14** | **3.37x** | 793.07 -> **280.94** | **2.82x** |
| 384K | 8 | 1,269.29 | **278.24** | **4.56x** | 1,387.32 -> **381.48** | **3.64x** |

- **Fused TP4 `RingFID_FP32` + Residual Add + RMSNorm (`ring_allreduce_rmsnorm_bf16`):**
  - Eliminates the post-AllReduce kernel launch and HBM round-trip by holding the updated residual in shared memory (`sh_h[1024]`) and computing RMSNorm inline with exact FP32 residual parity (`res_diff = 0.0`, `out_max <= 0.0020`).
  - **4x A100 80 GB PCIe Single-Socket Quad Rank-Max CUDA Graph Latency (vs separate `RingFID_FP32` + vLLM CUDA `fused_add_rms_norm`):**

| Shape | Separate `RingFID_FP32` + CUDA `fused_add_rms_norm` (`us`) | **Fused `RingFID_FP32+RMSNorm` (`us`)** | Speedup |
|---|---:|---:|---:|
| `1x3584` | 18.36 | **16.28** | **1.13x** |
| `4x3584` | 23.16 | **18.62** | **1.24x** |
| `4x7168` | 25.63 | **20.77** | **1.23x** |
| `5x7168` | 27.27 | **22.10** | **1.23x** |
| `8x7168` | 33.83 | **26.40** | **1.28x** |
| `12x7168` | 40.91 | **33.09** | **1.24x** |

## Building

Prerequisites: CUDA Toolkit (`nvcc`, `nvdisasm` with `sm_80`), `nasm`, Rust (`cargo`), Python 3.10+, and PyTorch matching your target vLLM container or virtualenv.

```bash
# Build SM80 SASS cubin (verified via nvdisasm + hazard checker), Rust runtime, CUDA kernels, and local PyTorch extension
make all

# Or build extensions inside both target Docker ABIs (vLLM 0.34 Py3.14 and vLLM 0.32 Py3.12)
make sass rust cuda ext-docker site
```

The assembled plugin tree lands in `build/site/vllm_ga100_turbo/`. Add `build/site` to `PYTHONPATH` (or install with `pip install --no-build-isolation -e .`).

## Usage

### Single GPU (Peak Decode)

```bash
PYTHONPATH=/path/to/build/site \
VLLM_GA100_TURBO=1 \
VLLM_GA100_TURBO_Q8_DENSE=1 \
VLLM_GA100_TURBO_MARLIN_MOE=1 \
vllm serve Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 \
  --dtype bfloat16 --quantization gptq_marlin \
  --attention-backend TRITON_ATTN
```

Use `--attention-backend FLASHINFER` instead of `TRITON_ATTN` when maximizing long-context prefill and `B=8` throughput.

### Homogeneous TP2 / TP4 (Single-Socket PCIe, Hybrid SASS + FlashInfer)

```bash
PYTHONPATH=/path/to/build/site \
VLLM_GA100_TURBO=1 \
VLLM_GA100_TURBO_Q8_DENSE=1 \
VLLM_GA100_TURBO_MARLIN_MOE=1 \
VLLM_GA100_TURBO_MAX_AR_TOKENS=2 \
VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 \
NCCL_P2P_LEVEL=SYS \
vllm serve Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 \
  --tensor-parallel-size 4 --dtype bfloat16 --quantization gptq_marlin \
  --attention-backend TRITON_ATTN
```

### Dual-Socket Mixed GA100 TP8 (A100 + CMP 170HX, Zero-Xid Safe Mode)

```bash
PYTHONPATH=/path/to/build/site \
VLLM_GA100_TURBO=1 \
VLLM_GA100_TURBO_Q8_DENSE=1 \
VLLM_GA100_TURBO_MARLIN_MOE=1 \
VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0 \
NCCL_P2P_DISABLE=1 \
vllm serve Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 \
  --tensor-parallel-size 8 --dtype bfloat16 --quantization gptq_marlin
```

### Kimi / Multi-NBIO PCIe Collective Mode (`TP2` / `TP4` / `TP8`, Zero Model-Kernel Override)

Hooks `Sm80CudaCommunicator` collectives only (leaving custom model quantization/attention kernels untouched):

```bash
PYTHONPATH=/path/to/build/site \
VLLM_GA100_TURBO=kimi \
NCCL_P2P_LEVEL=SYS \
vllm serve <model> --tensor-parallel-size 4 --dtype bfloat16
```

## Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `VLLM_GA100_TURBO` | `0` | Master plugin enable (`1` activates collectives and default decode hooks; `kimi` activates collective-only FP32-exact P2P Ring/RD/Hier2D hook for `Sm80CudaCommunicator`; `dsa` activates standalone SM80 CUDA DSA sparse indexer hook). |
| `VLLM_GA100_TURBO_DSA_INDEXER` | `0` | Enable the SM80 CUDA DSA sparse indexer inside `VLLM_GA100_TURBO=kimi` mode (`1` enables zero-regression smart dispatch for `next_n >= 5` and `next_n in {3, 4}` at `>= 64K`). |
| `VLLM_GA100_TURBO_DSA_FORCE` | `0` | Force SM80 CUDA DSA MQA logits across all `next_n >= 1` shapes regardless of context length (for benchmarking or parity checks). |
| `VLLM_GA100_TURBO_DSA_TOPK` | `0` | Use single-CTA page-pruned radix Top-K with inline tie-break instead of vLLM multi-CTA `indexer_topk` (`0` keeps parallel `indexer_topk`). |
| `VLLM_GA100_TURBO_P2P_RING` | `1` | Enable contention-free FP32-exact BAR1 P2P Ring/RD/Hier2D collectives on homogeneous GA100 PCIe quads/octads (`0` falls back to v4 SASS/sysmem). |
| `VLLM_GA100_TURBO_Q8_DENSE` | `0` | Quantize BF16 dense projections and LM head on load to FP16-scale `Q8_0` DP4A GEMV (`B<=VLLM_GA100_TURBO_Q8_MAX_B`). |
| `VLLM_GA100_TURBO_Q8_MAX_B` | `8` | Maximum token batch size routed to `Q8_0` DP4A dense and LM-head GEMV (`1..8`). |
| `VLLM_GA100_TURBO_Q8_ALL_SHAPES` | `1` | Enable `Q8_0` quantization across all eligible linear projection shapes. |
| `VLLM_GA100_TURBO_SHARED_FUSE` | `1` | Enable fused 2-launch Q8 shared-expert MLP (requires `VLLM_GA100_TURBO_Q8_DENSE=1`). |
| `VLLM_GA100_TURBO_GDN_FUSE` | `1` | Enable Qwen3.5 GDN split-2 decode projection fusion. |
| `VLLM_GA100_TURBO_MARLIN_MOE` | `0` | Enable `half2-LOP3` SM80 W4A16 Marlin MoE v3 decode kernel (`B<=VLLM_GA100_TURBO_MOE_MAX_B`). |
| `VLLM_GA100_TURBO_MOE_MAX_B` | `8` | Maximum token batch size routed to MoE v3 decode kernel (`1..16`). |
| `VLLM_GA100_TURBO_MOE_NOATOMIC` | `auto` | Control zero-atomic vs split-K atomic MoE v3 `w2` reduction (`auto`, `1`, `0`). |
| `VLLM_GA100_TURBO_BF16_GEMV` | `1` | Enable BF16 skinny decode GEMV (`N<=64` at `B=2..4`, all `N<=16384` at `B=1` when `Q8_0` is off). |
| `VLLM_GA100_TURBO_MAX_AR_TOKENS` | `auto` | Max decode tokens handled by SASS all-reduce before delegating to the fallback backend (`2` recommended when paired with FlashInfer PCIe IPC). |
| `VLLM_GA100_TURBO_TRANSPORT` | `auto` | Collective transport override (`auto`, `p2p`, `sysmem`). Mixed-GPU groups force `sysmem` automatically. |
| `VLLM_GA100_TURBO_MCTA_AR` | `0` | Opt-in 8-CTA cooperative SM80 SASS all-reduce (`0` keeps 1-CTA sysmem for `B=4..8` PCIe quads). |
| `VLLM_GA100_TURBO_EAGER_FUSE` | `0` | Eager 1-CTA fused AR + Gemma RMSNorm (`0` recommended on TP4 so standalone SASS AR pairs with FlashInfer RMSNorm). |
| `VLLM_GA100_TURBO_FUSE_RMS` | `1` | Register SM80 Inductor AR + RMSNorm fusion pass when `torch.compile` fusion is enabled. |

## Verification & Tests

- `make verify-sass` runs the SM80 SASS assembler/verifier unit suite and `nvdisasm` hazard audit.
- `tests/test_sm80_allreduce_parity.py` validates TP2/TP4/TP8 all-reduce numerical parity against PyTorch/NCCL.
- `tests/test_p2p_ring_and_kimi.py` validates topology ring planning, FP32-exact cancellation, real-activation parity, CUDA Graph replay, and `VLLM_GA100_TURBO=kimi` routing.
- `tests/test_dsa_indexer_and_fused_ring.py` validates SM80 CUDA DSA sparse indexer parity (strided BLHNC pages, all 254 `e4m3` codes, boundary tie-breaking, 32K/128K/384K CUDA Graphs vs Triton `RAW_K=1`) and TP4 fused `RingFID_FP32+RMSNorm`.
- `tests/test_sm80_decode_kernels.py` validates `Q8_0` dense, fused shared-expert, BF16 skinny GEMV, and `half2-LOP3` MoE v3 against reference FP16/Marlin outputs.
- `tests/bench_vllm_ab.py` and `tests/quality_gate.py` reproduce the end-to-end throughput and 60-item accuracy benchmarks.

## License

MIT License (see `LICENSE`). The Ampere NASM SASS macro headers (`sass/sass_sm80.inc`, `sass/sass_ext_sm80.inc`) and offline SM80 SASS verification toolchain (`tools/sass_toolchain/`) derive from `llm.asm` (MIT License, Copyright (c) 2026 Alexey Fateev).
