#!/usr/bin/env python3
"""Parity and microbenchmark for SM80 Marlin W4A16 MoE, Marlin Linear, and BF16 Skinny GEMV."""
import time
import torch
import torch.nn.functional as F

from vllm.scalar_type import scalar_types
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
from vllm.model_executor.layers.quantization.utils.marlin_utils import get_marlin_workspace
import vllm._custom_ops as ops
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ga100_turbo import ops as _turbo_ops  # noqa: F401


def bench(fn, iters=200, warmup=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters


def test_bf16_gemv():
    print("\n=== 1. SM80 BF16 Skinny GEMV Parity & Speed (vs F.linear / cuBLASLt) ===")
    dev = "cuda:0"
    torch.manual_seed(42)
    for label, B, K, N in [
        ("shared_expert_gate B=1", 1, 2048, 1),
        ("in_proj_ba         B=1", 1, 2048, 32),
        ("router             B=1", 1, 2048, 256),
        ("shared_gate_up     B=1", 1, 2048, 1024),
        ("out_proj           B=1", 1, 4096, 2048),
        ("in_proj_qkvz TP1   B=1", 1, 2048, 12288),
        ("in_proj_qkvz TP4   B=1", 1, 2048, 3072),
        ("shared_expert_gate B=4", 4, 2048, 1),
        ("in_proj_ba         B=4", 4, 2048, 32),
        ("shared_gate_up     B=4", 4, 2048, 1024),
        ("in_proj_qkvz TP1   B=4", 4, 2048, 12288),
        ("in_proj_qkvz TP4   B=4", 4, 2048, 3072),
    ]:
        x = (torch.randn(B, K, device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
        w = (torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
        ref = F.linear(x, w)
        out = torch.ops.ga100_turbo.bf16_gemv(x, w, None)
        err = (out.float() - ref.float()).abs().max().item()
        assert err <= 0.0625, f"BF16 GEMV parity fail {label}: err={err}"
        t_ref = bench(lambda: F.linear(x, w))
        t_our = bench(lambda: torch.ops.ga100_turbo.bf16_gemv(x, w, None))
        print(f"  {label:24s} ({B}x{K}->{N:5d}) | max_err={err:.4f} | cuBLAS={t_ref:6.1f} us | Turbo={t_our:6.1f} us ({t_ref/t_our:4.2f}x)")


def test_marlin_linear():
    print("\n=== 2. SM80 Marlin W4A16 Dense Linear Parity & Speed (vs ops.marlin_gemm) ===")
    dev = "cuda:0"
    torch.manual_seed(123)
    ws = get_marlin_workspace(torch.device(dev))
    zp = torch.empty(0, dtype=torch.int, device=dev)
    for label, B, K, N in [
        ("GLM q_a_proj       B=1", 1, 4096, 1536),
        ("GLM o_proj TP4     B=1", 1, 4096, 4096),
        ("GLM dense_gu TP4   B=1", 1, 4096, 6144),
        ("GLM dense_gu TP4   B=4", 4, 4096, 6144),
    ]:
        w_fp = (torch.randn(K, N, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
        _, q_w, s = marlin_quantize(w_fp, scalar_types.uint4b8, 128)
        x = (torch.randn(B, K, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        ref = torch.ops.vllm.marlin_gemm(
            x, q_w, None, s, None, zp, ws,
            scalar_types.uint4b8.id, size_m=B, size_n=N, size_k=K,
            use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False,
        )
        out = torch.ops.ga100_turbo.marlin_linear_decode_bf16(x, q_w, s, None)
        err = (out.float() - ref.float()).abs().max().item()
        assert err <= 0.125, f"Marlin linear parity fail {label}: err={err}"
        t_ref = bench(lambda: torch.ops.vllm.marlin_gemm(
            x, q_w, None, s, None, zp, ws,
            scalar_types.uint4b8.id, size_m=B, size_n=N, size_k=K,
            use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False,
        ))
        t_our = bench(lambda: torch.ops.ga100_turbo.marlin_linear_decode_bf16(x, q_w, s, None))
        print(f"  {label:24s} ({B}x{K}->{N:5d}) | max_err={err:.4f} | Marlin={t_ref:6.1f} us | Turbo={t_our:6.1f} us ({t_ref/t_our:4.2f}x)")


def test_marlin_moe():
    print("\n=== 3. SM80 Marlin W4A16 Fused MoE Parity & Speed (vs stock fused_marlin_moe) ===")
    dev = "cuda:0"
    torch.manual_seed(777)
    E = 32
    top_k = 8
    for label, B, K, N in [
        ("Qwen3.5 TP1 (N=512) B=1", 1, 2048, 512),
        ("Qwen3.5 TP2 (N=256) B=1", 1, 2048, 256),
        ("Qwen3.5 TP4 (N=128) B=1", 1, 2048, 128),
        ("Qwen3.5 TP1 (N=512) B=4", 4, 2048, 512),
        ("Qwen3.5 TP4 (N=128) B=4", 4, 2048, 128),
        ("GLM-5.3 TP4 (N=512) B=1", 1, 4096, 512),
        ("GLM-5.3 TP4 (N=512) B=4", 4, 4096, 512),
    ]:
        w1_list, s1_list, w2_list, s2_list = [], [], [], []
        for _ in range(E):
            _, qw1, s1 = marlin_quantize(torch.randn(K, 2 * N, device=dev, dtype=torch.bfloat16) * 0.05, scalar_types.uint4b8, 128)
            _, qw2, s2 = marlin_quantize(torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05, scalar_types.uint4b8, 128)
            w1_list.append(qw1); s1_list.append(s1)
            w2_list.append(qw2); s2_list.append(s2)
        w1 = torch.stack(w1_list).contiguous()
        w1_s = torch.stack(s1_list).contiguous()
        w2 = torch.stack(w2_list).contiguous()
        w2_s = torch.stack(s2_list).contiguous()

        x = (torch.randn(B, K, device=dev, dtype=torch.bfloat16) * 0.3).contiguous()
        topk_ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(B)]).to(torch.int32).contiguous()
        topk_w = F.softmax(torch.randn(B, top_k, device=dev, dtype=torch.float32), dim=-1).contiguous()

        ref = fused_marlin_moe(
            x, w1, w2, None, None, w1_s, w2_s,
            topk_w, topk_ids, quant_type_id=scalar_types.uint4b8.id,
            apply_router_weight_on_input=False, global_num_experts=E,
            activation=MoEActivation.SILU,
        )
        inter = torch.empty((B * top_k, N), device=dev, dtype=torch.bfloat16)
        out = torch.empty((B, K), device=dev, dtype=torch.bfloat16)
        torch.ops.ga100_turbo.marlin_moe_decode_bf16(
            x, w1, w1_s, w2, w2_s, topk_ids, topk_w, inter, out, 0.0, False, True
        )
        torch.cuda.synchronize()
        err = (out.float() - ref.float()).abs().max().item()
        assert err <= 0.125, f"Marlin MoE parity fail {label}: err={err}"

        t_ref = bench(lambda: fused_marlin_moe(
            x, w1, w2, None, None, w1_s, w2_s,
            topk_w, topk_ids, quant_type_id=scalar_types.uint4b8.id,
            apply_router_weight_on_input=False, global_num_experts=E,
            activation=MoEActivation.SILU,
        ), iters=100, warmup=20)
        t_our = bench(lambda: torch.ops.ga100_turbo.marlin_moe_decode_bf16(
            x, w1, w1_s, w2, w2_s, topk_ids, topk_w, inter, out, 0.0, False, True
        ), iters=100, warmup=20)
        print(f"  {label:24s} | max_err={err:.4f} | StockMoE={t_ref:6.1f} us | TurboMoE={t_our:6.1f} us ({t_ref/t_our:4.2f}x)")


if __name__ == "__main__":
    test_bf16_gemv()
    test_marlin_linear()
    test_marlin_moe()
    print("\nALL SM80 DECODE KERNELS PARITY PASS!")
