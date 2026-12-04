#!/usr/bin/env python3
"""Parity and microbenchmark for SM80 Turbo v4 decode kernels:
  1. BF16 Skinny GEMV
  2. Marlin W4A16 Dense Linear
  3. Marlin W4A16 Fused MoE v3 (B=1..8, swiglu_limit=0.0 and 10.0, split/nosplit, atomic/noatomic)
  4. Q8_0 Dense & LM-Head GEMV (B=1..8)
  5. Fused 2-Launch Q8_0 Shared-Expert (Qwen3.5 gated) & Ungated MLP (GLM-5.3 swiglu_limit=10.0, B=1..8)
  6. Fused 1-Launch Q8_0 GDN QKVZ + ba Split-2 GEMV (Qwen3.5, B=1..8)
  7. Multi-CTA (8-CTA) SASS AR + RMSNorm (via torchrun; see test_sm80_allreduce_parity.py)
"""
import argparse
import inspect
import os
import time
import types
import torch
import torch.nn.functional as F


def _marlin_gemm_call_args(x, q_w, s, zp, ws, quant_type_id, B, N, K):
    from vllm.model_executor.layers.quantization.utils import marlin_utils

    params = inspect.signature(marlin_utils._marlin_gemm).parameters
    if "a_scales" in params:
        args = (x, q_w, None, s, None, None, zp, ws, quant_type_id)
    else:
        args = (x, q_w, None, s, None, zp, ws, quant_type_id)
    kwargs = dict(
        size_m=B,
        size_n=N,
        size_k=K,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )
    return args, kwargs


def _fused_marlin_moe_call_args(
    x, w1, w2, w1_s, w2_s, topk_w, topk_ids, quant_type_id, E, activation, act_cfg
):
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe

    params = inspect.signature(fused_marlin_moe).parameters
    args = (x, w1, w2, None, None, w1_s, w2_s, topk_w, topk_ids)
    kwargs = dict(
        quant_type_id=quant_type_id,
        apply_router_weight_on_input=False,
        global_num_experts=E,
        activation=activation,
    )
    if "a_scales" in params:
        kwargs["a_scales"] = None
    if "activation_config" in params:
        kwargs["activation_config"] = act_cfg
    return args, kwargs


def bench(fn, iters=200, warmup=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters


def test_cpu_hook_logic():
    """CPU-only verification of v4 hook helpers (no GPU required)."""
    from vllm_ga100_turbo import decode_hooks as dh

    # 1. _extract_moe_swiglu_params: clamp_limit (vLLM 0.32/0.34), limit fallback, alpha/beta guard
    m_glm = types.SimpleNamespace(
        activation_config=types.SimpleNamespace(clamp_limit=10.0, alpha=1.0, beta=0.0),
        moe_config=types.SimpleNamespace(swiglu_limit=10.0),
    )
    assert dh._extract_moe_swiglu_params(m_glm) == (True, 10.0)

    m_qwen = types.SimpleNamespace(
        activation_config=types.SimpleNamespace(clamp_limit=None, alpha=1.0, beta=0.0),
        moe_config=types.SimpleNamespace(swiglu_limit=None),
    )
    assert dh._extract_moe_swiglu_params(m_qwen) == (True, 0.0)

    m_oai = types.SimpleNamespace(
        activation_config=types.SimpleNamespace(clamp_limit=7.0, alpha=1.702, beta=1.0),
    )
    assert dh._extract_moe_swiglu_params(m_oai) == (False, 0.0)

    m_cfg_only = types.SimpleNamespace(
        activation_config=None,
        moe_config=types.SimpleNamespace(swiglu_limit=10.0, swiglu_alpha=None, swiglu_beta=None),
    )
    assert dh._extract_moe_swiglu_params(m_cfg_only) == (True, 10.0)

    # 2. _q8_use & _q8_rpc across B=1..8
    for b in range(1, 9):
        assert dh._q8_use(b, 4096, 38720, max_b=8, all_shapes=True)
    assert not dh._q8_use(9, 4096, 38720, max_b=8, all_shapes=True)
    assert not dh._q8_use(5, 4096, 38720, max_b=4, all_shapes=True)
    assert dh._q8_rpc(154880) == 64
    assert dh._q8_rpc(38720) == 32
    assert dh._q8_rpc(3072) == 8
    assert dh._q8_rpc(512) == 4

    # 3. _eager_fuse_mode parsing
    old = os.environ.get("VLLM_GA100_TURBO_EAGER_FUSE")
    try:
        for val, exp in [("0", "off"), ("1", "multi"), ("multi", "multi"), ("1cta", "1cta")]:
            os.environ["VLLM_GA100_TURBO_EAGER_FUSE"] = val
            assert dh._eager_fuse_mode() == exp, (val, dh._eager_fuse_mode(), exp)
    finally:
        if old is None:
            os.environ.pop("VLLM_GA100_TURBO_EAGER_FUSE", None)
        else:
            os.environ["VLLM_GA100_TURBO_EAGER_FUSE"] = old

    # 4. LoRA / unwrapped linear guard
    class _BaseLin:
        pass

    class _LoRALin(_BaseLin):
        pass

    clean = _BaseLin()
    assert dh._is_unwrapped_linear(clean, (_BaseLin,))
    sub_lora = _LoRALin()
    assert not dh._is_unwrapped_linear(sub_lora, (_BaseLin,))
    for attr in ("base_layer", "lora_a_stacked", "lora_b_stacked", "punica_wrapper", "active_lora_ids"):
        wrapped = _BaseLin()
        setattr(wrapped, attr, object())
        assert not dh._is_unwrapped_linear(wrapped, (_BaseLin,)), f"failed to reject {attr}"

    # 5. Qwen GDN 0.34 vs 0.32 signature compatibility gate
    class _Gdn032:
        def __init__(self):
            self.in_proj_qkvz = None

        def forward_cuda(self, hidden_states):
            return hidden_states

        def _output_projection(self, a, z):
            return a

        def split_ba(self, ba):
            return ba, ba

        def fix_query_key_value_ordering(self, q, ba):
            return q

    class _Gdn034(_Gdn032):
        def __init__(self):
            self._fused_gdn_gated_rms_norm = None

        def forward_cuda(self, hidden_states, qkvz_input=None):
            return hidden_states

    assert not dh._qwen_gdn_is_compatible(_Gdn032)
    assert dh._qwen_gdn_is_compatible(_Gdn034)

    # Verify live vLLM GDN class compatibility matches its actual forward_cuda signature
    gdn_cls = None
    try:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention as gdn_cls,
        )
    except ImportError:
        gdn_cls = None
    if gdn_cls is not None:
        has_qkvz_arg = "qkvz_input" in inspect.signature(gdn_cls.forward_cuda).parameters
        assert dh._qwen_gdn_is_compatible(gdn_cls) == has_qkvz_arg

    # 6. vLLM 0.32 & 0.34 signature binding for marlin_gemm & fused_marlin_moe
    marlin_mods = None
    try:
        from vllm.model_executor.layers.quantization.utils import marlin_utils
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
        from vllm.model_executor.layers.fused_moe.activation import ApplyMoEActivationConfig, MoEActivation
        marlin_mods = (marlin_utils, fused_marlin_moe, ApplyMoEActivationConfig, MoEActivation)
    except ImportError:
        marlin_mods = None
    if marlin_mods is not None:
        marlin_utils, fused_marlin_moe, ApplyMoEActivationConfig, MoEActivation = marlin_mods
        m_args, m_kwargs = _marlin_gemm_call_args(
            None, None, None, None, None, 0, 1, 128, 128
        )
        inspect.signature(marlin_utils._marlin_gemm).bind(*m_args, **m_kwargs)

        moe_args, moe_kwargs = _fused_marlin_moe_call_args(
            None, None, None, None, None, None, None, 0, 32,
            MoEActivation.SILU, ApplyMoEActivationConfig(clamp_limit=10.0),
        )
        inspect.signature(fused_marlin_moe).bind(*moe_args, **moe_kwargs)

    print("CPU hook logic unit tests PASS!")


def test_bf16_gemv():
    from vllm_ga100_turbo import ops as _turbo_ops  # noqa: F401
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
    from vllm.scalar_type import scalar_types
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
    from vllm.model_executor.layers.quantization.utils.marlin_utils import get_marlin_workspace
    from vllm_ga100_turbo import ops as _turbo_ops  # noqa: F401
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
        mg_args, mg_kwargs = _marlin_gemm_call_args(
            x, q_w, s, zp, ws, scalar_types.uint4b8.id, B, N, K
        )
        ref = torch.ops.vllm.marlin_gemm(*mg_args, **mg_kwargs)
        out = torch.ops.ga100_turbo.marlin_linear_decode_bf16(x, q_w, s, None)
        err = (out.float() - ref.float()).abs().max().item()
        assert err <= 0.125, f"Marlin linear parity fail {label}: err={err}"
        t_ref = bench(lambda: torch.ops.vllm.marlin_gemm(*mg_args, **mg_kwargs))
        t_our = bench(lambda: torch.ops.ga100_turbo.marlin_linear_decode_bf16(x, q_w, s, None))
        print(f"  {label:24s} ({B}x{K}->{N:5d}) | max_err={err:.4f} | Marlin={t_ref:6.1f} us | Turbo={t_our:6.1f} us ({t_ref/t_our:4.2f}x)")


def test_marlin_moe_v3():
    from vllm.scalar_type import scalar_types
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
    from vllm.model_executor.layers.fused_moe.activation import ApplyMoEActivationConfig, MoEActivation
    from vllm_ga100_turbo import ops as _turbo_ops  # noqa: F401
    print("\n=== 3. SM80 Marlin W4A16 MoE v3 Parity & Speed (B=1..8, swiglu_limit=0.0 & 10.0) ===")
    dev = "cuda:0"
    torch.manual_seed(777)
    E = 32
    top_k = 8
    cases = [
        ("Qwen3.5 TP4 N=128 B=1",      1, 2048, 128, 0.0,  True),
        ("Qwen3.5 TP4 N=128 B=4",      4, 2048, 128, 0.0,  True),
        ("Qwen3.5 TP4 N=128 B=8",      8, 2048, 128, 0.0,  True),
        ("Qwen3.5 TP1 N=512 B=1",      1, 2048, 512, 0.0,  False),
        ("Qwen3.5 TP1 N=512 B=5",      5, 2048, 512, 0.0,  True),
        ("Qwen3.5 TP1 N=512 B=8",      8, 2048, 512, 0.0,  True),
        ("GLM-5.3 TP4 N=512 B=1 c10",  1, 4096, 512, 10.0, False),
        ("GLM-5.3 TP4 N=512 B=4 c10",  4, 4096, 512, 10.0, True),
        ("GLM-5.3 TP4 N=512 B=7 c10",  7, 4096, 512, 10.0, True),
        ("GLM-5.3 TP4 N=512 B=8 c10",  8, 4096, 512, 10.0, True),
    ]
    w_cache = {}
    for label, B, K, N, lim, noatomic in cases:
        if (K, N) not in w_cache:
            w1_list, s1_list, w2_list, s2_list = [], [], [], []
            for _ in range(E):
                _, qw1, s1 = marlin_quantize(torch.randn(K, 2 * N, device=dev, dtype=torch.bfloat16) * 0.25, scalar_types.uint4b8, 128)
                _, qw2, s2 = marlin_quantize(torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05, scalar_types.uint4b8, 128)
                w1_list.append(qw1); s1_list.append(s1)
                w2_list.append(qw2); s2_list.append(s2)
            w_cache[(K, N)] = (
                torch.stack(w1_list).contiguous(),
                torch.stack(s1_list).contiguous(),
                torch.stack(w2_list).contiguous(),
                torch.stack(s2_list).contiguous(),
            )
        w1, w1_s, w2, w2_s = w_cache[(K, N)]
        # Use larger activation scale when lim > 0 to actually trigger swiglu_limit clamping!
        scale_x = 1.5 if lim > 0.0 else 0.3
        x = (torch.randn(B, K, device=dev, dtype=torch.bfloat16) * scale_x).contiguous()
        topk_ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(B)]).to(torch.int32).contiguous()
        topk_w = F.softmax(torch.randn(B, top_k, device=dev, dtype=torch.float32), dim=-1).contiguous()
        act_cfg = ApplyMoEActivationConfig(clamp_limit=lim if lim > 0.0 else None)

        moe_args, moe_kwargs = _fused_marlin_moe_call_args(
            x, w1, w2, w1_s, w2_s, topk_w, topk_ids,
            scalar_types.uint4b8.id, E, MoEActivation.SILU, act_cfg,
        )
        ref = fused_marlin_moe(*moe_args, **moe_kwargs)
        gu_acc = torch.zeros(B * top_k * 2 * N, device=dev, dtype=torch.float32)
        inter_h = torch.empty(B * top_k * N, device=dev, dtype=torch.float16)
        out_acc = torch.zeros(B * K, device=dev, dtype=torch.float32)
        out = torch.empty((B, K), device=dev, dtype=torch.bfloat16)
        torch.ops.ga100_turbo.moe_decode_v3(
            x, w1, w1_s, w2, w2_s, topk_ids, topk_w,
            gu_acc, inter_h, out_acc, out, lim, False, True, noatomic,
        )
        torch.cuda.synchronize()
        rel = (out.float() - ref.float()).abs().max().item() / max(1.0, ref.float().abs().max().item())
        assert rel <= 0.02, f"MoE v3 parity fail {label}: rel_err={rel}"

        t_ref = bench(lambda: fused_marlin_moe(*moe_args, **moe_kwargs), iters=80, warmup=20)
        t_our = bench(lambda: torch.ops.ga100_turbo.moe_decode_v3(
            x, w1, w1_s, w2, w2_s, topk_ids, topk_w,
            gu_acc, inter_h, out_acc, out, lim, False, True, noatomic,
        ), iters=80, warmup=20)
        print(f"  {label:28s} | rel_err={rel:.4f} | StockMoE={t_ref:6.1f} us | TurboV3={t_our:6.1f} us ({t_ref/t_our:4.2f}x)")


def test_q8_dense_b1_to_8():
    from vllm_ga100_turbo import ops as _turbo_ops  # noqa: F401
    from vllm_ga100_turbo.decode_hooks import _q8_rpc
    print("\n=== 4. SM80 Q8_0 Dense & LM-Head GEMV Parity & Speed (B=1..8) ===")
    dev = "cuda:0"
    torch.manual_seed(101)
    for label, B, K, N in [
        ("Qwen qkvz TP4      B=1", 1, 2048, 3072),
        ("Qwen qkvz TP4      B=5", 5, 2048, 3072),
        ("Qwen qkvz TP4      B=8", 8, 2048, 3072),
        ("GLM  o_proj TP4    B=8", 8, 4096, 4096),
        ("GLM  lm_head TP4   B=1", 1, 4096, 38720),
        ("GLM  lm_head TP4   B=7", 7, 4096, 38720),
        ("GLM  lm_head TP4   B=8", 8, 4096, 38720),
        ("Qwen router        B=8", 8, 2048, 256),
    ]:
        x = (torch.randn(B, K, device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
        w = (torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
        q, sc = torch.ops.ga100_turbo.q8_quantize_weight(w)
        rpc = _q8_rpc(N)
        ref = F.linear(x, w)
        out = torch.ops.ga100_turbo.q8_gemv(x, q, sc, None, rpc)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos >= 0.999, f"Q8 GEMV parity fail {label}: cos={cos}"
        t_ref = bench(lambda: F.linear(x, w), iters=100, warmup=20)
        t_our = bench(lambda: torch.ops.ga100_turbo.q8_gemv(x, q, sc, None, rpc), iters=100, warmup=20)
        print(f"  {label:24s} ({B}x{K}->{N:5d}) | cos={cos:.6f} | cuBLAS={t_ref:6.1f} us | Q8={t_our:6.1f} us ({t_ref/t_our:4.2f}x)")


def test_q8_shared_and_glm_mlp():
    from vllm_ga100_turbo import ops as _turbo_ops  # noqa: F401
    print("\n=== 5. SM80 Fused 2-Launch Q8 Shared-Expert (Qwen3.5) & Ungated MLP (GLM-5.3, B=1..8) ===")
    dev = "cuda:0"
    torch.manual_seed(202)
    for label, B, K, M, gated, lim in [
        ("Qwen3.5 shared B=1",       1, 2048, 512,  True,  0.0),
        ("Qwen3.5 shared B=5",       5, 2048, 512,  True,  0.0),
        ("Qwen3.5 shared B=8",       8, 2048, 512,  True,  0.0),
        ("GLM-5.3 shared B=1 c10",   1, 4096, 512,  False, 10.0),
        ("GLM-5.3 shared B=8 c10",   8, 4096, 512,  False, 10.0),
        ("GLM-5.3 dense  B=1 c10",   1, 4096, 3072, False, 10.0),
        ("GLM-5.3 dense  B=7 c10",   7, 4096, 3072, False, 10.0),
        ("GLM-5.3 dense  B=8 c10",   8, 4096, 3072, False, 10.0),
    ]:
        scale_x = 1.5 if lim > 0.0 else 0.25
        x = (torch.randn(B, K, device=dev, dtype=torch.bfloat16) * scale_x).contiguous()
        w_gu = (torch.randn(2 * M, K, device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
        w_dn = (torch.randn(K, M, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
        w_sg = (torch.randn(1, K, device=dev, dtype=torch.bfloat16) * 0.1).contiguous() if gated else None
        q_gu, s_gu = torch.ops.ga100_turbo.q8_quantize_weight(w_gu)
        q_dn, s_dn = torch.ops.ga100_turbo.q8_quantize_weight(w_dn)
        mid = torch.empty((B, M), device=dev, dtype=torch.bfloat16)
        sg = torch.empty((B,), device=dev, dtype=torch.float32) if gated else None

        # Reference
        gu = F.linear(x, w_gu).float()
        g, u = gu[:, :M], gu[:, M:]
        if lim > 0.0:
            g = g.clamp(max=lim)
            u = u.clamp(min=-lim, max=lim)
        h = (F.silu(g) * u).to(torch.bfloat16)
        ref = F.linear(h, w_dn)
        if gated:
            ref = (ref.float() * torch.sigmoid(F.linear(x, w_sg).float())).to(torch.bfloat16)

        out = torch.ops.ga100_turbo.q8_shared_expert(x, q_gu, s_gu, w_sg, q_dn, s_dn, mid, sg, lim)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos >= 0.998, f"Fused Q8 MLP parity fail {label}: cos={cos}"
        t_our = bench(lambda: torch.ops.ga100_turbo.q8_shared_expert(x, q_gu, s_gu, w_sg, q_dn, s_dn, mid, sg, lim), iters=100, warmup=20)
        print(f"  {label:24s} ({B}x{K}->{M:4d}) | cos={cos:.6f} | 2-launch Q8={t_our:6.1f} us")


def test_q8_gdn_split2():
    from vllm_ga100_turbo import ops as _turbo_ops  # noqa: F401
    from vllm_ga100_turbo.decode_hooks import _q8_rpc
    print("\n=== 6. SM80 Fused 1-Launch Q8 GDN QKVZ + ba Split-2 Parity & Speed (B=1..8) ===")
    dev = "cuda:0"
    torch.manual_seed(303)
    for label, B, K, n1, n2 in [
        ("Qwen3.5 GDN TP4 B=1", 1, 2048, 3072, 16),
        ("Qwen3.5 GDN TP4 B=4", 4, 2048, 3072, 16),
        ("Qwen3.5 GDN TP4 B=5", 5, 2048, 3072, 16),
        ("Qwen3.5 GDN TP4 B=8", 8, 2048, 3072, 16),
        ("Qwen3.5 GDN TP1 B=1", 1, 2048, 12288, 64),
        ("Qwen3.5 GDN TP1 B=8", 8, 2048, 12288, 64),
    ]:
        x = (torch.randn(B, K, device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
        w1 = (torch.randn(n1, K, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
        w2 = (torch.randn(n2, K, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
        q1, s1 = torch.ops.ga100_turbo.q8_quantize_weight(w1)
        q2, s2 = torch.ops.ga100_turbo.q8_quantize_weight(w2)
        q_cat = torch.cat([q1, q2], dim=0).contiguous()
        s_cat = torch.cat([s1, s2], dim=0).contiguous()
        rpc = _q8_rpc(n1 + n2)

        y1, y2 = torch.ops.ga100_turbo.q8_gemv_split2(x, q_cat, s_cat, n1, rpc)
        assert y1.is_contiguous() and y2.is_contiguous()
        assert y1.shape == (B, n1) and y2.shape == (B, n2)

        ref1 = torch.ops.ga100_turbo.q8_gemv(x, q1, s1, None, _q8_rpc(n1))
        ref2 = torch.ops.ga100_turbo.q8_gemv(x, q2, s2, None, _q8_rpc(n2))
        err1 = (y1.float() - ref1.float()).abs().max().item()
        err2 = (y2.float() - ref2.float()).abs().max().item()
        assert err1 == 0.0 and err2 <= 0.0625, f"GDN split2 fail {label}: err1={err1} err2={err2}"

        t_sep = bench(lambda: (
            torch.ops.ga100_turbo.q8_gemv(x, q1, s1, None, _q8_rpc(n1)),
            torch.ops.ga100_turbo.bf16_gemv(x, w2, None),
        ), iters=100, warmup=20)
        t_fus = bench(lambda: torch.ops.ga100_turbo.q8_gemv_split2(x, q_cat, s_cat, n1, rpc), iters=100, warmup=20)
        print(f"  {label:22s} | err=({err1:.4f},{err2:.4f}) | 2-launch={t_sep:5.1f} us | 1-launch={t_fus:5.1f} us ({t_sep/t_fus:4.2f}x)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-only", action="store_true", help="Run only CPU hook unit checks")
    args = ap.parse_args()

    test_cpu_hook_logic()
    if args.cpu_only:
        raise SystemExit(0)

    test_bf16_gemv()
    test_marlin_linear()
    test_marlin_moe_v3()
    test_q8_dense_b1_to_8()
    test_q8_shared_and_glm_mlp()
    test_q8_gdn_split2()
    print("\nALL SM80 TURBO V4 DECODE KERNELS PARITY PASS!")
