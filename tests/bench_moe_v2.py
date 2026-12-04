import torch, torch.nn.functional as F
import vllm_ga100_turbo.ops  # noqa: F401
from vllm.scalar_type import scalar_types
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

def bench_graph(fn, reps=20, iters=10):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    torch.cuda.synchronize()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(iters):
        g.replay()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000.0 / (reps * iters)

dev = "cuda:0"
torch.manual_seed(7)
E, top_k = 256, 8
for label, K, N, Bs in [
    ("Qwen3.5 TP1 N=512", 2048, 512, (1, 2, 4, 8)),
    ("Qwen3.5 TP2 N=256", 2048, 256, (1, 4)),
    ("Qwen3.5 TP4 N=128", 2048, 128, (1, 4)),
    ("GLM-5.3 TP4 N=512", 4096, 512, (1, 4)),
]:
    w1_l, s1_l, w2_l, s2_l = [], [], [], []
    for _ in range(E):
        _, a1, b1 = marlin_quantize(torch.randn(K, 2 * N, device=dev, dtype=torch.bfloat16) * 0.05, scalar_types.uint4b8, 128)
        _, a2, b2 = marlin_quantize(torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05, scalar_types.uint4b8, 128)
        w1_l.append(a1); s1_l.append(b1); w2_l.append(a2); s2_l.append(b2)
    w1, s1 = torch.stack(w1_l).contiguous(), torch.stack(s1_l).contiguous()
    w2, s2 = torch.stack(w2_l).contiguous(), torch.stack(s2_l).contiguous()
    del w1_l, s1_l, w2_l, s2_l
    gu = torch.zeros((K // 128) * 8 * top_k * 2 * N, device=dev, dtype=torch.float32)
    oa = torch.zeros(8 * K + 32, device=dev, dtype=torch.float32)
    for B in Bs:
        x = torch.randn(B, K, device=dev, dtype=torch.bfloat16) * 0.3
        ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(B)]).to(torch.int32).contiguous()
        wts = F.softmax(torch.randn(B, top_k, device=dev), dim=-1).contiguous()
        out = torch.empty(B, K, device=dev, dtype=torch.bfloat16)
        ref = fused_marlin_moe(x, w1, w2, None, None, s1, s2, wts, ids, quant_type_id=scalar_types.uint4b8.id,
                               apply_router_weight_on_input=False, global_num_experts=E, activation=MoEActivation.SILU)
        torch.ops.ga100_turbo.moe_decode_v2(x, w1, s1, w2, s2, ids, wts, gu, oa, out, 0.0, False, True)
        torch.cuda.synchronize()
        err = (out.float() - ref.float()).abs().max().item()
        rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        torch.ops.ga100_turbo.moe_decode_v2(x, w1, s1, w2, s2, ids, wts, gu, oa, out, 0.0, False, True)
        err2 = (out.float() - ref.float()).abs().max().item()
        t_ref = bench_graph(lambda: fused_marlin_moe(x, w1, w2, None, None, s1, s2, wts, ids,
                            quant_type_id=scalar_types.uint4b8.id, apply_router_weight_on_input=False,
                            global_num_experts=E, activation=MoEActivation.SILU))
        t_v2 = bench_graph(lambda: torch.ops.ga100_turbo.moe_decode_v2(x, w1, s1, w2, s2, ids, wts, gu, oa, out, 0.0, False, True))
        print(f"  {label:20s} B={B} | max_err={err:.4f} rerun_err={err2:.4f} rel={rel:.4f} | stock={t_ref:6.2f} us | v2={t_v2:6.2f} us ({t_ref / t_v2:4.2f}x)")
    del w1, s1, w2, s2
    torch.cuda.empty_cache()
