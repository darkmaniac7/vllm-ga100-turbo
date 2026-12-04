import torch, torch.nn.functional as F
import vllm_ga100_turbo.ops  # noqa: F401

def bench_graph(fn, reps=40, iters=20):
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
torch.manual_seed(0)
shapes = [
    ("gdn in_proj_qkvz TP1", 2048, 12288),
    ("gdn in_proj_qkvz TP4", 2048, 3072),
    ("gdn out_proj TP1", 4096, 2048),
    ("gdn out_proj TP4", 1024, 2048),
    ("attn qkv TP1", 2048, 9216),
    ("attn o_proj TP1", 4096, 2048),
    ("shared gate_up TP1", 2048, 1024),
    ("shared down TP1", 512, 2048),
    ("router gate", 2048, 256),
    ("lm_head TP1", 2048, 248320),
    ("lm_head TP4", 2048, 62080),
]
best = {}
for B in (1, 2, 4, 8):
    print(f"=== B={B} ===")
    for label, K, N in shapes:
        w = (torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02)
        x = torch.randn(B, K, device=dev, dtype=torch.bfloat16)
        q, s = torch.ops.ga100_turbo.q8_quantize_weight(w)
        ref = F.linear(x, w)
        t_ref = bench_graph(lambda: F.linear(x, w), reps=10 if N > 100000 else 40)
        res = []
        for rpc in (4, 8, 16, 32, 64):
            y = torch.ops.ga100_turbo.q8_gemv(x, q, s, None, rpc)
            t = bench_graph(lambda: torch.ops.ga100_turbo.q8_gemv(x, q, s, None, rpc), reps=10 if N > 100000 else 40)
            res.append((t, rpc, y))
        t_best, rpc_best, y = min(res, key=lambda r: r[0])
        rel = ((y.float() - ref.float()).norm() / ref.float().norm()).item()
        best[(label, B)] = rpc_best
        bytes_q = N * K + N * (K // 32) * 4
        print(f"  {label:22s} K={K:5d} N={N:6d} | bf16={t_ref:7.2f} us | q8={t_best:7.2f} us (rpc={rpc_best:2d}) "
              f"{t_ref / t_best:4.2f}x | {bytes_q / t_best / 1e3:6.0f} GB/s | rel_err={rel:.4f}")
print("BEST_RPC", {f"{k[0]}|{k[1]}": v for k, v in best.items()})
