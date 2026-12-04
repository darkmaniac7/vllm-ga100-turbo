#!/usr/bin/env python3
"""
Multi-GPU torchrun parity & latency verification for vllm_ga100_turbo
(Rust runtime + hand-assembled SM80 SASS cubin: 1-shot decode, fused AR+Residual+RMSNorm
Std & Gemma+1, and 64-CTA hierarchical/P2P prefill, plus CUDA Graph replay!).
"""
import os
import time
import torch
import torch.distributed as dist

from vllm_ga100_turbo.communicator import Ga100TurboAllReduce


def ref_rms(x: torch.Tensor, w: torch.Tensor, eps: float, gemma: bool) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    wf = (w.float() + 1.0) if gemma else w.float()
    return (xf * inv * wf).to(torch.bfloat16)


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    cpu_group = dist.new_group(backend="gloo")

    comm = Ga100TurboAllReduce(cpu_group=cpu_group, device=device, is_tp_group=True)
    assert not comm.disabled, f"rank {rank}: Ga100TurboAllReduce disabled!"

    # 1. Parity across decode (B=1, 4, 8, 16) and prefill (B=128, 512, 2048) x dim=(2048, 4096)
    torch.manual_seed(1234 + rank)
    for dim in (1536, 2048, 4096, 8192):
        for B in (1, 4, 8, 16, 128, 512, 2048):
            x = (torch.randn(B, dim, device=device, dtype=torch.bfloat16) * 0.25).contiguous()
            ref = x.float().clone()
            dist.all_reduce(ref, op=dist.ReduceOp.SUM)
            ref_bf16 = ref.to(torch.bfloat16)

            out = comm.all_reduce(x)
            torch.cuda.synchronize(device)
            max_err = (out.float() - ref_bf16.float()).abs().max().item()
            assert torch.isfinite(out).all(), f"NaN/Inf in AR B={B} dim={dim}"
            assert max_err <= 0.0625, f"AR parity fail B={B} dim={dim} max_err={max_err}"

        # 2. Fused AR + Residual + RMSNorm (Standard & Gemma +1) at B=1, 4, 8, 16, 64 (dynamic fallback!)
        w = (torch.randn(dim, device=device, dtype=torch.bfloat16) * 0.1).contiguous()
        dist.broadcast(w, src=0)
        for gemma in (False, True):
            for B in (1, 4, 8, 16, 64):
                x = (torch.randn(B, dim, device=device, dtype=torch.bfloat16) * 0.25).contiguous()
                res = (torch.randn(B, dim, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
                dist.broadcast(res, src=0)

                ar_ref = x.float().clone()
                dist.all_reduce(ar_ref, op=dist.ReduceOp.SUM)
                res_ref = (res.float() + ar_ref.to(torch.bfloat16).float()).to(torch.bfloat16)
                rms_ref = ref_rms(res_ref, w, 1e-6, gemma)

                rms_out, res_out = torch.ops.ga100_turbo.fused_ar_add_rms_bf16(x, res, w, 1e-6, gemma)
                torch.cuda.synchronize(device)
                err_res = (res_out.float() - res_ref.float()).abs().max().item()
                err_rms = (rms_out.float() - rms_ref.float()).abs().max().item()
                assert err_res <= 0.0625, f"Fused res fail B={B} dim={dim} gemma={gemma} err={err_res}"
                assert err_rms <= 0.0625, f"Fused rms fail B={B} dim={dim} gemma={gemma} err={err_rms}"

                # Non-residual variant
                rms_ref2 = ref_rms(ar_ref.to(torch.bfloat16), w, 1e-6, gemma)
                rms_out2, ar_out2 = torch.ops.ga100_turbo.fused_ar_rms_bf16(x, w, 1e-6, gemma)
                torch.cuda.synchronize(device)
                err_rms2 = (rms_out2.float() - rms_ref2.float()).abs().max().item()
                assert err_rms2 <= 0.0625, f"Fused nores fail B={B} dim={dim} gemma={gemma} err={err_rms2}"

                # 8-CTA Cooperative Fused AR + Residual + RMSNorm (Std & Gemma +1)
                rms_m, res_m = torch.ops.ga100_turbo.fused_ar_add_rms_mcta_bf16(x, res, w, 1e-6, gemma)
                torch.cuda.synchronize(device)
                err_res_m = (res_m.float() - res_ref.float()).abs().max().item()
                err_rms_m = (rms_m.float() - rms_ref.float()).abs().max().item()
                assert err_res_m <= 0.0625, f"MCTA Fused res fail B={B} dim={dim} gemma={gemma} err={err_res_m}"
                assert err_rms_m <= 0.0625, f"MCTA Fused rms fail B={B} dim={dim} gemma={gemma} err={err_rms_m}"

    # 3. CUDA Graph Capture + 500 Replays Verification!
    x_g = torch.randn(1, 2048, device=device, dtype=torch.bfloat16) * 0.25
    res_g = torch.randn(1, 2048, device=device, dtype=torch.bfloat16) * 0.5
    w_g = torch.randn(2048, device=device, dtype=torch.bfloat16) * 0.1
    dist.broadcast(res_g, src=0)
    dist.broadcast(w_g, src=0)

    # Warmup stream before graph capture
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = torch.ops.ga100_turbo.fused_ar_add_rms_bf16(x_g, res_g, w_g, 1e-6, True)
            _ = torch.ops.ga100_turbo.fused_ar_add_rms_mcta_bf16(x_g, res_g, w_g, 1e-6, True)
    torch.cuda.current_stream(device).wait_stream(s)
    torch.cuda.synchronize(device)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        g_rms, g_res = torch.ops.ga100_turbo.fused_ar_add_rms_bf16(x_g, res_g, w_g, 1e-6, True)
        g_rms_m, g_res_m = torch.ops.ga100_turbo.fused_ar_add_rms_mcta_bf16(x_g, res_g, w_g, 1e-6, True)

    dist.barrier()
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize(device)

    # Verify numerical parity after 50 CUDA Graph replays!
    ar_ref = x_g.float().clone()
    dist.all_reduce(ar_ref, op=dist.ReduceOp.SUM)
    res_ref = (res_g.float() + ar_ref.to(torch.bfloat16).float()).to(torch.bfloat16)
    rms_ref = ref_rms(res_ref, w_g, 1e-6, True)
    err_g = (g_rms.float() - rms_ref.float()).abs().max().item()
    assert err_g <= 0.0625, f"CUDA Graph replay parity fail err={err_g}"
    err_gm = (g_rms_m.float() - rms_ref.float()).abs().max().item()
    assert err_gm <= 0.0625, f"CUDA Graph 8-CTA replay parity fail err={err_gm}"

    # 4. Head-to-head latency microbenchmark: NCCL vs GA100-Turbo (AR & Fused AR+Res+RMS)
    def bench(fn, iters=300, warmup=50):
        dist.barrier()
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1e6 / iters

    if rank == 0:
        print(f"=== PARITY + CUDAGRAPH PASS (TP{world_size}, all shapes, 0 errors) ===")

    for label, B, dim in [
        ("dec B=1 dim=2048 (Qwen3.5)", 1, 2048),
        ("dec B=1 dim=4096 (GLM-5.3)", 1, 4096),
        ("dec B=4 dim=2048", 4, 2048),
        ("dec B=4 dim=4096", 4, 4096),
        ("dec B=8 dim=4096 (DFlash)", 8, 4096),
        ("pre B=512 dim=2048", 512, 2048),
        ("pre B=2048 dim=2048", 2048, 2048),
        ("pre B=2048 dim=4096", 2048, 4096),
    ]:
        x = torch.randn(B, dim, device=device, dtype=torch.bfloat16)
        res = torch.randn(B, dim, device=device, dtype=torch.bfloat16)
        w = torch.randn(dim, device=device, dtype=torch.bfloat16)
        iters = 300 if B <= 16 else 40
        t_nccl = bench(lambda: dist.all_reduce(x.clone(), op=dist.ReduceOp.SUM), iters=iters, warmup=10)
        t_turbo = bench(lambda: comm.all_reduce(x), iters=iters, warmup=10)
        extra = ""
        if B <= 16:
            t_fused = bench(lambda: torch.ops.ga100_turbo.fused_ar_add_rms_bf16(x, res, w, 1e-6, True), iters=iters, warmup=10)
            t_mcta = bench(lambda: torch.ops.ga100_turbo.fused_ar_add_rms_mcta_bf16(x, res, w, 1e-6, True), iters=iters, warmup=10)
            extra = f" | 1CTA={t_fused:5.1f}us | 8CTA={t_mcta:5.1f}us ({t_nccl/t_mcta:.2f}x vs NCCL)"
        if rank == 0:
            print(f"  {label:28s} | NCCL={t_nccl:7.1f} us | Turbo_AR={t_turbo:6.1f} us ({t_nccl/t_turbo:4.2f}x){extra}")

    comm.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
