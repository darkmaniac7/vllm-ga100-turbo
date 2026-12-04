#!/usr/bin/env python3
"""
Multi-GPU torchrun parity & latency verification for vllm_ga100_turbo
(Rust runtime + hand-assembled SM80 SASS cubin: 1-shot decode, 8-CTA cooperative
fused AR+Residual+RMSNorm Std & Gemma+1, exact RNE-before-residual cancellation
on both 1-CTA and 8-CTA, 64-CTA hierarchical/P2P prefill, dynamic-input CUDA Graph
replay, and per-transport 32-bit epoch rollover).
"""
import os
import time
import torch
import torch.distributed as dist

from vllm_ga100_turbo.communicator import Ga100TurboAllReduce
from vllm_ga100_turbo.ops import _C


def ref_rms(x: torch.Tensor, w: torch.Tensor, eps: float, gemma: bool) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    wf = (w.float() + 1.0) if gemma else w.float()
    return (xf * inv * wf).to(torch.bfloat16)


def gather_dispatch_paths(handle: int, world_size: int, cpu_group) -> list[str]:
    local_path, _, _ = _C.get_dispatch_info(handle)
    paths: list[str] = [""] * world_size
    dist.all_gather_object(paths, local_path, group=cpu_group)
    return paths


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

    # Negotiate & verify TP-wide MIN cooperative block capacity across all ranks
    _, local_coop_sys, local_coop_p2p = _C.get_dispatch_info(comm.handle)
    caps_t = torch.tensor([local_coop_sys, local_coop_p2p], device=device, dtype=torch.int64)
    dist.all_reduce(caps_t, op=dist.ReduceOp.MIN)
    coop_sys, coop_p2p = int(caps_t[0].item()), int(caps_t[1].item())
    _C.set_coop_caps(comm.handle, coop_sys, coop_p2p)
    _, eff_sys, eff_p2p = _C.get_dispatch_info(comm.handle)
    assert (eff_sys, eff_p2p) == (coop_sys, coop_p2p), (
        f"rank {rank}: coop cap mismatch local={(eff_sys, eff_p2p)} != min={(coop_sys, coop_p2p)}"
    )

    def expected_mcta_cap(batch_size: int) -> int:
        use_p2p = batch_size <= comm.p2p_decode_max
        return coop_p2p if use_p2p else coop_sys

    # 1. Parity across decode (B=1, 4, 8, 16) and prefill (B=128, 512, 2048) x dim=(1536, 2048, 4096, 8192)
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

        # 2. Fused AR + Residual + RMSNorm (Standard & Gemma +1) at B=1, 4, 8, 16, 64 (dynamic fallback)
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

                # Explicit 1-CTA Fused AR + Residual + RMSNorm
                rms_out, res_out = torch.ops.ga100_turbo.fused_ar_add_rms_1cta_bf16(x, res, w, 1e-6, gemma)
                torch.cuda.synchronize(device)
                if B <= 16:
                    p1_all = gather_dispatch_paths(comm.handle, world_size, cpu_group)
                    assert len(set(p1_all)) == 1 and p1_all[0].startswith("1cta_"), (
                        f"1CTA dispatch mismatch B={B} dim={dim}: {p1_all}"
                    )
                err_res = (res_out.float() - res_ref.float()).abs().max().item()
                err_rms = (rms_out.float() - rms_ref.float()).abs().max().item()
                assert err_res <= 0.0625, f"1CTA Fused res fail B={B} dim={dim} gemma={gemma} err={err_res}"
                assert err_rms <= 0.0625, f"1CTA Fused rms fail B={B} dim={dim} gemma={gemma} err={err_rms}"

                # Non-residual variant
                rms_ref2 = ref_rms(ar_ref.to(torch.bfloat16), w, 1e-6, gemma)
                rms_out2, _ = torch.ops.ga100_turbo.fused_ar_rms_bf16(x, w, 1e-6, gemma)
                torch.cuda.synchronize(device)
                err_rms2 = (rms_out2.float() - rms_ref2.float()).abs().max().item()
                assert err_rms2 <= 0.0625, f"Fused nores fail B={B} dim={dim} gemma={gemma} err={err_rms2}"

                # Explicit 8-CTA Cooperative Fused AR + Residual + RMSNorm (Std & Gemma +1)
                rms_m, res_m = torch.ops.ga100_turbo.fused_ar_add_rms_mcta_bf16(x, res, w, 1e-6, gemma)
                torch.cuda.synchronize(device)
                if B <= 16:
                    pm_all = gather_dispatch_paths(comm.handle, world_size, cpu_group)
                    assert len(set(pm_all)) == 1, f"MCTA rank dispatch divergence B={B} dim={dim}: {pm_all}"
                    if expected_mcta_cap(B) >= 8 * B:
                        assert pm_all[0].startswith("mcta_"), (
                            f"Expected 8-CTA dispatch for B={B} (coop_cap={expected_mcta_cap(B)}), got {pm_all}"
                        )
                    else:
                        assert pm_all[0].startswith("1cta_"), (
                            f"Expected 1-CTA fallback for B={B} (coop_cap={expected_mcta_cap(B)}), got {pm_all}"
                        )
                err_res_m = (res_m.float() - res_ref.float()).abs().max().item()
                err_rms_m = (rms_m.float() - rms_ref.float()).abs().max().item()
                assert err_res_m <= 0.0625, f"MCTA Fused res fail B={B} dim={dim} gemma={gemma} err={err_res_m}"
                assert err_rms_m <= 0.0625, f"MCTA Fused rms fail B={B} dim={dim} gemma={gemma} err={err_rms_m}"

    # 2B. Exact RNE-Before-Residual Cancellation Parity on BOTH 1-CTA and 8-CTA
    #     (rank0=256, rank1=1, residual=-256 -> rne_bf16(257)=256 -> res_out==0, rms_out==0)
    if world_size >= 2:
        for dim in (2048, 4096):
            for gemma in (False, True):
                val = 256.0 if rank == 0 else (1.0 if rank == 1 else 0.0)
                x_c = torch.full((1, dim), val, device=device, dtype=torch.bfloat16)
                res_c = torch.full((1, dim), -256.0, device=device, dtype=torch.bfloat16)
                w_c = torch.ones(dim, device=device, dtype=torch.bfloat16)

                rms_1, res_1 = torch.ops.ga100_turbo.fused_ar_add_rms_1cta_bf16(x_c, res_c, w_c, 1e-6, gemma)
                torch.cuda.synchronize(device)
                assert res_1.float().abs().max().item() == 0.0, (
                    f"1-CTA RNE-before-residual cancellation fail dim={dim} gemma={gemma}: "
                    f"max_res={res_1.float().abs().max().item()}"
                )
                assert rms_1.float().abs().max().item() == 0.0, (
                    f"1-CTA RNE-before-residual RMS fail dim={dim} gemma={gemma}: "
                    f"max_rms={rms_1.float().abs().max().item()}"
                )

                rms_m, res_m = torch.ops.ga100_turbo.fused_ar_add_rms_mcta_bf16(x_c, res_c, w_c, 1e-6, gemma)
                torch.cuda.synchronize(device)
                assert res_m.float().abs().max().item() == 0.0, (
                    f"8-CTA RNE-before-residual cancellation fail dim={dim} gemma={gemma}: "
                    f"max_res={res_m.float().abs().max().item()}"
                )
                assert rms_m.float().abs().max().item() == 0.0, (
                    f"8-CTA RNE-before-residual RMS fail dim={dim} gemma={gemma}: "
                    f"max_rms={rms_m.float().abs().max().item()}"
                )

    # 3. CUDA Graph Capture + 50 Changing-Input Replays Verification
    x_g = torch.randn(1, 2048, device=device, dtype=torch.bfloat16) * 0.25
    res_g = torch.randn(1, 2048, device=device, dtype=torch.bfloat16) * 0.5
    w_g = torch.randn(2048, device=device, dtype=torch.bfloat16) * 0.1
    dist.broadcast(res_g, src=0)
    dist.broadcast(w_g, src=0)

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = torch.ops.ga100_turbo.fused_ar_add_rms_1cta_bf16(x_g, res_g, w_g, 1e-6, True)
            _ = torch.ops.ga100_turbo.fused_ar_add_rms_mcta_bf16(x_g, res_g, w_g, 1e-6, True)
    torch.cuda.current_stream(device).wait_stream(s)
    torch.cuda.synchronize(device)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        g_rms_1, g_res_1 = torch.ops.ga100_turbo.fused_ar_add_rms_1cta_bf16(x_g, res_g, w_g, 1e-6, True)
        g_rms_m, g_res_m = torch.ops.ga100_turbo.fused_ar_add_rms_mcta_bf16(x_g, res_g, w_g, 1e-6, True)

    dist.barrier()
    first_res_m = None
    for step in range(50):
        gen = torch.Generator(device=device).manual_seed(9000 + step * 31 + rank)
        x_step = torch.randn(1, 2048, generator=gen, device=device, dtype=torch.bfloat16) * 0.25
        gen_r = torch.Generator(device=device).manual_seed(7000 + step * 17)
        res_step = torch.randn(1, 2048, generator=gen_r, device=device, dtype=torch.bfloat16) * 0.5
        x_g.copy_(x_step)
        res_g.copy_(res_step)
        g.replay()
        if step in (0, 1, 2, 17, 49):
            torch.cuda.synchronize(device)
            ar_ref = x_g.float().clone()
            dist.all_reduce(ar_ref, op=dist.ReduceOp.SUM)
            res_ref = (res_g.float() + ar_ref.to(torch.bfloat16).float()).to(torch.bfloat16)
            rms_ref = ref_rms(res_ref, w_g, 1e-6, True)
            err_1 = (g_rms_1.float() - rms_ref.float()).abs().max().item()
            err_m = (g_rms_m.float() - rms_ref.float()).abs().max().item()
            err_rm = (g_res_m.float() - res_ref.float()).abs().max().item()
            assert err_1 <= 0.0625, f"CUDA Graph 1CTA replay step={step} fail err={err_1}"
            assert err_m <= 0.0625, f"CUDA Graph 8CTA replay step={step} fail err={err_m}"
            assert err_rm <= 0.0625, f"CUDA Graph 8CTA res step={step} fail err={err_rm}"
            if step == 0:
                first_res_m = g_res_m.clone()
            elif step == 49:
                delta = (g_res_m.float() - first_res_m.float()).abs().max().item()
                assert delta > 0.1, f"CUDA Graph output did not change across inputs: delta={delta}"

    # 3B. Wrap-Safe 32-Bit Epoch Rollover & Per-Transport Domain Independence
    #     Seed sysmem & P2P independently across 0xFFFFFFF0 -> 0x00000010 (eager + CUDA Graph)
    torch.cuda.synchronize(device)
    dist.barrier()
    _C.set_mcta_seq_for_test(comm.handle, 0xFFFFFFF0, 0xFFFFFFF0)
    torch.cuda.synchronize(device)
    dist.barrier()

    w_wrap = torch.ones(2048, device=device, dtype=torch.bfloat16) * 0.1
    for step in range(32):
        gen = torch.Generator(device=device).manual_seed(50000 + step * 13 + rank)
        x_w = torch.randn(1, 2048, generator=gen, device=device, dtype=torch.bfloat16) * 0.25
        gen_r = torch.Generator(device=device).manual_seed(60000 + step * 19)
        res_w = torch.randn(1, 2048, generator=gen_r, device=device, dtype=torch.bfloat16) * 0.5
        ar_ref = x_w.float().clone()
        dist.all_reduce(ar_ref, op=dist.ReduceOp.SUM)
        res_ref = (res_w.float() + ar_ref.to(torch.bfloat16).float()).to(torch.bfloat16)
        rms_ref = ref_rms(res_ref, w_wrap, 1e-6, True)
        rms_m, res_m = torch.ops.ga100_turbo.fused_ar_add_rms_mcta_bf16(x_w, res_w, w_wrap, 1e-6, True)
        torch.cuda.synchronize(device)
        if step == 0 and expected_mcta_cap(1) >= 8:
            pm_wrap = gather_dispatch_paths(comm.handle, world_size, cpu_group)
            assert len(set(pm_wrap)) == 1 and pm_wrap[0].startswith("mcta_"), (
                f"Rollover test did not execute 8-CTA on all ranks: {pm_wrap}"
            )
        assert (res_m.float() - res_ref.float()).abs().max().item() <= 0.0625, f"Eager wrap res fail step={step}"
        assert (rms_m.float() - rms_ref.float()).abs().max().item() <= 0.0625, f"Eager wrap rms fail step={step}"

    # Verify independent transport domains (>2^31 offset between sysmem and P2P) and graph wrap on BOTH
    for phase, (seed_sys, seed_p2p) in enumerate(((0xFFFFFFF8, 0x00000004), (0x00000004, 0xFFFFFFF8))):
        _C.set_mcta_seq_for_test(comm.handle, seed_sys, seed_p2p)
        torch.cuda.synchronize(device)
        dist.barrier()
        for step in range(16):
            gen = torch.Generator(device=device).manual_seed(70000 + phase * 1000 + step * 23 + rank)
            x_g.copy_(torch.randn(1, 2048, generator=gen, device=device, dtype=torch.bfloat16) * 0.25)
            gen_r = torch.Generator(device=device).manual_seed(80000 + phase * 1000 + step * 29)
            res_g.copy_(torch.randn(1, 2048, generator=gen_r, device=device, dtype=torch.bfloat16) * 0.5)
            g.replay()
            torch.cuda.synchronize(device)
            ar_ref = x_g.float().clone()
            dist.all_reduce(ar_ref, op=dist.ReduceOp.SUM)
            res_ref = (res_g.float() + ar_ref.to(torch.bfloat16).float()).to(torch.bfloat16)
            rms_ref = ref_rms(res_ref, w_g, 1e-6, True)
            assert (g_rms_m.float() - rms_ref.float()).abs().max().item() <= 0.0625, (
                f"Graph wrap rms fail phase={phase} step={step}"
            )

    # 4. Head-to-head latency microbenchmark: NCCL vs GA100-Turbo (AR, explicit 1CTA, explicit 8CTA)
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
        print(
            f"=== PARITY + CANCELLATION(1CTA+8CTA) + DYNAMIC CUDAGRAPH + DUAL-DOMAIN WRAP PASS "
            f"(TP{world_size}, min_coop_blocks sys={coop_sys} p2p={coop_p2p}, 0 errors) ==="
        )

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
            t_1cta = bench(
                lambda: torch.ops.ga100_turbo.fused_ar_add_rms_1cta_bf16(x, res, w, 1e-6, True),
                iters=iters,
                warmup=10,
            )
            p1_all = gather_dispatch_paths(comm.handle, world_size, cpu_group)
            assert len(set(p1_all)) == 1 and p1_all[0].startswith("1cta_"), (
                f"Expected uniform 1cta dispatch across all ranks, got {p1_all}"
            )
            p_1cta = p1_all[0]

            t_mcta = bench(
                lambda: torch.ops.ga100_turbo.fused_ar_add_rms_mcta_bf16(x, res, w, 1e-6, True),
                iters=iters,
                warmup=10,
            )
            pm_all = gather_dispatch_paths(comm.handle, world_size, cpu_group)
            assert len(set(pm_all)) == 1, f"Divergent MCTA dispatch across ranks: {pm_all}"
            p_mcta = pm_all[0]
            if expected_mcta_cap(B) >= 8 * B:
                assert p_mcta.startswith("mcta_"), (
                    f"Expected mcta_* dispatch across all ranks for B={B} (min_coop={expected_mcta_cap(B)}), got {pm_all}"
                )
                mcta_tag = f"8CTA[{p_mcta}]"
            else:
                assert p_mcta.startswith("1cta_"), (
                    f"Expected 1cta_* fallback across all ranks for B={B} (min_coop={expected_mcta_cap(B)}), got {pm_all}"
                )
                mcta_tag = f"FALLBACK_1CTA[{p_mcta}]"
            extra = (
                f" | 1CTA[{p_1cta}]={t_1cta:5.1f}us"
                f" | {mcta_tag}={t_mcta:5.1f}us ({t_nccl/t_mcta:.2f}x vs NCCL)"
            )
        if rank == 0:
            print(f"  {label:28s} | NCCL={t_nccl:7.1f} us | Turbo_AR={t_turbo:6.1f} us ({t_nccl/t_turbo:4.2f}x){extra}")

    comm.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
