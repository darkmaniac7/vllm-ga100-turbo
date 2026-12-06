#!/usr/bin/env python3
"""Verification and CUDA Graph benchmark for:
1. SM80 CUDA fp8_paged_mqa_logits + exact page-pruned radix top-k (vs Triton RAW_K=1 + PyTorch reference + indexer_topk)
2. Fused RingFID_FP32 + Residual Add + RMSNorm (vs separate RingFID_FP32 + FP32-exact RMSNorm)
"""

from __future__ import annotations

import os
import sys
import torch
import torch.distributed as dist


def _torch_ref_paged_mqa(q_u8, kv_cache, weights, ctx, block_tables, max_model_len, page_bytes):
    B, next_n, H, D = q_u8.shape
    block_size = kv_cache.shape[1]
    qf = q_u8.view(torch.float8_e4m3fn).float()
    out = torch.full((B * next_n, max_model_len), float("-inf"), dtype=torch.float32, device=q_u8.device)
    for b in range(B):
        limit = int(ctx[b].max().item())
        if limit <= 0:
            continue
        npages = (limit + block_size - 1) // block_size
        pages = block_tables[b, :npages].tolist()
        k_list, s_list = [], []
        for p in pages:
            pg = kv_cache[p].reshape(-1).contiguous()
            k_bytes = pg[: block_size * D].view(torch.float8_e4m3fn).float().view(block_size, D)
            s_vals = pg[block_size * D : block_size * (D + 4)].view(torch.float32)
            k_list.append(k_bytes)
            s_list.append(s_vals)
        kb = torch.cat(k_list, dim=0)
        sb = torch.cat(s_list, dim=0)
        L = kb.shape[0]
        score = torch.matmul(qf[b].reshape(next_n * H, D), kb.t()).view(next_n, H, L)
        w = weights[b * next_n : (b + 1) * next_n].float()
        s = (score.relu_() * w.unsqueeze(-1)).sum(dim=1) * sb[None, :]
        kidx = torch.arange(L, device=q_u8.device, dtype=torch.int32)
        s = s.masked_fill_(kidx[None, :] >= ctx[b][:, None], float("-inf"))
        L = min(L, max_model_len)
        out[b * next_n : (b + 1) * next_n, :L] = s[:, :L]
    return out


def _ref_topk_tiefix(logits, ctx_flat, topk):
    """Exact reference top-k with lowest-index boundary tie-breaking."""
    num_rows = logits.shape[0]
    out = torch.full((num_rows, topk), -1, dtype=torch.int32, device=logits.device)
    for r in range(num_rows):
        L = int(ctx_flat[r].item())
        if L <= 0:
            continue
        if L <= topk:
            out[r, :L] = torch.arange(L, dtype=torch.int32, device=logits.device)
            continue
        v_cpu = logits[r, :L].cpu().tolist()
        order = sorted(range(L), key=lambda i: (-v_cpu[i], i))[:topk]
        out[r] = torch.tensor(order, dtype=torch.int32, device=logits.device)
    return out


def bench_cg_us(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def test_dsa_indexer_gpu():
    from vllm_ga100_turbo.dsa_indexer import fp8_paged_mqa_logits_fast, dsa_paged_mqa_topk_fast
    device = torch.device("cuda:0")
    torch.manual_seed(42)

    for H, D in [(32, 128), (16, 64)]:
        block_size = 64
        num_blocks = 80
        raw_page = block_size * (D + 4)
        page_stride = raw_page + 512  # deliberately strided BLHNC layout
        backing = torch.zeros((num_blocks, page_stride), dtype=torch.uint8, device=device)
        k_e4m3 = (torch.randn((num_blocks, block_size * D), device=device) * 1.5).to(torch.float8_e4m3fn)
        backing[:, : block_size * D] = k_e4m3.view(torch.uint8)
        scales = torch.empty((num_blocks, block_size), dtype=torch.float32, device=device).uniform_(0.05, 2.0)
        backing[:, block_size * D : raw_page] = scales.view(torch.uint8).reshape(num_blocks, block_size * 4)
        kv_cache = backing[:, :raw_page].view(num_blocks, block_size, D + 4)

        for next_n in (1, 3, 4, 5, 8):
            B = 2
            max_model_len = num_blocks * block_size
            q_u8 = (torch.randn((B, next_n, H, D), device=device) * 1.5).to(torch.float8_e4m3fn).view(torch.uint8)
            weights = torch.randn((B * next_n, H), dtype=torch.float32, device=device) * 0.25
            ctx = torch.tensor(
                [[min(max_model_len, 4117 - (next_n - 1 - t)) for t in range(next_n)],
                 [min(max_model_len, 2500 - (next_n - 1 - t)) for t in range(next_n)]],
                dtype=torch.int32, device=device,
            )
            bt = torch.stack([
                torch.randperm(num_blocks, dtype=torch.int32, device=device),
                torch.randperm(num_blocks, dtype=torch.int32, device=device),
            ])

            ref = _torch_ref_paged_mqa(q_u8, kv_cache, weights, ctx, bt, max_model_len, page_stride)
            got, pmax, pmin = fp8_paged_mqa_logits_fast(
                q_u8, kv_cache, weights, ctx, bt, max_model_len, page_bytes=page_stride, emit_page_bounds=True
            )
            max_abs = 0.0
            max_rel = 0.0
            for b in range(B):
                for t in range(next_n):
                    r = b * next_n + t
                    L = int(ctx[b, t].item())
                    diff = (got[r, :L] - ref[r, :L]).abs()
                    ma = float(diff.max().item())
                    mr = float((diff / ref[r, :L].abs().clamp_min(1e-5)).max().item())
                    max_abs = max(max_abs, ma)
                    max_rel = max(max_rel, mr)
                    vis_end = ((L + 63) // 64) * 64
                    if L < vis_end:
                        assert torch.isneginf(got[r, L:vis_end]).all(), f"expected -inf at [{L},{vis_end})"
            assert max_rel < 5e-3 or max_abs < 1e-2, f"H={H} D={D} next_n={next_n} max_abs={max_abs} max_rel={max_rel}"

            topk = 2048
            out_idx = torch.full((B * next_n, topk), -1, dtype=torch.int32, device=device)
            torch.ops.ga100_turbo.dsa_block_pruned_topk(got, pmax, pmin, ctx.reshape(-1), out_idx, topk)
            ref_idx = _ref_topk_tiefix(got, ctx.reshape(-1), topk)
            for r in range(B * next_n):
                s_got = set(out_idx[r].cpu().tolist())
                s_ref = set(ref_idx[r].cpu().tolist())
                assert s_got == s_ref, f"Top-k set mismatch H={H} D={D} next_n={next_n} row={r}: diff={len(s_got ^ s_ref)}"
        print(f"  [PASS] DSA indexer H={H} D={D} strided BLHNC logits + exact pruned top-2048 (next_n=1,3,4,5,8, max_rel={max_rel:.2e})")

    # Exhaustive all-254-valid-e4m3-codes check (including all 14 subnormals +-1..7 and +-448.0!)
    codes = torch.tensor([c for c in range(256) if (c & 0x7f) != 0x7f], dtype=torch.uint8, device=device)
    kv_c_flat = torch.zeros((4, 64 * (128 + 4)), dtype=torch.uint8, device=device)
    kv_c_flat[:, : 64 * 128] = codes[(torch.arange(4 * 64 * 128, device=device)) % len(codes)].view(4, 64 * 128)
    kv_c_flat[:, 64 * 128 :] = torch.ones((4, 64), dtype=torch.float32, device=device).view(torch.uint8).view(4, 64 * 4)
    kv_c = kv_c_flat.view(4, 64, 128 + 4)
    q_c = codes[(torch.arange(1 * 3 * 32 * 128, device=device) * 7) % len(codes)].view(1, 3, 32, 128)
    w_c = torch.ones((3, 32), dtype=torch.float32, device=device) * 0.1
    ctx_c = torch.tensor([[254, 255, 256]], dtype=torch.int32, device=device)
    bt_c = torch.arange(4, dtype=torch.int32, device=device).unsqueeze(0)
    ref_c = _torch_ref_paged_mqa(q_c, kv_c, w_c, ctx_c, bt_c, 256, kv_c.stride(0))
    got_c, _, _ = fp8_paged_mqa_logits_fast(q_c, kv_c, w_c, ctx_c, bt_c, 256, page_bytes=kv_c.stride(0))
    rel_c = ((got_c[:, :254] - ref_c[:, :254]).abs() / ref_c[:, :254].abs().clamp_min(1.0)).max().item()
    assert rel_c < 1e-5, f"All-254 e4m3 code check failed rel={rel_c}"
    print(f"  [PASS] All-254 valid e4m3 codes (incl. 14 subnormals & +-448.0): max_rel={rel_c:.2e}")

    # Adversarial all-equal boundary tie test
    L = 4096
    logits_tie = torch.ones((2, L), dtype=torch.float32, device=device)
    logits_tie[0, 3000] = 5.0
    pmax_tie = logits_tie.view(2, L // 64, 64).max(dim=-1).values.contiguous()
    pmin_tie = logits_tie.view(2, L // 64, 64).min(dim=-1).values.contiguous()
    ctx_tie = torch.tensor([L, L], dtype=torch.int32, device=device)
    out_tie = torch.full((2, 2048), -1, dtype=torch.int32, device=device)
    torch.ops.ga100_turbo.dsa_block_pruned_topk(logits_tie, pmax_tie, pmin_tie, ctx_tie, out_tie, 2048)
    assert set(out_tie[0].cpu().tolist()) == ({3000} | set(range(2047))), "Row 0 tie-break failed!"
    assert set(out_tie[1].cpu().tolist()) == set(range(2048)), "Row 1 all-tie break failed!"
    print("  [PASS] Adversarial boundary tie-break (lowest-index deterministic parity)")

    # Real 32K, 128K & 384K Kimi K3.1 benchmark vs Triton RAW_K=1 + vLLM indexer_topk
    H, D, block_size, topk = 32, 128, 64, 2048
    has_triton_mqa = False
    try:
        from vllm.sm80.kernels.attention import triton_mqa_logits as tmqa
        from vllm.model_executor.layers.indexer_topk import get_indexer_topk
        from vllm.v1.worker.workspace import init_workspace_manager
        init_workspace_manager(device)
        has_triton_mqa = True
    except Exception as _e:
        print(f"  [note] Triton/vLLM baseline unavailable: {_e}")

    print("\n=== Kimi K3.1 SM80 DSA Indexer CUDA Graph Benchmark (H=32, D=128, block=64, topk=2048) ===")
    for seq_len in (32768, 131072, 393216):
        n_pages = seq_len // block_size
        kv_flat = torch.zeros((n_pages, block_size * (D + 4)), dtype=torch.uint8, device=device)
        kv_flat[:, : block_size * D] = (torch.randn((n_pages, block_size * D), device=device) * 1.5).to(torch.float8_e4m3fn).view(torch.uint8)
        sc = torch.empty((n_pages, block_size), dtype=torch.float32, device=device).exponential_(1.0) * 0.2
        sc[:64] *= 5.0
        kv_flat[:, block_size * D :] = sc.view(torch.uint8).reshape(n_pages, block_size * 4)
        kv = kv_flat.view(n_pages, block_size, D + 4)
        page_bytes = kv.stride(0)
        bt = torch.arange(n_pages, dtype=torch.int32, device=device).unsqueeze(0)

        for next_n in (1, 3, 4, 5, 8):
            q = (torch.randn((1, next_n, H, D), device=device) * 1.5).to(torch.float8_e4m3fn).view(torch.uint8)
            w = torch.randn((next_n, H), dtype=torch.float32, device=device) * 0.2
            ctx = torch.tensor([[seq_len - (next_n - 1 - t) for t in range(next_n)]], dtype=torch.int32, device=device)
            out_idx = torch.empty((next_n, topk), dtype=torch.int32, device=device)

            if has_triton_mqa and seq_len == 32768 and next_n == 4:
                os.environ["VLLM_INDEXER_DECODE_RAW_K"] = "1"
                tri_out = tmqa.fp8_paged_mqa_logits_triton(q, kv, w, ctx, bt, seq_len, max_seq_len=seq_len)
                cu_out, _, _ = fp8_paged_mqa_logits_fast(q, kv, w, ctx, bt, seq_len, page_bytes=page_bytes, max_seq_len=seq_len)
                max_d = float((tri_out[:, :seq_len - 4] - cu_out[:, :seq_len - 4]).abs().max().item())
                print(f"  [PARITY vs Triton RAW_K=1 @ 32K next_n=4] max_abs_diff={max_d:.3e}")

            t_cu_logits = bench_cg_us(lambda: fp8_paged_mqa_logits_fast(q, kv, w, ctx, bt, seq_len, page_bytes=page_bytes, max_seq_len=seq_len, emit_page_bounds=False))
            if has_triton_mqa:
                os.environ["VLLM_INDEXER_DECODE_RAW_K"] = "1"
                sel = get_indexer_topk("persistent")
                seq_1d = torch.tensor([seq_len], dtype=torch.int32, device=device)
                t_tri_logits = bench_cg_us(lambda: tmqa.fp8_paged_mqa_logits_triton(q, kv, w, ctx, bt, seq_len, max_seq_len=seq_len))
                def _tri_full():
                    lg = tmqa.fp8_paged_mqa_logits_triton(q, kv, w, ctx, bt, seq_len, max_seq_len=seq_len)
                    sel(lg, seq_1d, next_n, out_idx, topk, seq_len)
                def _cu_full():
                    lg, _, _ = fp8_paged_mqa_logits_fast(q, kv, w, ctx, bt, seq_len, page_bytes=page_bytes, max_seq_len=seq_len, emit_page_bounds=False)
                    sel(lg, seq_1d, next_n, out_idx, topk, seq_len)
                t_tri_full = bench_cg_us(_tri_full)
                t_cu_full = bench_cg_us(_cu_full)
                print(
                    f"  ctx={seq_len:6d} next_n={next_n} | "
                    f"Logits: Triton={t_tri_logits:7.2f} us -> CUDA={t_cu_logits:6.2f} us ({t_tri_logits/t_cu_logits:4.2f}x) | "
                    f"Full(Logits+TopK): Triton={t_tri_full:7.2f} us -> CUDA={t_cu_full:6.2f} us ({t_tri_full/t_cu_full:4.2f}x)"
                )
            else:
                print(f"  ctx={seq_len:6d} next_n={next_n} | CUDA Logits={t_cu_logits:6.2f} us | CUDA Full(Logits+TopK)={t_cu_full:6.2f} us")


def test_fused_ring_rmsnorm_hw():
    from vllm_ga100_turbo.communicator import Ga100TurboAllReduce
    rank = int(os.environ["RANK"])
    ws = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    gloo = dist.new_group(backend="gloo")
    device = torch.device(f"cuda:{local_rank}")

    comm = Ga100TurboAllReduce(cpu_group=gloo, device=device, is_tp_group=True, ring_only=True)
    assert comm.ring_enabled

    for rows, hidden in [(1, 3584), (4, 3584), (4, 7168), (5, 7168), (8, 7168), (12, 7168)]:
        torch.manual_seed(100 + rank)
        x = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
        torch.manual_seed(999)
        res_init = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
        w = torch.randn((hidden,), dtype=torch.bfloat16, device=device) * 0.5 + 1.0
        eps = 1e-5

        x_sum = x.float().clone()
        dist.all_reduce(x_sum, op=dist.ReduceOp.SUM)
        red_bf16 = x_sum.to(torch.bfloat16)
        ref_res = (red_bf16.float() + res_init.float()).to(torch.bfloat16)
        rf = ref_res.float()
        inv_rms = torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
        ref_out = (rf * inv_rms * w.float()).to(torch.bfloat16)

        res_fused = res_init.clone()
        out_fused = comm.ring_allreduce_rmsnorm(x, res_fused, w, eps=eps, gemma_plus1=False)
        res_diff = (res_fused - ref_res).abs().max().item()
        out_diff = (out_fused - ref_out).abs().max().item()
        assert res_diff == 0.0, f"rank {rank} {rows}x{hidden} residual diff={res_diff}"
        assert out_diff <= 0.05, f"rank {rank} {rows}x{hidden} out diff={out_diff}"

        try:
            from vllm._custom_ops import fused_add_rms_norm as _vllm_add_rms
        except Exception:
            _vllm_add_rms = None
        res_sep = res_init.clone()
        def _sep():
            r = comm.ring_all_reduce(x, comm.select_ring_mode(x.numel() * 2) or 2)
            if _vllm_add_rms is not None:
                _vllm_add_rms(r, res_sep, w, eps)
                return r
            h = (r.float() + res_init.float()).to(torch.bfloat16)
            hf = h.float()
            ir = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)
            return (hf * ir * w.float()).to(torch.bfloat16)

        res_cg = res_init.clone()
        def _fused():
            return comm.ring_allreduce_rmsnorm(x, res_cg, w, eps=eps, gemma_plus1=False)

        t_sep = bench_cg_us(_sep, warmup=10, iters=60)
        t_fus = bench_cg_us(_fused, warmup=10, iters=60)
        ts = torch.tensor([t_sep, t_fus], device=device)
        dist.all_reduce(ts, op=dist.ReduceOp.MAX)
        if rank == 0:
            print(f"  [PASS] Fused Ring+RMSNorm TP{ws} {rows:2d}x{hidden}: res_diff={res_diff:.1f} out_max={out_diff:.4f} | Sep={ts[0].item():6.2f} us -> Fused={ts[1].item():6.2f} us ({ts[0].item()/ts[1].item():.2f}x)")

    dist.destroy_process_group()


if __name__ == "__main__":
    if "--dsa" in sys.argv:
        test_dsa_indexer_gpu()
    elif "--fused-ring" in sys.argv:
        test_fused_ring_rmsnorm_hw()
    else:
        print("Use --dsa (1 GPU) or torchrun ... --fused-ring (TP2/TP4)")
