"""Exactness and throughput test for vllm-ga100-turbo v5.3 SM80/SM120 prefill MQA logits."""
import torch
import vllm_ga100_turbo.dsa_indexer as dsa


def _ref_fp8_mqa_logits(q, k, k_scale, weights, ks, ke):
    qf = q.view(torch.float8_e4m3fn).float()
    kf = k.view(torch.float8_e4m3fn).float()
    M, H, D = qf.shape
    N = kf.shape[0]
    score = torch.matmul(qf.reshape(M * H, D), kf.t()).view(M, H, N)
    out = (score.relu_() * weights.float().unsqueeze(-1)).sum(dim=1)
    out = out * k_scale.reshape(-1).float()[None, :]
    ar = torch.arange(N, device=q.device, dtype=torch.int32)
    mask = (ar[None, :] >= ks[:, None]) & (ar[None, :] < ke[:, None])
    return out.masked_fill_(~mask, float("-inf"))


def test_prefill_mqa_shapes():
    assert torch.cuda.is_available()
    torch.manual_seed(7)
    for M, N, H, D, pstart in [
        (19, 193, 32, 128, 17),
        (65, 1029, 32, 128, 0),
        (137, 4099, 32, 128, 64),
        (35, 1027, 64, 128, 0),
        (35, 1027, 16, 128, 0),
        (35, 1027, 32, 64, 0),
        (35, 1027, 16, 64, 0),
    ]:
        q = (torch.randn((M, H, D), device="cuda") * 2.0).clamp(-20, 20).to(torch.float8_e4m3fn)
        k = (torch.randn((N, D), device="cuda") * 2.0).clamp(-20, 20).to(torch.float8_e4m3fn)
        k_scale = torch.rand((N,), device="cuda", dtype=torch.float32) * 0.5 + 0.1
        weights = torch.randn((M, H), device="cuda", dtype=torch.float32) * 0.25
        ks = torch.full((M,), pstart, device="cuda", dtype=torch.int32)
        ke = torch.arange(N - M + 1, N + 1, device="cuda", dtype=torch.int32).clamp(pstart + 1, N)

        ref = _ref_fp8_mqa_logits(q, k, k_scale, weights, ks, ke)
        out = dsa.fp8_prefill_mqa_logits_fast(q, (k, k_scale), weights, ks, ke)
        ar = torch.arange(N, device="cuda", dtype=torch.int32)[None, :]
        valid = (ar >= ks[:, None]) & (ar < ke[:, None])
        diff = (out[valid] - ref[valid]).abs().max().item()
        assert diff < 1e-2, f"shape {(M,N,H,D)} max_diff={diff}"
    print("ALL PREFILL MQA SHAPES PASS")


if __name__ == "__main__":
    test_prefill_mqa_shapes()
