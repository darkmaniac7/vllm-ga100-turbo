"""PyTorch custom-op loader and FakeTensor registrations for vllm_ga100_turbo."""
import ctypes
from pathlib import Path
import torch

_PKG_DIR = Path(__file__).resolve().parent

_RT_SO = _PKG_DIR / "libga100_turbo_rt.so"
if _RT_SO.exists():
    ctypes.CDLL(str(_RT_SO), mode=ctypes.RTLD_GLOBAL)

from . import _C_ga100_turbo as _C  # noqa: E402, F401

_FAKES_REGISTERED = False


def register_fakes() -> None:
    global _FAKES_REGISTERED
    if _FAKES_REGISTERED:
        return
    _FAKES_REGISTERED = True

    @torch.library.register_fake("ga100_turbo::allreduce_bf16")
    def _fake_allreduce_bf16(inp: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(inp)

    @torch.library.register_fake("ga100_turbo::ring_allreduce_bf16")
    def _fake_ring_allreduce_bf16(inp: torch.Tensor, mode: int) -> torch.Tensor:
        return torch.empty_like(inp)

    @torch.library.register_fake("ga100_turbo::ring_allreduce_rmsnorm_bf16")
    def _fake_ring_allreduce_rmsnorm_bf16(
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        gemma_plus1: bool,
    ) -> torch.Tensor:
        return torch.empty_like(inp)

    @torch.library.register_fake("ga100_turbo::fp8_paged_mqa_logits")
    def _fake_fp8_paged_mqa_logits(
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        weights: torch.Tensor,
        ctx_lens: torch.Tensor,
        block_tables: torch.Tensor,
        max_model_len: int,
        page_bytes: int,
        max_seq_len: int,
        emit_page_bounds: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, next_n = int(q.shape[0]), int(q.shape[1])
        block_size = int(kv_cache.shape[1]) if kv_cache.dim() >= 2 else 64
        eff_seq = max_seq_len if max_seq_len > 0 else min(int(block_tables.shape[1]) * block_size, max_model_len)
        n_tiles = min((eff_seq + block_size - 1) // block_size, int(block_tables.shape[1]))
        logits = torch.empty((B * next_n, max_model_len), dtype=torch.float32, device=q.device)
        if emit_page_bounds and B > 0 and n_tiles > 0:
            pmax = torch.empty((B * next_n, n_tiles), dtype=torch.float32, device=q.device)
            pmin = torch.empty((B * next_n, n_tiles), dtype=torch.float32, device=q.device)
        else:
            pmax = torch.empty((0, 0), dtype=torch.float32, device=q.device)
            pmin = torch.empty((0, 0), dtype=torch.float32, device=q.device)
        return logits, pmax, pmin

    @torch.library.register_fake("ga100_turbo::fp8_prefill_mqa_logits")
    def _fake_fp8_prefill_mqa_logits(
        q: torch.Tensor,
        k: torch.Tensor,
        k_scale: torch.Tensor,
        weights: torch.Tensor,
        cu_seqlen_ks: torch.Tensor,
        cu_seqlen_ke: torch.Tensor,
        tiles_per_prog: int,
        variant: int,
        num_sms: int,
    ) -> torch.Tensor:
        return torch.empty((int(q.shape[0]), int(k.shape[0])), dtype=torch.float32, device=q.device)

    @torch.library.register_fake("ga100_turbo::dsa_block_pruned_topk")
    def _fake_dsa_block_pruned_topk(
        logits: torch.Tensor,
        page_max: torch.Tensor,
        page_min: torch.Tensor,
        ctx_lens_flat: torch.Tensor,
        out_indices: torch.Tensor,
        topk: int,
    ) -> None:
        return None

    @torch.library.register_fake("ga100_turbo::dsa_decode_logits_v6")
    def _fake_dsa_decode_logits_v6(
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        weights: torch.Tensor,
        ctx_lens: torch.Tensor,
        block_tables: torch.Tensor,
        max_model_len: int,
        max_seq_len: int,
        num_sms: int,
        ctas_n: int,
        variant: int,
        skip_ctx: int = 0,
    ) -> torch.Tensor:
        return torch.empty((int(q.shape[0]), max_model_len), dtype=torch.float32, device=q.device)

    @torch.library.register_fake("ga100_turbo::dsa_decode_topk_v6")
    def _fake_dsa_decode_topk_v6(
        logits: torch.Tensor,
        row_ends: torch.Tensor,
        out_indices: torch.Tensor,
        topk: int,
        num_sms: int,
        row_starts=None,
        mode: int = 0,
    ) -> None:
        return None

    @torch.library.register_fake("ga100_turbo::fused_ar_add_rms_bf16")
    def _fake_fused_ar_add_rms_bf16(
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        gemma_plus1: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(inp), torch.empty_like(residual)

    @torch.library.register_fake("ga100_turbo::fused_ar_add_rms_inplace_bf16")
    def _fake_fused_ar_add_rms_inplace_bf16(
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        gemma_plus1: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return inp, residual

    @torch.library.register_fake("ga100_turbo::fused_ar_add_rms_mcta_bf16")
    def _fake_fused_ar_add_rms_mcta_bf16(
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        gemma_plus1: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(inp), torch.empty_like(residual)

    @torch.library.register_fake("ga100_turbo::fused_ar_add_rms_mcta_inplace_bf16")
    def _fake_fused_ar_add_rms_mcta_inplace_bf16(
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        gemma_plus1: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return inp, residual

    @torch.library.register_fake("ga100_turbo::fused_ar_add_rms_1cta_bf16")
    def _fake_fused_ar_add_rms_1cta_bf16(
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        gemma_plus1: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(inp), torch.empty_like(residual)

    @torch.library.register_fake("ga100_turbo::fused_ar_add_rms_1cta_inplace_bf16")
    def _fake_fused_ar_add_rms_1cta_inplace_bf16(
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        gemma_plus1: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return inp, residual

    @torch.library.register_fake("ga100_turbo::fused_ar_rms_bf16")
    def _fake_fused_ar_rms_bf16(
        inp: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        gemma_plus1: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(inp), torch.empty_like(inp)

    @torch.library.register_fake("ga100_turbo::marlin_moe_decode_bf16")
    def _fake_marlin_moe_decode_bf16(
        hidden_states, w1, w1_scale, w2, w2_scale, topk_ids, topk_weights,
        inter_buf, output, swiglu_limit, mul_input_weight, mul_output_weight
    ) -> None:
        return None

    @torch.library.register_fake("ga100_turbo::marlin_linear_decode_bf16")
    def _fake_marlin_linear_decode_bf16(x, w, s, bias):
        return torch.empty((x.shape[0], s.shape[1]), dtype=x.dtype, device=x.device)

    @torch.library.register_fake("ga100_turbo::bf16_gemv")
    def _fake_bf16_gemv(x, w, bias):
        out_shape = list(x.shape)
        out_shape[-1] = w.shape[0]
        return torch.empty(out_shape, dtype=x.dtype, device=x.device)

    @torch.library.register_fake("ga100_turbo::q8_gemv")
    def _fake_q8_gemv(x, q, s, bias, rows_per_cta):
        out_shape = list(x.shape)
        out_shape[-1] = q.shape[0]
        return torch.empty(out_shape, dtype=x.dtype, device=x.device)

    @torch.library.register_fake("ga100_turbo::q8_gemv_split2")
    def _fake_q8_gemv_split2(x, q, s, n1, rows_per_cta):
        out1_shape = list(x.shape)
        out1_shape[-1] = n1
        out2_shape = list(x.shape)
        out2_shape[-1] = q.shape[0] - n1
        return (
            torch.empty(out1_shape, dtype=x.dtype, device=x.device),
            torch.empty(out2_shape, dtype=x.dtype, device=x.device),
        )

    @torch.library.register_fake("ga100_turbo::moe_decode_v2")
    def _fake_moe_decode_v2(x, w1, s1, w2, s2, ids, wts, gu_acc, out_acc, out, swiglu_limit, mul_in, mul_out) -> None:
        return None

    @torch.library.register_fake("ga100_turbo::q8_shared_expert")
    def _fake_q8_shared_expert(x, q_gu, s_gu, w_sg, q_dn, s_dn, mid, sg=None, swiglu_limit=0.0):
        return torch.empty_like(x)

    @torch.library.register_fake("ga100_turbo::moe_decode_v3")
    def _fake_moe_decode_v3(x, w1, s1, w2, s2, ids, wts, gu_acc, inter_h, out_acc, out, swiglu_limit, mul_in, mul_out, use_noatomic) -> None:
        return None

    @torch.library.register_fake("ga100_turbo::topk8_256_softmax")
    def _fake_topk8_256(gating, w, ids, renorm) -> None:
        return None

    @torch.library.register_fake("ga100_turbo::q6_gemv")
    def _fake_q6_gemv(x, ql, qh, s, bias, rpc):
        out_shape = list(x.shape)
        out_shape[-1] = ql.shape[0]
        return torch.empty(out_shape, dtype=x.dtype, device=x.device)


register_fakes()
