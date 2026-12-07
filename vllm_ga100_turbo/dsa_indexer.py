"""
SM80 CUDA DSA Sparse Indexer for vllm-ga100-turbo.

Replaces Triton fp8_paged_mqa_logits + separate SparseIndexerTopk + tiefix_decode_topk_
on SM80 (A100 / CMP 170HX) with:
  1. Register-pinned SM80 mma.sync.aligned.m16n8k16 fp8_paged_mqa_logits_f32
     (inline e4m3->bf16 PTX, 128-bit cp.async XOR-swizzled K-pages, zero NEXT_N_P2 padding,
     optional per-page [max, min] summary emitted directly from registers).
  2. Mathematical page-pruned exact 32-bit radix Top-K with deterministic lowest-index
     boundary tie-breaking built in (zero separate tiefix kernel pass).

Supports Kimi K3.1 Pro (H=32, D=128, topk=2048, block_size=64, strided BLHNC pages)
and GLM-5 / DeepSeek sparse DSA shapes (H in {16, 32, 64}, D in {64, 128}).

v6 (SM80 + SM120, H=32, D=128), opt-in with VLLM_GA100_TURBO_DSA_DECODE_V6=1:
  3. Decode: dsa_decode_logits_v6 (flattened speculative rows share one load and one dequant of
     each key page, split-K grid driven by the device-side context so a launch frozen inside a
     CUDA graph stays balanced, CTA layout per row count from a measured per-architecture plan)
     + dsa_decode_topk_v6 (exact many-CTA top-k: ties at the k-th value to the lowest indices,
     ascending indices, exact in-kernel fallback).
  4. Prefill: VLLM_GA100_TURBO_DSA_PREFILL_TOPK=v6 routes the prefill top-k through the same
     exact selection (repeatable index order, so cold long prompts are repeatable).
"""
from __future__ import annotations

import logging
import os
from functools import wraps
from typing import Optional

import torch

from . import ops as _ops  # noqa: F401

logger = logging.getLogger("vllm.ga100_turbo.dsa")

_SUPPORTED_SHAPES = {(32, 128), (16, 64), (16, 128), (32, 64), (64, 128)}


def _normalize_ctx_lens(ctx: torch.Tensor, batch: int, next_n: int) -> torch.Tensor:
    if ctx.dtype == torch.int32 and ctx.dim() == 2 and ctx.shape[0] == batch and ctx.shape[1] == next_n:
        return ctx
    if ctx.dim() == 1:
        ctx = ctx.unsqueeze(-1)
    ctx = ctx[:batch]
    if ctx.shape[1] == next_n:
        return ctx.to(torch.int32)
    if next_n == 1:
        return ctx.to(torch.int32)
    offs = torch.arange(next_n - 1, -1, -1, device=ctx.device, dtype=torch.int32)
    return (ctx.to(torch.int32) - offs[None, :]).clamp_(min=0)


def _page_stride_bytes(kv_cache: torch.Tensor, head_dim: int) -> int:
    num_pages, block_size, entry = int(kv_cache.shape[0]), int(kv_cache.shape[1]), int(kv_cache.shape[2])
    if num_pages <= 1:
        return max(int(kv_cache.stride(0)), block_size * entry)
    return int(kv_cache.stride(0))


def _should_dispatch_cuda_mqa(batch: int, next_n: int, eff_max_seq: int) -> bool:
    if os.environ.get("VLLM_GA100_TURBO_DSA_FORCE", "0").strip().lower() in ("1", "true", "yes", "on"):
        return True
    # Measured on SM80 A100 (1,836 MHz HBM2e) vs Triton RAW_K=1:
    # - Flattened [B, 1, 32, 128]: v5.2 auto-grouped CUDA beats stock flattened Triton at B >= 8 & >= 64K
    #   (168 vs 173 us @ 128K, 293 vs 324 us @ 384K). Smaller flattened B stays on stock Triton RAW_K=1.
    # - Native multi-row [B, next_n, 32, 128]: CUDA beats native multi-row Triton for next_n >= 5 (all ctx)
    #   and next_n in (3, 4) at >= 64K.
    if next_n == 1:
        return batch >= 8 and (eff_max_seq <= 0 or eff_max_seq >= 65536)
    if next_n >= 5:
        return True
    if next_n >= 3 and (eff_max_seq <= 0 or eff_max_seq >= 65536):
        return True
    return False


def _can_use_cuda_mqa(q: torch.Tensor, kv_cache: torch.Tensor) -> bool:
    if not q.is_cuda or not kv_cache.is_cuda:
        return False
    if q.dim() != 4 or kv_cache.dim() != 3:
        return False
    _, _, H, D = q.shape
    block_size = int(kv_cache.shape[1])
    entry = int(kv_cache.shape[2])
    if (int(H), int(D)) not in _SUPPORTED_SHAPES:
        return False
    if block_size != 64 or entry != int(D) + 4:
        return False
    if q.stride(3) != 1 or kv_cache.stride(1) != entry or kv_cache.stride(2) != 1:
        return False
    cap = torch.cuda.get_device_capability(q.device)
    return cap == (8, 0)


_DECODE_V6_MAX_TOPK = 2048
_DECODE_V6_MAX_LEN = 1 << 20


def _env_on(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off", "stock")


def _num_sms(device: torch.device) -> int:
    return int(torch.cuda.get_device_properties(device).multi_processor_count)


def can_use_decode_v6(
    q_rows: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    topk_dst: torch.Tensor,
    topk: int,
    max_model_len: int,
) -> bool:
    """Whether the v6 decode kernels serve this call exactly: flattened rows [rows, 1, 32, 128]
    over 64-key pages on SM80 or SM120, top-k <= 2048 into a contiguous [rows, topk] int32 slice."""
    # Opt-in: the kernels and ops are verified on SM80 and SM120 (tests/test_dsa_decode_v6.py) and
    # serve Kimi K3.1 through an equivalent overlay hook; this plugin's own dispatch below has not
    # run inside a serving engine yet.
    if not _env_on("VLLM_GA100_TURBO_DSA_DECODE_V6", "0"):
        return False
    if not (q_rows.is_cuda and kv_cache.is_cuda) or q_rows.dim() != 4 or kv_cache.dim() != 3:
        return False
    rows = int(q_rows.shape[0])
    if int(q_rows.shape[1]) != 1 or tuple(q_rows.shape[2:]) != (32, 128) or q_rows.stride(3) != 1:
        return False
    if q_rows.dtype not in (torch.uint8, torch.float8_e4m3fn):
        return False
    if kv_cache.dtype != torch.uint8 or int(kv_cache.shape[1]) != 64 or int(kv_cache.shape[2]) != 132:
        return False
    if kv_cache.stride(1) != 132 or kv_cache.stride(2) != 1:
        return False
    if not 0 < int(topk) <= _DECODE_V6_MAX_TOPK or not 0 < int(max_model_len) <= _DECODE_V6_MAX_LEN:
        return False
    if int(max_model_len) % 4:
        return False
    if seq_lens.dtype != torch.int32 or seq_lens.numel() != rows or not seq_lens.is_contiguous():
        return False
    if block_table.dtype != torch.int32 or int(block_table.shape[0]) < rows or block_table.stride(1) != 1:
        return False
    if weights.dtype != torch.float32 or int(weights.shape[0]) < rows:
        return False
    if topk_dst.dtype != torch.int32 or tuple(topk_dst.shape) != (rows, int(topk)) or not topk_dst.is_contiguous():
        return False
    return torch.cuda.get_device_capability(q_rows.device) in ((8, 0), (12, 0))


# Decode logits launch plan per architecture, from timings on an A100 80 GB PCIe and an RTX PRO
# 6000 Blackwell at the launches a serving engine makes (graphs captured at max_model_len):
#   min_rows: fewest flattened rows whose logits take the v6 kernel (below it the per-row Triton
#             kernel serves the logits; the v6 top-k serves every row count);
#   variants: ((max rows, kernel variant), ...), first match wins, 0 (the kernel's own choice)
#             past the last entry.
_DECODE_V6_PLAN = {
    (8, 0): dict(min_rows=2, variants=((8, 10),)),
    (12, 0): dict(min_rows=3, variants=((4, 3), (8, 10),)),
}


def decode_v6_logits_min_rows(device: torch.device) -> int:
    """Fewest flattened decode rows whose logits take the v6 kernel
    (VLLM_GA100_TURBO_DSA_DECODE_V6_MIN_ROWS overrides the plan)."""
    override = int(os.environ.get("VLLM_GA100_TURBO_DSA_DECODE_V6_MIN_ROWS", "0"))
    if override > 0:
        return override
    return _DECODE_V6_PLAN[torch.cuda.get_device_capability(device)]["min_rows"]


def decode_v6_logits_variant(device: torch.device, rows: int) -> int:
    """Launch variant of the v6 logits kernel for this row count
    (VLLM_GA100_TURBO_DSA_DECODE_V6_VARIANT=<n> forces one for every count)."""
    forced = os.environ.get("VLLM_GA100_TURBO_DSA_DECODE_V6_VARIANT", "plan").strip().lower()
    if forced not in ("", "plan"):
        return int(forced)
    for max_rows, variant in _DECODE_V6_PLAN[torch.cuda.get_device_capability(device)]["variants"]:
        if rows <= max_rows:
            return variant
    return 0


def dsa_decode_logits_v6(
    q_rows: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
    max_seq_len: Optional[int] = None,
    variant: int = 0,
    ctas_n: int = 0,
    skip_ctx: int = 0,
) -> torch.Tensor:
    """Logits [rows, max_model_len] of flattened decode rows (see csrc/ga100_dsa_decode_v6.cu).
    Rows whose context is at most skip_ctx are not computed: pass the top-k size when
    dsa_decode_topk_v6 follows (it selects every key of such rows without reading logits)."""
    q_u8 = q_rows.view(torch.uint8) if q_rows.dtype != torch.uint8 else q_rows
    return torch.ops.ga100_turbo.dsa_decode_logits_v6(
        q_u8, kv_cache, weights, seq_lens, block_table, int(max_model_len),
        int(max_seq_len) if max_seq_len is not None else 0,
        _num_sms(q_u8.device), int(ctas_n), int(variant), int(skip_ctx),
    )


def dsa_decode_topk_v6(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    out_indices: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
    mode: int = 0,
) -> None:
    """Exact top-k of logits[r, row_starts[r]:row_ends[r]] into out_indices (indices relative to
    the row start): ties at the k-th value to the lowest indices, ascending indices, -1 fill.
    mode 0 picks the CTA size by row count (1024 threads per row up to one row per SM, else 256);
    1 and 2 force one of them (same result)."""
    torch.ops.ga100_turbo.dsa_decode_topk_v6(
        logits, row_ends, out_indices, int(topk), _num_sms(logits.device), row_starts, int(mode)
    )


def install_exact_prefill_topk() -> bool:
    """VLLM_GA100_TURBO_DSA_PREFILL_TOPK=v6: route the prefill stage of vLLM's sparse indexer top-k
    (SparseIndexerTopk.forward_prefill) through the exact v6 selection.

    The stock per-row kernel hands out output slots with an atomic counter: the same logits give
    the same set in a different order on every call, the sparse attention sums its keys in that
    order, and a cold prompt longer than top-k tokens is not repeatable. The v6 selection returns
    ascending indices with ties at the k-th value to the lowest indices."""
    if os.environ.get("VLLM_GA100_TURBO_DSA_PREFILL_TOPK", "stock").strip().lower() != "v6":
        return False
    try:
        from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk
    except Exception as e:
        logger.debug("[ga100_turbo.dsa] exact prefill top-k hook skipped: %s", e)
        return False
    if getattr(SparseIndexerTopk, "_ga100_turbo_prefill_v6", False):
        return True
    orig_forward_prefill = SparseIndexerTopk.forward_prefill

    def forward_prefill(self, logits, row_starts, row_ends, topk_indices, topk_tokens):
        rows = int(logits.shape[0])
        usable = (
            logits.is_cuda
            and logits.dtype == torch.float32
            and logits.dim() == 2
            and logits.is_contiguous()
            and 0 < int(topk_tokens) <= _DECODE_V6_MAX_TOPK
            and 0 < int(logits.shape[1]) <= _DECODE_V6_MAX_LEN
            and row_ends.dtype == torch.int32
            and row_ends.numel() == rows
            and row_ends.is_contiguous()
            and (
                row_starts is None
                or (row_starts.dtype == torch.int32 and row_starts.numel() == rows and row_starts.is_contiguous())
            )
            and topk_indices.dtype == torch.int32
            and tuple(topk_indices.shape) == (rows, int(topk_tokens))
            and topk_indices.is_contiguous()
            and torch.cuda.get_device_capability(logits.device) in ((8, 0), (12, 0))
        )
        if not usable:
            return orig_forward_prefill(self, logits, row_starts, row_ends, topk_indices, topk_tokens)
        dsa_decode_topk_v6(logits, row_ends, topk_indices, int(topk_tokens), row_starts=row_starts)

    SparseIndexerTopk.forward_prefill = forward_prefill
    SparseIndexerTopk._ga100_turbo_prefill_v6 = True
    logger.info("[ga100_turbo.dsa] Installed the exact v6 selection on SparseIndexerTopk.forward_prefill")
    return True


def fp8_paged_mqa_logits_cuda(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    max_seq_len: Optional[int] = None,
    emit_page_bounds: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the SM80 CUDA FP8 paged MQA logits kernel.

    Returns (logits [B*next_n, max_model_len], page_max [B*next_n, n_tiles], page_min [B*next_n, n_tiles]).
    When emit_page_bounds=False, page_max and page_min are empty (0, 0) tensors.
    """
    q_u8 = q.view(torch.uint8) if q.dtype != torch.uint8 else q
    B, next_n, _, D = q_u8.shape
    ctx = _normalize_ctx_lens(context_lens, int(B), int(next_n))
    page_bytes = _page_stride_bytes(kv_cache, int(D))
    eff_max_seq = int(max_seq_len) if max_seq_len is not None else -1
    return torch.ops.ga100_turbo.fp8_paged_mqa_logits(
        q_u8,
        kv_cache,
        weights,
        ctx,
        block_tables,
        int(max_model_len),
        int(page_bytes),
        eff_max_seq,
        bool(emit_page_bounds),
    )


def dsa_block_pruned_topk_cuda(
    logits: torch.Tensor,
    page_max: torch.Tensor,
    page_min: torch.Tensor,
    ctx_lens_flat: torch.Tensor,
    out_indices: torch.Tensor,
    topk: int,
) -> None:
    """Run mathematical page-pruned exact radix Top-K with lowest-index tie-breaking."""
    torch.ops.ga100_turbo.dsa_block_pruned_topk(
        logits,
        page_max,
        page_min,
        ctx_lens_flat,
        out_indices,
        int(topk),
    )


def fp8_paged_mqa_logits_and_topk_cuda(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    out_indices: torch.Tensor,
    topk: int,
    max_seq_len: Optional[int] = None,
) -> torch.Tensor:
    """Combined SM80 CUDA MQA logits + mathematical page-pruned exact Top-K."""
    q_u8 = q.view(torch.uint8) if q.dtype != torch.uint8 else q
    B, next_n, _, D = q_u8.shape
    ctx = _normalize_ctx_lens(context_lens, int(B), int(next_n))
    page_bytes = _page_stride_bytes(kv_cache, int(D))
    eff_max_seq = int(max_seq_len) if max_seq_len is not None else -1
    logits, page_max, page_min = torch.ops.ga100_turbo.fp8_paged_mqa_logits(
        q_u8,
        kv_cache,
        weights,
        ctx,
        block_tables,
        int(max_model_len),
        int(page_bytes),
        eff_max_seq,
        True,
    )
    if B > 0 and page_max.numel() > 0:
        torch.ops.ga100_turbo.dsa_block_pruned_topk(
            logits,
            page_max,
            page_min,
            ctx.reshape(-1),
            out_indices,
            int(topk),
        )
    return logits


def install_kimi_dsa_indexer_hook() -> bool:
    """Install the SM80 CUDA DSA indexer hook on Kimi K3.1 and generic SM80 MQA logits."""
    use_pruned_topk = os.environ.get("VLLM_GA100_TURBO_DSA_TOPK", "0").strip().lower() not in (
        "0", "false", "no", "off"
    )
    installed_any = install_exact_prefill_topk()

    # 1. Hook Kimi K3.1 sm80_dsa._score_decode and sm80_paged_mqa_logits
    try:
        from vllm.models.kimi_k3.nvidia import sm80_dsa as kimi_dsa
        if not getattr(kimi_dsa, "_ga100_turbo_dsa_installed", False):
            orig_mqa = kimi_dsa.sm80_paged_mqa_logits
            orig_score_decode = kimi_dsa._score_decode

            def turbo_sm80_paged_mqa_logits(
                q, kv_cache, weights, context_lens, block_tables, max_model_len, max_seq_len=None
            ):
                if (
                    not getattr(kimi_dsa.envs, "VLLM_INDEXER_DSA_REF", False)
                    and _can_use_cuda_mqa(q, kv_cache)
                    and _should_dispatch_cuda_mqa(int(q.shape[0]), int(q.shape[1]), int(max_seq_len) if max_seq_len is not None else int(max_model_len))
                ):
                    logits, _, _ = fp8_paged_mqa_logits_cuda(
                        q, kv_cache, weights, context_lens, block_tables,
                        max_model_len, max_seq_len=max_seq_len, emit_page_bounds=False,
                    )
                    return logits
                return orig_mqa(
                    q, kv_cache, weights, context_lens, block_tables,
                    max_model_len, max_seq_len=max_seq_len,
                )

            def turbo_score_decode(
                metadata, kv_cache, q, weights, topk_tokens, max_model_len,
                topk_indices_buffer, topk_backend,
            ):
                decode = metadata.decode
                if (
                    decode is not None
                    and not getattr(kimi_dsa.envs, "VLLM_INDEXER_DSA_REF", False)
                    and decode.global_seq_lens is None
                    and decode.indices is None
                    and metadata.num_decode_tokens > 0
                    and not decode.requires_padding
                    and metadata.num_decode_tokens % decode.decode_lens.shape[0] == 0
                    and int(topk_tokens) > 0
                    and q.dim() == 3
                ):
                    rows = decode.decode_lens.shape[0]
                    q_rows = q[: metadata.num_decode_tokens].reshape(rows, -1, *q.shape[1:])
                    seq_lens = decode.seq_lens[:rows]
                    topk_dst = topk_indices_buffer[:rows, :topk_tokens]
                    if can_use_decode_v6(
                        q_rows, kv_cache, weights, seq_lens, decode.block_table,
                        topk_dst, int(topk_tokens), int(max_model_len),
                    ):
                        if rows >= decode_v6_logits_min_rows(q_rows.device):
                            logits = dsa_decode_logits_v6(
                                q_rows, kv_cache, weights, seq_lens, decode.block_table,
                                max_model_len, max_seq_len=metadata.max_seq_len,
                                variant=decode_v6_logits_variant(q_rows.device, rows),
                                skip_ctx=int(topk_tokens),
                            )
                        else:
                            logits = orig_mqa(
                                q_rows, kv_cache, weights[:rows], seq_lens, decode.block_table,
                                max_model_len, max_seq_len=metadata.max_seq_len,
                            )
                        dsa_decode_topk_v6(logits, seq_lens, topk_dst, int(topk_tokens))
                        return
                if (
                    not use_pruned_topk
                    or getattr(kimi_dsa.envs, "VLLM_INDEXER_DSA_REF", False)
                    or not _can_use_cuda_mqa(q.reshape(1, 1, *q.shape[1:]) if q.dim() == 3 else q, kv_cache)
                    or int(topk_tokens) <= 0
                ):
                    return orig_score_decode(
                        metadata, kv_cache, q, weights, topk_tokens, max_model_len,
                        topk_indices_buffer, topk_backend,
                    )
                decode = metadata.decode
                assert decode is not None
                if decode.global_seq_lens is not None or decode.indices is not None:
                    return orig_score_decode(
                        metadata, kv_cache, q, weights, topk_tokens, max_model_len,
                        topk_indices_buffer, topk_backend,
                    )
                num_decode_tokens = metadata.num_decode_tokens
                decode_lens = decode.decode_lens
                padded = decode.requires_padding or (num_decode_tokens % decode_lens.shape[0] != 0)
                if num_decode_tokens == 0:
                    q_rows = q[:1].reshape(1, 1, *q.shape[1:])
                    row_weights = weights[:1]
                elif padded:
                    q_rows = kimi_dsa.pack_seq_triton(q[:num_decode_tokens], decode_lens, pad_value=0)
                    row_weights = kimi_dsa.pack_seq_triton(
                        weights[:num_decode_tokens], decode_lens, pad_value=0
                    ).reshape(-1, weights.shape[1])
                else:
                    q_rows = q[:num_decode_tokens].reshape(decode_lens.shape[0], -1, *q.shape[1:])
                    row_weights = weights[:num_decode_tokens]

                batch_size, next_n = q_rows.shape[0], q_rows.shape[1]
                num_rows = batch_size * next_n
                seq_lens = decode.seq_lens[:batch_size]
                if padded:
                    topk_indices = torch.empty(
                        (num_rows, topk_tokens),
                        dtype=topk_indices_buffer.dtype,
                        device=topk_indices_buffer.device,
                    )
                else:
                    topk_indices = topk_indices_buffer[:num_rows, :topk_tokens]

                fp8_paged_mqa_logits_and_topk_cuda(
                    q_rows,
                    kv_cache,
                    row_weights[:num_rows],
                    seq_lens,
                    decode.block_table,
                    max_model_len,
                    topk_indices,
                    topk_tokens,
                    max_seq_len=metadata.max_seq_len,
                )
                if padded:
                    unpacked = kimi_dsa.unpack_seq_triton(
                        topk_indices.reshape(batch_size, -1, topk_indices.shape[-1]), decode_lens
                    )
                    topk_indices_buffer[: unpacked.shape[0], : unpacked.shape[-1]] = unpacked

            kimi_dsa.sm80_paged_mqa_logits = turbo_sm80_paged_mqa_logits
            kimi_dsa._score_decode = turbo_score_decode
            kimi_dsa._ga100_turbo_dsa_installed = True
            installed_any = True
            logger.info(
                "[ga100_turbo.dsa] Installed SM80 CUDA DSA indexer on kimi_k3.sm80_dsa (pruned_topk=%s)",
                use_pruned_topk,
            )
    except Exception as e:
        logger.debug("[ga100_turbo.dsa] kimi_k3.sm80_dsa hook skipped: %s", e)

    # 2. Also hook generic vllm.sm80.kernels.attention.triton_mqa_logits.fp8_paged_mqa_logits_triton
    try:
        from vllm.sm80.kernels.attention import triton_mqa_logits as triton_mqa
        if not getattr(triton_mqa, "_ga100_turbo_dsa_installed", False):
            orig_triton_mqa = triton_mqa.fp8_paged_mqa_logits_triton

            @wraps(orig_triton_mqa)
            def turbo_triton_mqa(
                q, kv_cache, weights, context_lens, block_tables,
                max_model_len, max_seq_len=None, *args, **kwargs
            ):
                if args or kwargs:
                    return orig_triton_mqa(
                        q, kv_cache, weights, context_lens, block_tables,
                        max_model_len, max_seq_len, *args, **kwargs
                    )
                q_u8 = q.view(torch.uint8) if q.dtype != torch.uint8 else q
                if _can_use_cuda_mqa(q_u8, kv_cache) and _should_dispatch_cuda_mqa(int(q_u8.shape[0]), int(q_u8.shape[1]), int(max_seq_len) if max_seq_len is not None else int(max_model_len)):
                    logits, _, _ = fp8_paged_mqa_logits_cuda(
                        q_u8, kv_cache, weights, context_lens, block_tables,
                        max_model_len, max_seq_len=max_seq_len, emit_page_bounds=False,
                    )
                    return logits
                return orig_triton_mqa(
                    q, kv_cache, weights, context_lens, block_tables,
                    max_model_len, max_seq_len=max_seq_len
                )

            triton_mqa.fp8_paged_mqa_logits_triton = turbo_triton_mqa

            if hasattr(triton_mqa, "fp8_mqa_logits_triton"):
                orig_prefill_mqa = triton_mqa.fp8_mqa_logits_triton

                @wraps(orig_prefill_mqa)
                def turbo_prefill_mqa(
                    q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, *args, **kwargs
                ):
                    # Explicit tuning options apply to the Triton implementation.
                    if not args and not kwargs and _can_use_cuda_prefill_mqa(q, kv):
                        return fp8_prefill_mqa_logits_fast(
                            q, kv, weights, cu_seqlen_ks, cu_seqlen_ke
                        )
                    return orig_prefill_mqa(
                        q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, *args, **kwargs
                    )

                triton_mqa.fp8_mqa_logits_triton = turbo_prefill_mqa
            triton_mqa._ga100_turbo_dsa_installed = True
            installed_any = True
            logger.info("[ga100_turbo.dsa] Installed SM80 CUDA MQA logits on sm80.triton_mqa_logits")
    except Exception as e:
        logger.debug("[ga100_turbo.dsa] sm80.triton_mqa_logits hook skipped: %s", e)

    return installed_any


def fp8_paged_mqa_logits_fast(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    page_bytes: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    emit_page_bounds: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_u8 = q.view(torch.uint8) if q.dtype != torch.uint8 else q
    B, next_n, _, D = q_u8.shape
    ctx = _normalize_ctx_lens(context_lens, int(B), int(next_n))
    pb = int(page_bytes) if page_bytes is not None else _page_stride_bytes(kv_cache, int(D))
    eff_max_seq = int(max_seq_len) if max_seq_len is not None else -1
    return torch.ops.ga100_turbo.fp8_paged_mqa_logits(
        q_u8, kv_cache, weights, ctx, block_tables,
        int(max_model_len), pb, eff_max_seq, bool(emit_page_bounds),
    )


def dsa_paged_mqa_topk_fast(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    out_indices: torch.Tensor,
    topk: int,
    max_model_len: int,
    page_bytes: Optional[int] = None,
    max_seq_len: Optional[int] = None,
) -> torch.Tensor:
    q_u8 = q.view(torch.uint8) if q.dtype != torch.uint8 else q
    B, next_n, _, D = q_u8.shape
    ctx = _normalize_ctx_lens(context_lens, int(B), int(next_n))
    pb = int(page_bytes) if page_bytes is not None else _page_stride_bytes(kv_cache, int(D))
    eff_max_seq = int(max_seq_len) if max_seq_len is not None else -1
    logits, pmax, pmin = torch.ops.ga100_turbo.fp8_paged_mqa_logits(
        q_u8, kv_cache, weights, ctx, block_tables,
        int(max_model_len), pb, eff_max_seq, True,
    )
    if B > 0 and pmax.numel() > 0:
        torch.ops.ga100_turbo.dsa_block_pruned_topk(
            logits, pmax, pmin, ctx.reshape(-1), out_indices, int(topk),
        )
    return logits


_PREFILL_SUPPORTED_SHAPES = {(32, 128), (64, 128), (16, 128), (32, 64), (16, 64)}


def _can_use_cuda_prefill_mqa(q: torch.Tensor, kv: tuple[torch.Tensor, torch.Tensor]) -> bool:
    if os.environ.get("VLLM_GA100_TURBO_PREFILL_MQA", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    if not isinstance(kv, (tuple, list)) or len(kv) != 2:
        return False
    k_fp8, k_scale = kv
    if not q.is_cuda or not k_fp8.is_cuda or not k_scale.is_cuda:
        return False
    if q.dim() != 3 or k_fp8.dim() != 2:
        return False
    _, H, D = q.shape
    if (int(H), int(D)) not in _PREFILL_SUPPORTED_SHAPES:
        return False
    if int(k_fp8.shape[1]) != int(D) or q.stride(2) != 1:
        return False
    return True


def fp8_prefill_mqa_logits_fast(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    tiles_per_prog: int = 0,
    variant: int = 0,
) -> torch.Tensor:
    k_fp8, k_scale = kv
    q_u8 = q.view(torch.uint8) if q.dtype != torch.uint8 else q
    k_u8 = k_fp8.view(torch.uint8) if k_fp8.dtype != torch.uint8 else k_fp8
    num_sms = int(torch.cuda.get_device_properties(q_u8.device).multi_processor_count)
    return torch.ops.ga100_turbo.fp8_prefill_mqa_logits(
        q_u8, k_u8, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke,
        int(tiles_per_prog), int(variant), num_sms,
    )
