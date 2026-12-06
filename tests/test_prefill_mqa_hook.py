from unittest.mock import patch, sentinel

import torch
from vllm.sm80.kernels.attention import triton_mqa_logits as mqa
from vllm_ga100_turbo import dsa_indexer as dsa


def test_prefill_hook_preserves_explicit_tuning():
    inputs = (sentinel.q, sentinel.kv, sentinel.weights, sentinel.ks, sentinel.ke)
    with (
        patch.object(mqa, "fp8_mqa_logits_triton", autospec=True) as triton,
        patch.object(mqa, "fp8_paged_mqa_logits_triton"),
        patch.object(mqa, "_ga100_turbo_dsa_installed", False, create=True),
        patch.object(dsa, "_can_use_cuda_prefill_mqa", return_value=True),
        patch.object(dsa, "fp8_prefill_mqa_logits_fast") as cuda,
    ):
        assert dsa.install_kimi_dsa_indexer_hook()
        assert mqa.fp8_mqa_logits_triton(*inputs, 64, num_warps=8) is triton.return_value
        triton.assert_called_once_with(*inputs, 64, num_warps=8)
        assert mqa.fp8_mqa_logits_triton(*inputs) is cuda.return_value
        cuda.assert_called_once_with(*inputs)


def test_paged_hook_preserves_explicit_tuning():
    q = torch.empty((1, 8, 32, 128), dtype=torch.uint8)
    inputs = (q, sentinel.kv, sentinel.weights, sentinel.lens, sentinel.tables, 8192)
    with (
        patch.object(mqa, "fp8_mqa_logits_triton"),
        patch.object(mqa, "fp8_paged_mqa_logits_triton", autospec=True) as triton,
        patch.object(mqa, "_ga100_turbo_dsa_installed", False, create=True),
        patch.object(dsa, "_can_use_cuda_mqa", return_value=True),
        patch.object(dsa, "fp8_paged_mqa_logits_cuda", return_value=(sentinel.out, None, None)) as cuda,
    ):
        assert dsa.install_kimi_dsa_indexer_hook()
        run = mqa.fp8_paged_mqa_logits_triton
        assert run(*inputs, 512, 4, num_stages=3) is triton.return_value
        triton.assert_called_once_with(*inputs, 512, 4, num_stages=3)
        assert run(*inputs, max_seq_len=512, tiles_per_prog=2) is triton.return_value
        triton.assert_called_with(*inputs, 512, tiles_per_prog=2)
        cuda.assert_not_called()
        assert run(*inputs, max_seq_len=512) is sentinel.out
        cuda.assert_called_once_with(*inputs, max_seq_len=512, emit_page_bounds=False)


if __name__ == "__main__":
    test_prefill_hook_preserves_explicit_tuning()
    test_paged_hook_preserves_explicit_tuning()
