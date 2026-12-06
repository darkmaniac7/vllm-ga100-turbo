from unittest.mock import patch, sentinel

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


if __name__ == "__main__":
    test_prefill_hook_preserves_explicit_tuning()
