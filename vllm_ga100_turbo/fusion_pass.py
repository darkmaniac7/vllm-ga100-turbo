"""
SM80 Fused 1-Shot AllReduce + Residual Add + RMSNorm Inductor Pass for vLLM.

Stock vLLM `allreduce_rms_fusion.py` only enables FlashInfer AR+RMSNorm fusion on
SM90/SM100+ and ROCm AITER, leaving Ampere SM80 with 0 fused layers.
This pass brings our hand-assembled SM80 SASS 1-shot fused kernel into vLLM's
torch.compile FX graph for BOTH Standard RMSNorm (Llama/Qwen3/GLM) AND
Gemma-style `(1 + weight)` RMSNorm (Qwen3.5)!
"""
from __future__ import annotations

import logging
import torch
import torch.fx as fx
import torch._inductor.pattern_matcher as pm
from torch._inductor.pattern_matcher import PatternMatcherPass

import vllm.ir.ops
from vllm.compilation.passes.inductor_pass import enable_fake_mode
from vllm.compilation.passes.vllm_inductor_pass import (
    VllmInductorPass,
    VllmPatternMatcherPass,
)
from vllm.config import VllmConfig
from vllm.config.utils import Range
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size

from .communicator import get_active_tp_comm

logger = logging.getLogger("vllm.ga100_turbo")


def _bf16_norm_check(match: pm.Match) -> bool:
    for node in match.nodes:
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor) and val.dtype not in (torch.bfloat16, torch.float32):
            return False
    return True


class Ga100Sm80AllReduceFusionPass(VllmPatternMatcherPass):
    def __init__(self, config: VllmConfig) -> None:
        super().__init__(config)
        self.disabled = True
        self.tp_size = get_tensor_model_parallel_world_size()
        if self.tp_size not in (2, 4, 8):
            return
        if config.model_config is None:
            return
        if self.model_dtype != torch.bfloat16:
            return
        comm = get_active_tp_comm()
        if comm is None or comm.disabled:
            return

        self.patterns = PatternMatcherPass(pass_name="ga100_sm80_allreduce_fusion_pass")
        self.register_patterns()
        self.disabled = False
        logger.info(
            "[ga100_turbo] Enabled SM80 Fused AllReduce+Residual+RMSNorm Inductor pass (TP%d, dtype=bf16)",
            self.tp_size,
        )

    @enable_fake_mode
    def register_patterns(self) -> None:
        dev = self.device

        def _empty(*shape):
            return torch.empty(shape, dtype=torch.bfloat16, device=dev)

        for eps in (1e-5, 1e-6):
            # 1. Gemma Fused Add + RMSNorm (Qwen3.5: weight.float() + 1.0)
            def pat_add_gemma(residual: torch.Tensor, inp: torch.Tensor, weight: torch.Tensor):
                ar = tensor_model_parallel_all_reduce(inp)
                rms, res = vllm.ir.ops.fused_add_rms_norm(ar, residual, weight.float() + 1.0, eps)
                return rms, res

            def rep_add_gemma(residual: torch.Tensor, inp: torch.Tensor, weight: torch.Tensor):
                return torch.ops.ga100_turbo.fused_ar_add_rms_bf16(inp, residual, weight, eps, True)

            inputs_add = [_empty(4, 16), _empty(4, 16), _empty(16)]
            pm.register_replacement(pat_add_gemma, rep_add_gemma, inputs_add, pm.fwd_only, self.patterns, extra_check=_bf16_norm_check)
            pm.register_replacement(
                lambda r, x, w: pat_add_gemma(r, x, w)[0],
                lambda r, x, w: rep_add_gemma(r, x, w)[0],
                inputs_add, pm.fwd_only, self.patterns, extra_check=_bf16_norm_check,
            )

            # 2. Gemma RMSNorm without residual (first layer)
            def pat_gemma(inp: torch.Tensor, weight: torch.Tensor):
                ar = tensor_model_parallel_all_reduce(inp)
                rms = vllm.ir.ops.rms_norm(ar, weight.float() + 1.0, eps)
                return rms, ar

            def rep_gemma(inp: torch.Tensor, weight: torch.Tensor):
                return torch.ops.ga100_turbo.fused_ar_rms_bf16(inp, weight, eps, True)

            inputs_nores = [_empty(4, 16), _empty(16)]
            pm.register_replacement(pat_gemma, rep_gemma, inputs_nores, pm.fwd_only, self.patterns, extra_check=_bf16_norm_check)
            pm.register_replacement(
                lambda x, w: pat_gemma(x, w)[0],
                lambda x, w: rep_gemma(x, w)[0],
                inputs_nores, pm.fwd_only, self.patterns, extra_check=_bf16_norm_check,
            )

            # 3. Standard Fused Add + RMSNorm (Llama / Qwen3 / DeepSeek / GLM)
            def pat_add_std(residual: torch.Tensor, inp: torch.Tensor, weight: torch.Tensor):
                ar = tensor_model_parallel_all_reduce(inp)
                rms, res = vllm.ir.ops.fused_add_rms_norm(ar, residual, weight, eps)
                return rms, res

            def rep_add_std(residual: torch.Tensor, inp: torch.Tensor, weight: torch.Tensor):
                return torch.ops.ga100_turbo.fused_ar_add_rms_bf16(inp, residual, weight, eps, False)

            pm.register_replacement(pat_add_std, rep_add_std, inputs_add, pm.fwd_only, self.patterns, extra_check=_bf16_norm_check)
            pm.register_replacement(
                lambda r, x, w: pat_add_std(r, x, w)[0],
                lambda r, x, w: rep_add_std(r, x, w)[0],
                inputs_add, pm.fwd_only, self.patterns, extra_check=_bf16_norm_check,
            )

            # 4. Standard RMSNorm without residual
            def pat_std(inp: torch.Tensor, weight: torch.Tensor):
                ar = tensor_model_parallel_all_reduce(inp)
                rms = vllm.ir.ops.rms_norm(ar, weight, eps)
                return rms, ar

            def rep_std(inp: torch.Tensor, weight: torch.Tensor):
                return torch.ops.ga100_turbo.fused_ar_rms_bf16(inp, weight, eps, False)

            pm.register_replacement(pat_std, rep_std, inputs_nores, pm.fwd_only, self.patterns, extra_check=_bf16_norm_check)
            pm.register_replacement(
                lambda x, w: pat_std(x, w)[0],
                lambda x, w: rep_std(x, w)[0],
                inputs_nores, pm.fwd_only, self.patterns, extra_check=_bf16_norm_check,
            )

            torch._inductor.pattern_matcher._seen_patterns.clear()

    def is_applicable_for_range(self, compile_range: Range) -> bool:
        return not self.disabled

    @VllmInductorPass.time_and_log
    def __call__(self, graph: fx.Graph) -> None:
        if self.disabled:
            return
        self.matched_count = self.patterns.apply(graph)
        if self.matched_count > 0:
            logger.info(
                "[ga100_turbo] Ga100Sm80AllReduceFusionPass fused %d AllReduce+RMSNorm subgraphs!",
                self.matched_count,
            )
