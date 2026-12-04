"""
SM80 Decode Acceleration Hooks for vLLM:
  1. Eager + FULL CUDA Graph Zero-Copy Fused AllReduce + Residual + RMSNorm
     (8-CTA cooperative or legacy 1-CTA SM80 SASS, eliminates 80 launches/tok)
  2. Low-Batch (B=1..8) SM80 half2-LOP3 Marlin W4A16 Fused MoE v3
     (supports swiglu_limit clamping, zero-atomic W13+SwiGLU & W2 at B=4..8)
  3. Low-Batch (B=1..4) SM80 Dense Marlin W4A16 Linear GEMV
  4. Low-Batch (B=1..4) SM80 HBM-Saturating BF16 Skinny GEMV
  5. Opt-in Q8_0 (32-elem blocks, FP16 scales) DP4A Dense/LM-Head GEMV (B=1..8)
  6. Fused 2-Launch Q8_0 Shared-Expert & Dense MLP (Qwen3.5 gated + GLM-5.3 ungated, B=1..8)
  7. Fused 1-Launch Q8_0 GDN QKVZ + ba Input Projection for Qwen3.5 (B=1..8)
  8. Fast 1-CTA SM80 Softmax + Top-8 of 256 Router Kernel (B=1..8)
"""
from __future__ import annotations

import inspect
import logging
import os
import torch

from .communicator import get_active_tp_comm

logger = logging.getLogger("vllm.ga100_turbo")

_LORA_WRAPPER_ATTRS = (
    "base_layer",
    "lora_a_stacked",
    "lora_b_stacked",
    "punica_wrapper",
    "active_lora_ids",
)


def _is_unwrapped_linear(mod, allowed_types: tuple[type, ...]) -> bool:
    if mod is None or type(mod) not in allowed_types:
        return False
    for attr in _LORA_WRAPPER_ATTRS:
        if hasattr(mod, attr):
            return False
    return True


def _qwen_gdn_is_compatible(cls) -> bool:
    try:
        sig = inspect.signature(cls.forward_cuda)
    except Exception:
        return False
    if "qkvz_input" not in sig.parameters:
        return False
    for attr in ("_output_projection", "split_ba", "fix_query_key_value_ordering"):
        if not hasattr(cls, attr):
            return False
    try:
        init_src = inspect.getsource(cls.__init__)
        if "_fused_gdn_gated_rms_norm" not in init_src:
            return False
    except Exception:
        pass
    return True


def _env_on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


def _eager_fuse_mode() -> str:
    val = os.environ.get("VLLM_GA100_TURBO_EAGER_FUSE", "0").strip().lower()
    if val in ("0", "false", "no", "off", ""):
        return "off"
    if val in ("1cta", "single"):
        return "1cta"
    return "multi"


def _q8_max_b() -> int:
    return max(1, min(8, int(os.environ.get("VLLM_GA100_TURBO_Q8_MAX_B", "8"))))


def _extract_moe_swiglu_params(experts_mod) -> tuple[bool, float]:
    """Return (supported, swiglu_limit) for MarlinExperts activation config."""
    act_cfg = getattr(experts_mod, "activation_config", None)
    if act_cfg is not None:
        raw_alpha = getattr(act_cfg, "alpha", 1.0)
        raw_beta = getattr(act_cfg, "beta", 0.0)
        alpha = 1.0 if raw_alpha is None else float(raw_alpha)
        beta = 0.0 if raw_beta is None else float(raw_beta)
        if alpha != 1.0 or beta != 0.0:
            return False, 0.0
        raw_lim = getattr(act_cfg, "clamp_limit", None)
        if raw_lim is None:
            raw_lim = getattr(act_cfg, "limit", None)
        if raw_lim is not None:
            return True, float(raw_lim)
    moe_cfg = getattr(experts_mod, "moe_config", None)
    if moe_cfg is not None:
        raw_alpha = getattr(moe_cfg, "swiglu_alpha", None)
        raw_beta = getattr(moe_cfg, "swiglu_beta", None)
        if (raw_alpha is not None and float(raw_alpha) != 1.0) or (
            raw_beta is not None and float(raw_beta) != 0.0
        ):
            return False, 0.0
        raw_lim = getattr(moe_cfg, "swiglu_limit", None)
        if raw_lim is not None:
            return True, float(raw_lim)
    return True, 0.0


def install_all_decode_hooks() -> None:
    eager_mode = _eager_fuse_mode()
    if eager_mode != "off":
        if not _install_fused_ar_gemma_norm_hook(eager_mode):
            _install_qwen35_eager_ar_rms_fusion(eager_mode)
    if _env_on("VLLM_GA100_TURBO_MARLIN_MOE", "0"):
        _install_marlin_moe_decode_hook()
    if _env_on("VLLM_GA100_TURBO_TOPK_FAST", "0"):
        _install_topk8_256_hook()
    if _env_on("VLLM_GA100_TURBO_MARLIN_LINEAR", "0"):
        _install_marlin_linear_decode_hook()
    if _env_on("VLLM_GA100_TURBO_BF16_GEMV", "1"):
        _install_bf16_gemv_hook()
    if _env_on("VLLM_GA100_TURBO_Q8_DENSE", "0"):
        _install_q8_dense_hooks()
        if _env_on("VLLM_GA100_TURBO_SHARED_FUSE", "1"):
            _install_q8_shared_expert_hook()
            _install_glm5next_mlp_hook()
        if _env_on("VLLM_GA100_TURBO_GDN_FUSE", "1"):
            _install_qwen_gdn_fuse_hook()


# ---------------------------------------------------------------------------
# 0. SM80 fused AllReduce + Residual + GemmaRMSNorm behind vLLM's own
#    fused_allreduce_gemma_rms_norm entry point (live vllm.models.qwen3_5 path).
#    Supports 8-CTA cooperative SASS ("multi"/"1") or legacy 1-CTA ("1cta").
# ---------------------------------------------------------------------------
def _install_fused_ar_gemma_norm_hook(mode: str = "multi") -> bool:
    try:
        import vllm.model_executor.layers.fused_allreduce_gemma_rms_norm as far
    except Exception:
        return False
    if getattr(far, "_ga100_turbo_patched", False):
        return True
    orig = far.fused_allreduce_gemma_rms_norm
    use_mcta = (mode == "multi")
    logged = [False]

    def turbo_fused_allreduce_gemma_rms_norm(hidden_states, residual, norm):
        comm = get_active_tp_comm()
        if (
            comm is not None
            and residual is not None
            and hidden_states.is_contiguous()
            and residual.is_contiguous()
            and norm.weight.dtype == torch.bfloat16
            and comm.should_use_fused(hidden_states)
        ):
            if not logged[0]:
                logged[0] = True
                logger.info(
                    "[ga100_turbo] SM80 fused AR+Res+GemmaRMSNorm ACTIVE (mode=%s, vllm fused_allreduce_gemma_rms_norm)",
                    "8-CTA" if use_mcta else "1-CTA",
                )
            op = (
                torch.ops.ga100_turbo.fused_ar_add_rms_mcta_inplace_bf16
                if use_mcta
                else torch.ops.ga100_turbo.fused_ar_add_rms_1cta_inplace_bf16
            )
            return op(hidden_states, residual, norm.weight, float(norm.variance_epsilon), True)
        return orig(hidden_states, residual, norm)

    far.fused_allreduce_gemma_rms_norm = turbo_fused_allreduce_gemma_rms_norm
    far._ga100_turbo_patched = True
    import sys as _sys
    n = 0
    for mod_name in ("vllm.models.qwen3_5.nvidia.model", "vllm.models.qwen3_5.amd.model", "vllm.models.qwen3_5.nvidia.mtp"):
        try:
            __import__(mod_name)
            mod = _sys.modules[mod_name]
        except Exception:
            continue
        cur = getattr(mod, "fused_allreduce_gemma_rms_norm", None)
        if cur is orig:
            mod.fused_allreduce_gemma_rms_norm = turbo_fused_allreduce_gemma_rms_norm
            n += 1
        elif cur is turbo_fused_allreduce_gemma_rms_norm:
            n += 1
    logger.info("[ga100_turbo] fused_allreduce_gemma_rms_norm hook installed (mode=%s, %d model modules)", mode, n)
    return n > 0


# ---------------------------------------------------------------------------
# 1. Direct Eager + FULL CUDA Graph AR+Residual+GemmaRMSNorm Fusion for Qwen3.5
# ---------------------------------------------------------------------------
def _install_qwen35_eager_ar_rms_fusion(mode: str = "multi") -> None:
    try:
        from vllm.model_executor.models.qwen3_next import (
            Qwen3NextDecoderLayer,
            Qwen3NextModel,
        )
        from vllm.distributed import tensor_model_parallel_all_reduce
        from vllm.distributed.parallel_state import (
            get_pp_group,
            get_tensor_model_parallel_world_size,
        )
    except Exception:
        return

    if getattr(Qwen3NextDecoderLayer, "_ga100_turbo_fused", False):
        return

    orig_layer_forward = Qwen3NextDecoderLayer.forward
    orig_model_forward = Qwen3NextModel.forward
    use_mcta = (mode == "multi")

    def _enable_layer_fusion(layer: Qwen3NextDecoderLayer) -> bool:
        flag = getattr(layer, "_ga100_turbo_ar_fused", None)
        if flag is not None:
            return flag
        comm = get_active_tp_comm()
        tp_size = get_tensor_model_parallel_world_size()
        pp_size = get_pp_group().world_size
        can_fuse = (
            comm is not None
            and not comm.disabled
            and tp_size in (2, 4, 8)
            and pp_size == 1
            and not getattr(layer, "use_attn_reduce_scatter_for_moe", False)
            and not getattr(layer, "layer_scale", False)
        )
        if can_fuse:
            attn_ok = False
            if layer.layer_type == "linear_attention" and hasattr(layer, "linear_attn"):
                if hasattr(layer.linear_attn, "out_proj") and hasattr(layer.linear_attn.out_proj, "reduce_results"):
                    layer.linear_attn.out_proj.reduce_results = False
                    attn_ok = True
            elif layer.layer_type == "full_attention" and hasattr(layer, "self_attn"):
                if hasattr(layer.self_attn, "o_proj") and hasattr(layer.self_attn.o_proj, "reduce_results"):
                    layer.self_attn.o_proj.reduce_results = False
                    attn_ok = True

            mlp_ok = False
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and not getattr(layer, "_ga100_turbo_no_mlp_fuse", False):
                experts = getattr(mlp, "experts", None)
                moe_cfg = getattr(experts, "moe_config", None) if experts is not None else None
                if (
                    experts is not None
                    and moe_cfg is not None
                    and hasattr(moe_cfg, "skip_final_all_reduce")
                    and not getattr(mlp, "replicate_shared_expert", False)
                    and not getattr(mlp, "is_sequence_parallel", False)
                    and not getattr(experts, "_fused_output_is_reduced", False)
                    and getattr(moe_cfg, "dp_size", 1) == 1
                    and getattr(moe_cfg, "ep_size", 1) == 1
                    and not getattr(moe_cfg, "is_sequence_parallel", False)
                ):
                    moe_cfg.skip_final_all_reduce = True
                    mlp_ok = True
                elif (
                    experts is not None
                    and hasattr(experts, "reduce_results")
                    and not getattr(mlp, "replicate_shared_expert", False)
                    and not getattr(mlp, "is_sequence_parallel", False)
                ):
                    experts.reduce_results = False
                    mlp_ok = True
                elif hasattr(mlp, "down_proj") and hasattr(mlp.down_proj, "reduce_results"):
                    mlp.down_proj.reduce_results = False
                    mlp_ok = True

            layer._ga100_turbo_attn_fused = attn_ok
            layer._ga100_turbo_mlp_fused = mlp_ok
            can_fuse = attn_ok or mlp_ok
            if can_fuse and layer.layer_idx == 0:
                logger.info(
                    "[ga100_turbo] Eager/CUDAGraph AR+Res+GemmaRMSNorm fusion ACTIVE on Qwen3.5 (mode=%s, attn=%s, mlp=%s)",
                    "8-CTA" if use_mcta else "1-CTA", attn_ok, mlp_ok,
                )
        else:
            layer._ga100_turbo_attn_fused = False
            layer._ga100_turbo_mlp_fused = False
        layer._ga100_turbo_ar_fused = can_fuse
        return can_fuse

    def _fused_ar_rms(hidden_states, residual, norm_mod):
        comm = get_active_tp_comm()
        if comm is not None and comm.should_use_fused(hidden_states):
            op = (
                torch.ops.ga100_turbo.fused_ar_add_rms_mcta_inplace_bf16
                if use_mcta
                else torch.ops.ga100_turbo.fused_ar_add_rms_1cta_inplace_bf16
            )
            return op(
                hidden_states,
                residual,
                norm_mod.weight,
                float(norm_mod.variance_epsilon),
                True,
            )
        hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        return norm_mod(hidden_states, residual)

    def turbo_layer_forward(self, hidden_states, residual, positions, **kwargs):
        if not _enable_layer_fusion(self):
            return orig_layer_forward(self, hidden_states, residual, positions, **kwargs)

        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        elif getattr(self, "_ga100_turbo_prev_mlp_fused", False):
            hidden_states, residual = _fused_ar_rms(hidden_states, residual, self.input_layernorm)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states=hidden_states)
        else:
            hidden_states = self.self_attn(hidden_states=hidden_states, positions=positions)

        if self._ga100_turbo_attn_fused:
            hidden_states, residual = _fused_ar_rms(hidden_states, residual, self.post_attention_layernorm)
        else:
            hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)

        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual

    def turbo_model_forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if not getattr(self, "_ga100_turbo_linked", False):
            self._ga100_turbo_linked = True
            can_fuse_mlp = (
                not getattr(self, "aux_hidden_state_layers", ())
                and not getattr(self, "use_sequence_parallel", False)
                and get_pp_group().world_size == 1
            )
            prev_fused = False
            for layer in self.layers[self.start_layer : self.end_layer]:
                if not can_fuse_mlp:
                    layer._ga100_turbo_no_mlp_fuse = True
                _enable_layer_fusion(layer)
                layer._ga100_turbo_prev_mlp_fused = prev_fused
                prev_fused = bool(getattr(layer, "_ga100_turbo_mlp_fused", False))
            self._ga100_turbo_last_mlp_fused = prev_fused and can_fuse_mlp

        if (
            not getattr(self, "_ga100_turbo_last_mlp_fused", False)
            or intermediate_tensors is not None
            or getattr(self, "aux_hidden_state_layers", ())
            or getattr(self, "use_sequence_parallel", False)
        ):
            return orig_model_forward(self, input_ids, positions, intermediate_tensors, inputs_embeds)

        hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        residual = None
        for layer in self.layers[self.start_layer : self.end_layer]:
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
        hidden_states, _ = _fused_ar_rms(hidden_states, residual, self.norm)
        return hidden_states

    Qwen3NextDecoderLayer.forward = turbo_layer_forward
    Qwen3NextModel.forward = turbo_model_forward
    Qwen3NextDecoderLayer._ga100_turbo_fused = True


# ---------------------------------------------------------------------------
# 2. Low-Batch (B=1..8) SM80 Fused Marlin W4A16 MoE Decode Hook
#    Supports DFlash2 k=7 verify (B=8) and proper activation_config.clamp_limit!
# ---------------------------------------------------------------------------
def _install_marlin_moe_decode_hook() -> None:
    try:
        from vllm.model_executor.layers.fused_moe.experts import marlin_moe
        from vllm.scalar_type import scalar_types
    except Exception:
        return

    MarlinExperts = getattr(marlin_moe, "MarlinExperts", None)
    if MarlinExperts is None or getattr(MarlinExperts, "_ga100_turbo_patched", False):
        return

    orig_apply = MarlinExperts.apply
    max_b = max(1, min(16, int(os.environ.get("VLLM_GA100_TURBO_MOE_MAX_B", "8"))))
    noatomic_pref = os.environ.get("VLLM_GA100_TURBO_MOE_NOATOMIC", "auto").strip().lower()
    uint4b8_id = scalar_types.uint4b8.id
    _logged = [False]
    _bufs: dict = {}

    def _moe_v3_wins(B: int, N: int) -> bool:
        return 1 <= B <= max_b

    def _use_noatomic(B: int, N: int, top_k: int) -> bool:
        smem_bytes = top_k * N * 2
        if smem_bytes > 49152:
            return False
        if noatomic_pref in ("1", "true", "yes", "on"):
            return True
        if noatomic_pref in ("0", "false", "no", "off"):
            return False
        return (N <= 128) or (B >= 4 and smem_bytes <= 32768)

    def _get_bufs(dev, N, K, top_k):
        buf_b = max(8, max_b)
        key = (dev.index, N, K, top_k, buf_b)
        buf = _bufs.get(key)
        if buf is None and not torch.cuda.is_current_stream_capturing():
            buf = (
                torch.zeros(buf_b * top_k * 2 * N, device=dev, dtype=torch.float32),
                torch.empty(buf_b * top_k * N, device=dev, dtype=torch.float16),
                torch.zeros(buf_b * K, device=dev, dtype=torch.float32),
            )
            _bufs[key] = buf
        return buf

    def turbo_marlin_moe_apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        B = hidden_states.shape[0]
        if (
            hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.dim() == 2
            and w2.dim() == 3
        ):
            bufs = _get_bufs(hidden_states.device, w2.shape[1] * 16, hidden_states.shape[1], topk_ids.shape[1])
        else:
            bufs = None
        if (
            bufs is not None
            and 1 <= B <= max_b
            and self.quant_type_id == uint4b8_id
            and expert_map is None
            and getattr(self, "_lora_context", None) is None
            and not getattr(self, "_uses_post_gemm2_hook", lambda _b: False)(B)
            and self.w1_bias is None
            and self.w2_bias is None
            and self.g1_alphas is None
            and self.g2_alphas is None
            and (self.w1_zp is None or self.w1_zp.numel() == 0)
            and (self.w2_zp is None or self.w2_zp.numel() == 0)
            and a1q_scale is None
            and a2_scale is None
            and self.w1_scale is not None
            and self.w2_scale is not None
            and output.is_contiguous()
        ):
            K = hidden_states.shape[1]
            N = w2.shape[1] * 16
            top_k = topk_ids.shape[1]
            act_name = str(getattr(activation, "name", activation)).upper()
            is_silu = ("SILU" in act_name) and ("NO_MUL" not in act_name)
            act_ok, swiglu_limit = _extract_moe_swiglu_params(self)
            if (
                is_silu
                and act_ok
                and _moe_v3_wins(B, N)
                and K % 128 == 0
                and N % 128 == 0
                and self.w1_scale.shape[1] == K // 128
                and self.w2_scale.shape[1] == N // 128
            ):
                use_noatomic = _use_noatomic(B, N, top_k)
                if not _logged[0]:
                    _logged[0] = True
                    logger.info(
                        "[ga100_turbo] SM80 MoE v3 half2-LOP3 decode ACTIVE (K=%d, N=%d, top_k=%d, max_b=%d, noatomic=%s, limit=%.1f)",
                        K, N, top_k, max_b, use_noatomic, swiglu_limit,
                    )
                torch.ops.ga100_turbo.moe_decode_v3(
                    hidden_states, w1, self.w1_scale, w2, self.w2_scale, topk_ids, topk_weights,
                    bufs[0], bufs[1], bufs[2], output.view(B, K), swiglu_limit,
                    bool(apply_router_weight_on_input), not bool(apply_router_weight_on_input),
                    use_noatomic,
                )
                return

        return orig_apply(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        )

    MarlinExperts.apply = turbo_marlin_moe_apply
    MarlinExperts._ga100_turbo_patched = True


# ---------------------------------------------------------------------------
# 3. Low-Batch (B=1..4) SM80 Dense Marlin W4A16 Linear GEMV Hook
# ---------------------------------------------------------------------------
def _install_marlin_linear_decode_hook() -> None:
    try:
        from vllm.model_executor.layers.quantization.utils import marlin_utils
        from vllm.scalar_type import scalar_types
    except Exception:
        return

    if getattr(marlin_utils, "_ga100_turbo_lin_patched", False):
        return

    orig_apply_lin = marlin_utils.apply_gptq_marlin_linear
    max_b = int(os.environ.get("VLLM_GA100_TURBO_MARLIN_LIN_MAX_B", "1"))
    uint4b8_id = scalar_types.uint4b8.id

    def turbo_apply_gptq_marlin_linear(
        input,
        weight,
        weight_scale,
        weight_zp,
        workspace,
        wtype,
        output_size_per_partition,
        input_size_per_partition,
        bias=None,
        use_fp32_reduce=True,
    ):
        if (
            input.is_cuda
            and input.dtype == torch.bfloat16
            and wtype.id == uint4b8_id
            and bias is None
            and (weight_zp is None or weight_zp.numel() == 0)
        ):
            x2d = input.reshape(-1, input.shape[-1])
            B, K = x2d.shape
            padded_n, padded_k = marlin_utils.marlin_repacked_nk(weight, 4)
            if (
                1 <= B <= max_b
                and K == padded_k
                and K >= 128
                and (K % 128) == 0
                and (padded_n % 64) == 0
                and weight_scale.shape[0] == K // 128
                and output_size_per_partition == padded_n
            ):
                out = torch.ops.ga100_turbo.marlin_linear_decode_bf16(x2d, weight, weight_scale, bias)
                return out.reshape(input.shape[:-1] + (output_size_per_partition,))
        return orig_apply_lin(
            input, weight, weight_scale, weight_zp, workspace, wtype,
            output_size_per_partition, input_size_per_partition, bias, use_fp32_reduce,
        )

    marlin_utils.apply_gptq_marlin_linear = turbo_apply_gptq_marlin_linear
    marlin_utils._ga100_turbo_lin_patched = True


# ---------------------------------------------------------------------------
# 4. Low-Batch (B=1..4) SM80 HBM-Saturating BF16 Skinny GEMV Hook
# ---------------------------------------------------------------------------
def _install_bf16_gemv_hook() -> None:
    try:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    except Exception:
        return

    if getattr(UnquantizedLinearMethod, "_ga100_turbo_gemv_patched", False):
        return

    orig_apply = UnquantizedLinearMethod.apply
    max_b = int(os.environ.get("VLLM_GA100_TURBO_BF16_MAX_B", "4"))
    max_n_b1 = int(os.environ.get("VLLM_GA100_TURBO_BF16_MAX_N", "16384"))
    max_n_multi = int(os.environ.get("VLLM_GA100_TURBO_BF16_MULTI_MAX_N", "64"))

    def turbo_unquantized_apply(self, layer, x, bias=None):
        if (
            isinstance(x, torch.Tensor)
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and hasattr(layer, "weight")
            and layer.weight.dtype == torch.bfloat16
            and layer.weight.ndim == 2
        ):
            K = x.shape[-1]
            B = x.numel() // K
            N = layer.weight.shape[0]
            n_lim = max_n_b1 if B == 1 else max_n_multi
            if 1 <= B <= max_b and (K & 7) == 0 and N <= n_lim:
                return torch.ops.ga100_turbo.bf16_gemv(x, layer.weight, bias)
        return orig_apply(self, layer, x, bias)

    UnquantizedLinearMethod.apply = turbo_unquantized_apply
    UnquantizedLinearMethod._ga100_turbo_gemv_patched = True


# ---------------------------------------------------------------------------
# 5. Opt-in int8 (Q8_0-style, 32-element blocks) decode path for BF16 dense
#    linears and the LM head. Supports B=1..8 (controllable via Q8_MAX_B).
# ---------------------------------------------------------------------------
def _q8_use(B: int, K: int, N: int, max_b: int = 8, all_shapes: bool = True) -> bool:
    if B < 1 or B > max_b:
        return False
    if all_shapes:
        return True
    if B <= 2:
        return True
    if B <= 4:
        return K <= 1024 or (K <= 2048 and N >= 8192)
    return False


def _q8_rpc(N: int) -> int:
    if N >= 100000:
        return 64
    if N >= 8192:
        return 32
    if N >= 1024:
        return 8
    return 4


def _q8_prepare(layer) -> None:
    w = getattr(layer, "weight", None)
    if (
        w is None
        or not isinstance(w, torch.Tensor)
        or not w.is_cuda
        or w.dtype != torch.bfloat16
        or w.ndim != 2
        or w.shape[0] < 512
        or (w.shape[1] % 32) != 0
        or w.shape[1] > 8192
    ):
        return
    if _env_on("VLLM_GA100_TURBO_Q6_LMHEAD", "0") and int(w.shape[0]) >= 50000:
        ql, qh, sc = torch.ops.ga100_turbo.q6_quantize_weight(w.data)
        layer._ga100_q6 = (ql, qh, sc, _q8_rpc(int(w.shape[0])))
        return
    q, sc = torch.ops.ga100_turbo.q8_quantize_weight(w.data)
    layer._ga100_q8 = (q, sc, _q8_rpc(int(w.shape[0])))


def _q8_apply(layer, x, bias, max_b: int, all_shapes: bool):
    if not isinstance(x, torch.Tensor) or not x.is_cuda or x.dtype != torch.bfloat16:
        return None
    q6 = getattr(layer, "_ga100_q6", None)
    if q6 is not None:
        K = x.shape[-1]
        B = x.numel() // K if K else 0
        ql, qh, sc, rpc = q6
        if 1 <= B <= max_b and K == ql.shape[1] * 2:
            return torch.ops.ga100_turbo.q6_gemv(x, ql, qh, sc, bias, rpc)
        return None
    q8 = getattr(layer, "_ga100_q8", None)
    if q8 is None:
        return None
    K = x.shape[-1]
    B = x.numel() // K if K else 0
    q, sc, rpc = q8
    if B < 1 or K != q.shape[1] or not _q8_use(B, K, q.shape[0], max_b, all_shapes):
        return None
    return torch.ops.ga100_turbo.q8_gemv(x, q, sc, bias, rpc)


def _install_q8_dense_hooks() -> None:
    try:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    except Exception:
        return
    if getattr(UnquantizedLinearMethod, "_ga100_q8_patched", False):
        return
    max_b = _q8_max_b()
    all_shapes = _env_on("VLLM_GA100_TURBO_Q8_ALL_SHAPES", "1")
    logged = [False]

    def wrap_pwal(orig):
        def pwal(self, layer):
            orig(self, layer)
            try:
                _q8_prepare(layer)
            except Exception as e:
                logger.warning("[ga100_turbo] q8 prepare failed: %s", e)
        return pwal

    def wrap_apply(orig):
        def apply(self, layer, x, bias=None):
            y = _q8_apply(layer, x, bias, max_b, all_shapes)
            if y is not None:
                if not logged[0]:
                    logged[0] = True
                    logger.info("[ga100_turbo] int8 dense/LM-head decode GEMV ACTIVE (B<=%d, all_shapes=%s)", max_b, all_shapes)
                return y
            return orig(self, layer, x, bias)
        return apply

    for cls in (UnquantizedLinearMethod, UnquantizedEmbeddingMethod):
        cls.process_weights_after_loading = wrap_pwal(cls.process_weights_after_loading)
        cls.apply = wrap_apply(cls.apply)
    UnquantizedLinearMethod._ga100_q8_patched = True
    logger.info("[ga100_turbo] int8 dense decode hooks installed (B<=%d, all_shapes=%s)", max_b, all_shapes)


# ---------------------------------------------------------------------------
# 6A. Fused 2-Launch Q8 Shared-Expert for Qwen3.5 (B=1..8, replaces 6 launches/layer)
#     Fuses gate_up_proj + SiluAndMul + expert_gate + sigmoid + down_proj + mul
# ---------------------------------------------------------------------------
def _install_q8_shared_expert_hook() -> None:
    try:
        from vllm.model_executor.layers.linear import (
            MergedColumnParallelLinear,
            ReplicatedLinear,
            RowParallelLinear,
            UnquantizedLinearMethod,
        )
        from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP
        from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size
    except Exception:
        return
    if getattr(Qwen3MoeMLP, "_ga100_shared_patched", False):
        return

    orig_fwd = Qwen3MoeMLP.forward
    max_b = _q8_max_b()
    logged = [False]
    _scratch: dict = {}

    def _prepare_shared(mod):
        st = getattr(mod, "_ga100_shared_state", None)
        if st is not None:
            return st
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            gu_mod = getattr(mod, "gate_up_proj", None)
            dn_mod = getattr(mod, "down_proj", None)
            sg_mod = getattr(mod, "expert_gate", None)
            if (
                not _is_unwrapped_linear(gu_mod, (MergedColumnParallelLinear,))
                or not _is_unwrapped_linear(dn_mod, (RowParallelLinear,))
                or not _is_unwrapped_linear(sg_mod, (torch.nn.Linear, ReplicatedLinear))
                or not isinstance(getattr(gu_mod, "quant_method", None), UnquantizedLinearMethod)
                or not isinstance(getattr(dn_mod, "quant_method", None), UnquantizedLinearMethod)
                or (
                    hasattr(sg_mod, "quant_method")
                    and not isinstance(getattr(sg_mod, "quant_method", None), UnquantizedLinearMethod)
                )
            ):
                mod._ga100_shared_state = False
                return False
            gu_w = gu_mod.weight
            dn_w = dn_mod.weight
            sg_w = sg_mod.weight
            if (
                sg_w is None
                or not gu_w.is_cuda or not dn_w.is_cuda or not sg_w.is_cuda
                or gu_w.dtype != torch.bfloat16 or dn_w.dtype != torch.bfloat16 or sg_w.dtype != torch.bfloat16
                or getattr(mod.gate_up_proj, "bias", None) is not None
                or getattr(mod.down_proj, "bias", None) is not None
                or getattr(sg_mod, "bias", None) is not None
            ):
                mod._ga100_shared_state = False
                return False
            tp = get_tensor_model_parallel_world_size()
            if tp > 1 and getattr(mod.down_proj, "reduce_results", True):
                mod._ga100_shared_state = False
                return False
            K = int(gu_w.shape[1])
            M = int(dn_w.shape[1])
            if int(gu_w.shape[0]) != 2 * M or int(dn_w.shape[0]) != K or (K % 32) != 0 or (M % 32) != 0 or K > 8192 or M > 8192:
                mod._ga100_shared_state = False
                return False
            q_gu, s_gu = getattr(mod.gate_up_proj, "_ga100_q8", (None, None, None))[:2]
            if q_gu is None:
                q_gu, s_gu = torch.ops.ga100_turbo.q8_quantize_weight(gu_w.data)
            q_dn, s_dn = getattr(mod.down_proj, "_ga100_q8", (None, None, None))[:2]
            if q_dn is None:
                q_dn, s_dn = torch.ops.ga100_turbo.q8_quantize_weight(dn_w.data)
            dev = gu_w.device
            skey = (dev.index, M)
            sc = _scratch.get(skey)
            if sc is None:
                sc = (
                    torch.empty((8, M), device=dev, dtype=torch.bfloat16),
                    torch.empty((8,), device=dev, dtype=torch.float32),
                )
                _scratch[skey] = sc
            st = (q_gu, s_gu, sg_w, q_dn, s_dn, sc[0], sc[1], K, M)
            mod._ga100_shared_state = st
            return st
        except Exception as e:
            logger.warning("[ga100_turbo] shared_expert prepare failed: %s", e)
            mod._ga100_shared_state = False
            return False

    def turbo_shared_fwd(self, x):
        if self.expert_gate is not None and isinstance(x, torch.Tensor) and x.is_cuda and x.dtype == torch.bfloat16:
            st = _prepare_shared(self)
            if st and st is not False:
                q_gu, s_gu, sg_w, q_dn, s_dn, mid_buf, sg_buf, K, M = st
                if x.shape[-1] == K:
                    B = x.numel() // K
                    if 1 <= B <= max_b:
                        if not logged[0]:
                            logged[0] = True
                            logger.info("[ga100_turbo] Fused 2-launch Q8 Shared-Expert ACTIVE (Qwen3MoeMLP K=%d, M=%d, B<=%d)", K, M, max_b)
                        return torch.ops.ga100_turbo.q8_shared_expert(
                            x, q_gu, s_gu, sg_w, q_dn, s_dn, mid_buf[:B], sg_buf[:B], 0.0
                        )
        return orig_fwd(self, x)

    Qwen3MoeMLP.forward = turbo_shared_fwd
    Qwen3MoeMLP._ga100_shared_patched = True
    logger.info("[ga100_turbo] Fused Q8 Shared-Expert hook installed (Qwen3MoeMLP, B<=%d)", max_b)


# ---------------------------------------------------------------------------
# 6B. Fused 2-Launch Q8 Ungated Shared-Expert & Dense MLP for GLM-5.3 (B=1..8)
#     Covers layers 0..2 dense MLPs (with TP all-reduce when reduce_results=True)
#     and layers 3..44 shared_experts (reduce_results=False) with swiglu_limit!
# ---------------------------------------------------------------------------
def _install_glm5next_mlp_hook() -> None:
    try:
        from vllm.model_executor.layers.linear import (
            MergedColumnParallelLinear,
            RowParallelLinear,
            UnquantizedLinearMethod,
        )
        from vllm.models.glm5next.common.model import Glm5NextMLP
        from vllm.distributed import tensor_model_parallel_all_reduce
        from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size
    except Exception:
        return
    if getattr(Glm5NextMLP, "_ga100_mlp_patched", False):
        return

    orig_fwd = Glm5NextMLP.forward
    max_b = _q8_max_b()
    logged = [False]
    _scratch: dict = {}

    def _prepare_glm_mlp(mod):
        st = getattr(mod, "_ga100_glm_mlp_state", None)
        if st is not None:
            return st
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            gu_mod = getattr(mod, "gate_up_proj", None)
            dn_mod = getattr(mod, "down_proj", None)
            if (
                not _is_unwrapped_linear(gu_mod, (MergedColumnParallelLinear,))
                or not _is_unwrapped_linear(dn_mod, (RowParallelLinear,))
                or not isinstance(getattr(gu_mod, "quant_method", None), UnquantizedLinearMethod)
                or not isinstance(getattr(dn_mod, "quant_method", None), UnquantizedLinearMethod)
            ):
                mod._ga100_glm_mlp_state = False
                return False
            gu_w = getattr(gu_mod, "weight", None)
            dn_w = getattr(dn_mod, "weight", None)
            if (
                gu_w is None or dn_w is None
                or not isinstance(gu_w, torch.Tensor) or not isinstance(dn_w, torch.Tensor)
                or not gu_w.is_cuda or not dn_w.is_cuda
                or gu_w.dtype != torch.bfloat16 or dn_w.dtype != torch.bfloat16
                or gu_w.ndim != 2 or dn_w.ndim != 2
                or getattr(mod.gate_up_proj, "bias", None) is not None
                or getattr(mod.down_proj, "bias", None) is not None
            ):
                mod._ga100_glm_mlp_state = False
                return False
            act_fn = getattr(mod, "act_fn", None)
            if act_fn is not None:
                alpha = float(getattr(act_fn, "alpha", 1.0))
                beta = float(getattr(act_fn, "beta", 0.0))
                if alpha != 1.0 or beta != 0.0:
                    mod._ga100_glm_mlp_state = False
                    return False
            raw_lim = getattr(mod, "swiglu_limit", None)
            if raw_lim is None and act_fn is not None:
                raw_lim = getattr(act_fn, "swiglu_limit", None)
            swiglu_limit = float(raw_lim or 0.0)
            K = int(gu_w.shape[1])
            M = int(dn_w.shape[1])
            if int(gu_w.shape[0]) != 2 * M or int(dn_w.shape[0]) != K or (K % 32) != 0 or (M % 32) != 0 or K > 8192 or M > 8192:
                mod._ga100_glm_mlp_state = False
                return False
            tp = get_tensor_model_parallel_world_size()
            dn_tp = int(getattr(mod.down_proj, "tp_size", tp))
            need_reduce = bool(getattr(mod.down_proj, "reduce_results", True)) and dn_tp > 1
            q_gu, s_gu = getattr(mod.gate_up_proj, "_ga100_q8", (None, None, None))[:2]
            if q_gu is None:
                q_gu, s_gu = torch.ops.ga100_turbo.q8_quantize_weight(gu_w.data)
            q_dn, s_dn = getattr(mod.down_proj, "_ga100_q8", (None, None, None))[:2]
            if q_dn is None:
                q_dn, s_dn = torch.ops.ga100_turbo.q8_quantize_weight(dn_w.data)
            dev = gu_w.device
            skey = (dev.index, M)
            mid_buf = _scratch.get(skey)
            if mid_buf is None:
                mid_buf = torch.empty((8, M), device=dev, dtype=torch.bfloat16)
                _scratch[skey] = mid_buf
            st = (q_gu, s_gu, q_dn, s_dn, mid_buf, K, M, swiglu_limit, need_reduce)
            mod._ga100_glm_mlp_state = st
            return st
        except Exception as e:
            logger.warning("[ga100_turbo] Glm5NextMLP prepare failed: %s", e)
            mod._ga100_glm_mlp_state = False
            return False

    def turbo_glm_mlp_fwd(self, x):
        if isinstance(x, torch.Tensor) and x.is_cuda and x.dtype == torch.bfloat16:
            st = _prepare_glm_mlp(self)
            if st and st is not False:
                q_gu, s_gu, q_dn, s_dn, mid_buf, K, M, swiglu_limit, need_reduce = st
                if x.shape[-1] == K:
                    B = x.numel() // K
                    if 1 <= B <= max_b:
                        if not logged[0]:
                            logged[0] = True
                            logger.info(
                                "[ga100_turbo] Fused 2-launch Q8 MLP ACTIVE (Glm5NextMLP K=%d, M=%d, limit=%.1f, B<=%d)",
                                K, M, swiglu_limit, max_b,
                            )
                        out = torch.ops.ga100_turbo.q8_shared_expert(
                            x, q_gu, s_gu, None, q_dn, s_dn, mid_buf[:B], None, swiglu_limit
                        )
                        if need_reduce:
                            out = tensor_model_parallel_all_reduce(out)
                        return out
        return orig_fwd(self, x)

    Glm5NextMLP.forward = turbo_glm_mlp_fwd
    Glm5NextMLP._ga100_mlp_patched = True
    logger.info("[ga100_turbo] Fused Q8 Ungated MLP hook installed (Glm5NextMLP, B<=%d)", max_b)


# ---------------------------------------------------------------------------
# 7. Fused 1-Launch Q8 GDN Input Projection (in_proj_qkvz + in_proj_ba) for Qwen3.5
#    Eliminates 30 in_proj_ba launches + 30 aux-stream event fork/joins per token!
# ---------------------------------------------------------------------------
def _install_qwen_gdn_fuse_hook() -> None:
    try:
        from einops import rearrange
        from vllm.model_executor.layers.linear import (
            ColumnParallelLinear,
            MergedColumnParallelLinear,
            ReplicatedLinear,
            UnquantizedLinearMethod,
        )
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn_mod
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )
    except Exception:
        return
    if getattr(QwenGatedDeltaNetAttention, "_ga100_gdn_patched", False):
        return
    if not _qwen_gdn_is_compatible(QwenGatedDeltaNetAttention):
        logger.info(
            "[ga100_turbo] Qwen GDN QKVZ+ba hook skipped (incompatible forward_cuda/0.34 interface)"
        )
        return

    orig_fwd_cuda = QwenGatedDeltaNetAttention.forward_cuda
    encode_layer_name = getattr(gdn_mod, "_encode_layer_name", lambda s: s)
    max_b = _q8_max_b()
    logged = [False]

    def _prepare_gdn(mod):
        st = getattr(mod, "_ga100_gdn_state", None)
        if st is not None:
            return st
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            if (
                not hasattr(mod, "_fused_gdn_gated_rms_norm")
                or not hasattr(mod, "enable_fused_gdn_spec_decode")
                or not hasattr(mod, "gqa_interleaved_layout")
            ):
                mod._ga100_gdn_state = False
                return False
            p1 = getattr(mod, "in_proj_qkvz", None)
            p2 = getattr(mod, "in_proj_ba", None)
            allowed_gdn = (ColumnParallelLinear, MergedColumnParallelLinear, ReplicatedLinear)
            if not _is_unwrapped_linear(p1, allowed_gdn) or not _is_unwrapped_linear(p2, allowed_gdn):
                mod._ga100_gdn_state = False
                return False
            w1 = getattr(p1, "weight", None)
            w2 = getattr(p2, "weight", None)
            if (
                w1 is None or w2 is None
                or not isinstance(w1, torch.Tensor) or not isinstance(w2, torch.Tensor)
                or not w1.is_cuda or not w2.is_cuda
                or w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16
                or w1.ndim != 2 or w2.ndim != 2
                or not isinstance(getattr(p1, "quant_method", None), UnquantizedLinearMethod)
                or not isinstance(getattr(p2, "quant_method", None), UnquantizedLinearMethod)
                or getattr(p1, "bias", None) is not None
                or getattr(p2, "bias", None) is not None
            ):
                mod._ga100_gdn_state = False
                return False
            K = int(w1.shape[1])
            if int(w2.shape[1]) != K or (K % 32) != 0 or K > 8192:
                mod._ga100_gdn_state = False
                return False
            n1 = int(w1.shape[0])
            n2 = int(w2.shape[0])
            if n1 <= 0 or n2 <= 0:
                mod._ga100_gdn_state = False
                return False
            q1, s1 = getattr(p1, "_ga100_q8", (None, None, None))[:2]
            if q1 is None:
                q1, s1 = torch.ops.ga100_turbo.q8_quantize_weight(w1.data)
            q2, s2 = getattr(p2, "_ga100_q8", (None, None, None))[:2]
            if q2 is None:
                q2, s2 = torch.ops.ga100_turbo.q8_quantize_weight(w2.data)
            q_cat = torch.cat([q1, q2], dim=0).contiguous()
            s_cat = torch.cat([s1, s2], dim=0).contiguous()
            rpc = _q8_rpc(n1 + n2)
            st = (q_cat, s_cat, K, n1, n2, rpc)
            mod._ga100_gdn_state = st
            return st
        except Exception as e:
            logger.warning("[ga100_turbo] Qwen GDN fuse prepare failed: %s", e)
            mod._ga100_gdn_state = False
            return False

    def turbo_gdn_forward_cuda(self, hidden_states, qkvz_input=None):
        if (
            qkvz_input is None
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
        ):
            st = _prepare_gdn(self)
            if st and st is not False:
                q_cat, s_cat, K, n1, n2, rpc = st
                if hidden_states.shape[-1] == K:
                    B = hidden_states.numel() // K
                    if 1 <= B <= max_b:
                        if not logged[0]:
                            logged[0] = True
                            logger.info(
                                "[ga100_turbo] Fused 1-launch Q8 GDN QKVZ+ba ACTIVE (K=%d, N_qkvz=%d, N_ba=%d, B<=%d)",
                                K, n1, n2, max_b,
                            )
                        num_tokens = hidden_states.size(0)
                        mixed_qkvz, ba = torch.ops.ga100_turbo.q8_gemv_split2(
                            hidden_states, q_cat, s_cat, n1, rpc
                        )

                        use_fused_gdn_spec_decode = (
                            self.enable_fused_gdn_spec_decode
                            and hidden_states.dtype == torch.bfloat16
                            and self.norm.weight.dtype in (torch.bfloat16, torch.float32)
                        )
                        if use_fused_gdn_spec_decode:
                            core_attn_out = torch.empty(
                                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                                dtype=hidden_states.dtype,
                                device=hidden_states.device,
                            )
                            torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(
                                mixed_qkvz,
                                ba,
                                core_attn_out,
                                layer_name=encode_layer_name(self.prefix),
                            )
                            output, _ = self.out_proj(core_attn_out.flatten(-2))
                            return output

                        if self.gqa_interleaved_layout:
                            query, key, value, z, b, a = self.fix_query_key_value_ordering(
                                mixed_qkvz, ba
                            )
                            query, key, value = map(
                                lambda t: rearrange(t, "l p d -> l (p d)"), (query, key, value)
                            )
                            mixed_qkv = torch.cat((query, key, value), dim=-1)
                        else:
                            qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
                            z_size = self.value_dim // self.tp_size
                            mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
                            if self._fused_gdn_gated_rms_norm is None:
                                z = z.reshape(z.size(0), -1, self.head_v_dim)
                            b, a = self.split_ba(ba)

                        core_attn_out = torch.empty(
                            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                            dtype=hidden_states.dtype,
                            device=hidden_states.device,
                        )
                        torch.ops.vllm.qwen_gdn_attention_core(
                            mixed_qkv,
                            b,
                            a,
                            core_attn_out,
                            layer_name=encode_layer_name(self.prefix),
                        )

                        if (
                            self._fused_gdn_gated_rms_norm is not None
                            and not self.gqa_interleaved_layout
                        ):
                            out2d = core_attn_out.view(num_tokens, -1)
                            out_proj_input = self._fused_gdn_gated_rms_norm(
                                x=out2d,
                                z=z,
                                weight=self.norm.weight,
                                out=out2d,
                                out_proj=self.out_proj,
                                eps=self.norm.eps,
                                num_v_heads=self.num_v_heads // self.tp_size,
                                head_v_dim=self.head_v_dim,
                                norm_before_gate=self.norm.norm_before_gate,
                                activation=self.norm.activation,
                            )
                            output, _ = self.out_proj(out_proj_input)
                            return output

                        return self._output_projection(core_attn_out, z)

        return orig_fwd_cuda(self, hidden_states, qkvz_input=qkvz_input)

    QwenGatedDeltaNetAttention.forward_cuda = turbo_gdn_forward_cuda
    QwenGatedDeltaNetAttention._ga100_gdn_patched = True
    logger.info("[ga100_turbo] Fused 1-launch Q8 GDN QKVZ+ba hook installed (B<=%d)", max_b)


# ---------------------------------------------------------------------------
# 8. Fast 1-CTA SM80 Softmax + Top-8 of 256 Router Kernel
#    Replaces generic ops.topk_softmax (4.9 us -> ~1.6 us/layer) for B<=8.
# ---------------------------------------------------------------------------
def _install_topk8_256_hook() -> None:
    try:
        from vllm.model_executor.layers.fused_moe.router import fused_topk_router as ftr
    except Exception:
        return
    if getattr(ftr, "_ga100_topk_patched", False):
        return
    orig_fn = ftr.vllm_topk_softmax
    get_pad = getattr(ftr, "get_moe_padding_mask", lambda n: None)
    logged = [False]

    def turbo_topk_softmax(topk_weights, topk_indices, token_expert_indices, gating_output, renormalize=False):
        if (
            gating_output.is_cuda
            and gating_output.dtype == torch.bfloat16
            and gating_output.dim() == 2
            and gating_output.shape[1] == 256
            and 1 <= gating_output.shape[0] <= 8
            and topk_indices.shape[1] == 8
            and topk_weights.dtype == torch.float32
            and topk_indices.dtype == torch.int32
            and topk_weights.is_contiguous()
            and topk_indices.is_contiguous()
            and get_pad(topk_indices.shape[0]) is None
        ):
            if not logged[0]:
                logged[0] = True
                logger.info("[ga100_turbo] Fast 1-CTA topk8_256_softmax router ACTIVE (B<=8)")
            torch.ops.ga100_turbo.topk8_256_softmax(
                gating_output, topk_weights, topk_indices, bool(renormalize)
            )
            return topk_weights, topk_indices
        return orig_fn(topk_weights, topk_indices, token_expert_indices, gating_output, renormalize)

    ftr.vllm_topk_softmax = turbo_topk_softmax
    ftr._ga100_topk_patched = True
    logger.info("[ga100_turbo] Fast 1-CTA topk8_256_softmax router hook installed")
