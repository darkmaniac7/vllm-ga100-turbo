"""
SM80 Decode Acceleration Hooks for vLLM:
  1. Eager + FULL CUDA Graph Zero-Copy Fused AllReduce + Residual + RMSNorm
     (for Qwen3.5 / Qwen3Next running in CompilationMode.NONE, eliminates 80 launches/tok!)
  2. Low-Batch (B=1..4) SM80 HBM-Saturating Marlin W4A16 Fused MoE
     (eliminates moe_align_block_size + count_sort + act_and_mul + moe_sum + M=16 waste!)
  3. Low-Batch (B=1..4) SM80 Dense Marlin W4A16 Linear GEMV
  4. Low-Batch (B=1..4) SM80 HBM-Saturating BF16 Skinny GEMV
     (eliminates cuBLAS dot_kernel + reduce_1Block_kernel and splitKreduce_kernel!)
"""
from __future__ import annotations

import logging
import os
import torch

from .communicator import get_active_tp_comm

logger = logging.getLogger("vllm.ga100_turbo")


def _env_on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


def install_all_decode_hooks() -> None:
    if _env_on("VLLM_GA100_TURBO_EAGER_FUSE", "0"):
        if not _install_fused_ar_gemma_norm_hook():
            _install_qwen35_eager_ar_rms_fusion()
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


# ---------------------------------------------------------------------------
# 0. SM80 fused AllReduce + Residual + GemmaRMSNorm behind vLLM's own
#    fused_allreduce_gemma_rms_norm entry point (live vllm.models.qwen3_5 path).
#    Stock SM80 falls back to a separate all-reduce + norm launch per call.
# ---------------------------------------------------------------------------
def _install_fused_ar_gemma_norm_hook() -> bool:
    try:
        import vllm.model_executor.layers.fused_allreduce_gemma_rms_norm as far
    except Exception:
        return False
    if getattr(far, "_ga100_turbo_patched", False):
        return True
    orig = far.fused_allreduce_gemma_rms_norm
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
                logger.info("[ga100_turbo] SM80 fused AR+Res+GemmaRMSNorm ACTIVE (vllm fused_allreduce_gemma_rms_norm)")
            return torch.ops.ga100_turbo.fused_ar_add_rms_inplace_bf16(
                hidden_states, residual, norm.weight, float(norm.variance_epsilon), True
            )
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
        if getattr(mod, "fused_allreduce_gemma_rms_norm", None) is orig:
            mod.fused_allreduce_gemma_rms_norm = turbo_fused_allreduce_gemma_rms_norm
            n += 1
    logger.info("[ga100_turbo] fused_allreduce_gemma_rms_norm hook installed (%d model modules)", n)
    return n > 0


# ---------------------------------------------------------------------------
# 1. Direct Eager + FULL CUDA Graph AR+Residual+GemmaRMSNorm Fusion for Qwen3.5
# ---------------------------------------------------------------------------
def _install_qwen35_eager_ar_rms_fusion() -> None:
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
            # Verify attention output projection supports deferred reduce_results
            attn_ok = False
            if layer.layer_type == "linear_attention" and hasattr(layer, "linear_attn"):
                if hasattr(layer.linear_attn, "out_proj") and hasattr(layer.linear_attn.out_proj, "reduce_results"):
                    layer.linear_attn.out_proj.reduce_results = False
                    attn_ok = True
            elif layer.layer_type == "full_attention" and hasattr(layer, "self_attn"):
                if hasattr(layer.self_attn, "o_proj") and hasattr(layer.self_attn.o_proj, "reduce_results"):
                    layer.self_attn.o_proj.reduce_results = False
                    attn_ok = True

            # Verify MLP/MoE supports deferred all-reduce (MoERunner.moe_config.skip_final_all_reduce)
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
                    "[ga100_turbo] Eager/CUDAGraph AR+Res+GemmaRMSNorm fusion ACTIVE on Qwen3.5 (attn=%s, mlp=%s)",
                    attn_ok, mlp_ok,
                )
        else:
            layer._ga100_turbo_attn_fused = False
            layer._ga100_turbo_mlp_fused = False
        layer._ga100_turbo_ar_fused = can_fuse
        if getattr(layer, "layer_idx", -1) in (0, 1) and not can_fuse:
            logger.warning(
                "[ga100_turbo] fusion skipped layer=%s comm=%s disabled=%s tp=%s pp=%s rs=%s ls=%s type=%s attn_ok=%s mlp_ok=%s no_mlp=%s",
                getattr(layer, "layer_idx", -1), comm is not None, getattr(comm, "disabled", None), tp_size, pp_size,
                getattr(layer, "use_attn_reduce_scatter_for_moe", None), getattr(layer, "layer_scale", None),
                getattr(layer, "layer_type", None), getattr(layer, "_ga100_turbo_attn_fused", None),
                getattr(layer, "_ga100_turbo_mlp_fused", None), getattr(layer, "_ga100_turbo_no_mlp_fuse", False),
            )
        return can_fuse

    def _fused_ar_rms(hidden_states, residual, norm_mod):
        comm = get_active_tp_comm()
        if comm is not None and comm.should_use_fused(hidden_states):
            return torch.ops.ga100_turbo.fused_ar_add_rms_inplace_bf16(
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

        # Input layernorm: if residual is not None, hidden_states is unreduced partial from previous layer's MLP!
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
        # Link prev_mlp_fused across consecutive layers once on first call
        if not getattr(self, "_ga100_turbo_linked", False):
            self._ga100_turbo_linked = True
            logger.warning(
                "[ga100_turbo] model_forward link: comm=%s aux=%s sp=%s pp=%s",
                get_active_tp_comm() is not None, getattr(self, "aux_hidden_state_layers", None),
                getattr(self, "use_sequence_parallel", None), get_pp_group().world_size,
            )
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

        # Identical to Qwen3NextModel.forward, except final self.norm uses fused AR+Res+GemmaRMSNorm!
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
# 2. Low-Batch (B=1..4) SM80 Fused Marlin W4A16 MoE Decode Hook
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
    max_b = int(os.environ.get("VLLM_GA100_TURBO_MOE_MAX_B", "4"))
    uint4b8_id = scalar_types.uint4b8.id
    _logged = [False]
    _bufs: dict = {}

    def _moe_v3_wins(B: int, N: int) -> bool:
        # In-graph GA100 measurements vs stock fused_marlin_moe (v3 half2-LOP3 beats stock B=1..4 on all N=128..512!).
        return 1 <= B <= 4

    def _get_bufs(dev, N, K, top_k):
        key = (dev.index, N, K, top_k)
        buf = _bufs.get(key)
        if buf is None and not torch.cuda.is_current_stream_capturing():
            buf = (
                torch.zeros(8 * top_k * 2 * N, device=dev, dtype=torch.float32),
                torch.empty(8 * top_k * N, device=dev, dtype=torch.float16),
                torch.zeros(8 * K, device=dev, dtype=torch.float32),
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
            and 1 <= B <= min(max_b, 4)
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
            act_name = str(getattr(activation, "name", activation)).upper()
            is_silu = ("SILU" in act_name) and ("NO_MUL" not in act_name)
            if (
                is_silu
                and _moe_v3_wins(B, N)
                and K % 128 == 0
                and N % 128 == 0
                and self.w1_scale.shape[1] == K // 128
                and self.w2_scale.shape[1] == N // 128
            ):
                act_cfg = getattr(self, "activation_config", None)
                swiglu_limit = float(getattr(act_cfg, "limit", 0.0) or 0.0)
                use_noatomic = (N <= 128)
                if not _logged[0]:
                    _logged[0] = True
                    logger.info(
                        "[ga100_turbo] SM80 MoE v3 half2-LOP3 decode ACTIVE (K=%d, N=%d, top_k=%d, noatomic=%s, limit=%.1f)",
                        K, N, topk_ids.shape[1], use_noatomic, swiglu_limit,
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
#    linears and the LM head. Keeps the BF16 weight for larger batches; the
#    int8 copy serves B<=4 where it measured faster in-graph on GA100.
# ---------------------------------------------------------------------------
def _q8_use(B: int, K: int, N: int) -> bool:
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
    return 8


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


def _q8_apply(layer, x, bias):
    if not isinstance(x, torch.Tensor) or not x.is_cuda or x.dtype != torch.bfloat16:
        return None
    q6 = getattr(layer, "_ga100_q6", None)
    if q6 is not None:
        K = x.shape[-1]
        B = x.numel() // K if K else 0
        ql, qh, sc, rpc = q6
        if 1 <= B <= 4 and K == ql.shape[1] * 2:
            return torch.ops.ga100_turbo.q6_gemv(x, ql, qh, sc, bias, rpc)
        return None
    q8 = getattr(layer, "_ga100_q8", None)
    if q8 is None:
        return None
    K = x.shape[-1]
    B = x.numel() // K if K else 0
    q, sc, rpc = q8
    if B < 1 or K != q.shape[1] or not _q8_use(B, K, q.shape[0]):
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
            y = _q8_apply(layer, x, bias)
            if y is not None:
                if not logged[0]:
                    logged[0] = True
                    logger.info("[ga100_turbo] int8 dense/LM-head decode GEMV ACTIVE")
                return y
            return orig(self, layer, x, bias)
        return apply

    for cls in (UnquantizedLinearMethod, UnquantizedEmbeddingMethod):
        cls.process_weights_after_loading = wrap_pwal(cls.process_weights_after_loading)
        cls.apply = wrap_apply(cls.apply)
    UnquantizedLinearMethod._ga100_q8_patched = True
    logger.info("[ga100_turbo] int8 dense decode hooks installed (B<=4, per-shape dispatch)")



# ---------------------------------------------------------------------------
# 6. Fused 2-Launch Q8 Shared-Expert for Qwen3.5 (replaces 6 launches/layer!)
#    Fuses gate_up_proj + SiluAndMul + expert_gate + sigmoid + down_proj + mul
# ---------------------------------------------------------------------------
def _install_q8_shared_expert_hook() -> None:
    try:
        from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP
        from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size
    except Exception:
        return
    if getattr(Qwen3MoeMLP, "_ga100_shared_patched", False):
        return

    orig_fwd = Qwen3MoeMLP.forward
    logged = [False]
    _scratch: dict = {}

    def _prepare_shared(mod):
        st = getattr(mod, "_ga100_shared_state", None)
        if st is not None:
            return st
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            gu_w = mod.gate_up_proj.weight
            dn_w = mod.down_proj.weight
            sg_mod = getattr(mod, "expert_gate", None)
            sg_w = sg_mod.weight if sg_mod is not None else None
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
            if int(gu_w.shape[0]) != 2 * M or int(dn_w.shape[0]) != K or (K % 32) != 0 or (M % 32) != 0 or M > 2048:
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
                    torch.empty((4, M), device=dev, dtype=torch.bfloat16),
                    torch.empty((4,), device=dev, dtype=torch.float32),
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
                    if 1 <= B <= 4:
                        if not logged[0]:
                            logged[0] = True
                            logger.info("[ga100_turbo] Fused 2-launch Q8 Shared-Expert ACTIVE (K=%d, M=%d, B<=4)", K, M)
                        return torch.ops.ga100_turbo.q8_shared_expert(
                            x, q_gu, s_gu, sg_w, q_dn, s_dn, mid_buf[:B], sg_buf[:B]
                        )
        return orig_fwd(self, x)

    Qwen3MoeMLP.forward = turbo_shared_fwd
    Qwen3MoeMLP._ga100_shared_patched = True
    logger.info("[ga100_turbo] Fused Q8 Shared-Expert hook installed (Qwen3MoeMLP)")



# ---------------------------------------------------------------------------
# 7. Fast 1-CTA SM80 Softmax + Top-8 of 256 Router Kernel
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
