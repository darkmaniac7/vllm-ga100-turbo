"""
Kimi K3.1 Pro SM80 collective hook for vllm-ga100-turbo.

Activated when VLLM_GA100_TURBO=kimi (or kimi-tp4 for backward compatibility).
Hooks the serving fork's Sm80CudaCommunicator (or standard CudaCommunicator) on TP groups
while keeping Kimi's own attn_res_rmsnorm, EXL3, VQ, and KDA kernels untouched:

  - Homogeneous TP4 single-socket multi-NBIO quad:
      <= 16 KiB  -> RD_FP32 (PHB-first 1-to-1 recursive doubling, exact FP32)
      16..256 KiB -> RingFID_FP32 (contention-free unidirectional ring, exact FP32)
      > 256 KiB  -> PyNCCL (avoids 16x flags_ar multi-NBIO ingress collapse on prefill)
  - Homogeneous TP8 dual-socket 4+4:
      <= 24 KiB  -> Hier2D_FP32 (4-GPU intra-socket ring + cross-socket FP32 exchange)
      > 24 KiB   -> PyNCCL (avoids 18x CustomAllreduce collapse on multi-socket decode/prefill)
  - Homogeneous TP2:
      <= 36 KiB  -> RD_FP32 (4.8-6.7 us, faster than flags_ar and 2.2x+ faster than PyNCCL)
      > 36 KiB   -> serving communicator (flags_ar <= 8 MiB, PyNCCL > 8 MiB)
"""
from __future__ import annotations

import logging
import torch

logger = logging.getLogger("vllm.ga100_turbo.kimi")


def install_kimi_collective_hook(TurboCls) -> bool:
    """Install the Kimi K3.1 Pro FP32-exact P2P Ring/RD/Hier2D hook on vLLM's communicator."""
    target_cls = None
    try:
        from vllm.sm80.distributed.communicator import Sm80CudaCommunicator
        target_cls = Sm80CudaCommunicator
    except Exception:
        try:
            from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
            target_cls = CudaCommunicator
        except Exception:
            return False

    if getattr(target_cls, "_ga100_kimi_installed", False):
        return True

    orig_init = target_cls.__init__
    orig_all_reduce = target_cls.all_reduce
    orig_destroy = getattr(target_cls, "destroy", None)

    def kimi_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.ga100_kimi_comm = None
        uname = getattr(self, "unique_name", "") or ""
        if uname.split(":")[0] == "tp" and self.world_size in (2, 4, 8):
            try:
                tc = TurboCls(
                    cpu_group=self.cpu_group,
                    device=self.device,
                    is_tp_group=True,
                    ring_only=True,
                )
                if not tc.disabled and tc.ring_enabled:
                    self.ga100_kimi_comm = tc
                else:
                    tc.destroy()
            except Exception as e:
                logger.warning("[ga100_turbo.kimi] Failed to init ring comm: %s", e)
                self.ga100_kimi_comm = None

    def kimi_all_reduce(self, input_):
        tc = getattr(self, "ga100_kimi_comm", None)
        if tc is not None and input_.dtype == torch.bfloat16 and input_.is_cuda:
            nbytes = input_.numel() * 2
            if nbytes > 0 and (nbytes & 15) == 0:
                mode = tc.select_ring_mode(nbytes)
                if mode > 0:
                    return tc.ring_all_reduce(input_, mode)
                # On multi-NBIO TP4/TP8 above ring threshold, bypass slow flags_ar / CustomAllreduce
                # directly to PyNCCL (avoids 16x-18x multi-NBIO ingress collapse on 512-row prefill).
                if self.world_size in (4, 8) and not tc.all_same_phb:
                    pynccl = getattr(self, "pynccl_comm", None)
                    if pynccl is not None and not getattr(pynccl, "disabled", False):
                        return pynccl.all_reduce(input_)
        return orig_all_reduce(self, input_)

    def kimi_destroy(self):
        tc = getattr(self, "ga100_kimi_comm", None)
        if tc is not None:
            tc.destroy()
            self.ga100_kimi_comm = None
        if orig_destroy is not None:
            orig_destroy(self)

    target_cls.__init__ = kimi_init
    target_cls.all_reduce = kimi_all_reduce
    if orig_destroy is not None:
        target_cls.destroy = kimi_destroy
    target_cls._ga100_kimi_installed = True
    logger.info("[ga100_turbo.kimi] Installed Kimi FP32-exact P2P Ring hook on %s", target_cls.__name__)
    return True


def maybe_install_kimi_dsa_hook() -> bool:
    """Opt-in SM80 CUDA DSA indexer inside VLLM_GA100_TURBO=kimi when VLLM_GA100_TURBO_DSA_INDEXER=1."""
    import os
    if os.environ.get("VLLM_GA100_TURBO_DSA_INDEXER", "0").strip().lower() not in (
        "1", "true", "yes", "on"
    ):
        return False
    from .dsa_indexer import install_kimi_dsa_indexer_hook
    return install_kimi_dsa_indexer_hook()
