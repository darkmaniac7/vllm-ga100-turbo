"""
vllm-ga100-turbo: Rust + Hand-Assembled SM80 SASS + SM80 CUDA Decode Plugin for vLLM.

Activated automatically via vllm.general_plugins when VLLM_GA100_TURBO=1.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("vllm.ga100_turbo")
_INSTALLED = False


def register() -> None:
    """vLLM general_plugins entry point (runs in EngineCore and all Worker processes)."""
    global _INSTALLED
    if _INSTALLED:
        return
    mode = os.environ.get("VLLM_GA100_TURBO", "0").strip().lower()
    if mode not in ("1", "true", "yes", "on", "kimi", "kimi-tp4", "dsa"):
        return
    _INSTALLED = True

    import torch
    if not torch.cuda.is_available():
        return

    from . import ops  # noqa: F401
    from .communicator import Ga100TurboAllReduce

    if mode == "dsa":
        from .dsa_indexer import install_kimi_dsa_indexer_hook

        install_kimi_dsa_indexer_hook()
        logger.info("[ga100_turbo] SM80 CUDA DSA indexer hook registered (VLLM_GA100_TURBO=dsa)")
        return

    if mode in ("kimi", "kimi-tp4"):
        from .kimi import install_kimi_collective_hook, maybe_install_kimi_dsa_hook

        install_kimi_collective_hook(Ga100TurboAllReduce)
        maybe_install_kimi_dsa_hook()
        logger.info("[ga100_turbo] Kimi FP32-exact P2P Ring hook registered (VLLM_GA100_TURBO=%s)", mode)
        return

    from .decode_hooks import install_all_decode_hooks

    _patch_cuda_communicator(Ga100TurboAllReduce)
    if os.environ.get("VLLM_GA100_TURBO_FUSE_RMS", "1").strip().lower() not in ("0", "false", "no", "off"):
        _patch_inductor_fusion_pass()
    install_all_decode_hooks()

    logger.info("[ga100_turbo] Plugin registered (VLLM_GA100_TURBO=1)")


def _patch_cuda_communicator(TurboCls) -> None:
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator

    if getattr(CudaCommunicator, "_ga100_turbo_patched", False):
        return

    orig_init = CudaCommunicator.__init__
    orig_all_reduce = CudaCommunicator.all_reduce

    def turbo_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.ga100_turbo_comm = None
        uname = getattr(self, "unique_name", "") or ""
        if uname.split(":")[0] == "tp" and self.world_size in (2, 4, 8):
            try:
                self.ga100_turbo_comm = TurboCls(
                    cpu_group=self.cpu_group,
                    device=self.device,
                    is_tp_group=True,
                )
            except Exception as e:
                logger.warning("[ga100_turbo] Failed to init communicator: %s", e)
                self.ga100_turbo_comm = None

    def turbo_all_reduce(self, input_):
        tc = getattr(self, "ga100_turbo_comm", None)
        if tc is not None and tc.should_use(input_):
            return tc.all_reduce(input_)
        return orig_all_reduce(self, input_)

    CudaCommunicator.__init__ = turbo_init
    CudaCommunicator.all_reduce = turbo_all_reduce
    CudaCommunicator._ga100_turbo_patched = True


def _patch_inductor_fusion_pass() -> None:
    try:
        from vllm.compilation.passes.pass_manager import PostGradPassManager
        from .fusion_pass import Ga100Sm80AllReduceFusionPass
    except Exception:
        return

    if getattr(PostGradPassManager, "_ga100_turbo_patched", False):
        return

    orig_configure = PostGradPassManager.configure

    def turbo_configure(self, config):
        orig_configure(self, config)
        try:
            sm80_pass = Ga100Sm80AllReduceFusionPass(config)
            if not sm80_pass.disabled:
                insert_idx = 1 if len(self.passes) >= 1 else 0
                self.passes.insert(insert_idx, sm80_pass)
        except Exception as e:
            logger.warning("[ga100_turbo] Failed to attach Ga100Sm80AllReduceFusionPass: %s", e)

    PostGradPassManager.configure = turbo_configure
    PostGradPassManager._ga100_turbo_patched = True
