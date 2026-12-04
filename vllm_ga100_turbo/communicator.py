"""
GA100 SM80 Turbo AllReduce communicator for vLLM.

Auto-selects the fastest verified SM80 SASS collective per topology and batch size:
  - Homogeneous PHB pair/group (e.g. TP2 on shared root complex):
      Push-Only BAR1 P2P Mesh for all decode (B=1..16) and prefill sizes (zero PCIe reads).
  - Homogeneous single-socket NODE quad (e.g. TP4 across EPYC root complexes):
      Hybrid dispatch -> Push-Only BAR1 P2P at B=1 (13-16 us), Auto-NUMA Coherent
      Sysmem at B=2..16 (19-37 us), 2x-pipelined 64-CTA Hierarchical Sysmem on prefill.
  - Dual-socket / Mixed-GPU (e.g. TP8 mixed A100 0x20B5 + CMP 170HX 0x20C2):
      Mixed-GPU PCI Device-ID safety guard enforces Dual-Socket MPOL_BIND Coherent
      Sysmem (zero Xid 119) + 64-CTA 2-level Dual-NUMA Hierarchical Prefill.
"""
from __future__ import annotations

import logging
import os
import uuid
import torch
import torch.distributed as dist

from .ops import _C

logger = logging.getLogger("vllm.ga100_turbo")

_ACTIVE_TP_COMM: "Ga100TurboAllReduce | None" = None


def get_active_tp_comm() -> "Ga100TurboAllReduce | None":
    return _ACTIVE_TP_COMM


class Ga100TurboAllReduce:
    def __init__(
        self,
        cpu_group: dist.ProcessGroup,
        device: torch.device | int,
        is_tp_group: bool = True,
    ) -> None:
        self.disabled = True
        self.handle: int = 0
        self.rank = dist.get_rank(group=cpu_group)
        self.world_size = dist.get_world_size(group=cpu_group)
        self.device = torch.device(device)
        self.cpu_group = cpu_group
        self.is_tp_group = is_tp_group

        if self.world_size not in (2, 4, 8):
            return

        cc = torch.cuda.get_device_capability(self.device)
        if cc[0] != 8 or cc[1] != 0:
            logger.info("[ga100_turbo] Skipping non-SM80 device cc=%s", cc)
            return

        torch.cuda.set_device(self.device)
        _ = torch.empty(1, device=self.device)

        bdf, numa_node, dev_id, root_hash = _C.probe_current_device()
        local_meta = {
            "rank": self.rank,
            "bdf": bdf,
            "numa": int(numa_node),
            "dev_id": int(dev_id),
            "root_hash": int(root_hash),
        }
        all_meta: list[dict] = [None] * self.world_size  # type: ignore[list-item]
        dist.all_gather_object(all_meta, local_meta, group=cpu_group)
        all_meta.sort(key=lambda x: x["rank"])

        session_box = [f"{os.getpid()}_{uuid.uuid4().hex[:12]}" if self.rank == 0 else ""]
        dist.broadcast_object_list(session_box, src=dist.get_global_rank(cpu_group, 0), group=cpu_group)
        session_id = session_box[0]

        unique_numas = sorted({m["numa"] for m in all_meta})
        s0_node = unique_numas[0]
        dual_numa = len(unique_numas) >= 2
        s1_node = unique_numas[1] if dual_numa else s0_node

        numa_mask = 0
        for m in all_meta:
            if dual_numa and m["numa"] != s0_node:
                numa_mask |= 1 << m["rank"]
        my_numa = 1 if (dual_numa and numa_node != s0_node) else 0

        s0_creator_rank = next(m["rank"] for m in all_meta if m["numa"] == s0_node)
        s1_creator_rank = next(m["rank"] for m in all_meta if m["numa"] == s1_node) if dual_numa else -1

        unique_dev_ids = {m["dev_id"] for m in all_meta}
        is_mixed_gpu = len(unique_dev_ids) > 1
        all_same_phb = len({m["root_hash"] for m in all_meta}) == 1

        transport_pref = os.environ.get("VLLM_GA100_TURBO_TRANSPORT", "auto").strip().lower()
        p2p_decode_max = 0
        want_p2p_prefill = False

        if transport_pref == "sysmem":
            p2p_decode_max = 0
            want_p2p_prefill = False
        elif transport_pref == "p2p":
            if is_mixed_gpu:
                logger.warning(
                    "[ga100_turbo] Refusing forced P2P on mixed GPU IDs %s (safety guard -> Dual-NUMA sysmem)",
                    [hex(x) for x in sorted(unique_dev_ids)],
                )
            else:
                p2p_decode_max = 16
                want_p2p_prefill = all_same_phb
        else:
            # AUTO policy (data-driven from dual-EPYC GA100 PCIe measurements):
            if not is_mixed_gpu and not dual_numa:
                if all_same_phb:
                    # PHB pair/group: Push-Only BAR1 P2P wins ALL sizes!
                    p2p_decode_max = 16
                    want_p2p_prefill = True
                elif self.world_size == 4:
                    # Single-socket NODE quad (TP4): Push-Only BAR1 P2P wins B=1 (13-16 us),
                    # Auto-NUMA Coherent Sysmem wins B=2..16 (19-37 us vs 36-143 us)!
                    p2p_decode_max = 1
                    want_p2p_prefill = False

        alloc_p2p = (p2p_decode_max > 0) or want_p2p_prefill

        handle, my_ipc = _C.create_comm(
            self.rank,
            self.world_size,
            session_id,
            numa_mask,
            my_numa,
            dual_numa,
            s0_node,
            s1_node,
            self.rank == s0_creator_rank,
            self.rank == s1_creator_rank,
            alloc_p2p,
        )
        self.handle = handle

        all_ipc: list[list[int]] = [None] * self.world_size  # type: ignore[list-item]
        dist.all_gather_object(all_ipc, my_ipc, group=cpu_group)
        flat_ipc: list[int] = []
        if alloc_p2p:
            for r in range(self.world_size):
                flat_ipc.extend(all_ipc[r])

        _C.connect_comm(
            self.handle,
            session_id,
            s0_node,
            s1_node,
            flat_ipc,
            p2p_decode_max,
            want_p2p_prefill,
            is_tp_group,
        )
        dist.barrier(group=cpu_group)

        self.prefill_hier_supported = (
            self.world_size == 2
            or (self.world_size == 4 and not dual_numa)
            or (self.world_size == 8 and dual_numa and numa_mask == 0xF0)
        )
        eager_pref = os.environ.get("VLLM_GA100_TURBO_EAGER_FUSE", "0").strip().lower()
        mcta_fused = eager_pref not in ("0", "false", "no", "off", "", "1cta", "single")
        mcta_ar = os.environ.get("VLLM_GA100_TURBO_MCTA_AR", "0").strip().lower() in ("1", "true", "yes", "on", "multi")
        _, local_coop_sys, local_coop_p2p = _C.get_dispatch_info(self.handle)
        all_coop_caps: list = [None] * self.world_size
        dist.all_gather_object(
            all_coop_caps,
            (int(local_coop_sys), int(local_coop_p2p)),
            group=cpu_group,
        )
        self.coop_blocks_sys = min(c[0] for c in all_coop_caps)
        self.coop_blocks_p2p = min(c[1] for c in all_coop_caps)
        _C.set_coop_caps(self.handle, self.coop_blocks_sys, self.coop_blocks_p2p)

        _C.set_mcta_mode(self.handle, mcta_fused, mcta_ar)
        self.mcta_fused = mcta_fused
        self.mcta_ar = mcta_ar
        self.p2p_decode_max = p2p_decode_max
        self.use_p2p_prefill = want_p2p_prefill
        self.dual_numa = dual_numa
        self.is_mixed_gpu = is_mixed_gpu
        self.all_same_phb = all_same_phb
        # Max tokens for custom AllReduce (default 0 = unlimited; set e.g. 64 to delegate giant prefills to PyNccl)
        env_max = os.environ.get("VLLM_GA100_TURBO_MAX_AR_TOKENS", "").strip()
        if env_max:
            self.max_ar_tokens = int(env_max)
        else:
            # PHB Push-Only P2P beats NCCL at ALL sizes (decode + prefill).
            # Non-PHB (TP4 NODE with NCCL_P2P_LEVEL=SYS, TP8 Mixed with SHM ring):
            # SM80 SASS 1-shot wins decode B<=16 (2.5x-5.9x), NCCL ring wins giant prefills!
            self.max_ar_tokens = 0 if self.use_p2p_prefill else 16

        ok_local = self._selftest()
        ok_all = [False] * self.world_size
        dist.all_gather_object(ok_all, ok_local, group=cpu_group)
        if not all(ok_all):
            if self.p2p_decode_max > 0 or self.use_p2p_prefill:
                logger.warning("[ga100_turbo] P2P self-test failed; falling back to Dual-NUMA sysmem")
                _C.set_p2p_mode(self.handle, 0, False)
                self.p2p_decode_max = 0
                self.use_p2p_prefill = False
                dist.barrier(group=cpu_group)
                ok_retry = self._selftest()
                dist.all_gather_object(ok_all, ok_retry, group=cpu_group)
            if not all(ok_all):
                logger.error("[ga100_turbo] Self-test failed on TP%d; disabling backend", self.world_size)
                self.destroy()
                return

        self.disabled = False
        if is_tp_group:
            global _ACTIVE_TP_COMM
            _ACTIVE_TP_COMM = self

        if self.rank == 0:
            if self.p2p_decode_max >= 16:
                mode_dec = "BAR1-P2P-PushOnly(B<=16)"
            elif self.p2p_decode_max > 0:
                mode_dec = f"Hybrid(P2P@B<={self.p2p_decode_max}+NUMA-Sysmem@B>{self.p2p_decode_max})"
            else:
                mode_dec = "Dual-NUMA-Sysmem" if dual_numa else "NUMA-Sysmem"
            mode_pre = "BAR1-P2P-PushOnly" if self.use_p2p_prefill else ("Dual-NUMA-Hier64" if dual_numa else "NUMA-Hier64")
            logger.info(
                "[ga100_turbo] ACTIVE TP%d | decode=%s | prefill=%s | mcta_fused=%s | mcta_ar=%s | coop_blocks=(%d,%d) | mixed_gpu=%s | phb=%s | numa_mask=0x%x | dev_ids=%s",
                self.world_size,
                mode_dec,
                mode_pre,
                self.mcta_fused,
                self.mcta_ar,
                self.coop_blocks_sys,
                self.coop_blocks_p2p,
                is_mixed_gpu,
                all_same_phb,
                numa_mask,
                [hex(x) for x in sorted(unique_dev_ids)],
            )

    def _selftest(self) -> bool:
        try:
            for b in (1, 2):
                x = torch.full((b, 2048), float(self.rank + 1), dtype=torch.bfloat16, device=self.device)
                expected = float(self.world_size * (self.world_size + 1) // 2)
                y = _C.allreduce_bf16_with_handle(self.handle, x)
                torch.cuda.synchronize(self.device)
                if (y.float() - expected).abs().max().item() >= 1e-2:
                    return False
            return True
        except Exception as e:
            logger.warning("[ga100_turbo] rank %d selftest error: %s", self.rank, e)
            return False

    def should_use(self, inp: torch.Tensor) -> bool:
        if self.disabled or not inp.is_cuda or inp.dtype != torch.bfloat16:
            return False
        numel = inp.numel()
        if numel == 0:
            return False
        dim = inp.shape[-1]
        if (dim & 7) != 0:
            return False
        num_tokens = numel // dim
        if self.max_ar_tokens > 0 and num_tokens > self.max_ar_tokens:
            return False
        if num_tokens <= 16:
            return dim <= 8192
        if self.use_p2p_prefill or self.prefill_hier_supported:
            return (numel & 7) == 0
        return False

    def should_use_fused(self, inp: torch.Tensor) -> bool:
        if self.disabled or not inp.is_cuda or inp.dtype != torch.bfloat16:
            return False
        numel = inp.numel()
        if numel == 0:
            return False
        dim = inp.shape[-1]
        if dim > 8192 or (dim & 7) != 0:
            return False
        num_tokens = numel // dim
        if self.max_ar_tokens > 0 and num_tokens > self.max_ar_tokens:
            return False
        return num_tokens <= 16

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        if self.is_tp_group and _ACTIVE_TP_COMM is self:
            return torch.ops.ga100_turbo.allreduce_bf16(inp)
        return _C.allreduce_bf16_with_handle(self.handle, inp)

    def destroy(self) -> None:
        if self.handle:
            _C.destroy_comm(self.handle)
            self.handle = 0
        self.disabled = True
