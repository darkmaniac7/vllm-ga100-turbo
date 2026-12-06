"""
GA100 SM80 Turbo AllReduce communicator for vLLM.

Auto-selects the fastest verified SM80 collective per topology and batch size:
  - Homogeneous PHB pair/group (e.g. TP2 on shared root complex):
      FP32-exact RD_FP32 for tiny decode (<= 36 KiB, 4.8-6.4 us) and Push-Only BAR1 P2P Mesh
      for all larger decode and prefill sizes (zero PCIe reads).
  - Homogeneous single-socket multi-NBIO NODE quad (e.g. TP4 across EPYC root complexes):
      Topology-sorted contention-free FP32-exact BAR1 P2P:
        <= 16 KiB  -> PHB-first RD_FP32 (10.7-14.4 us)
        16..256 KiB -> Contention-free Unidirectional RingFID_FP32 (17.1-33.3 us, 0 bit drift vs FP32 flags_ar)
      Fused AR+Add+RMSNorm uses Auto-NUMA Coherent Sysmem SASS; giant prefills delegate to PyNCCL.
  - Homogeneous dual-socket 4+4 (TP8):
      <= 24 KiB -> 2D Hierarchical Intra-Socket Ring + 1-hop Cross-Socket Hier2D_FP32 (24.4-31.9 us, exact FP32).
  - Mixed-GPU (e.g. TP8 mixed A100 0x20B5 + CMP 170HX 0x20C2):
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
_RING_MAX_BYTES = 262144  # 256 KiB (covers up to 16x8192 BF16)


def get_active_tp_comm() -> "Ga100TurboAllReduce | None":
    return _ACTIVE_TP_COMM


def plan_ring_topology(all_meta: list[dict], rank: int) -> dict:
    """Compute contention-free topology-sorted ring and PHB-first RD peer mapping.

    Sorting ranks by (numa, root_hash, bdf) guarantees:
      1. Any PHB pair sharing an NBIO/PCIe root bridge are adjacent in ring_order
         (zero cross-NBIO ingress fan-in collapse in RingFID_FP32).
      2. On dual-socket 4+4 TP8 systems, ring_order[0..3] is socket 0 and
         ring_order[4..7] is socket 1, enabling 7-hop Hier2D_FP32.
      3. On TP4 with a PHB pair, Hop 0 of RD_FP32 pairs the PHB peers locally.
    """
    ws = len(all_meta)
    ordered = sorted(all_meta, key=lambda m: (m["numa"], m["root_hash"], m["bdf"]))
    ring_order = [int(m["rank"]) for m in ordered]
    ring_pos = ring_order.index(rank)
    ring_next = ring_order[(ring_pos + 1) % ws]

    unique_numas = sorted({int(m["numa"]) for m in all_meta})
    enable_hier2d = False
    hier_next = ring_next
    hier_xpeer = rank
    if ws == 8 and len(unique_numas) == 2:
        s0_count = sum(1 for m in all_meta if int(m["numa"]) == unique_numas[0])
        if s0_count == 4:
            enable_hier2d = True
            sock_base = ring_pos & 4
            local_pos = ring_pos & 3
            hier_next = ring_order[sock_base | ((local_pos + 1) & 3)]
            hier_xpeer = ring_order[ring_pos ^ 4]

    rd_peers = [0, 0, 0]
    if ws == 2:
        rd_peers[0] = ring_order[ring_pos ^ 1]
    elif ws == 4:
        by_root: dict[int, list[int]] = {}
        for m in ordered:
            by_root.setdefault(int(m["root_hash"]), []).append(int(m["rank"]))
        phb_pair = next((g for g in by_root.values() if len(g) == 2), None)
        if phb_pair is not None:
            a, b = phb_pair
            others = [r for r in ring_order if r not in phb_pair]
            c, d = others[0], others[1]
            # Hop 0: a<->b (PHB!), c<->d. Hop 1: a<->c, b<->d.
            h0 = {a: b, b: a, c: d, d: c}
            h1 = {a: c, c: a, b: d, d: b}
            rd_peers[0] = h0[rank]
            rd_peers[1] = h1[rank]
        else:
            rd_peers[0] = ring_order[ring_pos ^ 1]
            rd_peers[1] = ring_order[ring_pos ^ 2]
    elif ws == 8:
        rd_peers[0] = ring_order[ring_pos ^ 1]
        rd_peers[1] = ring_order[ring_pos ^ 2]
        rd_peers[2] = ring_order[ring_pos ^ 4]

    return {
        "ring_order": ring_order,
        "ring_pos": ring_pos,
        "ring_next": ring_next,
        "hier_next": hier_next,
        "hier_xpeer": hier_xpeer,
        "enable_hier2d": enable_hier2d,
        "rd_peers": rd_peers,
    }


class Ga100TurboAllReduce:
    def __init__(
        self,
        cpu_group: dist.ProcessGroup,
        device: torch.device | int,
        is_tp_group: bool = True,
        ring_only: bool = False,
    ) -> None:
        self.disabled = True
        self.handle: int = 0
        self.ring_handle: int = 0
        self.ring_enabled: bool = False
        self.ring_hier2d: bool = False
        self.ring_only: bool = ring_only
        self.ring_order: list[int] = []
        self.rank = dist.get_rank(group=cpu_group)
        self.world_size = dist.get_world_size(group=cpu_group)
        self.device = torch.device(device)
        self.cpu_group = cpu_group
        self.is_tp_group = is_tp_group
        self.dual_numa = False
        self.is_mixed_gpu = False
        self.all_same_phb = False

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
        self.dual_numa = dual_numa
        self.is_mixed_gpu = is_mixed_gpu
        self.all_same_phb = all_same_phb

        transport_pref = os.environ.get("VLLM_GA100_TURBO_TRANSPORT", "auto").strip().lower()
        want_ring = (
            not is_mixed_gpu
            and transport_pref != "sysmem"
            and os.environ.get("VLLM_GA100_TURBO_P2P_RING", "1").strip().lower()
            not in ("0", "false", "no", "off")
        )
        if want_ring:
            self._init_p2p_ring(all_meta, is_tp_group=is_tp_group)

        if ring_only:
            self.disabled = not self.ring_enabled
            if not self.disabled and is_tp_group:
                global _ACTIVE_TP_COMM
                _ACTIVE_TP_COMM = self
            if not self.disabled and self.rank == 0:
                logger.info(
                    "[ga100_turbo] ACTIVE KIMI-RING TP%d | ring_order=%s | hier2d=%s | phb=%s | dev_ids=%s",
                    self.world_size,
                    self.ring_order,
                    self.ring_hier2d,
                    all_same_phb,
                    [hex(x) for x in sorted(unique_dev_ids)],
                )
            return

        session_box = [f"{os.getpid()}_{uuid.uuid4().hex[:12]}" if self.rank == 0 else ""]
        dist.broadcast_object_list(session_box, src=dist.get_global_rank(cpu_group, 0), group=cpu_group)
        session_id = session_box[0]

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
            if not is_mixed_gpu and not dual_numa:
                if all_same_phb:
                    p2p_decode_max = 16
                    want_p2p_prefill = True
                elif self.world_size == 4:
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

        env_max = os.environ.get("VLLM_GA100_TURBO_MAX_AR_TOKENS", "").strip()
        if env_max:
            self.max_ar_tokens = int(env_max)
        else:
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
            _ACTIVE_TP_COMM = self

        if self.rank == 0:
            if self.ring_enabled and self.world_size == 4 and not dual_numa and not all_same_phb:
                mode_dec = f"FP32-RingP2P(order={self.ring_order},B<=16)+NUMA-FusedRMS"
            elif self.p2p_decode_max >= 16:
                mode_dec = "BAR1-P2P-PushOnly(B<=16)"
            elif self.p2p_decode_max > 0:
                mode_dec = f"Hybrid(P2P@B<={self.p2p_decode_max}+NUMA-Sysmem@B>{self.p2p_decode_max})"
            else:
                mode_dec = "Dual-NUMA-Sysmem" if dual_numa else "NUMA-Sysmem"
            mode_pre = "BAR1-P2P-PushOnly" if self.use_p2p_prefill else ("Dual-NUMA-Hier64" if dual_numa else "NUMA-Hier64")
            logger.info(
                "[ga100_turbo] ACTIVE TP%d | decode=%s | prefill=%s | ring_fp32=%s | mcta_fused=%s | mcta_ar=%s | coop_blocks=(%d,%d) | mixed_gpu=%s | phb=%s | numa_mask=0x%x | dev_ids=%s",
                self.world_size,
                mode_dec,
                mode_pre,
                self.ring_enabled,
                self.mcta_fused,
                self.mcta_ar,
                self.coop_blocks_sys,
                self.coop_blocks_p2p,
                is_mixed_gpu,
                all_same_phb,
                numa_mask,
                [hex(x) for x in sorted(unique_dev_ids)],
            )

    def _init_p2p_ring(self, all_meta: list[dict], is_tp_group: bool) -> None:
        topo = plan_ring_topology(all_meta, self.rank)
        self.ring_order = topo["ring_order"]
        rd_p = topo["rd_peers"]
        h, rd_ipc, ring_ipc, hier_ipc = _C.create_ring_comm(
            self.rank,
            self.world_size,
            _RING_MAX_BYTES,
            topo["ring_pos"],
            topo["ring_next"],
            topo["hier_next"],
            topo["hier_xpeer"],
            topo["enable_hier2d"],
            rd_p[0],
            rd_p[1],
            rd_p[2],
        )
        created_all = [False] * self.world_size
        dist.all_gather_object(created_all, h != 0, group=self.cpu_group)
        if not all(created_all):
            if h != 0:
                _C.destroy_ring_comm(h)
            return

        all_rd: list[list[int]] = [None] * self.world_size  # type: ignore[list-item]
        all_ring: list[list[int]] = [None] * self.world_size  # type: ignore[list-item]
        all_hier: list[list[int]] = [None] * self.world_size  # type: ignore[list-item]
        dist.all_gather_object(all_rd, rd_ipc, group=self.cpu_group)
        dist.all_gather_object(all_ring, ring_ipc, group=self.cpu_group)
        dist.all_gather_object(all_hier, hier_ipc, group=self.cpu_group)

        flat_rd: list[int] = []
        flat_ring: list[int] = []
        flat_hier: list[int] = []
        for r in range(self.world_size):
            flat_rd.extend(all_rd[r])
            flat_ring.extend(all_ring[r])
            flat_hier.extend(all_hier[r])

        rc = _C.connect_ring_comm(h, flat_rd, flat_ring, flat_hier, is_tp_group)
        rc_all = [0] * self.world_size
        dist.all_gather_object(rc_all, int(rc), group=self.cpu_group)
        if any(x != 0 for x in rc_all):
            _C.destroy_ring_comm(h)
            return

        self.ring_handle = h
        self.ring_hier2d = bool(topo["enable_hier2d"])
        dist.barrier(group=self.cpu_group)

        ok = self._ring_selftest()
        ok_all = [False] * self.world_size
        dist.all_gather_object(ok_all, ok, group=self.cpu_group)
        if not all(ok_all):
            logger.warning("[ga100_turbo] FP32 P2P Ring self-test failed; disabling ring path")
            _C.destroy_ring_comm(self.ring_handle)
            self.ring_handle = 0
            self.ring_hier2d = False
            return

        self.ring_enabled = True

    def _ring_selftest(self) -> bool:
        try:
            if self.world_size == 2:
                vals = [1.5, 2.25]
                modes = [1, 2]
            elif self.world_size == 4:
                # Adversarial cancellation: BF16 hop-by-hop rounding yields 0; exact FP32 yields 1.
                vals = [256.0, 1.0, -256.0, 0.0]
                modes = [1, 2]
            else:
                vals = [256.0, 1.0, -256.0, 0.0, 512.0, 2.0, -512.0, 0.0]
                modes = [1, 2] + ([3] if self.ring_hier2d else [])
            expected = sum(vals)
            x = torch.full((4, 3584), vals[self.rank], dtype=torch.bfloat16, device=self.device)
            for m in modes:
                y = _C.ring_allreduce_bf16_with_handle(self.ring_handle, x, m)
                torch.cuda.synchronize(self.device)
                if int((y.float() != expected).sum().item()) != 0:
                    return False
            return True
        except Exception as e:
            logger.warning("[ga100_turbo] rank %d ring selftest error: %s", self.rank, e)
            return False

    def select_ring_mode(self, nbytes: int) -> int:
        """Select optimal FP32-exact BAR1 P2P mode (1=RD_FP32, 2=RingFID_FP32, 3=Hier2D_FP32, 0=none)."""
        if not self.ring_enabled or nbytes <= 0 or (nbytes & 15) != 0 or nbytes > _RING_MAX_BYTES:
            return 0
        if self.world_size == 2:
            return 1 if nbytes <= 36864 else 0
        if self.world_size == 4 and not self.dual_numa and not self.all_same_phb:
            return 1 if nbytes <= 16384 else 2
        if self.world_size == 8 and self.ring_hier2d:
            return 3 if nbytes <= 24576 else 0
        return 0

    def ring_all_reduce(self, inp: torch.Tensor, mode: int) -> torch.Tensor:
        if self.is_tp_group and _ACTIVE_TP_COMM is self:
            return torch.ops.ga100_turbo.ring_allreduce_bf16(inp, mode)
        return _C.ring_allreduce_bf16_with_handle(self.ring_handle, inp, mode)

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
        if self.ring_only:
            return self.select_ring_mode(numel * 2) > 0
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
        if self.disabled or self.ring_only or not inp.is_cuda or inp.dtype != torch.bfloat16:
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

    def ring_allreduce_rmsnorm(
        self,
        input_: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-5,
        gemma_plus1: bool = False,
    ) -> torch.Tensor:
        if not self.ring_enabled or not self.ring_handle:
            raise RuntimeError("Ring communicator not initialized for fused ring_allreduce_rmsnorm")
        return _C.ring_allreduce_rmsnorm_bf16_with_handle(
            int(self.ring_handle), input_, residual, weight, float(eps), bool(gemma_plus1)
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        if self.ring_enabled:
            mode = self.select_ring_mode(inp.numel() * 2)
            if mode > 0:
                return self.ring_all_reduce(inp, mode)
        if self.is_tp_group and _ACTIVE_TP_COMM is self:
            return torch.ops.ga100_turbo.allreduce_bf16(inp)
        return _C.allreduce_bf16_with_handle(self.handle, inp)

    def destroy(self) -> None:
        if self.ring_handle:
            _C.destroy_ring_comm(self.ring_handle)
            self.ring_handle = 0
            self.ring_enabled = False
            self.ring_hier2d = False
        if self.handle:
            _C.destroy_comm(self.handle)
            self.handle = 0
        self.disabled = True
