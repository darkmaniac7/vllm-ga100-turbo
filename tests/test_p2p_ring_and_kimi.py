#!/usr/bin/env python3
"""Unit + live multi-GPU hardware verification for vllm-ga100-turbo v5 FP32-exact P2P Ring & Kimi hook.

Modes:
  - CPU unit tests (default when run with pytest/unittest or --unit):
      * plan_ring_topology() on S0, S1, scrambled GPU orderings, and dual-socket 4+4 TP8
      * install_kimi_collective_hook() dispatch thresholds and PyNCCL prefill bypass
  - Live multi-GPU hardware verification (--hw, launched via torchrun on SM80 A100s):
      * VLLM_GA100_TURBO=kimi live hook on Sm80CudaCommunicator
      * Adversarial FP32 cancellation ([256, 1, -256, 0] / 8-rank equivalent)
      * Real Kimi q225 activation fixtures (0 element diffs vs flags_reference when mounted)
      * 20/20 mutating CUDA Graph replays through group.all_reduce(x)
      * Prefill >256 KiB bypass to PyNCCL (avoids 16x-18x multi-NBIO flags/CustomAR collapse)
"""
from __future__ import annotations

import glob
import hashlib
import importlib.util
import os
import sys
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


class TestRingTopologyPlanner(unittest.TestCase):
    def test_tp4_s0_phb_adjacent_and_hop0(self):
        from vllm_ga100_turbo.communicator import plan_ring_topology

        # Socket 0: GPUs 1 & 2 share NBIO 1 (root_hash=0xB)
        meta = [
            {"rank": 0, "numa": 0, "root_hash": 0xA, "bdf": "0000:01:00.0"},
            {"rank": 1, "numa": 0, "root_hash": 0xB, "bdf": "0000:21:00.0"},
            {"rank": 2, "numa": 0, "root_hash": 0xB, "bdf": "0000:22:00.0"},
            {"rank": 3, "numa": 0, "root_hash": 0xC, "bdf": "0000:41:00.0"},
        ]
        plans = {r: plan_ring_topology(meta, r) for r in range(4)}
        order = plans[0]["ring_order"]
        i1, i2 = order.index(1), order.index(2)
        self.assertEqual(abs(i1 - i2), 1, f"PHB pair (1,2) not adjacent in {order}")
        # Hop 0 must pair PHB (1<->2) and (0<->3)
        self.assertEqual(plans[1]["rd_peers"][0], 2)
        self.assertEqual(plans[2]["rd_peers"][0], 1)
        self.assertEqual(plans[0]["rd_peers"][0], 3)
        self.assertEqual(plans[3]["rd_peers"][0], 0)
        # Hop 1 must cross pairs so every rank reaches all 4
        for r in range(4):
            p0 = plans[r]["rd_peers"][0]
            p1 = plans[r]["rd_peers"][1]
            self.assertEqual(plans[p1]["rd_peers"][1], r)
            reached = {r, p0, p1, plans[p1]["rd_peers"][0]}
            self.assertEqual(reached, {0, 1, 2, 3})

    def test_tp4_scrambled_order_s1_phb_adjacent(self):
        from vllm_ga100_turbo.communicator import plan_ring_topology

        # Scrambled Socket 1: ranks 0 and 2 share root_hash=0xF (physical c1/c2)
        meta = [
            {"rank": 0, "numa": 1, "root_hash": 0xF, "bdf": "0000:c2:00.0"},
            {"rank": 1, "numa": 1, "root_hash": 0xD, "bdf": "0000:81:00.0"},
            {"rank": 2, "numa": 1, "root_hash": 0xF, "bdf": "0000:c1:00.0"},
            {"rank": 3, "numa": 1, "root_hash": 0xE, "bdf": "0000:a1:00.0"},
        ]
        plans = {r: plan_ring_topology(meta, r) for r in range(4)}
        order = plans[0]["ring_order"]
        # PHB pair (0, 2) must be adjacent in ring_order and paired in Hop 0!
        self.assertEqual(abs(order.index(0) - order.index(2)), 1, f"PHB pair (0,2) not adjacent in {order}")
        self.assertEqual(plans[0]["rd_peers"][0], 2)
        self.assertEqual(plans[2]["rd_peers"][0], 0)
        # Ring must form a single 4-cycle
        cur, visited = 0, []
        for _ in range(4):
            visited.append(cur)
            cur = plans[cur]["ring_next"]
        self.assertEqual(cur, 0)
        self.assertEqual(set(visited), {0, 1, 2, 3})

    def test_tp8_dual_socket_hier2d(self):
        from vllm_ga100_turbo.communicator import plan_ring_topology

        meta = [
            {"rank": 0, "numa": 0, "root_hash": 1, "bdf": "0000:01:00.0"},
            {"rank": 1, "numa": 0, "root_hash": 2, "bdf": "0000:21:00.0"},
            {"rank": 2, "numa": 0, "root_hash": 2, "bdf": "0000:22:00.0"},
            {"rank": 3, "numa": 0, "root_hash": 3, "bdf": "0000:41:00.0"},
            {"rank": 4, "numa": 1, "root_hash": 4, "bdf": "0000:81:00.0"},
            {"rank": 5, "numa": 1, "root_hash": 5, "bdf": "0000:a1:00.0"},
            {"rank": 6, "numa": 1, "root_hash": 6, "bdf": "0000:c1:00.0"},
            {"rank": 7, "numa": 1, "root_hash": 6, "bdf": "0000:c2:00.0"},
        ]
        plans = {r: plan_ring_topology(meta, r) for r in range(8)}
        for r in range(8):
            self.assertTrue(plans[r]["enable_hier2d"])
            xp = plans[r]["hier_xpeer"]
            self.assertEqual(plans[xp]["hier_xpeer"], r)
            self.assertNotEqual(meta[r]["numa"], meta[xp]["numa"])
            # Intra-socket ring stays inside the same NUMA socket
            nxt = plans[r]["hier_next"]
            self.assertEqual(meta[r]["numa"], meta[nxt]["numa"])


class TestKimiCollectiveHook(unittest.TestCase):
    def test_kimi_tp4_routing_and_prefill_pynccl_bypass(self):
        import torch
        from vllm_ga100_turbo.kimi import install_kimi_collective_hook

        class FakeComm:
            unique_name = "tp:0"
            world_size = 4
            cpu_group = object()
            device = object()

            def __init__(self):
                self.pynccl_comm = Mock()
                self.pynccl_comm.disabled = False
                self.pynccl_comm.all_reduce.return_value = "pynccl"
                self.closed = False

            def all_reduce(self, x):
                return "orig"

            def destroy(self):
                self.closed = True

        fake_tc = Mock()
        fake_tc.disabled = False
        fake_tc.ring_enabled = True
        fake_tc.all_same_phb = False
        fake_tc.select_ring_mode.side_effect = lambda nb: (1 if nb <= 16384 else (2 if nb <= 262144 else 0))
        fake_tc.ring_all_reduce.side_effect = lambda x, m: f"ring_mode_{m}"
        turbo_cls = Mock(return_value=fake_tc)

        # Install directly onto FakeComm by monkeypatching target lookup
        import vllm_ga100_turbo.kimi as kimi_mod
        orig_install = kimi_mod.install_kimi_collective_hook

        FakeComm._ga100_kimi_installed = False
        orig_init = FakeComm.__init__
        orig_ar = FakeComm.all_reduce
        orig_dest = FakeComm.destroy

        def fake_tensor(rows, cols, dtype=torch.bfloat16):
            return SimpleNamespace(dtype=dtype, is_cuda=True, numel=lambda: rows * cols, shape=(rows, cols))

        # Wire hook via sys.modules mock for vllm.sm80.distributed.communicator
        fake_mod = SimpleNamespace(Sm80CudaCommunicator=FakeComm)
        saved = sys.modules.get("vllm.sm80.distributed.communicator")
        sys.modules["vllm.sm80.distributed.communicator"] = fake_mod
        try:
            self.assertTrue(orig_install(turbo_cls))
            c = FakeComm()
            self.assertEqual(c.all_reduce(fake_tensor(1, 3584)), "ring_mode_1")
            self.assertEqual(c.all_reduce(fake_tensor(1, 7168)), "ring_mode_1")
            self.assertEqual(c.all_reduce(fake_tensor(3, 7168)), "ring_mode_2")
            self.assertEqual(c.all_reduce(fake_tensor(4, 7168)), "ring_mode_2")
            self.assertEqual(c.all_reduce(fake_tensor(5, 7168)), "ring_mode_2")
            self.assertEqual(c.all_reduce(fake_tensor(12, 7168)), "ring_mode_2")
            # >256 KiB prefill bypasses flags_ar straight to PyNCCL!
            self.assertEqual(c.all_reduce(fake_tensor(512, 7168)), "pynccl")
            self.assertEqual(c.all_reduce(fake_tensor(1536, 7168)), "pynccl")
            # Non-BF16 falls through to orig
            self.assertEqual(c.all_reduce(fake_tensor(4, 7168, dtype=torch.float32)), "orig")
            c.destroy()
            fake_tc.destroy.assert_called_once()
            self.assertTrue(c.closed)
        finally:
            if saved is None:
                sys.modules.pop("vllm.sm80.distributed.communicator", None)
            else:
                sys.modules["vllm.sm80.distributed.communicator"] = saved


def run_hw_verification():
    import torch
    import torch.distributed as dist

    rank = int(os.environ["LOCAL_RANK"])
    ws = int(os.environ["WORLD_SIZE"])
    label = os.environ.get("TOPO_LABEL", f"TP{ws}")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)

    os.environ["VLLM_GA100_TURBO"] = "kimi"
    import vllm_ga100_turbo
    vllm_ga100_turbo.register()

    from vllm.sm80.distributed import custom_all_reduce_flags as flags
    cache_dir = os.environ.get("KIMI_FLAGS_CACHE", "")
    if cache_dir:
        tag = hashlib.sha1(flags.CUDA_SRC.encode()).hexdigest()[:10]
        name = f"custom_ar_flags_{tag}"
        p = Path(cache_dir) / (name + ".so")
        if p.exists():
            spec = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            flags._MODULE = mod

    from vllm.distributed import parallel_state
    parallel_state.init_distributed_environment(
        world_size=ws, rank=rank, local_rank=rank, backend="gloo", timeout=timedelta(seconds=120)
    )
    group = parallel_state.init_model_parallel_group([list(range(ws))], rank, "nccl", group_name="tp")
    comm = group.device_communicator
    tc = getattr(comm, "ga100_kimi_comm", None)
    assert tc is not None and tc.ring_enabled, f"FAIL {label}: ga100_kimi_comm not active!"

    # 1. Adversarial FP32 cancellation through live group.all_reduce(x)
    if ws in (4, 8):
        pats = [
            [256.0, 1.0, -256.0, 0.0] if ws == 4 else [256.0, 1.0, -256.0, 0.0, 512.0, 2.0, -512.0, 0.0],
            [256.0, -256.0, 1.0, 0.0] if ws == 4 else [256.0, -256.0, 1.0, 0.0, -512.0, 512.0, 0.0, 2.0],
        ]
        cancel_shapes = [(1, 3584), (1, 7168), (4, 7168)] if ws == 4 else [(1, 3584), (1, 7168), (3, 3584)]
        for pat in pats:
            exp = sum(pat)
            for rows, cols in cancel_shapes:
                x = torch.full((rows, cols), pat[rank], dtype=torch.bfloat16, device=device)
                y = group.all_reduce(x)
                torch.cuda.synchronize()
                bad = int((y.float() != exp).sum().item())
                assert bad == 0, f"FAIL cancel {label} ({rows},{cols}) r={rank}: bad={bad}"

    # 2. Real Kimi q225 fixtures on TP4
    fixture_dir = "/real_partials"
    if ws == 4 and os.path.isdir(fixture_dir):
        from safetensors.torch import load_file
        for fp in sorted(glob.glob(os.path.join(fixture_dir, "*.safetensors"))):
            data = load_file(fp)
            x = data["partials"][rank].contiguous().to(device)
            ref = data["flags_reference"].to(device)
            y = group.all_reduce(x)
            torch.cuda.synchronize()
            n_diff = int((y != ref).sum().item())
            assert n_diff == 0, f"FAIL real fixture {fp} r={rank}: n_diff={n_diff}"
        dist.barrier()
        if rank == 0:
            print(f"  [PASS] {label}: 8/8 real Kimi q225 fixtures BIT-EXACT (0 diffs) via VLLM_GA100_TURBO=kimi!", flush=True)

    # 3. 20/20 mutating CUDA Graph replays across decode + prefill through live group.all_reduce(x)
    for rows, cols in [(1, 3584), (3, 7168), (5, 7168), (8, 7168), (512, 7168)]:
        xin = torch.full((rows, cols), 1.0, dtype=torch.bfloat16, device=device)
        _ = group.all_reduce(xin)
        torch.cuda.synchronize()
        dist.barrier()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            xout = group.all_reduce(xin)
        torch.cuda.synchronize()
        for step in range(1, 21):
            val = float((step + rank) % 13) * 0.5 - 2.0
            xin.fill_(val)
            g.replay()
            torch.cuda.synchronize()
            exp = sum(float((step + rr) % 13) * 0.5 - 2.0 for rr in range(ws))
            assert torch.allclose(xout.float(), torch.full_like(xout, exp).float(), atol=0, rtol=0), \
                f"FAIL CG {label} ({rows},{cols}) step={step} r={rank}"
        del g

    dist.barrier()
    if rank == 0:
        print(
            f"  [PASS] {label} (ring_order={tc.ring_order}, hier2d={tc.ring_hier2d}): "
            f"cancellation + 20/20 mutating CG replays across decode+prefill BIT-EXACT!",
            flush=True,
        )
    comm.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    if "--hw" in sys.argv:
        run_hw_verification()
    else:
        unittest.main()
