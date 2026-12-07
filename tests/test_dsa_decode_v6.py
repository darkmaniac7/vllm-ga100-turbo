"""Exactness tests for the v6 decode DSA indexer (dsa_decode_logits_v6 + dsa_decode_topk_v6).

Self-contained: the reference logits are computed in float64 torch from the e4m3 bytes, the top-k
is checked by its defining properties (exact set, ties at the k-th value to the lowest indices,
ascending indices, -1 fill). Needs one SM80 or SM120 GPU and about 1 GiB of memory.
"""
import torch

import vllm_ga100_turbo.dsa_indexer as dsa

LIMIT = 131072
TOPK = 2048


def make_cache(pages, seed, gap=128):
    """Paged key cache: page = 64 x 128 e4m3 bytes, then 64 fp32 scales; pages are `gap` bytes apart."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    storage = torch.empty((pages, 64 * 132 + gap), dtype=torch.uint8, device="cuda")
    cache = storage[:, :64 * 132].view(pages, 64, 132)
    values = torch.randn(pages, 64 * 128, device="cuda", generator=g).to(torch.float8_e4m3fn)
    storage[:, :64 * 128] = values.view(torch.uint8)
    scales = torch.rand(pages, 64, device="cuda", generator=g) + 0.25
    storage[:, 64 * 128:64 * 132] = scales.view(torch.uint8)
    return storage, cache


def ref_logits(q_u8, storage, weights, ctx, table):
    rows = q_u8.shape[0]
    out = []
    for r in range(rows):
        n = int(ctx[r])
        pages = table[r, : (n + 63) // 64].long()
        vals = storage[pages, : 64 * 128].reshape(-1, 128)[:n].contiguous().view(torch.float8_e4m3fn).double()
        scale = storage[pages, 64 * 128:64 * 132].contiguous().view(torch.float32).reshape(-1)[:n].double()
        qf = q_u8[r].contiguous().view(torch.float8_e4m3fn).double()
        score = (qf @ vals.t()).clamp_(min=0)
        out.append(((score * weights[r].double()[:, None]).sum(0) * scale).float())
    return out


def ord_key(x):
    u = x.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return torch.where(u >= 0x80000000, u ^ 0xFFFFFFFF, u ^ 0x80000000)


def assert_topk(logits, ends, idx, k=TOPK):
    for r in range(logits.shape[0]):
        n = int(ends[r])
        sel = idx[r]
        if n <= k:
            want = torch.full((k,), -1, dtype=torch.int32, device=sel.device)
            want[:n] = torch.arange(n, dtype=torch.int32, device=sel.device)
            assert torch.equal(sel, want), f"row {r}: short row"
            continue
        assert int(sel.min()) >= 0 and int(sel.max()) < n, f"row {r}: range"
        assert bool((sel[1:] > sel[:-1]).all()), f"row {r}: not ascending"
        key = ord_key(logits[r, :n])
        mask = torch.zeros(n, dtype=torch.bool, device=sel.device)
        mask[sel.long()] = True
        lo_sel, hi_rest = int(key[mask].min()), int(key[~mask].max())
        assert lo_sel >= hi_rest, f"row {r}: not the top-k set"
        if lo_sel == hi_rest:
            tied = torch.nonzero(key == lo_sel).flatten()
            taken = int(mask[tied].sum())
            assert bool(mask[tied[:taken]].all()) and not bool(mask[tied[taken:]].any()), f"row {r}: ties"


def run_case(storage, cache, table, ctx, seed, variant=0, ctas_n=0):
    rows = ctx.shape[0]
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = (torch.randn(rows, 32, 128, device="cuda", generator=g) * 1.5).to(torch.float8_e4m3fn).view(torch.uint8)
    w = torch.randn(rows, 32, device="cuda", generator=g) * 0.2
    got = dsa.dsa_decode_logits_v6(q[:, None], cache, w, ctx, table, LIMIT, variant=variant, ctas_n=ctas_n)
    ref = ref_logits(q, storage, w, ctx, table)
    for r in range(rows):
        n = int(ctx[r])
        if n == 0:
            continue
        err = float((got[r, :n] - ref[r]).abs().max()) / max(1e-30, float(ref[r].abs().max()))
        assert err < 2e-5, f"row {r}: rel err {err}"
        end = min(LIMIT, ((n + 63) // 64) * 64)
        assert bool(torch.isneginf(got[r, n:end]).all()), f"row {r}: tail not -inf"
    idx = torch.empty((rows, TOPK), dtype=torch.int32, device="cuda")
    dsa.dsa_decode_topk_v6(got, ctx, idx, TOPK)
    assert_topk(got, ctx, idx)
    again = dsa.dsa_decode_logits_v6(q[:, None], cache, w, ctx, table, LIMIT, variant=variant, ctas_n=ctas_n)
    idx2 = torch.empty_like(idx)
    dsa.dsa_decode_topk_v6(again, ctx, idx2, TOPK)
    assert torch.equal(idx, idx2), "top-k not repeatable"


def test_decode_v6():
    assert torch.cuda.is_available()
    pages = LIMIT // 64
    storage, cache = make_cache(pages, 3)
    g = torch.Generator(device="cuda").manual_seed(5)
    table_a = torch.randperm(pages, device="cuda", generator=g).to(torch.int32)
    table_b = torch.randperm(pages, device="cuda", generator=g).to(torch.int32)
    i32 = dict(device="cuda", dtype=torch.int32)
    # One request, flattened speculative rows, across the page, top-k and capacity boundaries.
    for rows in (1, 2, 4, 5, 8, 12, 16, 20):
        for context in (65, 2049, 8193, 60000, 131072):
            ctx = torch.arange(context - rows + 1, context + 1, **i32)
            for variant in ((0, 1, 2, 3, 10, 11) if rows in (1, 2, 4, 5) else (0,)):
                run_case(storage, cache, table_a[None].repeat(rows, 1).contiguous(), ctx, 10 * rows + variant, variant)
    # Two requests interleaved; two requests sharing a prefix of pages; padding rows; narrow grids.
    ctx = torch.tensor([5000, 9100, 5003, 9105, 5006, 9110, 5009], **i32)
    run_case(storage, cache, torch.stack([table_a if i % 2 == 0 else table_b for i in range(7)]).contiguous(), ctx, 71)
    mixed = table_a.clone()
    mixed[40:] = table_b[40:]
    run_case(storage, cache, torch.stack([table_a, table_a, mixed, mixed]).contiguous(),
             torch.tensor([4000, 4001, 3900, 3901], **i32), 72)
    run_case(storage, cache, table_a[None].repeat(6, 1).contiguous(),
             torch.tensor([12000, 0, 12001, 0, 0, 12002], **i32), 73)
    for ctas_n in (1, 7, 100):
        run_case(storage, cache, table_a[None].repeat(4, 1).contiguous(), torch.arange(19997, 20001, **i32), 74, 0, ctas_n)
    # skip_ctx: rows with at most top-k keys are not computed and still get the full selection.
    ctx = torch.tensor([1, 2047, 2048, 2049, 9000, 2048], **i32)
    q = (torch.randn(6, 32, 128, device="cuda") * 1.5).to(torch.float8_e4m3fn).view(torch.uint8)
    w = torch.randn(6, 32, device="cuda") * 0.2
    table = table_a[None].repeat(6, 1).contiguous()
    got = dsa.dsa_decode_logits_v6(q[:, None], cache, w, ctx, table, LIMIT, skip_ctx=TOPK)
    idx = torch.empty((6, TOPK), dtype=torch.int32, device="cuda")
    dsa.dsa_decode_topk_v6(got, ctx, idx, TOPK)
    ref = ref_logits(q, storage, w, ctx, table)
    for r in (3, 4):
        n = int(ctx[r])
        assert float((got[r, :n] - ref[r]).abs().max()) / float(ref[r].abs().max()) < 2e-5
    assert_topk(got[3:5].contiguous(), ctx[3:5].contiguous(), idx[3:5].contiguous())
    for r in (0, 1, 2, 5):
        n = int(ctx[r])
        assert torch.equal(idx[r, :n], torch.arange(n, **i32)) and bool((idx[r, n:] == -1).all())
    print("DECODE V6 LOGITS + TOPK PASS")


def test_decode_v6_mixed_table_stress():
    """Random mixes of requests (different page tables, shared prefixes, lengths, row orders) through
    the per-page leader loop of the logits kernel, every launch checked against the reference."""
    import random

    pages = LIMIT // 64
    storage, cache = make_cache(pages, 13)
    g = torch.Generator(device="cuda").manual_seed(17)
    tables = [torch.randperm(pages, device="cuda", generator=g).to(torch.int32) for _ in range(2)]
    rng = random.Random(4242)
    i32 = dict(device="cuda", dtype=torch.int32)
    for it in range(120):
        rows = rng.randint(2, 16)
        nreq = rng.randint(2, min(4, rows))
        req_tables = []
        for _ in range(nreq):
            t = tables[rng.randrange(2)].clone()
            if rng.random() < 0.5:
                split = rng.randint(1, pages - 1)
                t[split:] = tables[rng.randrange(2)][split:]
            req_tables.append(t)
        top = rng.choice((700, 5000, 40000, LIMIT))
        base = [rng.randint(max(64, top // 3), top) for _ in range(nreq)]
        owner = [rng.randrange(nreq) for _ in range(rows)]
        ctx = torch.tensor([max(1, base[o] - rng.randint(0, 11)) for o in owner], **i32)
        table = torch.stack([req_tables[o] for o in owner]).contiguous()
        run_case(storage, cache, table, ctx, 9000 + it, rng.choice((0, 0, 1, 3, 4)), rng.choice((0, 0, 3, 50)))
    print("DECODE V6 MIXED TABLE STRESS PASS")


def test_decode_topk_v6_row_starts():
    """Prefill-style rows: a start per row, indices relative to it, against a sort-based reference."""
    g = torch.Generator(device="cuda").manual_seed(41)
    logits = torch.randn(6, LIMIT, device="cuda", generator=g)
    starts = [0, 100, 4099, 50000, LIMIT - 2049, 7]
    ends = [LIMIT, 9000, LIMIT, 52049, LIMIT, 2050]
    out = torch.empty((6, TOPK), dtype=torch.int32, device="cuda")
    dsa.dsa_decode_topk_v6(logits, torch.tensor(ends, device="cuda", dtype=torch.int32), out, TOPK,
                           row_starts=torch.tensor(starts, device="cuda", dtype=torch.int32))
    for r in range(6):
        sub = logits[r, starts[r]:ends[r]]
        n = ends[r] - starts[r]
        if n <= TOPK:  # a row with at most k keys selects all of them, then -1
            want = torch.full((TOPK,), -1, dtype=torch.int32, device="cuda")
            want[:n] = torch.arange(n, dtype=torch.int32, device="cuda")
        else:
            want = sub.topk(TOPK).indices.sort().values.to(torch.int32)
        assert torch.equal(out[r], want), f"row {r}"
    print("DECODE V6 TOPK ROW STARTS PASS")


def test_decode_topk_v6_selection():
    """The selection alone: ties, plateaus, and gates that must miss (exact in-kernel fallback)."""
    g = torch.Generator(device="cuda").manual_seed(31)
    width = LIMIT

    def run(logits, ends):
        ends_t = torch.tensor(ends, device="cuda", dtype=torch.int32)
        out = torch.empty((logits.shape[0], TOPK), dtype=torch.int32, device="cuda")
        dsa.dsa_decode_topk_v6(logits, ends_t, out, TOPK)
        assert_topk(logits, ends_t, out)
        for mode in (1, 2):  # 1024- and 256-thread CTAs return the same indices
            other = torch.empty_like(out)
            dsa.dsa_decode_topk_v6(logits, ends_t, other, TOPK, mode=mode)
            assert torch.equal(out, other), mode

    base = torch.randn(8, width, device="cuda", generator=g)
    run(base, [0, 1, 2047, 2048, 2049, 8192, 8193, 131072])
    run((base * 4).round() / 4, [131072, 8193, 30000, 2049, 131072, 99999, 16385, 4097])
    run(torch.zeros(4, width, device="cuda"), [131072, 8193, 2049, 50000])
    miss = torch.zeros(2, width, device="cuda")            # large values only between sampled positions
    miss[:, torch.arange(0, width, 16, device="cuda")[:3000]] = 5.0 + torch.rand(2, 3000, device="cuda", generator=g)
    run(miss, [131072, 70000])
    short = torch.rand(2, width, device="cuda", generator=g) * 1e-3   # 1,000 large values, all sampled
    short[:, torch.arange(8, width, 16, device="cuda")[:1000]] = 9.0 + torch.rand(2, 1000, device="cuda", generator=g)
    run(short, [131072, 40000])
    ramp = torch.arange(width, device="cuda", dtype=torch.float32)[None].repeat(3, 1)
    ramp[1] = -ramp[1]
    ramp[2] = ramp[2] % 977
    run(ramp, [131072, 131072, 131072])
    print("DECODE V6 TOPK SELECTION PASS")


def test_decode_v6_graph_replay():
    """A CUDA graph captured at one context replays exactly at others (launch geometry is frozen)."""
    pages = LIMIT // 64
    storage, cache = make_cache(pages, 9)
    table = torch.randperm(pages, device="cuda").to(torch.int32)[None].repeat(5, 1).contiguous()
    q = (torch.randn(5, 32, 128, device="cuda") * 1.5).to(torch.float8_e4m3fn).view(torch.uint8)
    w = torch.randn(5, 32, device="cuda") * 0.2
    ctx = torch.arange(99996, 100001, device="cuda", dtype=torch.int32)
    idx = torch.empty((5, TOPK), dtype=torch.int32, device="cuda")
    hold = {}

    def op():
        hold["l"] = dsa.dsa_decode_logits_v6(q[:, None], cache, w, ctx, table, LIMIT)
        dsa.dsa_decode_topk_v6(hold["l"], ctx, idx, TOPK)

    op()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op()
    for context in (100000, 1500, 9000, 131072, 64):
        ctx.copy_(torch.arange(context - 4, context + 1, device="cuda", dtype=torch.int32))
        q.copy_((torch.randn(5, 32, 128, device="cuda") * 1.5).to(torch.float8_e4m3fn).view(torch.uint8))
        graph.replay()
        ref = ref_logits(q, storage, w, ctx, table)
        for r in range(5):
            n = int(ctx[r])
            assert float((hold["l"][r, :n] - ref[r]).abs().max()) / float(ref[r].abs().max()) < 2e-5
        assert_topk(hold["l"], ctx, idx)
    print("DECODE V6 GRAPH REPLAY PASS")


if __name__ == "__main__":
    test_decode_v6()
    test_decode_v6_mixed_table_stress()
    test_decode_topk_v6_selection()
    test_decode_topk_v6_row_starts()
    test_decode_v6_graph_replay()
