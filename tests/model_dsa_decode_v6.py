"""CPU models of csrc/ga100_dsa_decode_v6.cu, checked against direct references (numpy only, no GPU).

1. Logits data path: shared-page store with the XOR swizzle, ldmatrix.x4 addressing, mma.m16n8k16 fragment
   layouts, the 32-head reduction, the lane -> key mapping and the split of a page between a row's warps
   (WPR = 1, 2, 4) for every CTA size the kernel is instantiated with.
2. Page loop: launch geometry per variant, strided split-K, the early exits, skip_ctx, the shared-table fast
   path and the per-page leader loop for mixed tables: every (row, page) computed exactly once, from the
   right physical page.
3. Top-k: gate, radix select, tie cut and the ascending emit for both CTA sizes (256 and 1024 threads),
   against a sort.

The models mirror the kernel statement by statement; they check the index logic, not the FP8 / BF16
arithmetic (tests/test_dsa_decode_v6.py covers that on hardware).

Run: python3 tests/model_dsa_decode_v6.py
"""
import random

import numpy as np

# ---------------------------------------------------------------------------------------------------------
# 1. Logits data path
# ---------------------------------------------------------------------------------------------------------
BN, D, H = 64, 128, 32


def swizzle(row, byte_off):
    c = (byte_off >> 4) ^ (row & 7)
    return row * 256 + (c << 4) + (byte_off & 15)


def store_page(K, threads):
    """store_page of every thread of the CTA: 16 key bytes -> two 16-byte bf16 chunks at swizzled offsets."""
    loads = 512 // threads
    assert loads * threads == 512
    smem = np.full(BN * D, np.nan)  # one entry per bf16 element (byte address / 2)
    for tid in range(threads):
        for i in range(loads):
            byte_linear = (tid + i * threads) * 16
            k_row, k_col = byte_linear >> 7, byte_linear & 127
            raw = K[k_row, k_col:k_col + 16]
            a0 = swizzle(k_row, k_col * 2)
            a1 = swizzle(k_row, k_col * 2 + 16)
            for a, part in ((a0, raw[:8]), (a1, raw[8:])):
                assert np.isnan(smem[a // 2:a // 2 + 8]).all(), "two threads store the same chunk"
                smem[a // 2:a // 2 + 8] = part
    assert not np.isnan(smem).any(), "a chunk was never stored"
    return smem


def ldmatrix_x4(smem, addr):
    """ldmatrix.sync.aligned.x4.m8n8.b16: lane 8m + r supplies the address of row r of matrix m; lane l
    receives elements (l & 3) * 2, +1 of row l >> 2 of each matrix."""
    regs = np.empty((32, 4, 2))
    for lane in range(32):
        for m in range(4):
            src = addr[m * 8 + (lane >> 2)]
            assert src % 16 == 0
            e = src // 2 + (lane & 3) * 2
            regs[lane, m] = smem[e:e + 2]
    return regs


def mma_m16n8k16(acc, a, b0, b1):
    """D[16][8] += A[16][16] @ B[16][8] with the PTX fragment layouts (row.col)."""
    A = np.empty((16, 16))
    B = np.empty((16, 8))
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        A[g, 2 * t:2 * t + 2] = a[lane, 0]
        A[g + 8, 2 * t:2 * t + 2] = a[lane, 1]
        A[g, 2 * t + 8:2 * t + 10] = a[lane, 2]
        A[g + 8, 2 * t + 8:2 * t + 10] = a[lane, 3]
        B[2 * t:2 * t + 2, g] = b0[lane]
        B[2 * t + 8:2 * t + 10, g] = b1[lane]
    Dm = A @ B
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        acc[lane, 0] += Dm[g, 2 * t]
        acc[lane, 1] += Dm[g, 2 * t + 1]
        acc[lane, 2] += Dm[g + 8, 2 * t]
        acc[lane, 3] += Dm[g + 8, 2 * t + 1]


def pin_q(Q):
    """q0_frag / q1_frag of one warp: [ks][lane][4 regs][2 elements]."""
    q0 = np.empty((8, 32, 4, 2))
    q1 = np.empty((8, 32, 4, 2))
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        for ks in range(8):
            c0 = ks * 16 + t * 2
            c2 = c0 + 8
            q0[ks, lane] = [Q[g, c0:c0 + 2], Q[8 + g, c0:c0 + 2], Q[g, c2:c2 + 2], Q[8 + g, c2:c2 + 2]]
            q1[ks, lane] = [Q[16 + g, c0:c0 + 2], Q[24 + g, c0:c0 + 2], Q[16 + g, c2:c2 + 2], Q[24 + g, c2:c2 + 2]]
    return q0, q1


def shfl_xor_sum(v, masks=(4, 8, 16)):
    v = v.copy()
    for m in masks:
        v = v + v[np.arange(32) ^ m]
    return v


def warp_compute(smem, Q, w, np0, nps_per_warp):
    """compute_and_store of one warp: returns {key: logit} for the keys this warp stores."""
    q0, q1 = pin_q(Q)
    lanes = np.arange(32)
    lrow = lanes & 7
    x = (lanes >> 3) ^ lrow
    a_even = lrow * 256 + (x << 4)
    a_odd = lrow * 256 + ((x ^ 4) << 4)
    group = lanes >> 2
    w0, w1, w2, w3 = w[group], w[8 + group], w[16 + group], w[24 + group]
    my_e = np.zeros(32)
    my_o = np.zeros(32)
    for g in range(nps_per_warp):
        npi = np0 + g
        c00, c01, c10, c11 = (np.zeros((32, 4)) for _ in range(4))
        for kp in range(4):
            a0 = (a_odd if kp & 1 else a_even) + (npi * 16) * 256 + (kp >> 1) * 128
            a1 = a0 + 8 * 256
            ks0, ks1 = kp * 2, kp * 2 + 1
            b = ldmatrix_x4(smem, a0)
            mma_m16n8k16(c00, q0[ks0], b[:, 0], b[:, 1])
            mma_m16n8k16(c10, q1[ks0], b[:, 0], b[:, 1])
            mma_m16n8k16(c00, q0[ks1], b[:, 2], b[:, 3])
            mma_m16n8k16(c10, q1[ks1], b[:, 2], b[:, 3])
            b = ldmatrix_x4(smem, a1)
            mma_m16n8k16(c01, q0[ks0], b[:, 0], b[:, 1])
            mma_m16n8k16(c11, q1[ks0], b[:, 0], b[:, 1])
            mma_m16n8k16(c01, q0[ks1], b[:, 2], b[:, 3])
            mma_m16n8k16(c11, q1[ks1], b[:, 2], b[:, 3])
        relu = lambda v: np.maximum(v, 0.0)
        se0 = shfl_xor_sum(relu(c00[:, 0]) * w0 + relu(c00[:, 2]) * w1 + relu(c10[:, 0]) * w2 + relu(c10[:, 2]) * w3)
        so0 = shfl_xor_sum(relu(c00[:, 1]) * w0 + relu(c00[:, 3]) * w1 + relu(c10[:, 1]) * w2 + relu(c10[:, 3]) * w3)
        se1 = shfl_xor_sum(relu(c01[:, 0]) * w0 + relu(c01[:, 2]) * w1 + relu(c11[:, 0]) * w2 + relu(c11[:, 2]) * w3)
        so1 = shfl_xor_sum(relu(c01[:, 1]) * w0 + relu(c01[:, 3]) * w1 + relu(c11[:, 1]) * w2 + relu(c11[:, 3]) * w3)
        first, second = group == npi * 2, group == npi * 2 + 1
        my_e = np.where(first, se0, np.where(second, se1, my_e))
        my_o = np.where(first, so0, np.where(second, so1, my_o))
    out = {}
    for lane in range(32):
        if (lane >> 3) < np0 or (lane >> 3) >= np0 + nps_per_warp:
            continue
        out[2 * lane] = my_e[lane]
        out[2 * lane + 1] = my_o[lane]
    return out


def check_logits_path():
    rng = np.random.default_rng(3)
    checked = 0
    for bm, wpr in ((1, 4), (2, 4), (2, 2), (4, 4), (4, 2), (4, 1), (8, 2), (8, 1), (16, 1)):
        threads = bm * wpr * 32
        K = rng.standard_normal((BN, D))
        smem = store_page(K, threads)
        nps = 4 // wpr
        for r_local in range(bm):
            Q = rng.standard_normal((H, D))
            w = rng.standard_normal(H)
            ref = (np.maximum(Q @ K.T, 0.0) * w[:, None]).sum(axis=0)  # [64 keys]
            got = {}
            for warp_id in range(r_local * wpr, (r_local + 1) * wpr):
                assert warp_id // wpr == r_local
                np0 = (warp_id % wpr) * nps
                part = warp_compute(smem, Q, w, np0, nps)
                assert not set(part) & set(got), "two warps of a row store the same key"
                got.update(part)
            assert sorted(got) == list(range(BN)), (bm, wpr, sorted(got)[:8])
            err = max(abs(got[k] - ref[k]) for k in range(BN)) / np.abs(ref).max()
            assert err < 1e-12, (bm, wpr, err)
            checked += 1
    return checked


# ---------------------------------------------------------------------------------------------------------
# 2. Page loop and launch geometry
# ---------------------------------------------------------------------------------------------------------
def dispatch(num_rows, variant):
    """(BM, WPR, CTAs per SM) as ga100_dsa_decode_logits_v6 picks them (the prefetch flag does not change
    which pages a CTA computes)."""
    if variant in (10, 11):
        return (4, 1, 4) if num_rows <= 4 else ((8, 1, 2) if num_rows <= 8 else (16, 1, 1))
    if variant == 3:
        if num_rows <= 2:
            return (2, 2, 4)
        if num_rows <= 4:
            return (4, 2, 2)
        return (8, 1, 2) if num_rows <= 8 else (16, 1, 1)
    if variant != 2:
        if num_rows == 1:
            return (1, 4, 4)
        if num_rows == 2:
            return (2, 4, 2)
    if num_rows <= 4:
        return (4, 4, 1)
    return (8, 2, 1) if num_rows <= 8 else (16, 1, 1)


def run_logits_launch(ctx, bt, max_model_len, n_tiles_cap, num_pages, skip_ctx, sms, ctas_override, variant):
    """Returns {(row, tile): [physical pages it was computed from]} for one launch."""
    num_rows = len(ctx)
    bm, wpr, cps = dispatch(num_rows, variant)
    threads = bm * wpr * 32
    row_chunks = (num_rows + bm - 1) // bm
    ctas_n = (sms * cps) // max(1, row_chunks)
    if ctas_override > 0:
        ctas_n = ctas_override
    ctas_n = max(1, min(n_tiles_cap, ctas_n))
    done = {}
    for by in range(row_chunks):
        for bx in range(ctas_n):
            # Per-thread early exit (every thread computes the same maximum).
            sh_ctx = []
            for i in range(bm):
                rr = by * bm + i
                c = ctx[rr] if rr < num_rows else 0
                c = min(max(c, 0), max_model_len)
                if c <= skip_ctx:
                    c = 0
                sh_ctx.append(c)
            mx = max(sh_ctx)
            nt = min((mx + BN - 1) // BN, n_tiles_cap)
            if bx >= nt:
                continue
            leader = sh_ctx.index(mx)
            row_base = by * bm
            step = ctas_n
            same = True
            for tid in range(threads):
                t = bx + tid * step
                while t < nt:
                    ref = bt[row_base + leader][t]
                    for i in range(bm):
                        if i != leader and t * BN < sh_ctx[i] and bt[row_base + i][t] != ref:
                            same = False
                    t += threads * step
            clamp = lambda b: min(max(b, 0), num_pages - 1)
            t = bx
            while t < nt:
                if same:
                    page = clamp(bt[row_base + leader][t])
                    for i in range(bm):
                        if t * BN < sh_ctx[i]:  # mine, per warp of row i
                            done.setdefault((row_base + i, t), []).append(page)
                else:
                    sh_blk = [bt[row_base + i][t] if (row_base + i < num_rows and t * BN < sh_ctx[i]) else -1
                              for i in range(bm)]
                    for lead in range(bm):
                        blk = sh_blk[lead]
                        if blk < 0 or blk in sh_blk[:lead]:
                            continue
                        for i in range(bm):
                            if sh_blk[i] == blk:
                                done.setdefault((row_base + i, t), []).append(clamp(blk))
                t += step
    return done


def check_page_loop():
    rng = random.Random(11)
    launches = 0
    max_model_len = 393216
    num_pages = 6144
    table_a = list(range(num_pages))
    rng.shuffle(table_a)
    table_b = list(range(num_pages))
    rng.shuffle(table_b)
    for it in range(1500):
        rows = rng.choice((1, 1, 2, 2, 3, 4, 4, 5, 6, 8, 9, 12, 16, 17, 20))
        variant = rng.choice((0, 0, 0, 1, 2, 3, 10, 11))
        sms = rng.choice((108, 188))
        skip = rng.choice((0, 2048))
        nreq = rng.randint(1, min(3, rows))
        tables = []
        for _ in range(nreq):
            t = list(rng.choice((table_a, table_b)))
            if rng.random() < 0.5:
                split = rng.randint(1, 3000)
                other = rng.choice((table_a, table_b))
                t[split:] = other[split:]
            tables.append(t)
        top = rng.choice((1, 63, 64, 65, 700, 2048, 2049, 5000, 40000, 131072, 393216))
        base = [rng.randint(max(1, top // 3), top) for _ in range(nreq)]
        owner = [rng.randrange(nreq) for _ in range(rows)]
        ctx = [max(0, base[o] - rng.randint(0, 11)) for o in owner]
        bt = [tables[o] for o in owner]
        cap_len = rng.choice((max_model_len, max_model_len, max(64, max(ctx))))
        n_tiles_cap = min((cap_len + BN - 1) // BN, num_pages)
        override = rng.choice((0, 0, 0, 1, 3, 50))
        done = run_logits_launch(ctx, bt, max_model_len, n_tiles_cap, num_pages, skip, sms, override, variant)
        for r in range(rows):
            c = min(ctx[r], max_model_len)
            want_tiles = 0 if c <= skip else min((c + BN - 1) // BN, n_tiles_cap)
            for t in range(want_tiles):
                got = done.get((r, t))
                assert got is not None, ("page never computed", it, r, t, rows, variant)
                assert len(got) == 1, ("page computed more than once", it, r, t, got)
                assert got[0] == bt[r][t], ("wrong physical page", it, r, t)
            extra = [k for k in done if k[0] == r and k[1] >= want_tiles]
            assert not extra, ("computed past the row's context", it, r, extra[:3])
        launches += 1
    return launches


# ---------------------------------------------------------------------------------------------------------
# 3. Top-k (both CTA sizes)
# ---------------------------------------------------------------------------------------------------------
BINS, CAP, MAX_SAMPLES, MIN_STRIDE = 2048, 8192, 8192, 16


def f32_to_ord(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    mask = np.where(u >> 31 == 1, np.uint32(0xFFFFFFFF), np.uint32(0x80000000))
    return u ^ mask


def block_exclusive_scan(T, loc):
    """Elements counted by the threads before each thread (lower warps, then lower lanes)."""
    warps = T // 32
    incl = loc.reshape(warps, 32).cumsum(axis=1)               # warp_inclusive_scan
    wsum = np.full(32, 0xDEAD, dtype=np.int64)                 # stale entries for absent warps
    wsum[:warps] = incl[:, 31]
    w = np.where(np.arange(32) < warps, wsum, 0)               # (lane < T / 32) ? s.wsum[lane] : 0
    winc = w.cumsum()
    before_warp = (winc - w)[np.arange(T) >> 5]                # __shfl_sync(.., winc - w, warp)
    return before_warp + incl.reshape(-1) - loc


def block_select_bin(T, hist, target, preset):
    per = BINS // T
    tid = np.arange(T)
    hi = BINS - 1 - per * tid
    c = np.stack([hist[hi - j] for j in range(per)], axis=1)
    before = block_exclusive_scan(T, c.sum(axis=1))
    sel = list(preset)
    hits = 0
    for j in range(per):
        m = (before < target) & (before + c[:, j] >= target)
        if m.any():
            t = int(np.nonzero(m)[0][0])
            sel = [int(hi[t] - j), int(target - before[t])]
            hits += int(m.sum())
        before = before + c[:, j]
    assert hits <= 1
    return sel[0], sel[1]


def gate(T, row, n, topk):
    if n <= CAP:
        return 0
    stride = max(MIN_STRIDE, (n + MAX_SAMPLES - 1) // MAX_SAMPLES)
    samples = n // stride
    assert samples <= min(MAX_SAMPLES, n // MIN_STRIDE + 1)   # fits topk_gate_sample_bytes(max_len >= n)
    want = topk + (topk >> 1) if stride == MIN_STRIDE else 2 * topk + (topk >> 2)
    target = min(max((want * samples + n - 1) // n, 1), samples)
    o = f32_to_ord(row[np.arange(samples) * stride + (stride >> 1)])
    b1, rem = block_select_bin(T, np.bincount(o >> 21, minlength=BINS), target, (0, target))
    m = (o >> 21) == b1
    b2, _ = block_select_bin(T, np.bincount((o[m] >> 10) & 0x7FF, minlength=BINS), rem, (0, rem))
    return (b1 << 21) | (b2 << 10)


def select(T, keys, idx, n, topk):
    prefix = pmask = 0
    rem = topk
    ties = 0
    for shift, dmask in ((21, 0x7FF), (10, 0x7FF), (0, 0x3FF)):
        m = (keys & pmask) == prefix
        hist = np.bincount((keys[m] >> shift) & dmask, minlength=BINS)
        b, rem = block_select_bin(T, hist, rem, (0, rem))
        ties = hist[b]
        prefix |= b << shift
        pmask |= dmask << shift
    kth = prefix
    cut = 2**31 - 1
    if ties > rem:
        t = keys == kth
        s0, rem2 = block_select_bin(T, np.bincount(BINS - 1 - ((idx[t] >> 9) & 0x7FF), minlength=BINS), rem, (0, rem))
        hi_sel = BINS - 1 - s0
        t2 = t & ((idx >> 9) == hi_sel)
        s1, _ = block_select_bin(T, np.bincount(BINS - 1 - (idx[t2] & 0x1FF), minlength=BINS), rem2, (0, rem2))
        cut = (hi_sel << 9) | (BINS - 1 - s1)
    chosen = idx[(keys > kth) | ((keys == kth) & (idx <= cut))]
    # Emit: bitmap, per-thread word ranges, block prefix popcount, ascending writes.
    words = (n + 31) >> 5
    bm = np.zeros(words, dtype=np.uint32)
    np.bitwise_or.at(bm, chosen >> 5, (np.uint32(1) << (chosen & 31).astype(np.uint32)))
    per = (words + T - 1) // T
    pop = np.array([bin(int(v)).count("1") for v in bm], dtype=np.int64)
    loc = np.zeros(T, dtype=np.int64)
    for tid in range(T):
        loc[tid] = pop[tid * per:min(words, (tid + 1) * per)].sum()
    pos = block_exclusive_scan(T, loc)
    out = np.full(topk, -9, dtype=np.int64)
    for tid in range(T):
        p = int(pos[tid])
        for wd in range(tid * per, min(words, (tid + 1) * per)):
            v = int(bm[wd])
            while v:
                bit = (v & -v).bit_length() - 1
                v &= v - 1
                if p < topk:
                    out[p] = (wd << 5) | bit
                p += 1
    return out


def topk_row(T, row, n, topk, rng):
    if n <= topk:
        return np.concatenate([np.arange(n), -np.ones(topk - n, dtype=np.int64)]), "all"
    keys_all = f32_to_ord(row[:n]).astype(np.int64)
    if n > CAP:
        tau = gate(T, row, n, topk)
        surv = np.nonzero(keys_all >= tau)[0]
        rng.shuffle(surv)  # the compaction appends in a thread-timing order
        if topk <= len(surv) <= CAP:
            return select(T, keys_all[surv], surv, n, topk), "gated"
    return select(T, keys_all, np.arange(n), n, topk), "direct"


def reference(row, n, topk):
    keys = f32_to_ord(row[:n]).astype(np.int64)
    order = np.lexsort((np.arange(n), -keys))  # key descending, index ascending
    return np.sort(order[:topk])


def check_topk():
    rng = np.random.default_rng(1)
    cases = []
    for n in (1, 2047, 2048, 2049, 4096, 8192, 8193, 20000, 65537, 131072, 393216):
        cases.append(("normal", rng.standard_normal(n).astype(np.float32), n))
        cases.append(("quantized", (np.round(rng.standard_normal(n) * 4) / 4).astype(np.float32), n))
        cases.append(("all_equal", np.zeros(n, dtype=np.float32), n))
        cases.append(("ramp_mod", (np.arange(n) % 977).astype(np.float32), n))
        z = np.zeros(n, dtype=np.float32)
        z[::2] = -0.0
        cases.append(("signed_zero", z, n))
        miss = np.zeros(n, dtype=np.float32)
        p = np.arange(0, n, 16)[:3000]
        miss[p] = 5 + rng.random(len(p))
        cases.append(("gate_overflow", miss, n))
        short = (rng.random(n) * 1e-3).astype(np.float32)
        p = np.arange(8, n, 16)[:1000]
        short[p] = 9 + rng.random(len(p))
        cases.append(("gate_short", short, n))
        neg = np.full(n, -np.inf, dtype=np.float32)
        neg[:min(n, 3000)] = rng.standard_normal(min(n, 3000))
        cases.append(("neg_inf_tail", neg, n))
    paths = {}
    for T in (256, 1024):
        for name, row, n in cases:
            got, path = topk_row(T, row, n, 2048, rng)
            want = reference(row, n, 2048) if n > 2048 else got
            assert np.array_equal(got, want), (T, name, n)
            paths[(T, path)] = paths.get((T, path), 0) + 1
    return len(cases), paths


if __name__ == "__main__":
    print("logits data path: rows checked", check_logits_path(), "(9 CTA layouts, every warp split)")
    print("page loop: launches checked", check_page_loop())
    n, paths = check_topk()
    print("top-k:", n, "cases per CTA size;", dict(sorted(paths.items())))
    print("EMU_DECODE_V6 OK")
