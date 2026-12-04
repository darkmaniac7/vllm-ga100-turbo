#!/usr/bin/env python3
"""
Standardized back-to-back stock vs turbo vLLM benchmark + greedy parity harness.
Measures against a running OpenAI-compatible vLLM endpoint:
  1. Warmup (2 requests)
  2. Strict greedy parity on 4 deterministic prompts (SHA-256 + text capture)
  3. B=1 decode (`tg128`, short prompt, 3 runs median + mean) + warm TTFT
  4. B=1 cold prefill `pp512` (unique prefix to defeat prefix cache!) + `pp2048`
  5. B=4 concurrent decode (4 parallel streams x 128 tokens) -> per-req & aggregate tok/s
  6. B=8 concurrent decode (8 parallel streams x 128 tokens) -> per-req & aggregate tok/s
"""
import argparse, concurrent.futures, hashlib, json, statistics, sys, time, urllib.request

PARITY_PROMPTS = [
    "Write one concise sentence about NVIDIA Ampere GPUs.",
    "List the first 10 Fibonacci numbers separated by commas, starting with 0.",
    "Write a 5-line Python function to check if a number is prime.",
    "Explain PCIe peer-to-peer DMA in two clear technical sentences.",
]

FILLER_SENTENCE = (
    "In distributed tensor parallel inference across PCIe GPUs, collective allreduce latency, "
    "NUMA memory locality, HBM bandwidth saturation, and kernel launch overhead govern end-to-end "
    "token generation throughput and prompt prefill scaling across multi-socket servers. "
)

def make_prompt(target_tokens: int, salt: int) -> str:
    # ~34 tokens per repeat; unique salt defeats any prefix caching!
    reps = max(1, target_tokens // 34)
    return f"[RUN-SALT-{salt}-{time.time_ns()}] " + (FILLER_SENTENCE * reps) + "\nSummarize the key hardware bottlenecks in one short sentence."

def stream_chat(base_url: str, model: str, prompt: str, max_tokens: int, temp: float = 0.0, timeout: int = 180):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    t_first = None
    chunks = []
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            d = line[6:]
            if d == "[DONE]":
                break
            j = json.loads(d)
            if j.get("usage"):
                usage = j["usage"]
            choices = j.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c:
                    if t_first is None:
                        t_first = time.monotonic()
                    chunks.append(c)
    t1 = time.monotonic()
    ptok = (usage or {}).get("prompt_tokens", 0)
    ctok = (usage or {}).get("completion_tokens", len(chunks))
    ttft_s = (t_first - t0) if t_first is not None else (t1 - t0)
    gen_s = max((t1 - t_first) if t_first is not None else (t1 - t0), 1e-6)
    dec_tps = max(ctok - 1, 1) / gen_s if ctok > 1 else (ctok / gen_s)
    prefill_tps = ptok / max(ttft_s, 1e-6) if ptok > 0 else 0.0
    text = "".join(chunks)
    return {
        "ptok": ptok,
        "ctok": ctok,
        "ttft_ms": ttft_s * 1000.0,
        "gen_s": gen_s,
        "total_s": t1 - t0,
        "dec_tps": dec_tps,
        "prefill_tps": prefill_tps,
        "text": text,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
    }

def run_concurrent(base_url: str, model: str, n_users: int, max_tokens: int, salt_base: int):
    prompts = [f"[CONC-{salt_base}-{i}] Explain how GPU tensor cores accelerate matrix multiplication in clear detail." for i in range(n_users)]
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_users) as ex:
        futs = [ex.submit(stream_chat, base_url, model, p, max_tokens, 0.0) for p in prompts]
        res = [f.result() for f in futs]
    wall_s = max(time.monotonic() - t0, 1e-6)
    tot_ctok = sum(r["ctok"] for r in res)
    avg_user_tps = statistics.mean(r["dec_tps"] for r in res)
    avg_ttft_ms = statistics.mean(r["ttft_ms"] for r in res)
    return {
        "n_users": n_users,
        "tot_ctok": tot_ctok,
        "wall_s": wall_s,
        "agg_e2e_tps": tot_ctok / wall_s,
        "sum_dec_tps": sum(r["dec_tps"] for r in res),
        "avg_user_tps": avg_user_tps,
        "avg_ttft_ms": avg_ttft_ms,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Warmup
    for i in range(2):
        stream_chat(args.url, args.model, f"Warmup {i}: say hello.", 16, 0.0)

    # 1. Greedy parity
    parity = []
    for idx, p in enumerate(PARITY_PROMPTS):
        r = stream_chat(args.url, args.model, p, 64, 0.0)
        parity.append({"idx": idx, "sha256": r["sha256"], "ctok": r["ctok"], "text": r["text"]})

    # 2. B=1 decode tg128 (3 runs)
    b1_runs = []
    for k in range(3):
        r = stream_chat(args.url, args.model, f"[B1-{k}-{time.time_ns()}] Write a detailed technical explanation of HBM2e memory architecture, channels, and bandwidth scaling.", 128, 0.0)
        b1_runs.append(r)

    # 3. Cold prefill pp512 (2 runs) and pp2048 (2 runs)
    pp512_runs = [stream_chat(args.url, args.model, make_prompt(512, 100 + k), 8, 0.0) for k in range(2)]
    pp2048_runs = [stream_chat(args.url, args.model, make_prompt(2048, 200 + k), 8, 0.0) for k in range(2)]

    # 4. Concurrent B=4 and B=8
    b4 = run_concurrent(args.url, args.model, 4, 128, 300)
    b8 = run_concurrent(args.url, args.model, 8, 128, 400)

    summary = {
        "label": args.label,
        "model": args.model,
        "b1_dec_tps_med": statistics.median(r["dec_tps"] for r in b1_runs),
        "b1_dec_tps_all": [round(r["dec_tps"], 2) for r in b1_runs],
        "b1_ttft_ms_med": statistics.median(r["ttft_ms"] for r in b1_runs),
        "pp512_tps_med": statistics.median(r["prefill_tps"] for r in pp512_runs),
        "pp512_ptok": pp512_runs[0]["ptok"],
        "pp512_ttft_ms_med": statistics.median(r["ttft_ms"] for r in pp512_runs),
        "pp2048_tps_med": statistics.median(r["prefill_tps"] for r in pp2048_runs),
        "pp2048_ptok": pp2048_runs[0]["ptok"],
        "pp2048_ttft_ms_med": statistics.median(r["ttft_ms"] for r in pp2048_runs),
        "b4": b4,
        "b8": b8,
        "parity_hashes": [p["sha256"] for p in parity],
        "parity": parity,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"RESULT {args.label:32s} | "
        f"B1_dec={summary['b1_dec_tps_med']:6.1f} tok/s (ttft={summary['b1_ttft_ms_med']:5.1f}ms) | "
        f"pp{summary['pp512_ptok']}={summary['pp512_tps_med']:7.1f} | "
        f"pp{summary['pp2048_ptok']}={summary['pp2048_tps_med']:7.1f} | "
        f"B4_agg={b4['agg_e2e_tps']:6.1f} (user={b4['avg_user_tps']:5.1f}) | "
        f"B8_agg={b8['agg_e2e_tps']:6.1f} (user={b8['avg_user_tps']:5.1f}) | "
        f"sha={','.join(summary['parity_hashes'])}"
    )

if __name__ == "__main__":
    main()
