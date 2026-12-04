#!/usr/bin/env bash
# Profile B=1 decode on a single GA100 GPU using vLLM's built-in torch profiler endpoints.
# Usage: MODEL=/path/to/model SITE=/path/to/built/site [GPU=0] [PORT=8093] [EXTRA="-e ..."] bash tools/run_profile.sh
set -e
GPU="${GPU:-0}"
PORT="${PORT:-8093}"
EXTRA="${EXTRA:-}"
IMG="${IMG:-vllm/vllm-openai:latest}"
MODEL="${MODEL:?Set MODEL=/path/to/model}"
SITE="${SITE:?Set SITE=/path/to/site (directory containing vllm_ga100_turbo)}"
CACHE="${CACHE:-/tmp/vllm_prof_cache}"
PROF="${PROF:-/tmp/vllm_prof_${TAG:-turbo}}"
rm -rf "$PROF"
mkdir -p "$PROF" "$CACHE"
docker rm -f vprof >/dev/null 2>&1 || true
docker run -d --name vprof --gpus "\"device=$GPU\"" --ipc=host --network=host \
    -v "$MODEL":/model:ro \
    -v "$SITE":/opt/turbo_site:ro \
    -v "$CACHE":/root/.cache \
    -v "$PROF":/prof \
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e PYTHONPATH=/opt/turbo_site \
    -e VLLM_TORCH_PROFILER_DIR=/prof $EXTRA \
    "$IMG" --model /model --served-model-name bench-model --dtype bfloat16 \
    --quantization gptq_marlin --host 127.0.0.1 --port "$PORT" --max-model-len 8192 \
    --gpu-memory-utilization 0.85 --no-enable-prefix-caching \
    --profiler-config '{"profiler":"torch","torch_profiler_dir":"/prof"}' >/dev/null
for i in $(seq 1 240); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 2; done
req() { curl -s "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"bench-model\",\"prompt\":\"Explain how PCIe peer-to-peer DMA works in detail.\",\"max_tokens\":$1,\"temperature\":0,\"ignore_eos\":true}" >/dev/null; }
req 32; req 32
curl -s -X POST "http://127.0.0.1:$PORT/start_profile" >/dev/null
req 128
curl -s -X POST "http://127.0.0.1:$PORT/stop_profile" >/dev/null
sleep 15
docker logs vprof 2>&1 | grep -iE "profil" | tail -n 3
docker rm -f vprof >/dev/null 2>&1 || true
python3 - "$PROF" <<'PY'
import sys, glob, gzip, json, collections
files = sorted(glob.glob(sys.argv[1] + "/**/*.json*", recursive=True))
print("trace files:", len(files))
agg = collections.defaultdict(lambda: [0.0, 0])
for f in files:
    op = gzip.open if f.endswith(".gz") else open
    try:
        ev = json.load(op(f, "rt"))["traceEvents"]
    except Exception as e:
        print("skip", f, e); continue
    for e in ev:
        if e.get("cat") == "kernel" and e.get("ph") == "X":
            a = agg[e["name"][:90]]; a[0] += e["dur"]; a[1] += 1
tot = sum(v[0] for v in agg.values())
print(f"total kernel time {tot/1000:.1f} ms; per decode token ~{tot/1000/128:.3f} ms")
for k, (d, n) in sorted(agg.items(), key=lambda x: -x[1][0])[:28]:
    print(f"{d/tot*100:5.1f}%  {d/128:8.1f} us/tok  calls/tok={n/128:6.1f}  {k}")
PY
