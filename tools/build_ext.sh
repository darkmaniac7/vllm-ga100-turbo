#!/usr/bin/env bash
# Builds _C_ga100_turbo for both container ABIs (vLLM 0.34 Py3.14 and vLLM 0.32 Py3.12).
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd)
OBJS="/repo/build/ga100_marlin_moe_decode.o /repo/build/ga100_bf16_gemv.o /repo/build/ga100_q8_gemv.o /repo/build/ga100_v4_decode.o /repo/build/ga100_p2p_ring_ar.o /repo/build/ga100_dsa_indexer.o /repo/build/ga100_dsa_prefill_mqa.o /repo/build/ga100_dsa_decode_v6.o"
build() {
  local img="$1" std="$2"
  docker run --rm -v "$REPO:/repo" --entrypoint bash "$img" -c "
set -e
PY=python3; [ -x /opt/venv/bin/python ] && PY=/opt/venv/bin/python
PYINC=\$(\$PY -c 'import sysconfig; print(sysconfig.get_path(\"include\"))')
TDIR=\$(\$PY -c 'import torch, os; print(os.path.dirname(torch.__file__))')
EXT=\$(\$PY -c 'import sysconfig; print(sysconfig.get_config_var(\"EXT_SUFFIX\"))')
g++ -O3 -std=$std -w -shared -fPIC -DTORCH_EXTENSION_NAME=_C_ga100_turbo -DTORCH_API_INCLUDE_EXTENSION_H \
  -I\$PYINC -I\$TDIR/include -I\$TDIR/include/torch/csrc/api/include -I/usr/local/cuda/include \
  /repo/csrc/ga100_turbo_ops.cpp $OBJS \
  -L\$TDIR/lib -L/repo/build -L/usr/local/cuda/lib64 \
  -Wl,-rpath,\\\$ORIGIN -lga100_turbo_rt -ltorch -ltorch_cpu -ltorch_cuda -ltorch_python -lc10 -lc10_cuda -lcudart \
  -o /repo/build/site/vllm_ga100_turbo/_C_ga100_turbo\$EXT
echo built \$EXT"
}
build vllm/vllm-openai:nightly-647a76866b4559a74e27d1c6b55fbffe85c07ce4 c++20
build ghcr.io/morrowmake/vllm-cmp170hx:engine-819146023f c++17
