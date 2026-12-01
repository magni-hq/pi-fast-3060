#!/usr/bin/env bash
# Rebuild and validate everything: kernel tests, decoder/prefix accuracy and profiles, e2e benchmark.
#   bash scripts/remote/validate.sh <tag>      -> /workspace/results/e2e/<tag>.json
set -uo pipefail
TAG=${1:-dev}
PY=/workspace/openpi/.venv/bin/python
cd /workspace/pi-fast-3060
bash engine/build.sh 2>&1 | grep -i "error" && exit 1
echo "== igemm (int8)"; $PY -m engine.test_igemm 2>&1 | grep -E "^f16|^epi|^norm"
echo "== igemm (int4)"; $PY -m engine.test_igemm4 2>&1 | grep -v "vs fp32"
echo "== decoder"; $PY -m engine.test_decoder --frames 0 1 2>&1 | grep -E "kernel|replay"
echo "== decoder profile"; $PY -m engine.prof_decoder 2>&1 | grep -v Warn | tail -24
echo "== prefix"; $PY -m engine.test_prefix --frames 0 2>&1 | tail -5
echo "== prefix kernels"; $PY -m engine.prof_prefix 2>&1 | grep -v Warn | head -18
echo "== e2e"; $PY -m bench.e2e --out /workspace/results/e2e/$TAG.json 2>&1 | grep -v Warning | tail -5
