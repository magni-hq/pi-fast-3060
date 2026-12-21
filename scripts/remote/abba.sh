#!/usr/bin/env bash
# pi-fast-3060 vs openpi PyTorch (torch.compile) interleaved A-B-B-A on an otherwise idle GPU, each
# run the full FlashRT protocol (200 warmup, 1000 timed, host numpy in -> host numpy out). Results -> $R
set -uo pipefail
R=${R:-/workspace/results/abba}; mkdir -p $R
P=/workspace/pi-fast-3060
PY=/workspace/openpi/.venv/bin/python
nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,clocks.max.sm --format=csv > $R/gpu.txt
A() { echo "=== A$1: pi-fast-3060"; cd $P && $PY -m bench.e2e --out $R/pifast3060_$1.json 2>&1 | tail -4; }
B() { echo "=== B$1: openpi torch (compiled)"; cd /workspace/openpi && $PY $P/bench/openpi_baseline.py --config pi05_libero \
      --ckpt /workspace/ckpt/pi05_libero_pytorch --device cuda:0 --warmup 200 --iters 1000 --out $R/openpi_torch_$1.json 2>&1 | tail -3; }
A 1; B 1; B 2; A 2
# fewer-denoise-step modes (a different algorithm from openpi's 10 steps), same protocol, after the A-B-B-A block
for n in ${STEPS:-}; do
  echo "=== pi-fast-3060, $n denoise steps"; cd $P && $PY -m bench.e2e --steps $n --out $R/pifast3060_steps$n.json 2>&1 | tail -4
done
echo ALL_DONE
