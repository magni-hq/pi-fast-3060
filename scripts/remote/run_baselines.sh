#!/usr/bin/env bash
# openpi baselines on the 3060 8 GB, sequential on an otherwise idle GPU. Results -> /workspace/results/baselines/
set -uo pipefail
R=/workspace/results/baselines; mkdir -p $R
OBS=/workspace/FlashRT/examples/thor/assets/pi05_libero.npz
P=/workspace/pi-fast-3060
nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,clocks.max.sm --format=csv > $R/gpu.txt
lscpu | grep "Model name" >> $R/gpu.txt
cd /workspace/openpi
peak() { nvidia-smi --query-gpu=memory.used --format=csv,noheader -lms 200 > $R/$1.vram & echo $!; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_FRAC:-0.95}
echo "=== reference dump (openpi JAX, fixed noise)"
M=$(peak ref_jax); .venv/bin/python $P/bench/reference_dump.py --ckpt /workspace/ckpt/pi05_libero --obs $OBS \
  --out $R/ref_jax.npz 2>&1 | grep -v "slow_operation_alarm\|Trying algorithm\|took" | tail -4; kill $M
echo "=== openpi jax latency"
M=$(peak openpi_jax); .venv/bin/python $P/bench/openpi_baseline.py --config pi05_libero --ckpt /workspace/ckpt/pi05_libero \
  --warmup ${WARM:-200} --iters ${ITERS:-1000} --out $R/openpi_jax.json 2>&1 | grep -v "slow_operation_alarm\|Trying algorithm\|took" | tail -4; kill $M
echo "=== openpi torch (compiled) latency"
M=$(peak openpi_torch); .venv/bin/python $P/bench/openpi_baseline.py --config pi05_libero --ckpt /workspace/ckpt/pi05_libero_pytorch \
  --device cuda:0 --warmup ${WARM:-200} --iters ${ITERS:-1000} --out $R/openpi_torch.json 2>&1 | tail -4; kill $M
echo "=== reference dump (openpi torch eager)"
.venv/bin/python $P/bench/reference_dump.py --ckpt /workspace/ckpt/pi05_libero_pytorch --eager --obs $OBS \
  --out $R/ref_torch.npz 2>&1 | tail -2
.venv/bin/python $P/bench/compare_actions.py $R/ref_jax.npz $R/ref_torch.npz
for f in $R/*.vram; do echo "$f peak $(sort -n $f | tail -1) MiB"; done
echo ALL_DONE
