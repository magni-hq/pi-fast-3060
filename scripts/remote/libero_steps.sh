#!/usr/bin/env bash
# LIBERO-10 for fewer-denoise-step modes, one full run (500 episodes, seed 7) per setting, sequentially.
#   STEPS="5 4 3" bash libero_steps.sh
set -uo pipefail
cd /workspace/pi-fast-3060
for n in ${STEPS:-5 4 3}; do
  bash scripts/remote/libero_run.sh pifast3060_v5_steps$n libero_10 /workspace/openpi/.venv/bin/python -m bench.libero_server --steps $n
done
echo STEPS_DONE
