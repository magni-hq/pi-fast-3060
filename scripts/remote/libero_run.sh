#!/usr/bin/env bash
# LIBERO closed-loop evaluation on the GPU machine: start a policy server, run one client per task in parallel
# (bench/libero_eval.py), archive per-task JSON under /workspace/results/libero/<tag>/, stop the server.
#   bash libero_run.sh <tag> <suite> <server command...>
# e.g. bash libero_run.sh pifast_w4a16 libero_10 /workspace/openpi/.venv/bin/python -m bench.libero_server --w4a16
#      bash libero_run.sh openpi_jax libero_10 /workspace/openpi/.venv/bin/python /workspace/openpi/scripts/serve_policy.py \
#           policy:checkpoint --policy.config pi05_libero --policy.dir /workspace/ckpt/pi05_libero
set -uo pipefail
TAG=$1 SUITE=$2
shift 2
OUT=/workspace/results/libero/$TAG
mkdir -p "$OUT"
cd /workspace/pi-fast-3060
setsid "$@" > "$OUT/server.log" 2>&1 < /dev/null &
SRV=$!
for _ in $(seq 1 360); do  # wait for the port (openpi's JAX server can take minutes to load and compile)
  python3 -c "import socket; socket.create_connection(('127.0.0.1', 8000), 1)" 2>/dev/null && break
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -20 "$OUT/server.log"; exit 1; }
  sleep 5
done
export PYTHONPATH=/workspace/openpi/third_party/libero MUJOCO_GL=egl
CLIENTS=()
for t in ${TASKS:-$(seq 0 9)}; do
  /workspace/libero_venv/bin/python bench/libero_eval.py --suite "$SUITE" --tasks "$t" --trials ${TRIALS:-50} \
    --out "$OUT/t$t.json" > "$OUT/t$t.log" 2>&1 &
  CLIENTS+=($!)
done
wait "${CLIENTS[@]}"
kill -- -$SRV 2>/dev/null; kill $SRV 2>/dev/null; sleep 3
python3 - "$OUT" <<'EOF'
import glob, json, sys
ok = tot = 0
for f in sorted(glob.glob(sys.argv[1] + "/t*.json")):
    r = json.load(open(f)); s = sum(x["success"] for x in r); ok += s; tot += len(r)
    print(f"{f.split('/')[-1]:8s} {s:3d}/{len(r)}  {r[0]['task']}")
print(f"TOTAL {ok}/{tot} = {100 * ok / max(tot, 1):.1f}%")
EOF
echo "RUN_DONE $TAG"
