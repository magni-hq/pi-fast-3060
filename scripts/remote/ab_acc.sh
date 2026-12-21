#!/usr/bin/env bash
# Prefix time + accuracy protocol v2 for env-flag configurations: CONFIGS="A=ENV1=1,ENV2=0 B=..." bash ab_acc.sh
cd /workspace/pi-fast-3060
for c in $CONFIGS; do
  name=${c%%=*}; envs=${c#*=}; envs=${envs//,/ }
  echo "== $name ($envs)"
  env $envs /workspace/openpi/.venv/bin/python -m engine.test_prefix 2>&1 | grep "prefix  "
  env $envs bash scripts/remote/accuracy.sh "$@"
done
echo AB_DONE
