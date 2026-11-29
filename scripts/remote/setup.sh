#!/usr/bin/env bash
# Set up a fresh RTX 3060 (SM86) machine: openpi reference (JAX + PyTorch), pi05_libero checkpoint (JAX + converted
# PyTorch), fixture frames, optional LIBERO client. Idempotent; run detached:
#   setsid nohup bash setup.sh > setup.log 2>&1 < /dev/null &
set -euo pipefail
WORK=/workspace
export PATH="$HOME/.local/bin:$PATH" DEBIAN_FRONTEND=noninteractive GIT_LFS_SKIP_SMUDGE=1
cd "$WORK"
step() { echo "=== $(date +%T) $*"; }

step apt
apt-get update -qq
apt-get install -y -qq git git-lfs ninja-build build-essential curl ffmpeg libgl1 libegl1 libglib2.0-0 rsync htop >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

step checkpoint
python3 pi-fast-3060/scripts/remote/fetch_ckpt.py pi05_libero "$WORK/ckpt" &
FETCH=$!
TOK=/root/.cache/openpi/big_vision/paligemma_tokenizer.model
[ -f $TOK ] || { mkdir -p "$(dirname $TOK)" && curl -sSfo $TOK https://storage.googleapis.com/big_vision/paligemma_tokenizer.model; }

step fixtures
# FlashRT's 8 LIBERO fixture frames (the accuracy fixture); source only, no build
[ -d FlashRT ] || git clone -q --depth 1 https://github.com/flashrt-project/FlashRT.git

step openpi
[ -d openpi ] || git clone -q --recurse-submodules https://github.com/Physical-Intelligence/openpi.git
# openpi pins torch 2.7.1+cu126, which has sm_86 kernels: keep it.
(cd openpi && uv sync -q && uv pip install -q -e . \
  && cp -r src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/)

step wait-checkpoint
wait $FETCH
if [ ! -f ckpt/pi05_libero_pytorch/model.safetensors ]; then
  step convert
  (cd openpi && JAX_PLATFORMS=cpu uv run --no-sync examples/convert_jax_model_to_pytorch.py \
     --checkpoint_dir "$WORK/ckpt/pi05_libero" --config_name pi05_libero --output_path "$WORK/ckpt/pi05_libero_pytorch")
fi
cp -r ckpt/pi05_libero/assets ckpt/pi05_libero_pytorch/ 2>/dev/null || true
if [ "${LIBERO:-1}" != 0 ]; then
  step libero
  [ -x libero_venv/bin/python ] || uv venv -q --python 3.8 libero_venv
  uv pip install -q --python libero_venv/bin/python numpy==1.22.4 robosuite==1.4.1 bddl==1.0.1 easydict==1.9 \
    gym==0.25.2 hydra-core==1.2.0 cloudpickle==2.1.0 'imageio[ffmpeg]' opencv-python==4.6.0.66 tqdm tyro PyYaml \
    matplotlib==3.5.3 future==0.18.2
  uv pip install -q --python libero_venv/bin/python torch==1.11.0+cpu \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
  uv pip install -q --python libero_venv/bin/python -e openpi/packages/openpi-client -e openpi/third_party/libero
  R=$WORK/openpi/third_party/libero/libero/libero
  mkdir -p ~/.libero
  printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n' \
    "$R" "$R" "$R" "$R" "$R" > ~/.libero/config.yaml
fi
nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,clocks.max.sm,clocks.max.mem --format=csv
step SETUP_DONE
