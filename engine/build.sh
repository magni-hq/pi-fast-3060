#!/usr/bin/env bash
# Build the SM86 kernels into engine/build/*.so (run on the GPU machine).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
for f in ${@:-igemm decoder attn}; do
  nvcc -O3 -arch=sm_86 -std=c++17 --shared -Xcompiler -fPIC -lineinfo -Xptxas -warn-spills ${NVFLAGS:-} \
    -o build/lib$f.so csrc/$f.cu &
done
wait
