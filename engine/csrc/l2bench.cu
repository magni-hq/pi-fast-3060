// L2 -> SM read throughput vs number of reading blocks (one block per SM), L2-resident working set.
//   nvcc -O3 -arch=sm_86 -o l2bench l2bench.cu && ./l2bench
#include <cstdio>
#include <cuda_runtime.h>

__global__ void rd(const uint4* __restrict__ p, size_t per_block, int reps, bool shared_src, int* out) {
  const uint4* b = p + (shared_src ? 0 : blockIdx.x * per_block);
  uint4 acc = make_uint4(0, 0, 0, 0);
  for (int r = 0; r < reps; r++)
    for (size_t i = threadIdx.x; i < per_block; i += blockDim.x * 4) {
      uint4 v0 = __ldcg(b + i), v1 = __ldcg(b + i + blockDim.x), v2 = __ldcg(b + i + 2 * blockDim.x),
            v3 = __ldcg(b + i + 3 * blockDim.x);
      acc.x ^= v0.x ^ v1.x ^ v2.x ^ v3.x;
      acc.y ^= v0.y ^ v1.y ^ v2.y ^ v3.y;
    }
  if (acc.x == 0x1234567 && acc.y == 3) out[0] = 1;
}

int main() {
  uint4* buf;
  int* out;
  cudaMalloc(&buf, 64 << 20);
  cudaMalloc(&out, 4);
  cudaMemset(buf, 1, 64 << 20);
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  for (int shared = 0; shared < 2; shared++)
    for (int nb : {1, 2, 4, 8, 14, 28}) {
      size_t per = (64 << 10) / 16;  // 64 KB per block
      int reps = 200;
      rd<<<nb, 256>>>(buf, per, 2, shared, out);
      cudaEventRecord(e0);
      rd<<<nb, 256>>>(buf, per, reps, shared, out);
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float ms;
      cudaEventElapsedTime(&ms, e0, e1);
      double gb = (double)nb * per * 16 * reps / 1e9;
      printf("%s src, %2d blocks: %7.1f GB/s total, %6.1f GB/s per SM\n", shared ? "same" : "distinct", nb, gb / ms * 1e3,
             gb / ms * 1e3 / nb);
    }
  return 0;
}
