// SM86 microbenchmarks that set the roofline: DRAM read bandwidth, L2 working-set knee, mma.sync peaks.
//   nvcc -O3 -arch=sm_86 -o microbench microbench.cu && ./microbench
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

__global__ void read_kernel(const int4* __restrict__ p, size_t n, size_t mask, int reps, int* out) {
  int4 acc = make_int4(0, 0, 0, 0);
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (int r = 0; r < reps; r++)
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += stride) {
      int4 v = __ldcg(p + (i & mask));
      acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
  if (acc.x == 0x12345 && acc.y == 7) out[0] = acc.z + acc.w;
}

template <int KIND>
__global__ void mma_kernel(int iters, float* out) {
  // KIND 0: f16 -> f32, 1: f16 -> f16, 2: s8 -> s32, 3: s4 -> s32. 8 independent accumulators per warp.
  uint32_t a0 = threadIdx.x, a1 = a0 * 3, a2 = a0 * 5, a3 = a0 * 7, b0 = a0 * 11, b1 = a0 * 13;
  float f[8][4] = {};
  uint32_t h[8][2] = {};
  int s[8][4] = {};
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      if (KIND == 0)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(f[j][0]), "+f"(f[j][1]), "+f"(f[j][2]), "+f"(f[j][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      else if (KIND == 1)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                     : "+r"(h[j][0]), "+r"(h[j][1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      else if (KIND == 2)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(s[j][0]), "+r"(s[j][1]), "+r"(s[j][2]), "+r"(s[j][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      else
        asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(s[j][0]), "+r"(s[j][1]), "+r"(s[j][2]), "+r"(s[j][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
  }
  float t = 0;
  for (int j = 0; j < 8; j++) t += f[j][0] + h[j][0] + s[j][0];
  if (t == 123.f) out[0] = t;
}

int main() {
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  printf("%s: %d SMs, L2 %d KB, smem/block optin %zu KB, smem/SM %zu KB, mem bus %d bit, clock %d MHz\n", p.name,
         p.multiProcessorCount, p.l2CacheSize / 1024, p.sharedMemPerBlockOptin / 1024, p.sharedMemPerMultiprocessor / 1024,
         p.memoryBusWidth, p.clockRate / 1000);
  size_t bytes = 1ull << 30;
  int4* buf;
  int* out;
  CK(cudaMalloc(&buf, bytes));
  CK(cudaMalloc(&out, 4));
  CK(cudaMemset(buf, 1, bytes));
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  int sms = p.multiProcessorCount;
  // DRAM: 1 GB streamed
  for (int bpsm : {4, 8, 16}) {
    size_t n = bytes / 16;
    read_kernel<<<sms * bpsm, 256>>>(buf, n, n - 1, 1, out);
    cudaEventRecord(e0);
    for (int i = 0; i < 5; i++) read_kernel<<<sms * bpsm, 256>>>(buf, n, n - 1, 1, out);
    cudaEventRecord(e1);
    CK(cudaEventSynchronize(e1));
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("DRAM read %d blocks/SM: %.1f GB/s\n", bpsm, 5.0 * bytes / ms / 1e6);
  }
  // L2 knee: repeatedly read a working set of W bytes
  for (size_t w : {256u << 10, 512u << 10, 1u << 20, 1536u << 10, 2u << 20, 3u << 20, 4u << 20, 8u << 20, 32u << 20}) {
    size_t n = w / 16, total = 256ull << 20;  // 256 MB of reads
    int reps = (int)(total / w);
    read_kernel<<<sms * 8, 256>>>(buf, n, n - 1, 2, out);
    cudaEventRecord(e0);
    read_kernel<<<sms * 8, 256>>>(buf, n, n - 1, reps, out);
    cudaEventRecord(e1);
    CK(cudaEventSynchronize(e1));
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("working set %6zu KB: %.1f GB/s\n", w >> 10, (double)reps * w / ms / 1e6);
  }
  const char* names[4] = {"f16->f32 m16n8k16", "f16->f16 m16n8k16", "s8->s32 m16n8k32", "s4->s32 m16n8k64"};
  double macs_per[4] = {16 * 8 * 16, 16 * 8 * 16, 16 * 8 * 32, 16 * 8 * 64};
  for (int k = 0; k < 4; k++) {
    int iters = 4096, blocks = sms * 4, threads = 256;
    auto run = [&]() {
      if (k == 0) mma_kernel<0><<<blocks, threads>>>(iters, (float*)out);
      if (k == 1) mma_kernel<1><<<blocks, threads>>>(iters, (float*)out);
      if (k == 2) mma_kernel<2><<<blocks, threads>>>(iters, (float*)out);
      if (k == 3) mma_kernel<3><<<blocks, threads>>>(iters, (float*)out);
    };
    run();
    cudaEventRecord(e0);
    run();
    cudaEventRecord(e1);
    CK(cudaEventSynchronize(e1));
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    double ops = 2.0 * macs_per[k] * 8 * iters * (blocks * threads / 32);
    printf("mma %-20s %.1f TOPS\n", names[k], ops / ms / 1e9);
  }
  int clk;
  cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
  return 0;
}
