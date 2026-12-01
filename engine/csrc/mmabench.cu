// What limits the W4A4 GEMM mainloop on SM86? s4 IMMA throughput at 12 warps/SM for the patterns the kernel uses.
//   nvcc -O3 -arch=sm_86 -o mmabench mmabench.cu && ./mmabench
// Each warp does ITERS k-steps of a 64x32 warp tile (4 m16 x 4 n8 = 16 m16n8k64 IMMA per k-step).
//   0 acc     : accumulate in s32 (C = D), no fold                      (upper bound)
//   1 fold    : fresh C = 0x4B400000 per IMMA, fold right after it (FADD + FFMA per element)  (the kernel)
//   2 batched : 16 fresh-C IMMA into separate registers, then fold all 16
//   3 fold+ldsm: as 1, with A/B fragments loaded by ldmatrix from shared memory every k-step
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>

constexpr int MAGIC_I = 0x4B400000;
constexpr float MAGIC = 12582912.f;

__device__ __forceinline__ void imma(int* d, const uint32_t* a, const uint32_t* b, int c0, int c1, int c2, int c3) {
  asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

template <int MODE>
__global__ void __launch_bounds__(384, 1) bench(int iters, float* out) {
  __shared__ __align__(16) uint8_t sm[48 * 1024];
  const int lane = threadIdx.x & 31;
  uint32_t a[4][4], b[4][2];
  for (int i = 0; i < 4; i++)
    for (int e = 0; e < 4; e++) a[i][e] = lane * 0x01010101u * (i + e + 1);
  for (int j = 0; j < 4; j++) b[j][0] = lane * 0x03030303u * (j + 1), b[j][1] = lane * 0x05050505u * (j + 1);
  for (int i = threadIdx.x; i < 48 * 1024 / 4; i += blockDim.x) reinterpret_cast<uint32_t*>(sm)[i] = i * 2654435761u;
  __syncthreads();
  float accf[4][4][4] = {};
  int acci[4][4][4] = {};
  const float s = 1.0001f;
  // rows of 128 B, 16-byte chunk XOR-swizzled by (row & 7) as in the GEMM: conflict-free ldmatrix
  const int row = lane & 15, ch = lane >> 4;
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm) + (threadIdx.x >> 5) * 4096 + row * 128;
  for (int it = 0; it < iters; it++) {
    if (MODE == 3) {
      const uint32_t sw = (uint32_t)((((it & 3) * 2 + ch) ^ (row & 7)) << 4);
      for (int i = 0; i < 4; i++) ldsm_x4(base + (i & 1) * 2048 + sw, a[i]);
      uint32_t t[4];
      ldsm_x4(base + 1024 * 0 + sw, t);
      b[0][0] = t[0]; b[0][1] = t[1]; b[1][0] = t[2]; b[1][1] = t[3];
      ldsm_x4(base + 2048 + sw, t);
      b[2][0] = t[0]; b[2][1] = t[1]; b[3][0] = t[2]; b[3][1] = t[3];
    }
    if (MODE == 0) {
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
          int* c = acci[i][j];
          imma(c, a[i], b[j], c[0], c[1], c[2], c[3]);
        }
    } else if (MODE == 1 || MODE == 3) {
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
          int d[4];
          imma(d, a[i], b[j], MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
#pragma unroll
          for (int e = 0; e < 4; e++) accf[i][j][e] = fmaf(__int_as_float(d[e]) - MAGIC, s, accf[i][j][e]);
        }
    } else {
      int d[4][4][4];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) imma(d[i][j], a[i], b[j], MAGIC_I, MAGIC_I, MAGIC_I, MAGIC_I);
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int e = 0; e < 4; e++) accf[i][j][e] = fmaf(__int_as_float(d[i][j][e]) - MAGIC, s, accf[i][j][e]);
    }
  }
  float t = 0.f;
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      for (int e = 0; e < 4; e++) t += accf[i][j][e] + acci[i][j][e];
  if (t == 1.2345f) out[0] = t;
}

int main() {
  float* out;
  cudaMalloc(&out, 4);
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  const char* names[4] = {"acc (no fold)", "fresh C + fold per IMMA", "16 IMMA then 16 folds", "fold + ldmatrix feed"};
  for (int m = 0; m < 4; m++)
    for (int warps : {8, 12}) {
      int iters = 4096, blocks = 28;
      auto run = [&]() {
        if (m == 0) bench<0><<<blocks, warps * 32>>>(iters, out);
        if (m == 1) bench<1><<<blocks, warps * 32>>>(iters, out);
        if (m == 2) bench<2><<<blocks, warps * 32>>>(iters, out);
        if (m == 3) bench<3><<<blocks, warps * 32>>>(iters, out);
      };
      run();
      cudaEventRecord(e0);
      run();
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float ms;
      cudaEventElapsedTime(&ms, e0, e1);
      double ops = 2.0 * 16 * 64 * 8 * 16 * (double)iters * warps * blocks;
      printf("%-26s %2d warps/SM: %6.1f TOPS\n", names[m], warps, ops / ms / 1e9);
    }
  return 0;
}
