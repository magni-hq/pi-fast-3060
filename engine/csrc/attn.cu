// Prefix attention kernels for SM86 (f16 mma.sync, f32 accumulate, FA2-style online softmax in registers).
//  * SigLIP: 2 views x 16 heads x 256 tokens, head_dim 72 (padded to 80), bidirectional, no mask.
//  * Gemma-2B prefix: MQA, 8 query heads share one K/V head of dim 256; keys [0, n_keys) bidirectional.
//  * RoPE for the Gemma prefix: q (scaled by 1/16 = 1/sqrt(256)), K and V into the decoder's K/V cache.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm_x2(uint32_t a, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid = true) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void mma16816_h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}

// ---------------------------------------------------------------------------------------------- SigLIP
// qkv: f16 [rows, 3456] (q | k | v, 16 heads x 72 each, bias added). out: f16 [rows, 1152].
// block: (q half of 128 rows, head, view); 8 warps x 16 query rows; all 256 keys of the view in smem.
constexpr int VHD = 72, VSTR = 88;  // smem row stride in halves (176 B: conflict-free ldmatrix)
constexpr int SIG_SMEM = 2 * 256 * VSTR * 2;

__global__ void __launch_bounds__(256) siglip_attn_kernel(const __half* __restrict__ qkv, __half* __restrict__ out) {
  extern __shared__ __align__(16) uint8_t smem[];
  __half* Ks = reinterpret_cast<__half*>(smem);
  __half* Vs = Ks + 256 * VSTR;
  const int half = blockIdx.x, head = blockIdx.y, view = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
  const size_t LD = 3456;
  const __half* base = qkv + (size_t)view * 256 * LD;
  for (int c = tid; c < 256 * 11; c += 256) {  // 11 chunks of 16 B per row (9 data + 2 zero-filled)
    int r = c / 11, ch = c % 11;
    bool ok = ch < 9;
    cp_async16(smem_u32(Ks + r * VSTR + ch * 8), base + r * LD + 1152 + head * VHD + (ok ? ch * 8 : 0), ok);
    cp_async16(smem_u32(Vs + r * VSTR + ch * 8), base + r * LD + 2304 + head * VHD + (ok ? ch * 8 : 0), ok);
  }
  cp_commit();
  // Q fragments straight from global, pre-scaled by 1/sqrt(72)
  const int q0 = half * 128 + warp * 16;
  const float qs = 0.11785113019775793f;
  uint32_t qa[5][4];
#pragma unroll
  for (int kk = 0; kk < 5; kk++)
#pragma unroll
    for (int e = 0; e < 4; e++) {
      int r = q0 + gid + (e & 1) * 8, d = kk * 16 + tig * 2 + (e >> 1) * 8;
      float2 f = d < VHD ? __half22float2(*reinterpret_cast<const __half2*>(base + r * LD + head * VHD + d)) : make_float2(0.f, 0.f);
      qa[kk][e] = pack_h2(f.x * qs, f.y * qs);
    }
  cp_wait<0>();
  __syncthreads();
  float o[10][4];
#pragma unroll
  for (int j = 0; j < 10; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[j][e] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  for (int kb = 0; kb < 256; kb += 64) {
    float s[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++) {  // f16-accumulated Q K^T (q pre-scaled by 1/sqrt(72)): 2x the f32-acc mma rate
      uint32_t sh[2] = {0u, 0u};
      const __half* kr = Ks + (kb + j * 8 + (lane & 7)) * VSTR;
#pragma unroll
      for (int kk = 0; kk < 4; kk += 2) {  // dims 0..63 via x4 (two k16 steps)
        uint32_t b[4];
        ldsm_x4(smem_u32(kr + kk * 16 + (lane >> 3) * 8), b[0], b[1], b[2], b[3]);
        mma16816_h(sh, qa[kk], b[0], b[1]);
        mma16816_h(sh, qa[kk + 1], b[2], b[3]);
      }
      uint32_t b0, b1;  // dims 64..79
      ldsm_x2(smem_u32(kr + 64 + ((lane >> 3) & 1) * 8), b0, b1);
      mma16816_h(sh, qa[4], b0, b1);
      float2 lo = __half22float2(*reinterpret_cast<__half2*>(&sh[0]));
      float2 hi = __half22float2(*reinterpret_cast<__half2*>(&sh[1]));
      s[j][0] = lo.x; s[j][1] = lo.y; s[j][2] = hi.x; s[j][3] = hi.y;
    }
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
      mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    float a0 = __expf(m0 - mx0), a1 = __expf(m1 - mx1);
    m0 = mx0;
    m1 = mx1;
    float r0 = 0.f, r1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      s[j][0] = __expf(s[j][0] - m0); s[j][1] = __expf(s[j][1] - m0);
      s[j][2] = __expf(s[j][2] - m1); s[j][3] = __expf(s[j][3] - m1);
      r0 += s[j][0] + s[j][1];
      r1 += s[j][2] + s[j][3];
    }
    l0 = l0 * a0 + r0;
    l1 = l1 * a1 + r1;
#pragma unroll
    for (int j = 0; j < 10; j++) {
      o[j][0] *= a0; o[j][1] *= a0; o[j][2] *= a1; o[j][3] *= a1;
    }
#ifdef SIG_PVF32
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {  // 64 keys = 4 k16 steps; P from the S accumulators
      uint32_t pa[4] = {pack_h2(s[2 * kk][0], s[2 * kk][1]), pack_h2(s[2 * kk][2], s[2 * kk][3]),
                        pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
      int key = kb + kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int j = 0; j < 10; j += 2) {
        uint32_t b[4];
        ldsm_x4_t(smem_u32(Vs + key * VSTR + j * 8 + (lane >> 4) * 8), b[0], b[1], b[2], b[3]);
        mma16816(o[j], pa, b[0], b[1]);
        mma16816(o[j + 1], pa, b[2], b[3]);
      }
    }
#else
    // P V over this chunk's 64 keys accumulated in f16 (2x tensor rate), then added to the f32 output
    uint32_t pa[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      pa[kk][0] = pack_h2(s[2 * kk][0], s[2 * kk][1]);
      pa[kk][1] = pack_h2(s[2 * kk][2], s[2 * kk][3]);
      pa[kk][2] = pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pa[kk][3] = pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
    }
#pragma unroll
    for (int j = 0; j < 10; j += 2) {
      uint32_t h0[2] = {0u, 0u}, h1[2] = {0u, 0u};
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        const int key = kb + kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        uint32_t b[4];
        ldsm_x4_t(smem_u32(Vs + key * VSTR + j * 8 + (lane >> 4) * 8), b[0], b[1], b[2], b[3]);
        mma16816_h(h0, pa[kk], b[0], b[1]);
        mma16816_h(h1, pa[kk], b[2], b[3]);
      }
      const float2 a0 = __half22float2(*reinterpret_cast<__half2*>(&h0[0])), a1 = __half22float2(*reinterpret_cast<__half2*>(&h0[1]));
      const float2 b0 = __half22float2(*reinterpret_cast<__half2*>(&h1[0])), b1 = __half22float2(*reinterpret_cast<__half2*>(&h1[1]));
      o[j][0] += a0.x; o[j][1] += a0.y; o[j][2] += a1.x; o[j][3] += a1.y;
      o[j + 1][0] += b0.x; o[j + 1][1] += b0.y; o[j + 1][2] += b1.x; o[j + 1][3] += b1.y;
    }
#endif
  }
  l0 += __shfl_xor_sync(0xffffffff, l0, 1);
  l0 += __shfl_xor_sync(0xffffffff, l0, 2);
  l1 += __shfl_xor_sync(0xffffffff, l1, 1);
  l1 += __shfl_xor_sync(0xffffffff, l1, 2);
  float i0 = 1.f / l0, i1 = 1.f / l1;
  __half* ob = out + ((size_t)view * 256 + q0) * 1152 + head * VHD;
#pragma unroll
  for (int j = 0; j < 9; j++) {
    int d = j * 8 + tig * 2;
    *reinterpret_cast<__half2*>(ob + gid * 1152 + d) = __floats2half2_rn(o[j][0] * i0, o[j][1] * i0);
    *reinterpret_cast<__half2*>(ob + (gid + 8) * 1152 + d) = __floats2half2_rn(o[j][2] * i1, o[j][3] * i1);
  }
}

// ---------------------------------------------------------------------------------------------- Gemma MQA
// q: f16 [rows, 2048] (roped, x 1/16). k, v: f16 [>= n_keys, 256]. out: f16 [rows, 2048].
// block: 16 query tokens x 8 heads (warp = head); Q in smem per warp; K/V streamed in 32-key chunks.
constexpr int GSTR = 264;  // halves per smem row (528 B)
constexpr int GKC = 16;
constexpr int GEM_SMEM = (8 * 16 + 2 * GKC) * GSTR * 2;

__global__ void __launch_bounds__(256, 1) gemma_attn_kernel(const __half* __restrict__ q, const __half* __restrict__ k,
                                                         const __half* __restrict__ v, __half* __restrict__ out, int n_keys) {
  extern __shared__ __align__(16) uint8_t smem[];
  __half* Qs = reinterpret_cast<__half*>(smem);  // [8 heads][16][GSTR]
  __half* Ks = Qs + 8 * 16 * GSTR;
  __half* Vs = Ks + GKC * GSTR;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
  const int t0 = blockIdx.x * 16;
  for (int c = tid; c < 8 * 16 * 32; c += 256) {
    int h = c / 512, r = (c / 32) % 16, ch = c % 32;
    *reinterpret_cast<uint4*>(Qs + (h * 16 + r) * GSTR + ch * 8) =
        *reinterpret_cast<const uint4*>(q + (size_t)(t0 + r) * 2048 + h * 256 + ch * 8);
  }
  float o[32][4];
#pragma unroll
  for (int j = 0; j < 32; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[j][e] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  const __half* Qw = Qs + warp * 16 * GSTR;
  for (int kb = 0; kb < n_keys; kb += GKC) {
    __syncthreads();
    for (int c = tid; c < GKC * 32; c += 256) {
      int r = c / 32, ch = c % 32, key = kb + r;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
      if (key < n_keys) {
        kv = *reinterpret_cast<const uint4*>(k + (size_t)key * 256 + ch * 8);
        vv = *reinterpret_cast<const uint4*>(v + (size_t)key * 256 + ch * 8);
      }
      *reinterpret_cast<uint4*>(Ks + r * GSTR + ch * 8) = kv;
      *reinterpret_cast<uint4*>(Vs + r * GSTR + ch * 8) = vv;
    }
    __syncthreads();
    float s[GKC / 8][4];
#pragma unroll
    for (int j = 0; j < GKC / 8; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 16; kk += 2) {
      uint32_t a0[4], a1[4];
      ldsm_x4(smem_u32(Qw + (lane & 15) * GSTR + kk * 16 + (lane >> 4) * 8), a0[0], a0[1], a0[2], a0[3]);
      ldsm_x4(smem_u32(Qw + (lane & 15) * GSTR + kk * 16 + 16 + (lane >> 4) * 8), a1[0], a1[1], a1[2], a1[3]);
#pragma unroll
      for (int j = 0; j < GKC / 8; j++) {
        uint32_t b[4];
        ldsm_x4(smem_u32(Ks + (j * 8 + (lane & 7)) * GSTR + kk * 16 + (lane >> 3) * 8), b[0], b[1], b[2], b[3]);
        mma16816(s[j], a0, b[0], b[1]);
        mma16816(s[j], a1, b[2], b[3]);
      }
    }
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int j = 0; j < GKC / 8; j++) {
      int key = kb + j * 8 + tig * 2;
      if (key >= n_keys) { s[j][0] = s[j][2] = -INFINITY; }
      if (key + 1 >= n_keys) { s[j][1] = s[j][3] = -INFINITY; }
      mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
      mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    float a0 = __expf(m0 - mx0), a1 = __expf(m1 - mx1);
    m0 = mx0;
    m1 = mx1;
    float r0 = 0.f, r1 = 0.f;
#pragma unroll
    for (int j = 0; j < GKC / 8; j++) {
      s[j][0] = __expf(s[j][0] - m0); s[j][1] = __expf(s[j][1] - m0);
      s[j][2] = __expf(s[j][2] - m1); s[j][3] = __expf(s[j][3] - m1);
      r0 += s[j][0] + s[j][1];
      r1 += s[j][2] + s[j][3];
    }
    l0 = l0 * a0 + r0;
    l1 = l1 * a1 + r1;
#pragma unroll
    for (int j = 0; j < 32; j++) {
      o[j][0] *= a0; o[j][1] *= a0; o[j][2] *= a1; o[j][3] *= a1;
    }
#pragma unroll
    for (int kk = 0; kk < GKC / 16; kk++) {
      uint32_t pa[4] = {pack_h2(s[2 * kk][0], s[2 * kk][1]), pack_h2(s[2 * kk][2], s[2 * kk][3]),
                        pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
      int key = kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int j = 0; j < 32; j += 2) {
        uint32_t b[4];
        ldsm_x4_t(smem_u32(Vs + key * GSTR + j * 8 + (lane >> 4) * 8), b[0], b[1], b[2], b[3]);
        mma16816(o[j], pa, b[0], b[1]);
        mma16816(o[j + 1], pa, b[2], b[3]);
      }
    }
  }
  l0 += __shfl_xor_sync(0xffffffff, l0, 1);
  l0 += __shfl_xor_sync(0xffffffff, l0, 2);
  l1 += __shfl_xor_sync(0xffffffff, l1, 1);
  l1 += __shfl_xor_sync(0xffffffff, l1, 2);
  float i0 = 1.f / l0, i1 = 1.f / l1;
  __half* ob = out + (size_t)t0 * 2048 + warp * 256;
#pragma unroll
  for (int j = 0; j < 32; j++) {
    int d = j * 8 + tig * 2;
    *reinterpret_cast<__half2*>(ob + gid * 2048 + d) = __floats2half2_rn(o[j][0] * i0, o[j][1] * i0);
    *reinterpret_cast<__half2*>(ob + (gid + 8) * 2048 + d) = __floats2half2_rn(o[j][2] * i1, o[j][3] * i1);
  }
}

// ---------------------------------------------------------------------------------------------- Gemma MQA v2
// block: 16 query tokens x 8 heads (warp = head), Q fragments in registers, K/V double-buffered in 32-key chunks
// via cp.async, f16-accumulated Q K^T (q is pre-scaled by 1/16), f32 P V. Output quantized in the epilogue to
// int8 with per-(row, 128) scales: out_q [rows, 2048], out_s [16, Mp] (the O-projection's input).
constexpr int G2KC = 32;
constexpr int G2_SMEM = 2 * 2 * G2KC * GSTR * 2;  // 2 buffers x (K, V)

__global__ void __launch_bounds__(256, 1) gemma_attn2_kernel(const __half* __restrict__ q, const __half* __restrict__ k,
                                                          const __half* __restrict__ v, int8_t* __restrict__ out_q,
                                                          float* __restrict__ out_s, int n_keys, int Mp,
                                                          __half* __restrict__ part_o, float* __restrict__ part_ml,
                                                          int* __restrict__ counter, int out_bits) {
  // Key split (gridDim.y = S > 1): block (x, y) covers chunks [y nch / S, (y + 1) nch / S); it writes its normalized
  // output (f16) and (m, l) per row and head, and the last of the S blocks of a token tile merges them and runs the
  // int8 epilogue. Fills the 28 SMs better than 33 whole-key blocks (two waves, the second nearly empty).
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ int last_flag;
  __half* KV = reinterpret_cast<__half*>(smem);  // [2 buf][K | V][G2KC][GSTR]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
  const int t0 = blockIdx.x * 16;
  auto load = [&](int c, int buf) {
    __half* Kb = KV + buf * 2 * G2KC * GSTR;
    __half* Vb = Kb + G2KC * GSTR;
    for (int i = tid; i < G2KC * 32; i += 256) {
      int r = i / 32, ch = i % 32, key = c * G2KC + r;
      bool ok = key < n_keys;
      cp_async16(smem_u32(Kb + r * GSTR + ch * 8), k + (size_t)(ok ? key : 0) * 256 + ch * 8, ok);
      cp_async16(smem_u32(Vb + r * GSTR + ch * 8), v + (size_t)(ok ? key : 0) * 256 + ch * 8, ok);
    }
    cp_commit();
  };
  const int nch_all = (n_keys + G2KC - 1) / G2KC, S = gridDim.y, sp = blockIdx.y;
  const int cb = nch_all * sp / S, ce = nch_all * (sp + 1) / S, nch = ce - cb;
  // Q tile [16][2048] staged through shared memory (coalesced 16-byte copies), then ldmatrix into fragments
  constexpr int QS = 2048 + 8;  // halves per staged row (conflict-free ldmatrix)
  static_assert(16 * QS * 2 <= G2_SMEM, "Q staging");
  {
    __half* Qs = KV;
    for (int i = tid; i < 16 * 256; i += 256) {
      const int r = i / 256, ch = i % 256;
      cp_async16(smem_u32(Qs + r * QS + ch * 8), q + (size_t)(t0 + r) * 2048 + ch * 8, true);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }
  uint32_t qa[16][4];
#pragma unroll
  for (int kk = 0; kk < 16; kk++)
    ldsm_x4(smem_u32(KV + (lane & 15) * QS + warp * 256 + kk * 16 + (lane >> 4) * 8), qa[kk][0], qa[kk][1], qa[kk][2],
            qa[kk][3]);
  __syncthreads();
  load(cb, 0);
  float o[32][4];
#pragma unroll
  for (int j = 0; j < 32; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[j][e] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  for (int c = 0; c < nch; c++) {
    if (c + 1 < nch) load(cb + c + 1, (c + 1) & 1);
    else cp_commit();
    cp_wait<1>();
    __syncthreads();
    const __half* Ks = KV + (c & 1) * 2 * G2KC * GSTR;
    const __half* Vs = Ks + G2KC * GSTR;
    uint32_t sh[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
#pragma unroll
    for (int kk = 0; kk < 16; kk += 2)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint32_t b[4];
        ldsm_x4(smem_u32(Ks + (j * 8 + (lane & 7)) * GSTR + kk * 16 + (lane >> 3) * 8), b[0], b[1], b[2], b[3]);
        mma16816_h(sh[j], qa[kk], b[0], b[1]);
        mma16816_h(sh[j], qa[kk + 1], b[2], b[3]);
      }
    float s[4][4];
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float2 a = __half22float2(*reinterpret_cast<__half2*>(&sh[j][0]));
      float2 bb = __half22float2(*reinterpret_cast<__half2*>(&sh[j][1]));
      int key = (cb + c) * G2KC + j * 8 + tig * 2;
      s[j][0] = key < n_keys ? a.x : -INFINITY;
      s[j][1] = key + 1 < n_keys ? a.y : -INFINITY;
      s[j][2] = key < n_keys ? bb.x : -INFINITY;
      s[j][3] = key + 1 < n_keys ? bb.y : -INFINITY;
      mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
      mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    float a0 = __expf(m0 - mx0), a1 = __expf(m1 - mx1);
    m0 = mx0;
    m1 = mx1;
    float r0 = 0.f, r1 = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      s[j][0] = __expf(s[j][0] - m0); s[j][1] = __expf(s[j][1] - m0);
      s[j][2] = __expf(s[j][2] - m1); s[j][3] = __expf(s[j][3] - m1);
      r0 += s[j][0] + s[j][1];
      r1 += s[j][2] + s[j][3];
    }
    l0 = l0 * a0 + r0;
    l1 = l1 * a1 + r1;
#pragma unroll
    for (int j = 0; j < 32; j++) {
      o[j][0] *= a0; o[j][1] *= a0; o[j][2] *= a1; o[j][3] *= a1;
    }
#ifdef G2_PVF32  // f32-accumulated P V (default: f16 per 32-key chunk, ~20% faster, within the accuracy noise floor)
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      uint32_t pa[4] = {pack_h2(s[2 * kk][0], s[2 * kk][1]), pack_h2(s[2 * kk][2], s[2 * kk][3]),
                        pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
      int key = kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int j = 0; j < 32; j += 2) {
        uint32_t b[4];
        ldsm_x4_t(smem_u32(Vs + key * GSTR + j * 8 + (lane >> 4) * 8), b[0], b[1], b[2], b[3]);
        mma16816(o[j], pa, b[0], b[1]);
        mma16816(o[j + 1], pa, b[2], b[3]);
      }
    }
#else
    // P V over this chunk's 32 keys accumulated in f16 (2x tensor rate), then added to the f32 output
    uint32_t pa[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      pa[kk][0] = pack_h2(s[2 * kk][0], s[2 * kk][1]);
      pa[kk][1] = pack_h2(s[2 * kk][2], s[2 * kk][3]);
      pa[kk][2] = pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pa[kk][3] = pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
    }
#pragma unroll
    for (int j = 0; j < 32; j += 2) {
      uint32_t h0[2] = {0u, 0u}, h1[2] = {0u, 0u};
#pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const int key = kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        uint32_t b[4];
        ldsm_x4_t(smem_u32(Vs + key * GSTR + j * 8 + (lane >> 4) * 8), b[0], b[1], b[2], b[3]);
        mma16816_h(h0, pa[kk], b[0], b[1]);
        mma16816_h(h1, pa[kk], b[2], b[3]);
      }
      const float2 a0 = __half22float2(*reinterpret_cast<__half2*>(&h0[0])), a1 = __half22float2(*reinterpret_cast<__half2*>(&h0[1]));
      const float2 b0 = __half22float2(*reinterpret_cast<__half2*>(&h1[0])), b1 = __half22float2(*reinterpret_cast<__half2*>(&h1[1]));
      o[j][0] += a0.x; o[j][1] += a0.y; o[j][2] += a1.x; o[j][3] += a1.y;
      o[j + 1][0] += b0.x; o[j + 1][1] += b0.y; o[j + 1][2] += b1.x; o[j + 1][3] += b1.y;
    }
#endif
    __syncthreads();  // buffer (c & 1) is refilled by the next iteration's prefetch
  }
  l0 += __shfl_xor_sync(0xffffffff, l0, 1);
  l0 += __shfl_xor_sync(0xffffffff, l0, 2);
  l1 += __shfl_xor_sync(0xffffffff, l1, 1);
  l1 += __shfl_xor_sync(0xffffffff, l1, 2);
  float i0 = 1.f / l0, i1 = 1.f / l1;
  if (S > 1) {
    // partial: normalized o (f16) and (m, l) for rows t0 + gid (+8), head = warp
    const size_t pb = ((size_t)sp * gridDim.x + blockIdx.x) * 8 + warp;  // [S][blocks][8 heads]
    __half* po = part_o + pb * 16 * 256;
#pragma unroll
    for (int j = 0; j < 32; j++) {
      const int d = j * 8 + tig * 2;
      *reinterpret_cast<__half2*>(po + gid * 256 + d) = __floats2half2_rn(o[j][0] * i0, o[j][1] * i0);
      *reinterpret_cast<__half2*>(po + (gid + 8) * 256 + d) = __floats2half2_rn(o[j][2] * i1, o[j][3] * i1);
    }
    if (tig == 0) {
      reinterpret_cast<float2*>(part_ml)[pb * 16 + gid] = make_float2(m0, l0);
      reinterpret_cast<float2*>(part_ml)[pb * 16 + gid + 8] = make_float2(m1, l1);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const int prev = atomicAdd(counter + blockIdx.x, 1);
      last_flag = prev == S - 1;
      if (last_flag) counter[blockIdx.x] = 0;  // ready for the next launch
    }
    __syncthreads();
    if (!last_flag) return;
    __threadfence();
    // merge: weights l_s exp(m_s - M) over the S splits; own split's values are in registers (normalized)
    float M0 = -INFINITY, M1 = -INFINITY;
    for (int u = 0; u < S; u++) {
      const size_t qb = ((size_t)u * gridDim.x + blockIdx.x) * 8 + warp;
      M0 = fmaxf(M0, __ldcg(reinterpret_cast<const float2*>(part_ml) + qb * 16 + gid).x);
      M1 = fmaxf(M1, __ldcg(reinterpret_cast<const float2*>(part_ml) + qb * 16 + gid + 8).x);
    }
    float W0 = 0.f, W1 = 0.f;
    {
      const float w0 = l0 * __expf(m0 - M0), w1 = l1 * __expf(m1 - M1);
#pragma unroll
      for (int j = 0; j < 32; j++) {
        o[j][0] = o[j][0] * i0 * w0; o[j][1] = o[j][1] * i0 * w0;
        o[j][2] = o[j][2] * i1 * w1; o[j][3] = o[j][3] * i1 * w1;
      }
      W0 = w0;
      W1 = w1;
    }
    for (int u = 0; u < S; u++) {
      if (u == sp) continue;
      const size_t qb = ((size_t)u * gridDim.x + blockIdx.x) * 8 + warp;
      const float2 ml0 = __ldcg(reinterpret_cast<const float2*>(part_ml) + qb * 16 + gid);
      const float2 ml1 = __ldcg(reinterpret_cast<const float2*>(part_ml) + qb * 16 + gid + 8);
      const float w0 = ml0.y * __expf(ml0.x - M0), w1 = ml1.y * __expf(ml1.x - M1);
      W0 += w0;
      W1 += w1;
      const __half* qo = part_o + qb * 16 * 256;
#pragma unroll
      for (int j = 0; j < 32; j++) {
        const int d = j * 8 + tig * 2;
        const float2 a = __half22float2(__ldcg(reinterpret_cast<const __half2*>(qo + gid * 256 + d)));
        const float2 b = __half22float2(__ldcg(reinterpret_cast<const __half2*>(qo + (gid + 8) * 256 + d)));
        o[j][0] += a.x * w0; o[j][1] += a.y * w0;
        o[j][2] += b.x * w1; o[j][3] += b.y * w1;
      }
    }
    i0 = 1.f / W0;
    i1 = 1.f / W1;
  }
  if (out_bits == 4) {
    // int4 with a Hadamard-64 per (row, 64 dims) for a W4A4 O-projection: group g4 = dims [64 g4, 64 g4 + 64) of this
    // head; a lane holds 16 of them per row (n8 tiles j = 8 g4 + hi3, dims hi3*8 + tig*2 + e): 4 local butterfly stages
    // and 2 quad shuffles. out_q: packed int4 [rows, 1024 B]; out_s: [32, Mp]
    uint8_t* oq = reinterpret_cast<uint8_t*>(out_q);
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int r = t0 + gid + hh * 8;
      const float inv_l = hh ? i1 : i0;
#pragma unroll
      for (int g4 = 0; g4 < 4; g4++) {
        float v[16];
#pragma unroll
        for (int hi3 = 0; hi3 < 8; hi3++) {
          v[hi3 << 1] = o[g4 * 8 + hi3][2 * hh];
          v[1 | hi3 << 1] = o[g4 * 8 + hi3][2 * hh + 1];
        }
        auto local = [&](int hb) {
#pragma unroll
          for (int L = 0; L < 16; L++)
            if (!(L & hb)) {
              const float x0 = v[L], x1 = v[L | hb];
              v[L] = x0 + x1;
              v[L | hb] = x0 - x1;
            }
        };
        local(1);
#pragma unroll
        for (int hl = 1; hl < 4; hl <<= 1) {
          const bool hi = tig & hl;
#pragma unroll
          for (int L = 0; L < 16; L++) {
            const float ot = __shfl_xor_sync(0xffffffff, v[L], hl);
            v[L] = hi ? ot - v[L] : v[L] + ot;
          }
        }
        local(2);
        local(4);
        local(8);
        float mx = 0.f;
#pragma unroll
        for (int L = 0; L < 16; L++) {
          v[L] *= 0.125f;
          mx = fmaxf(mx, fabsf(v[L]));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        const float qi = mx > 0.f ? 7.f / mx : 0.f;
        uint8_t* orow = oq + (size_t)r * 1024 + warp * 128 + g4 * 32;
#pragma unroll
        for (int hi3 = 0; hi3 < 8; hi3++) {
          const int lo = max(-8, min(7, __float2int_rn(v[hi3 << 1] * qi)));
          const int hq = max(-8, min(7, __float2int_rn(v[1 | hi3 << 1] * qi)));
          orow[hi3 * 4 + tig] = (uint8_t)((lo & 0xF) | (hq & 0xF) << 4);
        }
        if (tig == 0) out_s[(size_t)(warp * 4 + g4) * Mp + r] = mx * inv_l / 7.f;
      }
    }
    return;
  }
  // int8 quantization per (row, 128 dims): dims j*8 + tig*2 + {0,1}, groups j < 16 and j >= 16
#pragma unroll
  for (int g = 0; g < 2; g++) {
    float mx0g = 0.f, mx1g = 0.f;
#pragma unroll
    for (int j = g * 16; j < g * 16 + 16; j++) {
      mx0g = fmaxf(mx0g, fmaxf(fabsf(o[j][0]), fabsf(o[j][1])));
      mx1g = fmaxf(mx1g, fmaxf(fabsf(o[j][2]), fabsf(o[j][3])));
    }
    mx0g = fmaxf(mx0g, __shfl_xor_sync(0xffffffff, mx0g, 1));
    mx0g = fmaxf(mx0g, __shfl_xor_sync(0xffffffff, mx0g, 2));
    mx1g = fmaxf(mx1g, __shfl_xor_sync(0xffffffff, mx1g, 1));
    mx1g = fmaxf(mx1g, __shfl_xor_sync(0xffffffff, mx1g, 2));
    const float q0 = mx0g > 0.f ? 127.f / mx0g : 0.f, q1 = mx1g > 0.f ? 127.f / mx1g : 0.f;
    const int r0 = t0 + gid, r1 = t0 + gid + 8;
    int8_t* stg = reinterpret_cast<int8_t*>(smem);  // [16][2048 + 16] int8, then coalesced stores
#pragma unroll
    for (int j = g * 16; j < g * 16 + 16; j++) {
      int d = warp * 256 + j * 8 + tig * 2;
      char2 c0 = make_char2(__float2int_rn(o[j][0] * q0), __float2int_rn(o[j][1] * q0));
      char2 c1 = make_char2(__float2int_rn(o[j][2] * q1), __float2int_rn(o[j][3] * q1));
      *reinterpret_cast<char2*>(stg + gid * 2064 + d) = c0;
      *reinterpret_cast<char2*>(stg + (gid + 8) * 2064 + d) = c1;
    }
    if (tig == 0) {
      out_s[(size_t)(warp * 2 + g) * Mp + r0] = mx0g * i0 / 127.f;
      out_s[(size_t)(warp * 2 + g) * Mp + r1] = mx1g * i1 / 127.f;
    }
  }
  __syncthreads();
  for (int i = tid; i < 16 * 128; i += 256) {
    const int r = i / 128, ch = i % 128;
    *reinterpret_cast<uint4*>(out_q + (size_t)(t0 + r) * 2048 + ch * 16) =
        *reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(smem) + r * 2064 + ch * 16);
  }
}

// ---------------------------------------------------------------------------------------------- RoPE
// qkv f16 [rows, 2560] -> q f16 [rows, 2048] (x 1/16), kc/vc f16 [rows, 256]; cs: float2 [rows][128]
__global__ void rope_kernel(const __half* __restrict__ qkv, const float2* __restrict__ cs, __half* __restrict__ q,
                            __half* __restrict__ kc, __half* __restrict__ vc, int rows) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;  // one thread per (row, head slot in 0..9, d in 0..127)
  if (idx >= rows * 10 * 128) return;
  int r = idx / 1280, hs = (idx / 128) % 10, d = idx % 128;
  const __half* src = qkv + (size_t)r * 2560 + hs * 256;
  float x1 = __half2float(src[d]), x2 = __half2float(src[d + 128]);
  if (hs == 9) {
    vc[(size_t)r * 256 + d] = src[d];
    vc[(size_t)r * 256 + d + 128] = src[d + 128];
    return;
  }
  float2 c = cs[r * 128 + d];
  float o1 = x1 * c.x - x2 * c.y, o2 = x2 * c.x + x1 * c.y;
  if (hs < 8) {
    q[(size_t)r * 2048 + hs * 256 + d] = __float2half(o1 * 0.0625f);
    q[(size_t)r * 2048 + hs * 256 + d + 128] = __float2half(o2 * 0.0625f);
  } else {
    kc[(size_t)r * 256 + d] = __float2half(o1);
    kc[(size_t)r * 256 + d + 128] = __float2half(o2);
  }
}

}  // namespace

extern "C" {

int pf_siglip_attn(const void* qkv, void* out, cudaStream_t st) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(siglip_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SIG_SMEM);
    init = true;
  }
  siglip_attn_kernel<<<dim3(2, 16, 2), 256, SIG_SMEM, st>>>((const __half*)qkv, (__half*)out);
  return (int)cudaGetLastError();
}

int pf_gemma_attn(const void* q, const void* k, const void* v, void* out, int rows, int n_keys, cudaStream_t st) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(gemma_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, GEM_SMEM);
    init = true;
  }
  gemma_attn_kernel<<<(rows + 15) / 16, 256, GEM_SMEM, st>>>((const __half*)q, (const __half*)k, (const __half*)v,
                                                             (__half*)out, n_keys);
  return (int)cudaGetLastError();
}

int pf_gemma_attn2(const void* q, const void* k, const void* v, void* out_q, float* out_s, int rows, int n_keys, int Mp,
                   int splits, void* part_o, float* part_ml, int* counter, int out_bits, cudaStream_t st) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(gemma_attn2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, G2_SMEM);
    init = true;
  }
  gemma_attn2_kernel<<<dim3((rows + 15) / 16, splits), 256, G2_SMEM, st>>>(
      (const __half*)q, (const __half*)k, (const __half*)v, (int8_t*)out_q, out_s, n_keys, Mp, (__half*)part_o, part_ml,
      counter, out_bits);
  return (int)cudaGetLastError();
}

int pf_rope(const void* qkv, const void* cs, void* q, void* kc, void* vc, int rows, cudaStream_t st) {
  int n = rows * 1280;
  rope_kernel<<<(n + 255) / 256, 256, 0, st>>>((const __half*)qkv, (const float2*)cs, (__half*)q, (__half*)kc,
                                               (__half*)vc, rows);
  return (int)cudaGetLastError();
}

}  // extern "C"
