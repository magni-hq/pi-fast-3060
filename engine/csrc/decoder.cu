// pi0.5 action decoder for SM86: one persistent cooperative kernel runs all denoise steps x 18 layers.
//
// The decoder is DRAM-bound on this card (M = 10 rows, 311 M weights re-read every step, 3 MB L2), so the kernel is
// organised around one continuous weight stream per block:
//  * weights int4 (symmetric, per-64-element group fp16 scales), pre-packed on the host into 272-byte "slabs"
//    (one n8 output tile x 64 K elements, already in mma B-fragment order) and laid out per block in exactly the
//    order the block consumes them, for one denoise step (the stream repeats every step);
//  * a cp.async ring of 8-slab stages keeps loading ahead across phase and grid-barrier boundaries (weights never
//    depend on activations), so DRAM stays busy while blocks wait at barriers;
//  * slabs are dequantized to f16 in registers and run through mma.m16n8k16 (10 activation rows padded to 16);
//    each warp takes every 8th slab and adds its 16x8 partial into a shared-memory tile accumulator.
// Phases per layer (grid barrier after each): QKV (+RoPE, K/V written to the cache) | attention over prefix +
// suffix keys, split 4 head-pairs x 7 key ranges | O-proj (combines the attention partials of its heads; split-K
// over heads, red.add into the residual) | gate/up (+gelu*up) | down (split-K, red.add into the residual).
// adaRMS scale/shift/gate depend only on the timestep, so they are precomputed per step on the host.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int D = 1024, H = 8, HD = 256, FF = 4096, L = 18, T = 10;
constexpr int THREADS = 256, NWARP = 8;
constexpr int SLAB = 272;              // 256 B packed int4 (32 lanes x 8 B) + 8 cols x f16 scale
constexpr int STAGE = NWARP * SLAB;    // 2176 B
constexpr int STAGE_CH = STAGE / 16;   // 136 16-byte chunks
constexpr int RS = 21;                 // ring stages
constexpr int RING = RS * STAGE;       // 45,696 B
constexpr int ACT_K = 1024;            // activation columns held in smem
constexpr int ACT_STRIDE = ACT_K * 2 + 16;  // bytes per activation row (bank-conflict-free ldmatrix)
constexpr int MAXT = 48;               // local output tiles per phase
constexpr int ACC_BYTES = MAXT * T * 8 * 4;
// attention work area (aliases act + acc)
constexpr int AKS = 32;                // keys per sub-chunk
constexpr int QSTR = (HD + 8) * 2;     // bytes per Q/K/V smem row
constexpr int WORK = 53 * 1024;
constexpr int SMEM = RING + WORK + 64;

enum Phase { P_QKV = 0, P_O = 1, P_GU = 2, P_D = 3 };

struct PhaseInfo {  // per block, per weighted phase (layer-independent)
  int stages;       // number of ring stages this block consumes in this phase
  int meta_off;     // offset into meta[] for this block/phase (stages * 8 entries)
  int ntiles;       // local output tiles
  int tile_off;     // offset into tile_col[]
  int kfirst;       // first k64 index of the activation range held in smem
  int nk;           // number of k64 groups held
};

struct Params {
  const uint8_t* wstream;   // all blocks' streams, one step each
  const long long* wbase;   // [NB] byte offset of each block's stream
  const int* stages_step;   // [NB] stages per step per block
  const PhaseInfo* pinfo;   // [NB][4]
  const int* meta;          // (local tile << 16) | k64 index; -1 = padding
  const int* tile_col;      // output column of each local tile (phase-specific meaning)
  const float* mod;         // [nsteps][37][3][D] adaRMS (scale, shift, gate)
  const float2* rope_cs;    // [T][128] (cos, sin) at positions n_valid + t
  const __half* w_in;       // [D][32]
  const float* b_in;        // [D]
  const __half* w_out;      // [32][D]
  const float* b_out;       // [32]
  __half* kc;               // [L][nk_max][HD]
  __half* vc;
  float* x;                 // [2][T][D] residual (by step parity)
  __half* q;                // [T][H*HD] (roped, pre-scaled by 1/16)
  __half* hbuf;             // [T][FF]
  float* part_o;            // [KS][H][T][HD]
  float* part_ml;           // [KS][H][T][2]
  float* xt;                // [T][32] in/out
  unsigned* bar;            // grid barrier counter (zeroed before launch)
  int n_valid, nk_max, nsteps;
  float dt;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async16_zfill(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm_x4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void red_add(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(p), "f"(v) : "memory"); }

__device__ __forceinline__ uint32_t deq2(uint32_t w, int sh, __half2 s) {
  uint32_t h;
  asm("lop3.b32 %0, %1, 0x000F000F, 0x64006400, 0xea;\n" : "=r"(h) : "r"(w >> sh));  // (w & m) | magic
  __half2 v = __hmul2(__hsub2(*reinterpret_cast<__half2*>(&h), __half2(__float2half(1032.f), __float2half(1032.f))), s);
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ float gelu_tanh(float x) {
  float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.f + tanhf(u));
}

__device__ __forceinline__ void grid_sync(unsigned* bar, unsigned& target) {
  __syncthreads();
  target += gridDim.x;
  if (threadIdx.x == 0) {
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" ::"l"(bar) : "memory");
    unsigned v;
    do {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(bar) : "memory");
    } while ((int)(v - target) < 0);
  }
  __syncthreads();
}

struct Ring {
  uint8_t* smem;
  const uint8_t* src;  // this block's stream
  long long per_step;  // stages per step
  long long issued, consumed, total;
  __device__ void issue() {
    if (issued < total) {
      const uint8_t* s = src + (issued % per_step) * STAGE;
      uint32_t d = smem_u32(smem + (issued % RS) * STAGE);
      for (int c = threadIdx.x; c < STAGE_CH; c += THREADS) cp_async16(d + c * 16, s + c * 16);
      issued++;
    }
    cp_commit();
  }
  __device__ const uint8_t* acquire() {  // wait for the next stage; refill the slot freed by the previous one
    cp_wait<RS - 2>();
    __syncthreads();
    issue();
    return smem + (consumed++ % RS) * STAGE;
  }
};

// 16 zero bytes in shared memory: ldmatrix source for activation rows >= T
__device__ __forceinline__ uint32_t zero16() {
  extern __shared__ __align__(128) uint8_t smem[];
  return smem_u32(smem + RING + WORK);
}

// ------------------------------------------------------------------------------------------ weighted phase
// Consumes pi.stages stages. act: [T][ACT_STRIDE] f16 holding k64 groups [kfirst, kfirst + nk). acc: [MAXT][T][8].
__device__ void run_gemm(Ring& ring, const PhaseInfo& pi, const int* meta, const uint8_t* act, float* acc) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int arow = lane & 15, ach = lane >> 4;
  const uint32_t a_base = arow < T ? smem_u32(act + arow * ACT_STRIDE + ach * 16) : zero16();
  const bool a_zero = arow >= T;
  for (int st = 0; st < pi.stages; st++) {
    const uint8_t* stage = ring.acquire();
    int m = meta[pi.meta_off + st * NWARP + warp];
    if (m < 0) continue;
    int tl = m >> 16, k64 = (m & 0xffff) - pi.kfirst;
    const uint8_t* slab = stage + warp * SLAB;
    uint2 wv = *reinterpret_cast<const uint2*>(slab + lane * 8);
    __half s1 = reinterpret_cast<const __half*>(slab + 256)[gid];
    __half2 s = __half2(s1, s1);
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      uint32_t a[4];
      uint32_t addr = a_zero ? a_base : a_base + (k64 * 64 + j * 16) * 2;
      ldsm_x4(addr, a[0], a[1], a[2], a[3]);
      uint32_t w = j < 2 ? wv.x : wv.y;
      int sh = (j & 1) * 8;
      mma16816(c, a, deq2(w, sh, s), deq2(w, sh + 4, s));
    }
    float* o = acc + tl * (T * 8);
    atomicAdd(o + gid * 8 + tig * 2, c[0]);
    atomicAdd(o + gid * 8 + tig * 2 + 1, c[1]);
    if (gid + 8 < T) {
      atomicAdd(o + (gid + 8) * 8 + tig * 2, c[2]);
      atomicAdd(o + (gid + 8) * 8 + tig * 2 + 1, c[3]);
    }
  }
  __syncthreads();
}

// act <- f16( rmsnorm(x) * (1 + scale) + shift ), full D columns
__device__ void fill_norm(const float* x, const float* mod_n, uint8_t* act) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int t = warp; t < T; t += NWARP) {
    float4 v[8];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      v[i] = __ldcg(reinterpret_cast<const float4*>(x + t * D) + i * 32 + lane);
      ss += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    float r = rsqrtf(ss / D + 1e-6f);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      int c = (i * 32 + lane) * 4;
      float4 sc = __ldg(reinterpret_cast<const float4*>(mod_n + c));
      float4 sh = __ldg(reinterpret_cast<const float4*>(mod_n + D + c));
      __half2 h0 = __floats2half2_rn(v[i].x * r * (1.f + sc.x) + sh.x, v[i].y * r * (1.f + sc.y) + sh.y);
      __half2 h1 = __floats2half2_rn(v[i].z * r * (1.f + sc.z) + sh.z, v[i].w * r * (1.f + sc.w) + sh.w);
      uint2 u = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
      *reinterpret_cast<uint2*>(act + t * ACT_STRIDE + c * 2) = u;
    }
  }
}

__device__ void zero_acc(float* acc, int ntiles) {
  for (int i = threadIdx.x; i < ntiles * T * 8; i += THREADS) acc[i] = 0.f;
}

// ------------------------------------------------------------------------------------------ attention
// unit (hp, ks): heads 2hp, 2hp+1; keys [ks*chunk, min(nk, (ks+1)*chunk)). Writes unnormalised O, (m, l).
__device__ void attention(const Params& p, int layer, int hp, int ks, int KS, uint8_t* work) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
  const int nk = p.n_valid + T;
  const int chunk = (nk + KS - 1) / KS;
  const int k0 = ks * chunk, k1 = min(nk, k0 + chunk);
  uint8_t* Qs = work;                          // [2][T][QSTR]
  uint8_t* Ks = Qs + 2 * T * QSTR;             // [AKS][QSTR]
  uint8_t* Vs = Ks + AKS * QSTR;               // [AKS][QSTR]
  float* S = reinterpret_cast<float*>(Vs + AKS * QSTR);  // [2][T][AKS]
  __half* P = reinterpret_cast<__half*>(S + 2 * T * AKS);  // [2][T][AKS + 8]
  float* alpha = reinterpret_cast<float*>(P + 2 * T * (AKS + 8));  // [2][16]
  const __half* kc = p.kc + (size_t)layer * p.nk_max * HD;
  const __half* vc = p.vc + (size_t)layer * p.nk_max * HD;
  // Q (2 heads x T rows x 256)
  for (int c = threadIdx.x; c < 2 * T * (HD / 8); c += THREADS) {
    int hh = c / (T * 32), t = (c / 32) % T, ch = c % 32;
    *reinterpret_cast<uint4*>(Qs + (hh * T + t) * QSTR + ch * 16) =
        __ldcg(reinterpret_cast<const uint4*>(p.q + (size_t)t * H * HD + (2 * hp + hh) * HD + ch * 8));
  }
  // per-warp running stats for rows r = warp + 8i (r < 20: head r / T, token r % T)
  float m_run[3] = {-INFINITY, -INFINITY, -INFINITY}, l_run[3] = {0.f, 0.f, 0.f};
  const int hh = warp >> 2, q4 = warp & 3;  // PV: head hh, dims q4*64 .. +63
  float o[8][4];
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[j][e] = 0.f;
  for (int kb = k0; kb < k1; kb += AKS) {
    __syncthreads();
    for (int c = threadIdx.x; c < AKS * 32; c += THREADS) {
      int r = c / 32, ch = c % 32, key = kb + r;
      bool ok = key < k1;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
      if (ok) {
        kv = __ldcg(reinterpret_cast<const uint4*>(kc + (size_t)key * HD + ch * 8));
        vv = __ldcg(reinterpret_cast<const uint4*>(vc + (size_t)key * HD + ch * 8));
      }
      *reinterpret_cast<uint4*>(Ks + r * QSTR + ch * 16) = kv;
      *reinterpret_cast<uint4*>(Vs + r * QSTR + ch * 16) = vv;
    }
    __syncthreads();
    {  // S tile: head hh, keys q4*8 .. +7 over 256 dims
      float c[4] = {0.f, 0.f, 0.f, 0.f};
      const int arow = lane & 15;
      uint32_t abase = arow < T ? smem_u32(Qs + (hh * T + arow) * QSTR + (lane >> 4) * 16) : zero16();
      // B: K rows q4*8 + (lane & 7), 16-byte chunk (lane >> 3) covers dims 8*(lane>>3) within a 32-dim pair of k-steps
      uint32_t bbase = smem_u32(Ks + (q4 * 8 + (lane & 7)) * QSTR + (lane >> 3) * 16);
#pragma unroll
      for (int kk = 0; kk < HD / 32; kk++) {
        uint32_t a0[4], a1[4], b[4];
        ldsm_x4(arow < T ? abase + kk * 64 : abase, a0[0], a0[1], a0[2], a0[3]);
        ldsm_x4(arow < T ? abase + kk * 64 + 32 : abase, a1[0], a1[1], a1[2], a1[3]);
        ldsm_x4(bbase + kk * 64, b[0], b[1], b[2], b[3]);
        mma16816(c, a0, b[0], b[1]);
        mma16816(c, a1, b[2], b[3]);
      }
      float* Sr = S + hh * T * AKS;
      int key = q4 * 8 + tig * 2;
      Sr[gid * AKS + key] = kb + key < k1 ? c[0] : -INFINITY;
      Sr[gid * AKS + key + 1] = kb + key + 1 < k1 ? c[1] : -INFINITY;
      if (gid + 8 < T) {
        Sr[(gid + 8) * AKS + key] = kb + key < k1 ? c[2] : -INFINITY;
        Sr[(gid + 8) * AKS + key + 1] = kb + key + 1 < k1 ? c[3] : -INFINITY;
      }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 3; i++) {
      int r = warp + 8 * i;
      if (r < 2 * T) {
        float s = S[r * AKS + lane];
        float mx = s;
#pragma unroll
        for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
        float mn = fmaxf(m_run[i], mx);
        float pv = mn == -INFINITY ? 0.f : __expf(s - mn);
        float sum = pv;
#pragma unroll
        for (int off = 16; off; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
        float al = mn == -INFINITY ? 1.f : __expf(m_run[i] - mn);
        l_run[i] = l_run[i] * al + sum;
        m_run[i] = mn;
        P[r * (AKS + 8) + lane] = __float2half(pv);
        if (lane == 0) alpha[(r / T) * 16 + r % T] = al;
      }
    }
    __syncthreads();
    {  // O[hh] (rows < T) * alpha + P V over 32 keys, dims q4*64 .. +63
      float a0 = alpha[hh * 16 + gid], a1 = gid + 8 < T ? alpha[hh * 16 + gid + 8] : 1.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        o[j][0] *= a0; o[j][1] *= a0; o[j][2] *= a1; o[j][3] *= a1;
      }
      const int arow = lane & 15;
      uint32_t pbase = arow < T ? smem_u32(P + (hh * T + arow) * (AKS + 8) + (lane >> 4) * 8) : zero16();
#pragma unroll
      for (int kk = 0; kk < AKS / 16; kk++) {
        uint32_t a[4];
        ldsm_x4(arow < T ? pbase + kk * 32 : pbase, a[0], a[1], a[2], a[3]);
        // V^T fragments: keys kk*16 + (lane & 15), dims chunk: two n8 tiles per ldmatrix.x4.trans
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
          uint32_t b[4];
          int key = kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
          int dim = q4 * 64 + j * 8 + (lane >> 4) * 8;
          ldsm_x4_t(smem_u32(Vs + key * QSTR + dim * 2), b[0], b[1], b[2], b[3]);
          mma16816(o[j], a, b[0], b[1]);
          mma16816(o[j + 1], a, b[2], b[3]);
        }
      }
    }
  }
  // write partials
  float* po = p.part_o + (size_t)ks * H * T * HD;
  const int head = 2 * hp + hh;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int dim = q4 * 64 + j * 8 + tig * 2;
    *reinterpret_cast<float2*>(po + ((size_t)head * T + gid) * HD + dim) = make_float2(o[j][0], o[j][1]);
    if (gid + 8 < T)
      *reinterpret_cast<float2*>(po + ((size_t)head * T + gid + 8) * HD + dim) = make_float2(o[j][2], o[j][3]);
  }
#pragma unroll
  for (int i = 0; i < 3; i++) {
    int r = warp + 8 * i;
    if (r < 2 * T && lane == 0) {
      float* ml = p.part_ml + (((size_t)ks * H + 2 * hp + r / T) * T + r % T) * 2;
      ml[0] = m_run[i];
      ml[1] = l_run[i];
    }
  }
}

// act <- combined attention output of heads [h0, h0 + nh) at column offsets (h - h0) * 256
__device__ void fill_attn(const Params& p, int h0, int nh, int KS, uint8_t* act) {
  for (int e = threadIdx.x; e < nh * T * HD; e += THREADS) {
    int h = h0 + e / (T * HD), t = (e / HD) % T, d = e % HD;
    float M = -INFINITY;
    for (int ks = 0; ks < KS; ks++) M = fmaxf(M, __ldcg(p.part_ml + (((size_t)ks * H + h) * T + t) * 2));
    float num = 0.f, den = 0.f;
    for (int ks = 0; ks < KS; ks++) {
      float m = __ldcg(p.part_ml + (((size_t)ks * H + h) * T + t) * 2);
      if (m == -INFINITY) continue;
      float w = __expf(m - M);
      den += w * __ldcg(p.part_ml + (((size_t)ks * H + h) * T + t) * 2 + 1);
      num += w * __ldcg(p.part_o + (((size_t)ks * H + h) * T + t) * HD + d);
    }
    reinterpret_cast<__half*>(act + t * ACT_STRIDE)[(h - h0) * HD + d] = __float2half(num / den);
  }
}

__global__ void __launch_bounds__(THREADS, 1) decoder_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int b = blockIdx.x, NB = gridDim.x, KS = NB / 4;
  uint8_t* work = smem + RING;
  uint8_t* act = work;
  float* acc = reinterpret_cast<float*>(work + T * ACT_STRIDE);
  __shared__ float xts[T * 32];
  for (int i = threadIdx.x; i < T * 32; i += THREADS) xts[i] = p.xt[i];
  if (threadIdx.x < 16) smem[RING + WORK + threadIdx.x] = 0;

  Ring ring;
  ring.smem = smem;
  ring.src = p.wstream + p.wbase[b];
  ring.per_step = p.stages_step[b];
  ring.issued = ring.consumed = 0;
  ring.total = ring.per_step * p.nsteps;
  for (int s = 0; s < RS - 1; s++) ring.issue();

  const PhaseInfo* pi = p.pinfo + b * 4;
  unsigned target = 0;
  const int hp = b / KS, ks = b % KS;

  for (int step = 0; step < p.nsteps; step++) {
    float* x = p.x + (step & 1) * T * D;
    const float* mod = p.mod + (size_t)step * 37 * 3 * D;
    __syncthreads();
    // x = action_in_proj(x_t): every block computes and writes all of it (identical values)
    for (int e = threadIdx.x; e < T * D; e += THREADS) {
      int t = e / D, c = e % D;
      float v = p.b_in[c];
      const __half2* w = reinterpret_cast<const __half2*>(p.w_in + c * 32);
#pragma unroll
      for (int i = 0; i < 16; i++) {
        float2 ww = __half22float2(w[i]);
        v += ww.x * xts[t * 32 + 2 * i] + ww.y * xts[t * 32 + 2 * i + 1];
      }
      x[e] = v;
    }
    __syncthreads();
    for (int layer = 0; layer < L; layer++) {
      const float* m1 = mod + (2 * layer) * 3 * D;
      const float* m2 = mod + (2 * layer + 1) * 3 * D;
      // ---- QKV
      fill_norm(x, m1, act);
      zero_acc(acc, pi[P_QKV].ntiles);
      __syncthreads();
      run_gemm(ring, pi[P_QKV], p.meta, act, acc);
      {
        const int* tc = p.tile_col + pi[P_QKV].tile_off;
        __half* kc = p.kc + ((size_t)layer * p.nk_max + p.n_valid) * HD;
        __half* vc = p.vc + ((size_t)layer * p.nk_max + p.n_valid) * HD;
        for (int e = threadIdx.x; e < pi[P_QKV].ntiles / 2 * T * 8; e += THREADS) {
          int pr = e / (T * 8), t = (e / 8) % T, i = e % 8;
          int c = tc[2 * pr] + i;  // first-half column; partner at c + 128
          float x1 = acc[(2 * pr) * T * 8 + t * 8 + i], x2 = acc[(2 * pr + 1) * T * 8 + t * 8 + i];
          if (c < 2304) {
            float2 cs = p.rope_cs[t * 128 + (c & 255)];
            float o1 = x1 * cs.x - x2 * cs.y, o2 = x2 * cs.x + x1 * cs.y;
            if (c < 2048) {
              p.q[t * H * HD + c] = __float2half(o1 * 0.0625f);
              p.q[t * H * HD + c + 128] = __float2half(o2 * 0.0625f);
            } else {
              kc[t * HD + c - 2048] = __float2half(o1);
              kc[t * HD + c - 2048 + 128] = __float2half(o2);
            }
          } else {
            vc[t * HD + c - 2304] = __float2half(x1);
            vc[t * HD + c - 2304 + 128] = __float2half(x2);
          }
        }
      }
      grid_sync(p.bar, target);
      // ---- attention
      attention(p, layer, hp, ks, KS, work);
      grid_sync(p.bar, target);
      // ---- O projection (+ residual with gate)
      {
        const PhaseInfo& q = pi[P_O];
        fill_attn(p, q.kfirst / 4, q.nk / 4, KS, act);
        zero_acc(acc, q.ntiles);
        __syncthreads();
        run_gemm(ring, q, p.meta, act, acc);
        const int* tc = p.tile_col + q.tile_off;
        for (int e = threadIdx.x; e < q.ntiles * T * 8; e += THREADS) {
          int tl = e / (T * 8), t = (e / 8) % T, i = e % 8, c = tc[tl] + i;
          red_add(x + t * D + c, __ldg(m1 + 2 * D + c) * acc[e]);
        }
      }
      grid_sync(p.bar, target);
      // ---- gate / up
      {
        const PhaseInfo& q = pi[P_GU];
        fill_norm(x, m2, act);
        zero_acc(acc, q.ntiles);
        __syncthreads();
        run_gemm(ring, q, p.meta, act, acc);
        const int* tc = p.tile_col + q.tile_off;
        for (int e = threadIdx.x; e < q.ntiles / 2 * T * 8; e += THREADS) {
          int pr = e / (T * 8), t = (e / 8) % T, i = e % 8;
          float g = acc[(2 * pr) * T * 8 + t * 8 + i], u = acc[(2 * pr + 1) * T * 8 + t * 8 + i];
          p.hbuf[t * FF + tc[2 * pr] + i] = __float2half(gelu_tanh(g) * u);
        }
      }
      grid_sync(p.bar, target);
      // ---- down (+ residual with gate)
      {
        const PhaseInfo& q = pi[P_D];
        for (int e = threadIdx.x; e < T * q.nk * 8; e += THREADS) {  // 16-byte chunks
          int t = e / (q.nk * 8), ch = e % (q.nk * 8);
          *reinterpret_cast<uint4*>(act + t * ACT_STRIDE + ch * 16) =
              __ldcg(reinterpret_cast<const uint4*>(p.hbuf + t * FF + q.kfirst * 64) + ch);
        }
        zero_acc(acc, q.ntiles);
        __syncthreads();
        run_gemm(ring, q, p.meta, act, acc);
        const int* tc = p.tile_col + q.tile_off;
        for (int e = threadIdx.x; e < q.ntiles * T * 8; e += THREADS) {
          int tl = e / (T * 8), t = (e / 8) % T, i = e % 8, c = tc[tl] + i;
          red_add(x + t * D + c, __ldg(m2 + 2 * D + c) * acc[e]);
        }
      }
      grid_sync(p.bar, target);
    }
    // ---- final norm + action_out_proj + Euler step (every block, identical deterministic result)
    {
      const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
      const float* mf = mod + 36 * 3 * D;
      for (int t = warp; t < T; t += NWARP) {
        float v[32];
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
          float4 f = __ldcg(reinterpret_cast<const float4*>(x + t * D) + i * 32 + lane);
          v[4 * i] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
          ss += f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        float r = rsqrtf(ss / D + 1e-6f);
#pragma unroll
        for (int i = 0; i < 32; i++) {
          int c = ((i / 4) * 32 + lane) * 4 + i % 4;
          v[i] = v[i] * r * (1.f + mf[c]) + mf[D + c];
        }
        for (int o = 0; o < 32; o++) {
          float a = 0.f;
#pragma unroll
          for (int i = 0; i < 32; i++) a += v[i] * __half2float(p.w_out[o * D + ((i / 4) * 32 + lane) * 4 + i % 4]);
#pragma unroll
          for (int off = 16; off; off >>= 1) a += __shfl_xor_sync(0xffffffff, a, off);
          if (lane == 0) xts[t * 32 + o] += p.dt * (a + p.b_out[o]);
        }
      }
    }
  }
  __syncthreads();
  if (b == 0)
    for (int i = threadIdx.x; i < T * 32; i += THREADS) p.xt[i] = xts[i];
  cp_wait<0>();
}

}  // namespace

extern "C" {

int pf_dec_smem() { return SMEM; }
int pf_dec_ring_stage() { return STAGE; }

int pf_dec_launch(const Params* hp, int nblocks, cudaStream_t st) {
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(decoder_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM)) return -2;
    init = true;
  }
  cudaMemsetAsync(hp->bar, 0, 4, st);
  Params p = *hp;
  void* args[] = {&p};
  return (int)cudaLaunchCooperativeKernel((void*)decoder_kernel, dim3(nblocks), dim3(THREADS), args, SMEM, st);
}

}  // extern "C"
