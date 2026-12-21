// SM86 integer GEMM with group-scaled activations for the pi0.5 prefix (SigLIP + Gemma-2B), M ~ 512.
//
//   C[m, n] = sw[n] * sum_g sa[g, m] * (A[m, g] . B[n, g])          (+ fused epilogue)
//
// A: int8 (or packed int4) activations [Mp, K] row-major, per (row, GROUP-element group) fp32 scales sa [K/GROUP, Mp].
// B: int8 (or packed int4) weights [N, K] row-major, per-output-channel fp32 scale sw [N].
// mma.sync m16n8k32 s8 (m16n8k64 s4) with s32 accumulators restarted per group and folded into fp32:
// accumulators start at 0x4B400000, so the s32 result reinterpreted as float is 1.5*2^23 + sum exactly
// (|sum| < 2^22 holds for 128-element int8 groups), and the fold is one FADD + one FFMA per element.
// Tile BM x BN x 128 bytes, 3-stage cp.async pipeline, 8 warps (2 x 4), XOR-swizzled 16-byte chunks.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

__device__ __forceinline__ int swz(int r, int ch, int CH) {  // XOR swizzle of 16-byte chunks
  return CH == 8 ? ch ^ (r & 7) : ch ^ ((r >> 1) & 3);
}
constexpr float MAGIC = 12582912.f;  // 1.5 * 2^23
constexpr int MAGIC_I = 0x4B400000;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
template <int BITS>
__device__ __forceinline__ void mma_int(int* c, const uint32_t* a, const uint32_t* b) {
  if constexpr (BITS == 8)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  else
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int BITS>
__device__ __forceinline__ void mma_int_c(int* d, const uint32_t* a, const uint32_t* b, int c) {
  if constexpr (BITS == 8)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c));
  else
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c));
}

// in-register fast Walsh-Hadamard transform over 64 values spread as VPL contiguous values per lane
// (lanes [g*64/VPL, (g+1)*64/VPL) form group g), Sylvester order, scaled by 1/8 (orthonormal)
template <int VPL>
__device__ __forceinline__ void fwht64(float* v) {
#pragma unroll
  for (int h = 1; h < VPL; h <<= 1)
#pragma unroll
    for (int i = 0; i < VPL; i++)
      if (!(i & h)) {
        float a = v[i], b = v[i + h];
        v[i] = a + b;
        v[i + h] = a - b;
      }
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int h = 1; h < 64 / VPL; h <<= 1) {
    const bool hi = lane & h;
#pragma unroll
    for (int i = 0; i < VPL; i++) {
      float o = __shfl_xor_sync(0xffffffff, v[i], h);
      v[i] = hi ? o - v[i] : v[i] + o;
    }
  }
#pragma unroll
  for (int i = 0; i < VPL; i++) v[i] *= 0.125f;
}

// symmetric int4 [-8, 7] with scale amax / 7 over each 64-group (64 / VPL lanes); returns packed nibbles
template <int VPL>
__device__ __forceinline__ uint32_t quant4(const float* v, float& scale) {
  float mx = 0.f;
#pragma unroll
  for (int i = 0; i < VPL; i++) mx = fmaxf(mx, fabsf(v[i]));
#pragma unroll
  for (int h = 1; h < 64 / VPL; h <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, h));
  scale = mx / 7.f;
  float inv = mx > 0.f ? 7.f / mx : 0.f;
  uint32_t pk = 0;
#pragma unroll
  for (int i = 0; i < VPL; i++) {
    int q = max(-8, min(7, __float2int_rn(v[i] * inv)));
    pk |= (uint32_t)(q & 0xF) << (4 * i);
  }
  return pk;
}

__device__ __forceinline__ float gelu_tanh(float x) {
  float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(u));
  return 0.5f * x * (1.f + t);
}

enum Epi : int {
  EPI_F16 = 0,      // out f16 [Mp, N] = acc * sw + bias
  EPI_RESID = 1,    // x f32 [Mp, N] += acc * sw + bias
  EPI_GELU_Q8 = 2,  // gelu(acc * sw + bias) -> int8 [Mp, N] with per-(row, 128-col tile) scales [N/128, Mp]
  EPI_GEGLU_Q8 = 3, // n8 tiles alternate gate/up: gelu(g) * u -> int8 [Mp, N/2], per-(row, 64) scales [N/128, Mp]
  EPI_GELU_Q4 = 4,  // gelu(acc * sw + bias) -> Hadamard-64 -> int4 [Mp, N/2 bytes], scales [N/64, Mp]
  EPI_GEGLU_Q4 = 5, // gelu(g) * u -> Hadamard-64 -> int4 [Mp, N/4 bytes], scales [N/128, Mp]
  EPI_ROPE = 6,     // Gemma q|k|v with rows interleaved per head (n8 tiles alternate dims d / d+128): RoPE at
                    // position = row, q x 1/16 -> out f16 [Mp, 2048], k -> kc [Mp, 256], v -> vc [Mp, 256]
};

// mbarrier (sm_80+): per-stage full / empty barriers instead of one __syncthreads per k-tile
__device__ __forceinline__ void mbar_init(uint32_t a, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared.b64 st, [%0];\n}\n" ::"r"(a) : "memory");
}
__device__ __forceinline__ void mbar_cp_arrive(uint32_t a) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" ::"r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(a), "r"(parity) : "memory");
  } while (!done);
}

#ifndef IG_MBAR
#define IG_MBAR 1
#endif

struct Args {
  const int8_t* A; const float* sa; const int8_t* B; const float* sw; const float* bias;
  void* out; float* out_scale; int Mp, N, K;  // K in elements
  void* kc; void* vc; const float2* cs;      // EPI_ROPE: K/V cache rows and (cos, sin) [Mp][128]
  int Mv;                                    // valid rows (<= Mp): m16 fragments wholly past Mv are skipped
  int Mt;                                    // rows covered by tiles (<= Mp, 0: Mp); Mp stays the scale stride
};

// smem: per stage A [BM][128 B] + B [BN][128 B] + sa [GPS][BM] floats
// Tiles: BM = WARPS_M * 64 rows (2 -> 128 rows, 3 stages; 3 -> 192 rows, 2 stages), BN = 128, 8 or 12 warps.
// WARPS_M = 12 selects a 12 x 1 warp layout over 192 x 128 (each warp: 16 rows x all 128 columns)
template <int BITS, int GROUP, int EPI, int WARPS_M, int STAGES, int BK, int BN = 128>
__global__ void __launch_bounds__(WARPS_M == 12 ? 384 : WARPS_M * 128, 1) igemm_kernel(Args p) {
  constexpr int WARPS_N = WARPS_M == 12 ? 1 : 4, BM = WARPS_M == 12 ? 192 : WARPS_M * 64;
  constexpr int THREADS = WARPS_M * WARPS_N * 32;
  constexpr int CH = BK / 16;  // 16-byte chunks per smem row (8 or 4)
  constexpr int WM = BM / WARPS_M / 16;  // m16 tiles per warp
  constexpr int WN = BN / WARPS_N / 8;   // n8 tiles per warp
  static_assert(WN % 2 == 0, "B ldmatrix.x4 loads n8 tile pairs");
  constexpr int EPB = 8 / BITS;                  // elements per byte
  constexpr int KSTEP_B = 32;                    // bytes of K per mma
  // GROUP == 0: one activation scale per row (int4 producers with a full-row Hadamard): the k-loop accumulates in
  // s32 with no per-group fold, and the row scale is applied in the epilogue
  constexpr bool ROWS = GROUP == 0;
  constexpr int GROUP_B = (ROWS ? 64 : GROUP) / EPB;  // bytes per scale group
  constexpr int KSG = GROUP_B / KSTEP_B;         // mma k-steps per group
  constexpr int GPS = BK / GROUP_B;              // groups per stage
  static_assert(KSG >= 1 && GPS >= 1, "group must be 32..128 bytes");
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, S_BYTES = ROWS ? 0 : GPS * BM * 4;
  constexpr int STAGE_BYTES = A_BYTES + B_BYTES + S_BYTES;

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WARPS_N, wn = warp % WARPS_N;
  const int ntile = blockIdx.y;  // M-fastest raster: the M tiles of one weight tile run together (L2 reuse)
  const int m0 = blockIdx.x * BM, n0 = ntile * BN;
  const int Kb = p.K / EPB;  // bytes per row
  const int ktiles = Kb / BK;

  const int8_t* Ag = p.A + (size_t)m0 * Kb;
  const int8_t* Bg = p.B + (size_t)n0 * Kb;

  // per-thread copy plan, invariant across k-tiles: 32-bit global offsets and swizzled shared offsets
  constexpr int A_CP = BM * CH / THREADS;
  constexpr int B_CP = (BN * CH + THREADS - 1) / THREADS;
  static_assert(BM * CH % THREADS == 0, "A copy split");
  int a_go[A_CP];
  uint32_t a_so[A_CP];
#pragma unroll
  for (int i = 0; i < A_CP; i++) {
    int c = tid + i * THREADS, r = c / CH, ch = c % CH;
    a_go[i] = r * Kb + ch * 16;
    a_so[i] = r * BK + (swz(r, ch, CH) << 4);
  }
  int b_go[B_CP];
  uint32_t b_so[B_CP];
#pragma unroll
  for (int i = 0; i < B_CP; i++) {
    int c = min(tid + i * THREADS, BN * CH - 1), r = c / CH, ch = c % CH;
    b_go[i] = r * Kb + ch * 16;
    b_so[i] = A_BYTES + r * BK + (swz(r, ch, CH) << 4);
  }
  const bool s_on = !ROWS && tid < GPS * BM / 4;
  const int s_go = s_on ? (tid / (BM / 4)) * p.Mp + m0 + (tid % (BM / 4)) * 4 : 0;
  const uint32_t s_so = A_BYTES + B_BYTES + (s_on ? ((tid / (BM / 4)) * BM + (tid % (BM / 4)) * 4) * 4 : 0);
  const uint32_t smem0 = smem_u32(smem);

  auto load_stage = [&](int kt, int s) {
    const uint32_t base = smem0 + s * STAGE_BYTES;
    const int8_t* Ak = Ag + kt * BK;
    const int8_t* Bk = Bg + kt * BK;
#pragma unroll
    for (int i = 0; i < A_CP; i++) cp_async16(base + a_so[i], Ak + a_go[i]);
#pragma unroll
    for (int i = 0; i < B_CP; i++)
      if (BN * CH % THREADS == 0 || tid + i * THREADS < BN * CH) cp_async16(base + b_so[i], Bk + b_go[i]);
    if (s_on) cp_async16(base + s_so, p.sa + (size_t)kt * GPS * p.Mp + s_go);
  };

  float accf[WM][WN][4];
  int accr[ROWS ? WM : 1][ROWS ? WN : 1][4];  // ROWS: s32 accumulators over the whole K
#pragma unroll
  for (int i = 0; i < WM; i++)
#pragma unroll
    for (int j = 0; j < WN; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        accf[i][j][e] = 0.f;
        if constexpr (ROWS) accr[i][j][e] = 0;
      }

  // int4: mbarrier pipeline. Every slot is filled up front; full[s] completes when all threads' copies of the slot
  // landed, empty[s] when all warps finished reading it. A slot is refilled one k-tile after it was consumed, so
  // warps may drift apart by a k-tile instead of meeting at a CTA barrier every k-tile.
#ifndef IG_MBAR8
#define IG_MBAR8 0
#endif
  constexpr bool MB = IG_MBAR && (BITS == 4 || IG_MBAR8);
  __shared__ __align__(8) uint64_t bars[2 * STAGES];
  const uint32_t bar0 = smem_u32(bars);
  if constexpr (MB) {
    if (tid < STAGES) {
      mbar_init(bar0 + tid * 8, THREADS);                        // full
      mbar_init(bar0 + (STAGES + tid) * 8, WARPS_M * WARPS_N);   // empty
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < STAGES; s++)
      if (s < ktiles) {
        load_stage(s, s);
        mbar_cp_arrive(bar0 + s * 8);
      }
  } else {
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
      if (s < ktiles) load_stage(s, s);
      cp_commit();
    }
  }

  // ldmatrix lane addressing (row within a 16-row tile, 16-byte chunk within a 32-byte k-step)
  const int a_row = lane & 15, a_ch = lane >> 4;
  const int b_row = (lane & 7) + ((lane >> 4) << 3), b_ch = (lane >> 3) & 1;
  const int gid = lane >> 2;

  // ldmatrix offsets within a stage. Tile row bases are multiples of 8, so the XOR swizzle of chunk (kc + ch) only
  // depends on lane bits: offset = lane base + tile offset + ((kc << 4) ^ lane xor), kc compile-time.
  const int a_x = CH == 8 ? (a_row & 7) : ((a_row >> 1) & 3);
  const int b_x = CH == 8 ? (b_row & 7) : ((b_row >> 1) & 3);
  const uint32_t a_lane = (wm * (BM / WARPS_M) + a_row) * BK, a_xs = (uint32_t)(a_ch ^ a_x) << 4;
  const uint32_t b_lane = A_BYTES + (wn * (BN / WARPS_N) + b_row) * BK, b_xs = (uint32_t)(b_ch ^ b_x) << 4;
  const int srow = wm * (BM / WARPS_M) + gid;
  // m16 fragments of this warp that hold valid rows (padding rows are zero: skipping them is exact)
  // (int4 only: in the int8 instantiations the extra branches cost more than they save)
  const int live = BITS == 4 ? min(WM, max(0, (p.Mv - (m0 + wm * (BM / WARPS_M)) + 15) / 16)) : WM;
  auto compute = [&](int s_cur) {
    const uint8_t* st = smem + s_cur * STAGE_BYTES;
    const uint32_t a_s = smem_u32(st), b_s = smem_u32(st + A_BYTES);
    const float* s_s = reinterpret_cast<const float*>(st + A_BYTES + B_BYTES);
    if constexpr (ROWS) {
#pragma unroll
      for (int g = 0; g < GPS; g++) {
        uint32_t af[WM][4], bf[WN][2];
        const uint32_t ka = ((uint32_t)(g * 2) << 4) ^ a_xs, kb = ((uint32_t)(g * 2) << 4) ^ b_xs;
#pragma unroll
        for (int i = 0; i < WM; i++)
          if (i < live) ldsm_x4(a_s + a_lane + i * 16 * BK + ka, af[i][0], af[i][1], af[i][2], af[i][3]);
#pragma unroll
        for (int j = 0; j < WN; j += 2)
          ldsm_x4(a_s + b_lane + j * 8 * BK + kb, bf[j][0], bf[j][1], bf[j + 1][0], bf[j + 1][1]);
#pragma unroll
        for (int i = 0; i < WM; i++)
          if (i < live)
#pragma unroll
            for (int j = 0; j < WN; j++) mma_int<BITS>(accr[i][j], af[i], bf[j]);
      }
      return;
    } else if constexpr (KSG == 1) {
#pragma unroll
      for (int g = 0; g < GPS; g++) {
        uint32_t af[WM][4], bf[WN][2];
        const uint32_t ka = ((uint32_t)(g * 2) << 4) ^ a_xs, kb = ((uint32_t)(g * 2) << 4) ^ b_xs;
#pragma unroll
        for (int i = 0; i < WM; i++)
          if (i < live) ldsm_x4(a_s + a_lane + i * 16 * BK + ka, af[i][0], af[i][1], af[i][2], af[i][3]);
#pragma unroll
        for (int j = 0; j < WN; j += 2)
          ldsm_x4(a_s + b_lane + j * 8 * BK + kb, bf[j][0], bf[j][1], bf[j + 1][0], bf[j + 1][1]);
#pragma unroll
        for (int i = 0; i < WM; i++) {
          if (i >= live) continue;
          const float s0 = s_s[g * BM + srow + i * 16], s1 = s_s[g * BM + srow + i * 16 + 8];
#pragma unroll
          for (int j = 0; j < WN; j++) {
            int d[4];
            mma_int_c<BITS>(d, af[i], bf[j], MAGIC_I);
#ifdef NOFOLD
            accf[i][j][0] += __int_as_float(d[0]); accf[i][j][1] += __int_as_float(d[1]);
            accf[i][j][2] += __int_as_float(d[2]); accf[i][j][3] += __int_as_float(d[3]);
            continue;
#endif
            accf[i][j][0] = fmaf(__int_as_float(d[0]) - MAGIC, s0, accf[i][j][0]);
            accf[i][j][1] = fmaf(__int_as_float(d[1]) - MAGIC, s0, accf[i][j][1]);
            accf[i][j][2] = fmaf(__int_as_float(d[2]) - MAGIC, s1, accf[i][j][2]);
            accf[i][j][3] = fmaf(__int_as_float(d[3]) - MAGIC, s1, accf[i][j][3]);
          }
        }
      }
      return;
    }
#pragma unroll
    for (int g = 0; g < GPS; g++) {
      int acci[WM][WN][4];
#pragma unroll
      for (int i = 0; i < WM; i++)
#pragma unroll
        for (int j = 0; j < WN; j++)
#pragma unroll
          for (int e = 0; e < 4; e++) acci[i][j][e] = MAGIC_I;
#pragma unroll
      for (int ks = 0; ks < KSG; ks++) {
        const int kc = (g * KSG + ks) * 2;  // first 16-byte chunk of this k-step
        const uint32_t ka = ((uint32_t)kc << 4) ^ a_xs, kb = ((uint32_t)kc << 4) ^ b_xs;
        uint32_t af[WM][4], bf[WN][2];
#pragma unroll
        for (int i = 0; i < WM; i++)
          if (i < live) ldsm_x4(a_s + a_lane + i * 16 * BK + ka, af[i][0], af[i][1], af[i][2], af[i][3]);
#pragma unroll
        for (int j = 0; j < WN; j += 2)
          ldsm_x4(a_s + b_lane + j * 8 * BK + kb, bf[j][0], bf[j][1], bf[j + 1][0], bf[j + 1][1]);
#pragma unroll
        for (int i = 0; i < WM; i++)
          if (i < live)
#pragma unroll
            for (int j = 0; j < WN; j++) mma_int<BITS>(acci[i][j], af[i], bf[j]);
      }
#pragma unroll
      for (int i = 0; i < WM; i++) {
        if (i >= live) continue;
        int r = wm * (BM / WARPS_M) + i * 16 + gid;
        float s0 = s_s[g * BM + r], s1 = s_s[g * BM + r + 8];
#pragma unroll
        for (int j = 0; j < WN; j++) {
          accf[i][j][0] = fmaf(__int_as_float(acci[i][j][0]) - MAGIC, s0, accf[i][j][0]);
          accf[i][j][1] = fmaf(__int_as_float(acci[i][j][1]) - MAGIC, s0, accf[i][j][1]);
          accf[i][j][2] = fmaf(__int_as_float(acci[i][j][2]) - MAGIC, s1, accf[i][j][2]);
          accf[i][j][3] = fmaf(__int_as_float(acci[i][j][3]) - MAGIC, s1, accf[i][j][3]);
        }
      }
    }
  };
  if constexpr (MB) {
    int slot = 0, ph = 0;  // slot / phase parity of tile kt
    for (int kt = 0; kt < ktiles; kt++) {
      mbar_wait(bar0 + slot * 8, ph);
      compute(slot);
      __syncwarp();
      if (lane == 0) mbar_arrive(bar0 + (STAGES + slot) * 8);
      // refill the slot of tile kt - 1 with tile kt - 1 + STAGES once every warp is done with tile kt - 1
      if (kt >= 1 && kt - 1 + STAGES < ktiles) {
        const int ps = slot == 0 ? STAGES - 1 : slot - 1, pph = slot == 0 ? ph ^ 1 : ph;
        mbar_wait(bar0 + (STAGES + ps) * 8, pph);
        load_stage(kt - 1 + STAGES, ps);
        mbar_cp_arrive(bar0 + ps * 8);
      }
      if (++slot == STAGES) slot = 0, ph ^= 1;
    }
  } else {
    int s_rd = 0, s_wr = STAGES - 1;
    for (int kt = 0; kt < ktiles; kt++) {
      cp_wait<STAGES - 2>();
#ifndef NOSYNC
      __syncthreads();
#endif
      int nk = kt + STAGES - 1;
#ifndef NOLOAD
      if (nk < ktiles) load_stage(nk, s_wr);
#endif
      cp_commit();
      s_wr = s_wr + 1 == STAGES ? 0 : s_wr + 1;
      const int s_cur = s_rd;
      s_rd = s_rd + 1 == STAGES ? 0 : s_rd + 1;
      compute(s_cur);
    }
  }
  cp_wait<0>();
  __syncthreads();

  // ---------------------------------------------------------------------------------------------- epilogue
  if constexpr (ROWS) {
#pragma unroll
    for (int i = 0; i < WM; i++) {
      const int r = m0 + wm * (BM / WARPS_M) + i * 16 + gid;
      const float s0 = p.sa[r], s1 = p.sa[r + 8];
#pragma unroll
      for (int j = 0; j < WN; j++) {
        accf[i][j][0] = (float)accr[i][j][0] * s0;
        accf[i][j][1] = (float)accr[i][j][1] * s0;
        accf[i][j][2] = (float)accr[i][j][2] * s1;
        accf[i][j][3] = (float)accr[i][j][3] * s1;
      }
    }
  }
  const int tig = lane & 3;
  float sw[WN][2], bs[WN][2];
#pragma unroll
  for (int j = 0; j < WN; j++) {
    int c = n0 + wn * (BN / WARPS_N) + j * 8 + tig * 2;
    sw[j][0] = p.sw[c];
    sw[j][1] = p.sw[c + 1];
    bs[j][0] = p.bias ? p.bias[c] : 0.f;
    bs[j][1] = p.bias ? p.bias[c + 1] : 0.f;
  }
  if constexpr (EPI == EPI_ROPE) {
#pragma unroll
    for (int i = 0; i < WM; i++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int r = m0 + wm * (BM / WARPS_M) + i * 16 + gid + h * 8;
#pragma unroll
        for (int j = 0; j < WN; j += 2) {
          const int pc = n0 + wn * (BN / WARPS_N) + j * 8;  // permuted column of the first-half tile
          const int hb = pc / 256, d = (pc % 256) / 16 * 8 + tig * 2;  // head block, dim in [0, 128)
          float x1[2], x2[2];
#pragma unroll
          for (int e = 0; e < 2; e++) {
            x1[e] = accf[i][j][2 * h + e] * sw[j][e];
            x2[e] = accf[i][j + 1][2 * h + e] * sw[j + 1][e];
          }
          if (hb == 9) {  // v: no rotation
            __half* v = reinterpret_cast<__half*>(p.vc) + (size_t)r * 256;
            *reinterpret_cast<__half2*>(v + d) = __floats2half2_rn(x1[0], x1[1]);
            *reinterpret_cast<__half2*>(v + d + 128) = __floats2half2_rn(x2[0], x2[1]);
          } else {
            const float2 c0 = p.cs[(size_t)r * 128 + d], c1 = p.cs[(size_t)r * 128 + d + 1];
            float o1a = x1[0] * c0.x - x2[0] * c0.y, o2a = x2[0] * c0.x + x1[0] * c0.y;
            float o1b = x1[1] * c1.x - x2[1] * c1.y, o2b = x2[1] * c1.x + x1[1] * c1.y;
            if (hb == 8) {
              __half* k = reinterpret_cast<__half*>(p.kc) + (size_t)r * 256;
              *reinterpret_cast<__half2*>(k + d) = __floats2half2_rn(o1a, o1b);
              *reinterpret_cast<__half2*>(k + d + 128) = __floats2half2_rn(o2a, o2b);
            } else {
              __half* q = reinterpret_cast<__half*>(p.out) + (size_t)r * 2048 + hb * 256;
              *reinterpret_cast<__half2*>(q + d) = __floats2half2_rn(o1a * 0.0625f, o1b * 0.0625f);
              *reinterpret_cast<__half2*>(q + d + 128) = __floats2half2_rn(o2a * 0.0625f, o2b * 0.0625f);
            }
          }
        }
      }
  } else if constexpr (EPI == EPI_F16 || EPI == EPI_RESID) {
#pragma unroll
    for (int i = 0; i < WM; i++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        int r = m0 + wm * (BM / WARPS_M) + i * 16 + gid + h * 8;
#pragma unroll
        for (int j = 0; j < WN; j++) {
          int c = n0 + wn * (BN / WARPS_N) + j * 8 + tig * 2;
          float v0 = accf[i][j][2 * h] * sw[j][0] + bs[j][0];
          float v1 = accf[i][j][2 * h + 1] * sw[j][1] + bs[j][1];
          if constexpr (EPI == EPI_F16) {
            reinterpret_cast<__half2*>(p.out)[((size_t)r * p.N + c) >> 1] = __floats2half2_rn(v0, v1);
          } else {
            float2* x = reinterpret_cast<float2*>(reinterpret_cast<float*>(p.out) + (size_t)r * p.N + c);
            float2 o = *x;
            o.x += v0;
            o.y += v1;
            *x = o;
          }
        }
      }
  } else if constexpr (EPI == EPI_GELU_Q4 || EPI == EPI_GEGLU_Q4) {
    constexpr bool GEGLU = EPI == EPI_GEGLU_Q4;
    constexpr int OC = GEGLU ? BN / 2 : BN;  // output columns of this tile
    if constexpr (WARPS_N == 1 && BN == 128) {
      // 12 x 1 layout: each warp holds 16 rows x the tile's 128 GEMM columns. A lane holds, per row (gid, gid + 8)
      // and per 64-feature output group, 16 features b = hi3 * 8 + tig * 2 + e (hi3: 3 feature bits held in
      // registers), so the Hadamard-64 is 4 local butterfly stages and 2 quad shuffles: no staging, no barrier.
      //   GEGLU: 64 features, n8 tiles J = w4*4 + q*2 (gate) and J + 1 (up), b = w4*16 + q*8 + tig*2 + e
      //   GELU : 128 features = 2 groups, n8 tile j: group j / 8, b = (j % 8) * 8 + tig*2 + e
      constexpr int NG = GEGLU ? 1 : 2;  // 64-feature groups per tile row
      const int ONB = (GEGLU ? p.N / 2 : p.N) / 2;  // output row bytes
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int r = m0 + wm * 16 + gid + h * 8;
#pragma unroll
        for (int g = 0; g < NG; g++) {
          float v[16];  // index L = e | b3 << 1 | b4 << 2 | b5 << 3 (feature bits 0, 3, 4, 5)
#pragma unroll
          for (int hi3 = 0; hi3 < 8; hi3++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
              float o;
              if constexpr (GEGLU) {
                const int J = (hi3 >> 1) * 4 + (hi3 & 1) * 2;  // w4 = hi3 >> 1, q = hi3 & 1
                const float gg = accf[0][J][2 * h + e] * sw[J][e] + bs[J][e];
                const float u = accf[0][J + 1][2 * h + e] * sw[J + 1][e] + bs[J + 1][e];
                o = gelu_tanh(gg) * u;
              } else {
                const int j = g * 8 + hi3;
                o = gelu_tanh(accf[0][j][2 * h + e] * sw[j][e] + bs[j][e]);
              }
              v[e | hi3 << 1] = o;
            }
          // butterfly stages in feature-bit order 0..5 (same float operation order as the staged fwht64)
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
              const float o = __shfl_xor_sync(0xffffffff, v[L], hl);
              v[L] = hi ? o - v[L] : v[L] + o;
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
          const float inv = mx > 0.f ? 7.f / mx : 0.f;
          uint8_t* orow = reinterpret_cast<uint8_t*>(p.out) + (size_t)r * ONB + ntile * (OC / 2) + g * 32;
#pragma unroll
          for (int hi3 = 0; hi3 < 8; hi3++) {
            const int lo = max(-8, min(7, __float2int_rn(v[0 | hi3 << 1] * inv)));
            const int hi = max(-8, min(7, __float2int_rn(v[1 | hi3 << 1] * inv)));
            orow[hi3 * 4 + tig] = (uint8_t)((lo & 0xF) | (hi & 0xF) << 4);
          }
          if (tig == 0) p.out_scale[(size_t)(ntile * NG + g) * p.Mp + r] = mx / 7.f;
        }
      }
      return;
    }
    // stage the tile's outputs in shared memory, then one warp per row: Hadamard-64, int4, pack
    constexpr int OCP = OC + 4;              // padded row (floats)
    float* tile = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int i = 0; i < WM; i++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        int rl = wm * (BM / WARPS_M) + i * 16 + gid + h * 8;
        if constexpr (GEGLU) {
#pragma unroll
          for (int j = 0; j < WN; j += 2)
#pragma unroll
            for (int e = 0; e < 2; e++) {
              float g = accf[i][j][2 * h + e] * sw[j][e] + bs[j][e];
              float u = accf[i][j + 1][2 * h + e] * sw[j + 1][e] + bs[j + 1][e];
              tile[rl * OCP + wn * (OC / WARPS_N) + (j / 2) * 8 + tig * 2 + e] = gelu_tanh(g) * u;
            }
        } else {
#pragma unroll
          for (int j = 0; j < WN; j++)
#pragma unroll
            for (int e = 0; e < 2; e++)
              tile[rl * OCP + wn * (OC / WARPS_N) + j * 8 + tig * 2 + e] =
                  gelu_tanh(accf[i][j][2 * h + e] * sw[j][e] + bs[j][e]);
        }
      }
    __syncthreads();
    constexpr int VPL = OC / 32, NWARPS = WARPS_M * WARPS_N;
    const int ONB = (GEGLU ? p.N / 2 : p.N) / 2;  // output row bytes
    // RU rows per warp at a time: the shuffle chains of independent rows interleave (latency-bound otherwise)
    constexpr int RPW = BM / NWARPS, RU = RPW % 4 == 0 ? 4 : 1;
    for (int it = 0; it < RPW; it += RU) {
      float v[RU][VPL];
#pragma unroll
      for (int u = 0; u < RU; u++)
#pragma unroll
        for (int e = 0; e < VPL; e++) v[u][e] = tile[(warp + (it + u) * NWARPS) * OCP + lane * VPL + e];
#pragma unroll
      for (int u = 0; u < RU; u++) fwht64<VPL>(v[u]);
#pragma unroll
      for (int u = 0; u < RU; u++) {
        float sc;
        uint32_t pk = quant4<VPL>(v[u], sc);
        const int r = m0 + warp + (it + u) * NWARPS;
        uint8_t* orow = reinterpret_cast<uint8_t*>(p.out) + (size_t)r * ONB + ntile * (OC / 2);
        if constexpr (VPL == 2) orow[lane] = (uint8_t)pk;
        else *reinterpret_cast<uint16_t*>(orow + lane * 2) = (uint16_t)pk;
        if ((lane % (64 / VPL)) == 0) p.out_scale[(size_t)(ntile * (OC / 64) + lane / (64 / VPL)) * p.Mp + r] = sc;
      }
    }
  } else {
    // quantizing epilogues: per row, absmax over this block's output columns (4 N-warps) -> int8
    constexpr bool GEGLU = EPI == EPI_GEGLU_Q8;
    constexpr int OUT_COLS = GEGLU ? BN / 2 : BN;
    float* red = reinterpret_cast<float*>(smem);  // [BM] row maxima
    for (int r = tid; r < BM; r += THREADS) red[r] = 0.f;
    __syncthreads();
    float v[WM][GEGLU ? WN / 2 : WN][4];
#pragma unroll
    for (int i = 0; i < WM; i++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        float mx = 0.f;
        if constexpr (GEGLU) {
#pragma unroll
          for (int j = 0; j < WN; j += 2)
#pragma unroll
            for (int e = 0; e < 2; e++) {
              float g = accf[i][j][2 * h + e] * sw[j][e] + bs[j][e];
              float u = accf[i][j + 1][2 * h + e] * sw[j + 1][e] + bs[j + 1][e];
              float o = gelu_tanh(g) * u;
              v[i][j / 2][2 * h + e] = o;
              mx = fmaxf(mx, fabsf(o));
            }
        } else {
#pragma unroll
          for (int j = 0; j < WN; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
              float o = gelu_tanh(accf[i][j][2 * h + e] * sw[j][e] + bs[j][e]);
              v[i][j][2 * h + e] = o;
              mx = fmaxf(mx, fabsf(o));
            }
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        if (tig == 0) atomicMax(reinterpret_cast<int*>(red) + wm * (BM / WARPS_M) + i * 16 + gid + h * 8, __float_as_int(mx));
      }
    __syncthreads();
    const int ON = GEGLU ? p.N / 2 : p.N;
#pragma unroll
    for (int i = 0; i < WM; i++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        int rl = wm * (BM / WARPS_M) + i * 16 + gid + h * 8, r = m0 + rl;
        float mx = red[rl];
        float inv = mx > 0.f ? 127.f / mx : 0.f;
        if (wn == 0 && tig == 0) p.out_scale[(size_t)ntile * p.Mp + r] = mx / 127.f;
#pragma unroll
        for (int j = 0; j < (GEGLU ? WN / 2 : WN); j++) {
          int c = ntile * OUT_COLS + wn * (OUT_COLS / WARPS_N) + j * 8 + tig * 2;
          int q0 = __float2int_rn(v[i][j][2 * h] * inv), q1 = __float2int_rn(v[i][j][2 * h + 1] * inv);
          uint16_t pk = (uint16_t)(uint8_t)(int8_t)q0 | ((uint16_t)(uint8_t)(int8_t)q1 << 8);
          *reinterpret_cast<uint16_t*>(reinterpret_cast<int8_t*>(p.out) + (size_t)r * ON + c) = pk;
        }
      }
  }
}

template <int BITS, int GROUP, int EPI, int WARPS_M, int STAGES, int BK, int BN = 128>
int launch(const Args& a, cudaStream_t st) {
  constexpr int EPB = 8 / BITS, GPS = BK / ((GROUP ? GROUP : 64) / EPB), BM = WARPS_M == 12 ? 192 : WARPS_M * 64;
  constexpr int THREADS = WARPS_M == 12 ? 384 : WARPS_M * 128;
  constexpr int pipe = STAGES * (BM * BK + BN * BK + (GROUP ? GPS * BM * 4 : 0));
  // the int4 gelu epilogues stage the output tile in the same shared memory
  constexpr int stage_out = (EPI == 4 || EPI == 5) && WARPS_M != 12 ? BM * ((EPI == 5 ? BN / 2 : BN) + 4) * 4 : 0;
  constexpr int smem = pipe > stage_out ? pipe : stage_out;
  static_assert(smem <= 99 * 1024, "smem");
  auto k = igemm_kernel<BITS, GROUP, EPI, WARPS_M, STAGES, BK, BN>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  const int mt = a.Mt ? a.Mt : a.Mp;
  if (mt % BM || a.N % BN || (a.K / EPB) % BK) return 1;
  dim3 grid(mt / BM, a.N / BN);
  k<<<grid, THREADS, smem, st>>>(a);
  return (int)cudaGetLastError();
}

// int4: 64-byte k-tiles, 4 stages; int8: 128-byte k-tiles (3 stages for 128-row tiles, 2 for 192-row tiles)
template <int BITS, int G, int E>
int dispatch(const Args& a, cudaStream_t st, bool big) {
  if constexpr (BITS == 4) {
#ifdef WIDE_N
    if (big && E == 5 && a.N % 256 == 0) return launch<BITS, G, E, 3, 3, 64, 256>(a, st);
#endif
    // 3 ring stages, not 4: the Gemma down GEMM runs 404 -> 374 us (smaller shared-memory carve-out, more L1)
#ifndef I4L12
#define I4L12 3  // 12 x 1 layout for these epilogues (bit 0: gelu.up epilogue, bit 1: residual epilogue)
#endif
#ifndef GU_ST
#define GU_ST 4  // gate/up (12 x 1, per-row): 4 stages 556 us, 3 stages 578 us
#endif
    if (big && G == 0 && E == 5) return launch<BITS, G, E, 12, GU_ST, 64>(a, st);
#ifndef L12_ST
#define L12_ST 3
#endif
    if (big && (((I4L12 & 1) && (E == 5 || E == 4)) || ((I4L12 & 2) && E == 1))) return launch<BITS, G, E, 12, L12_ST, 64>(a, st);
    return big ? launch<BITS, G, E, 3, 3, 64>(a, st) : launch<BITS, G, E, 2, 3, 64>(a, st);
  }
  else return big ? launch<BITS, G, E, 3, 2, 128>(a, st) : launch<BITS, G, E, 2, 3, 128>(a, st);
}

// ------------------------------------------------------------------------------------------- norm + quantize
// One warp per row. mode 0: LayerNorm(w, b), 1: RMSNorm with (1 + w), 2: none (f16 input). Writes int8 and
// per-(row, GROUP) scales [K/GROUP, Mp]. Input x: f32 [Mp, K] (modes 0/1) or f16 (mode 2). K <= 4096, K % 128 == 0.
template <int MODE, int GROUP, int NV>
__global__ void __launch_bounds__(256) norm_quant_kernel(const void* __restrict__ xin, const float* __restrict__ w, const float* __restrict__ b,
                                  int8_t* __restrict__ out, float* __restrict__ scale, int M, int Mp, int K, float eps) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= Mp) return;
  constexpr int MAXV = NV;  // float4 per lane (K / 128)
  float4 v[MAXV];
  constexpr int nv = NV;
  if (row >= M) {  // padded rows: zeros
    for (int i = 0; i < nv; i++)
      reinterpret_cast<int*>(out + (size_t)row * K)[i * 32 + lane] = 0;
    for (int g = lane; g < K / GROUP; g += 32) scale[(size_t)g * Mp + row] = 0.f;
    return;
  }
  float s = 0.f, s2 = 0.f;
#pragma unroll
  for (int i = 0; i < MAXV; i++)
    if (i < nv) {
      if (MODE == 2) {
        const __half2* xr = reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(xin) + (size_t)row * K);
        float2 a = __half22float2(xr[(i * 32 + lane) * 2]), c = __half22float2(xr[(i * 32 + lane) * 2 + 1]);
        v[i] = make_float4(a.x, a.y, c.x, c.y);
      } else {
        v[i] = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(xin) + (size_t)row * K)[i * 32 + lane];
      }
      s += v[i].x + v[i].y + v[i].z + v[i].w;
      s2 += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
    }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    s += __shfl_xor_sync(0xffffffff, s, o);
    s2 += __shfl_xor_sync(0xffffffff, s2, o);
  }
  float mu = 0.f, rs = 1.f;
  if (MODE == 0) {
    mu = s / K;
    rs = rsqrtf(fmaxf(s2 / K - mu * mu, 0.f) + eps);
  } else if (MODE == 1) {
    rs = rsqrtf(s2 / K + eps);
  }
#pragma unroll
  for (int i = 0; i < MAXV; i++)
    if (i < nv && MODE != 2) {
      int c = (i * 32 + lane) * 4;
      float4 ww = *reinterpret_cast<const float4*>(w + c);
      if (MODE == 0) {
        float4 bb = *reinterpret_cast<const float4*>(b + c);
        v[i] = make_float4((v[i].x - mu) * rs * ww.x + bb.x, (v[i].y - mu) * rs * ww.y + bb.y,
                           (v[i].z - mu) * rs * ww.z + bb.z, (v[i].w - mu) * rs * ww.w + bb.w);
      } else {
        v[i] = make_float4(v[i].x * rs * (1.f + ww.x), v[i].y * rs * (1.f + ww.y), v[i].z * rs * (1.f + ww.z),
                           v[i].w * rs * (1.f + ww.w));
      }
    }
  // group g covers float4 indices with (i*32+lane)*4 in [g*GROUP, (g+1)*GROUP): lanes split by GROUP/4
  constexpr int LPG = GROUP / 4;  // lanes per group within one i
#pragma unroll
  for (int i = 0; i < MAXV; i++)
    if (i < nv) {
      float mx = fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w)));
#pragma unroll
      for (int o = 1; o < LPG; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
      float inv = mx > 0.f ? 127.f / mx : 0.f;
      int g = (i * 32 + lane) * 4 / GROUP;
      if ((lane % LPG) == 0) scale[(size_t)g * Mp + row] = mx / 127.f;
      char4 q = make_char4(__float2int_rn(v[i].x * inv), __float2int_rn(v[i].y * inv), __float2int_rn(v[i].z * inv),
                           __float2int_rn(v[i].w * inv));
      reinterpret_cast<char4*>(out + (size_t)row * K)[i * 32 + lane] = q;
    }
}

// One warp per row: LayerNorm (mode 0) / RMSNorm (mode 1) -> Hadamard-64 per group -> int4 (2 per byte),
// per-(row, 64) scales [K/64, Mp].
template <int MODE, int NV, int HB = 64>
__global__ void __launch_bounds__(256) norm_quant4_kernel(const float* __restrict__ xin, const float* __restrict__ w, const float* __restrict__ b,
                                   uint8_t* __restrict__ out, float* __restrict__ scale, int M, int Mp, int K, int Kp,
                                   float eps) {
  // K: normalized width; Kp >= K: output width (columns [K, Kp) are zero, for 256-element GEMM k-tiles)
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= Mp) return;
  constexpr int MAXV = NV;
  constexpr int nv = NV;
  uint8_t* orow = out + (size_t)row * Kp / 2;
  for (int c = K / 2 + lane * 2; c < Kp / 2; c += 64) *reinterpret_cast<uint16_t*>(orow + c) = 0;
  if (HB == 64)
    for (int g = K / 64 + lane; g < Kp / 64; g += 32) scale[(size_t)g * Mp + row] = 0.f;
  if (row >= M) {
    for (int i = 0; i < nv; i++) reinterpret_cast<uint16_t*>(orow)[i * 32 + lane] = 0;
    if (HB == 64)
      for (int g = lane; g < K / 64; g += 32) scale[(size_t)g * Mp + row] = 0.f;
    else if (lane == 0)
      scale[row] = 0.f;
    return;
  }
  float4 v[MAXV];
  float s = 0.f, s2 = 0.f;
#pragma unroll
  for (int i = 0; i < MAXV; i++)
    if (i < nv) {
      if (MODE == 2) {  // f16 input, no normalization
        const __half2* xr = reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(xin) + (size_t)row * K);
        const float2 a = __half22float2(xr[(i * 32 + lane) * 2]), c = __half22float2(xr[(i * 32 + lane) * 2 + 1]);
        v[i] = make_float4(a.x, a.y, c.x, c.y);
      } else {
        v[i] = reinterpret_cast<const float4*>(xin + (size_t)row * K)[i * 32 + lane];
      }
      s += v[i].x + v[i].y + v[i].z + v[i].w;
      s2 += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
    }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    s += __shfl_xor_sync(0xffffffff, s, o);
    s2 += __shfl_xor_sync(0xffffffff, s2, o);
  }
  float mu = 0.f, rs = 1.f;
  if (MODE == 2) {
  } else if (MODE == 0) {
    mu = s / K;
    rs = rsqrtf(fmaxf(s2 / K - mu * mu, 0.f) + eps);
  } else {
    rs = rsqrtf(s2 / K + eps);
  }
#pragma unroll
  for (int i = 0; i < MAXV; i++)
    if (i < nv) {
      int c = (i * 32 + lane) * 4;
      float f[4];
      if (MODE == 2) {
        f[0] = v[i].x; f[1] = v[i].y; f[2] = v[i].z; f[3] = v[i].w;
      } else if (MODE == 0) {
        float4 ww = *reinterpret_cast<const float4*>(w + c);
        float4 bb = *reinterpret_cast<const float4*>(b + c);
        f[0] = (v[i].x - mu) * rs * ww.x + bb.x; f[1] = (v[i].y - mu) * rs * ww.y + bb.y;
        f[2] = (v[i].z - mu) * rs * ww.z + bb.z; f[3] = (v[i].w - mu) * rs * ww.w + bb.w;
      } else {
        float4 ww = *reinterpret_cast<const float4*>(w + c);
        f[0] = v[i].x * rs * (1.f + ww.x); f[1] = v[i].y * rs * (1.f + ww.y);
        f[2] = v[i].z * rs * (1.f + ww.z); f[3] = v[i].w * rs * (1.f + ww.w);
      }
      fwht64<4>(f);
      if constexpr (HB == 64) {
        float sc;
        uint32_t pk = quant4<4>(f, sc);
        reinterpret_cast<uint16_t*>(orow)[i * 32 + lane] = (uint16_t)pk;
        if ((lane & 15) == 0) scale[(size_t)(c / 64) * Mp + row] = sc;
      } else {
        v[i] = make_float4(f[0], f[1], f[2], f[3]);
      }
    }
  if constexpr (HB != 64) {
    // HB = 2048: H_2048 = H_32 (over the 64-blocks a = 2i + lane/16) x H_64 (done above): H_16 across this lane's i,
    // then H_2 across lane bit 4; 1/sqrt(32) completes the orthonormal scaling. HB = 128: H_128 = H_2 (lane bit 4) x
    // H_64 per i, 1/sqrt(2). Then one int4 scale per row.
    static_assert(HB == 128 || NV == 16, "full-row Hadamard: K = 2048");
#pragma unroll
    for (int h = 1; h < (HB == 2048 ? 16 : 1); h <<= 1)
#pragma unroll
      for (int i = 0; i < 16; i++)
        if (!(i & h)) {
          float4 a = v[i], bq = v[i + h];
          v[i] = make_float4(a.x + bq.x, a.y + bq.y, a.z + bq.z, a.w + bq.w);
          v[i + h] = make_float4(a.x - bq.x, a.y - bq.y, a.z - bq.z, a.w - bq.w);
        }
    const bool hi = lane & 16;
    const float r32 = HB == 2048 ? 0.17677669529663687f : 0.7071067811865476f;  // 1 / sqrt(32), 1 / sqrt(2)
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < NV; i++) {
      float4 o;
      o.x = __shfl_xor_sync(0xffffffff, v[i].x, 16);
      o.y = __shfl_xor_sync(0xffffffff, v[i].y, 16);
      o.z = __shfl_xor_sync(0xffffffff, v[i].z, 16);
      o.w = __shfl_xor_sync(0xffffffff, v[i].w, 16);
      v[i].x = (hi ? o.x - v[i].x : v[i].x + o.x) * r32;
      v[i].y = (hi ? o.y - v[i].y : v[i].y + o.y) * r32;
      v[i].z = (hi ? o.z - v[i].z : v[i].z + o.z) * r32;
      v[i].w = (hi ? o.w - v[i].w : v[i].w + o.w) * r32;
      mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    const float inv = mx > 0.f ? 7.f / mx : 0.f;
#pragma unroll
    for (int i = 0; i < NV; i++) {
      const float e[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
      uint32_t pk = 0;
#pragma unroll
      for (int k = 0; k < 4; k++) pk |= (uint32_t)(max(-8, min(7, __float2int_rn(e[k] * inv))) & 0xF) << (4 * k);
      reinterpret_cast<uint16_t*>(orow)[i * 32 + lane] = (uint16_t)pk;
    }
    if (lane == 0) scale[row] = mx / 7.f;
  }
}

}  // namespace

extern "C" {

// Gemma QKV with fused RoPE (EPI_ROPE): q -> out, k -> kc, v -> vc, cs = (cos, sin) per (row, dim)
int pf_igemm_rope(const void* A, const float* sa, const void* B, const float* sw, void* q, void* kc, void* vc,
                  const void* cs, int Mp, int N, int K, int Mv, int bits, cudaStream_t st) {
  Args a{(const int8_t*)A, sa, (const int8_t*)B, sw, nullptr, q, nullptr, Mp, N, K, kc, vc, (const float2*)cs, Mv, 0};
  // bits 4: int4 operands with one activation scale per row (full-row Hadamard producer)
  return bits == 4 ? dispatch<4, 0, 6>(a, st, Mp % 192 == 0) : dispatch<8, 128, 6>(a, st, Mp % 192 == 0);
}

int pf_norm_quant4(int mode, const float* x, const float* w, const float* b, void* out, float* scale, int M, int Mp,
                   int K, int Kp, float eps, int hb, cudaStream_t st) {
  dim3 blk(256), grid((Mp + 7) / 8);
  if (hb == 2048) {
    if (mode != 1 || K != 2048 || Kp != 2048) return -1;
    norm_quant4_kernel<1, 16, 2048><<<grid, blk, 0, st>>>(x, w, b, (uint8_t*)out, scale, M, Mp, K, Kp, eps);
    return (int)cudaGetLastError();
  }
  if (hb == 128) {
    if (mode != 0 || K != 1152) return -1;
    norm_quant4_kernel<0, 9, 128><<<grid, blk, 0, st>>>(x, w, b, (uint8_t*)out, scale, M, Mp, K, Kp, eps);
    return (int)cudaGetLastError();
  }
  if (mode == 0 && K == 1152) norm_quant4_kernel<0, 9><<<grid, blk, 0, st>>>(x, w, b, (uint8_t*)out, scale, M, Mp, K, Kp, eps);
  else if (mode == 1 && K == 2048) norm_quant4_kernel<1, 16><<<grid, blk, 0, st>>>(x, w, b, (uint8_t*)out, scale, M, Mp, K, Kp, eps);
  else if (mode == 0 && K == 2048) norm_quant4_kernel<0, 16><<<grid, blk, 0, st>>>(x, w, b, (uint8_t*)out, scale, M, Mp, K, Kp, eps);
  else if (mode == 1 && K == 1152) norm_quant4_kernel<1, 9><<<grid, blk, 0, st>>>(x, w, b, (uint8_t*)out, scale, M, Mp, K, Kp, eps);
  else if (mode == 2 && K == 1152) norm_quant4_kernel<2, 9><<<grid, blk, 0, st>>>(x, w, b, (uint8_t*)out, scale, M, Mp, K, Kp, eps);
  else return -1;
  return (int)cudaGetLastError();
}


// bits 8 (4: f16/resid only); group 128 or 64; epi as above; 192-row tiles when Mp % 192 == 0, else 128
int pf_igemm(int bits, int group, int epi, const void* A, const float* sa, const void* B, const float* sw,
             const float* bias, void* out, float* out_scale, int Mp, int N, int K, int Mv, int Mt, cudaStream_t st) {
  Args a{(const int8_t*)A, sa, (const int8_t*)B, sw, bias, out, out_scale, Mp, N, K, nullptr, nullptr, nullptr, Mv, Mt};
  const bool big = (Mt ? Mt : Mp) % 192 == 0;
#define L(BITS, G, E) if (bits == BITS && group == G && epi == E) return dispatch<BITS, G, E>(a, st, big);
  L(8, 128, 0) L(8, 128, 1) L(8, 128, 2) L(8, 128, 3) L(8, 128, 6) L(8, 64, 0) L(8, 64, 1) L(8, 64, 2) L(8, 64, 3)
  L(4, 64, 0) L(4, 64, 1) L(4, 64, 4) L(4, 64, 5) L(4, 0, 0) L(4, 0, 4) L(4, 0, 5) L(4, 128, 0) L(4, 128, 1) L(4, 128, 5)
#undef L
  return -1;
}

int pf_norm_quant(int mode, int group, const void* x, const float* w, const float* b, int8_t* out, float* scale,
                  int M, int Mp, int K, float eps, cudaStream_t st) {
  dim3 blk(256), grid((Mp + 7) / 8);
#define L(MO, G, NV) if (mode == MO && group == G && K == NV * 128) { norm_quant_kernel<MO, G, NV><<<grid, blk, 0, st>>>(x, w, b, out, scale, M, Mp, K, eps); return (int)cudaGetLastError(); }
  L(0, 128, 9) L(1, 128, 9) L(2, 128, 9) L(0, 128, 16) L(1, 128, 16) L(2, 128, 16)
#undef L
  return -1;
}

}  // extern "C"
