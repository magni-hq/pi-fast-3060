# pi-fast-3060 design: π0.5 on the RTX 3060 8 GB

Target: openpi `pi05_libero` (2 camera views at 224×224, ~525 prefix tokens, 10 flow-matching steps over a 10-token
action chunk) on the **RTX 3060 8 GB GDDR6** (GA106, SM86, 28 SMs, 128-bit bus). It has to
compute what openpi computes from the same checkpoint, checked against openpi JAX with fixed noise.

## The card

| | RTX 3060 8 GB | used in the roofline |
|---|---|---|
| SMs / boost | 28 / ~1.78 GHz | |
| DRAM | 128-bit GDDR6, 240 GB/s peak | **215 GB/s** achievable (to be measured) |
| L2 | 2–3 MB (to be measured) | too small to hold any stage's weights |
| tensor f16 → f16 / f16 → f32 | 51 / 25 TFLOPS (GeForce half-rate f32 accumulate) | |
| tensor s8 / s4 (`mma.sync`) | 102 / 203 TOPS | |
| FP8 / FP4 | none | |
| VRAM | 8 GB | |

GeForce Ampere runs f16 MMAs with f32 accumulation at half rate, so the 16-bit path tops out at 25 TFLOPS and int8
is 4× faster than it. There is no mixed s8×s4 MMA: W4A8 means dequantizing the int4 weights to int8 in registers and
running at the int8 rate.

## Work per frame

| stage | weights (params) | GEMM work | M (rows) |
|---|---|---|---|
| SigLIP So400m, 27 layers, 2 views | 411 M | 0.43 TOP | 512 |
| projector | 2.4 M | 5 GOP | 512 |
| Gemma-2B prefix, 18 layers (layer 17: K/V only) | 1.89 B | 1.98 TOP | ~525 |
| action expert Gemma-300M, 18 layers × 10 steps | 311 M, streamed 10× | 62 GOP | 10 |

The token embedding table (257 k × 2048, 1 GB in bf16) is not needed on the GPU: only the prompt's rows are read,
once per prompt.

## Roofline per stage (215 GB/s, peak tensor rates)

| stage | bf16 (f32 acc) | W8A8 int8 | W4A4 int4 | memory floor W8 / W4 |
|---|---|---|---|---|
| vision | 17 ms | **4.2 ms** compute | 2.1 ms compute | 1.9 / 1.0 ms |
| Gemma prefix | 79 ms | **19.5 ms** compute | 9.8 ms compute | 8.8 / 4.4 ms |
| decoder (10 steps) | 29 ms memory | 14.5 ms memory | — | **7.2 ms** (W4A16) |
| total | ~125 ms | ~33 ms (W4 decoder) | ~19 ms | |

Consequences:

- **Vision and prefix are compute-bound** (M ≈ 512: 1,050 int8 ops per weight byte vs a machine balance of 470).
  Weight precision only helps them if the *activations* go to the same narrow type: int8 activations halve the time
  vs f16, int4 activations halve it again. Weight-only int4 (W4A16) would make them slower than int8.
- **The decoder is pure bandwidth.** M = 10, 311 M weights re-read from DRAM every step because L2 holds ~1% of them.
  4-bit weights (W4A16, fp16 MMA) put the floor at 0.72 ms per step; the f16 MMA cost is negligible at M = 10.
  Everything else (barriers, activations, launch gaps) has to hide under the weight stream.
- **VRAM is not the constraint once quantized**: int8 vision + prefix ≈ 2.3 GB, int4 decoder ≈ 0.17 GB, KV and
  activations < 100 MB. The bf16 openpi model (≈ 7 GB with the embedding table) is what does not fit comfortably.

## Engine plan

1. **Decoder: one persistent kernel for all 10 steps** (28 blocks, one per SM, grid barrier between phases).
   Weights int4 with per-group fp16 scales, streamed by `cp.async` into a shared-memory ring that runs ahead of
   compute across phase and barrier boundaries (weights never depend on activations), dequantized to f16 in
   registers, `mma.sync.m16n8k16` with the 10 rows padded to 16. adaRMS scale/shift depend only on the timestep, so
   they are precomputed per step and the shift folded into a per-step bias. A CUDA-graph of
   ~1,400 separate kernels would cost ~2–3 µs each on this card, i.e. as much as the weight stream itself.
2. **Prefix (SigLIP + Gemma): int8 `mma.sync.m16n8k32` GEMM** for SM86 (cp.async multistage pipeline, per-output-
   channel weight scales, per-token activation scales produced by the preceding norm kernel, fused epilogues:
   bias/gelu/geglu/residual and the next GEMM's int8 quantization). Then measure whether int4 activations
   (Hadamard-rotated, per-token / per-channel scales, `mma.sync.m16n8k64` s4) keep accuracy for the big MLP GEMMs,
   which are ~90% of the prefix work.
3. **Whole frame in one CUDA graph**: uint8 images in, normalized actions out, pinned host buffers.

Accuracy gates before any speed claim: action cosine vs openpi JAX on the 8 fixture frames with fixed noise,
then LIBERO-10 (500 episodes, seed 7) on the same harness as the openpi reference.
