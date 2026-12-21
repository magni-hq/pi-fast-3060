# pi-fast-3060

A from-scratch inference engine for Physical Intelligence's **π0.5** vision-language-action model (openpi
`pi05_libero`) on the **NVIDIA RTX 3060 8 GB** (GA106, SM86, 128-bit GDDR6, 240 GB/s). It computes the same thing
as openpi: same checkpoint, 2 camera views at 224×224, 10 flow-matching steps, a 10-step action chunk. It uses
hand-written integer kernels for a card that has no FP8/FP4 and only 8 GB of memory.

## Results

All numbers below are from an RTX 3060 **8 GB** (driver 580.126, 170 W) on an i5-9600K host. Latency uses FlashRT's
protocol: 200 warmup and 1000 timed calls, from host numpy images in to host numpy actions out
(`bench/e2e.py`, `bench/openpi_baseline.py`). pi-fast-3060 and openpi PyTorch were run interleaved A-B-B-A on the
same idle card (`scripts/remote/abba.sh`, `results/abba/`); both runs are listed. Accuracy is the cosine similarity
of the final unnormalized actions against openpi JAX, over 8 LIBERO fixture frames with fixed noise.

| engine | precision | p50 | p99 | actions cos vs openpi JAX (mean / worst frame) | peak VRAM |
|---|---|---|---|---|---|
| **pi-fast-3060** | W8A8 attention, W4A4 MLPs (prefix); W4A16 decoder | **49.44 / 49.82 ms** | 49.87 / 49.98 ms | 0.999869 / 0.999757 | 4.8 GB |
| openpi PyTorch, `torch.compile` max-autotune | bf16 | 291.5 / 290.7 ms | 294.9 / 292.6 ms | 0.999995 (eager) | 7.55 GB |
| openpi JAX `policy.infer` | bf16 | 406.8 ms | 435.0 ms | reference | 7.6 GB* |

\* JAX preallocates 95% of the card here (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`); both openpi backends fit in 8 GB
with little room to spare. FlashRT does not target SM86: its π0.5 paths are FP8/NVFP4 kernels for SM89 and newer.

pi-fast-3060 is **5.9× faster than openpi PyTorch** and 8.2× faster than openpi JAX on this card. The GPU-only time
of the frame graph is 49.6–49.7 ms, so host overhead is about 0.1 ms. The openpi JAX row is from an earlier run on
the same machine (`results/baselines/`). Raw results are in `results/`.

LIBERO-10 closed loop (500 episodes = 10 tasks × 50, openpi's `examples/libero` loop reproduced in
`bench/libero_eval.py`, seed 7):

| policy | success | moka pots (task 8) |
|---|---|---|
| **pi-fast-3060**, current build (RTX 3060 8 GB) | **465/500 = 93.0%** | 35/50 |
| pi-fast-3060 v3 build `690ca05` (55.96 ms) | 465/500 = 93.0% | 33/50 |
| openpi JAX `pi05_libero`, same harness (RTX 5090) | 461/500 = 92.2% | 28/50 |

One 500-episode run is ±1.2 points (binomial sd), so this is parity with openpi itself. The policy's numerics, not the
GPU, set the reference number, so the openpi run on an RTX 5090 is comparable;
openpi's README reports 92.4%. The current-build run used the commit that produced the latency table (per task:
48, 50, 49, 48, 48, 49, 45, 49, 35, 44). Task 6 was re-run on its own: with ten simulators rendering on the same
8 GB card, the server ran out of memory capturing that prompt's graph; each task seeds itself, so the result does
not depend on which tasks run together. Per-episode results are in `results/libero/pifast3060_v5/` (and
`pifast3060_v3/` for the older build).

## Where the time goes (RTX 3060 8 GB, per frame)

| stage | time | bound by |
|---|---|---|
| SigLIP (2 views) + projector | 10.0 ms | int4/int8 tensor issue, L2 bandwidth |
| Gemma-2B prefix (~525 tokens) | 25.6 ms | int4/int8 tensor issue (gate/up alone: 11.0 ms) |
| action decoder, 10 steps | 12.9 ms | GEMM phases at the DRAM floor (168 MB of int4 weights per step = 7.3 ms); the rest is attention, norms and barriers |

The card's measured limits are 228 GB/s DRAM, ~600 GB/s aggregate L2, and 25.9 / 51.8 / 103.5 / 207 TOPS for
f16→f32 / f16→f16 / s8 / s4 `mma.sync` (`engine/csrc/microbench.cu`, `engine/csrc/l2bench.cu`). The design and
roofline are in [`docs/design.md`](docs/design.md); the engineering log, including what was tried and why, is in
[`docs/decisions.md`](docs/decisions.md).

## How it works

- **Prefix: integer GEMMs with group-scaled activations** (`engine/csrc/igemm.cu`). Attention projections are W8A8.
  The MLPs (SigLIP fc1/fc2, Gemma gate/up/down, ~90% of the prefix FLOPs) are W4A4 on `mma.m16n8k64.s4`. Both
  operands are rotated by a 64-block Hadamard along K, with 64-element activation groups and per-channel MSE-clipped
  int4 weights. Every producer emits its consumer's quantized operand directly: the norm kernels, the attention
  epilogue, and the gelu / gelu·up GEMM epilogues (with an in-register Hadamard). The activation group scales fold
  into fp32 right after each MMA with one FADD + FFMA, by starting the s32 accumulators at 0x4B400000.
- **Gemma gate/up: one activation scale per row.** Its RMSNorm producer owns whole rows, so it rotates each
  2048-wide row by a full Hadamard (the 64-point transform, then a 16-point one across registers and one shuffle) and
  quantizes it with a single int4 scale. The GEMM then accumulates in s32 over all of K with no per-group fold.
- **int4 GEMM pipeline:** `cp.async` stages tracked by per-stage mbarriers (warps may run a k-tile apart instead of
  meeting at a CTA barrier every k-tile); m16 fragments of zero padding rows are skipped. SigLIP's 512 rows are padded
  to 576 so its narrow GEMMs fill the 28 SMs in one wave of 192-row tiles.
- **Decoder: one persistent cooperative kernel for all 10 denoise steps** (`engine/csrc/decoder.cu`). The int4
  weights are pre-packed in MMA fragment order into one stream per block. A `cp.async` ring of 8.8 KB stages runs
  ahead across phases and grid barriers, so the GEMM phases run at the DRAM roofline. adaRMS modulation is
  precomputed per step. RoPE, the K/V cache writes, gelu·up and the split-K residual updates are fused into
  per-stage epilogues.
- **Attention** (`engine/csrc/attn.cu`): Gemma MQA with the 8 heads of 16 tokens sharing double-buffered K/V
  chunks, f16-accumulated QKᵀ and an int8 epilogue; SigLIP attention with 72-wide heads padded to 80. RoPE and the
  K/V cache writes are fused into the Gemma QKV GEMM epilogue.
- One CUDA graph per frame (one per prompt for the LIBERO server).

## Layout

| path | contents |
|---|---|
| `engine/csrc/` | CUDA kernels: integer GEMMs and quantizers, attention, decoder megakernel, microbenchmarks |
| `engine/engine.py` | `PiFast3060` API: `PiFast3060(ckpt, prompt, max_tokens)`, `.infer(base_img, wrist_img)`, `.set_prompt()` |
| `engine/prefix.py`, `engine/decoder.py` | host side of the prefix and decoder (weight packing, schedules, buffers) |
| `engine/ref_prefix.py`, `engine/ref_decoder.py` | fp32 reference implementations matched to openpi |
| `engine/test_*.py`, `engine/prof_*.py`, `engine/quant_study.py` | kernel tests, profilers, precision study |
| `bench/` | latency benchmark, openpi baselines and reference dumps, LIBERO server and client |
| `scripts/remote/` | provisioning, baseline and LIBERO scripts for the GPU machine |

## Running

The engine needs an SM86 GPU (RTX 3060), CUDA 12.x and openpi's environment. `scripts/remote/setup.sh` sets up a
fresh machine with openpi, the `pi05_libero` checkpoint converted to PyTorch, the fixture frames and the LIBERO client.

```bash
bash engine/build.sh
/workspace/openpi/.venv/bin/python -m bench.e2e                     # latency, accuracy vs openpi JAX, peak VRAM
bash scripts/remote/run_baselines.sh                                 # openpi JAX / PyTorch on the same harness
bash scripts/remote/libero_run.sh <tag> libero_10 /workspace/openpi/.venv/bin/python -m bench.libero_server
```
