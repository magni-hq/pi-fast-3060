# Decision log

Short record of significant engineering decisions and why.

## 2026-11-28

- **An engine written for the RTX 3060 8 GB (GA106, SM86).** The kernels other π0.5 engines rely on (FP8 and NVFP4 MMA, TMA
  bulk copies) do not exist on SM86, and the card's balance is unusual: 240 GB/s DRAM, no FP8/FP4, f32-accumulate f16 MMA
  at half rate. Roofline and plan: `docs/design.md`.
- **Hardware: the 8 GB RTX 3060, not the 12 GB one** (i5-9600K host, driver 580.126). The 12 GB card has a 192-bit bus
  (360 GB/s) and would overstate every bandwidth-bound number, so no latency result uses it.
- **Measured roofline** (`engine/csrc/microbench.cu`): DRAM read 228 GB/s; L2 holds a ~3 MB working set
  (626 GB/s up to 3 MB, 250 GB/s at 4 MB; the driver reports 1.5 MB); mma.sync peaks f16→f32 25.9, f16→f16 51.8,
  s8 103.5, s4 207.1 TOPS. These confirm `docs/design.md`: prefix compute-bound (int8 ≈ 4× the f16/f32-acc rate),
  decoder DRAM-bound.
- **Prefix GEMM: W8A8 with group-scaled activations** (`engine/csrc/igemm.cu`). Activation scales per (row,
  128-element group) instead of per row: the producer of every GEMM input (norm kernel, attention quantizer,
  fc1/gate-up epilogue) can compute them locally, so no extra pass over the 525×16384 MLP intermediate is needed.
  The mainloop restarts s32 accumulators per group from 0x4B400000 so the fold into fp32 is FADD + FFMA (no I2F).
  First version exact vs torch on the same quantized operands; 42–58 int8 TOPS (of 103) before tuning.
- **Decoder: persistent cooperative kernel with a weight ring** (`engine/csrc/decoder.cu`): int4 weights
  (symmetric, per-64 group f16 scales, MSE-searched clipping) packed into 272-byte slabs in mma B-fragment order,
  one stream per block in consumption order; a cp.async ring of 21 × 2.2 KB stages runs ahead across phases and
  grid barriers. 5 barriers per layer: QKV(+RoPE) | attention (4 head pairs × 7 key ranges) | O-proj (combines
  partials of its heads, split-K over heads, red.add into the residual) | gate/up(+gelu·up) | down (split-K).
