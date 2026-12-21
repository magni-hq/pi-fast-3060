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
- **Baselines on the 3060 8 GB** (FlashRT protocol, 200 warmup + 1000 timed, host numpy in → numpy actions out,
  `scripts/remote/run_baselines.sh`, `results/baselines/`): openpi JAX `policy.infer` p50 **406.8 ms** (p99 435.0),
  openpi PyTorch `torch.compile` (max-autotune) p50 **291.6 ms** (p99 296.7). Both fit in 8 GB, barely (device-wide
  peak 7.6 / 7.55 GB; JAX run with `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`). openpi PyTorch eager vs JAX on the fixture
  frames: cosine 0.999995. FlashRT does not target SM86 (its pi0.5 paths are FP8/NVFP4 for SM89+/SM120/Thor).
- **Decoder v1 → v2 (47.8 → 17.5 ms).** Per-phase `%globaltimer` stamps (`engine/prof_decoder.py`) showed each
  2.2 KB ring stage cost ~1.5 µs of serial latency (sync + a global metadata load + 64-bit modulo). Stages are now
  32 slabs (8.8 KB) with the metadata inside the stream, each warp accumulates its 4 consecutive slabs in registers,
  and ring indices are incremental. The GEMM parts now run at ~85% of DRAM bandwidth per block.
- **L2 is the bottleneck for everything that exchanges data** (`engine/csrc/l2bench.cu`): ~600 GB/s aggregate,
  ~57 GB/s per SM (256 threads, 4 loads in flight). Consequences: (1) the decoder's non-GEMM work per layer
  (norm reads of the fp32 residual by every block, 4× redundant prefix K/V reads, attention partial combine,
  split-K atomics: ~10 MB/layer) costs ~45 µs/layer vs a 41 µs weight-stream floor; (2) the int8 prefix GEMM with
  128×128 tiles moves ~500 MB through L2 for the Gemma gate/up GEMM alone, which caps it at ~55 TOPS of 103.
- **End to end v1 (milestone):** `bench/e2e.py`, FlashRT protocol: p50 **75.47 ms** (p99 76.11), actions cosine vs
  openpi JAX mean **0.999968** / worst frame 0.999924 (fixed noise, 8 fixture frames), device-wide peak VRAM
  4.9 GB. Prefix 59.7 ms (vision 13.5, Gemma 45.9 with 640 rows; 576 rows now), decoder 17.5 ms.
- **Prefix precision study** (`engine/quant_study.py`: fake quantization in the fp32 spec, fp32 decoder, action
  cosine vs openpi JAX, 4 frames): W8A8 everywhere 0.999995; MLP W4A4 g64 0.99952; **MLP W4A4 + 64-block Hadamard**
  0.99991 (group-wise int4 weights) / **0.99987** (per-channel int4 weights); all GEMMs W4A4 + Hadamard 0.99983
  (per-channel weights: 0.99952); MLP W4A8 0.99994. Chosen: MLPs W4A4 with Hadamard, per-channel weights (the scale then factors out
  of the K loop), attention projections W8A8.
- **W4A4 MLP path** (`csrc/igemm.cu`): s4 `mma.m16n8k64` with the per-(row, 64) activation fold done right after
  each mma (constant-C operand = 0x4B400000, so no accumulator re-initialization); producers apply the Hadamard in
  registers (FWHT over 16 lanes × 4 values in the norm kernel; through shared memory in the gelu / gelu·up GEMM
  epilogues) and emit packed int4. Exact vs torch on the same quantized operands; ~100 TOPS on the Gemma MLP shapes
  (int8 path: 55). End to end **63.97 ms** (p99 64.06), actions cosine vs openpi JAX mean 0.999815 / worst 0.999539
  (`results/e2e/v2_w4mlp.json`).
- **Prefix GEMM investigations.** A 64-byte k-tile with 4 stages (vs 128-byte, 2 stages) changed nothing (769 vs
  783 µs for the gate/up shape), and disabling the fold (no-fold variant) gained only ~10%; disabling the global
  loads entirely still reached only ~126 TOPS. So the int4 GEMM is limited by IMMA issue efficiency at 12 warps/SM,
  not by latency or L2. The gelu·up int4 epilogue costs ~100 µs of the 861 µs gate/up GEMM. Left for later: fragment
  double-buffering, 2 blocks/SM.
- **Norm/quant kernels templated on K** (were holding 32 float4 per thread for any K: low occupancy): 4.1 → 2.8 ms.
- **Gemma prefix attention v2:** Q fragments in registers, K/V double-buffered with cp.async in 32-key chunks,
  f16-accumulated QKᵀ (q pre-scaled by 1/16), int8 quantization of the output fused into the epilogue (removes the
  separate quantizer and the f16 round trip): 4.09 → 2.77 ms per frame. SigLIP attention is compute-bound at f32
  accumulate (0.67 GFLOP per layer); its synchronous K/V load loop became one bulk cp.async (1.47 → 1.36 ms).
- **Decoder 15.5 → 12.85 ms.** Ring instrumentation (`clock64` around acquire / compute / epilogue, block 0) showed
  ~0 data wait: the GEMM phases were compute-bound, not DRAM-bound. Causes and fixes: (1) shared-memory float
  atomics merging warp partials (CAS loops, ~25% of GEMM time) → every stage now holds exactly two output tiles of
  4 warps each; warps write plain partials to a stage-parity buffer that the next iteration reduces; (2) the phase
  epilogues ran after the GEMM as separate passes → fused per stage (RoPE + K/V cache, gelu·up, split-K residual
  red.add); (3) epilogue operands came from L2 lookups (660 cycles/stage) → the output column travels in the
  in-stream metadata and gate / RoPE operands are prefetched one stage ahead (180 cycles). Also: attention partials
  in f16 with a separate combine phase (O-proj fills read 10 KB instead of 143 KB per block), split-K reduced to 2
  (O) and 4 (down) contributions per output. The GEMM phases now total 7.33 ms = the DRAM floor (168 MB/step at
  228 GB/s); the remaining 5.2 ms is attention (9.8 µs/layer), norm fills, combine and barriers. f16-accumulated
  decoder MMAs (2× tensor rate) gave nothing once DRAM-bound, so f32 accumulation stays.
- **End to end v3:** p50 **55.96 ms** (p99 56.49), actions cosine vs openpi JAX mean 0.999857 / worst 0.999647,
  peak VRAM 5.1 GB (`results/e2e/v3.json`). LIBERO-10 with this engine: running (500 episodes, seed 7,
  `scripts/remote/libero_run.sh`); the openpi JAX reference on the identical harness is 92.2% (run on an RTX 5090:
  the policy's numerics, not the GPU, set that number).
- **LIBERO harness on an 8 GB card:** the 10 simulation clients render with EGL on the same GPU (~500 MB each), and
  every captured prompt graph had its own private memory pool (~100 MB); with 8 prompts captured the card was full
  and the server failed to capture the graphs for tasks 7 and 8 (OOM), killing those two clients. Fix: all prompt
  graphs share one memory pool (they never run concurrently). The two tasks are re-run separately on the identical
  engine build (each client seeds its own task, so per-task results do not depend on which tasks run together).
- **Integer GEMM instruction overhead.** SASS of the int4 inner loop (one 64-byte k-tile = 32 IMMA): 675
  instructions, of which ~280 were integer address arithmetic (swizzled shared-memory offsets and global addresses
  recomputed every k-tile). With 3 warps per SMSP that is ~2,000 issue slots per k-tile against ~1,500 tensor
  cycles, i.e. issue-bound. Since every tile base is a multiple of 8 rows, the XOR swizzle depends only on lane
  bits, so ldmatrix addresses become per-lane base + compile-time tile offset + one XOR; cp.async uses per-thread
  precomputed offsets. Loop: 675 → 395 instructions (int4), 603 → 339 (int8).
- **LIBERO-10 closed loop: 465/500 = 93.0%** (build 690ca05, 55.96 ms; 10 tasks × 50 episodes, seed 7, openpi's
  loop): tasks 0–9 = 46, 50, 45, 49, 49, 50, 47, 50, 33 (moka pots), 46. openpi JAX on the identical harness: 92.2%
  (461/500, moka pots 28/50). Parity within the ±1.2-point run-to-run noise, with W4A4 MLPs in the
  prefix and an int4 decoder. `results/libero/pifast3060_v3/`.
- **v4 pass (55.96 → 55.54 ms):** RoPE + K/V cache writes fused into the Gemma QKV GEMM epilogue (QKV weight rows
  interleaved per head so each thread holds both halves of a rotation pair; removes the RoPE kernel and a 6 MB/layer
  f16 round trip); SigLIP QKᵀ f16-accumulated; integer GEMM address precompute (int8 GEMMs faster; the int4 GEMM
  did not move, so it was not issue-bound). Tried and reverted: a decoder `fill_norm` that issues all loads at once
  (+0.6 µs per call), register-prefetched Q in decoder attention with split QKᵀ chains (+1 µs); a 192×256 int4 tile
  (524 B of spills at 12 warps); 128-row int4 tiles with 8 warps (1076 vs 873 µs on the gate/up shape). Host
  overhead is ~0.1 ms (graph replay 55.46 ms vs 55.54 ms host-to-host).
- **What bounds the W4A4 GEMM** (`engine/csrc/mmabench.cu`, 64×32 warp tile, s4 m16n8k64, 28 blocks):
  s32-accumulate only 197 TOPS (95% of peak); fresh-C IMMA + per-IMMA fold (the group-scale scheme) 159–164 TOPS;
  plus conflict-free ldmatrix feed of A/B every k-step 150–153 TOPS (8 or 12 warps/SM alike). The GEMM itself runs
  at ~100–113 TOPS (gate/up with / without its int4 epilogue), so of the gap to peak about half is inherent to
  per-group activation scales + fragment loads, and the rest is the cp.async/barrier pipeline and the epilogue
  (~12%). Upper bound for further mainloop work: ~3 ms per frame.

## 2026-12-20: v5 pass (55.54 → 49.4–49.8 ms)

Short rounds on the measured headroom; every change below was measured on the RTX 3060 8 GB and kept only if it held
the action accuracy bar (worst frame ≈ 0.9997 vs openpi JAX).

- **Result, interleaved A-B-B-A against openpi PyTorch `torch.compile`** (`scripts/remote/abba.sh`, `results/abba/`,
  FlashRT protocol each run): pi-fast-3060 p50 **49.44 / 49.82 ms** (p99 49.87 / 49.98), openpi 291.51 / 290.74 ms
  (p99 294.87 / 292.60): 5.85×. Actions cosine vs openpi JAX 0.999869 mean / 0.999757 worst frame (v4: 0.999861 /
  0.999728), peak VRAM 4.8 GB. **LIBERO-10 on this build: 465/500 = 93.0%** (tasks 0–9 = 48, 50, 49, 48, 48, 49,
  45, 49, 35, 44; task 6 re-run alone after the server ran out of memory capturing its graph next to ten EGL
  clients), same as v3 and at parity with openpi JAX (92.2%). Single-run numbers in this section drift by ~0.5 ms with the card's temperature over
  long runs; compare within a session only.

- **Kept:**
  - **mbarrier pipeline for the int4 GEMMs** (`cp.async.mbarrier.arrive` + per-stage full/empty barriers instead of a
    CTA barrier per 64-byte k-tile; a slot is refilled one k-tile after it was consumed, so warps can skew by a
    k-tile). Ablation on gate/up had shown the k-tile `__syncthreads` cost ~110 µs of 757. Gate/up 751 → 703 µs
    (no epilogue), SigLIP fc2 shape 90 → 79 µs.
  - **Padding-row fragments skipped** (int4): rows 525..575 of the last 192-row tile are zero, so their m16
    fragments skip ldmatrix and MMA (exact). Gemma −0.4 ms. In the int8 instantiations the branches cost more than
    they save, so int8 keeps the full tile.
  - **int4 gelu epilogue rows processed four at a time** per warp (independent shuffle chains interleave): gate/up
    818 → 794 µs.
  - **Gemma prefix attention:** Q tile staged through shared memory with 16-byte copies (was scattered 4-byte loads
    into registers) and the int8 output staged for coalesced stores (was scattered 2-byte stores): 180 → 168 µs per
    layer. A scaling sweep showed ~20–30 µs of fixed cost per block and 0.13 µs per key.
  - **Decoder attention QKᵀ and P·V f16-accumulated** per 32-key chunk (into f32 running sums): 9.82 → 9.61 µs per
    layer, actions unchanged.
  - **Per-row int4 activation scale with a full-row Hadamard for Gemma gate/up** (the big one). The RMSNorm producer
    owns whole 2048-wide rows, so it rotates each by H_2048 (factored as H_64 per 64-block, the existing in-register
    transform, then H_16 across the lane's 16 registers and H_2 by one shuffle) and emits one int4 scale per row.
    The GEMM then accumulates in s32 over all of K with no per-group fold, and the weights carry the same rotation.
    Gate/up 13.66 → 10.98 ms per frame. Fake-quant study (`engine/quant_study.py`, 8 frames):
    `gu_row_h2048` 0.999783 / 0.999622 vs the current config 0.999861 / 0.999767; on the real engine (MSE-clipped
    weights) the actions came out at 0.999869 / 0.999757, i.e. no loss.
  - **3 int4 ring stages instead of 4:** Gemma down 404 → 374 µs. The other int4 GEMMs were unchanged; presumably the
    smaller shared-memory carve-out leaves more L1.
  - **SigLIP activations padded to 576 rows** with the GEMM's tiled rows (Mt) decoupled from the buffer stride (Mp):
    fc2 and the attention output projection run 27 tiles of 192 rows (one wave on 28 SMs) instead of 36 of 128 (two).
    SigLIP fc2 2.49 → 1.65 ms per frame; exact.
- **Tried and reverted (measured):**
  - Split-K with fp32 atomics for the residual GEMMs: slower on every shape (down 421 → 515 µs at 2 splits).
    GA106 L2 atomics are too slow to pay for the wave-quantization tail.
  - Stream-K over 28 persistent CTAs (atomics only at tile boundaries): down 421 → 711 µs. CTAs at different k
    positions destroy the L2 reuse that data-parallel tiles get from progressing through k in lockstep.
  - Persistent int4 GEMM CTAs (ring flowing across tiles, f16 epilogue staging): exact but slower (gate/up
    643 → 688 µs, down 374 → 430 µs). The hardware's dynamic CTA scheduling beats a static tile assignment.
  - 128-element activation groups (int4): slower (780 vs 751 µs); the s32 + f32 accumulator pair raises register
    pressure.
  - Gemma attention key split with a merge in the last-arriving block: slower at every split (fixed per-block cost),
    kept as an option (`PF_ATT_SPLITS`, default 1). Gemma attention P·V in f16: 132 µs per layer, but the actions'
    worst frame drops to 0.99959, so it stays f32.
  - Decoder: L2 prefetch of the weight stream during the non-GEMM phases (plain or `evict_last`, 16–128 KB ahead):
    +0.35 ms or worse. f16-accumulated decoder GEMMs and 2/4/8 accumulator chains: ±0.05 ms. The GEMM stages are bound
    by the DRAM stream, and the 1257-cycle "mma" time per stage overlaps it. L2 prefetch of each layer's prefix K/V
    before attention: attention −0.65 µs, but the same time reappears in the barrier wait. A `fill_norm` with one
    half-warp per row: slower (the fills wait on L2 round trips to the just-updated residual).
  - Per-row int8 activation scales for the attention projections (QKV with H_2048, SigLIP with H_128): only
    0.1–0.4 ms, with the worst frame at 0.99957–0.99969. SigLIP fc1 per-row int4 (H_128): −0.4 ms, but the worst frame
    drops to 0.99963 (kept as an option `PF_FC1_ROW`, off).
  - int8 GEMMs on the mbarrier pipeline (192-row tiles only fit 2 stages): slower; 64-wide int8 N tiles: no gain.

## 2026-12-21: v6 pass, and a fewer-denoise-step mode

Two tracks, kept apart: (A) the openpi contract (10 denoise steps, action accuracy
at the current bar); (B) fewer denoise steps, a different algorithm, reported as its own mode.

- **Accuracy protocol v2.** While layering numerically equivalent kernels, the 8-frame worst-frame cosine moved by up
  to 2.5e-4 (0.99976 → 0.99950) although the int4 codes matched to 1 − 7e-7. Toggling one change that leaves every
  code identical and only moves some scales by one ulp (SigLIP fc1 on 192-row tiles) moved the worst frame by 5.5e-5
  and max|err| from 0.04 to 0.07: the 45 quantized layers and 10 Euler steps amplify rounding-level differences.
  Protocol v2 (`scripts/remote/accuracy.sh`): 64 samples (8 fixture frames × 8 noise draws, openpi JAX reference
  `ref_jax_d8.npz` from `bench/reference_dump.py --draws 8`), run unperturbed and with 3 seeds of a ~1e-7 relative
  perturbation of every weight scale (`PF_PERTURB`), which measures the noise floor; median / p25 / p10 averaged over
  the 4 runs. (A few draws land in a different mode from JAX for every build, cosine ~0.83, so min and mean are not
  used.) v5: median 0.999854, p25 0.999788, p10 0.999514; its perturbation runs spread over 0.99984–0.99988 (median),
  0.99975–0.99981 (p25), 0.99923–0.99976 (p10). A change passes if it stays inside that spread.
- **Kept (track A):**
  - **12 × 1 warp layout** (each warp 16 rows × all 128 columns of a 192 × 128 tile) with the int4 gelu / gelu·up
    epilogue done in registers: a row's 64-feature Hadamard group sits in one lane quad (16 values per lane), so the
    Hadamard is 4 local butterfly stages and 2 quad shuffles, with no shared-memory staging and no block barrier.
    Gate/up 643 → 571 µs (4 ring stages: 556 µs), Gemma down 373 → 353 µs (layout only), SigLIP fc1 on 192-row
    tiles 2.58 → 2.40 ms per frame.
  - **f16-accumulated P·V** (per 32 / 64-key chunk, into f32 running sums) in the Gemma and SigLIP prefix attention:
    Gemma 2.6 → 2.0 ms, SigLIP 1.19 → 1.07 ms. **Per-row SigLIP fc1 scale** (Hadamard-128): −0.4 ms. All three had
    been rejected in v5 on the 8-sample worst frame; under protocol v2 they sit inside the noise floor (e.g. both
    attention changes together: median 0.999865, p25 0.999737, p10 0.999596).
- **Tried and rejected (track A):**
  - int4 attention projections (in the engine, protocol v2): Gemma QKV per-row with H_2048 −0.75 ms, but median
    0.999762 / p25 0.999507 / p10 0.999322, below the noise floor on every seed; SigLIP qkv int4 g64 slower
    (+0.25 ms) and lower; int4 out-projections save only 0.25 (Gemma) and 0.18 ms (SigLIP). All behind flags, off.
    (The fp32 fake-quant study, 8 frames, pointed the same way for every variant.)
  - int8 GEMMs: 12 × 1 layout slower (spills stay), 32-element groups with a per-MMA fold and 4 stages slower
    (the fold is relatively twice as expensive per int8 MMA).
  - Decoder attention as one pass per block over all 8 heads (warp = head, ~20 keys per block, Q fragments in
    registers, no block barriers inside): correct, but slower (9.6 → 12.9 µs per layer) and the 28-way combine costs
    5.8 µs instead of 1.7.
- **Track B: fewer denoise steps** (same flow-matching Euler schedule, dt = −1/n; `--steps n` in `bench/e2e.py` and
  the LIBERO server). Accuracy vs openpi JAX at 10 steps, 8 frames (v5 kernels, 8 GB card, 100-iteration latency):
  10: 48.8 ms, cos 0.999869 / 0.999757; 8: 46.7 ms, 0.999871 / 0.999792; 6: 44.4 ms, 0.999833 / 0.999723;
  5: 43.3 ms, 0.999794 / 0.999667; 4: 42.0 ms, 0.999717 / 0.999481; 3: 40.8 ms, 0.999572 / 0.999178;
  2: 39.6 ms, 0.993 / 0.950; 1: 38.3 ms, 0.968 / 0.755. Each step costs ~1.1 ms; the prefix (~33 ms) is paid
  regardless, so even one step cannot reach 30 ms, and 2 steps or fewer visibly change the actions.
  LIBERO-10 (500 episodes, seed 7, v5 kernels, 12 GB RTX 3060: same SM86 code and numerics, its memory speed does not
  enter LIBERO): 5 steps 473/500 = 94.6%, 4 steps 470/500 = 94.0%, 3 steps 464/500 = 92.8% (openpi JAX 92.2%,
  ours at 10 steps 93.0%). Final-build latency (`results/abba6/`): 5 steps 40.75 ms, 4 steps 39.48, 3 steps 38.12.
- **Result (track A), A-B-B-A against openpi PyTorch `torch.compile`** (`results/abba6/`): pi-fast-3060 p50
  **46.93 / 47.18 ms** (p99 47.34 / 47.38), openpi 295.25 / 295.14 ms: 6.27×. Accuracy (protocol v2, 4-run
  averages): median 0.999865, p25 0.999737, p10 0.999596. **LIBERO-10 on the final build: 468/500 = 93.6%**
  (tasks 0–9 = 48, 50, 50, 49, 50, 49, 46, 49, 29, 48; 12 GB RTX 3060).
- **Why not 30 ms:** at 10 steps the decoder alone has a 7.3 ms DRAM floor and the prefix is ~33 ms of int4/int8
  tensor work at 60–70% of the measured MMA peaks; at 1 step the frame is still ~37 ms. Reaching 30 ms needs the
  prefix itself ~25% cheaper: the int4 attention projections that would provide part of that fail the accuracy floor
  (above), and the int4 MLP mainloops are within ~30% of their measured fold/ldmatrix bound.

## Open follow-ups (measured headroom)

State after v6 (per frame): decoder 12.8 ms, Gemma gate/up 9.4, down 6.0, int8 attention projections ~7.6 (Gemma
QKV 2.6, O 2.0, SigLIP qkv 2.0, O 1.3), SigLIP fc1 2.2, Gemma attention 2.0, norms 2.3, SigLIP fc2 1.7, SigLIP
attention 1.1.

- int8 attention projections run at 40–55 of 103 TOPS (192-row tiles spill and fit only 2 stages; 60 / 48 / 36
  tiles leave wave tails on 28 SMs). Every restructuring tried so far was slower; int4 fails the accuracy floor.
- Decoder non-GEMM work (~5.5 ms at 10 steps): attention 9.6 µs/layer, 6 grid barriers per layer; flag-based
  dependencies instead of 4 of the barriers are the next candidate (~0.5 ms estimated).
- Gate/up mainloop ~139 TOPS against a measured ~150–160 TOPS bound for its fold-free / ldmatrix-fed pattern.
