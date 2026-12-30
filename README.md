# pi-fast-3060

**Measurement scope**

This measures an engine and precision change together. The timed openpi run uses BF16 and this engine uses int4 and int8. The LIBERO runs use different GPUs. These results cannot isolate the effect of the engine at fixed precision.

## Results

Time for one decision, from two camera images in to the robot's next ten moves out. Lower is better.

| Engine | GPU | Time per decision |
| --- | --- | ---: |
| **pi-fast-3060** | **RTX 3060 8 GB** | **46.9 ms** |
| openpi | RTX 3060 8 GB | 295.2 ms |
| openpi | A100 80 GB | 67.6 ms |
| openpi | L40S | 57.9 ms |
| openpi | RTX 5090 | 43.8 ms |
| openpi | RTX PRO 6000 | 39.1 ms |
| openpi | H100 | 32.8 ms |

On the same RTX 3060:

| | openpi | pi-fast-3060 | |
| --- | ---: | ---: | ---: |
| Decisions per second | 3.4 | **21** | **6.3x faster** |
| Peak GPU memory | 7.6 GB | **4.8 GB** | **2.8 GB less** |

In simulation, over 500 attempts at the ten long household tasks in LIBERO-10:

| | openpi | pi-fast-3060 |
| --- | ---: | ---: |
| Tasks finished | 461 | 468 |

A run of 500 moves by about six either way, so that is a tie.

### How we measured

- Both engines run the same `pi05_libero` checkpoint with 10 denoising steps. Ours is quantized to int4 and int8, with 16-bit
  math in the decoder, and openpi runs in BF16.
- Every time is the median of 1,000 calls after 200 warmup calls, from images in host memory to actions in host memory.
  openpi is its compiled PyTorch version, the faster of its two backends on every card here.
- On the RTX 3060 we alternated the two engines on one idle card and got 46.9 and 47.2 ms against 295.2 and 295.1. The A100,
  L40S, RTX PRO 6000 and H100 ran in the cloud, and the table shows the better of two runs. On the A100 those were 67.6 and
  77.4 ms.
- Our 500 attempts ran on a 12 GB RTX 3060 with the same kernels, and openpi's (its JAX version) ran on an RTX 5090.
- Against openpi's JAX version with the same starting noise, the median cosine similarity of our actions is 0.99987 over 64
  samples.

The raw numbers are in [`results`](results), except for the runs on the RTX 5090.

### Fewer steps

The engine can also plan in fewer than openpi's 10 denoising steps, which is a different setting from the results above.

| Denoising steps | Time per decision | LIBERO-10 |
| ---: | ---: | ---: |
| 10 | 46.9 ms | 468 of 500 |
| 5 | 40.8 ms | 473 of 500 |
| 4 | 39.5 ms | 470 of 500 |
| 3 | 38.1 ms | 464 of 500 |

The attempts at 3, 4 and 5 steps ran on slightly older kernels. At 2 steps the actions drift visibly from openpi's.

## Run it

You need Linux, an RTX 3060 and the CUDA 12 toolkit. The scripts expect everything under `/workspace`. The setup script
installs system packages, so run it as root on a machine you don't mind changing.

```bash
cd /workspace
git clone https://github.com/magni-hq/pi-fast-3060
bash pi-fast-3060/scripts/remote/setup.sh   # openpi, the checkpoint, test frames and LIBERO
cd pi-fast-3060
bash engine/build.sh                        # compile the kernels
```

Plan from two 224x224 camera images:

```python
from engine.engine import PiFast3060

engine = PiFast3060("/workspace/ckpt/pi05_libero_pytorch", "put both moka pots on the stove")
actions = engine.infer(base_image, wrist_image)  # the next 10 moves, 7 numbers each
```

Reproduce the results:

```bash
bash scripts/remote/run_baselines.sh                 # openpi's latency and reference actions, needed first
/workspace/openpi/.venv/bin/python -m bench.e2e      # our latency, accuracy and memory
bash scripts/remote/libero_run.sh mine libero_10 /workspace/openpi/.venv/bin/python -m bench.libero_server
```

## How it works

Reading the images and the instruction is limited by arithmetic, and the RTX 3060 is eight times faster at int4 than at the
16-bit math openpi uses. We run the MLP layers in int4, after a Hadamard transform that spreads out the large values, and the
attention projections in int8.

Planning reads the same 311 million weights from memory 10 times, so there the limit is memory. We store those weights in int4
and run all 10 steps as one kernel that streams them in ahead of the math.

- [The article](https://www.magnihq.com/blog/we-just-made-a-300-dollar-gpu-beat-a-16000-dollar-one) explains it from the start.
- [`docs/design.md`](docs/design.md) has the card's limits and the plan we made from them.
- [`docs/decisions.md`](docs/decisions.md) is the log of what we tried, including what didn't work.
- [`engine/csrc`](engine/csrc) has the CUDA kernels.

## License

Our code is under [Apache-2.0](LICENSE). The π0.5 weights come from openpi under their own terms. Not affiliated with NVIDIA or
Physical Intelligence.
