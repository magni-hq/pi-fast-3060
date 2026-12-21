#!/usr/bin/env bash
# Accuracy protocol v2: actions vs openpi JAX over 64 samples (8 fixture frames x 8 noise draws, ref_jax_d8.npz),
# repeated unperturbed and with 3 seeds of a ~1e-7 relative perturbation of every weight scale (PF_PERTURB). The
# perturbation runs measure the noise floor: the pipeline amplifies rounding-level differences, so a single 8-sample
# worst frame moves by ~1e-4 between numerically equivalent builds. Extra args go to bench.e2e (e.g. --steps 5).
P=/workspace/openpi/.venv/bin/python; R=/workspace/results/baselines/ref_jax_d8.npz
cd ${TREE:-/workspace/pi-fast-3060}
for s in 0 1 2 3; do PF_PERTURB=$s $P -m bench.e2e --ref $R --warmup 5 --iters 20 "$@" 2>&1 | grep accuracy; done
