"""openpi pi05_libero latency on datacenter / workstation GPUs, same protocol as pi-fast-3060 (200 warmup, 1000 timed)."""
import json, os, pathlib, subprocess
import modal

ROOT = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path("/")
BENCH, RES = ROOT / "bench", ROOT / "results/openpi_other_gpus"
SHA = "215abfb217dbac7d5f1273282331b9b1866c0479"
O, PY = "/opt/openpi", "/opt/openpi/.venv/bin/python"
base = (modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "git-lfs", "build-essential", "curl", "clang", "ffmpeg", "libgl1", "libegl1", "libglib2.0-0", "procps")
        .pip_install("uv==0.13.10")
        .run_commands(
            f"GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Physical-Intelligence/openpi {O} && cd {O} && git checkout -q {SHA} && git submodule update --init",
            f"cd {O} && GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen && GIT_LFS_SKIP_SMUDGE=1 uv pip install --no-deps -e .",
            f"cd {O} && cp -r src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/"))
ENV = {"OPENPI_DATA_HOME": "/vol/openpi", "PYTHONUNBUFFERED": "1"}
def fin(i): return i.env(ENV).add_local_file(BENCH / "timing.py", "/b/timing.py").add_local_file(BENCH / "openpi_baseline.py", "/b/openpi_baseline.py")
pinned = fin(base)
# Blackwell needs the cu128 build of the same torch version
cu128 = fin(base.run_commands(f"cd {O} && uv pip install --python {PY} torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128 --reinstall-package torch"))
vol = modal.Volume.from_name("pi05-gpu-compare", create_if_missing=True)
app = modal.App("pi05-gpu-compare")
KW = dict(volumes={"/vol": vol}, cpu=8, memory=65536, timeout=2700)
JAX, PT = "/vol/openpi/openpi-assets/checkpoints/pi05_libero", "/vol/pi05_libero_pytorch"


@app.function(image=pinned, volumes={"/vol": vol}, cpu=8, memory=65536, timeout=3600)
def prep():
    sh = lambda c: subprocess.run(c, shell=True, check=True, cwd=O, env={**os.environ, "JAX_PLATFORMS": "cpu"})
    if not os.path.exists(PT + "/model.safetensors"):
        sh(f"{PY} -c \"from openpi.shared import download as d; print(d.maybe_download('gs://openpi-assets/checkpoints/pi05_libero'))\"")
        sh(f"{PY} examples/convert_jax_model_to_pytorch.py --checkpoint_dir {JAX} --config_name pi05_libero --output_path {PT}")
        sh(f"cp -r {JAX}/assets {PT}/")
    vol.commit()
    sh(f"ls -la {JAX} {PT}")


def bench(tag, b, rep):
    """One engine, one run, one container: repeats land on separate hosts, so they also sample host variation."""
    q = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
    res = {"tag": tag, "backend": b, "rep": rep,
           "gpu": q("nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,clocks.max.sm --format=csv,noheader"),
           "cpu": q("lscpu | grep 'Model name' | head -1"), "torch": q(f"{PY} -c 'import torch;print(torch.__version__)'")}
    out, ck, dev = "/tmp/r.json", (JAX if b == "jax" else PT), ("--device cuda:0" if b == "torch" else "")
    p = subprocess.run(f"timeout 1200 {PY} /b/openpi_baseline.py --config pi05_libero --ckpt {ck} {dev} --warmup 200 --iters 1000 --out {out}",
                       shell=True, cwd=O, capture_output=True, text=True)
    res["rc"] = p.returncode
    if os.path.exists(out): res.update(json.load(open(out))["stats"][0])
    else: res["err"] = p.stderr[-1500:]
    d = pathlib.Path("/vol/results"); d.mkdir(exist_ok=True)
    (d / f"{tag}_{b}_{rep}.json").write_text(json.dumps(res, indent=1)); vol.commit()
    print(res, flush=True)
    return res


@app.function(image=pinned, gpu="A100-80GB", **KW)
def a100(b, r): return bench("a100-80gb", b, r)
@app.function(image=pinned, gpu="H100", **KW)
def h100(b, r): return bench("h100", b, r)
@app.function(image=pinned, gpu="L40S", **KW)
def l40s(b, r): return bench("l40s", b, r)
@app.function(image=cu128, gpu="RTX-PRO-6000", **KW)
def pro6000(b, r): return bench("rtx-pro-6000", b, r)


@app.local_entrypoint()
def main():
    prep.remote()
    calls = [(f"{n}/{b}/{r}", f.spawn(b, r)) for n, f in dict(a100=a100, h100=h100, l40s=l40s, pro6000=pro6000).items()
             for b in ("jax", "torch") for r in (1, 2)]
    out = {}
    for n, c in calls:
        try: out[n] = c.get()
        except Exception as e: out[n] = {"error": repr(e)}
        x = out[n]
        print("RESULT", n, "p50", x.get("p50_ms"), "p99", x.get("p99_ms"), x.get("gpu"), x.get("cpu"), x.get("err", x.get("error", "")), flush=True)
    (RES / "results.json").write_text(json.dumps(out, indent=1))
