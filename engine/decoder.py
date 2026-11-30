"""Host side of the SM86 decoder megakernel (csrc/decoder.cu): int4 weight packing, per-block work assignment and the
weight stream, adaRMS / RoPE tables, launch.

    dec = Decoder(w)                 # w: fp32 cuda weights (ref_decoder.DecoderWeights.w)
    dec.bind_prefix(n_valid)         # prefix K/V already in dec.kc / dec.vc rows [0, n_valid)
    x_final = dec(noise)             # [10, 32] after 10 Euler steps
"""
from __future__ import annotations

import ctypes
import math

import torch
import torch.nn.functional as F

from .lib import check, lib, ptr, stream
from .ref_decoder import sincos

D, L, H, HD, FF, T = 1024, 18, 8, 256, 4096, 10
NNORM = 2 * L + 1
GROUP = 64
SLAB = 272
SST = 32  # slabs per ring stage


def timesteps(nsteps: int) -> list[torch.Tensor]:
    """Same fp32 accumulation as openpi's sample_actions loop."""
    t = torch.tensor(1.0, dtype=torch.float32)
    dt = torch.tensor(-1.0 / nsteps, dtype=torch.float32)
    out = []
    for _ in range(nsteps):
        out.append(t.clone())
        t = t + dt
    return out


def modulation(w, nsteps, dev="cuda"):
    """adaRMS (scale, shift, gate) for every (step, norm): depends only on the fixed timestep schedule."""
    mod = torch.empty(nsteps, NNORM, 3, D, device=dev)
    for s, t in enumerate(timesteps(nsteps)):
        c = F.silu(sincos(t.reshape(1).to(dev)) @ w["time_mlp_in.weight"].T + w["time_mlp_in.bias"])
        c = F.silu(c @ w["time_mlp_out.weight"].T + w["time_mlp_out.bias"])
        for n in range(NNORM):
            if n == NNORM - 1:
                dw, db = w["final_norm.w"], w["final_norm.b"]
            else:
                nm = "input_layernorm" if n % 2 == 0 else "post_attention_layernorm"
                dw, db = w[f"{n // 2}.{nm}.w"], w[f"{n // 2}.{nm}.b"]
            mod[s, n] = (c @ dw.T + db).view(3, D)
    return mod


def quant_int4(w: torch.Tensor, group: int = GROUP, grid: int = 16):
    """Symmetric int4 [-8, 7] per (row, group) with an MSE-optimal clipping search. Returns (q int8 [N, K] in
    [-8, 7], scale f16 [N, K/group], dequantized fp32 [N, K])."""
    n, k = w.shape
    g = w.float().reshape(n, k // group, group)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    best_err = torch.full_like(amax, float("inf"))
    best_s = amax / 7.0
    for r in torch.linspace(0.70, 1.0, grid).tolist():
        s = (amax * r / 7.0).half().float()
        q = torch.round(g / s).clamp(-8, 7)
        err = ((q * s - g) ** 2).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)
    q = torch.round(g / best_s).clamp(-8, 7)
    return (q.to(torch.int8).reshape(n, k), best_s.squeeze(-1).half(), (q * best_s).reshape(n, k))


def _slab_index():
    """(col, k) of the 16 nibbles of each lane's two 32-bit words in a 8-col x 64-k slab: [32 lanes, 2 words, 8]."""
    col = torch.empty(32, 2, 8, dtype=torch.long)
    kk = torch.empty(32, 2, 8, dtype=torch.long)
    for lane in range(32):
        gid, tig = lane // 4, lane % 4
        for j in range(4):
            wi, jj = j // 2, j % 2
            base = 16 * j
            for e in range(2):
                col[lane, wi, 2 * jj + 4 * e] = gid  # b0: nibbles (2jj, 2jj+4)
                kk[lane, wi, 2 * jj + 4 * e] = base + tig * 2 + e
                col[lane, wi, 2 * jj + 1 + 4 * e] = gid  # b1: nibbles (2jj+1, 2jj+5)
                kk[lane, wi, 2 * jj + 1 + 4 * e] = base + 8 + tig * 2 + e
    return col, kk


_SCOL, _SK = _slab_index()


def pack_slabs(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """q int8 [N, K] in [-8, 7], s f16 [N, K/64] -> uint8 [N/8, K/64, 272] slabs (n8 tile, k64 group)."""
    n, k = q.shape
    u = (q.to(torch.int32) + 8).reshape(n // 8, 8, k // 64, 64).permute(0, 2, 1, 3)  # [nt, kg, 8 col, 64 k]
    col, kk = _SCOL.to(q.device), _SK.to(q.device)
    nib = u[:, :, col, kk]  # [nt, kg, 32, 2, 8]
    shifts = (4 * torch.arange(8, device=q.device, dtype=torch.int64))
    words = (nib.to(torch.int64) << shifts).sum(-1)  # [nt, kg, 32, 2] as uint32 values
    words = words.to(torch.int64).view(-1)
    w32 = (words & 0xFFFFFFFF).to(torch.int64)
    b = torch.stack([(w32 >> (8 * i)) & 0xFF for i in range(4)], -1).to(torch.uint8).view(n // 8, k // 64, 256)
    sc = s.reshape(n // 8, 8, k // 64).permute(0, 2, 1).contiguous().view(torch.uint8).view(n // 8, k // 64, 16)
    return torch.cat([b, sc], -1).contiguous()


def _split(n: int, nb: int, b: int) -> tuple[int, int]:
    return (n * b) // nb, (n * (b + 1)) // nb


def qkv_pair_cols() -> list[tuple[int, int]]:
    """160 RoPE pairs (first-half col, second-half col) of n8 tiles in the fused q|k|v output (2560 cols)."""
    out = []
    for p in range(160):
        base = (p // 16) * 256 if p < 128 else (2048 if p < 144 else 2304)
        j = p % 16
        out.append((base + j * 8, base + 128 + j * 8))
    return out


class Decoder:
    def __init__(self, w: dict[str, torch.Tensor], nsteps: int = 10, nk_max: int = 1024, nblocks: int | None = None,
                 keep_ref: bool = True):
        dev = "cuda"
        self.lib = lib("decoder")
        self.nsteps, self.nk_max = nsteps, nk_max
        nb = nblocks or torch.cuda.get_device_properties(0).multi_processor_count
        assert nb % 4 == 0
        self.nb = nb
        self.wq = dict(w)  # dequantized weights (what the kernel computes with), for the reference spec
        slabs = {k: [] for k in ("qkv", "o", "gu", "d")}
        for i in range(L):
            mats = {"qkv": torch.cat([w[f"{i}.q_proj"], w[f"{i}.k_proj"], w[f"{i}.v_proj"]]),
                    "o": w[f"{i}.o_proj"], "gu": torch.cat([w[f"{i}.gate_proj"], w[f"{i}.up_proj"]]),
                    "d": w[f"{i}.down_proj"]}
            for name, m in mats.items():
                q, s, dq = quant_int4(m)
                slabs[name].append(pack_slabs(q, s))
                if not keep_ref:
                    continue
                if name == "qkv":
                    self.wq[f"{i}.q_proj"], self.wq[f"{i}.k_proj"], self.wq[f"{i}.v_proj"] = dq.split([2048, 256, 256])
                elif name == "gu":
                    self.wq[f"{i}.gate_proj"], self.wq[f"{i}.up_proj"] = dq.split([FF, FF])
                else:
                    self.wq[f"{i}.{'o_proj' if name == 'o' else 'down_proj'}"] = dq
        self._build_stream(slabs)
        del slabs
        self.mod = modulation(w, nsteps).contiguous()
        self.w_in = w["action_in_proj.weight"].half().contiguous()  # [D, 32]
        self.b_in = w["action_in_proj.bias"].float().contiguous()
        self.w_out = w["action_out_proj.weight"].half().contiguous()  # [32, D]
        self.b_out = w["action_out_proj.bias"].float().contiguous()
        f16, f32 = torch.float16, torch.float32
        self.kc = torch.zeros(L, nk_max, HD, dtype=f16, device=dev)
        self.vc = torch.zeros(L, nk_max, HD, dtype=f16, device=dev)
        self.x = torch.zeros(2, T, D, dtype=f32, device=dev)
        self.q = torch.zeros(T, H * HD, dtype=f16, device=dev)
        self.hbuf = torch.zeros(T, FF, dtype=f16, device=dev)
        ks = nb // 4
        self.part_o = torch.zeros(ks, H, T, HD, dtype=f16, device=dev)
        self.attn = torch.zeros(T, H * HD, dtype=f16, device=dev)
        self.part_ml = torch.zeros(ks, H, T, 2, dtype=f32, device=dev)
        self.xt = torch.zeros(T, 32, dtype=f32, device=dev)
        self.bar = torch.zeros(4, dtype=torch.int32, device=dev)
        self.rope_cs = torch.zeros(T, 128, 2, dtype=f32, device=dev)
        self.n_valid = 0
        self.prof = None  # set to an int64 tensor [nsteps * (1 + 5 L)] to record phase timestamps

    def _build_stream(self, slabs):
        nb = self.nb
        pairs = qkv_pair_cols()
        # per phase: list over blocks of (items [(tile_local, k64, src_tile_row, src_k64)], tile_cols, kfirst, nk)
        plans = {}
        # QKV: whole pairs per block; tile rows in the q|k|v matrix = col // 8
        pl = []
        for b in range(nb):
            p0, p1 = _split(160, nb, b)
            items, cols = [], []
            for pi, p in enumerate(range(p0, p1)):
                for half in range(2):
                    c = pairs[p][half]
                    cols.append(c)
                    items += [(2 * pi + half, kk, c // 8, kk) for kk in range(16)]
            pl.append((items, cols, 0, 16))
        plans["qkv"] = pl
        # GU: pairs of (gate tile, up tile) per 8 features
        pl = []
        for b in range(nb):
            p0, p1 = _split(512, nb, b)
            items, cols = [], []
            for pi, p in enumerate(range(p0, p1)):
                for half in range(2):
                    cols.append(p * 8)
                    items += [(2 * pi + half, kk, p + half * 512, kk) for kk in range(16)]
            pl.append((items, cols, 0, 16))
        plans["gu"] = pl

        def counts(total, offset):  # stages per block, extras starting at block `offset` (complementary splits)
            q, r = divmod(total, nb)
            return [q + (1 if (b - offset) % nb < r else 0) for b in range(nb)]

        def stage_split(glob, kper, cnt):  # glob: [(tile_key, col, src_row, k64)]; contiguous stages per block
            out, s0 = [], 0
            for b in range(nb):
                seg = glob[s0 * SST: (s0 + cnt[b]) * SST]
                s0 += cnt[b]
                keys, cols, items = {}, [], []
                for key, col, row, k64 in seg:
                    if key not in keys:
                        keys[key] = len(keys)
                        cols.append(col)
                    items.append((keys[key], k64, row, k64))
                kmin = min(k for _, k, _, _ in items) // kper * kper
                kmax = (max(k for _, k, _, _ in items) // kper + 1) * kper
                out.append((items, cols, kmin, kmax - kmin))
            return out

        # split-K units: O over head quads (K = 1024), down over 1024-wide chunks: 2 and 4 red.adds per output
        o_glob = [((hq, nt), nt * 8, nt, 16 * hq + kk) for hq in range(2) for nt in range(128) for kk in range(16)]
        d_glob = [((kc, nt), nt * 8, nt, kc * 16 + kk) for kc in range(4) for nt in range(128) for kk in range(16)]
        o_cnt = counts(len(o_glob) // SST, 0)
        d_cnt = counts(len(d_glob) // SST, (len(o_glob) // SST) % nb)
        plans["o"] = stage_split(o_glob, 16, o_cnt)
        plans["d"] = stage_split(d_glob, 16, d_cnt)
        order = ["qkv", "o", "gu", "d"]
        tile_col, pinfo, stages_step = [], [], []
        for b in range(nb):
            tot = 0
            for name in order:
                items, cols, kfirst, nk = plans[name][b]
                assert len(items) % SST == 0 and nk <= 32, (name, b, len(items), len(cols), nk)
                for s0 in range(0, len(items), SST):  # the kernel relies on exactly two 16-slab tiles per stage
                    tl = [it[0] for it in items[s0:s0 + SST]]
                    assert len(set(tl[:16])) == 1 and len(set(tl[16:])) == 1, (name, b, s0)
                pinfo += [len(items) // SST, 0, len(cols), len(tile_col), kfirst, nk]
                tile_col += cols
                tot += len(items) // SST
            stages_step.append(tot * L)
        # weight stream: per block, per layer, phases in order; each stage = 32 slabs + 32 int32 metas
        chunks, wbase, off = [], [], 0
        for b in range(nb):
            wbase.append(off)
            for i in range(L):
                for name in order:
                    items = plans[name][b][0]
                    rows = torch.tensor([r for _, _, r, _ in items], device="cuda")
                    ks = torch.tensor([k for _, _, _, k in items], device="cuda")
                    sl = slabs[name][i][rows, ks].reshape(-1, SST, SLAB).reshape(-1, SST * SLAB)
                    cols = plans[name][b][1]  # meta = (output column of the item's tile << 16) | k64
                    meta = torch.tensor([(cols[tl] << 16) | k64 for tl, k64, _, _ in items], dtype=torch.int32,
                                        device="cuda").view(torch.uint8).reshape(-1, SST * 4)
                    chunks.append(torch.cat([sl, meta], 1).reshape(-1))
                    off += len(items) * (SLAB + 4)
        self.wstream = torch.cat(chunks)
        self.wbase = torch.tensor(wbase, dtype=torch.int64, device="cuda")
        self.stages_step = torch.tensor(stages_step, dtype=torch.int32, device="cuda")
        self.pinfo = torch.tensor(pinfo, dtype=torch.int32, device="cuda")
        self.meta = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.tile_col = torch.tensor(tile_col, dtype=torch.int32, device="cuda")
        self.stream_bytes = off

    def bind_prefix(self, n_valid: int):
        self.n_valid = n_valid
        inv = 1.0 / 10000.0 ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD)
        pos = (n_valid + torch.arange(T)).float()
        ang = pos[:, None] * inv[None, :]
        self.rope_cs.copy_(torch.stack([ang.cos(), ang.sin()], -1))

    def set_prefix(self, kp, vp, n_valid: int):
        for i in range(L):
            self.kc[i, :n_valid] = kp[i].half()
            self.vc[i, :n_valid] = vp[i].half()
        self.bind_prefix(n_valid)

    def params(self):
        P = ctypes.c_void_p
        fields = [ptr(self.wstream), ptr(self.wbase), ptr(self.stages_step), ptr(self.pinfo), ptr(self.meta),
                  ptr(self.tile_col), ptr(self.mod), ptr(self.rope_cs), ptr(self.w_in), ptr(self.b_in),
                  ptr(self.w_out), ptr(self.b_out), ptr(self.kc), ptr(self.vc), ptr(self.x), ptr(self.q),
                  ptr(self.hbuf), ptr(self.part_o), ptr(self.part_ml), ptr(self.attn), ptr(self.xt), ptr(self.bar), ptr(self.prof)]

        class Params(ctypes.Structure):
            _fields_ = [(f"p{i}", P) for i in range(len(fields))] + [
                ("n_valid", ctypes.c_int), ("nk_max", ctypes.c_int), ("nsteps", ctypes.c_int), ("dt", ctypes.c_float)]

        return Params(*fields, self.n_valid, self.nk_max, self.nsteps, -1.0 / self.nsteps)

    def launch(self):
        """Runs all steps on self.xt in place (noise in, final x_t out). Graph-capturable."""
        self._p = self.params()
        check(self.lib.pf_dec_launch(ctypes.byref(self._p), self.nb, stream()), "decoder")

    def __call__(self, noise: torch.Tensor) -> torch.Tensor:
        self.xt.copy_(noise)
        self.launch()
        return self.xt.clone()
