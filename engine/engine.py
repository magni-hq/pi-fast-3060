"""pi-fast-3060: pi0.5 (openpi pi05_libero) on the RTX 3060 8 GB, one CUDA graph per frame.

    eng = PiFast3060(ckpt, prompt)                 # max_tokens: build for padded prompts (set_prompt switches)
    actions = eng.infer(base_img, wrist_img)        # numpy [10, 7], unnormalized LIBERO actions

Graph: uint8 images -> SigLIP + projector + Gemma-2B prefix (W8A8 int8 GEMMs, K/V into the decoder cache) ->
10-step flow-matching decoder (persistent W4A16 megakernel) -> quantile unnormalization.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from .decoder import Decoder
from .prefix import Prefix
from .ref_decoder import DecoderWeights


def tokenize(prompt: str) -> torch.Tensor:
    from openpi.models.tokenizer import PaligemmaTokenizer
    toks, mask = PaligemmaTokenizer(max_len=200).tokenize(prompt)
    return torch.from_numpy(np.asarray(toks)[np.asarray(mask)]).long()


class PiFast3060:
    def __init__(self, ckpt: str, prompt: str, max_tokens: int | None = None, nsteps: int = 10):
        tokens = tokenize(prompt)
        self.ckpt = ckpt
        self.max_tokens = max_tokens or tokens.numel()
        w = DecoderWeights.from_safetensors(ckpt + "/model.safetensors").w
        self.dec = Decoder(w, nsteps=nsteps, keep_ref=False)
        del w
        torch.cuda.empty_cache()
        self.pre = Prefix(ckpt, 512 + self.max_tokens, self.dec.kc, self.dec.vc)
        torch.cuda.empty_cache()
        st = json.load(open(f"{ckpt}/assets/physical-intelligence/libero/norm_stats.json"))["norm_stats"]["actions"]
        self.q01 = torch.tensor(st["q01"], device="cuda")
        self.q99 = torch.tensor(st["q99"], device="cuda")
        self.img_host = torch.empty(2, 224, 224, 3, dtype=torch.uint8).pin_memory()
        self.act_dev = torch.empty(10, 7, device="cuda")
        self.act_host = torch.empty(10, 7).pin_memory()
        self.noise = torch.empty(10, 32, device="cuda")
        self.fixed_noise = False
        self._graphs: dict[str, torch.cuda.CUDAGraph] = {}
        self.set_prompt(prompt)

    def _body(self):
        if not self.fixed_noise:
            self.noise.normal_()
        self.pre()
        self.dec.xt.copy_(self.noise)
        self.dec.launch()
        x = self.dec.xt[:, :7]
        self.act_dev.copy_((x + 1.0) / 2.0 * (self.q99 - self.q01 + 1e-6) + self.q01)

    def _capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(2):
                self._body()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        if not hasattr(self, "_pool"):  # one memory pool for every prompt's graph (they never run concurrently)
            self._pool = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(g, pool=self._pool), torch.no_grad():
            self._body()
        return g

    def set_prompt(self, prompt: str):
        """Switch the task instruction; one graph per prompt, cached."""
        if prompt in self._graphs:
            self.graph, n_valid, lang = self._graphs[prompt]
            self.pre.lang.copy_(lang)
            self.pre.n_keys = n_valid
            self.dec.bind_prefix(n_valid)
            return
        tokens = tokenize(prompt)
        assert tokens.numel() <= self.max_tokens, f"prompt has {tokens.numel()} tokens, engine built for {self.max_tokens}"
        padded = torch.cat([tokens, torch.zeros(self.max_tokens - tokens.numel(), dtype=tokens.dtype)])
        self.pre.set_prompt(padded, tokens.numel())
        self.n_valid = 512 + tokens.numel()
        self.dec.bind_prefix(self.n_valid)
        self.graph = self._capture()
        self._graphs[prompt] = (self.graph, self.n_valid, self.pre.lang.clone())

    def set_noise(self, noise: np.ndarray | None):
        """Fixed initial noise [10, 32] for accuracy tests (None: drawn on device every frame)."""
        self._graphs = {}
        self.fixed_noise = noise is not None
        if noise is not None:
            self.noise.copy_(torch.from_numpy(np.asarray(noise, np.float32)))
        prompt_state = (self.pre.lang.clone(), self.pre.n_keys, self.n_valid)
        self.graph = self._capture()
        self.pre.lang.copy_(prompt_state[0])

    def infer(self, base_img: np.ndarray, wrist_img: np.ndarray) -> np.ndarray:
        self.img_host[0].numpy()[...] = base_img
        self.img_host[1].numpy()[...] = wrist_img
        self.pre.imgs.copy_(self.img_host, non_blocking=True)
        self.graph.replay()
        self.act_host.copy_(self.act_dev, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return self.act_host.numpy().copy()
