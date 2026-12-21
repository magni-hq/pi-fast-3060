"""pi-fast-3060 as an openpi websocket policy server (the protocol of openpi's examples/libero/main.py).

    cd /workspace/pi-fast-3060 && /workspace/openpi/.venv/bin/python -m bench.libero_server [--port 8000]

Observation keys (openpi LIBERO client): "observation/image", "observation/wrist_image" (uint8 224x224x3, already
rotated and resized with padding by the client), "observation/state" (unused by pi05_libero: no state in the prompt),
"prompt". Returns {"actions": [10, 7]} unnormalized, like openpi's pi05_libero policy.
"""
import argparse
import logging
import time

import numpy as np
from openpi.serving import websocket_policy_server

from engine.engine import PiFast3060

CKPT = "/workspace/ckpt/pi05_libero_pytorch"
PROMPT = "pick up the black bowl and place it on the plate"


class Policy:
    def __init__(self, eng: PiFast3060):
        self.eng, self.prompt, self.calls, self.t_infer = eng, None, 0, 0.0

    @property
    def metadata(self):
        return {}

    def infer(self, obs: dict) -> dict:
        prompt = str(obs["prompt"])
        if prompt != self.prompt:
            self.eng.set_prompt(prompt)
            self.prompt = prompt
            logging.info("prompt: %s (%d tokens)", prompt, self.eng.n_valid - 512)
        t0 = time.perf_counter()
        actions = self.eng.infer(np.asarray(obs["observation/image"], np.uint8),
                                 np.asarray(obs["observation/wrist_image"], np.uint8))
        self.t_infer += time.perf_counter() - t0
        self.calls += 1
        if self.calls % 2000 == 0:
            logging.info("%d calls, mean infer %.3f ms", self.calls, self.t_infer / self.calls * 1e3)
        return {"actions": actions}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--steps", type=int, default=10, help="denoise steps (10 = openpi)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    eng = PiFast3060(CKPT, PROMPT, max_tokens=a.max_tokens, nsteps=a.steps)
    logging.info("pi-fast-3060 ready (%d denoise steps), serving on port %d", a.steps, a.port)
    websocket_policy_server.WebsocketPolicyServer(Policy(eng), host="0.0.0.0", port=a.port).serve_forever()


if __name__ == "__main__":
    main()
