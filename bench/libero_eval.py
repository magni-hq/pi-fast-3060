"""LIBERO closed-loop evaluation client: openpi's examples/libero/main.py loop (same preprocessing, wait steps,
replanning every 5 steps, max steps, seed), restricted to a subset of task ids so several processes can share one
policy server. Writes per-episode results as JSON.

    MUJOCO_GL=egl /workspace/libero_venv/bin/python bench/libero_eval.py --suite libero_10 --tasks 0 1 --out r.json
"""
import argparse
import collections
import json
import logging
import math
import pathlib
import time

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy

DUMMY_ACTION = [0.0] * 6 + [-1.0]
ENV_RESOLUTION = 256
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}


def quat2axisangle(quat):
    quat = quat.copy()
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--tasks", type=int, nargs="*", default=None)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--replan-steps", type=int, default=5)
    ap.add_argument("--wait-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--video-dir", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    np.random.seed(a.seed)
    suite = benchmark.get_benchmark_dict()[a.suite]()
    max_steps = MAX_STEPS[a.suite]
    client = websocket_client_policy.WebsocketClientPolicy(a.host, a.port)
    results = []
    for task_id in a.tasks if a.tasks is not None else range(suite.n_tasks):
        task = suite.get_task(task_id)
        init_states = suite.get_task_init_states(task_id)
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=ENV_RESOLUTION, camera_widths=ENV_RESOLUTION)
        env.seed(a.seed)
        prompt = str(task.language)
        for ep in range(a.trials):
            env.reset()
            obs = env.set_init_state(init_states[ep])
            plan = collections.deque()
            t, done, frames, n_calls, t0 = 0, False, [], 0, time.time()
            while t < max_steps + a.wait_steps:
                if t < a.wait_steps:  # let objects settle
                    obs, _, done, _ = env.step(DUMMY_ACTION)
                    t += 1
                    continue
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])  # rotate 180 like training data
                wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
                wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, 224, 224))
                if a.video_dir:
                    frames.append(img)
                if not plan:
                    el = {"observation/image": img, "observation/wrist_image": wrist,
                          "observation/state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                                               obs["robot0_gripper_qpos"])),
                          "prompt": prompt}
                    chunk = client.infer(el)["actions"]
                    n_calls += 1
                    assert len(chunk) >= a.replan_steps
                    plan.extend(chunk[: a.replan_steps])
                obs, _, done, _ = env.step(np.asarray(plan.popleft()).tolist())
                if done:
                    break
                t += 1
            results.append({"task_id": task_id, "task": prompt, "episode": ep, "success": bool(done), "steps": t,
                            "policy_calls": n_calls, "wall_s": time.time() - t0})
            n_ok = sum(r["success"] for r in results)
            logging.info("task %d ep %d: %s (%d steps) | so far %d/%d", task_id, ep, "success" if done else "failure",
                         t, n_ok, len(results))
            if a.video_dir:
                import imageio
                pathlib.Path(a.video_dir).mkdir(parents=True, exist_ok=True)
                imageio.mimwrite(pathlib.Path(a.video_dir) / f"t{task_id}_e{ep}_{'ok' if done else 'fail'}.mp4",
                                 frames, fps=10)
            pathlib.Path(a.out).write_text(json.dumps(results, indent=1))
        env.close()


if __name__ == "__main__":
    main()
