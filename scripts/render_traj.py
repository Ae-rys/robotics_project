"""Render trajectories recorded by scripts/drake_diag.py with a MuJoCo FetchPush "mirror" (MuJoCo only, no pydrake).

    python scripts/render_traj.py results/drake_traj/lstm_rand_long_real_D.npz \
        results/drake_traj/lstm_rand_long_drake_D.npz --episodes 0 1 2 3 --out figures/videos/mujoco_vs_drake_D.gif

Several files side by side = same episode seeds in each engine/domain.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import gymnasium as gym
    import gymnasium_robotics  # noqa: F401
    import imageio.v2 as imageio
    import mujoco
    from gymnasium_robotics.utils import mujoco_utils
    from PIL import Image, ImageDraw

    from s2r.domains import ARM_JOINTS

    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--hold", type=int, default=15)
    ap.add_argument("--cam-distance", type=float, default=1.1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    gym.register_envs(gymnasium_robotics)
    mir = gym.make("FetchPush-v4", render_mode="rgb_array").unwrapped
    mir.mujoco_renderer.default_cam_config = dict(distance=a.cam_distance, azimuth=150.0, elevation=-40.0,
                                                  lookat=np.array([1.3, 0.75, 0.42]))
    mir.reset(seed=0)
    data = [dict(np.load(f, allow_pickle=True), label=Path(f).stem) for f in a.npz]
    W = a.size

    def frame(d, ep, t):
        q, box = d["q"][ep], d["box"][ep]
        t = min(t, len(q) - 1)
        for n, v in zip(ARM_JOINTS, q[t]):
            mujoco_utils.set_joint_qpos(mir.model, mir.data, n, v)
        mujoco_utils.set_joint_qpos(mir.model, mir.data, "object0:joint", box[t])
        mir.goal = d["goal"][ep]
        mujoco.mj_forward(mir.model, mir.data)
        im = Image.fromarray(mir.render()).resize((W, W))
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, W, 22], fill=(255, 255, 255))
        dr.text((6, 5), f"{d['label']}  ep {ep}  t={t}", fill=(25, 25, 25))
        if t == len(q) - 1:
            ok = d["success"][ep] > 0.5
            dr.rectangle([0, W - 26, W, W], fill=(0, 138, 23) if ok else (236, 70, 71))
            dr.text((6, W - 20), "SUCCESS" if ok else "FAIL", fill=(255, 255, 255))
        return np.asarray(im)

    frames = []
    for ep in a.episodes:
        T = max(len(d["q"][ep]) for d in data)
        for t in range(T + a.hold):
            frames.append(np.concatenate([frame(d, ep, t) for d in data], axis=1))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, duration=1000 / a.fps, loop=0)
    for d in data:
        print(f"{d['label']:32s} " + " ".join("ok" if d["success"][e] > 0.5 else "FAIL" for e in a.episodes))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
