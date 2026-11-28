#!/usr/bin/env python
"""Sanity checks / visualisation of the randomized environment.

    python scripts/check_env.py gap                 # Peng Fig. 5: same open-loop actions, several domains
    python scripts/check_env.py sample peng_all -n 5  # print a few sampled dynamics vectors mu
    python scripts/check_env.py render real_C --model runs/ff_rand/seed0   # watch a policy (needs a display)
    python scripts/check_env.py video nominal real_D real_E --model runs/ff_rand/seed0 -n 4
    python scripts/check_env.py video nominal drake_nominal --model runs/ff_norand/seed0   # MuJoCo vs Drake
        # side-by-side GIF: same episodes (same initial state and goal) under each domain -> figures/videos/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from s2r.config import ROOT  # noqa: E402
from s2r.domains import resolve_domain  # noqa: E402
from s2r.envs import make_env  # noqa: E402


def open_loop_actions(T: int = 50) -> np.ndarray:
    """Move the gripper toward the puck side and sweep, a fixed command sequence."""
    t = np.arange(T)
    a = np.zeros((T, 4))
    a[:, 0] = 0.6 * np.sin(2 * np.pi * t / 25)
    a[:, 1] = 0.6 * np.cos(2 * np.pi * t / 40)
    a[:, 2] = -0.3 * (t < 10) + 0.1 * (t >= 10) * np.sin(2 * np.pi * t / 15)
    return a


def cmd_gap(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scripts.plot import PALETTE, TEXT, _save  # noqa: F401  (also applies the rcParams)

    acts = open_loop_actions()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharex=True)
    for i, dom in enumerate(args.domains):
        env = make_env({"time_feature": False}, dom, seed=0)
        obs, _ = env.reset(seed=args.seed)
        traj = [obs["observation"][:3]]
        for a in acts:
            obs, *_ = env.step(a)
            traj.append(obs["observation"][:3])
        traj = np.array(traj)
        for k, ax in enumerate(axes):
            ax.plot(traj[:, k], lw=2, color=PALETTE[i], ls=["-", "--", ":", "-."][i % 4], label=dom)
        env.close()
    for k, ax in enumerate(axes):
        ax.set_title(f"gripper {'xyz'[k]} (observed)", color=TEXT)
        ax.set_xlabel("control step")
    axes[0].set_ylabel("m")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Same command sequence, different dynamics (cf. Peng et al. Fig. 5)", color=TEXT, y=1.04)
    _save(fig, "dynamics_gap.png")


def cmd_sample(args):
    env = make_env({}, args.domain, seed=args.seed)
    get_mu = env.get_wrapper_attr("get_mu")
    print(f"domain {args.domain}: {resolve_domain(args.domain)}\n")
    for _ in range(args.n):
        env.reset()
        mu = get_mu()
        print({k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else (round(v, 4) if isinstance(v, float) else v))
               for k, v in mu.items()})


def cmd_render(args):
    from s2r.runs import load_run

    model, cfg = load_run(args.model) if args.model else (None, {"env": {}})
    env = make_env(cfg["env"], args.domain, seed=args.seed, render_mode="human")
    for ep in range(args.n):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        while not done:
            a = model.predict(obs, deterministic=True)[0] if model else env.action_space.sample()
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        print(f"episode {ep}: success={info['is_success']}")


def cmd_video(args):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    from s2r.runs import load_run

    model, cfg = load_run(args.model) if args.model else (None, {"env": {}, "name": "random"})
    envs = {d: make_env(cfg["env"], d, seed=args.seed, render_mode="rgb_array") for d in args.domains}
    for env in envs.values():  # closer camera than the FetchPush default (set before the first render)
        env.unwrapped.mujoco_renderer.default_cam_config = dict(
            distance=args.cam_distance, azimuth=150.0, elevation=-40.0, lookat=np.array([1.3, 0.75, 0.42]))
    W = args.size

    def tile(img, title, status=None):
        im = Image.fromarray(img).resize((W, W))
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, W, 22], fill=(255, 255, 255))
        dr.text((6, 5), title, fill=(25, 25, 25))
        if status is not None:
            col = (0, 138, 23) if status else (236, 70, 71)
            dr.rectangle([0, W - 26, W, W], fill=col)
            dr.text((6, W - 20), "SUCCESS" if status else "FAIL", fill=(255, 255, 255))
        return np.asarray(im)

    frames, summary = [], {d: [] for d in args.domains}
    seeds = args.seeds or [args.seed + ep for ep in range(args.n)]
    for ep, ep_seed in enumerate(seeds):
        per_dom = {}
        for d, env in envs.items():
            obs, _ = env.reset(seed=ep_seed)
            if model is not None and hasattr(model, "reset_state"):
                model.reset_state()
            imgs, done, info = [env.render()], False, {}
            while not done:
                a = model.predict(obs, deterministic=True)[0] if model else env.action_space.sample()
                obs, r, term, trunc, info = env.step(a)
                imgs.append(env.render())
                done = term or trunc
            ok = bool(info.get("is_success", 0.0))
            summary[d].append(ok)
            per_dom[d] = (imgs, ok)
        T = max(len(v[0]) for v in per_dom.values())
        for t in range(T + args.hold):
            row = []
            for d, (imgs, ok) in per_dom.items():
                last = t >= len(imgs) - 1
                row.append(tile(imgs[min(t, len(imgs) - 1)], f"{d}  ep {ep}  t={min(t, len(imgs) - 1)}",
                                ok if last else None))
            frames.append(np.concatenate(row, axis=1))
    out = Path(args.out) if args.out else ROOT / "figures" / "videos" / f"{cfg['name']}_{'_'.join(args.domains)}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, duration=1000 / args.fps, loop=0)
    for d, v in summary.items():
        print(f"{d:10s} success {np.mean(v):.2f}  " + " ".join("ok" if x else "FAIL" for x in v))
    print(f"Saved {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gap")
    g.add_argument("--domains", nargs="+", default=["nominal", "real_A", "real_B", "real_C", "real_D", "real_E"])
    g.add_argument("--seed", type=int, default=0)
    s = sp.add_parser("sample")
    s.add_argument("domain")
    s.add_argument("-n", type=int, default=5)
    s.add_argument("--seed", type=int, default=0)
    r = sp.add_parser("render")
    r.add_argument("domain")
    r.add_argument("--model", default=None)
    r.add_argument("-n", type=int, default=5)
    r.add_argument("--seed", type=int, default=0)
    v = sp.add_parser("video")
    v.add_argument("domains", nargs="+")
    v.add_argument("--model", default=None)
    v.add_argument("-n", type=int, default=4, help="episodes (same seeds in every domain)")
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--seeds", type=int, nargs="+", default=None, help="explicit episode seeds (overrides -n/--seed)")
    v.add_argument("--size", type=int, default=320, help="tile size in pixels")
    v.add_argument("--fps", type=int, default=25, help="25 = real time (0.04 s per control step)")
    v.add_argument("--hold", type=int, default=15, help="frames to hold the final state")
    v.add_argument("--cam-distance", type=float, default=1.1)
    v.add_argument("--out", default=None)
    args = p.parse_args()
    {"gap": cmd_gap, "sample": cmd_sample, "render": cmd_render, "video": cmd_video}[args.cmd](args)


if __name__ == "__main__":
    main()
