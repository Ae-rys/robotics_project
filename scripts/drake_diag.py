"""Record trajectories of a trained policy in MuJoCo and Drake, and summarize how episodes fail.

Per episode and step it stores the 7 arm joint angles, the box pose (pos + wxyz quaternion), the grip position, the
commanded Cartesian target (grip + 0.05 a) and the goal. The .npz files can be rendered anywhere with MuJoCo only
(scripts/render_traj.py), which gives Drake videos on machines without pydrake (Windows) or without an offscreen
GL that works with pydrake (Kaggle).

    python scripts/drake_diag.py runs/lstm_rand_long/seed0 --domains drake_nominal drake_D real_D -n 40
    -> results/drake_traj/<run>_<domain>.npz  and a summary table (results/drake_diag_<run>.csv)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from s2r.domains import ARM_JOINTS  # noqa: E402
from s2r.envs import make_env  # noqa: E402
from s2r.runs import load_run  # noqa: E402


def state(env):
    """(arm q[7], box pose[7]) for either engine."""
    u = env.unwrapped
    if hasattr(u, "sim"):  # Drake
        q = u.sim.plant.GetPositions(u.sim.pctx)[u.sim.q_idx]
        p, R = u.sim.box_pose()
        return np.asarray(q, float), np.concatenate([p, R.ToQuaternion().wxyz()])
    from gymnasium_robotics.utils import mujoco_utils
    q = [mujoco_utils.get_joint_qpos(u.model, u.data, n)[0] for n in ARM_JOINTS]
    return np.asarray(q, float), mujoco_utils.get_joint_qpos(u.model, u.data, "object0:joint").copy()


def tilt_deg(quat):
    w, x, y, z = quat
    up = 1 - 2 * (x * x + y * y)  # z component of the box's local z axis
    return float(np.degrees(np.arccos(np.clip(up, -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--domains", nargs="+", default=["drake_nominal", "drake_D"])
    ap.add_argument("-n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=777, help="episode e uses seed + e (as evaluate.py)")
    ap.add_argument("--out", default="results/drake_traj")
    a = ap.parse_args()

    model, cfg = load_run(a.run)
    name = Path(a.run).parent.name if Path(a.run).name.startswith("seed") else Path(a.run).name
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for dom in a.domains:
        env = make_env(cfg["env"], dom, seed=a.seed)
        rec = {k: [] for k in ("q", "box", "grip", "target", "goal", "success", "tilt_max", "track_err", "box_moved")}
        for ep in range(a.n):
            obs, _ = env.reset(seed=a.seed + ep)
            if hasattr(model, "reset_state"):
                model.reset_state()
            qs, boxes, grips, targets = [], [], [], []
            done, info = False, {}
            while not done:
                q, box = state(env)
                grip = obs["observation"][:3].copy()
                act = model.predict(obs, deterministic=True)[0]
                qs.append(q), boxes.append(box), grips.append(grip), targets.append(grip + 0.05 * np.asarray(act[:3]))
                obs, _, term, trunc, info = env.step(act)
                done = term or trunc
            q, box = state(env)
            qs.append(q), boxes.append(box), grips.append(obs["observation"][:3].copy()), targets.append(targets[-1])
            boxes, grips, targets = np.array(boxes), np.array(grips), np.array(targets)
            rec["q"].append(np.array(qs))
            rec["box"].append(boxes)
            rec["grip"].append(grips)
            rec["target"].append(targets)
            rec["goal"].append(obs["desired_goal"].copy())
            rec["success"].append(float(info.get("is_success", 0.0)))
            rec["tilt_max"].append(max(tilt_deg(b[3:]) for b in boxes))
            rec["track_err"].append(float(np.max(np.linalg.norm(grips[1:] - targets[:-1], axis=1))))
            rec["box_moved"].append(float(np.linalg.norm(boxes[-1, :2] - boxes[0, :2])))
        np.savez_compressed(out / f"{name}_{dom}.npz", domain=dom, **{k: np.array(v) for k, v in rec.items()})
        s, t, e, mv = (np.array(rec[k]) for k in ("success", "tilt_max", "track_err", "box_moved"))
        fail = s < 0.5
        rows.append(dict(run=name, domain=dom, n=a.n, success=s.mean(),
                         tipped30=(t > 30).mean(), tipped80=(t > 80).mean(),
                         tilt_med=np.median(t), track_err_med_mm=1e3 * np.median(e),
                         fail_tipped30=(t[fail] > 30).mean() if fail.any() else np.nan,
                         fail_box_moved_cm=1e2 * np.median(mv[fail]) if fail.any() else np.nan,
                         succ_box_moved_cm=1e2 * np.median(mv[~fail]) if (~fail).any() else np.nan))
        print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False), flush=True)
        env.close()
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/drake_diag_{name}.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
