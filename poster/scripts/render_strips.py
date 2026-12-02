"""Poster film strips: replay results/drake_traj/*.npz in a MuJoCo FetchPush mirror (same as scripts/render_traj.py)
and save 5 frames (t = 0, 12, 25, 37, 50) of one episode side by side as a PNG. Also renders plain task frames.

Run from the poster worktree root:
    python poster/scripts/render_strips.py poster/figures [all|strips|tasks]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import gymnasium as gym  # noqa: E402
import gymnasium_robotics  # noqa: E402,F401
import mujoco  # noqa: E402
from gymnasium_robotics.utils import mujoco_utils  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
import matplotlib  # noqa: E402

from s2r.domains import ARM_JOINTS  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "poster" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FONT_PATH = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans-Bold.ttf")
TIMES = [int(t) for t in os.environ.get("STRIP_T", "0,12,25,37,50").split(",")]
SUFFIX = os.environ.get("STRIP_SUFFIX", "")   # e.g. _f3 for a 3-frame variant (taller per width)
PX = 420          # rendered frame size (square), cropped below
GAP = 6           # white gap between frames (px)

gym.register_envs(gymnasium_robotics)


def font(size):
    return ImageFont.truetype(FONT_PATH, size)


def make_mirror(width=PX, height=PX):
    mir = gym.make("FetchPush-v4", render_mode="rgb_array", width=width, height=height).unwrapped
    mir.reset(seed=0)
    return mir


def set_cam(env, lookat, distance, azimuth=150.0, elevation=-40.0):
    r = env.mujoco_renderer
    r.default_cam_config = dict(distance=distance, azimuth=azimuth, elevation=elevation, lookat=np.asarray(lookat))
    # The viewer is created lazily; if it already exists, update its camera directly.
    v = getattr(r, "viewer", None)
    if v is not None and hasattr(v, "cam"):
        v.cam.distance = distance
        v.cam.azimuth = azimuth
        v.cam.elevation = elevation
        v.cam.lookat[:] = lookat


def frame(mir, d, ep, t):
    q, box = d["q"][ep], d["box"][ep]
    t = min(t, len(q) - 1)
    for n, v in zip(ARM_JOINTS, q[t]):
        mujoco_utils.set_joint_qpos(mir.model, mir.data, n, v)
    mujoco_utils.set_joint_qpos(mir.model, mir.data, "object0:joint", box[t])
    mir.goal = d["goal"][ep]
    mujoco.mj_forward(mir.model, mir.data)
    return Image.fromarray(mir.render().copy())


def strip(npz, ep, out, tag_time=True):
    d = dict(np.load(npz, allow_pickle=True))
    mir = make_mirror()
    box0 = d["box"][ep][0][:3]
    goal = d["goal"][ep]
    look = 0.5 * (box0 + goal)
    look[2] = 0.43
    span = float(np.linalg.norm(box0[:2] - goal[:2]))
    # Side view, perpendicular to the push direction (box start -> goal), from the side away from the robot,
    # so that tipping of the box is visible.
    dx, dy = goal[:2] - box0[:2]
    push_az = np.degrees(np.arctan2(dy, dx))
    az = push_az + 90.0
    if np.cos(np.radians(az)) > 0:      # camera forward must point towards -x (camera on the far side)
        az = push_az - 90.0
    az += float(os.environ.get("CAM_AZ_OFF", 20))
    set_cam(mir, look, distance=float(os.environ.get("CAM_D", 0.50)) + 0.85 * span,
            azimuth=az, elevation=float(os.environ.get("CAM_EL", -25)))
    ims = []
    for t in TIMES:
        im = frame(mir, d, ep, t)
        # crop to 4:3 (remove top/bottom), keeps the table area
        w, h = im.size
        ch = int(w * 0.75)
        top = int((h - ch) * 0.3)   # keep more of the upper part (the lower part is empty table)
        im = im.crop((0, top, w, top + ch))
        dr = ImageDraw.Draw(im)
        if tag_time:
            dr.rectangle([0, 0, 92, 34], fill=(255, 255, 255))
            dr.text((6, 4), f"t={t}", fill=(20, 20, 20), font=font(24))
        if t == TIMES[-1]:
            ok = d["success"][ep] > 0.5
            col = (0, 138, 23) if ok else (200, 40, 40)
            txt = "SUCCESS" if ok else "FAIL"
            W, H = im.size
            dr.rectangle([W - 132, H - 38, W, H], fill=col)
            dr.text((W - 124, H - 34), txt, fill=(255, 255, 255), font=font(24))
        ims.append(im)
    W, H = ims[0].size
    canvas = Image.new("RGB", (len(ims) * W + (len(ims) - 1) * GAP, H), (255, 255, 255))
    for i, im in enumerate(ims):
        canvas.paste(im, (i * (W + GAP), 0))
    # final size: ~ 1700 px wide (enough for ~140 mm at 300 dpi)
    scale = 1700 / canvas.size[0]
    canvas = canvas.resize((1700, int(canvas.size[1] * scale)), Image.LANCZOS)
    canvas.save(out, optimize=True)
    print(f"{out}: {Path(npz).stem} ep {ep} success={d['success'][ep]} tilt_max={d['tilt_max'][ep]:.0f}")


def task_frames(out):
    specs = [("FetchReach-v4", "Reach", 1.0, [1.3, 0.75, 0.55]),
             ("FetchPush-v4", "Push", 1.0, [1.3, 0.75, 0.45]),
             ("FetchSlide-v4", "Slide", 1.7, [1.45, 0.75, 0.45])]
    ims = []
    for env_id, name, dist, look in specs:
        env = gym.make(env_id, render_mode="rgb_array", width=PX, height=PX).unwrapped
        env.reset(seed=3)
        set_cam(env, look, distance=dist)
        im = Image.fromarray(env.render().copy())
        w, h = im.size
        ch = int(w * 0.8)
        top = (h - ch) // 2
        im = im.crop((0, top, w, top + ch))
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 110, 36], fill=(255, 255, 255))
        dr.text((8, 4), name, fill=(20, 20, 20), font=font(26))
        ims.append(im)
        env.close()
    W, H = ims[0].size
    canvas = Image.new("RGB", (3 * W + 2 * GAP, H), (255, 255, 255))
    for i, im in enumerate(ims):
        canvas.paste(im, (i * (W + GAP), 0))
    scale = 1200 / canvas.size[0]
    canvas = canvas.resize((1200, int(canvas.size[1] * scale)), Image.LANCZOS)
    canvas.save(out, optimize=True)
    print(out)


if __name__ == "__main__":
    T = ROOT / "results" / "drake_traj"
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    if which in ("all", "strips"):
        EP_NOM = int(os.environ.get("EP_NOM", 3))   # drake_nominal: lstm_rand_long fails, lstm_contact succeeds
        EP_D = int(os.environ.get("EP_D", 0))       # friction 3: MuJoCo twin succeeds, Drake fails
        strip(T / "lstm_rand_long_drake_nominal.npz", EP_NOM, OUT / f"strip_drake_nominal_rand{SUFFIX}.png")
        strip(T / "lstm_contact_drake_nominal.npz", EP_NOM, OUT / f"strip_drake_nominal_contact{SUFFIX}.png")
        strip(T / "lstm_contact_mjtwin_D.npz", EP_D, OUT / f"strip_mjtwin_D_contact{SUFFIX}.png")
        strip(T / "lstm_contact_drake_D.npz", EP_D, OUT / f"strip_drake_D_contact{SUFFIX}.png")
    if which in ("all", "tasks"):
        task_frames(OUT / "tasks_frames.png")
