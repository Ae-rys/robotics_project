"""Helpers to find and load trained runs (runs/<name>/seed<k>/)."""

from __future__ import annotations

import glob
from pathlib import Path

import yaml

from .config import ROOT


def find_runs(patterns: list[str]) -> list[Path]:
    """Expand patterns like 'runs/ff_*' or 'runs/ff_rand/seed0' into run dirs containing a model."""
    out = []
    for pat in patterns:
        for p in sorted(glob.glob(str(ROOT / pat) if not Path(pat).is_absolute() else pat)):
            p = Path(p)
            has_model = lambda d: (d / "model.zip").exists() or (d / "model.pt").exists()  # noqa: E731
            cands = [p] if has_model(p) else sorted(q for q in p.glob("seed*") if q.is_dir() and has_model(q))
            out += [c for c in cands if c not in out]
    return out


def load_run(run_dir: str | Path, device: str = "cpu"):
    """Return (model, cfg) for a run directory."""
    from sb3_contrib import TQC
    from stable_baselines3 import DDPG, SAC, TD3

    algos = {"tqc": TQC, "sac": SAC, "td3": TD3, "ddpg": DDPG}
    run_dir = Path(run_dir)
    with open(run_dir / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    if cfg["algo"]["name"] == "rdpg":
        from .rdpg import RDPG

        return RDPG.load(run_dir / "model.pt", device=device), cfg

    from .envs import make_vec_env

    # HerReplayBuffer refuses to load without an env (it is only used for its spaces here).
    env = make_vec_env(cfg["env"], {}, n_envs=1, seed=0, subproc=False)
    model = algos[cfg["algo"]["name"]].load(run_dir / "model.zip", env=env, device=device,
                                            buffer_size=1)  # don't allocate a 1M-transition buffer
    return model, cfg
