#!/usr/bin/env python
"""Robustness sweep: success rate as ONE dynamics parameter is varied, the rest fixed.

    python scripts/sweep.py runs/ff_norand runs/ff_rand --param puck_friction \
        --values 0.05 0.1 0.2 0.5 1 2 5 10 --base nominal --episodes 100

``--base`` is the domain providing all other parameters (e.g. nominal, real_A).
Output: results/sweep_<param>.csv  (plot with scripts/plot.py sweep ...).
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402


def _job(args):
    run_dir, base, param, value, episodes, seed = args
    import torch

    torch.set_num_threads(1)
    from s2r.domains import resolve_domain
    from s2r.envs import make_env
    from s2r.evaluation import run_episodes
    from s2r.runs import load_run

    model, cfg = load_run(run_dir)
    dom = {**resolve_domain(base), param: value}
    env = make_env(cfg["env"], dom, seed=seed)
    r = run_episodes(model, env, episodes, seed=seed)
    return dict(run=cfg["name"], seed=cfg["seed"], param=param, value=value, base=base, **r)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--param", required=True)
    p.add_argument("--values", nargs="+", type=float, required=True)
    p.add_argument("--base", default="nominal")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    from s2r.config import ROOT
    from s2r.domains import PARAMS
    from s2r.runs import find_runs

    if args.param not in PARAMS:
        sys.exit(f"Unknown param {args.param}; choose from {list(PARAMS)}")
    vals = [int(v) if PARAMS[args.param]["dtype"] is int else v for v in args.values]
    runs = find_runs(args.runs)
    jobs = [(str(r), args.base, args.param, v, args.episodes, args.seed) for r in runs for v in vals]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(_job, jobs))
    df = pd.DataFrame(rows)
    out = ROOT / (args.out or f"results/sweep_{args.param}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby(["run", "value"])["success"].mean().unstack("value").round(2).to_string())
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
