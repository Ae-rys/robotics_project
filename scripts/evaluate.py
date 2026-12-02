#!/usr/bin/env python
"""Evaluate trained policies on several domains ("sim" vs pseudo-"real").

    python scripts/evaluate.py runs/ff_norand runs/ff_rand runs/ff_hist_rand \
        --domains peng_all real_A real_B real_C real_D real_E --episodes 200 --out results/table2.csv

    python scripts/evaluate.py runs/ff_norand --domains nominal drake_nominal drake_A drake_D --out results/drake.csv
        # drake_* domains run in a second physics engine (Drake, s2r/drake_fetch.py), ~3x slower than MuJoCo

    python scripts/evaluate.py runs/reach_* runs/slide_* --domains auto --out results/tasks.csv
        # other tasks: each run on the eval domains of its own config (reach_real_*, slide_real_*)

Each episode uses seed (base_seed + i) for every model => common random numbers across models.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402


def _eval_one(args):
    run_dir, domains, episodes, seed = args
    import torch

    torch.set_num_threads(1)
    from s2r.evaluation import evaluate_domains
    from s2r.runs import load_run

    model, cfg = load_run(run_dir)
    if domains == ["auto"]:  # each run on its own config's domains (mixed tasks: Push / Reach / Slide)
        domains = cfg.get("final_eval", {}).get("domains") or cfg["eval"]["domains"]
    res =evaluate_domains(model, cfg["env"], {d: d for d in domains}, episodes, seed=seed)
    return [dict(run=cfg["name"], seed=cfg["seed"], path=str(run_dir), domain=d, **r) for d, r in res.items()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run dirs or glob patterns (relative to project root)")
    p.add_argument("--domains", nargs="+", default=["nominal", "peng_all", "real_A", "real_B", "real_C", "real_D", "real_E"],
                   help="domain names, or 'auto' = each run's own eval domains (needed for Reach/Slide runs)")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="results/eval.csv")
    args = p.parse_args()

    from s2r.config import ROOT
    from s2r.runs import find_runs

    runs = find_runs(args.runs)
    if not runs:
        sys.exit(f"No run with a model.zip matches {args.runs}")
    print(f"Evaluating {len(runs)} runs on {args.domains} ({args.episodes} episodes each)")
    jobs = [(str(r), args.domains, args.episodes, args.seed) for r in runs]
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for res in ex.map(_eval_one, jobs):
            rows += res
            print(f"  {res[0]['run']}/seed{res[0]['seed']}: " + "  ".join(f"{r['domain']}={r['success']:.2f}" for r in res))
    df = pd.DataFrame(rows)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved {out}\n")
    summary = df.groupby(["run", "domain"])["success"].agg(["mean", "std", "count"]).unstack("domain")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
