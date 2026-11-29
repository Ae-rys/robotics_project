#!/usr/bin/env python
"""Figures and tables.

    python scripts/plot.py curves runs/ff_norand runs/ff_rand runs/ff_hist_rand   # Peng Fig. 6
    python scripts/plot.py bars   results/table2.csv                               # Peng Fig. 7 + Table II
    python scripts/plot.py sweep  results/sweep_puck_friction.csv                  # robustness curve
    python scripts/plot.py taskgain results/table2.csv results/tasks.csv --tasks reach push slide
                                                                # rand - no-rand gain per task and target

Figures go to figures/ (PNG). The bars command also prints a markdown table (mean ± std over seeds).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from s2r.config import ROOT  # noqa: E402

# Validated categorical palette (fixed order, never cycled). Colour follows the run name.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 10, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def colors_for(names: list[str]) -> dict[str, str]:
    names = list(dict.fromkeys(names))
    if len(names) > len(PALETTE):
        sys.exit(f"{len(names)} series > {len(PALETTE)} colours: plot fewer runs at once (small multiples).")
    return {n: PALETTE[i] for i, n in enumerate(names)}


def _save(fig, name: str) -> None:
    out = ROOT / "figures" / name
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    print(f"Saved {out}")


def cmd_curves(args):
    frames = []
    for pat in args.runs:
        for csv in sorted((ROOT).glob(f"{pat.rstrip('/')}/**/eval.csv")):
            df = pd.read_csv(csv)
            df["run"], df["seed"] = csv.parent.parent.name, csv.parent.name
            frames.append(df)
    if not frames:
        sys.exit("no eval.csv found")
    df = pd.concat(frames)
    df = df.drop_duplicates(["run", "seed", "timesteps", "domain"], keep="last")
    domains = args.domains or list(dict.fromkeys(df["domain"]))
    cmap = colors_for(list(dict.fromkeys(df["run"])))
    fig, axes = plt.subplots(1, len(domains), figsize=(3.2 * len(domains), 3.0), sharey=True, squeeze=False)
    for ax, dom in zip(axes[0], domains):
        sub = df[df["domain"] == dom]
        for run, g in sub.groupby("run", sort=False):
            # align seeds on a common grid of evaluation points
            piv = g.pivot_table(index="timesteps", columns="seed", values="success").sort_index().ffill()
            x, m, s = piv.index.values / 1e6, piv.mean(axis=1).values, piv.std(axis=1).fillna(0).values
            ax.plot(x, m, lw=2, color=cmap[run], label=f"{run} (n={piv.shape[1]})")
            ax.fill_between(x, m - s, m + s, color=cmap[run], alpha=0.15, lw=0)
        ax.set_title(dom, color=TEXT)
        ax.set_xlabel("env steps (M)")
        ax.set_ylim(-0.02, 1.02)
    axes[0][0].set_ylabel("success rate")
    axes[0][-1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Learning curves: mean ± std over seeds", color=TEXT)
    _save(fig, args.out or "learning_curves.png")


def cmd_bars(args):
    df = pd.read_csv(ROOT / args.csv if not Path(args.csv).is_absolute() else args.csv)
    runs = args.order or list(dict.fromkeys(df["run"]))
    domains = args.domains or list(dict.fromkeys(df["domain"]))
    agg = df.groupby(["run", "domain"])["success"].agg(["mean", "std", "count"]).fillna(0)

    # Markdown table, Peng Table II style.
    print("| model | " + " | ".join(domains) + " |")
    print("|---|" + "---|" * len(domains))
    for r in runs:
        cells = [f"{agg.loc[(r, d), 'mean']:.2f} ± {agg.loc[(r, d), 'std']:.2f}" if (r, d) in agg.index else "-"
                 for d in domains]
        print(f"| {r} | " + " | ".join(cells) + " |")

    cmap = colors_for(runs)
    fig, ax = plt.subplots(figsize=(1.2 + 1.1 * len(domains) * max(1, len(runs) / 3), 3.2))
    width = 0.8 / len(runs)
    xs = np.arange(len(domains))
    for i, r in enumerate(runs):
        m = [agg.loc[(r, d), "mean"] if (r, d) in agg.index else np.nan for d in domains]
        s = [agg.loc[(r, d), "std"] if (r, d) in agg.index else 0 for d in domains]
        ax.bar(xs + (i - (len(runs) - 1) / 2) * width, m, width * 0.92, yerr=s, color=cmap[r], label=r,
               error_kw=dict(ecolor=TEXT2, lw=1, capsize=2))
    ax.set_xticks(xs, domains)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("success rate")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=min(4, len(runs)), loc="upper center", bbox_to_anchor=(0.5, 1.18), fontsize=8)
    _save(fig, args.out or f"bars_{Path(args.csv).stem}.png")


def cmd_sweep(args):
    df = pd.read_csv(ROOT / args.csv if not Path(args.csv).is_absolute() else args.csv)
    param = df["param"].iloc[0]
    cmap = colors_for(list(dict.fromkeys(df["run"])))
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    for run, g in df.groupby("run", sort=False):
        a = g.groupby("value")["success"].agg(["mean", "std"]).fillna(0)
        ax.plot(a.index, a["mean"], lw=2, marker="o", ms=4, color=cmap[run], label=run)
        ax.fill_between(a.index, a["mean"] - a["std"], a["mean"] + a["std"], color=cmap[run], alpha=0.15, lw=0)
    vals = df["value"].values
    if vals.min() > 0 and vals.max() / vals.min() > 20:
        ax.set_xscale("log")
    ax.set_xlabel(f"{param}  (others: {df['base'].iloc[0]})")
    ax.set_ylabel("success rate")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=8)
    _save(fig, args.out or f"sweep_{param}.png")


TASK_RUN = re.compile(r"^(?:(?P<task>[a-z]+)_)?(?P<model>ff_rand|lstm_rand|ff_norand)$")


def cmd_taskgain(args):
    """Randomization gain per task and target: mean success of <task>_ff_rand (and <task>_lstm_rand)
    minus <task>_ff_norand, over seeds. Push runs have no prefix (ff_rand, ff_norand, lstm_rand)."""
    df = pd.concat([pd.read_csv(ROOT / c if not Path(c).is_absolute() else c) for c in args.csv])
    m = df["run"].str.extract(TASK_RUN)
    df = df.assign(task=m["task"].fillna("push"), model=m["model"]).dropna(subset=["model"])
    agg = df.groupby(["task", "model", "domain"])["success"].agg(["mean", "std", "count"])
    tasks = args.tasks or list(dict.fromkeys(df["task"]))
    series = [s for s in ("ff_rand", "lstm_rand") if s in set(df["model"])]
    labels = {"ff_rand": "FF rand - FF no-rand", "lstm_rand": "LSTM rand - FF no-rand"}  # ASCII: Windows consoles
    cmap = colors_for(series)
    rows = []
    for t in tasks:
        doms = list(dict.fromkeys(df[df["task"] == t]["domain"]))
        for d in doms:
            if (t, "ff_norand", d) not in agg.index:
                continue
            base = agg.loc[(t, "ff_norand", d)]
            for s in series:
                if (t, s, d) in agg.index:
                    r = agg.loc[(t, s, d)]
                    # std of a difference of independent means over seeds (0 if a single seed)
                    se = np.sqrt(np.nan_to_num(r["std"]) ** 2 / r["count"] + np.nan_to_num(base["std"]) ** 2 / base["count"])
                    rows.append(dict(task=t, domain=d, series=s, gain=r["mean"] - base["mean"], se=se,
                                     norand=base["mean"], rand=r["mean"]))
    if not rows:
        sys.exit("no (<task>_ff_norand, <task>_ff_rand|lstm_rand) pair found in the csv(s)")
    g = pd.DataFrame(rows)
    print("| task | target | FF no-rand | " + " | ".join(f"{labels[s]}" for s in series) + " |")
    print("|---|---|---|" + "---|" * len(series))
    for (t, d), sub in g.groupby(["task", "domain"], sort=False):
        cells = [f"{sub[sub.series == s].gain.iloc[0]:+.2f} ± {sub[sub.series == s].se.iloc[0]:.2f}"
                 if (sub.series == s).any() else "-" for s in series]
        print(f"| {t} | {d} | {sub.norand.iloc[0]:.2f} | " + " | ".join(cells) + " |")

    tasks = [t for t in tasks if (g.task == t).any()]
    fig, axes = plt.subplots(1, len(tasks), figsize=(0.9 + 0.75 * g.groupby("task").domain.nunique().max() * len(tasks), 3.2),
                             sharey=True, squeeze=False)
    width = 0.8 / len(series)
    for ax, t in zip(axes[0], tasks):
        sub = g[g.task == t]
        doms = list(dict.fromkeys(sub.domain))
        xs = np.arange(len(doms))
        for i, s in enumerate(series):
            ss = sub[sub.series == s].set_index("domain").reindex(doms)
            ax.bar(xs + (i - (len(series) - 1) / 2) * width, ss.gain, width * 0.92, yerr=ss.se.fillna(0),
                   color=cmap[s], label=labels[s], error_kw=dict(ecolor=TEXT2, lw=1, capsize=2))
        ax.axhline(0, color=TEXT2, lw=1)
        ax.set_xticks(xs, [d.replace(f"{t}_real_", "real_") for d in doms], rotation=45, ha="right")
        ax.set_title(t, color=TEXT)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Δ success (rand - no-rand)")
    axes[0][0].set_ylim(-1.05, 1.05)
    axes[0][-1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Randomization gain per task and target (difference of means ± s.e. over seeds)", color=TEXT, y=1.04)
    _save(fig, args.out or "taskgain.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("curves")
    c.add_argument("runs", nargs="+")
    c.add_argument("--domains", nargs="*")
    c.add_argument("--out")
    b = sp.add_parser("bars")
    b.add_argument("csv")
    b.add_argument("--domains", nargs="*")
    b.add_argument("--order", nargs="*", help="run names, in display order")
    b.add_argument("--out")
    s = sp.add_parser("sweep")
    s.add_argument("csv")
    s.add_argument("--out")
    t = sp.add_parser("taskgain", help="randomization gain (rand - no-rand) per task and target")
    t.add_argument("csv", nargs="+", help="evaluate.py csv(s), e.g. results/table2.csv results/tasks.csv")
    t.add_argument("--tasks", nargs="*", help="panel order, e.g. reach push slide")
    t.add_argument("--out")
    args = p.parse_args()
    {"curves": cmd_curves, "bars": cmd_bars, "sweep": cmd_sweep, "taskgain": cmd_taskgain}[args.cmd](args)


if __name__ == "__main__":
    main()
