"""Poster figures (vector PDF), from results/*.csv and poster/data/*.csv.

Run from the poster worktree root:
    python poster/scripts/make_figures.py              # plots only
    python poster/scripts/make_figures.py --extract    # first copy the learning curves (eval.csv of other worktrees) to poster/data/

Optional results picked up automatically when the files exist (Table II with Drake as the real world):
    results/table2_drake.csv   rows for ff_contact, ff_hist_contact and/or lstm_contact seed 1 (evaluate.py format)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path.cwd()
RES = Path(__import__("os").environ.get("RESULTS_DIR", str(ROOT / "results")))
OUT = ROOT / "poster" / "figures"
DATA = ROOT / "poster" / "data"
OUT.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

# Colors (reference categorical palette of the dataviz skill, light mode; baseline in neutral gray)
C = {
    "ff_norand": "#8c8c8c",        # FF no randomization (baseline)
    "lstm_rand_long": "#257de0",   # LSTM, Peng's ranges only (slot 1, blue)
    "lstm_contact": "#f47230",     # LSTM, Peng's ranges + contact (slot 2, orange)
    "ff_contact": "#00b894",       # FF, Peng + contact (slot 3, aqua)
    "ff_hist_contact": "#6a4ce2",  # FF + Hist, Peng + contact (slot 7, violet)
    "ink": "#191919",
    "ink2": "#666666",
    "grid": "#e6e6e6",
}
LABEL = {
    "ff_norand": "FF, no rand. (1M)",
    "lstm_rand_long": "LSTM, Peng ranges",
    "lstm_contact": "LSTM, Peng + contact",
    "ff_contact": "FF, Peng + contact",
    "ff_hist_contact": "FF+Hist, Peng + contact",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.edgecolor": C["ink2"],
    "axes.labelcolor": C["ink"],
    "xtick.color": C["ink2"],
    "ytick.color": C["ink2"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": C["grid"],
    "grid.linewidth": 0.6,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

PREVIEW = Path(__import__("os").environ.get("PREVIEW_DIR", "")) if __import__("os").environ.get("PREVIEW_DIR") else None


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    if PREVIEW is not None:
        PREVIEW.mkdir(parents=True, exist_ok=True)
        fig.savefig(PREVIEW / f"{name}.png", dpi=220)


WT = ROOT.parent  # .claude/worktrees
CURVE_SOURCES = {
    # run label: eval.csv path (read-only copies from the other worktrees, nominal domain only)
    "lstm_rand (1M, 40 upd/collect)": WT / "agent-a49b67588b822d38b" / "runs" / "lstm_rand" / "seed0" / "eval.csv",
    "lstm_norand (1M, 40 upd/collect)": WT / "agent-a49b67588b822d38b" / "runs" / "lstm_norand" / "seed0" / "eval.csv",
    "lstm_rand_long (4M, 10 upd/collect)": WT / "agent-a49b67588b822d38b" / "runs" / "lstm_rand_long" / "seed0" / "eval.csv",
    "lstm_contact (4M, 10 upd/collect)": WT / "drake-gap" / "runs" / "lstm_contact" / "seed0" / "eval.csv",
}


def extract_curves():
    rows = []
    for name, p in CURVE_SOURCES.items():
        df = pd.read_csv(p)
        df = df[df["domain"] == "nominal"][["timesteps", "domain", "success", "wall"]].copy()
        df.insert(0, "run", name)
        df["source"] = str(p.relative_to(WT.parent.parent)).replace("\\", "/")
        rows.append(df)
    out = pd.concat(rows)
    out.to_csv(DATA / "curves_nominal.csv", index=False)
    print(f"wrote {DATA / 'curves_nominal.csv'} ({len(out)} rows)")


def fig_budget():
    df = pd.read_csv(DATA / "curves_nominal.csv")
    fig, ax = plt.subplots(figsize=(3.35, 1.75))
    style = {
        "lstm_rand (1M, 40 upd/collect)": dict(color="#C62828", ls="-", lw=2.0, label="rand., 1M, 40 upd (reuse ~320x)"),
        "lstm_norand (1M, 40 upd/collect)": dict(color="#6A1B9A", ls="--", lw=1.6, label="no rand., 1M, 40 upd"),
        "lstm_rand_long (4M, 10 upd/collect)": dict(color=C["lstm_rand_long"], ls="-", lw=1.8, label="rand., 4M, 10 upd (reuse ~80x)"),
    }
    for run, st in style.items():
        d = df[df["run"] == run].sort_values("timesteps")
        ax.plot(d["timesteps"] / 1e6, d["success"], **st)
    ax.annotate("1M-step runs:\nstuck at chance", xy=(0.7, 0.11), xytext=(0.9, 0.30), fontsize=7.5, color="#C62828",
                arrowprops=dict(arrowstyle="->", color="#C62828", lw=0.7))
    ax.axhline(0.07, color=C["ink2"], lw=0.6, ls="--")
    ax.text(4.02, 0.07, "chance", va="center", ha="left", fontsize=7, color=C["ink2"])
    ax.annotate("take-off\n~2.6M", xy=(2.6, 0.52), xytext=(3.0, 0.22), fontsize=7.5, color=C["ink"],
                arrowprops=dict(arrowstyle="->", color=C["ink"], lw=0.7))
    ax.set_xlim(0, 4.0)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("env steps (M)")
    ax.set_ylabel("success (nominal)")
    ax.legend(loc="upper left", frameon=False, handlelength=1.5, labelspacing=0.15, fontsize=6.2, borderaxespad=0.1, title="steps, updates per collect", title_fontsize=6.4, alignment="left")
    save(fig, "fig_budget")
    plt.close(fig)
    print("fig_budget.pdf")


def load_drake():
    parts = [pd.read_csv(RES / "ff_norand_drake.csv"),  # 4 seeds (Table II ff_norand, 1M)
             pd.read_csv(RES / "lstm_rand_long_drake.csv"),
             pd.read_csv(RES / "contact_drake.csv")]
    extra = RES / "table2_drake.csv"
    if extra.exists():
        parts.append(pd.read_csv(extra))
    df = pd.concat(parts)
    df = df[df["domain"].str.startswith("drake_")]
    df = df[df["run"].isin(list(LABEL))]
    return df


def fig_drake_bars(height=2.75, suffix=""):
    df = load_drake()
    doms = ["drake_nominal", "drake_A", "drake_B", "drake_C", "drake_D", "drake_E"]
    runs = [r for r in LABEL if r in set(df["run"])]
    # mean over seeds per (run, domain); s.e. = binomial s.e. (1 seed) or std over seeds / sqrt(n_seeds)
    g = df.groupby(["run", "domain"])
    m = g["success"].mean()
    nseed = g["seed"].nunique()
    se = g.apply(lambda x: x["success"].std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float(x["success_se"].iloc[0]))
    xlabels = ["nom.", "A", "B", "C", "D", "E", "mean"]
    fig, ax = plt.subplots(figsize=(3.35, height))
    w = 0.8 / len(runs)
    x = np.arange(len(doms) + 1, dtype=float)
    x[-1] += 0.35
    for i, r in enumerate(runs):
        vals = [m.get((r, d), np.nan) for d in doms]
        errs = [se.get((r, d), 0.0) for d in doms]
        vals.append(np.nanmean(vals))
        errs.append(0.0)
        ns = int(nseed.xs(r, level="run").max())
        lab = LABEL[r] + (f" ({ns} seeds)" if ns > 1 else "")
        ax.bar(x + (i - (len(runs) - 1) / 2) * w, vals, width=w * 0.92, color=C[r], label=lab,
               yerr=errs, error_kw=dict(lw=0.6, capsize=0, ecolor=C["ink"]), zorder=3)
        ax.text(x[-1] + (i - (len(runs) - 1) / 2) * w, vals[-1] - 0.03, f"{vals[-1]:.2f}", ha="center", va="top",
                fontsize=7, color="white", fontweight="bold", rotation=90, zorder=5)
    ax.axhline(0.89, color=C["ink"], lw=0.9, ls="--", zorder=4)
    from matplotlib.lines import Line2D
    ax.axvline(x[-1] - 0.67, color=C["grid"], lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("success in Drake")
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([0], [0], color=C["ink"], lw=0.9, ls="--"))
    l.append("Peng: LSTM on the real robot (0.89)")
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, handlelength=1.4,
              columnspacing=0.8, labelspacing=0.25)
    save(fig, "fig_drake_bars" + suffix)
    plt.close(fig)
    print("fig_drake_bars.pdf", runs)


def fig_tasks():
    reach = pd.read_csv(RES / "tasks_reach.csv")
    slide = pd.concat([pd.read_csv(RES / "tasks_slide.csv"), pd.read_csv(RES / "tasks_slide_lstm.csv")])
    push = pd.concat([
        pd.read_csv(RES / "rdpgff_norand_1M_drake.csv"), pd.read_csv(RES / "rdpgff_norand_1M_realBC.csv"),
        pd.read_csv(RES / "rdpgff_norand_1M_realDE.csv")]).assign(run="push_ff_norand")
    push = pd.concat([push, pd.read_csv(RES / "lstm_rand_long_drake.csv").assign(run="push_lstm_rand")])
    push = push.drop_duplicates(["run", "seed", "domain"])

    def summarize(df, run, prefix):
        d = df[df["run"] == run]
        tg = [f"{prefix}real_{k}" for k in "ABCDE"]
        per_seed_nom = d[d["domain"] == "nominal"].groupby("seed")["success"].mean()
        per_seed_tg = d[d["domain"].isin(tg)].groupby("seed")["success"].mean()
        return per_seed_nom.mean(), per_seed_tg.mean(), d["seed"].nunique()

    panels = [
        ("Reach\n2e5 steps", reach, "reach_", [("reach_ff_norand", "FF no rand."), ("reach_ff_rand", "FF rand."),
                                                ("reach_lstm_rand", "LSTM rand.")]),
        ("Push\nMuJoCo targets", push, "", [("push_ff_norand", "FF no rand."), ("push_lstm_rand", "LSTM rand.")]),
        ("Slide\n2e6, old budget", slide, "slide_", [("slide_ff_norand", "FF no rand."), ("slide_ff_rand", "FF rand."),
                                                      ("slide_lstm_rand", "LSTM rand.")]),
    ]
    cols = {"FF no rand.": C["ff_norand"], "FF rand.": C["ff_contact"], "LSTM rand.": C["lstm_rand_long"]}
    fig, axes = plt.subplots(1, 3, figsize=(3.35, 1.75), sharey=True)
    for ax, (title, df, prefix, runs) in zip(axes, panels):
        w = 0.8 / len(runs)
        for i, (r, lab) in enumerate(runs):
            nom, tg, ns = summarize(df, r, prefix)
            xs = np.array([0, 1]) + (i - (len(runs) - 1) / 2) * w
            ax.bar(xs, [nom, tg], width=w * 0.92, color=cols[lab], label=lab, zorder=3)
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["nominal", "targets\nA-E"], fontsize=7)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("success")
    h, l = axes[2].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.55, -0.12), ncol=3, frameon=False, handlelength=1.0,
               columnspacing=0.8)
    fig.subplots_adjust(wspace=0.12, bottom=0.3)
    save(fig, "fig_tasks")
    plt.close(fig)
    print("fig_tasks.pdf")


if __name__ == "__main__":
    if "--extract" in sys.argv:
        extract_curves()
    fig_budget()
    fig_drake_bars()
    fig_drake_bars(3.5, "_t")    # taller variants: the poster picks the tallest that fits
    fig_drake_bars(4.3, "_tt")
    fig_tasks()
