"""Box 6 figure (fig_budget.pdf): the recurrent critic fails at a high replay ratio, not for lack of steps.

Same LSTM agent, randomized from the first episode (peng_all), nominal success during training:
- lstm_rand_5M   (Kaggle, 2 seeds): 5M steps at 40 updates/collect (reuse ~320x)  -> chance for all 5M steps
- lstm_rand_long (seed 0):          4M steps at 10 updates/collect (reuse ~80x)   -> take-off at ~2.6M

Run from the project root:  .venv/bin/python poster/scripts/fig_budget.py
Inputs: runs/lstm_rand_5M/seed{0,1}/eval.csv (local runs) and poster/data/curves_nominal.csv (lstm_rand_long,
extracted from the collaborator's run). The lstm_rand_5M curves are appended to poster/data/curves_nominal.csv so
that the figure can be rebuilt without the runs.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "poster" / "data" / "curves_nominal.csv"
OUT = ROOT / "poster" / "figures" / "fig_budget.pdf"
RUN_5M = "lstm_rand_5M (5M, 40 upd/collect)"
RUN_LONG = "lstm_rand_long (4M, 10 upd/collect)"

# Same style as poster/scripts/make_figures.py
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
    "ytick.color": "#666666", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def add_5m_curves(df: pd.DataFrame) -> pd.DataFrame:
    """Append the nominal curves of runs/lstm_rand_5M/seed*/eval.csv (once)."""
    if df["run"].str.startswith(RUN_5M).any():
        return df
    rows = []
    for seed in (0, 1):
        p = ROOT / "runs" / "lstm_rand_5M" / f"seed{seed}" / "eval.csv"
        d = pd.read_csv(p)
        d = d[d["domain"] == "nominal"][["timesteps", "domain", "success", "wall"]].copy()
        d.insert(0, "run", f"{RUN_5M} seed{seed}")
        d["source"] = f"runs/lstm_rand_5M/seed{seed}/eval.csv"
        rows.append(d)
    out = pd.concat([df, *rows], ignore_index=True)
    out.to_csv(DATA, index=False)
    print(f"appended lstm_rand_5M curves to {DATA}")
    return out


def main():
    df = add_5m_curves(pd.read_csv(DATA))
    fig, ax = plt.subplots(figsize=(3.35, 1.75))
    red, blue = "#C62828", "#257de0"
    d5 = (df[df["run"].str.startswith(RUN_5M)].groupby("timesteps")["success"].mean().sort_index())
    ax.plot(d5.index / 1e6, d5.values, color=red, lw=1.8, label="40 upd/collect, reuse 320x")
    d = df[df["run"] == RUN_LONG].sort_values("timesteps")
    ax.plot(d["timesteps"] / 1e6, d["success"], color=blue, lw=1.8, label="10 upd/collect, reuse 80x")
    ax.axhline(0.07, color="#666666", lw=0.6, ls=":")
    ax.text(5.02, 0.07, "chance", va="center", ha="left", fontsize=7, color="#666666")
    ax.annotate("2 seeds, 5M steps:\nstill at chance", xy=(4.5, 0.10), xytext=(4.2, 0.42), fontsize=7.5, color=red,
                ha="center", arrowprops=dict(arrowstyle="->", color=red, lw=0.7))
    ax.annotate("take-off\n~2.6M", xy=(2.55, 0.45), xytext=(1.45, 0.33), fontsize=7.5, color=blue, ha="center",
                arrowprops=dict(arrowstyle="->", color=blue, lw=0.7))
    ax.set_xlim(0, 5.0)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("env steps (M)")
    ax.set_ylabel("success (nominal)")
    ax.legend(loc="upper left", frameon=False, handlelength=1.6, labelspacing=0.15, fontsize=6.2, borderaxespad=0.1,
              title="same LSTM agent, randomized", title_fontsize=6.4, alignment="left")
    fig.savefig(OUT)
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
