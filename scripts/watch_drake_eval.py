#!/usr/bin/env python
"""Wait for runs pushed by the collaborator, then evaluate them in MuJoCo + Drake and update the poster.

Every --interval seconds: `git fetch --all`, look for runs/<name>/seed<k>/model.pt on every remote branch. When a
target appears (it is pushed only once the run is finished):
  1. copy the run files from that branch into runs/<name>/seed<k>/ (never overwrites an existing local run);
  2. evaluate it on nominal, peng_contact and the 6 Drake domains (200 episodes, 3 processes in parallel);
  3. append the rows to results/table2_drake.csv (read by poster/scripts/make_figures.py);
  4. regenerate fig_drake_bars{,_t,_tt}.pdf, fill the matching TBD cells of box 8 in poster/poster.tex,
     recompile poster/poster.pdf.
No git commit / push. Stops when every target is done or after --hours.

    .venv/bin/python scripts/watch_drake_eval.py --targets ff_contact:0 lstm_contact:1
    .venv/bin/python scripts/watch_drake_eval.py --targets ff_hist_contact:0 --once --dry-run   # test detection
Log: results/watch_drake_eval.log
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")
LOG = ROOT / "results" / "watch_drake_eval.log"
FILES = ["config.yaml", "eval.csv", "progress.csv", "final_eval.csv", "model.pt"]
SPLITS = [["nominal", "peng_contact", "drake_nominal", "drake_A"], ["drake_B", "drake_C"], ["drake_D", "drake_E"]]
DRAKE = ["drake_nominal", "drake_A", "drake_B", "drake_C", "drake_D", "drake_E"]
# poster box 8 column of each run (cells: 0 label, 1 LSTM "seed0 / seed1", 2 FF, 3 FF+Hist, 4 FF no rand.)
COLUMN = {"ff_contact": 2, "ff_hist_contact": 3, "lstm_contact": 1}


def log(msg: str) -> None:
    line = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def git(*args: str, check: bool = True) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=check).stdout


def find_branch(name: str, seed: int) -> str | None:
    """Remote branch whose tip contains runs/<name>/seed<seed>/model.pt (most recently committed one)."""
    best, best_t = None, -1
    for b in git("branch", "-r", "--format=%(refname:short)").split():
        if b.endswith("/HEAD"):
            continue
        if git("ls-tree", "--name-only", b, f"runs/{name}/seed{seed}/model.pt", check=False).strip():
            t = int(git("log", "-1", "--format=%ct", b).strip())
            if t > best_t:
                best, best_t = b, t
    return best


def extract(branch: str, name: str, seed: int) -> Path:
    d = ROOT / "runs" / name / f"seed{seed}"
    if (d / "model.pt").exists():
        log(f"{name} seed{seed}: local copy already exists, not overwritten")
        return d
    d.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        r = subprocess.run(["git", "show", f"{branch}:runs/{name}/seed{seed}/{f}"], cwd=ROOT, capture_output=True)
        if r.returncode == 0:
            (d / f).write_bytes(r.stdout)
    log(f"{name} seed{seed}: copied from {branch} -> {d.relative_to(ROOT)}")
    return d


def evaluate(name: str, seed: int) -> pd.DataFrame:
    run_dir = f"runs/{name}/seed{seed}"
    procs, outs = [], []
    for i, doms in enumerate(SPLITS):
        out = ROOT / "results" / f"_watch_{name}_s{seed}_part{i}.csv"
        outs.append(out)
        logf = open(out.with_suffix(".log"), "w")
        procs.append(subprocess.Popen([PY, "scripts/evaluate.py", run_dir, "--domains", *doms, "--episodes", "200",
                                       "--workers", "1", "--out", str(out)], cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f"evaluate.py failed (exit codes {codes}), see results/_watch_*.log")
    df = pd.concat([pd.read_csv(o) for o in outs], ignore_index=True)
    for o in outs:
        o.unlink()
        o.with_suffix(".log").unlink()
    return df


def already_done(name: str, seed: int) -> bool:
    p = ROOT / "results" / "table2_drake.csv"
    if not p.exists():
        return False
    d = pd.read_csv(p)
    return bool(((d["run"] == name) & (d["seed"] == seed) & (d["domain"] == "drake_E")).any())


def append_results(df: pd.DataFrame) -> None:
    p = ROOT / "results" / "table2_drake.csv"
    old = pd.read_csv(p) if p.exists() else pd.DataFrame()
    allr = pd.concat([old, df], ignore_index=True).drop_duplicates(["run", "seed", "domain"], keep="last")
    allr.to_csv(p, index=False)
    log(f"results/table2_drake.csv: {len(allr)} rows")


def fmt(v: float, nd: int) -> str:
    """nd=3: 3 decimals but at least 2 (0.975, 0.92, 0.90); nd=2: 2 decimals."""
    s = f"{v:.{nd}f}"
    return s[:-1] if nd == 3 and s.endswith("0") else s


def fill_poster(name: str, seed: int, df: pd.DataFrame) -> None:
    s = df.set_index("domain")["success"]
    vals = {"MuJoCo, nominal": fmt(s["nominal"], 3), "Drake, nominal": fmt(s["drake_nominal"], 3),
            "\\textbf{Drake, mean (6)}": fmt(s[DRAKE].mean(), 2)}
    col = COLUMN.get(name)
    if col is None:
        log(f"{name}: no poster column, cells not filled")
        return
    p = ROOT / "poster" / "poster.tex"
    lines = p.read_text().split("\n")
    for i, line in enumerate(lines):
        for label, v in vals.items():
            if line.startswith(label + " &"):
                cells = line.split(" & ")
                c = cells[col]
                if col == 1:  # "seed0 / \TBD" for the LSTM: fill the seed-1 half only
                    if seed == 1 and "/ \\TBD" in c:
                        cells[col] = c.replace("/ \\TBD", f"/ {v}")
                elif "\\TBD" in c:
                    cells[col] = c.replace("\\TBD", v)
                lines[i] = " & ".join(cells)
    p.write_text("\n".join(lines))
    log(f"poster.tex: {name} seed{seed} cells -> {vals}")


def regenerate_figures_and_pdf() -> None:
    spec = importlib.util.spec_from_file_location("mf", ROOT / "poster" / "scripts" / "make_figures.py")
    m = importlib.util.module_from_spec(spec)
    import os
    cwd = os.getcwd()
    os.chdir(ROOT)  # make_figures.py uses Path.cwd()
    try:
        spec.loader.exec_module(m)
        m.fig_drake_bars()
        m.fig_drake_bars(3.5, "_t")
        m.fig_drake_bars(4.3, "_tt")
    finally:
        os.chdir(cwd)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "poster.tex"],
                           cwd=ROOT / "poster", capture_output=True)
    log("bar charts regenerated; poster.pdf " + ("recompiled" if r.returncode == 0 else "COMPILE FAILED"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="+", required=True, help="name:seed, e.g. ff_contact:0 lstm_contact:1")
    ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--hours", type=float, default=9.0)
    ap.add_argument("--until", default=None, help="local end time HH:MM (next occurrence), overrides --hours")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="only report which targets are found")
    a = ap.parse_args()
    todo = [(t.split(":")[0], int(t.split(":")[1])) for t in a.targets]
    t_end = time.time() + a.hours * 3600
    if a.until:
        hh, mm = map(int, a.until.split(":"))
        now = dt.datetime.now(); end = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if end <= now:
            end += dt.timedelta(days=1)
        t_end = end.timestamp()
    log(f"watching {todo} every {a.interval}s until {dt.datetime.fromtimestamp(t_end):%Y-%m-%d %H:%M}")
    while todo and time.time() < t_end:
        git("fetch", "-q", "--all", check=False)
        for name, seed in list(todo):
            if already_done(name, seed):
                log(f"{name} seed{seed}: already in results/table2_drake.csv, skipped")
                todo.remove((name, seed))
                continue
            b = find_branch(name, seed)
            if b is None:
                continue
            log(f"{name} seed{seed}: found on {b}")
            if a.dry_run:
                todo.remove((name, seed))
                continue
            try:
                extract(b, name, seed)
                t0 = time.time()
                df = evaluate(name, seed)
                dr = df[df["domain"].isin(DRAKE)]["success"].mean()
                log(f"{name} seed{seed}: evaluated in {(time.time() - t0) / 60:.1f} min, Drake mean {dr:.3f}; "
                    + ", ".join(f"{r.domain}={r.success:.3f}" for r in df.itertuples()))
                append_results(df)
                fill_poster(name, seed, df)
                regenerate_figures_and_pdf()
            except Exception as e:  # keep watching the other targets
                log(f"{name} seed{seed}: ERROR {e!r}")
            todo.remove((name, seed))
        if a.once:
            break
        if todo:
            time.sleep(a.interval)
    log("done" if not todo else f"stopped, still missing: {todo}")


if __name__ == "__main__":
    sys.exit(main())
