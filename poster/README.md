# Poster (A3 portrait)

Poster for the reproduction of Peng, Andrychowicz, Zaremba, Abbeel (ICRA 2018), "Sim-to-Real Transfer of Robotic
Control with Dynamics Randomization", on MuJoCo FetchPush, with the Drake engine as the "real world".

## Compile

- Overleaf: upload `poster.tex` and the `figures/` folder, compiler **pdfLaTeX**. Overleaf reruns LaTeX automatically.
- Locally: `pdflatex poster.tex` **twice** (the `equal height group` option of tcolorbox reads the `.aux` file).
- Packages (all standard in TeX Live / MiKTeX): geometry, helvet, amsmath, amssymb, graphicx, xcolor, booktabs,
  tabularx, array, enumitem, tcolorbox (`skins` library), tikz (`positioning`, `arrows.meta`, `calc`).
- The file has **not been compiled yet** (no LaTeX on the machine where it was written). It was checked statically
  (`scripts/check_tex.py`: brace and environment balance, every `\includegraphics` file exists).
- **Overflow safety net:** the body is built in a box and measured. If it is taller than the space left between the
  header and the footer, it is scaled down to fit (`\resizebox*` at the end of `poster.tex`). The poster therefore
  always fits on one A3 page. If it is scaled noticeably (side margins grow), shorten a box rather than accept smaller text.
- If tcolorbox complains about `equal height group` (very old tcolorbox), delete the four
  `equal height group=rowA/rowC` options: the paired boxes then just have different heights.

## Layout

| Column 1 (setup) | Columns 2-3 (results) |
|---|---|
| 1 Task and idea (Reach / Push / Slide frames) | 6 Learning with 25x less data (replay ratio, stabilizers) \| 7 Drake as the "real world" (engine differences, fails -> sysID -> works loop) |
| 2 Dynamics randomization (Peng Table I vs ours) | 8 Results in Drake: our Table II next to Peng's, bar chart, film strips (wide box) |
| 3 Agent (architecture diagram, RDPG + HER, stabilizers) | 9 Three tasks \| 10 History and outlook |
| 4 What differs from Peng | |
| 5 Training and compute | |

Header: title, authors, take-home message. Footer: references.

## TODO placeholders (`\TBD`, rendered as a red "TBD")

All in box 8, table "Ours: real world = Drake; Peng + contact rand.":

| Placeholder | Row(s) | Run that fills it | Value to report |
|---|---|---|---|
| LSTM, seed 1 (3x) | MuJoCo nominal, Drake nominal, Drake mean (6) | `lstm_contact` seed 1 (4M steps, 10 upd/collect, `peng_contact`) | success on `nominal`; on `drake_nominal`; mean over `drake_nominal`, `drake_A`..`drake_E` |
| FF (3x) | same three rows | `ff_contact` (`configs/experiments/ff_contact.yaml`) | same |
| FF+Hist (3x) | same three rows | `ff_hist_contact` (`ff_contact` + `env.history=8`) | same |

With 2 seeds, write the LSTM cells as `0.81 / x.xx` (seed 0 / seed 1) or switch to mean ± std over seeds.
If `ff_contact` / `ff_hist_contact` get several seeds, report mean ± std (as Peng).

Text that also changes when these runs finish:
- Box 4, row "Seeds": "1 so far (seed 1 running)" (row removed for space; the footer says "seed 0 unless stated").
- Box 10, history: add the outcome of the Table II runs.
- Take-home and box 7 cite the seed-0 numbers (0.58, 0.63, 0.81): update if seed 1 differs a lot.

### Bar chart update

`scripts/make_figures.py` adds the new runs to `figures/fig_drake_bars.pdf` automatically: put their evaluations
(the `evaluate.py` CSV format: `run,seed,path,domain,success,success_se,...`) in `results/table2_drake.csv`, with
`run` equal to `ff_contact`, `ff_hist_contact` or `lstm_contact` (rename Kaggle names such as `ff_contact_<TAG>`).
Several seeds of a run are averaged (error bar = std / sqrt(n_seeds), legend says "(n seeds)"). Then rerun:

```bash
# from the worktree root, with the project venv
python poster/scripts/make_figures.py
```

## Regenerating the figures

| Figure | Script | Data |
|---|---|---|
| `figures/fig_budget.pdf` | `scripts/make_figures.py` | `data/curves_nominal.csv` (nominal success every 25k/100k steps, 50 episodes; copied with `--extract` from the `eval.csv` of `lstm_rand`, `lstm_norand`, `lstm_rand_long` seed 0 in the `ablation-tricks` worktree, and `lstm_contact` from `drake-gap`) |
| `figures/fig_drake_bars.pdf` | `scripts/make_figures.py` | `results/ff_norand_drake.csv` (4 seeds), `results/lstm_rand_long_drake.csv`, `results/contact_drake.csv` (+ `results/table2_drake.csv` when it exists) |
| `figures/fig_tasks.pdf` | `scripts/make_figures.py` | `results/tasks_reach.csv`, `results/tasks_slide.csv`, `results/tasks_slide_lstm.csv`, `results/rdpgff_norand_1M_{drake,realBC,realDE}.csv`, `results/lstm_rand_long_drake.csv` |
| `figures/strip_*.png` | `scripts/render_strips.py` | `results/drake_traj/*.npz` (40-episode diagnostics of `scripts/drake_diag.py`), replayed in a MuJoCo FetchPush mirror like `scripts/render_traj.py`. Episode 3 for `drake_nominal`, episode 0 for friction 3 (`mjtwin_D` / `drake_D`), frames t = 0, 12, 25, 37, 50 |
| `figures/tasks_frames.png` | `scripts/render_strips.py tasks` | `gym.make('Fetch{Reach,Push,Slide}-v4')` reset frames (seed 3) |

```bash
python poster/scripts/make_figures.py                         # plots (vector PDF)
python poster/scripts/render_strips.py poster/figures         # film strips + task frames (MuJoCo, offscreen)
python poster/scripts/check_tex.py poster/poster.tex          # static checks
```

Colours: grey = FF without randomization, blue = LSTM on Peng's ranges (`lstm_rand_long`), orange = LSTM on Peng +
contact ranges (`lstm_contact`), aqua = FF + contact, violet = FF+Hist + contact. The same blue and orange are used
in the text of box 8.

## Where the numbers come from

- Peng's numbers: `1710.06537v3.pdf` (Table I p. 5, training budget p. 6: "approximately 8000 update iterations using
  about 100 million samples, which requires approximately 8 hours to simulate on a 100 core cluster", Table II p. 7).
- Differences, budget, stabilizers: `reports/2026-12-01_differences_vs_peng.md`, `reports/2026-12-01_lstm_budget.md`,
  `reports/2026-12-01_table2_and_lstm_critic.md`.
- Drake: `reports/2026-12-01_drake_transfer.md`, `reports/2026-12-02_contact_randomization_drake.md`, CLAUDE.md (Drake section).
- Compute: CLAUDE.md (Kaggle GPU workflow, Compute budget), `reports/2026-12-01_lstm_budget.md` (4.1 h, ~270 steps/s),
  contact report (Kaggle kernel `s2r-contact`, 5.3 h).
- Drake means in box 8 are computed in the `%` comments of `poster.tex` from the CSVs.
- Timeline dates: `git log` of the project.
