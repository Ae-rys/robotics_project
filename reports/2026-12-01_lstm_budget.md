# LSTM training budget: 1M steps never learns, 4M steps does (2026-12-01)

**TL;DR.** Every recurrent (LSTM) RDPG run trained for **1M env steps stayed at chance (~0.07 success)**. That includes
the reference `lstm_rand`, all 7 tricks-ablation variants and `lstm_norand` on the nominal domain. One run with
**4M steps and `updates_per_collect: 10`** (`lstm_rand_long`) **learned**. It takes off at ~2.6M steps and ends at
nominal 1.00 / peng_all 0.94 / real_D 0.92, so it closes the `real_D` gap that the FF no-rand policy could not
(0.29). **The 1M-step Table III / tricks ablations are therefore uninformative:** the reference itself never takes
off. LSTM experiments need >= 4M steps with `updates_per_collect: 10`.

> **Correction (2026-12-01, after reading `reports/2026-12-01_table2_and_lstm_critic.md`).** Section 3.1 below said
> "what was missing is data". That is wrong as stated. On `main`, `lstm_rand_5M` had *more* data (5M steps) than
> `lstm_rand_long`, but 40 updates/collect, and it never left chance. Meanwhile an LSTM actor with a *feedforward*
> critic learns at 40 updates/collect. The factor is the **update-to-data (replay) ratio for the recurrent critic**,
> not the raw amount of data. The results and the recommended budget (4M steps, 10 updates/collect) are unchanged.

All numbers below are from **one training seed (seed 0)**, evaluated on 200 fixed-seed episodes per domain.

---

## 1. Setup

| | `lstm_rand` (1M, the current default) | `lstm_rand_long` (new) |
|---|---|---|
| Config | `configs/experiments/lstm_rand.yaml` | `configs/experiments/lstm_rand_long.yaml` (inherits `lstm_rand`) |
| Training domain | `peng_all` | `peng_all` |
| Env steps | 1e6 | **4e6** |
| `updates_per_collect` (per 4 collected episodes) | 40 | **10** |
| Gradient updates at the end | ~200k | ~200k |
| Eval frequency | 25k steps x 50 ep | 100k steps x 50 ep |
| Everything else | RDPG + HER k=0.8, omniscient critic, all stabilizers on, batch 32 episodes, Adam 5e-4, `PROFILE=''` | identical |

Hardware: Kaggle, 2x T4, 4 CPU cores, 2 runs in parallel per session. Code: branch `ablation-tricks`. The Kaggle
runner is `kaggle/run_kernel.py` (headless script kernel). It saves a rolling `model.pt` checkpoint at every evaluation.

## 2. Results

### 2.1 Final success (200 episodes per domain, seed 0)

| Run | steps | nominal | peng_all | real_A | real_B | real_C | **real_D** | real_E |
|---|---|---|---|---|---|---|---|---|
| **`lstm_rand_long`** | **4M** | **1.00** | **0.945** | **1.00** | **1.00** | **1.00** | **0.92** | 0.315 |
| `lstm_rand` (reference) | 1M | 0.07 | 0.06 | 0.07 | 0.07 | 0.065 | 0.065 | 0.065 |
| `lstm_rand_no_td3` | 1M | 0.07 | 0.06 | 0.065 | 0.065 | 0.07 | 0.065 | 0.07 |
| `lstm_rand_no_norm` | 1M | 0.07 | 0.06 | 0.07 | 0.07 | 0.07 | 0.065 | 0.07 |
| `lstm_rand_no_randeps` | 1M | 0.07 | 0.06 | 0.07 | 0.07 | 0.07 | 0.065 | 0.07 |
| `lstm_rand_no_clipl2` | 1M | 0.065 | 0.055 | 0.065 | 0.065 | 0.065 | 0.06 | 0.065 |
| `lstm_rand_no_gradclip` | 1M | 0.065 | 0.05 | 0.06 | 0.055 | 0.06 | 0.065 | 0.05 |
| `lstm_rand_plain` | 1M | 0.055 | 0.05 | 0.055 | 0.055 | 0.06 | 0.05 | 0.055 |
| `lstm_rand_plain_plus_norm` | 1M | 0.07 | 0.06 | 0.07 | 0.07 | 0.07 | 0.065 | 0.07 |
| `lstm_norand` (nominal domain) | 1M | 0.10 | 0.06 | 0.065 | 0.065 | 0.065 | 0.065 | 0.06 |
| *FF no-rand pilot `rdpgff_norand_1M` (CLAUDE.md, for reference)* | *1M* | *0.995* | *0.67* | *0.95* | *0.94* | *0.94* | *0.29* | *0.41* |

Chance level is ~0.07: episodes where the puck already starts within 5 cm of the goal. All 1M LSTM runs sit there
from the first to the last evaluation (no take-off, `scripts/plot.py takeoff` reports "never").

### 2.2 Learning curve of `lstm_rand_long` (eval every 100k, 50 episodes)

| steps | nominal | peng_all | real_A | real_B | real_C | real_D | real_E |
|---|---|---|---|---|---|---|---|
| 1.0M | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 |
| 2.0M | 0.12 | 0.08 | 0.10 | 0.10 | 0.08 | 0.10 | 0.10 |
| 2.5M | 0.38 | 0.40 | 0.48 | 0.52 | 0.34 | 0.26 | 0.14 |
| 2.6M | 0.52 | 0.46 | 0.64 | 0.68 | 0.58 | 0.26 | 0.24 |
| 2.8M | 0.88 | 0.76 | 1.00 | 1.00 | 0.92 | 0.52 | 0.50 |
| 3.0M | 0.94 | 0.76 | 1.00 | 1.00 | 0.98 | 0.62 | 0.54 |
| 3.5M | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 | 0.68 | 0.44 |
| 4.0M | 1.00 | 0.84 | 1.00 | 1.00 | 0.98 | 0.94 | 0.38 |

- Take-off (nominal >= 0.5) at **2.6M steps (~130k gradient updates)**, then saturation within ~0.5M steps.
- `real_D` (friction 3, *inside* the randomized range) keeps improving until the end (0.62 at 3M, 0.94 at 4M): more
  steps may still help.
- `real_E` (unmodelled 2-step / 80 ms action delay, *outside* the randomization) peaks around 0.5-0.55 at
  2.9-3.0M steps, then falls back to ~0.3-0.4. That is expected: the delay is not randomized, so there is no
  pressure to be robust to it.

Figure: `figures/curves_lstm_diag.png`. Side-by-side GIF (nominal / real_B / real_D / real_E, 4 episodes):
`check_env.py video nominal real_B real_D real_E --model runs/lstm_rand_long/seed0` gives 4/4, 4/4, 4/4, 1/4.

### 2.3 Cost

| Run | final fps (env steps/s) | wall time |
|---|---|---|
| 1M runs, 40 upd/collect | 107-120 | ~2.5 h per run (2 in parallel) |
| `lstm_rand_long`, 10 upd/collect | **284** | **4.1 h for 4M** (in parallel with `lstm_norand`, then alone) |

Gradient updates dominate the cost, so cutting `updates_per_collect` by 4x gives ~2.5x more env steps per second.
**A 4M-step run fits comfortably in one 12 h Kaggle session.**

## 3. Interpretation

1. **It is the replay ratio, not the number of gradient steps** *(corrected; see the note at the top)*. The long run
   took off after ~130k updates. The 1M runs had performed ~200k updates (more) by the end and had not. The
   difference is the **4x lower replay ratio** (each stored episode is reused 4x less). The original text here
   concluded "data". The `lstm_rand_5M` run on `main` (5M steps at 40 updates/collect, never learns) rules that out:
   the recurrent critic fails when episodes are reused too often, and an FF critic does not. Peng et al. use an even
   lower ratio: "approximately 8000 update iterations using about 100 million samples", i.e. batches of 128 episodes,
   ~1M episode-gradients for ~1M collected episodes (100M samples / 100 steps), against our ~6.4M episode-gradients for 80k episodes.
2. **Dynamics randomization + memory works as in Peng.** On `real_D` the randomized LSTM reaches 0.92, against 0.29
   for the FF no-randomization policy. That gap lies inside the randomized ranges, and the randomization closes it.
   It does not help on `real_E` (0.32 vs 0.41), an unmodelled effect, exactly as expected.
3. **The 1M-step LSTM ablations (tricks, and very likely Table III) measure nothing.** All variants and the reference are at
   chance, so no stabilizer can be ranked. They must be redone with the 4M budget.
4. `lstm_norand` (LSTM, nominal, 1M) also failed, while the FF no-rand pilot took off at ~450k steps with the same
   40 upd/collect. The LSTM agent is simply slower to learn. We don't know yet whether `lstm_norand` would learn
   with 4M steps / 10 upd/collect. It should be rerun with that budget before it is used as a Table II-style control.

## 4. Caveats

- **One seed.** The take-off time of sparse-reward HER agents varies a lot between seeds. Run seed 1 (and ideally 2-3)
  before reporting.
- The 1M runs and the 4M run differ in **two** things (steps and `updates_per_collect`). The equal-update comparison
  argues for data, but a clean test would be 4M steps with 40 upd/collect, which would not fit in 12 h on Kaggle.
- The FF reference row comes from a different run (the local CPU pilot `rdpgff_norand_1M`, trained on nominal, 100-200
  eval episodes). It was not trained in the same Kaggle session.
- `real_B` / `real_C` are less informative than intended. MuJoCo combines friction as max(geom1, geom2) and the
  FetchPush table has friction 1, so a puck friction < 1 has no effect on the box-table contact (see the `tasks` branch
  notes). `real_D` difficulty in MuJoCo also comes from the table-height x friction interaction (CLAUDE.md, Drake section).

## 5. Recommendations

1. **New LSTM default budget:** `stages.0.timesteps=4e6`, `algo.updates_per_collect=10`, `eval.freq=1e5`, i.e.
   `lstm_rand_long.yaml`. Consider changing `lstm_rand.yaml` itself (it is the parent of every `ablation_*` / `lstm_*`
   / `ff_*` config, so all of Table II / III inherit it). FF configs may still learn at 1M, but keeping the same budget for
   LSTM and FF keeps the comparison fair.
2. **Re-run Table III ablations and the tricks ablation with that budget.** ~4 h per run, 2 runs per Kaggle session:
   7 tricks configs + reference = 4 sessions (~16 GPU-h) per seed.
3. **Second seed of `lstm_rand_long`** first (cheapest confirmation), then `lstm_norand` and `ff_rand` with the same
   budget for a fair Table II.

## 6. Reproduce

```bash
# Kaggle (any session with 1-2 GPUs), same hyper-parameters as above:
PY=python PROFILE="" GPUS="0 1" N_PARALLEL=2 SEEDS="0" scripts/run_experiments.sh lstm_norand lstm_rand_long
python scripts/evaluate.py runs/lstm_norand runs/lstm_rand_long --episodes 200 --out results/lstm_diag.csv
python scripts/plot.py curves runs/lstm_norand runs/lstm_rand_long --out curves_lstm_diag.png
python scripts/plot.py takeoff runs/lstm_norand runs/lstm_rand_long
```

Data in this branch: `results/lstm_diag.csv`, `results/tricks_a.csv`, `results/tricks_b.csv`,
`figures/curves_lstm_diag.png`, `figures/curves_tricks_{a,b}.png`, `figures/bars_tricks_{a,b}.png`.
Trained models (`runs/`) are not in git. Ask for `runs/lstm_rand_long/seed0/model.pt` (8.9 MB) if needed.
