# Table II at 1M steps, and why the LSTM did not learn: the recurrent critic (2026-12-01)

**TL;DR.**
- **Table II at 1M steps (4 seeds, 40 updates/collect):** `ff_norand` learns (nominal 1.00). `ff_hist_rand` takes off late
  on every seed (~0.9M) and is still rising at the end. `ff_rand` and `lstm_rand` stay at chance on all seeds.
- **The LSTM failure comes from the recurrent critic under a high update-to-data ratio, not from data alone.**
  - Your `lstm_rand_long` (4M steps, 10 upd/collect) learns.
  - Our `lstm_rand_5M` had *more* data (5M steps) but 40 upd/collect, and stayed at chance all the way.
  - With a **feedforward** omniscient critic (`recurrent_critic: false`), the LSTM actor learns the nominal task at
    40 upd/collect as fast as the FF agent (take-off 400k, 1.00 at 600k).
- `ablation-tricks` is merged into `main` (commit `a04b9d0`). No conflicts, and your code (rolling checkpoint,
  `plot.py takeoff`, `run_kernel.py`) works with ours.

Unless stated otherwise, numbers are final evaluations on 200 fixed-seed episodes per domain. "±" is the std over
training seeds.

---

## 1. What changed on `main` since `168d200` (the point where `ablation-tricks` started)

| Change | Where | Notes |
|---|---|---|
| Table II batch, 4 configs x 4 seeds, 1M steps (local CPU) | `runs/{ff_norand,ff_rand,ff_hist_rand,lstm_rand}/seed{0..3}` | not in git; `figures/table2_curves.png` |
| `recurrent_critic` option (default `true` = Peng) | `s2r/rdpg.py` | `false` = LSTM actor + feedforward critic Q(s, g, a, mu), i.e. an asymmetric actor-critic |
| Linear randomization curriculum | `s2r/domains.py: scale_domain`, stage keys `ramp`, `ramp_steps`, `ramp_every` | alpha = 0 is nominal, alpha = 1 is full `peng_all`; log ranges shrink in log space; logged as `rand_scale` in progress.csv |
| New configs | `lstm_ramp`, `lstm_norand_ffcritic`, `lstm_rand_ffcritic`, `lstm_ramp_ffcritic` | |
| Kaggle long-run notebook | `kaggle/s2r_kaggle_long.ipynb` | list of `(config, seed)` jobs, one per GPU, runs in `runs/<config>_<TAG>/`, 11 h watchdog |
| `plot.py curves` layout | `scripts/plot.py` | grid of 4 columns, legend in a free panel, std band clipped to [0, 1] |

## 2. Table II at 1M steps (local CPU, 4 seeds, all configs inherit `lstm_rand`: 40 upd/collect)

| Run | nominal | peng_all | real_A | real_B | real_C | real_D | real_E |
|---|---|---|---|---|---|---|---|
| `ff_norand` | **1.00 ± 0.00** | **0.66 ± 0.14** | **0.85 ± 0.24** | **0.83 ± 0.28** | **0.92 ± 0.10** | 0.38 ± 0.21 | **0.50 ± 0.10** |
| `ff_rand` | 0.07 ± 0.00 | 0.06 ± 0.00 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 |
| `ff_hist_rand` | 0.53 ± 0.21 | 0.54 ± 0.21 | 0.67 ± 0.25 | 0.69 ± 0.24 | 0.62 ± 0.21 | **0.41 ± 0.17** | 0.39 ± 0.12 |
| `lstm_rand` | 0.07 ± 0.00 | 0.06 ± 0.00 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 |

- **`ff_hist_rand` is still rising when training stops.** `peng_all` first reaches 0.3 at 825k-1M steps depending on
  the seed. Nominal take-off (≥ 0.5) is at 975k ± 43k on 3 seeds, and seed 0 never reaches it within 1M. Its numbers
  are a snapshot during take-off, not converged values.
- **`ff_norand` varies a lot between seeds on the targets.** Seed 3 has nominal 1.00 but real_A 0.49, real_B 0.42 and
  real_D 0.09. That is where the ± 0.24-0.28 comes from.
- **All four configs ran at 40 upd/collect**, the setting your report identifies as too high for the LSTM. The
  randomized rows need a rerun at the new budget (section 5).

## 3. Diagnosing the LSTM: Kaggle runs (T4, `PROFILE=''`, same hyper-parameters as local)

| Run | critic | steps | upd/collect | ~updates | seeds | nominal | peng_all | real_D |
|---|---|---|---|---|---|---|---|---|
| `lstm_rand_5M` | LSTM | 5M | 40 | 1M | 2 | 0.07 | 0.06 | 0.07 |
| `lstm_norand_1M` (nominal domain) | LSTM | 1M | 40 | 200k | 2 | 0.13 ± 0.04 | 0.07 | 0.08 |
| `lstm_norand_ffcritic_1M` (nominal domain) | **FF** | 1M | 40 | 200k | 1 | **0.995** | 0.755 | 0.365 |
| `lstm_rand_ffcritic_1M` | **FF** | 1M | 40 | 200k | 1 | 0.07 | 0.055 | 0.065 |
| *your* `lstm_rand_long` | LSTM | 4M | **10** | 200k | 1 | **1.00** | **0.945** | **0.92** |

- **`lstm_rand_5M` is flat at 0.08 at every evaluation from 0 to 5M** (both seeds, eval every 100k). Compared with
  `lstm_rand_long`, it had more data but 4x more updates per collected episode. So more data alone does not explain
  why `lstm_rand_long` learns.
- **`lstm_norand_1M` reproduces your result** (your seed 0: nominal 0.10; ours: 0.10 and 0.155). The run creeps from
  0.08 to ~0.15-0.20 between 700k and 1M.
- **The FF critic fixes nominal learning at 40 upd/collect.** Nominal success goes 0.10 at 300k, 0.56 at 400k, 0.94 at
  500k and 1.00 from 600k. That is the same take-off as `ff_norand` (412k ± 78k). The final scores on the targets are
  similar to `ff_norand` too: real_A/B/C ≈ 1.0, real_D 0.365, real_E 0.44.
- **With randomization from the first episode, the FF-critic LSTM is still at chance at 1M**, like `ff_rand`.

### Interpretation

1. **The recurrent critic is what fails at a high update-to-data ratio.**
   - At 40 upd/collect, the recurrent critic never learns: we saw this at 1M and at 5M steps.
   - At the same ratio, an FF critic learns.
   - At 10 upd/collect, the recurrent critic learns (`lstm_rand_long`).

   A plausible mechanism, not tested: the recurrent critic sees the whole history, so it can memorize individual
   replayed episodes when each one is reused too often. The FF critic Q(s, g, a, mu) has a near-Markov input
   (mu is given) and cannot do that.
2. **So there are two fixes.**
   - **10 upd/collect with the recurrent critic.** This keeps Peng's architecture, so it is the one to use for the
     reproduction.
   - **`recurrent_critic: false`.** It learns faster at a high ratio but deviates from Peng; keep it as a control.
3. **Randomization from the first episode is a second, separate obstacle at 40 upd/collect.**
   - `ff_rand` and `lstm_rand_ffcritic` are at chance at 1M, while their nominal twins learn at ~400k.
   - Only the 8-step history (`ff_hist_rand`) gets through, late.
   - We don't yet know whether 10 upd/collect also fixes this for the FF policies.

## 4. Caveats

- **The FF-critic results are one seed**, like `lstm_rand_long`.
- **Table II and the Kaggle runs used 40 upd/collect, `lstm_rand_long` used 10.** Section 3 compares across that
  difference on purpose, but no config has been run at both ratios with everything else equal, except the 1M vs
  5M pair at 40.
- **Your friction caveat applies to all of this.** MuJoCo combines friction as max(geom1, geom2), and the table has
  friction 1. So a puck friction < 1 does nothing: `real_B` and the low half of the `peng_all` friction range are
  weaker tests than intended. Worth a line in the deviations section of the report.
- **Drake evaluation of the Table II runs has not been run yet.** It was started, then stopped because the laptop
  overheated.

## 5. Proposed next steps

1. **Second seed of `lstm_rand_long`.** This is the cheapest confirmation of the main result (~4 h on one T4).
2. **Table II at one shared budget:** `ff_norand`, `ff_rand`, `ff_hist_rand` at 4M steps / 10 upd/collect, next to
   `lstm_rand_long`, with ≥ 2 seeds. The fair comparison needs both architectures at the same budget.
3. **Then the Table III and tricks ablations at 4M / 10**, as your report recommends.
4. **Optional:** `lstm_ramp` (curriculum) at 4M / 10, to see whether the ramp speeds up take-off. It is a Josifovski-style
   strategy, so it fits roadmap item 3.

The Kaggle long notebook on `main` is still set to `lstm_ramp_ffcritic` vs `lstm_rand_ffcritic` at 2M steps and
40 upd/collect, which I set up before your results. Steps 1-2 are a better use of the next session. Edit `JOBS`
in its settings cell, and add `algo.updates_per_collect=10` to the `--set` list in the training cell, or use
`lstm_rand_long`-style configs.

## 6. Reproduce

```bash
# Table II at 1M (local CPU, 4 parallel jobs, ~20 h for 16 runs)
scripts/run_experiments.sh table2
.venv/bin/python scripts/plot.py curves runs/lstm_rand runs/ff_norand runs/ff_rand runs/ff_hist_rand --out table2_curves.png
.venv/bin/python scripts/plot.py takeoff runs/ff_norand runs/ff_hist_rand runs/lstm_norand_ffcritic_1M

# FF-critic diagnostics: Kaggle, kaggle/s2r_kaggle_long.ipynb with
#   JOBS = [('lstm_norand_ffcritic', 0), ('lstm_rand_ffcritic', 0)], TAG = '1M', STEPS = '1e6', EVAL_FREQ = '25000'
```

Trained models are not in git. `runs/lstm_rand_5M`, `runs/lstm_norand_1M` and `runs/*_ffcritic_1M` (Kaggle) are on
my machine, along with the 16 Table II runs. Ask if you need any `model.pt`.
