# Randomizing the MuJoCo contact model closes most of the MuJoCo -> Drake gap (2026-12-02)

**TL;DR.** Follow-up to `2026-12-01_drake_transfer.md` (branch `report`). There, `lstm_rand_long` (peng_all) did not
transfer to Drake better than FF no-rand. The trajectory diagnosis (`scripts/drake_diag.py`) and a MuJoCo sysID
sweep showed why: in Drake the box **tips over** (hard hydroelastic contact), and MuJoCo's soft contacts almost
never do that. We added 3 contact parameters to the randomization and retrained the same LSTM recipe (4M steps,
10 updates/collect, seed 0) on `peng_contact`:

- `contact_hardness` U[0, 1] (soft FetchPush -> hard: solref 0.02 -> 0.004 log-interp., solimp 0.9/0.95 -> 0.99/0.999);
- `friction_cone` {pyramidal, elliptic};
- `finger_friction` x[1, 3] log.

`env.friction_on_table: true` is also enabled, so the puck friction is really the contact friction.

**Drake success jumps from 0.865 to 0.94 on drake_nominal, 0.70 -> 0.96 on drake_B, 0.36 -> 0.825 on drake_C,
0.315 -> 0.795 on drake_E.** `drake_D` (friction 3) stays unsolved (0.39). Adding action delay to the randomization
(`lstm_contact_delay`) makes everything worse at this budget.

## Results in Drake (success, 200 episodes, evaluate.py default seed; SE ≈ 0.02-0.035)

| Domain | FF no-rand (1M) | `lstm_rand_long` (peng_all) | **`lstm_contact`** (peng_contact) | `lstm_contact_delay` |
|---|---|---|---|---|
| drake_nominal | 0.850 | 0.865 | **0.940** | 0.710 |
| drake_A | 0.995 | 1.000 | 0.970 | 0.860 |
| drake_B | 0.665 | 0.700 | **0.960** | 0.810 |
| drake_C | 0.320 | 0.360 | **0.825** | 0.760 |
| drake_D (friction 3) | 0.425 | 0.255 | 0.390 | 0.340 |
| drake_E (80 ms delay) | 0.430 | 0.315 | **0.795** | 0.790 |

## Results in MuJoCo (200 episodes)

| Domain | `lstm_rand_long` | `lstm_contact` | `lstm_contact_delay` |
|---|---|---|---|
| nominal | 1.000 | 0.985 | 0.890 |
| real_A | 1.000 | 1.000 | 0.870 |
| real_B | 1.000 | 0.980 | 0.720 |
| real_C | 1.000 | 0.800 | 0.575 |
| real_D | 0.915 | 0.900 | 0.575 |
| real_E | 0.295 | 0.605 | 0.860 |
| mjtwin_B / D / E (= drake_* params in MuJoCo) | — | 0.98 / 0.93 / 0.54 | 0.68 / 0.50 / 0.90 |

Caveat: the `real_*` columns are not strictly comparable. `lstm_contact*` run with `friction_on_table: true`, so
in `real_C`/`real_D` the puck friction is really active (for `lstm_rand_long` a friction < 1 does nothing).

## Trajectory diagnosis (`results/drake_diag_lstm_contact*.csv`, 40 episodes)

| Domain | `lstm_rand_long` succ / tipped>30° | `lstm_contact` succ / tipped>30° |
|---|---|---|
| drake_nominal | 0.78 / 0.70 | 0.93 / 0.95 |
| drake_B | 0.83 / — | 0.93 / 0.15 |
| drake_D | 0.33 / 0.75 | 0.38 / 0.98 |
| mjtwin_D (MuJoCo) | 0.85 / — | 0.90 / 0.93 |

- The new policy does **not** avoid tipping. It still tips the box in 95% of drake_nominal episodes, but it now
  **succeeds anyway**: it has learned to push a tipped box to the goal. The hard-contact samples now produce tipping
  in MuJoCo too (mjtwin_D: 93% tipped vs a few % before), so this behaviour can be learned in simulation.
- drake_D failures still barely move the box (median 5 cm). With friction 3 the tipped box gets stuck under the
  fingers. Neither engine-side change reproduces this well yet.

## Interpretation

1. **The "system identification -> extend the randomization" loop works.** Once the dominant unmodelled effect (contact
   stiffness / tipping) is inside the randomized family, the Drake gap shrinks a lot: average over the 6 Drake domains
   0.58 (lstm_rand_long) -> 0.81 (lstm_contact). This is the Peng et al. story: randomization only helps for the effects it covers.
2. **drake_E improves without delay randomization** (0.315 -> 0.795), but mjtwin_E only reaches 0.54 in MuJoCo. So the
   gain on drake_E comes from contact robustness, not from delay robustness. drake_E also contains real_A's miscalibration.
3. **More randomization is not free.** `lstm_contact_delay` is worse everywhere except the delayed domains (real_E 0.86,
   mjtwin_E 0.90). With the same 4M budget, the larger domain is harder to learn (final training success ≈0.46 vs ≈0.62
   for lstm_contact, `figures/curves_contact.png`). A longer run or a curriculum (`ramp`) might fix it.
4. There is a small cost in plain MuJoCo (real_C 1.0 -> 0.80), partly because friction < 1 is now really active.

## Caveats

- One seed per model, and n = 40 for the trajectory diagnostic.
- `lstm_contact` vs `lstm_rand_long` differ in the domain and in `friction_on_table`. They share the architecture and budget.
- drake_D is still not solved. A next candidate is the box geometry: Drake's hydroelastic box vs MuJoCo's box with
  margins, and the push height.

## Files

- `results/contact_drake.csv`, `results/contact_mujoco.csv`, `results/drake_diag_lstm_contact*.csv`, `results/drake_traj/*.npz`
- `figures/curves_contact.png`
- GIFs (local, gitignored, `figures/videos/`), rendered with `scripts/render_traj.py`:
  - `drake_nominal_rand_vs_contact.gif`
  - `drake_D_rand_vs_contact.gif`
  - `contact_mujoco_vs_drake_D.gif`
- Kaggle kernel `lennyprovot/s2r-contact` (GPU, 5.3 h), code = drake-gap @ 1991e81.
