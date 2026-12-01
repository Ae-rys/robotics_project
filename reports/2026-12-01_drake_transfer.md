# "Real-world" test in Drake: the randomized LSTM does not transfer better than FF no-rand (2026-12-01)

**TL;DR.** We evaluated `lstm_rand_long` (randomized LSTM, 4M steps, 10 updates/collect, seed 0) in **Drake**, a
different physics engine used as the pseudo-real world. It was compared with the FF no-rand pilot (`rdpgff_norand_1M`),
on 200 episodes per domain. The FF csv was presumably made with `evaluate.py` defaults, so the episodes should be the same (not checked). In MuJoCo, randomization closes the `real_D` gap
(0.30 -> 0.92). **In Drake it brings nothing:** `drake_nominal` 0.865 vs 0.85, and `drake_D` gets *worse* (0.255 vs
0.425). The MuJoCo -> Drake gap is not a parameter shift that `peng_all` covers. It is a different contact model (the
box tips over in Drake). This is the "unmodelled effect" case, as with a real robot.

## Results (success at the last step, 200 episodes, evaluate.py default seed)

| Domain | FF no-rand (`rdpgff_norand_1M`, nominal, 1M) | LSTM rand (`lstm_rand_long`, peng_all, 4M) | Δ |
|---|---|---|---|
| nominal (MuJoCo) | 0.995 | 1.000 | +0.005 |
| real_A | 0.950 | 1.000 | +0.05 |
| real_B | 0.940 | 1.000 | +0.06 |
| real_C | 0.945 | 1.000 | +0.055 |
| **real_D** (friction 3 + table -1 cm) | 0.295 | **0.915** | **+0.62** |
| real_E (80 ms delay, unmodelled) | 0.410 | 0.295 | -0.115 |
| **drake_nominal** | 0.850 | 0.865 | +0.015 |
| drake_A | 0.995 | 1.000 | +0.005 |
| drake_B | 0.665 | 0.700 | +0.035 |
| drake_C | 0.320 | 0.360 | +0.04 |
| **drake_D** (friction 3) | **0.425** | 0.255 | **-0.17** |
| drake_E (80 ms delay) | 0.430 | 0.315 | -0.115 |

Standard error is ≈ 0.025-0.035 for success rates between 0.3 and 0.7 (n = 200), so differences below ~0.07 are noise.

## Interpretation

1. **Randomization covers what it randomizes, in the engine it was trained in.** The large gain on `real_D` is
   specific to MuJoCo. There, `real_D` is hard because of the table-height x friction interaction (CLAUDE.md, Drake
   section), and both are randomized in `peng_all`.
2. **It does not cover a change of physics engine.** In Drake, `drake_D` has no table offset (Drake does not
   support `table_height`). Its difficulty is that the 5 cm box **tips over** under high friction, which MuJoCo's
   soft contacts almost never produce. No `peng_all` parameter models that. The randomized policy pushes in a way that
   is robust to friction in MuJoCo, but it tips the box more in Drake (0.255 vs 0.425).
3. **The unmodelled delay (`real_E`, `drake_E`) is not helped** in either engine, as expected (action delay is not randomized).
4. **This is the honest "real-world" result of the reproduction.** Peng's robot gap was apparently covered by their
   randomization (LSTM 0.89 on the real robot). Our Drake gap is not. The likely reason is that the dominant Drake
   difference, contact geometry and tipping, lies outside the randomized family.

## Caveats

- **One seed per model.** The two models also differ in more than randomization: the architecture (LSTM vs FF), the
  budget (4M/10 vs 1M/40) and the training domain. A clean comparison needs `lstm_norand` / `ff_rand` at the 4M budget,
  evaluated in Drake.
- The FF numbers come from the local pilot (CPU, Linux), the LSTM numbers from a Kaggle CPU kernel. The evaluation
  episodes should be the same (`evaluate.py` default seed). The Drake version may differ: pip `drake` on Kaggle (Python 3.13), pydrake 1.51
  locally.
- **No GIF.** Rendering Drake through the MuJoCo mirror crashed on Kaggle (LLVM conflict between pydrake and Mesa
  OSMesa; EGL unavailable). pydrake has no Windows build, so it cannot be rendered locally on the Windows machine either.

## Next steps (suggested)

1. **Randomize what Drake changes.** Contact stiffness and solref/solimp in MuJoCo (soft vs stiff contacts), the box
   size/shape, the push height (tipping), plus action delay. Then retest in Drake. This is the natural "system
   identification -> extend the randomization" loop.
2. Evaluate the Table II models at the 4M budget in Drake once they exist (all 4 architectures, ≥ 2 seeds).
3. Drake GIFs: dump the Drake states during evaluation on Kaggle, then render them locally with MuJoCo (mirror
   without pydrake).

Data: `results/lstm_rand_long_drake.csv` (this run), `results/rdpgff_norand_1M_{drake,realBC,realDE}.csv` (FF pilot).
Kaggle kernel: `lennyprovot/s2r-drake-eval` (CPU, 0.32 h).
