# Sim-to-"Real" with Dynamics Randomization on FetchPush

MVA Robotics project: a reproduction of Peng et al. (2018), *Sim-to-Real Transfer of Robotic Control with
Dynamics Randomization*, on the Gymnasium-Robotics `FetchPush-v4` task (MuJoCo).

No real robot is available yet, so the "real world" is **another simulator**: fixed dynamics settings that
the policy never sees during training (`real_A` to `real_E` in `configs/domains.yaml`), and the same scene
simulated by a **different physics engine**, Drake (`drake_nominal`, `drake_A` to `drake_E`). Policies are trained with or
without dynamics randomization and evaluated on these targets. The protocol follows Josifovski et al. (2022): several
seeds, identical evaluation episodes for every model.

## What is implemented

- **Dynamics randomization** (Peng Table I): link masses, joint damping, puck mass/friction/damping, table
  height, controller gain, random action timestep, observation noise. There is also an action delay, used only
  as an *unmodelled* effect in the targets. See `s2r/wrappers.py` and `s2r/domains.py`.
- **Agents**:
  - feedforward baselines trained with the same RDPG + HER (memoryless policy and critic), as in Peng;
    TQC + HER (Stable-Baselines3) is still available (`base.yaml`, `smoke.yaml`);
  - a recurrent **LSTM agent**, RDPG + HER with an omniscient critic, as in Peng Fig. 4 (`s2r/rdpg.py`);
  - FF + history baseline.
- **Experiments**: Peng Table II (LSTM / FF / FF+Hist / FF no-rand), Table III ablations, Josifovski training
  strategies (ideal→randomized, curriculum, fine-tuning), one-parameter robustness sweeps.
- **Other tasks**, to test whether the benefit of randomization depends on the task: `FetchReach-v4` (no object,
  negative control) and `FetchSlide-v4` (friction-dominated), each with FF no-rand / FF rand / LSTM rand
  (`reach_*`, `slide_*` configs and domains; `scripts/run_experiments.sh tasks`; `scripts/plot.py taskgain`).

## Setup

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

`mujoco==3.3.7` is pinned on purpose: newer versions break gymnasium-robotics 1.4.2. `drake` is only needed for
the `drake_*` evaluation domains.

## Usage

```bash
.venv/bin/python scripts/train.py --config smoke_lstm.yaml         # 30-s end-to-end check
.venv/bin/python scripts/train.py --config lstm_rand.yaml --seed 0  # one run -> runs/lstm_rand/seed0/
scripts/run_experiments.sh table2                                   # 4 models x 4 seeds, in parallel
.venv/bin/python scripts/evaluate.py runs/lstm_rand runs/ff_norand runs/ff_rand runs/ff_hist_rand --out results/table2.csv
.venv/bin/python scripts/plot.py bars results/table2.csv
.venv/bin/python scripts/sweep.py runs/ff_norand --param puck_friction --values 0.1 0.5 1 2 5
.venv/bin/python scripts/check_env.py video nominal real_D real_E --model runs/ff_norand/seed0   # side-by-side GIF
```

Any config value can be overridden: `--set stages.0.timesteps=5e5 algo.batch_size=256`.
Use `--profile gpu` for GPU settings. The Kaggle runner is `kaggle/s2r_kaggle.ipynb`.

`CLAUDE.md` has the full design notes: how the paper maps to this code, deviations from Peng, the compute
budget and the roadmap.

## Status

- Training works. A feedforward RDPG policy trained without randomization reaches 0.995 success on nominal
  dynamics after 1M steps. It also scores about 0.94 on `real_A/B/C`, so those targets are too easy. The harder
  `real_D` (sticky puck) and `real_E` (80 ms delay) bring it down to 0.29 and 0.41.
- Robustness sweeps are in `results/sweep1M_*.csv` and `figures/sweep1M_*.png`. The policy only breaks on puck
  friction, action delay and observation noise. Because control goes through a Cartesian mocap weld, mass and
  damping have almost no effect.
- Drake as "reality" (`s2r/drake_fetch.py`): the nominal policy drops from 1.00 (MuJoCo) to 0.86 (Drake). The main
  cause is that the box tips over in Drake when pushed with friction 1, while it slides in MuJoCo.
- The Table II experiments are running.
- MuJoCo combines contact friction with `max`, and the Push table has friction 1. So in Push, puck friction values
  below 1 have no effect (`real_B`/`real_C` are not actually slippery). Push keeps this behaviour so that existing
  results stay comparable. Slide applies the friction to the table as well (`env.friction_on_table`). See `CLAUDE.md`.

## Main deviations from Peng et al.

- **Control**: 3-D Cartesian end-effector control through a mocap weld, instead of 7-D joint position targets.
- **Episodes**: 50 steps instead of 100.
- **Success threshold**: 5 cm instead of 7 cm.
- **Box mass**: scaled relative to FetchPush's 2 kg box.
- **Randomized values**: 23 instead of 95.

Details are in `CLAUDE.md`.

## References

- X. B. Peng, M. Andrychowicz, W. Zaremba, P. Abbeel. *Sim-to-Real Transfer of Robotic Control with Dynamics
  Randomization.* ICRA 2018. [arXiv:1710.06537](https://arxiv.org/abs/1710.06537)
- J. Josifovski et al. *Analysis of Randomization Effects on Sim2Real Transfer in Reinforcement Learning for
  Robotic Manipulation Tasks.* IROS 2022. [arXiv:2206.06282](https://arxiv.org/abs/2206.06282),
  [project page](https://josifovski.github.io/sim2real-randomization-effects/)
- L. Cong et al. *Self-Adapting Recurrent Models for Object Pushing from Learning in Simulation.* IROS 2020.
  [arXiv:1910.07113](https://arxiv.org/abs/1910.07113)
