# Sim-to-"Real" with Dynamics Randomization: FetchPush reproduction

MVA Robotics school project. Goal: reproduce **Peng, Andrychowicz, Zaremba, Abbeel (2018), "Sim-to-Real
Transfer of Robotic Control with Dynamics Randomization"** (`articles/sim_to_real.pdf`). No real robot is
available yet, so the "real world" is **another simulator**: fixed, unseen dynamics settings of the same
MuJoCo FetchPush ("sim-to-sim"). Josifovski et al. 2022 (`articles/sim_to_real_2022.pdf`) is the model for
the experimental protocol: randomization strategies compared under identical conditions, several seeds,
same evaluation in source and target. Its repo only hosts the project page, with no code. Cong et al.
(`articles/self_adapting.pdf`) is related work: LSTM dynamics model + MPPI for pushing, with DR + HER.

## Environment

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```
- Always run with `.venv/bin/python`. Machine: 12 CPU cores, **no GPU**.
- **`mujoco==3.3.7` is pinned on purpose.** mujoco ≥ 3.4 breaks gymnasium-robotics 1.4.2 (`set_joint_qpos`
  assertion on the free joint at `gym.make`).
- The "AdroitHand… reward functions were updated" warning on import is harmless (gymnasium-robotics).
- `drake` (pydrake 1.51 tested) is only needed for the `drake_*` domains (second physics engine).

## Layout

```
s2r/domains.py      dynamics parameters (PARAMS), domain specs, sampling of mu, configs/domains.yaml loader
s2r/wrappers.py     SimToRealWrapper (applies mu to the MuJoCo model, random action timestep, obs noise,
                    action delay); HistoryWrapper (FF + Hist)
s2r/envs.py         make_env / make_vec_env / set_domain; TASK_DEFAULTS (Push / Slide / Reach)
s2r/rdpg.py         recurrent agent: LSTM actor/critic (Peng Fig. 4), RDPG + episode-level HER,
                    omniscient critic, own training loop (train_rdpg). Hyper-parameters: DEFAULTS
s2r/evaluation.py   run_episodes (calls model.reset_state() per episode if present), evaluate_domains,
                    DomainEvaluator (eval.csv learning curves), MultiDomainEvalCallback (SB3 wrapper of it)
s2r/config.py       YAML experiment configs with `inherit:` and `--set a.b=value` overrides
s2r/runs.py         find/load trained runs
s2r/drake_fetch.py  FetchPush rebuilt in Drake (second engine as pseudo-"real"): MJCF conversion, DrakeFetchSim
                    (joint PD + IK), DrakeFetchPushEnv (same obs/goal/reward/RNG as FetchPush-v4), domain wrapper
configs/domains.yaml          all named domains: nominal, peng_all, ablations, single-factor, real_A..E, drake_*,
                              reach_* / slide_* (other tasks)
configs/experiments/*.yaml    one file per experiment (all inherit base.yaml; lstm_* / ablation_* inherit lstm_rand.yaml)
scripts/train.py              train one config x seed  -> runs/<name>/seed<k>/
scripts/evaluate.py           evaluate runs on domains -> results/*.csv
scripts/sweep.py              success vs one parameter -> results/sweep_<param>.csv
scripts/plot.py               curves | takeoff | bars | sweep | taskgain  -> figures/*.png (+ markdown table)
scripts/check_env.py          gap (Peng Fig. 5 analogue) | sample | render | video (side-by-side GIFs -> figures/videos/)
scripts/run_experiments.sh    batch launcher (table2 | lstm | ablation | strategies | tricks | tasks[_reach|_slide]),
                              parallel; PROFILE=gpu, GPUS="0 1"
scripts/pack_for_kaggle.sh    zip the code for a Kaggle Dataset
configs/profiles/{cpu,gpu}.yaml  hardware profiles merged with --profile
kaggle/s2r_kaggle.ipynb       Kaggle GPU runner notebook
kaggle/s2r_kaggle_long.ipynb  Kaggle: list of (config, seed) jobs, one per GPU -> runs/<config>_<TAG>/, 11 h watchdog
```

## Typical workflow

```bash
.venv/bin/python scripts/train.py --config smoke.yaml                 # 3-min end-to-end check (TQC)
.venv/bin/python scripts/train.py --config smoke_lstm.yaml            # 30-s end-to-end check (RDPG/LSTM)
.venv/bin/python scripts/check_env.py gap                             # visualize the sim/"real" gap
scripts/run_experiments.sh table2                                     # 4 configs x 4 seeds (long!)
.venv/bin/python scripts/plot.py curves runs/lstm_rand runs/ff_norand runs/ff_rand runs/ff_hist_rand
.venv/bin/python scripts/evaluate.py runs/lstm_rand runs/ff_norand runs/ff_rand runs/ff_hist_rand --out results/table2.csv
.venv/bin/python scripts/plot.py bars results/table2.csv
.venv/bin/python scripts/sweep.py runs/ff_norand runs/ff_rand --param puck_friction --values 0.05 0.1 0.2 0.5 1 2 5 10
```
Override anything from the CLI: `--set stages.0.timesteps=3e5 algo.batch_size=256 env.history=8`.

## Mapping paper -> implementation

| Peng et al. 2018 | Here |
|---|---|
| Fetch arm, puck pushing, MuJoCo, sim dt 0.002 s, 20 substeps (0.04 s/control step) | `FetchPush-v4`, same dt and substeps |
| sparse reward, goal on table, success = within threshold **at the final step** | native sparse reward; threshold 0.05 m (Peng 0.07 m); success = `is_success` at last step |
| 100 steps/episode | 50 (FetchPush default; `env.max_episode_steps`) |
| 7-D **joint-space** relative position targets | 4-D **Cartesian** end-effector deltas via mocap weld (gripper blocked) |
| HER k=0.8 + RDPG, omniscient critic | LSTM agent: `s2r/rdpg.py` (RDPG + TD3 tricks, HER `future` k=0.8, critic gets mu). FF baselines: the **same RDPG** with `recurrent: false` (switched from TQC on 2026-11-29; TQC never learned on the CPU budget) |
| Table I ranges | `configs/domains.yaml: peng_all` (see below) |
| obs noise N(0, 0.05 · running std) per feature | same (`obs_noise`), applied to `observation` only; goals stay clean |
| dt = 0.04 + Exp(λ), λ ~ U[125,1000] per episode, dt redrawn each step | same, via a variable number of MuJoCo substeps (stochastic rounding) |
| Architectures: LSTM / FF / FF+Hist(8) / FF no Rand | `lstm_rand` / `ff_rand` / `ff_hist_rand` / `ff_norand` |
| Table III ablations (LSTM policies) | `ablation_*` configs (inherit `lstm_rand`) |
| (not in Peng) controls | `lstm_no_omniscient`, `lstm_norand`, `lstm_rand_plain` (no stabilizers) |
| (not in Peng) linear randomization curriculum | `lstm_ramp`: stage `ramp: [0, 1]`, `ramp_steps`, `ramp_every` scale `peng_all` from nominal to full (`domains.scale_domain`); `rand_scale` logged in progress.csv |
| Real robot | pseudo-real fixed domains `real_A`, `real_B` (slippery, the "chips bag" test), `real_C` (+ unmodelled 1-step delay); harder `real_D` (friction 3, inside the randomized range) and `real_E` (unmodelled 2-step delay) |
| Real robot, other physics | `drake_nominal`, `drake_A`..`drake_E`: same scene and targets simulated by **Drake** (`engine: drake`) |

Deviations forced by FetchPush, to document in the report:
- **Control is Cartesian through a mocap weld.** Link masses and joint damping therefore have a much weaker
  effect than with Peng's joint position controller. "Controller gains" are mapped to the stiffness of the
  weld (timeconst / sqrt(gain)).
- **Puck mass** is a multiplier on the 2 kg FetchPush box. Peng used [0.1, 0.4] kg for a 0.2 kg puck, so the
  range here is [0.5, 2]x.
- **Table height** is lowered only, in [-0.02, 0]. The FetchPush gripper starts at table level, so raising
  the table makes it go through the table. Table, puck and goal are all shifted.
- `action_delay` is **not** in Peng's set. It is used only in `real_C` and `real_E`, to model an *unmodelled* reality
  gap (the real robot always has effects that the randomization does not cover).

## Tasks: Reach and Slide (does the randomization gain depend on the task?)

Same pipeline, same RDPG hyper-parameters, only `env.id`, the budget and the domains change.

| task | role | source domain | targets | budget |
|---|---|---|---|---|
| `FetchPush-v4` | main task | `peng_all` | `real_A..E`, `drake_*` | 1e6 |
| `FetchReach-v4` | **negative control**: no object, randomization should give ~0 gain | `reach_all` | `reach_real_A..E` | 2e5 |
| `FetchSlide-v4` | **friction-dominated**: puck hit towards a goal out of reach, gain expected large | `slide_all` | `slide_real_A..E` | 2e6 |

- Configs: `<task>_ff_norand`, `<task>_ff_rand`, `<task>_lstm_rand` (`reach_*`, `slide_*`), inheriting `ff_norand` /
  `ff_rand` / `lstm_rand`. `run_experiments.sh tasks | tasks_reach | tasks_slide`. Evaluate with
  `evaluate.py runs/reach_* runs/slide_* --domains auto` (each run on its own config's domains), plot with
  `plot.py taskgain results/table2.csv results/tasks.csv --tasks reach push slide` (Push runs = unprefixed names).
- Per-task env defaults live in `s2r/envs.py: TASK_DEFAULTS` (unknown ids are refused). Adding
  `FetchPickAndPlace-v4` = one entry there + domains + configs (its gripper is not blocked; untested).
- **`puck_friction` is now a multiplier on the task's nominal object friction** (Push 1.0, so identical to the old
  absolute value; Slide 0.1). Before this, the wrapper wrote the absolute value, so every Slide episode would
  have had friction 1.0 (10x the real FetchSlide) even on `nominal`.
- **MuJoCo combines friction with `max(geom1, geom2)`.** Push's table has friction 1.0, so in Push
  **`puck_friction < 1` has no effect on the box-table contact** (checked on `d.contact.friction`): `real_B` (0.15)
  and `real_C` (0.08) are *not* slippery in MuJoCo, and `peng_all` only randomizes friction in [1, 5]. This is
  probably why real_A/B/C were "too easy" and why sweeps showed no effect below 1. Drake sets friction on box and
  table, so drake_B/C really are slippery. Push keeps the old behaviour (`friction_on_table: false`) so that
  existing results remain valid; set `env.friction_on_table: true` in new Push runs to fix it (changes results).
  Slide uses `friction_on_table: true`: the same multiplier is applied to the table geom, so the contact friction
  is exactly 0.1 x puck_friction.
- Slide physics (scripted full-speed hit, `slide_all` comment in `configs/domains.yaml`): puck travel ≥ 1.25 m (off
  the table) at x0.5, 0.84 m at x1, 0.52 m at x2, 0.29 m at x3; goals need 0.1-0.7 m. Puck mass has no effect (the
  mocap gripper has infinite effective mass). Hence `slide_all` = `peng_all` with friction in [0.5, 2]x instead of
  Peng's [0.1, 5]x (above ~x2 far goals become infeasible). Targets: `slide_real_A` (real_A robot + friction
  x1.3), `B` slippery x0.6, `C` sticky x1.8 (inside), `D` "ice" x0.3 (outside), `E` = A + 1-step delay.
- Reach: only robot-side factors exist (link mass, joint damping, controller gain, timestep, obs noise, delay).
  `reach_all` = `peng_all` without the object/table factors. Targets: `reach_real_A` (real_A robot), `B` soft
  controller gain 0.3 (outside [0.5, 2]), `C`/`D` 1/2-step delay, `E` 4x obs noise.
- Targets for Reach/Slide are **not calibrated** on a trained policy yet (unlike real_D/E). After the first runs,
  sweep `puck_friction` / `action_delay` / `controller_gain` on `<task>_ff_norand` and add new targets if needed
  (never edit existing ones once results exist).
- Hypotheses: Reach gain ≈ 0 everywhere (delays hurt rand and no-rand alike: not randomized); Slide gain > 0 on
  `slide_real_B/C/D`, larger than on Push. LSTM vs FF on Slide is open: friction must be inferred to dose the hit,
  but the hit happens early in the episode, so there is little history to infer it from.
- Budgets: HER solves Reach in ~1-2e4 steps (`sanity_reach_rdpg`), 2e5 is a 10x margin. Slide is the hardest of
  Push/Slide/PickAndPlace in the HER paper; Push here takes off at ~0.5M and saturates at ~0.7M, hence ≥ 2e6.
- `RDPG.reward_fn` is checked against the env's own `compute_reward` at the start of every RDPG run.
- Check (2026-11-29, Windows laptop, CPU): `reach_ff_norand` reaches nominal **1.00 after 10k steps**, and also 1.00
  on **every** `reach_real_*` (20 ep), including the 80 ms delay and gain 0.3. So the Reach gain is ~0 by ceiling:
  no gap to close. It still serves as the control (randomization must not *hurt*). For a non-trivial Reach gap,
  sweep `action_delay` / `controller_gain` on a trained `reach_ff_norand` and add harder targets.
- Smoke tests (4000 steps, all 6 task configs + `smoke_lstm`) pass end to end, including final eval and
  `evaluate.py --domains auto`.
- **First Kaggle results (2026-11-29, `kaggle/run_kernel.py`, 200 eval episodes)**, `results/tasks_{reach,slide}.csv`,
  `figures/{curves_reach,curves_slide,taskgain}.png`:
  - Reach, 3 configs x 4 seeds, 2e5 steps (CPU kernel, ~8.7 h for the 12 runs): **1.00 everywhere**. Gain = 0 by ceiling.
  - Slide, FF, seed 0 only, 2e6 steps (T4, ~2.5 h per run). `ff_norand`: nominal 0.71 but 0.01-0.09 on every target,
    even friction x1.3 (`slide_real_A` 0.07). `ff_rand`: nominal 0.12, `slide_real_A` 0.19, `slide_real_C` 0.27 (x1.8),
    and still rising at 2e6 (not converged: give it 4e6+). Slide is extremely friction-sensitive; the randomized
    policy trades nominal performance for robustness. Neither solves `slide_real_B` (x0.6) or `real_D` (x0.3).
  - GIFs (local, `check_env.py video ... --cam-distance 1.6` for Slide): `figures/videos/{reach_ff_norand,
    slide_ff_norand,slide_ff_rand}.gif` (gitignored).

## Drake "real world" (s2r/drake_fetch.py)

- A domain with `engine: drake` runs in Drake instead of MuJoCo (`make_env` branches on it; `drake: {...}`
  passes `DrakeFetchSim` kwargs, e.g. `contact_model`, `kp`, `kd`, `hydro_modulus`). Evaluation only: no rendering.
- Scene: FetchPush's own MJCF, flattened for Drake's parser (includes inlined, STL -> OBJ cached in
  `.cache/drake_fetch/`, massless camera bodies removed). Base, torso, head and fingers are welded at the MuJoCo
  reset pose; 7 arm joints + the free box remain. FK matches MuJoCo to 0.1 mm.
- Control (no mocap weld): every 0.04 s, target = grip + 0.05 a[:3], damped least-squares IK (gripper pointing
  down, null-space pull to the reset posture), implicit joint PD (Kp 1e4, Kd 300, tuned to match the weld's
  free-space tracking) + gravity compensation. MuJoCo armature kept as rotor inertia. Target z is floored
  2 mm above the table (GRIP_Z_MIN): with stiff contact, MuJoCo's reset pose (fingers 5 mm in the table) jams the
  hand. So the observed gripper z at reset is 0.4205 in Drake vs 0.4136 in MuJoCo.
- Contact: SAP + **hydroelastic** (compliant box E = 1e7 Pa, rigid table and fingers; point fallback elsewhere).
  With point contact the resting box rocks (box-on-box gives a single contact point).
- Same episodes: `reset(seed)` makes the same RNG calls as MujocoFetchEnv, so box start and goal are identical.
- Domain parameters: link_mass, joint_damping, puck_mass, puck_friction (set on box **and** table, because Drake
  combines friction as 2ab/(a+b), MuJoCo as max), controller_gain (Kp x g, Kd x sqrt g; rebuilds the plant),
  action_timestep_lambda, obs_noise, action_delay. table_height and puck_damping raise NotImplementedError,
  so `drake_A..E` = `real_A..E` with those two at nominal.
- ~110-170 control steps/s (about 3x slower than MuJoCo): 200 episodes ≈ 1.5-3 min per domain.
- Rendering (`render_mode="rgb_array"`, so `check_env.py video ... drake_nominal` works): the Drake state is copied
  into a never-stepped MuJoCo FetchPush "mirror" and drawn by MuJoCo (same meshes and camera).
- Main physics difference found: at μ = 1 the 5 cm box **tips over** while pushed in Drake (cube pushed near
  mid-height is at the tipping limit for μ ≈ 1); MuJoCo's soft contacts mostly let it slide. Robust to the contact
  stiffness (E 1e6-1e8: success 0.85-0.92).
- Pilot `rdpgff_norand_1M` (100 ep): nominal MuJoCo 1.00 / Drake 0.86; drake_A 0.99, B 0.64, C 0.38, D 0.37,
  E 0.44 (MuJoCo real_*: 0.95, 0.94, 0.94, 0.29, 0.41). Drake friction 0.5 -> 0.99, friction 2 -> 0.56 (MuJoCo 0.92).
- **real_D vs drake_D are not comparable.** In MuJoCo, real_D is hard because of the **1 cm lower table combined with
  friction 3** (friction 3 alone 0.95; real_D without table_height/puck_damping 0.91; friction 3 + table -0.01:
  0.25). drake_D has no table offset; it is hard because of friction itself (box tips over): friction 3 alone 0.56,
  drake_D 0.37 (100 ep, seed 12345). So the real_D "friction" target actually tests a table-height x friction
  interaction in MuJoCo.
- **Contact randomization (branch drake-gap, 2026-12-02, `reports/2026-12-02_contact_randomization_drake.md`).**
  `lstm_rand_long` (peng_all) does not transfer to Drake better than FF no-rand. Adding `contact_hardness`,
  `friction_cone` and `finger_friction` to the randomization (`peng_contact`, config `lstm_contact`, 4M/10,
  `friction_on_table`) gives, on Drake (200 ep), nominal 0.94, A 0.97, B 0.96, C 0.825, D 0.39, E 0.795, vs
  lstm_rand_long 0.865, 1.0, 0.70, 0.36, 0.255, 0.315. The policy still tips the box but has learned to finish the
  push anyway. drake_D is still unsolved. Adding action_delay (`lstm_contact_delay`) hurts at this budget.

## Recurrent agent (s2r/rdpg.py), design notes

- z_t = LSTM memory of (s_t, a_{t-1}). It is reset at every episode start: `reset_state()` for
  evaluation, a zero state for training unrolls. The goal enters **only** the feedforward branch, as in
  Peng. That is why per-timestep HER relabelling is valid: relabelling g does not change z_t.
- Training unrolls whole stored episodes (T = 50) from a zero state with the actions **actually executed**
  (noisy) as a_{t-1}. The online step-by-step forward and the sequence forward are checked to agree.
- Reward is recomputed in the buffer as -(||ag_{t+1} - g_t|| > distance_threshold), threshold read from the env.
  This matches the sparse reward of every Fetch task; `train_rdpg` asserts it against `env.compute_reward`.
- `recurrent_critic: false` keeps the LSTM actor but makes the critic feedforward, Q(s, g, a, mu) (asymmetric
  actor-critic). Not Peng (his critic is recurrent); with mu the critic input is close to Markov.
- Beyond Peng's plain RDPG, these options are on by default for stability (all configurable): twin
  critics + target smoothing + policy delay (TD3), target clipping to [-1/(1-γ), 0], action L2,
  HER-style obs/goal/mu normalization (clip 5, `normalize`), random-action exploration (eps 0.3) +
  Gaussian noise 0.2, gradient clipping. **`lstm_rand_plain` switches all of them off** (Peng's plain
  RDPG). Report which variant produced each number. Each one is measured separately by the tricks ablation below.
- Models are saved as `model.pt` (torch dict with dims, cfg, nets, optimizers, normalizers); load with
  `RDPG.load`. `--init-from` works for fine-tuning.
- Configs: an experiment that switches `algo.name` relative to its parent **replaces** the whole `algo`
  block (s2r/config.py). Profiles put algorithm-specific keys under `per_algo: {sb3: ..., rdpg: ...}`.

## Tricks ablation (what each stabilizer brings to lstm_rand)

`scripts/run_experiments.sh tricks` (Kaggle: "Tricks ablation" section of the notebook, `PROFILE=''`). Every
config inherits `lstm_rand` (1M steps, `peng_all`, same hyper-parameters) and changes one thing. Every toggle was
checked to switch off cleanly (1 critic, identity normalizers incl. mu, no random actions, actor at every update,
no grad-clip call).

| config | change | hypothesis |
|---|---|---|
| `lstm_rand_no_td3` | 1 critic, `target_noise` 0, `policy_delay` 1 | small effect: with clipped targets and sparse -1/0 rewards, Q overestimation is bounded; maybe faster takeoff (actor updated twice as often) |
| `lstm_rand_no_norm` | `normalize: false` (obs, goal, mu raw) | **largest single effect expected**: raw features have very different scales (positions ~1, velocities ~0.01) and the raw mu fed to the critic contains `action_timestep_lambda` in [125, 1000] (and damping up to 20), which swamps the critic's feedforward input; HER papers find normalization essential |
| `lstm_rand_no_randeps` | `random_eps` 0 (Gaussian 0.2 kept) | slower takeoff (less coverage of box contacts before the first successes), similar final success |
| `lstm_rand_no_clipl2` | `clip_target: false`, `action_l2` 0 | Q drift / saturated tanh actions; possibly unstable late training, worse on peng_all |
| `lstm_rand_no_gradclip` | `grad_clip: null` | ~no effect unless LSTM gradients explode (rare at T = 50 with Adam) |
| `lstm_rand_plain` | all of the above off (Peng's plain RDPG) | expected to fail or learn much slower within 1M steps; partly because of the raw mu (above), not only the missing tricks |
| `lstm_rand_plain_plus_norm` | plain + normalization only | tests whether normalization is the one indispensable trick (if ≈ `lstm_rand`, the rest is optional) |

Leave-one-out misses redundant tricks (e.g. target clipping and TD3 both limit Q overestimation), hence `plain`
and `plain_plus_norm`. Read results with learning speed and final success, at least 2 seeds per config:
```bash
.venv/bin/python scripts/plot.py curves runs/lstm_rand runs/lstm_rand_no_* runs/lstm_rand_plain* --domains nominal peng_all --out tricks_curves.png
.venv/bin/python scripts/plot.py takeoff runs/lstm_rand runs/lstm_rand_no_* runs/lstm_rand_plain* --csv results/takeoff_tricks.csv
.venv/bin/python -c "import pandas as pd, glob; pd.concat(map(pd.read_csv, sorted(glob.glob('results/tricks_s*.csv')))).drop_duplicates(['path', 'domain'], keep='last').to_csv('results/tricks.csv', index=False)"
.venv/bin/python scripts/plot.py bars results/tricks.csv --out bars_tricks.png
```
(or rerun `evaluate.py` locally on all tricks runs `--out results/tricks.csv`; the reference `lstm_rand` from Table II
can be added the same way). Kaggle time: ~`1e6/fps` + ~0.6 h of evaluation per run, 2 runs in parallel. The notebook
splits the 8 configs (7 + optional `lstm_rand` reference) into sessions of `TRICKS_PER_SESSION` = 4 (2 waves, needs
≲ 5.5 h/run) or 2, i.e. 2 (or 4) sessions per seed; the benchmark cell prints the plan.

## Conventions and invariants

- **Domain spec**: number = fixed; `{low, high, log}` = sampled per episode; missing/null = nominal;
  `{base: X, set: {...}}` = inheritance. Per-link/per-joint params are sampled independently per element.
- `mu` (from `sample_domain`) always contains every key in `PARAMS`. `mu_to_vector(mu)` gives a fixed
  29-D vector, ready for an omniscient critic (25-D before the drake-gap contact parameters, merged 2026-12-02:
  models trained before then still evaluate, but their critic cannot be fine-tuned with `--init-from` on the 29-D mu).
- **Do not change `real_A/B/C` once results are collected**: they are the "real world". Add new targets
  instead (`real_D`, ...).
- Evaluation uses fixed seeds (`seed + episode`) so that all models see the same episodes (common random
  numbers). Report the mean ± std **over training seeds** (Peng: 4 seeds; Josifovski: 5).
- The nominal model is restored before every sample (`SimToRealWrapper._nom`), so parameters never drift.
- `TimeFeatureWrapper` mutates the wrapped env's `observation_space` in place. `make_env` deep-copies the
  space first. Keep that copy.
- Stages in a config share the model **and the replay buffer**. A domain change takes effect at the next
  episode reset.

## Compute budget (measured)

- Raw sim: ~1100 steps/s per env. Training is dominated by gradient updates: TQC [256]x3, batch 512, 2 torch
  threads ≈ 20 updates/s. With `n_envs: 4, gradient_steps: 1` that gives about **1M env steps in ~3.5 h per run**.
- With 12 cores, run about 4 trainings in parallel (`N_PARALLEL=4`). Table II with 3 configs x 4 seeds takes
  about 10–11 h. For a first pass use 2 seeds and `EXTRA="stages.0.timesteps=5e5"`.
- RDPG (LSTM 128, 32 episodes x 10 updates per 4 collected episodes): ~156 env steps/s on CPU, so ~1.8 h per
  1M steps. The GPU profile uses Peng's batch of 128 episodes and 20 updates per collect.
- Pilot (2026-11-28): TQC on nominal with the CPU profile was still at chance (~0.1) after 117k steps
  (~29k updates); the entropy coefficient collapsed to ~5e-4. The wrapper is verified identical to raw
  FetchPush on the nominal domain, so this is an update-budget/hyper-parameter question, not an env bug.
  Prefer the GPU profile (1 update per transition). Check `runs/*/eval.csv`: nominal success should rise
  toward ≥ 0.9.
- Table II, first attempt (2026-11-28/29): `ff_*` with TQC were still at chance at ~480k steps; stopped and moved to
  `runs/_tqc_aborted/`. All four Table II configs now use RDPG (`ff_*` = `lstm_rand` + `recurrent: false`), so
  LSTM vs FF compares memory only, as in Peng. `lstm_rand` seed 0 kept running (relaunch used `SKIP="lstm_rand:0"`).
- The laptop suspends on lid close and training then stops (wall clock keeps running in eval.csv). For long
  batches: `systemd-inhibit --what=sleep:idle:handle-lid-switch ... tail --pid=<launcher pid> -f /dev/null`.
- All 150k-step pilots (TQC, TQC with ent_coef=0.05, RDPG-FF) stayed at chance (0.08): too short, not a bug.
  `runs/rdpgff_norand_1M` (RDPG, recurrent=false, updates_per_collect=40, nominal, 228 steps/s, 73 min):
  chance until ~300k, takeoff at 450–500k, nominal 1.00 from 700k. **Budget: ≥ 1M steps per run.**
  Final (200 ep): nominal 0.995, peng_all 0.67, real_A 0.95, real_B 0.94, real_C 0.94.
  => real_A/B/C are too easy: the no-randomization policy already transfers. Hence real_D / real_E.
- Sweeps of that policy (`results/sweep1M_*.csv`, `figures/sweep1M_*.png`): it only breaks on puck friction
  (≥ 2–5), action delay (≥ 2), obs noise (≥ 0.5x std) and, mildly, extreme controller gain. Puck mass/damping,
  link mass, joint damping and timestep jitter have no effect (mocap control). Expect weak ablation effects
  for those parameters.
- Table II at 1M steps, 4 seeds (2026-11-30, randomization from the first episode): ff_norand learns (nominal 1.00);
  ff_hist_rand learns late on every seed (takeoff 850k-1M, peng_all 0.54 ± 0.21, still rising); ff_rand and
  lstm_rand stay at chance on all seeds. Kaggle `lstm_rand_5M` (2 seeds, 5M steps): flat 0.08 throughout, so
  the LSTM failure is not a budget problem. The LSTM agent has never been shown to learn FetchPush (only Reach;
  the push pilot was 200k steps): test `lstm_norand` at 1M before blaming the randomization.
- Kaggle `lstm_norand_1M` (2 seeds, nominal, LSTM actor + LSTM critic): 0.16 / 0.18 nominal at 1M (FF: 1.00 by
  575k). So the recurrent agent itself learns far slower; randomization is not the main obstacle. Next test:
  `recurrent_critic: false` (LSTM actor + feedforward omniscient critic), configs `lstm_norand_ffcritic`,
  `lstm_rand_ffcritic`.
- Kaggle `*_ffcritic_1M` (seed 0, 2026-12-01): **the recurrent critic was the bottleneck.** LSTM actor + FF critic
  on nominal learns like FF (0.56 at 400k, 1.00 at 600k; final nominal 0.995, peng_all 0.755, real_A/B/C ~1.0,
  real_D 0.365, real_E 0.44). Randomized from the start (`lstm_rand_ffcritic`): still chance at 1M, like ff_rand.
  Next (Kaggle, 2M steps): `lstm_ramp_ffcritic` (curriculum) vs `lstm_rand_ffcritic`.

## Kaggle GPU workflow

Training is dominated by gradient updates, so a GPU helps a lot. The simulation stays on the CPU.
- `configs/profiles/gpu.yaml` gives rl-zoo-like settings: batch 2048, [512]x3, 1 update per transition.
  Apply it with `--profile gpu` (`train.py`) or `PROFILE=gpu` (`run_experiments.sh`). Never use it on CPU:
  it is far too slow there.
- `scripts/pack_for_kaggle.sh` creates `dist/s2r_code.zip`. Upload it as a Kaggle Dataset and run
  `kaggle/s2r_kaggle.ipynb`: install, smoke test, fps benchmark, `run_experiments.sh` with
  `GPUS="0 1" N_PARALLEL=2`, evaluate, plots, and `s2r_results.zip` to download.
- Kaggle, other tasks: the "Other tasks" cells (`TASK_GROUP = tasks_reach | tasks_slide | tasks`) train, evaluate
  with `--domains auto` and plot `taskgain`. Reach (2e5) is ~15-30 min per run; Slide (2e6) is ~2x a Push run.
- Kaggle use: Table III ablations with `PROFILE=''` (same hyper-parameters as the local lstm_rand, which they are
  compared with). No checkpoint/resume: a run must finish within one 12 h session (benchmark cell first).
- Kaggle limits: 4 CPU cores, 12 h per session, ~30 GPU-h per week. Use "Save & Run All" for long runs.
  On Kaggle, do **not** reinstall torch.
- Results from Kaggle (`runs/`, `results/`) unzip directly into the local project; evaluation and
  sweeps run fine on CPU.

## Roadmap / TODO

1. Confirm that learning works and calibrate the step budget (pilots: TQC and RDPG on nominal).
2. Table II analogue: `lstm_rand`, `ff_norand`, `ff_rand`, `ff_hist_rand` x 4 seeds, evaluated on
   `peng_all` ("sim") and `real_A/B/C` ("real").
3. Table III ablations; Josifovski strategies (`ideal2rand`, `curriculum`, `finetune`).
4. Robustness sweeps (`sweep.py`) over puck_friction, controller_gain, action_delay, puck_mass.
5. LSTM controls: `lstm_no_omniscient`, `lstm_norand`, `lstm_rand_plain`
   (plain RDPG vs. with stabilizers, 1-2 seeds).
6. Optional, closer to Peng: joint-space position control instead of mocap.
7. Evaluate all Table II runs on `drake_*` as a second, physics-different "real world".
8. Later, real robot: keep the same `evaluate.py` protocol.
9. Other tasks (branch `tasks`): Reach (negative control) and Slide x (ff_norand, ff_rand, lstm_rand), then
   `plot.py taskgain`. Later: FetchPickAndPlace; Push with `friction_on_table: true`.

### Tricks ablation and budget: first Kaggle results (2026-11-30/12-01, seed 0, `results/tricks_{a,b}.csv`, `results/lstm_diag.csv`)
- **Every 1M-step LSTM run stayed at chance (~0.07)**: `lstm_rand` itself and all 7 ablations (no_td3, no_norm,
  no_randeps, no_clipl2, no_gradclip, plain, plain_plus_norm), and also `lstm_norand` on nominal. The 1M ablation is
  therefore uninformative: the reference does not learn either.
- **`lstm_rand_long` (4M steps, 10 updates/collect, eval every 1e5) learns**: take-off ~2.6M, final (200 ep)
  nominal 1.00, peng_all 0.94, real_A/B/C 1.00, **real_D 0.92** (FF no-rand pilot 0.29), real_E 0.32 (unmodelled
  80 ms delay; FF no-rand 0.41). 4.1 h on a Kaggle T4 (~270 steps/s).
- At equal update count (200k updates = 1M steps x 40 = 4M steps x 10) the 1M runs had not taken off, the long one
  took off at ~130k updates: what was missing is **data** (lower replay ratio), as in Peng (~100M samples).
  => LSTM budget: >= 4M steps with `updates_per_collect: 10`. Redo the tricks ablation with that budget.
- **Reconciled with main (2026-12-01): it is the replay ratio, not data alone.** `lstm_rand_5M` (5M steps but
  40 updates/collect, ~1M updates) never left chance, while `lstm_rand_long` (4M, 10 upd/collect) learned. And
  `lstm_norand_ffcritic` (feedforward critic) learns at 40 upd/collect. So the *recurrent critic* fails at a high
  update-to-data ratio (plausibly it memorizes replayed episodes through the history). Two fixes: 10 upd/collect
  (Peng's architecture, preferred for the reproduction) or `recurrent_critic: false`.
