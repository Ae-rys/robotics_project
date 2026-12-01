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
s2r/envs.py         make_env / make_vec_env / set_domain
s2r/rdpg.py         recurrent agent: LSTM actor/critic (Peng Fig. 4), RDPG + episode-level HER,
                    omniscient critic, own training loop (train_rdpg). Hyper-parameters: DEFAULTS
s2r/evaluation.py   run_episodes (calls model.reset_state() per episode if present), evaluate_domains,
                    DomainEvaluator (eval.csv learning curves), MultiDomainEvalCallback (SB3 wrapper of it)
s2r/config.py       YAML experiment configs with `inherit:` and `--set a.b=value` overrides
s2r/adr.py          Automatic Domain Randomization (branch optim, optional; see "Optimizations")
s2r/runs.py         find/load trained runs
s2r/drake_fetch.py  FetchPush rebuilt in Drake (second engine as pseudo-"real"): MJCF conversion, DrakeFetchSim
                    (joint PD + IK), DrakeFetchPushEnv (same obs/goal/reward/RNG as FetchPush-v4), domain wrapper
configs/domains.yaml          all named domains: nominal, peng_all, ablations, single-factor, real_A/B/C
configs/experiments/*.yaml    one file per experiment (all inherit base.yaml; lstm_* / ablation_* inherit lstm_rand.yaml)
scripts/train.py              train one config x seed  -> runs/<name>/seed<k>/
scripts/evaluate.py           evaluate runs on domains -> results/*.csv
scripts/sweep.py              success vs one parameter -> results/sweep_<param>.csv
scripts/plot.py               curves | takeoff | bars | sweep | adr  -> figures/*.png (+ markdown table)
scripts/check_env.py          gap (Peng Fig. 5 analogue) | sample | render | video (side-by-side GIFs -> figures/videos/)
scripts/run_experiments.sh    batch launcher (table2 | lstm | ablation | strategies | tricks | optim), parallel;
                              PROFILE=gpu, GPUS="0 1"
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

## Recurrent agent (s2r/rdpg.py), design notes

- z_t = LSTM memory of (s_t, a_{t-1}). It is reset at every episode start: `reset_state()` for
  evaluation, a zero state for training unrolls. The goal enters **only** the feedforward branch, as in
  Peng. That is why per-timestep HER relabelling is valid: relabelling g does not change z_t.
- Training unrolls whole stored episodes (T = 50) from a zero state with the actions **actually executed**
  (noisy) as a_{t-1}. The online step-by-step forward and the sequence forward are checked to agree.
- Reward is recomputed in the buffer as -(||ag_{t+1} - g_t|| > distance_threshold). This matches FetchPush's
  sparse reward; update `RDPG.reward_fn` if the env's reward changes.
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
  25-D vector, ready for an omniscient critic.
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
- Kaggle use: Table III ablations with `PROFILE=''` (same hyper-parameters as the local lstm_rand, which they are
  compared with). No checkpoint/resume: a run must finish within one 12 h session (benchmark cell first).
- Kaggle limits: 4 CPU cores, 12 h per session, ~30 GPU-h per week. Use "Save & Run All" for long runs.
  On Kaggle, do **not** reinstall torch.
- Results from Kaggle (`runs/`, `results/`) unzip directly into the local project; evaluation and
  sweeps run fine on CPU.

## Optimizations (branch optim)
- **Budget (2026-12-01, after merging main):** all optim configs now inherit `lstm_rand_long` (4M steps, 10
  updates/collect) and are compared with it, since `lstm_rand` (1M, 40) never learns. `lstm_rand_ln_utd` tests
  whether LayerNorm critics make the failing 40 updates/collect ratio work (3M steps). ADR and the `ramp`
  curriculum from main cannot be combined in one stage (ValueError).

Optional extras, **all off by default**: with them off, training is bit-identical to `main` (checked on
`smoke_lstm.yaml`: same progress.csv, eval, final eval and actor weights). Each has a config inheriting
`lstm_rand` (`scripts/run_experiments.sh optim`, Kaggle section "Optimizations", results in `results/optim.csv`);
compare with `lstm_rand` at the same budget (`PROFILE=''`, 1M steps). Unit checks: `python tests/test_optim.py`.
Old `model.pt` files load unchanged (missing cfg keys take the defaults, i.e. off).

- **ADR** (`s2r/adr.py`, config `lstm_adr`, top-level `adr:` block). OpenAI et al. 2019, "Solving Rubik's Cube
  with a Robot Hand". Per parameter an interval [φ_L, φ_H] that starts at the nominal value, bounded by the
  stage domain (`peng_all`). A fraction `p_boundary` = 0.5 of episodes fixes one boundary (param, side) drawn
  uniformly; its success goes to buffer D_b; after `buffer_size` = 20 results, mean ≥ `t_high` = 0.7 widens that
  side by one step, ≤ `t_low` = 0.3 narrows it (never past nominal). Step = `step_frac` = 0.1 of the bounds width,
  in log space for log-uniform params. Choices: per-link params share one interval; sides where nominal is
  already the bound are fixed (puck_damping low, table_height high); `action_timestep_lambda` (nominal None =
  λ→∞) starts at λ = 1000 and only its low side moves; `obs_noise` (fixed 0.05 in peng_all) is a *level* that
  moves from 0 to 0.05, used by all episodes. With n_envs > 1 each env gets its own domain through
  `env_method("set_domain", dom, indices=[j])`, followed by an explicit `env.reset()` (the vec env auto-resets
  at the end of the previous episode, before the new domain is set). Ranges logged to `adr.csv` (one row per
  change; `width` = mean normalized interval width), plotted with `scripts/plot.py adr runs/lstm_adr`.
  Hypothesis: before takeoff (~450k steps) the policy fails everywhere, so ADR stays at nominal (fast learning,
  like `ff_norand`), then expands only as far as the policy copes. The ranges may never reach the full
  peng_all on hard boundaries (friction 5, λ = 125): that is a result, not a bug.
- **Auxiliary μ prediction** (`algo.aux_mu_coef`, config `lstm_rand_auxmu`: 0.1, linear head). Head f on the
  actor LSTM output z_t, L_aux = mean_{b,t} ||f(z_t) − clip((μ − m_μ)/s_μ, ±5)||², added to the actor loss
  (same backward, same policy delay; it shapes the actor's own memory, not the critic's). Target uses the mu
  running normalizer even if `normalize: false`. Recurrent only (ValueError otherwise). `aux_mu_loss` column in
  progress.csv. Hypothesis: explicit system identification makes z_t encode the dynamics faster (cf. Yu et al.
  2017 UP-OSI; Kumar et al. 2021 RMA use a supervised dynamics/latent estimate).
- **LayerNorm critics** (`algo.layer_norm`, `algo.actor_layer_norm`): Linear → LayerNorm → ReLU in the
  feedforward branch and the head (LSTM untouched). Configs `lstm_rand_ln` (critic only) and `lstm_rand_ln_utd`
  (+ `updates_per_collect` 80 instead of 40, ~2x gradient compute). Rationale: normalized critic features keep
  Q-values and gradients bounded, which is what allows high update-to-data ratios in RLPD (Ball et al. 2023),
  DroQ (Hiraoka et al. 2022, dropout + LN) and CrossQ (Bhatt et al. 2024, BatchNorm). Hypothesis: same or better
  sample efficiency, and UTD 2x helps only with LN.
- **Not done: AMP / torch.compile.** Could not be verified here (no GPU; torch.compile on Windows CPU needs a
  C++ toolchain, and cuDNN LSTMs + autocast need a GradScaler). With 128-unit nets and batches of 32 episodes
  the GPU is latency-bound, so the expected gain is small. A cheaper idea: one fused forward of the twin critics.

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
