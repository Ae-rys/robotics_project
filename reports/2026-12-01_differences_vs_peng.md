# How our reproduction differs from Peng et al. (2018), and what it changes (2026-12-01)

**TL;DR.**
- **Same method:** the LSTM policy architecture, an omniscient critic (it receives the dynamics parameters
  mu), HER with k = 0.8, Adam 5e-4, dynamics randomized from the first episode, and Peng's noise models.
- **Different task:** Cartesian control through a mocap weld instead of 7-D joint targets, 50-step episodes, a 5 cm
  success threshold, 23 randomized values instead of 95, and a simulated "real world".
- **Different budget, the difference that matters most.** We collect **25x fewer samples (4M vs ~100M)**
  and compensate by **reusing each sample ~80 times instead of ~1 time**. At 320x reuse, the recurrent critic
  never learns. At 80x it does. Peng never meets this regime.
- **We add stabilizers that Peng does not use** (TD3-style twin critics, input normalization, random-action
  exploration, target/gradient clipping, action penalty). Whether they are needed is **not known yet**: the
  test at the working budget is queued on Kaggle.

Sources: Peng et al. 2018 (`articles/sim_to_real.pdf`, Sections IV-V, Tables I-III), our configs, and our runs up to
2026-12-01 (see `reports/2026-12-01_lstm_budget.md` and `reports/2026-12-01_table2_and_lstm_critic.md`).

---

## 1. Task and environment

| | Peng et al. 2018 | Ours (`FetchPush-v4`, MuJoCo) | Consequence |
|---|---|---|---|
| Robot / sim | Fetch arm, MuJoCo, dt 0.002 s, 0.04 s per control step | same | — |
| **Action** | 7-D relative **joint** targets for a position controller | 4-D **Cartesian** end-effector deltas through a mocap weld (gripper blocked) | Link masses and joint damping barely matter: the weld drives the hand regardless of the arm's dynamics. "Controller gain" is mapped to the weld stiffness |
| State | 52-D (joint positions/velocities, gripper, puck pose and velocities) | 25-D FetchPush observation (+ time feature) | No joint state, consistent with Cartesian control |
| Episode | 100 steps | 50 steps | Half the time to push; fewer steps per episode for the LSTM to infer the dynamics |
| Success | puck within 7 cm of the goal at the last step | within **5 cm** at the last step | Stricter |
| Puck | 0.2 kg real puck, mass randomized in [0.1, 0.4] kg | 2 kg FetchPush box, mass multiplier [0.5, 2] | Same relative range |
| Table height | [0.73, 0.77] m | offset in [-0.02, 0] m only | Raising the table makes the FetchPush gripper go through it |
| **Randomized values** | **95** | **23** | Fewer per-link/per-joint values (FetchPush arm) |
| Other ranges | link mass [0.25, 4]x, joint damping [0.2, 20]x, puck friction [0.1, 5], puck damping [0.01, 0.2] N s/m, controller gains [0.5, 2]x, timestep λ [125, 1000] s⁻¹, obs noise 5% of running std | same ranges (`configs/domains.yaml: peng_all`) | — |
| Friction model | MuJoCo, combined as max(geom1, geom2) | same | Our table has friction 1, so **a puck friction < 1 has no effect**. The low half of the friction range does nothing, and so does the "slippery" target `real_B` |
| **"Real world"** | physical Fetch robot | fixed unseen MuJoCo settings (`real_A`-`real_E`) and the same scene in **Drake**, a different physics engine (`drake_*`) | Milder gap than a real robot: no camera noise, no unmodelled actuators, same geometry |

## 2. Algorithm and architecture

| | Peng | Ours (`lstm_rand_long`) |
|---|---|---|
| Algorithm | RDPG + HER, with target networks | same base, **plus the stabilizers in section 3** |
| Policy | embedding 128 → LSTM 128 on (s_t, a_{t-1}); feedforward branch 128 on (s_t, g); 2 x 128 layers; tanh output | same |
| Critic | **recurrent**, same structure, gets (a_t, mu) in the feedforward branch (omniscient critic) | same (`recurrent_critic: true`, the default) |
| HER | k = 0.8 | k = 0.8 (`future` strategy, 4 relabelled goals per real one) |
| Optimizer | Adam, 5e-4 for actor and critic | same |
| Discount γ | not reported | 0.98 (HER default) |
| Exploration | Gaussian, std 0.01 rad in joint space | Gaussian, std 0.2 in normalized action units, **plus 30% uniformly random actions** |
| Seeds | 4 per architecture | 1-4 so far (section 6) |

## 3. Stabilizers (not in Peng)

Every row below is on by default in our agent (`s2r/rdpg.py: DEFAULTS`) and absent from Peng's algorithm.

| Stabilizer | What it does | Origin |
|---|---|---|
| Twin critics (min of two Q) | limits Q overestimation | TD3 |
| Target policy smoothing (noise 0.2, clip 0.5) | smoother TD targets | TD3 |
| Policy delay 2 | actor and targets updated every 2nd critic update | TD3 |
| **Input normalization** (running mean/std of obs, goal and mu, clip 5) | puts all inputs on the same scale | HER baselines |
| Random actions (30%) | more state coverage before the first successes | HER baselines |
| TD-target clipping to [-1/(1-γ), 0] | keeps Q in the range possible with -1/0 rewards | HER baselines |
| Action L2 penalty | keeps actions away from tanh saturation | HER baselines |
| Gradient-norm clipping (10) | protects against LSTM gradient spikes | common practice |

**Do we need them? Unknown.**
- Your tricks ablation ran each variant at 1M steps / 40 updates per collect. At that budget nothing learned, the
  reference included, so it cannot rank the stabilizers.
- The test at the working budget is set up on Kaggle (commit `4522979`), next to `lstm_rand_long`:
  - `lstm_rand_plain_long`: all stabilizers off (Peng's plain RDPG);
  - `lstm_rand_plain_plus_norm_long`: only normalization.
- Expected: normalization is the essential one. Without it, the critic receives raw mu, and the timestep rate λ
  (125-1000) is two to three orders of magnitude larger than the other parameters (~1).

If plain RDPG learns, the reproduction can use Peng's algorithm as published. Otherwise, the report must state
which stabilizer is required.

## 4. Training budget: samples, updates, batch and reuse

### 4.1 The three quantities and how they relate

- **Env samples**: transitions collected by simulating the robot (one per control step). This is the training data.
- **Gradient updates**: Adam steps. Each one samples a **batch** of stored transitions from the replay buffer.
- **Reuse** = (updates x batch size) / env samples = how many times each transition is used for learning, on average.

Our loop alternates both: collect one episode in each of the 4 environments (200 transitions), then do
**`updates_per_collect`** gradient updates (`s2r/rdpg.py: train_rdpg`). That knob sets the reuse.

### 4.2 Numbers

| | Peng | Ours, 1M runs (Table II, tricks) | Ours, `lstm_rand_long` | Ours, `lstm_rand_5M` |
|---|---|---|---|---|
| Env samples | ~100M | 1M | 4M | 5M |
| `updates_per_collect` | — | 40 | **10** | 40 |
| Gradient updates | ~8,000 | 200k | 200k | 1M |
| Batch | 128 episodes x 100 steps = 12.8k transitions | 32 x 50 = 1.6k | 1.6k | 1.6k |
| Transitions processed | ~102M | 320M | 320M | 1.6B |
| **Reuse** | **~1** | **~320** | **~80** | **~320** |
| New samples per update | ~12.5k (≈ one batch) | 5 | 20 | 5 |
| Compute | 8 h on a 100-core cluster | ~2.5 h (Kaggle) to ~11 h (local CPU) per run | ~4 h on one Kaggle T4 | ~9 h on one Kaggle T4 |
| LSTM (recurrent critic) learns? | yes | **no** | **yes** (take-off 2.6M) | **no** |

### 4.3 Why we do so many updates

- **Small batches.** Ours are 8x smaller than Peng's (sized for CPU training), so we need more steps to process the
  same amount of data. In total transitions processed we already do **3x more than Peng** (320M vs 102M).
- **Small data budget.** With 4M samples and reuse 1, we would get only 4M / 1.6k = 2,500 updates, far too few
  to learn. Heavy reuse is how HER-style agents learn FetchPush from few samples. OpenAI's HER code does 40
  updates per collection cycle, and our 40 comes from there, via the feedforward pilot that learned with it.
- **Why not 100M samples like Peng?** Simulation speed. At ~1-2k steps/s on Kaggle's 4 CPU cores, 100M steps
  would take 14-28 h, beyond the 12 h session limit, and a run cannot resume across sessions (the rolling
  checkpoint saves the model, not the replay buffer). Locally (12 cores) it may be 5-10 h at full CPU load. These
  speeds are estimates, not measurements.

### 4.4 What the budget difference does

1. **The recurrent critic fails at high reuse.**
   - At 320x reuse it never learns: we saw this at 1M and at 5M steps, 2 seeds each.
   - At 80x it learns (`lstm_rand_long`).
   - A feedforward critic (`recurrent_critic: false`) learns at 320x on the nominal task, as fast as the FF agent
     (take-off ~400k).
   - Plausible mechanism, not tested: a critic that sees the whole history can memorize individual replayed
     episodes.
   - Peng, at reuse ~1, never meets this failure.
2. **Fewer updates per collect is also faster.** Gradient updates dominate our run time. Going from 40 to 10
   updates per collect raised Kaggle throughput from ~130 to ~270 env steps/s, which is how 4M steps fit in ~4 h.
3. **Bigger batches would move us toward Peng**, but only with fewer updates per collect to keep the reuse fixed,
   e.g. 128-episode batches with 3 updates per collect (reuse ~96x).
   - On a GPU, this should be faster per hour, since a bigger batch is processed in parallel.
   - Whether it learns in fewer samples is untested.

## 5. Results side by side

| Model | Peng sim | Peng real robot | Ours, `peng_all` (sim) | Ours, `real_D` (friction 3, unseen) |
|---|---|---|---|---|
| LSTM | 0.91 ± 0.03 | 0.89 ± 0.06 | **0.945** (`lstm_rand_long`, 1 seed, 4M) | **0.92** |
| FF no Rand | 0.51 ± 0.05 | 0.0 ± 0.0 | 0.66 ± 0.14 (4 seeds, 1M) | 0.38 ± 0.21 |
| FF | 0.83 ± 0.04 | 0.67 ± 0.14 | 0.06 (chance; 4 seeds, 1M at 320x reuse) | 0.07 |
| FF + Hist | 0.87 ± 0.03 | 0.70 ± 0.10 | 0.54 ± 0.21 (4 seeds, 1M, still rising) | 0.41 ± 0.17 |

- **The LSTM row matches Peng's picture:** high success in simulation, and it holds on an unseen target inside the
  randomized ranges. That is one seed so far.
- **Without randomization, our policy degrades much less than Peng's (0.38 vs 0.0).** Our targets are milder than a
  real robot, and mocap control makes several parameters irrelevant.
- **The FF rows are not comparable yet.** They were trained at 1M steps and 320x reuse, the regime that also
  blocks learning under randomization. They need a rerun at 4M / 10 updates per collect.

## 6. Open questions and planned runs

| Question | Run | Status |
|---|---|---|
| Are the stabilizers needed? | `lstm_rand_plain_long`, `lstm_rand_plain_plus_norm_long` (4M, 10 upd/collect) | ready on Kaggle |
| Is the LSTM result robust? | `lstm_rand_long` seed 1 (and 2) | next session |
| Table II at a shared budget | `ff_norand`, `ff_rand`, `ff_hist_rand` at 4M / 10 | to do |
| Do bigger batches converge faster per hour? | `lstm_rand_long` with `batch_episodes: 128`, `updates_per_collect: 3` | proposed |
| Table III (which randomization matters) | `ablation_*` at 4M / 10 | after the above |
| Second physics engine | evaluate all policies on `drake_*` | started once, stopped (laptop heat) |

## 7. Points to state in the final report

1. Cartesian mocap control, 50-step episodes, 5 cm threshold, 23 randomized values, a simulated "real world".
2. **25x fewer samples than Peng, compensated by ~80x data reuse.** At higher reuse (320x), Peng's recurrent
   critic does not learn. This is a finding, not just a deviation.
3. Which stabilizers were on for each number (pending the plain-RDPG test).
4. MuJoCo's max friction rule makes puck friction < 1 inactive; `real_D` difficulty in MuJoCo comes from table
   height x friction (see CLAUDE.md, Drake section).
