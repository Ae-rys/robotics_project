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
  exploration, target/gradient clipping, action penalty), and **at our budget they are needed**. Peng's plain RDPG,
  with or without input normalization, never left chance in 4M steps, while the same agent with the stabilizers
  learned (section 3). We attribute this to our low-data, high-reuse regime, but did not test Peng's regime.
- **Our "real world" is a second physics engine (Drake), and Peng's randomization does not cover it.** The
  randomized LSTM transfers no better to Drake than a policy trained without randomization (average 0.58 over the 6
  Drake domains). Adding the MuJoCo contact effects that differ in Drake to the randomization raises it to **0.81**
  (section 6). This is Peng's own lesson: randomization helps for the effects it covers.

Sources: Peng et al. 2018 (`articles/sim_to_real.pdf`, Sections IV-V, Tables I-III), our configs, and our runs up to
2026-12-02 (see `reports/2026-12-01_lstm_budget.md`, `reports/2026-12-01_table2_and_lstm_critic.md`,
`reports/2026-12-02_contact_randomization_drake.md`, and `reports/2026-12-01_drake_transfer.md` on branch `report`).
Updated 2026-12-02 with the contact-randomization results and the stabilizer test.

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
| Friction model | MuJoCo, combined as max(geom1, geom2) | same | Our table has friction 1, so **a puck friction < 1 has no effect** by default: the low half of the friction range does nothing, and so does the "slippery" target `real_B`. **Fixed** by `env.friction_on_table: true` (the same multiplier on the table), used from `lstm_contact` on; earlier runs, including `lstm_rand_long`, never saw a slippery box |
| Contact model | MuJoCo soft contacts | same, plus (from `lstm_contact` on) randomized contact hardness, friction cone and finger friction (`peng_contact`, not in Peng) | Added to cover the main MuJoCo/Drake difference (section 6) |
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

**Do we need them? Yes, at our budget.** The 1M-step tricks ablation could not answer this, because nothing learned
at 1M steps / 40 updates per collect, the reference included. The test was rerun at the budget where the LSTM learns
(4M steps, 10 updates per collect, `peng_all`, seed 0, Kaggle T4, ~4.9 h each):

| Run | Stabilizers | Final nominal | `peng_all` | `real_D` | Take-off (nominal ≥ 0.5) |
|---|---|---|---|---|---|
| `lstm_rand_long` | all on | 1.00 | 0.945 | 0.915 | 2.6M |
| `lstm_rand_plain_long` | none (Peng's plain RDPG) | 0.05 | 0.045 | 0.05 | never |
| `lstm_rand_plain_plus_norm_long` | input normalization only | 0.065 | 0.055 | 0.06 | never |

(Final evaluation: 200 episodes per domain. Take-off is read from the evaluations every 100k steps.)

- **Neither variant ever left chance.** Every evaluation from 0 to 4M steps is at 0.04-0.08.
- **They fail by not learning, not by diverging.** The critic's value estimates stay between about -5 and -21, well
  inside the possible range [-50, 0], and the critic loss stays small (0.1-0.8).
- **Normalization is not the one essential stabilizer**, contrary to what we expected. At least one of the others
  matters: TD3's twin critics, target smoothing and policy delay; the 30% random actions; target clipping with the
  action penalty; or gradient clipping. We did not test which. That would take leave-one-out runs at 4M steps, ~3
  Kaggle sessions.

**Interpretation, not tested.** Most of these stabilizers come from the HER reference code, which was designed for
our regime: learning Fetch tasks from few samples with heavy reuse (section 4). The others are TD3's corrections of
value overestimation. Repeatedly fitting the critic to its own targets on the same transitions plausibly makes its
estimates less reliable, which twin critics, target smoothing and target clipping counteract. And with a sparse
reward and a small budget, random actions help find the first successes. Peng, with ~100M samples each used about
once, may not need any of this.

**Wording for the final report:** "Peng's plain RDPG, with or without input normalization, did not learn within our
4M-sample budget (1 seed each), whereas the same agent with the HER/TD3 stabilizers did. We attribute this to our
low-data, high-reuse regime, for which these stabilizers were designed, but did not test Peng's regime or identify
which stabilizer is essential."

Caveats: one seed per variant, and the reference took off late (2.6M of 4M), so a later take-off of the plain variants
cannot be excluded. No sign of one appears in their learning curves, though.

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
- **Why not 100M samples like Peng?** Simulation speed and session limits, detailed in section 4.5.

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

### 4.5 Limitations: how far can we push the data budget?

Nothing in the method stops us from training on more data. The limits are compute, time and session constraints.

**Hardware.**

| Resource | What we have | Constraint |
|---|---|---|
| Kaggle | 2x T4 GPU, **4 CPU cores**, 12 h per session, ~30 GPU-h per week | the simulation runs on the 4 CPU cores; a run must finish within one session |
| Local laptop | 12 CPU cores, no GPU | overheats under long full load; suspends on lid close unless inhibited |
| Peng | 100-core cluster, 8 h per policy | — |

**Run time is set by gradient updates, not by simulation.** One collect (200 transitions) is cheap. 40 or 10 LSTM
updates over 32-episode batches are not.

| `updates_per_collect` | Measured throughput (Kaggle T4) |
|---|---|
| 40 | ~130-160 env steps/s |
| 10 | ~270 env steps/s |

So at a fixed number of updates per collect, more data means proportionally more time.

| Steps at 10 updates/collect | Time | Fits in one Kaggle session? |
|---|---|---|
| 4M | ~4 h | yes |
| 10M | ~10 h + evaluations | barely, too tight to be safe |
| 20M | ~20 h | no |
| 100M (Peng) | ~100 h | no |

**More data at a fixed total number of updates.** Lowering `updates_per_collect` as the budget grows keeps the
update cost fixed (~200k updates) and lowers the reuse:

| Steps | `updates_per_collect` | Updates | Reuse | Limited by |
|---|---|---|---|---|
| 4M (`lstm_rand_long`) | 10 | 200k | 80x | updates (~4 h measured) |
| 10M | 4 | 200k | 32x | simulation, est. 2-5 h on Kaggle |
| 20M | 2 | 200k | 16x | simulation, est. 4-11 h on Kaggle |
| 100M (Peng) | ~0.4 | ~200k | ~3x | simulation, est. 14-28 h on Kaggle, 5-10 h locally at full load |

The simulation-bound speeds (~0.5-1.5k steps/s on Kaggle's 4 cores) are **estimates, not measurements**. Raw
MuJoCo runs at ~1100 steps/s per env, but our loop also runs the LSTM policy at every control step.

**Other limits that grow with the budget.**
- **No true resume.** The rolling checkpoint saves the model, optimizers and normalizers, but not the replay buffer
  or the step counter. A run cut by the 12 h limit can only be fine-tuned from (`--init-from`), not continued as
  the same run.
- **Evaluation cost.** One evaluation is 350 episodes (50 on each of 7 domains), about 1 min. Every 100k steps, that
  is ~30 min for 4M but ~3 h for 20M, so long runs need an evaluation every ~500k.
- **Replay buffer.** It holds 1M transitions, 25% of a 4M run but only 5% of a 20M run. Long runs train on recent
  data only. That is probably harmless (old data comes from a worse policy), but it is one more difference from
  short runs.
- **Quota.** One 10 h run on both GPUs uses ~2/3 of the weekly Kaggle GPU quota, so long runs compete with seeds and
  ablations.

**Why more data would still be worth it.**
- `lstm_rand_long` takes off late (2.6M of 4M), which leaves little margin for a seed that takes off later.
- It is still improving on `real_D` at the end (0.62 at 3M, 0.68 at 3.5M, 0.94 at 4M).
- Lower reuse is also the cleanest test of our explanation of the recurrent critic's failure.

**Plan.** First measure the real throughput at 2 and 4 updates per collect (~15 min on Kaggle, or ~5 min locally).
If it holds, run `lstm_rand_long`-style at 10M steps with 4 updates per collect (reuse 32x).

**Consequence for the report.** All our results are in a **low-data, high-reuse regime** compared with Peng:
4M samples and ~80x reuse vs ~100M and ~1x. Conclusions about learning speed, take-off time and which stabilizers
are needed may not transfer to Peng's regime. Final success rates are easier to compare.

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

## 6. Transfer to a second physics engine: Drake and contact randomization

Peng's "real world" is a physical robot. Ours includes the same scene simulated by **Drake**, a different physics
engine (`s2r/drake_fetch.py`). The Drake targets `drake_nominal` and `drake_A`-`E` use the same parameters as
`real_A`-`E`, except table height and puck damping, which Drake does not support.

### 6.1 What differs between the two engines

| | MuJoCo (training) | Drake ("real world") |
|---|---|---|
| Contact | soft contacts | stiff hydroelastic contact (compliant box, rigid table and fingers) |
| Box behaviour when pushed at friction ≈ 1 | slides | **tips over** (a cube pushed near mid-height is at the tipping limit) |
| Friction of a pair (a, b) | max(a, b) | 2ab / (a + b) |
| Control | mocap weld drives the hand | inverse kinematics + joint PD controller, tuned to match the weld in free space |
| Gripper height at reset | 0.4136 m | 0.4205 m (floored 2 mm above the table) |

None of these is in Peng's randomized set, so `peng_all` cannot cover them.

### 6.2 Results (success, 200 episodes per domain, seed 0 for every model)

| Drake domain | FF no-rand (1M) | `lstm_rand_long` (`peng_all`) | **`lstm_contact`** (`peng_contact`) | `lstm_contact_delay` |
|---|---|---|---|---|
| drake_nominal | 0.850 | 0.865 | **0.940** | 0.710 |
| drake_A | 0.995 | 1.000 | 0.970 | 0.860 |
| drake_B (friction 0.15) | 0.665 | 0.700 | **0.960** | 0.810 |
| drake_C (friction 0.08, 1-step delay) | 0.320 | 0.360 | **0.825** | 0.760 |
| drake_D (friction 3) | 0.425 | 0.255 | 0.390 | 0.340 |
| drake_E (80 ms delay) | 0.430 | 0.315 | **0.795** | 0.790 |
| **Average** | 0.61 | 0.58 | **0.81** | 0.71 |

`lstm_contact` is `lstm_rand_long` (same architecture and budget: 4M steps, 10 updates per collect) trained on
`peng_contact`:
- `peng_all` plus contact hardness, friction cone and finger friction;
- with `friction_on_table: true`.

`lstm_contact_delay` additionally randomizes an action delay of 0-2 steps.

### 6.3 What it shows

1. **Peng's randomization alone does not transfer to Drake.** In MuJoCo, `lstm_rand_long` closes the `real_D` gap
   (0.92 vs 0.30 for FF no-rand). In Drake, it does no better than FF no-rand (0.58 vs 0.61 on average), and worse on
   drake_D. The Drake gap is a different contact model, not a parameter shift inside `peng_all`.
2. **Making the training cover what Drake changes closes most of the gap** (0.58 → 0.81 on average). The changes
   are friction that really acts below 1, harder contacts, the friction cone and finger friction. This is the
   system-identification → extended-randomization loop, and it confirms Peng's point: randomization helps for the
   effects it covers.
3. **Attribution within that package is partial.** Two changes were made together:
   - The friction fix matters on the slippery targets (drake_A/B/C/E, friction ≤ 0.5). There, `lstm_rand_long` had
     never seen low friction.
   - The clean evidence for the contact parameters is **drake_nominal** (friction 1, unaffected by the friction
     fix): 0.865 → 0.94.
   - The behaviour also changes. The new policy still tips the box in ~95% of drake_nominal episodes, but it
     learned to push a tipped box to the goal, because hard contacts now make the box tip in MuJoCo too.
4. **drake_D (friction 3) is still unsolved** (0.39). The tipped box gets stuck under the fingers. One remaining
   mismatch: in Drake, the finger-box friction follows the puck friction (2ab/(a+b): ≈ 1.5 at puck friction 3, ≈ 0.26
   at 0.15). In MuJoCo it stays at max(puck, finger), and `finger_friction` only *raises* it.
5. **More randomization is not free at our budget.** Adding action delay (`lstm_contact_delay`) helps only on the
   delayed targets and loses elsewhere. With 4M steps, the larger domain is harder to learn (training success ≈ 0.46
   vs ≈ 0.62).

### 6.4 Comparison with Peng, and what to state

- **Peng's ranges were apparently enough for his real robot** (LSTM 0.89). Our Drake gap was not covered until we
  added effects outside Peng's set. A second engine is in that sense a harsher test of "which effects are
  randomized" than his robot was.
- **Drake is no longer a blind test after this loop.** The contact parameters were chosen by looking at how policies
  fail in Drake. That is legitimate system identification, close to how Peng compared simulated and real
  trajectories (his Fig. 5). But numbers after the loop measure *calibrated* transfer. Zero-shot transfer is the
  `lstm_rand_long` column.
- **The two Drake models compared here are one seed each.** A second seed of `lstm_contact` is the first
  confirmation to run.

## 7. Open questions and planned runs

| Question | Run | Status |
|---|---|---|
| Are the stabilizers needed? | `lstm_rand_plain_long`, `lstm_rand_plain_plus_norm_long` (4M, 10 upd/collect) | **done: yes**, both stay at chance (section 3) |
| Which stabilizer is essential? | leave-one-out from `lstm_rand_long` at 4M (no_td3, no_randeps, no_clipl2, no_gradclip) | not planned (we keep all of them) |
| Is the LSTM result robust? | `lstm_rand_long` seed 1 (and 2) | next session |
| Table II at a shared budget | `ff_norand`, `ff_rand`, `ff_hist_rand` at 4M / 10 | to do |
| Do bigger batches converge faster per hour? | `lstm_rand_long` with `batch_episodes: 128`, `updates_per_collect: 3` | proposed |
| How fast is training when simulation-bound? | throughput benchmark at 2 and 4 updates/collect | proposed (~15 min) |
| Does more data with less reuse help? | 10M steps, 4 updates/collect (reuse 32x) | after the benchmark |
| Table III (which randomization matters) | `ablation_*` at 4M / 10 | after the above |
| Second physics engine | evaluate all policies on `drake_*` | done for `lstm_rand_long`, `lstm_contact(_delay)` and FF no-rand (section 6); Table II models still to do |
| Is the contact result robust? | `lstm_contact` seed 1 | to do |
| Which part of the contact package matters? | `lstm_rand_long` + `friction_on_table` only, on Drake | optional (only needed for an ablation claim) |
| drake_D (friction 3) | MuJoCo finger-box friction following Drake's 2ab/(a+b) rule, or `finger_friction` < 1 | idea |

## 8. Points to state in the final report

1. Cartesian mocap control, 50-step episodes, 5 cm threshold, 23 randomized values, a simulated "real world".
2. **25x fewer samples than Peng, compensated by ~80x data reuse.** At higher reuse (320x), Peng's recurrent
   critic does not learn. This is a finding, not just a deviation.
3. **Our compute limits** (section 4.5): 12 h Kaggle sessions without true resume, 4 CPU cores for simulation, a
   weekly GPU quota, and a laptop that overheats. They are why we stay at 4M samples. Learning-speed conclusions
   may not transfer to Peng's data-rich regime.
4. **The stabilizers are on for every reported number.** Without them (Peng's plain RDPG, with or without
   normalization), the agent does not learn at our budget (section 3, 1 seed each).
5. MuJoCo's max friction rule makes puck friction < 1 inactive unless `friction_on_table` is on (it is off in every
   run before `lstm_contact`). `real_D` difficulty in MuJoCo comes from table height x friction (see CLAUDE.md,
   Drake section).
6. **Second-engine transfer** (section 6): Peng's randomization does not cover the MuJoCo → Drake gap (0.58 average).
   Randomizing the contact effects that differ brings it to 0.81, at the cost of Drake no longer being a blind test.
   drake_D stays unsolved.
