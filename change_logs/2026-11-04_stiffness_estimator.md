# Change log: version C step 3, a stiffness estimator for policy B

- **Date:** 2026-11-04
- **Base:** the working tree after `2026-11-03_estimator_sensitivity` (both repos still uncommitted)
- **Patch file:** `change_logs/2026-11-04_stiffness_estimator.patch` (2 new files, 3 changed files). Nothing in
  `../sofa_env` changed.
- **Status:** uncommitted working-tree change. All runs finished; the C1 sweep ended with exit code 0.

## Goal

Version C replaces the true `log_young_modulus` input of policy B with an estimate from the gallbladder tracking
points. Steps 1 and 2 showed that the estimate is accurate from LIFT on (step 1), and that B last tolerates errors of
×2 (step 2). This step:
1. records rollouts of B last, so the estimator is trained on B's own movements as well;
2. trains the estimator: tracking points and phase over the last 30 steps in, mean and std of log(E) out;
3. runs B last with the estimate as its input (C1) on the step 2 grid.

## Files changed

### `movement_primitive_diffusion/utils/stiffness_estimator.py` (new)
- `StiffnessEstimator`: loads the `.npz` written by the training script and runs the MLP in numpy, so it works
  inside the env processes without torch.
- Keeps the history of the last K steps. The window is padded with its first step at the start of an episode, as in
  training.
- Optional tracking noise: Gaussian noise of a given std is added to every tracking point coordinate, once per step.
- `estimate()` returns the mean and std of log(E).

### `scripts/train_stiffness_estimator.py` (new)
- Reuses data loading, windows and error statistics from `scripts/stiffness_estimator_feasibility.py`.
- Splits episodes 70/15/15 **within each rollout directory**, so every source is in every split.
- **Input:** tracking points `gallbladder_state` (30 values) and phase, K = 30 steps.
- **Model:** MLP 2×256 ReLU with two outputs, mean and log variance. Trained with the Gaussian negative log
  likelihood; the epoch with the best val likelihood is kept.
- **Tracking noise σ = 2** (sim units), drawn anew for every training batch. Val and test windows get noise drawn
  once per step, as in the env. Input scaling includes the noise variance.
- Saves `estimator.npz`, then evaluates **the saved numpy model** (the env's code path) on the test episodes and
  checks it against torch.
- **Outputs:**
  - `results.csv`: error and calibration per source and evaluation point;
  - `error_vs_step.png`: median error and median predicted std around the first LIFT and first TOUCH step.

### `movement_primitive_diffusion/workspaces/grasp_lift_touch/compat_layer.py`
- New arguments:
  - `young_modulus_estimator_path: Optional[str] = None`: if set, the policy observes the estimated E instead of the
    true E;
  - `young_modulus_estimator_noise: float = 0.0`: the tracking noise the estimator sees. The policy still observes
    the clean tracking points.
- The estimator is fed in `update_observation_buffer` and reset in `reset()`.
- The `observed_young_modulus` property gives this order:
  1. a fixed `observed_young_modulus_value` until the reveal phase (step 2);
  2. then the estimate, if an estimator is set;
  3. otherwise the true E × scale.

  So "fixed prior during GRASP, then the estimate" needs no new code.
- Raises a `ValueError` if the estimator needs features other than `gallbladder_state` and `phase`.
- `info["observed_young_modulus"]` after every step. The recorder also stores it as `observed_young_modulus.npz`.

### `movement_primitive_diffusion/workspaces/grasp_lift_touch/grasp_lift_touch_vector_workspace.py`
- New per-step array `observed_young_moduli`, filled from `info["observed_young_modulus"]`.
- `episode_metrics` gains:
  - per step: `phases` and `observed_young_moduli`;
  - per episode: `observed_young_modulus_at_first_lift` and `observed_young_modulus_at_first_touch`.
- New helper `value_at_step`.

### `scripts/stiffness_sweep.py`
- Also writes `phases.npz` and `observed_young_moduli.npz`, in the same layout as `gallbladder_strains.npz`.

## Verification
- **numpy vs torch:** the saved model matches the torch model to within 3e-6 in log(E).
- **End-to-end env test:** a sweep of 3 episodes at E = 6000 with a test estimator (trained on the baseline rollouts
  only), noise σ = 2:
  - observed E during GRASP: 1250–1850, a prior near the middle of the training range;
  - at the first TOUCH step: 5345, 5716 and 5871;
  - the new `phases.npz`, `observed_young_moduli.npz` and episode columns are written.
- The patch reverse-applies cleanly (`git apply --reverse --check`).

## Runs

All runs with the SOFA env vars from `2026-10-17_sofa_env_in_mpd.md` set.

**1. B-last rollouts**, 2026-11-04 08:00–10:00. The first attempt started 06:13 and was killed at 06:18, when the
Claude Code session ended. Its 15 rollouts are in `data/grasp_lift_touch_rollouts/B_last_wide_150_15000_seed101_partial_killed`
and are not used; delete it by hand.
```bash
python scripts/collect_rollouts.py \
  config=outputs/2026-10-31_train_B_train_prodmp_transformer_mixed_E_input/.hydra/config.yaml \
  weights=wandb/offline-run-20261031_071013-tdrvm7wh/files/model_last_epoch.pth \
  trajectory_dir=data/grasp_lift_touch_rollouts/B_last_wide_150_15000_seed101 \
  "young_modulus_range=[150,15000]" num_rounds=20 num_parallel_envs=15 episodes_per_env=2 seed=101 \
  hydra.run.dir=outputs/2026-11-04_collect_B_last_wide
```
600 episodes, E log-uniform in 150–15000, 85.5% successful. B last observed the true E. Workspace seeds are
101001–101020, so none of these episodes is an evaluation episode.

**2. Estimator training**, about 5 min on the GPU:
```bash
python scripts/train_stiffness_estimator.py \
  --rollout-dirs data/grasp_lift_touch_rollouts/wide_150_15000_seed100 data/grasp_lift_touch_rollouts/B_last_wide_150_15000_seed101 \
  --out-dir outputs/2026-11-04_stiffness_estimator
```
The console output is in `outputs/2026-11-04_stiffness_estimator.log`.

**3. Version C1 sweep:** B last with the estimate as input, tracking noise σ = 2. It uses the step 2 grid: E = 100,
375, 1500, 6000 and 10000, seeds 1 and 2, 50 episodes each.
```bash
P=+to_change.workspace_config.env_config
python scripts/stiffness_sweep.py config=outputs/2026-10-31_train_B_train_prodmp_transformer_mixed_E_input/.hydra/config.yaml \
  weights=wandb/offline-run-20261031_071013-tdrvm7wh/files/model_last_epoch.pth \
  "young_moduli=[100,375,1500,6000,10000]" "seeds=[1,2]" hydra.run.dir=outputs/2026-11-04_sweep_C1_estimator_noise2 \
  $P.young_modulus_estimator_path=$PWD/outputs/2026-11-04_stiffness_estimator/estimator.npz $P.young_modulus_estimator_noise=2.0
```
The estimator path must be absolute, because hydra changes the working directory.

## Results

### Estimator (180 test episodes, 90 per source, tracking noise σ = 2)

| evaluation point | median error factor | 90th percentile | within ×1.5 | median predicted std (factor) | within 1 / 2 std |
|---|---|---|---|---|---|
| reset | 3.77 | 10.7 | 12% | 3.27 | 43% / 83% |
| GRASP steps | 3.31 | 8.2 | 16% | 3.66 | 54% / 98% |
| first LIFT | 2.10 | 5.7 | 28% | 2.79 | 62% / 97% |
| LIFT steps | 1.37 | 3.3 | 59% | 1.67 | 64% / 95% |
| **first TOUCH** | **1.10** | **1.34** | **98%** | 1.18 | 65% / 94% |
| TOUCH steps | 1.05 | 1.18 | 99% | 1.07 | 66% / 94% |

- **Accurate from mid-LIFT on.** At the first TOUCH step the error is ×1.10, the same for baseline and B-last
  rollouts (×1.099 and ×1.102). Step 1 reached ×1.22 at the same noise; the gain comes from drawing new noise per
  batch.
- **Calibrated.** About 65% of errors lie within 1 predicted std and 94–98% within 2 std; a Gaussian gives 68% and
  95%. The predicted std falls in step with the error (`error_vs_step.png`). During GRASP it is large (×3.7), so the
  model knows when it knows nothing. Only at reset is it overconfident (83% within 2 std).
- **The error starts to fall about 25 steps before the first LIFT step.** The gripper already pulls on the tissue
  before the phase switches to LIFT. It drops below ×1.5 about 25–30 steps after the first LIFT step, and about 25
  steps before the first TOUCH step.
- **During GRASP the estimate is a prior near the geometric mean of the training labels** (1824; the episodes are
  log-uniform in 150–15000). The env test saw 1250–1850. This is close to the 1500 of the "reveal at LIFT" condition
  of step 2.

### Version C1 sweep (100 episodes per cell)

Plots are in `outputs/2026-11-04_sweep_C1_plots/`:
- `comparison.png` and `comparison.csv`: C1 against the step 2 references;
- `estimate_vs_step.png`: what the policy observed, vs steps from the first LIFT step.

Success / safe success / over the strain cap, in % of episodes:

| E | true E | fixed 1500 | reveal at LIFT | **C1 estimator** |
|---|---|---|---|---|
| 100 | 86 / 51 / 41 | 90 / 47 / 49 | 88 / 46 / 49 | 83 / 40 / 50 |
| 375 | 86 / 75 / 15 | 91 / 72 / 24 | 86 / 66 / 24 | 83 / 62 / 27 |
| 1500 | 93 / 89 / 6 | 94 / 91 / 4 | 93 / 90 / 5 | 93 / 88 / 5 |
| 6000 | 78 / 78 / 0 | 63 / 63 / 0 | 82 / 82 / 0 | 85 / 85 / 0 |
| 10000 | 71 / 71 / 0 | 65 / 65 / 0 | 76 / 76 / 0 | 74 / 74 / 0 |
| **mean** | 82.8 / 72.8 / 12.4 | 80.6 / 67.6 / 15.4 | 85.0 / 72.0 / 15.6 | 83.6 / 69.8 / 16.4 |

Pooled Fisher tests against true E:

| condition | success, all E (of 500) | safe success, all E (of 500) | success, E = 6000 + 10000 (of 200) | over the cap, E = 100 + 375 (of 200) |
|---|---|---|---|---|
| true E | 414 | 364 | 149 | 56 |
| reveal at LIFT | 425 (p = 0.39) | 360 (p = 0.83) | 158 (p = 0.34) | 73 (p = 0.09) |
| C1 estimator | 418 (p = 0.80) | 349 (p = 0.33) | 159 (p = 0.29) | **77 (p = 0.03)** |

The relative stress estimate (E × median peak p99 strain vs true E) stays within −1.4% to +2.5%.

**The estimate in the loop** (`observed_young_modulus_at_first_*` in `episodes.csv`):

| true E | estimate at first TOUCH (median) | median error factor, first LIFT | median error factor, first TOUCH | first TOUCH within ×1.5 |
|---|---|---|---|---|
| 100 | 118 | 7.83 | 1.20 | 88% |
| 375 | 366 | 2.35 | 1.19 | 92% |
| 1500 | 1502 | 1.37 | 1.09 | 99% |
| 6000 | 5862 | 2.07 | 1.04 | 100% |
| 10000 | 9948 | 2.64 | 1.05 | 100% |

All E: ×1.09 median and 96% within ×1.5 at the first TOUCH step. This matches the offline test (×1.10, 98%), so B
reacting to the estimate does not throw the estimator off.

Findings:
- **C1 behaves like "reveal at LIFT" (step 2), as intended.**
  - **Stiff tissue:** C1 recovers the stiffness information completely. It gets 159 of 200 successes at
    E = 6000 and 10000, against 149 with the true E and 128 with no information.
  - **Overall:** success is the same as with the true E (418 vs 414 of 500), and safe success is within noise
    (349 vs 364, p = 0.33).
- **Soft tissue costs a few points.** Over-cap at E = 100 and 375 is 77 of 200 against 56 with the true E
  (p = 0.03). Reveal at LIFT (73) and fixed 1500 (73) show the same, so the estimator is not the cause; the prior
  during GRASP is.
- **Why soft tissue suffers** (`estimate_vs_step.png`):
  - During GRASP the estimate is about 1700 for every E.
  - It splits about 20 steps before the first LIFT step.
  - Stiff E converges by about 25 steps after it. Soft E converges more slowly: at E = 375 it reaches the true value
    about 50 steps after the first LIFT step, and at E = 100 it is still ×3.5 too high 20 steps after (346).
  - So in early LIFT, B treats soft tissue as stiffer than it is.
  - Peak strain comes later, about 30 steps after the first TOUCH step, in the same place in every condition. The
    median max strain at that step is the same in all conditions, so the difference is in the tails.
  - The sweep saves the per-step max strain only, not the p99 strain behind the cap. So this is a likely
    explanation, not a proven one.
- **E = 100 is below the training range (150).** The estimate there settles at about 160 (×1.6), the edge of what it
  has seen.

### C1 vs the original policy (baseline)

The baseline is the original checkpoint without stiffness input (`outputs/2026-10-17/14-50-35`, epoch 2700). Its
episodes come from `2026-10-30_touch_diagnostics_sweep` (375–6000) and `2026-11-01_sweep_baseline_new_E` (100, 10000).
They are filtered to seeds 1 and 2 and the C1 grid, and copied to `outputs/2026-11-04_baseline_reference/episodes.csv`.
These are the same seeds and episode count as C1. Plot: `outputs/2026-11-04_C1_vs_baseline_plots/comparison.png`.

Success / safe success / over the strain cap, in % of episodes (B last with the true E for reference):

| E | baseline | B last, true E | C1 estimator |
|---|---|---|---|
| 100 | 92 / 56 / 40 | 86 / 51 / 41 | 83 / 40 / 50 |
| 375 | 87 / 70 / 21 | 86 / 75 / 15 | 83 / 62 / 27 |
| 1500 | 92 / 88 / 5 | 93 / 89 / 6 | 93 / 88 / 5 |
| 6000 | 47 / 47 / 0 | 78 / 78 / 0 | **85 / 85 / 0** |
| 10000 | 42 / 42 / 0 | 71 / 71 / 0 | **74 / 74 / 0** |
| **mean** | 72.0 / 60.6 / 13.2 | 82.8 / 72.8 / 12.4 | **83.6 / 69.8 / 16.4** |

Pooled Fisher tests, C1 vs baseline:

| E | success | safe success | over the cap |
|---|---|---|---|
| all (of 500) | **418 vs 360 (p < 0.001)** | **349 vs 303 (p = 0.003)** | 82 vs 66 (p = 0.18) |
| 6000 + 10000 (of 200) | **159 vs 89 (p < 0.001)** | **159 vs 89 (p < 0.001)** | 0 vs 0 |
| 100 + 375 (of 200) | 166 vs 179 (p = 0.08) | **102 vs 126 (p = 0.02)** | 77 vs 61 (p = 0.11) |
| 1500 (of 100) | 93 vs 92 | 88 vs 88 | 5 vs 5 |

- **C1 clearly beats the baseline overall.** It gets +58 successes and +46 safe successes out of 500. The whole gain
  is on stiff tissue: at E = 6000 it reaches 85% against 47%, and at E = 10000 74% against 42%.
- **At the default E = 1500 nothing changes.**
- **On soft tissue C1 is worse than the baseline.** Safe success at E = 100 + 375 drops from 126 to 102 of 200
  (p = 0.02). This is mostly more episodes over the cap (77 vs 61, p = 0.11), plus a few fewer successes (166 vs
  179, p = 0.08). B last with the true E is level with the baseline there (126 safe successes, 56 over the cap), so
  this is the GRASP-prior cost found above.
- **The stress estimate (E × median peak p99 strain) is within −1.7% to +2.7% of the baseline at every E.** So C1
  does not handle tissue more roughly in the typical episode. The soft-E difference is in the tail.
- **C1 reaches the first TOUCH step 1–3 steps sooner** than the baseline (median).
- **E = 100 per episode** (`E100_force_per_episode.png`, `E100_strain_per_episode.png` in
  `outputs/2026-11-04_C1_vs_baseline_plots/`; paired by episode index, Wilcoxon signed-rank test):
  - **Force:** C1 is not higher. Median peak force is 23.5 vs 25.2 (p = 0.28) and median mean force 4.8 vs 5.4
    (p = 0.26). C1 has the higher peak force in 42 of 100 pairs.
  - **p99 strain (the safety metric):** C1 is slightly higher. The median is 2.32 vs 2.26, C1 is higher in 61 of
    100 pairs (p = 0.03), and 50 vs 40 episodes are over the cap. The far tail is similar: 25 vs 20 episodes are
    above 2.5, and 5 vs 5 above 3.
  - **Rare extreme max strain:** 3 C1 episodes have a peak max edge strain above 40 (43, 85, 87), against 1 baseline
    episode (47). These are single edges and do not show up in the p99.
  - **Force does not track strain** (Spearman −0.13 to 0.08), as found earlier. So force cannot be used to judge
    roughness here.

## Limitations
- **Tracking noise is a guess.** σ = 2 is white and independent per coordinate and step, with no bias and no
  occlusion.
- **The policy still sees clean tracking points.** Only the estimator's input is noisy.
- **No feedback in training.** The estimator was trained on episodes where B observed the true E. Under C, B observes
  the estimate, which changes its movement and so the estimator's input. The C1 sweep measures this as a whole.

## Next steps (not done)
- **C2, a softer GRASP prior.** For example 375 until LIFT, then the estimate. This needs no code: combine
  `observed_young_modulus_value=375.0 observed_young_modulus_reveal_phase=1` with the estimator arguments. Risk:
  step 2 showed that stiff tissue needs the stiffness information early. So this may move the cost from soft E to
  stiff E.
- **C2', use the predicted std.** Observe exp(mean − k·std) during LIFT, i.e. lean soft while unsure. This needs a
  small code change.
- **Retrain B with more high-E data, or with a shifted E input.** Step 2 showed that B last under-reacts at stiff E,
  and C1 inherits that.
- **Real tracking noise.** σ = 2 is a guess.

## How to revert

The patches are stacked. Revert this one **before** `2026-11-03_estimator_sensitivity.patch`:
```bash
git apply --reverse --check change_logs/2026-11-04_stiffness_estimator.patch
git apply --reverse change_logs/2026-11-04_stiffness_estimator.patch
```
This does not touch the rollouts in `data/grasp_lift_touch_rollouts/B_last_wide_150_15000_seed101*`, the estimator in
`outputs/2026-11-04_stiffness_estimator*` or the sweep outputs. Delete those by hand if no longer needed.
