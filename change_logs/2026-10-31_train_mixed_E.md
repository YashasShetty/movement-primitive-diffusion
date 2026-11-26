# Change log: training on demos plus rollouts over a wide stiffness range (versions A and B)

- **Date:** 2026-10-31
- **Base:** the working tree after `2026-10-30_rollout_recorder` (both repos still uncommitted)
- **Patch file:** `change_logs/2026-10-31_train_mixed_E.patch` (this repo only, on top of the 2026-10-30 change).
  Nothing in `../sofa_env` changed.
- **Status:** uncommitted working-tree changes. Training and the held-out sweep are done (see "Results").

## Goal

Step 2 of the stiffness conditioning plan. Retrain the MPD transformer on the original 100 demos (all at the default
gallbladder E = 1500) plus the successful, low-strain rollouts collected at E = 150–15000
(`2026-10-30_rollout_recorder.md`). Two versions are compared:
- **A**: same inputs as the original policy. Stiffness affects it only through the data.
- **B**: the policy also observes log(E), the true stiffness from the simulator.

The original checkpoint (`outputs/2026-10-17/14-50-35`, best at epoch 2700) is the baseline. Version C (estimated
E) comes later and needs B as a reference.

## Files changed

### 1. `scripts/build_conditioned_dataset.py` (new)
Builds one training directory from the demos and any number of rollout directories:
- One folder per trajectory, with names `demo_trajectory_XX` and `<rollout dir>_rollout_XXXXX`. Its `.npz` and
  `metadata.json` files are **symlinks** to the sources, so nothing is copied and the sources stay unchanged.
- Every folder also gets a new `log_young_modulus.npz` of shape `(T, 1)`. For demos it holds log(1500), the scene
  default (`--demo-young-modulus`). For rollouts it is computed from their `young_modulus.npz`, and the script
  checks that this matches `metadata.json`.
- Rollouts are kept only if they were **successful and their peak p99 strain is ≤ `--strain-cap`** (default 2.32).
- `sources.csv` lists every kept trajectory with its source, E, number of steps and peak strain.
- The script refuses to write to an existing directory.

### 2. `movement_primitive_diffusion/workspaces/grasp_lift_touch/compat_layer.py`
- The observation buffer also holds `log_young_modulus`: log of the env's `gallbladder_young_modulus`, or 1500 if
  not set.
- It is normalized in `get_observation_dict` like the other scalar keys, but only if it is in `normalize_keys`.
- Policies that don't use the key ignore it, because the encoder only reads its configured keys.

### 3. `scripts/stiffness_sweep.py`
Sets `env_config.young_modulus_per_env = None` after loading the run config. The new training configs evaluate one E
per env (point 4), and without this the sweep's E would be silently overridden. This makes no difference for the
original run, which has no such field.

### 4. `conf/experiments/grasp_lift_touch/train_prodmp_transformer_mixed_E.yaml` (new, version A)
Based on `train_prodmp_transformer`:
- `trajectory_dir: grasp_lift_touch_demos_rollouts_v1`.
- `seed: 0`. The original config had no global seed, so its train/val split was random. With the seed, A and B get
  the same split.
- `epochs: 600`. The dataset has 5.1× the steps of the demos, giving 498 batches per epoch instead of about 92. So
  600 epochs is about 299k gradient steps, against about 276k for the original 3000 epochs.
- `eval_in_env_after_epochs: 50`, `num_trajectories_in_env: 105`.
- `workspace_config.env_config.young_modulus_per_env: np.geomspace(150, 15000, 15)`. The 15 eval envs each run at
  one of these stiffness values, 7 episodes each. **The best checkpoint is therefore picked by success over the whole
  range**; the original run picked it at E = 1500 only.

### 5. `conf/experiments/grasp_lift_touch/train_prodmp_transformer_mixed_E_input.yaml` (new, version B)
Based on version A:
- Adds `log_young_modulus` to `dataset_config.keys` and `normalize_keys`. It is min-max scaled to [-1, 1] over the
  training data, i.e. log(150)…log(15000), the same as the other normalized keys.
- Adds a seventh `PassThrough` entry to the encoder's `network_configs`.
- Hydra replaces lists rather than appending to them, so both lists are restated in full.

### 6. `scripts/plot_model_comparison.py` (new, added after training)
Compares several policies from the `episodes.csv` files of their stiffness sweeps:
- Each model is given as `--model NAME=DIR[,DIR...]`.
- It writes one figure with three panels against E: success, safe success (success and peak p99 strain ≤ cap) and
  episodes over the cap. The training E range is shaded.
- It also writes `comparison.csv` with the numbers per E and model, plus the median peak strain.
- Colours are the first four categorical slots of a fixed palette. Each model also has its own marker and line
  style.
- `--metrics COL [COL ...]` (added 2026-11-03) also writes `metrics.png` and `metrics.csv`:
  - one panel per `episodes.csv` column, showing the median per E and per model, with whiskers at the 25th and 75th
    percentiles;
  - the models are spread slightly along x, so the whiskers don't overlap;
  - the strain panel shows the cap as a dashed line.

## Data

```bash
python scripts/build_conditioned_dataset.py --demo-dir data/grasp_lift_touch \
  --rollout-dirs data/grasp_lift_touch_rollouts/wide_150_15000_seed100 \
  --out-dir data/grasp_lift_touch_demos_rollouts_v1
```
- Output: 100 demos plus 414 rollouts kept, 186 rejected (146 failed and 40 over the strain cap), 148,133 steps
  (demos: 29,282).
- Per-E counts are in `2026-10-30_rollout_recorder.md`.
- The demos are about 20% of the steps.
- The directory takes 44 MB of real files (the new `log_young_modulus.npz` files and the folders); the rest are
  symlinks. `data/` is git-ignored.

## Verification
- **Version B smoke test**, exit code 0: 2 epochs, evaluation with 15 episodes (one per E).
  - Train, validation and evaluation all ran with `log_young_modulus` as an input.
  - Training took 498 batches per epoch at about 10 it/s, so about 55 s per epoch including validation.
  - One evaluation round of 15 episodes took about 3 min.
  - Success was 0 after 2 epochs, as expected.
- **Version A smoke test**, exit code 0: 1 epoch, the same evaluation.
  - Peak RAM in use was 10.2 GB of 15.8 GB while the 15 SOFA envs ran; about 5.8 GB was in use before the run.
  - So A and B run **one after the other**: two runs at the same time would come close to running out of memory.
- The patch reverse-applies cleanly (`git apply --reverse --check`).
- The smoke tests left two offline wandb runs, `wandb/offline-run-20261031_065857-cy1jr9tv` and the A smoke run right
  after it. Delete them if not needed.

## Runs

Started on 2026-10-31 at 07:10, B first and then A, with the SOFA env vars from
`2026-10-17_sofa_env_in_mpd.md`. Log files are in the scratchpad (`train_B.log`, `train_A.log`).
```bash
python scripts/train.py --config-name dummy +experiments/grasp_lift_touch=train_prodmp_transformer_mixed_E_input \
  wandb.entity=dummy wandb.project=dummy wandb.mode=offline \
  hydra.run.dir=outputs/2026-10-31_train_B_train_prodmp_transformer_mixed_E_input
python scripts/train.py --config-name dummy +experiments/grasp_lift_touch=train_prodmp_transformer_mixed_E \
  wandb.entity=dummy wandb.project=dummy wandb.mode=offline \
  hydra.run.dir=outputs/2026-10-31_train_A_train_prodmp_transformer_mixed_E
```
- Expected time per run: about 9 h of training plus 12 evaluations of about 20 min, so about 13 h. About 26 h for
  both.
- The checkpoints (`best_model.pth`, `model_last_epoch.pth`) go to the run's `wandb/offline-run-*/files/` directory.

**Training results.** Both runs exited with code 0:

| run | wandb dir | time | best checkpoint |
|---|---|---|---|
| B | `wandb/offline-run-20261031_071013-tdrvm7wh` | 2026-10-31 07:10–20:35, 13.4 h | epoch 50, 95.2% |
| A | `wandb/offline-run-20261031_203546-x0bi9j89` | 2026-10-31 20:35 to 2026-11-01 08:52, 12.3 h | epoch 500, 87.6% |

Success during training (105 episodes, 7 at each of the 15 E values from 150 to 15000, workspace seed 42; about ±3.5
points standard error per value):

| epoch | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | **95.2** | 90.5 | 87.6 | 86.7 | 84.8 | 80.0 | 90.5 | 82.9 | 85.7 | 87.6 | 81.9 | 86.7 |
| A | 77.1 | 78.1 | 83.8 | 85.7 | 80.0 | 83.8 | 83.8 | 79.0 | 81.0 | **87.6** | 86.7 | 82.4 |

- B is higher than A at 8 of the 11 evaluations, and 4.3 points higher on average.
- B peaks at the first evaluation (epoch 50, about 25k gradient steps) and then drifts down to 80–90%. A improves
  slowly.
- Because of B's early peak, which may be partly luck on 105 episodes, the held-out sweep also evaluates B's last
  checkpoint (epoch 600).

## Held-out sweep

Started on 2026-11-01 at 08:53. The runs go one after the other: B best, A best, the baseline at the new E values
only, then B last. The log files are in the scratchpad (`sweep_<name>.log`).
```bash
python scripts/stiffness_sweep.py config=<run>/.hydra/config.yaml weights=<wandb dir>/files/<checkpoint>.pth \
  "young_moduli=[100,375,750,1500,3000,6000,10000,20000]" hydra.run.dir=outputs/2026-11-01_sweep_<name>
```
- Seeds 1/2/3, 50 episodes each, so 150 per E.
- For 375–6000 the baseline reuses `outputs/2026-10-30_touch_diagnostics_sweep` (same seeds and episodes). Only
  E = 100, 10000 and 20000 are new for it.

All four exited with code 0, between 2026-11-01 08:53 and 2026-11-02 00:22: B best 4.0 h, A best 4.8 h, baseline
(3 E) 2.0 h, B last 4.7 h.

Plot and table:
```bash
python scripts/plot_model_comparison.py \
  --model baseline=outputs/2026-10-30_touch_diagnostics_sweep,outputs/2026-11-01_sweep_baseline_new_E \
  --model A_best=outputs/2026-11-01_sweep_A_best --model B_best=outputs/2026-11-01_sweep_B_best \
  --model B_last=outputs/2026-11-01_sweep_B_last --training-range 150 15000 \
  --out-dir outputs/2026-11-01_model_comparison
```
This writes `comparison.png` and `comparison.csv`.

### Results (150 episodes per cell; seed-to-seed std of success mostly 1–7 points)

Success, % (E = 100 and 20000 are outside the training range):

| E | baseline | A best (ep. 500) | B best (ep. 50) | B last (ep. 600) |
|---|---|---|---|---|
| 100 | 88.7 | 86.7 | **96.0** | 86.0 |
| 375 | 83.3 | 83.3 | **99.3** | 86.7 |
| 750 | 92.7 | 93.3 | **98.0** | 90.7 |
| 1500 | 94.0 | 94.7 | **98.7** | 91.3 |
| 3000 | 79.3 | **94.0** | 92.0 | 86.0 |
| 6000 | 50.0 | 70.7 | **91.3** | 80.0 |
| 10000 | 40.7 | 55.3 | **90.0** | 74.0 |
| 20000 | 46.0 | 62.7 | **80.0** | 79.3 |
| mean | 71.8 | 80.1 | **93.2** | 84.2 |

Safe success, % (successful **and** peak p99 strain ≤ 2.32):

| E | baseline | A best | B best | B last |
|---|---|---|---|---|
| 100 | **56.7** | 46.7 | 8.0 | 49.3 |
| 375 | 64.7 | 61.3 | 60.7 | **72.7** |
| 750 | 79.3 | 77.3 | 66.7 | **80.7** |
| 1500 | **90.0** | 86.0 | 81.3 | 87.3 |
| 3000 | 79.3 | **93.3** | 92.0 | 86.0 |
| 6000 | 50.0 | 70.7 | **91.3** | 80.0 |
| 10000 | 40.7 | 55.3 | **90.0** | 74.0 |
| 20000 | 46.0 | 62.7 | **80.0** | 79.3 |
| mean | 63.3 | 69.2 | 71.2 | **76.2** |

Episodes over the strain cap, %:

| E | baseline | A best | B best | B last |
|---|---|---|---|---|
| 100 | 38.7 | 44.7 | 91.3 | 42.0 |
| 375 | 24.0 | 28.7 | 38.7 | 17.3 |
| 750 | 15.3 | 16.7 | 32.7 | 12.0 |
| 1500 | 4.7 | 9.3 | 18.0 | 6.7 |
| ≥ 3000 | 0–0 | 0–1.3 | 0–1.3 | 0 |
| mean | 10.3 | 12.6 | 22.8 | **9.8** |

Findings:
- **Data alone (A) helps at high stiffness.** Success at E ≥ 3000 goes up 15–21 points over the baseline (e.g. 6000:
  50 → 71, 10000: 41 → 55). Below 3000 it is unchanged. Strain is similar to the baseline, slightly higher.
- **Observing E (B) helps much more.** B best reaches 90% at E = 10000 against 41% (baseline) and 55% (A). It still
  gets 80% at E = 20000, outside the training range. All checkpoints score higher than the baseline at E ≥ 3000.
- **B best is fast but rough.** It succeeds after a median of about 255–261 steps, against 272–298 for the others.
  It has the highest strain at every E, and 91% of its episodes at E = 100 exceed the cap. Its checkpoint was picked
  on success only, so it rewarded speed and ignored strain.
- **B last is the best overall on safety.** It has the highest mean safe success (76.2 vs 63.3 baseline) and the
  fewest episodes over the cap (9.8%). It beats the baseline on safe success at every E ≥ 375 except E = 1500
  (87.3 vs 90.0, within noise). Its plain success (84.2%) is lower than B best's.
- **Soft tissue (E ≤ 750) remains the weak point.** Every model exceeds the cap in 12–45% of episodes at E ≤ 375, and
  at E = 100 none does much better than the baseline on safe success. The kept rollouts at low E were already close
  to the cap (median 2.15 at 150–375), so the policies learn behaviour at the edge of the cap.
- Failures still end in TOUCH (90–100% of failures for every model), so the failure mode is the same as before.

### Force vs strain: how rough is B best? (2026-11-03)

Same command as above plus `--metrics peak_tissue_force mean_tissue_force peak_gallbladder_p99_strain`. This writes
`outputs/2026-11-01_model_comparison/metrics.png` and `metrics.csv`.

Medians over E = 100–20000 (median per E in `metrics.csv`):

| | baseline | A best | B best | B last |
|---|---|---|---|---|
| peak tissue force | 19.1–23.7 | 18.3–23.2 | 18.6–20.9 | 19.5–22.9 |
| mean tissue force | 2.8–5.0 | 2.9–4.9 | **3.8–5.3** | 3.0–4.9 |
| peak p99 strain at E = 100 / 1500 / 10000 | 2.25 / 1.81 / 0.98 | 2.30 / 1.78 / 0.95 | **2.50 / 1.92 / 1.05** | 2.27 / 1.77 / 0.97 |

- **Peak force does not show B best as rough.** Its median peak is never the highest of the four, and it is the lowest
  at E = 100, 375 and 6000. The interquartile ranges of all four overlap almost completely.
- **Mean force is higher for B best**, mostly at E ≥ 3000 (e.g. 4.0 vs 2.8–3.0 at E = 10000). Part of this is
  episode length: B best succeeds about 10–45 steps sooner (most at high E), so fewer late, low-force steps dilute its mean. This is
  not confirmed per step.
- **Strain shows it clearly.** B best has the highest median peak strain at every E, and is the only one above the
  cap at E = 100.
- Peak force and peak strain are uncorrelated within each model (Spearman −0.02 to 0.05 over 1200 episodes each).
  That repeats the 2026-10-29 finding: `get_internal_force_magnitude()` (net nodal force) does not measure
  deformation, so it should not be used to judge roughness.

### Stress estimate E × strain (2026-11-03)

`plot_model_comparison.py` adds two derived columns that `--metrics` can plot:
- `peak_stress_estimate` = E × peak p99 strain. This is the linear elastic stress (the scene's Poisson ratio is 0).
  It is drawn on a log y axis, with a dashed line at the first model's median at E = 1500.
- `peak_stress_vs_first_model_pct` = each episode's stress relative to the first model's median stress at the same
  E, in %. Since E is the same within one stiffness, this equals the strain ratio.
- When `peak_stress_vs_first_model_pct` is among the metrics, the script also writes `stress_vs_first_model.png`.
  It shows grouped bars around zero, one group per E, with one bar for each model other than the first. Only the
  model with the highest mean gets value labels.

```bash
python scripts/plot_model_comparison.py <same --model and --training-range as above> \
  --out-dir outputs/2026-11-03_stress_comparison \
  --metrics peak_gallbladder_p99_strain peak_stress_estimate peak_stress_vs_first_model_pct
```

Median peak stress relative to the baseline at the same E, in %:

| E | A best | B best | B last |
|---|---|---|---|
| 100 | +2.2 | **+11.0** | +0.8 |
| 375 | −1.5 | **+8.6** | −1.5 |
| 750 | −1.2 | **+9.5** | +0.2 |
| 1500 | −1.3 | **+6.3** | −2.4 |
| 3000 | +1.9 | **+10.1** | +5.6 |
| 6000 | −0.2 | **+2.9** | −1.1 |
| 10000 | −3.1 | **+7.9** | −0.3 |
| 20000 | −3.3 | **+7.1** | +0.8 |

- **B best loads the tissue 3–11% more than the baseline at every E** (7–11% at 6 of the 8 E values). A best and
  B last stay within about ±3%; the exception is B last at E = 3000 (+5.6%).
- The interquartile ranges are wide (about ±5–12% for the baseline), so the shift is in the typical episode, not a few outliers.
- **In absolute terms, stress grows almost in proportion to E** for every policy: the baseline median goes from 225
  at E = 100 to 2711 at E = 1500 and 14221 at E = 20000. Peak strain only falls from 2.25 to 0.71 over that range.
  So at high E the tissue carries about 5× the stress it did at the training stiffness, even though strain looks
  safe there.
- The stress estimate has no damage threshold in sim units, so it is a relative measure. The strain cap stays the
  safety criterion; at high E it should be read together with the stress.

### Possible next steps (not done)
1. **Pick checkpoints by safe success.** Set `performance_metric` to a success-and-strain-cap rate instead of
   `success_rate`. B best shows that picking on success alone selects aggressive policies.
2. **Collect more data at low E with a tighter filter.** For example, keep rollouts with strain ≤ 2.1 at E < 750, or
   collect again with B last, which strains less, and add the result as round 2.
3. **Version C** (estimated E): B shows that knowing E is worth +4 (B last) to +13 (B best) points of success over A on
   average, and +19 to +35 at E = 10000. That is the upper limit an estimator could recover.

## Choice of held-out stiffness values
- 375–6000 are the values of the earlier sweeps.
- 10000 lies inside the training range, between two of the values used to pick the checkpoint.
- 100 and 20000 are outside the training range and test extrapolation.
- Safety is reported as peak p99 strain, with the 2.32 cap.

## Known limitations
- The demos are all at E = 1500, and the rollouts come from the baseline policy. A and B can only learn the approach
  the baseline already used when it succeeded, with the failures and high-strain successes left out. They are not
  expected to learn new strategies.
- The best checkpoint is picked on 7 episodes per E (105 in total) with workspace seed 42. Its success rate is
  optimistic; the sweep above uses other seeds.
- `log_young_modulus` is the true value from the simulator. A real system would have to estimate it (version C).
- Do not edit `compat_layer.py` while the runs are going: the eval envs import it at every evaluation.

## How to revert

Check first without changing anything:
```bash
git apply --reverse --check change_logs/2026-10-31_train_mixed_E.patch
```
Revert (reverts this change only; the earlier changes stay):
```bash
git apply --reverse change_logs/2026-10-31_train_mixed_E.patch
```
Re-apply after a revert:
```bash
git apply change_logs/2026-10-31_train_mixed_E.patch
```
The data directory `data/grasp_lift_touch_demos_rollouts_v1`, the training outputs and the wandb runs are not touched
by the patch. Delete them by hand if no longer needed.
