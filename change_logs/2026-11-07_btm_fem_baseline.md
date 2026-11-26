# Change log: a BTM baseline trained on the FEM tissue, from scripted expert demos

- **Date:** 2026-11-07
- **Base:** the working trees after `2026-11-07_btm_fem` (both repos still uncommitted)
- **New files** (no patch; delete to revert): `scripts/record_btm_expert_demos.py`, `logs/run_btm_fem_demos.sh`,
  `logs/run_btm_fem_dart.sh`, the demo directories `data/bimanual_tissue_manipulation_fem_{train,val,dart_train}`.
- **Status:** first training run failed (best 22.5% success, then 0%): the policy copied its own motion. Demos
  re-recorded with DART action noise; the second run reaches 96.6% (epoch 300). E sweep done: 97% at the training E, 91% at ×0.5, 31% at ×0.2, 3% at
  ×0.1 (see "Results").

## Goal

`2026-11-07_btm_fem.md` found that the spring-trained BTM baseline is out of distribution on the FEM tissue (34%
success at any E). The user asked to retrain the baseline on the FEM tissue with scripted demos (option 1 of the time
estimate; option 2 was the user recording demos with an Xbox controller), then repeat the E sweep.

Scene for demos and training: FEM membrane, E 38, ν 0.45, tissue mass 50 (the reference of the option 2 sweep).

## The human demos

- Recorded with `../sofa_env/.../bimanual_tissue_manipulation/human_control.py` and an Xbox controller, on the default
  spring tissue (`with_collision=False`, continuous velocity actions).
- `data/bimanual_tissue_manipulation_train`: 290 demos (the configs use 150); `_val`: 100 (their target positions are
  the 100 evaluation episodes). Median 45 steps (17–146). All end in success (the env ends an episode on success).
- Per step: `{left,right}_pd_state` (pan, depth), velocities, `*_pd_state_action` = the next state (last row
  repeated), marker and target positions in world and normalized image coordinates, poses, time, rgb. The state
  configs use the pd states/velocities/actions and the marker and target positions in the image.

## Scripted expert: `scripts/record_btm_expert_demos.py`

- Closed-loop control of the 4 gripper DoFs (left pan, left depth, right pan, right depth; `ActionType.POSITION`,
  env settings as in evaluation) to bring the 2 markers into their targets.
- Jacobian of the marker positions w.r.t. the gripper states, estimated once from the reset state by finite
  differences (probe 5 per DoF, against an unmoved run). Condition number 3.6.
- Each step: damped least squares step toward the targets (gain 0.3, damping 0.1), scaled so no DoF moves more than
  1.0 per step (the env allows 2.5), low-pass filtered (0.5); DoFs pinned at a state limit are dropped from J.
- **The controller acts on smoothed marker positions** (exponential, 0.8). The heavy, undamped FEM sheet swings
  after the grippers move: with the raw markers the error swung between +30 and −12 within 1 s while the grippers
  barely moved, and 1 of 35 targets succeeded.
- Uses the target positions of the human demos, in their order; writes the same arrays as the human demos (no rgb),
  only for successful episodes; `summary.csv` and `jacobian.npy` in the output directory list every attempt.

**Tuning** (first 8 or 16 training targets; success / median steps of successful demos / median peak p99 strain):

| setting | success | steps | strain |
|---|---|---|---|
| gain 0.5, damping 1, step 2.5, no filter | 1/35 | – | 4.7 |
| gain 0.3, step 1.0, no filter | 0.62 | 72 | 3.66 |
| **gain 0.3, step 1.0, filter 0.8** | **0.75** (16 targets: 0.75) | 77 (16: 87) | 3.46 (16: 3.78) |
| gain 0.2, step 0.7, filter 0.8 | 0.62 | 94 | 3.38 |
| gain 0.15, step 0.5, filter 0.9 | 0.38 | 118 | 2.72 |
| gain 0.3, step 1.5, filter 0.9 | 0.62 | 94 | 3.97 |
| gain 0.4, step 1.2, filter 0.8, damping 0.03 | 0.75 (16: 0.75) | 70 (16: 88) | 3.54 (16: 3.89) |
| + Broyden update of J | 0.00 | – | – |
| gain 0.3, step 1.0, filter 0.8, 300 steps | 0.75 | 77 | 3.46 |

- **The remaining failures are unreachable targets, not slowness:** 300 steps do not help. In both failures checked
  (train targets 002, 003) the expert ends pinned at a gripper limit (pan ±45 or depth 0), and driving the grippers to
  the human demo's final state does not reach the targets either. With the heavy membrane some of the original
  targets are out of reach.
- The expert is slower than the humans (median 77–87 steps against 45) and strains the tissue more (median peak p99
  3.5–3.9, around the strain cap of 3.845 of the original scene; the spring policy on the spring sheet: 2.8).

## Runs

**Demos**, started 2026-11-07, detached; `logs/run_btm_fem_demos.sh`, logs `logs/demos_BTM_fem_{train,val}.log`:
```bash
SCENE='{"tissue_mass": 50, "tissue_material": "fem", "tissue_young_modulus": 38, "tissue_poisson_ratio": 0.45}'
python scripts/record_btm_expert_demos.py --source-dir data/bimanual_tissue_manipulation_val \
  --out-dir data/bimanual_tissue_manipulation_fem_val --scene-kwargs "$SCENE"
python scripts/record_btm_expert_demos.py --source-dir data/bimanual_tissue_manipulation_train \
  --out-dir data/bimanual_tissue_manipulation_fem_train --num 150 --scene-kwargs "$SCENE"
```

Finished 18:13 (about 40 min, both in parallel):
- **Train:** 150 demos written from 185 attempts (81% success), median 86.5 steps, median peak p99 strain 3.55.
- **Val:** 89 of the 100 val targets (89%), median 87 steps, median peak p99 strain 3.49. The 11 failed val targets
  are out of the expert's reach on this tissue; evaluation during training uses the 89 val demos' targets.

**Smoke test** of training (2 epochs, 3 eval episodes): runs; evaluation forces are at the FEM level (mean peak force
0.2–0.4, springs about 0.08), so the scene kwargs reach the eval envs. `wandb.mode=disabled` is not supported by
`scripts/train.py`, so offline is used as before. The smoke run's wandb folder was deleted.

**Training**, started 2026-11-07 18:33, detached; `logs/run_btm_fem_baseline.sh`, log
`logs/train_BTM_fem_baseline.log`, checkpoints in `wandb/offline-run-20261107_183407-ngf8pcy4/files/`:
```bash
python scripts/train.py --config-name dummy +experiments/bimanual_tissue_manipulation=train_prodmp_transformer \
  wandb.entity=dummy wandb.project=dummy wandb.mode=offline \
  train_trajectory_dir=bimanual_tissue_manipulation_fem_train val_trajectory_dir=bimanual_tissue_manipulation_fem_val \
  "+workspace_config.env_config.create_scene_kwargs={tissue_mass:50,tissue_material:fem,tissue_young_modulus:38,tissue_poisson_ratio:0.45}" \
  hydra.run.dir=outputs/2026-11-07_train_BTM_fem_baseline_prodmp_transformer
```
- Standard config otherwise (150 demos, 3000 epochs, evaluation on all val targets every 100 epochs). Evaluation is
  slower than for the spring baseline (longer episodes), so expect more than the spring run's 5 h.

## Results

### Run 1 (noise-free expert demos): failed

Finished 2026-11-08 03:01 (8 h 28 min, exit 0). **Best success 22.5% (epoch 500), then 0% from epoch 900 to
3000.** Evaluation on the 89 val targets (success; mean final / closest marker distance; mean peak p99 strain):

| epoch | 0 | 300 | 400 | 500 | 600 | 800 | 900 | 1500 | 2900 |
|---|---|---|---|---|---|---|---|---|---|
| success | 4.5% | 10.1% | 16.9% | **22.5%** | 18.0% | 9.0% | 0% | 0% | 0% |
| final dist. | 32.4 | 11.6 | 9.8 | 16.5 | 19.0 | 23.0 | 17.9 | 19.7 | 20.1 |
| closest dist. | 10.4 | 5.9 | 4.5 | 4.7 | 4.1 | 7.8 | 6.4 | 10.1 | 9.4 |
| p99 strain | 4.18 | 4.78 | 4.33 | 4.09 | 4.00 | 3.89 | 3.99 | 3.87 | 3.79 |

The spring baseline with the same config: 64% at epoch 200, 89% at 300, 97% at the end. Checkpoints:
`wandb/offline-run-20261107_183407-ngf8pcy4/files/` (best = epoch 500), output
`outputs/2026-11-07_train_BTM_fem_baseline_prodmp_transformer`. Not swept.

**Cause: the noise-free expert's actions are predictable from its own past motion ("copycat" problem).** The policy
observes the last 3 gripper states and velocities. Predicting the next step as "repeat the last step" explains
**99.8%** of the variance of the expert's steps (human demos: 87%), because the expert's steps are small (mean 0.64
per DoF and step, humans 1.4), low-pass filtered and change slowly. So the network fits the demos almost without the
markers (final train loss 5e-6 against 2e-4 for the spring run), and in closed loop it continues whatever motion it
has, without reacting to the markers. Success falling while the fit improves (best at epoch 500) fits this.

### Fix: DART action noise in the expert

`scripts/record_btm_expert_demos.py --action-noise σ`: Gaussian noise (σ per DoF and step) is added to the command
the env executes; the label (`*_pd_state_action`) is the expert's clean command from the state actually reached. The
demos then contain perturbations and the expert's corrections, and the past motion no longer predicts the next
action. With σ = 0 the labels are the commands (equal to the next state, as before; the pilot reproduces run 1's
demos exactly). The training dataset recalculates velocities from the labels, so nothing else changes.

Pilot (first 16 train targets, scratchpad):

| σ | expert success | median steps | median peak p99 | R² of "repeat last step" |
|---|---|---|---|---|
| 0 | 75% | 86.5 | 3.78 | 0.998 |
| 0.3 | 75% | 98.5 | 3.90 | 0.931 |
| **0.5** | 56% | 100 | 3.94 | **0.837** |
| 0.8 | 56% | 106 | 3.89 | 0.674 |
| human demos | – | 45 | – | 0.873 |

**σ = 0.5** chosen: about the predictability of the human demos, on which training worked.

### Run 2 (DART demos, σ 0.5)

Started 2026-11-08, detached; `logs/run_btm_fem_dart.sh` (demos, then training), logs
`logs/train_BTM_fem_dart.log`, `logs/demos_BTM_fem_dart_train.log`:
```bash
python scripts/record_btm_expert_demos.py --source-dir data/bimanual_tissue_manipulation_train \
  --out-dir data/bimanual_tissue_manipulation_fem_dart_train --num 150 --action-noise 0.5 --scene-kwargs "$SCENE"
python scripts/train.py ... train_trajectory_dir=bimanual_tissue_manipulation_fem_dart_train \
  val_trajectory_dir=bimanual_tissue_manipulation_fem_val ...  # rest as run 1
  hydra.run.dir=outputs/2026-11-08_train_BTM_fem_dart_baseline_prodmp_transformer
```
- Validation and evaluation still use run 1's noise-free val demos (the same 89 reachable targets).

**Demos** finished 04:00: 150 written from 232 attempts (64.7%), median 99 steps, median peak p99 strain 3.79.

**Training** finished 12:29 (8 h 28 min, exit 0), checkpoints `wandb/offline-run-20261108_040108-epatkmtc/files/`.
**Best success 96.6% at epoch 300** (89 val targets), then 76–90% to the end (last 2900: 80.9%):

| epoch | 0 | 100 | 200 | **300** | 400 | 500 | 1000 | 1500 | 2000 | 2500 | 2900 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| success | 0% | 16.9% | 93.3% | **96.6%** | 94.4% | 89.9% | 84.3% | 89.9% | 83.1% | 84.3% | 80.9% |
| final dist. | 39.3 | 8.4 | 2.43 | 2.30 | 2.24 | 2.47 | 2.60 | 2.49 | 2.89 | 2.73 | 2.84 |
| p99 strain | 3.02 | 4.56 | 3.45 | 3.31 | 3.34 | 3.40 | 3.47 | 3.43 | 3.43 | 3.46 | 3.45 |

- The DART noise fixed it: run 1 never passed 22.5%. The 89 targets are the ones the noise-free expert solved, so the
  expert's success on them is 100% by construction. The policy strains the tissue less than the expert's demos
  (median p99 3.31 against 3.49–3.79).
- Caveats: the best epoch is chosen on the same 89 targets (as for the spring baseline, 97% at epoch 2900), so 96.6% is
  optimistic; the later epochs (80–90%) are a fairer estimate. Success drifts down after epoch 400 (slight overfitting);
  the spring run did not.

### E sweep of the DART baseline

Started 2026-11-08 12:31, detached; `logs/run_btm_fem_dart_sweep.sh`, log `logs/sweep_BTM_fem_dart.log`. Same E values,
seeds and scene as sweep A of `2026-11-07_btm_fem.md`, with the new policy (best_model.pth = epoch 300) and its config
(89 val targets, 178 episodes per E):
```bash
python scripts/stiffness_sweep.py \
  config=outputs/2026-11-08_train_BTM_fem_dart_baseline_prodmp_transformer/.hydra/config.yaml \
  weights=wandb/offline-run-20261108_040108-epatkmtc/files/best_model.pth \
  stiffness_key=tissue_young_modulus "young_moduli=[3.8,7.6,19,38,76,190,380,3800]" "seeds=[1,2]" num_trajectories=-1 \
  "+scene_kwargs={tissue_mass:50,tissue_material:fem,tissue_poisson_ratio:0.45}" \
  hydra.run.dir=outputs/2026-11-08_BTM_fem_dart_baseline_sweep
```

Finished 13:51 (80 min, exit 0, no divergence). Plots and `summary.csv` in `outputs/2026-11-08_BTM_fem_dart_baseline_sweep/plots/`:
```bash
D=outputs/2026-11-08_BTM_fem_dart_baseline_sweep
python scripts/plot_btm_stiffness_sweep.py --sweep-dir $D --out-dir $D/plots --strain-cap 3.845 --reference-stiffness 38 \
  --x-label "Young's modulus E of the FEM membrane (sim units, log scale)" --reference-name "training (E 38)" \
  --label "BTM FEM-trained baseline (DART), mass 50"
python scripts/plot_btm_sweep_episodes.py --sweep-dir $D --out-dir $D/plots --strain-cap 3.845 --reference-stiffness 38 \
  --value-name E --reference-name "training" --label "BTM FEM-trained baseline (DART)"
```
- Seeds again nearly identical (per-episode strain correlation 0.986 at E 38, same success in 97% of episodes), so p
  values against E 38 use seed 1 only (Fisher). The comparison with the spring-trained policy uses sweep A of
  `2026-11-07_btm_fem.md` restricted to the same 89 targets (target positions checked equal), both seeds pooled, so
  those p values are optimistic; the differences are large anyway.

| E (× 38) | success (p vs E 38) | safe success | over cap | median peak p99 strain | median final dist. | median episode length | spring-trained policy, same 89 targets: success / strain |
|---|---|---|---|---|---|---|---|
| 3.8 (×0.1) | **2.8%** (4e-44) | 1.1% | 98.9% | 4.82 | 13.0 | 149 (limit) | 2.8% / 5.67 |
| 7.6 (×0.2) | **30.9%** (3e-22) | 21.3% | 73.6% | 4.22 | 6.9 | 149 (limit) | 12.4% / 4.94 |
| 19 (×0.5) | **91.0%** (0.05) | 60.1% | 36.5% | 3.51 | 2.35 | 92 | 37.6% / 4.05 |
| **38 (training)** | **97.2%** | 72.5% | 27.5% | 3.39 | 2.36 | 84 | 47.8% / 3.58 |
| 76 (×2) | 98.3% (1) | 70.2% | 29.8% | 3.34 | 2.34 | 82.5 | 58.4% / 3.48 |
| 190 (×5) | 98.9% (0.62) | 68.5% | 31.5% | 3.40 | 2.36 | 83 | 51.1% / 3.48 |
| 380 (×10) | 98.3% (0.62) | 65.7% | 33.7% | 3.43 | 2.36 | 84 | 39.3% / 3.47 |
| 3800 (×100) | 96.1% (1) | 63.5% | 36.5% | 3.51 | 2.36 | 84 | 37.6% / 3.49 |

Findings:
- **The FEM-trained policy is a valid baseline:** 96–99% success from the training E up to ×100 (the frozen spring
  policy: 38–58% on the same targets; p < 1e-20 at every E ≥ 19).
- **It fails on softer tissue, as on the heavy spring sheet:** 91% at ×0.5 (borderline, p 0.05), 31% at ×0.2, 3% at
  ×0.1; failures run to the time limit with the markers 7–13 away. Heavy spring sheet (`2026-11-06_btm_mass.md`, same
  ratios): 81.5%, 18%, 5%. So the stiffness gap is real for the real material too, and slightly milder at ×0.5–0.2.
- **Strain rises as E drops** (median peak p99 3.39 at 38 → 4.22 at ×0.2 → 4.82 at ×0.1; 74–99% of episodes over the
  cap). Stiffer than training it rises slightly too (3.51 at ×100).
- **Over the cap at the training E: 27.5%** (springs on the light sheet: 4%). The cap (3.845) comes from the spring
  scene; the expert's demos themselves have median peak p99 3.5–3.8, so the policy inherits the expert's strain. For
  safe-success numbers in this scene a cap from this baseline (p95 at E 38) may be more appropriate; not changed here.
- Force ∝ E (0.038 at 3.8 to 18.7 at 3800).

**Conclusion:** with the FEM-trained baseline, BTM on a real soft-tissue material shows the same problem as GLT and
the heavy spring sheet: the frozen policy works at and above its training stiffness and fails, with more strain, on
softer tissue (×0.2 and below). This scene (FEM, E 38, mass 50, DART baseline at
`wandb/offline-run-20261108_040108-epatkmtc/files/best_model.pth`) is ready for versions A/B/C.

### Is the strain cap the right safety measure here? (analysis on the sweep above, 2026-11-08)

BTM's task requires stretching the tissue, so part of the strain is required by the target. From
`tissue_p99_strains.npz` of the sweep (per step), seed 1:
- At E 38 a successful episode's peak p99 strain is reached at its final (target) configuration: median peak − final
  = 0.00 (also at E 19 and 3800; 0.44 at E 3.8). Peak strain follows the target's distance from the markers'
  start (Spearman ρ 0.72–0.74; final strain of successful episodes ρ 0.75–0.78).
- The strain a target requires (final strain of the successful E 38 episodes, mean of the seeds) ranges 1.68–4.75
  over the 88 targets solved at E 38 (median 3.39). So 26% of the *successful* E 38 episodes end over the fixed cap
  3.845: the fixed cap partly measures target difficulty.

**Excess strain** = peak p99 strain − that target's required strain (both seeds, 88 targets, 176 episodes per E):

| E | 3.8 | 7.6 | 19 | 38 | 76 | 190 | 380 | 3800 |
|---|---|---|---|---|---|---|---|---|
| median excess | 1.74 | 0.89 | 0.20 | 0.00 | −0.00 | 0.02 | 0.04 | 0.08 |
| p90 excess | 2.28 | 1.38 | 0.47 | 0.11 | 0.22 | 0.29 | 0.28 | 0.33 |
| excess > 0.5 | 98.3% | 83.5% | 8.0% | 0% | 0% | 0% | 0.6% | 1.1% |

- Clean at and above the training E, overstretching on soft tissue: the same conclusion, without the 27–37%
  background of the fixed cap. Part of the soft-E excess is gravity (median p99 strain at reset 0.96 at E 3.8, 0.48
  at E 38). The threshold 0.5 is a choice. Not yet implemented as a script; computed ad hoc.

Added to the write-up doc (new BTM section, summary, conclusions, appendix) on 2026-11-08.
