# Change log: BTM versions A and B on the FEM membrane (data across stiffness; B also observes log E)

- **Date:** 2026-11-12
- **Base:** the working trees after `2026-11-12_btm_stiffness_estimator` (still uncommitted)
- **Patch file:** `change_logs/2026-11-12_btm_train_A_B.patch` (this repo: 1 changed file, compat_layer.py; made after
  the fact on 2026-11-13, `git apply --reverse --check` passes). New files (no patch; delete to revert):
  `scripts/build_btm_conditioned_dataset.py`, the two `train_prodmp_transformer_mixed_E*.yaml` configs under
  `conf/experiments/bimanual_tissue_manipulation/`, `logs/run_btm_collect_fem_baseline_soft.sh`, `logs/run_btm_train_{A,B}.sh`.
- **Status:** done (training and sweeps). A and B are about equal to the FEM baseline; see Results.

## Goal

The BTM counterparts of GLT versions A and B (`2026-10-31_train_mixed_E.md`), on the FEM membrane (E 38, ν 0.45,
mass 50). Baseline: the FEM-trained DART policy (`wandb/offline-run-20261108_040108-epatkmtc/files/best_model.pth`,
150 demos at E 38). A: demos + stiffness-varied data, no stiffness input. B: the same data, plus log E as an input.
Version C (B + the estimator of `2026-11-12_btm_stiffness_estimator.md`) follows.

Strain cap for filtering and evaluation: **4.555**, the p95 of the FEM baseline's peak p99 strain at E 38 (the spring
scene's 3.845 flags 27.5% of the FEM baseline's episodes at its training E).

## Data

Plan as agreed: demos + filtered baseline rollouts (E 3.8-380) + soft-E expert demos (DART). Changed during the run:

- **Soft-E expert dropped.** Recorded with DART noise 0.5 at E 3.8 / 5.4 / 7.6 / 11 on the 290 training targets
  (`logs/run_btm_expert_soft_E_dart_train.sh`), the scripted expert succeeded in 1 / 3 / 5 / 0 of about 36 attempts
  each (noise-free on the val targets it had 13.5% / 43.8% at 3.8 / 7.6), at about 36 attempts per 45 min per E.
  Failures end 18-30 units from the target. Projected: about 70 demos in about 6 h, several near or over the cap.
  Stopped after 45 min; the 9 written demos are not used (`data/bimanual_tissue_manipulation_fem_expert_soft_E`).
- **Instead: 300 extra baseline rollouts at soft E** (log-uniform 3.8-19, ×0.1-×0.5, seed 101,
  `logs/run_btm_collect_fem_baseline_soft.sh`), filtered like the others. This is the GLT recipe (demos + filtered
  rollouts only), with the soft end sampled more densely. Limitation as in GLT: soft-E data only repeats strategies
  the baseline already has.

## Changes

### `scripts/build_btm_conditioned_dataset.py` (new)
- BTM counterpart of `build_conditioned_dataset.py`: links demos (E 38), rollouts (successful, peak p99 <= cap) and
  optionally expert demos (under the cap, at most N per directory) into one dataset dir, adds `log_young_modulus.npz`,
  writes `sources.csv`.
- Also used to make `data/bimanual_tissue_manipulation_fem_val_logE`: the 89 FEM validation demos with
  `log_young_modulus.npz` added. BTM trains with a fixed train/val split, and B's val loss needs the key.

### `conf/experiments/bimanual_tissue_manipulation/train_prodmp_transformer_mixed_E.yaml` (new, version A)
- `train_trajectory_dir: bimanual_tissue_manipulation_fem_demos_rollouts_v1`, `val_trajectory_dir: ..._fem_val_logE`.
- `num_trajectories: null`: the BTM defaults set 150, which would have used only the first 150 trajectories.
- Epochs set from the dataset size (about as many gradient steps as the baseline's 3000 epochs on 150 demos).
- Evaluation in the env every 50 epochs on the 89 val targets, with 10 envs at E = geomspace(3.8, 380, 10), so the
  best checkpoint is picked over the stiffness range (`tissue_stiffness_per_env`, `tissue_stiffness_key`). 10 envs
  instead of 15, so A and B can evaluate at the same time.

### `.../train_prodmp_transformer_mixed_E_input.yaml` (new, version B)
- As A, plus `log_young_modulus` as dataset key, normalized to [-1, 1], and as encoder input.

### `.../compat_layer.py`
- `get_observation_dict` scales `log_young_modulus` and `tissue_state` with the dataset's scaler values (needed by B).

## Milestones

| time | milestone |
|---|---|
| 2026-11-12 20:10 | soft-E expert recordings started (4 E in parallel) |
| 20:55 | expert stopped (low yield, see Data); 300 soft-E baseline rollouts started |
| 21:05 | B smoke test passed (2 epochs + an env evaluation with 10 stiffness-varied envs, no errors) |
| 21:15 | soft-E rollouts done: 127 of 300 kept (success 33-53% per round) |
| 21:16 | dataset built, A and B started in parallel (700 epochs each) |
| 2026-11-13 08:11 | A and B done (700 epochs each, about 11 h, no errors). Best checkpoint at epoch 150 for both: success on the 89 val targets over E 3.8-380 (10 envs) A 76.4%, B 78.7%; later evaluations plateau at about 70-79% |
| 08:50 | sweeps of A and B started in parallel (`logs/run_btm_{A,B}_sweep.sh`, outputs `outputs/2026-11-13_BTM_{A,B}_sweep`): E 3.8-3800 (8 values), 89 val targets × seeds 1, 2, 10 envs each, best checkpoints (epoch 150) |
| 09:02 | first sweep point (E 3.8, seed 1): success A 5.6%, B 5.6% (FEM baseline 2.2%); about 11 min per point at 10 envs, so the sweeps end about 11:30-12:00. About 1.9 GB of memory free with both running |
| 09:52 | both sweeps killed at the same second (no traceback, no OOM, no EXIT line from the launcher): stopped with the Claude Code session that started them, despite `setsid nohup`. Done by then: E 3.8 (seeds 1, 2), 7.6 (seed 1); 7.6 seed 1 success A 38.2%, B 41.6% |
| 19:52 | resumed as systemd user units `btm-sweep-{A,B}` (`logs/run_btm_{A,B}_sweep_resume.sh`): 7.6 seed 2 into `..._sweep_part2`, E 19-3800 into `..._sweep_part3`; the three `episodes.csv` are merged for the analysis |
| 21:40 | sweeps done (no errors). Merged: `outputs/2026-11-13_BTM_{A,B}_sweep_merged/episodes.csv` (178 episodes per E) |

### Dataset `data/bimanual_tissue_manipulation_fem_demos_rollouts_v1`

709 trajectories, 65,181 steps; the demos are 23.3% of the steps (GLT: about 20%).

| E / 38 | trajectories | steps |
|---|---|---|
| 0.1-0.2 | 44 | 4,418 |
| 0.2-0.5 | 168 | 15,547 |
| 0.5-1 | 73 | 6,426 |
| 1 (demos) | 150 | 15,195 |
| 1-2 | 89 | 7,602 |
| 2-5 | 105 | 9,042 |
| 5-10 | 80 | 6,951 |

Rollouts kept: 432 of 600 (wide, seed 100) + 127 of 300 (soft, seed 101). Epochs: 3000 × 15,195 / 65,181 ≈ 700.

### Runs

```
logs/run_btm_train_A.sh   # outputs/2026-11-12_train_BTM_A, wandb/offline-run-20261112_211656-bp55wku8
logs/run_btm_train_B.sh   # outputs/2026-11-12_train_BTM_B, wandb/offline-run-20261112_211656-x7m26z1c
```

## Results

Sweep over E (89 val targets × seeds 1, 2 = 178 episodes per E), best checkpoints (epoch 150), cap 4.555. Baseline:
`outputs/2026-11-08_BTM_fem_dart_baseline_sweep`. One standard error of a difference between two runs is about 2.5 points near 95% and
5 points near 30-40%.

| E | ×default | success base / A / B | safe success base / A / B | over cap base / A / B | median peak force base / A / B |
|---|---|---|---|---|---|
| 3.8 | 0.1 | 2.8 / 6.2 / 6.2 | 1.1 / 2.8 / 2.2 | 89.9 / 75.3 / 80.3 | 0.038 / 0.036 / 0.036 |
| 7.6 | 0.2 | 30.9 / 37.1 / 41.6 | 30.9 / 35.4 / **39.9** | 32.6 / 27.0 / 28.7 | 0.058 / 0.057 / 0.056 |
| 19 | 0.5 | 91.0 / 91.0 / 93.8 | 85.4 / 85.4 / 89.9 | 7.9 / 6.2 / 4.5 | 0.105 / 0.102 / 0.103 |
| 38 | 1 | 97.2 / 94.9 / 97.8 | 92.7 / 93.3 / 96.1 | 5.1 / 2.8 / 1.7 | 0.177 / 0.176 / 0.170 |
| 76 | 2 | 98.3 / 96.1 / 96.6 | 92.7 / 92.7 / 92.7 | 6.2 / 3.4 / 3.9 | 0.325 / 0.328 / 0.324 |
| 190 | 5 | 98.9 / 94.9 / 96.1 | 93.3 / 92.1 / 93.3 | 6.7 / 3.9 / 3.4 | 0.80 / 0.82 / 0.83 |
| 380 | 10 | 98.3 / 93.8 / 94.4 | 91.6 / 91.6 / 89.9 | 7.3 / 4.5 / 5.6 | 1.70 / 1.70 / 1.69 |
| 3800 | 100 | 96.1 / 94.4 / 93.8 | 90.4 / 88.8 / 87.1 | 7.3 / 6.7 / 9.0 | 18.7 / 18.5 / 19.2 |

- **A and B are about equal to the baseline.** The only gains are at the soft end: B +9 points of safe success at ×0.2
  (about 1.8 standard errors of the difference, borderline), A +4.5 (not significant). ×0.1 stays unsolved (2-3%).
- **Fewer over-cap episodes from ×0.5 up** (for example 5.1 → 2.8 / 1.7% at ×1), but at stiff E these were mostly
  failures, so safe success barely changes; plain success drops 2-5 points from ×2 up.
- **The force still scales with E** for all three (about 100× from ×1 to ×100): the policies do not adapt how hard
  they pull, with or without E as input.
- **B ≈ A:** the log E input adds little (only the ×0.2 point). So version C (B with the estimator in place of the true E)
  cannot do better than B.
- Likely cause: the stiffness-varied data are baseline rollouts, so they only repeat the baseline's strategy, and the soft
  end, where it fails, has few of them (44 trajectories below ×0.2).
