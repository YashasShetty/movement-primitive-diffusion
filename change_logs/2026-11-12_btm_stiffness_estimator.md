# Change log: BTM stiffness estimator (version C for the FEM membrane), step 1: rollouts and estimator

- **Date:** 2026-11-12
- **Base:** the working trees after `2026-11-08_btm_expert_soft_E` (still uncommitted)
- **Patch file:** `change_logs/2026-11-12_btm_stiffness_estimator.patch` (this repo: 5 changed files: compat_layer.py,
  the BTM vector workspace, stiffness_estimator.py, collect_rollouts.py, collect_rollouts.yaml). Made after the fact (2026-11-13)
  by reversing the recorded edits; `git apply --reverse --check` passes on the state after this change. Undo
  `2026-11-12_btm_train_A_B.patch` first. New files (no patch; delete to revert): `scripts/train_btm_stiffness_estimator.py`,
  `logs/run_btm_collect_fem_baseline.sh`.
- **Status:** step 1 done (rollouts collected, estimator trained offline). Next: BTM versions A and B, then C.

## Goal

Full A/B/C pipeline for BTM on the FEM membrane (E 38, ν 0.45, mass 50), as for GLT. This step: record rollouts of
the FEM-trained baseline across E with tracked tissue points, and train a stiffness estimator on them. The same
rollouts (filtered, recalibrated cap 4.56) are the stiffness-varied training data for BTM versions A and B.

Feasibility probe beforehand (8 E values, one scripted pull): the rest sag of the markers under gravity falls
monotonically with E from ×1 up (y −1.29 at 38 to −0.32 at 3800) but barely changes below ×0.5 (−1.53 at 3.8,
−1.52 at 7.6); the marker displacement under the same pull separates the soft end (14.7 / 11.0 at 3.8, 4.7 / 7.9
at 38) and saturates above ×5. So E should be readable at reset for stiff tissue and once the grippers pull for
soft tissue.

## Changes

### `movement_primitive_diffusion/workspaces/bimanual_tissue_manipulation/compat_layer.py`
- `tissue_stiffness_key` (default `tissue_stiffness`): the create_scene_kwargs key set by `tissue_stiffness_per_env`
  (`tissue_young_modulus` for the FEM membrane).
- `tissue_state`: x, y of 10 tracked tissue nodes (`tracking_points`, default rows at y = 20, 5, −10 over the 80 × 60
  sheet, away from the fixed bottom edge and the grasped corners). Nodes are picked on the rest grid
  (`grid_topology`), so they are the same at every E. Added to the observation buffer, with `log_young_modulus`.
- `record_trajectory`: records every episode in the format of the BTM demos (T + 1 states; velocities by finite
  differences; `*_action` = next state), plus `tissue_state`, `young_modulus`, `tissue_p99_strain`,
  `tissue_max_strain`, `force_on_tissue`. `get_recorded_trajectory()` returns it.

### `.../bimanual_tissue_manipulation_vector_workspace.py`
- `trajectory_recording_dir`, `recording_metadata`, `recorded_episodes`, `write_recorded_trajectories()` as in the
  GLT workspace: each episode of `test_agent` is written as `rollout_<n>` with metadata.json (E, target source,
  success, steps, final distance, peak p99 strain (NaN if diverged), peak force).

### `scripts/collect_rollouts.py`, `conf/collect_rollouts.yaml`
- Works for BTM too: `scene_stiffness_key`, `target_trajectory_dir` (the demos whose targets define the episodes;
  shuffled every round; the training demos, so the 89 evaluation targets stay unseen). BTM has no workspace seed: a
  torch seed per round (`round_seed` in the metadata).

### `scripts/train_btm_stiffness_estimator.py` (new)
- The GLT estimator (`train_stiffness_estimator.py`) for BTM: same MLP 2×256, Gaussian NLL, K = 30, tracking noise
  per batch, 70/15/15 split, saved format. Input `tissue_state`; no phases, so errors per episode step and per
  stiffness third. `--ablations`: markers only (what the policy observes), tools only.

### `movement_primitive_diffusion/utils/stiffness_estimator.py`
- Tracking noise on the keys in the saved `noise_keys` (default `gallbladder_state`, so GLT estimators load as before).

## Runs

```
logs/run_btm_collect_fem_baseline.sh   # 600 rollouts, E log-uniform 3.8-380, 20 rounds x 15 envs x 2, seed 100
```
Output: `data/bimanual_tissue_manipulation_fem_rollouts/baseline_wide_3.8_380_seed100` (rollouts.csv),
`outputs/2026-11-12_BTM_collect_fem_baseline_wide`. About 2 min per round.

```
PYTHONPATH=.:scripts python scripts/train_btm_stiffness_estimator.py \
  --rollout-dirs data/bimanual_tissue_manipulation_fem_rollouts/baseline_wide_3.8_380_seed100 \
  --out-dir outputs/2026-11-12_btm_stiffness_estimator --ablations
```

## Results

### Rollouts (600, 0 diverged, 77.2% successful)

| E / 38 | episodes | success | kept for A/B (successful, peak p99 <= 4.56) |
|---|---|---|---|
| 0.1-0.2 | 92 | 20.7% | 15 |
| 0.2-0.5 | 126 | 58.7% | 70 |
| 0.5-1 | 82 | 93.9% | 73 |
| 1-2 | 96 | 97.9% | 89 |
| 2-5 | 114 | 98.2% | 105 |
| 5-10 | 90 | 96.7% | 80 |

432 of 600 pass the filter; the soft end (×0.1-0.2) is thin (15), as expected from the baseline's soft-E failures.

### Estimator (tissue_state, K = 30, σ = 2; 420 / 90 / 90 episodes; best epoch 67 of 80)

Median error factor (share within ×1.5) on the 90 test episodes:

| step | all E | soft third (3.9-17.9) | middle third (17.9-82) | stiff third (82-375) |
|---|---|---|---|---|
| 0 (reset) | 2.62 (27%) | 2.40 | 2.18 | 3.58 |
| 10 | 1.31 (63%) | 1.21 (92%) | 1.31 | 1.81 |
| 20 | **1.09 (83%)** | **1.04 (100%)** | 1.14 (90%) | 1.30 (59%) |
| 40 | 1.12 (79%) | 1.03 (100%) | 1.13 | 1.51 |
| final | 1.23 (69%) | 1.09 | 1.50 | 1.56 |

- **Soft tissue is read fast and well:** ×1.04 by step 20 (episodes last about 85 steps), all within ×1.5. This is
  the range where the baseline fails, so it is the one that matters.
- **Stiff tissue is read less well:** ×1.3-1.6 after step 20, 47-59% within ×1.5, 75-88% within ×2. The sheet's
  response to the pull saturates above ×5 (probe), so stiff values look alike.
- **Nothing at reset:** ×2.6. The rest sag differs by only 0.2-1 units across E, below the σ = 2 tracking noise.
- **Calibration slightly overconfident:** 88% within 2 predicted std over all steps (95% if calibrated); stiff
  third 84%, soft 89%, middle 93%.
- **Where the information is (ablations, median factor at step 20 / all steps):** tracked points 1.09 / 1.15,
  the 2 markers alone 1.15 / 1.24, tools alone 1.41 / 1.41 (×3.7 at step 10). Most of it comes from the tissue; the
  markers the policy already observes carry most of it, the 10 points add a bit. Tools-only improves later in the
  episode, from how the policy moves (policy-specific, as found for GLT).
- Limits: trained on baseline rollouts only (GLT also added B-last rollouts); E range 3.8-380, so ×100 (3800) in
  the sweep is outside it; tracking noise is i.i.d. per step.
