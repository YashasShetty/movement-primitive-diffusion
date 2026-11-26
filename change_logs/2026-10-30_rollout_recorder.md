# Change log: rollout recorder and TOUCH-phase diagnostics (step 1 of the conditioning plan)

- **Date:** 2026-10-30
- **Base:** the working tree after `2026-10-29_strain_metric` (both repos still uncommitted)
- **Patch file:** `change_logs/2026-10-30_rollout_recorder.patch` (this repo only, on top of the 2026-10-29 change).
  Nothing in `../sofa_env` changed.
- **Status:** uncommitted working-tree changes

## Goal

Step 1 of the plan for improving success across gallbladder stiffness:
1. **Diagnose** why episodes fail. They end in the TOUCH phase at E ≥ 1500, but the sweep only stored the final phase.
2. **Record** policy episodes at random stiffness values as training trajectories. Later steps filter them (success
   and peak p99 strain ≤ cap, see `2026-10-29_strain_metric.md`) and retrain on them with the original 100 demos.

Nothing is filtered or retrained here.

## Files changed

### 1. `movement_primitive_diffusion/workspaces/grasp_lift_touch/compat_layer.py`
- New arg `young_modulus_per_env: Optional[List[float]] = None`. The vector workspace creates env `i` with `seed=i`
  (the arg was unused before), so env `i` gets `gallbladder_young_modulus = young_modulus_per_env[i]`. This gives
  each parallel env its own stiffness without changing the base workspace. If not set, nothing changes.
- New arg `record_trajectory: bool = False`. When True, the env keeps the **unnormalized** state of the current
  episode in `self.recorded_trajectory`: one entry at reset and one after every step. Recording stops at the first
  `terminated`/`truncated`, because the vector workspace keeps stepping envs whose episode has ended.
  - `record_step(info)`: the same keys and conventions as the demos in `data/grasp_lift_touch` (`gripper_tpsda_state`,
    `cauter_tpsd_state`, their velocities as finite differences over `dt` with 0 at reset, `gripper_pose`,
    `cauter_pose`, `gallbladder_state`, `gallbladder_state_normalized`, `phase` as `[value]`, `time`).
    Extra keys not in the demos: `young_modulus`, `gallbladder_p99_strain`, `gallbladder_max_strain`,
    `distance_cauter_target` (all shape `(T + 1, 1)`, strains 0 at reset), and `action`, the commanded action after
    denormalizing and clipping, shape `(T, 9)`.
  - `get_recorded_trajectory()`: the arrays, plus `*_state_action` and `*_velocity_action` built as in the demos
    (`state_action[t] = state[t + 1]`, the last entry repeats the last state).

### 2. `movement_primitive_diffusion/workspaces/grasp_lift_touch/grasp_lift_touch_vector_workspace.py`
- **TOUCH diagnostics.** `post_step_hook` also records per step: phase, cauter–target distance, cauter–gallbladder
  and cauter–liver contacts, and whether the cauter's action hit its state or workspace limits. The new
  `touch_phase_metrics()` turns these into per-episode values in `episode_metrics`, so they become columns of
  `episodes.csv` in the stiffness sweep:

  | Column | Meaning |
  |---|---|
  | `first_touch_step` | first step in TOUCH (NaN if never reached) |
  | `steps_in_touch` | steps spent in TOUCH |
  | `touch_entries` | how often TOUCH was entered. More than 1 means the target went out of view or the gallbladder–liver overlap grew in between |
  | `grasp_losses` | how often the phase fell back to GRASP from LIFT or TOUCH |
  | `min_cauter_target_distance`, `min_cauter_target_distance_in_touch` | closest the cauter tip got to the target (overall, and while in TOUCH). Success needs < 5 (`goal_tolerance`) |
  | `final_cauter_target_distance` | distance at the last recorded step |
  | `cauter_gallbladder_contacts_in_touch`, `cauter_liver_contacts_in_touch` | contacts summed over the TOUCH steps |
  | `cauter_limit_violations_in_touch` | TOUCH steps where the cauter action hit its state or workspace limits |

  The scalar result dict (and so wandb) is unchanged.
- **Writing recorded episodes.** New attributes `trajectory_recording_dir` (None = off), `recording_metadata` and
  `recorded_episodes`. When `trajectory_recording_dir` is set, `post_episode_hook` calls `write_recorded_trajectories`.
  For every real episode of the sequence (padding envs in the last sequence are skipped), it writes:
  - a new folder `rollout_00000`, `rollout_00001`, … with one `<key>.npz` per key (single array, `arr_0`, as the
    dataset loader expects);
  - a `metadata.json` with the demos' fields (`frame_skip`, `time_step`, `observation_type`, `reward_amount_dict`),
    plus `source: policy_rollout`, `recording_metadata`, and the episode's `young_modulus`, `workspace_seed`,
    `trajectory_index`, `successful`, `final_phase`, `num_steps`, `peak_gallbladder_p99_strain` and
    `peak_gallbladder_max_strain`.

### 3. `scripts/collect_rollouts.py` and `conf/collect_rollouts.yaml` (new)
Records a frozen checkpoint at random stiffness values. Model loading is the same as `stiffness_sweep.py` (hydra
config of the training run, `setup_train` once, then load weights). For each of `num_rounds` rounds:
- samples one E per env, log-uniformly from `young_modulus_range` (default `[375, 6000]`), with
  `numpy.random.default_rng(seed)`;
- builds a workspace with `young_modulus_per_env` and `record_trajectory=True`, workspace seed
  `seed * 1000 + round + 1`, and checks that every env got its E;
- runs `num_parallel_envs * episodes_per_env` episodes. Episode `k` runs on env `k mod num_parallel_envs`, so each env
  runs all its episodes at its own E;
- writes all episodes, successful and failed, to `trajectory_dir`, and rewrites `trajectory_dir/rollouts.csv` (one row
  per episode: round, name, E, seed, success, final phase, peak strains and all per-episode metrics from point 2).
  Filter on this file to build a training set.

Defaults: 10 rounds × 15 envs × 2 episodes = 300 episodes, `seed: 100`. The workspace seeds (100001, …) are far from
the sweep's evaluation seeds (1, 2, 3), so collected episodes are not the ones used for evaluation. The script stops if
`trajectory_dir` already has trajectories.

`trajectory_dir` is a flat folder of trajectory folders. The dataset loader treats every subfolder as one trajectory
and ignores files, so `rollouts.csv` can stay there.

## How to run

Set up the environment as in `change_logs/2026-10-17_sofa_env_in_mpd.md`, then:
```bash
export WANDB_MODE=disabled
python scripts/collect_rollouts.py \
  config=outputs/2026-10-17/14-50-35/.hydra/config.yaml \
  weights=wandb/offline-run-20261017_145215-qw2keiph/files/best_model.pth \
  trajectory_dir=data/grasp_lift_touch_rollouts/round_1
```
Optional: `"young_modulus_range=[150,15000]"`, `num_rounds=20`, `episodes_per_env=4`, `num_parallel_envs=15`,
`seed=101`. Use a new `seed` for each collection into a new directory.

The stiffness sweep needs no new options. The diagnostic columns appear in its `episodes.csv` automatically.

## Verification
- **Collection smoke test**, exit code 0, 2 min 42 s: `num_rounds=1 num_parallel_envs=2 episodes_per_env=2`. Four
  folders and `rollouts.csv` were written. The two envs got E = 3797.1 and 1960.4. Each ran 2 episodes at its own E:
  E = 1960.4 succeeded twice, E = 3797.1 failed twice.
- **Format matches the demos** (`rollout_00001` vs `data/grasp_lift_touch/trajectory_00`):
  - All 14 shared keys have the same trailing shapes and dtypes (states float64, `phase` int64 `(T, 1)`, `time` `(T,)`).
  - `state_action[t] == state[t + 1]` and `velocity == diff(state) / 0.1` both hold.
  - `gallbladder_state_normalized` lies in [-0.88, 1.0] (demo: [-0.85, 0.96]).
  - The rollouts have no `rgb`, `observation`, `terminal_observation` or `info`, which the GLT training config doesn't load.
- **Loads through the training dataset class** (`SubsequenceTrajectoryDataset`, instantiated from the run's
  `dataset_config` like `setup_train` does):
  - 2 demos + 4 rollouts with the training keys gave 1999 subsequences of length 14.
  - The 4 rollouts with `young_modulus` and `gallbladder_p99_strain` added to the keys gave 1465 subsequences, each
    of shape `(14, 1)`.
  - The demos have no `young_modulus.npz`, so mixing demos and rollouts with that key fails. It has to be added to
    the demos before training version B.
- **Sweep still works with recording off**, exit code 0: `"young_moduli=[6000]" "seeds=[1]" num_trajectories=2
  num_parallel_envs=2`. `episodes.csv` has the 11 new columns.
- The patch reverse-applies cleanly (`git apply --reverse --check`).

## First look at the diagnostics (smoke tests only, too few episodes to conclude)

| E | success | steps in TOUCH | TOUCH entries | closest cauter–target distance in TOUCH | cauter–liver contacts in TOUCH |
|---|---|---|---|---|---|
| 3797 | no | 342 | 1 | 6.71 | 4419 |
| 3797 | no | 192 | 1 | 6.02 | 36 |
| 1960 | yes | 113 | 1 | 5.84* | 0 |
| 6000 | yes | 107 | 1 | 5.33* | 3 |

\* For successful episodes the step where the target is reached is not recorded (see limitations), so this is the
distance one step before success.

In both failures the target stayed visible (one TOUCH entry, long time in TOUCH). The cauter got within 1–2 units of
the 5-unit goal and stayed there, at times pressing on the liver. That points to a positioning error at the end, not
a lifting problem. The full diagnostic sweep (below) confirms this.

## Results of the full diagnostic sweep

Run (exit code 0, about 3 h): the same checkpoint, E = 375/750/1500/3000/6000, seeds 1/2/3, 50 episodes each, 750
episodes in total.
```bash
python scripts/stiffness_sweep.py config=outputs/2026-10-17/14-50-35/.hydra/config.yaml \
  weights=wandb/offline-run-20261017_145215-qw2keiph/files/best_model.pth \
  hydra.run.dir=outputs/2026-10-30_touch_diagnostics_sweep
python scripts/plot_stiffness_sweep.py --result-dirs outputs/2026-10-30_touch_diagnostics_sweep \
  --out-dir outputs/2026-10-30_touch_diagnostics_sweep/plots --strain-threshold 2.32
python scripts/plot_stiffness_sweep_episodes.py --result-dirs outputs/2026-10-30_touch_diagnostics_sweep \
  --out-dir outputs/2026-10-30_touch_diagnostics_sweep/per_episode
```

Medians, failed / successful episodes:

| E | success | failures ending in TOUCH | steps in TOUCH | TOUCH entries | first TOUCH step | closest cauter–target distance | final distance | failures with cauter–liver contact in TOUCH (successes) |
|---|---|---|---|---|---|---|---|---|
| 375 | 83.3% | 22 / 25 | 327 / 108 | 1 / 1 | 170 / 169 | 6.20 / 5.65* | 14.9 / 5.65* | 36% (2%) |
| 750 | 92.7% | 11 / 11 | 324 / 109 | 1 / 1 | 175 / 168 | 6.18 / 5.45* | 10.0 / 5.47* | 27% (3%) |
| 1500 | 94.0% | 9 / 9 | 336 / 106 | 1 / 1 | 163 / 168 | 7.53 / 5.61* | 11.4 / 5.64* | 11% (4%) |
| 3000 | 79.3% | 30 / 31 | 336 / 108 | 1 / 1 | 163 / 166 | 6.00 / 5.50* | 13.8 / 5.54* | 65% (13%) |
| 6000 | 50.0% | 75 / 75 | 336 / 116 | 1 / 1 | 163 / 167 | 6.43 / 5.40* | 16.1 / 5.46* | 67% (32%) |

\* one step before success (see limitations).

Findings:
- **Grasp and lift are not the problem.** 147 of 151 failures end in TOUCH. They enter TOUCH once, at the same step as
  successful episodes (about step 165). Grasp losses are rare: 4 failures end back in GRASP/LIFT (3 at E = 375, 1 at
  E = 3000), and 16% of the failures at E = 375 lost the grasp at some point.
- **Failures are near misses that do not recover.** The closest approach in failed episodes has a median of 6.0–7.5,
  against the 5.0 goal; 27–50% of failures get within 6.0, and some within 5.05. After that the cauter moves away
  (final distance 10–16, larger than the minimum by more than 3 in 64–100% of failures) and the episode times out
  in TOUCH. Successful episodes reach the target after about 108 TOUCH steps; the policy does not make a second
  approach.
- **At high E the cauter runs into the liver.** At E ≥ 3000, 65–67% of failures touch the liver while in TOUCH
  (median 360–650 contact steps), against 13–32% of successes. A likely explanation, not checked yet: a stiffer
  gallbladder deforms less when lifted, so the space around the target is shaped differently and the approach learned
  at E = 1500 hits the liver.
- **Not the cause:** cauter state/workspace limits (0 violations in all 750 episodes) and contacts with the
  gallbladder in failures (0).
- **Safety:** peak p99 strain is as in `2026-10-29_strain_metric.md` (median 2.26 in failures at E = 375, 1.20 at
  E = 6000).
- **Run-to-run variation:** with the same workspace seeds the success rate differs from the 2026-10-29 sweep (6000:
  50.0% vs 58.7%, 3000: 79.3% vs 82.0%, others within 1 point), because the diffusion sampling is not seeded per
  episode. Differences under about 8 points at one E should not be read as an effect.

What this means for the next steps: the stiffness-dependent part is the final approach to the target, not the grasp.
Successful rollouts at high E are the data that matter most. They are rarer there (50% at 6000), so collection should
sample more episodes at high E, or widen the range to above 6000.

## Collection over a wider stiffness range (2026-10-31)

The range was widened to E = 150–15000 (0.1×–10× the default 1500), to cover realistic variation between patients
and diseased (stiffer) tissue. Only command-line overrides changed; the code and `conf/collect_rollouts.yaml` are as
above.

**Smoke test at the extremes** (never simulated before; 1 round, 2 envs, 1 episode each, `seed=999`, in the scratchpad):

| E | result | final phase | peak p99 strain | peak max strain |
|---|---|---|---|---|
| 14887.9 | failed | TOUCH | 0.84 | 3.9 |
| 14584.9 | failed | TOUCH | 1.01 | 5.6 |
| 153.9 | succeeded | DONE | 2.26 | 33.0 |
| 150.8 | succeeded | DONE | 2.24 | 10.4 |

The sim stays stable at both ends. At E ≈ 150 the p99 strain is just under the 2.32 cap.

**Collection run**, with the SOFA env vars from `2026-10-17_sofa_env_in_mpd.md` set:
```bash
python scripts/collect_rollouts.py \
  config=outputs/2026-10-17/14-50-35/.hydra/config.yaml \
  weights=wandb/offline-run-20261017_145215-qw2keiph/files/best_model.pth \
  trajectory_dir=data/grasp_lift_touch_rollouts/wide_150_15000_seed100 \
  "young_modulus_range=[150,15000]" num_rounds=20 num_parallel_envs=15 episodes_per_env=2 seed=100 \
  hydra.run.dir=outputs/2026-10-31_collect_wide_150_15000
```
This gives 600 episodes, log-uniform in E (about 20% of them above 6000).

**Results** (exit code 0, 2026-10-30 23:56 to 2026-10-31 01:58, 2 h). 600 trajectory folders plus `rollouts.csv`, 170 MB.
`data/` is git-ignored, so the rollouts are not part of the repo. Overall success is 75.7% (454/600). "Usable" means
successful and peak p99 strain ≤ 2.32 (see the `safety-metric-strain` decision in `2026-10-29_strain_metric.md`):

| E | episodes | successful | success rate | successful but over strain cap | usable | median peak p99 strain |
|---|---|---|---|---|---|---|
| 150–375 | 96 | 86 | 90% | 24 | 62 | 2.15 |
| 375–750 | 78 | 72 | 92% | 8 | 64 | 2.00 |
| 750–1500 | 84 | 76 | 90% | 5 | 71 | 1.84 |
| 1500–3000 | 108 | 100 | 93% | 2 | 98 | 1.64 |
| 3000–6000 | 114 | 66 | 58% | 1 | 65 | 1.37 |
| 6000–9000 | 44 | 22 | 50% | 0 | 22 | 1.10 |
| 9000–12000 | 34 | 12 | 35% | 0 | 12 | 1.00 |
| 12000–15000 | 42 | 20 | 48% | 0 | 20 | 0.85 |
| **total** | 600 | 454 | 76% | 40 | **414** | |

- Failures look as in the diagnostic sweep: 142 of 146 end in TOUCH, with a median closest approach of 5.7–6.7.
- The cauter touches the liver in 74% of the failures above 6000.
- At high E success does not drop much further beyond 6000: 54 of 120 episodes succeed there.
- At low E the strain cap is what limits the data: 24 of 86 successes at E < 375 are over 2.32.
- Usable episodes above 3000: 119. Usable episodes above 6000: 54. These are the ones the original demos (all at
  E = 1500) cannot provide.

## Known limitations
- `post_step_hook` skips the step on which an episode ends (existing behavior). The diagnostics therefore miss the
  final step, and for successful episodes the minimum distance is the one just before reaching the target. The
  recorded trajectories do include the final step.
- `seed` of the compat layer is used as the env index for `young_modulus_per_env`. That holds for
  `BaseVectorWorkspace.create_vectorized_env`. Any other code that creates the env with `young_modulus_per_env` must
  pass the index as `seed`.
- Folder numbering counts the existing subfolders of `trajectory_recording_dir`. Two processes writing to the same
  directory at the same time would clash.
- A placeholder video per round is still written to the hydra output dir (existing behavior of `test_agent`).

## How to revert

Check first without changing anything:
```bash
git apply --reverse --check change_logs/2026-10-30_rollout_recorder.patch
```
Revert (reverts this change only; the 2026-10-26 and 2026-10-29 changes stay):
```bash
git apply --reverse change_logs/2026-10-30_rollout_recorder.patch
```
Re-apply after a revert:
```bash
git apply change_logs/2026-10-30_rollout_recorder.patch
```
Recorded rollout directories and sweep outputs are not touched by the patch. Delete them by hand if no longer needed.
