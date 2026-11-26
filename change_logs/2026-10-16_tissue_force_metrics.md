# Change log: tissue force as an evaluation metric

- **Date:** 2026-10-16
- **Base commit:** `43c1552` (main)
- **Patch file:** `change_logs/2026-10-16_tissue_force_metrics.patch` (exact diff of every change listed here)
- **Status:** uncommitted working-tree changes

## Goal

Log the force exerted on the tissue during evaluation rollouts (`workspace.test_agent`), so it shows up in wandb next to
the existing tissue/tool acceleration and jerk metrics.

## Where the force value comes from (unchanged, in `sofa_env`)

| Task | `info` key | Computed in sofa_env as |
|---|---|---|
| bimanual_tissue_manipulation | `force_on_tissue` | `tissue.get_internal_force_magnitude() * force_normalization_factor` (factor = `1 / (5000 * grid_resolution)`) |
| grasp_lift_touch | `dynamic_force_on_gallbladder` | `gallbladder.get_internal_force_magnitude() * gallbladder_force_scaling_factor` |

`get_internal_force_magnitude()` = sum over mesh vertices of `‖force‖`. It measures internal strain, not the gripper
contact force, and it is in normalized simulator units, not newtons. For bimanual tissue manipulation it is only
non-zero if the env's `with_tissue_forces=True` (the default). The reward weight for this term has no effect on the
value that gets logged.

## Files changed

### 1. `movement_primitive_diffusion/workspaces/bimanual_tissue_manipulation/bimanual_tissue_manipulation_vector_workspace.py`
- `__init__`: new optional arg `tissue_force_threshold: Optional[float] = None`, stored as `self.tissue_force_threshold`.
- `post_step_hook`: records `env_info["force_on_tissue"]` per step into `hook_values["tissue_forces"]`.
- `test_agent`: new buffer `hook_values["tissue_forces"]` of shape `(num_trajectories, time_limit)`, filled with NaN; new metrics (below).
- `get_result_dict_keys`: adds the new metric keys, plus `tissue_force_violation_rate` only when a threshold is set.

### 2. `movement_primitive_diffusion/workspaces/grasp_lift_touch/grasp_lift_touch_vector_workspace.py`
The same four changes, except it reads `info["dynamic_force_on_gallbladder"]`.

### 3. `conf/experiments/bimanual_tissue_manipulation/workspace_config/vector.yaml`
### 4. `conf/experiments/grasp_lift_touch/workspace_config/vector.yaml`
- Added `tissue_force_threshold: null`. Set a number to turn on `tissue_force_violation_rate`.
  You can also set it from the command line: `workspace_config.tissue_force_threshold=0.5`.

## New metrics (in the `test_agent` result dict and wandb)

| Key | Meaning |
|---|---|
| `mean_tissue_force` | mean over all valid steps of all evaluation episodes |
| `min_tissue_force` / `max_tissue_force` | min / max over all valid steps |
| `mean_peak_tissue_force` | per episode take the max force, then average over episodes (a measure of the worst case per episode) |
| `tissue_force_violation_rate` | fraction of valid steps with force > `tissue_force_threshold` (only logged when the threshold is set) |

"Valid steps" means steps before the episode was done. Steps after that stay NaN and are ignored, the same way the
existing acceleration metrics handle them.

## Not changed / limitations
- The single-env workspaces (`bimanual_tissue_manipulation_workspace.py`, `workspace_config/single.yaml`) are not
  changed. They don't log the acceleration metrics either.
- ligating_loop, rope_threading, deflect_spheres and obstacle_avoidance are not changed. Their envs don't compute a
  tissue force.
- Training is not affected. These are evaluation metrics only.
- These pre-existing uncommitted changes are **not** part of this change and are not in the patch:
  `conf/experiments/obstacle_avoidance/train_defaults.yaml`, `movement_primitive_diffusion/utils/lr_scheduler.py`.

## Verification
- Both workspace modules import in the `mpd` conda env.
- Ran a test with mocked data: fake `env_info` with known forces went through the real `post_step_hook` → `test_agent`
  code for both workspaces, with and without a threshold, including trailing NaN steps. Mean, min, max, peak and
  violation rate matched values computed by hand, and every key in `get_result_dict_keys()` was present in the results.
- **Not yet verified against a live SOFA rollout.** `sofa_env` is not installed in the `mpd` env on this machine.
  First real run: check that the `*_tissue_force` keys show up in wandb and are non-zero.

## How to revert

Revert only this change and keep the other uncommitted work:
```bash
git apply --reverse change_logs/2026-10-16_tissue_force_metrics.patch
```

Check first without changing anything:
```bash
git apply --reverse --check change_logs/2026-10-16_tissue_force_metrics.patch
```

Revert one file only (this works only while nothing else in that file has changed since the base commit):
```bash
git checkout 43c1552 -- <file path from the list above>
```

Re-apply after a revert:
```bash
git apply change_logs/2026-10-16_tissue_force_metrics.patch
```

If this has already been committed, use `git revert <commit>` instead.
