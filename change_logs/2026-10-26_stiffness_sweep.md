# Change log: gallbladder stiffness sweep (pilot for tissue-stiffness conditioning)

- **Date:** 2026-10-26
- **Base commits:** `43c1552` (movement-primitive-diffusion, main), `85bf7e0` (sofa_env)
- **Patch files** (exact diff of every change listed here):
  - `change_logs/2026-10-26_stiffness_sweep.patch`: changes in this repo
  - `change_logs/2026-10-26_stiffness_sweep_sofa_env.patch`: changes in `../sofa_env` (a separate git repo)
- **Status:** uncommitted working-tree changes in both repos

## Goal

Evaluate one frozen grasp_lift_touch (GLT) checkpoint, trained at the default gallbladder stiffness
(Young's modulus E = 1500), at stiffness values it never saw: 375, 750, 1500, 3000 and 6000. For each value, record
success, force on the gallbladder and gallbladder displacement per episode. This is the control arm of the
stiffness-conditioning pilot. Nothing is retrained.

## Files changed

### sofa_env (separate repo)

#### 1. `sofa_env/scenes/grasp_lift_touch/sofa_objects/gallbladder.py`
- `Gallbladder.__init__`: new arg `young_modulus: float = 1500.0`, passed to `Material(...)`. Before this it was
  hard-coded to 1500.

#### 2. `sofa_env/scenes/grasp_lift_touch/scene_description.py`
- `createScene`: new arg `gallbladder_young_modulus: float = 1500.0`, forwarded to `Gallbladder(young_modulus=...)`.
  Set it through the env's `create_scene_kwargs={"gallbladder_young_modulus": E}`.

#### 3. `sofa_env/scenes/grasp_lift_touch/grasp_lift_touch_env.py`
- `reset`: after the settle steps, stores the gallbladder's node positions as `self.gallbladder_reference_positions`.
- `_get_info`: new key `gallbladder_max_displacement`, the largest distance of any gallbladder volume node from
  that reference shape. The reference is the shape after settling, not the mesh's rest position, because the sag under
  gravity during settling grows as E drops and would otherwise be counted as displacement.

The defaults are unchanged (E = 1500), so existing training and evaluation behave as before.

### movement-primitive-diffusion

#### 4. `movement_primitive_diffusion/workspaces/grasp_lift_touch/compat_layer.py`
- **Bug fix.** The env config is instantiated with `_recursive_: False`, so a nested `create_scene_kwargs` reaches
  the env as an OmegaConf `DictConfig`. `GraspLiftTouchEnv.__init__` has `if not isinstance(create_scene_kwargs, dict):
  create_scene_kwargs = {}`, so it was silently dropped and every env ran at E = 1500. The compat layer now converts
  it to a plain dict with `OmegaConf.to_container` before calling the env.

#### 5. `movement_primitive_diffusion/workspaces/grasp_lift_touch/grasp_lift_touch_vector_workspace.py`
- `post_step_hook`: records `info["gallbladder_max_displacement"]` per step into `hook_values["gallbladder_displacements"]`.
- `post_episode_hook`: records per-episode success into `hook_values["successful"]`.
- `test_agent`: new scalar metrics (below). It also fills `self.episode_metrics`, a dict of per-episode arrays
  (`successful`, `episode_length`, `final_phase`, `peak_tissue_force`, `mean_tissue_force`,
  `peak_gallbladder_displacement`, `mean_tool_jerk`) plus `tissue_forces`, which holds the step-by-step force with
  shape `(num_trajectories, time_limit)`. These arrays are kept out of the result dict on purpose: `train.py` passes
  that dict to `wandb.log`, which should only get scalars.
- `get_result_dict_keys`: adds the new scalar keys.

New scalar metrics (also logged to wandb during training):

| Key | Meaning |
|---|---|
| `mean_gallbladder_displacement` | mean over all valid steps of all episodes |
| `max_gallbladder_displacement` | max over all valid steps |
| `mean_peak_gallbladder_displacement` | per episode take the max, then average over episodes |

#### 6. `scripts/stiffness_sweep.py` and `conf/stiffness_sweep.yaml` (new)
Sweep script. For each `young_moduli` × `seeds` value it builds a new workspace (new envs with that E), runs
`num_trajectories` episodes with the frozen agent, and closes it.
- It loads the **hydra** config of the training run (`outputs/<date>/<time>/.hydra/config.yaml`). The GLT run used
  wandb in offline mode and never wrote a wandb `config.yaml`, so `test_trained_agent_in_env.py` cannot load it.
- It calls `setup_train` once, using the run's seed. That recomputes what training derived from the dataset and did
  not store in the hydra config (observation/action scaler values, feature sizes, sigma_data). Without this the
  scaler values would be `null`.
- Before each evaluation it checks that every env received the requested E, and raises an error if not.
- Video uploads are set to 0. The workspace still writes one black placeholder video per evaluation.
- Seeds must not be 0: the workspace treats `seed=0` as "no seed" (`seed or random`). The default is `[1, 2, 3]`.

Outputs, in the hydra output dir (`outputs/<date>/<time>/`), rewritten after every evaluation so a crash keeps the
results so far:

| File | Content |
|---|---|
| `summary.csv` | one row per (young_modulus, seed): all scalar results of `test_agent` |
| `episodes.csv` | one row per episode: success, episode length, final phase, peak/mean force, peak displacement, mean tool jerk |
| `tissue_forces.npz` | per-step force array per (young_modulus, seed), key `E<value>_seed<seed>` |

#### 7. `scripts/plot_stiffness_sweep.py` (new, added 2026-10-27)
Makes the five pilot plots and a `summary.json` from one or more sweep output dirs:
`1_success_rate.png`, `2_peak_force.png` (peak force with an "F ∝ E" reference line, and peak force / E relative to
1×, as two panels), `3_peak_displacement.png`, `4_peak_force_distribution.png`, `5_threshold_crossings.png`.
- The damage threshold defaults to the 95th percentile of per-episode peak force at E = 1500 (pass `--threshold` to
  override). The step-level crossing rate is computed from the saved per-step forces with the same formula as the
  workspace's `tissue_force_violation_rate`, so the sweep does not have to be re-run with
  `workspace_config.tissue_force_threshold` for every threshold tried.
```bash
python scripts/plot_stiffness_sweep.py --result-dirs outputs/stiffness_sweep/E1500 outputs/stiffness_sweep/others \
  --out-dir outputs/stiffness_sweep/plots
```

## Pilot results (2026-10-27)

Full sweep run: 5 E × 3 seeds × 50 episodes (750 episodes), frozen best checkpoint (epoch 2700). Results in
`outputs/stiffness_sweep/{E1500,others,plots}/`.

| E | success | mean force | mean peak force | episodes > 39.6 | peak displacement | episode length |
|---|---|---|---|---|---|---|
| 375 (0.25×) | 82.7% ± 7.7 | 4.63 | 21.6 | 3.3% | 172.6 | 319 |
| 750 (0.5×) | 92.0% ± 2.8 | 4.54 | 20.9 | 3.3% | 171.0 | 300 |
| 1500 (1×) | 94.7% ± 5.0 | 4.65 | 21.5 | 5.3% | 169.4 | 292 |
| 3000 (2×) | 80.0% ± 7.1 | 4.29 | 22.1 | 8.0% | 166.2 | 328 |
| 6000 (4×) | 56.0% ± 2.8 | 3.46 | 21.0 | 4.0% | 160.1 | 391 |

(± is the std over the 3 seeds.) The E = 1500 row matches the training curve (success 0.9–1.0, mean force about 5,
worst step 44–49), so the harness passed the step-5 check. At E ≥ 1500 every failure reached the TOUCH phase and
timed out. At 375 and 750, 5 episodes never established a grasp.

The peak force is flat (about 21) across a 16× range of E. `get_internal_force_magnitude()` sums the norms of the
gallbladder's `MechanicalObject.force` vector, which in SOFA is the total net force per node (elastic, gravity,
damping, springs, contact), not the elastic stress alone. This is the likely reason, but it has not been confirmed
by isolating the elastic term. Until a strain-based measure exists, the force and threshold plots cannot support a
safety claim.

## How to run

Set up the environment as in `change_logs/2026-10-17_sofa_env_in_mpd.md`, then:
```bash
export WANDB_MODE=disabled
python scripts/stiffness_sweep.py \
  config=outputs/2026-10-17/14-50-35/.hydra/config.yaml \
  weights=wandb/offline-run-20261017_145215-qw2keiph/files/best_model.pth
```
Optional overrides: `"young_moduli=[750,1500,3000]"`, `"seeds=[1,2,3]"`, `num_trajectories=50`, `num_parallel_envs=15`,
and `+to_change.agent_config.diffusion_steps=35` (anything under `to_change` is merged into the training config).

The checkpoint/config pairing above was matched by time: the run started at 14:52:15 and its hydra dir is
`14-50-35`, and it is the only GLT config from that afternoon. The weights loaded without a shape mismatch in the
smoke test. The E = 1500 rows should reproduce the training-time success rate (best: 0.98 at epoch 2700). If they
don't, check this pairing first.

## Verification
- **E reaches SOFA:** the env was built from a `DictConfig` through the compat layer (the same path Hydra uses).
  The gallbladder's `FastTetrahedralCorotationalForceField.youngModulus` read back as 375.0 and 6000.0 for the
  requested values.
- **Smoke test of the sweep script**, exit code 0: `"young_moduli=[375,6000]" "seeds=[1]" num_trajectories=2
  num_parallel_envs=2`. Output in `outputs/2026-10-26/21-18-20/`. All three output files were written. Values:

  | E | success | mean force | mean peak force | mean peak displacement |
  |---|---|---|---|---|
  | 375 | 0.5 | 4.19 | 26.6 | 171.8 |
  | 6000 | 1.0 | 5.59 | 27.3 | 162.3 |

  Two episodes per value is far too few to draw conclusions. This only shows that the pipeline works.
- Both patch files reverse-apply cleanly (`git apply --reverse --check`).
- The full sweep (5 E × 3 seeds × 50 episodes) was run on 2026-10-27, see "Pilot results" above.

## Known limitations
- **`gallbladder_max_displacement` includes the gallbladder moving as a whole, not just stretching.** Lifting the
  gallbladder is part of the task, so the peak is dominated by how far it was lifted (about 160–175 mesh units in the
  smoke test at both E). It is not yet the "stretch" measure of damage the pilot plan asks for. A measure that
  ignores moving as a whole (for example, the largest relative change in tetrahedron edge length from the reference
  shape) would be needed for that.
- The "force" is still `get_internal_force_magnitude()` (sum of internal nodal force norms, scaled), see
  `2026-10-16_tissue_force_metrics.md`. It is a measure of strain inside the tissue, not contact force.
- `post_step_hook` skips the step on which an episode ends (existing behavior, unchanged), so that step's force and
  displacement are not recorded.
- Pre-existing uncommitted changes in this repo are **not** part of this patch (the Oct 16 force-metrics change,
  `lr_scheduler.py`, `train_defaults.yaml` files, and others). The workspace patch is a diff on top of the Oct 16
  version of that file. `../sofa_env/sofa_env/scenes/variable_tissue/` (untracked) is not touched.

## How to revert

Check first without changing anything:
```bash
git apply --reverse --check change_logs/2026-10-26_stiffness_sweep.patch
(cd ../sofa_env && git apply --reverse --check ../movement-primitive-diffusion/change_logs/2026-10-26_stiffness_sweep_sofa_env.patch)
```

Revert only this change and keep the other uncommitted work:
```bash
git apply --reverse change_logs/2026-10-26_stiffness_sweep.patch
(cd ../sofa_env && git apply --reverse ../movement-primitive-diffusion/change_logs/2026-10-26_stiffness_sweep_sofa_env.patch)
```
Revert the workspace file before the Oct 16 patch, if both are being reverted: this patch is on top of it.

Re-apply after a revert:
```bash
git apply change_logs/2026-10-26_stiffness_sweep.patch
(cd ../sofa_env && git apply ../movement-primitive-diffusion/change_logs/2026-10-26_stiffness_sweep_sofa_env.patch)
```

The sofa_env changes can also be undone with `git checkout -- sofa_env/scenes/grasp_lift_touch/` in `../sofa_env`,
because nothing else in those files had changed. If either repo has committed these changes, use
`git revert <commit>` instead.
