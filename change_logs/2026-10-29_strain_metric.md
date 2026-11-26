# Change log: gallbladder strain metric (step 1 of the stiffness-conditioning plan)

- **Date:** 2026-10-29
- **Base:** the working tree after `2026-10-26_stiffness_sweep` (both repos still uncommitted)
- **Patch files** (exact diff of every change listed here, on top of the 2026-10-26 change):
  - `change_logs/2026-10-29_strain_metric.patch`: changes in this repo
  - `change_logs/2026-10-29_strain_metric_sofa_env.patch`: changes in `../sofa_env` (a separate git repo)
- **Status:** uncommitted working-tree changes in both repos

## Goal

The pilot sweep (`2026-10-26_stiffness_sweep.md`) showed that the force metric, `get_internal_force_magnitude()`, is
flat (peak about 21) across a 16× range of E, so it cannot support a safety claim. This change adds a deformation
measure that ignores the gallbladder moving as a whole: the **strain of the tetrahedron edges** relative to the settled
shape. Then it re-runs the sweep of the frozen policy to measure it. Nothing is retrained.

## Definition

For every unique edge of the gallbladder's tetrahedral volume mesh (1792 edges, 367 nodes):

    strain = (current length - settled length) / settled length

"Settled" is the shape after the settle steps in `reset`, the same reference as `gallbladder_max_displacement`. So
strain is 0 at the start of every episode, and the sag under gravity during settling (larger for softer tissue) is
not counted. Moving or rotating the gallbladder without deforming it gives 0. Two values per step:

| info key | meaning |
|---|---|
| `gallbladder_max_strain` | the single most stretched edge |
| `gallbladder_p99_strain` | 99th percentile over all edges (the 18 most stretched edges are above it). Less sensitive to one badly shaped element, and the one to use for thresholds |

Only stretch counts (no absolute value), because tearing is caused by stretch. Strain has no units. The mesh is not
calibrated to real tissue, so absolute values are not comparable with tissue failure strains from the literature,
only with each other.

**Stress estimate.** With Poisson ratio 0 (as in this scene), linear elastic stress is about E × strain. The plots show
E × strain relative to 1× as a stand-in for the elastic force that the net nodal force metric does not capture.

## Files changed

### sofa_env (separate repo)

#### 1. `sofa_env/scenes/grasp_lift_touch/grasp_lift_touch_env.py`
- `reset`: after storing the settled positions, builds the unique edges from
  `gallbladder.topology_container.tetrahedra` (6 edges per tetrahedron, deduplicated) and stores
  `self.gallbladder_edges` and `self.gallbladder_reference_edge_lengths`.
- `_get_info`: new keys `gallbladder_max_strain` and `gallbladder_p99_strain` (see above).

### movement-primitive-diffusion

#### 2. `movement_primitive_diffusion/workspaces/grasp_lift_touch/grasp_lift_touch_vector_workspace.py`
- `post_step_hook`: records both strains per step (`hook_values["gallbladder_max_strains"]`,
  `hook_values["gallbladder_p99_strains"]`).
- `test_agent`: new scalar metrics (also logged to wandb during training, added to `get_result_dict_keys`):

  | Key | Meaning |
  |---|---|
  | `max_gallbladder_strain` | max edge strain over all steps of all episodes |
  | `mean_peak_gallbladder_strain` | per episode the peak of the max edge strain, averaged over episodes |
  | `mean_peak_gallbladder_p99_strain` | per episode the peak of the p99 strain, averaged over episodes |

- `episode_metrics`: new per-episode arrays `peak_gallbladder_strain` and `peak_gallbladder_p99_strain` (so they end
  up as columns in `episodes.csv`), and `gallbladder_strains`, the per-step **max** edge strain with shape
  `(num_trajectories, time_limit)`.

#### 3. `scripts/stiffness_sweep.py`
- Also writes `gallbladder_strains.npz` (per-step max edge strain per (young_modulus, seed), key `E<value>_seed<seed>`,
  NaN after the episode ended), next to `tissue_forces.npz`.
- The per-evaluation log line shows `mean_peak_gallbladder_strain` instead of `mean_peak_gallbladder_displacement`.

#### 4. `scripts/plot_stiffness_sweep.py`
Two new plots, made only when the sweep has the strain columns (older sweep outputs still get plots 1-5):
- `6_peak_strain.png`: left, the mean per-episode peak strain (p99 and most stretched edge) over E. Right, E × p99
  strain relative to 1× (log), with the line it would follow if the strain were the same at every E.
- `7_strain_distribution.png`: left, box plots of the per-episode peak p99 strain per E, split into successful and
  failed episodes. Right, the share of episodes whose peak p99 strain crosses the strain threshold.
- New option `--strain-threshold`. The default is the 95th percentile of the per-episode peak p99 strain at the
  reference E, the same rule as the force threshold.
- `summary.json` gets `strain_threshold` and per E: `mean_peak_p99_strain`, `median_peak_p99_strain`,
  `p95_peak_p99_strain`, `mean_peak_max_strain`, `stress_estimate_relative_to_1x`, `strain_episode_crossing_rate`,
  `mean_peak_p99_strain_successful`, `mean_peak_p99_strain_failed`.

#### 5. `scripts/plot_stiffness_sweep_episodes.py`
- When the sweep has the strain column, adds a third panel with the per-episode peak p99 strain (same style as the
  force panels). The figure is then 14 × 11.5 in instead of 14 × 8.5.
- This script itself (from 2026-10-27) is not in any earlier patch. This patch only has the strain-panel change.

## Diagnosis before the sweep

A single policy episode per E (seed 1, 2 envs), with the full edge-strain field saved at the step of peak strain
(throwaway script, not committed):

| E | success | peak edge strain | p50 / p90 / p99 over edges | edges > 0.5 strain |
|---|---|---|---|---|
| 375 | 1/2 | 6.2, 9.6 | 0.06–0.10 / 0.65–0.85 / 2.2 | 16–23% |
| 6000 | 2/2 | 4.5, 6.0 | 0.05 / 0.44–0.46 / 1.1–1.5 | 8% |

- Strain is 0 in the first 50 steps, rises during LIFT (about steps 100-200) and then stays high until the episode
  ends in TOUCH.
- The most stretched edges are about 10 mesh units from the nodes that are held to the liver by rest-shape springs
  (stiffness 1e4), and their nodes moved about 115–145 units (the gallbladder is about 82 × 52 × 48). So the strain
  sits in the "neck" between the grasped part, which is lifted, and the part held to the liver.
- The gripper holds the tissue with springs of stiffness 1e9 and the liver attachment uses 1e4. The FEM's own
  stiffness on this mesh is of the order of E × edge length ≈ 1e4. So the loading is mostly set by where the tools move
  (displacement-controlled): stiffer tissue strains somewhat less (it spreads the lift over the whole body), but by
  much less than 16×, and the stress (≈ E × strain) grows strongly with E. That is the opposite of what the flat
  force metric suggested.
- Random actions without a grasp give strains below 0.001, so the measure is not noise.

## Results (2026-10-30)

Full sweep: 5 E × 3 seeds × 50 episodes (750 episodes), same frozen checkpoint (epoch 2700), output in
`outputs/2026-10-29_strain_sweep/` (plots in `plots/`, per-episode plots in `plots/per_episode/`). The strain
threshold is 2.32, the p95 of per-episode peak p99 strain at 1×.

| E | success | mean peak force | mean peak p99 strain | mean peak max strain | E × strain (rel. 1×) | episodes > strain threshold | median peak p99 strain, successful / failed |
|---|---|---|---|---|---|---|---|
| 375 (0.25×) | 84.0% ± 9.1 | 22.4 | 2.11 | 8.84 | 0.29 | 22.7% | 2.01 / 2.27 |
| 750 (0.5×) | 91.3% ± 0.9 | 21.0 | 1.98 | 8.36 | 0.54 | 15.3% | 1.93 / 2.10 |
| 1500 (1×) | 94.7% ± 3.4 | 21.6 | 1.83 | 7.94 | 1.00 | 5.3% | 1.81 / 1.95 |
| 3000 (2×) | 82.0% ± 5.9 | 21.8 | 1.58 | 6.84 | 1.73 | 0% | 1.53 / 1.55 |
| 6000 (4×) | 58.7% ± 7.7 | 21.3 | 1.23 | 5.48 | 2.70 | 0% | 1.24 / 1.18 |

(± is the std over the 3 seeds.) The success rates match the 2026-10-26 sweep within 3 points at every E, so the
added metric did not change the behavior.

- **Strain changes with E, and force does not.** Peak p99 strain falls steadily from 2.11 to 1.23 as E goes up, while
  the peak force stays at 21–22. Per episode, peak force and peak strain are uncorrelated at every E (Pearson r between
  -0.13 and 0.02). This confirms that `get_internal_force_magnitude()` does not measure how much the tissue is
  deformed.
- **Strain drops by only 1.7× over a 16× range of E.** So the loading is mostly displacement-controlled: the policy
  makes the same motion whatever the stiffness, and the tissue follows. As a result, the stress estimate (E × strain)
  rises about 9×, from 0.29 to 2.70 relative to 1×, close to the "same strain" line.
- **There are two kinds of risk, at opposite ends.** Soft tissue is overstretched: 23% of episodes at 0.25× cross the
  strain threshold, against 5% at 1×. Stiff tissue is highly loaded but not overstretched: no strain crossings, and
  2.7× the stress at 4×. Which one counts as "unsafe" depends on whether the damage criterion is strain or stress.
  That has to be decided before the next step.
- **At E ≤ 1500, failed episodes stretch the tissue more** than successful ones (median 2.27 vs 2.01 at 0.25×). At
  E ≥ 3000 there is no difference. So on soft tissue, the failures are also the higher-strain episodes.

## How to run

Set up the environment as in `change_logs/2026-10-17_sofa_env_in_mpd.md`, then:
```bash
export WANDB_MODE=disabled
python scripts/stiffness_sweep.py \
  config=outputs/2026-10-17/14-50-35/.hydra/config.yaml \
  weights=wandb/offline-run-20261017_145215-qw2keiph/files/best_model.pth \
  hydra.run.dir=outputs/2026-10-29_strain_sweep
python scripts/plot_stiffness_sweep.py --result-dirs outputs/2026-10-29_strain_sweep \
  --out-dir outputs/2026-10-29_strain_sweep/plots
python scripts/plot_stiffness_sweep_episodes.py --result-dirs outputs/2026-10-29_strain_sweep \
  --out-dir outputs/2026-10-29_strain_sweep/plots/per_episode
```

## Verification
- **Env check** (no policy, random actions, seed 1): strain is exactly 0 after `reset`, and below 0.001 after 60
  random steps at E = 375 and E = 6000, i.e. without a grasp the tissue barely stretches.
- **Smoke test of the sweep**, exit code 0: `"young_moduli=[375,6000]" "seeds=[1]" num_trajectories=2
  num_parallel_envs=2`, output in `outputs/2026-10-29/23-23-14/`. All four output files were written, and the new
  columns `peak_gallbladder_strain` and `peak_gallbladder_p99_strain` are in `episodes.csv`.
- **Plots:** both plotting scripts ran on the smoke-test output (plots 1-7, strain panel present) and on the old
  `outputs/2026-10-26_stiffness_sweep` output (plots 1-5, no strain panel, no error).
- Both patch files reverse-apply cleanly (`git apply --reverse --check`).

## Known limitations
- Absolute strain values are in uncalibrated sim units. They are only good for comparing policies and stiffness values
  in this scene, not for "safe/unsafe" in the clinical sense. The threshold is relative (p95 of the policy at 1×).
- The settled shape is the reference, not the stress-free rest shape. At low E the settled shape already has some
  stretch from gravity, which is not counted.
- `gallbladder_strains.npz` stores the per-step **max** edge strain, while the per-episode columns and thresholds use
  the p99. The step-level series is noisier than the episode values.
- Strain is a mesh-level measure. With 1792 edges on a coarse mesh, the max edge is sensitive to single elements,
  which is why p99 is the main metric.
- Only stretch is measured, not compression or shear in the element.

## How to revert

This patch is on top of the 2026-10-26 one. Revert this one first if you revert both.

Check first without changing anything:
```bash
git apply --reverse --check change_logs/2026-10-29_strain_metric.patch
(cd ../sofa_env && git apply --reverse --check ../movement-primitive-diffusion/change_logs/2026-10-29_strain_metric_sofa_env.patch)
```

Revert:
```bash
git apply --reverse change_logs/2026-10-29_strain_metric.patch
(cd ../sofa_env && git apply --reverse ../movement-primitive-diffusion/change_logs/2026-10-29_strain_metric_sofa_env.patch)
```

Re-apply after a revert:
```bash
git apply change_logs/2026-10-29_strain_metric.patch
(cd ../sofa_env && git apply ../movement-primitive-diffusion/change_logs/2026-10-29_strain_metric_sofa_env.patch)
```
