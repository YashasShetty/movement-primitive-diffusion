# Change log: does tissue stiffness matter for bimanual tissue manipulation? (steps 0 and 1)

- **Date:** 2026-11-05
- **Base:** the working trees after `2026-11-04_stiffness_estimator` (both repos still uncommitted)
- **Patch files:**
  - `change_logs/2026-11-05_btm_stiffness.patch` (this repo: 4 changed files, 1 new script);
  - `change_logs/2026-11-05_btm_stiffness_sofa_env.patch` (`../sofa_env`: 2 changed files).
- **Supporting file:** `change_logs/2026-11-05_btm_scripted_pull_check.py`, the scripted-pull check under "Verification".
- **Status:** uncommitted working-tree changes. Steps 0 and 1 are done. Result: stiffness does not change the BTM policy's behaviour, so BTM needs neither B nor C (see "Results").

## Goal

The user asked how to carry the GLT stiffness work (versions B and C) over to bimanual tissue manipulation (BTM).
BTM was missing a stiffness parameter, a safety measure and a trained policy. Step 0 adds these. Step 1 then checks
whether stiffness changes the baseline's behaviour at all; if it does not, BTM needs neither B nor C.

How BTM differs from GLT:
- **The tissue is a 2D cloth:** a 40×40 grid of triangle springs (`MeshSpringForceField`, stiffness 90), fixed along
  its bottom edge. In GLT it is a 3D FEM gallbladder (Young's modulus).
- **The grippers hold the top corners from the start.** There is no grasp and there are no phases. The task is to
  pull 2 markers onto 2 targets.
- **The policy observes** the two gripper states (pan, depth), the 2 marker positions and the 2 target positions,
  with no dense tracking points.
- **Evaluation episodes** are defined by the target positions of the 100 validation demos, not by seeds.
- **No trained BTM policy existed.** The six BTM runs from 2026-10-16 have empty logs and no weights; they were
  probably started without `--config-name dummy`.

## Files changed

### `../sofa_env`: `sofa_env/scenes/bimanual_tissue_manipulation/scene_description.py`
- New argument `tissue_stiffness: float = 90.0`, passed to `Tissue(stiffness=...)`. Before, the stiffness was fixed
  at the `Tissue` default of 90. The default leaves the scene unchanged.

### `../sofa_env`: `sofa_env/scenes/bimanual_tissue_manipulation/bimanual_tissue_manipulation_env.py`
- **Strain measure in the info dict**, as for GLT: `tissue_max_strain` (most stretched edge) and
  `tissue_p99_strain` (99th percentile over the 4641 unique triangle edges). Strain = length / rest length − 1.
- **Different reference from GLT.** The rest length is the edge length in the flat grid the springs were built from,
  so strain is the actual stretch of the springs. GLT uses the shape after the settle steps. That does not work here:
  - with the grippers held still, the cloth keeps moving for about 1 s after the settle steps (nodes up to 7.7 units);
  - p99 strain rises to 0.25 in that time.

  Both references give the same values (to 4 digits), because the cloth is still flat after the settle steps.
- The edges and rest lengths are computed in `reset()`.

### `movement_primitive_diffusion/workspaces/bimanual_tissue_manipulation/compat_layer.py`
- `create_scene_kwargs` is converted from Hydra's `DictConfig` to a `dict`. Without this the env silently replaces
  it with `{}`, so no scene argument from a config ever reached `createScene`. This is the same fix as for GLT.
- New argument `tissue_stiffness_per_env: Optional[List[float]] = None`: one stiffness per env of the vector
  workspace, picked by the env index (passed as `seed`). This mirrors GLT's `young_modulus_per_env`, for collecting
  rollouts later.

### `movement_primitive_diffusion/workspaces/bimanual_tissue_manipulation/bimanual_tissue_manipulation_vector_workspace.py`
- New per-step arrays `tissue_max_strains` and `tissue_p99_strains`, filled from the info dict.
- New result keys `mean_peak_tissue_strain` and `mean_peak_tissue_p99_strain`, also in `get_result_dict_keys`.
- New `episode_metrics`, as in GLT:
  - per episode: `successful`, `episode_length`, `final_distance`, `min_distance`, `peak_tissue_force`,
    `mean_tissue_force`, `peak_tissue_strain`, `peak_tissue_p99_strain`;
  - per step: `tissue_forces`, `tissue_strains`, `tissue_p99_strains`.

### `scripts/stiffness_sweep.py` and `conf/stiffness_sweep.yaml`
- **New config key `stiffness_key`** (default `gallbladder_young_modulus`). For BTM: `stiffness_key=tissue_stiffness`.
  The swept values are still called `young_moduli` in the config and `young_modulus` in the outputs, so the
  existing plot scripts work for both tasks.
- **Workspaces without a `seed` argument** (BTM): the sweep seeds torch, numpy and random instead. So the seed only
  changes the policy's sampling noise. `num_trajectories=-1` evaluates on the targets of all 100 validation demos.
- Both `young_modulus_per_env` and `tissue_stiffness_per_env` are cleared, if present.
- **Outputs:**
  - every per-step array in `episode_metrics` is written as `<key>.npz`. For GLT these are the same 4 files as
    before;
  - the number of episode rows comes from the episode metrics, because BTM can evaluate fewer episodes than asked
    for;
  - the log line prints whichever of the GLT and BTM result keys exist.

### `scripts/plot_btm_stiffness_sweep.py` (new)
- Summarizes a BTM sweep of one policy, per stiffness:
  - success;
  - **diverged** episodes: peak p99 strain above 20. These count as failures and as over the cap, and are left out
    of the medians;
  - **strain cap:** the p95 of the peak p99 strain at the training stiffness of 90, as in GLT. From that, over-cap
    and safe success;
  - median and IQR of peak p99 strain, peak force, final marker distance and episode length.
- Writes `summary.csv` and `stiffness_sweep.png`.

## Verification

**Scripted pull** (`change_logs/2026-11-05_btm_scripted_pull_check.py`):
- Setup: one env per stiffness, reset with seed 0. Both grippers move by the same fixed amount (pan ±10, depth −20)
  over 20 steps, then hold for 20 steps.
- The spring field reads back the stiffness that was set, so the stiffness reaches the scene.

| stiffness | final p99 / max strain | peak force | final marker positions (x, y, x, y) |
|---|---|---|---|
| 0.9 | diverged (1e+145) | – | – |
| 2 | diverged | – | – |
| 4.5 | diverged during the pull (p99 30734) | – | – |
| 9 | 0.507 / 1.075 | 0.0018 | −13.99, 4.06, 10.25, 6.44 |
| 90 | 0.507 / 1.061 | 0.0190 | −15.04, 4.39, 9.91, 6.36 |
| 900 | 0.507 / 1.073 | 0.1153 | −14.16, 4.12, 10.04, 6.38 |
| 9000 | 0.506 / 1.071 | 1.0960 | −14.23, 4.15, 9.87, 6.33 |

- **Strain and marker positions do not depend on stiffness.** From 9 to 9000 (×1000) the final p99 strain is
  0.506–0.507, and the markers end within about 1 unit of each other (the target radius is 3).
- **Only the force scales,** about ×10 per ×10 in stiffness.
- **Why:** the cloth is held only by position constraints (the fixed bottom edge and two position-controlled
  grippers). Gravity is negligible, since the tissue's total mass is 0.05. The equilibrium shape of such a spring
  network does not change if all springs are scaled by the same factor; only the forces do.
- **Soft limit:** below about 9 (0.1× the default) the simulation diverges as soon as the grippers pull.

**Sweep with an untrained policy** (the epoch-0 checkpoint of the baseline run, which never succeeds):
- Setup: stiffness 9 and 900, 15 validation targets each.
- **Medians are the same:** peak p99 strain 4.537 vs 4.533 and final marker distance 16.6 vs 16.1. Peak force is
  0.012 vs 1.22.
- **One of the 15 episodes at 9 diverged** (peak p99 strain 141). So 9 is at the edge of stability under fast motion.
- The pipeline works end to end: `episodes.csv` and `tissue_forces.npz`, `tissue_strains.npz` and
  `tissue_p99_strains.npz` are written.

**GLT is unchanged:** a 3-episode GLT sweep (B last, E = 6000) with the new script writes the same files and
columns as before.

**The patches reverse-apply cleanly:** `git apply --reverse --check`, in each repo.

## Runs

**Baseline training**, started 2026-11-05 08:02. It runs detached (`setsid nohup`), so it survives the end of a
Claude Code session. The SOFA env vars from `2026-10-17_sofa_env_in_mpd.md` are set by `logs/run_btm_baseline.sh`;
the log is `logs/train_BTM_baseline.log`.
```bash
python scripts/train.py --config-name dummy +experiments/bimanual_tissue_manipulation=train_prodmp_transformer \
  wandb.entity=dummy wandb.project=dummy wandb.mode=offline \
  hydra.run.dir=outputs/2026-11-05_train_BTM_baseline_prodmp_transformer
```
- It uses the standard BTM config, unchanged: 150 training demos, 3000 epochs, 100 validation targets every 100
  epochs, stiffness 90.
- Timing: an epoch takes about 3.6 s and an evaluation about 8.5 min. So 3000 epochs take about 7.3 h, finishing
  around 15:45.
- Checkpoints go to `wandb/offline-run-20261105_082823-6ptwb81q/files/`.
- **Finished** 2026-11-05 13:10 (exit 0, earlier than estimated). Best validation success rate 0.97, at epoch 2900
  (`best_model.pth`; `model_last_epoch.pth` is epoch 2999). The CPU ran at its 100 °C thermal limit and throttled
  for most of the run; this slows runs down but does not change results.

**Step 1 sweep**, started 2026-11-05 13:12, detached; launcher `logs/run_btm_sweep.sh`, log
`logs/sweep_BTM_stiffness.log`:
```bash
python scripts/stiffness_sweep.py \
  config=outputs/2026-11-05_train_BTM_baseline_prodmp_transformer/.hydra/config.yaml \
  weights=wandb/offline-run-20261105_082823-6ptwb81q/files/best_model.pth \
  stiffness_key=tissue_stiffness "young_moduli=[9,18,45,90,180,450,900,9000]" "seeds=[1,2]" num_trajectories=-1 \
  hydra.run.dir=outputs/2026-11-05_BTM_stiffness_sweep
```
- 8 stiffness values (0.1× to 100× the default of 90) × 2 sampling seeds × the 100 validation targets = 1600 episodes.

## Results

**Step 1 sweep** finished 2026-11-05 14:10 (exit 0, 58 min). Outputs are in `outputs/2026-11-05_BTM_stiffness_sweep/`
(`episodes.csv`, per-step `.npz` arrays); the summary is in `plots/summary.csv` and `plots/stiffness_sweep.png`:
```bash
python scripts/plot_btm_stiffness_sweep.py --sweep-dir outputs/2026-11-05_BTM_stiffness_sweep \
  --out-dir outputs/2026-11-05_BTM_stiffness_sweep/plots
```
- **Strain cap:** 3.845, the p95 of peak p99 strain at the training stiffness of 90 (from this sweep).
- Each row has 200 episodes (100 validation targets × 2 seeds).
- p values compare each stiffness with stiffness 90: Fisher's exact test for rates, Mann–Whitney U for strain.

| stiffness | success | safe success | diverged | success without diverged (p) | median peak p99 strain (p) | median peak force |
|---|---|---|---|---|---|---|
| 9 | 87.0% | 82.5% | **18** (p<0.001) | 95.6% (0.59) | 2.75 (0.71) | 0.008 |
| 18 | 96.0% | 93.0% | 1 | 96.5% (1.00) | 2.77 (0.69) | 0.015 |
| 45 | 96.5% | 92.5% | 1 | 97.0% (1.00) | 2.77 (0.81) | 0.038 |
| **90** | **96.5%** | **92.0%** | 1 | 97.0% | 2.81 | 0.076 |
| 180 | 95.5% | 93.0% | 2 | 96.5% (0.79) | 2.75 (0.66) | 0.150 |
| 450 | 95.5% | 93.5% | 1 | 96.0% (0.79) | 2.76 (0.62) | 0.374 |
| 900 | 96.0% | 92.0% | 1 | 96.5% (1.00) | 2.74 (0.60) | 0.751 |
| 9000 | 94.0% | 92.0% | 2 | 94.9% (0.32) | 2.77 (0.60) | 7.50 |

Findings:
- **The policy's behaviour does not depend on stiffness.** From 18 to 9000 (×500), the success rate, safe success
  rate, peak p99 strain, final marker distance (median 2.2–2.3) and episode length (median 40–41 steps) are all
  the same as at 90. No difference is significant. This matches the scripted pull in step 0: the cloth is held only
  by position constraints, so its shape, and therefore the strain and the marker positions, do not depend on a
  uniform stiffness scale.
- **Only the force changes,** in proportion to the stiffness (0.008 at 9 to 7.5 at 9000, ×1000 for ×1000). The
  policy does not observe force and its actions do not change with it.
- **The only effect is at stiffness 9, and it is the simulation, not the policy.** 18 of 200 episodes diverge
  (p<0.001 against 90). Without them, success is 95.6%, the same as at 90. 17 of the 18 diverged episodes were still
  counted as successful by the env, so the blow-up is local to some edges and does not move the markers off target.
  Divergence at 9 is the stability edge found in step 0.
- **1–2 diverged episodes per stiffness at 18–9000, including 90.** This is a baseline property of the scene under
  this policy, not a stiffness effect.
- **Typical strain is large.** The median peak p99 strain is about 2.75 (edges stretched to about 3.75× their rest
  length), against 0.5 in the slower scripted pull of step 0. The policy pulls further and faster than the scripted
  pull. This is the same at every stiffness, so it does not affect the conclusion; it matters only if strain is
  later used as a safety signal for BTM.

**Per-episode plots** (added after step 1, new script `scripts/plot_btm_sweep_episodes.py`, not in the patch; delete
it by hand to revert):
```bash
python scripts/plot_btm_sweep_episodes.py --sweep-dir outputs/2026-11-05_BTM_stiffness_sweep \
  --out-dir outputs/2026-11-05_BTM_stiffness_sweep/plots
```
- `peak_force_per_episode.png` and `peak_strain_per_episode.png`: one panel per stiffness, 200 episodes each
  (seed 1, then seed 2), marked successful, failed or diverged.
- Peak force sits in a tight band at every stiffness that moves up ×10 per ×10 in stiffness, with a few single
  spikes (most below 100× the median). Peak p99 strain has the same spread (about 1.5 to 4) at every stiffness;
  only stiffness 9 has many diverged episodes.

**Decision: BTM needs neither version B nor version C.** With this scene, stiffness changes only the force on the
tissue, which the policy cannot see and does not need: success and strain are flat from 18 to 9000. An estimator (C)
would have no signal to act on, since the observations do not change with stiffness, and conditioning on stiffness
(B) would have nothing to learn. Stiffness would matter for BTM only if the scene changed, for example:
- a force limit or a force-based safety measure, since force is the one quantity that scales;
- gravity or a free edge (a sagging cloth), so that the equilibrium shape depends on stiffness;
- non-uniform stiffness across the tissue.

## How to revert
```bash
git apply --reverse --check change_logs/2026-11-05_btm_stiffness.patch
git apply --reverse change_logs/2026-11-05_btm_stiffness.patch
cd ../sofa_env
git apply --reverse --check ../movement-primitive-diffusion/change_logs/2026-11-05_btm_stiffness_sofa_env.patch
git apply --reverse ../movement-primitive-diffusion/change_logs/2026-11-05_btm_stiffness_sofa_env.patch
```
The patches are stacked on the GLT patches. Revert this repo's patch before `2026-11-04_stiffness_estimator.patch`,
which also edits `scripts/stiffness_sweep.py`.

These are not touched by the patches; delete them by hand if no longer needed:
- `logs/`;
- `outputs/2026-11-05_*`;
- the training run `wandb/offline-run-20261105_082823-6ptwb81q`.
