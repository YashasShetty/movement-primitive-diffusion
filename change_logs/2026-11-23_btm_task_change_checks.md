# Change log: checks toward 90% safe success at soft E (wider pan, longer episodes, more frequent replanning)

- **Date:** 2026-11-23
- **Base:** the working trees after `2026-11-18_btm_static_ceiling` (both repos still uncommitted)
- **Patch file:** `change_logs/2026-11-23_btm_wider_pan_sofa_env.patch` (`../sofa_env`, the two BTM files below; made
  against copies taken before the edit; `git apply --reverse --check` passes in `../sofa_env`). New files in this repo:
  `logs/run_btm_task_change_check.sh`, `logs/run_btm_B_v3_replan_sweep.sh`.
- **Status:** done. No tested change reaches about 95% feasibility at E 3.8; pan ±75 gives 85% under the cap at E 7.6. See Summary.

## Goal

User goal: 90% **safe** success at low E. The static ceiling (`2026-11-18_btm_static_ceiling.md`) shows that the
current task allows at most about 38–46% (E 3.8) and 71–75% (E 7.6) of the val targets under the cap: the grippers
reach their pan limits (±45°) lifting the sagging sheet. Plan (user approved steps 1 and 2):
1. Does widening the pan range, or a longer episode, raise the ceiling to about 95%?
2. Does replanning more often help the current policy (B v3) at soft E, without retraining?

## Changes (`../sofa_env`)

- `scenes/bimanual_tissue_manipulation/scene_description.py`: new `createScene` argument `gripper_pan_limit`
  (default 45.0, the old hard-coded value): both grippers' pan state limits are ±`gripper_pan_limit`.
- `scenes/bimanual_tissue_manipulation/bimanual_tissue_manipulation_env.py`: with `ActionType.POSITION`, the
  action-space pan limits are taken from `create_scene_kwargs["gripper_pan_limit"]` (default 45), since the env
  requires them to equal the gripper state limits.
- Default behaviour unchanged (checked: limits ±45 without the argument; with 75, state and action limits ±75 and
  the gripper reaches pan ±70).

Quick look (E 3.8, depth −60, after 80 steps): pans ±44 put the markers at y ≈ 13; pans ±70 at y ≈ 19. So the wider
range lifts the markers only about 6 more units at this depth.

## Runs

**Step 1**, `logs/run_btm_task_change_check.sh`, systemd unit `btm-task-change-check`, started 2026-11-23 19:27:
- (a) static ceiling (`scripts/btm_static_ceiling.py`, unchanged) with pan ±75, E 3.8 and 7.6, 89 val targets,
  3 shards each → `outputs/2026-11-23_BTM_task_change_checks/ceiling_pan75/E<E>/`. ±75 first: if the widest
  range does not reach about 95%, ±60 cannot either.
- (b) then DMC alone (`scripts/ilc_btm_expert.py --trials 0 --max-steps 250`), pan ±45 and ±75, E 3.8 and 7.6 →
  `dmc250_pan<PAN>/E<E>/`; success and safe success are read at 150 / 200 / 250 steps from the first-success step.

**Step 2**, `logs/run_btm_B_v3_replan_sweep.sh`, unit `btm-B-v3-replan`, started 2026-11-23 19:33: B v3 final
checkpoint (`model_last_epoch.pth`, epoch 366) with `t_act` 4 and 8 (`+to_change.t_act=N`; trained and swept so far
with t_act 12 = t_pred), E 3.8 and 7.6, seeds 1 and 2, 89 val targets → `outputs/2026-11-23_BTM_B_v3_replan_sweep/tact<N>/E<E>/`.
Compared with `outputs/2026-11-17_BTM_B_v3_last_sweep` (t_act 12). Caveat: the workspace's step budget is rounded up
to whole action sequences (t_act 12: 13 × 12 = 156 steps; t_act 4: 38 × 4 = 152; t_act 8: 19 × 8 = 152), a small
advantage for t_act 12.

The first launch of step 2 failed at once (`to_change={t_act:4}` cannot add a key to the empty struct `to_change: {}`;
fixed to `+to_change.t_act=4`; the config shows `to_change: {t_act: 4}`).

## Milestones

| Time (11-23) | |
|---|---|
| 19:37 | Both running, no errors: 6 ceiling processes (4 targets each done) and the t_act 4, E 3.8 sweep |
| 20:49 | Step 2 done (EXIT 0, all four sweeps). Results below |
| 21:00 | Step 1 at 28–30 of 89 targets per E (slower than estimated, about 3 more hours for the ceiling, then the DMC runs). Partial: pan ±75 holds under the cap 42.9% (E 3.8) and 80.0% (E 7.6) of those targets vs 42.9% and 70.0% at ±45 on the same targets |
| 21:37 | Step 1 at 60 / 62 of 89 targets (faster since step 2 ended). Partial, pan ±75 vs ±45 on the same targets: held under the cap 48.3 vs 43.3% (E 3.8), 85.5 vs 74.2% (E 7.6); held at all 71.7 vs 51.7%, 88.7 vs 77.4% |
| 22:20 | Step 1 (a), the pan ±75 ceiling, done (all 6 processes). Results below. Step 1 (b) DMC 250-step runs started |
| 23:37 | DMC 250-step runs at 40–67 of 89 targets (one process each) |
| 00:50 (11-24) | Step 1 done (EXIT 0, 10 of 10 processes). Results below |

## Results, step 2: B v3 replanning (89 val targets × seeds 1, 2; cap 4.555)

| E | t_act | safe success | success | over cap | median min distance | Δ safe vs t_act 12 (95% CI, paired per target) | targets×seeds gained / lost |
|---|---|---|---|---|---|---|---|
| 3.8 | 12 (2026-11-17) | 18.5 | 18.5 | 46.6 | 4.21 | | |
| 3.8 | 8 | 21.9 | 21.9 | 41.6 | 4.12 | +3.4 (±6.8) | 13 / 7 |
| 3.8 | 4 | 11.2 | 11.8 | 53.4 | 4.56 | −7.3 (±8.8) | 11 / 24 |
| 7.6 | 12 (2026-11-17) | 35.4 | 35.4 | 12.4 | 2.77 | | |
| 7.6 | 8 | 40.4 | 41.6 | 13.5 | 2.71 | +5.1 (±8.3) | 22 / 13 |
| 7.6 | 4 | 34.8 | 38.2 | 24.2 | 2.83 | −0.6 (±11.2) | 27 / 28 |

- t_act 8 is a few points better at both E, within noise; t_act 4 is worse (more over-cap episodes; not investigated, possibly
  because the extra corrections add strain). The step budget is 152 vs 156.
- Replanning more often does not move B v3 toward 90%: it stays at about 20% (E 3.8) and 40% (E 7.6), far below
  the static ceilings. The limit is the policy's demos and the task, not the replanning rate.

## Results, step 1 (a): static ceiling with pan ±75 (89 val targets, cap 4.555)

| | E 3.8 pan ±45 | E 3.8 pan ±75 | E 7.6 pan ±45 | E 7.6 pan ±75 |
|---|---|---|---|---|
| holdable | 46.1 | 69.7 | 75.3 | 89.9 |
| **holdable under the cap** | 38.2 | **43.8** | 70.8 | **85.4** |
| targets gained / lost under the cap vs ±45 | | +5 / −0 | | +13 / −0 |

- E 3.8: the wider range makes 21 more targets holdable, but only 5 under the cap. Of the 50 targets still not held
  under the cap, 23 are holdable only above it (lowest settled p99 median 4.98) and 23 hit a state limit.
- E 7.6: 85% under the cap; of the 13 left, 4 are holdable only above it.
- Wider pan alone does not reach about 95% under the cap at either E. At E 3.8 the strain cap is the main limit.

## Results, step 1 (b): DMC with 250-step episodes (89 val targets, noise-free, trial 0 only)

Success and safe success (successful with peak p99 up to the first success ≤ 4.555) counted at 150 / 200 / 250 steps:

| E | pan | 150 steps | 200 steps | 250 steps |
|---|---|---|---|---|
| 3.8 | ±45 | 33.7 / 29.2 | 47.2 / 34.8 | 55.1 / 40.4 |
| 3.8 | ±75 | 33.7 / 29.2 | 47.2 / 34.8 | 62.9 / 40.4 |
| 7.6 | ±45 | 34.8 / 34.8 | 50.6 / 50.6 | 64.0 / 62.9 |
| 7.6 | ±75 | 34.8 / 34.8 | 49.4 / 49.4 | 61.8 / 59.6 |

(each cell: success / safe success, %)

- The 150-step values match the earlier DMC val runs (33.7 / 29.2 at E 3.8), a consistency check.
- Longer episodes help DMC a lot at E 7.6 (safe 35 → 63%), approaching the static ceiling (71%). At E 3.8 safe rises
  29 → 40%, again near its ceiling (38–44%); the extra successes there are mostly over the cap.
- The wider pan range adds nothing to DMC in 250 steps (identical up to 200 steps; the grippers rarely reach ±45 that soon).
- Note: `ilc_btm_expert.py` runs its 4 offset probe trials even with `--trials 0` (the probe loop does not check
  `--trials`), so `summary.csv` here mixes in probe trials. The table uses trial 0 from `attempts.csv` only. Not fixed.

## Summary

| E | current task (static, under cap) | pan ±75 (static) | 250-step DMC, pan ±45 (safe) |
|---|---|---|---|
| 3.8 | 38.2 | 43.8 | 40.4 |
| 7.6 | 70.8 | 85.4 | 62.9 |

None of the tested changes (wider pan, longer episode, more frequent replanning) brings E 3.8 near 90%; the strain cap
on the targets themselves is the limit there. At E 7.6, wider pan plus longer episodes could bring the ceiling to
about 85%, still short of 95%. Reaching 90% at soft E needs a change to the targets or to the cap (user's call).
