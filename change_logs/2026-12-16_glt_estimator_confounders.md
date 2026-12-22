# 2026-12-16 — GLT version C estimator under confounders (steps 0 and 1)

Question: does the version C stiffness estimator (`outputs/2026-11-04_stiffness_estimator/estimator.npz`) stay accurate when attachment stiffness, geometry or loading change independently of tissue E? Evaluation only, no fixes (user's instruction).

## Code changes
- `sofa_env` GLT scene (`sofa_objects/gallbladder.py`, `scene_description.py`): new createScene args `gallbladder_poisson_ratio`, `gallbladder_attachment_stiffness`, `gallbladder_attachment` (default / small / large patch), `gallbladder_total_mass`, `gallbladder_damping`, `gallbladder_scale` (scales about the rest centroid; the liver is no longer scaled with it). Defaults reproduce the old scene exactly (replay check: max tracking-point diff 0.0 over 272 steps). Patch: `2026-12-16_glt_estimator_confounders_sofa_env.patch`.
- `workspaces/grasp_lift_touch/compat_layer.py`: `gripper_motion_scale` (default 1). Patch: `2026-12-16_glt_estimator_confounders.patch`. Note: with absolute POSITION targets this is nearly a no-op (the scaled step reaches the same target a step later); a real "pull harder/softer" test needs a different design.
- New, no patch: `scripts/estimator_confounder_replay.py` (step 0), `scripts/estimator_confounder_rollouts.py` (step 1, resumable), `scripts/estimator_confounder_analysis.py`, `logs/run_glt_estimator_confounders_step{0,1}.sh`.

## Step 0 — open-loop replay of one B-last episode (`outputs/2026-12-16_glt_estimator_confounders/step0/replay.csv`)
Mean tracking-point shift vs default (E ×0.5 gives 0.93, E ×2 gives 2.38): scale ×0.9 / ×1.1 6.2 / 4.7; attach area small / large 6.2 / 3.1; attach stiffness ×0.25 / ×0.5 / ×2 / ×4 4.2 / 2.4 / 1.0 / 1.6; Poisson 0.45 / 0.3 2.7 / 1.2; damping ×2 0.73. Dropped from step 1 (shift 0.01–0.09, far under tracking noise σ 2): mass ×0.5 / ×2, damping ×0.5, gripper motion ×0.8 / ×1.2.

## Step 1 — closed-loop B last (true E), 12 settings × E 375/1500/6000 × 30 eps
Rollouts: `data/grasp_lift_touch_rollouts/estimator_confounders_B_last`. Analysis: `outputs/2026-12-16_glt_estimator_confounders/step1/`. Estimator applied offline (σ 2 noise, paired seeds). All 1080 episodes reached TOUCH. Values at the first TOUCH step; bias = geometric-mean predicted/true; pass = median factor < 1.5 and p90 < 2.

| setting | bias | median factor | p90 factor | within 2 std | B success / safe |
|---|---|---|---|---|---|
| default | 0.96 | 1.07 | 1.26 | 98% | 90 / 86% |
| damping ×2 | 0.90 | 1.12 | 1.65 | 80% | 83 / 74% |
| Poisson 0.3 | 1.23 | 1.23 | 1.59 | 70% | 74 / 72% |
| Poisson 0.45 | 1.82 | 1.82 | 2.85 | 8% | 56 / 54% |
| attach stiff ×0.25 | 3.43 | 3.43 | 4.15 | 0% | 67 / 67% |
| attach stiff ×0.5 | 1.91 | 1.91 | 2.23 | 11% | 69 / 69% |
| attach stiff ×2 | 0.55 | 1.80 | 2.19 | 12% | 91 / 80% |
| attach stiff ×4 | 0.36 | 2.75 | 4.26 | 3% | 87 / 68% |
| attach area small | 10.05 | 10.05 | 21.0 | 0% | 13 / 13% |
| attach area large | 0.14 | 7.07 | 11.3 | 0% | 82 / 40% |
| scale ×0.9 | 0.46 | 2.16 | 2.97 | 17% | 70 / 41% |
| scale ×1.1 | 2.00 | 2.00 | 2.55 | 0% | 90 / 90% |

Passes: default, damping ×2, Poisson 0.3. Everything else fails. Direction: looser attachment (softer, smaller patch), larger organ and higher Poisson read as stiffer tissue; tighter attachment and smaller organ read as softer. Predicted std stays ×1.06–1.24 everywhere, so the estimator is confidently wrong. B also loses success / safe success under several confounders even with the true E, so C's degradation will mix estimator error and policy brittleness (closed-loop C, step 2, not run).

## Run issues
- `test_agent` always calls `log_video`, which needs a Hydra run; outside Hydra it raised and the non-daemon env workers hung the script. The rollout script now disables `log_video` and terminates workers on exceptions.
- Each cell leaks some file descriptors from the async vector env even after `workspace.close()`. Under the default systemd limit (1024) the run died at cell 29 (~04:00) and hung. Relaunched with `-p LimitNOFILE=65536`; it resumed and finished 08:18 (EXIT 0, 36/36 cells). First-run log: `logs/glt_estimator_confounders_step1_part1.log`.
