# 2026-12-22 — GLT estimator confounders: version C and baseline in closed loop

## What
The same 12 one-at-a-time scene settings × true E 375/1500/6000 × 30 episodes as step 1 (B with true E,
`data/grasp_lift_touch_rollouts/estimator_confounders_B_last`), now run with:
- **Version C**: B last (epoch 600) with E replaced by the estimator
  (`outputs/2026-11-04_stiffness_estimator/estimator.npz`, tracking noise σ = 2, recomputed every step, no reveal phase).
  Data: `data/grasp_lift_touch_rollouts/estimator_confounders_C`.
- **Baseline**: 17 Oct checkpoint (`wandb/offline-run-20261017_145215-qw2keiph/files/best_model.pth`, epoch 2700).
  Data: `data/grasp_lift_touch_rollouts/estimator_confounders_baseline`.

Same workspace seeds as step 1, so episodes pair one-to-one by trajectory_index.
Safe = success and peak p99 edge strain ≤ 2.32.

## Files
- `scripts/estimator_confounder_rollouts.py`: added `--estimator-path`, `--estimator-noise`
  (patch: `2026-12-22_glt_confounders_C_baseline.patch`, made from the pre-edit copy).
- `scripts/estimator_confounder_C_baseline_analysis.py` (new): cells.csv, table.csv, table_success.csv, error_vs_cost.png
  in `outputs/2026-12-22_glt_confounders_C_baseline/`.
- `logs/run_glt_confounders_C_baseline.sh` (new), log `logs/glt_confounders_C_baseline.log`.
- Run: systemd unit glt-conf-C-baseline, 22 Dec 02:10 → 23:14, EXIT 0, 72/72 cells.

## Results (safe success %, E 375 / 1500 / 6000)

| setting | C estimate at TOUCH, % of true | baseline | B (true E) | C (estimate) | C − B, 90 ep |
|---|---|---|---|---|---|
| default | 96 / 102 / 98 | 73 / 77 / 43 | 80 / 93 / 83 | 77 / 97 / 87 | +1 |
| attach stiffness ×0.25 | 343 / 394 / 326 | 80 / 63 / 47 | 93 / 63 / 43 | 93 / 77 / 67 | +12 |
| attach stiffness ×0.5 | 184 / 203 / 198 | 83 / 83 / 43 | 87 / 77 / 43 | 87 / 90 / 63 | +11 |
| attach stiffness ×2 | 69 / 60 / 49 | 53 / 77 / 83 | 63 / 80 / 97 | 70 / 80 / 90 | 0 |
| attach stiffness ×4 | 55 / 38 / 26 | 63 / 70 / 83 | 47 / 87 / 70 | 53 / 63 / 87 | 0 |
| small patch | 1998 / 990 / 461 | 30 / 17 / 10 | 10 / 13 / 17 | 37 / 10 / 27 | +11 |
| large patch | 21 / 9 / 13 | 7 / 40 / 83 | 3 / 40 / 77 | 3 / 27 / 80 | −3 |
| damping ×2 | 73 / 97 / 95 | 73 / 77 / 57 | 53 / 90 / 80 | 87 / 97 / 77 | +12 |
| organ size ×0.9 | 64 / 38 / 44 | 10 / 33 / 33 | 7 / 50 / 67 | 0 / 63 / 53 | −2 |
| organ size ×1.1 | 250 / 202 / 161 | 87 / 97 / 63 | 97 / 97 / 77 | 77 / 97 / 87 | −3 |
| Poisson 0.3 | 153 / 136 / 109 | 80 / 80 / 40 | 60 / 83 / 73 | 63 / 80 / 60 | −4 |
| Poisson 0.45 | 292 / 189 / 155 | 77 / 63 / 50 | 63 / 43 / 57 | 60 / 43 / 73 | +4 |
| **mean of 36 cells** | | **59** | **63** | **66** | **+3** |

- Estimator error vs C − B: Spearman ρ = 0.03 (|log error|, p = 0.85); ρ = 0.26 (signed, p = 0.13). No relation.
- Paired episodes: 120 safe for B only vs 155 safe for C only (sign test p = 0.04, pooled over 36 cells).
- Cells at paired p < 0.05 (36 tests, about 2 expected by chance): C worse at attach ×4 E1500 (8 vs 1) and
  size ×1.1 E375 (6 vs 0); C better at damping ×2 E375 (1 vs 11) and small patch E375 (1 vs 9).
- The estimate C reads at TOUCH matches the offline step 1 estimate (same estimator, same seeds), so the estimator's
  confounder errors (e.g. ×20 on the small patch, ÷10 on the large patch) are fully present in closed loop.
- The settings that hurt (small patch, large patch, organ size ×0.9) hurt baseline, B and C alike — they are scene
  difficulty, not estimator error.
- Plain-success table: `table_success.csv`; same pattern.

## Not done
No fixes (user: evaluate only).
