# Change log: BTM A and B v2 (training data with portfolio-expert demos at soft E)

- **Date:** 2026-11-14
- **Base:** the working trees after `2026-11-13_btm_expert_mpc` (still uncommitted)
- **Patch file:** none. New files only (delete to revert):
  `conf/experiments/bimanual_tissue_manipulation/train_prodmp_transformer_mixed_E{,_input}_v2.yaml`,
  `logs/run_btm_train_{A,B}_v2.sh`, `logs/run_btm_{A,B}_v2_sweep.sh`, the dataset `data/bimanual_tissue_manipulation_fem_demos_rollouts_expert_v2`.
- **Status:** done (training and sweeps). v2 is better than the baseline and v1 at E 3.8 only, and 2-3 points worse at E >= 38; B ≈ A. See Results.

## Goal

A and B v1 (`2026-11-12_btm_train_A_B.md`) were no better than the FEM baseline at soft E: their soft-E data repeated
the baseline's strategy. v2 adds the 403 portfolio-expert demos (`2026-11-13_btm_expert_mpc.md`) at E 3.8-11, which
succeed where the baseline policy fails.

## Dataset `data/bimanual_tissue_manipulation_fem_demos_rollouts_expert_v2`

`scripts/build_btm_conditioned_dataset.py` (unchanged): the v1 sources (150 DART demos at E 38, 432 + 127 kept
baseline rollouts) plus all 403 expert demos from `data/bimanual_tissue_manipulation_fem_expert_soft_E_v2/E{3.8,5.4,7.6,11}`
(`--max-expert-per-dir 1000`; all are under the cap 4.555 by construction).

1112 trajectories, 109,226 steps; the demos are 13.9% of the steps (v1: 23.3%).

| E / 38 | expert | rollout | demo | v1 total |
|---|---|---|---|---|
| 0.1-0.2 | 260 | 47 | – | 44 |
| 0.2-0.5 | 143 | 165 | – | 168 |
| 0.5-1 | – | 71 | – | 73 |
| 1 | – | 2 | 150 | 150 |
| 1-2 | – | 89 | – | 89 |
| 2-5 | – | 105 | – | 105 |
| 5-10 | – | 80 | – | 80 |

## Configs (new)

`train_prodmp_transformer_mixed_E_v2.yaml` (A) and `train_prodmp_transformer_mixed_E_input_v2.yaml` (B) inherit the
v1 configs and change only:
- `train_trajectory_dir`: the v2 dataset.
- `epochs: 420` (3000 × 15,195 / 109,226; the same rule as v1).
- `eval_in_env_after_epochs: 30` (v1's best checkpoint came at epoch 150 of 700).

## Milestones

| time | milestone |
|---|---|
| 2026-11-14 13:30 | expert recording done (403 demos); dataset built |
| 13:31 | A and B v2 launched as systemd units `btm-train-{A,B}-v2`: both failed at once, unnoticed (relative log paths; user units start in the home dir) |
| 2026-11-15 08:15 | relaunched with `--working-directory` and absolute paths; both training (about 80 s per epoch, 371 batches); expected done about 19:00-20:00 |
| 09:41 | epoch 46 of 420, no errors, about 84 s per epoch (done about 19:00). First evaluation (epoch 30; 89 val targets, 10 envs at E 3.8-380): success A 23.6%, B 50.6% (v1 best: A 76.4%, B 78.7% at epoch 150) |
| 11:19 | epoch 101 of 420, no errors. Evaluations (success / mean peak p99): epoch 60 A 74.2% / 3.70, B 78.7% / 3.68; epoch 90 A 77.5% / 3.65, B 75.3% / 3.60. Already at v1's best (A 76.4%, B 78.7%), at lower strain |
| 14:16 | epoch 204 of 420, no errors. Evaluations epochs 120 / 150 / 180: A 75.3 / 76.4 / 75.3%, B 73.0 / 70.8 / 77.5%; mean peak p99 3.56-3.63. Plateau since epoch 60, as in v1. 1.6 GB of memory available (the env workers of both evaluations, about 1.1 GB each) |
| 19:28 | epoch 386 of 420, no errors; slower than estimated (about 93 s per epoch), done about 20:30. Evaluations plateau at A 74-78%, B 71-79% (mean peak p99 3.55-3.6); best so far epoch 330 for both (A 77.5%, B 78.7%). CPU package at 99-100 °C (thermal throttling, about 3.0 GHz) |
| 19:35 | sweeps queued as systemd units `btm-sweep-{A,B}-v2` (`logs/run_btm_{A,B}_v2_sweep.sh`): wait for training to exit 0, then E 3.8-3800 × seeds 1, 2 on the best checkpoints, one dir per E under `outputs/2026-11-15_BTM_{A,B}_v2_sweep/` |
| 20:26 | A and B v2 done (420 epochs, EXIT 0). Best checkpoints: A epoch 390, B epoch 330, both 78.7% (v1: A 76.4%, B 78.7%). Sweeps started 20:27 |
| 23:09 | sweeps done (EXIT 0, no errors); results below |

## Runs

```
logs/run_btm_train_A_v2.sh   # outputs/2026-11-14_train_BTM_A_v2, log logs/train_BTM_A_v2.log
logs/run_btm_train_B_v2.sh   # outputs/2026-11-14_train_BTM_B_v2, log logs/train_BTM_B_v2.log
logs/run_btm_A_v2_sweep.sh   # A: wandb/offline-run-20261115_081527-90t977ke, log logs/sweep_BTM_A_v2.log
logs/run_btm_B_v2_sweep.sh   # B: wandb/offline-run-20261115_081527-xzpbpj1y, log logs/sweep_BTM_B_v2.log
```

## Results

Sweep over E (89 val targets × seeds 1, 2 = 178 episodes per E), best checkpoints, cap 4.555. v1 = A/B of
`2026-11-12_btm_train_A_B.md`; base = `outputs/2026-11-08_BTM_fem_dart_baseline_sweep`. Merge: `outputs/2026-11-15_BTM_{A,B}_v2_sweep/E*/episodes.csv`.

| E | ×default | safe success base / A1 / B1 / **A2 / B2** | success base / A2 / B2 | over cap base / A2 / B2 | median peak force base / A2 / B2 |
|---|---|---|---|---|---|
| 3.8 | 0.1 | 1.1 / 2.8 / 2.2 / **12.4 / 10.1** | 2.8 / 14.6 / 10.1 | 89.9 / 57.3 / 64.0 | 0.038 / 0.035 / 0.033 |
| 7.6 | 0.2 | 30.9 / 35.4 / 39.9 / **35.4 / 37.1** | 30.9 / 36.5 / 37.6 | 32.6 / 25.3 / 22.5 | 0.058 / 0.057 / 0.056 |
| 19 | 0.5 | 85.4 / 85.4 / 89.9 / **87.1 / 88.8** | 91.0 / 90.4 / 90.4 | 7.9 / 5.1 / 2.8 | 0.105 / 0.096 / 0.100 |
| 38 | 1 | 92.7 / 93.3 / 96.1 / **91.0 / 92.1** | 97.2 / 92.1 / 93.8 | 5.1 / 2.8 / 3.4 | 0.177 / 0.171 / 0.170 |
| 76 | 2 | 92.7 / 92.7 / 92.7 / **91.6 / 89.9** | 98.3 / 92.7 / 91.0 | 6.2 / 3.4 / 5.1 | 0.325 / 0.333 / 0.323 |
| 190 | 5 | 93.3 / 92.1 / 93.3 / **89.3 / 89.9** | 98.9 / 91.0 / 93.3 | 6.7 / 3.9 / 5.1 | 0.80 / 0.84 / 0.81 |
| 380 | 10 | 91.6 / 91.6 / 89.9 / **89.9 / 89.3** | 98.3 / 91.6 / 92.1 | 7.3 / 4.5 / 5.6 | 1.70 / 1.71 / 1.70 |
| 3800 | 100 | 90.4 / 88.8 / 87.1 / **87.1 / 83.7** | 96.1 / 91.6 / 90.4 | 7.3 / 6.7 / 10.1 | 18.7 / 18.8 / 18.8 |

Paired differences in safe success (same targets and seeds; ± one standard error):

| | E 3.8 | E 7.6 | E 19 | E 38-3800 pooled |
|---|---|---|---|---|
| A2 − base | **+11.2 ± 2.6** | +4.5 ± 3.7 | +1.7 ± 2.8 | **−2.4 ± 0.8** |
| B2 − base | **+9.0 ± 2.4** | +6.2 ± 3.3 | +3.4 ± 2.9 | **−3.1 ± 0.8** |
| A2 − A1 | **+9.6 ± 2.7** | +0.0 ± 4.0 | +1.7 ± 2.9 | −1.9 ± 0.8 |
| B2 − B1 | **+7.9 ± 2.6** | −2.8 ± 3.3 | −1.1 ± 2.6 | −2.8 ± 0.8 |
| B2 − A2 | −2.2 ± 3.0 | +1.7 ± 3.7 | +1.7 ± 2.5 | −0.8 ± 0.8 |

- The expert demos help at E 3.8 (safe success about 1-3% → 10-12%; over-cap episodes 90% → 57-64%), the only E
  where the gain is clear. At 7.6, where the expert added 127 demos, v2 is no better than v1.
- At E >= 38, v2 loses 2-3 points of safe success against the baseline (raw success 5-7 points), probably because the
  E 38 demos are now 13.9% of the steps (v1 23.3%, baseline 100%). The loss is mostly failures, not strain.
- B ≈ A again: observing log E does not help, so the policy does not use the stiffness even when the data at soft E
  shows a different strategy.
- The policy reaches about a third of the expert's soft-E rate (expert, DART: 20% on the training targets at 3.8,
  33% on 30 val targets; policy 10-12%).
- Peak force still scales with E as for the baseline.
