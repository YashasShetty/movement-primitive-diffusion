# Change log: BTM A and B v3 (demos weighted up; log E with its own path in the transformer)

- **Date:** 2026-11-16
- **Base:** the working trees after `2026-11-14_btm_train_A_B_v2` (still uncommitted)
- **Patch file:** `change_logs/2026-11-16_btm_train_A_B_v3.patch` (this repo: `scripts/build_btm_conditioned_dataset.py`,
  untracked; made against a copy taken before the edit; `git apply --reverse --check` passes).
  New files (no patch; delete to revert):
  `movement_primitive_diffusion/models/prodmp_context_transformer_inner_model.py`,
  `conf/experiments/bimanual_tissue_manipulation/train_prodmp_transformer_mixed_E{,_input}_v3.yaml`,
  `logs/run_btm_train_{A,B}_v3.sh`, `logs/run_btm_{A,B}_v3_sweep.sh`, `logs/run_btm_B_v3_last_sweep.sh`,
  `logs/run_btm_train_B_v3_ckpt.sh`, `logs/run_btm_B_v3_ckpt_sweep.sh`, the dataset
  `data/bimanual_tissue_manipulation_fem_demos_rollouts_expert_v3`.
- **Status:** done. A v3 recovers stiff E (−0.9 ± 0.7 vs the baseline) and keeps the E 3.8 gain, but drops at 7.6. B v3 uses log E (+12 points over A v3 at 7.6) but is much worse at E >= 190. See Results.

## Goal

v2 (`2026-11-14_btm_train_A_B_v2.md`) gained about 10 points of safe success at E 3.8 but lost 2-3 points at
E >= 38, and B was no better than A (the policy did not use log E). v3 targets both:

1. **Stiff-E loss:** the E 38 demos fell from 23.3% (v1) to 13.9% (v2) of the training steps. v3 links every demo
   twice: 24.4%.
2. **log E unused:** in B, log E is one of 21 state features entering through one shared linear layer per time step.
   The scales are not the problem (log E is normalized to [-1, 1]; the PD states are normalized, the image positions
   are 0.3-0.8, the velocities up to about ±30). B v3 gives log E its own path (below).

A v3 gets change 1 only, B v3 both, so the effect of each can be told apart (A v3 − A v2: demo weight; B v3 − A v3:
the stiffness path plus observing log E).

## Changes

### `scripts/build_btm_conditioned_dataset.py`
- `--demo-repeat N` (default 1: unchanged): link every demo N times.

### `movement_primitive_diffusion/models/prodmp_context_transformer_inner_model.py` (new)
- `ProDMPContextTransformerInnerModel(ProDMPCausalTransformerInnerModel)`, extra argument `context_size`.
- The last `context_size` state features of the latest observation (log E; it is the last encoder key) go through an
  MLP (Linear, Mish, Linear; 66,560 parameters). The embedding is added to the sigma token of the condition memory,
  appended to the memory as its own token (with a learned position embedding), and added to every action token at
  the decoder input. log E stays in the state as before.
- Checked: changing only log E changes the output; all parameters are in the optimizer groups and in the checkpoint;
  `scripts/stiffness_sweep.py` loads and runs a B v3 checkpoint.

### Dataset `data/bimanual_tissue_manipulation_fem_demos_rollouts_expert_v3`
- As v2 (the non-demo trajectories are identical) with `--demo-repeat 2`: 1262 trajectories (300 demo links, 403
  expert, 559 rollout), 124,421 steps, demos 24.4% of the steps.

### Configs (new)
- `train_prodmp_transformer_mixed_E_v3.yaml` (A): inherits A v2; v3 dataset; `epochs: 366`
  (3000 × 15,195 / 124,421, the same rule as v1 and v2).
- `train_prodmp_transformer_mixed_E_input_v3.yaml` (B): inherits B v2; v3 dataset; `epochs: 366`; inner model
  `ProDMPContextTransformerInnerModel`, `context_size: 1`.
- Evaluation in the env every 30 epochs, 10 envs at E 3.8-380 (from v2).

## Milestones

| time | milestone |
|---|---|
| 2026-11-16 19:28 | v3 dataset built; B v3 smoke test passed (2 epochs + env evaluation; sweep script on its checkpoint) |
| 19:34 | A and B v3 started as systemd units `btm-train-{A,B}-v3` (about 75-80 s per epoch at the start; done about 06:00-07:00) |
| 19:40 | sweeps queued as `btm-sweep-{A,B}-v3`: they wait for training to exit 0, then E 3.8-3800 × seeds 1, 2 on the best checkpoints (about 3 h) |
| 21:38 | epoch 63 of 366, no errors; about 118 s per epoch with evaluations, so done about 07:30. Evaluations (success / mean peak p99): epoch 30 A 64.0% / 3.83, B 58.4% / 3.86; epoch 60 A 76.4% / 3.61, B 79.8% / 3.63 (v2 at epoch 60: A 74.2%, B 78.7%). CPU package at 100 °C again |
| 23:38 | epoch 132 of 366, no errors; done about 06:30. Evaluations epoch 90 / 120: A 73.0 / 69.7%, B 66.3 / 69.7% (v2 at the same epochs: A 77.5 / 75.3%, B 75.3 / 73.0%); mean peak p99 3.59-3.66. Best so far: A 76.4%, B 79.8% (both epoch 60) |
| 2026-11-17 01:38 | epoch 200 of 366, no errors; done about 06:30. Evaluations epoch 150 / 180: A 73.0 / 75.3%, B 68.5 / 73.0% (v2: A 76.4 / 75.3%, B 70.8 / 77.5%); recovering from the dip at 90-120. Best still epoch 60 (A 76.4%, B 79.8%) |
| 03:38 | epoch 270 of 366, no errors; done about 06:30. Evaluations epoch 210-240: A 73.0%, B 71.9%. Best still epoch 60 (A 76.4%, B 79.8%) |
| 05:39 | epoch 334 of 366, no errors; done about 06:35. Evaluations epoch 270 / 300: A 78.7 / 74.2%, B 74.2 / 76.4% (B 330: 75.3%). Best: A epoch 270 (78.7%), B epoch 60 (79.8%) |
| 06:33 | A and B v3 done (366 epochs, EXIT 0). Best checkpoints: A epoch 270 (78.7%), B epoch 60 (79.8%). Sweeps started 06:32-06:33 |
| 07:39 | sweeps at E 38 (no errors). Raw success (seeds 1+2) E 3.8 / 7.6 / 19: A v3 14.0 / 27.5 / 87.1%, B v3 12.4 / 39.3 / 90.4% (v2: A 14.6 / 36.5 / 90.4%, B 10.1 / 37.6 / 90.4%) |
| 09:05 | sweeps done (EXIT 0, no errors); results below |
| 09:22 | sweep of B v3's final checkpoint (`model_last_epoch.pth`, epoch 366) started: unit `btm-sweep-B-v3-last`, `logs/run_btm_B_v3_last_sweep.sh`, `outputs/2026-11-17_BTM_B_v3_last_sweep/E<E>`. In parallel, B v3 retrained with a checkpoint every 60 epochs: unit `btm-train-B-v3-ckpt`, `logs/run_btm_train_B_v3_ckpt.sh`, `outputs/2026-11-17_train_BTM_B_v3_ckpt`, `wandb/offline-run-20261117_092220-4z520p50` (same config and seed) |
| 11:12 | B v3 final-checkpoint sweep done (EXIT 0); results in "B v3 final checkpoint" below. The stiff-E loss was mostly the epoch-60 checkpoint. A v3 final-checkpoint sweep started for a like-for-like comparison (`logs/run_btm_A_v3_last_sweep.sh`, `outputs/2026-11-17_BTM_A_v3_last_sweep`) |
| 11:22 | B v3 retrain at epoch 86: its evaluations match the first run exactly (2.2 / 58.4 / 79.8% at epochs 0 / 30 / 60), so training is deterministic and the saved checkpoints are those of the swept run |
| 13:01 | A v3 final-checkpoint sweep done (EXIT 0); results in "Final checkpoints, A v3 vs B v3" below |
| 15:02 | B v3 retrain at epoch 280, no errors (done about 16:30). Queued: reduced sweep (E 3.8, 7.6, 38) of its checkpoints 120 / 180 (unit `btm-sweep-B-v3-ckpt1`) and 240 / 300 (`btm-sweep-B-v3-ckpt2`), `logs/run_btm_B_v3_ckpt_sweep.sh`, `outputs/2026-11-17_BTM_B_v3_ckpt_sweep/epoch<N>/E<E>`. Diagnostic only (is the E 38 dip stable?), not for picking a checkpoint |
| 16:26 | B v3 retrain finished (EXIT 0, 16:25). Saved `model_epoch_{000..360}.pth` every 60 epochs plus `model_last_epoch.pth` in `wandb/offline-run-20261117_092220-4z520p50/files`. Both checkpoint sweeps started; about 20 min per E and seed, so about 4 h (around 20:30) |
| 18:37 | Both checkpoint sweeps done (EXIT 0). Results in "B v3 across training checkpoints" below: the E 38 drop appears by epoch 120 and stays through epoch 366 |

## Runs

```
logs/run_btm_train_A_v3.sh   # outputs/2026-11-16_train_BTM_A_v3, wandb/offline-run-20261116_193413-3jbcyclf, log logs/train_BTM_A_v3.log
logs/run_btm_train_B_v3.sh   # outputs/2026-11-16_train_BTM_B_v3, wandb/offline-run-20261116_193415-89ikiye1, log logs/train_BTM_B_v3.log
logs/run_btm_A_v3_sweep.sh   # outputs/2026-11-16_BTM_A_v3_sweep/E<E>, log logs/sweep_BTM_A_v3.log
logs/run_btm_B_v3_sweep.sh   # outputs/2026-11-16_BTM_B_v3_sweep/E<E>, log logs/sweep_BTM_B_v3.log
```
## Results

Sweep over E (89 val targets × seeds 1, 2 = 178 episodes per E), best checkpoints (A v3 epoch 270, B v3 epoch 60), cap
4.555. Earlier runs as in `2026-11-14_btm_train_A_B_v2.md`.

| E | ×default | safe success base / A2 / B2 / **A3 / B3** | success base / A3 / B3 | over cap base / A3 / B3 | median peak force base / A3 / B3 |
|---|---|---|---|---|---|
| 3.8 | 0.1 | 1.1 / 12.4 / 10.1 / **12.4 / 11.2** | 2.8 / 14.0 / 12.4 | 89.9 / 52.8 / 50.0 | 0.038 / 0.033 / 0.034 |
| 7.6 | 0.2 | 30.9 / 35.4 / 37.1 / **26.4 / 38.8** | 30.9 / 27.5 / 39.3 | 32.6 / 23.6 / 23.0 | 0.058 / 0.055 / 0.054 |
| 19 | 0.5 | 85.4 / 87.1 / 88.8 / **84.3 / 87.6** | 91.0 / 87.1 / 90.4 | 7.9 / 3.4 / 4.5 | 0.105 / 0.099 / 0.099 |
| 38 | 1 | 92.7 / 91.0 / 92.1 / **91.6 / 90.4** | 97.2 / 93.3 / 91.6 | 5.1 / 2.2 / 2.8 | 0.177 / 0.175 / 0.177 |
| 76 | 2 | 92.7 / 91.6 / 89.9 / **93.8 / 89.3** | 98.3 / 95.5 / 91.6 | 6.2 / 2.8 / 4.5 | 0.325 / 0.326 / 0.329 |
| 190 | 5 | 93.3 / 89.3 / 89.9 / **91.0 / 84.3** | 98.9 / 93.3 / 92.1 | 6.7 / 2.8 / 10.1 | 0.80 / 0.82 / 0.86 |
| 380 | 10 | 91.6 / 89.9 / 89.3 / **89.9 / 82.0** | 98.3 / 93.8 / 90.4 | 7.3 / 3.9 / 11.2 | 1.70 / 1.72 / 1.86 |
| 3800 | 100 | 90.4 / 87.1 / 83.7 / **89.9 / 70.8** | 96.1 / 94.4 / 78.1 | 7.3 / 6.2 / 19.1 | 18.7 / 19.3 / 23.0 |

Paired differences in safe success (± one standard error):

| | E 3.8 | E 7.6 | E 19 | E 38-3800 pooled |
|---|---|---|---|---|
| A3 − base | **+11.2 ± 2.6** | −4.5 ± 3.6 | −1.1 ± 3.0 | −0.9 ± 0.7 |
| B3 − base | **+10.1 ± 2.5** | +7.9 ± 4.6 | +2.2 ± 3.1 | **−8.8 ± 1.0** |
| A3 − A2 | +0.0 ± 2.5 | **−9.0 ± 3.2** | −2.8 ± 2.4 | +1.5 ± 0.8 |
| B3 − B2 | +1.1 ± 3.0 | +1.7 ± 4.7 | −1.1 ± 2.9 | **−5.6 ± 1.0** |
| B3 − A3 | −1.1 ± 2.5 | **+12.4 ± 4.5** | +3.4 ± 3.0 | **−7.9 ± 1.1** |
| B2 − A2 (for reference) | −2.2 ± 3.0 | +1.7 ± 3.7 | +1.7 ± 2.5 | −0.8 ± 0.8 |

- **Demo weight (A3 vs A2):** the stiff-E loss is mostly gone (A3 − base −0.9 ± 0.7 pooled over E >= 38, A2 −2.4);
  the E 3.8 gain is kept. But A3 is 9 points worse than A2 at 7.6, which the demo weight does not explain; it may be
  checkpoint luck (the best-checkpoint pick uses 10 envs over mixed E, a noisy signal).
- **Stiffness path (B3 vs A3):** B now behaves differently from A where the data differ: +12.4 ± 4.5 at E 7.6, the
  first clear B-over-A gain in v1-v3. But it is much worse at stiff E (−7.9 ± 1.1 pooled; 70.8% safe at 3800),
  pressing harder (median peak force 23.0 at 3800 vs 19.3) and going over the cap more (10-19% at 190-3800 vs 3-6%).
  3800 is outside the training range of log E (3.8-380), so that point is extrapolation, but 190 and 380 are inside.
- **Checkpoint confound:** B3's best checkpoint is from epoch 60 of 366 (picked on 10 noisy envs over E 3.8-380, not
  including 3800). Training also saves `model_last_epoch.pth` (epoch 366), which is swept now; a retrain with
  `save_distance=60` adds the checkpoints in between (see Milestones).

### B v3 final checkpoint (epoch 366, `model_last_epoch.pth`)

| E | safe success base / A3 / B3 (epoch 60) / **B3 last** | over cap base / B3 / B3 last | median peak force base / B3 / B3 last |
|---|---|---|---|
| 3.8 | 1.1 / 12.4 / 11.2 / **18.5** | 89.9 / 50.0 / 46.6 | 0.038 / 0.034 / 0.031 |
| 7.6 | 30.9 / 26.4 / 38.8 / **35.4** | 32.6 / 23.0 / 12.4 | 0.058 / 0.054 / 0.053 |
| 19 | 85.4 / 84.3 / 87.6 / **88.8** | 7.9 / 4.5 / 4.5 | 0.105 / 0.099 / 0.097 |
| 38 | 92.7 / 91.6 / 90.4 / **84.8** | 5.1 / 2.8 / 2.8 | 0.177 / 0.177 / 0.190 |
| 76 | 92.7 / 93.8 / 89.3 / **91.6** | 6.2 / 4.5 / 4.5 | 0.325 / 0.329 / 0.324 |
| 190 | 93.3 / 91.0 / 84.3 / **92.7** | 6.7 / 10.1 / 2.2 | 0.80 / 0.86 / 0.81 |
| 380 | 91.6 / 89.9 / 82.0 / **88.2** | 7.3 / 11.2 / 6.7 | 1.70 / 1.86 / 1.69 |
| 3800 | 90.4 / 89.9 / 70.8 / **91.6** | 7.3 / 19.1 / 3.9 | 18.7 / 23.0 / 18.1 |

| | E 3.8 | E 7.6 | E 19 | E 38-3800 pooled |
|---|---|---|---|---|
| B3 last − base | **+17.4 ± 2.9** | +4.5 ± 4.6 | +3.4 ± 2.5 | −2.4 ± 0.9 |
| B3 last − A3 (best) | +6.2 ± 3.9 | +9.0 ± 4.7 | +4.5 ± 2.7 | −1.5 ± 1.0 |
| B3 last − B3 (epoch 60) | +7.3 ± 3.4 | −3.4 ± 4.6 | +1.1 ± 2.5 | **+6.4 ± 1.2** |

- The stiff-E loss of B3 was mostly the checkpoint: at epoch 366 the overshoot at stiff E is gone (over cap 2-7% at
  190-3800, force at 3800 18.1 vs 23.0). The stiffness path is not harmful in itself.
- B3 last is the best at soft E so far (E 3.8 safe 18.5%, over cap 47%; E 7.6 over cap 12% vs 23-33% for the others).
- One weak point: E 38 (84.8% safe, 87.6% success; the failures are misses, not strain).
- Caveat: the 89 val targets are also the targets of the in-training evaluation that picks the best checkpoint, so
  picking among checkpoints by these sweeps would fit the test set; the final checkpoint involves no picking.

### Final checkpoints, A v3 vs B v3 (both epoch 366)

| E | safe success base / A3 last / B3 last | over cap base / A3 last / B3 last |
|---|---|---|
| 3.8 | 1.1 / 11.2 / **18.5** | 89.9 / 57.3 / 46.6 |
| 7.6 | 30.9 / 30.9 / **35.4** | 32.6 / 24.2 / 12.4 |
| 19 | 85.4 / 87.6 / 88.8 | 7.9 / 4.5 / 4.5 |
| 38 | 92.7 / 91.6 / 84.8 | 5.1 / 2.2 / 2.8 |
| 76 | 92.7 / 92.7 / 91.6 | 6.2 / 2.8 / 4.5 |
| 190 | 93.3 / 92.7 / 92.7 | 6.7 / 2.2 / 2.2 |
| 380 | 91.6 / 93.3 / 88.2 | 7.3 / 2.8 / 6.7 |
| 3800 | 90.4 / 90.4 / 91.6 | 7.3 / 4.5 / 3.9 |

| | E 3.8 | E 7.6 | E 19 | E 38 | E 38-3800 pooled | all E |
|---|---|---|---|---|---|---|
| A3 last − base | **+10.1 ± 2.5** | +0.0 ± 3.7 | +2.2 ± 2.5 | −1.1 ± 2.1 | +0.0 ± 0.8 | +1.5 ± 0.8 |
| B3 last − base | **+17.4 ± 2.9** | +4.5 ± 4.6 | +3.4 ± 2.5 | **−7.9 ± 2.7** | −2.4 ± 0.9 | +1.7 ± 0.9 |
| B3 last − A3 last | +7.3 ± 3.9 | +4.5 ± 4.8 | +1.1 ± 2.6 | −6.7 ± 3.3 | −2.4 ± 1.0 | +0.1 ± 1.1 |
| A3 last − A3 (epoch 270) | −1.1 ± 1.4 | +4.5 ± 2.4 | +3.4 ± 1.9 | +0.0 ± 1.6 | +0.9 ± 0.7 | +1.4 ± 0.6 |

- A3 last: level with the baseline at E >= 38 (+0.0 ± 0.8) and +10 points at E 3.8; no gain at 7.6. A3's drop at 7.6
  (26.4%) was its checkpoint (final: 30.9%).
- B3 last vs A3 last: the stiffness path trades E 38 (−6.7 ± 3.3) for soft E (+7.3 ± 3.9 at 3.8, +4.5 ± 4.8 at 7.6,
  over cap at 7.6 12% vs 24%); over all E they are equal (+0.1 ± 1.1).

The smoke tests ran in this session's scratchpad (not kept); the smoke run's checkpoint is
`wandb/offline-run-20261116_193012-5t7wxybg` (2 epochs, can be deleted).

### B v3 across training checkpoints (retrain, `save_distance=60`)

Diagnostic, not for checkpoint picking (same 89 targets × 2 seeds as all sweeps). Epoch 60 from `outputs/2026-11-16_BTM_B_v3_sweep`
(best_model.pth = epoch 60; the retrain matches the first run exactly), 120–300 from `outputs/2026-11-17_BTM_B_v3_ckpt_sweep/epoch<N>`,
366 from `outputs/2026-11-17_BTM_B_v3_last_sweep`. n = 178 per cell.

| Run | safe 3.8 | safe 7.6 | safe 38 | success 38 | over cap 3.8 | over cap 7.6 | over cap 38 |
|---|---|---|---|---|---|---|---|
| base | 1.1 | 30.9 | 92.7 | 97.2 | 89.9 | 32.6 | 5.1 |
| A3 epoch 366 | 11.2 | 30.9 | 91.6 | 93.3 | 57.3 | 24.2 | 2.2 |
| B3 epoch 60 | 11.2 | 38.8 | 90.4 | 91.6 | 50.0 | 23.0 | 2.8 |
| B3 epoch 120 | 18.0 | 32.0 | 82.6 | 83.1 | 38.2 | 17.4 | 2.8 |
| B3 epoch 180 | 17.4 | 30.9 | 74.2 | 74.7 | 40.4 | 14.6 | 1.7 |
| B3 epoch 240 | 19.7 | 34.3 | 83.1 | 83.7 | 42.7 | 10.1 | 1.1 |
| B3 epoch 300 | 19.1 | 38.2 | 79.8 | 81.5 | 42.7 | 10.1 | 2.2 |
| B3 epoch 366 | 18.5 | 35.4 | 84.8 | 87.6 | 46.6 | 12.4 | 2.8 |

Paired safe-success differences vs A3 epoch 366 (points, ± SE):

| B3 epoch | E 3.8 | E 7.6 | E 38 |
|---|---|---|---|
| 60 | +0.0 ± 2.9 | +7.9 ± 4.6 | −1.1 ± 2.1 |
| 120 | +6.7 ± 3.5 | +1.1 ± 4.5 | −9.0 ± 3.0 |
| 180 | +6.2 ± 3.9 | +0.0 ± 4.6 | −17.4 ± 3.5 |
| 240 | +8.4 ± 4.0 | +3.4 ± 4.8 | −8.4 ± 3.6 |
| 300 | +7.9 ± 3.9 | +7.3 ± 4.7 | −11.8 ± 3.6 |
| 366 | +7.3 ± 3.9 | +4.5 ± 4.8 | −6.7 ± 3.3 |

- The E 38 drop is stable: from epoch 120 on, B3 is 7–17 points below A3 at E 38 (every checkpoint beyond 2 SE). Only epoch 60
  is level, and epoch 60 was much worse at stiff E (E >= 190).
- It is a task-success failure, not a safety failure: over-cap at E 38 stays 1–3 % (baseline 5 %) and median peak force is
  unchanged (0.18–0.19). B misses the target more often at the training stiffness.
- The soft-E gain is also stable: +6 to +8 points over A3 at E 3.8 from epoch 120 on, with over-cap at E 3.8 down from 57 % (A3)
  to 38–47 %, and at E 7.6 from 24 % to 10–17 %.
- So B's log-E input trades E 38 success for soft-E safety throughout training; it is not a checkpoint artefact.
- Next step (proposal, not started): give B more E 38 data weight (e.g. repeat the E 38 demos/rollouts) so the policy does not
  under-fit the nominal stiffness, then rerun the full sweep on the final checkpoint.
