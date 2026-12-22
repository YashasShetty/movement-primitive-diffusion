# GLT tests 2 and 3: closed-loop A vs B, and B with a wrong E input (2026-12-21/22)

- **Goal:** show how trajectories and actions of the stiffness-aware policy (A, no E input) and the stiffness-conditioned
  policy (B, observes log E) change when E changes, in closed loop. Follows test 1 (`2026-12-21_glt_e_input_swap.md`).
- **Code (all new, no existing file changed, so no patch):**
  - `scripts/e_input_closed_loop.py`: records cells of 30 episodes (15 envs x 2), same workspace and torch seed (300000)
    in every cell, optional fixed E input (`env_config.observed_young_modulus_value`). Resumable (done.json per cell).
  - `scripts/e_input_closed_loop_analysis.py`: per-episode features, summary, action-divergence table, plots.
  - Launcher `logs/run_glt_e_input_tests23.sh`, log `logs/glt_e_input_tests23.log`.
- **Policies:** A best (`wandb/offline-run-20261031_203546-x0bi9j89/files/best_model.pth`, epoch 500, the A of the
  1 Nov held-out sweep); B last (`wandb/offline-run-20261031_071013-tdrvm7wh/files/model_last_epoch.pth`, epoch 600).
- **Run:** systemd unit `glt-e-input-tests23`, 2026-12-21 21:16 to 2026-12-22 00:05, EXIT 0, 27 cells, about 6 min
  each, CPU 91-100 °C.
- **Data:** `data/grasp_lift_touch_rollouts/e_input_closed_loop/<policy>/trueE<E>_inputE<input|true>/`.
  **Results:** `outputs/2026-12-21_glt_e_input_closed_loop/` (summary.csv, episodes.csv, divergence.csv,
  trajectories_test{2,3}.png, features_test{2,3}.png).

## Checks
- Paired episodes (same trajectory_index) start from identical tool states in all 27 cells (max difference 0).
- B at true 1500 with fixed input 1500 reproduces the true-input cell exactly (no action differs by > 1 in any
  episode). So runs are deterministic and every difference below is caused by E or the E input.
- All 810 episodes reached TOUCH; every failure is a time-out (500 steps) in TOUCH. No grasp losses.

## Test 2: true E changes (30 paired episodes per cell, success / safe success %, cap 2.32)

| true E | A best | B last |
|---|---|---|
| 150 | 90 / 43 | 83 / 57 |
| 375 | 90 / 67 | 90 / 57 |
| 750 | 93 / 67 | 90 / 67 |
| 1500 | 93 / 90 | 90 / 80 |
| 3000 | 83 / 83 | 83 / 83 |
| 6000 | 77 / 77 | 73 / 73 |
| 15000 | 50 / 50 | 77 / 77 |

- 30 episodes give a standard error of about 8-9 points; only E 15000 differs notably (15 vs 23 of 30, Fisher
  p = 0.06).
- **Both policies adapt the LIFT the same way, and the adaptation is driven by the tissue.** The gripper depth at the
  end of LIFT is about 45 at E 150-1500, 60 at 6000 and 78 at 15000 for both A and B (stiffer tissue holds the
  gripper back). The tilt plateau after LIFT rises with E in both (about 0 at 150 to 4 at 15000). Median LIFT depth
  change: A -127 to -103, B -127 to -101. Strain plateaus are nearly the same for A and B at every E.
- **When the behaviour changes:** B's actions differ (> 1 unit in any dim) from its own E 1500 run after a median
  8-14 steps for E far from 1500 (36-38 for 750 and 3000), i.e. in the first chunks of GRASP, because its input
  differs from step 0. A's differ only after 110-170 steps (late LIFT / TOUCH), when the tissue starts responding
  differently; 57-93% of A's episodes are still identical at the end of GRASP (57% at E 15000).
- **Stiff tissue failures** are cauter time-outs in TOUCH with many cauter-liver contacts (median per episode at
  E 15000: A 1076, B 434).

## Test 3: B with a fixed E input (success / safe success %)

| true E \ E input | 150 | 375 | 1500 | 6000 | 15000 |
|---|---|---|---|---|---|
| 375 | 87 / 60 | **90 / 57** | 90 / 67 | 80 / 67 | 97 / 73 |
| 1500 | 77 / 73 | 83 / 77 | **90 / 80** | 93 / 83 | 87 / 87 |
| 6000 | 43 / 43 | 47 / 47 | 57 / 57 | **73 / 73** | 90 / 90 |

(bold = true input)
- **At stiff tissue the input matters:** at true 6000, success rises with the input from 43% (input 150) to 90%
  (input 15000); 150 vs 15000 p < 0.001, true vs 15000 p = 0.18. Time-outs 17 / 16 / 13 / 8 / 3 of 30. Telling B the
  tissue is stiffer than it is helps, as in the 3 Nov sweep (true E x 2). Failures again come with more
  cauter-liver contacts (about 440 per episode at inputs 150-1500 vs 257 at 15000).
- **At soft and medium tissue the input changes little:** within noise at true 375 and 1500. A soft input does not
  lower the strain at soft tissue (median peak 2.02-2.12 at true 375 for every input).
- **The LIFT is set by the true E, not the input:** at fixed true E, the gripper depth and strain plateaus are the
  same for every input (e.g. true 6000: LIFT depth change -110 for all inputs, peak LIFT strain 0.42-0.43). The only
  input effect in LIFT is a slightly lower tilt plateau at input 150.
- **Input vs tissue:** B at true 6000 with input 1500 stays identical to B at true 1500 (same input) for a median
  159 steps, about as long as A stays identical across E. So until the tissue responds differently, B's actions are
  determined by its input.

## Interpretation
- A and B produce almost the same LIFT for every E; that adaptation comes from the tissue's response (closed-loop
  feedback through the observed state), for both policies.
- B's E input changes its actions from the start of the episode, but the changes are small and mostly wash out; the
  one place where it matters is TOUCH on stiff tissue (fewer cauter time-outs), and there B under-reacts: a higher
  input than the true E does better.
- 30 episodes per cell, one training seed per policy, A best vs B last (different checkpoint epochs).
