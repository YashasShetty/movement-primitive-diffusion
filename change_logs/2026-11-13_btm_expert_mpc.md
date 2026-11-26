# Change log: BTM scripted expert for soft FEM tissue (PD and DMC controllers, portfolio)

- **Date:** 2026-11-13 / 14
- **Base:** the working trees after `2026-11-12_btm_train_A_B` (still uncommitted)
- **Patch file:** `change_logs/2026-11-13_btm_expert_mpc.patch` (this repo: `scripts/record_btm_expert_demos.py`, untracked;
  made against a copy taken before the edits; `git apply --reverse --check` passes).
- **Status:** done. 403 soft-E demos recorded (see Runs); used by A/B v2 (`2026-11-14_btm_train_A_B_v2.md`).

## Goal

A and B (`2026-11-12_btm_train_A_B.md`) did not improve on the FEM baseline at soft E: their stiffness-varied data
were baseline rollouts, which repeat the baseline's strategy. Training data with other behavior at soft E needs an
expert that succeeds there. The old expert (damped least squares on one Jacobian, `jacobian`) gets 13.5% / 43.8% /
66.3% at E 3.8 / 7.6 / 19 on the 89 val targets (`2026-11-08_btm_expert_soft_E.md`).

## Diagnosis (E 3.8, val targets)

- The grippers do not hit their state limits (at most 1-15% of steps on one DoF); the targets are reachable (the old
  expert passes within 5-6 units and then swings away).
- Step responses identified from the reset state (5-unit step per DoF, 150 steps):

  | | E 3.8 | E 7.6 | E 38 |
  |---|---|---|---|
  | free sag of the markers after reset (no motion) | 27 units over about 60 steps | 16 units | none |
  | response to a gripper step | dead time about 5 steps; overshoot about 2× at 30-50 steps; period 60-80 steps | similar | settles in about 10 steps |

  With 150 steps per episode, a feedback controller fights both the sag and a swing lasting half the episode. The
  old expert, at full speed and on a filtered (lagged) marker, chases the swing.
- Online Jacobian updates (Broyden) diverge (final distance 30-85). A quasi-static controller (move, wait until
  settled, Newton step) is gentle (peak p99 3.0-3.2) but fits only 4 corrections into 150 steps (0 / 3 successes).

## Changes: `scripts/record_btm_expert_demos.py`

- `--controllers` (default `jacobian`: unchanged behavior, checked identical per target to the 2026-11-08 run):
  - `pd`, `pd2`: the damped least-squares step on `kp * error - kd * marker velocity`, no marker filter
    (`--pd-kp 0.1 --pd-kd 1`, `--pd2-kp 0.3 --pd2-kd 3`, `--pd-velocity-filter 0.5`).
  - `dmc`: dynamic matrix control. `estimate_step_responses` identifies the free response and one step response per
    DoF in the scene (`step_responses.npz`); the markers are predicted by superposing the responses of all moves so
    far, corrected by the current prediction error; the next `--dmc-moves 10` moves minimize the squared distance to
    the target over `--dmc-horizon 60` steps plus `--dmc-lambda 10` × their squared size.
  - Several: tried in order per target until one succeeds with peak p99 strain <= `--strain-cap`.
- `attempts.csv` (every attempt); `summary.csv` stays one row per target (the accepted or last attempt, plus
  `controller`, `attempts`), as `build_btm_conditioned_dataset.py` reads it; `metadata.json` gets `controller`.
- DART noise (`--action-noise`) works with every controller (same noise sequence per target).

## Results (89 val targets, noise-free; safe = successful and peak p99 <= 4.555)

Controller grid on 8 targets first (E 3.8): PD best 5 / 8 (kp 0.1 kd 1 and kp 0.3 kd 3), DMC best 7 / 8 (horizon 60,
λ 10; horizon 40 or 80, λ 1 / 30 / 100, max step 2.5 worse). Those 8 were easier than average; on all 89 targets:

| E | old (`jacobian`) | `pd` | `pd2` | `dmc` | DMC h80 λ30 | **portfolio (any)** | FEM baseline policy |
|---|---|---|---|---|---|---|---|
| success 3.8 | 13.5 | 32.6 | 41.6 | 33.7 | 23.6 | 56.2 | 2.8 |
| safe 3.8 | 11.2 | 28.1 | 34.8 | 29.2 | – | **44.9** | 1.1 |
| success 7.6 | 43.8 | 18.0 | 16.9 | 34.8 | 37.1 | 59.6 | 30.9 |
| safe 7.6 | 42.7 | 15.7 | 14.6 | 34.8 | – | **58.4** | 30.9 |
| success 19 | 66.3 | 3.4 | 4.5 | 76.4 | 48.3 | 93.3 | 91.0 |
| safe 19 | 65.2 | 3.4 | 4.5 | 74.2 | – | **92.1** | 85.4 |
| success 38 | 100 | – | – | 92.1 | 84.3 | – | 97.2 |

- No controller is best everywhere (PD at 3.8, the old expert at 7.6, DMC at 19), and they succeed on different
  targets, so the portfolio is much better than any one: safe 44.9 / 58.4 / 92.1% vs the baseline policy's
  1.1 / 30.9 / 85.4%.
- Successes come late (median 110-130 steps of 150) and at moderate strain (DMC median peak 3.4-3.9; above the cap
  mostly at E 3.8).
- Limits: the DMC model is linear around the reset state (worse on targets that need large stretches); noise-free
  results only. DART noise (which the FEM baseline was trained with) will lower success.

### DART noise (portfolio, 30 val targets, cap 4.555)

| E | noise-free | DART 0.5 |
|---|---|---|
| 3.8 | 43.3% (13) | 33.3% (10; 9 by dmc) |
| 7.6 | 50.0% (15) | 53.3% (16) |

Noise costs little, so the training demos use DART 0.5 like the FEM baseline's demos.

## Runs

```
logs/run_btm_expert_soft_E_v2.sh   # systemd unit btm-expert-soft-E-v2, started 2026-11-14 08:13
```
Portfolio (jacobian, dmc, pd2, pd), cap 4.555, DART 0.5, the 290 training targets (`data/bimanual_tissue_manipulation_train`),
E 3.8 / 5.4 / 7.6 / 11 in parallel. Output `data/bimanual_tissue_manipulation_fem_expert_soft_E_v2/E<E>/` (demos,
summary.csv, attempts.csv, jacobian.npy, step_responses.npz, E<E>.log).

Milestone 08:36: after 20-25 targets per E, 6 / 6 / 11 / 15 written at E 3.8 / 5.4 / 7.6 / 11 (30 / 30 / 48 / 60%);
about 1.2 min per target at E 3.8, so about 5.5-6 h in all (until about 14:00); about 450-500 demos expected.

Done 13:30 (no errors). Safe yield on the 290 training targets, DART 0.5:

| E | written | yield | dmc / jacobian / pd2 / pd |
|---|---|---|---|
| 3.8 | 57 | 19.7% | 43 / 11 / 3 / 0 |
| 5.4 | 76 | 26.2% | 50 / 13 / 13 / 0 |
| 7.6 | 127 | 43.8% | 80 / 38 / 8 / 1 |
| 11 | 143 | 49.3% | 127 / 13 / 3 / 0 |

403 in all (fewer than the 450-500 expected: E 3.8 fell from 30% after the first 20 targets to 20%, below the 33% of
the val check). DMC gives most of them; PD adds little after the other two.

Prototypes and logs: scratchpad `expert_diag/` of this session (not kept).
