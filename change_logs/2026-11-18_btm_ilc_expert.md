# Change log: BTM iterative learning control (ILC) expert, pilot at E 3.8

- **Date:** 2026-11-18
- **Base:** the working trees after `2026-11-16_btm_train_A_B_v3` (still uncommitted)
- **Patch file:** none. Only new files (`scripts/ilc_btm_expert.py`, `logs/run_btm_ilc_pilot.sh`); no existing file edited.
- **Status:** pilot done. ILC raises DMC from 29.2% to 42.7% safe at E 3.8, about level with the portfolio (44.9%). 62% of targets can be reached ignoring the cap; the cap is what limits the rest. See Pilot results.

## Goal

B v3 is limited at soft E by its demos: the best expert (the DMC/PD/Jacobian portfolio) reaches 44.9% safe success at
E 3.8 on the 89 val targets, and only 20% of training targets gave a safe demo with DART noise
(`2026-11-13_btm_expert_mpc.md`). The simulator is deterministic, so per target the episode can be repeated and the
motion corrected from the previous trial (ILC), instead of chasing the sag and swing online. Pilot: does ILC beat the
expert at E 3.8 (noise-free, 89 val targets, cap 4.555)?

## Changes

### `scripts/ilc_btm_expert.py` (new)

- Trial 0 is the DMC expert (`record_btm_expert_demos.py`, the same step responses, horizon 60, 10 moves, λ 10), run
  for all 150 steps (the success flag does not stop a trial; a trial counts as successful at its first success step,
  and its peak p99 strain is taken up to that step).
- `--update offset` (default): 4 command offsets (one per gripper DoF) are added to trial 0's motion along a smoothstep
  from step 40 to 100 (`--ramp`). The mean marker position over the last 20 steps (`--window`) is driven to the target:
  4 probe trials (offset 3, `--offset-probe`) measure the 4×4 sensitivity, then Newton steps (ridge 0.05, at most 10
  per step), with a Broyden update of the sensitivity after each trial. Up to `--trials 10` trials after trial 0.
- `--update lifted`: full-trajectory ILC on the lifted reset-state step-response model (kept for reference; diverges, see
  below).
- The first trial that succeeds with peak p99 ≤ `--strain-cap` (4.555) is accepted and written as a demo (cut at
  its first success), in the same format as `record_btm_expert_demos.py`. Outputs: `attempts.csv` (every trial),
  `summary.csv` (one row per target), `plans.npz` (the moves per target), `trajectory_<source>/`.
- `--shard/--num-shards`, `--limit`; `--action-noise` adds DART noise (same sequence in every trial of a target).

## Development checks (E 3.8, val targets, noise-free)

- Replaying trial 0's executed moves as a plan reproduces it exactly (markers and gripper states, difference 0.0).
- **Lifted ILC diverges.** On targets 013 / 022 / 031 (DMC failures), the final distance grew every trial (031: 3.0 →
  7.6 → 14.7 → … → 33.4 after 6 trials). The reset-state linear model predicts the trial-0 markers to within 2 units
  at step 30 but is 12 / 29 / 35 units off at steps 60 / 100 / 149, and at the end it often predicts the wrong
  sign of an update's effect, even for small steps (β 0.05–0.3). Hence the local offset update.
- **Offset ILC fixes position but not strain.** 031 reaches success from the third trial (steps 134–143), but at peak
  p99 4.65–4.89 > 4.555; 013 stays at about 3.5 units with p99 about 5.4; 022 closes from 15.7 to 10.1 in 10 trials.
- **Strain is the binding limit on these targets.** In the DMC runs the peak strain comes late, near the target
  (steps 142–146; p99 4.8–5.25 at the closest approach). Halving the move speed (max step 0.5) keeps p99 ≤ 3.5 but
  the markers do not get closer than 10–15 units. Holding the grippers still at step 150 for 150 more steps does not
  bring the strain below the cap (031: 4.4–4.7, 022: 5.1, 013: 5.5), and the markers sag away from the target meanwhile.
  So the strain comes mostly from the stretch these targets need under the sheet's weight at E 3.8, not from motion
  speed; with 4 gripper DoFs for 4 marker coordinates there is little freedom to reach them with less stretch.

## Pilot

```
logs/run_btm_ilc_pilot.sh   # systemd unit btm-ilc-pilot, started 2026-11-18
```
89 val targets (`data/bimanual_tissue_manipulation_fem_val`), E 3.8, noise-free, offset update, 10 trials, 3 shards.
Output `outputs/2026-11-18_BTM_ilc_pilot_E3.8/shard{0,1,2}/`. Measures safe success (vs DMC alone and the portfolio's
44.9%) and success ignoring the cap, with the strain of those successes, to see how many targets are reachable
under the cap at all.

## Milestones

| Time (11-18) | |
|---|---|
| start | Pilot launched, 3 shards, no errors after 90 s; estimated 1–1.5 h |
| 01:28 | Pilot done (EXIT 0, all 3 shards), 192 CPU-min in all (about 65 min wall). Results below |

## Pilot results (89 val targets, E 3.8, noise-free, cap 4.555)

| | success | safe success |
|---|---|---|
| DMC alone (trial 0; matches the 2026-11-13 val run, 33.7 / 29.2) | 33.7 | 29.2 |
| **ILC (up to 10 more trials)** | – | **42.7** (38 targets: 26 by DMC, 12 by ILC) |
| portfolio of 2026-11-13 (jacobian, pd, pd2, dmc) | 56.2 | 44.9 |
| success in any trial, ignoring the cap | 61.8 | – |

- ILC adds 12 safe targets to DMC's 26 (+13.5 points), after 2–11 trials (median 6). It does not beat the portfolio
  (44.9%); the two were not run per target on the same file, so their union is unknown (the 2026-11-13 val run kept
  no per-target file).
- 17 targets (19%) were reached only above the cap: their least-strained success had p99 4.64–5.79 (median 5.09).
- 34 targets (38%) were never reached: best closest approach (larger marker distance) median 6.1 units (IQR 4.5–7.4),
  with trial-0 peak p99 median 4.87, already above the cap before reaching them.
- So at E 3.8 the strain cap, not the controller, limits most of the remaining targets: 55 of 89 either succeed only
  above the cap or are over it on the way. This agrees with the development checks (holding still does not bring
  the strain under the cap).

Options (not started; the first two change the task definition and are the user's call):
1. Accept a lower ceiling at E 3.8: about 45% safe for any expert; report results relative to a per-target feasibility
   label (reached safely by any expert) instead of all 89 targets.
2. Restrict the soft-E targets to those reachable under the cap, or scale the cap with E.
3. Use ILC as one more portfolio member for the training demos (DART 0.5): it adds targets DMC misses, at about 10×
   the cost per failed target (about 2.8 min per target here).

**Correction (2026-11-18, `2026-11-18_btm_static_ceiling.md`):** the statement above that there is "little freedom to
reach them with less stretch" is wrong for at least target 031: the static check holds it at settled p99 4.47
(under the cap) at a different gripper configuration, using the 3-unit target radius. Whether this holds for most of the
over-cap targets is what that check measures.
