# Change log: BTM static feasibility ceiling at soft E

- **Date:** 2026-11-18
- **Base:** the working trees after `2026-11-18_btm_ilc_expert` (still uncommitted)
- **Patch file:** none. Only new files (`scripts/btm_static_ceiling.py`, `logs/run_btm_static_ceiling.sh`); no existing
  file edited.
- **Status:** done. Held under the cap: 38.2% of targets at E 3.8, 70.8% at E 7.6. With the episode experts, 45% at E 3.8. 90% safe is out of reach at these E in the current task. See Results.

## Goal

The user's goal: BTM FEM **safe** success (successful and peak p99 strain ≤ 4.555) of 90% at low E. At E 3.8, no
expert so far exceeds 45% safe (portfolio 44.9%, ILC 42.7%; `2026-11-18_btm_ilc_expert.md`), and a policy needs an
expert well above its own target. Before improving the expert further: what fraction of the 89 val targets can be held
at all, and under the cap, with no time limit? If it is below about 90%, 90% safe success is physically out of reach
in this task definition at that E.

## Changes: `scripts/btm_static_ceiling.py` (new)

Per target, one long episode (no step limit), quasi-static Newton on the settled map command → markers:
- moves are slow linear ramps (≤ 0.5 per DoF and step), then a hold (200 steps after the first, large move; 120
  after later ones); the settled markers and strain are the means over the last 60 steps (about one swing period);
- Newton steps on J (start: the scene's 30-step probe Jacobian from the v2 expert run; Broyden update after each move),
  ridge 0.01, at most 30 per DoF, clipped to the state limits;
- phase 1 (≤ 10 moves) aims at the target centres; once both settled markers are within 3 (the env's target radius),
  phase 2 (4 moves) aims 2 units from each centre toward that marker's unloaded settled position (less stretch);
- per target: `holdable` (a settled state with both markers inside), `holdable_under_cap` (such a state at mean
  p99 ≤ 4.555), the lowest settled strain inside, the closest approach, limits hit, the transient peak.

It is an upper bound for an episode: it ignores the 150-step limit and the swing (in an episode the strain on the
way and the swing both add to the settled values).

## Development check (E 3.8)

Settling: after a 100-step ramp to DMC's final command for target 031 and a hold, the markers still swing by 2–5 units
for about 250 steps and by about 1–2 after 300 (0.107 s per step). Hence the long holds and the averaging.

| target | holdable | first inside (move) | settled p99 at first inside | lowest settled p99 inside | transient peak | time |
|---|---|---|---|---|---|---|
| 000 (DMC succeeds, p99 4.22) | yes | 4 | 3.89 | 3.82 | 4.01 | 157 s |
| 031 (DMC / ILC only over the cap, 4.65–4.89) | yes | 8 | 4.67 | **4.47** | 5.01 | 217 s |

031 can be held under the cap, at a different gripper configuration from DMC's end state (u ≈ (21.9, −62.5, 39.4, −41.8)
vs DMC (11.9, −52.7, 23.4, −28.6)), and phase 2 lowered the strain from 4.67 to 4.47. This corrects the statement in
`2026-11-18_btm_ilc_expert.md` that there is little freedom to reach a target with less stretch: the 3-unit target
radius and the configuration both matter. The margin is small (4.47 vs 4.555).

## Run

```
logs/run_btm_static_ceiling.sh   # systemd unit btm-static-ceiling, started 2026-11-18 22:15
```
89 val targets (`data/bimanual_tissue_manipulation_fem_val`), E 3.8 and 7.6, 3 shards each (6 processes). Output
`outputs/2026-11-18_BTM_static_ceiling/E<E>/shard<k>/{summary,iterations}.csv`. Estimated about 2 h.

## Milestones

| Time (11-18) | |
|---|---|
| 22:17 | Running, 6 processes, no errors after 100 s |
| 00:26 (11-19) | Done (EXIT 0, all 6 processes); median 260 s per target. Results below |

## Results (89 val targets, cap 4.555)

| | E 3.8 | E 7.6 |
|---|---|---|
| holdable (both settled markers within 3) | 46.1% | 75.3% |
| **holdable under the cap** | **38.2%** | **70.8%** |
| holdable, but only over the cap | 7 (lowest settled p99 4.62–5.43) | 4 (4.57–5.04) |
| lowest settled p99 of the holdable targets, median | 4.04 | 3.62 |
| not holdable | 48 | 22 |
| … of these, reached a gripper state limit | 44 | 22 |
| … closest approach (larger marker distance), median (IQR) | 7.2 (4.8–10.0) | 4.4 (3.8–6.1) |
| … settled p99 at the closest approach over the cap | 41 | 9 |
| … still closing by > 1 unit over the last 3 moves (not converged) | 19 | 4 |

Against the episode experts at E 3.8 (ILC pilot: DMC + ILC, safe success per target):

| | episode safe | episode not safe |
|---|---|---|
| static under cap | 32 | 2 |
| static not under cap | 6 | 49 |

- The two agree on 81 of 89 targets. The union (some method reaches the target safely) is **40 / 89 = 45%** at E 3.8.
- The not-holdable targets mostly drive a gripper to a state limit, mostly the pan limits that lift the markers (E 3.8: left pan at
  −45 in 27, right pan at +45 in 21, left depth at 0 in 10 of the 48; E 7.6: left pan −45 in 11, right pan +45 in 7
  of 22), with the strain already over the cap at the closest approach (41 of 48 at E 3.8). The limits are the
  gripper state limits in `sofa_env/scenes/bimanual_tissue_manipulation/scene_description.py`: each gripper pivots
  about a fixed trocar point (remote centre of motion) up and to the side of the 80 × 60 sheet, at (±144, 108);
  pan ∈ [−45°, 45°] (rotation about the trocar) and depth ∈ [−156, 0] (insertion along the shaft; start −130, 0 =
  pulled back to the trocar). By the probe Jacobian at E 38, left pan toward −45 and right pan toward +45 move
  their markers mostly up (+y), and left depth toward 0 moves the left marker up and left: the limits stop the
  grippers lifting the sagging sheet further. The val targets come from the human
  demos on the stiffer spring tissue; on the soft FEM sheet, which sags under its mass, many need more pull than the
  gripper workspace and the cap allow.
- Limits of the check: it is not a strict bound either way. It can miss targets (19 at E 3.8 were still closing
  after 10 moves; Newton with a Broyden Jacobian can run into a limit that another path would avoid), and an episode
  only needs a momentary entry into the targets (6 targets were safe in episodes but not here). Even if all 19
  unconverged targets became holdable under the cap, E 3.8 would be at most about 59%.

**Conclusion:** 90% safe success at E 3.8 or 7.6 is not reachable in the current task definition (these targets,
cap 4.555, these gripper limits) by improving the expert: about 40–45% (E 3.8) and 71–75% (E 7.6) of the targets
are reachable under the cap at all with the methods tried. At E 19 the portfolio expert already reaches 92% safe
(`2026-11-13_btm_expert_mpc.md`).

Options (the user's call; none started):
1. Aim for 90% at the E where it is feasible (E ≥ about 19) and report soft E relative to the feasible targets.
2. Change the task at soft E: targets reachable at that E (e.g. resample the val/train targets, or keep only those
   holdable under the cap), a cap that scales with E, or wider gripper limits.
3. Within the current task, the most an expert can add at E 3.8 is about 45% → maybe 55–60% (if the unconverged
   targets are reachable); a policy would land below that.

## Visual check (2026-11-21)

`scripts/plot_btm_ceiling_figure.py` (new) renders the scene headless (480 px, fixed camera) and writes
`outputs/2026-11-18_BTM_static_ceiling/figure_trajectory_060.png`:
- (a, b) rest at E 38 and E 3.8: the markers rest at y ≈ 0.7 at E 38 and y ≈ −26 at E 3.8 (x ≈ ±21); the sheet hangs
  in a V between the grippers at E 3.8.
- (c) target 060 at E 38, the recorded expert demo replayed: reached (distance 2.8, p99 3.94) with pans 1° / 10°.
- (d) the same target at E 3.8 at the static check's closest command (slow move, 250-step hold): pans at −45° / +45°
  (both limits), distance 4.0, settled p99 5.29 (over the cap).
- (e) all 89 target pairs lie at y ≈ 7–41, above the rest markers at both E; at E 3.8 every target needs ≥ 33 units
  of lift. The targets not held under the cap are spread over that range, more of them high (y > 30) and outer.
