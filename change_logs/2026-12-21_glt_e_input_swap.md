# 2026-12-21 — GLT test 1: same state, different E input (version B)

Goal: separate stiffness-conditioned (B, observes log E) from stiffness-aware (A, no E input) behaviour. Test 1 isolates the direct effect of the E input: identical observation history, only the E input swapped.

## Files (new only, no patch)
- `scripts/e_input_swap.py`: rebuilds B's inputs from recorded rollouts exactly as `compat_layer.update_observation_buffer` does (normalised tool states, velocities from normalised positions, reset padding), swaps the E input over 9 log-spaced values spanning B's training range (150–14,840), predicts the 12-step chunk with identical sampler random numbers for every E input.
- `scripts/plot_e_input_swap.py`: plots.
- Output: `outputs/2026-12-21_glt_e_input_swap/` (`chunks.npz`, `endpoints.csv`, `sensitivity.csv`, `check.csv`, `endpoint_change_vs_E_input.png`, `example_chunks.png`).

## Setup
- Policy B last (epoch 600), the step 1 confounder episodes in the default scene: 10 episodes each at true E 375 / 1500 / 6000.
- Moments (snapped back to decision steps, multiples of 12): reset, mid GRASP, first LIFT, mid LIFT, first TOUCH, TOUCH + 24. 180 states.
- Check: at the true E the predicted chunk equals the recorded action chunk (mean abs difference 0.00–0.01), so the inputs are rebuilt correctly. The sampler is effectively deterministic (3 Euler steps from sigma 10): changing the noise seed changes nothing, so every measured difference is caused by the E input.

## Results (change of the 12-step endpoint over the full E input range 150 → 14,840, i.e. ×100)
- Small per decision: median absolute change 0.01–1.8 (degrees or depth units) against typical chunk motion of 0.01–31. On the main motion axis of each phase it is 0.3–7% (gripper spin at reset 7%, gripper depth at mid GRASP 7%, jaw at first LIFT 2%, gripper depth at mid LIFT 0.3% and first TOUCH 0.9%).
- Concentrated in four places: reset (gripper spin, about −1 deg at high E), mid GRASP (gripper depth, +0.9 at high E vs −0.4 at low E), first LIFT (jaw), TOUCH + 24 (gripper depth, cauter tilt and pan, with wide spread between episodes).
- Nothing during LIFT and at the first TOUCH step: the lift pull (gripper depth) does not depend on the E input.
- The direction is state-dependent: for most action dimensions only 50–80% of episodes change in the same direction.
- Example (E1500/rollout_00000, TOUCH + 24): higher E input → gripper retracts about 3.5 less and the cauter turns further (tilt −12.5 vs −11.4, pan 41.7 vs 39.9) by the end of the chunk.

## Not yet done
Test 2 (closed-loop paired sweep A vs B) and test 3 (B with mismatched E input) would show whether these small per-chunk differences add up over an episode.
