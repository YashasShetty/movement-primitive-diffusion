# Change log: version C step 1, offline feasibility check of a stiffness estimator

- **Date:** 2026-11-03
- **Base:** the working tree after `2026-10-31_train_mixed_E` (both repos still uncommitted)
- **Patch file:** `change_logs/2026-11-03_estimator_feasibility.patch` (one new script). Nothing else in this repo or
  in `../sofa_env` changed.
- **Status:** uncommitted working-tree change. Analysis only: no simulation, no training of the policy.

## Goal

Version C replaces B's true `log_young_modulus` input with an estimate from recent observations. The user decided to
keep C specific to grasp-lift-touch (GLT) for now. Before building it, this step checks offline whether log(E) can be
estimated from what the policy observes, how soon in an episode, and how accurately. The data is the 600 recorded
rollouts at E = 150–15000 (`2026-10-30_rollout_recorder.md`).

## Files changed

### `scripts/stiffness_estimator_feasibility.py` (new)
- Loads every rollout of `--rollout-dirs` and splits by **episode** (seed 0): 420 train, 90 val, 90 test.
- **Input:** a causal window of the last K steps, padded with the first step at the start of an episode. The default
  window lengths are K = 1, 10 and 30. Three feature sets:
  - `all`: tracking points `gallbladder_state` (30 values), gripper state (5) and velocity (5), cauter state (4),
    phase;
  - `tools_only`: the same without the tracking points;
  - `gallbladder_only`: tracking points and phase.
- **Label:** log(E) of the episode.
- **Tracking noise:** Gaussian noise of std `--noise` (default σ = 0, 0.5, 2 sim units) is added to every tracking
  coordinate at every step, in train, val and test. Why: the settled shape at reset already predicts log E with a
  correlation of 0.996, but through differences of about 0.02 units (std per coordinate). No real tracker resolves
  that, so a noise-free result would overstate feasibility.
- **Models:**
  - `constant`: the mean of the training labels;
  - `ridge`: closed-form ridge regression, regularisation strength chosen on val;
  - `mlp`: 2×256 ReLU, AdamW, 60 epochs, best epoch on val.
  The ablations `tools_only` and `gallbladder_only` run only at the largest window.
- **Error:** reported as a factor, exp(|log E_pred − log E_true|). For example, 1.5 means 50% off in either
  direction.
- **Evaluation points:** reset, all GRASP / LIFT / TOUCH steps, and per episode the first LIFT and first TOUCH step.
  The first TOUCH step matters most, since failures happen in TOUCH.
- **Outputs:** `results.csv`, `error_vs_step.png` (median error vs steps relative to the first LIFT and first TOUCH)
  and `error_by_young_modulus.png` (estimated vs true E at the first TOUCH).
- It needs no new packages: numpy and torch only. scikit-learn is not installed in the `mpd` env.

## Run

```bash
python scripts/stiffness_estimator_feasibility.py \
  --rollout-dirs data/grasp_lift_touch_rollouts/wide_150_15000_seed100 \
  --out-dir outputs/2026-11-03_estimator_feasibility
```
It exited with code 0 after 4 min on the GPU.

## Results (90 test episodes)

Median error factor, window K = 30, all features:

| tracking noise σ | model | GRASP steps | first LIFT | LIFT steps | first TOUCH | TOUCH steps |
|---|---|---|---|---|---|---|
| – | constant | 3.26 | 3.44 | 3.61 | 3.44 | 3.26 |
| 0 | MLP | 2.88 | 1.52 | 1.15 | **1.10** | 1.08 |
| 0.5 | MLP | 3.36 | 2.76 | 1.32 | **1.12** | 1.06 |
| 2 | MLP | 3.58 | 3.91 | 1.75 | **1.22** | 1.09 |
| 2 | ridge | 3.38 | – | – | 1.47 | 1.20 |

Share of test episodes within ×1.5 at the first TOUCH step (MLP): **99% / 99% / 83%** for σ = 0 / 0.5 / 2.
90th-percentile error at that step: ×1.17 / ×1.36 / ×1.63.

First TOUCH step, MLP, median error factor by feature set and window:

| σ | all, K = 1 | all, K = 10 | all, K = 30 | tracking points only, K = 30 | tools only, K = 30 |
|---|---|---|---|---|---|
| 0 | 1.04 | 1.03 | 1.10 | 1.04 | 2.61 |
| 0.5 | 1.20 | 1.15 | 1.12 | 1.09 | 2.61 |
| 2 | 1.29 | 1.26 | 1.22 | **1.16** | 2.61 |

Findings:
- **E can be estimated once the tissue is loaded, but not before.**
  - During GRASP every model is about as bad as the constant guess (×3.3), even without noise. The MLP does not
    pick up the tiny reset signal, which is what we want.
  - With σ = 0 the error drops below ×1.5 at about the start of LIFT. With σ = 2 it does so about 35 steps into
    LIFT.
  - By the first TOUCH step (median step 166) it is ×1.1–1.2 at every noise level (`error_vs_step.png`).
- **The tracking points carry the information.** The tools alone reach only ×2.61, and that comes from how the
  baseline policy happens to move at different E, which will change under B. Tracking points alone are as good as
  all features or better (×1.16 vs ×1.22 at σ = 2). Adding the tool states mostly adds noise for the MLP.
- **History helps only with noise.** Without noise one step is enough (×1.04). With σ = 2, K = 30 gives ×1.22
  against ×1.29 for K = 1.
- **The error is spread evenly over E** (`error_by_young_modulus.png`). The few outliers at σ = 2 (up to about ×3)
  are at E = 300–3000.
- **The MLP beats ridge regression clearly** under noise (×1.22 vs ×1.47), so the relation is not linear.

**Conclusion:** an estimator is feasible for the phases where B's stiffness input matters most (LIFT, which drives
strain, and TOUCH, where failures happen). For GRASP it can only give a prior. Step 2 has to show whether B is
sensitive to E during GRASP, and whether an error of about ×1.2–1.6 at TOUCH is acceptable.

## Limitations
- **Distribution shift.** All rollouts come from the baseline policy, but C will run with B, which moves differently.
  The tools-only result shows that the estimator could pick up policy-specific movement. Rollouts from B last should
  be added before training the real estimator.
- **Noise model.** The noise is white, independent per coordinate and per step. Real tracking errors are correlated
  over time, can be biased, and points get occluded. σ = 2 is a guess, not a measured value.
- **Single split.** One split, one seed, 90 test episodes. Differences under about ×0.05 are not meaningful.
- **No extrapolation tested.** All E values lie in 150–15000. Out-of-range behaviour (E = 100 or 20000) is untested.
- **Point estimate only.** The estimator has no uncertainty output yet. The plan for the real estimator is a
  mean-and-variance output (Gaussian likelihood).

## Next steps (not done)
1. **Step 2: how sensitive is B?** Run B last with a wrong E input: true × 0.5, true × 2, a fixed 1500, and the true
   E only from the first LIFT step on. This gives the accuracy the estimator needs, and whether a prior during GRASP
   is good enough.
2. **Step 3: the real estimator.** Tracking points (plus phase) as input, K = 30, mean and variance output,
   trained on the baseline rollouts plus rollouts from B last.

## How to revert
```bash
git apply --reverse --check change_logs/2026-11-03_estimator_feasibility.patch
git apply --reverse change_logs/2026-11-03_estimator_feasibility.patch
```
This removes the script. `outputs/2026-11-03_estimator_feasibility/` is not touched; delete it by hand if no longer
needed.
