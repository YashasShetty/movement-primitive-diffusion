# Change log: can soft-E targets be reached at all? Scripted expert on the BTM FEM scene at soft E

- **Date:** 2026-11-08
- **Base:** the working trees after `2026-11-07_btm_fem_baseline` (still uncommitted)
- **Changed:** `scripts/record_btm_expert_demos.py`: new `--probe-steps` (default 8, the old behaviour) for the
  finite-difference Jacobian probe. No patch; the script is untracked.
- **New:** `logs/run_btm_expert_soft_E.sh`, `logs/run_btm_expert_soft_E_probe30.sh`; outputs in
  `outputs/2026-11-08_BTM_expert_soft_E/E<E>[_probe30]/` (summary.csv, jacobian.npy, the successful demos).
- **Status:** done.

## Goal

Before training versions A/B/C for BTM (user question: would conditioning on stiffness change success, force, strain?),
check whether the soft-E targets can be reached at all. The frozen FEM baseline gets 2.8% / 30.9% / 91.0% at
E 3.8 / 7.6 / 19. Scripted expert (noise-free), the same 89 val targets, FEM, mass 50, ν 0.45; Jacobian estimated
in the scene at each E.

## Probe length

The soft sheet responds slowly: the 8-step probe underestimates the gripper→marker Jacobian at E 3.8 about 30×
(singular values 0.064 0.049 0.007 0.007 after 8 steps, 1.96 1.53 0.70 0.51 after 30). At E 38, 8 and 30 steps
agree (1.01 0.70 0.47 0.28 vs 1.00 0.63 0.38 0.22). So the soft-E runs use `--probe-steps 30`.

## Results

| E (× 38) | expert, 8-step probe | expert, 30-step probe | FEM baseline (2 seeds) | reached by expert or baseline | expert successes: median steps / peak p99 |
|---|---|---|---|---|---|
| 3.8 (0.1×) | 0% | 13.5% | 2.8% | 15 / 89 (17%) | 82 / 3.48 |
| 7.6 (0.2×) | 0% | 43.8% | 30.9% | 50 / 89 (56%) | 92 / 3.54 |
| 19 (0.5×) | 38.2% | 66.3% | 91.0% | 86 / 89 (97%) | 95 / 3.54 |
| 38 (control) | 100% | – | 97.2% | 89 / 89 | 87 / 3.40 |

- All expert failures run to the time limit (median final distance 11–14).
- **The expert is not a ceiling at soft E:** at E 19 it is worse than the frozen policy (66% vs 91%). It uses one
  Jacobian from the reset state and gains tuned at E 38; the soft sheet's response changes as it is stretched.
- **Lower bounds on what is reachable** (union of expert and baseline): 17% at 0.1×, 56% at 0.2×, 97% at 0.5×.
  So conditioning has room at 0.2× (baseline 31% vs ≥ 56%) and some at 0.1× (3% vs ≥ 17%); at 0.5× little.
- When the soft sheet is reached, it is reached at moderate strain (expert successes 3.48–3.54, about the training
  E's 3.40). The baseline's high soft-E strain (median 4.2–4.8) comes from failed episodes.

## Consequence for A/B/C

Training data at soft E cannot come from this expert as is (fewer successes than the frozen policy at 0.5×, 13.5%
at 0.1×). Options: a better soft-E expert (re-estimate the Jacobian during the episode, gains per E), or, as for GLT,
filtered rollouts of the FEM baseline plus the expert's successes. Not started.
