# Change log: version C step 2, how sensitive is policy B to a wrong stiffness input?

- **Date:** 2026-11-03
- **Base:** the working tree after `2026-11-03_estimator_feasibility` (both repos still uncommitted)
- **Patch file:** `change_logs/2026-11-03_estimator_sensitivity.patch` (compat layer, plus a fifth plot colour in
  `scripts/plot_model_comparison.py`). Nothing in `../sofa_env` changed.
- **Status:** uncommitted working-tree change. Sweeps finished 2026-11-04 05:32, all with exit code 0.

## Goal

Step 1 (`2026-11-03_estimator_feasibility.md`) showed that an estimator can recover E to within about ×1.1–1.6 from
LIFT onwards, but has no information during GRASP. This step measures what that costs B last, the version B
checkpoint from epoch 600 (`2026-10-31_train_mixed_E.md`), by feeding it a deliberately wrong `log_young_modulus`:
- **×0.5 and ×2:** a constant estimation error, larger than the ones step 1 found.
- **Fixed 1500:** no stiffness information at all. 1500 is the default E and the geometric middle of the training
  range 150–15000.
- **Reveal at LIFT:** 1500 until the first LIFT step, then the true E. This is what an estimator could deliver at
  best.

## Files changed

### `movement_primitive_diffusion/workspaces/grasp_lift_touch/compat_layer.py`
New arguments; the defaults leave behaviour unchanged:
- `observed_young_modulus_scale: float = 1.0`: the policy observes the true E × scale.
- `observed_young_modulus_value: Optional[float] = None`: the policy observes this fixed value instead.
- `observed_young_modulus_reveal_phase: Optional[int] = None`: the fixed value is observed until this phase is
  first reached (1 = LIFT). After that it observes the true E × scale, for the rest of the episode even if the phase
  falls back after a lost grasp. It requires `observed_young_modulus_value`.
- A new property `observed_young_modulus` holds this logic. `update_observation_buffer` now uses it instead of the
  true E. The reveal flag is reset in `reset()`.
- The recorder still stores the **true** E in `young_modulus.npz`.

### `scripts/plot_model_comparison.py`
- A fifth colour (`#8f5bd6`), marker and line style, so it can plot five models. Before, it stopped at four.

## Verification
- **Direct env check** (scratchpad script `check_observed_E.py`). It builds one env from B's run config with true
  E = 6000, then reads the observed value, denormalized, at reset, after setting the phase to LIFT, and after setting
  it back to GRASP:

  | condition | reset | LIFT | back to GRASP |
  |---|---|---|---|
  | default | 6000 | 6000 | 6000 |
  | scale 0.5 | 3000 | 3000 | 3000 |
  | fixed 1500 | 1500 | 1500 | 1500 |
  | reveal at LIFT | 1500 | 6000 | 6000 |

- The override reaches the sweep: `to_change` in `outputs/2026-11-03_sensitivity_scale_0.5/.hydra/config.yaml`
  holds `observed_young_modulus_scale: 0.5`.
- The patch reverse-applies cleanly (`git apply --reverse --check`).

## Runs

The runs go one after the other, starting 2026-11-03 21:24, with the SOFA env vars from
`2026-10-17_sofa_env_in_mpd.md` set. Each run is `scripts/stiffness_sweep.py` with B's run config and
`model_last_epoch.pth`, at E = 100, 375, 1500, 6000 and 10000, seeds 1 and 2, 50 episodes each: 500 episodes per
condition, about 2 h each.
```bash
CB=outputs/2026-10-31_train_B_train_prodmp_transformer_mixed_E_input/.hydra/config.yaml
W=wandb/offline-run-20261031_071013-tdrvm7wh/files/model_last_epoch.pth
P=+to_change.workspace_config.env_config
python scripts/stiffness_sweep.py config=$CB weights=$W "young_moduli=[100,375,1500,6000,10000]" "seeds=[1,2]" \
  hydra.run.dir=outputs/2026-11-03_sensitivity_<name> <override>
```

| name | override |
|---|---|
| `scale_0.5` | `$P.observed_young_modulus_scale=0.5` |
| `scale_2` | `$P.observed_young_modulus_scale=2.0` |
| `fixed_1500` | `$P.observed_young_modulus_value=1500.0` |
| `reveal_at_lift` | `$P.observed_young_modulus_value=1500.0 $P.observed_young_modulus_reveal_phase=1` |

The reference with the true E is seeds 1 and 2 of `outputs/2026-11-01_sweep_B_last`: same checkpoint, E values,
seeds and episodes.


## Results

`outputs/2026-11-03_sensitivity_sweep_plots/comparison.png` and `comparison.csv`. The reference (seeds 1 and 2 of
`2026-11-01_sweep_B_last`, E = 100, 375, 1500, 6000, 10000) is copied to
`outputs/2026-11-03_sensitivity_reference_true/episodes.csv` for the plot script. 100 episodes per cell.

Success / safe success / over the strain cap, in % of episodes:

| E | true E | fixed 1500 | reveal at LIFT | true × 0.5 | true × 2 |
|---|---|---|---|---|---|
| 100 | 86 / 51 / 41 | 90 / 47 / 49 | 88 / 46 / 49 | 96 / 56 / 44 | 86 / 46 / 46 |
| 375 | 86 / 75 / 15 | 91 / 72 / 24 | 86 / 66 / 24 | 78 / 71 / 16 | 88 / 74 / 20 |
| 1500 | 93 / 89 / 6 | 94 / 91 / 4 | 93 / 90 / 5 | 89 / 83 / 6 | 94 / 87 / 7 |
| 6000 | 78 / 78 / 0 | **63** / 63 / 0 | 82 / 82 / 0 | 78 / 78 / 0 | 89 / 89 / 0 |
| 10000 | 71 / 71 / 0 | 65 / 65 / 0 | 76 / 76 / 0 | 68 / 68 / 0 | **84** / 84 / 0 |
| **mean** | 82.8 / 72.8 / 12.4 | 80.6 / 67.6 / 15.4 | 85.0 / 72.0 / 15.6 | 81.8 / 71.2 / 13.2 | 88.2 / 76.0 / 14.6 |

**How big is the noise?** At E = 1500, true E, fixed 1500 and reveal at LIFT all give the policy the same input, so
their differences are pure run-to-run noise. They differ by up to 2 points in every metric (success 93 / 94 / 93).
With 100 episodes per cell, a difference has a standard error of about 5–6 points. Fisher's exact test against
true E, per cell (40 tests), gives p < 0.1 in only 4 cells. That is about what chance alone would give, so single
cells mean little. Pooled tests over two E values are more reliable:

| condition | success at E = 6000 + 10000 (of 200) | over the cap at E = 100 + 375 (of 200) |
|---|---|---|
| true E | 149 | 56 |
| fixed 1500 | 128 (p = 0.03) | 73 (p = 0.09) |
| reveal at LIFT | 158 (p = 0.34) | 73 (p = 0.09) |
| true × 0.5 | 146 (p = 0.82) | 60 (p = 0.74) |
| true × 2 | **173 (p = 0.004)** | 66 (p = 0.33) |

The relative stress estimate (E × median peak p99 strain vs true E) stays within −3% to +3% in every condition and
every E. The median first TOUCH step moves by at most 3 steps.

Findings:
- **Stiffness information matters, mainly for stiff tissue.** Without it (fixed 1500), B last loses 21 of 200
  successes at E = 6000 and 10000 (p = 0.03). At soft E, over-cap rises from 56 to 73 of 200 (p = 0.09, weak).
- **The true E from LIFT on is enough for stiff tissue.** Reveal at LIFT gets 158 of 200 at high E, no worse than
  true E. It does not recover the soft-E over-cap rate: 73 of 200, the same as fixed 1500 (p = 0.09, weak).
  - The peak strain happens late, in TOUCH (median step 195–200 at every E and in every condition), not in GRASP.
  - Still, at E = 375 the median strain curves of reveal and fixed 1500 are nearly the same up to step 140, and below
    true E (0.23 vs 0.34 at step 110). So during GRASP the wrong input seems to change how the tissue is grasped,
    and that carries through to TOUCH. This is a hypothesis; the per-step strain file has no phase labels to
    confirm it.
- **Factor-2 errors do not hurt measurably.** True × 0.5 is the same as true E within noise. True × 2 is **better**
  than true E: 173 vs 149 successes at high E (p = 0.004), and its soft-E over-cap rate is not significantly
  higher (66 vs 56).
  - So B last under-reacts to high E. Telling it the tissue is stiffer than it is improves the result.
  - This matches the held-out sweep (`2026-10-31_train_mixed_E.md`), where B last falls from 91% at 1500 to 74% at
    10000.

**What this means for the estimator (step 3):**
- **Accuracy needed:** step 1 found errors of about ×1.1–1.6 at the first TOUCH. That is well inside the factor 2
  that B last tolerates. Accuracy is not the bottleneck.
- **A GRASP prior of 1500 is enough for stiff tissue**, which is where most successes are lost. It may cost a few
  points of over-cap at soft E (weak evidence). One option: a prior below 1500 during GRASP, since erring soft early
  and stiff later matches the direction that looks safer in each phase. Not tested.
- **A bias towards overestimating E is not harmful** and may help. This points at B last itself, not at the
  estimator: the input could be rescaled, or B retrained with more high-E data.

## Limitations
- 100 episodes per cell; most single-cell differences are within noise (see above).
- Only 5 E values and 2 seeds. E = 100 is outside the training range.
- The conditions are constant errors or a clean switch at LIFT. A real estimator's error changes step by step and
  can jump around, which was not tested.
- B last only. B best might react differently.

## Next steps (not done)
- **Step 3: the real estimator.** Tracking points plus phase, K = 30, mean and variance output. Train on the baseline
  rollouts plus new rollouts from B last. Then plug it into B last (C1) and compare with these results.
- Optional and cheap: reveal at LIFT with a soft GRASP prior (for example 375), to test the over-cap hypothesis
  above.

## How to revert

The patches are stacked. Revert this one **before** `2026-10-31_train_mixed_E.patch`, which edits the same file:
```bash
git apply --reverse --check change_logs/2026-11-03_estimator_sensitivity.patch
git apply --reverse change_logs/2026-11-03_estimator_sensitivity.patch
```
The sweep outputs `outputs/2026-11-03_sensitivity_*` are not touched by the patch. Revert the patch before the
2026-10-31 one also because both edit `scripts/plot_model_comparison.py`.
