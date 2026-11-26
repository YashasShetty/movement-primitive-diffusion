"""Paper figure: the version C1 stiffness estimator's error and predicted uncertainty vs episode step (GLT).

Runs the saved estimator (estimator.npz of scripts/train_stiffness_estimator.py) on the held-out test episodes of
that script (same rollout directories, same per-directory 70/15/15 split with --seed), every step, with Gaussian
tracking noise as at run time. Per episode step, over the test episodes still running at that step:
    - median error factor exp(|log E_estimate - log E_true|) (solid);
    - median predicted uncertainty as a sigma factor exp(--sigmas * sigma) (dashed; default 1 sigma).
Dashed vertical lines: median first LIFT and first TOUCH step of the test episodes. Steps where fewer than
--min-episodes episodes are still running are not plotted.

Example:
    python scripts/plot_estimator_figure.py \
        --estimator outputs/2026-11-04_stiffness_estimator/estimator.npz \
        --rollout-dirs data/grasp_lift_touch_rollouts/wide_150_15000_seed100 data/grasp_lift_touch_rollouts/B_last_wide_150_15000_seed101 \
        --out outputs/2026-11-09_estimator_figure/estimator_error
"""

import argparse
import sys

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import FixedLocator, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stiffness_estimator_feasibility import load_episodes, make_windows  # noqa: E402
from movement_primitive_diffusion.utils.stiffness_estimator import StiffnessEstimator  # noqa: E402

BLUE = "#0072b2"
ORANGE = "#d55e00"


def test_episodes(rollout_dirs, seed):
    """The test split of scripts/train_stiffness_estimator.py: the same permutation draws, in the same order."""
    rng = np.random.default_rng(seed)
    test = []
    for rollout_dir in rollout_dirs:
        episodes = load_episodes([rollout_dir])
        order = rng.permutation(len(episodes))
        n_train, n_val = int(0.7 * len(order)), int(0.15 * len(order))
        test += [episodes[i] for i in order[n_train + n_val :]]
    return test


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--estimator", required=True)
    parser.add_argument("--rollout-dirs", nargs="+", required=True, help="as given to train_stiffness_estimator.py, same order")
    parser.add_argument("--out", required=True, help="output path without extension; writes .pdf, .png and .csv")
    parser.add_argument("--seed", type=int, default=0, help="split seed of train_stiffness_estimator.py")
    parser.add_argument("--noise", type=float, default=2.0, help="tracking noise std (C1 uses 2)")
    parser.add_argument("--noise-seed", type=int, default=1)
    parser.add_argument("--min-episodes", type=int, default=20)
    parser.add_argument("--tolerance", type=float, default=2.0, help="error factor the policy tolerates (line)")
    parser.add_argument("--sigmas", type=float, default=1.0, help="uncertainty shown as exp(sigmas * sigma); 2 runs off a x5 axis in GRASP (x13)")
    parser.add_argument("--max-step", type=int, default=230, help="last episode step plotted")
    args = parser.parse_args()

    estimator = StiffnessEstimator(args.estimator)
    episodes = test_episodes(args.rollout_dirs, args.seed)
    x, y, steps, _, episode_indices = make_windows(episodes, estimator.feature_keys, estimator.window, args.noise, 1, np.random.default_rng(args.noise_seed))
    mean, log_variance = estimator.predict(x)
    error_factor = np.exp(np.abs(mean - y))
    sigma_factor = np.exp(args.sigmas * np.exp(0.5 * log_variance))

    frame = pd.DataFrame({"step": steps, "error_factor": error_factor, "sigma_factor": sigma_factor})
    per_step = frame.groupby("step").agg(episodes=("error_factor", "size"), median_error_factor=("error_factor", "median"), median_sigma_factor=("sigma_factor", "median")).reset_index()
    per_step = per_step[(per_step.episodes >= args.min_episodes) & (per_step.step <= args.max_step)]

    first = {name: [int(np.argmax(e["phase"][:, 0] >= value)) for e in episodes if (e["phase"][:, 0] >= value).any()] for name, value in [("LIFT", 1), ("TOUCH", 2)]}
    lift, touch = float(np.median(first["LIFT"])), float(np.median(first["TOUCH"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    per_step.round(4).to_csv(out.with_suffix(".csv"), index=False)
    print(f"{len(episodes)} test episodes; median first LIFT step {lift:g} (IQR {np.percentile(first['LIFT'], 25):g}-{np.percentile(first['LIFT'], 75):g}), first TOUCH {touch:g} (IQR {np.percentile(first['TOUCH'], 25):g}-{np.percentile(first['TOUCH'], 75):g}); plotted steps 0-{per_step.step.max()}")
    for name, window in [("GRASP", per_step.step < lift), ("LIFT", (per_step.step >= lift) & (per_step.step < touch)), ("TOUCH", per_step.step >= touch)]:
        print(f"  {name}: median error factor {per_step[window].median_error_factor.median():.2f}, median {args.sigmas:g}-sigma factor {per_step[window].median_sigma_factor.median():.2f}")

    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9})
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    ax.set_yscale("log")
    ax.grid(True, which="major", linestyle=":", linewidth=0.6, color="#c8c8c8", zorder=0)
    ax.plot(per_step.step, per_step.median_error_factor, color=BLUE, linewidth=1.6, label="Median error factor", zorder=3)
    sigma_label = "$\\sigma$" if args.sigmas == 1 else f"{args.sigmas:g}$\\sigma$"
    ax.plot(per_step.step, per_step.median_sigma_factor, color=BLUE, alpha=0.75, linestyle="--", linewidth=1.6, label=f"Predicted uncertainty ({sigma_label} factor)", zorder=3)
    for value in (lift, touch):
        ax.axvline(value, color="#8a8a8a", linestyle="--", linewidth=1, zorder=1)
    ax.axhline(args.tolerance, color=ORANGE, linestyle=":", linewidth=1.2, zorder=2)
    ax.axhline(1.5, color="#555555", linestyle=":", linewidth=1.2, zorder=2)

    x_max = per_step.step.max()
    ax.set_xlim(-10, x_max + 10)
    ax.set_ylim(0.95, 5.6)
    ax.yaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3, 5]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["×1", "×1.5", "×2", "×3", "×5"])
    text = dict(fontsize=7.5, color="#666666", va="top")
    ax.text(lift / 2, 5.0, "GRASP", ha="center", **text)
    ax.text(lift + 3, 5.0, "LIFT", ha="left", **text)
    ax.text(touch + 3, 5.0, "TOUCH", ha="left", **text)
    ax.annotate(f"policy tolerance ×{args.tolerance:g}", (x_max + 8, args.tolerance), xytext=(0, 2), textcoords="offset points", ha="right", va="bottom", fontsize=7.5, color=ORANGE)
    ax.annotate("×1.5", (x_max + 8, 1.5), xytext=(0, 2), textcoords="offset points", ha="right", va="bottom", fontsize=7.5, color="#555555")
    ax.set_xlabel("Episode step")
    ax.set_ylabel("Error factor in $E$")
    ax.legend(loc="lower left", frameon=False)

    fig.tight_layout()
    for suffix in (".pdf", ".png"):
        fig.savefig(out.with_suffix(suffix), dpi=300 if suffix == ".png" else None, bbox_inches="tight")
    print(f"Wrote {out}.pdf, {out}.png, {out}.csv")


if __name__ == "__main__":
    main()
