"""Does tissue stiffness matter for bimanual_tissue_manipulation? Summarizes a scripts/stiffness_sweep.py run of one policy.

The swept value (column young_modulus in the sweep outputs) is the tissue's spring stiffness, set with
stiffness_key=tissue_stiffness.

Per stiffness, from episodes.csv:
    - success rate;
    - diverged: episodes where the simulation blew up (peak p99 strain above --diverged-strain). The cloth diverges
      for soft springs under fast gripper motion. These count as failures and are left out of the strain and force
      medians;
    - strain cap: the 95th percentile of the peak p99 strain at --reference-stiffness (computed from this sweep unless
      --strain-cap is given), as for grasp_lift_touch; over cap and safe success (successful and not over the cap);
    - median and interquartile range of peak p99 strain, peak force, final marker distance and episode length.

Writes to --out-dir:
    summary.csv: the numbers above per stiffness
    stiffness_sweep.png: rates (left) and medians with interquartile range (right) vs stiffness

Example:
    python scripts/plot_btm_stiffness_sweep.py --sweep-dir outputs/2026-11-05_BTM_stiffness_sweep --out-dir outputs/2026-11-05_BTM_stiffness_sweep/plots
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathlib import Path

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "^", "D"]
INK, MUTED, GRID = "#1f1f1d", "#3d3d3a", "#e0dfd9"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--reference-stiffness", type=float, default=90.0, help="default stiffness of the env, the training condition")
    parser.add_argument("--strain-cap", type=float, default=None, help="default: p95 of the peak p99 strain at --reference-stiffness")
    parser.add_argument("--x-label", default="tissue spring stiffness (sim units, log scale)")
    parser.add_argument("--reference-name", default="training stiffness", help="annotation of the --reference-stiffness line")
    parser.add_argument("--label", default="bimanual_tissue_manipulation baseline", help="start of the figure title")
    parser.add_argument("--diverged-strain", type=float, default=20.0, help="peak p99 strain above which an episode counts as diverged")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = pd.read_csv(Path(args.sweep_dir) / "episodes.csv").rename(columns={"young_modulus": "stiffness"})
    episodes["diverged"] = ~(episodes.peak_tissue_p99_strain <= args.diverged_strain)  # also catches NaN
    reference = episodes[(episodes.stiffness == args.reference_stiffness) & ~episodes.diverged]
    strain_cap = args.strain_cap if args.strain_cap is not None else float(np.percentile(reference.peak_tissue_p99_strain, 95))
    episodes["successful"] = (episodes.successful > 0) & ~episodes.diverged
    episodes["over_cap"] = episodes.diverged | (episodes.peak_tissue_p99_strain > strain_cap)
    episodes["safe_success"] = episodes.successful & ~episodes.over_cap

    rows = []
    for stiffness, group in episodes.groupby("stiffness"):
        valid = group[~group.diverged]
        row = {"stiffness": stiffness, "episodes": len(group)}
        for column in ["successful", "safe_success", "over_cap", "diverged"]:
            row[f"{column}_pct"] = 100 * group[column].mean()
        for column in ["peak_tissue_p99_strain", "peak_tissue_force", "final_distance", "episode_length"]:
            row[f"median_{column}"] = valid[column].median()
            row[f"q25_{column}"] = valid[column].quantile(0.25)
            row[f"q75_{column}"] = valid[column].quantile(0.75)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["strain_cap"] = strain_cap
    summary.to_csv(out_dir / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(f"strain cap {strain_cap:.3f} (given, or p95 of peak p99 strain at {args.reference_stiffness:g})")
        print(summary[["stiffness", "episodes", "successful_pct", "safe_success_pct", "over_cap_pct", "diverged_pct", "median_peak_tissue_p99_strain", "median_peak_tissue_force", "median_final_distance"]].round(3).to_string(index=False))

    plot(summary, strain_cap, args, out_dir)


def style(ax, title, ylabel, xlabel):
    ax.set_xscale("log")
    ax.set_title(title, fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def plot(summary, strain_cap, args, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.8))
    x = summary.stiffness
    ax = axes[0]
    for index, (column, label) in enumerate([("successful_pct", "success"), ("safe_success_pct", f"safe success (p99 strain ≤ {strain_cap:.2f})"), ("over_cap_pct", "over the strain cap"), ("diverged_pct", "simulation diverged")]):
        ax.plot(x, summary[column], color=COLORS[index], marker=MARKERS[index], linewidth=2, markersize=7, label=label, zorder=3)
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8, loc="center left")
    style(ax, "Episode outcomes", "% of episodes", args.x_label)

    for ax, (column, title, ylabel) in zip(
        axes[1:],
        [
            ("peak_tissue_p99_strain", "Peak p99 edge strain", "median, IQR (diverged excluded)"),
            ("peak_tissue_force", "Peak force on the tissue", "median, IQR (diverged excluded)"),
            ("final_distance", "Final marker-target distance", "median, IQR (diverged excluded)"),
        ],
    ):
        median = summary[f"median_{column}"]
        whiskers = [median - summary[f"q25_{column}"], summary[f"q75_{column}"] - median]
        ax.errorbar(x, median, yerr=whiskers, color=COLORS[0], marker=MARKERS[0], linewidth=2, markersize=7, elinewidth=1.2, capsize=3, zorder=3)
        if column == "peak_tissue_p99_strain":
            ax.axhline(strain_cap, color=INK, linestyle=":", linewidth=1.2, label=f"strain cap {strain_cap:.2f}")
            ax.legend(frameon=False, fontsize=8)
        if column == "peak_tissue_force":
            ax.set_yscale("log")
        style(ax, title, ylabel, args.x_label)

    for ax in axes:
        ax.axvline(args.reference_stiffness, color="#9b9a94", linestyle="--", linewidth=1)
    axes[0].annotate(args.reference_name, (args.reference_stiffness, 2), xytext=(4, 0), textcoords="offset points", fontsize=8, color=MUTED)
    fig.suptitle(f"{args.label}: {int(summary.episodes.iloc[0])} episodes per stiffness", fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(out_dir / "stiffness_sweep.png", dpi=150)
    print(f"Wrote {out_dir / 'stiffness_sweep.png'}")


if __name__ == "__main__":
    main()
