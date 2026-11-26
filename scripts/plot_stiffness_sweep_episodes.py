"""Per-episode plots for the gallbladder stiffness sweep (scripts/stiffness_sweep.py).

One figure per Young's modulus, with panels over the episode number: peak force, mean force, peak strain (only for
sweeps that recorded it, i.e. with a peak_gallbladder_p99_strain column), and success.
The seeds are placed one after another on the x-axis (seed 1 = episodes 0-49, seed 2 = 50-99, ...), each in its own
color, with consecutive episodes connected by lines. Successful episodes are dots, failed episodes are crosses.

Usage:
    python scripts/plot_stiffness_sweep_episodes.py \
        --result-dirs outputs/2026-10-26_stiffness_sweep/E1500 outputs/2026-10-26_stiffness_sweep/others \
        --out-dir outputs/2026-10-26_stiffness_sweep/plots/per_episode
"""

import argparse
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from collections import defaultdict
from matplotlib.lines import Line2D
from pathlib import Path

# Reference palette (dataviz skill, light mode): categorical slots 1-3 in fixed order, chart chrome and ink
SEED_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": TEXT_SECONDARY,
        "ytick.labelcolor": TEXT_SECONDARY,
        "legend.frameon": False,
        "legend.labelcolor": TEXT_SECONDARY,
        "font.size": 10,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def load(result_dirs):
    """{young_modulus: {seed: {key: array over episodes, sorted by episode number}}}"""
    rows = defaultdict(lambda: defaultdict(list))
    for result_dir in result_dirs:
        with open(Path(result_dir) / "episodes.csv") as file:
            for row in csv.DictReader(file):
                row = {key: float(value) for key, value in row.items()}
                rows[row["young_modulus"]][int(row["seed"])].append(row)
    data = {}
    for young_modulus, seeds in sorted(rows.items()):
        data[young_modulus] = {}
        for seed, episodes in sorted(seeds.items()):
            episodes.sort(key=lambda row: row["episode"])
            data[young_modulus][seed] = {key: np.array([row[key] for row in episodes]) for key in episodes[0]}
    return data


def sequential_episodes(seeds):
    """Place the seeds one after another on the x-axis: {seed: (x values, start, end)}"""
    placed = {}
    offset = 0
    for seed, values in seeds.items():
        num_episodes = len(values["episode"])
        placed[seed] = (offset + np.arange(num_episodes), offset, offset + num_episodes)
        offset += num_episodes
    return placed


def mark_seed_boundaries(ax, placed):
    for _, start, _ in list(placed.values())[1:]:
        ax.axvline(start - 0.5, color=MUTED, linewidth=1, linestyle=":", zorder=1)


def success_and_failure_markers(ax, x, y, successful, color):
    """Dots for successful episodes, crosses for failed ones"""
    ax.scatter(x[successful], y[successful], s=30, marker="o", color=color, linewidths=0, zorder=3)
    ax.scatter(x[~successful], y[~successful], s=40, marker="x", color=color, linewidths=1.8, zorder=4)


def force_panel(ax, seeds, placed, key, ylabel, title):
    for color, (seed, values) in zip(SEED_COLORS, seeds.items()):
        x, start, end = placed[seed]
        successful = values["successful"].astype(bool)
        ax.plot(x, values[key], color=color, linewidth=1.5, alpha=0.7, zorder=2)
        success_and_failure_markers(ax, x, values[key], successful, color)
        ax.hlines(np.mean(values[key]), start - 0.5, end - 0.5, color=color, linewidth=1.5, linestyle="--", zorder=2)
    mark_seed_boundaries(ax, placed)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.set_ylim(bottom=0)


def success_panel(ax, seeds, placed):
    for color, (seed, values) in zip(SEED_COLORS, seeds.items()):
        x, start, end = placed[seed]
        successful = values["successful"].astype(bool)
        success_and_failure_markers(ax, x, np.zeros(len(x)), successful, color)
        ax.annotate(f"seed {seed}: {100 * successful.mean():.0f}% success", ((start + end - 1) / 2, 0), xytext=(0, 12), textcoords="offset points", ha="center", va="bottom", color=TEXT_SECONDARY)
    mark_seed_boundaries(ax, placed)
    ax.set_yticks([])
    ax.set_ylim(-0.6, 1.0)
    ax.grid(axis="y", visible=False)
    ax.set_title("Success (dot = success, cross = failure)", loc="left")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--reference-young-modulus", type=float, default=1500.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for young_modulus, seeds in load(args.result_dirs).items():
        placed = sequential_episodes(seeds)
        has_strain = "peak_gallbladder_p99_strain" in next(iter(seeds.values()))
        height_ratios = [3, 3, 3, 1.1] if has_strain else [3, 3, 1.1]
        fig, axes = plt.subplots(len(height_ratios), 1, figsize=(14, 11.5 if has_strain else 8.5), sharex=True, gridspec_kw={"height_ratios": height_ratios})
        force_panel(axes[0], seeds, placed, "peak_tissue_force", "Peak force (sim units)", "Peak force on the gallbladder per episode (dashed: mean per seed)")
        force_panel(axes[1], seeds, placed, "mean_tissue_force", "Mean force (sim units)", "Mean force on the gallbladder per episode (dashed: mean per seed)")
        if has_strain:
            force_panel(axes[2], seeds, placed, "peak_gallbladder_p99_strain", "Peak p99 edge strain", "Peak strain of the gallbladder per episode, 99th percentile over edges (dashed: mean per seed)")
        ax_success = axes[-1]
        success_panel(ax_success, seeds, placed)

        num_episodes = max(end for _, _, end in placed.values())
        ax_success.set_xlim(-1.5, num_episodes + 0.5)
        ax_success.set_xlabel("Episode number (seeds run one after another, separated by dotted lines)")

        handles = [Line2D([], [], marker="o", linestyle="-", linewidth=1.5, markersize=6, color=color, label=f"seed {seed}") for color, seed in zip(SEED_COLORS, seeds)]
        handles.append(Line2D([], [], marker="x", linestyle="", markersize=7, markeredgewidth=1.8, color=MUTED, label="failed episode"))
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.985), ncol=len(handles))
        fig.suptitle(f"Young's modulus E = {young_modulus:g} ({young_modulus / args.reference_young_modulus:g}× training value)", x=0.06, y=0.99, ha="left", fontsize=13, color=TEXT_PRIMARY)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(out_dir / f"episodes_E{young_modulus:g}.png")
        plt.close(fig)
        print(f"Wrote {out_dir / f'episodes_E{young_modulus:g}.png'}")


if __name__ == "__main__":
    main()
