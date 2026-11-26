"""Per-episode plots of peak force, mean force and success from one episodes.csv of scripts/stiffness_sweep.py.

Usage:
    python scripts/plot_episodes.py --episodes outputs/2026-10-26_stiffness_sweep/E1500/episodes.csv \
        [--out outputs/2026-10-26_stiffness_sweep/E1500/episodes.png]

Episodes of all seeds are plotted one after the other on the x axis, with a divider between seeds.
"""

import argparse
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

# Reference palette (dataviz skill, light mode): categorical slots 1 and 2, chart chrome and ink
SERIES_1 = "#2a78d6"
SERIES_2 = "#eb6834"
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
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="Defaults to episodes.png next to the csv.")
    args = parser.parse_args()
    out = args.out or args.episodes.with_name("episodes.png")

    with open(args.episodes) as file:
        rows = list(csv.DictReader(file))
    rows.sort(key=lambda row: (float(row["seed"]), int(row["episode"])))

    seeds = np.array([int(float(row["seed"])) for row in rows])
    peak_force = np.array([float(row["peak_tissue_force"]) for row in rows])
    mean_force = np.array([float(row["mean_tissue_force"]) for row in rows])
    successful = np.array([float(row["successful"]) for row in rows]) > 0.5
    young_moduli = sorted({int(float(row["young_modulus"])) for row in rows})
    x = np.arange(len(rows))

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 3, 1.2]})
    fig.suptitle(
        f"Per-episode metrics, E = {', '.join(map(str, young_moduli))} "
        f"({len(rows)} episodes, success rate {successful.mean():.1%})",
        x=0.06,
        ha="left",
        color=TEXT_PRIMARY,
        fontsize=13,
    )

    for ax, values, title, ylabel in [
        (axes[0], peak_force, "Peak tissue force", "peak_tissue_force"),
        (axes[1], mean_force, "Mean tissue force", "mean_tissue_force"),
    ]:
        ax.plot(x, values, color=SERIES_1, linewidth=1.2, alpha=0.5, zorder=2)
        ax.scatter(x[successful], values[successful], s=18, color=SERIES_1, edgecolor=SURFACE, linewidth=1, zorder=3, label="Successful episode")
        ax.scatter(x[~successful], values[~successful], s=40, marker="X", color=SERIES_2, edgecolor=SURFACE, linewidth=1, zorder=4, label="Failed episode")
        ax.axhline(values.mean(), color=MUTED, linewidth=1, linestyle="--", zorder=1)
        ax.annotate(f"mean {values.mean():.2f}", (x[-1], values.mean()), xytext=(4, 0), textcoords="offset points", va="center", color=TEXT_SECONDARY, fontsize=9)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1.06), ncol=2)

    axes[2].scatter(x[successful], np.ones(successful.sum()), s=18, color=SERIES_1, edgecolor=SURFACE, linewidth=1)
    axes[2].scatter(x[~successful], np.zeros((~successful).sum()), s=40, marker="X", color=SERIES_2, edgecolor=SURFACE, linewidth=1)
    axes[2].set_title("Successful")
    axes[2].set_yticks([0, 1], ["no", "yes"])
    axes[2].set_ylim(-0.5, 1.5)
    axes[2].set_xlabel("Episode (seeds one after the other)")
    axes[2].grid(axis="y", visible=False)

    # Divider and label for each seed
    for seed in np.unique(seeds):
        indices = x[seeds == seed]
        for ax in axes:
            if indices[0] > 0:
                ax.axvline(indices[0] - 0.5, color=MUTED, linewidth=1, zorder=1)
        axes[0].text(indices.mean(), 1.0, f"seed {seed}", transform=axes[0].get_xaxis_transform(), ha="center", va="bottom", color=TEXT_SECONDARY, fontsize=9)
    axes[2].set_xlim(-1, len(rows))

    fig.tight_layout()
    fig.savefig(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
