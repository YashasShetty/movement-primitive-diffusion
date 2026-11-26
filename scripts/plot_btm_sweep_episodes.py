"""Per-episode peak force and peak p99 strain of a bimanual_tissue_manipulation stiffness sweep, one panel per stiffness.

Reads episodes.csv of a scripts/stiffness_sweep.py run (stiffness_key=tissue_stiffness). In each panel, the x axis is
the episode: the 100 validation targets of seed 1, then those of seed 2. Episodes are marked as successful (filled),
failed (hollow) or diverged (triangle; peak p99 strain above --diverged-strain). Diverged strains are drawn at the
top edge of the strain panels, since their values (up to 1e6) are not meaningful.

Writes to --out-dir:
    peak_force_per_episode.png: shared log y axis, so the scaling of force with stiffness is visible
    peak_strain_per_episode.png: with the strain cap (--strain-cap, or p95 at --reference-stiffness, as in plot_btm_stiffness_sweep.py)

Example:
    python scripts/plot_btm_sweep_episodes.py --sweep-dir outputs/2026-11-05_BTM_stiffness_sweep --out-dir outputs/2026-11-05_BTM_stiffness_sweep/plots
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathlib import Path

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID, DIVIDER = "#1f1f1d", "#3d3d3a", "#e0dfd9", "#9b9a94"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--reference-stiffness", type=float, default=90.0)
    parser.add_argument("--diverged-strain", type=float, default=20.0)
    parser.add_argument("--strain-cap", type=float, default=None, help="default: p95 of the peak p99 strain at --reference-stiffness")
    parser.add_argument("--value-name", default="stiffness", help="name of the swept value in panel titles, e.g. E")
    parser.add_argument("--reference-name", default="training", help="marks the --reference-stiffness panel")
    parser.add_argument("--label", default="bimanual_tissue_manipulation baseline", help="start of the figure title")
    parser.add_argument("--strain-ceiling", type=float, default=8.0, help="top of the strain axis; diverged episodes are drawn here")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = pd.read_csv(Path(args.sweep_dir) / "episodes.csv").rename(columns={"young_modulus": "stiffness"})
    episodes["diverged"] = ~(episodes.peak_tissue_p99_strain <= args.diverged_strain)
    reference = episodes[(episodes.stiffness == args.reference_stiffness) & ~episodes.diverged]
    strain_cap = args.strain_cap if args.strain_cap is not None else float(np.percentile(reference.peak_tissue_p99_strain, 95))

    seeds = sorted(episodes.seed.unique())
    per_seed = int(episodes.episode.max()) + 1
    episodes["x"] = episodes.seed.map({seed: index for index, seed in enumerate(seeds)}) * per_seed + episodes.episode

    plot(episodes, "peak_tissue_force", "Peak force on the tissue per episode", "peak force (sim units, log scale)", out_dir / "peak_force_per_episode.png", args, seeds, per_seed, log=True)
    plot(episodes, "peak_tissue_p99_strain", "Peak p99 edge strain per episode", "peak p99 strain", out_dir / "peak_strain_per_episode.png", args, seeds, per_seed, log=False, strain_cap=strain_cap)


def plot(episodes, column, title, ylabel, path, args, seeds, per_seed, log, strain_cap=None) -> None:
    stiffnesses = sorted(episodes.stiffness.unique())
    columns = 4
    rows = int(np.ceil(len(stiffnesses) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 3.4 * rows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, stiffness in zip(axes, stiffnesses):
        group = episodes[episodes.stiffness == stiffness]
        good = group[~group.diverged & (group.successful > 0)]
        failed = group[~group.diverged & (group.successful <= 0)]
        diverged = group[group.diverged]
        y_diverged = diverged[column] if log else np.full(len(diverged), args.strain_ceiling)
        ax.scatter(good.x, good[column], s=16, color=BLUE, linewidths=0, alpha=0.85, zorder=3, label="successful")
        ax.scatter(failed.x, failed[column], s=22, facecolors="none", edgecolors=BLUE, linewidths=1.2, zorder=3, label="failed")
        ax.scatter(diverged.x, y_diverged, s=46, marker="^", color=ORANGE, edgecolors="white", linewidths=0.8, zorder=4, label="sim diverged" + ("" if log else " (drawn at the top)"))

        valid = group[~group.diverged][column]
        ax.axhline(valid.median(), color=MUTED, linewidth=1, zorder=2)
        if strain_cap is not None:
            ax.axhline(strain_cap, color=INK, linestyle=":", linewidth=1.2, zorder=2)
            over = int((group.diverged | (group[column] > strain_cap)).sum())
            note = f"median {valid.median():.2f} · over cap {over}/{len(group)}"
        else:
            note = f"median {valid.median():.3g} · p95 {valid.quantile(0.95):.3g}"
        for boundary in range(1, len(seeds)):
            ax.axvline(boundary * per_seed - 0.5, color=DIVIDER, linestyle="--", linewidth=0.8)
        training = f" ({args.reference_name})" if stiffness == args.reference_stiffness else ""
        ax.set_title(f"{args.value_name} {stiffness:g}{training}\n{note}", fontsize=10, color=INK, fontweight="bold" if training else "normal")
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    for ax in axes[len(stiffnesses):]:
        ax.set_visible(False)

    if log:
        axes[0].set_yscale("log")
    else:
        axes[0].set_ylim(0, args.strain_ceiling * 1.04)
    for ax in axes[::columns]:
        ax.set_ylabel(ylabel, color=MUTED)
    for ax in axes[-columns:]:
        ax.set_xlabel(f"episode ({' | '.join(f'seed {seed}' for seed in seeds)})", color=MUTED)

    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, linewidth=1))
    labels.append("median (diverged excluded)")
    if strain_cap is not None:
        handles.append(plt.Line2D([], [], color=INK, linestyle=":", linewidth=1.2))
        labels.append(f"strain cap {strain_cap:.2f}")
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"{args.label}: {title.lower()}", fontsize=11, color=INK, y=1.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
