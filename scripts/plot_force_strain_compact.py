"""Paper figure (single column): the simulator's force readout does not track tissue strain (GLT baseline).

Compact version of scripts/plot_force_strain_figure.py:
(a) median peak force and median peak p99 strain per E, each normalized to its median at --reference-e;
(b) per-episode peak force vs peak p99 strain, coloured by E (log colour scale), with Pearson's r.

Example:
    python scripts/plot_force_strain_compact.py --sweep-dir outputs/2026-10-30_touch_diagnostics_sweep \
        --out outputs/2026-11-09_force_strain_figure/force_vs_strain_compact
"""

import argparse

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedLocator, NullLocator
from scipy.stats import pearsonr, spearmanr


def tick_label(value):
    return f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep-dir", required=True)
    parser.add_argument("--out", required=True, help="output path without extension; writes .pdf and .png")
    parser.add_argument("--reference-e", type=float, default=1500)
    parser.add_argument("--seed", type=int, default=0, help="for the random drawing order of the scatter")
    args = parser.parse_args()

    episodes = pd.read_csv(Path(args.sweep_dir) / "episodes.csv")
    force, strain = "peak_tissue_force", "peak_gallbladder_p99_strain"
    medians = episodes.groupby("young_modulus")[[force, strain]].median()
    normalized = medians / medians.loc[args.reference_e]
    r, p = pearsonr(episodes[force], episodes[strain])
    rho = spearmanr(episodes[force], episodes[strain])[0]
    print(normalized.round(3).to_string())
    print(f"Pearson r {r:.3f} (p {p:.2f}), Spearman rho {rho:.3f}, {len(episodes)} episodes")

    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.8, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(3.5, 1.85), gridspec_kw={"width_ratios": [1, 1.15]})

    # (a) normalized medians
    E = normalized.index.to_numpy(dtype=float)
    ax_a.set_xscale("log")
    ax_a.grid(True, which="major", linestyle=":", linewidth=0.5, color="#c8c8c8", zorder=0)
    ax_a.axvline(args.reference_e, color="#8a8a8a", linestyle="--", linewidth=0.8, zorder=1)
    ax_a.plot(E, normalized[force], color="#555555", marker="o", linewidth=1.2, markersize=3.5, label="Peak force", zorder=3)
    ax_a.plot(E, normalized[strain], color="#d95f02", marker="s", linestyle="--", linewidth=1.2, markersize=3.5, label="Peak p99 strain", zorder=3)
    ax_a.xaxis.set_major_locator(FixedLocator(E))
    ax_a.xaxis.set_minor_locator(NullLocator())
    ax_a.set_xticklabels([tick_label(v) for v in E])
    ax_a.set_xlim(E.min() / 1.25, E.max() * 1.25)
    ax_a.set_ylim(0.4, 1.4)
    ax_a.set_xlabel("$E$ (sim. units)")
    ax_a.set_ylabel("Normalized to $E_{train}$")
    ax_a.set_title("(a) Median per $E$")
    ax_a.legend(loc="lower left", frameon=False, handlelength=1.5, handletextpad=0.4, borderaxespad=0.2, fontsize=6.2)

    # (b) per-episode scatter, coloured by E on a log scale
    order = np.random.default_rng(args.seed).permutation(len(episodes))  # random order so no E is painted on top
    shuffled = episodes.iloc[order]
    norm = LogNorm(vmin=E.min(), vmax=E.max())
    points = ax_b.scatter(shuffled[strain], shuffled[force], c=shuffled.young_modulus, cmap="viridis", norm=norm, s=4, alpha=0.8, edgecolor="none", zorder=3)
    ax_b.grid(True, which="major", linestyle=":", linewidth=0.5, color="#c8c8c8", zorder=0)
    ax_b.set_xlabel("Peak p99 strain")
    ax_b.set_ylabel("Peak force (sim.)")
    ax_b.set_title("(b) Per episode, $r \\approx 0$")
    ax_b.text(0.97, 0.97, f"$r$ = {r:.2f}".replace("-", "−") + f"\n$n$ = {len(episodes)}", transform=ax_b.transAxes, ha="right", va="top", fontsize=6.3, bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85), zorder=5)
    colorbar = fig.colorbar(points, ax=ax_b, pad=0.03, fraction=0.08, aspect=18)
    colorbar.set_ticks(E)
    colorbar.set_ticklabels([tick_label(v) for v in E])
    colorbar.minorticks_off()
    colorbar.ax.tick_params(labelsize=6, length=2)
    colorbar.set_label("$E$", fontsize=7, labelpad=4)

    fig.tight_layout(pad=0.3, w_pad=0.6)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(out.with_suffix(suffix), dpi=300 if suffix == ".png" else None, bbox_inches="tight")
    print(f"Wrote {out}.pdf, {out}.png")


if __name__ == "__main__":
    main()
