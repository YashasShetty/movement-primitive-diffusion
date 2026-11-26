"""Paper figure: the simulator's force readout does not track tissue strain (GLT baseline).

(a) Median peak force and median peak p99 strain per E, each normalized to its value at --reference-e (1500), with
    the interquartile range (normalized the same way) as a band: strain falls as the tissue stiffens, force does not.
(b) Per episode: peak force vs peak p99 strain, coloured by E, with Spearman's rho (pooled and within each E).

Reads episodes.csv of a GLT stiffness sweep (columns peak_tissue_force, peak_gallbladder_p99_strain).

Example:
    python scripts/plot_force_strain_figure.py --sweep-dir outputs/2026-10-30_touch_diagnostics_sweep \
        --out outputs/2026-11-09_force_strain_figure/force_vs_strain
"""

import argparse

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import FixedLocator, NullLocator
from scipy.stats import spearmanr

FORCE_COLOR, STRAIN_COLOR = "#555555", "#0072b2"
# sequential, one hue light -> dark for E (magnitude)
E_COLORS = ["#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b"]


def tick_label(value):
    return f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep-dir", required=True)
    parser.add_argument("--out", required=True, help="output path without extension; writes .pdf, .png and .csv")
    parser.add_argument("--reference-e", type=float, default=1500)
    parser.add_argument("--strain-cap", type=float, default=2.32)
    args = parser.parse_args()

    episodes = pd.read_csv(Path(args.sweep_dir) / "episodes.csv")
    force, strain = "peak_tissue_force", "peak_gallbladder_p99_strain"
    grouped = episodes.groupby("young_modulus")
    summary = pd.DataFrame(
        {
            "episodes": grouped.size(),
            **{f"{name}_{q}": grouped[column].quantile(level) for name, column in [("force", force), ("strain", strain)] for q, level in [("q25", 0.25), ("median", 0.5), ("q75", 0.75)]},
            "spearman_within_E": pd.Series({value: spearmanr(g[force], g[strain])[0] for value, g in grouped}),
        }
    ).rename_axis("young_modulus").reset_index()
    reference = summary.set_index("young_modulus").loc[args.reference_e]
    for name in ("force", "strain"):
        for q in ("q25", "median", "q75"):
            summary[f"{name}_{q}_norm"] = summary[f"{name}_{q}"] / reference[f"{name}_median"]
    rho_pooled, p_pooled = spearmanr(episodes[force], episodes[strain])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(out.with_suffix(".csv"), index=False)
    print(summary[["young_modulus", "episodes", "force_median", "strain_median", "force_median_norm", "strain_median_norm", "spearman_within_E"]].round(3).to_string(index=False))
    print(f"pooled Spearman rho {rho_pooled:.3f} (p {p_pooled:.2f}, {len(episodes)} episodes)")

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9})
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.1]})

    # (a) normalized medians with IQR bands
    E = summary.young_modulus.to_numpy(dtype=float)
    ax_a.set_xscale("log")
    ax_a.grid(True, which="major", linestyle=":", linewidth=0.6, color="#c8c8c8", zorder=0)
    ax_a.axvline(args.reference_e, color="#8a8a8a", linestyle="--", linewidth=1, zorder=1)
    ax_a.axhline(1, color="#8a8a8a", linewidth=0.6, zorder=1)
    for name, color, marker, linestyle, label in [("force", FORCE_COLOR, "o", "--", "Peak force"), ("strain", STRAIN_COLOR, "s", "-", "Peak p99 strain")]:
        ax_a.fill_between(E, summary[f"{name}_q25_norm"], summary[f"{name}_q75_norm"], color=color, alpha=0.13, linewidth=0, zorder=2)
        ax_a.plot(E, summary[f"{name}_median_norm"], color=color, marker=marker, linestyle=linestyle, linewidth=1.6, markersize=5.5, label=f"{label} (median)", zorder=3)
    ax_a.xaxis.set_major_locator(FixedLocator(E))
    ax_a.xaxis.set_minor_locator(NullLocator())
    ax_a.set_xticklabels([tick_label(v) for v in E])
    ax_a.set_xlim(E.min() / 1.3, E.max() * 1.3)
    ax_a.set_ylim(0, 2.0)
    ax_a.set_xlabel("Tissue stiffness $E$ (sim. units)")
    ax_a.set_ylabel(f"Relative to $E$ = {args.reference_e:g}")
    ax_a.set_title("(a) Force and strain vs stiffness")
    ax_a.legend(loc="upper right", frameon=False)
    ax_a.text(0.03, 0.04, "bands: interquartile range", transform=ax_a.transAxes, fontsize=7.5, color="#666666")

    # (b) per-episode scatter coloured by E
    ax_b.grid(True, which="major", linestyle=":", linewidth=0.6, color="#c8c8c8", zorder=0)
    colors = E_COLORS[-len(E) :] if len(E) <= len(E_COLORS) else plt.cm.Blues(np.linspace(0.3, 1, len(E)))
    for value, color in zip(E, colors):
        group = episodes[episodes.young_modulus == value]
        ax_b.scatter(group[strain], group[force], s=7, color=color, edgecolor="none", alpha=0.8, label=f"$E$ = {tick_label(value)}", zorder=3)
    ax_b.axvline(args.strain_cap, color="#d55e00", linestyle=":", linewidth=1.1, zorder=2)
    ax_b.text(args.strain_cap, 0.02, f" cap {args.strain_cap:g}", transform=ax_b.get_xaxis_transform(), fontsize=7.5, color="#d55e00", va="bottom", ha="left")
    within = summary.spearman_within_E
    ax_b.text(0.03, 0.80, f"Spearman $\\rho$ = {rho_pooled:.2f} (all {len(episodes)} episodes)\nwithin each $E$: {within.min():.2f} to {within.max():.2f}".replace("-", "−"), transform=ax_b.transAxes, fontsize=7.5, va="top", ha="left", bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", linewidth=0.6), zorder=5)
    ax_b.set_xlabel("Peak p99 strain")
    ax_b.set_ylabel("Peak force (sim. units)")
    ax_b.set_title("(b) Per episode: force vs strain")
    # all episodes shown; headroom on top for the statistics box and the legend
    ax_b.set_ylim(0, episodes[force].max() * 1.45)
    ax_b.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.95, fontsize=7, markerscale=1.8, handletextpad=0.1, columnspacing=0.6, borderpad=0.3, labelspacing=0.2)

    fig.tight_layout()
    for suffix in (".pdf", ".png"):
        fig.savefig(out.with_suffix(suffix), dpi=300 if suffix == ".png" else None, bbox_inches="tight")
    print(f"Wrote {out}.pdf, {out}.png, {out}.csv")


if __name__ == "__main__":
    main()
