"""Plots for the gallbladder stiffness sweep (scripts/stiffness_sweep.py).

Usage:
    python scripts/plot_stiffness_sweep.py --result-dirs outputs/stiffness_sweep/E1500 outputs/stiffness_sweep/others \
        --out-dir outputs/stiffness_sweep/plots [--threshold 40]

If --threshold is not given, it is set to the 95th percentile of the per-episode peak force at the training stiffness
(--reference-young-modulus, default 1500), i.e. a force the policy only exceeds in 5% of episodes on its own tissue.
--strain-threshold works the same way for the per-episode peak p99 edge strain.

Sweeps run before the strain metric was added (no peak_gallbladder_p99_strain column) only get plots 1-5.
"""

import argparse
import csv
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from collections import defaultdict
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
    episodes = []
    step_forces = {}
    for result_dir in result_dirs:
        with open(Path(result_dir) / "episodes.csv") as file:
            for row in csv.DictReader(file):
                episodes.append({key: float(value) for key, value in row.items()})
        with np.load(Path(result_dir) / "tissue_forces.npz") as data:
            step_forces.update({key: data[key] for key in data.files})
    return episodes, step_forces


def per_seed(episodes, key, reduce=np.mean):
    """{young_modulus: [value of seed 1, value of seed 2, ...]} with reduce applied over the episodes of each seed."""
    groups = defaultdict(list)
    for episode in episodes:
        groups[(episode["young_modulus"], episode["seed"])].append(episode[key])
    values = defaultdict(list)
    for (young_modulus, _), group in sorted(groups.items()):
        values[young_modulus].append(reduce(np.array(group)))
    return dict(sorted(values.items()))


def per_young_modulus(episodes, key):
    """{young_modulus: array of the value over all episodes of all seeds}"""
    values = defaultdict(list)
    for episode in episodes:
        values[episode["young_modulus"]].append(episode[key])
    return {young_modulus: np.array(value) for young_modulus, value in sorted(values.items())}


def format_x_axis(ax, young_moduli, reference):
    ax.set_xscale("log")
    ax.set_xticks(young_moduli)
    ax.set_xticklabels([f"{young_modulus:g}\n({young_modulus / reference:g}×)" for young_modulus in young_moduli])
    ax.minorticks_off()
    ax.set_xlabel("Gallbladder Young's modulus E (multiple of training value)")
    ax.axvline(reference, color=MUTED, linewidth=1, linestyle=":", zorder=0)


def plain_log_y(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if str(f"{v:g}")[0] in "25" else ""))


def seed_line(ax, values, color, label=None, scale=1.0):
    young_moduli = np.array(list(values.keys()))
    means = np.array([np.mean(value) for value in values.values()]) * scale
    stds = np.array([np.std(value) for value in values.values()]) * scale
    ax.errorbar(young_moduli, means, yerr=stds, color=color, linewidth=2, marker="o", markersize=7, capsize=4, label=label, zorder=3)
    ax.margins(x=0.08, y=0.15)
    return young_moduli, means, stds


def label_points(ax, x, y, fmt):
    for xi, yi in zip(x, y):
        ax.annotate(fmt(yi), (xi, yi), textcoords="offset points", xytext=(0, 9), ha="center", color=TEXT_SECONDARY, fontsize=9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--reference-young-modulus", type=float, default=1500.0)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--strain-threshold", type=float, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes, step_forces = load(args.result_dirs)
    reference = args.reference_young_modulus

    peak_forces = per_young_modulus(episodes, "peak_tissue_force")
    young_moduli = list(peak_forces.keys())
    if reference not in peak_forces:
        raise ValueError(f"No results at the reference stiffness {reference}.")

    threshold = args.threshold if args.threshold is not None else float(np.percentile(peak_forces[reference], 95))

    # 1. Success rate
    fig, ax = plt.subplots(figsize=(6.4, 4))
    x, y, _ = seed_line(ax, per_seed(episodes, "successful"), SERIES_1, scale=100)
    label_points(ax, x, y, lambda v: f"{v:.0f}%")
    format_x_axis(ax, young_moduli, reference)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Success rate of the frozen policy")
    fig.savefig(out_dir / "1_success_rate.png")
    plt.close(fig)

    # 2. Peak force, and peak force normalized by E (two panels, not two y-axes)
    fig, (ax_raw, ax_norm) = plt.subplots(1, 2, figsize=(11, 4))
    peak_per_seed = per_seed(episodes, "peak_tissue_force")
    x, y, _ = seed_line(ax_raw, peak_per_seed, SERIES_1, label="Measured (mean of per-episode peak)")
    reference_peak = np.mean(peak_per_seed[reference])
    e_range = np.array([min(young_moduli), max(young_moduli)])
    ax_raw.plot(e_range, reference_peak * e_range / reference, color=SERIES_2, linewidth=2, linestyle="--", label="If force ∝ E (same deformation as at 1×)")
    format_x_axis(ax_raw, young_moduli, reference)
    plain_log_y(ax_raw)
    ax_raw.set_ylabel("Peak force on gallbladder (sim units, log)")
    ax_raw.set_title("Peak force")
    ax_raw.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22))

    normalized = {young_modulus: [value * reference / young_modulus / reference_peak for value in values] for young_modulus, values in peak_per_seed.items()}
    x, y, _ = seed_line(ax_norm, normalized, SERIES_1)
    label_points(ax_norm, x, y, lambda v: f"{v:.2f}")
    ax_norm.axhline(1.0, color=SERIES_2, linewidth=2, linestyle="--", label="Same deformation as at 1×")
    format_x_axis(ax_norm, young_moduli, reference)
    plain_log_y(ax_norm)
    ax_norm.set_ylabel("(Peak force / E), relative to 1× (log)")
    ax_norm.set_title("Peak force divided by stiffness")
    ax_norm.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.savefig(out_dir / "2_peak_force.png")
    plt.close(fig)

    # 3. Peak displacement
    fig, ax = plt.subplots(figsize=(6.4, 4))
    x, y, _ = seed_line(ax, per_seed(episodes, "peak_gallbladder_displacement"), SERIES_1)
    label_points(ax, x, y, lambda v: f"{v:.0f}")
    format_x_axis(ax, young_moduli, reference)
    ax.set_ylabel("Peak node displacement (mesh units)")
    ax.set_title("Peak gallbladder displacement\n(includes moving as a whole, not only stretch)")
    fig.savefig(out_dir / "3_peak_displacement.png")
    plt.close(fig)

    # 4. Distribution of per-episode peak force
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    positions = np.arange(len(young_moduli))
    parts = ax.violinplot([peak_forces[e] for e in young_moduli], positions=positions, showextrema=False, widths=0.8)
    for body in parts["bodies"]:
        body.set_facecolor(SERIES_1)
        body.set_edgecolor(SURFACE)
        body.set_alpha(0.35)
    ax.boxplot(
        [peak_forces[e] for e in young_moduli],
        positions=positions,
        widths=0.18,
        showfliers=True,
        patch_artist=True,
        boxprops={"facecolor": SURFACE, "edgecolor": SERIES_1, "linewidth": 1.5},
        medianprops={"color": SERIES_1, "linewidth": 2},
        whiskerprops={"color": SERIES_1, "linewidth": 1.5},
        capprops={"color": SERIES_1, "linewidth": 1.5},
        flierprops={"marker": "o", "markersize": 4, "markerfacecolor": SERIES_1, "markeredgecolor": SURFACE},
    )
    ax.axhline(threshold, color=SERIES_2, linewidth=2, linestyle="--")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{e:g}\n({e / reference:g}×)" for e in young_moduli])
    ax.set_xlabel("Gallbladder Young's modulus E (multiple of training value)")
    plain_log_y(ax)
    ax.set_ylabel("Per-episode peak force (sim units, log)")
    ax.set_title("Distribution of per-episode peak force (all seeds)")
    ax.annotate(f"damage threshold {threshold:.1f}", (1.0, threshold), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points", ha="right", va="bottom", color=TEXT_SECONDARY, fontsize=9)
    fig.savefig(out_dir / "4_peak_force_distribution.png")
    plt.close(fig)

    # 5. Threshold crossings: fraction of episodes whose peak crosses it, and fraction of steps above it
    episode_crossing = per_seed(episodes, "peak_tissue_force", reduce=lambda peaks: np.mean(peaks > threshold))
    step_crossing = defaultdict(list)
    for key, forces in sorted(step_forces.items()):
        young_modulus = float(key.split("_")[0][1:])
        valid = ~np.isnan(forces)
        # Same definition as tissue_force_violation_rate in the workspace
        step_crossing[young_modulus].append(np.sum(forces[valid] > threshold) / np.sum(valid))
    step_crossing = dict(sorted(step_crossing.items()))

    fig, (ax_ep, ax_st) = plt.subplots(1, 2, figsize=(11, 4))
    x, y, _ = seed_line(ax_ep, episode_crossing, SERIES_1, scale=100)
    label_points(ax_ep, x, y, lambda v: f"{v:.0f}%")
    format_x_axis(ax_ep, young_moduli, reference)
    ax_ep.set_ylim(bottom=0)
    ax_ep.set_ylabel("Episodes crossing the threshold (%)")
    ax_ep.set_title(f"Episodes with peak force > {threshold:.1f}")
    x, y, _ = seed_line(ax_st, step_crossing, SERIES_1, scale=100)
    label_points(ax_st, x, y, lambda v: f"{v:.2f}%")
    format_x_axis(ax_st, young_moduli, reference)
    ax_st.set_ylim(bottom=0)
    ax_st.set_ylabel("Steps above the threshold (%)")
    ax_st.set_title(f"Steps with force > {threshold:.1f}")
    fig.savefig(out_dir / "5_threshold_crossings.png")
    plt.close(fig)

    has_strain = "peak_gallbladder_p99_strain" in episodes[0]
    if has_strain:
        peak_strains = per_young_modulus(episodes, "peak_gallbladder_p99_strain")
        strain_threshold = args.strain_threshold if args.strain_threshold is not None else float(np.percentile(peak_strains[reference], 95))

        # 6. Peak strain, and E * strain (a stress estimate) relative to 1×
        fig, (ax_strain, ax_stress) = plt.subplots(1, 2, figsize=(11, 4))
        strain_per_seed = per_seed(episodes, "peak_gallbladder_p99_strain")
        max_strain_per_seed = per_seed(episodes, "peak_gallbladder_strain")
        x, y, _ = seed_line(ax_strain, strain_per_seed, SERIES_1, label="99th percentile over edges")
        label_points(ax_strain, x, y, lambda v: f"{v:.2f}")
        seed_line(ax_strain, max_strain_per_seed, SERIES_2, label="Most stretched edge")
        format_x_axis(ax_strain, young_moduli, reference)
        ax_strain.set_ylim(bottom=0)
        ax_strain.set_ylabel("Peak edge strain (Δlength / length)")
        ax_strain.set_title("Peak gallbladder strain (mean of per-episode peak)")
        ax_strain.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

        reference_strain = np.mean(strain_per_seed[reference])
        stress = {young_modulus: [value * young_modulus / reference / reference_strain for value in values] for young_modulus, values in strain_per_seed.items()}
        x, y, _ = seed_line(ax_stress, stress, SERIES_1, label="E × peak p99 strain")
        label_points(ax_stress, x, y, lambda v: f"{v:.2f}")
        ax_stress.plot(e_range, e_range / reference, color=SERIES_2, linewidth=2, linestyle="--", label="If strain were the same as at 1×")
        format_x_axis(ax_stress, young_moduli, reference)
        plain_log_y(ax_stress)
        ax_stress.set_ylabel("E × strain, relative to 1× (log)")
        ax_stress.set_title("Stress estimate (linear elastic, Poisson ratio 0)")
        ax_stress.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
        fig.savefig(out_dir / "6_peak_strain.png")
        plt.close(fig)

        # 7. Distribution of per-episode peak strain, split by success, and episodes crossing the strain threshold
        strain_by_success = {outcome: defaultdict(list) for outcome in (1.0, 0.0)}
        for episode in episodes:
            strain_by_success[episode["successful"]][episode["young_modulus"]].append(episode["peak_gallbladder_p99_strain"])
        strain_crossing = per_seed(episodes, "peak_gallbladder_p99_strain", reduce=lambda peaks: np.mean(peaks > strain_threshold))

        fig, (ax_dist, ax_cross) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
        positions = np.arange(len(young_moduli))
        for offset, outcome, color, label in ((-0.18, 1.0, SERIES_1, "successful"), (0.18, 0.0, SERIES_2, "failed")):
            values = [np.array(strain_by_success[outcome][e]) for e in young_moduli]
            has_values = [len(value) > 0 for value in values]
            ax_dist.boxplot(
                [value for value, keep in zip(values, has_values) if keep],
                positions=positions[has_values] + offset,
                widths=0.28,
                showfliers=True,
                patch_artist=True,
                boxprops={"facecolor": SURFACE, "edgecolor": color, "linewidth": 1.5},
                medianprops={"color": color, "linewidth": 2},
                whiskerprops={"color": color, "linewidth": 1.5},
                capprops={"color": color, "linewidth": 1.5},
                flierprops={"marker": "o", "markersize": 3, "markerfacecolor": color, "markeredgecolor": SURFACE},
            )
            ax_dist.plot([], [], color=color, linewidth=6, label=f"{label} episodes")
        ax_dist.axhline(strain_threshold, color=MUTED, linewidth=1.5, linestyle="--")
        ax_dist.annotate(f"strain threshold {strain_threshold:.2f}", (1.0, strain_threshold), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points", ha="right", va="bottom", color=TEXT_SECONDARY, fontsize=9)
        ax_dist.set_xticks(positions)
        ax_dist.set_xticklabels([f"{e:g}\n({e / reference:g}×)" for e in young_moduli])
        ax_dist.set_xlabel("Gallbladder Young's modulus E (multiple of training value)")
        ax_dist.set_ylabel("Per-episode peak p99 edge strain")
        ax_dist.set_title("Distribution of per-episode peak strain")
        ax_dist.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

        x, y, _ = seed_line(ax_cross, strain_crossing, SERIES_1, scale=100)
        label_points(ax_cross, x, y, lambda v: f"{v:.0f}%")
        format_x_axis(ax_cross, young_moduli, reference)
        ax_cross.set_xlabel("Young's modulus E (multiple of training value)")
        ax_cross.set_ylim(bottom=0)
        ax_cross.set_ylabel("Episodes crossing the threshold (%)")
        ax_cross.set_title(f"Episodes with peak strain > {strain_threshold:.2f}")
        fig.savefig(out_dir / "7_strain_distribution.png")
        plt.close(fig)

    # Table of all numbers behind the plots
    summary = {"threshold": threshold, "per_young_modulus": {}}
    if has_strain:
        summary["strain_threshold"] = strain_threshold
    success = per_seed(episodes, "successful")
    mean_force = per_seed(episodes, "mean_tissue_force")
    displacement = per_seed(episodes, "peak_gallbladder_displacement")
    episode_length = per_seed(episodes, "episode_length")
    jerk = per_seed(episodes, "mean_tool_jerk")
    for e in young_moduli:
        summary["per_young_modulus"][f"{e:g}"] = {
            "num_episodes": int(len(peak_forces[e])),
            "success_rate_mean": float(np.mean(success[e])),
            "success_rate_std_over_seeds": float(np.std(success[e])),
            "mean_force": float(np.mean(mean_force[e])),
            "mean_peak_force": float(np.mean(peak_per_seed[e])),
            "median_peak_force": float(np.median(peak_forces[e])),
            "p95_peak_force": float(np.percentile(peak_forces[e], 95)),
            "max_peak_force": float(np.max(peak_forces[e])),
            "peak_force_over_E_relative_to_1x": float(np.mean(normalized[e])),
            "mean_peak_displacement": float(np.mean(displacement[e])),
            "episode_crossing_rate": float(np.mean(episode_crossing[e])),
            "step_crossing_rate": float(np.mean(step_crossing[e])),
            "mean_episode_length": float(np.mean(episode_length[e])),
            "mean_tool_jerk": float(np.mean(jerk[e])),
        }
        if has_strain:
            summary["per_young_modulus"][f"{e:g}"].update(
                {
                    "mean_peak_p99_strain": float(np.mean(strain_per_seed[e])),
                    "median_peak_p99_strain": float(np.median(peak_strains[e])),
                    "p95_peak_p99_strain": float(np.percentile(peak_strains[e], 95)),
                    "mean_peak_max_strain": float(np.mean(max_strain_per_seed[e])),
                    "stress_estimate_relative_to_1x": float(np.mean(stress[e])),
                    "strain_episode_crossing_rate": float(np.mean(strain_crossing[e])),
                    "mean_peak_p99_strain_successful": float(np.mean(strain_by_success[1.0][e])) if strain_by_success[1.0][e] else None,
                    "mean_peak_p99_strain_failed": float(np.mean(strain_by_success[0.0][e])) if strain_by_success[0.0][e] else None,
                }
            )
    with open(out_dir / "summary.json", "w") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
