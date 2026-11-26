"""Compare several policies over gallbladder stiffness, from the episodes.csv files of scripts/stiffness_sweep.py.

Each --model is NAME=DIR[,DIR...]; several dirs of one model are concatenated (e.g. two sweeps over different E).
Writes to --out-dir:
    comparison.png: success, safe success (success and peak p99 strain <= cap) and episodes over the strain cap vs E
    comparison.csv: the same numbers per (young_modulus, model), plus the median peak p99 strain
    metrics.png / metrics.csv (only with --metrics): median and interquartile range of each given episodes.csv column vs E

Example:
    python scripts/plot_model_comparison.py \
        --model baseline=outputs/2026-10-30_touch_diagnostics_sweep,outputs/2026-11-01_sweep_baseline_new_E \
        --model A=outputs/2026-11-01_sweep_A_best --model B=outputs/2026-11-01_sweep_B_best \
        --training-range 150 15000 --out-dir outputs/2026-11-01_model_comparison
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathlib import Path

# Categorical slots 1-4 of the dataviz reference palette, in fixed order, plus a marker and line style per model
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8f5bd6"]
MARKERS = ["o", "s", "^", "D", "v"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]
METRIC_TITLES = {
    "peak_tissue_force": "Peak tissue force per episode (sim units)",
    "mean_tissue_force": "Mean tissue force per episode (sim units)",
    "peak_gallbladder_p99_strain": "Peak p99 edge strain per episode",
    "mean_tool_jerk": "Mean tool jerk per episode",
    "peak_stress_estimate": "Peak stress estimate E × p99 strain (sim units, log scale)",
    "peak_stress_vs_first_model_pct": "Peak stress vs first model at the same E (%)",
}
# Reference for the stress panel: the first model's median at the stiffness the original policy was trained on
REFERENCE_YOUNG_MODULUS = 1500


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, help="NAME=DIR[,DIR...]")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--strain-cap", type=float, default=2.32)
    parser.add_argument("--training-range", type=float, nargs=2, default=None, help="E range of the training data, shaded")
    parser.add_argument("--metrics", nargs="+", default=None, help="episodes.csv columns to plot as median and interquartile range vs E, e.g. peak_tissue_force mean_tissue_force")
    args = parser.parse_args()
    if len(args.model) > len(COLORS):
        raise ValueError(f"At most {len(COLORS)} models.")

    episodes = []
    for spec in args.model:
        name, dirs = spec.split("=", 1)
        for result_dir in dirs.split(","):
            episodes.append(pd.read_csv(Path(result_dir) / "episodes.csv").assign(model=name))
    episodes = pd.concat(episodes)
    models = list(dict.fromkeys(episodes.model))

    episodes["over_cap"] = episodes.peak_gallbladder_p99_strain > args.strain_cap
    # Linear elastic stress estimate (the scene's Poisson ratio is 0), available to --metrics
    episodes["peak_stress_estimate"] = episodes.young_modulus * episodes.peak_gallbladder_p99_strain
    # Each episode's stress relative to the first model's median stress at the same E (equals the strain ratio, E is the same)
    first_model_median = episodes[episodes.model == models[0]].groupby("young_modulus").peak_stress_estimate.median()
    episodes["peak_stress_vs_first_model_pct"] = 100 * (episodes.peak_stress_estimate / episodes.young_modulus.map(first_model_median) - 1)
    episodes["safe_success"] = (episodes.successful == 1) & ~episodes.over_cap
    grouped = episodes.groupby(["young_modulus", "model"])
    summary = pd.DataFrame(
        {
            "episodes": grouped.size(),
            "success_rate": grouped.successful.mean(),
            "safe_success_rate": grouped.safe_success.mean(),
            "over_cap_rate": grouped.over_cap.mean(),
            "median_peak_p99_strain": grouped.peak_gallbladder_p99_strain.median(),
        }
    ).reset_index()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "comparison.csv", index=False)

    panels = [
        ("success_rate", "Success"),
        ("safe_success_rate", f"Safe success (peak p99 strain ≤ {args.strain_cap})"),
        ("over_cap_rate", f"Episodes over the strain cap ({args.strain_cap})"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharex=True)
    for ax, (column, title) in zip(axes, panels):
        if args.training_range is not None:
            ax.axvspan(*args.training_range, color="#e8e7e2", zorder=0, label="training E range")
        for index, model in enumerate(models):
            data = summary[summary.model == model].sort_values("young_modulus")
            ax.plot(data.young_modulus, 100 * data[column], color=COLORS[index], marker=MARKERS[index], linestyle=LINESTYLES[index], linewidth=2, markersize=8, label=model, zorder=3)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=11, color="#1f1f1d")
        ax.set_xlabel("gallbladder Young's modulus E (sim units, log scale)", color="#3d3d3a")
        ax.set_ylim(0, 100)
        ax.grid(True, which="major", color="#e0dfd9", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("% of episodes", color="#3d3d3a")
    axes[0].legend(loc="lower left", frameon=False, fontsize=9)
    counts = sorted({int(summary.episodes.min()), int(summary.episodes.max())})
    fig.suptitle(f"{', '.join(models)}: {'–'.join(map(str, counts))} episodes per point (exact values in comparison.csv)", fontsize=10, color="#3d3d3a")
    fig.tight_layout()
    fig.savefig(out_dir / "comparison.png", dpi=150)
    print(summary.round(3).to_string(index=False))
    print(f"Wrote {out_dir / 'comparison.png'}")

    if args.metrics:
        plot_metrics(episodes, models, args, out_dir)


def plot_metrics(episodes: pd.DataFrame, models: list, args: argparse.Namespace, out_dir: Path) -> None:
    """Median and interquartile range of each column in args.metrics vs E, one panel per column."""
    grouped = episodes.groupby(["young_modulus", "model"])
    stats = pd.concat({column: grouped[column].quantile([0.25, 0.5, 0.75]).unstack() for column in args.metrics}, axis=1)
    stats.columns = [f"{column}_{['q25', 'median', 'q75'][[0.25, 0.5, 0.75].index(q)]}" for column, q in stats.columns]
    stats.reset_index().to_csv(out_dir / "metrics.csv", index=False)

    fig, axes = plt.subplots(1, len(args.metrics), figsize=(5.4 * len(args.metrics), 5.2), sharex=True, squeeze=False)
    for ax, column in zip(axes[0], args.metrics):
        if args.training_range is not None:
            ax.axvspan(*args.training_range, color="#e8e7e2", zorder=0, label="training E range")
        for index, model in enumerate(models):
            data = stats.xs(model, level="model").sort_index()
            # Spread the models slightly along the log x axis, so the whiskers don't sit on top of each other
            x = data.index.to_numpy(dtype=float) * 1.06 ** (index - (len(models) - 1) / 2)
            median = data[f"{column}_median"].to_numpy()
            whiskers = [median - data[f"{column}_q25"].to_numpy(), data[f"{column}_q75"].to_numpy() - median]
            ax.errorbar(x, median, yerr=whiskers, color=COLORS[index], marker=MARKERS[index], linestyle=LINESTYLES[index], linewidth=2, markersize=7, elinewidth=1.2, capsize=3, label=model, zorder=3)
        ax.set_xscale("log")
        young_moduli = stats.index.get_level_values("young_modulus")
        ax.set_xlim(young_moduli.min() / 1.4, young_moduli.max() * 1.4)
        if column == "peak_gallbladder_p99_strain":
            ax.axhline(args.strain_cap, color="#6b6a64", linestyle="--", linewidth=1, zorder=2)
            ax.annotate(f"strain cap {args.strain_cap}", (ax.get_xlim()[1], args.strain_cap), xytext=(-4, -12), textcoords="offset points", ha="right", fontsize=9, color="#3d3d3a")
        ax.set_title(METRIC_TITLES.get(column, column).replace("first model", models[0]), fontsize=11, color="#1f1f1d")
        ax.set_xlabel("gallbladder Young's modulus E (sim units, log scale)", color="#3d3d3a")
        if column == "peak_stress_estimate":
            ax.set_yscale("log")
            if REFERENCE_YOUNG_MODULUS in stats.index.get_level_values("young_modulus"):
                reference = stats.loc[(REFERENCE_YOUNG_MODULUS, models[0]), f"{column}_median"]
                ax.axhline(reference, color="#6b6a64", linestyle="--", linewidth=1, zorder=2)
                ax.annotate(f"{models[0]} at E = {REFERENCE_YOUNG_MODULUS}: {reference:.0f}", (ax.get_xlim()[0], reference), xytext=(4, 4), textcoords="offset points", fontsize=9, color="#3d3d3a")
        elif column == "peak_stress_vs_first_model_pct":
            ax.axhline(0, color="#6b6a64", linestyle="--", linewidth=1, zorder=2)
            ax.set_ylabel(f"% vs {models[0]} median (= strain ratio at that E)", color="#3d3d3a")
        else:
            ax.set_ylim(bottom=0)
        ax.grid(True, which="major", color="#e0dfd9", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0][0].legend(loc="lower left", frameon=False, fontsize=9)
    fig.suptitle("Median per E, whiskers = interquartile range over episodes (exact values in metrics.csv)", fontsize=10, color="#3d3d3a")
    fig.tight_layout()
    fig.savefig(out_dir / "metrics.png", dpi=150)
    print(f"Wrote {out_dir / 'metrics.png'}")

    if "peak_stress_vs_first_model_pct" in args.metrics:
        plot_relative_stress(stats, models, out_dir)


def plot_relative_stress(stats: pd.DataFrame, models: list, out_dir: Path) -> None:
    """Grouped bars of each model's median peak stress relative to the first model at the same E."""
    column = "peak_stress_vs_first_model_pct_median"
    others = models[1:]
    young_moduli = sorted(stats.index.get_level_values("young_modulus").unique())
    # The most loading model gets value labels; the others are read from the axis
    largest = max(others, key=lambda model: stats.xs(model, level="model")[column].mean())
    width = 0.8 / len(others)

    fig, ax = plt.subplots(figsize=(11, 5.2))
    for index, model in enumerate(others):
        values = stats.xs(model, level="model").reindex(young_moduli)[column].to_numpy()
        x = np.arange(len(young_moduli)) + (index - (len(others) - 1) / 2) * width
        # 2 px gap between neighbouring bars
        bars = ax.bar(x, values, width * 0.92, color=COLORS[models.index(model)], label=model, zorder=3)
        if model == largest:
            ax.bar_label(bars, labels=[f"{value:+.1f}" for value in values], padding=3, fontsize=9, color="#3d3d3a")
    ax.axhline(0, color="#6b6a64", linewidth=1, zorder=2)
    ax.annotate(f"{models[0]} = 0", (-0.5, 0), xytext=(4, -12), textcoords="offset points", ha="left", fontsize=9, color="#3d3d3a")
    ax.set_xlim(-0.75, len(young_moduli) - 0.5)
    ax.set_xticks(np.arange(len(young_moduli)), [f"{young_modulus:,}" for young_modulus in young_moduli])
    ax.set_xlabel("gallbladder Young's modulus E (sim units)", color="#3d3d3a")
    ax.set_ylabel(f"median peak stress vs {models[0]} at the same E (%)", color="#3d3d3a")
    mean_largest = stats.xs(largest, level="model")[column].mean()
    ax.set_title(f"{largest} loads the tissue more than {models[0]} at every E (mean {mean_largest:+.1f}%)", fontsize=12, color="#1f1f1d")
    ax.grid(True, axis="y", color="#e0dfd9", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=9, ncol=len(others))
    fig.text(0.01, 0.01, "Stress estimate = E × peak p99 edge strain; at one E this equals the strain ratio. Values in metrics.csv.", fontsize=8, color="#6b6a64")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_dir / "stress_vs_first_model.png", dpi=150)
    print(f"Wrote {out_dir / 'stress_vs_first_model.png'}")


if __name__ == "__main__":
    main()
