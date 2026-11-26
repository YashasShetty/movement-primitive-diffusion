"""Paper figure: GLT baseline vs B last (true E) vs C1 (estimated E) across tissue stiffness.

(a) safe success (successful and peak p99 strain <= cap) per policy, lines;
(b) share of episodes over the strain cap, grouped bars.

Each --model is LABEL=DIR[,DIR...] (episodes.csv of scripts/stiffness_sweep.py), in legend order; up to 3 models.
Use matched sweeps (same E values and seeds); the script warns if the E values or episode counts differ.

Example (the C1 comparison of change_logs/2026-11-04_stiffness_estimator.md: seeds 1-2, 100 episodes per point):
    python scripts/plot_glt_c1_figure.py \
        --model "Baseline=outputs/2026-11-04_baseline_reference" \
        --model "B last (true E)=outputs/2026-11-03_sensitivity_reference_true" \
        --model "C1 (estimated E)=outputs/2026-11-04_sweep_C1_estimator_noise2" \
        --out outputs/2026-11-09_glt_c1_figure/glt_c1
"""

import argparse

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import FixedLocator, NullLocator

# slot: colour, marker, line style; baseline and B last as in plot_glt_versions_figure.py
STYLES = [
    ("#555555", "o", "--"),
    ("#009e73", "D", "-"),
    ("#0072b2", "s", "-"),
]


def tick_label(value):
    return f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, help="LABEL=DIR[,DIR...]")
    parser.add_argument("--out", required=True, help="output path without extension; writes .pdf, .png and .csv")
    parser.add_argument("--strain-cap", type=float, default=2.32)
    parser.add_argument("--training-e", type=float, default=1500)
    parser.add_argument("--over-cap-max", type=float, default=60)
    parser.add_argument("--ticks", type=float, nargs="+", default=None, help="x ticks (default: the E values in the data)")
    parser.add_argument("--x-range", type=float, nargs=2, default=None, help="E range shown (default: the data's, padded)")
    args = parser.parse_args()
    if len(args.model) > len(STYLES):
        raise ValueError(f"at most {len(STYLES)} models")

    rows = []
    for spec in args.model:
        label, dirs = spec.split("=", 1)
        episodes = pd.concat([pd.read_csv(Path(d) / "episodes.csv") for d in dirs.split(",")], ignore_index=True)
        over_cap = episodes.peak_gallbladder_p99_strain > args.strain_cap
        safe = (episodes.successful == 1) & ~over_cap
        grouped = episodes.assign(safe=safe, over_cap=over_cap).groupby("young_modulus")
        rows.append(
            pd.DataFrame(
                {
                    "model": label,
                    "episodes": grouped.size(),
                    "success_pct": 100 * grouped.successful.mean(),
                    "safe_success_pct": 100 * grouped.safe.mean(),
                    "over_cap_pct": 100 * grouped.over_cap.mean(),
                }
            ).reset_index()
        )
    summary = pd.concat(rows, ignore_index=True)
    grids = summary.groupby("model", sort=False).young_modulus.apply(tuple)
    if grids.nunique() > 1 or summary.episodes.nunique() > 1:
        print("warning: models differ in E values or episode counts:", dict(grids), summary.episodes.unique())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(out.with_suffix(".csv"), index=False)
    print(summary.pivot(index="young_modulus", columns="model", values=["safe_success_pct", "over_cap_pct"]).round(1).to_string())

    models = list(dict.fromkeys(summary.model))
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9})
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(4.6, 4.6), sharex=True)
    for ax in (ax_a, ax_b):
        ax.set_xscale("log")
        ax.axvline(args.training_e, color="#8a8a8a", linestyle="--", linewidth=1, zorder=1)
        ax.grid(True, which="major", linestyle=":", linewidth=0.6, color="#c8c8c8", zorder=0)
        ax.set_axisbelow(True)

    # (a) safe success, lines
    for label, (color, marker, linestyle) in zip(models, STYLES):
        frame = summary[summary.model == label]
        ax_a.plot(frame.young_modulus, frame.safe_success_pct, color=color, marker=marker, linestyle=linestyle, linewidth=1.6, markersize=5.5, label=label, zorder=3)
    ax_a.set_ylim(0, 100)
    ax_a.set_ylabel("Safe success (%)")
    ax_a.set_title("(a) Safe success")
    ax_a.legend(loc="lower left", frameon=False)

    # (b) over the cap, grouped bars: equal width in log space, side by side around each E
    log_width = 0.065
    offsets = (np.arange(len(models)) - (len(models) - 1) / 2) * log_width
    for offset, label, (color, _, _) in zip(offsets, models, STYLES):
        frame = summary[summary.model == label]
        E = frame.young_modulus.to_numpy(dtype=float)
        lefts = E * 10 ** (offset - log_width / 2)
        rights = E * 10 ** (offset + log_width / 2)
        ax_b.bar(lefts, frame.over_cap_pct, width=rights - lefts, align="edge", color=color, edgecolor="white", linewidth=0.5, label=label, zorder=2)
    ax_b.set_ylim(0, args.over_cap_max)
    ax_b.set_ylabel("Over cap (%)")
    ax_b.set_title(f"(b) Episodes over the strain cap ({args.strain_cap:g})")
    ax_b.legend(loc="upper right", frameon=False)

    ticks = args.ticks or sorted(summary.young_modulus.unique())
    low, high = args.x_range or (min(ticks), max(ticks))
    ax_b.xaxis.set_major_locator(FixedLocator(ticks))
    ax_b.xaxis.set_minor_locator(NullLocator())
    ax_b.set_xticklabels([tick_label(t) for t in ticks])
    ax_b.set_xlim(low / 10**0.12, high * 10**0.12)  # room for the outer grouped bars
    ax_b.set_xlabel("Tissue stiffness $E$ (sim. units)")

    fig.tight_layout()
    for suffix in (".pdf", ".png"):
        fig.savefig(out.with_suffix(suffix), dpi=300 if suffix == ".png" else None, bbox_inches="tight")
    print(f"Wrote {out}.pdf, {out}.png, {out}.csv")


if __name__ == "__main__":
    main()
