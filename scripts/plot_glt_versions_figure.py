"""Paper figure: GLT baseline vs versions A, B best and B last across tissue stiffness.

(a) success and (b) safe success (successful and peak p99 strain <= cap) vs E, one line per policy, with the
training-stiffness range of A and B shaded and the baseline's training stiffness dashed.

Each --model is LABEL=DIR[,DIR...] (episodes.csv of scripts/stiffness_sweep.py; several dirs are concatenated), in
legend order; up to 4 models (fixed colour/marker per slot).

Example:
    python scripts/plot_glt_versions_figure.py \
        --model "Baseline=outputs/2026-10-30_touch_diagnostics_sweep,outputs/2026-11-01_sweep_baseline_new_E" \
        --model "A (more data)=outputs/2026-11-01_sweep_A_best" \
        --model "B best (ep. 50)=outputs/2026-11-01_sweep_B_best" \
        --model "B last (ep. 600)=outputs/2026-11-01_sweep_B_last" \
        --out outputs/2026-11-09_glt_versions_figure/glt_versions
"""

import argparse

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from matplotlib.ticker import FixedLocator, NullLocator

# slot: colour, marker, line style (baseline first, dashed gray as in the baseline figure)
STYLES = [
    ("#555555", "o", "--"),
    ("#e69f00", "^", "-"),
    ("#cc79a7", "v", "-"),
    ("#009e73", "D", "-"),
]


def tick_label(value):
    return f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, help="LABEL=DIR[,DIR...]")
    parser.add_argument("--out", required=True, help="output path without extension; writes .pdf, .png and .csv")
    parser.add_argument("--strain-cap", type=float, default=2.32)
    parser.add_argument("--training-e", type=float, default=1500)
    parser.add_argument("--training-range", type=float, nargs=2, default=[150, 15000], help="E range of A/B's training data (shaded)")
    parser.add_argument("--note", default=None, help="note below the figure (default: explains the shaded band; '' for none)")
    args = parser.parse_args()
    if len(args.model) > len(STYLES):
        raise ValueError(f"at most {len(STYLES)} models")

    rows = []
    for spec in args.model:
        label, dirs = spec.split("=", 1)
        episodes = pd.concat([pd.read_csv(Path(d) / "episodes.csv") for d in dirs.split(",")], ignore_index=True)
        safe = (episodes.successful == 1) & (episodes.peak_gallbladder_p99_strain <= args.strain_cap)
        grouped = episodes.assign(safe=safe).groupby("young_modulus")
        rows.append(pd.DataFrame({"model": label, "episodes": grouped.size(), "success_pct": 100 * grouped.successful.mean(), "safe_success_pct": 100 * grouped.safe.mean()}).reset_index())
    summary = pd.concat(rows, ignore_index=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(out.with_suffix(".csv"), index=False)
    print(summary.pivot(index="young_modulus", columns="model", values=["success_pct", "safe_success_pct"]).round(1).to_string())
    if summary.episodes.nunique() > 1:
        print("warning: unequal episode counts:", summary.episodes.unique())

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9})
    fig, axes = plt.subplots(2, 1, figsize=(4.6, 4.6), sharex=True)
    for ax, column, title in zip(axes, ["success_pct", "safe_success_pct"], ["(a) Success", "(b) Safe success"]):
        ax.set_xscale("log")
        ax.axvspan(*args.training_range, color="#e8e8e8", zorder=0, linewidth=0)
        ax.axvline(args.training_e, color="#8a8a8a", linestyle="--", linewidth=1, zorder=1)
        ax.grid(True, which="major", linestyle=":", linewidth=0.6, color="#c8c8c8", zorder=0.5)
        ax.set_axisbelow(True)
        for (label, frame), (color, marker, linestyle) in zip(summary.groupby("model", sort=False), STYLES):
            ax.plot(frame.young_modulus, frame[column], color=color, marker=marker, linestyle=linestyle, linewidth=1.6, markersize=5.5, label=label, zorder=3)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Rate (%)")
        ax.set_title(title)

    axes[0].legend(loc="lower left", ncol=2, frameon=False, columnspacing=1.2, handlelength=2.2)
    ticks = [100, 375, 750, 1500, 3000, 6000, 10000, 20000]
    axes[1].xaxis.set_major_locator(FixedLocator(ticks))
    axes[1].xaxis.set_minor_locator(NullLocator())
    axes[1].set_xticklabels([tick_label(t) for t in ticks])
    axes[1].set_xlim(75, 27000)
    axes[1].set_xlabel("Tissue stiffness $E$ (sim. units)")

    fig.tight_layout()
    note = args.note if args.note is not None else f"Gray band: stiffness range of A and B's training data ({args.training_range[0]:g}–{args.training_range[1]:g})."
    if note:
        # below the axes, outside the panels; bbox_inches="tight" grows the canvas to fit it
        fig.text(0.5, 0.0, note, ha="center", va="top", fontsize=8, color="#555555")
    for suffix in (".pdf", ".png"):
        fig.savefig(out.with_suffix(suffix), dpi=300 if suffix == ".png" else None, bbox_inches="tight")
    print(f"Wrote {out}.pdf, {out}.png, {out}.csv")


if __name__ == "__main__":
    main()
