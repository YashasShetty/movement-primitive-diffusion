"""Paper figure: the GLT baseline across tissue stiffness (task outcome and tissue strain).

(a) success and safe success (successful and peak p99 strain <= cap) vs E;
(b) share of episodes over the strain cap (bars, left axis) and median peak p99 strain (line, right axis).

Reads the per-episode results of the frozen GLT baseline sweeps (episodes.csv of scripts/stiffness_sweep.py).

Example:
    python scripts/plot_glt_baseline_figure.py \
        --sweep-dirs outputs/2026-10-30_touch_diagnostics_sweep outputs/2026-11-01_sweep_baseline_new_E \
        --out outputs/2026-11-09_glt_baseline_figure/glt_baseline
"""

import argparse

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import FixedLocator, NullLocator

GRAY = "#555555"
ORANGE = "#d95f02"
BAR = "#e6a26b"


def tick_label(value):
    return f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep-dirs", nargs="+", required=True)
    parser.add_argument("--out", required=True, help="output path without extension; writes .pdf, .png and .csv")
    parser.add_argument("--strain-cap", type=float, default=2.32)
    parser.add_argument("--training-e", type=float, default=1500)
    args = parser.parse_args()

    episodes = pd.concat([pd.read_csv(Path(d) / "episodes.csv") for d in args.sweep_dirs], ignore_index=True)
    episodes["over_cap"] = episodes.peak_gallbladder_p99_strain > args.strain_cap
    episodes["safe_success"] = (episodes.successful == 1) & ~episodes.over_cap
    grouped = episodes.groupby("young_modulus")
    summary = pd.DataFrame(
        {
            "episodes": grouped.size(),
            "success_pct": 100 * grouped.successful.mean(),
            "safe_success_pct": 100 * grouped.safe_success.mean(),
            "over_cap_pct": 100 * grouped.over_cap.mean(),
            "median_peak_p99_strain": grouped.peak_gallbladder_p99_strain.median(),
        }
    ).reset_index()
    if summary.young_modulus.duplicated().any() or (summary.episodes != summary.episodes.iloc[0]).any():
        print("warning: unequal episode counts per E:", dict(zip(summary.young_modulus, summary.episodes)))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(out.with_suffix(".csv"), index=False)
    print(summary.round(3).to_string(index=False))

    E = summary.young_modulus.to_numpy(dtype=float)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9})
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(4.6, 5.4), sharex=True)

    for ax in (ax_a, ax_b):
        ax.set_xscale("log")
        ax.axvline(args.training_e, color="#8a8a8a", linestyle="--", linewidth=1, zorder=1)
        ax.grid(True, which="major", linestyle=":", linewidth=0.6, color="#c8c8c8", zorder=0)
        ax.set_axisbelow(True)

    # (a) task outcome
    ax_a.plot(E, summary.success_pct, color=GRAY, marker="o", linewidth=1.6, markersize=6, label="Success", zorder=3)
    ax_a.plot(E, summary.safe_success_pct, color=ORANGE, marker="s", linestyle="--", linewidth=1.6, markersize=6, label="Safe success", zorder=3)
    ax_a.set_ylim(0, 100)
    ax_a.set_ylabel("Rate (%)")
    ax_a.set_title("(a) GLT baseline: task outcome")
    ax_a.legend(loc="lower left", frameon=True, framealpha=0.9)

    # (b) strain: bars over cap (left), median strain (right). Bars of equal width on the log axis.
    log_half_width = 0.06
    lefts = E * 10 ** (-log_half_width)
    widths = E * 10 ** log_half_width - lefts
    bars = ax_b.bar(lefts, summary.over_cap_pct, width=widths, align="edge", color=BAR, edgecolor="none", label="Over strain cap (%)", zorder=2)
    ax_b.set_ylim(0, 50)
    ax_b.set_ylabel("Over cap (%)")
    ax_b.set_title("(b) GLT baseline: tissue strain")

    ax_s = ax_b.twinx()
    (line,) = ax_s.plot(E, summary.median_peak_p99_strain, color="#222222", marker="o", linewidth=1.6, markersize=6, label="Median peak p99 strain", zorder=4)
    ax_s.set_ylim(0, 3)
    ax_s.set_ylabel("Peak p99 strain")
    ax_s.axhline(args.strain_cap, color="#333333", linestyle=":", linewidth=1.2, zorder=3)
    # right end, just under the cap line (the legend sits above it)
    ax_s.annotate(f"strain cap {args.strain_cap:g}", (24000, args.strain_cap), xytext=(0, -3), textcoords="offset points", ha="right", va="top", fontsize=8.5, color="#333333")
    # above the cap line, clear of the bars and the strain line
    ax_b.legend([bars, line], [bars.get_label(), line.get_label()], loc="upper right", frameon=True, framealpha=0.95, fontsize=8.5, borderpad=0.3, labelspacing=0.25, handlelength=1.6)

    ticks = [100, 375, 750, 1500, 3000, 6000, 10000, 20000]
    ax_b.xaxis.set_major_locator(FixedLocator(ticks))
    ax_b.xaxis.set_minor_locator(NullLocator())
    ax_b.set_xticklabels([tick_label(t) for t in ticks])
    ax_b.set_xlim(75, 27000)
    ax_b.set_xlabel("Tissue stiffness $E$ (sim. units)")

    fig.tight_layout()
    for suffix in (".pdf", ".png"):
        fig.savefig(out.with_suffix(suffix), dpi=300 if suffix == ".png" else None, bbox_inches="tight")
    print(f"Wrote {out}.pdf, {out}.png, {out}.csv")


if __name__ == "__main__":
    main()
