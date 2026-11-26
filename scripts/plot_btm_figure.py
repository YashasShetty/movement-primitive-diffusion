"""Paper figure: BTM baselines across tissue stiffness.

(a) Original scene (light spring sheet), spring baseline vs spring stiffness: safe success (left axis) and median
    peak force on the tissue (right axis, log). Stiffness changes only the force.
(b) Success vs stiffness relative to each scene's default, x0.1 to x10: the spring baseline on the original spring
    sheet (default 90) and the FEM-trained baseline on the heavy FEM membrane (default E 38).

Episodes as in scripts/plot_btm_stiffness_sweep.py: an episode diverged if its peak p99 strain is above
--diverged-strain (or NaN); diverged episodes count as failed and over the cap; force medians exclude them.
Safe success = successful and peak p99 strain <= --strain-cap (3.845, p95 at the spring default).

Example:
    python scripts/plot_btm_figure.py \
        --spring-sweep outputs/2026-11-05_BTM_stiffness_sweep --spring-default 90 \
        --fem-sweep outputs/2026-11-08_BTM_fem_dart_baseline_sweep --fem-default 38 \
        --cross-sweep outputs/2026-11-07_BTM_fem_mass50_sweep \
        --out outputs/2026-11-09_btm_figure/btm_baselines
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
BLUE = "#0072b2"


def summarize(sweep_dir, strain_cap, diverged_strain):
    episodes = pd.read_csv(Path(sweep_dir) / "episodes.csv")
    diverged = ~(episodes.peak_tissue_p99_strain <= diverged_strain)
    successful = (episodes.successful > 0) & ~diverged
    over_cap = diverged | (episodes.peak_tissue_p99_strain > strain_cap)
    episodes = episodes.assign(diverged=diverged, successful=successful, safe=successful & ~over_cap)
    rows = []
    for stiffness, group in episodes.groupby("young_modulus"):
        valid = group[~group.diverged]
        rows.append(
            {
                "stiffness": stiffness,
                "episodes": len(group),
                "success_pct": 100 * group.successful.mean(),
                "safe_success_pct": 100 * group.safe.mean(),
                "diverged_pct": 100 * group.diverged.mean(),
                "median_peak_force": valid.peak_tissue_force.median(),
            }
        )
    return pd.DataFrame(rows)


def label(value):
    return f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spring-sweep", required=True)
    parser.add_argument("--spring-default", type=float, default=90)
    parser.add_argument("--fem-sweep", required=True)
    parser.add_argument("--fem-default", type=float, default=38)
    parser.add_argument("--cross-sweep", default=None, help="optional: spring-trained policy evaluated on the FEM membrane (ratio uses --fem-default)")
    parser.add_argument("--out", required=True, help="output path without extension; writes .pdf, .png and .csv")
    parser.add_argument("--strain-cap", type=float, default=3.845)
    parser.add_argument("--diverged-strain", type=float, default=20.0)
    parser.add_argument("--ratio-range", type=float, nargs=2, default=[0.1, 10], help="(b): stiffness / default shown")
    args = parser.parse_args()

    spring = summarize(args.spring_sweep, args.strain_cap, args.diverged_strain).assign(scene="spring sheet", ratio=lambda f: f.stiffness / args.spring_default)
    fem = summarize(args.fem_sweep, args.strain_cap, args.diverged_strain).assign(scene="FEM membrane, mass 50", ratio=lambda f: f.stiffness / args.fem_default)
    cross = None
    if args.cross_sweep:
        cross = summarize(args.cross_sweep, args.strain_cap, args.diverged_strain).assign(scene="spring-trained on FEM membrane", ratio=lambda f: f.stiffness / args.fem_default)
    summary = pd.concat([spring, fem] + ([cross] if cross is not None else []), ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.round(5).to_csv(out.with_suffix(".csv"), index=False)
    print(summary.round(3).to_string(index=False))

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9})
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(4.8, 5.4 if args.cross_sweep is None else 6.0))

    # (a) spring scene: safe success (left) and median peak force (right, log)
    ax_a.set_xscale("log")
    ax_a.grid(True, which="major", linestyle=":", linewidth=0.6, color="#c8c8c8", zorder=0)
    ax_a.axvline(args.spring_default, color="#8a8a8a", linestyle="--", linewidth=1, zorder=1)
    (safe_line,) = ax_a.plot(spring.stiffness, spring.safe_success_pct, color=ORANGE, marker="s", linestyle="--", linewidth=1.6, markersize=5.5, label="Safe success (%)", zorder=3)
    ax_a.set_ylim(0, 100)
    ax_a.set_ylabel("Safe success (%)")
    ax_a.set_xlabel("Spring stiffness (sim. units)")
    ax_a.set_title("(a) BTM baseline, original spring sheet")
    ticks = sorted(spring.stiffness.unique())
    ax_a.xaxis.set_major_locator(FixedLocator(ticks))
    ax_a.xaxis.set_minor_locator(NullLocator())
    ax_a.set_xticklabels([label(t) for t in ticks])
    ax_a.set_xlim(min(ticks) / 1.4, max(ticks) * 1.4)
    ax_f = ax_a.twinx()
    ax_f.set_yscale("log")
    (force_line,) = ax_f.plot(spring.stiffness, spring.median_peak_force, color="#222222", marker="o", linewidth=1.6, markersize=5.5, label="Median peak force", zorder=3)
    ax_f.set_ylabel("Median peak force (sim. units)")
    ax_f.set_ylim(spring.median_peak_force.min() / 3, spring.median_peak_force.max() * 3)
    ax_a.legend([safe_line, force_line], [safe_line.get_label(), force_line.get_label()], loc="lower right", frameon=True, framealpha=0.95)

    # (b) success vs stiffness / default, both scenes
    low, high = args.ratio_range
    ax_b.set_xscale("log")
    ax_b.grid(True, which="major", linestyle=":", linewidth=0.6, color="#c8c8c8", zorder=0)
    ax_b.axvline(1, color="#8a8a8a", linestyle="--", linewidth=1, zorder=1)
    lines = [
        (spring, GRAY, "o", "--", "full", "Spring-trained, eval. spring sheet"),
        (fem, BLUE, "D", "-", "full", "FEM-trained, eval. FEM membrane"),
    ]
    if cross is not None:
        lines.append((cross, GRAY, "o", ":", "none", "Spring-trained, eval. FEM membrane"))
    for frame, color, marker, linestyle, fill, name in lines:
        shown = frame[(frame.ratio >= low * 0.999) & (frame.ratio <= high * 1.001)]
        ax_b.plot(shown.ratio, shown.success_pct, color=color, marker=marker, linestyle=linestyle, fillstyle=fill, markerfacecolor="white" if fill == "none" else color, linewidth=1.6, markersize=5.5, label=name, zorder=3)
    ax_b.set_ylim(0, 100)
    ax_b.set_ylabel("Success (%)")
    ax_b.set_xlabel(f"Stiffness relative to default (×1: springs {args.spring_default:g}, FEM E {args.fem_default:g})")
    ax_b.set_title("(b) Success, spring sheet vs FEM membrane")
    ratio_ticks = [r for r in [0.1, 0.2, 0.5, 1, 2, 5, 10] if low * 0.999 <= r <= high * 1.001]
    ax_b.xaxis.set_major_locator(FixedLocator(ratio_ticks))
    ax_b.xaxis.set_minor_locator(NullLocator())
    ax_b.set_xticklabels([f"×{r:g}" for r in ratio_ticks])
    ax_b.set_xlim(low / 1.4, high * 1.4)
    if cross is not None:  # three lines fill the panel: legend below the x label
        ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1, frameon=False, fontsize=8)
    else:
        ax_b.legend(loc="lower right", bbox_to_anchor=(1.0, 0.08), frameon=True, framealpha=0.95, fontsize=8)

    fig.tight_layout()
    for suffix in (".pdf", ".png"):
        fig.savefig(out.with_suffix(suffix), dpi=300 if suffix == ".png" else None, bbox_inches="tight")
    print(f"Wrote {out}.pdf, {out}.png, {out}.csv")


if __name__ == "__main__":
    main()
