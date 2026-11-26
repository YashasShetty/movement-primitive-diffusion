"""Paper figure: BTM policies evaluated on the FEM membrane (E 38 default, tissue mass 50) across stiffness.

(a) Safe success (left axis) of the FEM-trained and the spring-trained baseline vs Young's modulus E, and the median
    peak force on the tissue of the FEM-trained baseline (right axis, log).
(b) Success of both policies vs E relative to the default (--fem-default), x0.1 to x10.

Episodes as in scripts/plot_btm_figure.py: diverged (peak p99 strain > --diverged-strain or NaN) counts as failed and
over the cap; force medians exclude diverged episodes. Safe success = successful and peak p99 strain <= --strain-cap.

Example:
    python scripts/plot_btm_fem_figure.py \
        --fem-sweep outputs/2026-11-08_BTM_fem_dart_baseline_sweep \
        --spring-on-fem-sweep outputs/2026-11-07_BTM_fem_mass50_sweep \
        --spring-sweep outputs/2026-11-05_BTM_stiffness_sweep \
        --out outputs/2026-11-09_btm_figure/btm_fem_eval
"""

import argparse

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from matplotlib.ticker import FixedLocator, NullLocator

from plot_btm_figure import BLUE, GRAY, ORANGE, label, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fem-sweep", required=True, help="FEM-trained baseline evaluated on the FEM membrane")
    parser.add_argument("--spring-on-fem-sweep", required=True, help="spring-trained baseline evaluated on the FEM membrane")
    parser.add_argument("--fem-default", type=float, default=38)
    parser.add_argument("--spring-sweep", default=None, help="optional: spring-trained baseline on the spring sheet; (a) adds its median peak force at the same stiffness / default")
    parser.add_argument("--spring-default", type=float, default=90)
    parser.add_argument("--out", required=True, help="output path without extension; writes .pdf, .png and .csv")
    parser.add_argument("--strain-cap", type=float, default=3.845)
    parser.add_argument("--diverged-strain", type=float, default=20.0)
    parser.add_argument("--ratio-range", type=float, nargs=2, default=[0.1, 10], help="(b): E / default shown")
    args = parser.parse_args()

    fem = summarize(args.fem_sweep, args.strain_cap, args.diverged_strain).assign(policy="FEM-trained")
    spring = summarize(args.spring_on_fem_sweep, args.strain_cap, args.diverged_strain).assign(policy="Spring-trained")
    summary = pd.concat([fem, spring], ignore_index=True).assign(ratio=lambda f: f.stiffness / args.fem_default)
    sheet = None
    if args.spring_sweep:
        sheet = summarize(args.spring_sweep, args.strain_cap, args.diverged_strain).assign(policy="Spring-trained, spring sheet", ratio=lambda f: f.stiffness / args.spring_default)
        summary = pd.concat([summary, sheet], ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.round(5).to_csv(out.with_suffix(".csv"), index=False)
    print(summary.round(3).to_string(index=False))

    # policy: colour, marker, line style, marker fill, legend name
    styles = [
        (summary[summary.policy == "FEM-trained"], BLUE, "D", "-", True, "FEM-trained"),
        (summary[summary.policy == "Spring-trained"], GRAY, "o", ":", False, "Spring-trained"),
    ]

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9})
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(4.8, 5.4 if args.spring_sweep is None else 6.2))

    # (a) safe success (left) and median peak force of the FEM-trained baseline (right, log)
    ax_a.set_xscale("log")
    ax_a.grid(True, which="major", linestyle=":", linewidth=0.6, color="#c8c8c8", zorder=0)
    ax_a.axvline(args.fem_default, color="#8a8a8a", linestyle="--", linewidth=1, zorder=1)
    handles = []
    for frame, color, marker, linestyle, filled, name in styles:
        (line,) = ax_a.plot(frame.stiffness, frame.safe_success_pct, color=color, marker=marker, linestyle=linestyle, markerfacecolor=color if filled else "white", linewidth=1.6, markersize=5.5, label=f"{name}: safe success", zorder=3)
        handles.append(line)
    ax_a.set_ylim(0, 100)
    ax_a.set_ylabel("Safe success (%)")
    ax_a.set_xlabel("Young's modulus $E$ of the FEM membrane (sim. units)")
    ax_a.set_title("(a) Evaluated on the FEM membrane")
    ticks = sorted(fem.stiffness.unique())
    ax_a.xaxis.set_major_locator(FixedLocator(ticks))
    ax_a.xaxis.set_minor_locator(NullLocator())
    ax_a.set_xticklabels([label(t) for t in ticks])
    ax_a.set_xlim(min(ticks) / 1.4, max(ticks) * 1.4)
    ax_f = ax_a.twinx()
    ax_f.set_yscale("log")
    (force_line,) = ax_f.plot(fem.stiffness, fem.median_peak_force, color="#222222", marker="^", linewidth=1.3, markersize=5, label="FEM-trained: peak force", zorder=3)
    handles.append(force_line)
    forces = fem.median_peak_force
    if sheet is not None:  # drawn at the FEM E with the same stiffness / default
        (sheet_line,) = ax_f.plot(sheet.ratio * args.fem_default, sheet.median_peak_force, color="#777777", marker="^", markerfacecolor="white", linestyle="--", linewidth=1.3, markersize=5, label=f"Spring-trained, spring sheet: peak force (×1 = {args.spring_default:g})", zorder=3)
        handles.append(sheet_line)
        forces = pd.concat([forces, sheet.median_peak_force])
    ax_f.set_ylabel("Median peak force (sim. units)" if sheet is None else "Median peak force (sim.)")
    ax_f.set_ylim(forces.min() / 3, forces.max() * 3)
    if sheet is not None:  # four entries do not fit inside the panel: legend below the x label
        ax_a.legend(handles, [h.get_label() for h in handles], loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=False, fontsize=7, handlelength=2.2, columnspacing=1.0, labelspacing=0.3)
    else:
        ax_a.legend(handles, [h.get_label() for h in handles], loc="lower right", frameon=True, framealpha=0.95, fontsize=7, handlelength=1.8, borderpad=0.3, labelspacing=0.25)

    # (b) success vs E / default
    low, high = args.ratio_range
    ax_b.set_xscale("log")
    ax_b.grid(True, which="major", linestyle=":", linewidth=0.6, color="#c8c8c8", zorder=0)
    ax_b.axvline(1, color="#8a8a8a", linestyle="--", linewidth=1, zorder=1)
    for frame, color, marker, linestyle, filled, name in styles:
        shown = frame[(frame.ratio >= low * 0.999) & (frame.ratio <= high * 1.001)]
        ax_b.plot(shown.ratio, shown.success_pct, color=color, marker=marker, linestyle=linestyle, markerfacecolor=color if filled else "white", linewidth=1.6, markersize=5.5, label=name, zorder=3)
    ax_b.set_ylim(0, 100)
    ax_b.set_ylabel("Success (%)")
    ax_b.set_xlabel(f"$E$ relative to default (×1: $E$ = {args.fem_default:g})")
    ax_b.set_title("(b) Success on the FEM membrane")
    ratio_ticks = [r for r in [0.1, 0.2, 0.5, 1, 2, 5, 10] if low * 0.999 <= r <= high * 1.001]
    ax_b.xaxis.set_major_locator(FixedLocator(ratio_ticks))
    ax_b.xaxis.set_minor_locator(NullLocator())
    ax_b.set_xticklabels([f"×{r:g}" for r in ratio_ticks])
    ax_b.set_xlim(low / 1.4, high * 1.4)
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    for suffix in (".pdf", ".png"):
        fig.savefig(out.with_suffix(suffix), dpi=300 if suffix == ".png" else None, bbox_inches="tight")
    print(f"Wrote {out}.pdf, {out}.png, {out}.csv")


if __name__ == "__main__":
    main()
