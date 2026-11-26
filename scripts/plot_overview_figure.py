"""Paper overview figure: training data, the deployment loop and the safety measure.

(a) Training across stiffness: the 100 expert demos at E = 1500 and the 600 baseline rollouts (log-uniform E,
    150-15000; 414 kept), and the policy versions Base / A / B / C.
(b) Deployment loop: tissue (GLT and BTM renders) -> tracked points -> stiffness estimator (log E +- sigma) -> MPD
    policy -> ProDMP trajectory -> executed on the tissue; the oracle path (true log E, version B) dashed.
(c) Safety measure: edge strain, peak p99 strain over an episode against the cap, safe success.

Real data where the figure shows data: the renders are frames of recorded demos (rgb.npz), the tracked points are
the gallbladder_state of a GLT demo over the estimator's 30-step window, and the strain trace is the per-step p99
strain of a recorded GLT rollout that crosses the cap. Everything else is schematic.

Example:
    python scripts/plot_overview_figure.py --out outputs/2026-11-09_overview_figure/overview
"""

import argparse

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

GRAY, ORANGE, GREEN, BLUE, RED = "#555555", "#e69f00", "#009e73", "#0072b2", "#d55e00"
INK, MUTED, EDGE = "#222222", "#666666", "#9a9a9a"
PANEL_BG = {"a": "#f4f4f4", "b": "#eef3fa", "c": "#fbf3e8"}


def box(ax, x, y, w, h, face="white", edge=EDGE, lw=0.8, radius=0.06, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", facecolor=face, edgecolor=edge, linewidth=lw, zorder=z))


def arrow(ax, points, color=INK, style="-|>", lw=0.9, dashed=False, z=5):
    """Polyline arrow through points (the head at the last one)."""
    for start, end in zip(points[:-2], points[1:-1]):
        ax.plot([start[0], end[0]], [start[1], end[1]], color=color, lw=lw, ls=(0, (3, 2)) if dashed else "-", zorder=z, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle=style, mutation_scale=7, color=color, lw=lw, linestyle=(0, (3, 2)) if dashed else "-", zorder=z, shrinkA=0, shrinkB=0))


def text(ax, x, y, s, size=6.5, color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, zorder=10, **kw)


def frame(path, index):
    return np.load(path / "rgb.npz")["arr_0"][index].transpose(1, 2, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--glt-demo", default="data/grasp_lift_touch/trajectory_00")
    parser.add_argument("--glt-frame", type=int, default=136)
    parser.add_argument("--btm-demo", default="data/bimanual_tissue_manipulation_train/trajectory_000")
    parser.add_argument("--btm-frame", type=int, default=11)
    parser.add_argument("--strain-rollout", default="data/grasp_lift_touch_rollouts/wide_150_15000_seed100/rollout_00146")
    parser.add_argument("--strain-cap", type=float, default=2.32)
    parser.add_argument("--out", required=True, help="output path without extension; writes .pdf and .png")
    args = parser.parse_args()

    W, H = 7.2, 2.95
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def inset(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    # panel frames
    panels = {"a": (0.04, 1.92), "b": (2.02, 3.34), "c": (5.42, 1.74)}
    titles = {"a": "(a) Training across stiffness", "b": "(b) Deployment with online stiffness estimation", "c": "(c) Safety measure"}
    for key, (x, w) in panels.items():
        box(ax, x, 0.05, w, H - 0.1, face=PANEL_BG[key], edge="#c9c9c9", lw=0.8, radius=0.08, z=0)
        text(ax, x + 0.1, H - 0.2, titles[key], size=8, ha="left", weight="bold")

    # ---------------- (a) training data ----------------
    x0, x1, y_axis = 0.25, 1.75, 1.95
    to_x = lambda E: x0 + (np.log10(E) - np.log10(150)) / 2 * (x1 - x0)
    ax.add_patch(Rectangle((to_x(150), y_axis), to_x(15000) - to_x(150), 0.22, facecolor="#f0d9a8", edgecolor="none", zorder=1))
    text(ax, to_x(400), y_axis + 0.11, "rollouts", size=6.5)
    ax.add_patch(Rectangle((to_x(1500) - 0.025, y_axis), 0.05, 0.5, facecolor=GRAY, edgecolor="none", zorder=2))
    text(ax, to_x(1500) + 0.06, y_axis + 0.43, "100 expert demos\nat $E$ = 1500", size=6, ha="left", va="center")
    arrow(ax, [(0.15, y_axis), (1.88, y_axis)], lw=0.7)
    for E, label in [(150, "150"), (1500, "1.5k"), (15000, "15k")]:
        ax.plot([to_x(E)] * 2, [y_axis - 0.03, y_axis], color=INK, lw=0.7)
        text(ax, to_x(E), y_axis - 0.1, label, size=6)
    text(ax, 1.9, y_axis - 0.1, "$E$", size=6.5, ha="right")
    text(ax, 1.0, y_axis - 0.3, "600 baseline rollouts, log-uniform $E$\n→ 414 kept (success, $\\varepsilon \\leq$ cap)", size=6)

    text(ax, 0.14, 1.25, "Policy versions", size=7, ha="left", weight="bold")
    versions = [("Base", GRAY, "demos only"), ("A", ORANGE, "+ filtered rollouts"), ("B", GREEN, "+ true log $E$ (oracle)"), ("C", BLUE, "B with estimated log $\\hat{E}$")]
    for i, (name, color, desc) in enumerate(versions):
        y = 0.98 - i * 0.24
        box(ax, 0.14, y - 0.085, 0.38, 0.17, face=color, edge=color, radius=0.04, z=2)
        text(ax, 0.33, y, name, size=6.5, color="white", weight="bold")
        text(ax, 0.62, y, desc, size=6.3, ha="left")

    # ---------------- (b) deployment loop ----------------
    top_y, top_h = 1.55, 1.0
    bot_y, bot_h = 0.32, 0.86
    tissue = (2.12, top_y, 1.16, top_h)
    track = (3.40, top_y, 0.92, top_h)
    est = (4.44, top_y, 0.86, top_h)
    mpd = (3.98, bot_y, 1.32, bot_h)
    prodmp = (2.86, bot_y, 0.98, bot_h)
    for b in (tissue, track, est, mpd, prodmp):
        box(ax, *b, z=1)

    # tissue with renders
    text(ax, tissue[0] + tissue[2] / 2, top_y + top_h - 0.11, "SOFA tissue, stiffness $E$", size=6.5)
    for i, (path, index, label) in enumerate([(Path(args.glt_demo), args.glt_frame, "GLT"), (Path(args.btm_demo), args.btm_frame, "BTM")]):
        image_x = tissue[0] + 0.07 + i * 0.56
        image_ax = inset(image_x, top_y + 0.2, 0.5, 0.58)
        image_ax.imshow(frame(path, index))
        image_ax.set_xticks([])
        image_ax.set_yticks([])
        for spine in image_ax.spines.values():
            spine.set_edgecolor("#444444")
            spine.set_linewidth(0.6)
        text(ax, image_x + 0.25, top_y + 0.1, label, size=6.5)

    # tracked points: real gallbladder tracking points of a GLT demo, the 30 steps after the first LIFT step
    text(ax, track[0] + track[2] / 2, top_y + top_h - 0.11, "Tissue tracking", size=6.5)
    demo = Path(args.glt_demo)
    points = np.load(demo / "gallbladder_state.npz")["arr_0"].reshape(-1, 10, 3)
    lift = int(np.argmax(np.load(demo / "phase.npz")["arr_0"].ravel() >= 1))
    window = points[lift : lift + 30]
    axes_pair = np.argsort(window.reshape(-1, 3).std(0))[-2:]
    track_ax = inset(track[0] + 0.06, top_y + 0.3, track[2] - 0.12, 0.48)
    for k in range(10):
        path_xy = window[:, k][:, axes_pair]
        track_ax.plot(path_xy[:, 0], path_xy[:, 1], color=BLUE, lw=0.6, alpha=0.55)
        track_ax.plot(path_xy[-1, 0], path_xy[-1, 1], "o", color=BLUE, markersize=2.2)
    track_ax.axis("off")
    text(ax, track[0] + track[2] / 2, top_y + 0.17, "10 points × 30 steps\n+ phase, $\\sigma$ = 2 noise", size=5.5)

    # estimator: MLP schematic
    text(ax, est[0] + est[2] / 2, top_y + top_h - 0.11, "Stiffness estimator", size=6.0)
    layers = [4, 5, 5, 2]
    for li, n in enumerate(layers):
        lx = est[0] + 0.14 + li * 0.17
        ys = top_y + 0.55 + (np.arange(n) - (n - 1) / 2) * 0.07
        if li < len(layers) - 1:
            nx = lx + 0.17
            nys = top_y + 0.55 + (np.arange(layers[li + 1]) - (layers[li + 1] - 1) / 2) * 0.07
            for a in ys:
                for b in nys:
                    ax.plot([lx, nx], [a, b], color="#bbbbbb", lw=0.25, zorder=2)
        for yy in ys:
            ax.add_patch(plt.Circle((lx, yy), 0.022, facecolor=GREEN if li == len(layers) - 1 else "white", edgecolor=INK, lw=0.5, zorder=3))
    text(ax, est[0] + est[2] / 2, top_y + 0.17, "MLP 2×256\nmean, $\\sigma$ of log $E$", size=5.5)

    # MPD policy
    text(ax, mpd[0] + mpd[2] / 2, bot_y + bot_h - 0.12, "MPD policy\n(transformer diffusion)", size=6.3)
    text(ax, mpd[0] + mpd[2] / 2, bot_y + 0.47, "input: observation $o_t$ + log $E$", size=5.5)
    rng = np.random.default_rng(3)
    t = np.linspace(0, 1, 40)
    noise_x = mpd[0] + 0.1 + t * 0.35
    ax.plot(noise_x, bot_y + 0.2 + 0.07 * rng.standard_normal(40), color="#8a8a8a", lw=0.5, zorder=3)
    arrow(ax, [(mpd[0] + 0.5, bot_y + 0.2), (mpd[0] + 0.66, bot_y + 0.2)], lw=0.7)
    text(ax, mpd[0] + 0.58, bot_y + 0.31, "denoise", size=5.3, color=MUTED)
    ax.plot(mpd[0] + 0.7 + t * 0.37, bot_y + 0.15 + 0.1 * np.sin(np.pi * t), color=BLUE, lw=1.0, zorder=3)

    # ProDMP
    text(ax, prodmp[0] + prodmp[2] / 2, bot_y + bot_h - 0.12, "ProDMP", size=6.5)
    curve_t = np.linspace(0, 1, 60)
    ax.plot(prodmp[0] + 0.12 + curve_t * 0.76, bot_y + 0.33 + 0.12 * np.sin(1.4 * np.pi * curve_t) * (1 - 0.4 * curve_t), color=BLUE, lw=1.1, zorder=3)
    for c in np.linspace(0.12, 0.88, 6):
        ax.plot(prodmp[0] + c, bot_y + 0.33 + 0.12 * np.sin(1.4 * np.pi * (c - 0.12) / 0.76) * (1 - 0.4 * (c - 0.12) / 0.76), "o", color=BLUE, markersize=1.6, zorder=4)
    text(ax, prodmp[0] + prodmp[2] / 2, bot_y + 0.13, "weights → smooth\ntool trajectory", size=5.8)

    # loop arrows
    mid_top = top_y + top_h / 2 + 0.05
    arrow(ax, [(tissue[0] + tissue[2], mid_top), (track[0], mid_top)])
    arrow(ax, [(track[0] + track[2], mid_top), (est[0], mid_top)])
    ex = est[0] + est[2] / 2 + 0.12
    arrow(ax, [(ex, top_y), (ex, bot_y + bot_h)], color=BLUE)
    text(ax, ex - 0.05, (top_y + bot_y + bot_h) / 2, "log $\\hat{E} \\pm \\sigma$", size=6.3, color=BLUE, ha="right")
    arrow(ax, [(mpd[0], bot_y + bot_h / 2), (prodmp[0] + prodmp[2], bot_y + bot_h / 2)])
    loop_x = 2.5
    arrow(ax, [(prodmp[0], bot_y + bot_h / 2), (loop_x, bot_y + bot_h / 2), (loop_x, top_y)])
    text(ax, loop_x - 0.05, bot_y + 0.2, "executed on\nthe tissue", size=5.8, color=MUTED, ha="center")
    # oracle path: true log E (version B), dashed
    ox = 3.05
    arrow(ax, [(ox, top_y), (ox, 1.37), (mpd[0] + 0.25, 1.37), (mpd[0] + 0.25, bot_y + bot_h)], color=GREEN, dashed=True)
    text(ax, 3.12, 1.44, "true log $E$ (B, oracle)", size=5.8, color=GREEN, ha="left")
    text(ax, 3.69, 0.14, "Stiffness input (B, C): GLT. BTM: baseline only.", size=5.5, color=MUTED)

    # ---------------- (c) safety ----------------
    cx = panels["c"][0]

    def spring(x_start, length, y, n=7, amp=0.035):
        xs = np.linspace(x_start, x_start + length, 2 * n + 1)
        ys = y + np.array([0] + [amp * (-1) ** k for k in range(2 * n - 1)] + [0])
        ax.plot(xs, ys, color=INK, lw=0.7, zorder=3)
        for xe in (x_start, x_start + length):
            ax.add_patch(plt.Circle((xe, y), 0.025, facecolor="white", edgecolor=INK, lw=0.6, zorder=4))

    spring(cx + 0.2, 0.7, 2.47)
    text(ax, cx + 0.98, 2.47, "$\\ell_0$", size=6.5, ha="left")
    spring(cx + 0.2, 1.0, 2.25, amp=0.02)
    text(ax, cx + 1.28, 2.25, "$\\ell$", size=6.5, ha="left")
    text(ax, cx + 0.87, 2.03, "$\\varepsilon = (\\ell - \\ell_0)/\\ell_0$, p99 over edges", size=6)

    strain = np.load(Path(args.strain_rollout) / "gallbladder_p99_strain.npz")["arr_0"].ravel()
    strain_ax = inset(cx + 0.3, 0.95, 1.33, 0.88)
    steps = np.arange(len(strain))
    strain_ax.plot(steps, strain, color=BLUE, lw=1.0)
    peak = int(np.argmax(strain))
    strain_ax.plot(peak, strain[peak], "o", color=BLUE, markersize=3)
    strain_ax.annotate("peak", (peak, strain[peak]), xytext=(-4, 4), textcoords="offset points", fontsize=5.8, color=BLUE, ha="right", va="bottom")
    strain_ax.axhline(args.strain_cap, color=RED, ls="--", lw=0.9)
    strain_ax.text(steps[3], args.strain_cap + 0.08, "cap", fontsize=5.8, color=RED, va="bottom")
    strain_ax.set_ylim(0, max(strain.max(), args.strain_cap) * 1.25)
    strain_ax.set_xlim(0, len(strain) * 1.12)
    strain_ax.set_xticks([])
    strain_ax.set_yticks([])
    strain_ax.set_facecolor("none")
    for side in ("top", "right"):
        strain_ax.spines[side].set_visible(False)
    strain_ax.set_xlabel("$t$", fontsize=6, labelpad=1)
    strain_ax.set_ylabel("p99 $\\varepsilon$", fontsize=6, labelpad=2)
    text(ax, cx + 0.87, 0.77, "cap = 95th pct. of baseline at $E_{train}$", size=5.8)
    text(ax, cx + 0.87, 0.63, "(GLT 2.32, BTM 3.84)", size=5.6, color=MUTED)
    box(ax, cx + 0.14, 0.16, 1.46, 0.34, face="#fdf0c8", edge="#d9b44a", radius=0.05, z=1)
    text(ax, cx + 0.87, 0.33, "safe success = success\n∧ peak $\\varepsilon$ ≤ cap", size=6.2)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(out.with_suffix(suffix), dpi=300 if suffix == ".png" else None)
    print(f"Wrote {out}.pdf, {out}.png (strain trace: {args.strain_rollout}, peak {strain.max():.2f} at step {peak})")


if __name__ == "__main__":
    main()
