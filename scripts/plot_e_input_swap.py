"""Plots for scripts/e_input_swap.py: how the E input alone changes the predicted action chunk."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MOMENTS = ["reset", "mid_grasp", "first_lift", "mid_lift", "first_touch", "touch_plus_24"]
LABELS = {"reset": "reset", "mid_grasp": "mid GRASP", "first_lift": "first LIFT", "mid_lift": "mid LIFT", "first_touch": "first TOUCH", "touch_plus_24": "TOUCH + 24"}
DIMS = ["gripper_tilt", "gripper_pan", "gripper_spin", "gripper_depth", "gripper_jaw", "cauter_tilt", "cauter_pan", "cauter_depth"]
ACTION_NAMES = ["gripper_tilt", "gripper_pan", "gripper_spin", "gripper_depth", "gripper_jaw", "cauter_tilt", "cauter_pan", "cauter_spin", "cauter_depth"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    args = parser.parse_args()
    out = Path(args.dir)
    d = pd.read_csv(out / "endpoints.csv")
    d = d[d.noise_seed == 0]

    # 1. Change of the chunk endpoint vs E input, relative to E input ~1500, median over episodes with IQR
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True)
    for ax, dim in zip(axes.ravel(), DIMS):
        col = f"d_{dim}"
        for color, moment in zip(COLORS, MOMENTS):
            g = d[d.moment == moment].pivot_table(index="episode", columns="e_input", values=col)
            ref = g.iloc[:, np.argmin(np.abs(np.log(g.columns.values / 1500)))]
            rel = g.sub(ref, axis=0)
            e = rel.columns.values
            ax.plot(e, rel.median(), color=color, lw=2, label=LABELS[moment])
            ax.fill_between(e, rel.quantile(0.25), rel.quantile(0.75), color=color, alpha=0.12, lw=0)
        ax.axhline(0, color="#999", lw=0.8)
        ax.set_xscale("log")
        ax.set_title(dim.replace("_", " "), fontsize=11)
        ax.grid(alpha=0.25)
    for ax in axes[1]:
        ax.set_xlabel("E input")
    for ax in axes[:, 0]:
        ax.set_ylabel("change of planned endpoint\nvs E input 1500 (deg / mm)")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("Version B, same state: how the planned 12-step endpoint changes with the E input alone (median and IQR over 30 episodes)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "endpoint_change_vs_E_input.png", dpi=130)
    plt.close(fig)

    # 2. Example planned chunks at TOUCH + 24 and mid GRASP for one episode, coloured by E input
    z = np.load(out / "chunks.npz")
    chunks, e_inputs, meta = z["chunks"][0], z["e_inputs"], json.loads(str(z["meta"]))
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for row, (moment, dims) in enumerate([("mid_grasp", ["gripper_depth", "gripper_pan", "gripper_tilt"]), ("touch_plus_24", ["gripper_depth", "cauter_tilt", "cauter_pan"])]):
        index = next(i for i, m in enumerate(meta) if m["moment"] == moment and abs(m["true_e"] - 1500) < 1)
        for ax, dim in zip(axes[row], dims):
            k = ACTION_NAMES.index(dim)
            for j, e in enumerate(e_inputs):
                ax.plot(np.arange(1, chunks.shape[2] + 1), chunks[j, index, :, k], color=cmap(j / (len(e_inputs) - 1)), lw=1.8, label=f"E {e:.0f}" if dim == dims[0] else None)
            ax.set_title(f"{LABELS[moment]}: {dim.replace('_', ' ')}", fontsize=11)
            ax.set_xlabel("step of planned chunk")
            ax.grid(alpha=0.25)
        axes[row, 0].set_ylabel("planned value (deg / mm)")
    axes[0, 0].legend(fontsize=7, frameon=False, ncol=2)
    fig.suptitle(f"One episode (true E 1500): planned chunks for each E input  ({meta[index]['episode']})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "example_chunks.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
