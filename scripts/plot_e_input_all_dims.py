"""All 9 tool-state dims, median over episodes aligned on first LIFT step, for tests 2 and 3."""
import sys
sys.path.insert(0, "scripts")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from e_input_closed_loop_analysis import aligned_curves, STRAIN_CAP

root = Path("data/grasp_lift_touch_rollouts/e_input_closed_loop")
out = Path("outputs/2026-12-21_glt_e_input_closed_loop")
df = pd.read_csv(out / "episodes.csv"); df["input_E"] = df.input_E.astype(str)
dims = [("gripper_tpsda_state", i, n) for i, n in enumerate(["gripper tilt", "gripper pan", "gripper spin", "gripper depth", "gripper jaw"])] + \
       [("cauter_tpsd_state", i, n) for i, n in enumerate(["cauter tilt", "cauter pan", "cauter spin", "cauter depth"])] + [("gallbladder_p99_strain", None, "p99 edge strain")]
window = (-110, 260); x = np.arange(*window)

def fig_for(groups, title, path):
    fig, axes = plt.subplots(len(dims) // 2, 2 * len(groups), figsize=(6.2 * len(groups) * 1.6, 15), squeeze=False, sharex=True)
    for g, (label, cells) in enumerate(groups):
        colors = plt.cm.viridis(np.linspace(0, 0.9, len(cells)))
        for d, (key, col, name) in enumerate(dims):
            ax = axes[d // 2, 2 * g + d % 2]
            for color, (cl, cell) in zip(colors, cells):
                curves = aligned_curves(df[df.cell == cell], root, key, col, window)
                ax.plot(x, np.nanmedian(curves, axis=0), color=color, lw=1.6, label=cl)
            ax.axvline(0, color="0.6", lw=1, ls="--")
            if col is None: ax.axhline(STRAIN_CAP, color="0.4", lw=1, ls=":")
            ax.set_title(f"{label}: {name}", fontsize=9); ax.grid(alpha=0.3); ax.tick_params(labelsize=8)
        axes[0, 2 * g + 1].legend(fontsize=7, loc="best")
    for ax in axes[-1]: ax.set_xlabel("steps from first LIFT step", fontsize=8)
    fig.suptitle(title + "\nmedian over 30 paired episodes, aligned on each episode's first LIFT step (dashed); dotted = strain cap 2.32", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.955]); fig.savefig(path, dpi=110); plt.close(fig)

t = df[df.input_E == "true"].drop_duplicates("cell")
groups2 = [(p, [(f"E {e:g}", c) for e, c in zip(*t[t.policy == p].sort_values("true_E")[["true_E", "cell"]].T.values)]) for p in ["A_best", "B_last"]]
fig_for(groups2, "Test 2: all tool dimensions, A best vs B last at the true E", out / "trajectories_all_dims_test2.png")
b = df[df.policy == "B_last"].drop_duplicates("cell")
for te in [375, 1500, 6000]:
    c = b[b.true_E == te].copy(); c["v"] = [te if v == "true" else float(v) for v in c.input_E]
    c = c.sort_values("v").drop_duplicates("v")
    fig_for([(f"B, true E {te}", [(f"input {v:g}" + (" (true)" if v == te else ""), cell) for v, cell in zip(c.v, c.cell)])],
            f"Test 3: all tool dimensions, B at true E {te} with fixed E inputs", out / f"trajectories_all_dims_test3_E{te}.png")
