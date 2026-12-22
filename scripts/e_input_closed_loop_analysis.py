"""Analysis of tests 2 and 3 (scripts/e_input_closed_loop.py): how A's and B's closed-loop behaviour changes with E.

Per episode it extracts outcome, phase timing, and trajectory features per phase (see FEATURES). Episodes of different
cells with the same trajectory_index start from the same initial state (same workspace seed), which is checked; paired
differences then show what E (test 2) or the E input (test 3) changes.

Writes to --out-dir:
- episodes.csv: one row per episode with all features
- summary.csv: per cell, success / safe success and median features
- divergence.csv: per cell, the median first step where the paired episode's commanded action differs from the
  reference cell (same policy, true E 1500 with the true E input; A vs B: same E) by more than --threshold in any dim
- trajectories_test2.png, trajectories_test3.png: median gripper depth and p99 strain, aligned on the first LIFT step
- features_test2.png, features_test3.png: features against E (test 2) or E input (test 3)
"""

import argparse
import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STRAIN_CAP = 2.32
GRASP, LIFT, TOUCH = 0, 1, 2
ACTION_NAMES = ["gripper_tilt", "gripper_pan", "gripper_spin", "gripper_depth", "gripper_jaw", "cauter_tilt", "cauter_pan", "cauter_spin", "cauter_depth"]
GRIPPER_NAMES = ["gripper_tilt", "gripper_pan", "gripper_spin", "gripper_depth", "gripper_jaw"]
CAUTER_NAMES = ["cauter_tilt", "cauter_pan", "cauter_spin", "cauter_depth"]


def load(path: Path, key: str) -> np.ndarray:
    with np.load(path / f"{key}.npz") as data:
        return data[list(data.keys())[0]]


def first(mask: np.ndarray) -> int:
    idx = np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else -1


def episode_features(path: Path) -> dict:
    meta = json.loads((path / "metadata.json").read_text())
    phase = load(path, "phase").reshape(-1)
    gripper = load(path, "gripper_tpsda_state")
    cauter = load(path, "cauter_tpsd_state")
    strain = load(path, "gallbladder_p99_strain").reshape(-1)
    lift, touch = first(phase == LIFT), first(phase == TOUCH)
    row = {
        "name": meta["name"], "trajectory_index": meta["trajectory_index"], "successful": bool(meta["successful"]),
        "peak_p99": float(meta["peak_gallbladder_p99_strain"]), "num_steps": int(meta["num_steps"]),
        "first_lift_step": lift, "first_touch_step": touch,
    }
    row["safe"] = row["successful"] and row["peak_p99"] <= STRAIN_CAP
    for i, name in enumerate(GRIPPER_NAMES):
        row[f"start_{name}"] = float(gripper[0, i])
    for i, name in enumerate(CAUTER_NAMES):
        row[f"start_{name}"] = float(cauter[0, i])
    if lift >= 0:
        end_lift = touch if touch >= 0 else len(phase)
        row["grasp_steps"] = lift
        for i, name in enumerate(GRIPPER_NAMES):
            row[f"at_lift_{name}"] = float(gripper[lift, i])
        row["strain_at_lift"] = float(strain[lift])
        # How far the gripper pulls during LIFT: depth change (negative = retract) and tilt change
        row["lift_depth_change"] = float(gripper[end_lift - 1, 3] - gripper[lift, 3])
        row["lift_tilt_change"] = float(gripper[end_lift - 1, 0] - gripper[lift, 0])
        row["lift_steps"] = end_lift - lift
        row["peak_strain_lift"] = float(strain[lift:end_lift].max())
    if touch >= 0:
        row["strain_at_touch"] = float(strain[touch])
        row["peak_strain_touch"] = float(strain[touch:].max())
        row["touch_steps"] = len(phase) - touch
        # Gripper motion during TOUCH (holding the gallbladder while the cauter works)
        row["touch_gripper_depth_range"] = float(np.ptp(gripper[touch:, 3]))
        row["touch_gripper_depth_change"] = float(gripper[-1, 3] - gripper[touch, 3])
    return row


def load_cells(root: Path) -> tuple[pd.DataFrame, dict]:
    rows, actions = [], {}
    for done in sorted(root.glob("*/trueE*_inputE*/done.json")):
        cell = done.parent
        info = json.loads(done.read_text())
        for path in sorted(cell.glob("rollout_*")):
            row = episode_features(path)
            row.update(policy=info["policy"], true_E=float(info["young_modulus"]), input_E=info["input_young_modulus"], cell=f"{cell.parent.name}/{cell.name}")
            rows.append(row)
            actions[(row["cell"], row["trajectory_index"])] = load(path, "action")
    return pd.DataFrame(rows), actions


def check_pairing(df: pd.DataFrame) -> float:
    """Largest difference of the initial tool states between episodes with the same trajectory_index."""
    cols = [c for c in df.columns if c.startswith("start_")]
    return float(df.groupby("trajectory_index")[cols].agg(np.ptp).to_numpy().max())


def divergence_step(a: np.ndarray, b: np.ndarray, threshold: float) -> int:
    n = min(len(a), len(b))
    diff = np.abs(a[:n] - b[:n]).max(axis=1)
    return first(diff > threshold) if (diff > threshold).any() else n


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    features = ["peak_p99", "num_steps", "first_lift_step", "first_touch_step", "strain_at_lift", "lift_depth_change", "lift_tilt_change", "lift_steps", "peak_strain_lift", "strain_at_touch", "peak_strain_touch", "touch_gripper_depth_range", "at_lift_gripper_depth", "at_lift_gripper_jaw"]
    groups = df.groupby(["policy", "true_E", "input_E"], sort=True)
    out = groups.agg(episodes=("successful", "size"), success=("successful", "mean"), safe_success=("safe", "mean"))
    out[["success", "safe_success"]] *= 100
    out = out.join(groups[features].median().add_prefix("median_"))
    return out.reset_index()


def divergence_table(df: pd.DataFrame, actions: dict, threshold: float) -> pd.DataFrame:
    rows = []
    cells = df.drop_duplicates("cell")[["cell", "policy", "true_E", "input_E"]]
    refs = {}
    for _, c in cells.iterrows():
        if c.input_E == "true" and c.true_E == 1500:
            refs[c.policy] = c.cell
    for _, c in cells.iterrows():
        comparisons = []
        if c.policy in refs and c.cell != refs[c.policy]:
            comparisons.append(("vs_same_policy_E1500", refs[c.policy]))
        if c.policy == "B_last" and c.input_E == "true":
            other = cells[(cells.policy == "A_best") & (cells.true_E == c.true_E)]
            if len(other):
                comparisons.append(("B_vs_A_same_E", other.cell.iloc[0]))
        if c.policy == "B_last" and c.input_E != "true":
            other = cells[(cells.policy == "B_last") & (cells.true_E == c.true_E) & (cells.input_E == "true")]
            if len(other):
                comparisons.append(("vs_true_input", other.cell.iloc[0]))
        for kind, ref in comparisons:
            steps, lifts = [], []
            for idx in df[df.cell == c.cell].trajectory_index:
                if (ref, idx) not in actions:
                    continue
                step = divergence_step(actions[(c.cell, idx)], actions[(ref, idx)], threshold)
                steps.append(step)
                ref_lift = df[(df.cell == ref) & (df.trajectory_index == idx)].first_lift_step.iloc[0]
                lifts.append(step < ref_lift if ref_lift >= 0 else np.nan)
            rows.append({"cell": c.cell, "policy": c.policy, "true_E": c.true_E, "input_E": c.input_E, "comparison": kind, "reference": ref, "median_divergence_step": float(np.median(steps)), "q25": float(np.percentile(steps, 25)), "q75": float(np.percentile(steps, 75)), "share_diverged_in_grasp": float(np.nanmean(lifts)) * 100})
    return pd.DataFrame(rows)


def aligned_curves(cell_df: pd.DataFrame, root: Path, key: str, column: int | None, window: tuple[int, int]) -> np.ndarray:
    curves = []
    for _, row in cell_df.iterrows():
        if row.first_lift_step < 0:
            continue
        data = load(root / row.cell / row["name"], key)
        series = data[:, column] if column is not None else data.reshape(-1)
        curve = np.full(window[1] - window[0], np.nan)
        for j, t in enumerate(range(row.first_lift_step + window[0], row.first_lift_step + window[1])):
            if 0 <= t < len(series):
                curve[j] = series[t]
        curves.append(curve)
    return np.array(curves)


def plot_trajectories(df: pd.DataFrame, root: Path, groups: list, title: str, path: Path) -> None:
    window = (-110, 200)
    x = np.arange(*window)
    panels = [("gripper_tpsda_state", 3, "gripper depth"), ("gripper_tpsda_state", 0, "gripper tilt"), ("gallbladder_p99_strain", None, "p99 edge strain")]
    fig, axes = plt.subplots(len(groups), len(panels), figsize=(15, 3.6 * len(groups)), squeeze=False, sharex=True)
    for r, (label, cells) in enumerate(groups):
        colors = plt.cm.viridis(np.linspace(0, 0.9, len(cells)))
        for c, (key, column, name) in enumerate(panels):
            ax = axes[r, c]
            for color, (cell_label, cell) in zip(colors, cells):
                curves = aligned_curves(df[df.cell == cell], root, key, column, window)
                if len(curves) == 0:
                    continue
                ax.plot(x, np.nanmedian(curves, axis=0), color=color, lw=2, label=cell_label)
            ax.axvline(0, color="0.6", lw=1, ls="--")
            if column is None:
                ax.axhline(STRAIN_CAP, color="0.4", lw=1, ls=":")
            ax.set_title(f"{label}: {name}", fontsize=10)
            ax.grid(alpha=0.3)
            if r == len(groups) - 1:
                ax.set_xlabel("steps from first LIFT step")
        axes[r, -1].legend(fontsize=8, loc="upper left")
    fig.suptitle(title + "\nmedian over episodes that reached LIFT, aligned on each episode's first LIFT step (dashed); dotted = strain cap 2.32", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_features(summary: pd.DataFrame, lines: list, x_label: str, path: Path) -> None:
    features = [("success", "success %"), ("safe_success", "safe success %"), ("median_peak_p99", "median peak p99 strain"), ("median_first_touch_step", "median first TOUCH step"), ("median_lift_depth_change", "median gripper depth change in LIFT"), ("median_strain_at_lift", "median strain at first LIFT step"), ("median_peak_strain_lift", "median peak strain in LIFT"), ("median_touch_gripper_depth_range", "median gripper depth range in TOUCH")]
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
    for ax, (column, name) in zip(axes.ravel(), features):
        for label, data, x_column, style in lines:
            data = data.sort_values(x_column)
            ax.plot(data[x_column].astype(float), data[column], style, lw=2, ms=6, label=label)
        ax.set_xscale("log")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel(x_label)
        ax.grid(alpha=0.3)
        if column == "median_peak_p99":
            ax.axhline(STRAIN_CAP, color="0.4", lw=1, ls=":")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("30 paired episodes per point (same initial states in every cell)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/grasp_lift_touch_rollouts/e_input_closed_loop")
    parser.add_argument("--out-dir", default="outputs/2026-12-21_glt_e_input_closed_loop")
    parser.add_argument("--threshold", type=float, default=1.0, help="action difference (raw units) that counts as diverged")
    args = parser.parse_args()
    root, out = Path(args.data_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df, actions = load_cells(root)
    print(f"{df.cell.nunique()} cells, {len(df)} episodes; largest initial-state difference between paired episodes: {check_pairing(df):.2e}")
    df.to_csv(out / "episodes.csv", index=False)
    summary = summarize(df)
    summary.to_csv(out / "summary.csv", index=False)
    divergence = divergence_table(df, actions, args.threshold)
    divergence.to_csv(out / "divergence.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(summary.round(2).to_string(index=False))
    if len(divergence):
        print(divergence.round(1).drop(columns=["cell", "reference"]).to_string(index=False))

    true_cells = df[df.input_E == "true"].drop_duplicates("cell")
    groups2 = []
    for policy in ["A_best", "B_last"]:
        cells = true_cells[true_cells.policy == policy].sort_values("true_E")
        if len(cells):
            groups2.append((policy, [(f"E {e:g}", c) for e, c in zip(cells.true_E, cells.cell)]))
    if groups2:
        plot_trajectories(df, root, groups2, "Test 2: true E changes (policy observes the true E if it has an E input)", out / "trajectories_test2.png")
        lines = [(p, summary[(summary.policy == p) & (summary.input_E == "true")], "true_E", "o-" if p == "B_last" else "s--") for p in ["A_best", "B_last"]]
        plot_features(summary, [l for l in lines if len(l[1])], "true E", out / "features_test2.png")

    b = df[df.policy == "B_last"].drop_duplicates("cell")
    groups3, lines3 = [], []
    for true_E in sorted(b.true_E.unique()):
        cells = b[(b.true_E == true_E)]
        if (cells.input_E != "true").sum() == 0:
            continue
        cells = cells.assign(input_value=[true_E if v == "true" else float(v) for v in cells.input_E]).sort_values("input_value").drop_duplicates("input_value")
        groups3.append((f"B, true E {true_E:g}", [(f"input {v:g}" + (" (true)" if v == true_E else ""), c) for v, c in zip(cells.input_value, cells.cell)]))
        s = summary[(summary.policy == "B_last") & (summary.true_E == true_E)].copy()
        s["input_value"] = [true_E if v == "true" else float(v) for v in s.input_E]
        lines3.append((f"true E {true_E:g}", s.drop_duplicates("input_value"), "input_value", "o-"))
    if groups3:
        plot_trajectories(df, root, groups3, "Test 3: B with a fixed E input (true E fixed per row)", out / "trajectories_test3.png")
        plot_features(summary, lines3, "E input", out / "features_test3.png")


if __name__ == "__main__":
    main()
