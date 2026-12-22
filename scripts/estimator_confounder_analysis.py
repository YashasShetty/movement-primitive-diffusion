"""Step 1 analysis of the GLT estimator robustness test: estimator accuracy per scene setting and E.

Runs the version C estimator (outputs/2026-11-04_stiffness_estimator/estimator.npz) offline on the rollouts of
scripts/estimator_confounder_rollouts.py, with the same windows (last K steps, padded with the first step) and the
same tracking noise as in the env (Gaussian, std --noise, drawn once per step). The noise of episode i at a given E
is the same in every setting, so the comparison with the default scene is paired.

Evaluation points as in the 2026-11-04 estimator log: reset, first LIFT step, first TOUCH step, and all TOUCH steps.
Error = log E_estimated - log E_true. Reported per (setting, E, point) and pooled over E:
    bias_factor: exp(median signed error), above 1 means the estimate is too high
    median_factor, p90_factor: exp(|error|), its median and 90th percentile
    within_1.5x, within_2x: share of episodes with |error| <= log 1.5 / log 2
    median_std_factor: exp(predicted std), the estimator's own uncertainty
    within_1_std, within_2_std: calibration (68% / 95% if calibrated)
    shift_vs_default: median over paired episodes of (error - error in the default scene), as a factor
Plus B's success and safe success (peak p99 strain <= 2.32) per cell, from rollouts.csv.

Writes results.csv, summary_first_touch.csv and bias_first_touch.png to --out-dir.

Example:
    python scripts/estimator_confounder_analysis.py \
        --rollout-dir data/grasp_lift_touch_rollouts/estimator_confounders_B_last \
        --out-dir outputs/2026-12-16_glt_estimator_confounders/step1
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathlib import Path

from movement_primitive_diffusion.utils.stiffness_estimator import StiffnessEstimator

STRAIN_CAP = 2.32
POINTS = ["reset", "first_lift", "first_touch", "touch_steps"]


def load_cells(rollout_dir: Path):
    cells = []
    for done in sorted(rollout_dir.glob("*/E*/done.json")):
        info = json.loads(done.read_text())
        cell_dir = done.parent
        episodes = []
        for path in sorted(p for p in cell_dir.iterdir() if p.is_dir()):
            metadata = json.loads((path / "metadata.json").read_text())
            episodes.append(
                {
                    "name": path.name,
                    "trajectory_index": int(metadata["trajectory_index"]),
                    "gallbladder_state": np.load(path / "gallbladder_state.npz")["arr_0"].astype(np.float32),
                    "phase": np.load(path / "phase.npz")["arr_0"].astype(np.float32).reshape(-1, 1),
                }
            )
        rollouts = pd.read_csv(cell_dir / "rollouts.csv")
        cells.append({"setting": info["setting"], "young_modulus": float(info["young_modulus"]), "episodes": episodes, "rollouts": rollouts})
    return cells


def estimate_episode(estimator: StiffnessEstimator, episode, noise: float, rng):
    """Mean and std of log E at every step of one episode, as the env computes it online."""
    tracking = episode["gallbladder_state"] + rng.normal(0.0, noise, size=episode["gallbladder_state"].shape).astype(np.float32)
    observation = np.concatenate([tracking if key == "gallbladder_state" else episode[key] for key in estimator.feature_keys], axis=1)
    window = estimator.window
    padded = np.concatenate([np.repeat(observation[:1], window - 1, axis=0), observation], axis=0)
    windows = np.stack([padded[step : step + window].ravel() for step in range(len(observation))])
    mean, log_variance = estimator.predict(windows)
    return mean, np.exp(0.5 * log_variance)


def point_values(errors, std, phase):
    """Error and predicted std at each evaluation point (NaN if the episode never reaches it)."""
    values = {"reset": (errors[0], std[0])}
    for name, value in [("first_lift", 1), ("first_touch", 2)]:
        reached = phase >= value
        values[name] = (errors[np.argmax(reached)], std[np.argmax(reached)]) if reached.any() else (np.nan, np.nan)
    touch = phase == 2
    values["touch_steps"] = (np.median(errors[touch]), np.median(std[touch])) if touch.any() else (np.nan, np.nan)
    return values


def summarize(group: pd.DataFrame) -> dict:
    error = group["error"].dropna()
    std = group.loc[error.index, "std"]
    if len(error) == 0:
        return {"episodes": 0}
    shift = group["shift_vs_default"].dropna()
    return {
        "episodes": len(error),
        "bias_factor": float(np.exp(np.median(error))),
        "median_factor": float(np.exp(np.median(np.abs(error)))),
        "p90_factor": float(np.exp(np.percentile(np.abs(error), 90))),
        "within_1.5x": float(np.mean(np.abs(error) <= np.log(1.5))),
        "within_2x": float(np.mean(np.abs(error) <= np.log(2.0))),
        "median_std_factor": float(np.exp(np.median(std))),
        "within_1_std": float(np.mean(np.abs(error) <= std)),
        "within_2_std": float(np.mean(np.abs(error) <= 2 * std)),
        "shift_vs_default": float(np.exp(np.median(shift))) if len(shift) else np.nan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollout-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--estimator", default="outputs/2026-11-04_stiffness_estimator/estimator.npz")
    parser.add_argument("--noise", type=float, default=2.0, help="tracking noise std, as in the C1 sweep")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    estimator = StiffnessEstimator(args.estimator)
    cells = load_cells(Path(args.rollout_dir))
    young_moduli = sorted({cell["young_modulus"] for cell in cells})

    rows = []
    for cell in cells:
        e_index = young_moduli.index(cell["young_modulus"])
        for episode in cell["episodes"]:
            # Same noise for episode i at a given E in every setting (paired comparison)
            rng = np.random.default_rng([args.seed, e_index, episode["trajectory_index"]])
            mean, std = estimate_episode(estimator, episode, args.noise, rng)
            errors = mean - np.log(cell["young_modulus"])
            for point, (error, point_std) in point_values(errors, std, episode["phase"][:, 0]).items():
                rows.append({"setting": cell["setting"], "young_modulus": cell["young_modulus"], "trajectory_index": episode["trajectory_index"], "point": point, "error": error, "std": point_std})
    episodes = pd.DataFrame(rows)

    default = episodes[episodes.setting == "default"].set_index(["young_modulus", "trajectory_index", "point"])["error"]
    episodes["shift_vs_default"] = episodes.apply(lambda row: row["error"] - default.get((row["young_modulus"], row["trajectory_index"], row["point"]), np.nan), axis=1)
    episodes.to_csv(out_dir / "episodes.csv", index=False)

    # Outcomes of B (true E) per cell
    outcomes = {}
    for cell in cells:
        r = cell["rollouts"]
        outcomes[(cell["setting"], cell["young_modulus"])] = {
            "success": float(r["successful"].mean()),
            "safe_success": float((r["successful"] & (r["peak_gallbladder_p99_strain"] <= STRAIN_CAP)).mean()),
            "median_peak_p99": float(r["peak_gallbladder_p99_strain"].median()),
        }

    results = []
    settings = list(dict.fromkeys(episodes.setting))
    for setting in settings:
        for young_modulus in young_moduli + ["all"]:
            for point in POINTS:
                selected = episodes[(episodes.setting == setting) & (episodes.point == point)]
                if young_modulus != "all":
                    selected = selected[selected.young_modulus == young_modulus]
                if len(selected) == 0:
                    continue
                row = {"setting": setting, "young_modulus": young_modulus, "point": point, **summarize(selected)}
                if young_modulus != "all":
                    row.update(outcomes.get((setting, young_modulus), {}))
                else:
                    pooled = [outcomes[(setting, e)] for e in young_moduli if (setting, e) in outcomes]
                    row.update({key: float(np.mean([p[key] for p in pooled])) for key in ["success", "safe_success"]})
                results.append(row)
    results = pd.DataFrame(results)
    results.to_csv(out_dir / "results.csv", index=False)

    touch = results[results.point == "first_touch"]
    table = touch.pivot(index="setting", columns="young_modulus", values="bias_factor").reindex(settings)
    table.columns = [f"bias_E{c:g}" if c != "all" else "bias_all" for c in table.columns]
    pooled = touch[touch.young_modulus == "all"].set_index("setting").reindex(settings)
    summary = table.join(pooled[["median_factor", "p90_factor", "within_1.5x", "within_2x", "median_std_factor", "within_1_std", "within_2_std", "shift_vs_default", "success", "safe_success"]])
    summary.to_csv(out_dir / "summary_first_touch.csv")
    print(summary.round(3).to_string())

    # Bias at the first TOUCH step per setting and E, with the ×1.5 band
    fig, ax = plt.subplots(figsize=(10, 4.8))
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    for index, young_modulus in enumerate(young_moduli):
        values = [touch[(touch.setting == s) & (touch.young_modulus == young_modulus)]["bias_factor"].squeeze() if len(touch[(touch.setting == s) & (touch.young_modulus == young_modulus)]) else np.nan for s in settings]
        ax.scatter(np.arange(len(settings)) + (index - 1) * 0.2, values, color=colors[index % 3], s=28, label=f"E = {young_modulus:g}", zorder=3)
    ax.axhspan(1 / 1.5, 1.5, color="#e8e6dc", zorder=0, label="within ×1.5")
    ax.axhline(1.0, color="#3d3d3a", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(settings)))
    ax.set_xticklabels(settings, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("estimate / true E at first TOUCH (median)")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "bias_first_touch.png", dpi=150)
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
