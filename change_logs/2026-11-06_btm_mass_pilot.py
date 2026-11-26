"""Mass pilot for the BTM gravity sweep: does stiffness change the tissue's shape once the tissue is heavy?

For every (mass, stiffness): reset with seed 0 (after the env's settle steps), then the scripted pull of
2026-11-05_btm_scripted_pull_check.py (both grippers pan +-10 and depth -20 over 20 steps, hold 20 steps).
Shape change is measured against the stiffest value at the same mass (default 9000, which barely sags):
    - sag at reset / after the pull: mean and max node displacement (all 3 axes) vs the reference
    - marker shift: largest marker displacement (x, y) vs the reference, at reset and after the pull (target radius is 3)
    - centroid drop at reset: how far the mean node height (y, the gravity axis) is below the reference
    - p99 strain and peak force, and whether the sim diverged (p99 strain > 20 or NaN)

Usage: python change_logs/2026-11-06_btm_mass_pilot.py --masses 0.05 0.5 5 50 --stiffnesses 9 30 90 900 9000 --out pilot.csv [--images DIR]
"""

import argparse

import numpy as np
import pandas as pd

from sofa_env.scenes.bimanual_tissue_manipulation.bimanual_tissue_manipulation_env import ActionType, BimanualTissueManipulationEnv, ObservationType, RenderMode


def run(mass, stiffness, image_dir=None):
    env = BimanualTissueManipulationEnv(
        render_mode=RenderMode.HEADLESS,
        observation_type=ObservationType.RGB if image_dir else ObservationType.STATE,
        action_type=ActionType.POSITION,
        create_scene_kwargs={"tissue_stiffness": stiffness, "tissue_mass": mass},
        time_step=0.01,
        frame_skip=10,
        settle_steps=50,
    )
    obs, _ = env.reset(seed=0)
    nodes_reset = env.tissue.mechanical_object.position.array().copy()
    markers_reset = env.tissue.get_marker_positions()[:, :2].copy()
    images = [obs] if image_dir else []
    start = env.get_gripper_state()
    p99, forces = [], []
    for t in range(40):
        action = start + np.array([-10.0, -20.0, 10.0, -20.0]) * min(1.0, (t + 1) / 20)
        obs, _, _, _, info = env.step(action.astype(np.float32))
        p99.append(info["tissue_p99_strain"])
        forces.append(info["force_on_tissue"])
    if image_dir:
        images.append(obs)
    result = {
        "mass": mass,
        "stiffness": stiffness,
        "nodes_reset": nodes_reset,
        "nodes_pulled": env.tissue.mechanical_object.position.array().copy(),
        "markers_reset": markers_reset,
        "markers": env.tissue.get_marker_positions()[:, :2].copy(),
        "reset_p99_strain": env.tissue_p99_strain if hasattr(env, "tissue_p99_strain") else np.nan,
        "peak_p99_strain": float(np.nanmax(p99)) if np.isfinite(p99).any() else np.nan,
        "final_p99_strain": float(p99[-1]),
        "peak_force": float(np.nanmax(forces)) if np.isfinite(forces).any() else np.nan,
        "images": images,
    }
    env.close()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--masses", type=float, nargs="+", required=True)
    parser.add_argument("--stiffnesses", type=float, nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--images", default=None, help="directory for reset / pulled images (png)")
    args = parser.parse_args()
    reference_stiffness = max(args.stiffnesses)

    rows = []
    for mass in args.masses:
        results = {stiffness: run(mass, stiffness, args.images) for stiffness in args.stiffnesses}
        reference = results[reference_stiffness]
        for stiffness, r in results.items():
            diverged = not (r["peak_p99_strain"] <= 20)
            sag_reset = np.linalg.norm(r["nodes_reset"] - reference["nodes_reset"], axis=1)
            sag_pulled = np.linalg.norm(r["nodes_pulled"] - reference["nodes_pulled"], axis=1)
            row = {
                "mass": mass,
                "stiffness": stiffness,
                "diverged": diverged,
                "mean_sag_reset": np.nan if diverged else sag_reset.mean(),
                "max_sag_reset": np.nan if diverged else sag_reset.max(),
                "mean_sag_pulled": np.nan if diverged else sag_pulled.mean(),
                "max_sag_pulled": np.nan if diverged else sag_pulled.max(),
                "marker_shift_reset": np.nan if diverged else np.linalg.norm(r["markers_reset"] - reference["markers_reset"], axis=1).max(),
                "centroid_drop_reset": np.nan if diverged else reference["nodes_reset"][:, 1].mean() - r["nodes_reset"][:, 1].mean(),
                "marker_shift": np.nan if diverged else np.linalg.norm(r["markers"] - reference["markers"], axis=1).max(),
                "final_p99_strain": r["final_p99_strain"],
                "peak_p99_strain": r["peak_p99_strain"],
                "peak_force": r["peak_force"],
            }
            rows.append(row)
            print(", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            if args.images:
                import imageio.v2 as imageio
                from pathlib import Path

                Path(args.images).mkdir(parents=True, exist_ok=True)
                for name, image in zip(["reset", "pulled"], r["images"]):
                    imageio.imwrite(Path(args.images) / f"m{mass:g}_k{stiffness:g}_{name}.png", np.asarray(image))
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
