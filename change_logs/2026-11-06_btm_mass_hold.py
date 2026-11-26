"""Mass pilot, part 2: where does a heavy BTM tissue settle when the grippers hold still for a whole episode?

For every (mass, stiffness): reset with seed 0, then 150 steps (15 s, the episode time limit) with the grippers held
at their start state. Every --every steps, against the stiffest value at the same mass:
    - centroid drop: mean node height (y, the gravity axis) below the reference
    - marker shift: largest marker displacement (x, y)
    - p99 strain and force on the tissue
Optionally saves the camera image at the end of the hold (--images).

Usage: python change_logs/2026-11-06_btm_mass_hold.py --masses 20 50 100 --stiffnesses 9 90 9000 --out hold.csv [--images DIR]
"""

import argparse

from pathlib import Path

import numpy as np
import pandas as pd

from sofa_env.scenes.bimanual_tissue_manipulation.bimanual_tissue_manipulation_env import ActionType, BimanualTissueManipulationEnv, ObservationType, RenderMode


def run(mass, stiffness, steps, every, images):
    env = BimanualTissueManipulationEnv(
        render_mode=RenderMode.HEADLESS,
        observation_type=ObservationType.RGB if images else ObservationType.STATE,
        action_type=ActionType.POSITION,
        create_scene_kwargs={"tissue_stiffness": stiffness, "tissue_mass": mass},
        time_step=0.01,
        frame_skip=10,
        settle_steps=50,
    )
    obs, _ = env.reset(seed=0)
    hold = env.get_gripper_state().astype(np.float32)
    trace = {0: (env.tissue.mechanical_object.position.array()[:, 1].mean(), env.tissue.get_marker_positions()[:, :2].copy(), np.nan, np.nan)}
    for t in range(1, steps + 1):
        obs, _, _, _, info = env.step(hold)
        if t % every == 0:
            trace[t] = (env.tissue.mechanical_object.position.array()[:, 1].mean(), env.tissue.get_marker_positions()[:, :2].copy(), info["tissue_p99_strain"], info["force_on_tissue"])
    if images:
        Path(images).mkdir(parents=True, exist_ok=True)
        import imageio.v2 as imageio

        imageio.imwrite(Path(images) / f"hold_m{mass:g}_k{stiffness:g}.png", np.asarray(obs))
    env.close()
    return trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--masses", type=float, nargs="+", required=True)
    parser.add_argument("--stiffnesses", type=float, nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--out", required=True)
    parser.add_argument("--images", default=None)
    args = parser.parse_args()
    reference_stiffness = max(args.stiffnesses)

    rows = []
    for mass in args.masses:
        traces = {stiffness: run(mass, stiffness, args.steps, args.every, args.images) for stiffness in args.stiffnesses}
        for stiffness, trace in traces.items():
            for step, (height, markers, p99, force) in trace.items():
                reference_height, reference_markers = traces[reference_stiffness][step][:2]
                rows.append(
                    {
                        "mass": mass,
                        "stiffness": stiffness,
                        "step": step,
                        "centroid_drop": reference_height - height,
                        "marker_shift": float(np.linalg.norm(markers - reference_markers, axis=1).max()),
                        "p99_strain": p99,
                        "force": force,
                    }
                )
        print(pd.DataFrame(rows)[lambda d: (d.mass == mass) & (d.step % 50 == 0)].round(3).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
