"""Prototype for option 2: the BTM tissue as an FEM membrane instead of triangle springs, without editing sofa_env.

Sofa.Core.Node.addObject is wrapped so that the tissue's "MeshSpringForceField" is replaced by
"TriangularFEMForceFieldOptim" (linear elastic triangles, co-rotational) with the given Young's modulus and Poisson
ratio. Everything else in the scene is unchanged.

For every (material, value, mass): reset with seed 0, then the scripted pull of 2026-11-05_btm_scripted_pull_check.py
(pan +-10, depth -20 over 20 steps), then a hold until step --steps. Prints and saves peak/final force, p99 strain,
marker positions and whether the sim diverged (p99 strain > 20 or NaN).

Usage:
    python change_logs/2026-11-07_btm_fem_prototype.py --material spring --values 90 --masses 0.05 --out a.csv
    python change_logs/2026-11-07_btm_fem_prototype.py --material fem --values 100 1000 --poisson 0.3 --masses 0.05 --out b.csv
"""

import argparse

import numpy as np
import pandas as pd
import Sofa.Core

from sofa_env.scenes.bimanual_tissue_manipulation.bimanual_tissue_manipulation_env import ActionType, BimanualTissueManipulationEnv, ObservationType, RenderMode

FEM = {}
_add_object = Sofa.Core.Node.addObject


def add_object(self, type_name, *args, **kwargs):
    if type_name == "MeshSpringForceField" and FEM:
        return _add_object(self, "TriangularFEMForceFieldOptim", youngModulus=FEM["young_modulus"], poissonRatio=FEM["poisson"], method="large")
    return _add_object(self, type_name, *args, **kwargs)


Sofa.Core.Node.addObject = add_object


def run(material, value, mass, poisson, steps, image_path=None):
    FEM.clear()
    scene_kwargs = {"tissue_mass": mass}
    if material == "fem":
        FEM.update(young_modulus=value, poisson=poisson)
    else:
        scene_kwargs["tissue_stiffness"] = value
    env = BimanualTissueManipulationEnv(
        render_mode=RenderMode.HEADLESS,
        observation_type=ObservationType.RGB if image_path else ObservationType.STATE,
        action_type=ActionType.POSITION,
        create_scene_kwargs=scene_kwargs,
        time_step=0.01,
        frame_skip=10,
        settle_steps=50,
    )
    env.reset(seed=0)
    field = [o for o in env.tissue.node.objects if o.getClassName() in ("TriangularFEMForceFieldOptim", "MeshSpringForceField")]
    start = env.get_gripper_state()
    p99, forces = [], []
    for t in range(steps):
        action = start + np.array([-10.0, -20.0, 10.0, -20.0]) * min(1.0, (t + 1) / 20)
        obs, _, _, _, info = env.step(action.astype(np.float32))
        p99.append(info["tissue_p99_strain"])
        forces.append(env.tissue.get_internal_force_magnitude())
    if image_path:
        import imageio.v2 as imageio

        imageio.imwrite(image_path, np.asarray(obs))
    p99, forces = np.array(p99, dtype=float), np.array(forces, dtype=float)
    markers = env.tissue.get_marker_positions()[:, :2].ravel()
    env.close()
    return {
        "material": material,
        "value": value,
        "poisson": poisson if material == "fem" else np.nan,
        "mass": mass,
        "force_field": field[0].getClassName() if field else "none",
        "diverged": not (np.nanmax(p99) <= 20) if np.isfinite(p99).any() else True,
        "peak_p99_strain": np.nanmax(p99) if np.isfinite(p99).any() else np.nan,
        "p99_strain_after_pull": p99[min(39, steps - 1)],
        "final_p99_strain": p99[-1],
        "force_after_pull": forces[min(39, steps - 1)],
        "final_force": forces[-1],
        **{f"marker_{i}": v for i, v in enumerate(markers)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", choices=["spring", "fem"], required=True)
    parser.add_argument("--values", type=float, nargs="+", required=True, help="spring stiffness or Young's modulus")
    parser.add_argument("--masses", type=float, nargs="+", default=[0.05])
    parser.add_argument("--poisson", type=float, default=0.3)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--out", required=True)
    parser.add_argument("--images", default=None, help="directory for the last camera image of every run")
    args = parser.parse_args()
    rows = []
    for mass in args.masses:
        for value in args.values:
            image = None
            if args.images:
                from pathlib import Path

                Path(args.images).mkdir(parents=True, exist_ok=True)
                image = str(Path(args.images) / f"{args.material}_v{value:g}_nu{args.poisson:g}_m{mass:g}.png")
            row = run(args.material, value, mass, args.poisson, args.steps, image)
            rows.append(row)
            print(", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
