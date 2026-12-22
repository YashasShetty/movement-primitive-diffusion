"""Step 0 of the GLT estimator robustness test: does a confounder change what the estimator sees, and is the sim stable?

Replays the commanded actions of one recorded B-last rollout open-loop, from the same reset seed, once per scene
setting (see SETTINGS). Since the motion is the same in every setting, any difference in the gallbladder tracking
points comes from the scene. The tracking points are compared with the default scene, and with the default scene at
other E values, so a confounder's effect can be read as "about as large as changing E by ×k".

Writes to --out-dir:
    replay.csv: one row per setting (stability, phase reached, peak strain, tracking point differences)
    tracking_points.npz: the tracking point trajectory of every setting

Example:
    python scripts/estimator_confounder_replay.py \
        --rollout data/grasp_lift_touch_rollouts/B_last_wide_150_15000_seed101/rollout_00005 \
        --out-dir outputs/2026-12-16_glt_estimator_confounders/step0
"""

import argparse
import json
import time

import numpy as np
import pandas as pd

from pathlib import Path

from sofa_env.scenes.grasp_lift_touch.grasp_lift_touch_env import ActionType, GraspLiftTouchEnv, ObservationType, RenderMode

# name: (create_scene_kwargs other than E, gripper motion scale). Defaults: attachment stiffness 1e4, 24 attached
# nodes, mass 5, damping 1, scale 1, Poisson ratio 0, gripper motion scale 1.
SETTINGS = {
    "default": ({}, 1.0),
    "attach_stiff_x0.25": ({"gallbladder_attachment_stiffness": 2.5e3}, 1.0),
    "attach_stiff_x0.5": ({"gallbladder_attachment_stiffness": 5e3}, 1.0),
    "attach_stiff_x2": ({"gallbladder_attachment_stiffness": 2e4}, 1.0),
    "attach_stiff_x4": ({"gallbladder_attachment_stiffness": 4e4}, 1.0),
    "attach_area_small": ({"gallbladder_attachment": "small"}, 1.0),
    "attach_area_large": ({"gallbladder_attachment": "large"}, 1.0),
    "mass_x0.5": ({"gallbladder_total_mass": 2.5}, 1.0),
    "mass_x2": ({"gallbladder_total_mass": 10.0}, 1.0),
    "damping_x0.5": ({"gallbladder_damping": 0.5}, 1.0),
    "damping_x2": ({"gallbladder_damping": 2.0}, 1.0),
    "gripper_motion_x0.8": ({}, 0.8),
    "gripper_motion_x1.2": ({}, 1.2),
    "scale_x0.9": ({"gallbladder_scale": 0.9}, 1.0),
    "scale_x1.1": ({"gallbladder_scale": 1.1}, 1.0),
    "poisson_0.3": ({"gallbladder_poisson_ratio": 0.3}, 1.0),
    "poisson_0.45": ({"gallbladder_poisson_ratio": 0.45}, 1.0),
}

# Env settings of the GLT training runs (outputs/2026-10-31_train_B_*/.hydra/config.yaml)
ENV_KWARGS = dict(
    time_step=0.01,
    frame_skip=10,
    settle_steps=50,
    observation_type=ObservationType.STATE,
    action_type=ActionType.POSITION,
    render_mode=RenderMode.HEADLESS,
    randomize_gallbladder_tracking_points=False,
    randomize_point_of_interest=False,
    cauter_has_to_activate_in_target=False,
)


def replay(young_modulus, scene_kwargs, motion_scale, actions, seed):
    env = GraspLiftTouchEnv(create_scene_kwargs={"gallbladder_young_modulus": young_modulus, **scene_kwargs}, **ENV_KWARGS)
    env.reset(seed=seed)
    tracking = [env.gallbladder_surface_mechanical_object.position.array()[env.gallbladder_tracking_indices].copy()]
    rest_tracking = env.gallbladder_surface_mechanical_object.rest_position.array()[env.gallbladder_tracking_indices].copy()
    phases, p99, max_speed = [env.active_phase.value], [0.0], 0.0
    terminated = truncated = False
    for action in actions:
        action = action.copy()
        if motion_scale != 1.0:
            state = env.gripper.articulated_state[:4]
            action[:4] = state + motion_scale * (action[:4] - state)
        action = np.clip(action, env.action_space.low[:-1], env.action_space.high[:-1])
        _, _, terminated, truncated, info = env.step(action)
        tracking.append(env.gallbladder_surface_mechanical_object.position.array()[env.gallbladder_tracking_indices].copy())
        phases.append(env.active_phase.value)
        p99.append(info["gallbladder_p99_strain"])
        max_speed = max(max_speed, float(np.max(np.linalg.norm(env.gallbladder.get_tissue_velocities(), axis=1))))
        if terminated or truncated or not np.all(np.isfinite(tracking[-1])):
            break
    env.close()
    return np.array(tracking), rest_tracking, np.array(phases), np.array(p99), max_speed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollout", required=True, help="rollout directory with action.npz and metadata.json (scripts/collect_rollouts.py)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--young-modulus", type=float, default=1500.0, help="E of all settings")
    parser.add_argument("--reference-young-moduli", type=float, nargs="*", default=[375.0, 750.0, 3000.0, 6000.0], help="extra default-scene runs at these E, to compare effect sizes")
    parser.add_argument("--settings", nargs="*", default=list(SETTINGS), help="subset of SETTINGS")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rollout = Path(args.rollout)
    metadata = json.loads((rollout / "metadata.json").read_text())
    actions = np.load(rollout / "action.npz")["arr_0"]
    # The workspace resets env episode i with SeedSequence(workspace_seed).spawn(n)[i]
    seed = np.random.SeedSequence(int(metadata["workspace_seed"])).spawn(int(metadata["trajectory_index"]) + 1)[-1]

    runs = [(name, args.young_modulus, *SETTINGS[name]) for name in args.settings]
    runs += [(f"default_E{e:g}", e, {}, 1.0) for e in args.reference_young_moduli]

    rows, trajectories = [], {}
    for name, young_modulus, scene_kwargs, motion_scale in runs:
        start = time.time()
        tracking, rest_tracking, phases, p99, max_speed = replay(young_modulus, scene_kwargs, motion_scale, actions, seed)
        trajectories[name] = tracking
        rows.append(
            {
                "setting": name,
                "young_modulus": young_modulus,
                "steps": len(tracking) - 1,
                "finite": bool(np.all(np.isfinite(tracking))),
                "max_phase": int(phases.max()),
                "first_lift_step": int(np.argmax(phases >= 1)) if (phases >= 1).any() else -1,
                "first_touch_step": int(np.argmax(phases >= 2)) if (phases >= 2).any() else -1,
                "peak_p99_strain": float(p99.max()),
                "max_node_speed": max_speed,
                # Sag during settling: tracking points after reset vs their rest positions
                "settle_sag": float(np.linalg.norm(tracking[0] - rest_tracking, axis=1).mean()),
                # Motion of the tracking points during the episode, relative to the reset state
                "mean_tracking_motion": float(np.linalg.norm(tracking - tracking[:1], axis=2).mean()),
                "seconds": round(time.time() - start, 1),
            }
        )
        print(rows[-1], flush=True)
        np.savez(out_dir / "tracking_points.npz", **trajectories)

    # Mean distance of every run's tracking points from the default run (common steps only)
    base = trajectories.get("default")
    for row in rows:
        if base is None:
            break
        other = trajectories[row["setting"]]
        steps = min(len(base), len(other))
        row["diff_vs_default_at_reset"] = float(np.linalg.norm(other[0] - base[0], axis=1).mean())
        row["diff_vs_default_mean"] = float(np.linalg.norm(other[:steps] - base[:steps], axis=2).mean())
    pd.DataFrame(rows).to_csv(out_dir / "replay.csv", index=False)
    (out_dir / "replay_source.json").write_text(json.dumps({"rollout": str(rollout), "young_modulus_of_rollout": metadata.get("young_modulus"), "settings_young_modulus": args.young_modulus}, indent=2))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
