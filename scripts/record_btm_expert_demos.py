"""Scripted expert demonstrations for bimanual_tissue_manipulation, for scenes where the human demos do not apply.

The human demos (data/bimanual_tissue_manipulation_{train,val}) were recorded on the default spring tissue with an
Xbox controller (sofa_env human_control.py). This script records demos in any scene variant (e.g. the FEM membrane
with tissue mass 50) with a closed-loop controller, using the target positions of an existing demo directory, and
writes the same per-step arrays as the human demos, so the training configs work unchanged.

Controller (per step, 0.1 s):
    - J: 4x4 Jacobian of the two marker positions (x, y) with respect to the gripper states (pan, depth of left and
      right gripper), estimated once by finite differences from the reset state (--probe), against an unmoved run so
      the tissue's own settling motion is removed. Optionally updated online (Broyden, --broyden).
    - Step: damped least squares du = J^T (J J^T + lambda I)^-1 (target - marker), times --gain, scaled down so no
      DoF moves more than --max-step per step (2.5 = the env's maximum state velocity of 25/s; the human demos move up
      to about that; DoFs pinned at a state limit are dropped from J), then low-pass filtered with --smoothing so the motion is gentle. The marker positions it acts on
      can be smoothed too (--marker-filter): a heavy tissue swings after the grippers move.
    - The episode ends when the env reports success (both markers inside their targets) or at --max-steps. Demos
      that do not succeed are not written (the human demos all end in success); they are listed in summary.csv.

Recorded arrays (one row per step, from the reset state to the last step; float64 like the human demos):
    {left,right}_pd_state (pan, depth), {left,right}_pd_velocity, {left,right}_pd_state_action (the next state; last
    row repeated), {left,right}_pd_velocity_action, {left,right}_pose, marker_positions, marker_positions_in_image,
    target_positions, target_positions_in_image, time; plus metadata.json. No rgb (the state-based configs do not
    use it).

Example (FEM membrane, E 38, mass 50; the 150 train demos the configs use; add --action-noise 0.5 for DART demos,
which the BTM FEM baseline needs, see change_logs/2026-11-07_btm_fem_baseline.md):
    python scripts/record_btm_expert_demos.py --source-dir data/bimanual_tissue_manipulation_train \
        --out-dir data/bimanual_tissue_manipulation_fem_train --num 150 \
        --scene-kwargs '{"tissue_mass": 50, "tissue_material": "fem", "tissue_young_modulus": 38, "tissue_poisson_ratio": 0.45}'
"""

import argparse
import json

from pathlib import Path

import numpy as np
import pandas as pd

from sofa_env.scenes.bimanual_tissue_manipulation.bimanual_tissue_manipulation_env import ActionType, BimanualTissueManipulationEnv, ObservationType, RenderMode


def make_env(scene_kwargs, max_steps):
    return BimanualTissueManipulationEnv(
        render_mode=RenderMode.HEADLESS,
        observation_type=ObservationType.STATE,
        action_type=ActionType.POSITION,
        create_scene_kwargs=dict(scene_kwargs),
        image_shape=(200, 200),
        time_step=0.01,
        frame_skip=10,
        settle_steps=50,
        marker_radius=3.0,
        target_radius=3.0,
        randomize_marker=False,
        randomize_target=True,
    )


def gripper_state(env):
    """pan and depth of the left and right gripper, the action layout of ActionType.POSITION"""
    return np.concatenate([env.left_gripper.get_state()[[0, 3]], env.right_gripper.get_state()[[0, 3]]]).astype(np.float64)


def markers(env):
    return env.tissue.get_marker_positions()[:, :2].ravel().astype(np.float64)


def estimate_jacobian(scene_kwargs, probe, steps=8):
    """Finite differences from the reset state: move one DoF by `probe` over 2 steps, hold, compare with no motion."""

    def run(du):
        env = make_env(scene_kwargs, None)
        env.reset(seed=0)
        start = gripper_state(env)
        for t in range(steps):
            env.step((start + du * min(1.0, (t + 1) / 2)).astype(np.float32))
        result = markers(env)
        env.close()
        return result

    base = run(np.zeros(4))
    columns = []
    for dof in range(4):
        du = np.zeros(4)
        du[dof] = probe
        columns.append((run(du) - base) / probe)
    return np.stack(columns, axis=1)


def record(env, target_positions, jacobian, args, rng=None):
    env.reset(options={"target_positions": target_positions})
    rng = rng if rng is not None else np.random.default_rng(0)
    commands = []
    J = jacobian.copy()
    rows = {key: [] for key in ["left_pd_state", "right_pd_state", "left_pose", "right_pose", "marker_positions", "marker_positions_in_image", "target_positions", "target_positions_in_image"]}

    def log():
        state = gripper_state(env)
        rows["left_pd_state"].append(state[:2])
        rows["right_pd_state"].append(state[2:])
        rows["left_pose"].append(env.left_gripper.get_pose().astype(np.float64))
        rows["right_pose"].append(env.right_gripper.get_pose().astype(np.float64))
        rows["marker_positions"].append(markers(env))
        rows["marker_positions_in_image"].append(env.get_marker_positions_in_image().ravel().astype(np.float64))
        rows["target_positions"].append(env.target_positions[:, :2].ravel().astype(np.float64))
        rows["target_positions_in_image"].append(env.get_target_positions_in_image().ravel().astype(np.float64))

    log()
    low, high = env.left_gripper.state_limits["low"][[0, 3]], env.left_gripper.state_limits["high"][[0, 3]]
    low, high = np.tile(low, 2), np.tile(high, 2)
    previous_step = np.zeros(4)
    filtered = markers(env)
    successful, peak_p99 = False, 0.0
    for _ in range(args.max_steps):
        state, marker = gripper_state(env), markers(env)
        # The heavy tissue swings after the grippers move; acting on the raw marker position chases the swing
        filtered = args.marker_filter * filtered + (1 - args.marker_filter) * marker
        error = env.target_positions[:, :2].ravel() - filtered
        step = args.gain * J.T @ np.linalg.solve(J @ J.T + args.damping * np.eye(4), error)
        # DoFs at a state limit that the step pushes further out are dropped, so the others take over
        pinned = ((state <= low + 1e-3) & (step < 0)) | ((state >= high - 1e-3) & (step > 0))
        if pinned.any() and not pinned.all():
            free = J * ~pinned
            step = args.gain * free.T @ np.linalg.solve(free @ free.T + args.damping * np.eye(4), error)
        if np.abs(step).max() > args.max_step:
            step *= args.max_step / np.abs(step).max()
        step = args.smoothing * previous_step + (1 - args.smoothing) * step
        command = np.clip(state + step, low, high)
        commands.append(command)
        # DART: execute a perturbed command, label the clean one, so the demos show corrections and the next action
        # cannot be read off the past motion alone
        executed = np.clip(command + args.action_noise * rng.standard_normal(4), low, high) if args.action_noise > 0 else command
        _, _, terminated, _, info = env.step(executed.astype(np.float32))
        peak_p99 = max(peak_p99, float(info["tissue_p99_strain"]))
        moved = gripper_state(env) - state
        if args.broyden and np.linalg.norm(moved) > 0.2:
            J += np.outer(markers(env) - marker - J @ moved, moved) / (moved @ moved)
        previous_step = moved
        log()
        if terminated or not np.isfinite(peak_p99):
            successful = bool(terminated) and info.get("successful_task", terminated)
            break
    trajectory = {key: np.array(value) for key, value in rows.items()}
    trajectory["commands"] = np.array(commands)
    return trajectory, bool(successful), peak_p99


def write(trajectory, out_dir: Path, metadata, dt):
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(trajectory["left_pd_state"])
    trajectory["time"] = np.arange(n) * dt
    commands = trajectory.pop("commands")
    for index, side in enumerate(["left", "right"]):
        state = trajectory[f"{side}_pd_state"]
        velocity = np.vstack([np.zeros((1, 2)), np.diff(state, axis=0) / dt])
        trajectory[f"{side}_pd_velocity"] = velocity
        # action label: the expert's clean command (= the next state when there is no action noise); last row repeated
        command = commands[:, 2 * index : 2 * index + 2]
        trajectory[f"{side}_pd_state_action"] = np.vstack([command, command[-1:]])
        action_velocity = np.vstack([command, command[-1:]]) - state
        trajectory[f"{side}_pd_velocity_action"] = action_velocity / dt
    for key, value in trajectory.items():
        np.savez_compressed(out_dir / f"{key}.npz", value)
    (out_dir / "metadata.json").write_text(json.dumps(metadata))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", required=True, help="demo directory whose target positions are used")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num", type=int, default=-1, help="number of successful demos to write (-1: one attempt per source demo)")
    parser.add_argument("--scene-kwargs", default="{}", help="JSON, create_scene_kwargs of the env")
    parser.add_argument("--gain", type=float, default=0.3)
    parser.add_argument("--damping", type=float, default=0.1)
    parser.add_argument("--max-step", type=float, default=1.0)
    parser.add_argument("--smoothing", type=float, default=0.5)
    parser.add_argument("--probe", type=float, default=5.0)
    parser.add_argument("--probe-steps", type=int, default=8, help="steps of the finite-difference probe; soft tissue responds slowly and needs more (e.g. 30)")
    parser.add_argument("--marker-filter", type=float, default=0.8, help="exponential smoothing of the marker positions the controller acts on (0: none)")
    parser.add_argument("--broyden", action="store_true")
    parser.add_argument("--action-noise", type=float, default=0.0, help="DART: std of Gaussian noise added to the executed command per DoF and step; the clean command is the label")
    parser.add_argument("--max-steps", type=int, default=150)
    args = parser.parse_args()

    scene_kwargs = json.loads(args.scene_kwargs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jacobian = estimate_jacobian(scene_kwargs, args.probe, args.probe_steps)
    print("Jacobian (rows: marker x, y, x, y; columns: left pan, left depth, right pan, right depth):")
    print(np.round(jacobian, 3), flush=True)
    np.save(out_dir / "jacobian.npy", jacobian)

    sources = sorted(path for path in Path(args.source_dir).iterdir() if path.is_dir())
    env = make_env(scene_kwargs, args.max_steps)
    metadata = {"frame_skip": 10, "time_step": 0.01, "observation_type": "STATE", "scene_kwargs": scene_kwargs, "expert": {k: v for k, v in vars(args).items() if k not in ("source_dir", "out_dir")}, "source_dir": args.source_dir}
    summary, written = [], 0
    for source in sources:
        if args.num > 0 and written >= args.num:
            break
        target_positions = np.load(source / "target_positions.npz")["arr_0"][0]
        trajectory, successful, peak_p99 = record(env, target_positions, jacobian, args, np.random.default_rng(len(summary)))
        final_distance = np.linalg.norm((trajectory["marker_positions"][-1] - trajectory["target_positions"][-1]).reshape(2, 2), axis=1)
        summary.append({"source": source.name, "successful": successful, "steps": len(trajectory["left_pd_state"]) - 1, "final_distance_max": final_distance.max(), "peak_p99_strain": peak_p99})
        if successful:
            write(trajectory, out_dir / f"trajectory_{written:03d}", {**metadata, "source_trajectory": source.name}, 0.1)
            written += 1
        print(summary[-1], flush=True)
        pd.DataFrame(summary).to_csv(out_dir / "summary.csv", index=False)
    env.close()
    frame = pd.DataFrame(summary)
    print(f"written {written}, attempted {len(frame)}, success {frame.successful.mean():.3f}, median steps {frame[frame.successful].steps.median()}, median peak p99 strain {frame.peak_p99_strain.median():.3f}")


if __name__ == "__main__":
    main()
