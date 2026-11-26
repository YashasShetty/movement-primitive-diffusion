"""Static feasibility ceiling for bimanual_tissue_manipulation targets (change_logs/2026-11-18_btm_static_ceiling.md).

Question: can a target be held at all, and at what strain, with no time limit? Per target, in one long episode (no
episode limit), quasi-static Newton on the settled map gripper command -> marker positions:
    - move the grippers slowly (linear ramp, at most --ramp-speed per DoF and step) to the command u, hold until the
      sheet settles (--first-hold after the first move, --hold after later, smaller moves), and take the mean marker
      position and mean p99 strain over the last --average steps (about one swing period) as the settled values;
    - Newton step du = (J^T J + ridge)^-1 J^T (aim - settled markers), at most --max-du per DoF, clipped to the
      gripper state limits; J starts from the scene's probe Jacobian (record_btm_expert_demos.py jacobian.npy) and is
      updated by Broyden after every move.
    - phase 1 aims at the target centres (--phase1-iters); once both settled markers are within --radius (the env's
      target radius 3) of their targets, phase 2 (--phase2-iters) aims --shift units from each centre toward that
      marker's settled position before any motion (less stretch), and keeps the lowest settled strain with both
      markers inside the radius.
A target is "holdable" if a settled state has both markers within the radius, and "holdable under the cap" if one such
state has settled (mean) p99 strain <= --strain-cap. This is an upper bound for an episode: it ignores the 150-step
limit and the swing. Outputs per target to --out-dir/summary.csv and every settle to iterations.csv.

Example:
    python scripts/btm_static_ceiling.py --source-dir data/bimanual_tissue_manipulation_fem_val --out-dir outputs/ceiling_E3.8 \
        --jacobian data/bimanual_tissue_manipulation_fem_expert_soft_E_v2/E3.8/jacobian.npy \
        --scene-kwargs '{"tissue_mass": 50, "tissue_material": "fem", "tissue_young_modulus": 3.8, "tissue_poisson_ratio": 0.45}'
"""

import argparse
import json
import sys
import time

from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_btm_expert_demos import gripper_state, make_env, markers  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--scene-kwargs", default="{}")
    parser.add_argument("--jacobian", required=True)
    parser.add_argument("--ramp-speed", type=float, default=0.5)
    parser.add_argument("--first-hold", type=int, default=200)
    parser.add_argument("--hold", type=int, default=120)
    parser.add_argument("--average", type=int, default=60)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--max-du", type=float, default=30.0)
    parser.add_argument("--phase1-iters", type=int, default=10)
    parser.add_argument("--phase2-iters", type=int, default=4)
    parser.add_argument("--radius", type=float, default=3.0)
    parser.add_argument("--shift", type=float, default=2.0)
    parser.add_argument("--strain-cap", type=float, default=4.555)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=-1)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    J0 = np.load(args.jacobian)
    env = make_env(json.loads(args.scene_kwargs), None)
    env.reset(seed=0)
    low, high = env.left_gripper.state_limits["low"][[0, 3]], env.left_gripper.state_limits["high"][[0, 3]]
    low, high = np.tile(low, 2), np.tile(high, 2)
    sources = sorted(path for path in Path(args.source_dir).iterdir() if (path / "target_positions.npz").exists())
    sources = sources[args.shard :: args.num_shards]
    if args.limit > 0:
        sources = sources[: args.limit]

    iterations, summary = [], []
    for source in sources:
        started = time.time()
        env.reset(options={"target_positions": np.load(source / "target_positions.npz")["arr_0"][0]})
        target = env.target_positions[:, :2].ravel().astype(np.float64)
        u = gripper_state(env)
        steps = 0
        peak_transient = 0.0

        def move_and_settle(command, hold):
            nonlocal u, steps, peak_transient
            command = np.clip(command, low, high)
            n = max(1, int(np.ceil(np.abs(command - u).max() / args.ramp_speed)))
            marker_log, strain_log = [], []
            for t in range(n + hold):
                setpoint = u + (command - u) * min(1.0, (t + 1) / n)
                _, _, _, _, info = env.step(setpoint.astype(np.float32))
                marker_log.append(markers(env))
                strain_log.append(float(info["tissue_p99_strain"]))
            steps += n + hold
            peak_transient = max(peak_transient, max(strain_log))
            u = gripper_state(env)
            settled = np.mean(marker_log[-args.average :], axis=0)
            return settled, float(np.mean(strain_log[-args.average :])), float(np.max(np.abs(np.ptp(marker_log[-args.average :], axis=0))))

        # settled state before any motion (the sheet sags at soft E)
        rest, rest_strain, _ = move_and_settle(u, args.first_hold)
        settled, J = rest, J0.copy()
        best_strain, best_iter, first_inside, iteration = np.inf, -1, -1, 0
        aim = target.copy()
        phase = 1
        while True:
            if phase == 1 and iteration >= args.phase1_iters:
                break
            if phase == 2 and iteration >= first_inside + args.phase2_iters:
                break
            du = np.linalg.solve(J.T @ J + args.ridge * np.eye(4), J.T @ (aim - settled))
            if np.abs(du).max() > args.max_du:
                du *= args.max_du / np.abs(du).max()
            u_before = u.copy()
            new, strain, swing = move_and_settle(u + du, args.first_hold if iteration == 0 else args.hold)
            moved = u - u_before
            if moved @ moved > 1e-6:
                J += np.outer(new - settled - J @ moved, moved) / (moved @ moved)
            settled = new
            iteration += 1
            distance = np.linalg.norm((settled - target).reshape(2, 2), axis=1)
            inside = bool(distance.max() <= args.radius)
            at_limit = bool(((u <= low + 1e-3) | (u >= high - 1e-3)).any())
            iterations.append({"source": source.name, "iteration": iteration, "phase": phase, "distance_max": float(distance.max()), "inside": inside, "settled_p99_strain": strain, "swing": swing, "at_limit": at_limit, "u": np.round(u, 2).tolist(), "steps": steps})
            print(iterations[-1], flush=True)
            if inside and strain < best_strain:
                best_strain, best_iter = strain, iteration
            if phase == 1 and inside:
                phase, first_inside = 2, iteration
                # aim inside the target circle, toward the marker's unloaded (settled, unmoved) position
                direction = (rest - target).reshape(2, 2)
                direction /= np.linalg.norm(direction, axis=1, keepdims=True) + 1e-9
                aim = target + args.shift * direction.ravel()
        final = [it for it in iterations if it["source"] == source.name]
        summary.append({
            "source": source.name,
            "holdable": bool(np.isfinite(best_strain)),
            "holdable_under_cap": bool(best_strain <= args.strain_cap),
            "min_settled_p99_inside": best_strain if np.isfinite(best_strain) else np.nan,
            "best_iteration": best_iter,
            "first_inside": first_inside,
            "closest_distance_max": min(it["distance_max"] for it in final),
            "closest_settled_p99": min(final, key=lambda it: it["distance_max"])["settled_p99_strain"],
            "any_at_limit": any(it["at_limit"] for it in final),
            "rest_p99_strain": rest_strain,
            "peak_transient_p99": peak_transient,
            "steps": steps,
            "seconds": round(time.time() - started, 1),
        })
        print(summary[-1], flush=True)
        pd.DataFrame(summary).to_csv(out_dir / "summary.csv", index=False)
        pd.DataFrame(iterations).to_csv(out_dir / "iterations.csv", index=False)
    env.close()
    frame = pd.DataFrame(summary)
    print(f"targets {len(frame)}, holdable {frame.holdable.mean():.3f}, holdable under the cap {frame.holdable_under_cap.mean():.3f}")
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
