"""Iterative learning control (ILC) expert for bimanual_tissue_manipulation on soft FEM tissue.

The closed-loop experts in record_btm_expert_demos.py react online and, at soft E, chase the tissue's sag and swing
(dead time about 5 steps, overshoot about 2x, period 60-80 steps; change_logs/2026-11-13_btm_expert_mpc.md). The
simulator is deterministic, so per target we can instead repeat the episode and correct the whole gripper motion
from the previous trial's marker error:

    trial 0: the DMC expert, run for all --max-steps steps (the env's success flag does not stop it)
    trial k+1: moves_{k+1} = moves_k + beta * delta, where delta minimizes
               sum_i w_i |e_i - (G delta)_i|^2 + lam |delta|^2 + mu |D delta|^2
        e_i = target - marker_i (step i of trial k), G = the lifted step-response model (marker change at step i
        from a move at step j < i is S[i - j], the step responses DMC uses), w_i = min(1, i / --weight-ramp)
        (the error counts more once the tissue had time to move), D = first differences (smooth motion).
    A trial is accepted when the markers reach their targets (the env's success flag) with peak p99 strain up to
    that step <= --strain-cap; the demo is the trial cut at its first success. After a trial that succeeds above
    the cap, lam is multiplied by --unsafe-lam-factor (smaller, gentler corrections).

The linear model is only a correction map; each trial measures the real error, so model error slows convergence
instead of biasing the result. Noise-free (the pilot); --action-noise adds DART noise to every trial.

Outputs in --out-dir: attempts.csv (every trial), summary.csv (one row per target; as build_btm_conditioned_dataset.py
reads it: successful = accepted), trajectory_NNN/ demos (same arrays as record_btm_expert_demos.py), plans.npz
(the accepted / last move sequence per target).

Example (pilot: the 89 val targets, E 3.8, step responses from the v2 expert run):
    python scripts/ilc_btm_expert.py --source-dir data/bimanual_tissue_manipulation_fem_val --out-dir outputs/ilc_E3.8 \
        --step-responses data/bimanual_tissue_manipulation_fem_expert_soft_E_v2/E3.8/step_responses.npz \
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
from record_btm_expert_demos import DMC, estimate_step_responses, gripper_state, make_env, markers, write  # noqa: E402


def lifted_model(responses, steps):
    """G (4 steps, 4 steps): marker (x, y, x, y) at steps 1..steps from the moves at steps 0..steps-1."""
    last = len(responses) - 1
    G = np.zeros((4 * steps, 4 * steps))
    for i in range(1, steps + 1):
        for j in range(i):
            G[4 * (i - 1) : 4 * i, 4 * j : 4 * j + 4] = responses[min(i - j, last)]
    return G


def run_trial(env, target_positions, steps, low, high, max_step, rng, noise, plan=None, dmc=None):
    """One full-length episode. plan: (steps, 4) moves (commands = start + cumsum, clipped); else the DMC expert.
    Returns the logged rows (steps + 1 entries), the clean commands, the executed moves, the per-step p99 strain and
    the per-step success flag."""
    env.reset(options={"target_positions": target_positions})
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
    target = env.target_positions[:, :2].ravel()
    start = gripper_state(env)
    planned = np.clip(start + np.cumsum(plan, axis=0), low, high) if plan is not None else None
    commands, moves, p99, success = [], [], [], []
    for t in range(steps):
        state = gripper_state(env)
        if planned is not None:
            command = planned[t]
        else:
            step = dmc.step(t, markers(env), target, moves)
            if np.abs(step).max() > max_step:
                step *= max_step / np.abs(step).max()
            command = np.clip(state + step, low, high)
        executed = np.clip(command + noise * rng.standard_normal(4), low, high) if noise > 0 else command
        _, _, terminated, _, info = env.step(executed.astype(np.float32))
        commands.append(command)
        moves.append(gripper_state(env) - state)
        p99.append(float(info["tissue_p99_strain"]))
        success.append(bool(terminated) and bool(info.get("successful_task", terminated)))
        log()
        if not np.isfinite(p99[-1]):
            break
    return rows, np.array(commands), np.array(moves), np.array(p99), np.array(success)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", required=True, help="directory of trajectory dirs whose target_positions.npz are used")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--scene-kwargs", default="{}")
    parser.add_argument("--step-responses", default=None, help="step_responses.npz of record_btm_expert_demos.py for this scene (else identified here)")
    parser.add_argument("--probe", type=float, default=5.0)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--max-step", type=float, default=1.0, help="largest move per DoF and step")
    parser.add_argument("--trials", type=int, default=10, help="ILC trials after the DMC trial")
    parser.add_argument("--update", default="offset", choices=["offset", "lifted"], help="offset: 4 late command offsets, Newton on a measured sensitivity (default); lifted: full-trajectory update on the reset-state step-response model (diverges at E 3.8, kept for reference)")
    parser.add_argument("--window", type=int, default=20, help="offset: the last N steps whose mean marker position is driven to the target")
    parser.add_argument("--ramp", default="40,100", help="offset: the offsets ramp in (smoothstep) between these steps")
    parser.add_argument("--offset-probe", type=float, default=3.0)
    parser.add_argument("--offset-max-step", type=float, default=10.0)
    parser.add_argument("--offset-ridge", type=float, default=0.05)
    parser.add_argument("--offset-beta", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.5, help="lifted: learning rate of the update")
    parser.add_argument("--lam", type=float, default=1.0, help="weight of the update size")
    parser.add_argument("--mu", type=float, default=10.0, help="weight of the update's step-to-step change")
    parser.add_argument("--weight-ramp", type=float, default=60.0, help="error weight min(1, step / this)")
    parser.add_argument("--unsafe-lam-factor", type=float, default=4.0)
    parser.add_argument("--strain-cap", type=float, default=4.555)
    parser.add_argument("--action-noise", type=float, default=0.0)
    parser.add_argument("--dmc-horizon", type=int, default=60)
    parser.add_argument("--dmc-moves", type=int, default=10)
    parser.add_argument("--dmc-lambda", type=float, default=10.0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=-1, help="only the first N targets of this shard")
    args = parser.parse_args()

    scene_kwargs = json.loads(args.scene_kwargs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.step_responses:
        data = np.load(args.step_responses)
        free, responses = data["free"], data["responses"]
    else:
        free, responses = estimate_step_responses(scene_kwargs, args.probe, args.max_steps)
        np.savez(out_dir / "step_responses.npz", free=free, responses=responses)
    dmc = DMC(free, responses, args.dmc_horizon, args.dmc_moves, args.dmc_lambda)
    T = args.max_steps
    G = lifted_model(responses, T)
    w = np.repeat(np.minimum(1.0, np.arange(1, T + 1) / args.weight_ramp), 4)
    D = (np.eye(T) - np.eye(T, k=-1))
    DtD = np.kron(D.T @ D, np.eye(4))
    GtW = G.T * w
    GtWG = GtW @ G
    r0, r1 = (int(v) for v in args.ramp.split(","))
    x = np.clip((np.arange(T + 1) - r0) / max(1, r1 - r0), 0, 1)
    ramp_steps = np.diff(x * x * (3 - 2 * x))  # per-step increments of a smoothstep from 0 to 1

    sources = sorted(path for path in Path(args.source_dir).iterdir() if (path / "target_positions.npz").exists())
    sources = sources[args.shard :: args.num_shards]
    if args.limit > 0:
        sources = sources[: args.limit]
    env = make_env(scene_kwargs, T)
    env.reset(seed=0)
    low, high = env.left_gripper.state_limits["low"][[0, 3]], env.left_gripper.state_limits["high"][[0, 3]]
    low, high = np.tile(low, 2), np.tile(high, 2)
    metadata = {"frame_skip": 10, "time_step": 0.01, "observation_type": "STATE", "scene_kwargs": scene_kwargs, "expert": {"controller": "ilc", **{k: v for k, v in vars(args).items() if k not in ("source_dir", "out_dir")}}, "source_dir": args.source_dir}
    attempts, summary, plans = [], [], {}
    for index, source in enumerate(sources):
        target_positions = np.load(source / "target_positions.npz")["arr_0"][0]
        lam, plan, accepted = args.lam, None, False
        started = time.time()
        rng = np.random.default_rng(index)
        trial = -1

        def attempt(plan, kind):
            nonlocal trial
            trial += 1
            rows, commands, moves, p99, success = run_trial(env, target_positions, T, low, high, args.max_step, rng if args.action_noise <= 0 else np.random.default_rng(index), args.action_noise, plan, dmc)
            marker = np.array(rows["marker_positions"])
            target = np.array(rows["target_positions"])[0]
            distance = np.linalg.norm((marker - target).reshape(len(marker), 2, 2), axis=2).max(axis=1)
            first = int(np.argmax(success)) if success.any() else -1
            peak = float(p99[: first + 1].max()) if first >= 0 else float(np.nanmax(p99))
            ok = first >= 0 and peak <= args.strain_cap
            attempts.append({"source": source.name, "trial": trial, "controller": kind, "successful": first >= 0, "accepted": ok, "steps": first + 1 if first >= 0 else len(p99), "final_distance_max": float(distance[-1]), "min_distance_max": float(distance.min()), "peak_p99_strain": peak, "lam": lam})
            print(attempts[-1], flush=True)
            late = marker[-args.window :].mean(axis=0) if len(p99) == T else None
            return dict(rows=rows, commands=commands, moves=moves, first=first, ok=ok, late=late, target=target, safe_success=ok)

        result = attempt(None, "dmc")
        if not result["ok"] and args.update == "lifted":
            while not result["ok"] and trial < args.trials and len(result["moves"]) == T:
                marker = np.array(result["rows"]["marker_positions"])
                error = (result["target"][None] - marker[1:]).ravel()
                delta = np.linalg.solve(GtWG + lam * np.eye(4 * T) + args.mu * DtD, GtW @ error).reshape(T, 4)
                result = attempt(np.clip(result["moves"] + args.beta * delta, -args.max_step, args.max_step), "ilc")
        elif not result["ok"] and result["late"] is not None:
            # Offsets p (4, one per DoF) added to the DMC commands with the smooth profile; the late marker mean
            # f(p) is driven to the target by Newton steps on a 4x4 sensitivity measured by finite differences
            base = result["moves"]
            plan_of = lambda p: np.clip(base + ramp_steps[:, None] * p[None], -args.max_step, args.max_step)
            p, f0 = np.zeros(4), result["late"]
            J = np.zeros((4, 4))
            for dof in range(4):
                if result["ok"]:
                    break
                probe = np.zeros(4)
                probe[dof] = args.offset_probe
                result = attempt(plan_of(probe), "ilc_probe")
                if result["late"] is None:
                    break
                J[:, dof] = (result["late"] - f0) / args.offset_probe
            f = f0
            while not result["ok"] and trial < args.trials and result["late"] is not None:
                step = np.linalg.solve(J.T @ J + args.offset_ridge * np.eye(4), J.T @ (result["target"] - f))
                if np.abs(step).max() > args.offset_max_step:
                    step *= args.offset_max_step / np.abs(step).max()
                result = attempt(plan_of(p + args.offset_beta * step), "ilc")
                if result["late"] is None:
                    break
                moved = args.offset_beta * step
                J += np.outer(result["late"] - f - J @ moved, moved) / (moved @ moved + 1e-9)
                p, f = p + moved, result["late"]
        accepted, rows, commands, moves, first = result["ok"], result["rows"], result["commands"], result["moves"], result["first"]
        plans[source.name] = moves[: (first + 1) if accepted else len(moves)]
        summary.append({**attempts[-1], "successful": accepted, "attempts": trial + 1, "seconds": round(time.time() - started, 1)})
        if accepted:
            demo = {key: np.array(value[: first + 2]) for key, value in rows.items()}
            demo["commands"] = commands[: first + 1]
            write(demo, out_dir / f"trajectory_{source.name}", {**metadata, "source_trajectory": source.name, "controller": attempts[-1]["controller"], "ilc_trial": trial}, 0.1)
        pd.DataFrame(summary).to_csv(out_dir / "summary.csv", index=False)
        pd.DataFrame(attempts).to_csv(out_dir / "attempts.csv", index=False)
        np.savez(out_dir / "plans.npz", **plans)
    env.close()
    frame = pd.DataFrame(summary)
    print(f"targets {len(frame)}, accepted {frame.successful.mean():.3f}, by DMC (trial 0) {(frame.successful & (frame.attempts == 1)).mean():.3f}, median trials {frame.attempts.median()}")
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()
