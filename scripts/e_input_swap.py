"""Test 1 (stiffness-conditioned vs stiffness-aware): same state, different E input.

Takes recorded GLT episodes of a policy that observes log E (version B), and at fixed moments feeds the policy the
identical observation history while swapping only the E input over a grid. The diffusion sampler gets the same random
numbers for every E input (torch seed set before each call, same batch layout), so any change in the predicted action
chunk is caused by the E input alone. Repeated over several noise seeds to compare the E effect with sampling spread.

Moments are snapped back to the policy's decision steps (multiples of t_act), so every input is a state the policy
actually acted on. At the recorded true E the prediction is compared with the recorded action chunk as a check that the
inputs are rebuilt as the env builds them (compat_layer.update_observation_buffer / get_observation_dict).

Outputs in --out-dir: chunks.npz (all predicted chunks, raw units), endpoints.csv (one row per episode, moment,
E input and noise seed), sensitivity.csv, check.csv, and plots.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from movement_primitive_diffusion.datasets.scalers import denormalize, normalize  # noqa: E402
from movement_primitive_diffusion.utils.setup_helper import setup_train  # noqa: E402

OmegaConf.register_new_resolver("eval", eval, replace=True)

ACTION_NAMES = ["gripper_tilt", "gripper_pan", "gripper_spin", "gripper_depth", "gripper_jaw", "cauter_tilt", "cauter_pan", "cauter_spin", "cauter_depth"]
MOMENTS = ["reset", "mid_grasp", "first_lift", "mid_lift", "first_touch", "touch_plus_24"]


def moment_steps(phase: np.ndarray, t_act: int, num_states: int) -> dict:
    """Decision step (multiple of t_act) at or before each moment; None if the episode never gets there."""
    first = {}
    for name, value in [("lift", 1), ("touch", 2)]:
        reached = np.flatnonzero(phase >= value)
        first[name] = int(reached[0]) if len(reached) else None
    raw = {"reset": 0}
    if first["lift"] is not None:
        raw["mid_grasp"] = first["lift"] // 2
        raw["first_lift"] = first["lift"]
    if first["lift"] is not None and first["touch"] is not None:
        raw["mid_lift"] = (first["lift"] + first["touch"]) // 2
        raw["first_touch"] = first["touch"]
        raw["touch_plus_24"] = first["touch"] + 24
    steps = {}
    for name in MOMENTS:
        if name in raw and raw[name] < num_states:
            steps[name] = (raw[name] // t_act) * t_act
    return steps


def build_observation(rollout: dict, step: int, t_obs: int, scalers: dict, dt: float) -> dict:
    """Observation history of t_obs steps ending at step, unnormalized log E excluded (added per E input)."""
    index = [max(step - t_obs + 1 + i, 0) for i in range(t_obs)]
    obs = {}
    for prefix, key in [("gripper_tpsda", "gripper_tpsda_state"), ("cauter_tpsd", "cauter_tpsd_state")]:
        position = normalize(rollout[key].astype(np.float32), scalers[key], True)
        velocity = np.zeros_like(position)
        velocity[1:] = (position[1:] - position[:-1]) / dt
        obs[f"{prefix}_state"] = position[index]
        obs[f"{prefix}_state_action"] = position[index]
        obs[f"{prefix}_velocity"] = velocity[index]
        obs[f"{prefix}_velocity_action"] = velocity[index]
    obs["gallbladder_state_normalized"] = rollout["gallbladder_state_normalized"][index].astype(np.float32)
    obs["phase"] = rollout["phase"][index].astype(np.float32)
    return obs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--rollout-dirs", nargs="+", required=True, help="one dir of rollout_* per true E")
    parser.add_argument("--episodes-per-dir", type=int, default=10)
    parser.add_argument("--num-e-inputs", type=int, default=9, help="log-spaced over the training range of log E")
    parser.add_argument("--noise-seeds", type=int, default=3)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2))

    cfg = OmegaConf.load(args.config)
    cfg.workspace_config.num_parallel_envs = 1
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    _, _, agent, workspace = setup_train(cfg)
    workspace.close()
    agent.load_pretrained(args.weights)
    scalers = OmegaConf.to_container(cfg.workspace_config.env_config.scaler_config.scaler_values, resolve=True)
    scalers = {key: {metric: np.array(value, dtype=np.float32) for metric, value in values.items() if value is not None} for key, values in scalers.items()}
    t_obs, t_act, dt = int(cfg.t_obs), int(cfg.t_act), float(cfg.dataset_config.dt)

    log_e_range = scalers["log_young_modulus"]
    e_inputs = np.exp(np.linspace(float(log_e_range["min"].ravel()[0]), float(log_e_range["max"].ravel()[0]), args.num_e_inputs))
    print("E inputs:", np.round(e_inputs, 1), flush=True)

    # Collect the inputs
    items, observations = [], []
    for rollout_dir in args.rollout_dirs:
        rollout_paths = sorted(Path(rollout_dir).glob("rollout_*"))[: args.episodes_per_dir]
        for path in rollout_paths:
            rollout = {f.stem: np.load(f)["arr_0"] for f in path.glob("*.npz")}
            true_e = float(rollout["young_modulus"][0, 0])
            phase = rollout["phase"][:, 0]
            for moment, step in moment_steps(phase, t_act, len(phase)).items():
                items.append({"true_e": true_e, "episode": f"{Path(rollout_dir).name}/{path.name}", "moment": moment, "step": step, "phase": int(phase[step]),
                              "recorded_action": rollout["action"][step:step + t_act], "current": np.concatenate([rollout["gripper_tpsda_state"][step], rollout["cauter_tpsd_state"][step]])})
                observations.append(build_observation(rollout, step, t_obs, scalers, dt))
    batch = {key: torch.from_numpy(np.stack([o[key] for o in observations])) for key in observations[0]}
    n = len(items)
    print(f"{n} states from {len(args.rollout_dirs)} dirs", flush=True)

    # Predict: for each noise seed, the same random numbers for every E input
    chunks = np.zeros((args.noise_seeds, len(e_inputs), n, t_act, len(ACTION_NAMES)), dtype=np.float32)
    true_chunks = np.zeros((args.noise_seeds, n, t_act, len(ACTION_NAMES)), dtype=np.float32)
    gripper_scaler, cauter_scaler = scalers["gripper_tpsda_state_action"], scalers["cauter_tpsd_state_action"]

    def predict(log_e: np.ndarray, seed: int) -> np.ndarray:
        obs = dict(batch)
        obs["log_young_modulus"] = torch.from_numpy(normalize(log_e.astype(np.float32), log_e_range, True)).reshape(n, 1, 1).repeat(1, t_obs, 1)
        observation, extra_inputs = agent.process_batch.process_env_observation(obs)
        observation = {k: v.to(agent.device) for k, v in observation.items()}
        extra_inputs = {k: v.to(agent.device) if isinstance(v, torch.Tensor) else v for k, v in extra_inputs.items()}
        torch.manual_seed(seed)
        action = agent.predict(observation, extra_inputs).cpu().numpy()[:, :t_act]
        action[..., :5] = denormalize(action[..., :5], gripper_scaler, symmetric=True)
        action[..., 5:] = denormalize(action[..., 5:], cauter_scaler, symmetric=True)
        return action

    true_log_e = np.log([item["true_e"] for item in items])
    for s in range(args.noise_seeds):
        for j, e_input in enumerate(e_inputs):
            chunks[s, j] = predict(np.full(n, np.log(e_input)), 1000 + s)
        true_chunks[s] = predict(true_log_e, 1000 + s)
        print(f"noise seed {s} done", flush=True)
    np.savez_compressed(out_dir / "chunks.npz", chunks=chunks, true_chunks=true_chunks, e_inputs=e_inputs,
                        current=np.stack([i["current"] for i in items]), meta=np.array(json.dumps([{k: v for k, v in i.items() if k not in ("recorded_action", "current")} for i in items])))

    # Endpoint displacement: last action of the chunk minus the current tool state
    rows = []
    for s in range(args.noise_seeds):
        for j, e_input in enumerate(e_inputs):
            for i, item in enumerate(items):
                delta = chunks[s, j, i, -1] - item["current"]
                rows.append({"episode": item["episode"], "true_e": item["true_e"], "moment": item["moment"], "step": item["step"], "e_input": e_input, "noise_seed": s,
                             **{f"d_{name}": delta[k] for k, name in enumerate(ACTION_NAMES)}})
    endpoints = pd.DataFrame(rows)
    endpoints.to_csv(out_dir / "endpoints.csv", index=False)

    # Check: prediction at the true E against the recorded chunk, compared with the spread between noise seeds
    check = []
    for i, item in enumerate(items):
        recorded = item["recorded_action"]
        length = len(recorded)
        if length == 0:
            continue
        predicted = true_chunks[:, i, :length]
        check.append({"moment": item["moment"], "true_e": item["true_e"],
                      "recorded_vs_pred": float(np.abs(predicted.mean(0) - recorded).mean()),
                      "seed_spread": float(np.abs(predicted - predicted.mean(0)).mean())})
    check = pd.DataFrame(check)
    check.to_csv(out_dir / "check.csv", index=False)
    print(check.groupby("moment")[["recorded_vs_pred", "seed_spread"]].median().round(3).to_string(), flush=True)

    # Sensitivity per moment and action dim: effect of E input (max minus min of the mean endpoint over the grid),
    # slope per decade of E, and the sampling spread (std over noise seeds at fixed E input)
    sens = []
    for moment, group in endpoints.groupby("moment"):
        for name in ACTION_NAMES:
            col = f"d_{name}"
            by_e = group.groupby("e_input")[col].mean()
            slope = np.polyfit(np.log10(by_e.index.values), by_e.values, 1)[0]
            spread = group.groupby(["episode", "e_input"])[col].std().mean()
            episode_effect = group.groupby(["episode", "e_input"])[col].mean().unstack()
            per_episode = (episode_effect.iloc[:, -1] - episode_effect.iloc[:, 0])
            sens.append({"moment": moment, "action": name, "effect_lowE_to_highE": by_e.iloc[-1] - by_e.iloc[0], "slope_per_decade": slope,
                         "sampling_spread": spread, "effect_over_spread": abs(by_e.iloc[-1] - by_e.iloc[0]) / spread if spread > 0 else np.nan,
                         "episodes_same_sign": float(np.mean(np.sign(per_episode) == np.sign(by_e.iloc[-1] - by_e.iloc[0])))})
    sens = pd.DataFrame(sens)
    sens["moment"] = pd.Categorical(sens["moment"], MOMENTS, ordered=True)
    sens = sens.sort_values(["moment", "action"])
    sens.to_csv(out_dir / "sensitivity.csv", index=False)
    print(sens.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
