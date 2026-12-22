"""Tests 2 and 3 of the stiffness-aware (A) vs stiffness-conditioned (B) comparison on GLT: closed-loop recordings.

Test 2: A and B at several true E, with the same workspace seed in every cell, so every cell starts from the same 30
initial states (and the policies are deterministic). Differences along E then come from the tissue, and for B also from
its E input; differences between A and B at one E come from the policy.
Test 3: B at a fixed true E with a wrong E input (env_config.observed_young_modulus_value), same seed. Differences
along the E input then come from the input alone, in closed loop.

One cell = num_parallel_envs x episodes_per_env episodes in scripts/collect_rollouts.py's trajectory format, written to
<out-dir>/<name>/trueE<E>_inputE<E input or "true">/ with rollouts.csv and done.json. Cells with a done.json are
skipped, so the script can be restarted.

Example:
    python scripts/e_input_closed_loop.py --name B_last \
        --config outputs/2026-10-31_train_B_train_prodmp_transformer_mixed_E_input/.hydra/config.yaml \
        --weights wandb/offline-run-20261031_071013-tdrvm7wh/files/model_last_epoch.pth \
        --out-dir data/grasp_lift_touch_rollouts/e_input_closed_loop --true-E 375 1500 6000 --input-E 150 15000
"""

import argparse
import csv
import faulthandler
import json
import random
import shutil
import signal
import time

import hydra
import numpy as np
import torch

from omegaconf import OmegaConf
from pathlib import Path

from movement_primitive_diffusion.utils.setup_helper import setup_train

OmegaConf.register_new_resolver("eval", eval, replace=True)


def main() -> None:
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="policy name, used as subdirectory")
    parser.add_argument("--config", required=True, help="hydra config of the training run (.hydra/config.yaml)")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--true-E", type=float, nargs="+", required=True)
    parser.add_argument("--input-E", type=float, nargs="*", default=[], help="fixed E inputs (test 3); without it the policy observes the true E")
    parser.add_argument("--num-parallel-envs", type=int, default=15)
    parser.add_argument("--episodes-per-env", type=int, default=2)
    parser.add_argument("--seed", type=int, default=300000, help="workspace and torch seed of every cell")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"run_args_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(vars(args), indent=2))

    run_cfg = OmegaConf.load(args.config)
    run_cfg.workspace_config.num_parallel_envs = args.num_parallel_envs
    run_cfg.workspace_config.num_upload_successful_videos = 0
    run_cfg.workspace_config.num_upload_failed_videos = 0
    run_cfg.workspace_config.env_config.record_trajectory = True

    # Same seeds as in training, so the train/val split (and therefore the scaler values and sigma_data) is the same
    if "seed" in run_cfg:
        torch.manual_seed(run_cfg.seed)
        np.random.seed(run_cfg.seed)
        random.seed(run_cfg.seed)
    _, _, agent, workspace = setup_train(run_cfg)
    workspace.close()
    agent.load_pretrained(args.weights)

    input_values = args.input_E if args.input_E else [None]
    num_episodes = args.num_parallel_envs * args.episodes_per_env
    for young_modulus in args.true_E:
        for input_value in input_values:
            label = "true" if input_value is None else f"{input_value:g}"
            cell_dir = out_dir / f"trueE{young_modulus:g}_inputE{label}"
            if (cell_dir / "done.json").exists():
                print(f"skip {cell_dir.name} (done)", flush=True)
                continue
            if cell_dir.exists():
                shutil.rmtree(cell_dir)
            start = time.time()

            env_config = run_cfg.workspace_config.env_config
            env_config.young_modulus_per_env = [float(young_modulus)] * args.num_parallel_envs
            env_config.observed_young_modulus_value = None if input_value is None else float(input_value)
            run_cfg.workspace_config.seed = args.seed
            workspace = hydra.utils.instantiate(run_cfg.workspace_config)

            for kwargs in workspace.vector_env.get_attr("create_scene_kwargs"):
                if kwargs.get("gallbladder_young_modulus") != float(young_modulus):
                    raise RuntimeError(f"Env created with {kwargs}, expected E={young_modulus}.")
            if input_value is not None:
                for value in workspace.vector_env.get_attr("observed_young_modulus_value"):
                    if value != float(input_value):
                        raise RuntimeError(f"Env observes E input {value}, expected {input_value}.")

            workspace.trajectory_recording_dir = cell_dir
            workspace.recording_metadata = {"checkpoint": args.weights, "policy": args.name, "young_modulus": young_modulus, "input_young_modulus": input_value}
            # test_agent always writes two videos to the hydra output dir, which does not exist outside a hydra run
            workspace.log_video = lambda *args, **kwargs: None
            torch.manual_seed(args.seed)
            try:
                results = workspace.test_agent(agent, num_episodes)
            except BaseException:
                workspace.vector_env.close(terminate=True)
                raise
            episode_metrics = workspace.episode_metrics
            recorded_episodes = workspace.recorded_episodes
            workspace.close()

            rows = []
            for episode in recorded_episodes:
                row = {"policy": args.name, "input_young_modulus": label, **episode}
                for key, values in episode_metrics.items():
                    if values.ndim == 1 and key not in row:
                        row[key] = float(values[episode["trajectory_index"]])
                rows.append(row)
            with open(cell_dir / "rollouts.csv", "w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            summary = {"policy": args.name, "young_modulus": young_modulus, "input_young_modulus": label, "seed": args.seed, "episodes": len(rows), "success_rate": float(results["success_rate"]), "seconds": round(time.time() - start)}
            (cell_dir / "done.json").write_text(json.dumps(summary, indent=2))
            print(summary, flush=True)


if __name__ == "__main__":
    main()
