"""Step 1 of the GLT estimator robustness test: record policy B (true E as input) under scene confounders.

For every setting of SETTINGS (scripts/estimator_confounder_replay.py) and every E, one cell of
num_parallel_envs x episodes_per_env episodes is recorded with scripts/collect_rollouts.py's trajectory format. B
observes the true E, so it behaves as in the estimator's training data; estimator errors then come from the scene
change, not from B reacting to a wrong estimate. The estimator is applied offline afterwards
(scripts/estimator_confounder_analysis.py).

Pairing: at a given E every setting uses the same workspace seed (same initial states and point of interest) and the
same torch seed (same sampling noise of the policy).

Output: <out-dir>/<setting>/E<E>/rollout_XXXXX/ plus rollouts.csv and done.json per cell. Cells with a done.json are
skipped, so the script can be restarted after an interruption (a half-written cell is deleted and redone).

Version C: pass --estimator-path (and --estimator-noise); the policy then observes the estimator's E. Other policies
(e.g. the baseline without an E input) just take their own --config and --weights.

Example:
    python scripts/estimator_confounder_rollouts.py \
        --config outputs/2026-10-31_train_B_train_prodmp_transformer_mixed_E_input/.hydra/config.yaml \
        --weights wandb/offline-run-20261031_071013-tdrvm7wh/files/model_last_epoch.pth \
        --out-dir data/grasp_lift_touch_rollouts/estimator_confounders_B_last
"""

import argparse
import csv
import faulthandler
import json
import random
import shutil
import signal
import sys
import time

import hydra
import numpy as np
import torch

from omegaconf import OmegaConf
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from estimator_confounder_replay import SETTINGS  # noqa: E402

from movement_primitive_diffusion.utils.setup_helper import setup_train  # noqa: E402

OmegaConf.register_new_resolver("eval", eval, replace=True)


def main() -> None:
    # kill -USR1 <pid> prints the Python stack of every thread to stderr (for diagnosing hangs)
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="hydra config of the training run (.hydra/config.yaml)")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--young-moduli", type=float, nargs="+", default=[375.0, 1500.0, 6000.0])
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS))
    parser.add_argument("--num-parallel-envs", type=int, default=15)
    parser.add_argument("--episodes-per-env", type=int, default=2)
    parser.add_argument("--estimator-path", default=None, help="version C: the policy observes the estimated E (env_config.young_modulus_estimator_path) instead of the true E")
    parser.add_argument("--estimator-noise", type=float, default=2.0, help="tracking noise the estimator sees (with --estimator-path)")
    parser.add_argument("--seed", type=int, default=200, help="workspace seed of E index j is seed * 1000 + j + 1; differs from the evaluation (1-3) and collection (100, 101) seeds")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2))

    run_cfg = OmegaConf.load(args.config)
    run_cfg.workspace_config.num_parallel_envs = args.num_parallel_envs
    run_cfg.workspace_config.num_upload_successful_videos = 0
    run_cfg.workspace_config.num_upload_failed_videos = 0
    run_cfg.workspace_config.env_config.record_trajectory = True
    base_scene_kwargs = run_cfg.workspace_config.env_config.get("create_scene_kwargs")
    base_scene_kwargs = OmegaConf.to_container(base_scene_kwargs, resolve=True) if base_scene_kwargs is not None else {}

    # Same seeds as in training, so the train/val split (and therefore the scaler values and sigma_data) is the same
    if "seed" in run_cfg:
        torch.manual_seed(run_cfg.seed)
        np.random.seed(run_cfg.seed)
        random.seed(run_cfg.seed)
    _, _, agent, workspace = setup_train(run_cfg)
    workspace.close()
    agent.load_pretrained(args.weights)

    num_episodes = args.num_parallel_envs * args.episodes_per_env
    for setting in args.settings:
        scene_kwargs, motion_scale = SETTINGS[setting]
        for e_index, young_modulus in enumerate(args.young_moduli):
            cell_dir = out_dir / setting / f"E{young_modulus:g}"
            if (cell_dir / "done.json").exists():
                print(f"skip {setting} E={young_modulus:g} (done)", flush=True)
                continue
            if cell_dir.exists():
                shutil.rmtree(cell_dir)
            start = time.time()
            workspace_seed = args.seed * 1000 + e_index + 1

            env_config = run_cfg.workspace_config.env_config
            env_config.young_modulus_per_env = [float(young_modulus)] * args.num_parallel_envs
            env_config.create_scene_kwargs = {**base_scene_kwargs, **scene_kwargs}
            env_config.gripper_motion_scale = float(motion_scale)
            if args.estimator_path is not None:
                env_config.young_modulus_estimator_path = str(Path(args.estimator_path).resolve())
                env_config.young_modulus_estimator_noise = float(args.estimator_noise)
            run_cfg.workspace_config.seed = workspace_seed
            workspace = hydra.utils.instantiate(run_cfg.workspace_config)

            # Make sure every env got the intended scene
            for kwargs in workspace.vector_env.get_attr("create_scene_kwargs"):
                expected = {"gallbladder_young_modulus": float(young_modulus), **scene_kwargs}
                if any(kwargs.get(key) != value for key, value in expected.items()):
                    raise RuntimeError(f"Env created with {kwargs}, expected {expected}.")

            workspace.trajectory_recording_dir = cell_dir
            workspace.recording_metadata = {"checkpoint": args.weights, "estimator": args.estimator_path, "setting": setting, "scene_kwargs": scene_kwargs, "gripper_motion_scale": motion_scale, "young_modulus": young_modulus}
            # test_agent always writes two videos to the hydra output dir, which does not exist outside a hydra run
            workspace.log_video = lambda *args, **kwargs: None
            torch.manual_seed(workspace_seed)
            try:
                results = workspace.test_agent(agent, num_episodes)
            except BaseException:
                # The env workers are not daemons: without this, an exception leaves the script waiting for them forever
                workspace.vector_env.close(terminate=True)
                raise
            episode_metrics = workspace.episode_metrics
            recorded_episodes = workspace.recorded_episodes
            workspace.close()

            rows = []
            for episode in recorded_episodes:
                row = {"setting": setting, **episode}
                for key, values in episode_metrics.items():
                    if values.ndim == 1 and key not in row:
                        row[key] = float(values[episode["trajectory_index"]])
                rows.append(row)
            with open(cell_dir / "rollouts.csv", "w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            summary = {"setting": setting, "young_modulus": young_modulus, "workspace_seed": workspace_seed, "episodes": len(rows), "success_rate": float(results["success_rate"]), "seconds": round(time.time() - start)}
            (cell_dir / "done.json").write_text(json.dumps(summary, indent=2))
            print(summary, flush=True)


if __name__ == "__main__":
    main()
