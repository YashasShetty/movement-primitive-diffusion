import csv
import hydra
import torch
import logging
import random
import numpy as np

from omegaconf import DictConfig, OmegaConf
from pathlib import Path

from movement_primitive_diffusion.utils.setup_helper import setup_train

log = logging.getLogger(__name__)
OmegaConf.register_new_resolver("eval", eval)


@hydra.main(version_base=None, config_path="../conf", config_name="collect_rollouts")
def main(cfg: DictConfig) -> None:
    """Record episodes of one frozen checkpoint at random tissue stiffness values (grasp_lift_touch or bimanual_tissue_manipulation).

    Every episode, successful or not, is written to cfg.trajectory_dir as a trajectory in the same format as the
    demonstrations, plus young_modulus, strain and tracked tissue points per step. The stiffness, success and peak
    strain of each episode are in its metadata.json and in cfg.trajectory_dir/rollouts.csv, which is what to filter on
    when building a training set.

    bimanual_tissue_manipulation: the stiffness is create_scene_kwargs[cfg.scene_stiffness_key] (tissue_young_modulus
    for the FEM membrane). Episodes are defined by target positions, taken from cfg.target_trajectory_dir (use the
    training demos, so the evaluation targets stay unseen) and shuffled every round. The workspace has no seed; the
    episodes of a round differ by stiffness, target and the policy's sampling noise (torch seed per round).
    """
    trajectory_dir = Path(hydra.utils.to_absolute_path(cfg.trajectory_dir))
    if trajectory_dir.exists() and any(path.is_dir() for path in trajectory_dir.iterdir()):
        raise FileExistsError(f"{trajectory_dir} already contains trajectories. Use a new directory per collection.")

    # Load the hydra config of the training run (not a wandb config, so no parse_wandb_to_hydra_config)
    run_cfg = OmegaConf.load(cfg.config)
    run_cfg = OmegaConf.merge(run_cfg, cfg.to_change)
    run_cfg.workspace_config.num_parallel_envs = cfg.num_parallel_envs
    run_cfg.workspace_config.num_upload_successful_videos = 0
    run_cfg.workspace_config.num_upload_failed_videos = 0
    run_cfg.workspace_config.env_config.record_trajectory = True
    is_btm = "bimanual_tissue_manipulation" in run_cfg.workspace_config._target_
    if is_btm:
        run_cfg.workspace_config.val_trajectory_dir = cfg.target_trajectory_dir
        run_cfg.workspace_config.env_config.tissue_stiffness_key = cfg.scene_stiffness_key

    # Same seeds as in training, so the train/val split (and therefore sigma_data) is the same
    if "seed" in run_cfg:
        torch.manual_seed(run_cfg.seed)
        np.random.seed(run_cfg.seed)
        random.seed(run_cfg.seed)

    # setup_train fills in what training computed from the dataset (scaler values, feature sizes, sigma_data).
    # These are not stored in .hydra/config.yaml. The workspace it creates is not needed.
    _, _, agent, workspace = setup_train(run_cfg)
    workspace.close()
    agent.load_pretrained(cfg.weights)

    rng = np.random.default_rng(cfg.seed)
    log_range = np.log(np.array(cfg.young_modulus_range, dtype=float))
    rows = []

    for round_index in range(cfg.num_rounds):
        young_moduli = np.exp(rng.uniform(*log_range, size=cfg.num_parallel_envs)).round(1).tolist()
        workspace_seed = cfg.seed * 1000 + round_index + 1
        log.info(f"Round {round_index}: {workspace_seed=} young_moduli={young_moduli}")

        if is_btm:
            run_cfg.workspace_config.env_config.tissue_stiffness_per_env = young_moduli
            torch.manual_seed(workspace_seed)
            workspace = hydra.utils.instantiate(run_cfg.workspace_config)
            # A new random order of the targets every round; test_agent uses the first num_trajectories
            order = rng.permutation(len(workspace.target_positions))
            workspace.target_positions = [workspace.target_positions[i] for i in order]
            workspace.val_trajectories = [workspace.val_trajectories[i] for i in order]
        else:
            run_cfg.workspace_config.env_config.young_modulus_per_env = young_moduli
            run_cfg.workspace_config.seed = workspace_seed
            workspace = hydra.utils.instantiate(run_cfg.workspace_config)

        # Make sure every env got its own stiffness
        env_young_moduli = [kwargs.get(cfg.scene_stiffness_key) for kwargs in workspace.vector_env.get_attr("create_scene_kwargs")]
        if env_young_moduli != young_moduli:
            raise RuntimeError(f"Envs were created with {env_young_moduli=}, expected {young_moduli}.")

        workspace.trajectory_recording_dir = trajectory_dir
        workspace.recording_metadata = {"checkpoint": str(cfg.weights), "round": round_index, "round_seed": workspace_seed}
        # Trajectory index = episode sequence * num_parallel_envs + env index, so env i runs all of its episodes at young_moduli[i]
        results = workspace.test_agent(agent, cfg.num_parallel_envs * cfg.episodes_per_env)
        episode_metrics = workspace.episode_metrics
        recorded_episodes = workspace.recorded_episodes
        workspace.close()

        for episode in recorded_episodes:
            row = {"round": round_index, **episode}
            for key, values in episode_metrics.items():
                if values.ndim == 1 and key not in row:
                    row[key] = float(values[episode["trajectory_index"]])
            rows.append(row)

        log.info(f"Round {round_index}: success_rate={results['success_rate']:.3f}, {len(rows)} episodes recorded so far")

        # Write after every round, so a crash keeps the results so far
        with open(trajectory_dir / "rollouts.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    log.info(f"{len(rows)} trajectories written to {trajectory_dir}")


if __name__ == "__main__":
    main()
