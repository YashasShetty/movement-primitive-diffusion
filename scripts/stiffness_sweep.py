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


@hydra.main(version_base=None, config_path="../conf", config_name="stiffness_sweep")
def main(cfg: DictConfig) -> None:
    """Evaluate one frozen checkpoint at several tissue stiffness values.

    The swept values are set as create_scene_kwargs[cfg.stiffness_key] of every env: gallbladder_young_modulus for
    grasp_lift_touch, tissue_stiffness for bimanual_tissue_manipulation. In the outputs the value is called
    young_modulus for either task, so the plotting scripts work for both. cfg.scene_kwargs are passed to every env as
    well, unchanged over the sweep (e.g. tissue_mass for bimanual_tissue_manipulation).

    Writes to the hydra output dir:
        summary.csv: one row per (young_modulus, seed) with the scalar results of workspace.test_agent.
        episodes.csv: one row per episode with success, peak force, peak strain, etc.
        <key>.npz for every per-step array in workspace.episode_metrics, one entry per (young_modulus, seed) with
            shape (episodes, steps), NaN after the episode ended. For grasp_lift_touch: tissue_forces.npz,
            gallbladder_strains.npz (largest edge strain), phases.npz, observed_young_moduli.npz.
    """
    output_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)

    # Load the hydra config of the training run (not a wandb config, so no parse_wandb_to_hydra_config)
    run_cfg = OmegaConf.load(cfg.config)
    run_cfg = OmegaConf.merge(run_cfg, cfg.to_change)
    run_cfg.workspace_config.num_parallel_envs = cfg.num_parallel_envs
    run_cfg.workspace_config.num_upload_successful_videos = 0
    run_cfg.workspace_config.num_upload_failed_videos = 0
    # Runs trained on several stiffness values evaluate at one E per env. Here every env gets the swept E instead.
    for key in ["young_modulus_per_env", "tissue_stiffness_per_env"]:
        if key in run_cfg.workspace_config.env_config:
            run_cfg.workspace_config.env_config[key] = None

    # Same seeds as in training, so the train/val split (and therefore sigma_data) is the same
    if "seed" in run_cfg:
        torch.manual_seed(run_cfg.seed)
        np.random.seed(run_cfg.seed)
        random.seed(run_cfg.seed)

    # setup_train fills in what training computed from the dataset (scaler values, feature sizes, sigma_data).
    # These are not stored in .hydra/config.yaml. The workspace it creates uses the default stiffness and is not needed.
    _, _, agent, workspace = setup_train(run_cfg)
    workspace.close()
    agent.load_pretrained(cfg.weights)

    summary_rows = []
    episode_rows = []
    per_step_arrays = {}

    for young_modulus in cfg.young_moduli:
        for seed in cfg.seeds:
            log.info(f"Evaluating {young_modulus=} {seed=}")
            # Fixed scene arguments (e.g. tissue_mass) first, then the swept stiffness
            scene_kwargs = OmegaConf.to_container(cfg.get("scene_kwargs") or {}, resolve=True)
            run_cfg.workspace_config.env_config.create_scene_kwargs = {**scene_kwargs, cfg.stiffness_key: float(young_modulus)}
            if "seed" in run_cfg.workspace_config:
                run_cfg.workspace_config.seed = int(seed)
            else:
                # Workspaces without a seed (e.g. bimanual_tissue_manipulation, whose episodes are set by the target
                # positions of the validation demos): the seed only changes the policy's sampling noise.
                torch.manual_seed(int(seed))
                np.random.seed(int(seed))
                random.seed(int(seed))
            workspace = hydra.utils.instantiate(run_cfg.workspace_config)

            # Make sure the stiffness actually reached the envs
            for env_kwargs in workspace.vector_env.get_attr("create_scene_kwargs"):
                expected = {**scene_kwargs, cfg.stiffness_key: float(young_modulus)}
                if any(env_kwargs.get(key) != value for key, value in expected.items()):
                    raise RuntimeError(f"Env was created with {env_kwargs=}, expected {expected}.")

            results = workspace.test_agent(agent, cfg.num_trajectories)
            episode_metrics = workspace.episode_metrics
            workspace.close()

            log.info(f"{young_modulus=} {seed=} " + " ".join(f"{key}={results[key]:.4f}" for key in ["success_rate", "mean_peak_tissue_force", "mean_peak_gallbladder_strain", "mean_peak_tissue_p99_strain"] if key in results))

            summary_rows.append({"young_modulus": young_modulus, "seed": seed, **{key: float(value) for key, value in results.items()}})
            for episode_index in range(len(episode_metrics["successful"])):
                row = {"young_modulus": young_modulus, "seed": seed, "episode": episode_index}
                for key, values in episode_metrics.items():
                    if values.ndim == 1:
                        row[key] = float(values[episode_index])
                episode_rows.append(row)
            for key, values in episode_metrics.items():
                if values.ndim == 2:
                    per_step_arrays.setdefault(key, {})[f"E{young_modulus}_seed{seed}"] = values

            # Write after every evaluation, so a crash keeps the results so far
            write_csv(output_dir / "summary.csv", summary_rows)
            write_csv(output_dir / "episodes.csv", episode_rows)
            for key, arrays in per_step_arrays.items():
                np.savez_compressed(output_dir / f"{key}.npz", **arrays)

    log.info(f"Results written to {output_dir}")


def write_csv(path: Path, rows: list) -> None:
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
