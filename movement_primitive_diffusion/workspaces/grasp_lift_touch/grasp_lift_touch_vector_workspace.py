import json
import numpy as np

from omegaconf import DictConfig, OmegaConf
from pathlib import Path
from typing import List, Optional, Dict

from movement_primitive_diffusion.agents.base_agent import BaseAgent
from movement_primitive_diffusion.workspaces.base_vector_workspace import BaseVectorWorkspace


class GraspLiftTouchEnvVectorWorkspace(BaseVectorWorkspace):
    def __init__(
        self,
        env_config: DictConfig,
        t_act: int,
        num_parallel_envs: int,
        shared_memory: bool = False,
        async_vector_env: bool = True,
        num_upload_successful_videos: int = 5,
        num_upload_failed_videos: int = 5,
        show_images: bool = False,
        seed: Optional[int] = None,
        annotate_videos: bool = True,
        tissue_force_threshold: Optional[float] = None,
    ):
        super().__init__(
            env_config=env_config,
            t_act=t_act,
            num_parallel_envs=num_parallel_envs,
            shared_memory=shared_memory,
            async_vector_env=async_vector_env,
            num_upload_successful_videos=num_upload_successful_videos,
            num_upload_failed_videos=num_upload_failed_videos,
            video_dt=env_config.time_step * env_config.frame_skip,
            show_images=show_images,
            annotate_videos=annotate_videos,
        )

        self.dt = self.env_config.time_step * self.env_config.frame_skip
        self.seed = seed or np.random.randint(0, 2**32 - 1)
        self.trajectory_seeds: List[np.random.SeedSequence]
        # Discount factor for calculating return values from step rewards
        self.gamma = 1.0

        # If set, we additionally log the fraction of time steps where the force on the gallbladder exceeds this value
        self.tissue_force_threshold = tissue_force_threshold

        # Per-episode values of the last test_agent call (kept out of the result dict, which only holds scalars for wandb)
        self.episode_metrics: Dict[str, np.ndarray] = {}

        # If set (and the envs were created with record_trajectory=True), every episode of test_agent is written to this
        # directory as a trajectory in the same format as data/grasp_lift_touch. recording_metadata is added to each
        # metadata.json, and recorded_episodes gets one row per written episode.
        self.trajectory_recording_dir: Optional[Path] = None
        self.recording_metadata: Dict = {}
        self.recorded_episodes: List[Dict] = []

    def reset_env(self, caller_locals: Dict) -> np.ndarray:
        # We initialize this list with None because we might have fewer trajectories left than we have parallel envs
        seeds = [None] * self.num_parallel_envs

        env_index_offset = caller_locals["episode_sequence_index"] * self.num_parallel_envs
        for env_index in range(self.num_parallel_envs):
            trajectory_index = env_index_offset + env_index
            if trajectory_index < len(self.trajectory_seeds):
                seeds[env_index] = self.trajectory_seeds[trajectory_index]
            else:
                break

        return self.vector_env.reset(seed=seeds)

    def render_function(self, caller_locals: Dict) -> np.ndarray:
        return self.vector_env.call("_update_rgb_buffer")

    def post_step_hook(self, caller_locals: Dict) -> None:
        env_index_offset = caller_locals["episode_sequence_index"] * self.num_parallel_envs
        for env_index in range(self.num_parallel_envs):
            trajectory_index = env_index_offset + env_index

            if trajectory_index < caller_locals["num_trajectories"]:
                time_step = int(self.hook_values["episode_lengths"][trajectory_index])
                if not caller_locals["done_buffer"][env_index]:
                    info = caller_locals["env_info"]
                    self.hook_values["episode_lengths"][trajectory_index] += 1
                    self.hook_values["tissue_accelerations"][trajectory_index, time_step] = info["tissue_acceleration"][env_index]
                    self.hook_values["tool_accelerations"][trajectory_index, time_step] = info["tool_acceleration"][env_index]
                    self.hook_values["tissue_forces"][trajectory_index, time_step] = info["dynamic_force_on_gallbladder"][env_index]
                    self.hook_values["gallbladder_displacements"][trajectory_index, time_step] = info["gallbladder_max_displacement"][env_index]
                    self.hook_values["gallbladder_max_strains"][trajectory_index, time_step] = info["gallbladder_max_strain"][env_index]
                    self.hook_values["gallbladder_p99_strains"][trajectory_index, time_step] = info["gallbladder_p99_strain"][env_index]
                    self.hook_values["phases"][trajectory_index, time_step] = info["final_phase"][env_index]
                    self.hook_values["observed_young_moduli"][trajectory_index, time_step] = info["observed_young_modulus"][env_index]
                    self.hook_values["cauter_target_distances"][trajectory_index, time_step] = info["distance_cauter_target"][env_index]
                    self.hook_values["cauter_gallbladder_contacts"][trajectory_index, time_step] = info["collision_cauter_gallbladder"][env_index]
                    self.hook_values["cauter_liver_contacts"][trajectory_index, time_step] = info["collision_cauter_liver"][env_index]
                    self.hook_values["cauter_limit_violations"][trajectory_index, time_step] = info["cauter_action_violated_state_limits"][env_index] or info["cauter_action_violated_cartesian_workspace"][env_index]
                    self.hook_values["collisions"][trajectory_index, time_step] = info["collision_cauter_gripper"][env_index] + info["collision_cauter_gallbladder"][env_index] + info["collision_cauter_liver"][env_index] + info["collision_gripper_liver"][env_index]
                    self.hook_values["tool_positions"][trajectory_index, time_step] = caller_locals["env_info"]["tool_positions"][env_index]

                # Extra check to get last reward when env is done
                if time_step <= self.hook_values["episode_lengths"][trajectory_index]:
                    self.hook_values["reward"][trajectory_index, time_step] = caller_locals["env_reward"][env_index]

    def post_episode_hook(self, caller_locals: Dict) -> None:
        env_index_offset = caller_locals["episode_sequence_index"] * self.num_parallel_envs
        for env_index in range(self.num_parallel_envs):
            trajectory_index = env_index_offset + env_index
            if trajectory_index < caller_locals["num_trajectories"]:
                self.hook_values["final_phase"][trajectory_index] = caller_locals["env_info"]["final_phase"][env_index]
                self.hook_values["successful"][trajectory_index] = caller_locals["successful_buffer"][env_index]

        if self.trajectory_recording_dir is not None:
            self.write_recorded_trajectories(caller_locals)

    def write_recorded_trajectories(self, caller_locals: Dict) -> None:
        """Write the episodes the envs recorded in this episode sequence, skipping envs that only filled up the last sequence."""
        recordings = self.vector_env.call("get_recorded_trajectory")
        young_moduli = [kwargs.get("gallbladder_young_modulus", 1500.0) for kwargs in self.vector_env.get_attr("create_scene_kwargs")]
        self.trajectory_recording_dir.mkdir(parents=True, exist_ok=True)

        env_index_offset = caller_locals["episode_sequence_index"] * self.num_parallel_envs
        for env_index, trajectory in enumerate(recordings):
            trajectory_index = env_index_offset + env_index
            if trajectory_index >= caller_locals["num_trajectories"]:
                continue

            name = f"rollout_{len([path for path in self.trajectory_recording_dir.iterdir() if path.is_dir()]):05d}"
            trajectory_dir = self.trajectory_recording_dir / name
            trajectory_dir.mkdir()
            for key, value in trajectory.items():
                np.savez_compressed(trajectory_dir / f"{key}.npz", value)

            episode = {
                "name": name,
                "young_modulus": float(young_moduli[env_index]),
                "workspace_seed": int(self.seed),
                "trajectory_index": int(trajectory_index),
                "successful": bool(caller_locals["successful_buffer"][env_index]),
                "final_phase": int(trajectory["phase"][-1, 0]),
                "num_steps": int(len(trajectory["action"])),
                "peak_gallbladder_p99_strain": float(np.max(trajectory["gallbladder_p99_strain"])),
                "peak_gallbladder_max_strain": float(np.max(trajectory["gallbladder_max_strain"])),
            }
            metadata = {
                "frame_skip": self.env_config.frame_skip,
                "time_step": self.env_config.time_step,
                "observation_type": self.env_config.observation_type,
                "reward_amount_dict": OmegaConf.to_container(self.env_config.reward_amount_dict, resolve=True),
                "source": "policy_rollout",
                **self.recording_metadata,
                **episode,
            }
            with open(trajectory_dir / "metadata.json", "w") as file:
                json.dump(metadata, file, indent=2)
            self.recorded_episodes.append(episode)
                # self.progress_bar.set_postfix(final_distance=mean_distance)

    def test_agent(self, agent: BaseAgent, num_trajectories: int = 10) -> dict:
        # From a fixed start seed, create a seed list of length num_trajectories. These will be used to reset the envs
        seed_sequence = np.random.SeedSequence(self.seed)
        self.trajectory_seeds = seed_sequence.spawn(num_trajectories)

        # Setup numpy arrays that will be updated in the hooks
        self.hook_values = {
            "episode_lengths": np.zeros(num_trajectories),
            "final_phase": np.zeros(num_trajectories),
            "successful": np.zeros(num_trajectories, dtype=bool),
            "tissue_accelerations": np.nan * np.ones((num_trajectories, self.time_limit)),
            "tissue_forces": np.nan * np.ones((num_trajectories, self.time_limit)),
            "gallbladder_displacements": np.nan * np.ones((num_trajectories, self.time_limit)),
            "gallbladder_max_strains": np.nan * np.ones((num_trajectories, self.time_limit)),
            "gallbladder_p99_strains": np.nan * np.ones((num_trajectories, self.time_limit)),
            "phases": np.nan * np.ones((num_trajectories, self.time_limit)),
            "observed_young_moduli": np.nan * np.ones((num_trajectories, self.time_limit)),
            "cauter_target_distances": np.nan * np.ones((num_trajectories, self.time_limit)),
            "cauter_gallbladder_contacts": np.nan * np.ones((num_trajectories, self.time_limit)),
            "cauter_liver_contacts": np.nan * np.ones((num_trajectories, self.time_limit)),
            "cauter_limit_violations": np.nan * np.ones((num_trajectories, self.time_limit)),
            "tool_accelerations": np.nan * np.ones((num_trajectories, self.time_limit, 9)),
            "collisions": np.nan * np.ones((num_trajectories, self.time_limit)),
            "tool_positions": np.nan * np.ones((num_trajectories, self.time_limit, 6)),
            "reward": np.nan * np.ones((num_trajectories, self.time_limit)),
        }

        # Call the parent's test agent function
        result_dict = super().test_agent(agent, num_trajectories)

        # Add the additional metrics to the result dict
        result_dict["mean_episode_length"] = np.mean(self.hook_values["episode_lengths"])
        result_dict["min_episode_length"] = np.min(self.hook_values["episode_lengths"])
        result_dict["max_episode_length"] = np.max(self.hook_values["episode_lengths"])

        result_dict["mean_final_phase"] = np.mean(self.hook_values["final_phase"])
        result_dict["min_final_phase"] = np.min(self.hook_values["final_phase"])
        result_dict["max_final_phase"] = np.max(self.hook_values["final_phase"])

        result_dict["mean_tissue_acceleration"] = np.nanmean(self.hook_values["tissue_accelerations"])
        result_dict["min_tissue_acceleration"] = np.nanmin(self.hook_values["tissue_accelerations"])
        result_dict["max_tissue_acceleration"] = np.nanmax(self.hook_values["tissue_accelerations"])

        tissue_jerk = np.zeros_like(self.hook_values["tissue_accelerations"])
        tissue_jerk[:, 1:] = np.abs(np.diff(self.hook_values["tissue_accelerations"], axis=-1)) / self.dt
        result_dict["mean_tissue_jerk"] = np.nanmean(tissue_jerk)
        result_dict["min_tissue_jerk"] = np.nanmin(tissue_jerk)
        result_dict["max_tissue_jerk"] = np.nanmax(tissue_jerk)

        tissue_forces = self.hook_values["tissue_forces"]
        result_dict["mean_tissue_force"] = np.nanmean(tissue_forces)
        result_dict["min_tissue_force"] = np.nanmin(tissue_forces)
        result_dict["max_tissue_force"] = np.nanmax(tissue_forces)
        result_dict["mean_peak_tissue_force"] = np.nanmean(np.nanmax(tissue_forces, axis=-1))
        if self.tissue_force_threshold is not None:
            valid_steps = ~np.isnan(tissue_forces)
            result_dict["tissue_force_violation_rate"] = np.sum(tissue_forces[valid_steps] > self.tissue_force_threshold) / np.sum(valid_steps)

        gallbladder_displacements = self.hook_values["gallbladder_displacements"]
        result_dict["mean_gallbladder_displacement"] = np.nanmean(gallbladder_displacements)
        result_dict["max_gallbladder_displacement"] = np.nanmax(gallbladder_displacements)
        result_dict["mean_peak_gallbladder_displacement"] = np.nanmean(np.nanmax(gallbladder_displacements, axis=-1))

        gallbladder_max_strains = self.hook_values["gallbladder_max_strains"]
        gallbladder_p99_strains = self.hook_values["gallbladder_p99_strains"]
        result_dict["max_gallbladder_strain"] = np.nanmax(gallbladder_max_strains)
        result_dict["mean_peak_gallbladder_strain"] = np.nanmean(np.nanmax(gallbladder_max_strains, axis=-1))
        result_dict["mean_peak_gallbladder_p99_strain"] = np.nanmean(np.nanmax(gallbladder_p99_strains, axis=-1))

        tool_acceleration = np.linalg.norm(self.hook_values["tool_accelerations"], axis=-1)
        result_dict["mean_tool_acceleration"] = np.nanmean(tool_acceleration)
        result_dict["min_tool_acceleration"] = np.nanmin(tool_acceleration)
        result_dict["max_tool_acceleration"] = np.nanmax(tool_acceleration)

        tool_energy = np.nansum(tool_acceleration, axis=-1)
        result_dict["mean_tool_energy"] = np.mean(tool_energy)
        result_dict["min_tool_energy"] = np.min(tool_energy)
        result_dict["max_tool_energy"] = np.max(tool_energy)

        tool_jerk = np.zeros_like(tool_acceleration)
        tool_jerk[:, 1:] = np.abs(np.diff(tool_acceleration, axis=-1)) / self.dt
        result_dict["mean_tool_jerk"] = np.nanmean(tool_jerk)
        result_dict["min_tool_jerk"] = np.nanmin(tool_jerk)
        result_dict["max_tool_jerk"] = np.nanmax(tool_jerk)

        result_dict["mean_collisions"] = np.nanmean(self.hook_values["collisions"])
        result_dict["min_collisions"] = np.nanmin(self.hook_values["collisions"])
        result_dict["max_collisions"] = np.nanmax(self.hook_values["collisions"])

        cartesian_tool_positions = self.hook_values["tool_positions"]
        cartesian_tool_position_deltas = np.diff(cartesian_tool_positions, axis=-2)
        cartesian_tool_path_length = np.nansum(np.linalg.norm(cartesian_tool_position_deltas, axis=-1), axis=-1)
        result_dict["mean_tool_path_length"] = np.mean(cartesian_tool_path_length)
        result_dict["min_tool_path_length"] = np.min(cartesian_tool_path_length)
        result_dict["max_tool_path_length"] = np.max(cartesian_tool_path_length)

        rewards = self.hook_values["reward"]
        return_values = np.array([reward * self.gamma**t for t, reward in enumerate(rewards)])
        result_dict["mean_return"] = np.nanmean(return_values)
        result_dict["min_return"] = np.nanmin(return_values)
        result_dict["max_return"] = np.nanmax(return_values)

        self.episode_metrics = {
            "successful": self.hook_values["successful"].copy(),
            "episode_length": self.hook_values["episode_lengths"].copy(),
            "final_phase": self.hook_values["final_phase"].copy(),
            "peak_tissue_force": np.nanmax(tissue_forces, axis=-1),
            "mean_tissue_force": np.nanmean(tissue_forces, axis=-1),
            "peak_gallbladder_displacement": np.nanmax(gallbladder_displacements, axis=-1),
            "peak_gallbladder_strain": np.nanmax(gallbladder_max_strains, axis=-1),
            "peak_gallbladder_p99_strain": np.nanmax(gallbladder_p99_strains, axis=-1),
            "mean_tool_jerk": np.nanmean(tool_jerk, axis=-1),
            "tissue_forces": tissue_forces.copy(),
            "gallbladder_strains": gallbladder_max_strains.copy(),
            "phases": self.hook_values["phases"].copy(),
            # What the policy observed as E after every step (the true E, or e.g. the estimate of version C)
            "observed_young_moduli": self.hook_values["observed_young_moduli"].copy(),
            **self.touch_phase_metrics(),
        }

        return result_dict

    def touch_phase_metrics(self) -> Dict[str, np.ndarray]:
        """Per-episode values that show why an episode does not finish the TOUCH phase.

        TOUCH is entered once the target is visible and the gallbladder overlaps the liver little enough, and left again
        if either stops being true (or the grasp is lost). The episode succeeds when the cauter tip gets within the goal
        tolerance of the target while in TOUCH.
        """
        phases = self.hook_values["phases"]
        in_touch = phases == 2
        valid = ~np.isnan(phases)
        previous_phases = np.concatenate([np.zeros((len(phases), 1)), phases[:, :-1]], axis=1)
        num_steps = np.maximum(np.sum(valid, axis=1), 1)

        first_touch_step = np.where(in_touch.any(axis=1), np.argmax(in_touch, axis=1), np.nan)
        distances = self.hook_values["cauter_target_distances"]
        distances_in_touch = np.where(in_touch, distances, np.nan)

        def sum_in_touch(key):
            return np.nansum(np.where(in_touch, self.hook_values[key], 0.0), axis=1)

        with np.errstate(all="ignore"):
            return {
                "first_touch_step": first_touch_step,
                "observed_young_modulus_at_first_touch": self.value_at_step(self.hook_values["observed_young_moduli"], first_touch_step),
                "observed_young_modulus_at_first_lift": self.value_at_step(self.hook_values["observed_young_moduli"], np.where((phases >= 1).any(axis=1), np.argmax(phases >= 1, axis=1), np.nan)),
                "steps_in_touch": np.sum(in_touch, axis=1).astype(float),
                # How often TOUCH was entered: more than 1 means the target was lost from view (or the overlap grew) in between
                "touch_entries": np.sum(in_touch & (previous_phases != 2) & valid, axis=1).astype(float),
                # How often the grasp was lost (phase dropped back to GRASP from LIFT or TOUCH)
                "grasp_losses": np.sum((phases == 0) & (previous_phases > 0) & valid, axis=1).astype(float),
                "min_cauter_target_distance": np.nanmin(distances, axis=1),
                "min_cauter_target_distance_in_touch": np.nanmin(distances_in_touch, axis=1),
                "final_cauter_target_distance": distances[np.arange(len(distances)), num_steps - 1],
                "cauter_gallbladder_contacts_in_touch": sum_in_touch("cauter_gallbladder_contacts"),
                "cauter_liver_contacts_in_touch": sum_in_touch("cauter_liver_contacts"),
                "cauter_limit_violations_in_touch": sum_in_touch("cauter_limit_violations"),
            }

    @staticmethod
    def value_at_step(values: np.ndarray, steps: np.ndarray) -> np.ndarray:
        """values[i, steps[i]] per episode, NaN where steps[i] is NaN."""
        indices = np.nan_to_num(steps).astype(int)
        return np.where(np.isnan(steps), np.nan, values[np.arange(len(values)), indices])

    def get_result_dict_keys(self) -> List[str]:
        keys = super().get_result_dict_keys() + [
            "mean_episode_length",
            "min_episode_length",
            "max_episode_length",
            "mean_final_phase",
            "min_final_phase",
            "max_final_phase",
            "mean_tissue_acceleration",
            "min_tissue_acceleration",
            "max_tissue_acceleration",
            "mean_tool_acceleration",
            "min_tool_acceleration",
            "max_tool_acceleration",
            "mean_tool_energy",
            "min_tool_energy",
            "max_tool_energy",
            "mean_collisions",
            "min_collisions",
            "max_collisions",
            "mean_tissue_jerk",
            "min_tissue_jerk",
            "max_tissue_jerk",
            "mean_tissue_force",
            "min_tissue_force",
            "max_tissue_force",
            "mean_peak_tissue_force",
            "mean_gallbladder_displacement",
            "max_gallbladder_displacement",
            "mean_peak_gallbladder_displacement",
            "max_gallbladder_strain",
            "mean_peak_gallbladder_strain",
            "mean_peak_gallbladder_p99_strain",
            "mean_tool_jerk",
            "min_tool_jerk",
            "max_tool_jerk",
            "mean_tool_path_length",
            "min_tool_path_length",
            "max_tool_path_length",
            "mean_return",
            "min_return",
            "max_return",
        ]
        if self.tissue_force_threshold is not None:
            keys.append("tissue_force_violation_rate")
        return keys
