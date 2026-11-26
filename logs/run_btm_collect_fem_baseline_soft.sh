#!/bin/bash
# 300 extra rollouts of the FEM-trained BTM baseline at soft E, log-uniform 3.8-19 (x0.1-x0.5), to thicken the soft end of the A/B data.
# For the BTM stiffness estimator and the A/B training data.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export WANDB_MODE=disabled SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA HYDRA_FULL_ERROR=1
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
python scripts/collect_rollouts.py \
  config=outputs/2026-11-08_train_BTM_fem_dart_baseline_prodmp_transformer/.hydra/config.yaml \
  weights=wandb/offline-run-20261108_040108-epatkmtc/files/best_model.pth \
  trajectory_dir=data/bimanual_tissue_manipulation_fem_rollouts/baseline_soft_3.8_19_seed101 \
  scene_stiffness_key=tissue_young_modulus target_trajectory_dir=bimanual_tissue_manipulation_fem_dart_train \
  "young_modulus_range=[3.8,19]" num_rounds=10 num_parallel_envs=15 episodes_per_env=2 seed=101 \
  hydra.run.dir=outputs/2026-11-12_BTM_collect_fem_baseline_soft
echo "EXIT $? $(date)"
