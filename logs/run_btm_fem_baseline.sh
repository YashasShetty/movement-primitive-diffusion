#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export WANDB_MODE=disabled SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages HYDRA_FULL_ERROR=1
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
python scripts/train.py --config-name dummy +experiments/bimanual_tissue_manipulation=train_prodmp_transformer \
  wandb.entity=dummy wandb.project=dummy wandb.mode=offline \
  train_trajectory_dir=bimanual_tissue_manipulation_fem_train val_trajectory_dir=bimanual_tissue_manipulation_fem_val \
  "+workspace_config.env_config.create_scene_kwargs={tissue_mass:50,tissue_material:fem,tissue_young_modulus:38,tissue_poisson_ratio:0.45}" \
  hydra.run.dir=outputs/2026-11-07_train_BTM_fem_baseline_prodmp_transformer
echo "EXIT $? $(date)"
