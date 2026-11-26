#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export WANDB_MODE=offline SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages HYDRA_FULL_ERROR=1
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
python scripts/train.py --config-name dummy +experiments/bimanual_tissue_manipulation=train_prodmp_transformer \
  wandb.entity=dummy wandb.project=dummy wandb.mode=offline \
  hydra.run.dir=outputs/2026-11-05_train_BTM_baseline_prodmp_transformer
echo "EXIT $? $(date)"
