#!/bin/bash
# BTM version B v3 retrained with a checkpoint every 60 epochs (save_distance), to sweep checkpoints after the best one
# (change_logs/2026-11-16_btm_train_A_B_v3.md). Same config and seed as logs/run_btm_train_B_v3.sh.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export WANDB_MODE=disabled HYDRA_FULL_ERROR=1 SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
python scripts/train.py --config-name dummy +experiments/bimanual_tissue_manipulation=train_prodmp_transformer_mixed_E_input_v3 \
  wandb.entity=dummy wandb.project=dummy wandb.mode=offline save_distance=60 \
  hydra.run.dir=outputs/2026-11-17_train_BTM_B_v3_ckpt
echo "EXIT $? $(date)"
