#!/bin/bash
# BTM version B v2 on the FEM membrane (change_logs/2026-11-14_btm_train_A_B_v2.md)
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export WANDB_MODE=disabled HYDRA_FULL_ERROR=1 SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
python scripts/train.py --config-name dummy +experiments/bimanual_tissue_manipulation=train_prodmp_transformer_mixed_E_input_v2 \
  wandb.entity=dummy wandb.project=dummy wandb.mode=offline \
  hydra.run.dir=outputs/2026-11-14_train_BTM_B_v2
echo "EXIT $? $(date)"
