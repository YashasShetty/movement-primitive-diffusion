#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export HYDRA_FULL_ERROR=1 WANDB_MODE=disabled SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
python scripts/estimator_confounder_replay.py --rollout data/grasp_lift_touch_rollouts/B_last_wide_150_15000_seed101/rollout_00493 \
  --young-modulus 1497.8 --out-dir /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion/outputs/2026-12-16_glt_estimator_confounders/step0
echo "EXIT $? $(date)"
