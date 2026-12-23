#!/bin/bash
# Closed-loop version C and the baseline on the step 1 confounder grid (same seeds as B). Resumable per cell.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export HYDRA_FULL_ERROR=1 WANDB_MODE=disabled SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
set -e
SETTINGS="default attach_stiff_x0.25 attach_stiff_x0.5 attach_stiff_x2 attach_stiff_x4 attach_area_small attach_area_large damping_x2 scale_x0.9 scale_x1.1 poisson_0.3 poisson_0.45"
python scripts/estimator_confounder_rollouts.py \
  --config outputs/2026-10-31_train_B_train_prodmp_transformer_mixed_E_input/.hydra/config.yaml \
  --weights wandb/offline-run-20261031_071013-tdrvm7wh/files/model_last_epoch.pth \
  --estimator-path outputs/2026-11-04_stiffness_estimator/estimator.npz --estimator-noise 2.0 \
  --out-dir data/grasp_lift_touch_rollouts/estimator_confounders_C \
  --young-moduli 375 1500 6000 --settings $SETTINGS
python scripts/estimator_confounder_rollouts.py \
  --config outputs/2026-10-17/14-50-35/.hydra/config.yaml \
  --weights wandb/offline-run-20261017_145215-qw2keiph/files/best_model.pth \
  --out-dir data/grasp_lift_touch_rollouts/estimator_confounders_baseline \
  --young-moduli 375 1500 6000 --settings $SETTINGS
echo "EXIT $? $(date)"
