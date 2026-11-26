#!/bin/bash
# Reduced stiffness sweep (E 3.8, 7.6, 38; seeds 1, 2) of the B v3 checkpoints given as arguments (epochs, e.g. 120 240),
# from the deterministic retrain logs/run_btm_train_B_v3_ckpt.sh. Diagnostic only: is B v3's E 38 dip stable over
# training? (change_logs/2026-11-16_btm_train_A_B_v3.md). Waits for the retrain to end. Skips finished points.
R=/home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
while systemctl --user is-active -q btm-train-B-v3-ckpt; do sleep 60; done
grep -a -q "EXIT 0" $R/logs/train_BTM_B_v3_ckpt.log || { echo "training did not exit 0; EXIT 1 $(date)"; exit 1; }
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export WANDB_MODE=disabled SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages HYDRA_FULL_ERROR=1
cd $R
echo "start $(date)"
for EP in "$@"; do
  W=wandb/offline-run-20261117_092220-4z520p50/files/model_epoch_$(printf %03d $EP).pth
  for E in 3.8 7.6 38; do
    OUT=outputs/2026-11-17_BTM_B_v3_ckpt_sweep/epoch$EP/E$E
    [ "$(cat $OUT/summary.csv 2>/dev/null | wc -l)" = 3 ] && { echo "skip epoch $EP E $E"; continue; }
    python scripts/stiffness_sweep.py config=outputs/2026-11-17_train_BTM_B_v3_ckpt/.hydra/config.yaml weights=$W \
      stiffness_key=tissue_young_modulus num_trajectories=-1 num_parallel_envs=10 \
      "+scene_kwargs={tissue_mass:50,tissue_material:fem,tissue_poisson_ratio:0.45}" \
      "young_moduli=[$E]" "seeds=[1,2]" hydra.run.dir=$OUT || { echo "EXIT $? at epoch $EP E $E $(date)"; exit 1; }
    echo "done epoch $EP E $E $(date)"
  done
done
echo "EXIT 0 $(date)"
