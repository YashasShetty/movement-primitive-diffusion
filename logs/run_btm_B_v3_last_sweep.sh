#!/bin/bash
# Stiffness sweep of BTM B v3, final checkpoint model_last_epoch.pth (epoch 366) of the first run (change_logs/2026-11-16_btm_train_A_B_v3.md). Waits for the training unit to end, then
# runs one output dir per E (skips E whose summary.csv has both seeds, so it can be rerun after a kill); merge afterwards.
R=/home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
while systemctl --user is-active -q btm-train-B-v3; do sleep 60; done
grep -a -q "EXIT 0" $R/logs/train_BTM_B_v3.log || { echo "training did not exit 0; EXIT 1 $(date)"; exit 1; }
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export WANDB_MODE=disabled SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages HYDRA_FULL_ERROR=1
cd $R
echo "start $(date)"
for E in 3.8 7.6 19 38 76 190 380 3800; do
  OUT=outputs/2026-11-17_BTM_B_v3_last_sweep/E$E
  [ "$(cat $OUT/summary.csv 2>/dev/null | wc -l)" = 3 ] && { echo "skip E $E"; continue; }  # header + 2 seeds
  python scripts/stiffness_sweep.py \
    config=outputs/2026-11-16_train_BTM_B_v3/.hydra/config.yaml \
    weights=wandb/offline-run-20261116_193415-89ikiye1/files/model_last_epoch.pth \
    stiffness_key=tissue_young_modulus num_trajectories=-1 num_parallel_envs=10 \
    "+scene_kwargs={tissue_mass:50,tissue_material:fem,tissue_poisson_ratio:0.45}" \
    "young_moduli=[$E]" "seeds=[1,2]" hydra.run.dir=$OUT || { echo "EXIT $? at E $E $(date)"; exit 1; }
  echo "done E $E $(date)"
done
echo "EXIT 0 $(date)"
