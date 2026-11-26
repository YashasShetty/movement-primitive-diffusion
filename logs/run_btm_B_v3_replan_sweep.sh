#!/bin/bash
# Step 2 (change_logs/2026-11-23_btm_task_change_checks.md): B v3 final checkpoint, replanning every 4 or 8 steps
# (t_act; trained and swept so far with t_act 12 = t_pred) at E 3.8 and 7.6, seeds 1 and 2.
R=/home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export WANDB_MODE=disabled SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages HYDRA_FULL_ERROR=1
cd $R
echo "start $(date)"
for TACT in 4 8; do
  for E in 3.8 7.6; do
    OUT=outputs/2026-11-23_BTM_B_v3_replan_sweep/tact$TACT/E$E
    [ "$(cat $OUT/summary.csv 2>/dev/null | wc -l)" = 3 ] && { echo "skip t_act $TACT E $E"; continue; }
    python scripts/stiffness_sweep.py \
      config=outputs/2026-11-16_train_BTM_B_v3/.hydra/config.yaml \
      weights=wandb/offline-run-20261116_193415-89ikiye1/files/model_last_epoch.pth \
      stiffness_key=tissue_young_modulus num_trajectories=-1 num_parallel_envs=10 \
      "+scene_kwargs={tissue_mass:50,tissue_material:fem,tissue_poisson_ratio:0.45}" \
      "+to_change.t_act=$TACT" "young_moduli=[$E]" "seeds=[1,2]" hydra.run.dir=$OUT || { echo "EXIT $? at t_act $TACT E $E $(date)"; exit 1; }
    echo "done t_act $TACT E $E $(date)"
  done
done
echo "EXIT 0 $(date)"
