#!/bin/bash
# Resume of logs/run_btm_A_sweep.sh, which was killed at 09:52 on 2026-11-13 after E 3.8 (seeds 1, 2) and 7.6 (seed 1).
# Runs the missing points into two more dirs; merge their episodes.csv with outputs/2026-11-13_BTM_A_sweep.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export WANDB_MODE=disabled SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages HYDRA_FULL_ERROR=1
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
run() { python scripts/stiffness_sweep.py \
  config=outputs/2026-11-12_train_BTM_A/.hydra/config.yaml \
  weights=wandb/offline-run-20261112_211656-bp55wku8/files/best_model.pth \
  stiffness_key=tissue_young_modulus num_trajectories=-1 num_parallel_envs=10 \
  "+scene_kwargs={tissue_mass:50,tissue_material:fem,tissue_poisson_ratio:0.45}" "$@"; }
run "young_moduli=[7.6]" "seeds=[2]" hydra.run.dir=outputs/2026-11-13_BTM_A_sweep_part2 || { echo "EXIT $? $(date)"; exit 1; }
run "young_moduli=[19,38,76,190,380,3800]" "seeds=[1,2]" hydra.run.dir=outputs/2026-11-13_BTM_A_sweep_part3
echo "EXIT $? $(date)"
