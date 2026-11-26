#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export WANDB_MODE=disabled SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages HYDRA_FULL_ERROR=1
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
python scripts/stiffness_sweep.py \
  config=outputs/2026-11-05_train_BTM_baseline_prodmp_transformer/.hydra/config.yaml \
  weights=wandb/offline-run-20261105_082823-6ptwb81q/files/best_model.pth \
  stiffness_key=tissue_stiffness "young_moduli=[9,18,45,90,180,450,900,9000]" "seeds=[1,2]" num_trajectories=-1 \
  "+scene_kwargs={tissue_mass:50}" hydra.run.dir=outputs/2026-11-06_BTM_mass50_stiffness_sweep
echo "EXIT $? $(date)"
