#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export WANDB_MODE=disabled SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages HYDRA_FULL_ERROR=1
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
python scripts/stiffness_sweep.py \
  config=outputs/2026-11-08_train_BTM_fem_dart_baseline_prodmp_transformer/.hydra/config.yaml \
  weights=wandb/offline-run-20261108_040108-epatkmtc/files/best_model.pth \
  stiffness_key=tissue_young_modulus "young_moduli=[3.8,7.6,19,38,76,190,380,3800]" "seeds=[1,2]" num_trajectories=-1 \
  "+scene_kwargs={tissue_mass:50,tissue_material:fem,tissue_poisson_ratio:0.45}" \
  hydra.run.dir=outputs/2026-11-08_BTM_fem_dart_baseline_sweep
echo "EXIT $? $(date)"
