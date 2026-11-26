#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export WANDB_MODE=disabled SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages HYDRA_FULL_ERROR=1
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
COMMON="config=outputs/2026-11-05_train_BTM_baseline_prodmp_transformer/.hydra/config.yaml weights=wandb/offline-run-20261105_082823-6ptwb81q/files/best_model.pth stiffness_key=tissue_young_modulus seeds=[1,2] num_trajectories=-1"
# A: heavy FEM membrane, E from 0.1x to 100x of 38 (38 matches the springs' force at stiffness 90)
python scripts/stiffness_sweep.py $COMMON "young_moduli=[3.8,7.6,19,38,76,190,380,3800]" \
  "+scene_kwargs={tissue_mass:50,tissue_material:fem,tissue_poisson_ratio:0.45}" \
  hydra.run.dir=outputs/2026-11-07_BTM_fem_mass50_sweep
echo "EXIT A $? $(date)"
# B: material-only check, default mass
python scripts/stiffness_sweep.py $COMMON "young_moduli=[38,3800]" \
  "+scene_kwargs={tissue_material:fem,tissue_poisson_ratio:0.45}" \
  hydra.run.dir=outputs/2026-11-07_BTM_fem_mass0.05_check
echo "EXIT B $? $(date)"
