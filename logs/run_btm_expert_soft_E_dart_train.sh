#!/bin/bash
# Soft-E expert demos for BTM A/B training data: E 3.8-11 (x0.1-x0.29), the 150 training targets, 30-step Jacobian probe,
# DART noise 0.5 (as the training demos). Only successful episodes are written.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
OUT=data/bimanual_tissue_manipulation_fem_expert_soft_E
mkdir -p $OUT
for E in 3.8 5.4 7.6 11; do
  python scripts/record_btm_expert_demos.py --source-dir data/bimanual_tissue_manipulation_train --out-dir $OUT/E$E \
    --probe-steps 30 --action-noise 0.5 \
    --scene-kwargs "{\"tissue_mass\": 50, \"tissue_material\": \"fem\", \"tissue_young_modulus\": $E, \"tissue_poisson_ratio\": 0.45}" \
    > logs/btm_expert_soft_E_dart_train_E$E.log 2>&1 &
done
wait
echo "EXIT $(date)"
