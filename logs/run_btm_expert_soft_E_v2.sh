#!/bin/bash
# Soft-E expert demos v2 (change_logs/2026-11-13_btm_expert_mpc.md): portfolio expert (jacobian, dmc, pd2, pd; first
# attempt under the strain cap 4.555 is written), DART noise 0.5, on the 290 training targets, 4 soft E in parallel.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
OUT=data/bimanual_tissue_manipulation_fem_expert_soft_E_v2
mkdir -p $OUT
for E in 3.8 5.4 7.6 11; do
  python scripts/record_btm_expert_demos.py --source-dir data/bimanual_tissue_manipulation_train --out-dir $OUT/E$E \
    --controllers jacobian,dmc,pd2,pd --strain-cap 4.555 --probe-steps 30 --action-noise 0.5 \
    --scene-kwargs "{\"tissue_mass\": 50, \"tissue_material\": \"fem\", \"tissue_young_modulus\": $E, \"tissue_poisson_ratio\": 0.45}" \
    > $OUT/E$E.log 2>&1 &
done
wait
echo "EXIT $(date)"
