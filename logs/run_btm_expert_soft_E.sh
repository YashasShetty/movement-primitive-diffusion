#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
OUT=outputs/2026-11-08_BTM_expert_soft_E
mkdir -p $OUT
for E in 3.8 7.6 19 38; do
  python scripts/record_btm_expert_demos.py --source-dir data/bimanual_tissue_manipulation_fem_val --out-dir $OUT/E$E \
    --scene-kwargs "{\"tissue_mass\": 50, \"tissue_material\": \"fem\", \"tissue_young_modulus\": $E, \"tissue_poisson_ratio\": 0.45}" \
    > $OUT/E$E.log 2>&1 &
done
wait
echo "EXIT $(date)"
