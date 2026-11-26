#!/bin/bash
# Static feasibility ceiling (change_logs/2026-11-18_btm_static_ceiling.md): the 89 val targets at E 3.8 and 7.6,
# 3 shards per E in parallel.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
OUT=outputs/2026-11-18_BTM_static_ceiling
mkdir -p $OUT
for E in 3.8 7.6; do
  for k in 0 1 2; do
    python scripts/btm_static_ceiling.py --source-dir data/bimanual_tissue_manipulation_fem_val --out-dir $OUT/E$E/shard$k \
      --jacobian data/bimanual_tissue_manipulation_fem_expert_soft_E_v2/E$E/jacobian.npy \
      --scene-kwargs "{\"tissue_mass\": 50, \"tissue_material\": \"fem\", \"tissue_young_modulus\": $E, \"tissue_poisson_ratio\": 0.45}" \
      --shard $k --num-shards 3 > $OUT/E${E}_shard$k.log 2>&1 &
  done
done
wait
echo "EXIT $(grep -c '^EXIT 0' $OUT/E*_shard*.log | awk -F: '{s+=$2} END {print (s==6 ? 0 : 1)}') $(date)"
