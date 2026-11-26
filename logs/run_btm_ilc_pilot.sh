#!/bin/bash
# ILC expert pilot (change_logs/2026-11-18_btm_ilc_expert.md): the 89 val targets at E 3.8, noise-free, offset update,
# 3 shards in parallel.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
OUT=outputs/2026-11-18_BTM_ilc_pilot_E3.8
mkdir -p $OUT
for k in 0 1 2; do
  python scripts/ilc_btm_expert.py --source-dir data/bimanual_tissue_manipulation_fem_val --out-dir $OUT/shard$k \
    --step-responses data/bimanual_tissue_manipulation_fem_expert_soft_E_v2/E3.8/step_responses.npz \
    --scene-kwargs '{"tissue_mass": 50, "tissue_material": "fem", "tissue_young_modulus": 3.8, "tissue_poisson_ratio": 0.45}' \
    --trials 10 --shard $k --num-shards 3 > $OUT/shard$k.log 2>&1 &
done
wait
echo "EXIT $(grep -c '^EXIT 0' $OUT/shard*.log | awk -F: '{s+=$2} END {print (s==3 ? 0 : 1)}') $(date)"
