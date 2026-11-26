#!/bin/bash
# Step 1 of the 90%-at-soft-E plan (change_logs/2026-11-23_btm_task_change_checks.md):
#  (a) static ceiling with the pan limit widened to +-75 deg, E 3.8 and 7.6, 3 shards each;
#  (b) DMC episodes of 250 steps (success read at 150 / 200 / 250) at pan +-45 and +-75, E 3.8 and 7.6.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
OUT=outputs/2026-11-23_BTM_task_change_checks
mkdir -p $OUT
scene() { echo "{\"tissue_mass\": 50, \"tissue_material\": \"fem\", \"tissue_young_modulus\": $1, \"tissue_poisson_ratio\": 0.45, \"gripper_pan_limit\": $2}"; }
for E in 3.8 7.6; do
  for k in 0 1 2; do
    python scripts/btm_static_ceiling.py --source-dir data/bimanual_tissue_manipulation_fem_val --out-dir $OUT/ceiling_pan75/E$E/shard$k \
      --jacobian data/bimanual_tissue_manipulation_fem_expert_soft_E_v2/E$E/jacobian.npy --scene-kwargs "$(scene $E 75)" \
      --shard $k --num-shards 3 > $OUT/ceiling_pan75_E${E}_shard$k.log 2>&1 &
  done
done
wait
echo "ceiling done $(date)"
for PAN in 45 75; do
  for E in 3.8 7.6; do
    python scripts/ilc_btm_expert.py --source-dir data/bimanual_tissue_manipulation_fem_val --out-dir $OUT/dmc250_pan$PAN/E$E \
      --step-responses data/bimanual_tissue_manipulation_fem_expert_soft_E_v2/E$E/step_responses.npz --scene-kwargs "$(scene $E $PAN)" \
      --trials 0 --max-steps 250 > $OUT/dmc250_pan${PAN}_E$E.log 2>&1 &
  done
done
wait
n=$(grep -c '^EXIT 0' $OUT/*.log | awk -F: '{s+=$2} END {print s}')
echo "EXIT $([ "$n" = 10 ] && echo 0 || echo 1) ($n of 10 processes) $(date)"
