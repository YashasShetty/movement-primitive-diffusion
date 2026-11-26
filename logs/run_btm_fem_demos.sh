#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
SCENE='{"tissue_mass": 50, "tissue_material": "fem", "tissue_young_modulus": 38, "tissue_poisson_ratio": 0.45}'
python scripts/record_btm_expert_demos.py --source-dir data/bimanual_tissue_manipulation_val --out-dir data/bimanual_tissue_manipulation_fem_val --scene-kwargs "$SCENE" > logs/demos_BTM_fem_val.log 2>&1 &
python scripts/record_btm_expert_demos.py --source-dir data/bimanual_tissue_manipulation_train --out-dir data/bimanual_tissue_manipulation_fem_train --num 150 --scene-kwargs "$SCENE" > logs/demos_BTM_fem_train.log 2>&1
wait
echo "EXIT $(date)"
