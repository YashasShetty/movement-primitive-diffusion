#!/bin/bash
# Tests 2 and 3 (A vs B, closed loop). Resumable: cells with a done.json are skipped.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate mpd
export HYDRA_FULL_ERROR=1 WANDB_MODE=disabled SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages
cd /home/yashas/Desktop/RL_RAS/movement-primitive-diffusion
set -e
OUT=data/grasp_lift_touch_rollouts/e_input_closed_loop
CA=outputs/2026-10-31_train_A_train_prodmp_transformer_mixed_E/.hydra/config.yaml
WA=wandb/offline-run-20261031_203546-x0bi9j89/files/best_model.pth
CB=outputs/2026-10-31_train_B_train_prodmp_transformer_mixed_E_input/.hydra/config.yaml
WB=wandb/offline-run-20261031_071013-tdrvm7wh/files/model_last_epoch.pth
ES="150 375 750 1500 3000 6000 15000"
# Test 2: A best and B last at the true E
python scripts/e_input_closed_loop.py --name B_last --config $CB --weights $WB --out-dir $OUT --true-E $ES
python scripts/e_input_closed_loop.py --name A_best --config $CA --weights $WA --out-dir $OUT --true-E $ES
# Test 3: B last with a wrong E input (1500 at true 1500 = repeat check of the true-E cell)
python scripts/e_input_closed_loop.py --name B_last --config $CB --weights $WB --out-dir $OUT --true-E 1500 --input-E 150 375 1500 6000 15000
python scripts/e_input_closed_loop.py --name B_last --config $CB --weights $WB --out-dir $OUT --true-E 375 --input-E 150 1500 6000 15000
python scripts/e_input_closed_loop.py --name B_last --config $CB --weights $WB --out-dir $OUT --true-E 6000 --input-E 150 375 1500 15000
echo "EXIT $? $(date)"
