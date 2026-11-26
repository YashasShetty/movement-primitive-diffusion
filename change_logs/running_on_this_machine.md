#Activating the pyenv
conda activate mpd

#First, the variable needs to be set
export HYDRA_FULL_ERROR=1
export SOFA_ROOT=/home/yashas/Desktop/RL_RAS/sofa_env/SOFA
export PYTHONPATH=/home/yashas/Desktop/RL_RAS/sofa_env:$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages


#Command for running the script is
WANDB_MODE=disabled python scripts/train.py --config-name dummy +experiments/obstacle_avoidance=train_prodmp_transformer wandb.entity=dummy wandb.project=dummy wandb.mode=offline

