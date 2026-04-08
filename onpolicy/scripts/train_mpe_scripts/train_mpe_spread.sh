#!/bin/sh
env="MPE"
scenario="simple_reference"
num_landmarks=3
num_agents=2
algo="rmappo" 
exp="check"
seed_max=3

# --- 核心修复：将 PYTHONPATH 指向 onpolicy 的父目录 ---
# 根据你之前的 ls 结果，/data1/yangqinze/benchmark/arg_mappo/onpolicy 目录下就是代码
# 所以 PYTHONPATH 应该指向 /data1/yangqinze/benchmark/arg_mappo
export PYTHONPATH=/data1/yangqinze/benchmark/arg_mappo:$PYTHONPATH

echo "env is ${env}, scenario is ${scenario}, algo is ${algo}, exp is ${exp}, max seed is ${seed_max}"
for seed in `seq ${seed_max}`;
do
    echo "seed is ${seed}:"
    CUDA_VISIBLE_DEVICES=1 python "/data1/yangqinze/benchmark/arg_mappo/onpolicy/scripts/train/train_mpe.py" \
        --env_name ${env} \
        --algorithm_name ${algo} \
        --experiment_name ${exp} \
        --scenario_name ${scenario} \
        --num_agents ${num_agents} \
        --num_landmarks ${num_landmarks} \
        --seed ${seed} \
        --n_training_threads 1 \
        --n_rollout_threads 128 \
        --num_mini_batch 1 \
        --episode_length 25 \
        --num_env_steps 2000000 \
        --ppo_epoch 10 \
        --use_ReLU \
        --gain 0.01 \
        --lr 7e-4 \
        --critic_lr 7e-4 \
        --wandb_name "MPE" \
        --user_name "820834523-"
done