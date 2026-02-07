#!/bin/bash
# PPO Ray Training - REINFORCE++ with Custom Reward Function
#
# Uses REINFORCE++ advantage estimation (no critic needed) with a custom
# reward function. This is the setup used for math reasoning training
# and other scenarios with programmatic reward signals.
#
# Requirements:
#   - 1 node with 8 GPUs
#   - A custom reward function script
#
# Usage:
#   bash scripts/train_reinforce.sh

set -x

python -m openrlhf.cli.train_ppo_ray \
    --actor_num_nodes 1 \
    --actor_num_gpus_per_node 8 \
    --ref_num_nodes 1 \
    --ref_num_gpus_per_node 8 \
    --colocate_actor_ref \
    --vllm_num_engines 2 \
    --vllm_tensor_parallel_size 2 \
    --pretrain OpenRLHF/Llama-3-8b-sft-mixture \
    --remote_rm_url examples/python/reward_func.py \
    --save_path ./outputs/ppo_reinforce \
    --ckpt_path ./ckpt/ppo_reinforce \
    --save_hf_ckpt \
    --train_batch_size 128 \
    --rollout_batch_size 512 \
    --n_samples_per_prompt 8 \
    --max_epochs 1 \
    --prompt_max_len 1024 \
    --generate_max_len 2048 \
    --max_samples 50000 \
    --zero_stage 3 \
    --param_dtype bf16 \
    --actor_learning_rate 1e-6 \
    --init_kl_coef 0.001 \
    --advantage_estimator reinforce_baseline \
    --prompt_data your-dataset-here \
    --input_key input \
    --label_key answer \
    --gradient_checkpointing \
    --packing_samples \
    --vllm_sync_backend nccl \
    --enforce_eager \
    --temperature 0.7
