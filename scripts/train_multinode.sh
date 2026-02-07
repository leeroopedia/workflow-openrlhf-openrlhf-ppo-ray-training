#!/bin/bash
# PPO Ray Training - Multi-Node Configuration
#
# This script runs PPO training distributed across 4 nodes (32 GPUs total).
# Each model group gets its own set of GPUs for maximum throughput.
#
# Requirements:
#   - 4 nodes with 8 GPUs each (A100/H100 recommended)
#   - Ray cluster started across all nodes
#   - OpenRLHF installed on all nodes
#
# To start Ray cluster:
#   Head node:  ray start --head --port=6379
#   Workers:    ray start --address=HEAD_IP:6379
#
# Usage:
#   RAY_ADDRESS=auto bash scripts/train_multinode.sh

set -x

python -m openrlhf.cli.train_ppo_ray \
    --actor_num_nodes 1 \
    --actor_num_gpus_per_node 8 \
    --ref_num_nodes 1 \
    --ref_num_gpus_per_node 8 \
    --reward_num_nodes 1 \
    --reward_num_gpus_per_node 8 \
    --critic_num_nodes 1 \
    --critic_num_gpus_per_node 8 \
    --vllm_num_engines 4 \
    --vllm_tensor_parallel_size 2 \
    --pretrain OpenRLHF/Llama-3-8b-sft-mixture \
    --reward_pretrain OpenRLHF/Llama-3-8b-rm-700k \
    --save_path ./outputs/ppo_multinode \
    --ckpt_path ./ckpt/ppo_multinode \
    --save_hf_ckpt \
    --train_batch_size 128 \
    --rollout_batch_size 1024 \
    --n_samples_per_prompt 1 \
    --max_epochs 1 \
    --prompt_max_len 1024 \
    --generate_max_len 1024 \
    --max_samples 100000 \
    --zero_stage 3 \
    --param_dtype bf16 \
    --actor_learning_rate 5e-7 \
    --critic_learning_rate 9e-6 \
    --init_kl_coef 0.01 \
    --prompt_data OpenRLHF/prompt-collection-v0.1 \
    --input_key context_messages \
    --apply_chat_template \
    --normalize_reward \
    --gradient_checkpointing \
    --vllm_sync_backend nccl
