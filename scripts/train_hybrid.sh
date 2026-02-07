#!/bin/bash
# PPO Ray Training - Hybrid Engine Mode
#
# This script runs PPO training with all models colocated on the same GPUs.
# The hybrid engine uses vLLM sleep mode and DeepSpeed sleep mode to share
# GPU memory between training and inference phases.
#
# Requirements:
#   - 1 node with 8 GPUs (A100 80GB recommended)
#   - Ray cluster running (or will start locally)
#   - OpenRLHF installed: pip install openrlhf[vllm]
#
# Usage:
#   bash scripts/train_hybrid.sh

set -x

python -m openrlhf.cli.train_ppo_ray \
    --ref_num_nodes 1 \
    --ref_num_gpus_per_node 8 \
    --reward_num_nodes 1 \
    --reward_num_gpus_per_node 8 \
    --critic_num_nodes 1 \
    --critic_num_gpus_per_node 8 \
    --actor_num_nodes 1 \
    --actor_num_gpus_per_node 8 \
    --vllm_num_engines 4 \
    --vllm_tensor_parallel_size 2 \
    --colocate_all_models \
    --vllm_gpu_memory_utilization 0.5 \
    --pretrain OpenRLHF/Llama-3-8b-sft-mixture \
    --reward_pretrain OpenRLHF/Llama-3-8b-rm-700k \
    --save_path ./outputs/ppo_hybrid \
    --ckpt_path ./ckpt/ppo_hybrid \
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
    --packing_samples \
    --vllm_sync_backend nccl \
    --enforce_eager \
    --vllm_enable_sleep \
    --deepspeed_enable_sleep \
    --use_dynamic_batch \
    --train_max_tokens_per_gpu 16384
