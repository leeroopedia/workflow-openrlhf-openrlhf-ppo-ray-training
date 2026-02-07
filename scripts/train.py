#!/usr/bin/env python3
"""
PPO Ray Training - Main Entry Point

Launches the full PPO RLHF training pipeline using Ray for distributed
orchestration, vLLM for fast generation, and DeepSpeed for training.

Usage:
    # Using OpenRLHF directly (recommended for production):
    python -m openrlhf.cli.train_ppo_ray --pretrain MODEL --reward_pretrain RM ...

    # Using this wrapper with YAML config:
    python scripts/train.py --config config/default.yaml

    # Override specific parameters:
    python scripts/train.py --config config/default.yaml \\
        --pretrain my-model --actor_learning_rate 1e-6

    # Hybrid engine mode (all models on same GPUs):
    python scripts/train.py --config config/experiments/hybrid_engine.yaml
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Config file
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file (e.g., config/default.yaml)",
    )

    # Ray and vLLM
    parser.add_argument("--actor_num_nodes", type=int, default=1)
    parser.add_argument("--actor_num_gpus_per_node", type=int, default=8)
    parser.add_argument("--ref_num_nodes", type=int, default=1)
    parser.add_argument("--ref_num_gpus_per_node", type=int, default=8)
    parser.add_argument("--reward_num_nodes", type=int, default=1)
    parser.add_argument("--reward_num_gpus_per_node", type=int, default=8)
    parser.add_argument("--critic_num_nodes", type=int, default=1)
    parser.add_argument("--critic_num_gpus_per_node", type=int, default=8)
    parser.add_argument("--colocate_actor_ref", action="store_true", default=False)
    parser.add_argument("--colocate_critic_reward", action="store_true", default=False)
    parser.add_argument("--colocate_all_models", action="store_true", default=False)

    # vLLM
    parser.add_argument("--vllm_num_engines", type=int, default=4)
    parser.add_argument("--vllm_tensor_parallel_size", type=int, default=1)
    parser.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.95)
    parser.add_argument("--vllm_enable_sleep", action="store_true", default=False)
    parser.add_argument("--vllm_sync_backend", type=str, default="nccl")
    parser.add_argument("--enable_prefix_caching", action="store_true", default=False)
    parser.add_argument("--enforce_eager", action="store_true", default=False)

    # Models
    parser.add_argument("--pretrain", type=str, default=None, help="HF model name or path")
    parser.add_argument("--reward_pretrain", type=str, default=None, help="Reward model name or path")
    parser.add_argument("--critic_pretrain", type=str, default=None, help="Critic model name or path")
    parser.add_argument("--remote_rm_url", type=str, default=None, help="Remote reward function URL/path")
    parser.add_argument("--save_path", type=str, default="./outputs/ppo_model")
    parser.add_argument("--ckpt_path", type=str, default="./ckpt/ppo_checkpoints")

    # Training
    parser.add_argument("--num_episodes", type=int, default=1)
    parser.add_argument("--max_epochs", type=int, default=1)
    parser.add_argument("--train_batch_size", type=int, default=128)
    parser.add_argument("--micro_train_batch_size", type=int, default=4)
    parser.add_argument("--rollout_batch_size", type=int, default=1024)
    parser.add_argument("--actor_learning_rate", type=float, default=5e-7)
    parser.add_argument("--critic_learning_rate", type=float, default=9e-6)
    parser.add_argument("--max_norm", type=float, default=1.0)
    parser.add_argument("--lr_warmup_ratio", type=float, default=0.03)

    # PPO
    parser.add_argument("--eps_clip", type=float, default=0.2)
    parser.add_argument("--value_clip", type=float, default=0.5)
    parser.add_argument("--init_kl_coef", type=float, default=0.01)
    parser.add_argument("--kl_target", type=float, default=None)
    parser.add_argument("--advantage_estimator", type=str, default="gae",
                        choices=["gae", "reinforce", "rloo", "reinforce_baseline", "group_norm", "dr_grpo"])
    parser.add_argument("--n_samples_per_prompt", type=int, default=1)
    parser.add_argument("--normalize_reward", action="store_true", default=False)

    # Generation
    parser.add_argument("--prompt_max_len", type=int, default=1024)
    parser.add_argument("--generate_max_len", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)

    # DeepSpeed
    parser.add_argument("--zero_stage", type=int, default=3)
    parser.add_argument("--param_dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    parser.add_argument("--gradient_checkpointing", action="store_true", default=False)
    parser.add_argument("--packing_samples", action="store_true", default=False)

    # Dataset
    parser.add_argument("--prompt_data", type=str, default=None)
    parser.add_argument("--input_key", type=str, default="input")
    parser.add_argument("--apply_chat_template", action="store_true", default=False)
    parser.add_argument("--max_samples", type=int, default=100000)

    # Logging
    parser.add_argument("--use_wandb", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default="openrlhf_train_ppo")
    parser.add_argument("--use_tensorboard", type=str, default=None)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--save_steps", type=int, default=-1)
    parser.add_argument("--eval_steps", type=int, default=-1)

    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main():
    args = parse_args()

    # Load config file if provided
    if args.config:
        from src.utils.config_loader import load_config, merge_args_with_config
        config = load_config(args.config)
        args = merge_args_with_config(args, config)

    logger.info("Starting PPO Ray Training")
    logger.info("  Model: %s", args.pretrain)
    logger.info("  Reward: %s", args.reward_pretrain or args.remote_rm_url)
    logger.info("  Save path: %s", args.save_path)

    # Delegate to OpenRLHF's train_ppo_ray for the actual training
    # This wrapper provides config file support and simplified CLI
    from openrlhf.cli.train_ppo_ray import train
    train(args)

    logger.info("Training completed. Model saved to %s", args.save_path)


if __name__ == "__main__":
    main()
