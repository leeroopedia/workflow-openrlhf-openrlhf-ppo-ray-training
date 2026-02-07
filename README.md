# OpenRLHF PPO Ray Training

> Train language models with Proximal Policy Optimization (PPO) using Ray distributed orchestration, vLLM inference acceleration, and DeepSpeed training optimization.

## Overview

### What is this?

This workflow implements the reinforcement learning stage of RLHF (Reinforcement Learning from Human Feedback). It takes a supervised fine-tuned language model and optimizes it using human preference signals from a reward model. The result is a model that generates responses more aligned with human preferences.

### Why use this?

Standard supervised fine-tuning can only teach a model to mimic existing data. PPO training enables the model to explore and discover response patterns that maximize human preference scores, going beyond what exists in the training data. This is the same approach used to align models like ChatGPT and Claude.

Without this workflow, you would need to manually coordinate four distributed model groups, manage GPU memory across training and inference phases, and implement the PPO algorithm with all its stabilization techniques -- a significant engineering effort.

### When to use this?

Use this workflow when you have:
- A supervised fine-tuned (SFT) language model as the starting point
- A trained reward model (or custom reward function) to score responses
- Multi-GPU infrastructure (minimum 8 GPUs recommended)

**Example use cases:**
- Aligning an instruction-tuned model with human preferences
- Training a model to produce more helpful, harmless, and honest responses
- Optimizing a model for specific quality metrics (math accuracy, code correctness, factual consistency)
- Fine-tuning with programmatic reward signals (REINFORCE++ mode)

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA 12.1+ with GPU support (8x A100/H100 recommended)
- A running Ray cluster (or will start one locally)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-openrlhf-openrlhf-ppo-ray-training.git
cd workflow-openrlhf-openrlhf-ppo-ray-training
pip install -r requirements.txt
```

For the full OpenRLHF installation (required for training):
```bash
pip install openrlhf[vllm]
```

### Basic Usage

```bash
# Hybrid engine mode (recommended for single-node, 8 GPUs)
bash scripts/train_hybrid.sh

# Multi-node (4 nodes, 32 GPUs)
bash scripts/train_multinode.sh

# REINFORCE++ with custom reward function (no critic needed)
bash scripts/train_reinforce.sh

# Using the Python entry point with config file
python scripts/train.py --config config/default.yaml \
    --pretrain your-sft-model \
    --reward_pretrain your-reward-model
```

---

## Project Structure

```
workflow-openrlhf-openrlhf-ppo-ray-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                    # Default hyperparameters
│   └── experiments/
│       └── hybrid_engine.yaml          # Hybrid engine preset
├── src/
│   ├── cluster/                        # Ray cluster & vLLM setup
│   │   ├── ray_setup.py                # Cluster init, placement groups
│   │   └── vllm_engines.py             # vLLM engine creation
│   ├── models/                         # Distributed model groups
│   │   ├── actor_group.py              # Policy model + RayActorGroup
│   │   ├── critic_group.py             # Value model
│   │   ├── reference_reward.py         # Frozen ref & reward models
│   │   └── losses.py                   # PPO policy & value losses
│   ├── experience/                     # Rollout experience pipeline
│   │   ├── experience_maker.py         # Experience generation orchestrator
│   │   ├── replay_buffer.py            # Experience storage & batching
│   │   └── kl_controller.py            # Adaptive KL coefficient
│   ├── training/                       # PPO training loop
│   │   └── ppo_trainer.py              # Single-controller PPO orchestrator
│   └── utils/                          # Shared utilities
│       ├── compute.py                  # KL, reward shaping, masked ops
│       └── config_loader.py            # YAML config loading
├── scripts/                            # Entry points & shell scripts
│   ├── train.py                        # Python CLI with config support
│   ├── train_hybrid.sh                 # Hybrid engine (1 node, 8 GPU)
│   ├── train_multinode.sh              # Multi-node (4 nodes, 32 GPU)
│   └── train_reinforce.sh             # REINFORCE++ with custom reward
└── tests/                              # Unit tests
    ├── test_losses.py
    ├── test_compute.py
    ├── test_kl_controller.py
    └── test_config.py
```

**Why this structure?**

The repository is organized by responsibility within the PPO training pipeline:
- **cluster/**: Infrastructure setup (Ray, vLLM) -- separated because it's orthogonal to the algorithm
- **models/**: Each model group (Actor, Critic, Reference, Reward) has its own module reflecting its distinct role
- **experience/**: The rollout pipeline is complex enough to warrant its own package
- **training/**: The orchestration logic that ties everything together
- **scripts/**: Multiple entry points for different deployment scenarios

---

## Configuration

### YAML Config Files

Configuration is managed through YAML files in `config/`. CLI arguments override config values.

```bash
# Use default config
python scripts/train.py --config config/default.yaml

# Override specific values
python scripts/train.py --config config/default.yaml \
    --pretrain my-model \
    --actor_learning_rate 1e-6
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `pretrain` | HuggingFace model path (SFT model) | Required |
| `reward_pretrain` | HuggingFace reward model path | Required |
| `actor_learning_rate` | Policy model learning rate | `5e-7` |
| `critic_learning_rate` | Value model learning rate | `9e-6` |
| `init_kl_coef` | KL penalty coefficient | `0.01` |
| `eps_clip` | PPO clipping range | `0.2` |
| `train_batch_size` | Global training batch size | `128` |
| `rollout_batch_size` | Prompts per rollout batch | `1024` |
| `n_samples_per_prompt` | Responses generated per prompt | `1` |
| `advantage_estimator` | Advantage method (gae/reinforce/rloo/group_norm) | `gae` |
| `vllm_num_engines` | Number of vLLM instances | `4` |
| `vllm_tensor_parallel_size` | GPUs per vLLM engine | `1` |
| `colocate_all_models` | Share GPUs across all models | `false` |
| `zero_stage` | DeepSpeed ZeRO stage | `3` |

---

## Detailed Usage

### Execution Flow

The PPO training pipeline follows a 7-step cycle:

```
┌─────────────────────────────────────────────────────────┐
│ Step 1: Initialize Ray Cluster & Placement Groups       │
│   Configure GPU allocation for each model group         │
├─────────────────────────────────────────────────────────┤
│ Step 2: Create vLLM Inference Engines                   │
│   Fast text generation with PagedAttention              │
├─────────────────────────────────────────────────────────┤
│ Step 3: Initialize Distributed Model Groups             │
│   Actor, Critic, Reference, Reward with DeepSpeed ZeRO  │
├─────────────────────────────────────────────────────────┤
│ ┌─────────────────────────────────────────────────────┐ │
│ │ Step 4: Generate Rollout Experiences                │ │
│ │   vLLM generates → Reward scores → Critic values    │ │
│ ├─────────────────────────────────────────────────────┤ │
│ │ Step 5: Compute Advantages & Train (PPO)            │ │
│ │   GAE advantages → Actor/Critic gradient updates    │ │
│ ├─────────────────────────────────────────────────────┤ │
│ │ Step 6: Sync Weights to vLLM                        │ │
│ │   NCCL broadcast from DeepSpeed → vLLM engines      │ │
│ └───────────────── Loop until done ───────────────────┘ │
├─────────────────────────────────────────────────────────┤
│ Step 7: Save Trained Models                             │
│   HuggingFace format checkpoint                         │
└─────────────────────────────────────────────────────────┘
```

### Deployment Modes

**Hybrid Engine (Single Node)**
All four models share the same GPUs. vLLM and DeepSpeed alternate using GPU memory via sleep/wake scheduling. Most memory-efficient option.

```bash
--colocate_all_models --vllm_enable_sleep --deepspeed_enable_sleep
```

**Dedicated GPUs (Multi-Node)**
Each model group gets its own set of GPUs. Maximizes throughput at the cost of more hardware.

```bash
--actor_num_nodes 1 --ref_num_nodes 1 --reward_num_nodes 1 --critic_num_nodes 1
```

**REINFORCE++ (No Critic)**
Uses reward baseline instead of learned value function. Requires multiple samples per prompt but eliminates the critic model entirely.

```bash
--advantage_estimator reinforce_baseline --n_samples_per_prompt 8
```

### Advantage Estimators

| Estimator | Description | Requires Critic |
|-----------|-------------|-----------------|
| `gae` | Generalized Advantage Estimation (standard PPO) | Yes |
| `reinforce` | REINFORCE with baseline subtraction | No |
| `reinforce_baseline` | REINFORCE++ per-prompt mean baseline | No |
| `rloo` | Leave-one-out baseline | No |
| `group_norm` | GRPO group normalization | No |
| `dr_grpo` | Dr. GRPO (improved GRPO) | No |

---

## Development

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_losses.py -v
```

### Code Style

The project follows standard Python conventions:
- Type hints on all function signatures
- Google-style docstrings
- Module-level docstrings explaining purpose

---

## Architecture

### Four-Model PPO Architecture

PPO RLHF training requires four models working together:

| Model | Role | Trainable | Purpose |
|-------|------|-----------|---------|
| **Actor** (Policy) | Generates responses | Yes | The model being optimized |
| **Critic** (Value) | Estimates state values | Yes | Enables GAE advantage estimation |
| **Reference** | Provides KL anchor | No | Prevents policy collapse |
| **Reward** | Scores responses | No | Provides the learning signal |

### Weight Synchronization

After each PPO training step, the updated Actor weights must be transferred to the vLLM inference engines for the next generation round. This uses NCCL broadcast for multi-node setups or CUDA IPC for single-node configurations.

### Memory Management

The hybrid engine mode enables training on fewer GPUs by time-sharing memory:
1. **Generation phase**: vLLM engines are awake, DeepSpeed models sleep
2. **Training phase**: DeepSpeed models are awake, vLLM engines sleep

---

## References

- [OpenRLHF Repository](https://github.com/OpenRLHF/OpenRLHF) - Source implementation
- [Schulman et al., 2017 - Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- [Ziegler et al., 2019 - Fine-Tuning Language Models from Human Preferences](https://arxiv.org/abs/1909.08593)
- [Ray Documentation](https://docs.ray.io) - Distributed computing framework
- [vLLM Documentation](https://docs.vllm.ai) - Fast LLM inference engine
- [DeepSpeed Documentation](https://www.deepspeed.ai/docs) - Training optimization library

---

## License

This project is based on [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF), licensed under the Apache License 2.0.
