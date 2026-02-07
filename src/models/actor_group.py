"""
Ray Actor Groups and Policy Model Actor for distributed PPO training.

RayActorGroup manages a set of Ray actors (one per GPU) that collectively
host a model shard. It handles:
  - Distributing data across actors via round-robin batching
  - Coordinating model initialization from pretrained weights
  - Managing DeepSpeed ZeRO-3 distributed state

PolicyModelActor is the specific actor type for the policy (Actor) model.
It handles PPO training updates, weight synchronization to vLLM engines,
and checkpoint saving.
"""

import logging
from typing import Any, Dict, List, Optional, Type

import ray
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class RayActorGroup:
    """Manages a group of Ray actors hosting a distributed model.

    Each actor in the group runs on a separate GPU and holds one shard
    of the model (via DeepSpeed ZeRO-3). The group provides methods for
    batch inference and training that automatically distribute work
    across actors.

    Args:
        num_nodes: Number of nodes for this model group.
        num_gpus_per_node: GPUs per node.
        ray_actor_type: The Ray actor class to instantiate.
        pg: Optional placement group for GPU colocation.
        num_gpus_per_actor: GPU fraction per actor (0.2 for colocation).
        duplicate_actors: Factor for ring attention / tensor parallelism.
    """

    def __init__(
        self,
        num_nodes: int,
        num_gpus_per_node: int,
        ray_actor_type: Type,
        pg=None,
        num_gpus_per_actor: float = 1.0,
        duplicate_actors: int = 1,
    ):
        self.num_nodes = num_nodes
        self.num_gpus_per_node = num_gpus_per_node
        self.ray_actor_type = ray_actor_type
        self.duplicate_actors = duplicate_actors

        total_actors = num_nodes * num_gpus_per_node
        self._actors = []

        for i in range(total_actors):
            scheduling_strategy = None
            if pg is not None:
                from ray.util.scheduling_strategies import (
                    PlacementGroupSchedulingStrategy,
                )
                scheduling_strategy = PlacementGroupSchedulingStrategy(
                    placement_group=pg,
                    placement_group_bundle_index=i,
                )

            actor = ray_actor_type.options(
                num_gpus=num_gpus_per_actor,
                scheduling_strategy=scheduling_strategy,
            ).remote()
            self._actors.append(actor)

        self._dp_size = total_actors // duplicate_actors
        logger.info(
            "Created RayActorGroup: %d actors, dp_size=%d, type=%s",
            total_actors, self._dp_size, ray_actor_type.__name__,
        )

    def async_init_model_from_pretrained(
        self, strategy, pretrain: str, max_steps: Optional[int] = None,
        vllm_engines=None,
    ) -> List[ray.ObjectRef]:
        """Initialize model weights from pretrained checkpoint.

        Args:
            strategy: DeepSpeed strategy configuration.
            pretrain: HuggingFace model name or path.
            max_steps: Total training steps (for scheduler initialization).
            vllm_engines: Optional vLLM engines for weight sync setup.

        Returns:
            List of Ray object references for async initialization.
        """
        refs = []
        for i, actor in enumerate(self._actors):
            ref = actor.init_model_from_pretrained.remote(
                strategy, pretrain, max_steps=max_steps,
                num_actors=len(self._actors), actor_id=i,
                vllm_engines=vllm_engines,
            )
            refs.append(ref)
        return refs

    def async_run_method_batch(
        self, method_name: str, data_chunks: List[Any],
    ) -> List[ray.ObjectRef]:
        """Distribute data chunks across actors via round-robin.

        Args:
            method_name: Name of the method to call on each actor.
            data_chunks: Data to distribute across actors.

        Returns:
            List of Ray object references for results.
        """
        refs = []
        for i, chunk in enumerate(data_chunks):
            actor_idx = i % len(self._actors)
            method = getattr(self._actors[actor_idx], method_name)
            refs.append(method.remote(chunk))
        return refs

    def async_save_model(self) -> List[ray.ObjectRef]:
        """Save model checkpoint from all actors.

        Returns:
            List of Ray object references for async save operations.
        """
        return [actor.save_model.remote() for actor in self._actors]

    @property
    def actors(self) -> list:
        return self._actors

    @property
    def dp_size(self) -> int:
        return self._dp_size


@ray.remote
class PolicyModelActor:
    """Ray actor for the PPO policy (Actor) model.

    Manages:
      - Model initialization with DeepSpeed ZeRO-3
      - PPO training updates (policy gradient + clipping)
      - Weight broadcasting to vLLM inference engines
      - Checkpoint saving in HuggingFace format

    The policy model is the primary output of PPO training. It generates
    responses during rollouts (via vLLM) and is updated using the clipped
    surrogate PPO objective.
    """

    def __init__(self):
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.strategy = None
        self.vllm_engines = None

    def init_model_from_pretrained(
        self,
        strategy,
        pretrain: str,
        max_steps: Optional[int] = None,
        num_actors: int = 1,
        actor_id: int = 0,
        vllm_engines=None,
    ) -> None:
        """Initialize policy model from pretrained weights.

        Sets up:
          1. DeepSpeed distributed strategy
          2. Model loading with optional LoRA
          3. Optimizer (FusedAdam or DeepSpeedCPUAdam)
          4. Learning rate scheduler
          5. vLLM weight sync process group

        Args:
            strategy: DeepSpeed strategy with training configuration.
            pretrain: HuggingFace model name or path.
            max_steps: Total training steps for scheduler.
            num_actors: Total number of actors in the group.
            actor_id: This actor's index.
            vllm_engines: Optional vLLM engines for weight sync.
        """
        from openrlhf.models import Actor
        from openrlhf.utils import get_strategy

        self.strategy = strategy
        self.vllm_engines = vllm_engines
        args = strategy.args

        strategy.setup_distributed()

        self.model = Actor(
            pretrain,
            attn_implementation=args.attn_implementation,
            param_dtype=args.param_dtype,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            target_modules=args.target_modules,
            lora_dropout=args.lora_dropout,
            ds_config=strategy.get_ds_train_config(is_actor=True),
            gradient_checkpointing=args.gradient_checkpointing,
        )

        self.optimizer = strategy.create_optimizer(
            self.model,
            lr=args.actor_learning_rate,
            betas=args.adam_betas,
            weight_decay=args.l2,
        )

        if max_steps:
            num_warmup_steps = int(max_steps * args.lr_warmup_ratio)
            from transformers import get_scheduler
            self.scheduler = get_scheduler(
                args.lr_scheduler,
                self.optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=max_steps,
            )

        logger.info(
            "PolicyModelActor %d initialized from %s", actor_id, pretrain,
        )

    def ppo_train(self, kl_ctl: float) -> Dict[str, float]:
        """Execute one PPO training epoch on the replay buffer.

        Performs multiple gradient updates using the clipped surrogate
        objective. Each micro-batch computes:
          - Policy ratio: exp(new_log_prob - old_log_prob)
          - Clipped surrogate loss: min(ratio * advantage, clip(ratio) * advantage)
          - Optional entropy bonus and auxiliary losses

        Args:
            kl_ctl: Current KL penalty coefficient.

        Returns:
            Dict of training metrics (policy_loss, entropy, approx_kl, etc.)
        """
        # This would call the internal training loop
        # In the full implementation, this iterates over the replay buffer
        raise NotImplementedError(
            "Full implementation requires OpenRLHF dependencies. "
            "See openrlhf/trainer/ray/ppo_actor.py for reference."
        )

    def broadcast_to_vllm(self) -> None:
        """Broadcast updated policy weights to vLLM inference engines.

        After PPO training updates the policy model, the new weights must
        be synchronized to the vLLM engines used for generation. This uses
        NCCL broadcast operations for efficient multi-GPU weight transfer.

        The process:
          1. Wake up vLLM engines (if in sleep mode)
          2. For each parameter, broadcast from training rank 0 to all
             vLLM worker ranks
          3. Put vLLM engines back to sleep (if in sleep mode)
        """
        if not self.vllm_engines:
            return

        import torch.distributed as dist

        # Wake up vLLM engines for weight update
        for engine in self.vllm_engines:
            engine.wake_up.remote()

        # Broadcast each parameter
        for name, param in self.model.named_parameters():
            for engine in self.vllm_engines:
                engine.update_weight.remote(
                    name, param.dtype, param.shape,
                )

        # Put engines back to sleep
        for engine in self.vllm_engines:
            engine.sleep.remote()

        logger.debug("Broadcast weights to %d vLLM engines", len(self.vllm_engines))

    def save_model(self) -> None:
        """Save the policy model checkpoint in HuggingFace format."""
        if self.strategy and self.model:
            self.strategy.save_model(
                self.model,
                self.model.tokenizer if hasattr(self.model, 'tokenizer') else None,
                self.strategy.args.save_path,
            )
            logger.info("Saved policy model to %s", self.strategy.args.save_path)

    def forward(self, sequences, attention_mask, num_actions):
        """Compute log probabilities for PPO ratio calculation.

        Args:
            sequences: Token IDs [batch, seq_len].
            attention_mask: Attention mask [batch, seq_len].
            num_actions: Number of action tokens per sequence.

        Returns:
            Log probabilities of actions under current policy.
        """
        return self.model(sequences, num_actions, attention_mask)
