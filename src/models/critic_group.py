"""
Critic (Value) Model Actor for PPO training.

The Critic model estimates state values V(s) for computing Generalized
Advantage Estimation (GAE). It is typically initialized from the reward
model weights and trained alongside the policy model using value loss.

In advantage estimators that don't require a critic (REINFORCE, RLOO,
GRPO), this model group is not used.
"""

import logging
from typing import Dict, Optional

import ray
import torch

logger = logging.getLogger(__name__)


@ray.remote
class CriticModelActor:
    """Ray actor for the PPO Critic (Value) model.

    The critic provides value estimates V(s) used in GAE computation:
        A_t = delta_t + gamma * lambda * delta_{t+1} + ...
        where delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)

    During training, the critic minimizes the value prediction error:
        L_value = max(|V(s) - V_target|, clip(V(s), V_old +/- eps) - V_target)

    Args:
        Initialized via init_model_from_pretrained after Ray actor creation.
    """

    def __init__(self):
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.strategy = None

    def init_model_from_pretrained(
        self,
        strategy,
        pretrain: str,
        max_steps: Optional[int] = None,
        num_actors: int = 1,
        actor_id: int = 0,
        **kwargs,
    ) -> None:
        """Initialize critic model from pretrained weights.

        The critic is typically initialized from the reward model, sharing
        the same backbone but with a separate value head that is trained
        from scratch.

        Args:
            strategy: DeepSpeed strategy with training configuration.
            pretrain: HuggingFace model name or path (usually reward model).
            max_steps: Total training steps for scheduler.
            num_actors: Total number of actors in the group.
            actor_id: This actor's index.
        """
        from openrlhf.models import get_llm_for_sequence_regression

        self.strategy = strategy
        args = strategy.args

        strategy.setup_distributed()

        self.model = get_llm_for_sequence_regression(
            pretrain,
            "critic",
            normalize_reward=args.normalize_reward,
            attn_implementation=args.attn_implementation,
            param_dtype=args.param_dtype,
            ds_config=strategy.get_ds_train_config(is_actor=False),
            init_value_head=True,
            value_head_prefix=args.value_head_prefix,
        )

        self.optimizer = strategy.create_optimizer(
            self.model,
            lr=args.critic_learning_rate,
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
            "CriticModelActor %d initialized from %s", actor_id, pretrain,
        )

    def ppo_train(self) -> Dict[str, float]:
        """Execute one PPO training epoch for the value network.

        Iterates over experience buffer and updates the value network
        to minimize prediction error with optional value clipping.

        Returns:
            Dict with 'critic_loss' metric.
        """
        raise NotImplementedError(
            "Full implementation requires OpenRLHF dependencies. "
            "See openrlhf/trainer/ray/ppo_critic.py for reference."
        )

    def forward(self, sequences, attention_mask, num_actions):
        """Compute value estimates V(s) for advantage calculation.

        Args:
            sequences: Token IDs [batch, seq_len].
            attention_mask: Attention mask [batch, seq_len].
            num_actions: Number of action tokens per sequence.

        Returns:
            Value estimates tensor [batch, num_actions].
        """
        return self.model(sequences, num_actions, attention_mask)

    def save_model(self) -> None:
        """Save the critic model checkpoint."""
        if self.strategy and self.model:
            save_path = self.strategy.args.save_path + "_critic"
            self.strategy.save_model(self.model, None, save_path)
            logger.info("Saved critic model to %s", save_path)
