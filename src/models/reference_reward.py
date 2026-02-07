"""
Reference and Reward Model Actors (inference-only).

These models are frozen during PPO training and used only for inference:

- **Reference Model**: A frozen copy of the initial SFT policy. Used to
  compute KL divergence KL(pi || pi_ref) which prevents the policy from
  diverging too far from the original model.

- **Reward Model**: Scores generated responses to provide the learning
  signal. Trained separately (see Reward Model Training workflow) or
  replaced with a custom reward function via --remote_rm_url.
"""

import logging
from typing import Optional

import ray

logger = logging.getLogger(__name__)


@ray.remote
class ReferenceModelActor:
    """Ray actor for the frozen reference model.

    The reference model provides log-probabilities for KL divergence
    computation: KL = E[log pi(a|s) - log pi_ref(a|s)].

    This model is never updated during training. It can be offloaded to
    CPU when not in use (ref_reward_offload mode) to save GPU memory.
    """

    def __init__(self):
        self.model = None
        self.strategy = None

    def init_model_from_pretrained(
        self,
        strategy,
        pretrain: str,
        num_actors: int = 1,
        actor_id: int = 0,
        **kwargs,
    ) -> None:
        """Load the reference model (frozen, no optimizer).

        Args:
            strategy: DeepSpeed strategy configuration.
            pretrain: HuggingFace model name or path (same as policy init).
            num_actors: Total actors in group.
            actor_id: This actor's index.
        """
        from openrlhf.models import Actor

        self.strategy = strategy
        args = strategy.args

        strategy.setup_distributed()

        self.model = Actor(
            pretrain,
            attn_implementation=args.attn_implementation,
            param_dtype=args.param_dtype,
            ds_config=strategy.get_ds_eval_config(offload=args.ref_reward_offload),
        )
        self.model.eval()

        logger.info(
            "ReferenceModelActor %d initialized from %s", actor_id, pretrain,
        )

    def forward(self, sequences, attention_mask, num_actions):
        """Compute reference log-probabilities for KL divergence.

        Args:
            sequences: Token IDs [batch, seq_len].
            attention_mask: Attention mask [batch, seq_len].
            num_actions: Number of action tokens.

        Returns:
            Reference log-probabilities [batch, num_actions].
        """
        import torch

        with torch.no_grad():
            return self.model(sequences, num_actions, attention_mask)


@ray.remote
class RewardModelActor:
    """Ray actor for the reward model (or custom reward function).

    The reward model scores generated responses to provide the reward
    signal for PPO training. It takes (prompt, response) pairs and
    outputs a scalar reward per sequence.

    For custom reward functions (--remote_rm_url), this actor is not
    used and rewards are computed directly by the experience maker.
    """

    def __init__(self):
        self.model = None
        self.strategy = None

    def init_model_from_pretrained(
        self,
        strategy,
        pretrain: str,
        num_actors: int = 1,
        actor_id: int = 0,
        **kwargs,
    ) -> None:
        """Load the reward model (frozen, inference only).

        Args:
            strategy: DeepSpeed strategy configuration.
            pretrain: HuggingFace model name or path for reward model.
            num_actors: Total actors in group.
            actor_id: This actor's index.
        """
        from openrlhf.models import get_llm_for_sequence_regression

        self.strategy = strategy
        args = strategy.args

        strategy.setup_distributed()

        self.model = get_llm_for_sequence_regression(
            pretrain,
            "reward",
            normalize_reward=args.normalize_reward,
            attn_implementation=args.attn_implementation,
            param_dtype=args.param_dtype,
            ds_config=strategy.get_ds_eval_config(offload=args.ref_reward_offload),
        )
        self.model.eval()

        logger.info(
            "RewardModelActor %d initialized from %s", actor_id, pretrain,
        )

    def forward(self, sequences, attention_mask):
        """Compute reward scores for (prompt, response) sequences.

        Args:
            sequences: Token IDs [batch, seq_len].
            attention_mask: Attention mask [batch, seq_len].

        Returns:
            Reward scores tensor [batch].
        """
        import torch

        with torch.no_grad():
            return self.model(sequences, attention_mask)
