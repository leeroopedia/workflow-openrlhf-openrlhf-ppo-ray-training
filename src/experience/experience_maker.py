"""
Experience generation pipeline for PPO training.

The experience maker orchestrates the full rollout pipeline:
  1. Sample prompts from the dataset
  2. Generate responses using vLLM engines
  3. Compute log-probabilities from Actor and Reference models
  4. Score responses with the Reward model
  5. Estimate state values with the Critic model
  6. Compute advantages using GAE or other estimators
  7. Assemble complete Experience tuples for training

This is the most complex component in the PPO pipeline, coordinating
across four model groups and vLLM engines via Ray remote calls.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


@dataclass
class Experience:
    """Container for a batch of PPO training experiences.

    Each field is a tensor with batch dimension. The experience contains
    all data needed for one PPO training update.

    Attributes:
        sequences: Full token sequences [batch, seq_len] (prompt + response).
        action_log_probs: Log probs under behavior policy [batch, num_actions].
        values: Critic value estimates [batch, num_actions].
        returns: Computed returns (reward-to-go) [batch, num_actions].
        advantages: GAE advantage estimates [batch, num_actions].
        attention_mask: Valid token mask [batch, seq_len].
        action_mask: Valid action token mask [batch, num_actions].
        reward: Per-sequence scalar rewards [batch].
        kl: KL divergence per token [batch, num_actions].
        info: Additional metadata dict.
    """

    sequences: torch.Tensor
    action_log_probs: torch.Tensor
    values: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    attention_mask: torch.Tensor
    action_mask: torch.Tensor
    reward: torch.Tensor
    kl: Optional[torch.Tensor] = None
    info: Dict = field(default_factory=dict)

    def to_device(self, device: torch.device) -> "Experience":
        """Move all tensors to the specified device.

        Args:
            device: Target device (e.g., torch.device("cuda:0")).

        Returns:
            New Experience with tensors on the target device.
        """
        return Experience(
            sequences=self.sequences.to(device),
            action_log_probs=self.action_log_probs.to(device),
            values=self.values.to(device),
            returns=self.returns.to(device),
            advantages=self.advantages.to(device),
            attention_mask=self.attention_mask.to(device),
            action_mask=self.action_mask.to(device),
            reward=self.reward.to(device),
            kl=self.kl.to(device) if self.kl is not None else None,
            info=self.info,
        )


class SamplesGenerator:
    """Generates response samples from prompts using vLLM engines.

    Manages the prompt dataloader and dispatches generation requests
    to vLLM engines. Supports multiple samples per prompt for
    group-based advantage estimators (GRPO, RLOO).

    Args:
        strategy: DeepSpeed strategy configuration.
        prompts_dataloader: DataLoader yielding prompt batches.
        tokenizer: Tokenizer for decoding generated sequences.
        vllm_engines: List of vLLM Ray actor handles.
    """

    def __init__(
        self,
        strategy,
        prompts_dataloader,
        tokenizer,
        vllm_engines,
    ):
        self.strategy = strategy
        self.prompts_dataloader = prompts_dataloader
        self.prompts_iter = iter(prompts_dataloader)
        self.tokenizer = tokenizer
        self.vllm_engines = vllm_engines

    def generate_samples(
        self,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_new_tokens: int = 1024,
        n_samples_per_prompt: int = 1,
    ) -> Tuple[List[dict], bool]:
        """Generate one batch of response samples.

        Args:
            temperature: Sampling temperature.
            top_p: Nucleus sampling threshold.
            max_new_tokens: Maximum tokens to generate.
            n_samples_per_prompt: Responses per prompt.

        Returns:
            Tuple of (samples list, is_exhausted flag).
        """
        import ray

        # Collect prompt batch
        try:
            batch = next(self.prompts_iter)
        except StopIteration:
            self.prompts_iter = iter(self.prompts_dataloader)
            return [], True

        prompts = batch["input"]

        # Duplicate prompts for multiple samples
        if n_samples_per_prompt > 1:
            prompts = [p for p in prompts for _ in range(n_samples_per_prompt)]

        # Distribute across vLLM engines
        chunk_size = len(prompts) // len(self.vllm_engines) + 1
        chunks = [
            prompts[i:i + chunk_size]
            for i in range(0, len(prompts), chunk_size)
        ]

        refs = []
        for engine, chunk in zip(self.vllm_engines, chunks):
            if chunk:
                refs.append(
                    engine.generate.remote(
                        chunk, temperature, top_p, max_new_tokens,
                    )
                )

        results = ray.get(refs)
        samples = []
        for batch_result in results:
            samples.extend(batch_result)

        return samples, False


class RemoteExperienceMaker:
    """Orchestrates experience generation across all model groups.

    Coordinates the full rollout pipeline by dispatching computation
    to the appropriate model groups via Ray remote calls. The pipeline
    runs each step in sequence since later steps depend on earlier
    outputs.

    Args:
        actor_model_group: Policy model group for log-prob computation.
        critic_model_group: Critic model group for value estimation.
        reward_model_group: Reward model group for response scoring.
        reference_model_group: Reference model group for KL computation.
        kl_controller: KL coefficient controller.
        strategy: DeepSpeed strategy configuration.
        tokenizer: Tokenizer for sequence processing.
    """

    def __init__(
        self,
        actor_model_group,
        critic_model_group,
        reward_model_group,
        reference_model_group,
        kl_controller,
        strategy,
        tokenizer,
    ):
        self.actor_model_group = actor_model_group
        self.critic_model_group = critic_model_group
        self.reward_model_group = reward_model_group
        self.reference_model_group = reference_model_group
        self.kl_controller = kl_controller
        self.strategy = strategy
        self.tokenizer = tokenizer
        self.args = strategy.args

    def make_experience_batch(
        self, rollout_samples: List[dict],
    ) -> List[Experience]:
        """Convert generated samples into PPO experience tuples.

        Pipeline:
          1. Tokenize generated sequences
          2. Compute Actor log-probabilities (behavior policy)
          3. Compute Reference log-probabilities (for KL)
          4. Compute Reward scores
          5. Compute Critic value estimates
          6. Compute GAE advantages and returns
          7. Apply reward shaping (KL penalty, normalization)

        Args:
            rollout_samples: Generated samples from SamplesGenerator.

        Returns:
            List of Experience objects ready for PPO training.
        """
        import ray

        # Tokenize sequences
        sequences = self._tokenize_samples(rollout_samples)

        # Compute log-probs from actor (behavior policy)
        actor_refs = self.actor_model_group.async_run_method_batch(
            "forward", self._chunk_data(sequences),
        )

        # Compute log-probs from reference model (for KL)
        ref_refs = None
        if self.reference_model_group is not None:
            ref_refs = self.reference_model_group.async_run_method_batch(
                "forward", self._chunk_data(sequences),
            )

        # Compute reward scores
        reward_refs = None
        if self.reward_model_group is not None:
            reward_refs = self.reward_model_group.async_run_method_batch(
                "forward", self._chunk_data(sequences),
            )

        # Compute value estimates from critic
        value_refs = None
        if self.critic_model_group is not None:
            value_refs = self.critic_model_group.async_run_method_batch(
                "forward", self._chunk_data(sequences),
            )

        # Gather results
        actor_log_probs = ray.get(actor_refs) if actor_refs else []
        ref_log_probs = ray.get(ref_refs) if ref_refs else []
        rewards = ray.get(reward_refs) if reward_refs else []
        values = ray.get(value_refs) if value_refs else []

        # Compute advantages and assemble experiences
        experiences = self._compute_advantages(
            sequences, actor_log_probs, ref_log_probs, rewards, values,
        )

        return experiences

    def _tokenize_samples(self, samples: List[dict]) -> dict:
        """Tokenize generated text samples into model inputs."""
        texts = [s.get("text", "") for s in samples]
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.args.prompt_max_len + self.args.generate_max_len,
            return_tensors="pt",
        )

    def _chunk_data(self, data: dict) -> List[dict]:
        """Split data into chunks for distributed processing."""
        # Simple chunking by number of actors
        n_chunks = self.actor_model_group.dp_size
        batch_size = len(data["input_ids"])
        chunk_size = batch_size // n_chunks + 1
        chunks = []
        for i in range(0, batch_size, chunk_size):
            chunk = {k: v[i:i+chunk_size] for k, v in data.items()}
            chunks.append(chunk)
        return chunks

    def _compute_advantages(
        self,
        sequences,
        actor_log_probs,
        ref_log_probs,
        rewards,
        values,
    ) -> List[Experience]:
        """Compute GAE advantages from collected rollout data.

        GAE formula:
          delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
          A_t = sum_{l=0}^{T-t} (gamma * lambda)^l * delta_{t+l}

        Also computes:
          - KL divergence: log pi(a|s) - log pi_ref(a|s)
          - Reward shaping: r_shaped = r - kl_coef * KL
          - Returns: A_t + V(s_t) (for value loss targets)
        """
        # Placeholder for the full advantage computation
        # In production, this uses compute_reward() and compute_approx_kl()
        # from openrlhf.models.utils
        logger.info("Computing advantages for %d samples", len(rewards))
        return []
