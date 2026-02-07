"""
PPO Training Orchestrator (Single Controller pattern).

This module implements the main PPO training loop as a Ray remote actor.
It coordinates the four model groups, vLLM engines, and experience pipeline
in a synchronous training loop:

  For each episode:
    For each batch of prompts:
      1. Generate responses (vLLM) -> samples
      2. Make experience (Actor, Critic, Reward, Ref) -> Experience
      3. PPO train (Actor + Critic updates)
      4. Broadcast weights to vLLM
      5. Update KL controller
      6. Log metrics and optionally save checkpoint

The "single controller" pattern means one Ray actor (this trainer)
orchestrates all model groups via remote calls, avoiding the complexity
of fully decentralized coordination.
"""

import logging
import time
from typing import Dict, List, Optional

import ray
import torch
from tqdm import tqdm

from src.experience.experience_maker import RemoteExperienceMaker, SamplesGenerator
from src.experience.kl_controller import AdaptiveKLController, FixedKLController
from src.experience.replay_buffer import NaiveReplayBuffer
from src.models.actor_group import RayActorGroup

logger = logging.getLogger(__name__)


@ray.remote
class PPOTrainer:
    """Ray remote actor orchestrating the PPO training loop.

    This is the central coordinator that manages:
      - Prompt sampling and response generation
      - Experience computation across four model groups
      - PPO training updates for Actor and Critic
      - Weight synchronization to vLLM engines
      - KL coefficient adaptation
      - Logging and checkpointing

    Args:
        pretrain: HuggingFace model name or path for tokenizer.
        strategy: DeepSpeed strategy configuration.
        actor_model_group: Policy model Ray actor group.
        critic_model_group: Critic model Ray actor group (None for REINFORCE).
        reward_model_group: Reward model Ray actor group (None for custom reward).
        reference_model_group: Reference model group (None if init_kl_coef=0).
        vllm_engines: List of vLLM Ray actor handles.
        prompt_max_len: Maximum prompt length in tokens.
        max_new_tokens: Maximum generation length.
        temperature: Sampling temperature for generation.
        top_p: Nucleus sampling threshold.
    """

    def __init__(
        self,
        pretrain: str,
        strategy,
        actor_model_group: RayActorGroup,
        critic_model_group: Optional[RayActorGroup],
        reward_model_group: Optional[RayActorGroup],
        reference_model_group: Optional[RayActorGroup],
        vllm_engines: Optional[list],
        prompt_max_len: int = 1024,
        max_new_tokens: int = 1024,
        max_length: Optional[int] = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        do_sample: bool = True,
    ):
        from openrlhf.utils.utils import get_tokenizer

        self.strategy = strategy
        self.args = strategy.args
        self.actor_model_group = actor_model_group
        self.critic_model_group = critic_model_group
        self.reward_model_group = reward_model_group
        self.reference_model_group = reference_model_group
        self.vllm_engines = vllm_engines

        self.prompt_max_len = prompt_max_len
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

        # Initialize tokenizer
        self.tokenizer = get_tokenizer(
            pretrain, None, "left", strategy, use_fast=True,
        )

        # KL controller
        if self.args.kl_target:
            self.kl_ctl = AdaptiveKLController(
                self.args.init_kl_coef,
                self.args.kl_target,
                self.args.kl_horizon,
            )
        else:
            self.kl_ctl = FixedKLController(self.args.init_kl_coef)

        # Experience maker
        self.experience_maker = RemoteExperienceMaker(
            actor_model_group,
            critic_model_group,
            reward_model_group,
            reference_model_group,
            self.kl_ctl,
            strategy,
            self.tokenizer,
        )

    def get_max_steps(self) -> int:
        """Compute total training update steps.

        Returns:
            Total number of gradient update steps across all episodes.
        """
        from openrlhf.trainer.ppo_trainer import prepare_datasets

        _, _, max_steps = prepare_datasets(self.strategy, self.tokenizer)
        return max_steps

    def fit(self) -> None:
        """Execute the full PPO training loop.

        Outer loop: episodes (full passes over the prompt dataset)
        Inner loop: batches (rollout_batch_size prompts per step)

        Each step:
          1. Generate samples via vLLM
          2. Compute experience (log-probs, rewards, values, advantages)
          3. Train Actor and Critic with PPO
          4. Sync weights to vLLM engines
          5. Update KL controller
          6. Log and checkpoint
        """
        from openrlhf.trainer.ppo_trainer import prepare_datasets

        prompts_dataloader, eval_dataloader, max_steps = prepare_datasets(
            self.strategy, self.tokenizer,
        )

        # Initialize samples generator
        samples_generator = SamplesGenerator(
            self.strategy,
            prompts_dataloader,
            self.tokenizer,
            self.vllm_engines,
        )

        args = self.args
        global_step = 0
        episode_bar = tqdm(
            range(args.num_episodes), desc="Episodes", disable=False,
        )

        for episode in episode_bar:
            step_bar = tqdm(
                desc=f"Episode {episode}", disable=False,
            )

            exhausted = False
            while not exhausted:
                step_start = time.time()

                # Step 1: Generate responses
                samples, exhausted = samples_generator.generate_samples(
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_new_tokens=self.max_new_tokens,
                    n_samples_per_prompt=args.n_samples_per_prompt,
                )

                if not samples:
                    break

                # Step 2: Make experience (compute log-probs, rewards, values, advantages)
                experiences = self.experience_maker.make_experience_batch(samples)

                # Step 3: PPO training update
                train_metrics = self._ppo_train(experiences)

                # Step 4: Broadcast weights to vLLM
                self._broadcast_to_vllm()

                # Step 5: Update KL controller
                if "approx_kl" in train_metrics:
                    self.kl_ctl.update(
                        train_metrics["approx_kl"], n_steps=global_step,
                    )

                # Step 6: Log metrics
                global_step += 1
                step_time = time.time() - step_start

                step_bar.update(1)
                step_bar.set_postfix({
                    "reward": f"{train_metrics.get('mean_reward', 0):.3f}",
                    "kl": f"{train_metrics.get('approx_kl', 0):.4f}",
                    "policy_loss": f"{train_metrics.get('policy_loss', 0):.4f}",
                    "step_time": f"{step_time:.1f}s",
                })

                # Checkpoint saving
                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    self._save_checkpoint(global_step)

            step_bar.close()

        logger.info("PPO training complete. Total steps: %d", global_step)

    def _ppo_train(self, experiences: list) -> Dict[str, float]:
        """Run PPO training updates on Actor and Critic.

        Args:
            experiences: List of Experience objects from rollout.

        Returns:
            Dictionary of training metrics.
        """
        # Train actor and critic in parallel
        actor_refs = self.actor_model_group.async_run_method_batch(
            "ppo_train", [self.kl_ctl.value],
        )
        critic_refs = []
        if self.critic_model_group is not None:
            critic_refs = self.critic_model_group.async_run_method_batch(
                "ppo_train", [None],
            )

        actor_metrics = ray.get(actor_refs)
        critic_metrics = ray.get(critic_refs) if critic_refs else []

        # Aggregate metrics
        metrics = {}
        if actor_metrics:
            metrics.update(actor_metrics[0] if isinstance(actor_metrics[0], dict) else {})
        if critic_metrics:
            metrics.update(critic_metrics[0] if isinstance(critic_metrics[0], dict) else {})

        return metrics

    def _broadcast_to_vllm(self) -> None:
        """Synchronize updated policy weights to vLLM engines."""
        if self.vllm_engines:
            refs = self.actor_model_group.async_run_method_batch(
                "broadcast_to_vllm", [None],
            )
            ray.get(refs)

    def _save_checkpoint(self, global_step: int) -> None:
        """Save Actor and optionally Critic checkpoints.

        Args:
            global_step: Current training step for checkpoint naming.
        """
        logger.info("Saving checkpoint at step %d", global_step)
        ray.get(self.actor_model_group.async_save_model())
        if self.critic_model_group is not None and self.args.save_value_network:
            ray.get(self.critic_model_group.async_save_model())
