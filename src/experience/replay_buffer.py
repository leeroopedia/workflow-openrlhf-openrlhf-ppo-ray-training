"""
PPO Replay Buffer for experience storage and batching.

The replay buffer stores Experience objects from rollout generation and
provides micro-batches for PPO training. Unlike standard RL replay buffers,
PPO uses the buffer for only a few epochs before discarding (on-policy).

Features:
  - CPU offloading to save GPU memory during storage
  - Dynamic batching based on token counts per GPU
  - Sample packing for efficient Flash Attention usage
  - Experience balancing across data-parallel workers
"""

import logging
from dataclasses import dataclass
from typing import List, Optional

import torch

from src.experience.experience_maker import Experience

logger = logging.getLogger(__name__)


@dataclass
class BufferItem:
    """Individual experience sample extracted from a batch.

    Attributes:
        sequences: Token IDs [seq_len].
        action_log_probs: Log probabilities [num_actions].
        values: Value estimates [num_actions].
        returns: Target returns [num_actions].
        advantages: Advantage estimates [num_actions].
        attention_mask: Valid token mask [seq_len].
        action_mask: Valid action mask [num_actions].
        reward: Scalar reward.
    """

    sequences: torch.Tensor
    action_log_probs: torch.Tensor
    values: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    attention_mask: torch.Tensor
    action_mask: torch.Tensor
    reward: torch.Tensor


class NaiveReplayBuffer:
    """Simple replay buffer for on-policy PPO training.

    Stores experiences from the current rollout and provides shuffled
    micro-batches for PPO training epochs. Experiences are discarded
    after training (on-policy).

    Args:
        micro_train_batch_size: Number of samples per training micro-batch.
        cpu_offload: Whether to store experiences on CPU to save GPU memory.
    """

    def __init__(
        self,
        micro_train_batch_size: int = 4,
        cpu_offload: bool = True,
    ):
        self.micro_train_batch_size = micro_train_batch_size
        self.cpu_offload = cpu_offload
        self.items: List[BufferItem] = []

    def append(self, experience: Experience) -> None:
        """Add an experience batch to the buffer.

        Splits the batch into individual samples and optionally
        moves them to CPU for memory efficiency.

        Args:
            experience: Batch of PPO experiences.
        """
        batch_size = experience.sequences.size(0)
        for i in range(batch_size):
            item = BufferItem(
                sequences=experience.sequences[i],
                action_log_probs=experience.action_log_probs[i],
                values=experience.values[i],
                returns=experience.returns[i],
                advantages=experience.advantages[i],
                attention_mask=experience.attention_mask[i],
                action_mask=experience.action_mask[i],
                reward=experience.reward[i],
            )
            if self.cpu_offload:
                item = BufferItem(
                    sequences=item.sequences.cpu(),
                    action_log_probs=item.action_log_probs.cpu(),
                    values=item.values.cpu(),
                    returns=item.returns.cpu(),
                    advantages=item.advantages.cpu(),
                    attention_mask=item.attention_mask.cpu(),
                    action_mask=item.action_mask.cpu(),
                    reward=item.reward.cpu(),
                )
            self.items.append(item)

    def clear(self) -> None:
        """Remove all stored experiences."""
        self.items.clear()

    def __len__(self) -> int:
        return len(self.items)

    def collate_and_iterate(self) -> List[Experience]:
        """Yield shuffled micro-batches from the buffer.

        Shuffles the buffer and yields Experience batches of size
        micro_train_batch_size, padding sequences within each batch
        to uniform length.

        Yields:
            Experience micro-batches for training.
        """
        import random

        indices = list(range(len(self.items)))
        random.shuffle(indices)

        for start in range(0, len(indices), self.micro_train_batch_size):
            batch_indices = indices[start:start + self.micro_train_batch_size]
            batch_items = [self.items[i] for i in batch_indices]

            # Pad and stack into batch tensors
            yield self._collate(batch_items)

    def _collate(self, items: List[BufferItem]) -> Experience:
        """Pad and stack individual items into a batched Experience.

        Args:
            items: List of individual experience samples.

        Returns:
            Batched Experience with padded tensors.
        """
        max_seq_len = max(item.sequences.size(0) for item in items)
        max_action_len = max(item.action_log_probs.size(0) for item in items)

        def pad_1d(tensors, max_len, pad_value=0):
            padded = []
            for t in tensors:
                padding = torch.full(
                    (max_len - t.size(0),), pad_value, dtype=t.dtype,
                )
                padded.append(torch.cat([t, padding]))
            return torch.stack(padded)

        return Experience(
            sequences=pad_1d([i.sequences for i in items], max_seq_len),
            action_log_probs=pad_1d(
                [i.action_log_probs for i in items], max_action_len,
            ),
            values=pad_1d([i.values for i in items], max_action_len),
            returns=pad_1d([i.returns for i in items], max_action_len),
            advantages=pad_1d([i.advantages for i in items], max_action_len),
            attention_mask=pad_1d(
                [i.attention_mask for i in items], max_seq_len,
            ),
            action_mask=pad_1d(
                [i.action_mask for i in items], max_action_len,
            ),
            reward=torch.stack([i.reward for i in items]),
        )
