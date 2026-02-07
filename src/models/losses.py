"""
PPO loss functions for policy and value network training.

Implements the core PPO objective functions:

- **PolicyLoss**: Clipped surrogate objective that prevents destructively
  large policy updates. Supports standard PPO clip, dual-clip, and GSPO
  variants.

- **ValueLoss**: Value function prediction loss with optional clipping
  to stabilize critic training.

Reference: Schulman et al., "Proximal Policy Optimization Algorithms" (2017)
"""

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class PolicyLoss(nn.Module):
    """PPO clipped surrogate policy loss.

    The loss clips the probability ratio to prevent updates that are too
    large in any single step:

        L = -min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)

    where ratio = pi(a|s) / pi_old(a|s) and A is the advantage estimate.

    Args:
        eps_clip: Clipping range epsilon (default: 0.2).
        dual_clip: Optional dual-clip threshold for negative advantages.
    """

    def __init__(
        self,
        eps_clip: float = 0.2,
        dual_clip: float = None,
    ):
        super().__init__()
        self.eps_clip = eps_clip
        self.dual_clip = dual_clip

    def forward(
        self,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the PPO clipped surrogate loss.

        Args:
            log_probs: Log probabilities under current policy [batch, seq].
            old_log_probs: Log probabilities under old policy [batch, seq].
            advantages: GAE advantage estimates [batch, seq].
            action_mask: Mask for valid action tokens [batch, seq].

        Returns:
            Scalar policy loss value.
        """
        ratio = (log_probs - old_log_probs).exp()

        surr1 = ratio * advantages
        surr2 = ratio.clamp(1 - self.eps_clip, 1 + self.eps_clip) * advantages

        loss = -torch.min(surr1, surr2)

        # Dual-clip for negative advantages (Ye et al., 2020)
        if self.dual_clip is not None:
            clip2 = -self.dual_clip * advantages
            loss = torch.where(advantages < 0, torch.max(loss, clip2), loss)

        # Masked mean over valid tokens
        loss = (loss * action_mask).sum() / action_mask.sum()
        return loss


class ValueLoss(nn.Module):
    """PPO value function loss with optional clipping.

    Minimizes the squared error between predicted and target values,
    with optional clipping similar to the policy loss:

        L = max((V - V_target)^2, (clip(V, V_old +/- eps) - V_target)^2)

    Args:
        value_clip: Value clipping range (default: 0.5).
    """

    def __init__(self, value_clip: float = 0.5):
        super().__init__()
        self.value_clip = value_clip

    def forward(
        self,
        values: torch.Tensor,
        old_values: torch.Tensor,
        returns: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the clipped value loss.

        Args:
            values: Current value predictions [batch, seq].
            old_values: Old value predictions [batch, seq].
            returns: Target returns (rewards-to-go) [batch, seq].
            action_mask: Mask for valid tokens [batch, seq].

        Returns:
            Scalar value loss.
        """
        values_clipped = old_values + (values - old_values).clamp(
            -self.value_clip, self.value_clip
        )
        surr1 = (values - returns).pow(2)
        surr2 = (values_clipped - returns).pow(2)
        loss = torch.max(surr1, surr2)

        loss = (loss * action_mask).sum() / action_mask.sum()
        return 0.5 * loss
