"""
Core computation utilities for PPO training.

Provides fundamental operations used throughout the PPO pipeline:
  - KL divergence approximation between policy and reference
  - Reward shaping with KL penalty
  - Masked tensor operations for variable-length sequences
"""

import torch


def compute_approx_kl(
    log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    action_mask: torch.Tensor,
    kl_estimator: str = "k1",
) -> torch.Tensor:
    """Compute approximate KL divergence between policy and reference.

    Three estimators are supported:
      - k1: Schulman (2020) approximation: r - (exp(r) - 1), where r = log_prob - ref_log_prob
      - k2: Simple difference: log_prob - ref_log_prob (biased but stable)
      - k3: Reverse KL: (exp(r) - 1) - r (used in GRPO as loss)

    Args:
        log_probs: Log probabilities under current policy [batch, seq].
        ref_log_probs: Log probabilities under reference policy [batch, seq].
        action_mask: Mask for valid action tokens [batch, seq].
        kl_estimator: Which estimator to use ("k1", "k2", "k3").

    Returns:
        Per-token KL divergence estimates [batch, seq].
    """
    log_ratio = log_probs - ref_log_probs

    if kl_estimator == "k1":
        # Schulman approximation: unbiased, low variance
        kl = log_ratio - (log_ratio.exp() - 1)
    elif kl_estimator == "k2":
        # Simple log-ratio (biased)
        kl = log_ratio
    elif kl_estimator == "k3":
        # Reverse KL (used in GRPO loss)
        kl = (log_ratio.exp() - 1) - log_ratio
    else:
        raise ValueError(f"Unknown KL estimator: {kl_estimator}")

    return kl * action_mask


def compute_reward(
    reward: torch.Tensor,
    kl_coef: float,
    kl: torch.Tensor,
    action_mask: torch.Tensor,
    reward_clip_range: tuple = (-10, 10),
) -> torch.Tensor:
    """Shape rewards by incorporating KL penalty.

    The shaped reward at the last token is:
        r_shaped[T] = r - kl_coef * sum(KL)

    This penalizes the policy for diverging from the reference model,
    preventing reward hacking and mode collapse.

    Args:
        reward: Per-sequence scalar rewards [batch].
        kl_coef: KL penalty coefficient.
        kl: Per-token KL divergence [batch, seq].
        action_mask: Valid action mask [batch, seq].
        reward_clip_range: Min/max values for reward clipping.

    Returns:
        Shaped per-token rewards [batch, seq].
    """
    # Clip raw rewards
    reward = reward.clamp(reward_clip_range[0], reward_clip_range[1])

    # KL penalty applied per-token
    kl_penalty = kl_coef * kl

    # Shaped reward: KL penalty at each token, base reward at last token
    shaped_reward = -kl_penalty
    # Add base reward at the last valid token position
    last_token_idx = action_mask.sum(dim=1).long() - 1
    for i in range(reward.size(0)):
        shaped_reward[i, last_token_idx[i]] += reward[i]

    return shaped_reward


def masked_mean(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    dim: int = -1,
) -> torch.Tensor:
    """Compute mean of tensor values where mask is True.

    Args:
        tensor: Input tensor.
        mask: Boolean or float mask (1 = include, 0 = exclude).
        dim: Dimension to reduce over.

    Returns:
        Masked mean value.
    """
    masked = tensor * mask
    return masked.sum(dim=dim) / mask.sum(dim=dim).clamp(min=1)
