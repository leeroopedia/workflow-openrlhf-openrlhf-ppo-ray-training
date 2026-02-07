"""Tests for PPO loss functions."""

import torch

from src.models.losses import PolicyLoss, ValueLoss


def test_policy_loss_basic():
    """PolicyLoss should return a scalar loss."""
    loss_fn = PolicyLoss(eps_clip=0.2)
    batch_size, seq_len = 4, 10

    log_probs = torch.randn(batch_size, seq_len)
    old_log_probs = torch.randn(batch_size, seq_len)
    advantages = torch.randn(batch_size, seq_len)
    action_mask = torch.ones(batch_size, seq_len)

    loss = loss_fn(log_probs, old_log_probs, advantages, action_mask)

    assert loss.dim() == 0, "Loss should be scalar"
    assert torch.isfinite(loss), "Loss should be finite"


def test_policy_loss_clipping():
    """PolicyLoss should clip extreme ratios."""
    loss_fn = PolicyLoss(eps_clip=0.2)

    # Create scenario where ratio is far from 1
    old_log_probs = torch.zeros(2, 5)
    log_probs = torch.ones(2, 5) * 5.0  # Very different
    advantages = torch.ones(2, 5)
    action_mask = torch.ones(2, 5)

    loss = loss_fn(log_probs, old_log_probs, advantages, action_mask)
    assert torch.isfinite(loss), "Loss should be finite even with extreme ratios"


def test_policy_loss_dual_clip():
    """PolicyLoss with dual clip should handle negative advantages."""
    loss_fn = PolicyLoss(eps_clip=0.2, dual_clip=5.0)

    log_probs = torch.randn(3, 8)
    old_log_probs = torch.randn(3, 8)
    advantages = -torch.ones(3, 8)  # All negative
    action_mask = torch.ones(3, 8)

    loss = loss_fn(log_probs, old_log_probs, advantages, action_mask)
    assert torch.isfinite(loss)


def test_value_loss_basic():
    """ValueLoss should return a scalar loss."""
    loss_fn = ValueLoss(value_clip=0.5)
    batch_size, seq_len = 4, 10

    values = torch.randn(batch_size, seq_len)
    old_values = torch.randn(batch_size, seq_len)
    returns = torch.randn(batch_size, seq_len)
    action_mask = torch.ones(batch_size, seq_len)

    loss = loss_fn(values, old_values, returns, action_mask)

    assert loss.dim() == 0, "Loss should be scalar"
    assert loss >= 0, "Value loss should be non-negative"
    assert torch.isfinite(loss), "Loss should be finite"


def test_value_loss_masking():
    """ValueLoss should respect action mask."""
    loss_fn = ValueLoss(value_clip=0.5)

    values = torch.ones(2, 5) * 10
    old_values = torch.zeros(2, 5)
    returns = torch.zeros(2, 5)

    # Only first 2 tokens are valid
    mask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.float)
    loss = loss_fn(values, old_values, returns, mask)

    assert torch.isfinite(loss)
    assert loss > 0
