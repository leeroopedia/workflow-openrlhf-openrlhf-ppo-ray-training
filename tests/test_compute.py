"""Tests for compute utility functions."""

import torch

from src.utils.compute import compute_approx_kl, compute_reward, masked_mean


def test_compute_approx_kl_k1():
    """k1 estimator should return finite values."""
    log_probs = torch.randn(4, 10)
    ref_log_probs = torch.randn(4, 10)
    mask = torch.ones(4, 10)

    kl = compute_approx_kl(log_probs, ref_log_probs, mask, "k1")
    assert kl.shape == (4, 10)
    assert torch.isfinite(kl).all()


def test_compute_approx_kl_identical():
    """KL should be ~0 when log_probs match ref_log_probs."""
    log_probs = torch.randn(4, 10)
    mask = torch.ones(4, 10)

    kl = compute_approx_kl(log_probs, log_probs, mask, "k1")
    assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-6)


def test_compute_approx_kl_estimators():
    """All three KL estimators should produce valid outputs."""
    log_probs = torch.randn(3, 5)
    ref_log_probs = torch.randn(3, 5)
    mask = torch.ones(3, 5)

    for estimator in ["k1", "k2", "k3"]:
        kl = compute_approx_kl(log_probs, ref_log_probs, mask, estimator)
        assert kl.shape == (3, 5)
        assert torch.isfinite(kl).all(), f"KL not finite for {estimator}"


def test_compute_reward_basic():
    """compute_reward should add KL penalty to base rewards."""
    reward = torch.tensor([1.0, 2.0])
    kl = torch.ones(2, 5) * 0.1
    mask = torch.ones(2, 5)

    shaped = compute_reward(reward, kl_coef=0.01, kl=kl, action_mask=mask)
    assert shaped.shape == (2, 5)
    assert torch.isfinite(shaped).all()


def test_masked_mean():
    """masked_mean should ignore masked positions."""
    tensor = torch.tensor([1.0, 2.0, 3.0, 100.0])
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0])

    result = masked_mean(tensor, mask, dim=0)
    expected = 2.0  # mean of [1, 2, 3]
    assert abs(result.item() - expected) < 1e-6


def test_masked_mean_all_masked():
    """masked_mean should handle all-zero masks without NaN."""
    tensor = torch.tensor([1.0, 2.0])
    mask = torch.tensor([0.0, 0.0])

    result = masked_mean(tensor, mask, dim=0)
    assert torch.isfinite(result)
