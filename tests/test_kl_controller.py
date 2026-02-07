"""Tests for KL controllers."""

from src.experience.kl_controller import AdaptiveKLController, FixedKLController


def test_fixed_controller():
    """Fixed controller should never change its value."""
    ctrl = FixedKLController(kl_coef=0.05)
    assert ctrl.value == 0.05

    ctrl.update(current_kl=10.0, n_steps=100)
    assert ctrl.value == 0.05  # unchanged


def test_adaptive_controller_increase():
    """Adaptive controller should increase coef when KL exceeds target."""
    ctrl = AdaptiveKLController(init_kl_coef=0.01, target=1.0, horizon=1000)
    initial = ctrl.value

    # KL much higher than target -> coefficient should increase
    ctrl.update(current_kl=5.0, n_steps=100)
    assert ctrl.value > initial


def test_adaptive_controller_decrease():
    """Adaptive controller should decrease coef when KL is below target."""
    ctrl = AdaptiveKLController(init_kl_coef=0.01, target=10.0, horizon=1000)
    initial = ctrl.value

    # KL much lower than target -> coefficient should decrease
    ctrl.update(current_kl=0.1, n_steps=100)
    assert ctrl.value < initial
