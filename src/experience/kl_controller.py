"""
KL divergence coefficient controllers for PPO training.

The KL coefficient (kl_coef) controls how strongly the policy is penalized
for diverging from the reference model. Two strategies:

- **Fixed**: Constant coefficient throughout training.
- **Adaptive**: Dynamically adjusts based on the observed KL divergence
  relative to a target value, following the Ziegler et al. (2019) algorithm.

Reference: Ziegler et al., "Fine-Tuning Language Models from Human Preferences" (2019)
"""

import logging

logger = logging.getLogger(__name__)


class FixedKLController:
    """Fixed KL penalty coefficient.

    The coefficient remains constant throughout training. Suitable when
    the appropriate KL penalty scale is known in advance.

    Args:
        kl_coef: Fixed KL coefficient value.
    """

    def __init__(self, kl_coef: float = 0.01):
        self.value = kl_coef

    def update(self, current_kl: float, n_steps: int) -> None:
        """No-op for fixed controller."""
        pass


class AdaptiveKLController:
    """Adaptive KL penalty coefficient.

    Adjusts the KL coefficient based on the observed KL divergence
    relative to a target value. If KL is too high, the coefficient
    increases to penalize divergence more strongly. If KL is too low,
    the coefficient decreases to allow more exploration.

    The update rule is:
        proportional_error = (current_kl - target) / target
        multiplier = 1 + kl_horizon_scale * clamp(proportional_error, -0.2, 0.2)
        kl_coef = kl_coef * multiplier

    Args:
        init_kl_coef: Initial KL coefficient.
        target: Target KL divergence value.
        horizon: Controls adaptation speed (higher = slower).
    """

    def __init__(
        self,
        init_kl_coef: float = 0.01,
        target: float = 6.0,
        horizon: int = 10000,
    ):
        self.value = init_kl_coef
        self.target = target
        self.horizon = horizon

    def update(self, current_kl: float, n_steps: int) -> None:
        """Update the KL coefficient based on observed divergence.

        Args:
            current_kl: Mean KL divergence from the latest batch.
            n_steps: Number of training steps (for scaling).
        """
        proportional_error = (current_kl - self.target) / self.target
        # Clamp to prevent extreme adjustments
        proportional_error = max(-0.2, min(0.2, proportional_error))
        multiplier = 1.0 + n_steps / self.horizon * proportional_error
        self.value *= multiplier

        logger.debug(
            "KL controller: kl=%.4f, target=%.4f, new_coef=%.6f",
            current_kl, self.target, self.value,
        )
