"""GRPO group-relative advantage.

Within one prompt's group of ``G`` sampled completions, the advantage of completion
``i`` is its reward minus the group mean, optionally divided by the group std. The
mean subtraction is the variance-reducing baseline (it never moves the expected-reward
optimum); the std divisor is the contested part: it rescales every group to unit
spread, which over-weights low-variance groups. ``scale_rewards=False`` here corresponds to
TRL's ``GRPOConfig(scale_rewards="none")`` and drops the divisor, as in Dr. GRPO. On
zero-heavy goal data like ours, dropping it keeps the policy calibrated in the toy simulation
(``scripts/grpo_estimator_toy.py``), while std scaling does not.
"""

import numpy as np


def group_advantages(rewards, scale_rewards=True, eps=1e-8):
    """Mean-subtracted (and optionally std-scaled) advantages for one group.

    ``rewards``: shape ``(G,)``. Returns ``(G,)`` advantages. With ``scale_rewards``
    the group is rescaled to unit std (``eps`` guards an all-equal group against a
    divide-by-zero); without it, advantages keep the reward scale.
    """
    rewards = np.asarray(rewards, dtype=float)
    centered = rewards - rewards.mean()
    if not scale_rewards:
        return centered
    return centered / (rewards.std() + eps)
