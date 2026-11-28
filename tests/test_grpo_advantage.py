"""Tests for foresight.rl.grpo_advantage, the GRPO group-relative advantage.

GRPO turns a group of per-completion rewards into advantages by subtracting the group
mean and (by default) dividing by the group std. The std divisor matters: it rescales every
group to unit spread, so a low-variance group (e.g. the easy, near-unanimous 0-goal prompts
that dominate our data) gets its tiny reward differences amplified to the same size as an
informative rare-class group. In the toy simulation (scripts/grpo_estimator_toy.py) that
pushes the policy toward modal overconfidence, so these tests pin both estimators;
`scale_rewards=False` is the RLOO/Dr. GRPO-style fix that drops the divisor.
"""

import numpy as np
import pytest

from foresight.rl.grpo_advantage import group_advantages


def test_advantages_are_mean_zero_in_both_modes():
    rewards = [-2.0, -0.5, -0.1, -1.3]
    assert group_advantages(rewards, scale_rewards=True).sum() == pytest.approx(0.0)
    assert group_advantages(rewards, scale_rewards=False).sum() == pytest.approx(0.0)


def test_unscaled_advantages_are_just_mean_subtracted():
    # rewards [0, 0, 3] -> mean 1 -> [-1, -1, 2], no division by std.
    np.testing.assert_allclose(
        group_advantages([0.0, 0.0, 3.0], scale_rewards=False), [-1.0, -1.0, 2.0]
    )


def test_scaled_advantages_have_unit_std():
    rng = np.random.default_rng(0)
    rewards = rng.normal(size=16)
    adv = group_advantages(rewards, scale_rewards=True)
    assert adv.std() == pytest.approx(1.0, rel=1e-6)


def test_std_scaling_amplifies_a_low_variance_group_to_match_a_high_variance_one():
    # Same SHAPE, 100x different spread. This is the modal-class bias in miniature:
    # under std-scaling the tiny-spread group's advantages are blown up to the same
    # magnitude as the wide group's; unscaled, they stay 100x smaller.
    low = [-0.01, 0.0, 0.01]
    high = [-1.0, 0.0, 1.0]
    scaled_low = group_advantages(low, scale_rewards=True)
    scaled_high = group_advantages(high, scale_rewards=True)
    # amplified to match (not bit-exact: the eps guard perturbs the 0.01-scale group
    # relatively more than the 1.0-scale one, an ~eps/std ≈ 1e-6 difference).
    np.testing.assert_allclose(scaled_low, scaled_high, rtol=1e-5)

    unscaled_low = group_advantages(low, scale_rewards=False)
    unscaled_high = group_advantages(high, scale_rewards=False)
    assert np.abs(unscaled_high).max() == pytest.approx(100 * np.abs(unscaled_low).max())


def test_zero_variance_group_is_finite_and_zero():
    # all-equal rewards -> centered is 0; dividing by std must not produce nan/inf.
    adv = group_advantages([1.0, 1.0, 1.0], scale_rewards=True)
    assert np.all(np.isfinite(adv))
    np.testing.assert_allclose(adv, [0.0, 0.0, 0.0])


def test_toy_sim_inline_math_matches_group_advantages():
    """The toy scripts re-implement the advantage in numpy: centered rewards, divided by
    (std + 1e-8) when scaled. Check both branches match group_advantages."""
    rng = np.random.default_rng(3)
    for row in rng.normal(size=(6, 8)):  # group_advantages operates per group (G,)
        centered = row - row.mean()
        np.testing.assert_allclose(group_advantages(row, scale_rewards=False), centered)
        np.testing.assert_allclose(
            group_advantages(row, scale_rewards=True), centered / (row.std() + 1e-8)
        )
