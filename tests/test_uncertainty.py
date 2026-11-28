"""Tests for foresight.uncertainty: the Bayesian bootstrap over held-out matches."""

import numpy as np
import pytest

from foresight.uncertainty import bayesian_bootstrap, score_difference_posterior


def test_bayesian_bootstrap_centers_on_the_sample_mean():
    rng = np.random.default_rng(0)
    scores = rng.normal(loc=2.0, scale=1.0, size=2000)
    draws = bayesian_bootstrap(scores, n_draws=4000, rng=rng)
    assert draws.shape == (4000,)
    assert draws.mean() == pytest.approx(scores.mean(), abs=0.05)


def test_bayesian_bootstrap_uncertainty_shrinks_with_more_data():
    rng = np.random.default_rng(1)
    small = bayesian_bootstrap(rng.normal(size=50), n_draws=3000, rng=rng)
    large = bayesian_bootstrap(rng.normal(size=5000), n_draws=3000, rng=rng)
    assert large.std() < small.std()


def test_score_difference_posterior_recovers_gap_and_prob_a_beats_b():
    rng = np.random.default_rng(2)
    a = rng.normal(loc=1.0, scale=0.5, size=2000)
    b = rng.normal(loc=0.0, scale=0.5, size=2000)  # A is ~1 higher per match
    diff = score_difference_posterior(a, b, rng=rng, n_draws=4000)
    assert diff.mean() == pytest.approx((a - b).mean(), abs=0.05)
    assert np.mean(diff > 0) > 0.99  # P(A beats B) ~ 1
