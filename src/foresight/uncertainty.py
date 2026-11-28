"""Bayesian bootstrap (Rubin, 1981) over the held-out matches.

Dirichlet(1, ..., 1) weights over the per-match scores give a posterior over the mean score,
and, on paired per-match differences, P(A beats B). It works for any forecaster, LLMs included.
"""

import numpy as np


def bayesian_bootstrap(values, n_draws=4000, rng=None):
    """Posterior over the mean of ``values``: ``(n_draws,)`` Dirichlet-weighted means."""
    rng = np.random.default_rng() if rng is None else rng
    values = np.asarray(values, dtype=float)
    n = values.shape[0]
    weights = rng.dirichlet(np.ones(n), size=n_draws)  # (n_draws, n)
    return weights @ values


def score_difference_posterior(scores_a, scores_b, rng=None, n_draws=4000):
    """Posterior over the mean *paired* score difference ``A - B``.

    Both forecasters are scored on the same matches, so differences are paired per match.
    For the log score (higher is better), ``mean(draws > 0)`` is P(A beats B).
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    return bayesian_bootstrap(a - b, n_draws=n_draws, rng=rng)
