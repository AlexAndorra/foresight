"""Tests for foresight.scoring: the log score, both the headline metric and the GRPO reward."""

import numpy as np
import pytest

from foresight.scoring import log_score


@pytest.mark.parametrize(
    "probs, outcome, expected",
    [
        # a confident, correct prediction scores 0, the maximum of the log score
        ([1.0, 0.0, 0.0], 0, 0.0),
        # in general it is the log of the probability assigned to the realized outcome
        ([0.7, 0.2, 0.1], 0, np.log(0.7)),
        # a uniform forecast over K=4 scores log(1/4), the max-entropy reference
        ([0.25, 0.25, 0.25, 0.25], 2, np.log(0.25)),
    ],
)
def test_log_score_is_log_prob_of_realized_outcome(probs, outcome, expected):
    assert log_score(np.asarray(probs), outcome) == pytest.approx(expected)


def test_log_score_vectorizes_over_a_batch():
    # scoring the whole held-out set at once: (N, K) probs + (N,) outcomes -> (N,) scores
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]])
    outcomes = np.array([0, 2])
    np.testing.assert_allclose(log_score(probs, outcomes), [np.log(0.7), np.log(0.3)])


def test_log_score_floors_zero_probability_to_stay_finite():
    # a forecast that put 0 on the realized outcome must score very negative but
    # FINITE -- a -inf score would be unusable downstream.
    score = log_score(np.array([1.0, 0.0]), 1)
    assert np.isfinite(score)
    assert score < -20.0
