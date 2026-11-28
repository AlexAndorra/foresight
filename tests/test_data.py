"""Tests for foresight.data: outcome classes and base rates."""

import numpy as np
import pytest

from foresight.data import base_rates, to_outcome


def test_to_outcome_clips_goal_counts_at_three_plus():
    # the ordered target is {0, 1, 2, 3+}; 3, 4, 5 goals all map to class 3
    np.testing.assert_array_equal(to_outcome([0, 1, 2, 3, 4, 5]), [0, 1, 2, 3, 3, 3])


def test_base_rates_are_class_frequencies_summing_to_one():
    rates = base_rates([0, 0, 0, 1, 2, 3])  # 3 zeros, then one each of 1, 2, 3
    np.testing.assert_allclose(rates, [0.5, 1 / 6, 1 / 6, 1 / 6])
    assert rates.sum() == pytest.approx(1.0)
