"""Tests for foresight.data — outcome derivation, base rates, leakage-safe split."""

import numpy as np
import pandas as pd
import pytest

from foresight.data import base_rates, time_split, to_outcome


def test_to_outcome_clips_goal_counts_at_three_plus():
    # the ordered target is {0, 1, 2, 3+}; 3, 4, 5 goals all map to class 3
    np.testing.assert_array_equal(to_outcome([0, 1, 2, 3, 4, 5]), [0, 1, 2, 3, 3, 3])


def test_base_rates_are_class_frequencies_summing_to_one():
    rates = base_rates([0, 0, 0, 1, 2, 3])  # 3 zeros, then one each of 1, 2, 3
    np.testing.assert_allclose(rates, [0.5, 1 / 6, 1 / 6, 1 / 6])
    assert rates.sum() == pytest.approx(1.0)


def test_time_split_partitions_by_season_without_leakage():
    # 'YYYY/YY' labels sort chronologically, so <= train_through is the past
    df = pd.DataFrame(
        {"season": ["2021/22", "2022/23", "2023/24", "2024/25"], "x": [1, 2, 3, 4]}
    )
    train, evaluation = time_split(df, train_through="2022/23", eval_season="2023/24")
    assert train["season"].tolist() == ["2021/22", "2022/23"]
    assert evaluation["season"].tolist() == ["2023/24"]
