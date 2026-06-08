"""Tests for foresight.interface — the Forecaster contract, validated PredictionSet,
and canonical parquet round-tripping (the only thing the evaluator consumes)."""

import numpy as np
import pandas as pd
import pytest

from foresight.interface import Forecaster, PredictionSet


def _toy_frame():
    return pd.DataFrame(
        {
            "id_match": ["m1", "m1"],
            "name_player": ["a", "b"],
            "season": ["2023/24", "2023/24"],
            "kick_off": ["2024-01-01", "2024-01-01"],
            "model_name": ["sfm", "sfm"],
            "p0": [0.6, 0.5],
            "p1": [0.3, 0.3],
            "p2": [0.07, 0.15],
            "p3plus": [0.03, 0.05],
            "y": [0, 2],
        }
    )


def test_prediction_set_exposes_probs_and_outcomes():
    ps = PredictionSet(_toy_frame())
    assert ps.probs.shape == (2, 4)
    np.testing.assert_allclose(ps.probs[0], [0.6, 0.3, 0.07, 0.03])
    assert ps.outcomes.tolist() == [0, 2]


def test_prediction_set_rejects_non_simplex_rows():
    bad = _toy_frame()
    bad.loc[0, "p0"] = 0.9  # row 0 now sums to > 1
    with pytest.raises(ValueError):
        PredictionSet(bad)


def test_prediction_set_rejects_out_of_range_outcome():
    bad = _toy_frame()
    bad.loc[0, "y"] = 4  # only {0,1,2,3} valid
    with pytest.raises(ValueError):
        PredictionSet(bad)


def test_prediction_set_parquet_round_trips(tmp_path):
    ps = PredictionSet(_toy_frame())
    path = tmp_path / "preds.parquet"
    ps.to_parquet(path)
    loaded = PredictionSet.from_parquet(path)
    np.testing.assert_allclose(loaded.probs, ps.probs)
    assert loaded.outcomes.tolist() == ps.outcomes.tolist()
    assert loaded.ids["id_match"].tolist() == ["m1", "m1"]


def test_forecaster_protocol_satisfied_by_a_predict_method():
    class Dummy:
        def predict(self, ctx):
            return np.array([0.25, 0.25, 0.25, 0.25])

    assert isinstance(Dummy(), Forecaster)  # runtime_checkable structural protocol
