"""Tests for forecaster adapters."""

import numpy as np

from foresight.adapters.base_rate import predict_base_rate


def test_base_rate_predictions_broadcast_train_frequencies():
    # the base-rate forecaster ignores context: every row gets the train-split rates
    preds = predict_base_rate([0, 0, 0, 1, 2, 3], n_eval=5)
    assert preds.shape == (5, 4)
    np.testing.assert_allclose(preds[0], [0.5, 1 / 6, 1 / 6, 1 / 6])
    assert np.allclose(preds.sum(axis=1), 1.0)
