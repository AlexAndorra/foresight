"""Base-rate forecaster: the train-split class frequencies, for every match.

The dumb baseline — it ignores context entirely. A real forecaster has to beat
"just predict how often each goal-count happens historically" to earn its keep.
"""

import numpy as np

from foresight.data import base_rates


def predict_base_rate(train_outcomes, n_eval):
    """Broadcast the train-split base rates to ``n_eval`` identical forecasts -> (n_eval, 4)."""
    rates = base_rates(train_outcomes)
    return np.tile(rates, (n_eval, 1))
