"""The log score: the headline metric and the GRPO reward."""

import numpy as np

# Floor on the realized-outcome probability so log_score stays finite when a
# forecast assigns ~0 to what actually happened.
_PROB_FLOOR = 1e-12


def log_score(probs, outcome):
    """Log of the probability the forecast assigned to the realized outcome.

    Single forecast (``probs`` shape ``(K,)``) -> ``float``; batch (``(N, K)`` with ``(N,)``
    outcomes) -> ``(N,)`` array. Always <= 0, with 0 (its maximum) for a confident, correct
    call. The realized probability is floored at ``1e-12`` so the result is never ``-inf``.
    """
    probs = np.asarray(probs, dtype=float)
    if probs.ndim == 1:
        p = float(probs[outcome])
        return float(np.log(max(p, _PROB_FLOOR)))
    rows = np.arange(probs.shape[0])
    p = probs[rows, np.asarray(outcome)]
    return np.log(np.maximum(p, _PROB_FLOOR))
