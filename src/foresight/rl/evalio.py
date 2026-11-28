"""Eval-side pure logic: completion texts -> probability matrix -> run_report-schema frame.

Reuses ``parse_distribution``, the same parser the training reward uses, so the eval reads
completions exactly the way training scored them. Unparseable completions map to the uniform
distribution (the "model failed to answer" forecast). Misaligned inputs and rows that don't
sum to 1 raise.
"""

import numpy as np
import pandas as pd

from foresight.adapters.llm import parse_distribution  # same parser the training reward uses
from foresight.interface import ID_COLS, PredictionSet

UNIFORM = np.full(4, 0.25)


def probs_from_texts(texts):
    """Parse each completion into a length-4 simplex; unparseable -> uniform fallback.

    Returns (probs of shape (n, 4), parseable_rate). The rate is the instrument-health
    metric: a healthy model sits near 1.0, and ~0.0 means the numbers measure the
    fallback, not the model.
    """
    probs, parseable = [], 0
    for t in texts:
        dist = parse_distribution(t)
        probs.append(UNIFORM if dist is None else dist)
        parseable += dist is not None
    rate = parseable / len(texts) if texts else 0.0
    return np.array(probs, dtype=float).reshape(-1, 4), rate


def assemble_frame(ids, model_name, probs, y):
    """Build the run_report-schema DataFrame via the canonical validated ``PredictionSet``.

    Lengths are checked here first, with explicit error messages; row-sum and y-range
    validation come from ``PredictionSet.__post_init__``.
    """
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y)
    n = len(next(iter(ids.values())))
    if any(len(v) != n for v in ids.values()):
        raise ValueError("id columns have unequal lengths")
    if probs.shape != (n, 4):
        raise ValueError(f"probs shape {probs.shape} does not match {n} id rows")
    if len(y) != n:
        raise ValueError(f"y length {len(y)} does not match {n} id rows")
    ids_frame = pd.DataFrame({c: ids[c] for c in ID_COLS})
    return PredictionSet.from_arrays(probs, y, ids_frame, model_name).frame
