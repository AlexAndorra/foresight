"""Football-specific data utilities for the SFM player-goals dataset.

Domain glue, deliberately kept out of the model-agnostic scoring core: collapse a
raw goal count to the ordered class {0, 1, 2, 3+} and compute empirical base rates.
"""

import numpy as np

N_CLASSES = 4  # {0, 1, 2, 3+}


def to_outcome(goals):
    """Collapse a raw goal count to the ordered class {0, 1, 2, 3+} (3 = "3 or more")."""
    return np.minimum(np.asarray(goals, dtype=int), N_CLASSES - 1)


def base_rates(outcomes):
    """Empirical class frequencies over {0, 1, 2, 3+} as a length-4 simplex."""
    outcomes = np.asarray(outcomes, dtype=int)
    counts = np.bincount(outcomes, minlength=N_CLASSES).astype(float)
    return counts / counts.sum()


def time_split(df, train_through, eval_season, season_col="season"):
    """Leakage-safe split by season.

    ``train`` = rows in seasons ``<= train_through``; ``eval`` = rows in
    ``eval_season``. Season labels ('YYYY/YY') sort chronologically, so a string
    ``<=`` is a temporal cutoff. Returns ``(train_df, eval_df)``.
    """
    train = df[df[season_col] <= train_through]
    evaluation = df[df[season_col] == eval_season]
    return train, evaluation
