"""Outcome classes for the player-goals dataset: {0, 1, 2, 3+} and their base rates."""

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
