"""SFT-target construction: teacher distributions -> demonstration strings, safely.

The model is trained to imitate these strings (token-level cross-entropy), so the format must
be exactly what the eval parses and the RL reward scores: a fenced JSON distribution over
{"0","1","2","3+"}. Two properties are enforced: printed values sum to exactly 1
(largest-remainder apportionment at the chosen decimal resolution; naive rounding prints
0.999s), and no positive-probability class is printed as 0 (a demonstrated "exactly zero" is
a log-score trap the RL stage would have to unlearn, so every positive class keeps at least
one printed unit). ``rounding_kl`` measures the information lost to printing, to pick the
precision.
"""

import numpy as np

_KEYS = ["0", "1", "2", "3+"]


def _apportion(probs, units):
    """Integer allocation of ``units`` proportional to ``probs`` (largest remainder), with
    every positive-probability class floored at 1 unit. Returns ints summing to ``units``."""
    probs = np.asarray(probs, dtype=float)
    raw = probs * units
    alloc = np.floor(raw).astype(int)
    alloc = np.where((probs > 0) & (alloc == 0), 1, alloc)
    diff = units - int(alloc.sum())
    if diff > 0:  # hand out remaining units by largest fractional remainder
        order = np.argsort(-(raw - np.floor(raw)))
        for i in range(diff):
            alloc[order[i % len(alloc)]] += 1
    elif diff < 0:  # rare: the 1-unit floors overshot; take back from the largest allocations
        order = np.argsort(-alloc)
        taken = 0
        for i in order:
            while taken < -diff and alloc[i] > 1:
                alloc[i] -= 1
                taken += 1
        if taken < -diff:
            raise ValueError(f"cannot apportion {probs} into {units} units")
    return alloc


def format_target(probs, decimals=4):
    """Teacher distribution -> the fenced-JSON demonstration string."""
    probs = np.asarray(probs, dtype=float)
    if probs.shape != (4,) or (probs < 0).any() or not np.isclose(probs.sum(), 1.0, atol=1e-6):
        raise ValueError(f"teacher probs must be a length-4 simplex, got {probs}")
    units = 10**decimals
    alloc = _apportion(probs, units)
    lines = ",\n".join(f'  "{k}": {v / units:.{decimals}f}' for k, v in zip(_KEYS, alloc))
    return "```json\n{\n" + lines + "\n}\n```"


def printed_values(probs, decimals=4):
    """The exact numeric values format_target prints (for fidelity measurement)."""
    units = 10**decimals
    return _apportion(probs, units) / units


def rounding_kl(probs, decimals=4):
    """Mean KL(teacher || printed) over rows: the information cost of the print precision."""
    probs = np.atleast_2d(np.asarray(probs, dtype=float))
    printed = np.vstack([printed_values(p, decimals) for p in probs])
    p = np.clip(probs, 1e-15, None)
    q = np.clip(printed, 1e-15, None)
    return float((probs * np.log(p / q)).sum(axis=1).mean())


def assert_train_only(df, eval_seasons):
    """Structural leakage guard: refuse any frame containing eval-season rows."""
    bad = df["season"].isin(list(eval_seasons))
    if bad.any():
        seasons = sorted(df.loc[bad, "season"].unique())
        raise ValueError(f"SFT data contains eval season rows: {seasons}")
