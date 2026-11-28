"""Shared LLM elicitation contract for the forecaster adapters.

We ask the model for P(player scores 0 / 1 / 2 / 3+) as a JSON object and parse it
into a length-4 simplex. Zero-shot small models wrap JSON in prose/code fences,
leave it unnormalized, or refuse, so the parser is lenient about format and returns
``None`` on failure; the caller tracks the parseable fraction.
"""

import json
import re

import numpy as np

# Accepted key spellings for each of the four ordered classes {0, 1, 2, 3+}.
_CLASS_KEYS = [("0",), ("1",), ("2",), ("3+", "3plus", "3 or more", "3")]


def parse_distribution(text):
    """Parse an LLM response into a length-4 simplex over {0, 1, 2, 3+}, or ``None``.

    Extracts the first JSON object, reads the four class probabilities (any accepted
    spelling), clips negatives, and normalizes. Returns ``None`` when there is no
    valid object, a class is missing, or the weights are non-positive.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(obj, dict):
        return None

    values = []
    for spellings in _CLASS_KEYS:
        key = next((k for k in spellings if k in obj), None)
        if key is None:
            return None
        try:
            values.append(float(obj[key]))
        except (TypeError, ValueError):
            return None

    arr = np.clip(np.array(values, dtype=float), 0.0, None)
    total = arr.sum()
    if total <= 0:
        return None
    return arr / total
