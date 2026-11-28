"""Tests for foresight.rl.sftdata: SFT-target string formatting and leakage guards.

The SFT targets are the demonstrations the model will imitate; a formatting bug here trains
the wrong forecaster. Pinned here: (1) the printed string must parse back
(via the same parse_distribution the reward and eval use) to a simplex that matches the
teacher up to rounding; (2) the printed numbers must sum to exactly 1 (largest-remainder
apportionment, not naive rounding); (3) the default of 4 decimals costs a negligible KL;
(4) eval-season rows must be structurally unable to enter the SFT dataset."""

import numpy as np
import pandas as pd
import pytest

from foresight.adapters.llm import parse_distribution
from foresight.rl.sftdata import assert_train_only, format_target, rounding_kl

TEACHER_ROWS = [
    np.array([0.695, 0.240, 0.055, 0.010]),
    np.array([0.38, 0.34, 0.18, 0.10]),
    np.array([0.8201, 0.1599, 0.0150, 0.0050]),
    np.array([0.97, 0.02, 0.007, 0.003]),  # rare-class probs below 2-decimal resolution
]


def test_format_target_round_trips_through_the_eval_parser():
    for probs in TEACHER_ROWS:
        text = format_target(probs, decimals=3)
        parsed = parse_distribution(text)
        assert parsed is not None, f"unparseable target: {text!r}"
        np.testing.assert_allclose(parsed, probs, atol=1.5e-3)


def test_format_target_is_fenced_json_with_the_canonical_keys():
    text = format_target(TEACHER_ROWS[0], decimals=3)
    assert text.startswith("```json\n") and text.rstrip().endswith("```")
    for key in ('"0"', '"1"', '"2"', '"3+"'):
        assert key in text


def test_format_target_printed_numbers_sum_exactly_to_one():
    """Naive per-entry rounding can print 0.999 or 1.001 total; largest-remainder cannot."""
    rng = np.random.default_rng(7)
    for _ in range(200):
        p = rng.dirichlet([0.8, 0.5, 0.3, 0.2])
        # parse_distribution renormalizes, so check the raw printed values instead
        import json
        import re

        obj = json.loads(re.search(r"\{.*\}", format_target(p, decimals=3), re.DOTALL).group(0))
        total = round(sum(obj.values()), 10)
        assert total == 1.0, f"printed values sum to {total} for {p}"


def test_format_target_preserves_rare_class_mass_at_3_decimals():
    """2 decimals floors p3+=0.003 to 0/0.01-steps; 3 decimals must keep it distinguishable."""
    text = format_target(np.array([0.97, 0.02, 0.007, 0.003]), decimals=3)
    parsed = parse_distribution(text)
    assert parsed[3] > 0.0
    assert abs(parsed[3] - 0.003) < 1.5e-3


def test_rounding_kl_shrinks_with_decimals_and_is_negligible_at_the_default():
    """On harsher-than-real rows, 3 decimals costs ~3e-4 nats (1.5% of the smallest gap we
    care about), too much; 4 decimals is the default because its cost is negligible."""
    rng = np.random.default_rng(11)
    probs = rng.dirichlet([0.8, 0.5, 0.3, 0.2], size=500)
    kl2 = rounding_kl(probs, decimals=2)
    kl3 = rounding_kl(probs, decimals=3)
    kl4 = rounding_kl(probs, decimals=4)
    assert kl4 < kl3 < kl2
    assert kl3 > 1e-4  # why the default is not 3 decimals
    assert kl4 < 1e-4  # rounding cost must be negligible vs the ~0.02-nat gaps we care about


def test_assert_train_only_passes_clean_and_raises_on_leakage():
    df = pd.DataFrame({"season": ["2021/2022", "2022/2023"], "x": [1, 2]})
    assert_train_only(df, eval_seasons=("2023/2024", "2024/2025"))  # no raise
    leaky = pd.DataFrame({"season": ["2022/2023", "2024/2025"], "x": [1, 2]})
    with pytest.raises(ValueError, match="eval season"):
        assert_train_only(leaky, eval_seasons=("2023/2024", "2024/2025"))
