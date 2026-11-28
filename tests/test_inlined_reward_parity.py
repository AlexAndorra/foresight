"""Parity guard: the reward inlined in scripts/train_grpo.py must match the tested source.

The Kaggle container doesn't have the foresight package, so train_grpo.py inlines a copy of
foresight.rl.reward, and that copy is what trains the model. This test extracts the
sentinel-marked block, execs it in isolation (it depends only on json/re/numpy), and checks it
scores identically to ``foresight.rl.reward`` across parseable / unparseable / conversational /
weighted cases.
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from foresight.rl import reward as src

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_grpo.py"
_BEGIN = "# === BEGIN inlined reward"
_END = "# === END inlined reward ==="


def _load_inlined():
    """Exec just the inlined reward block from train_grpo.py and return its namespace."""
    text = _SCRIPT.read_text()
    start, end = text.index(_BEGIN), text.index(_END)
    block = text[start:end]
    ns = {"json": json, "re": re, "np": np}
    exec(compile(block, str(_SCRIPT), "exec"), ns)  # noqa: S102 - trusted in-repo source
    return ns


def _json_dist(p0, p1, p2, p3):
    return f'{{"0": {p0}, "1": {p1}, "2": {p2}, "3+": {p3}}}'


def test_inlined_block_is_present_and_extractable():
    ns = _load_inlined()
    assert "goal_log_score_reward" in ns and "parse_distribution" in ns


_COMPLETIONS = [
    _json_dist(0.7, 0.2, 0.07, 0.03),
    _json_dist(1.0, 0.0, 0.0, 0.0),  # confident, possibly wrong
    "no json here at all",  # unparseable -> floor
    [{"role": "assistant", "content": _json_dist(0.25, 0.25, 0.25, 0.25)}],  # conversational
    '{"0": 0.5, "1": 0.3, "2": 0.15, "3plus": 0.05}',  # alternate 3+ key spelling
    '{"0": 2, "1": 1, "2": 1, "3+": 0}',  # unnormalized -> renormalization branch
    '{"0": 0.9, "1": -0.2, "2": 0.2, "3+": 0.1}',  # negative -> clip branch
]
_OUTCOMES = [0, 3, 1, 2, 3, 0, 1]
_WEIGHTS = [1.0, 0.5, 2.0, 1.0, 0.8, 1.2, 0.6]


def test_inlined_reward_matches_source_with_weights():
    ns = _load_inlined()
    got = ns["goal_log_score_reward"](
        completions=_COMPLETIONS, goals_cats=_OUTCOMES, weight=_WEIGHTS
    )
    want = src.goal_log_score_reward(
        completions=_COMPLETIONS, goals_cats=_OUTCOMES, weight=_WEIGHTS
    )
    assert got == pytest.approx(want)


def test_inlined_reward_matches_source_unweighted():
    ns = _load_inlined()
    got = ns["goal_log_score_reward"](completions=_COMPLETIONS, goals_cats=_OUTCOMES)
    want = src.goal_log_score_reward(completions=_COMPLETIONS, goals_cats=_OUTCOMES)
    assert got == pytest.approx(want)


def test_inlined_default_floor_matches_source():
    ns = _load_inlined()
    assert ns["DEFAULT_FLOOR"] == pytest.approx(src.DEFAULT_FLOOR)
