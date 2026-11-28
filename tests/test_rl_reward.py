"""Tests for foresight.rl.reward, the GRPO reward wrapper.

The reward turns a model's emitted JSON into a log score against the realized goal
class, with a finite floor for output that fails to parse. Two properties get the most
tests, because getting either wrong silently corrupts training:

1. the reward is always finite: an ``-inf`` reward would wreck GRPO's advantages;
2. in a batch, each completion is scored against its own outcome, read from the
   ``goals_cats`` argument TRL passes, not from a fixed list.
"""

import numpy as np
import pytest

from foresight.rl.reward import DEFAULT_FLOOR, goal_log_score_reward, score_completion


def _json(p0, p1, p2, p3):
    """A valid JSON simplex over {0, 1, 2, 3+} in the format the prompt asks for."""
    return f'{{"0": {p0}, "1": {p1}, "2": {p2}, "3+": {p3}}}'


# --- score_completion: one completion at a time --------------------------------


def test_parseable_completion_scores_its_log_score():
    # 0.7 mass on the realized class 0 -> log(0.7)
    assert score_completion(_json(0.7, 0.2, 0.07, 0.03), 0) == pytest.approx(np.log(0.7))


def test_unparseable_completion_returns_the_floor():
    assert score_completion("I think maybe two goals?", 1) == pytest.approx(DEFAULT_FLOOR)


def test_parseable_but_wrong_is_scored_on_its_merits_not_treated_as_unparseable():
    # a humble-but-wrong forecast (only 0.1 on the realized class) must be scored by
    # the proper rule (~ -2.30), not lumped in with a non-answer at the floor.
    assert score_completion(_json(0.1, 0.3, 0.3, 0.3), 0) == pytest.approx(np.log(0.1))


def test_reward_is_always_finite():
    # a confident-but-wrong parseable forecast (0 mass on truth) and pure garbage
    # both stay finite, at the same floor.
    assert np.isfinite(score_completion(_json(1.0, 0.0, 0.0, 0.0), 3))
    assert np.isfinite(score_completion("not json at all", 0))
    assert score_completion(_json(1.0, 0.0, 0.0, 0.0), 3) == pytest.approx(DEFAULT_FLOOR)


# --- goal_log_score_reward: the TRL-facing batch -----------------------------


def test_batch_scores_each_completion_against_its_own_outcome():
    c0 = _json(0.9, 0.04, 0.03, 0.03)  # bets on class 0
    c1 = _json(0.04, 0.9, 0.03, 0.03)  # bets on class 1
    rewards = goal_log_score_reward(completions=[c0, c1], goals_cats=[0, 1])
    assert rewards == pytest.approx([np.log(0.9), np.log(0.9)])


def test_batch_reads_outcomes_from_the_argument_not_a_global():
    # Same completions, different outcomes -> different rewards. A reward that
    # closed over a fixed outcome list would return identical values for both calls.
    c0 = _json(0.9, 0.04, 0.03, 0.03)
    c1 = _json(0.04, 0.9, 0.03, 0.03)
    aligned = goal_log_score_reward(completions=[c0, c1], goals_cats=[0, 1])
    swapped = goal_log_score_reward(completions=[c0, c1], goals_cats=[1, 0])
    assert aligned == pytest.approx([np.log(0.9), np.log(0.9)])
    assert swapped == pytest.approx([np.log(0.04), np.log(0.04)])


def test_batch_tolerates_extra_kwargs_trl_passes_through():
    # TRL hands the reward fn `prompts` and other columns; the signature must
    # absorb them without breaking.
    out = goal_log_score_reward(
        completions=[_json(0.25, 0.25, 0.25, 0.25)],
        goals_cats=[2],
        prompts=["irrelevant prompt text"],
        name_player=["Someone"],
    )
    assert out == pytest.approx([np.log(0.25)])


def test_batch_returns_a_plain_list_of_python_floats():
    # TRL expects list[float]; numpy scalars can break its bookkeeping downstream.
    out = goal_log_score_reward(completions=[_json(0.25, 0.25, 0.25, 0.25)], goals_cats=[2])
    assert isinstance(out, list)
    assert all(type(x) is float for x in out)


def test_scores_a_conversational_completion_by_its_content():
    # an instruct model returns message dicts, not raw strings; the reward must read
    # completion[0]["content"] (TRL's conversational format).
    msg = [{"role": "assistant", "content": _json(0.7, 0.2, 0.07, 0.03)}]
    assert score_completion(msg, 0) == pytest.approx(np.log(0.7))


def test_importance_weight_scales_each_reward():
    # the per-prompt weight pulls the stratified training mix back to the natural prior;
    # it scales the reward (and hence the advantage, under scale_rewards="none").
    c = _json(0.7, 0.2, 0.07, 0.03)
    base = goal_log_score_reward(completions=[c], goals_cats=[0])
    weighted = goal_log_score_reward(completions=[c], goals_cats=[0], weight=[2.0])
    assert weighted[0] == pytest.approx(2.0 * base[0])
