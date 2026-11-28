"""Tests for foresight.rl.data: packaging player-matches into a GRPO dataset.

Two jobs, both easy to get subtly wrong:

* package each prompt with its own realized class (``goals_cats``), so the reward can
  score them in alignment (the dataset is where that pairing starts);
* let training over-sample the rare high-goal classes for gradient coverage, but carry
  importance weights that pull the effective distribution back to the natural prior, so
  the policy calibrates to the distribution it will be evaluated on, not the training one.
"""

import numpy as np
import pandas as pd
import pytest

from foresight.rl.data import build_examples, class_balanced_sample, importance_weights


def _df(classes):
    """A minimal player-match frame: the fields build_prompt needs + goals_cats."""
    n = len(classes)
    return pd.DataFrame(
        {
            "name_player": [f"player-{i}" for i in range(n)],
            "name_team": ["Team A"] * n,
            "name_opp": ["Team B"] * n,
            "season": ["2019/20"] * n,
            "home_pitch": [1.0] * n,
            "goals_cats": list(classes),
        }
    )


# --- build_examples ----------------------------------------------------------


def test_build_examples_pairs_each_prompt_with_its_own_goal_class():
    ex = build_examples(_df([0, 2, 1]))
    assert [e["goals_cats"] for e in ex] == [0, 2, 1]
    assert all(type(e["goals_cats"]) is int for e in ex)  # plain int, not numpy
    assert all("forecasting how many goals" in e["prompt"] for e in ex)
    assert "2019/20" in ex[0]["prompt"]


# --- class_balanced_sample ---------------------------------------------------


def test_class_balanced_sample_evens_out_a_skewed_frame():
    df = _df([0] * 100 + [1] * 40 + [2] * 8 + [3] * 3)
    sample = class_balanced_sample(df, n_total=40, rng=np.random.default_rng(0))
    assert len(sample) == 40
    counts = sample["goals_cats"].value_counts().to_dict()
    for k in (0, 1, 2, 3):
        assert counts.get(k, 0) == 10  # 40 / 4 classes


def test_class_balanced_sample_resamples_a_rare_class_with_replacement():
    df = _df([0] * 100 + [3] * 2)  # only two examples of class 3
    sample = class_balanced_sample(df, n_total=20, rng=np.random.default_rng(0))
    assert (sample["goals_cats"] == 3).sum() == 10  # 10 drawn from 2 uniques -> replacement


# --- importance_weights ------------------------------------------------------

_NATURAL = np.array([0.70, 0.20, 0.07, 0.03])
_BALANCED = np.array([0] * 10 + [1] * 10 + [2] * 10 + [3] * 10)


def test_importance_weights_recover_the_natural_prior():
    w = importance_weights(_BALANCED, _NATURAL)
    total = w.sum()
    for k in range(4):
        assert w[_BALANCED == k].sum() / total == pytest.approx(_NATURAL[k])


def test_importance_weights_have_mean_one():
    assert importance_weights(_BALANCED, _NATURAL).mean() == pytest.approx(1.0)


def test_importance_weights_downweight_oversampled_rare_and_upweight_common():
    w = importance_weights(_BALANCED, _NATURAL)
    per_class = {k: w[_BALANCED == k][0] for k in range(4)}
    assert per_class[0] > 1.0  # class 0 is under-represented in a balanced sample
    assert per_class[3] < 1.0  # class 3 is over-represented
    assert per_class[0] > per_class[3]


def test_importance_weights_beta_one_is_default_behavior():
    w_default = importance_weights(_BALANCED, _NATURAL)
    w_beta1 = importance_weights(_BALANCED, _NATURAL, beta=1.0)
    np.testing.assert_allclose(w_beta1, w_default)


def test_importance_weights_beta_zero_is_uniform():
    """beta=0 = pure balanced training: every example weighs the same."""
    w = importance_weights(_BALANCED, _NATURAL, beta=0.0)
    np.testing.assert_allclose(w, 1.0)


def test_importance_weights_tempered_shrinks_the_spread_and_keeps_mean_one():
    """0<beta<1 interpolates: rare classes keep more gradient than beta=1 gives them,
    common classes less (countering rare-class gradient starvation), while mean 1 preserves
    reward scale."""
    w1 = importance_weights(_BALANCED, _NATURAL, beta=1.0)
    wt = importance_weights(_BALANCED, _NATURAL, beta=0.75)
    assert wt.mean() == pytest.approx(1.0)
    c0_1, c3_1 = w1[_BALANCED == 0][0], w1[_BALANCED == 3][0]
    c0_t, c3_t = wt[_BALANCED == 0][0], wt[_BALANCED == 3][0]
    assert c3_t > c3_1  # rare class regains signal
    assert c0_t < c0_1  # common class cedes it
    assert c0_t / c3_t < c0_1 / c3_1  # the starvation ratio shrinks
