"""Tests for foresight.rl.evalio: completion texts -> probs -> run_report-schema frame.
Pins the uniform fallback, the output schema, and row alignment."""

import numpy as np
import pandas as pd
import pytest

from foresight.rl.evalio import assemble_frame, probs_from_texts


def _json_dist(p0, p1, p2, p3):
    return f'{{"0": {p0}, "1": {p1}, "2": {p2}, "3+": {p3}}}'


_TEXTS = [
    _json_dist(0.7, 0.2, 0.07, 0.03),
    "Sure! Here you go:\n```json\n" + _json_dist(0.1, 0.4, 0.4, 0.1) + "\n```",
    "no json here at all",  # unparseable -> uniform fallback
    _json_dist(2, 1, 1, 0),  # unnormalized -> renormalized
    "",  # empty completion (what fp16 NaN logits decode to) -> uniform fallback
]


def test_probs_from_texts_shapes_fallback_and_rate():
    probs, rate = probs_from_texts(_TEXTS)
    assert probs.shape == (5, 4)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    np.testing.assert_allclose(probs[0], [0.7, 0.2, 0.07, 0.03])
    np.testing.assert_allclose(probs[1], [0.1, 0.4, 0.4, 0.1])  # fenced JSON still parses
    np.testing.assert_allclose(probs[2], [0.25, 0.25, 0.25, 0.25])  # unparseable
    np.testing.assert_allclose(probs[3], [0.5, 0.25, 0.25, 0.0])  # renormalized
    np.testing.assert_allclose(probs[4], [0.25, 0.25, 0.25, 0.25])  # empty completion
    assert rate == pytest.approx(3 / 5)


def test_probs_from_texts_empty_input():
    probs, rate = probs_from_texts([])
    assert probs.shape == (0, 4)
    assert rate == 0.0


_IDS = {
    "id_match": ["m1", "m2"],
    "name_player": ["A", "B"],
    "season": ["2324", "2425"],
    "kick_off": ["k1", "k2"],
}


def test_assemble_frame_schema_and_alignment():
    probs = np.array([[0.7, 0.2, 0.07, 0.03], [0.25, 0.25, 0.25, 0.25]])
    df = assemble_frame(_IDS, "tuned_grpo", probs, np.array([0, 2]))
    assert list(df.columns) == [
        "id_match",
        "name_player",
        "season",
        "kick_off",
        "model_name",
        "p0",
        "p1",
        "p2",
        "p3plus",
        "y",
    ]
    assert len(df) == 2
    assert (df["model_name"] == "tuned_grpo").all()
    np.testing.assert_allclose(df[["p0", "p1", "p2", "p3plus"]].to_numpy(), probs)
    assert df["y"].tolist() == [0, 2]
    assert df["id_match"].tolist() == ["m1", "m2"]


def test_assemble_frame_rejects_misaligned_inputs():
    """Misaligned inputs would give a valid-looking parquet with the wrong rows."""
    with pytest.raises(ValueError):
        assemble_frame(_IDS, "x", np.full((3, 4), 0.25), np.array([0, 1, 2]))  # 3 probs vs 2 ids
    with pytest.raises(ValueError):
        assemble_frame(_IDS, "x", np.full((2, 4), 0.25), np.array([0]))  # 1 y vs 2 ids


def test_assemble_frame_rejects_nonsimplex_rows():
    """Rows must be distributions; catches an upstream normalization regression."""
    bad = np.array([[0.7, 0.2, 0.07, 0.03], [0.9, 0.9, 0.9, 0.9]])
    with pytest.raises(ValueError):
        assemble_frame(_IDS, "x", bad, np.array([0, 1]))


def test_roundtrip_texts_to_frame():
    probs, _ = probs_from_texts([_json_dist(0.6, 0.3, 0.08, 0.02), "garbage"])
    df = assemble_frame(_IDS, "gemma_zeroshot", probs, np.array([1, 0]))
    assert isinstance(df, pd.DataFrame)
    np.testing.assert_allclose(df.loc[1, ["p0", "p1", "p2", "p3plus"]].astype(float), 0.25)
