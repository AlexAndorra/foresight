"""Tests for the shared LLM elicitation parser — defensive JSON -> length-4 simplex.

Zero-shot small models wrap JSON in prose/fences, leave it unnormalized, or refuse;
the parser must survive all of that and return None when it genuinely can't parse.
"""

import numpy as np

from foresight.adapters.llm import parse_distribution


def test_parse_well_formed_json():
    out = parse_distribution('{"0": 0.6, "1": 0.3, "2": 0.08, "3+": 0.02}')
    np.testing.assert_allclose(out, [0.6, 0.3, 0.08, 0.02])


def test_parse_extracts_json_from_prose_and_code_fences():
    text = 'Sure!\n```json\n{"0": 0.5, "1": 0.4, "2": 0.07, "3+": 0.03}\n```\nHope that helps.'
    np.testing.assert_allclose(parse_distribution(text), [0.5, 0.4, 0.07, 0.03])


def test_parse_normalizes_unnormalized_weights():
    np.testing.assert_allclose(
        parse_distribution('{"0": 2, "1": 1, "2": 1, "3+": 0}'), [0.5, 0.25, 0.25, 0.0]
    )


def test_parse_returns_none_on_refusal_or_missing_classes():
    assert parse_distribution("I'm sorry, I can't predict that.") is None
    assert parse_distribution('{"0": 0.5}') is None  # classes 1/2/3+ missing
