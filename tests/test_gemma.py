"""Tests for the Gemma adapter's prompt builder — the no-leakage contract.

The real MLX elicitation is exercised by a smoke run, not a unit test.
"""

from foresight.adapters.gemma import build_prompt


def test_gemma_prompt_has_context_and_no_outcome_leakage():
    row = {
        "name_player": "erling-haaland",
        "name_team": "Manchester City",
        "name_opp": "Arsenal",
        "home_pitch": 1.0,
        "season": "2024/25",
        "goalsscored_cum_player": 120,
        "points_diff": 5.0,
        # outcome fields the prompt must NEVER read (sentinel 99):
        "goals_in_match": 99,
        "goal": 99,
        "goals_cats": 99,
    }
    prompt = build_prompt(row)
    assert "haaland" in prompt.lower()
    assert "arsenal" in prompt.lower()
    assert "json" in prompt.lower() and "3+" in prompt
    assert "99" not in prompt  # the realized outcome must not leak in
    assert "0.22" not in prompt  # no priming example numbers for the model to copy
