"""Local open-LLM forecaster: Gemma 3 4B via MLX, zero-shot.

Builds a no-leakage match prompt, asks for a JSON distribution over {0, 1, 2, 3+}
goals, and parses it with the shared defensive parser. This is the open model that
becomes the Act-2 RL fine-tuning target. mlx_lm is lazy-imported so the package
core stays importable without it.
"""

import numpy as np

from foresight.adapters.llm import parse_distribution

DEFAULT_MODEL = "mlx-community/gemma-3-4b-it-4bit"

# Only these pre-match fields ever reach the prompt — never the outcome.
_UNIFORM = np.full(4, 0.25)


def build_prompt(row):
    """Build a zero-shot elicitation prompt from a player-match row (no outcome)."""
    home = "at home" if float(row.get("home_pitch", 0)) >= 0.5 else "away"
    player = str(row["name_player"]).replace("-", " ").title()
    return (
        "You are forecasting how many goals a football player scores in a single match.\n"
        f"Player: {player}\n"
        f"Team: {row['name_team']} (playing {home})\n"
        f"Opponent: {row['name_opp']}\n"
        f"Season: {row['season']}\n"
        f"Player's cumulative goals in the dataset so far: {row.get('goalsscored_cum_player', 'unknown')}\n"
        f"Team-minus-opponent league points: {row.get('points_diff', 'unknown')}\n\n"
        "Give the probability the player scores exactly 0, 1, 2, or 3+ goals in this match.\n"
        'Respond with ONLY a JSON object like {"0": 0.7, "1": 0.22, "2": 0.06, "3+": 0.02}.\n'
        "The four probabilities must sum to 1."
    )


def load_gemma(model_id=DEFAULT_MODEL):
    """Load the local MLX Gemma model + tokenizer (lazy mlx_lm import)."""
    from mlx_lm import load

    return load(model_id)


def elicit(prompt, model, tokenizer, max_tokens=128):
    """Run one zero-shot generation through the chat template; return raw text."""
    from mlx_lm import generate

    templated = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
    )
    return generate(model, tokenizer, prompt=templated, max_tokens=max_tokens, verbose=False)


def gemma_forecast(rows, model=None, tokenizer=None, fallback=None, max_tokens=128):
    """Forecast each row with Gemma; returns ``(probs (N,4), parseable_mask (N,))``.

    Unparseable responses fall back to ``fallback`` (default uniform) and are flagged
    ``False`` so the caller can report the parseable fraction.
    """
    if model is None:
        model, tokenizer = load_gemma()
    fallback = _UNIFORM if fallback is None else np.asarray(fallback, dtype=float)
    probs, parseable = [], []
    for row in rows:
        dist = parse_distribution(elicit(build_prompt(row), model, tokenizer, max_tokens))
        parseable.append(dist is not None)
        probs.append(fallback if dist is None else dist)
    return np.array(probs), np.array(parseable)
