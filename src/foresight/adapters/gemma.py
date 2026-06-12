"""Local open-LLM forecaster: Gemma 3 4B via MLX, zero-shot.

Builds a no-leakage match prompt, asks for a JSON distribution over {0, 1, 2, 3+}
goals, and parses it with the shared defensive parser. This is the local
open-weights forecaster; mlx_lm is lazy-imported so the package core stays
importable without it.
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
        'Respond with ONLY a JSON object whose keys are "0", "1", "2", "3+" and whose '
        "values are probabilities that sum to 1 (no other text, no worked example)."
    )


def load_gemma(model_id=DEFAULT_MODEL):
    """Load the local MLX Gemma model + tokenizer (lazy mlx_lm import)."""
    from mlx_lm import load

    return load(model_id)


def elicit(prompt, model, tokenizer, max_tokens=128, temperature=0.5):
    """Run one generation through the chat template; return raw text.

    Uses small-temperature sampling (not greedy) so the model isn't pinned to a single
    deterministic continuation. Seed mlx (``mx.random.seed``) upstream for reproducibility.
    """
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    templated = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
    )
    return generate(
        model,
        tokenizer,
        prompt=templated,
        max_tokens=max_tokens,
        sampler=make_sampler(temp=temperature),
        verbose=False,
    )


def gemma_forecast(
    rows, model=None, tokenizer=None, fallback=None, max_tokens=128, temperature=0.5
):
    """Forecast each row with Gemma; returns ``(probs (N,4), parseable_mask (N,))``.

    Unparseable responses fall back to ``fallback`` (default uniform) and are flagged
    ``False`` so the caller can report the parseable fraction.
    """
    if model is None:
        model, tokenizer = load_gemma()
    fallback = _UNIFORM if fallback is None else np.asarray(fallback, dtype=float)
    probs, parseable = [], []
    for row in rows:
        dist = parse_distribution(
            elicit(build_prompt(row), model, tokenizer, max_tokens, temperature)
        )
        parseable.append(dist is not None)
        probs.append(fallback if dist is None else dist)
    return np.array(probs), np.array(parseable)
