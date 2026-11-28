"""GRPO reward for the goal-forecasting policy.

The model emits a JSON distribution over {0, 1, 2, 3+} goals; the reward is the log
score of that distribution against the realized class (``foresight.scoring.log_score``,
a proper scoring rule, so the expected-reward optimum is the true conditional). Output
that fails to parse gets ``DEFAULT_FLOOR``, the worst score a real forecast can earn, so a
non-answer is never better than a confidently wrong answer.
"""

import numpy as np

from foresight.adapters.llm import parse_distribution
from foresight.scoring import log_score

# Worst log score a real forecast can earn: 0 mass on the realized class, floored at
# 1e-12 inside log_score. Unparseable output gets the same value.
DEFAULT_FLOOR = float(np.log(1e-12))


def _completion_text(completion):
    """The raw text of a completion, either a plain string or TRL's conversational
    format (a list of ``{"role", "content"}`` message dicts; the answer is
    ``completion[0]["content"]``)."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        return completion[0].get("content", "")
    return str(completion)


def score_completion(completion, outcome):
    """Reward for one completion: ``log_score(parsed, outcome)``, or ``DEFAULT_FLOOR``.

    ``completion`` is the model's output (raw text or conversational message list);
    ``outcome`` is the realized goal class in {0, 1, 2, 3}. Returns ``DEFAULT_FLOOR`` when
    the output does not parse into a simplex.
    """
    dist = parse_distribution(_completion_text(completion))
    if dist is None:
        return DEFAULT_FLOOR
    return float(log_score(dist, int(outcome)))


def goal_log_score_reward(completions, goals_cats, weight=None, **kwargs):
    """TRL GRPO reward: score each completion against its own realized class.

    Follows TRL's reward-function convention: ``completions`` plus dataset columns as keyword
    arguments (``goals_cats`` and the optional importance ``weight``, carried alongside each
    prompt). Extra columns TRL passes (``prompts``, ...) land in ``**kwargs``. ``weight``
    scales each reward, which under ``scale_rewards="none"`` scales that prompt's advantage;
    that's how the stratified training mix is pulled back to the natural class prior.
    Returns a plain ``list[float]``.
    """
    weights = [1.0] * len(completions) if weight is None else weight
    return [
        float(w) * score_completion(c, int(y)) for c, y, w in zip(completions, goals_cats, weights)
    ]
