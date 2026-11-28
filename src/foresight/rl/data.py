"""Package player-matches into a GRPO training dataset.

``build_examples`` pairs each no-leakage prompt with its realized goal class. The headroom
over the base rate lives almost entirely in the rare high-goal classes, so
``class_balanced_sample`` over-samples them for gradient coverage, and ``importance_weights``
returns per-example weights that pull the effective training distribution back to the natural
prior, so the policy calibrates to the distribution it is evaluated on, not the (deliberately
skewed) training mix. The weights are applied per-prompt at train time; because they scale a
prompt's advantage, they only take effect under ``scale_rewards="none"`` (under std-scaling a
per-prompt constant cancels).
"""

import numpy as np
import pandas as pd

from foresight.adapters.gemma import build_prompt


def build_examples(df, class_col="goals_cats"):
    """List of ``{"prompt", "goals_cats"}`` dicts, one per row.

    ``goals_cats`` travels with each prompt so TRL passes it to the reward, which then
    scores each completion against its own match (see ``rl.reward``).
    """
    return [
        {"prompt": build_prompt(row), "goals_cats": int(row[class_col])} for _, row in df.iterrows()
    ]


def class_balanced_sample(df, n_total, rng, class_col="goals_cats"):
    """Sample ``n_total`` rows with (near-)equal counts per present class.

    Classes with fewer rows than their quota are drawn with replacement. The point is
    gradient coverage of the rare high-goal classes, with calibration restored separately
    by ``importance_weights``.
    """
    classes = np.sort(df[class_col].unique())
    base, rem = divmod(n_total, len(classes))
    parts = []
    for i, c in enumerate(classes):
        quota = base + (1 if i < rem else 0)
        pool = df.index[df[class_col] == c].to_numpy()
        idx = rng.choice(pool, size=quota, replace=len(pool) < quota)
        parts.append(df.loc[idx])
    out = pd.concat(parts, ignore_index=True)
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


def importance_weights(classes, natural_prior, beta=1.0):
    """Per-example weights mapping the sampled class mix back toward ``natural_prior``.

    ``w_i ∝ (natural_prior[c_i] / sampled_freq[c_i]) ** beta``, normalized to mean 1 (no
    overall reward rescale). ``beta=1`` recovers the natural prior exactly; ``beta=0`` is
    pure balanced training (uniform weights). Tempering (0 < beta < 1) trades a bounded
    marginal-calibration cost for rare-class gradient signal: at beta=1 a class-3 prompt
    carries ~1/70th the advantage of a class-0 prompt, so the model barely learns to correct
    its allocation on exactly those classes. In the tempering toy sim
    (``scripts/grpo_tempering_toy.py``), beta=0.75 gives a better log score and discrimination
    than beta=1 at short budgets (100-500 steps; beta=1 is ahead by 2500), while beta<=0.5's
    marginal distortion loses outright.
    """
    classes = np.asarray(classes)
    natural_prior = np.asarray(natural_prior, dtype=float)
    sampled_freq = np.bincount(classes, minlength=len(natural_prior)) / len(classes)
    w = (natural_prior[classes] / sampled_freq[classes]) ** beta
    return w / w.mean()
