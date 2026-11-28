"""Compare the forecasters on the held-out matches, from their prediction parquets.

Reads ``artifacts/predictions/*.parquet``, aligns them on (id_match, name_player) so every model
is scored on the same matches, and prints each model's mean log score with a 95%
Bayesian-bootstrap interval, then P(row beats column) from the paired bootstrap.

Run: ``uv run python scripts/run_report.py``
"""

import glob
import os

import numpy as np
import pandas as pd

from foresight.interface import PROB_COLS, PredictionSet
from foresight.scoring import log_score
from foresight.uncertainty import bayesian_bootstrap, score_difference_posterior

PRED_DIR = os.path.join("artifacts", "predictions")
SEED = 971


def load_aligned():
    """Load every prediction parquet, aligned on a common (id_match, name_player) set."""
    frames = {}
    for path in sorted(glob.glob(os.path.join(PRED_DIR, "*.parquet"))):
        frame = PredictionSet.from_parquet(path).frame.copy()
        frame["_key"] = frame["id_match"].astype(str) + "|" + frame["name_player"].astype(str)
        frames[frame["model_name"].iloc[0]] = frame.set_index("_key")
    common = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    aligned = {name: f.loc[common] for name, f in frames.items()}
    outcomes = next(iter(aligned.values()))["y"].to_numpy(int)
    probs = {name: f[PROB_COLS].to_numpy(float) for name, f in aligned.items()}
    return probs, outcomes


def score_table(probs, outcomes, rng):
    """Per-model mean log score with a 95% Bayesian-bootstrap interval."""
    rows, per_event_ls = [], {}
    for name, p in probs.items():
        ls = log_score(p, outcomes)
        per_event_ls[name] = ls
        lo, hi = np.quantile(bayesian_bootstrap(ls, 4000, rng), [0.025, 0.975])
        rows.append(
            {
                "model": name,
                "log_score": round(float(ls.mean()), 4),
                "ls_95CrI": f"[{lo:+.3f}, {hi:+.3f}]",
            }
        )
    table = pd.DataFrame(rows).sort_values("log_score", ascending=False).reset_index(drop=True)
    return table, per_event_ls


def beats_matrix(per_event_ls, rng):
    """P(row's mean log score > column's), via the paired score-difference posterior."""
    names = list(per_event_ls)
    mat = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            if a == b:
                continue
            diff = score_difference_posterior(per_event_ls[a], per_event_ls[b], rng=rng)
            mat.loc[a, b] = round(float(np.mean(diff > 0)), 2)
    return mat


def main():
    rng = np.random.default_rng(SEED)
    probs, outcomes = load_aligned()
    table, per_event_ls = score_table(probs, outcomes, rng)
    beats = beats_matrix(per_event_ls, rng)
    print(
        f"{len(outcomes)} held-out player-matches (2023/24 + 2024/25); higher log score is better\n"
    )
    print(table.to_string(index=False))
    print("\nP(row beats column) on log score:\n", beats.to_string())


if __name__ == "__main__":
    main()
