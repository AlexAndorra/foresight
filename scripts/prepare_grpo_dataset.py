"""Build the GRPO dataset from the player-match CSV and push it to the Hub.

The training rows are a class-balanced sample of train-season matches, each with its
no-leakage prompt in conversational form (TRL applies Gemma's chat template), its realized
``goals_cats``, and an importance ``weight`` that pulls the balanced mix back toward the
natural class prior. The 787 held-out matches go to ``<repo>-eval``, with their ID columns,
for scripts/eval_local.py.
Needs the ``rl`` extra and ``hf auth login``; ``--dry-run`` builds without pushing.

The datasets behind the published runs (seed 971):

    # Part 2, GRPO run 1 (full importance weights)
    uv run --extra rl python scripts/prepare_grpo_dataset.py --repo <user>/foresight-grpo \\
        --n-train 300 --beta 1.0
    # Part 2, GRPO run 2 (tempered weights)
    uv run --extra rl python scripts/prepare_grpo_dataset.py --repo <user>/foresight-grpo-b075 \\
        --n-train 600 --beta 0.75
    # Part 3, GRPO on top of the SFT adapter
    uv run --extra rl python scripts/prepare_grpo_dataset.py --repo <user>/foresight-grpo-b100 \\
        --n-train 600 --beta 1.0

The held-out set is the same for all three; scripts/eval_local.py reads
``<user>/foresight-grpo-eval``.
"""

import argparse

import numpy as np
import pandas as pd
from datasets import Dataset

from foresight.adapters.sfm import add_features, eval_on_known_players
from foresight.interface import ID_COLS
from foresight.rl.data import build_examples, class_balanced_sample, importance_weights

EVAL_SEASONS = ["2023/24", "2024/25"]


def _to_chat(example, weight):
    """Conversational format: TRL wraps this in gemma's chat template at train time."""
    return {
        "prompt": [{"role": "user", "content": example["prompt"]}],
        "goals_cats": int(example["goals_cats"]),
        "weight": float(weight),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Hub dataset id, e.g. <user>/foresight-grpo")
    ap.add_argument("--data", default="data/SFM_data_byPlayer.csv")
    ap.add_argument("--n-train", type=int, default=600, help="class-balanced training-sample size")
    ap.add_argument("--public", action="store_true", help="push public (default: private)")
    ap.add_argument(
        "--dry-run", action="store_true", help="build + print, but do NOT push (no auth needed)"
    )
    ap.add_argument("--seed", type=int, default=971)
    ap.add_argument(
        "--beta",
        type=float,
        default=1.0,
        help="importance-weight tempering: 1 = full prior recovery, 0 = uniform "
        "(see scripts/grpo_tempering_toy.py)",
    )
    args = ap.parse_args()

    df = add_features(pd.read_csv(args.data))
    train, evaluation = eval_on_known_players(df, EVAL_SEASONS)
    natural = train["goals_cats"].value_counts(normalize=True).sort_index().to_numpy()
    print(f"train pool {len(train)} | eval {len(evaluation)} | natural prior {natural.round(4)}")

    rng = np.random.default_rng(args.seed)
    sampled = class_balanced_sample(train, args.n_train, rng)
    weights = importance_weights(sampled["goals_cats"].to_numpy(), natural, beta=args.beta)
    train_rows = [_to_chat(ex, w) for ex, w in zip(build_examples(sampled), weights)]
    # held-out eval: carry the ID columns so scripts/eval_local.py can write a predictions file
    eval_rows = []
    for (_, row), ex in zip(evaluation.iterrows(), build_examples(evaluation)):
        eval_rows.append(
            {
                "prompt": [{"role": "user", "content": ex["prompt"]}],
                "goals_cats": int(ex["goals_cats"]),
                **{c: str(row[c]) for c in ID_COLS},
            }
        )

    # train and eval have different columns, so they go to two repos rather than one DatasetDict
    ds_train = Dataset.from_list(train_rows)
    ds_eval = Dataset.from_list(eval_rows)
    print("train:", ds_train)
    print("eval:", ds_eval)
    if args.dry_run:
        print("[dry-run] not pushing")
        return
    ds_train.push_to_hub(args.repo, private=not args.public)
    ds_eval.push_to_hub(f"{args.repo}-eval", private=not args.public)
    print(f"pushed -> {args.repo} (train) + {args.repo}-eval (eval w/ ID cols)")


if __name__ == "__main__":
    main()
