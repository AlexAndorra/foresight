"""Package the SFT demonstrations and push them to the Hub.

Reads ``artifacts/sft_targets.parquet`` (from make_sft_targets.py), rebuilds each train row's
prompt with ``build_prompt``, and writes the teacher's distribution as the fenced-JSON
completion (``foresight.rl.sftdata.format_target``): a prompt/completion dataset for TRL's
SFTTrainer. It re-derives the train split and refuses to run unless every row's ID columns
match the targets file. Needs the ``rl`` extra and ``hf auth login``; ``--dry-run`` builds
without pushing.

The dataset behind the published SFT run (18,895 rows):
    uv run --extra rl python scripts/prepare_sft_dataset.py --repo <user>/foresight-sft
"""

import argparse
import os

import pandas as pd

from foresight.adapters.gemma import build_prompt
from foresight.adapters.sfm import add_features, eval_on_known_players
from foresight.interface import ID_COLS, PROB_COLS
from foresight.rl.sftdata import assert_train_only, format_target

EVAL_SEASONS = ["2023/24", "2024/25"]
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("FORESIGHT_DATA", os.path.join(_ROOT, "data", "SFM_data_byPlayer.csv"))
TARGETS = os.path.join(_ROOT, "artifacts", "sft_targets.parquet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Hub dataset id, e.g. <user>/foresight-sft")
    ap.add_argument("--decimals", type=int, default=4, help="print precision (4: KL cost <1e-4)")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    targets = pd.read_parquet(TARGETS)
    df = add_features(pd.read_csv(DATA))
    train, _ = eval_on_known_players(df, EVAL_SEASONS)
    train = train.reset_index(drop=True)
    assert_train_only(train, EVAL_SEASONS)
    if len(train) != len(targets):
        raise SystemExit(f"row count mismatch: train {len(train)} vs targets {len(targets)}")
    for c in ID_COLS:
        if not (train[c].astype(str).to_numpy() == targets[c].astype(str).to_numpy()).all():
            raise SystemExit(f"ID column {c!r} differs between the split and the targets")

    probs = targets[PROB_COLS].to_numpy(float)
    rows = [
        {
            "prompt": [{"role": "user", "content": build_prompt(row)}],
            "completion": [{"role": "assistant", "content": format_target(p, args.decimals)}],
            "goals_cats": int(row["goals_cats"]),
        }
        for (_, row), p in zip(train.iterrows(), probs)
    ]
    print(f"SFT examples: {len(rows)}")
    print("sample completion:\n" + rows[0]["completion"][0]["content"])

    from datasets import Dataset

    ds = Dataset.from_list(rows)
    if args.dry_run:
        print(ds)
        print("[dry-run] not pushing")
        return
    ds.push_to_hub(args.repo, private=not args.public)
    print(f"pushed -> {args.repo}")


if __name__ == "__main__":
    main()
