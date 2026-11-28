"""Evaluate zero-shot Gemma and a tuned adapter on the 787 held-out matches, locally.

Greedy, unbatched decoding in bfloat16 (on Apple-Silicon MPS, CUDA, or CPU). gemma-3-4b-it
overflows float16, so the eval doesn't use it. Before each arm, a canary checks the model
gives finite logits and non-empty text (foresight.rl.evalgen). Raw completions are
checkpointed every N rows in --workdir, so a rerun resumes where it stopped, and the final
predictions go to artifacts/predictions/<label>_2324_2425.parquet.

Needs ``hf auth login`` and an accepted license for the gated google/gemma-3-4b-it. From the
repo root (for a quick check, add --limit 3 --out <scratch dir>):

    uv run --extra rl --with "torch>=2.2" --with "transformers>=4.50" --with peft \\
        --with accelerate python scripts/eval_local.py

runs gemma_zeroshot and sft_grpo (the default adapter). For the other published adapters, add:

    --skip-zeroshot --adapter alexandreandorra/gemma3-4b-grpo-run1 --tuned-label tuned_grpo_run1
    --skip-zeroshot --adapter alexandreandorra/gemma3-4b-grpo-run2 --tuned-label tuned_grpo_run2
    --skip-zeroshot --adapter alexandreandorra/gemma3-4b-sft-run1 --tuned-label sft_distill
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from foresight.interface import ID_COLS
from foresight.rl.evalgen import ensure_healthy, greedy_completion
from foresight.rl.evalio import assemble_frame, probs_from_texts

BASE = "google/gemma-3-4b-it"
DEFAULT_ADAPTER = "alexandreandorra/gemma3-4b-sft-grpo"  # SFT on the SFM teacher, then GRPO
DEFAULT_EVAL_DS = "alexandreandorra/foresight-grpo-eval"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="artifacts/predictions", help="final parquet dir")
    p.add_argument("--workdir", default="artifacts/eval_local", help="checkpoint dir")
    p.add_argument("--limit", type=int, default=None, help="first N rows only (quick check)")
    # Zero-shot Gemma often writes prose before its JSON: 256 tokens leaves room for both, so
    # its answers aren't cut mid-JSON. Clean JSON answers stop long before the cap.
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--checkpoint-every", type=int, default=20)
    p.add_argument("--adapter", default=DEFAULT_ADAPTER, help="PEFT adapter repo for the tuned arm")
    p.add_argument(
        "--eval-ds",
        default=DEFAULT_EVAL_DS,
        help="held-out prompts dataset (rebuild via prepare_grpo_dataset.py)",
    )
    p.add_argument(
        "--tuned-label",
        default="sft_grpo",
        help="model_name for the tuned arm (e.g. tuned_grpo_run2)",
    )
    p.add_argument(
        "--skip-zeroshot",
        action="store_true",
        help="only run the tuned arm (zeroshot parquet already produced)",
    )
    return p.parse_args()


def completions_for_arm(model, tok, prompts, arm, args):
    """Greedy completions for every prompt, checkpointed to {workdir}/{arm}_completions.parquet.

    The checkpoint keeps the raw texts keyed by row index, so there's a record of what the
    model actually said, and reruns resume instead of restarting.
    """
    ckpt = Path(args.workdir) / f"{arm}_completions.parquet"
    done = {}
    if ckpt.exists():
        prev = pd.read_parquet(ckpt)
        done = dict(zip(prev["row"], prev["text"]))
        stale = [k for k in done if not 0 <= k < len(prompts)]
        if stale and not args.limit:
            # A checkpoint indexing rows this dataset doesn't have was written against a
            # different dataset; resuming would stitch completions onto the wrong rows.
            raise RuntimeError(
                f"[{arm}] checkpoint {ckpt} has {len(stale)} out-of-range row indices "
                f"(e.g. {stale[:3]}); refusing to resume against a mismatched dataset."
            )
        done = {k: v for k, v in done.items() if 0 <= k < len(prompts)}
        print(f"[{arm}] resuming: {len(done)}/{len(prompts)} rows already done")

    def flush():
        rows = sorted(done)
        tmp = ckpt.with_suffix(".tmp.parquet")
        pd.DataFrame({"row": rows, "text": [done[r] for r in rows]}).to_parquet(tmp, index=False)
        tmp.replace(ckpt)

    t0, n_new = time.perf_counter(), 0
    for i, msgs in enumerate(prompts):
        if i in done:
            continue
        done[i] = greedy_completion(model, tok, msgs, max_new_tokens=args.max_new_tokens)
        n_new += 1
        if n_new % args.checkpoint_every == 0:
            flush()
            rate = (time.perf_counter() - t0) / n_new
            eta_h = rate * (len(prompts) - len(done)) / 3600
            print(
                f"[{arm}] {len(done)}/{len(prompts)} rows | {rate:.1f}s/row | ~{eta_h:.1f}h left",
                flush=True,
            )
    flush()
    return [done[i] for i in range(len(prompts))]


def main():
    args = parse_args()
    Path(args.workdir).mkdir(parents=True, exist_ok=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # The eval set is a single-split dataset; refuse anything else.
    splits = load_dataset(args.eval_ds)
    if len(splits) != 1:
        raise RuntimeError(f"{args.eval_ds} has splits {list(splits)}; expected exactly one.")
    ds = splits[next(iter(splits))]
    if "prompt" not in ds.column_names or "goals_cats" not in ds.column_names:
        raise RuntimeError(f"{args.eval_ds} columns {ds.column_names} lack prompt/goals_cats.")
    if args.limit:
        ds = ds.select(range(args.limit))
    prompts = [r["prompt"] for r in ds]
    y = np.array([int(r["goals_cats"]) for r in ds])
    ids = {c: [str(r[c]) for r in ds] for c in ID_COLS}
    print(f"eval rows: {len(prompts)} | device={device} dtype=bfloat16")

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16, attn_implementation="eager"
    ).to(device)
    model.eval()

    base_eos = model.generation_config.eos_token_id
    arms = ("gemma_zeroshot", args.tuned_label)
    if args.skip_zeroshot:
        arms = (args.tuned_label,)
    for arm in arms:
        if arm == args.tuned_label:
            from peft import PeftModel  # deferred: not needed for the zero-shot arm

            model = PeftModel.from_pretrained(model, args.adapter)
            model.eval()
            if model.generation_config.eos_token_id != base_eos:
                # If the adapter repo's generation_config overrode eos, this arm would stop
                # generating at a different point: an unfair asymmetry, not a model difference.
                raise RuntimeError(
                    f"adapter changed eos_token_id {base_eos} -> "
                    f"{model.generation_config.eos_token_id}; arms would not be comparable."
                )
        print(f"[{arm}] canary: {ensure_healthy(model, tok, prompts[0])!r}")
        texts = completions_for_arm(model, tok, prompts, arm, args)
        probs, rate = probs_from_texts(texts)
        print(f"[{arm}] parseable_rate={rate:.3f}")
        if rate < 0.5:
            raise RuntimeError(
                f"[{arm}] parseable_rate={rate:.3f}: most completions are not JSON "
                "distributions, so the parquet would measure the uniform fallback, not the "
                "model. Inspect the checkpointed completions before rerunning."
            )
        frame = assemble_frame(ids, arm, probs, y)
        out = Path(args.out) / f"{arm}_2324_2425.parquet"
        frame.to_parquet(out, index=False)
        print(f"[{arm}] wrote {out} ({len(frame)} rows)")
    print("DONE")


if __name__ == "__main__":
    main()
