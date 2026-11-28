# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "trl>=1.0.0",
#     "transformers>=4.50.0",
#     "peft>=0.13.0",
#     "bitsandbytes>=0.44.0",
#     "accelerate>=1.0.0",
#     "datasets>=3.0.0",
# ]
# ///
"""GRPO fine-tuning of Gemma-3-4B (QLoRA) to forecast goal-count distributions.

Each completion's JSON distribution is rewarded by its log score against the realized class,
times the prompt's importance weight, with ``scale_rewards="none"`` (no std divisor, as in
Dr. GRPO; see scripts/grpo_estimator_toy.py) and no KL penalty. The Kaggle container can't
import this repo, so the reward is inlined below; tests/test_inlined_reward_parity.py checks
it against ``foresight.rl.reward``.

Configured through env vars. Run it on a free Kaggle GPU through
scripts/build_kaggle_kernel.py, whose docstring has the commands for the published runs.
"""

import json
import os
import re

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

# === BEGIN inlined reward (parity-tested against foresight.rl.reward by test_inlined_reward_parity) ===
# Only json + re + numpy, so the parity test can exec this block alone.
_PROB_FLOOR = 1e-12
DEFAULT_FLOOR = float(np.log(_PROB_FLOOR))  # worst score; unparseable bottoms out here too
_CLASS_KEYS = [("0",), ("1",), ("2",), ("3+", "3plus", "3 or more", "3")]


def parse_distribution(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(obj, dict):
        return None
    values = []
    for spellings in _CLASS_KEYS:
        key = next((k for k in spellings if k in obj), None)
        if key is None:
            return None
        try:
            values.append(float(obj[key]))
        except (TypeError, ValueError):
            return None
    arr = np.clip(np.array(values, dtype=float), 0.0, None)
    total = arr.sum()
    return None if total <= 0 else arr / total


def _text(completion):
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        return completion[0].get("content", "")
    return str(completion)


def goal_log_score_reward(completions, goals_cats, weight=None, **kwargs):
    """log_score of each completion's distribution vs its own class, x importance weight."""
    weights = [1.0] * len(completions) if weight is None else weight
    out = []
    for c, y, w in zip(completions, goals_cats, weights):
        dist = parse_distribution(_text(c))
        score = (
            DEFAULT_FLOOR if dist is None else float(np.log(max(float(dist[int(y)]), _PROB_FLOOR)))
        )
        out.append(float(w) * score)
    return out


def parseable_rate_reward(completions, **kwargs):
    """Monitoring only (reward_weight 0): fraction of completions that parse to a simplex."""
    return [1.0 if parse_distribution(_text(c)) is not None else 0.0 for c in completions]


# === END inlined reward ===


def _unwrap_partial_forward(m):
    """Rebind an accelerate-hooked ``forward`` (a functools.partial, which has no ``__func__``)
    as a bound method, because TRL reads ``forward.__func__``. Calls are unchanged."""
    import functools
    import types

    if isinstance(m.forward, functools.partial) and not hasattr(m.forward, "__func__"):
        m.forward = types.MethodType(m.forward.func, m)
    return m


# --- config (env vars, set by scripts/build_kaggle_kernel.py) ------------------------------
BASE_MODEL = os.environ.get("BASE_MODEL", "google/gemma-3-4b-it")
# Optional: continue GRPO from an existing (e.g. SFT) adapter instead of a fresh LoRA.
ADAPTER = os.environ.get("ADAPTER", "")
HUB_DATASET = os.environ["HUB_DATASET"]  # e.g. <user>/foresight-grpo (from prepare_grpo_dataset.py)
HUB_MODEL = os.environ["HUB_MODEL"]  # e.g. <user>/gemma3-4b-grpo-run1
MAX_STEPS = int(os.environ.get("MAX_STEPS", "150"))
NUM_GENERATIONS = int(os.environ.get("NUM_GENERATIONS", "8"))
# The per-device batch counts completions and must be a multiple of NUM_GENERATIONS.
PER_DEVICE_BATCH = int(os.environ.get("PER_DEVICE_BATCH", str(NUM_GENERATIONS)))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "4"))
# Completions generated per pass: one per-device batch keeps the memory peak low.
GEN_BATCH = int(os.environ.get("GEN_BATCH", str(PER_DEVICE_BATCH)))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "1.0"))
LR = float(os.environ.get("LR", "1e-5"))

# bf16 if torch supports it on this GPU, else fp16.
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
COMPUTE_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
print(f"base={BASE_MODEL} dataset={HUB_DATASET} -> model={HUB_MODEL} | max_steps={MAX_STEPS}")
print(f"cuda={torch.cuda.is_available()} bf16={USE_BF16} -> compute dtype {COMPUTE_DTYPE}")
train_ds = load_dataset(HUB_DATASET, split="train")
print(f"train examples: {len(train_ds)} | columns: {train_ds.column_names}")

# QLoRA: 4-bit frozen base + LoRA adapters -> fits a single 16GB T4 cheaply.
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=COMPUTE_DTYPE,
    bnb_4bit_use_double_quant=True,
)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = _unwrap_partial_forward(
    AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb,
        torch_dtype=COMPUTE_DTYPE,
        # Kaggle's GPU tier has two T4s: keep the whole model on the first one.
        device_map={"": 0} if torch.cuda.is_available() else "auto",
        attn_implementation="eager",  # recommended for gemma-3 training; sdpa may be faster
    )
)
print(f"device map: {getattr(model, 'hf_device_map', None)}")
if ADAPTER:
    # Continue the existing adapter under the RL objective. No peft_config is passed to the
    # trainer in this mode; TRL trains the already-attached adapter.
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, ADAPTER, is_trainable=True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"continuing adapter {ADAPTER} | trainable params: {trainable:,}")
    if trainable == 0:
        raise SystemExit("adapter loaded with no trainable params: is_trainable failed")
    lora = None
else:
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"
    )

config = GRPOConfig(
    output_dir=HUB_MODEL.split("/")[-1],
    push_to_hub=True,
    hub_model_id=HUB_MODEL,
    hub_strategy="every_save",
    max_steps=MAX_STEPS,
    per_device_train_batch_size=PER_DEVICE_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,
    gradient_checkpointing=True,  # trade compute for memory so a 4B model fits a 16GB T4
    num_generations=NUM_GENERATIONS,
    generation_batch_size=GEN_BATCH,
    max_completion_length=64,  # the answer is a short JSON object
    temperature=TEMPERATURE,  # rollout diversity, so a group's answers differ
    # No KL penalty. From scratch, the reference would be zero-shot Gemma, which scores far
    # below the base rate; when continuing an adapter, it would be that adapter.
    beta=0.0,
    # No std scaling: it biases forecasts toward the most common outcome (see
    # scripts/grpo_estimator_toy.py).
    scale_rewards="none",
    # The "dapo" loss normalizes by the total number of completion tokens; "dr_grpo" gives the
    # literal Dr. GRPO loss.
    loss_type="dapo",
    learning_rate=LR,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    optim="paged_adamw_8bit",
    logging_steps=1,
    save_strategy="steps",
    save_steps=max(1, MAX_STEPS // 3),  # checkpoints at each third of the run
    save_total_limit=3,
    report_to="none",  # metrics print to the kernel log (logging_steps=1)
    run_name=os.environ.get("RUN_NAME", "foresight-grpo"),
    log_completions=True,
    reward_weights=[1.0, 0.0],  # optimize log-score; parseable_rate is monitored only
    bf16=USE_BF16,
    fp16=not USE_BF16,
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[goal_log_score_reward, parseable_rate_reward],
    train_dataset=train_ds,
    peft_config=lora,
    args=config,
)
print("starting GRPO...")
crashed = None
try:
    trainer.train()
except Exception as e:  # still push whatever was trained
    import traceback

    traceback.print_exc()
    crashed = e
steps_done = int(trainer.state.global_step)
print(f"global_step={steps_done} crashed={crashed!r}")
if crashed is not None:
    # mark the pushed adapter as incomplete
    from pathlib import Path

    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(config.output_dir) / "TRAIN_INCOMPLETE.txt").write_text(
        f"train() raised after global_step={steps_done}\n{crashed!r}\n"
    )
print("saving + pushing adapter...")
trainer.save_model()
trainer.push_to_hub()
print(f"done -> https://huggingface.co/{HUB_MODEL}")
