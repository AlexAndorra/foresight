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
"""SFT of Gemma-3-4B (QLoRA) on the SFM teacher's demonstrations (stage 1 of SFT -> GRPO).

Trains LoRA adapters to write the teacher's fenced-JSON distribution for each match prompt.
The data is conversational prompt/completion, so TRL masks the prompt and the loss covers the
demonstration tokens only. Configured through env vars, like train_grpo.py: run it on a free
Kaggle GPU through scripts/build_kaggle_kernel.py --script sft (see its docstring).
"""

import os

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def _unwrap_partial_forward(m):
    """Rebind an accelerate-hooked ``forward`` as a bound method.

    A 4-bit load with a device_map leaves ``model.forward = functools.partial(fn, model)``,
    which has no ``__func__``, and SFTTrainer reads ``forward.__func__`` when it starts.
    ``MethodType(fn, model)`` makes the same call, keeps the hooks, and has ``__func__``.
    """
    import functools
    import types

    if isinstance(m.forward, functools.partial) and not hasattr(m.forward, "__func__"):
        m.forward = types.MethodType(m.forward.func, m)
    return m


BASE_MODEL = os.environ.get("BASE_MODEL", "google/gemma-3-4b-it")
HUB_DATASET = os.environ["HUB_DATASET"]  # e.g. <user>/foresight-sft (from prepare_sft_dataset.py)
HUB_MODEL = os.environ["HUB_MODEL"]  # e.g. <user>/gemma3-4b-sft-run1
MAX_STEPS = int(os.environ.get("MAX_STEPS", "-1"))  # -1 -> train EPOCHS instead
EPOCHS = float(os.environ.get("EPOCHS", "1"))
LR = float(os.environ.get("LR", "1e-4"))  # LoRA-SFT convention; 10x the RL lr
PER_DEVICE_BATCH = int(os.environ.get("PER_DEVICE_BATCH", "4"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "4"))
MAX_LEN = int(os.environ.get("MAX_LEN", "1024"))

USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
COMPUTE_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
print(f"base={BASE_MODEL} dataset={HUB_DATASET} -> model={HUB_MODEL}")
print(f"cuda={torch.cuda.is_available()} bf16={USE_BF16} | steps={MAX_STEPS} epochs={EPOCHS}")
train_ds = load_dataset(HUB_DATASET, split="train")
print(f"SFT examples: {len(train_ds)} | columns: {train_ds.column_names}")
train_ds = train_ds.remove_columns(
    [c for c in train_ds.column_names if c not in ("prompt", "completion")]
)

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
        # Kaggle's GPU tier has two T4s, and TRL's loss fails on a model split across both.
        # The 4-bit model fits on one 16GB T4, so keep it on the first.
        device_map={"": 0},
        attn_implementation="eager",
    )
)
print(f"device map: {getattr(model, 'hf_device_map', None)}")
lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"
)

config = SFTConfig(
    output_dir=HUB_MODEL.split("/")[-1],
    push_to_hub=True,
    hub_model_id=HUB_MODEL,
    hub_strategy="every_save",
    max_steps=MAX_STEPS,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=PER_DEVICE_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,
    gradient_checkpointing=True,
    max_length=MAX_LEN,
    learning_rate=LR,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    optim="paged_adamw_8bit",
    logging_steps=10,
    save_strategy="steps",
    save_steps=500,
    save_total_limit=1,
    report_to="none",  # metrics print to the kernel log
    run_name=os.environ.get("RUN_NAME", "foresight-sft"),
    bf16=USE_BF16,
    fp16=not USE_BF16,
)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=train_ds,
    peft_config=lora,
    args=config,
)
print("starting SFT...")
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
