"""Generation-side eval helpers: chat encoding, greedy completion, and the model-health canary.

It imports torch, which the project env doesn't install: ``scripts/eval_local.py`` runs it with
``uv run --with torch ...``, and the test suite doesn't import it.

The canary guards against a silent failure: gemma-3-4b-it NaNs in float16 (its residual
stream overflows fp16's 65504 ceiling at activation-outlier channels), greedy argmax over NaN
logits emits token 0 = ``<pad>``, and ``skip_special_tokens`` then hides it as an empty
string, so the eval would score the uniform fallback instead of the model. ``ensure_healthy``
makes any such breakage a loud, diagnostic failure instead.
"""

import torch


def model_device(model):
    return next(model.parameters()).device


def encode_chat(tok, msgs, device):
    """Tokenize one conversation (list of role/content dicts) for generation."""
    return tok.apply_chat_template(
        [msgs], add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(device)


def greedy_completion(model, tok, msgs, max_new_tokens=256):
    """Deterministic completion for one prompt; returns the decoded new text only."""
    enc = encode_chat(tok, msgs, model_device(model))
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True)


def ensure_healthy(model, tok, msgs, max_new_tokens=16):
    """Check basic model health before an eval run; raise RuntimeError with diagnostics.

    Checks, on one representative prompt: (1) finite next-token logits (non-finite means
    the dtype/device combination is wrong for this model, not that the prompt is hard);
    (2) a short greedy completion decodes to non-empty text, with raw token ids in the
    error so an all-``<pad>`` failure is visible even though decoding hides it.
    """
    enc = encode_chat(tok, msgs, model_device(model))
    with torch.no_grad():
        last = (
            model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            .logits[0, -1]
            .float()
        )
        if not torch.isfinite(last).all():
            raise RuntimeError(
                f"canary: non-finite next-token logits (nan={int(last.isnan().sum())}, "
                f"inf={int(last.isinf().sum())} of {last.numel()}): wrong dtype for this "
                "model? gemma-3-4b overflows float16; use bfloat16 or float32."
            )
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    new = out[0, enc["input_ids"].shape[1] :]
    text = tok.decode(new, skip_special_tokens=True)
    if not text.strip():
        raise RuntimeError(
            f"canary: empty completion from healthy-looking logits; raw new token ids "
            f"{new.tolist()} (decoding may be hiding special tokens)."
        )
    return text
