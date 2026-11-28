"""Toy GRPO: does tempering the importance weights buy discrimination worth its calibration cost?

Class-balanced sampling + full importance weights (beta=1) starves rare classes of gradient
(class-3 weight ~0.04 on the real training mix, 0.064 in this toy): a policy trained this way
can learn a calibrated marginal with almost no discrimination, and mis-allocate exactly the
weight-starved classes. Tempered weights w = (natural/sampled)**beta trade marginal fidelity
for rare-class signal: a policy that stays a constant "parrot" converges to the beta-tempered
prior, costing KL(natural || tempered) ~0.02 nats at beta=0.75 and ~0.10 at beta=0.5 on the
real class mix. Tempering only pays if the extra signal turns into per-type discrimination
within the step budget. This sim measures that tradeoff directly, since here the true
per-type conditionals are known.

Arms: beta in {1, 0.75, 0.5, 0.25, 0} under balanced sampling, plus natural sampling with unit
weights (the "don't balance at all" alternative). Same policy/update as grpo_estimator_toy
(scale_rewards=False), at three step budgets (BUDGETS below).

Run: ``uv run python scripts/grpo_tempering_toy.py``
"""

import numpy as np

TYPE_FREQ = np.array([0.70, 0.22, 0.08])
TRUE_COND = np.array(
    [
        [0.82, 0.16, 0.015, 0.005],
        [0.62, 0.30, 0.06, 0.02],
        [0.38, 0.34, 0.18, 0.10],
    ]
)
SIGMA = 0.7
GROUP = 8
BATCH = 32
LR = 0.05
SEEDS = range(5)
BUDGETS = (100, 500, 2500)
NATURAL_Y = TYPE_FREQ @ TRUE_COND  # marginal P(y) ~ [0.741, 0.205, 0.038, 0.016]
P_TYPE_GIVEN_Y = (TYPE_FREQ[:, None] * TRUE_COND) / NATURAL_Y[None, :]  # (type, y) columns


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def sample_batch(rng, balanced):
    """(types, outcomes): balanced draws y uniformly then a type|y (the real pipeline's
    class_balanced_sample analog); natural draws type then y|type."""
    if balanced:
        y = rng.choice(4, size=BATCH)
        t = np.array([rng.choice(len(TYPE_FREQ), p=P_TYPE_GIVEN_Y[:, yy]) for yy in y])
    else:
        t = rng.choice(len(TYPE_FREQ), size=BATCH, p=TYPE_FREQ)
        y = np.array([rng.choice(4, p=TRUE_COND[tt]) for tt in t])
    return t, y


def run(beta, balanced, steps, rng):
    logits = np.tile(np.log(NATURAL_Y), (len(TYPE_FREQ), 1))  # start at base rate
    w_of_y = (NATURAL_Y / 0.25) ** beta if balanced else np.ones(4)
    w_of_y = w_of_y / (w_of_y.mean() if balanced else 1.0)  # mean-1 under the sampled mix
    for _ in range(steps):
        t, y = sample_batch(rng, balanced)
        eps = rng.normal(0.0, SIGMA, size=(BATCH, GROUP, 4))
        probs = softmax(logits[t][:, None, :] + eps)
        p_y = np.take_along_axis(probs, y[:, None, None].repeat(GROUP, 1), axis=2)[..., 0]
        rewards = np.log(np.maximum(p_y, 1e-12))
        adv = (rewards - rewards.mean(axis=1, keepdims=True)) * w_of_y[y][:, None]
        g = (adv[..., None] * eps).mean(axis=1) / SIGMA**2
        grad = np.zeros_like(logits)
        np.add.at(grad, t, g)
        grad /= np.maximum(np.bincount(t, minlength=len(TYPE_FREQ))[:, None], 1)
        logits += LR * grad
    return logits


def metrics(logits):
    p = softmax(logits)
    exp_ls = float((TYPE_FREQ[:, None] * TRUE_COND * np.log(p)).sum())
    marginal = TYPE_FREQ @ p
    # cond_kl: expected KL(truth || policy) over types. spread: mean L1 distance between each
    # type's forecast and the policy marginal (0 = no discrimination between types).
    cond_kl = float((TYPE_FREQ[:, None] * TRUE_COND * np.log(TRUE_COND / p)).sum())
    spread = float(np.abs(p - marginal[None, :]).sum(axis=1).mean())
    return exp_ls, cond_kl, marginal, spread


def main():
    truth_ls = float((TYPE_FREQ[:, None] * TRUE_COND * np.log(TRUE_COND)).sum())
    br_ls = float((TYPE_FREQ[:, None] * TRUE_COND * np.log(NATURAL_Y[None, :])).sum())
    print(f"bounds: truth {truth_ls:.4f} | base-rate parrot {br_ls:.4f} | budgets {BUDGETS}")
    arms = [
        ("balanced b=1.00", 1.00, True),
        ("balanced b=0.75", 0.75, True),
        ("balanced b=0.50", 0.50, True),
        ("balanced b=0.25", 0.25, True),
        ("balanced b=0.00", 0.00, True),
        ("natural  w=1   ", 1.00, False),
    ]
    for steps in BUDGETS:
        print(f"\n--- {steps} steps (x{BATCH} prompts x{GROUP} rollouts) ---")
        for name, beta, balanced in arms:
            ls, kl, marg, spread = zip(
                *(
                    metrics(run(beta, balanced, steps, np.random.default_rng(1000 + s)))
                    for s in SEEDS
                )
            )
            print(
                f"{name}  E[log score] {np.mean(ls):+.4f}±{np.std(ls):.4f}  "
                f"KL_cond {np.mean(kl):.4f}  type-spread {np.mean(spread):.3f}  "
                f"marginal {np.round(np.mean(marg, axis=0), 3)}"
            )


if __name__ == "__main__":
    main()
