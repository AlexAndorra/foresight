"""Toy GRPO: does std scaling of the advantages miscalibrate a policy on zero-heavy data?

Simulates GRPO on a known problem: three match types with known goal distributions, a
per-type logit policy (Gaussian noise on the logits plays the temperature), G completions per
prompt scored by the log score against one realized outcome, group-relative advantages with
or without the std divisor, and a REINFORCE update. It compares the default
(``scale_rewards=True``) with no std divisor (``scale_rewards=False``, as in Dr. GRPO) against
the base rate and the truth. Trust the direction of the gap, not its size (the toy exaggerates
it); change GROUP, LR or SIGMA below to check that the direction holds.

Run: ``uv run python scripts/grpo_estimator_toy.py`` (writes artifacts/grpo_toy_estimator.webp).
"""

import numpy as np


SEED = 971

# Three context types with known true conditionals over {0,1,2,3+} and frequencies, chosen
# so the marginal is heavily zero-skewed like the real data and the headroom over the base
# rate lives in the rare high-goal classes (an "attacking" context the policy must learn to
# treat differently from the base rate).
TYPE_FREQ = np.array([0.70, 0.22, 0.08])
TRUE_COND = np.array(
    [
        [0.82, 0.16, 0.015, 0.005],  # defensive: almost all 0/1
        [0.62, 0.30, 0.06, 0.02],  # neutral
        [0.38, 0.34, 0.18, 0.10],  # attacking: real mass on 2 and 3+
    ]
)

SIGMA = 0.7  # exploration / temperature on the emitted logits
GROUP = 8  # G completions per prompt (TRL's default group size)
BATCH = 256  # prompts per optimizer step
STEPS = 4000
LR = 0.05


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def base_rate():
    """Marginal P(y): the policy's starting point and the baseline to beat."""
    return TYPE_FREQ @ TRUE_COND


def run_grpo(scale_rewards, rng):
    """Train the per-type logit policy with GRPO; return (logits, ls_history)."""
    br = base_rate()
    logits = np.tile(np.log(br), (len(TYPE_FREQ), 1))  # start at "base rate for everyone"
    history = []
    for step in range(STEPS):
        # sample a batch of prompts: a context type, then one realized outcome each
        t = rng.choice(len(TYPE_FREQ), size=BATCH, p=TYPE_FREQ)
        y = np.array([rng.choice(4, p=TRUE_COND[tt]) for tt in t])

        # G stochastic completions per prompt; score each against that prompt's single y
        eps = rng.normal(0.0, SIGMA, size=(BATCH, GROUP, 4))
        probs = softmax(logits[t][:, None, :] + eps)  # (B, G, 4)
        p_y = np.take_along_axis(probs, y[:, None, None].repeat(GROUP, 1), axis=2)[..., 0]
        rewards = np.log(np.maximum(p_y, 1e-12))  # (B, G) log_score, always finite

        # group-relative advantages per prompt, same math as group_advantages
        centered = rewards - rewards.mean(axis=1, keepdims=True)
        adv = (
            centered
            if not scale_rewards
            else centered / (rewards.std(axis=1, keepdims=True) + 1e-8)
        )

        # REINFORCE score function for the Gaussian-logit policy: ∇_μ log π = ε/σ²
        g = (adv[..., None] * eps).mean(axis=1) / SIGMA**2  # (B, 4) per-prompt gradient
        grad = np.zeros_like(logits)
        np.add.at(grad, t, g)
        grad /= np.maximum(np.bincount(t, minlength=len(TYPE_FREQ))[:, None], 1)
        logits += LR * grad

        if step % 50 == 0:
            history.append((step, expected_log_score(logits)))
    return logits, history


def expected_log_score(logits):
    """E_x E_{y|x}[log policy(y|x)] under the TRUE outcome distribution (higher better)."""
    p = softmax(logits)
    return float((TYPE_FREQ[:, None] * TRUE_COND * np.log(p)).sum())


def metrics(logits):
    p = softmax(logits)
    br = base_rate()
    per_class_edge = []
    for k in range(4):
        w = TYPE_FREQ * TRUE_COND[:, k]  # weight of prompts whose realized class is k
        edge = (w * (np.log(p[:, k]) - np.log(br[k]))).sum() / w.sum()
        per_class_edge.append(edge)
    kl = float((TYPE_FREQ[:, None] * TRUE_COND * np.log(TRUE_COND / p)).sum())
    return {
        "exp_log_score": expected_log_score(logits),
        "kl_to_truth": kl,
        "class0_mass": float((TYPE_FREQ * p[:, 0]).sum()),
        "entropy": float((TYPE_FREQ * -(p * np.log(p)).sum(axis=1)).sum()),
        "edge_vs_base": per_class_edge,
    }


def main():
    br = base_rate()
    print(f"marginal P(y) = {np.round(br, 3)}  (training seasons: [0.695 0.240 0.054 0.010])")
    ceiling = float((TYPE_FREQ[:, None] * TRUE_COND * np.log(TRUE_COND)).sum())
    base_ls = float((TYPE_FREQ[:, None] * TRUE_COND * np.log(br)).sum())
    print(f"expected log score  ceiling(true cond) = {ceiling:+.4f}   base rate = {base_ls:+.4f}\n")

    results = {}
    for scale in (True, False):
        rng = np.random.default_rng(SEED)
        logits, hist = run_grpo(scale, rng)
        m = metrics(logits)
        results[scale] = (m, hist)
        tag = (
            "scale_rewards=True  (default GRPO)"
            if scale
            else "scale_rewards=False (no std divisor, Dr. GRPO)"
        )
        print(tag)
        print(
            f"  expected log score = {m['exp_log_score']:+.4f}   (base {base_ls:+.4f}, ceiling {ceiling:+.4f})"
        )
        print(
            f"  KL(true‖policy)    = {m['kl_to_truth']:.4f}   class-0 mass = {m['class0_mass']:.3f} (base {br[0]:.3f})"
        )
        print(f"  entropy            = {m['entropy']:.4f}")
        print(f"  per-class edge vs base [0,1,2,3+] = {np.round(m['edge_vs_base'], 3)}\n")

    _plot(results, base_ls, ceiling, br)

    # verdict
    m_true, m_false = results[True][0], results[False][0]
    false_beats_base = m_false["exp_log_score"] > base_ls
    false_calibrated = m_false["kl_to_truth"] < m_true["kl_to_truth"]
    true_inflates_mode = m_true["class0_mass"] > m_false["class0_mass"]
    rare_edge_false = m_false["edge_vs_base"][2] + m_false["edge_vs_base"][3]
    rare_edge_true = m_true["edge_vs_base"][2] + m_true["edge_vs_base"][3]
    print("VERDICT")
    print(f"  scale_rewards=False beats base rate: {false_beats_base}")
    print(f"  scale_rewards=False better calibrated (lower KL): {false_calibrated}")
    print(f"  default GRPO inflates class-0 mass vs no-std: {true_inflates_mode}")
    print(
        f"  rare-class (2 & 3+) edge: no-std {rare_edge_false:+.3f} vs default {rare_edge_true:+.3f}"
    )
    if false_beats_base and false_calibrated and rare_edge_false > rare_edge_true:
        print(
            "  => no std scaling: it lands near the truth, while scaling piles probability on 0 goals."
        )
        print("     The size of that collapse is exaggerated by this toy; trust the direction,")
        print("     not the exact number.")
    else:
        print("  => inconclusive: no clear winner on this setting.")


def _plot(results, base_ls, ceiling, br):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    # left: convergence of expected log score
    for scale, style in ((True, "C3-"), (False, "C0-")):
        hist = results[scale][1]
        xs, ys = zip(*hist)
        ax1.plot(
            xs, ys, style, label="default (scale=True)" if scale else "no std divisor (scale=False)"
        )
    ax1.axhline(base_ls, ls="--", c="gray", label="base rate")
    ax1.axhline(ceiling, ls=":", c="green", label="ceiling (true cond.)")
    ax1.set(xlabel="GRPO step", ylabel="expected log score", title="Convergence")
    ax1.legend(fontsize=8)
    # right: per-class edge vs base rate
    x = np.arange(4)
    ax2.bar(
        x - 0.18,
        results[False][0]["edge_vs_base"],
        0.36,
        label="no std divisor (scale=False)",
        color="C0",
    )
    ax2.bar(
        x + 0.18, results[True][0]["edge_vs_base"], 0.36, label="default (scale=True)", color="C3"
    )
    ax2.axhline(0, c="k", lw=0.8)
    ax2.set(
        xticks=x,
        xticklabels=["0", "1", "2", "3+"],
        xlabel="realized class",
        ylabel="log-score edge vs base",
        title="Where each estimator gains/loses",
    )
    ax2.legend(fontsize=8)
    fig.tight_layout()
    out = "artifacts/grpo_toy_estimator.webp"
    fig.savefig(out, dpi=110)
    print(f"[saved {out}]\n")


if __name__ == "__main__":
    main()
