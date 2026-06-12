"""Assemble the forecaster comparison from canonical prediction parquets.

Reads ``artifacts/predictions/*.parquet``, aligns them on (id_match, name_player) so
every model is scored on identical matches, and writes ``artifacts/report.md`` (per-model
log score / RPS / Brier / entropy with Bayesian-bootstrap CIs + pairwise P(A beats B))
plus ``artifacts/calibration.webp`` (per-class reliability + randomized-PIT histograms).

Run: ``uv run python scripts/run_report.py``
"""

import glob
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from foresight.calibration import randomized_pit, reliability_table  # noqa: E402
from foresight.interface import PROB_COLS, PredictionSet  # noqa: E402
from foresight.scoring import (  # noqa: E402
    brier_score,
    log_score,
    predictive_entropy,
    ranked_probability_score,
)
from foresight.uncertainty import bayesian_bootstrap, score_difference_posterior  # noqa: E402

ART = "artifacts"
PRED_DIR = os.path.join(ART, "predictions")
_SEED = sum(map(ord, "foresight"))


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
    """Per-model metrics with a Bayesian-bootstrap CI on the log score."""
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
                "RPS": round(ranked_probability_score(p, outcomes), 4),
                "Brier": round(brier_score(p, outcomes), 4),
                "entropy": round(float(np.mean(predictive_entropy(p))), 4),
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


def robustness_breakdown(probs, outcomes, rng, a="sfm", b="base_rate"):
    """Honest sensitivity for the headline A-vs-B claim: the per-class log-score edge
    and how P(A beats B) depends on the rare multi-goal rows."""
    if a not in probs or b not in probs:
        return None
    edge = log_score(probs[a], outcomes) - log_score(probs[b], outcomes)  # per-match A - B
    lines = [f"Per-class mean log-score edge ({a} - {b}; > 0 means {a} better):"]
    for k in range(4):
        m = outcomes == k
        if m.any():
            lines.append(f"  class {k}: n={int(m.sum()):4d}  edge={edge[m].mean():+.4f}")

    def p_beats(mask):
        return float(np.mean(bayesian_bootstrap(edge[mask], 4000, rng) > 0))

    lines.append(
        f"\nP({a} beats {b}): all rows={p_beats(np.ones(len(outcomes), bool)):.3f}  |  "
        f"excl. 3+ goals={p_beats(outcomes < 3):.3f}  |  excl. >=2 goals={p_beats(outcomes < 2):.3f}"
    )
    return "\n".join(lines)


def provenance():
    """Self-documenting footer: seed, held-out definition, and SFM convergence
    (read from the cached trace if present)."""
    parts = [f"seed={_SEED}; held-out = 2023/24 + 2024/25 (players seen in training)."]
    try:
        import arviz as az

        idata = az.from_netcdf("artifacts/sfm_idata.nc")
        rhat = float(az.summary(idata)["r_hat"].max())
        ndiv = int(idata.sample_stats["diverging"].sum())
        parts.append(f"SFM convergence: max R-hat={rhat:.3f}, divergences={ndiv}.")
    except Exception as exc:
        parts.append(f"(SFM convergence unavailable: {exc})")
    return " ".join(parts)


def calibration_figure(probs, outcomes, rng, path):
    """Per-class reliability (top row) + randomized-PIT histogram (bottom) per model."""
    n = len(probs)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 7), layout="constrained", squeeze=False)
    for j, (name, p) in enumerate(probs.items()):
        ax = axes[0, j]
        for k in range(4):
            mp, of, ct = reliability_table(p, outcomes, class_k=k, n_bins=8)
            mask = ct > 0
            ax.plot(mp[mask], of[mask], marker="o", lw=1, label=f"{k}")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set(
            title=f"{name}\nreliability",
            xlabel="predicted",
            ylabel="observed",
            xlim=(0, 1),
            ylim=(0, 1),
        )
        if j == 0:
            ax.legend(fontsize=7, title="class")
        ax2 = axes[1, j]
        ax2.hist(randomized_pit(p, outcomes, rng), bins=10, range=(0, 1), density=True, alpha=0.8)
        ax2.axhline(1.0, color="k", ls="--", lw=1)
        ax2.set(title="randomized PIT (flat = calibrated)", xlabel="PIT", ylim=(0, 2.5))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    rng = np.random.default_rng(_SEED)
    probs, outcomes = load_aligned()
    table, per_event_ls = score_table(probs, outcomes, rng)
    beats = beats_matrix(per_event_ls, rng)
    robustness = robustness_breakdown(probs, outcomes, rng)

    fig_note = ""
    try:
        path = os.path.join(ART, "calibration.webp")
        calibration_figure(probs, outcomes, rng, path)
        fig_note = f"\n![calibration]({os.path.basename(path)})\n"
    except Exception as exc:  # plotting is best-effort; never lose the table
        fig_note = f"\n_(calibration figure skipped: {exc})_\n"

    md = [
        f"# Forecaster comparison — {len(outcomes)} held-out player-matches (2023/24 + 2024/25)\n",
        "Higher log score is better; lower RPS / Brier is better. Goal-count classes {0, 1, 2, 3+}.\n",
        "```",
        table.to_string(index=False),
        "```",
        "\n## P(row beats column) on log score\n",
        "```",
        beats.to_string(),
        "```",
        "\n## Robustness of the headline (rare-event sensitivity)\n",
        "```",
        robustness if robustness else "(headline pair not present)",
        "```",
        "\n## Provenance\n",
        provenance(),
        fig_note,
    ]
    os.makedirs(ART, exist_ok=True)
    with open(os.path.join(ART, "report.md"), "w") as f:
        f.write("\n".join(md))
    print(table.to_string(index=False))
    print("\nP(row beats col) on log score:\n", beats.to_string())
    print(f"\nwrote {ART}/report.md{' + calibration.webp' if 'skipped' not in fig_note else ''}")


if __name__ == "__main__":
    main()
