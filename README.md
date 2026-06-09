# foresight

**Model-agnostic forecast evaluation — proper scoring, calibration, and sharpness for probabilistic forecasters.**

![CI](https://github.com/AlexAndorra/foresight/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A small, tested package that grades *any* forecaster which emits a probability
distribution over outcomes — a Bayesian model, a base-rate, or a large language
model — on the same footing. The evaluator never knows which model produced the
predictions; it only sees `(predicted_distributions, realized_outcomes)`.

The driving question for the first study:

> **Can an open, zero-shot LLM forecast football goalscorers as well as a peer-reviewed Bayesian model?**

The `log_score` is built as a standalone, numpy-only primitive on purpose: in the
next phase it becomes the **reward for RL fine-tuning** — same function, no rewrite.

---

## Headline result

Forecasting per-player goal counts as an ordered category `{0, 1, 2, 3+}` on
**787 held-out player-matches** (seasons 2023/24 + 2024/25; train ≤ 2022/23;
players seen in training). Higher log score is better.

| forecaster            | log score | 95% CrI            |  RPS   | Brier  | entropy |
| --------------------- | --------: | :----------------- | :----: | :----: | :-----: |
| **SFM** (Bayesian)    | **−0.825**| [−0.884, −0.773]   | 0.098  | 0.471  |  0.807  |
| base-rate             |   −0.847  | [−0.906, −0.789]   | 0.101  | 0.484  |  0.800  |
| Gemma-3-4B (zero-shot)|   −1.613  | [−1.662, −1.567]   | 0.255  | 0.818  |  1.270  |

A peer-reviewed Bayesian model (SFM) edges out the base rate and **decisively**
beats a zero-shot 4B LLM, which forecasts goal classes about twice as poorly as
simply quoting the historical frequencies.

**The honest caveat** (reported, not buried): the SFM beats the base rate with
posterior probability ≈ 0.99 — but that edge is **concentrated in the rare
multi-goal matches**. Exclude games of ≥ 2 goals and the probability the SFM is
better drops to **0.62**. Its real value is calling the multi-goal games, not the
median 0/1-goal ones.

```
Per-class mean log-score edge (SFM − base-rate; > 0 means SFM better):
  class 0: n=525  edge=-0.0266
  class 1: n=208  edge=+0.0749
  class 2: n= 41  edge=+0.2329
  class 3: n= 13  edge=+0.4952

P(SFM beats base-rate): all rows=0.989 | excl. 3+ goals=0.935 | excl. ≥2 goals=0.622
```

Per-class reliability (calibration) and randomized-PIT histograms for all three
forecasters:

![calibration](artifacts/calibration.webp)

Every number above regenerates from version control with a fixed seed; the SFM
trace converged at max R-hat = 1.010 (12 divergences). See
[`artifacts/report.md`](artifacts/report.md).

---

## What's inside

```
src/foresight/
├── scoring.py        # log_score (the future RL reward), RPS, Brier, predictive entropy
├── calibration.py    # per-class reliability tables + randomized PIT (discrete target)
├── uncertainty.py    # Bayesian bootstrap + P(A beats B) — model-agnostic error bars
├── interface.py      # Forecaster protocol + validated PredictionSet + canonical parquet I/O
├── data.py           # outcome binning, base rates, time splits
└── adapters/
    ├── sfm.py        # the flagship hierarchical ordered-logistic model (PyMC 6 / NumPyro)
    ├── base_rate.py  # empirical train-split frequencies
    ├── gemma.py      # local Gemma-3-4B via MLX (Apple Silicon)
    └── llm.py        # shared, defensive JSON → simplex elicitation parser
```

Design principles:

- **Proper scoring rules** — `log_score` (the reward), the ordered, normalized
  `ranked_probability_score`, and multiclass `brier_score`. A confident-correct
  prediction scores 0; a uniform one scores `log(1/4)`.
- **Calibration on a discrete target** — a plain PIT piles mass at the category
  jumps and looks miscalibrated even when the model is perfect, so we use the
  **randomized PIT** `F(y−1) + U·p(y)`, which is Uniform(0,1) iff calibrated.
- **Two orthogonal kinds of uncertainty** — a Bayesian model's own posterior over
  its score, *and* a model-agnostic **Bayesian bootstrap** over the held-out set
  (the only option for an LLM, which has no posterior). Reported as **P(A beats B)**,
  not a bare gap.
- **Time-split only** — train on the past, evaluate on held-out future seasons.

The package is built test-first (TDD); the commit history is the RED→GREEN→REFACTOR
trail. The sanity tests assert the spec's invariants directly (confident-correct →
log score 0, uniform → max entropy `log 4`, perfectly-calibrated synthetic → flat PIT).

---

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). The scoring, calibration, uncertainty,
and SFM code is pure-Python and cross-platform; the Gemma adapter uses
[MLX](https://github.com/ml-explore/mlx), which is **Apple-Silicon-only**. MLX is
currently a hard dependency, so a full `uv sync` needs Apple Silicon today — making
it an optional extra (so the core installs on Linux/CI) is a small planned follow-up.

```bash
uv sync                                   # create the environment
uv run pytest -q                          # 40 tests

# regenerate each forecaster's canonical predictions (seeded, reproducible)
uv run python scripts/make_predictions.py base_rate
uv run python scripts/make_predictions.py sfm        # fits the Bayesian model
uv run python scripts/make_predictions.py gemma      # local LLM, Apple Silicon

# assemble the comparison report + calibration figure
uv run python scripts/run_report.py
```

The dataset is vendored at `data/SFM_data_byPlayer.csv`; point the scripts at your
own copy with `FORESIGHT_DATA=/path/to/data.csv`.

---

## Roadmap

1. **Evaluation harness + goalscorer showdown — done** (this repo).
2. **RL reward design — next.** The `log_score` becomes the per-sample reward in a
   GRPO loop (TRL on Hugging Face Jobs) that fine-tunes the open 4B model to maximize
   expected log score → a calibrated forecaster, with a before/after calibration plot.
   Only open weights are tunable, which is exactly why the open LLM is the protagonist.
3. **vs. the bookmakers — later.** Match-level aggregation against free closing odds.

---

## Provenance & credit

The Bayesian forecaster is the **Skellam Field Model (SFM)**, a published
hierarchical ordered-logistic model of player goalscoring — Andorra & Göbel,
[arXiv:2412.05911](https://arxiv.org/abs/2412.05911) — here ported from notebook to
a packaged PyMC 6 / NumPyro workflow. The published paper used ranking metrics only;
proper scoring, calibration, PIT, and the LLM comparison in this repo are new.

The dataset (player-match goal records, top-5 European leagues) is vendored from the
SFM project: [AlexAndorra/football-modeling](https://github.com/AlexAndorra/football-modeling).

MIT licensed — see [LICENSE](LICENSE).
