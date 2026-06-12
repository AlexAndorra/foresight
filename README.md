# foresight

**Grade any probabilistic forecaster — a Bayesian model, a base rate, or an LLM — on the same honest footing.**

![CI](https://github.com/AlexAndorra/foresight/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

`foresight` is a small, tested Python package that scores *any* forecaster which emits a probability distribution over outcomes. It asks the question most leaderboards skip — not just "was it right?" but "were its probabilities *honest*?" 

It runs like a blind audition: the judge hears only the forecast and what actually happened, never who's playing — so a four-billion-parameter language model and a peer-reviewed Bayesian model are graded by the very same ruler, a `(predicted_distribution, realized_outcome)` pair and nothing else.

## Why it exists

Plenty of tools tell you a model's accuracy. Far fewer tell you whether you can trust its *confidence* — whether the things it calls "70% likely" actually happen about 70% of the time. That gap is the difference between a number that looks good... and a number you'd bet on — and in probabilistic forecasting, it's the whole game.

So I built the small, reusable layer that measures it properly — proper scoring, calibration, and sharpness — and then pointed it at a question I genuinely didn't know the answer to:

> **Can an open, zero-shot LLM running on a laptop forecast football goalscorers as well as a peer-reviewed Bayesian model?**

**This is an open-garage project**, not meant to be production-grade (at least for now); that means built in the open and motivated by my own learning and curiosity while building [football models](https://www.soccerfactormodel.com/).

The short answer to my motivating question actually surprised me: a zero-shot 4-billion-parameter LLM forecasts goal classes about *twice as poorly* as simply quoting last season's frequencies, while the peer-reviewed Bayesian model slips only narrowly past that same humble baseline.

## How it works

Three ideas do the heavy lifting.

**Proper scoring rewards honesty, not bravado.** The headline metric, `log_score`, is simply the log-probability the forecaster placed on what actually happened. Put all of your confidence on the outcome that occurs and you earn the best score there is, `0`; spread it evenly across the four goal classes — an honest shrug — and you earn `log(1/4) ≈ −1.39`; pour confidence onto the *wrong* class and you are punished sharply. The reason this is the metric is that it is *proper*: the only way to maximize your expected score is to report what you truly believe. Bluffing is, mathematically, a losing strategy. (`foresight` also ships ordered RPS, multiclass Brier, and predictive entropy.)

**Calibration is measured on a discrete target, honestly.** A naive probability-integral-transform check piles probability mass at the category boundaries and cries "miscalibrated!" even for a flawless model. `foresight` uses the **randomized PIT**, `F(y−1) + U·p(y)`, which is genuinely Uniform(0, 1) exactly when the forecaster is calibrated — so on count data the diagnostic tells the truth instead of an artifact.

**The error bars let you actually compare.** Is a log score of −0.825 *really* better than −0.847, or just luckier on this particular held-out set? A bare gap can't say. So rather than quote the gap, `foresight` resamples the evaluation set with a Bayesian bootstrap and reports **P(A beats B)** — the probability that one forecaster out-scores another. It is model-agnostic by design: an LLM has no posterior of its own to quote, so the only way to put it and a Bayesian model on equal footing is to bootstrap the data they are both judged on.

Here are all three forecasters put through exactly that — per-class reliability and randomized-PIT calibration:

![calibration](artifacts/calibration.webp)

## Use it on your own forecaster

Any model that emits a simplex over the outcome classes plugs straight in — `foresight` never needs to know what produced the numbers:

```python
from foresight.scoring import log_score
from foresight.uncertainty import score_difference_posterior

# probs: (N, K) — one probability simplex per match; outcomes: (N,) — the realized class
mine     = log_score(my_probs, outcomes)     # per-match; higher is better, 0 is a perfect call
baseline = log_score(base_probs, outcomes)

# P(your forecaster beats the baseline) — model-agnostic, so it works even for an LLM with no posterior
p_better = (score_difference_posterior(mine, baseline) > 0).mean()
```

`calibration.reliability_table` and `calibration.randomized_pit` then tell you whether those probabilities are *honest*, not merely sharp.

## What's inside

```
src/foresight/
├── scoring.py        # log_score, ordered RPS, Brier, predictive entropy
├── calibration.py    # per-class reliability tables + randomized PIT
├── uncertainty.py    # Bayesian bootstrap + P(A beats B) — model-agnostic error bars
├── interface.py      # Forecaster protocol + validated PredictionSet + parquet I/O
├── data.py           # outcome binning, base rates, time splits
└── adapters/
    ├── sfm.py        # the hierarchical ordered-logistic Soccer Factor Model (PyMC / NumPyro)
    ├── base_rate.py  # empirical train-split frequencies
    ├── gemma.py      # local Gemma-3-4B via MLX (Apple Silicon)
    └── llm.py        # shared, defensive JSON → simplex elicitation parser
```

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). The scoring, calibration, uncertainty, and SFM code is pure-Python and runs anywhere; the local Gemma forecaster is an optional extra, because it runs on [MLX](https://github.com/ml-explore/mlx) (Apple Silicon only).

```bash
uv sync                      # the cross-platform core
uv run pytest -q             # the test suite

uv sync --extra local-llm    # adds the local Gemma forecaster (Apple Silicon)
```

Regenerate any forecaster's predictions and reassemble the report — all seeded, all reproducible:

```bash
uv run python scripts/make_predictions.py base_rate
uv run python scripts/make_predictions.py sfm        # fits the Bayesian model
uv run python scripts/make_predictions.py gemma      # first run: uv sync --extra local-llm
uv run python scripts/run_report.py                  # comparison table + calibration figure
```

The dataset is vendored at `data/SFM_data_byPlayer.csv`; point the scripts at your own copy with `FORESIGHT_DATA=/path/to/data.csv`.

## Credit

The Bayesian forecaster is the **Soccer Factor Model (SFM)** — a published hierarchical ordered-logistic model of player goalscoring by Maximilian Göbel and myself ([arXiv:2412.05911](https://arxiv.org/abs/2412.05911)). The paper reported ranking metrics only; the proper scoring, calibration, PIT, and LLM comparison here are new. The dataset — player-match goal records from the top-five European leagues — is vendored from our [football-modeling](https://github.com/AlexAndorra/football-modeling) project.

MIT licensed — see [LICENSE](LICENSE).
