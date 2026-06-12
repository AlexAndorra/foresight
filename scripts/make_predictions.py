"""Generate one forecaster's canonical predictions on the held-out set, reproducibly.

Usage:  uv run python scripts/make_predictions.py {base_rate|gemma|sfm}

Writes artifacts/predictions/<model>_2324_2425.parquet. Held-out = 2023/24 + 2024/25
(players seen in training). Everything is seeded; the SFM run also caches its trace and
prints R-hat / divergences so the headline is auditable + reproducible from version control.
"""

import os
import sys

import numpy as np
import pandas as pd

from foresight.adapters.base_rate import predict_base_rate
from foresight.adapters.gemma import gemma_forecast, load_gemma
from foresight.adapters.sfm import add_features, eval_on_known_players, sfm_forecast
from foresight.data import base_rates
from foresight.interface import ID_COLS, PredictionSet

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Vendored dataset (data/), overridable via $FORESIGHT_DATA so the repo clones-and-runs.
DATA = os.environ.get("FORESIGHT_DATA", os.path.join(_ROOT, "data", "SFM_data_byPlayer.csv"))
EVAL_SEASONS = ["2023/24", "2024/25"]
SEED = sum(map(ord, "foresight"))
OUT = "artifacts/predictions"


def main(model):
    df = add_features(pd.read_csv(DATA))
    train, evaluation = eval_on_known_players(df, EVAL_SEASONS)

    if model == "base_rate":
        probs = predict_base_rate(train["goals_cats"].to_numpy(), len(evaluation))
        name = "base_rate"
    elif model == "gemma":
        import mlx.core as mx

        mx.random.seed(SEED)
        m, tok = load_gemma()
        fallback = base_rates(train["goals_cats"].to_numpy())
        probs, parseable = gemma_forecast(
            evaluation.to_dict("records"),
            model=m,
            tokenizer=tok,
            fallback=fallback,
            temperature=0.5,
        )
        distinct = len(np.unique(np.round(probs[parseable], 2), axis=0))
        print(
            f"gemma: parseable={parseable.mean():.3f}  distinct={distinct}/{int(parseable.sum())}"
        )
        name = "gemma_3_4b"
    elif model == "sfm":
        import arviz as az

        evaluation, probs, idata = sfm_forecast(df, EVAL_SEASONS, random_seed=SEED)
        # Diagnostics first (in-memory, no backend needed), then best-effort trace cache.
        try:
            rhat = float(az.summary(idata)["r_hat"].max())
            ndiv = int(idata.sample_stats["diverging"].sum())
            print(f"sfm: max R-hat={rhat:.3f}  divergences={ndiv}")
        except Exception as exc:
            print("sfm diagnostics skipped:", exc)
        os.makedirs("artifacts", exist_ok=True)
        try:
            idata.to_netcdf("artifacts/sfm_idata.nc")
        except Exception as exc:
            print("trace cache skipped:", exc)
        name = "sfm"
    else:
        raise SystemExit(f"unknown model: {model!r} (use base_rate | gemma | sfm)")

    os.makedirs(OUT, exist_ok=True)
    ps = PredictionSet.from_arrays(
        probs, evaluation["goals_cats"].to_numpy(), evaluation[ID_COLS], name
    )
    out = os.path.join(OUT, f"{name}_2324_2425.parquet")
    ps.to_parquet(out)
    print(f"wrote {out} (n={len(evaluation)}, seed={SEED})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "base_rate")
