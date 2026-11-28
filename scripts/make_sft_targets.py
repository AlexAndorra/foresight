"""Generate the SFT teacher targets: the SFM's in-sample posterior predictive on the train years.

Fits the SFM on the training seasons (25 minutes or more; the trace is cached in
``artifacts/sfm_teacher_idata.nc`` and reused on later runs) and writes
``artifacts/sft_targets.parquet``: one row per train player-match with the teacher's class
probabilities. Before writing, it checks convergence (zero divergences and a bulk-ESS floor
on every parameter; R-hat <= 1.01 and agreement between the two halves of the chains on
``goals_scored_probs``, the targets themselves), that every row is a simplex, that the teacher
beats the base rate on its own train years, and that its per-class means track the empirical
frequencies.

Usage (the defaults are the published fit's settings):
    uv run python scripts/make_sft_targets.py
"""

import argparse
import os

import arviz as az
import numpy as np
import pandas as pd

from foresight.adapters.base_rate import predict_base_rate
from foresight.adapters.sfm import add_features, sfm_train_teacher
from foresight.interface import ID_COLS
from foresight.rl.sftdata import assert_train_only
from foresight.scoring import log_score

EVAL_SEASONS = ["2023/24", "2024/25"]
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("FORESIGHT_DATA", os.path.join(_ROOT, "data", "SFM_data_byPlayer.csv"))
OUT = os.path.join(_ROOT, "artifacts", "sft_targets.parquet")
IDATA = os.path.join(_ROOT, "artifacts", "sfm_teacher_idata.nc")
SEED = 971


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", action="store_true", help="ignore any cached trace")
    ap.add_argument("--draws", type=int, default=2500)
    ap.add_argument("--tune", type=int, default=3000)
    ap.add_argument("--target-accept", type=float, default=0.99)
    args = ap.parse_args()

    df = add_features(pd.read_csv(DATA))
    idata = None
    if not args.refit and os.path.exists(IDATA):
        idata = az.from_netcdf(IDATA)
        print(f"reusing cached trace {IDATA}")
    fresh_fit = idata is None
    train, probs, idata = sfm_train_teacher(
        df,
        EVAL_SEASONS,
        idata=idata,
        draws=args.draws,
        tune=args.tune,
        target_accept=args.target_accept,
        random_seed=SEED,
    )
    if fresh_fit:
        idata.to_netcdf(IDATA)  # cached before the checks, so a failing fit can be inspected
        print(f"cached trace -> {IDATA}")

    # Convergence, checked on the quantity we distill. A few parameters mix slowly (the
    # intercept and the long-timescale GP level are correlated at -0.83 in the posterior), so
    # their R-hats sit around 1.010-1.015, while the predictive probabilities converge.
    ess = az.ess(idata)
    min_ess = float(min(v.min() for v in ess.data_vars.values()))
    ndiv = int(idata.sample_stats["diverging"].sum().item())
    nchains = int(idata.posterior.sizes["chain"])
    pred_rhat = float(az.rhat(idata, var_names=["goals_scored_probs"])["goals_scored_probs"].max())
    gp = idata.posterior["goals_scored_probs"]
    half = gp.sel(chain=slice(0, nchains // 2 - 1)).mean(("chain", "draw")).values
    other = gp.sel(chain=slice(nchains // 2, None)).mean(("chain", "draw")).values
    dmax = float(np.abs(half - other).max())
    d99 = float(np.percentile(np.abs(half - other), 99))
    comp_rhat = sorted(
        ((float(v.max()), k) for k, v in az.rhat(idata).data_vars.items()), reverse=True
    )
    print(
        f"diagnostics: divergences={ndiv} min_ess_bulk={min_ess:.0f} chains={nchains} "
        f"| predictive_rhat={pred_rhat:.4f} | target chain-half dmax={dmax:.5f} d99={d99:.5f}"
    )
    print("highest component R-hats:", [(k, round(r, 4)) for r, k in comp_rhat[:3]])
    if ndiv > 0 or min_ess < 100 * nchains or pred_rhat > 1.01 or dmax > 3e-3 or d99 > 1.5e-3:
        raise SystemExit("convergence check failed: not writing targets from this fit")

    assert_train_only(train, EVAL_SEASONS)
    y = train["goals_cats"].to_numpy(int)
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6) or (probs < 0).any():
        raise SystemExit("teacher rows are not simplexes")
    teacher_ls = float(log_score(probs, y).mean())
    br = predict_base_rate(y, len(y))
    base_ls = float(log_score(br, y).mean())
    emp = np.bincount(y, minlength=4) / len(y)
    print(
        f"train rows: {len(train)} | teacher log score {teacher_ls:.4f} vs base rate {base_ls:.4f}"
    )
    print(f"teacher per-class means {probs.mean(0).round(4)} vs empirical {emp.round(4)}")
    if teacher_ls <= base_ls:
        raise SystemExit("teacher does not beat the base rate on train: not writing targets")
    if np.abs(probs.mean(0) - emp).max() > 0.05:
        raise SystemExit("teacher per-class means are >0.05 from the empirical frequencies")

    frame = train[ID_COLS + ["goals_cats"]].reset_index(drop=True).copy()
    for i, col in enumerate(["p0", "p1", "p2", "p3plus"]):
        frame[col] = probs[:, i]
    frame.to_parquet(OUT, index=False)
    print(f"wrote {OUT} ({len(frame)} rows)")


if __name__ == "__main__":
    main()
