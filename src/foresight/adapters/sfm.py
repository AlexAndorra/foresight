"""SFM adapter — port of the flagship ordered-categorical Soccer Factor Model.

Source: ``01_SFM/00_code/001_SFM/SFM-PAR-OOS.ipynb`` (Andorra & Goebel 2024,
arXiv:2412.05911). The model is a hierarchical ordered-logistic on the player
goal class {0, 1, 2, 3+}: a per-player effect (baseline + ZeroSumNormal), two
HSGPs (within-season over gameday + a long-run aging curve over per-player season
index), standardized factors [share_center, home_pitch, points_diff], and
player-specific cutpoints.

The data-prep here is pure pandas/numpy. The model build/fit/predict (added
alongside) lazy-import PyMC so the package core stays free of heavy deps.
"""

import numpy as np
import pandas as pd

from foresight.data import to_outcome

# Factor order matters — it must match the PyMC "factor" coord in the model.
FACTORS = ["share_center", "home_pitch", "points_diff"]

# Lengthscale priors: the maximum-entropy InverseGamma placing 94% of its mass in each
# plausible-lengthscale window, pz.maxent(InverseGamma, lo, hi, mass=0.94). Frozen here as the
# exact values behind the published result. preliz 0.26 now resolves into the numpy-2 / pymc-6
# stack and reproduces the short/long scales to <1e-4; its solver lands ~8% off on the flat
# medium ridge, so we keep the published originals rather than silently shift the fitted model.
# Reproduce:
#   uv run --with "preliz==0.26.0" --with "arviz-base" \
#     python -c "import preliz as pz; print(pz.maxent(pz.InverseGamma(), 2, 5, mass=0.94, plot=False))"
_LS_PRIORS = {
    "short": (18.120722, 58.500243),  # within-season, 2-5 days
    "medium": (33.378283, 738.230091),  # within-season, 15-30 days
    "long": (12.965401, 46.201884),  # long-run aging curve, 2-6 seasons
}


def season_number(df, player_col="name_player", season_col="season"):
    """Per-player chronological season index (0, 1, 2, ...) — the maturity coordinate."""
    return df.groupby(player_col)[season_col].transform(lambda s: s.factorize(sort=True)[0])


def add_features(df):
    """Add the model's derived columns: ``season_nbr``, ``share_center``, ``goals_cats``.

    Drops rows with undefined ``share_center`` (no recorded positional games),
    matching the source notebook.
    """
    df = df.copy()
    df["season_nbr"] = season_number(df)
    games = df[["N_games_left", "N_games_center", "N_games_right"]].sum(axis=1)
    df["share_center"] = df["N_games_center"] / games
    df["goals_cats"] = to_outcome(df["goals_in_match"])
    return df.dropna(subset=["share_center"]).reset_index(drop=True)


def eval_on_known_players(df, eval_seasons, season_col="season", player_col="name_player"):
    """Global time split for the forecast eval.

    ``eval_seasons`` is one season label or a collection of them. ``train`` = all
    seasons strictly before the earliest eval season; ``eval`` = rows in
    ``eval_seasons`` whose player appears in ``train``. New players are dropped
    because the model carries a per-player parameter (the SFM's own OOS constraint).
    """
    if isinstance(eval_seasons, str):
        eval_seasons = [eval_seasons]
    eval_seasons = set(eval_seasons)
    cutoff = min(eval_seasons)
    train = df[df[season_col] < cutoff]
    known = set(train[player_col].unique())
    evaluation = df[df[season_col].isin(eval_seasons) & df[player_col].isin(known)]
    return train.reset_index(drop=True), evaluation.reset_index(drop=True)


def _factor_matrix(frame, pd_mean, pd_std):
    """[share_center, home_pitch, standardized points_diff] in FACTORS order."""
    return np.column_stack(
        [
            frame["share_center"].to_numpy(float),
            frame["home_pitch"].to_numpy(float),
            (frame["points_diff"].to_numpy(float) - pd_mean) / pd_std,
        ]
    )


def build_sfm_model(train, unique_gamedays, unique_seasons):
    """Build the ordered-categorical SFM on ``train`` (the published SFM-PAR-OOS model).

    GP grids (``unique_gamedays``, ``unique_seasons``) come from the *complete* data so
    held-out gamedays/seasons stay in range. Returns ``(model, ctx)`` where ``ctx`` holds
    the player order + the train points_diff scaler stats needed to transform the OOS set.
    """
    import pymc as pm
    import pytensor.tensor as pt
    from scipy.stats import norm

    players = np.sort(train["name_player"].unique())
    pd_mean = float(train["points_diff"].mean())
    pd_std = float(train["points_diff"].std()) or 1.0

    player_idx = pd.Categorical(train["name_player"], categories=players).codes
    gameday_idx = pd.Categorical(train["gameday"], categories=unique_gamedays).codes
    season_idx = train["season_nbr"].to_numpy()

    m_within, c_within = pm.gp.hsgp_approx.approx_hsgp_hyperparams(
        x_range=[0.0, float(unique_gamedays.max())],
        lengthscale_range=[5.0, 25.0],
        cov_func="matern52",
    )
    m_long, c_long = pm.gp.hsgp_approx.approx_hsgp_hyperparams(
        x_range=[0.0, float(unique_seasons.max())],
        lengthscale_range=[2.0, 6.0],
        cov_func="matern52",
    )

    emp = train["goals_cats"].value_counts(normalize=True).sort_index().to_numpy()
    delta_prior = np.diff(norm.ppf(emp.cumsum()[:-1]))  # latent-scale cutpoint gaps
    (a_s, b_s), (a_m, b_m), (a_l, b_l) = (
        _LS_PRIORS["short"],
        _LS_PRIORS["medium"],
        _LS_PRIORS["long"],
    )

    coords = {
        "factor": FACTORS,
        "gameday": unique_gamedays,
        "player": players,
        "season": unique_seasons,
        "timescale": ["short", "medium", "long"],
        "obs_id": np.arange(len(train)),
    }
    with pm.Model(coords=coords) as model:
        factor_data = pm.Data(
            "factor_data", _factor_matrix(train, pd_mean, pd_std), dims=("obs_id", "factor")
        )
        gameday_id = pm.Data("gameday_id", gameday_idx, dims="obs_id")
        player_id = pm.Data("player_id", player_idx, dims="obs_id")
        season_id = pm.Data("season_id", season_idx, dims="obs_id")
        goals_obs = pm.Data("goals_obs", train["goals_cats"].to_numpy(), dims="obs_id")

        # Per-player effect: shared baseline + zero-sum player deviations
        sd = pm.Exponential("player_effect_diversity", 1.0)
        baseline = pt.sqrt(5.0**2 + sd**2 / len(players)) * pm.Normal("baseline")
        player_effect = pm.Deterministic(
            "player_effect",
            baseline + pm.ZeroSumNormal("player_effect_raw", sigma=sd, dims="player"),
            dims="player",
        )

        # Two HSGPs: within-season (short+medium) over gameday, long-run aging over season
        x_gamedays = pm.Data("X_gamedays", unique_gamedays.astype(float), dims="gameday")[:, None]
        x_seasons = pm.Data("X_seasons", unique_seasons.astype(float), dims="season")[:, None]
        amplitude = pm.Exponential("amplitude", lam=-np.log(0.01) / 2.0, dims="timescale")
        ls = pm.InverseGamma("ls", alpha=[a_s, a_m, a_l], beta=[b_s, b_m, b_l], dims="timescale")
        cov_short = amplitude[0] ** 2 * pm.gp.cov.Matern52(1, ls=ls[0])
        cov_medium = amplitude[1] ** 2 * pm.gp.cov.Matern52(1, ls=ls[1])
        cov_within = cov_short + cov_medium
        cov_long = amplitude[2] ** 2 * pm.gp.cov.Matern52(1, ls=ls[2])

        gp_within = pm.gp.HSGP(m=[m_within], c=c_within, cov_func=cov_within)
        phi_w, sqrt_psd_w = gp_within.prior_linearized(X=x_gamedays)
        coeffs_w = pm.Normal("basis_coeffs_within", shape=gp_within.n_basis_vectors)
        f_within = pm.Deterministic("f_within", phi_w @ (coeffs_w * sqrt_psd_w), dims="gameday")

        gp_long = pm.gp.HSGP(m=[m_long], c=c_long, cov_func=cov_long)
        phi_l, sqrt_psd_l = gp_long.prior_linearized(X=x_seasons)
        coeffs_l = pm.Normal("basis_coeffs_long", shape=gp_long.n_basis_vectors)
        f_long = pm.Deterministic("f_long", phi_l @ (coeffs_l * sqrt_psd_l), dims="season")

        alpha = pm.Deterministic(
            "alpha",
            player_effect[player_id] + f_within[gameday_id] + f_long[season_id],
            dims="obs_id",
        )
        slope = pm.Normal("slope", sigma=2.5, dims="factor")
        eta = pm.Deterministic("eta", alpha + pm.math.dot(factor_data, slope), dims="obs_id")

        # Player-specific ordered cutpoints (softplus-positive gaps from an offset)
        offset = 4.0
        delta_mean = pm.Normal("delta_mean", mu=delta_prior * offset, sigma=1, shape=2)
        delta_sigma = pm.Exponential("delta_sigma", 1.0, shape=2)
        delta_player = delta_mean + delta_sigma * pm.Normal("delta_player", shape=(len(players), 2))
        cutpoints = pm.Deterministic(
            "cutpoints",
            pt.concatenate(
                [
                    pt.full((len(players), 1), offset),
                    pt.cumsum(pt.softplus(delta_player), axis=-1) + offset,
                ],
                axis=-1,
            ),
        )
        pm.OrderedLogistic(
            "goals_scored",
            cutpoints=cutpoints[player_id],
            eta=eta,
            observed=goals_obs,
            dims="obs_id",
        )

    ctx = {
        "players": players,
        "unique_gamedays": unique_gamedays,
        "unique_seasons": unique_seasons,
        "pd_mean": pd_mean,
        "pd_std": pd_std,
    }
    return model, ctx


def fit_sfm(model, draws=1000, tune=1000, chains=4, target_accept=0.95, random_seed=None):
    """Fit the SFM via NUTS (numpyro backend). Heavy on the M2 — run it once + cache the trace."""
    import pymc as pm

    with model:
        return pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            nuts_sampler="numpyro",
            random_seed=random_seed,
            progressbar=False,
        )


def predict_sfm(model, idata, evaluation, ctx):
    """Posterior-mean held-out class probabilities -> (N, 4), via the SFM's own
    set_data + posterior-predictive OOS machinery (no refit)."""
    import pymc as pm

    with model:
        pm.set_data(
            {
                "factor_data": _factor_matrix(evaluation, ctx["pd_mean"], ctx["pd_std"]),
                "gameday_id": pd.Categorical(
                    evaluation["gameday"], categories=ctx["unique_gamedays"]
                ).codes,
                "player_id": pd.Categorical(
                    evaluation["name_player"], categories=ctx["players"]
                ).codes,
                "season_id": evaluation["season_nbr"].to_numpy(),
                "goals_obs": np.zeros(len(evaluation), dtype=int),  # placeholder for shape
            },
            coords={"obs_id": np.arange(len(evaluation))},
        )
        preds = pm.sample_posterior_predictive(
            idata, var_names=["goals_scored_probs"], predictions=True, progressbar=False
        )
    return preds.predictions["goals_scored_probs"].mean(dim=("chain", "draw")).to_numpy()


def sfm_forecast(df_features, eval_seasons, **fit_kwargs):
    """End-to-end SFM forecaster: split -> build -> fit -> OOS class probabilities.

    ``df_features`` must already have :func:`add_features` applied. Returns
    ``(eval_df, probs (N,4), idata)``. GP grids span the complete data so OOS
    gamedays/seasons are in range.
    """
    train, evaluation = eval_on_known_players(df_features, eval_seasons)
    unique_gamedays = np.sort(df_features["gameday"].unique())
    unique_seasons = np.sort(df_features["season_nbr"].unique())
    model, ctx = build_sfm_model(train, unique_gamedays, unique_seasons)
    idata = fit_sfm(model, **fit_kwargs)
    probs = predict_sfm(model, idata, evaluation, ctx)
    return evaluation, probs, idata
