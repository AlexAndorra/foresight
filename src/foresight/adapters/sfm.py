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

from foresight.data import to_outcome

# Factor order matters — it must match the PyMC "factor" coord in the model.
FACTORS = ["share_center", "home_pitch", "points_diff"]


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


def eval_on_known_players(df, eval_season, season_col="season", player_col="name_player"):
    """Global time split for the forecast eval.

    ``train`` = all seasons before ``eval_season``; ``eval`` = ``eval_season`` rows
    whose player appears in ``train``. New players are dropped because the model
    carries a per-player parameter (the SFM's own OOS constraint).
    """
    train = df[df[season_col] < eval_season]
    known = set(train[player_col].unique())
    evaluation = df[(df[season_col] == eval_season) & (df[player_col].isin(known))]
    return train.reset_index(drop=True), evaluation.reset_index(drop=True)
