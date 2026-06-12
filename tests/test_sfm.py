"""Tests for the SFM adapter's testable data-prep (the heavy MCMC fit is validated
by running it + convergence diagnostics, not unit tests)."""

import numpy as np
import pandas as pd

from foresight.adapters.sfm import add_features, eval_on_known_players, season_number


def test_season_number_is_per_player_chronological_index():
    df = pd.DataFrame({"name_player": ["a", "a", "b"], "season": ["2021/22", "2022/23", "2022/23"]})
    # player a: 2021/22 -> 0, 2022/23 -> 1 ; player b: 2022/23 -> 0 (maturity index)
    assert season_number(df).tolist() == [0, 1, 0]


def test_add_features_builds_season_nbr_share_center_and_goals_cats():
    df = pd.DataFrame(
        {
            "name_player": ["a", "a"],
            "season": ["2021/22", "2022/23"],
            "N_games_left": [1, 0],
            "N_games_center": [2, 3],
            "N_games_right": [1, 0],
            "goals_in_match": [0, 4],
        }
    )
    out = add_features(df)
    assert out["season_nbr"].tolist() == [0, 1]
    np.testing.assert_allclose(out["share_center"], [2 / 4, 3 / 3])
    assert out["goals_cats"].tolist() == [0, 3]  # 4 goals -> class 3+


def test_eval_on_known_players_holds_out_season_for_seen_players_only():
    df = pd.DataFrame(
        {
            "name_player": ["a", "a", "b", "c"],
            "season": ["2022/23", "2023/24", "2022/23", "2023/24"],  # c is new in 2023/24
        }
    )
    train, evaluation = eval_on_known_players(df, "2023/24")
    # eval = 2023/24 rows whose player was seen earlier -> only 'a' (c is brand new)
    assert evaluation["name_player"].tolist() == ["a"]
    assert set(train["season"]) == {"2022/23"}


def test_eval_on_known_players_supports_multiple_held_out_seasons():
    df = pd.DataFrame(
        {
            "name_player": ["a", "a", "a", "a", "b", "c"],
            "season": [
                "2021/22",
                "2022/23",
                "2023/24",
                "2024/25",  # player a spans all
                "2024/25",  # b: new in the held-out window -> dropped
                "2023/24",  # c: new in the held-out window -> dropped
            ],
        }
    )
    # cutoff = earliest eval season (2023/24); train = {2021/22, 2022/23} -> known {a}
    train, evaluation = eval_on_known_players(df, ["2023/24", "2024/25"])
    assert set(train["season"]) == {"2021/22", "2022/23"}
    assert evaluation["name_player"].tolist() == ["a", "a"]
    assert set(evaluation["season"]) == {"2023/24", "2024/25"}
