"""The match prompt Gemma sees: pre-match fields only, answer as a JSON distribution."""


def build_prompt(row):
    """Zero-shot elicitation prompt for a player-match row. Reads pre-match fields only."""
    home = "at home" if float(row.get("home_pitch", 0)) >= 0.5 else "away"
    player = str(row["name_player"]).replace("-", " ").title()
    return (
        "You are forecasting how many goals a football player scores in a single match.\n"
        f"Player: {player}\n"
        f"Team: {row['name_team']} (playing {home})\n"
        f"Opponent: {row['name_opp']}\n"
        f"Season: {row['season']}\n"
        f"Player's cumulative goals in the dataset so far: {row.get('goalsscored_cum_player', 'unknown')}\n"
        f"Team-minus-opponent league points: {row.get('points_diff', 'unknown')}\n\n"
        "Give the probability the player scores exactly 0, 1, 2, or 3+ goals in this match.\n"
        'Respond with ONLY a JSON object whose keys are "0", "1", "2", "3+" and whose '
        "values are probabilities that sum to 1 (no other text, no worked example)."
    )
