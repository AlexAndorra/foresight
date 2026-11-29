# foresight

Code for my blog series *Learning RL as a Bayesian*: fine-tuning Gemma-3-4B with GRPO and SFT to forecast a football player's goals (0, 1, 2, 3+), graded with the log score against the [Soccer Factor Model](https://www.soccerfactormodel.com/).

```bash
uv sync
uv run pytest -q
```

- `src/foresight/`: scoring, Bayesian bootstrap, adapters, and `rl/` (reward, advantages, datasets).
- `scripts/`: one script per step; each docstring has the exact command.
- `data/`: the player-match dataset (2000/01 to 2024/25), scraped from [kicker.de](https://www.kicker.de/) by our [football-modeling](https://github.com/AlexAndorra/football-modeling) scraper.
- `artifacts/`: every model's predictions on the 787 test matches, and the SFT targets.

The code is MIT licensed; the data comes from kicker.de and isn't covered by that license.
