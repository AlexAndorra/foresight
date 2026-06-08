"""The model-agnostic forecasting interface.

A *forecaster* is anything that maps a match context to a length-4 simplex over
the player goal-count classes {0, 1, 2, 3+}. The evaluator never touches a model:
it consumes only the canonical predictions table (one row per player-match),
wrapped and validated by :class:`PredictionSet`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

N_CLASSES = 4
PROB_COLS = ["p0", "p1", "p2", "p3plus"]
ID_COLS = ["id_match", "name_player", "season", "kick_off"]
SCHEMA_COLS = [*ID_COLS, "model_name", *PROB_COLS, "y"]


@runtime_checkable
class Forecaster(Protocol):
    """Maps a match context to a length-4 simplex over {0, 1, 2, 3+}.

    Structural: SFM, base-rate, a local open LLM, or an API model all satisfy it
    just by having ``predict``. The Act-2 RL policy will satisfy it too.
    """

    def predict(self, ctx) -> np.ndarray: ...


@dataclass
class PredictionSet:
    """Validated wrapper over the canonical predictions table.

    One row per player-match with columns ``SCHEMA_COLS``. Validates on
    construction that ``p0..p3plus`` form a simplex and ``y`` is in 0..3.
    """

    frame: pd.DataFrame

    def __post_init__(self) -> None:
        missing = set(SCHEMA_COLS) - set(self.frame.columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        probs = self.frame[PROB_COLS].to_numpy(dtype=float)
        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError("each row's p0..p3plus must sum to 1")
        y = self.frame["y"].to_numpy()
        if not np.isin(y, np.arange(N_CLASSES)).all():
            raise ValueError(f"y must be in 0..{N_CLASSES - 1}")

    @property
    def probs(self) -> np.ndarray:
        return self.frame[PROB_COLS].to_numpy(dtype=float)

    @property
    def outcomes(self) -> np.ndarray:
        return self.frame["y"].to_numpy(dtype=int)

    @property
    def ids(self) -> pd.DataFrame:
        return self.frame[ID_COLS]

    def to_parquet(self, path) -> None:
        self.frame.to_parquet(path, index=False)

    @classmethod
    def from_parquet(cls, path) -> PredictionSet:
        return cls(pd.read_parquet(path))

    @classmethod
    def from_arrays(cls, probs, outcomes, ids, model_name) -> PredictionSet:
        """Assemble from a forecaster's outputs: ``probs`` (N, 4), ``outcomes`` (N,),
        ``ids`` a frame with the ID_COLS, and the ``model_name`` label."""
        probs = np.asarray(probs, dtype=float)
        frame = pd.DataFrame(ids).reset_index(drop=True).copy()
        frame["model_name"] = model_name
        for i, col in enumerate(PROB_COLS):
            frame[col] = probs[:, i]
        frame["y"] = np.asarray(outcomes, dtype=int)
        return cls(frame[SCHEMA_COLS])
