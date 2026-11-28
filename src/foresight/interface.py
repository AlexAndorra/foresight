"""The canonical predictions table: one row per player-match, validated by ``PredictionSet``.

Every forecaster (base rate, SFM, each Gemma adapter) writes its held-out forecasts in this
format, and ``scripts/run_report.py`` reads only these files.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

N_CLASSES = 4
PROB_COLS = ["p0", "p1", "p2", "p3plus"]
ID_COLS = ["id_match", "name_player", "season", "kick_off"]
SCHEMA_COLS = [*ID_COLS, "model_name", *PROB_COLS, "y"]


@dataclass
class PredictionSet:
    """Validated wrapper over the canonical predictions table.

    One row per player-match with columns ``SCHEMA_COLS``. Validates on
    construction that each row's ``p0..p3plus`` sum to 1 and ``y`` is in 0..3.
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
