from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


EPSILON = 1e-6


@dataclass
class ProbabilityCalibrator:
    model: LogisticRegression | None = None

    def fit(
        self,
        probabilities: pd.Series | np.ndarray,
        y_true: pd.Series | np.ndarray,
    ) -> ProbabilityCalibrator:
        probability_array = np.asarray(
            probabilities,
            dtype=float,
        )

        clipped = np.clip(
            probability_array,
            EPSILON,
            1.0 - EPSILON,
        )

        logits = np.log(
            clipped / (1.0 - clipped)
        ).reshape(-1, 1)

        self.model = LogisticRegression(
            max_iter=1000,
            random_state=42,
        )

        self.model.fit(
            logits,
            np.asarray(y_true),
        )

        return self

    def transform(
        self,
        probabilities: pd.Series | np.ndarray,
    ) -> np.ndarray:
        if self.model is None:
            raise RuntimeError(
                "ProbabilityCalibrator must be fitted before transform."
            )

        probability_array = np.asarray(
            probabilities,
            dtype=float,
        )

        clipped = np.clip(
            probability_array,
            EPSILON,
            1.0 - EPSILON,
        )

        logits = np.log(
            clipped / (1.0 - clipped)
        ).reshape(-1, 1)

        return self.model.predict_proba(
            logits
        )[:, 1]

    def fit_transform(
        self,
        probabilities: pd.Series | np.ndarray,
        y_true: pd.Series | np.ndarray,
    ) -> np.ndarray:
        return self.fit(
            probabilities,
            y_true,
        ).transform(probabilities)