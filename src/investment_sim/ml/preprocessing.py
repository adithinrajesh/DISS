from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


@dataclass
class FinancialPreprocessor:
    lower_quantile: float = 0.005
    upper_quantile: float = 0.995
    scale: bool = False

    def __post_init__(self) -> None:
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler() if self.scale else None

        self.lower_bounds: pd.Series | None = None
        self.upper_bounds: pd.Series | None = None
        self.columns: list[str] | None = None

    def fit(
        self,
        x: pd.DataFrame,
    ) -> FinancialPreprocessor:
        clean = self._replace_infinite(x)

        self.columns = clean.columns.tolist()

        self.lower_bounds = clean.quantile(
            self.lower_quantile
        )
        self.upper_bounds = clean.quantile(
            self.upper_quantile
        )

        clipped = self._clip(clean)

        imputed = self.imputer.fit_transform(clipped)

        if self.scaler is not None:
            self.scaler.fit(imputed)

        return self

    def transform(
        self,
        x: pd.DataFrame,
    ) -> pd.DataFrame:
        if (
            self.columns is None
            or self.lower_bounds is None
            or self.upper_bounds is None
        ):
            raise RuntimeError(
                "FinancialPreprocessor must be fitted before transform."
            )

        clean = self._replace_infinite(x[self.columns])
        clipped = self._clip(clean)

        values = self.imputer.transform(clipped)

        if self.scaler is not None:
            values = self.scaler.transform(values)

        return pd.DataFrame(
            values,
            columns=self.columns,
            index=x.index,
        )

    def fit_transform(
        self,
        x: pd.DataFrame,
    ) -> pd.DataFrame:
        return self.fit(x).transform(x)

    @staticmethod
    def _replace_infinite(
        x: pd.DataFrame,
    ) -> pd.DataFrame:
        return x.replace(
            [np.inf, -np.inf],
            np.nan,
        ).copy()

    def _clip(
        self,
        x: pd.DataFrame,
    ) -> pd.DataFrame:
        if (
            self.lower_bounds is None
            or self.upper_bounds is None
        ):
            raise RuntimeError(
                "Clipping bounds have not been fitted."
            )

        return x.clip(
            lower=self.lower_bounds,
            upper=self.upper_bounds,
            axis="columns",
        )