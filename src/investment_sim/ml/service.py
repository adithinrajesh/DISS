from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import shap

from investment_sim.ml.models import RiskBucket
from investment_sim.ml.northstar_features import (
    NorthstarFinancialInputs,
    build_northstar_ml_features,
)


DEFAULT_ARTIFACT_PATH = Path(
    "data/ml/processed/northstar_financial_risk.joblib"
)


@dataclass
class FinancialRiskDriver:
    feature: str
    feature_value: float
    shap_value: float
    direction: str


@dataclass
class NorthstarFinancialRiskSignal:
    calibrated_probability: float
    benchmark_prevalence: float
    relative_risk: float
    risk_bucket: RiskBucket
    threshold: float
    top_drivers: list[FinancialRiskDriver]


class FinancialRiskService:
    def __init__(
        self,
        artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
    ) -> None:
        path = Path(artifact_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Financial risk artifact not found: {path}"
            )

        artifact: dict[str, Any] = joblib.load(path)

        self.trained_model = artifact["trained_model"]
        self.calibrator = artifact["calibrator"]
        self.threshold = float(artifact["threshold"])
        self.benchmark_prevalence = float(
            artifact["benchmark_prevalence"]
        )
        self.feature_columns = list(
            artifact["feature_columns"]
        )

    def predict(
        self,
        inputs: NorthstarFinancialInputs,
    ) -> NorthstarFinancialRiskSignal:
        feature_frame = build_northstar_ml_features(
            inputs
        )

        processed = (
            self.trained_model.preprocessor.transform(
                feature_frame
            )
        )

        raw_probability = float(
            self.trained_model.model.predict_proba(
                processed
            )[0, 1]
        )

        calibrated_probability = float(
            self.calibrator.transform(
                np.array([raw_probability])
            )[0]
        )

        relative_risk = self._relative_risk(
            calibrated_probability
        )

        risk_bucket = self._risk_bucket(
            calibrated_probability
        )

        drivers = self._explain(
            processed
        )

        return NorthstarFinancialRiskSignal(
            calibrated_probability=calibrated_probability,
            benchmark_prevalence=self.benchmark_prevalence,
            relative_risk=relative_risk,
            risk_bucket=risk_bucket,
            threshold=self.threshold,
            top_drivers=drivers,
        )

    def _relative_risk(
        self,
        probability: float,
    ) -> float:
        if self.benchmark_prevalence <= 0:
            return 0.0

        return probability / self.benchmark_prevalence

    def _risk_bucket(
        self,
        probability: float,
    ) -> RiskBucket:
        if probability >= self.threshold:
            return RiskBucket.HIGH

        if probability >= self.benchmark_prevalence * 2:
            return RiskBucket.MEDIUM

        return RiskBucket.LOW

    def _explain(
        self,
        processed,
        *,
        top_k: int = 5,
    ) -> list[FinancialRiskDriver]:
        explainer = shap.TreeExplainer(
            self.trained_model.model
        )

        explanation = explainer(
            processed
        )

        shap_values = explanation.values[0]
        feature_values = explanation.data[0]

        order = np.argsort(
            np.abs(shap_values)
        )[::-1][:top_k]

        drivers: list[FinancialRiskDriver] = []

        for index in order:
            value = float(shap_values[index])

            drivers.append(
                FinancialRiskDriver(
                    feature=self.feature_columns[index],
                    feature_value=float(
                        feature_values[index]
                    ),
                    shap_value=value,
                    direction=(
                        "increases_risk"
                        if value > 0
                        else "decreases_risk"
                    ),
                )
            )

        return drivers