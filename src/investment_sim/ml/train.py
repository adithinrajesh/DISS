from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from investment_sim.ml.dataset import (
    FEATURE_COLUMNS,
    split_features_and_target,
)
from investment_sim.ml.preprocessing import FinancialPreprocessor


@dataclass
class TrainedLogisticModel:
    model: LogisticRegression
    preprocessor: FinancialPreprocessor


def train_logistic_regression(
    train_df: pd.DataFrame,
) -> TrainedLogisticModel:
    x_train, y_train = split_features_and_target(train_df)

    preprocessor = FinancialPreprocessor(
        scale=True,
    )

    x_train_processed = preprocessor.fit_transform(
        x_train
    )

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42,
    )

    model.fit(
        x_train_processed,
        y_train,
    )

    return TrainedLogisticModel(
        model=model,
        preprocessor=preprocessor,
    )


def predict_probabilities(
    trained_model: TrainedLogisticModel,
    df: pd.DataFrame,
) -> pd.Series:
    x = df[FEATURE_COLUMNS].copy()

    x_processed = trained_model.preprocessor.transform(
        x
    )

    probabilities = trained_model.model.predict_proba(
        x_processed
    )[:, 1]

    return pd.Series(
        probabilities,
        index=df.index,
        name="distress_probability",
    )


def get_logistic_coefficients(
    trained_model: TrainedLogisticModel,
) -> pd.DataFrame:
    coefficients = trained_model.model.coef_[0]

    return (
        pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "coefficient": coefficients,
                "absolute_coefficient": abs(coefficients),
            }
        )
        .sort_values(
            "absolute_coefficient",
            ascending=False,
        )
        .reset_index(drop=True)
    )

@dataclass
class TrainedXGBoostModel:
    model: XGBClassifier
    preprocessor: FinancialPreprocessor


def train_xgboost(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> TrainedXGBoostModel:
    x_train, y_train = split_features_and_target(train_df)
    x_validation, y_validation = split_features_and_target(validation_df)

    preprocessor = FinancialPreprocessor(
        scale=False,
    )

    x_train_processed = preprocessor.fit_transform(
        x_train
    )

    x_validation_processed = preprocessor.transform(
        x_validation
    )

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    scale_pos_weight = negative_count / positive_count

    model = XGBClassifier(
        n_estimators=1000,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=50,
    )

    model.fit(
        x_train_processed,
        y_train,
        eval_set=[
            (
                x_validation_processed,
                y_validation,
            )
        ],
        verbose=False,
    )

    return TrainedXGBoostModel(
        model=model,
        preprocessor=preprocessor,
    )


def predict_xgboost_probabilities(
    trained_model: TrainedXGBoostModel,
    df: pd.DataFrame,
) -> pd.Series:
    x = df[FEATURE_COLUMNS].copy()

    x_processed = trained_model.preprocessor.transform(x)

    probabilities = trained_model.model.predict_proba(
        x_processed
    )[:, 1]

    return pd.Series(
        probabilities,
        index=df.index,
        name="distress_probability",
    )