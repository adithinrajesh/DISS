from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from investment_sim.ml.dataset import (
    COUNTRY_COLUMN,
    GROUP_COLUMN,
    TARGET_COLUMN,
)

N_SPLITS = 5
RANDOM_STATE = 42


def assign_grouped_folds(
    df: pd.DataFrame,
    *,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> pd.Series:
    """
    Assign deterministic grouped folds.

    All observations sharing the same company identifier remain in the same
    fold. Stratification uses a combined country/target label so the folds
    approximately preserve both country composition and distress prevalence.
    """

    stratify_label = (
        df[COUNTRY_COLUMN].astype(str)
        + "_"
        + df[TARGET_COLUMN].astype(str)
    )

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    folds = np.full(len(df), -1, dtype=int)

    dummy_x = np.zeros((len(df), 1))

    for fold_number, (_, validation_indices) in enumerate(
        splitter.split(
            dummy_x,
            stratify_label,
            groups=df[GROUP_COLUMN],
        )
    ):
        folds[validation_indices] = fold_number

    if np.any(folds < 0):
        raise RuntimeError("Some observations were not assigned to a fold.")

    return pd.Series(
        folds,
        index=df.index,
        name="fold",
    )


def get_fold_partitions(
    df: pd.DataFrame,
    folds: pd.Series,
    *,
    fold: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Use one fold for validation, the next for testing, and the remaining
    three folds for training.
    """

    validation_fold = fold
    test_fold = (fold + 1) % N_SPLITS

    train_mask = ~folds.isin(
        [validation_fold, test_fold]
    )
    validation_mask = folds == validation_fold
    test_mask = folds == test_fold

    return (
        df.loc[train_mask].copy(),
        df.loc[validation_mask].copy(),
        df.loc[test_mask].copy(),
    )