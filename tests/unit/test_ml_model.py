import pandas as pd

from investment_sim.ml.splits import (
    assign_grouped_folds,
    get_fold_partitions,
)


def _example_dataframe() -> pd.DataFrame:
    rows = []

    for company_number in range(20):
        for year in [2018, 2019]:
            rows.append(
                {
                    "company": f"company_{company_number}",
                    "country": company_number % 4,
                    "main_label": int(company_number % 2 == 0),
                    "year": year,
                }
            )

    return pd.DataFrame(rows)


def test_company_stays_in_single_fold() -> None:
    df = _example_dataframe()

    folds = assign_grouped_folds(df)

    check = (
        pd.DataFrame(
            {
                "company": df["company"],
                "fold": folds,
            }
        )
        .groupby("company")["fold"]
        .nunique()
    )

    assert check.max() == 1


def test_fold_assignment_is_deterministic() -> None:
    df = _example_dataframe()

    first = assign_grouped_folds(df)
    second = assign_grouped_folds(df)

    assert first.tolist() == second.tolist()


def test_train_validation_test_do_not_share_companies() -> None:
    df = _example_dataframe()

    folds = assign_grouped_folds(df)

    train, validation, test = get_fold_partitions(
        df,
        folds,
        fold=0,
    )

    train_companies = set(train["company"])
    validation_companies = set(validation["company"])
    test_companies = set(test["company"])

    assert train_companies.isdisjoint(validation_companies)
    assert train_companies.isdisjoint(test_companies)
    assert validation_companies.isdisjoint(test_companies)