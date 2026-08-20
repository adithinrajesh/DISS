from __future__ import annotations

import argparse
import csv
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from investment_sim.financials.numerical_models import (
    ExtractedNumericalClaim,
)
from investment_sim.financials.numerical_verifier import (
    verify_numerical_claim,
)
from investment_sim.financials.xbrl_facts import (
    FinancialFactSet,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CASES_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "experiments"
    / "numerical_cases.yaml"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "numerical"
)

TABLES_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "tables"
)


def load_yaml_object(
    path: Path,
) -> dict[str, Any]:
    payload = yaml.safe_load(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        payload,
        dict,
    ):
        raise TypeError(
            f"Expected YAML object: {path}"
        )

    return payload


def load_fact_set(
    path: Path,
) -> FinancialFactSet:
    return FinancialFactSet.model_validate_json(
        path.read_text(
            encoding="utf-8"
        )
    )


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            [
                "git",
                "rev-parse",
                "HEAD",
            ],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (
        OSError,
        subprocess.CalledProcessError,
    ):
        return None


def safe_div(
    numerator: int,
    denominator: int,
) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def evaluate_cases(
    *,
    cases: list[dict[str, Any]],
    fact_set: FinancialFactSet,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for item in cases:
        claim = ExtractedNumericalClaim(
            claim_text=str(
                item["claim_text"]
            ),
            metric=item.get("metric"),
            stated_value=float(
                item["stated_value"]
            ),
            unit=str(
                item["unit"]
            ),
            period_end=item.get(
                "period_end"
            ),
        )

        result = verify_numerical_claim(
            claim=claim,
            fact_set=fact_set,
        )

        expected = str(
            item["expected_status"]
        )

        rows.append(
            {
                "case_id": str(
                    item["id"]
                ),
                "category": str(
                    item["category"]
                ),
                "claim_text": (
                    claim.claim_text
                ),
                "metric": claim.metric,
                "stated_value": (
                    claim.stated_value
                ),
                "stated_unit": (
                    claim.unit
                ),
                "period_end": (
                    claim.period_end
                ),
                "expected_status": (
                    expected
                ),
                "actual_status": (
                    result.status
                ),
                "classification_correct": (
                    result.status
                    == expected
                ),
                "expected_value": (
                    result.expected_value
                ),
                "expected_unit": (
                    result.expected_unit
                ),
                "absolute_error": (
                    result.absolute_error
                ),
                "source_fact_ids": "|".join(
                    result.source_fact_ids
                ),
                "explanation": (
                    result.explanation
                ),
            }
        )

    return rows


def build_summary(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    verifiable = [
        row
        for row in rows
        if row["expected_status"]
        in {"correct", "incorrect"}
    ]

    tp = sum(
        row["expected_status"]
        == "incorrect"
        and row["actual_status"]
        == "incorrect"
        for row in verifiable
    )
    tn = sum(
        row["expected_status"]
        == "correct"
        and row["actual_status"]
        == "correct"
        for row in verifiable
    )
    fp = sum(
        row["expected_status"]
        == "correct"
        and row["actual_status"]
        == "incorrect"
        for row in verifiable
    )
    fn = sum(
        row["expected_status"]
        == "incorrect"
        and row["actual_status"]
        == "correct"
        for row in verifiable
    )

    unexpected_unverifiable = sum(
        row["actual_status"]
        == "unverifiable"
        for row in verifiable
    )

    expected_unverifiable = [
        row
        for row in rows
        if row["expected_status"]
        == "unverifiable"
    ]

    correctly_unverifiable = sum(
        row["actual_status"]
        == "unverifiable"
        for row in expected_unverifiable
    )

    exact_correct = sum(
        row["classification_correct"]
        for row in rows
    )

    precision = safe_div(
        tp,
        tp + fp,
    )
    recall = safe_div(
        tp,
        tp + fn,
    )

    if (
        precision is None
        or recall is None
        or precision + recall == 0
    ):
        f1 = None
    else:
        f1 = (
            2
            * precision
            * recall
            / (
                precision
                + recall
            )
        )

    return {
        "cases": len(rows),
        "verifiable_cases": len(
            verifiable
        ),
        "expected_unverifiable_cases": (
            len(
                expected_unverifiable
            )
        ),
        "exact_three_class_accuracy": (
            safe_div(
                exact_correct,
                len(rows),
            )
        ),
        "true_positives_incorrect": tp,
        "true_negatives_correct": tn,
        "false_positives_incorrect": fp,
        "false_negatives_incorrect": fn,
        "unexpected_unverifiable_on_verifiable_cases": (
            unexpected_unverifiable
        ),
        "incorrect_claim_precision": (
            precision
        ),
        "incorrect_claim_recall": recall,
        "incorrect_claim_f1": f1,
        "unverifiable_detection_rate": (
            safe_div(
                correctly_unverifiable,
                len(
                    expected_unverifiable
                ),
            )
        ),
    }


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not rows:
        path.write_text(
            "",
            encoding="utf-8",
        )
        return

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(
                rows[0].keys()
            ),
        )
        writer.writeheader()
        writer.writerows(rows)


def format_metric(
    value: Any,
) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def write_markdown(
    *,
    path: Path,
    summary: dict[str, Any],
) -> None:
    lines = [
        "# Northstar controlled numerical verification evaluation",
        "",
        "| Metric | Result |",
        "|---|---:|",
    ]

    for key, value in summary.items():
        lines.append(
            "| "
            + key.replace(
                "_",
                " ",
            ).title()
            + " | "
            + format_metric(value)
            + " |"
        )

    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- `incorrect` is treated as the positive class for precision, recall and F1 because it is the condition that should trigger deterministic correction.",
            "- Expected `unverifiable` cases are reported separately and are not forced into the binary correct/incorrect confusion matrix.",
            "- This evaluates the deterministic verifier given structured extracted claims. LLM numerical-claim extraction is a separate possible failure source.",
        ]
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run controlled deterministic "
            "numerical-verification evaluation."
        )
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES_PATH,
    )
    args = parser.parse_args()

    cases_path = args.cases

    if not cases_path.is_absolute():
        cases_path = (
            PROJECT_ROOT
            / cases_path
        ).resolve()

    spec = load_yaml_object(
        cases_path
    )

    fact_set_path = (
        PROJECT_ROOT
        / str(
            spec["fact_set_path"]
        )
    )

    fact_set = load_fact_set(
        fact_set_path
    )

    cases = list(
        spec.get(
            "cases",
            [],
        )
    )

    rows = evaluate_cases(
        cases=cases,
        fact_set=fact_set,
    )

    summary = build_summary(
        rows
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_path = (
        RESULTS_DIR
        / "numerical_verification_evaluation.json"
    )
    cases_csv = (
        TABLES_DIR
        / "numerical_verification_cases.csv"
    )
    summary_csv = (
        TABLES_DIR
        / "numerical_verification_summary.csv"
    )
    summary_md = (
        TABLES_DIR
        / "numerical_verification_summary.md"
    )

    raw_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "evaluation_version": (
                        spec.get(
                            "version"
                        )
                    ),
                    "timestamp_utc": (
                        datetime.now(
                            UTC
                        ).isoformat()
                    ),
                    "git_commit": git_commit(),
                    "fact_set_path": str(
                        fact_set_path.relative_to(
                            PROJECT_ROOT
                        )
                    ),
                    "case_spec_path": str(
                        cases_path.relative_to(
                            PROJECT_ROOT
                        )
                    ),
                    "fact_set_period_end": (
                        fact_set.period_end
                    ),
                },
                "summary": summary,
                "cases": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    write_csv(
        cases_csv,
        rows,
    )
    write_csv(
        summary_csv,
        [summary],
    )
    write_markdown(
        path=summary_md,
        summary=summary,
    )

    print(
        "Controlled numerical verification evaluation"
    )
    print(
        f"Cases: {summary['cases']}"
    )
    print(
        "Three-class accuracy: "
        f"{format_metric(summary['exact_three_class_accuracy'])}"
    )
    print(
        "Incorrect-claim precision: "
        f"{format_metric(summary['incorrect_claim_precision'])}"
    )
    print(
        "Incorrect-claim recall: "
        f"{format_metric(summary['incorrect_claim_recall'])}"
    )
    print(
        "Incorrect-claim F1: "
        f"{format_metric(summary['incorrect_claim_f1'])}"
    )
    print(
        "Unverifiable detection rate: "
        f"{format_metric(summary['unverifiable_detection_rate'])}"
    )
    print(
        f"Saved: {raw_path.relative_to(PROJECT_ROOT)}"
    )
    print(
        f"Saved: {summary_csv.relative_to(PROJECT_ROOT)}"
    )

    failed = [
        row
        for row in rows
        if not row[
            "classification_correct"
        ]
    ]

    if failed:
        raise SystemExit(
            "Controlled numerical evaluation "
            "contains classification failures. "
            "Inspect numerical_verification_cases.csv."
        )


if __name__ == "__main__":
    main()