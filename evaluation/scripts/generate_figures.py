from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TABLES_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "tables"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "figures"
)


def save_figure(
    fig,
    stem: str,
) -> None:
    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / f"{stem}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        FIGURES_DIR
        / f"{stem}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


def annotate_bars(
    axes,
    *,
    decimals: int = 2,
) -> None:
    for container in axes.containers:
        try:
            axes.bar_label(
                container,
                fmt=f"%.{decimals}f",
                fontsize=8,
                padding=2,
            )
        except (AttributeError, TypeError):
            continue


def retrieval_figure() -> None:
    frame = pd.read_csv(
        TABLES_DIR
        / "retrieval_metrics.csv"
    )

    metrics = [
        (
            "mrr",
            "MRR",
        ),
        (
            "recall_at_5",
            "Recall@5",
        ),
        (
            "success_at_5",
            "Success@5",
        ),
    ]

    x = np.arange(
        len(frame)
    )

    width = 0.24

    fig, ax = plt.subplots(
        figsize=(7.2, 4.6)
    )

    for index, (
        column,
        label,
    ) in enumerate(metrics):
        ax.bar(
            x
            + (
                index
                - 1
            )
            * width,
            frame[column],
            width,
            label=label,
        )

    ax.set_xticks(
        x,
        [
            str(value).title()
            for value
            in frame["retriever"]
        ],
    )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(
        "Retrieval development-set comparison"
    )
    ax.legend()

    save_figure(
        fig,
        "retrieval_development_comparison",
    )


def ablation_figure() -> None:
    frame = pd.read_csv(
        TABLES_DIR
        / "ablation_main_summary.csv"
    )

    metrics = [
        (
            "evidence_attribution_coverage",
            "Evidence attribution",
        ),
        (
            "mean_focus_issue_coverage_rate",
            "Issue coverage",
        ),
        (
            "forced_max_turn_guard_rate",
            "Forced max-turn guard",
        ),
    ]

    x = np.arange(
        len(frame)
    )

    width = 0.24

    fig, ax = plt.subplots(
        figsize=(7.5, 4.8)
    )

    for index, (
        column,
        label,
    ) in enumerate(metrics):
        ax.bar(
            x
            + (
                index
                - 1
            )
            * width,
            frame[column].fillna(0),
            width,
            label=label,
        )

    ax.set_xticks(
        x,
        frame["condition"],
    )
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Ablation condition")
    ax.set_ylabel("Rate")
    ax.set_title(
        "Northstar balanced A/B/C/D behaviour"
    )
    ax.legend()

    save_figure(
        fig,
        "ablation_main_comparison",
    )


def grounding_figure() -> None:
    frame = pd.read_csv(
        TABLES_DIR
        / "grounding_evaluation.csv"
    )

    columns = [
        (
            "supported_claim_rate",
            "Supported",
        ),
        (
            "partially_supported_claim_rate",
            "Partially supported",
        ),
        (
            "unsupported_claim_rate",
            "Unsupported",
        ),
        (
            "contradicted_claim_rate",
            "Contradicted",
        ),
        (
            "not_verifiable_claim_rate",
            "Not verifiable",
        ),
    ]

    fig, ax = plt.subplots(
        figsize=(8.2, 4.8)
    )

    bottom = np.zeros(
        len(frame)
    )

    x = np.arange(
        len(frame)
    )

    for column, label in columns:
        values = frame[
            column
        ].fillna(0).to_numpy()

        ax.bar(
            x,
            values,
            bottom=bottom,
            label=label,
        )

        bottom = (
            bottom
            + values
        )

    ax.set_xticks(
        x,
        frame["condition"],
    )
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Share of assessed claims")
    ax.set_xlabel("Ablation condition")
    ax.set_title(
        "Claim-grounding outcomes by condition"
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(
            0.5,
            -0.14,
        ),
        ncol=3,
    )

    save_figure(
        fig,
        "grounding_by_condition",
    )


def robustness_figure() -> None:
    frame = pd.read_csv(
        TABLES_DIR
        / "robustness_summary.csv"
    )

    fig, ax = plt.subplots(
        figsize=(6.8, 4.6)
    )

    ax.bar(
        frame["condition"],
        frame["turns_mean"],
        yerr=frame[
            "turns_std"
        ],
        capsize=5,
    )

    ax.set_ylabel(
        "Turns to completion"
    )
    ax.set_xlabel(
        "Ablation condition"
    )
    ax.set_title(
        "Repeated-run completion length"
    )

    annotate_bars(
        ax,
        decimals=2,
    )

    save_figure(
        fig,
        "robustness_turns",
    )


def efficiency_figure() -> None:
    frame = pd.read_csv(
        TABLES_DIR
        / "efficiency_summary.csv"
    )

    x = frame[
        "session_total_tokens_mean"
    ]

    y = frame[
        "session_llm_latency_seconds_mean"
    ]

    fig, ax = plt.subplots(
        figsize=(6.8, 4.8)
    )

    ax.scatter(
        x,
        y,
        s=70,
    )

    for _, row in frame.iterrows():
        ax.annotate(
            str(
                row["condition"]
            ),
            (
                row[
                    "session_total_tokens_mean"
                ],
                row[
                    "session_llm_latency_seconds_mean"
                ],
            ),
            xytext=(5, 5),
            textcoords="offset points",
        )

    ax.set_xlabel(
        "Mean total tokens per session"
    )
    ax.set_ylabel(
        "Mean LLM latency per session (s)"
    )
    ax.set_title(
        "Session efficiency trade-off"
    )

    save_figure(
        fig,
        "efficiency_tradeoff",
    )


def numerical_figure() -> None:
    frame = pd.read_csv(
        TABLES_DIR
        / "numerical_verification_summary.csv"
    )

    row = frame.iloc[0]

    labels = [
        "Precision",
        "Recall",
        "F1",
        "Unverifiable\ndetection",
    ]

    values = [
        row[
            "incorrect_claim_precision"
        ],
        row[
            "incorrect_claim_recall"
        ],
        row[
            "incorrect_claim_f1"
        ],
        row[
            "unverifiable_detection_rate"
        ],
    ]

    fig, ax = plt.subplots(
        figsize=(6.8, 4.6)
    )

    ax.bar(
        labels,
        values,
    )

    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(
        "Controlled numerical-verification performance"
    )

    annotate_bars(
        ax,
        decimals=2,
    )

    save_figure(
        fig,
        "numerical_verification_performance",
    )


def ml_comparison_figure() -> None:
    frame = pd.read_csv(
        TABLES_DIR
        / "ml_cross_validation_comparison.csv"
    )

    metrics = [
        (
            "roc_auc_mean",
            "ROC-AUC",
        ),
        (
            "pr_auc_mean",
            "PR-AUC",
        ),
        (
            "f1_mean",
            "F1",
        ),
    ]

    x = np.arange(
        len(frame)
    )

    width = 0.24

    fig, ax = plt.subplots(
        figsize=(7.4, 4.8)
    )

    for index, (
        column,
        label,
    ) in enumerate(metrics):
        ax.bar(
            x
            + (
                index
                - 1
            )
            * width,
            frame[column],
            width,
            label=label,
        )

    ax.set_xticks(
        x,
        [
            str(value)
            .replace(
                "_",
                " ",
            )
            .title()
            for value
            in frame["model"]
        ],
    )
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title(
        "Auxiliary financial-distress model comparison"
    )
    ax.legend()

    save_figure(
        fig,
        "ml_model_comparison",
    )


def calibration_figure() -> None:
    frame = pd.read_csv(
        TABLES_DIR
        / "ml_calibration_summary.csv"
    )

    row = frame.iloc[0]

    labels = [
        "Raw mean\nprobability",
        "Calibrated mean\nprobability",
        "Observed\nprevalence",
    ]

    values = [
        row[
            "mean_raw_probability"
        ],
        row[
            "mean_calibrated_probability"
        ],
        row[
            "observed_prevalence"
        ],
    ]

    fig, ax = plt.subplots(
        figsize=(7.0, 4.8)
    )

    ax.bar(
        labels,
        values,
    )

    ax.set_yscale("log")
    ax.set_ylabel(
        "Probability (log scale)"
    )
    ax.set_title(
        "XGBoost calibration against observed prevalence"
    )

    save_figure(
        fig,
        "ml_calibration_probability",
    )


def shap_figure() -> None:
    frame = pd.read_csv(
        TABLES_DIR
        / "ml_shap_importance.csv"
    ).sort_values(
        "mean_absolute_shap",
        ascending=True,
    )

    fig, ax = plt.subplots(
        figsize=(8.0, 5.4)
    )

    ax.barh(
        frame["feature"],
        frame["mean_absolute_shap"],
    )

    ax.set_xlabel(
        "Mean absolute SHAP value"
    )
    ax.set_title(
        "Global feature importance for auxiliary XGBoost model"
    )

    save_figure(
        fig,
        "ml_global_shap_importance",
    )


def write_manifest() -> None:
    generated = sorted(
        path.name
        for path in FIGURES_DIR.glob(
            "*.*"
        )
        if path.suffix.lower()
        in {
            ".png",
            ".pdf",
        }
    )

    (
        FIGURES_DIR
        / "figure_manifest.json"
    ).write_text(
        json.dumps(
            {
                "figures": generated,
                "note": (
                    "Only data-bearing evaluation figures "
                    "are generated. Policy/state results are "
                    "left as a table because the controlled "
                    "metrics are uniformly perfect and a "
                    "separate plot would add little information."
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    retrieval_figure()
    ablation_figure()
    grounding_figure()
    robustness_figure()
    efficiency_figure()
    numerical_figure()
    ml_comparison_figure()
    calibration_figure()
    shap_figure()
    write_manifest()

    print(
        "Generated dissertation figures:"
    )

    for path in sorted(
        FIGURES_DIR.glob(
            "*.png"
        )
    ):
        print(
            " - "
            + str(
                path.relative_to(
                    PROJECT_ROOT
                )
            )
        )


if __name__ == "__main__":
    main()
