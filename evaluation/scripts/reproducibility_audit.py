
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "reproducibility"
)

REPORT_JSON = (
    RESULTS_DIR
    / "reproducibility_audit.json"
)

REPORT_MD = (
    RESULTS_DIR
    / "reproducibility_audit.md"
)

EXPECTED_PATHS = [
    "README.md",
    "pyproject.toml",
    ".env.example",
    ".gitignore",
    "streamlit_app.py",
    "scripts/run_committee_cli.py",
    "data/cases/microsoft_fy2025.yaml",
    "data/processed/financial_facts/northstar_fy2025.json",
    "evaluation/configs/ablation.yaml",
    "evaluation/experiments/analyst_profiles.yaml",
    "evaluation/experiments/policy_cases.yaml",
    "evaluation/experiments/numerical_cases.yaml",
    "evaluation/scripts/run_ablation.py",
    "evaluation/scripts/aggregate_ablation.py",
    "evaluation/scripts/evaluate_policy.py",
    "evaluation/scripts/analyze_grounding.py",
    "evaluation/scripts/evaluate_numerical.py",
    "evaluation/scripts/analyze_remaining_results.py",
    "evaluation/scripts/package_final_tables.py",
    "evaluation/scripts/generate_figures.py",
    "evaluation/tables/ablation_main_summary.csv",
    "evaluation/tables/policy_state_summary.csv",
    "evaluation/tables/grounding_evaluation.csv",
    "evaluation/tables/numerical_verification_summary.csv",
    "evaluation/tables/robustness_summary.csv",
    "evaluation/tables/efficiency_summary.csv",
    "evaluation/tables/failure_taxonomy.csv",
    "evaluation/tables/retrieval_metrics.csv",
]

REQUIRED_GITIGNORE_PATTERNS = [
    ".env",
    ".venv/",
    "data/raw/",
    "data/processed/",
    "evaluation/results/*",
    "evaluation/logs/",
]

README_TERMS = [
    "python 3.11",
    "streamlit",
    "run_committee_cli.py",
    "run_ablation.py",
    "evaluate_policy.py",
    "evaluate_numerical.py",
    "ruff check",
    "pytest",
    "SEC_USER_AGENT",
    "OPENAI_API_KEY",
    "V4FinBench",
    "XBRL",
]

SUSPICIOUS_SECRET_PATTERNS = [
    re.compile(
        r"sk-[A-Za-z0-9_-]{20,}"
    ),
    re.compile(
        r"OPENAI_API_KEY[ \t]*=[ \t]*[^\s#]+"
    ),
]

TEXT_SUFFIXES = {
    ".py",
    ".toml",
    ".yaml",
    ".yml",
    ".md",
    ".txt",
    ".json",
    ".csv",
    ".env",
}

HARDCODED_WINDOWS_USER = re.compile(
    r"[A-Za-z]:\\Users\\[^\\\s]+\\"
)


def run_git(
    *args: str,
) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (
        OSError,
        subprocess.CalledProcessError,
    ):
        return None


def result(
    name: str,
    status: str,
    detail: str,
) -> dict[str, str]:
    return {
        "check": name,
        "status": status,
        "detail": detail,
    }


def tracked_files() -> list[Path]:
    output = run_git(
        "ls-files"
    )

    if not output:
        return []

    return [
        PROJECT_ROOT / line
        for line in output.splitlines()
        if line.strip()
    ]


def check_python() -> dict[str, str]:
    ok = sys.version_info >= (
        3,
        11,
    )

    return result(
        "python_version",
        "PASS" if ok else "FAIL",
        sys.version.split()[0],
    )


def check_expected_paths() -> list[
    dict[str, str]
]:
    missing = [
        path
        for path in EXPECTED_PATHS
        if not (
            PROJECT_ROOT / path
        ).exists()
    ]

    if missing:
        return [
            result(
                "expected_paths",
                "FAIL",
                "Missing: "
                + ", ".join(missing),
            )
        ]

    return [
        result(
            "expected_paths",
            "PASS",
            f"{len(EXPECTED_PATHS)} required paths present.",
        )
    ]


def check_pyproject() -> list[
    dict[str, str]
]:
    path = (
        PROJECT_ROOT
        / "pyproject.toml"
    )

    payload = tomllib.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    project = payload["project"]

    python_requirement = str(
        project.get(
            "requires-python",
            "",
        )
    )

    extras = project.get(
        "optional-dependencies",
        {},
    )

    required_extras = {
        "dev",
        "ml",
        "llm",
        "ui",
        "evaluation",
    }

    missing_extras = (
        required_extras
        - set(extras)
    )

    rows = [
        result(
            "python_requirement_documented",
            (
                "PASS"
                if "3.11" in python_requirement
                else "WARN"
            ),
            python_requirement,
        )
    ]

    rows.append(
        result(
            "optional_dependency_groups",
            (
                "PASS"
                if not missing_extras
                else "FAIL"
            ),
            (
                "Present: "
                + ", ".join(
                    sorted(extras)
                )
                + (
                    ""
                    if not missing_extras
                    else "; missing: "
                    + ", ".join(
                        sorted(
                            missing_extras
                        )
                    )
                )
            ),
        )
    )

    return rows


def check_readme() -> dict[str, str]:
    text = (
        PROJECT_ROOT
        / "README.md"
    ).read_text(
        encoding="utf-8"
    )

    lower = text.lower()

    missing = [
        term
        for term in README_TERMS
        if term.lower()
        not in lower
    ]

    return result(
        "readme_reproducibility_coverage",
        (
            "PASS"
            if not missing
            else "WARN"
        ),
        (
            "Required operational topics documented."
            if not missing
            else "Missing terms: "
            + ", ".join(missing)
        ),
    )


def check_gitignore() -> dict[str, str]:
    text = (
        PROJECT_ROOT
        / ".gitignore"
    ).read_text(
        encoding="utf-8"
    )

    missing = [
        pattern
        for pattern
        in REQUIRED_GITIGNORE_PATTERNS
        if pattern not in text
    ]

    return result(
        "gitignore_safety_patterns",
        (
            "PASS"
            if not missing
            else "WARN"
        ),
        (
            "Required ignore patterns present."
            if not missing
            else "Missing: "
            + ", ".join(missing)
        ),
    )


def check_tracked_env() -> dict[
    str,
    str
]:
    tracked = run_git(
        "ls-files",
        ".env",
        ".env.*",
    )

    unsafe = [
        line
        for line in (
            tracked.splitlines()
            if tracked
            else []
        )
        if Path(line).name
        != ".env.example"
    ]

    return result(
        "tracked_environment_secrets",
        (
            "PASS"
            if not unsafe
            else "FAIL"
        ),
        (
            "No local .env files tracked."
            if not unsafe
            else "Tracked: "
            + ", ".join(unsafe)
        ),
    )


def check_repository_archives() -> dict[
    str,
    str
]:
    output = run_git(
        "ls-files",
        "*.zip",
    )

    archives = (
        output.splitlines()
        if output
        else []
    )

    return result(
        "tracked_repository_archives",
        (
            "PASS"
            if not archives
            else "WARN"
        ),
        (
            "No ZIP archives tracked."
            if not archives
            else "Tracked archives: "
            + ", ".join(archives)
        ),
    )


def check_secret_scan() -> dict[
    str,
    str
]:
    findings: list[str] = []

    for path in tracked_files():
        if (
            not path.is_file()
            or path.suffix.lower()
            not in TEXT_SUFFIXES
        ):
            continue

        try:
            text = path.read_text(
                encoding="utf-8"
            )
        except UnicodeDecodeError:
            continue

        for pattern in (
            SUSPICIOUS_SECRET_PATTERNS
        ):
            for match in pattern.finditer(
                text
            ):
                matched = match.group(0)

                if (
                    path.name
                    == ".env.example"
                    and matched.endswith("=")
                ):
                    continue

                if (
                    "OPENAI_API_KEY="
                    in matched
                    and matched.rstrip()
                    == "OPENAI_API_KEY="
                ):
                    continue

                findings.append(
                    str(
                        path.relative_to(
                            PROJECT_ROOT
                        )
                    )
                )

    unique = sorted(
        set(findings)
    )

    return result(
        "tracked_secret_scan",
        (
            "PASS"
            if not unique
            else "FAIL"
        ),
        (
            "No obvious API keys found in tracked text files."
            if not unique
            else "Potential secret material in: "
            + ", ".join(unique)
        ),
    )


def check_hardcoded_paths() -> dict[
    str,
    str
]:
    findings: list[str] = []

    for path in tracked_files():
        if (
            not path.is_file()
            or path.suffix.lower()
            not in TEXT_SUFFIXES
        ):
            continue

        try:
            text = path.read_text(
                encoding="utf-8"
            )
        except UnicodeDecodeError:
            continue

        if HARDCODED_WINDOWS_USER.search(
            text
        ):
            findings.append(
                str(
                    path.relative_to(
                        PROJECT_ROOT
                    )
                )
            )

    unique = sorted(
        set(findings)
    )

    return result(
        "hardcoded_user_paths",
        (
            "PASS"
            if not unique
            else "WARN"
        ),
        (
            "No tracked Windows user-specific paths found."
            if not unique
            else "Review: "
            + ", ".join(unique)
        ),
    )


def check_git_state() -> list[
    dict[str, str]
]:
    commit = run_git(
        "rev-parse",
        "HEAD",
    )

    status = run_git(
        "status",
        "--short",
    )

    return [
        result(
            "git_commit_available",
            (
                "PASS"
                if commit
                else "WARN"
            ),
            commit or "Unavailable",
        ),
        result(
            "working_tree_state",
            (
                "PASS"
                if status == ""
                else "WARN"
            ),
            (
                "Clean"
                if status == ""
                else "Working tree has uncommitted changes, "
                "which is expected before the final checkpoint."
            ),
        ),
    ]


def check_environment_names() -> dict[
    str,
    str
]:
    example = (
        PROJECT_ROOT
        / ".env.example"
    ).read_text(
        encoding="utf-8"
    )

    required = {
        "SEC_USER_AGENT",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_TIMEOUT_SECONDS",
        "OPENAI_MAX_RETRIES",
        "OPENAI_LOG_PATH",
    }

    missing = [
        name
        for name in required
        if re.search(
            rf"^{re.escape(name)}=",
            example,
            flags=re.MULTILINE,
        )
        is None
    ]

    return result(
        "environment_variables_documented",
        (
            "PASS"
            if not missing
            else "WARN"
        ),
        (
            "Required runtime variable names documented."
            if not missing
            else "Missing: "
            + ", ".join(
                sorted(missing)
            )
        ),
    )


def markdown_report(
    rows: list[dict[str, str]],
    metadata: dict[str, Any],
) -> str:
    lines = [
        "# Northstar reproducibility audit",
        "",
        f"Generated: {metadata['timestamp_utc']}",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]

    for row in rows:
        detail = row[
            "detail"
        ].replace(
            "|",
            "/",
        )

        lines.append(
            f"| {row['check']} | "
            f"{row['status']} | "
            f"{detail} |"
        )

    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- FAIL means a reproducibility or secret-safety issue should be fixed before the final commit.",
            "- WARN means review is needed but does not necessarily invalidate the evaluation.",
            "- PASS means the automated check found no issue.",
        ]
    )

    return "\n".join(lines) + "\n"


def main() -> None:
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows: list[
        dict[str, str]
    ] = []

    rows.append(
        check_python()
    )

    rows.extend(
        check_expected_paths()
    )

    rows.extend(
        check_pyproject()
    )

    rows.append(
        check_readme()
    )

    rows.append(
        check_gitignore()
    )

    rows.append(
        check_tracked_env()
    )

    rows.append(
        check_repository_archives()
    )

    rows.append(
        check_secret_scan()
    )

    rows.append(
        check_hardcoded_paths()
    )

    rows.append(
        check_environment_names()
    )

    rows.extend(
        check_git_state()
    )

    metadata = {
        "timestamp_utc": (
            datetime.now(
                UTC
            ).isoformat()
        ),
        "python_version": (
            sys.version
        ),
        "platform": sys.platform,
        "git_commit": run_git(
            "rev-parse",
            "HEAD",
        ),
        "openai_model_environment_name": (
            "OPENAI_MODEL"
        ),
        "pythonhashseed": os.getenv(
            "PYTHONHASHSEED"
        ),
    }

    payload = {
        "metadata": metadata,
        "checks": rows,
        "summary": {
            "pass": sum(
                row["status"]
                == "PASS"
                for row in rows
            ),
            "warn": sum(
                row["status"]
                == "WARN"
                for row in rows
            ),
            "fail": sum(
                row["status"]
                == "FAIL"
                for row in rows
            ),
        },
    }

    REPORT_JSON.write_text(
        json.dumps(
            payload,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    REPORT_MD.write_text(
        markdown_report(
            rows,
            metadata,
        ),
        encoding="utf-8",
    )

    print(
        "Northstar reproducibility audit"
    )

    for row in rows:
        print(
            f"[{row['status']}] "
            f"{row['check']}: "
            f"{row['detail']}"
        )

    summary = payload[
        "summary"
    ]

    print()
    print(
        "Summary: "
        f"{summary['pass']} PASS, "
        f"{summary['warn']} WARN, "
        f"{summary['fail']} FAIL"
    )

    print(
        "Saved: evaluation/results/"
        "reproducibility/"
        "reproducibility_audit.json"
    )

    if summary[
        "fail"
    ]:
        raise SystemExit(
            "Reproducibility audit contains FAIL checks."
        )


if __name__ == "__main__":
    main()