from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from investment_sim.schemas import CaseSpec


class CaseLoadingError(RuntimeError):
    """Raised when a simulation case cannot be loaded."""


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file and ensure its root value is a mapping."""

    try:
        with path.open("r", encoding="utf-8") as file:
            payload = yaml.safe_load(file)
    except FileNotFoundError as exc:
        raise CaseLoadingError(f"Case file does not exist: {path}") from exc
    except yaml.YAMLError as exc:
        raise CaseLoadingError(f"Case file contains invalid YAML: {path}") from exc

    if not isinstance(payload, dict):
        raise CaseLoadingError(
            f"Case file must contain a YAML mapping at its root: {path}"
        )

    return payload


def load_case(path: str | Path) -> CaseSpec:
    """Load and validate a simulation case."""

    case_path = Path(path)
    payload = load_yaml(case_path)

    try:
        return CaseSpec.model_validate(payload)
    except ValueError as exc:
        raise CaseLoadingError(
            f"Case specification failed validation: {case_path}\n{exc}"
        ) from exc