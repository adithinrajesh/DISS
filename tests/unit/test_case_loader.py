from pathlib import Path

import pytest

from investment_sim.schemas import DecisionOption
from investment_sim.simulation.case_loader import CaseLoadingError, load_case

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASE_PATH = PROJECT_ROOT / "data" / "cases" / "microsoft_fy2025.yaml"


def test_microsoft_case_loads_successfully() -> None:
    case = load_case(CASE_PATH)

    assert case.case_id == "northstar_technology_fy2025"
    assert case.company_name == "Northstar Technology Group"
    assert case.maximum_questions == 7
    assert len(case.material_issues) == 3

    assert case.decision_options == [
        DecisionOption.RECOMMEND,
        DecisionOption.RECOMMEND_WITH_CONDITIONS,
        DecisionOption.WATCHLIST,
        DecisionOption.DO_NOT_RECOMMEND,
    ]


def test_material_issue_ids_are_unique() -> None:
    case = load_case(CASE_PATH)

    issue_ids = [issue.issue_id for issue in case.material_issues]

    assert len(issue_ids) == len(set(issue_ids))


def test_priorities_are_unique() -> None:
    case = load_case(CASE_PATH)

    priorities = [issue.priority for issue in case.material_issues]

    assert len(priorities) == len(set(priorities))


def test_missing_case_file_raises_clear_error() -> None:
    missing_path = PROJECT_ROOT / "data" / "cases" / "missing.yaml"

    with pytest.raises(CaseLoadingError, match="does not exist"):
        load_case(missing_path)