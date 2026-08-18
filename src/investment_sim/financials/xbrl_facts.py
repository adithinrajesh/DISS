from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

MICROSOFT_CIK = "0000789019"

MICROSOFT_FY2025_ACCESSION = (
    "0000950170-25-100235"
)

MICROSOFT_FY2025_PERIOD_END = (
    "2025-06-30"
)

MICROSOFT_FY2025_PERIOD_START = (
    "2024-07-01"
)

MICROSOFT_FY2024_PERIOD_END = (
    "2024-06-30"
)

MICROSOFT_FY2024_PERIOD_START = (
    "2023-07-01"
)

class FinancialFact(BaseModel):
    """One provenance-preserved structured financial fact."""

    model_config = ConfigDict(
        extra="forbid"
    )

    fact_id: str
    concept: str
    label: str

    value: int
    unit: str

    fiscal_year: int
    fiscal_period: str

    period_start: str | None = None
    period_end: str

    filing_date: str
    accession: str
    form: str

    source_url: str

    derived: bool = False
    formula: str | None = None

    source_fact_ids: list[str] = Field(
        default_factory=list
    )


class FinancialFactSet(BaseModel):
    """Frozen structured facts for one case and filing."""

    model_config = ConfigDict(
        extra="forbid"
    )

    case_id: str
    company_name: str
    cik: str

    accession: str
    filing_date: str
    period_end: str

    source_url: str

    facts: list[FinancialFact]


class XBRLFactError(RuntimeError):
    """Raised when expected XBRL data cannot be resolved."""


def companyfacts_url(
    cik: str,
) -> str:
    """Return the SEC Company Facts endpoint."""

    return (
        "https://data.sec.gov/api/xbrl/"
        f"companyfacts/CIK{cik}.json"
    )


def download_companyfacts(
    *,
    cik: str,
    user_agent: str,
    output_path: Path,
) -> dict[str, Any]:
    """Download and freeze one SEC Company Facts response."""

    if not user_agent.strip():
        raise XBRLFactError(
            "SEC_USER_AGENT cannot be empty."
        )

    url = companyfacts_url(
        cik
    )

    response = requests.get(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept-Encoding": (
                "gzip, deflate"
            ),
            "Accept": (
                "application/json"
            ),
        },
        timeout=60,
    )

    response.raise_for_status()

    payload = response.json()

    if not isinstance(
        payload,
        dict,
    ):
        raise XBRLFactError(
            "SEC Company Facts response "
            "was not a JSON object."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    return payload


def _candidate_entries(
    *,
    payload: dict[str, Any],
    concept: str,
    unit: str,
) -> list[dict[str, Any]]:
    """Return unit entries for one standard US-GAAP concept."""

    try:
        concept_payload = (
            payload["facts"]
            ["us-gaap"]
            [concept]
        )

        entries = (
            concept_payload["units"]
            [unit]
        )

    except KeyError as error:
        raise XBRLFactError(
            f"Missing XBRL concept/unit: "
            f"{concept} [{unit}]"
        ) from error

    if not isinstance(
        entries,
        list,
    ):
        raise XBRLFactError(
            f"Invalid XBRL entries for "
            f"{concept}."
        )

    return entries


def select_filing_fact(
    *,
    payload: dict[str, Any],
    concept: str,
    label: str,
    accession: str,
    expected_end: str,
    expected_start: str | None = None,
    unit: str = "USD",
) -> FinancialFact:
    """
    Select one fact belonging to the frozen filing.

    Accession number is the primary provenance constraint.
    """

    entries = _candidate_entries(
        payload=payload,
        concept=concept,
        unit=unit,
    )

    matches = [
        entry
        for entry in entries
        if (
            entry.get("accn")
            == accession
            and entry.get("form")
            == "10-K"
            and entry.get("end")
            == expected_end
        )
    ]

    if expected_start is not None:
        exact_period_matches = [
            entry
            for entry in matches
            if (
                entry.get("start")
                == expected_start
            )
        ]

        if exact_period_matches:
            matches = (
                exact_period_matches
            )

    if not matches:
        raise XBRLFactError(
            "No matching FY filing fact "
            f"for concept {concept}."
        )

    # Prefer the FY-tagged observation.
    fy_matches = [
        entry
        for entry in matches
        if entry.get("fp") == "FY"
    ]

    if fy_matches:
        matches = fy_matches

    # Duplicate observations can exist in Company Facts.
    # Prefer the most recently filed version within
    # the specified accession.
    matches.sort(
        key=lambda entry: (
            str(
                entry.get(
                    "filed",
                    "",
                )
            ),
            str(
                entry.get(
                    "frame",
                    "",
                )
            ),
        ),
        reverse=True,
    )

    selected = matches[0]

    value = selected.get(
        "val"
    )

    if not isinstance(
        value,
        int,
    ):
        raise XBRLFactError(
            f"Expected integer value for "
            f"{concept}, received {value!r}."
        )

    fact_id = (
        f"{accession}."
        f"us-gaap.{concept}."
        f"{expected_end}"
    )

    return FinancialFact(
        fact_id=fact_id,
        concept=concept,
        label=label,
        value=value,
        unit=unit,
        fiscal_year=int(
            selected.get(
                "fy",
                2025,
            )
        ),
        fiscal_period=str(
            selected.get(
                "fp",
                "FY",
            )
        ),
        period_start=selected.get(
            "start"
        ),
        period_end=str(
            selected["end"]
        ),
        filing_date=str(
            selected["filed"]
        ),
        accession=str(
            selected["accn"]
        ),
        form=str(
            selected["form"]
        ),
        source_url=companyfacts_url(
            MICROSOFT_CIK
        ),
    )


def select_first_available_concept(
    *,
    payload: dict[str, Any],
    concepts: list[str],
    label: str,
    accession: str,
    expected_end: str,
    expected_start: str | None = None,
    unit: str = "USD",
) -> FinancialFact:
    """Try known standard-taxonomy alternatives in order."""

    failures: list[str] = []

    for concept in concepts:
        try:
            return select_filing_fact(
                payload=payload,
                concept=concept,
                label=label,
                accession=accession,
                expected_end=expected_end,
                expected_start=expected_start,
                unit=unit,
            )
        except XBRLFactError:
            failures.append(
                concept
            )

    raise XBRLFactError(
        "None of the expected concepts "
        "were found: "
        + ", ".join(failures)
    )

def select_instant_filing_fact(
    *,
    payload: dict[str, Any],
    concepts: list[str],
    label: str,
    accession: str,
    expected_end: str,
    unit: str = "USD",
) -> FinancialFact:
    """
    Select an instant balance-sheet fact from the frozen filing.

    Instant facts have an end date but no reporting-period start date.
    """

    return select_first_available_concept(
        payload=payload,
        concepts=concepts,
        label=label,
        accession=accession,
        expected_end=expected_end,
        expected_start=None,
        unit=unit,
    )

def derive_free_cash_flow(
    *,
    operating_cash_flow: FinancialFact,
    capital_expenditure: FinancialFact,
) -> FinancialFact:
    """Calculate FCF deterministically as CFO less capex."""

    if (
        operating_cash_flow.unit
        != capital_expenditure.unit
    ):
        raise XBRLFactError(
            "Cannot calculate FCF from "
            "facts with different units."
        )

    value = (
        operating_cash_flow.value
        - capital_expenditure.value
    )

    return FinancialFact(
        fact_id=(
            f"{operating_cash_flow.accession}."
            "derived.free_cash_flow."
            f"{operating_cash_flow.period_end}"
        ),
        concept="FreeCashFlow",
        label="Free cash flow",
        value=value,
        unit=operating_cash_flow.unit,
        fiscal_year=(
            operating_cash_flow.fiscal_year
        ),
        fiscal_period=(
            operating_cash_flow.fiscal_period
        ),
        period_start=(
            operating_cash_flow.period_start
        ),
        period_end=(
            operating_cash_flow.period_end
        ),
        filing_date=(
            operating_cash_flow.filing_date
        ),
        accession=(
            operating_cash_flow.accession
        ),
        form=(
            operating_cash_flow.form
        ),
        source_url=(
            operating_cash_flow.source_url
        ),
        derived=True,
        formula=(
            "Net cash provided by operating "
            "activities - capital expenditure"
        ),
        source_fact_ids=[
            operating_cash_flow.fact_id,
            capital_expenditure.fact_id,
        ],
    )


def build_microsoft_fy2025_fact_set(
    payload: dict[str, Any],
) -> FinancialFactSet:
    """
    Extract the frozen FY2025 Northstar structured fact set.

    Includes:
    - core income-statement and cash-flow facts
    - balance-sheet facts required by the ML risk model
    - FY2024 comparative revenue for revenue-growth calculation
    - derived free cash flow
    """

    fy2025_duration_arguments = {
        "payload": payload,
        "accession": MICROSOFT_FY2025_ACCESSION,
        "expected_end": MICROSOFT_FY2025_PERIOD_END,
        "expected_start": MICROSOFT_FY2025_PERIOD_START,
    }

    revenue = select_first_available_concept(
        **fy2025_duration_arguments,
        label="Revenue",
        concepts=[
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
        ],
    )

    gross_profit = select_first_available_concept(
        **fy2025_duration_arguments,
        label="Gross profit",
        concepts=[
            "GrossProfit",
        ],
    )

    operating_income = select_first_available_concept(
        **fy2025_duration_arguments,
        label="Operating income",
        concepts=[
            "OperatingIncomeLoss",
        ],
    )

    net_income = select_first_available_concept(
        **fy2025_duration_arguments,
        label="Net income",
        concepts=[
            "NetIncomeLoss",
            "ProfitLoss",
        ],
    )

    operating_cash_flow = select_first_available_concept(
        **fy2025_duration_arguments,
        label="Net cash provided by operating activities",
        concepts=[
            "NetCashProvidedByUsedInOperatingActivities",
        ],
    )

    capital_expenditure = select_first_available_concept(
        **fy2025_duration_arguments,
        label="Capital expenditure",
        concepts=[
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsForAdditionsToPropertyPlantAndEquipment",
        ],
    )

    previous_revenue = select_first_available_concept(
        payload=payload,
        accession=MICROSOFT_FY2025_ACCESSION,
        expected_end=MICROSOFT_FY2024_PERIOD_END,
        expected_start=MICROSOFT_FY2024_PERIOD_START,
        label="Revenue FY2024",
        concepts=[
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
        ],
    )

    current_assets = select_instant_filing_fact(
        payload=payload,
        accession=MICROSOFT_FY2025_ACCESSION,
        expected_end=MICROSOFT_FY2025_PERIOD_END,
        label="Current assets",
        concepts=[
            "AssetsCurrent",
        ],
    )

    current_liabilities = select_instant_filing_fact(
        payload=payload,
        accession=MICROSOFT_FY2025_ACCESSION,
        expected_end=MICROSOFT_FY2025_PERIOD_END,
        label="Current liabilities",
        concepts=[
            "LiabilitiesCurrent",
        ],
    )

    total_assets = select_instant_filing_fact(
        payload=payload,
        accession=MICROSOFT_FY2025_ACCESSION,
        expected_end=MICROSOFT_FY2025_PERIOD_END,
        label="Total assets",
        concepts=[
            "Assets",
        ],
    )

    total_liabilities = select_instant_filing_fact(
        payload=payload,
        accession=MICROSOFT_FY2025_ACCESSION,
        expected_end=MICROSOFT_FY2025_PERIOD_END,
        label="Total liabilities",
        concepts=[
            "Liabilities",
        ],
    )

    free_cash_flow = derive_free_cash_flow(
        operating_cash_flow=operating_cash_flow,
        capital_expenditure=capital_expenditure,
    )

    facts = [
        revenue,
        previous_revenue,
        gross_profit,
        operating_income,
        net_income,
        operating_cash_flow,
        capital_expenditure,
        free_cash_flow,
        current_assets,
        current_liabilities,
        total_assets,
        total_liabilities,
    ]

    return FinancialFactSet(
        case_id="northstar_technology_fy2025",
        company_name="Microsoft Corporation",
        cik=MICROSOFT_CIK,
        accession=MICROSOFT_FY2025_ACCESSION,
        filing_date="2025-07-30",
        period_end=MICROSOFT_FY2025_PERIOD_END,
        source_url=companyfacts_url(
            MICROSOFT_CIK
        ),
        facts=facts,
    )

def load_sec_user_agent(
    project_root: Path,
) -> str:
    """Load the private SEC identification string."""

    load_dotenv(
        project_root / ".env"
    )

    user_agent = os.getenv(
        "SEC_USER_AGENT",
        "",
    ).strip()

    if not user_agent:
        raise XBRLFactError(
            "SEC_USER_AGENT is missing "
            "from .env."
        )

    return user_agent