from __future__ import annotations

import json
from pathlib import Path

from investment_sim.financials.numerical_verifier import (
    verify_numerical_claims,
)
from investment_sim.financials.xbrl_facts import (
    FinancialFactSet,
)
from investment_sim.llm.numerical_claim_extractor import (
    NumericalClaimExtractor,
)
from investment_sim.llm.openai_client import (
    OpenAIStructuredClient,
)


def main() -> None:
    project_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    facts_path = (
        project_root
        / "data"
        / "processed"
        / "financial_facts"
        / "northstar_fy2025.json"
    )

    fact_set = (
        FinancialFactSet.model_validate_json(
            facts_path.read_text(
                encoding="utf-8"
            )
        )
    )

    client = (
        OpenAIStructuredClient
        .from_environment(
            project_root
        )
    )

    extractor = NumericalClaimExtractor(
        llm_client=client
    )

    learner_answer = (
        "Revenue was about $281.7 billion and "
        "operating margin was around 45.6%. "
        "I estimate free cash flow was $60 billion. "
        "Azure grew 34%."
    )

    extraction = extractor.extract(
        learner_answer=learner_answer
    )

    results = verify_numerical_claims(
        claims=extraction.output.claims,
        fact_set=fact_set,
    )

    print("Learner answer:")
    print(learner_answer)
    print()

    print("Extracted claims:")
    print(
        extraction.output.model_dump_json(
            indent=2
        )
    )

    print()
    print("Deterministic verification:")

    for result in results:
        print()
        print(
            result.model_dump_json(
                indent=2
            )
        )


if __name__ == "__main__":
    main()