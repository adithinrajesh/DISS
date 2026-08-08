from investment_sim.financials.numerical_models import (
    ExtractedNumericalClaim,
    NumericalClaimExtraction,
)
from investment_sim.llm.fake_client import (
    FakeStructuredLLMClient,
)
from investment_sim.llm.numerical_claim_extractor import (
    NumericalClaimExtractor,
)


def test_extractor_returns_structured_claims() -> None:
    expected = NumericalClaimExtraction(
        claims=[
            ExtractedNumericalClaim(
                claim_text=(
                    "Revenue was $281.7 billion."
                ),
                metric="revenue",
                stated_value=281.7,
                unit="usd_billions",
                period_end=None,
            )
        ]
    )

    extractor = NumericalClaimExtractor(
        llm_client=(
            FakeStructuredLLMClient(
                outputs=[expected]
            )
        )
    )

    result = extractor.extract(
        learner_answer=(
            "Revenue was $281.7 billion."
        )
    )

    assert len(
        result.output.claims
    ) == 1

    assert (
        result.output.claims[0].metric
        == "revenue"
    )