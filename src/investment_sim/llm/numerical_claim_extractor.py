from __future__ import annotations

from investment_sim.financials.numerical_models import (
    NumericalClaimExtraction,
)
from investment_sim.llm.contracts import (
    StructuredLLMClient,
    StructuredLLMResult,
)

NUMERICAL_EXTRACTOR_PROMPT_VERSION = (
    "numerical_claim_extractor_v1"
)


NUMERICAL_EXTRACTOR_INSTRUCTIONS = """
Extract explicit numerical financial claims from the learner answer.

Do not verify whether any claim is correct. Python will perform
verification separately.

Supported structured metrics are:

- revenue
- gross_profit
- operating_income
- operating_cash_flow
- capital_expenditure
- free_cash_flow
- operating_margin
- gross_margin

Rules:

1. Extract only claims containing an explicit numerical value.

2. Do not create numbers that the learner did not state.

3. If a numerical claim refers to a different metric such as Azure
   growth, subscriber growth, segment growth, market share, or another
   unsupported metric, set metric to null.

4. Use usd_billions when the learner states values in billions.

5. Use usd_millions when the learner states values in millions.

6. Use usd only when the learner provides the full dollar amount.

7. Use percent for percentages and margins.

8. Preserve the numerical value as stated. For example:
   "$281.7 billion" becomes stated_value 281.7 and unit usd_billions.

9. period_end should be YYYY-MM-DD only when the learner clearly
   identifies the relevant reporting period. Otherwise use null.

10. Do not infer correctness from context.

Return only the required structured output.
""".strip()


class NumericalClaimExtractor:
    """Extract numerical claims without judging their correctness."""

    def __init__(
        self,
        llm_client: StructuredLLMClient,
    ) -> None:
        self.llm_client = llm_client

    def extract(
        self,
        *,
        learner_answer: str,
    ) -> StructuredLLMResult[
        NumericalClaimExtraction
    ]:
        cleaned_answer = (
            learner_answer.strip()
        )

        if not cleaned_answer:
            raise ValueError(
                "Learner answer cannot be empty."
            )

        return self.llm_client.generate(
            instructions=(
                NUMERICAL_EXTRACTOR_INSTRUCTIONS
            ),
            user_input=cleaned_answer,
            response_model=(
                NumericalClaimExtraction
            ),
            prompt_version=(
                NUMERICAL_EXTRACTOR_PROMPT_VERSION
            ),
            max_output_tokens=1_200,
            metadata={
                "component": (
                    "numerical_claim_extractor"
                ),
            },
        )