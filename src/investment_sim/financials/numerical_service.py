from __future__ import annotations

import re
from dataclasses import dataclass

from investment_sim.financials.numerical_models import (
    NumericalVerificationResult,
)
from investment_sim.financials.numerical_verifier import (
    verify_numerical_claims,
)
from investment_sim.financials.xbrl_facts import (
    FinancialFactSet,
)
from investment_sim.llm.numerical_claim_extractor import (
    NumericalClaimExtractor,
)


@dataclass(frozen=True)
class NumericalTurnVerification:
    """Deterministic numerical results for one learner answer."""

    results: tuple[
        NumericalVerificationResult,
        ...,
    ]

    extractor_called: bool


class NumericalVerificationService:
    """Extract and deterministically verify numerical claims."""

    def __init__(
        self,
        *,
        extractor: NumericalClaimExtractor,
        fact_set: FinancialFactSet,
    ) -> None:
        self.extractor = extractor
        self.fact_set = fact_set

    def verify_answer(
        self,
        learner_answer: str,
    ) -> NumericalTurnVerification:
        """
        Verify numerical claims.

        Avoid an unnecessary LLM call when the learner answer
        contains no digits.
        """

        cleaned_answer = learner_answer.strip()

        if not cleaned_answer:
            raise ValueError(
                "Learner answer cannot be empty."
            )

        if re.search(r"\d", cleaned_answer) is None:
            return NumericalTurnVerification(
                results=(),
                extractor_called=False,
            )

        extraction = self.extractor.extract(
            learner_answer=cleaned_answer
        )

        results = verify_numerical_claims(
            claims=extraction.output.claims,
            fact_set=self.fact_set,
        )

        return NumericalTurnVerification(
            results=tuple(results),
            extractor_called=True,
        )