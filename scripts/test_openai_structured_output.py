from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from investment_sim.llm.openai_client import (
    OpenAIStructuredClient,
)


class CommitteeReadinessResponse(BaseModel):
    """Output schema for the live connectivity test."""

    model_config = ConfigDict(
        extra="forbid"
    )

    status: Literal["ready"]

    role: Literal[
        "senior_portfolio_manager"
    ]

    grounding_rule: str = Field(
        min_length=20,
        max_length=200,
    )


def main() -> None:
    project_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    client = (
        OpenAIStructuredClient
        .from_environment(
            project_root
        )
    )

    result = client.generate(
        instructions=(
            "You are a senior portfolio manager "
            "participating in an investment committee. "
            "This is a connectivity test, not an "
            "investment recommendation. Confirm that "
            "you will use supplied evidence, distinguish "
            "facts from inference, and acknowledge "
            "uncertainty. Return only the requested "
            "structured output."
        ),
        user_input=(
            "Confirm that the structured investment "
            "committee model interface is ready."
        ),
        response_model=(
            CommitteeReadinessResponse
        ),
        prompt_version=(
            "committee_readiness_v1"
        ),
        max_output_tokens=1_200,
        metadata={
            "component": "connectivity_test",
            "case_id": (
                "northstar_technology_fy2025"
            ),
        },
    )

    print(
        "OpenAI structured-output test passed."
    )
    print(
        f"Status: {result.output.status}"
    )
    print(
        f"Role: {result.output.role}"
    )
    print(
        "Grounding rule: "
        f"{result.output.grounding_rule}"
    )
    print(
        f"Requested model: "
        f"{result.requested_model}"
    )
    print(
        f"Resolved model: "
        f"{result.resolved_model}"
    )
    print(
        f"Request ID: {result.request_id}"
    )
    print(
        f"Latency: "
        f"{result.latency_seconds:.3f}s"
    )
    print(
        f"Input tokens: "
        f"{result.usage.input_tokens}"
    )
    print(
        f"Output tokens: "
        f"{result.usage.output_tokens}"
    )
    print(
        f"Total tokens: "
        f"{result.usage.total_tokens}"
    )


if __name__ == "__main__":
    main()