from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import TypeVar

from pydantic import BaseModel

from investment_sim.llm.contracts import (
    LLMUsage,
    StructuredLLMResult,
)

OutputT = TypeVar(
    "OutputT",
    bound=BaseModel,
)


class FakeLLMError(RuntimeError):
    """Raised when fake outputs are invalid or exhausted."""


class FakeStructuredLLMClient:
    """Deterministic LLM implementation for tests."""

    def __init__(
        self,
        outputs: Sequence[BaseModel],
    ) -> None:
        self.outputs = deque(
            outputs
        )

    def generate(
        self,
        *,
        instructions: str,
        user_input: str,
        response_model: type[OutputT],
        prompt_version: str,
        max_output_tokens: int = 1_200,
        metadata: dict[str, str] | None = None,
    ) -> StructuredLLMResult[OutputT]:
        del instructions
        del user_input
        del max_output_tokens
        del metadata

        if not self.outputs:
            raise FakeLLMError(
                "No fake LLM outputs remain."
            )

        output = self.outputs.popleft()

        if not isinstance(
            output,
            response_model,
        ):
            raise FakeLLMError(
                "Fake output does not match "
                "the requested response model."
            )

        return StructuredLLMResult(
            output=output,
            provider="fake",
            requested_model="fake-model",
            resolved_model="fake-model",
            request_id="fake-request",
            response_id="fake-response",
            latency_seconds=0.0,
            usage=LLMUsage(
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
            ),
            prompt_version=prompt_version,
        )