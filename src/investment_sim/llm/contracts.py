from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from pydantic import BaseModel

OutputT = TypeVar(
    "OutputT",
    bound=BaseModel,
)


@dataclass(frozen=True)
class LLMUsage:
    """Token usage returned by one language-model request."""

    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_input_tokens: int = 0


@dataclass(frozen=True)
class StructuredLLMResult(
    Generic[OutputT]
):
    """Validated output and reproducibility metadata."""

    output: OutputT

    provider: str
    requested_model: str
    resolved_model: str

    request_id: str | None
    response_id: str | None

    latency_seconds: float
    usage: LLMUsage

    prompt_version: str


class StructuredLLMClient(Protocol):
    """Interface used by the simulation's LLM components."""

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
        """Generate and validate one structured response."""