from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import openai
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from investment_sim.llm.contracts import (
    LLMUsage,
    StructuredLLMResult,
)

OutputT = TypeVar(
    "OutputT",
    bound=BaseModel,
)

STRUCTURED_GENERATION_MAX_ATTEMPTS = 2


class OpenAIConfigurationError(RuntimeError):
    """Raised when OpenAI configuration is incomplete."""


class StructuredGenerationError(RuntimeError):
    """Raised when structured generation fails."""


def calculate_text_sha256(
    text: str,
) -> str:
    """Return a stable hash without logging raw prompt content."""

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


class OpenAIStructuredClient:
    """OpenAI Responses API wrapper for Pydantic output."""

    def __init__(
        self,
        *,
        model: str,
        log_path: Path,
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        reasoning_effort: str | None = "minimal",
        sdk_client: Any | None = None,
    ) -> None:
        if not model.strip():
            raise OpenAIConfigurationError(
                "OPENAI_MODEL cannot be empty."
            )

        if timeout_seconds <= 0:
            raise OpenAIConfigurationError(
                "OpenAI timeout must be positive."
            )

        if max_retries < 0:
            raise OpenAIConfigurationError(
                "OpenAI retries cannot be negative."
            )

        if sdk_client is None and not api_key:
            raise OpenAIConfigurationError(
                "OPENAI_API_KEY is missing."
            )

        self.model = model.strip()
        self.log_path = log_path
        # None or "" omits the reasoning parameter (for non-reasoning models).
        self.reasoning_effort = (
            reasoning_effort.strip()
            if reasoning_effort
            else None
        ) or None

        self.client = sdk_client or OpenAI(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )

    @classmethod
    def from_environment(
        cls,
        project_root: Path,
    ) -> OpenAIStructuredClient:
        """Load OpenAI settings from the project's private .env."""

        load_dotenv(
            project_root / ".env"
        )

        api_key = os.getenv(
            "OPENAI_API_KEY",
            "",
        ).strip()

        model = os.getenv(
            "OPENAI_MODEL",
            "gpt-5-mini",
        ).strip()

        try:
            timeout_seconds = float(
                os.getenv(
                    "OPENAI_TIMEOUT_SECONDS",
                    "60",
                )
            )

            max_retries = int(
                os.getenv(
                    "OPENAI_MAX_RETRIES",
                    "2",
                )
            )
        except ValueError as error:
            raise OpenAIConfigurationError(
                "OpenAI timeout and retry settings "
                "must be numeric."
            ) from error

        configured_log_path = Path(
            os.getenv(
                "OPENAI_LOG_PATH",
                (
                    "evaluation/logs/"
                    "openai_calls.jsonl"
                ),
            )
        )

        if configured_log_path.is_absolute():
            log_path = configured_log_path
        else:
            log_path = (
                project_root
                / configured_log_path
            )

        # Newer models reject "minimal" (gpt-5.4-mini accepts none/low/...).
        # "off" omits the parameter entirely for non-reasoning models.
        reasoning_effort = os.getenv(
            "OPENAI_REASONING_EFFORT",
            "minimal",
        ).strip()

        if reasoning_effort.lower() == "off":
            reasoning_effort = ""

        return cls(
            model=model,
            log_path=log_path,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            reasoning_effort=reasoning_effort,
        )

    def _extract_refusal(
        self,
        response: Any,
    ) -> str | None:
        """Extract a model refusal from a Responses result."""

        for output_item in getattr(
            response,
            "output",
            [],
        ):
            for content_item in getattr(
                output_item,
                "content",
                [],
            ):
                if (
                    getattr(
                        content_item,
                        "type",
                        None,
                    )
                    == "refusal"
                ):
                    refusal = getattr(
                        content_item,
                        "refusal",
                        None,
                    )

                    if refusal:
                        return str(refusal)

        return None

    def _extract_usage(
        self,
        response: Any,
    ) -> LLMUsage:
        """Convert provider usage into a stable local schema."""

        usage = getattr(
            response,
            "usage",
            None,
        )

        if usage is None:
            return LLMUsage(
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
            )

        input_details = getattr(
            usage,
            "input_tokens_details",
            None,
        )

        cached_tokens = getattr(
            input_details,
            "cached_tokens",
            0,
        )

        return LLMUsage(
            input_tokens=int(
                getattr(
                    usage,
                    "input_tokens",
                    0,
                )
                or 0
            ),
            output_tokens=int(
                getattr(
                    usage,
                    "output_tokens",
                    0,
                )
                or 0
            ),
            total_tokens=int(
                getattr(
                    usage,
                    "total_tokens",
                    0,
                )
                or 0
            ),
            cached_input_tokens=int(
                cached_tokens or 0
            ),
        )

    def _append_log(
        self,
        record: dict[str, object],
    ) -> None:
        """Append one JSON Lines experiment record."""

        self.log_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with self.log_path.open(
            "a",
            encoding="utf-8",
        ) as log_file:
            log_file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            log_file.write("\n")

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
        """Generate one schema-validated OpenAI response."""

        cleaned_instructions = (
            instructions.strip()
        )
        cleaned_input = user_input.strip()
        cleaned_prompt_version = (
            prompt_version.strip()
        )

        if not cleaned_instructions:
            raise ValueError(
                "LLM instructions cannot be empty."
            )

        if not cleaned_input:
            raise ValueError(
                "LLM user input cannot be empty."
            )

        if not cleaned_prompt_version:
            raise ValueError(
                "Prompt version cannot be empty."
            )

        if max_output_tokens < 1:
            raise ValueError(
                "max_output_tokens must be positive."
            )

        request_metadata = dict(
            metadata or {}
        )

        response = None
        started_at = time.perf_counter()

        for provider_attempt in range(
            1,
            STRUCTURED_GENERATION_MAX_ATTEMPTS + 1,
        ):
            attempt_metadata = dict(
                request_metadata
            )
            attempt_metadata[
                "provider_attempt"
            ] = str(
                provider_attempt
            )

            attempt_started_at = (
                time.perf_counter()
            )

            try:
                reasoning_options: dict[str, Any] = (
                    {
                        "reasoning": {
                            "effort": self.reasoning_effort,
                        },
                    }
                    if self.reasoning_effort
                    else {}
                )

                response = self.client.responses.parse(
                    model=self.model,
                    instructions=cleaned_instructions,
                    input=cleaned_input,
                    text_format=response_model,
                    max_output_tokens=max_output_tokens,
                    metadata=attempt_metadata,
                    store=False,
                    **reasoning_options,
                )

                break

            except Exception as error:
                attempt_latency_seconds = (
                    time.perf_counter()
                    - attempt_started_at
                )

                request_id = getattr(
                    error,
                    "request_id",
                    None,
                )

                self._append_log(
                    {
                        "timestamp_utc": (
                            datetime.now(
                                UTC
                            ).isoformat()
                        ),
                        "provider": "openai",
                        "requested_model": self.model,
                        "prompt_version": (
                            cleaned_prompt_version
                        ),
                        "response_schema": (
                            response_model.__name__
                        ),
                        "success": False,
                        "request_id": request_id,
                        "latency_seconds": (
                            attempt_latency_seconds
                        ),
                        "instructions_sha256": (
                            calculate_text_sha256(
                                cleaned_instructions
                            )
                        ),
                        "input_sha256": (
                            calculate_text_sha256(
                                cleaned_input
                            )
                        ),
                        "metadata": attempt_metadata,
                        "error_type": (
                            type(error).__name__
                        ),
                        "error_message": str(
                            error
                        ),
                    }
                )

                # The OpenAI SDK already handles transport/API retries
                # through its max_retries setting. This local retry is
                # only for client-side structured parsing/validation
                # failures such as truncated or malformed JSON.
                retry_locally = (
                    not isinstance(
                        error,
                        openai.APIError,
                    )
                    and provider_attempt
                    < STRUCTURED_GENERATION_MAX_ATTEMPTS
                )

                if retry_locally:
                    continue

                if isinstance(
                    error,
                    openai.APIError,
                ):
                    status_code = getattr(
                        error,
                        "status_code",
                        None,
                    )
                    error_code = getattr(
                        error,
                        "code",
                        None,
                    )
                    details = " ".join(
                        str(part)
                        for part in (
                            status_code,
                            error_code,
                        )
                        if part
                    )
                    message = (
                        "The OpenAI API request failed"
                        + (
                            f" ({details})."
                            if details
                            else "."
                        )
                    )
                else:
                    message = (
                        "Structured OpenAI generation failed."
                    )

                raise StructuredGenerationError(
                    message
                ) from error

        if response is None:
            raise StructuredGenerationError(
                "Structured OpenAI generation "
                "failed without a response."
            )

        latency_seconds = (
            time.perf_counter()
            - started_at
        )

        status = getattr(
            response,
            "status",
            None,
        )

        if status != "completed":
            incomplete_details = getattr(
                response,
                "incomplete_details",
                None,
            )

            raise StructuredGenerationError(
                "OpenAI response did not complete: "
                f"{incomplete_details}"
            )

        refusal = self._extract_refusal(
            response
        )

        if refusal is not None:
            raise StructuredGenerationError(
                f"OpenAI refused the request: {refusal}"
            )

        parsed_output = getattr(
            response,
            "output_parsed",
            None,
        )

        if parsed_output is None:
            raise StructuredGenerationError(
                "OpenAI returned no parsed output."
            )

        if not isinstance(
            parsed_output,
            response_model,
        ):
            raise StructuredGenerationError(
                "Parsed output does not match "
                "the requested Pydantic model."
            )

        usage = self._extract_usage(
            response
        )

        resolved_model = str(
            getattr(
                response,
                "model",
                self.model,
            )
        )

        request_id = getattr(
            response,
            "_request_id",
            None,
        )

        response_id = getattr(
            response,
            "id",
            None,
        )

        self._append_log(
            {
                "timestamp_utc": (
                    datetime.now(
                        UTC
                    ).isoformat()
                ),
                "provider": "openai",
                "requested_model": self.model,
                "resolved_model": resolved_model,
                "prompt_version": (
                    cleaned_prompt_version
                ),
                "response_schema": (
                    response_model.__name__
                ),
                "success": True,
                "request_id": request_id,
                "response_id": response_id,
                "latency_seconds": (
                    latency_seconds
                ),
                "input_tokens": (
                    usage.input_tokens
                ),
                "output_tokens": (
                    usage.output_tokens
                ),
                "total_tokens": (
                    usage.total_tokens
                ),
                "cached_input_tokens": (
                    usage.cached_input_tokens
                ),
                "instructions_sha256": (
                    calculate_text_sha256(
                        cleaned_instructions
                    )
                ),
                "input_sha256": (
                    calculate_text_sha256(
                        cleaned_input
                    )
                ),
                "output_sha256": (
                    calculate_text_sha256(
                        parsed_output.model_dump_json()
                    )
                ),
                "metadata": {
                    **request_metadata,
                    "provider_attempt": str(
                        provider_attempt
                    ),
                },
            }
        )

        return StructuredLLMResult(
            output=parsed_output,
            provider="openai",
            requested_model=self.model,
            resolved_model=resolved_model,
            request_id=request_id,
            response_id=response_id,
            latency_seconds=latency_seconds,
            usage=usage,
            prompt_version=(
                cleaned_prompt_version
            ),
        )