import json
from types import SimpleNamespace
from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict

from investment_sim.llm.fake_client import (
    FakeLLMError,
    FakeStructuredLLMClient,
)
from investment_sim.llm.openai_client import (
    OpenAIStructuredClient,
)


class SampleOutput(BaseModel):
    """Small strict schema used by provider tests."""

    model_config = ConfigDict(
        extra="forbid"
    )

    status: Literal["ready"]
    role: Literal[
        "senior_portfolio_manager"
    ]


class FakeResponsesResource:
    """Stub implementation of responses.parse."""

    def __init__(
        self,
        response: object,
    ) -> None:
        self.response = response
        self.last_arguments: (
            dict[str, object] | None
        ) = None

    def parse(
        self,
        **arguments: object,
    ) -> object:
        self.last_arguments = arguments
        return self.response


class FakeOpenAISDK:
    """Minimal fake OpenAI SDK client."""

    def __init__(
        self,
        response: object,
    ) -> None:
        self.responses = FakeResponsesResource(
            response
        )


class FlakyResponsesResource:
    """Fail once locally, then return a valid parsed response."""

    def __init__(
        self,
        response: object,
    ) -> None:
        self.response = response
        self.calls = 0

    def parse(
        self,
        **arguments: object,
    ) -> object:
        del arguments

        self.calls += 1

        if self.calls == 1:
            raise ValueError(
                "Simulated structured parse failure."
            )

        return self.response


class FlakyOpenAISDK:
    """Minimal SDK stub for local structured retry testing."""

    def __init__(
        self,
        response: object,
    ) -> None:
        self.responses = FlakyResponsesResource(
            response
        )


def test_fake_client_returns_expected_output() -> None:
    expected = SampleOutput(
        status="ready",
        role="senior_portfolio_manager",
    )

    client = FakeStructuredLLMClient(
        outputs=[expected]
    )

    result = client.generate(
        instructions="Test instructions",
        user_input="Test input",
        response_model=SampleOutput,
        prompt_version="test_v1",
    )

    assert result.output == expected
    assert result.provider == "fake"
    assert result.prompt_version == "test_v1"


def test_fake_client_rejects_wrong_schema() -> None:
    class DifferentOutput(BaseModel):
        value: str

    client = FakeStructuredLLMClient(
        outputs=[
            DifferentOutput(
                value="wrong"
            )
        ]
    )

    with pytest.raises(
        FakeLLMError,
        match="does not match",
    ):
        client.generate(
            instructions="Test instructions",
            user_input="Test input",
            response_model=SampleOutput,
            prompt_version="test_v1",
        )


def test_openai_client_parses_and_logs(
    tmp_path,
) -> None:
    expected = SampleOutput(
        status="ready",
        role="senior_portfolio_manager",
    )

    fake_response = SimpleNamespace(
        status="completed",
        output_parsed=expected,
        output=[],
        model="gpt-5-mini-resolved",
        id="resp_test",
        _request_id="req_test",
        usage=SimpleNamespace(
            input_tokens=120,
            output_tokens=30,
            total_tokens=150,
            input_tokens_details=(
                SimpleNamespace(
                    cached_tokens=20
                )
            ),
        ),
    )

    fake_sdk = FakeOpenAISDK(
        response=fake_response
    )

    log_path = (
        tmp_path
        / "openai_calls.jsonl"
    )

    client = OpenAIStructuredClient(
        model="gpt-5-mini",
        log_path=log_path,
        sdk_client=fake_sdk,
    )

    result = client.generate(
        instructions=(
            "Act as a senior portfolio manager."
        ),
        user_input=(
            "Confirm structured output readiness."
        ),
        response_model=SampleOutput,
        prompt_version="smoke_test_v1",
        metadata={
            "case_id": "test_case"
        },
    )

    assert result.output == expected
    assert result.request_id == "req_test"
    assert result.usage.total_tokens == 150
    assert result.usage.cached_input_tokens == 20

    assert (
        fake_sdk.responses.last_arguments[
            "store"
        ]
        is False
    )
    assert (
    fake_sdk.responses.last_arguments[
        "reasoning"
    ]
    == {
        "effort": "minimal",
    }
    )
    assert (
        fake_sdk.responses.last_arguments[
            "text_format"
        ]
        is SampleOutput
    )

    log_lines = log_path.read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(log_lines) == 1

    record = json.loads(
        log_lines[0]
    )

    assert record["success"] is True
    assert record["total_tokens"] == 150
    assert record["prompt_version"] == (
        "smoke_test_v1"
    )

    assert "Act as" not in log_lines[0]
    assert "Confirm structured" not in (
        log_lines[0]
    )

def test_openai_client_retries_local_structured_parse_failure(
    tmp_path,
) -> None:
    expected = SampleOutput(
        status="ready",
        role="senior_portfolio_manager",
    )

    fake_response = SimpleNamespace(
        status="completed",
        output_parsed=expected,
        output=[],
        model="gpt-5-mini-resolved",
        id="resp_retry",
        _request_id="req_retry",
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=20,
            total_tokens=120,
            input_tokens_details=(
                SimpleNamespace(
                    cached_tokens=0
                )
            ),
        ),
    )

    fake_sdk = FlakyOpenAISDK(
        response=fake_response
    )

    log_path = (
        tmp_path
        / "openai_calls.jsonl"
    )

    client = OpenAIStructuredClient(
        model="gpt-5-mini",
        log_path=log_path,
        sdk_client=fake_sdk,
    )

    result = client.generate(
        instructions=(
            "Return valid structured output."
        ),
        user_input=(
            "Test one local parse retry."
        ),
        response_model=SampleOutput,
        prompt_version="retry_test_v1",
    )

    assert result.output == expected
    assert fake_sdk.responses.calls == 2

    records = [
        json.loads(line)
        for line in log_path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert len(records) == 2
    assert records[0]["success"] is False
    assert records[1]["success"] is True

    assert (
        records[0]["metadata"][
            "provider_attempt"
        ]
        == "1"
    )

    assert (
        records[1]["metadata"][
            "provider_attempt"
        ]
        == "2"
    )
