import json
from pathlib import Path

import pytest

from investment_sim.data.sec_client import SecClient


def test_normalise_cik_adds_leading_zeroes(tmp_path: Path) -> None:
    client = SecClient(
        user_agent="Test User test@example.com",
        cache_directory=tmp_path,
    )

    assert client.normalise_cik("789019") == "0000789019"


def test_normalise_cik_rejects_non_numeric_value(
    tmp_path: Path,
) -> None:
    client = SecClient(
        user_agent="Test User test@example.com",
        cache_directory=tmp_path,
    )

    with pytest.raises(ValueError, match="digits only"):
        client.normalise_cik("MSFT")


def test_get_json_uses_existing_cache(tmp_path: Path) -> None:
    cache_path = tmp_path / "sample.json"
    cache_path.write_text(
        json.dumps({"name": "Cached Company"}),
        encoding="utf-8",
    )

    client = SecClient(
        user_agent="Test User test@example.com",
        cache_directory=tmp_path,
    )

    payload = client.get_json(
        url="https://example.invalid/data",
        cache_name="sample",
    )

    assert payload == {"name": "Cached Company"}


def test_empty_user_agent_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="User-Agent"):
        SecClient(
            user_agent="",
            cache_directory=tmp_path,
        )

def test_download_file_uses_cached_file(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "cached.htm"
    destination.write_text(
        "existing filing",
        encoding="utf-8",
    )

    client = SecClient(
        user_agent="Test User test@example.com",
        cache_directory=tmp_path,
    )

    result = client.download_file(
        url="https://example.invalid/filing.htm",
        destination=destination,
    )

    assert result == destination
    assert result.read_text(
        encoding="utf-8"
    ) == "existing filing"