from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests

from investment_sim.schemas import FilingMetadata


class SecClientError(RuntimeError):
    """Raised when an SEC request or response cannot be processed."""


class SecClient:
    """Small SEC EDGAR client with caching and fair-access controls."""

    DATA_BASE_URL = "https://data.sec.gov"
    ARCHIVE_BASE_URL = "https://www.sec.gov/Archives/edgar/data"

    def __init__(
        self,
        user_agent: str,
        cache_directory: str | Path,
        minimum_interval_seconds: float = 0.15,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not user_agent.strip():
            raise ValueError("A non-empty SEC User-Agent is required.")

        self.cache_directory = Path(cache_directory)
        self.cache_directory.mkdir(parents=True, exist_ok=True)

        self.minimum_interval_seconds = minimum_interval_seconds
        self.timeout_seconds = timeout_seconds
        self._last_request_time = 0.0

        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": user_agent,
                "Accept-Encoding": "gzip, deflate",
                "Accept": "application/json, text/html",
            }
        )

    @staticmethod
    def normalise_cik(cik: str | int) -> str:
        """Return a zero-padded ten-digit CIK."""

        value = str(cik).strip()

        if not value.isdigit():
            raise ValueError("CIK must contain digits only.")

        if len(value) > 10:
            raise ValueError("CIK cannot contain more than ten digits.")

        return value.zfill(10)

    def _wait_for_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_time
        remaining = self.minimum_interval_seconds - elapsed

        if remaining > 0:
            time.sleep(remaining)

    def _request(self, url: str) -> requests.Response:
        self._wait_for_rate_limit()

        try:
            response = self.session.get(
                url,
                timeout=self.timeout_seconds,
            )
            self._last_request_time = time.monotonic()
            response.raise_for_status()
        except requests.RequestException as exc:
            raise SecClientError(
                f"SEC request failed for {url}: {exc}"
            ) from exc

        return response

    def _json_cache_path(self, cache_name: str) -> Path:
        safe_name = cache_name.replace("/", "_")
        return self.cache_directory / f"{safe_name}.json"

    def get_json(
        self,
        url: str,
        cache_name: str,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Retrieve JSON from the SEC and store a stable local copy."""

        cache_path = self._json_cache_path(cache_name)

        if cache_path.exists() and not force_refresh:
            with cache_path.open("r", encoding="utf-8") as file:
                payload = json.load(file)

            if not isinstance(payload, dict):
                raise SecClientError(
                    f"Cached SEC response is not a JSON object: {cache_path}"
                )

            return payload

        response = self._request(url)

        try:
            payload = response.json()
        except requests.JSONDecodeError as exc:
            raise SecClientError(
                f"SEC response was not valid JSON: {url}"
            ) from exc

        if not isinstance(payload, dict):
            raise SecClientError(
                f"SEC response was not a JSON object: {url}"
            )

        with cache_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

        return payload

    def download_file(
        self,
        url: str,
        destination: str | Path,
        force_refresh: bool = False,
    ) -> Path:
        """Download a file and preserve it at a stable local path."""

        destination_path = Path(destination)
        destination_path.parent.mkdir(parents=True, exist_ok=True)

        if destination_path.exists() and not force_refresh:
            if destination_path.stat().st_size == 0:
                raise SecClientError(
                    f"Cached file is empty: {destination_path}"
                )

            return destination_path

        response = self._request(url)

        if not response.content:
            raise SecClientError(
                f"SEC returned an empty file for: {url}"
            )

        temporary_path = destination_path.with_suffix(
            destination_path.suffix + ".tmp"
        )

        temporary_path.write_bytes(response.content)
        temporary_path.replace(destination_path)

        return destination_path

    def get_submissions(
        self,
        cik: str | int,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Return a company's SEC submission history."""

        normalised_cik = self.normalise_cik(cik)
        url = (
            f"{self.DATA_BASE_URL}/submissions/"
            f"CIK{normalised_cik}.json"
        )

        return self.get_json(
            url=url,
            cache_name=f"submissions_{normalised_cik}",
            force_refresh=force_refresh,
        )

    def get_company_facts(
        self,
        cik: str | int,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Return SEC-extracted XBRL company facts."""

        normalised_cik = self.normalise_cik(cik)
        url = (
            f"{self.DATA_BASE_URL}/api/xbrl/companyfacts/"
            f"CIK{normalised_cik}.json"
        )

        return self.get_json(
            url=url,
            cache_name=f"companyfacts_{normalised_cik}",
            force_refresh=force_refresh,
        )

    def list_recent_filings(
        self,
        cik: str | int,
        forms: set[str] | None = None,
    ) -> list[FilingMetadata]:
        """Convert recent SEC submission arrays into typed filing records."""

        normalised_cik = self.normalise_cik(cik)
        submissions = self.get_submissions(normalised_cik)

        company_name = str(submissions.get("name", "")).strip()
        recent = submissions.get("filings", {}).get("recent", {})

        required_fields = {
            "accessionNumber",
            "filingDate",
            "reportDate",
            "form",
            "primaryDocument",
        }

        if not required_fields.issubset(recent):
            missing = required_fields.difference(recent)
            raise SecClientError(
                f"SEC submissions response is missing fields: {sorted(missing)}"
            )

        records: list[FilingMetadata] = []

        row_count = len(recent["accessionNumber"])

        for index in range(row_count):
            form = str(recent["form"][index]).strip()

            if forms is not None and form not in forms:
                continue

            accession_number = str(
                recent["accessionNumber"][index]
            ).strip()
            primary_document = str(
                recent["primaryDocument"][index]
            ).strip()

            accession_without_dashes = accession_number.replace("-", "")
            archive_cik = str(int(normalised_cik))

            filing_directory = (
                f"{self.ARCHIVE_BASE_URL}/"
                f"{archive_cik}/{accession_without_dashes}"
            )

            records.append(
                FilingMetadata(
                    cik=normalised_cik,
                    company_name=company_name,
                    form=form,
                    filing_date=str(
                        recent["filingDate"][index]
                    ).strip(),
                    report_date=(
                        str(recent["reportDate"][index]).strip() or None
                    ),
                    accession_number=accession_number,
                    primary_document=primary_document,
                    archive_url=(
                        f"{filing_directory}/{primary_document}"
                    ),
                    filing_index_url=(
                        f"{filing_directory}/"
                        f"{accession_number}-index.html"
                    ),
                )
            )

        return records