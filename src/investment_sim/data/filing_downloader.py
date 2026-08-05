from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from investment_sim.schemas import (
    DocumentType,
    FilingMetadata,
    SourceDocument,
)


class FileDownloader(Protocol):
    """Interface required by the filing-freezing function."""

    def download_file(
        self,
        url: str,
        destination: str | Path,
        force_refresh: bool = False,
    ) -> Path:
        """Download a file to a local path."""


class FilingDownloadError(RuntimeError):
    """Raised when a filing cannot be frozen safely."""


def calculate_sha256(path: str | Path) -> str:
    """Calculate the SHA-256 checksum of a file."""

    file_path = Path(path)
    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def _relative_path(
    path: Path,
    project_root: Path,
) -> str:
    """Return a portable project-relative path when possible."""

    try:
        return path.resolve().relative_to(
            project_root.resolve()
        ).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def freeze_sec_filing(
    downloader: FileDownloader,
    filing: FilingMetadata,
    case_id: str,
    cutoff_date: str,
    project_root: str | Path,
    raw_filing_directory: str | Path,
    manifest_directory: str | Path,
    force_refresh: bool = False,
) -> SourceDocument:
    """
    Download a filing and create a versioned provenance manifest.

    A filing published after the case cutoff is rejected to prevent
    temporal leakage.
    """

    if filing.filing_date > cutoff_date:
        raise FilingDownloadError(
            f"Filing date {filing.filing_date} is after "
            f"case cutoff {cutoff_date}."
        )

    project_root_path = Path(project_root)

    accession_directory = (
        Path(raw_filing_directory)
        / filing.accession_number
    )

    filing_path = (
        accession_directory
        / filing.primary_document
    )

    downloaded_path = downloader.download_file(
        url=filing.archive_url,
        destination=filing_path,
        force_refresh=force_refresh,
    )

    if not downloaded_path.exists():
        raise FilingDownloadError(
            f"Downloaded filing was not found: {downloaded_path}"
        )

    content_length = downloaded_path.stat().st_size

    if content_length == 0:
        raise FilingDownloadError(
            f"Downloaded filing is empty: {downloaded_path}"
        )

    checksum = calculate_sha256(downloaded_path)

    safe_form = filing.form.lower().replace("-", "")
    document_id = (
        f"{case_id}.{safe_form}."
        f"{filing.accession_number}"
    )

    source_document = SourceDocument(
        document_id=document_id,
        case_id=case_id,
        company_name=filing.company_name,
        document_type=DocumentType.SEC_FILING,
        title=(
            f"{filing.company_name} {filing.form} "
            f"filed {filing.filing_date}"
        ),
        source_url=filing.archive_url,
        publication_date=filing.filing_date,
        cutoff_date=cutoff_date,
        retrieved_at_utc=datetime.now(
            UTC
        ).isoformat(),
        local_path=_relative_path(
            downloaded_path,
            project_root_path,
        ),
        content_length_bytes=content_length,
        sha256=checksum,
        accession_number=filing.accession_number,
        form_type=filing.form,
        source_metadata={
            "cik": filing.cik,
            "report_date": filing.report_date or "",
            "primary_document": filing.primary_document,
            "filing_index_url": filing.filing_index_url,
        },
    )

    resolved_manifest_directory = (
        Path(manifest_directory)
        / case_id
    )
    resolved_manifest_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = (
        resolved_manifest_directory
        / f"{document_id}.json"
    )

    manifest_payload = source_document.model_dump(
        mode="json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest_payload,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    return source_document