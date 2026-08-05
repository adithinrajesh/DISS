from pathlib import Path

import pytest

from investment_sim.data.filing_downloader import (
    FilingDownloadError,
    calculate_sha256,
    freeze_sec_filing,
)
from investment_sim.schemas import FilingMetadata


class FakeDownloader:
    """Development downloader that avoids live network access."""

    def __init__(self, content: bytes) -> None:
        self.content = content

    def download_file(
        self,
        url: str,
        destination: str | Path,
        force_refresh: bool = False,
    ) -> Path:
        del url
        del force_refresh

        destination_path = Path(destination)
        destination_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        destination_path.write_bytes(self.content)

        return destination_path


def build_filing(
    filing_date: str = "2025-07-30",
) -> FilingMetadata:
    return FilingMetadata(
        cik="0000789019",
        company_name="Microsoft Corporation",
        form="10-K",
        filing_date=filing_date,
        report_date="2025-06-30",
        accession_number="0000950170-25-100235",
        primary_document="msft-20250630.htm",
        archive_url=(
            "https://www.sec.gov/Archives/edgar/data/"
            "789019/000095017025100235/"
            "msft-20250630.htm"
        ),
        filing_index_url=(
            "https://www.sec.gov/Archives/edgar/data/"
            "789019/000095017025100235/"
            "0000950170-25-100235-index.html"
        ),
    )


def test_calculate_sha256_is_deterministic(
    tmp_path: Path,
) -> None:
    test_file = tmp_path / "sample.txt"
    test_file.write_text(
        "financial evidence",
        encoding="utf-8",
    )

    first_checksum = calculate_sha256(test_file)
    second_checksum = calculate_sha256(test_file)

    assert first_checksum == second_checksum
    assert len(first_checksum) == 64


def test_freeze_filing_creates_manifest(
    tmp_path: Path,
) -> None:
    downloader = FakeDownloader(
        b"<html><body>Test filing</body></html>"
    )

    source_document = freeze_sec_filing(
        downloader=downloader,
        filing=build_filing(),
        case_id="northstar_technology_fy2025",
        cutoff_date="2025-07-30",
        project_root=tmp_path,
        raw_filing_directory=tmp_path / "raw",
        manifest_directory=tmp_path / "manifests",
    )

    assert source_document.cutoff_eligible is True
    assert source_document.content_length_bytes > 0
    assert len(source_document.sha256) == 64

    manifest_files = list(
        (tmp_path / "manifests").rglob("*.json")
    )

    assert len(manifest_files) == 1
    assert source_document.document_id in (
        manifest_files[0].name
    )


def test_post_cutoff_filing_is_rejected(
    tmp_path: Path,
) -> None:
    downloader = FakeDownloader(b"future filing")

    with pytest.raises(
        FilingDownloadError,
        match="after case cutoff",
    ):
        freeze_sec_filing(
            downloader=downloader,
            filing=build_filing(
                filing_date="2025-08-01"
            ),
            case_id="northstar_technology_fy2025",
            cutoff_date="2025-07-30",
            project_root=tmp_path,
            raw_filing_directory=tmp_path / "raw",
            manifest_directory=tmp_path / "manifests",
        )