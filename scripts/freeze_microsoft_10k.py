from investment_sim.config import Settings
from investment_sim.data.filing_downloader import (
    freeze_sec_filing,
)
from investment_sim.data.sec_client import SecClient
from investment_sim.simulation.case_loader import load_case

MICROSOFT_CIK = "0000789019"
TARGET_ACCESSION = "0000950170-25-100235"


def main() -> None:
    settings = Settings.from_environment()

    case = load_case(
        settings.project_root
        / "data"
        / "cases"
        / "microsoft_fy2025.yaml"
    )

    client = SecClient(
        user_agent=settings.sec_user_agent,
        cache_directory=(
            settings.raw_data_directory
            / "sec"
            / "api"
        ),
    )

    filings = client.list_recent_filings(
        cik=MICROSOFT_CIK,
        forms={"10-K"},
    )

    target_filing = next(
        (
            filing
            for filing in filings
            if filing.accession_number
            == TARGET_ACCESSION
        ),
        None,
    )

    if target_filing is None:
        raise RuntimeError(
            "The target Microsoft FY2025 10-K "
            "was not found in SEC submissions."
        )

    source_document = freeze_sec_filing(
        downloader=client,
        filing=target_filing,
        case_id=case.case_id,
        cutoff_date=case.cutoff_date,
        project_root=settings.project_root,
        raw_filing_directory=(
            settings.raw_data_directory
            / "sec"
            / "filings"
        ),
        manifest_directory=(
            settings.project_root
            / "data"
            / "manifests"
        ),
    )

    print("Filing frozen successfully.")
    print(
        f"Document ID: "
        f"{source_document.document_id}"
    )
    print(
        f"Local path: "
        f"{source_document.local_path}"
    )
    print(
        f"File size: "
        f"{source_document.content_length_bytes:,} bytes"
    )
    print(
        f"SHA-256: "
        f"{source_document.sha256}"
    )
    print(
        f"Cutoff eligible: "
        f"{source_document.cutoff_eligible}"
    )


if __name__ == "__main__":
    main()