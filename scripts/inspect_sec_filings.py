from investment_sim.config import Settings
from investment_sim.data.sec_client import SecClient

MICROSOFT_CIK = "0000789019"


def main() -> None:
    settings = Settings.from_environment()

    client = SecClient(
        user_agent=settings.sec_user_agent,
        cache_directory=settings.raw_data_directory / "sec" / "api",
    )

    filings = client.list_recent_filings(
        cik=MICROSOFT_CIK,
        forms={"10-K", "10-Q", "8-K"},
    )

    print(f"Found {len(filings)} recent Microsoft filings.\n")

    for filing in filings[:15]:
        print(
            f"{filing.filing_date} | "
            f"{filing.form:<4} | "
            f"{filing.accession_number} | "
            f"{filing.primary_document}"
        )


if __name__ == "__main__":
    main()