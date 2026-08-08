from __future__ import annotations

from pathlib import Path

from investment_sim.financials.xbrl_facts import (
    MICROSOFT_CIK,
    build_microsoft_fy2025_fact_set,
    download_companyfacts,
    load_sec_user_agent,
)


def main() -> None:
    project_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    user_agent = (
        load_sec_user_agent(
            project_root
        )
    )

    raw_path = (
        project_root
        / "data"
        / "raw"
        / "sec"
        / "companyfacts"
        / f"CIK{MICROSOFT_CIK}.json"
    )

    output_path = (
        project_root
        / "data"
        / "processed"
        / "financial_facts"
        / "northstar_fy2025.json"
    )

    print(
        "Downloading SEC Company Facts..."
    )

    payload = download_companyfacts(
        cik=MICROSOFT_CIK,
        user_agent=user_agent,
        output_path=raw_path,
    )

    fact_set = (
        build_microsoft_fy2025_fact_set(
            payload
        )
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        fact_set.model_dump_json(
            indent=2
        ),
        encoding="utf-8",
    )

    print()
    print(
        "Structured financial facts:"
    )
    print()

    for fact in fact_set.facts:
        billions = (
            fact.value
            / 1_000_000_000
        )

        derived_label = (
            " [derived]"
            if fact.derived
            else ""
        )

        print(
            f"{fact.label:45} "
            f"${billions:,.3f}bn"
            f"{derived_label}"
        )

    print()
    print(
        f"Saved to: {output_path}"
    )


if __name__ == "__main__":
    main()