from investment_sim.data.document_cleaner import (
    clean_extracted_text,
    contains_mojibake,
    repair_text_encoding,
)


def test_repair_common_mojibake() -> None:
    broken_text = (
        "The companyâ€™s â€œforward-looking "
        "statementsâ€ involve uncertainty."
    )

    repaired = repair_text_encoding(
        broken_text
    )

    assert "company’s" in repaired
    assert "“forward-looking statements”" in repaired
    assert contains_mojibake(repaired) is False


def test_clean_text_normalises_spaces() -> None:
    text = (
        "Revenue    increased.\n"
        "Revenue    increased.\n"
        "Costs\talso increased."
    )

    cleaned = clean_extracted_text(text)

    assert cleaned == (
        "Revenue increased.\n"
        "Costs also increased."
    )


def test_contains_mojibake_detects_damage() -> None:
    assert contains_mojibake(
        "Managementâ€™s discussion"
    )

    assert not contains_mojibake(
        "Management’s discussion"
    )