import pytest
from bs4 import BeautifulSoup

from investment_sim.data.filing_parser import (
    SectionExtractionError,
    discover_item_anchors,
    extract_filing_sections,
)

SAMPLE_HTML = """
<html>
  <body>
    <nav>
      <a href="#business">Item 1. Business</a>
      <a href="#risks">Item 1A. Risk Factors</a>
      <a href="#properties">Item 2. Properties</a>
      <a href="#management">Item 7. Management Discussion</a>
      <a href="#market-risk">Item 7A. Market Risk</a>
      <a href="#statements">Item 8. Financial Statements</a>
      <a href="#controls">Item 9A. Controls</a>
    </nav>

    <a id="business"></a>
    <h1>Item 1. Business</h1>
    <p>
      The company develops enterprise technology products and
      provides cloud services to customers in several markets.
    </p>

    <a id="risks"></a>
    <h1>Item 1A. Risk Factors</h1>
    <p>
      The company faces competition, execution risk, regulatory
      uncertainty, and dependence on continued customer demand.
    </p>

    <a id="properties"></a>
    <h1>Item 2. Properties</h1>
    <p>
      The company operates offices and data centres.
    </p>

    <a id="management"></a>
    <h1>Item 7. Management Discussion</h1>
    <p>
      Revenue increased during the period, while investment
      expenditure and infrastructure costs also increased.
    </p>

    <a id="market-risk"></a>
    <h1>Item 7A. Market Risk</h1>
    <p>
      The company is exposed to foreign exchange and interest-rate
      movements that may affect reported performance.
    </p>

    <a id="statements"></a>
    <h1>Item 8. Financial Statements</h1>
    <p>
      The financial statements include income, balance sheet,
      cash-flow, and note disclosures for the reporting period.
    </p>

    <a id="controls"></a>
    <h1>Item 9A. Controls</h1>
    <p>
      Management evaluated internal control over reporting.
    </p>
  </body>
</html>
"""


def test_discover_item_anchors_from_toc() -> None:
    soup = BeautifulSoup(SAMPLE_HTML, "lxml")

    anchors = discover_item_anchors(soup)

    assert anchors["1"] == "business"
    assert anchors["1A"] == "risks"
    assert anchors["7"] == "management"
    assert anchors["7A"] == "market-risk"
    assert anchors["8"] == "statements"


def test_extract_requested_sections() -> None:
    sections = extract_filing_sections(
        html_content=SAMPLE_HTML,
        document_id="test_document",
        requested_items=[
            "1",
            "1A",
            "7",
            "7A",
            "8",
        ],
    )

    assert len(sections) == 5
    assert sections[0].item_code == "1"
    assert sections[1].item_code == "1A"

    assert "enterprise technology" in sections[0].text
    assert "regulatory uncertainty" in sections[1].text
    assert "investment expenditure" in sections[2].text
    assert "foreign exchange" in sections[3].text
    assert "cash-flow" in sections[4].text


def test_section_stops_at_next_unrequested_item() -> None:
    sections = extract_filing_sections(
        html_content=SAMPLE_HTML,
        document_id="test_document",
        requested_items=["1A"],
    )

    assert "execution risk" in sections[0].text
    assert "operates offices" not in sections[0].text
    assert "Revenue increased" not in sections[0].text


def test_missing_requested_item_raises_error() -> None:
    with pytest.raises(
        SectionExtractionError,
        match="Item 10",
    ):
        extract_filing_sections(
            html_content=SAMPLE_HTML,
            document_id="test_document",
            requested_items=["10"],
        )

def test_visible_heading_fallback_without_toc_anchors() -> None:
    inline_xbrl_html = """
    <?xml version="1.0" encoding="UTF-8"?>
    <html xmlns="http://www.w3.org/1999/xhtml">
      <body>
        <div><strong>ITEM 1. BUSINESS</strong></div>
        <p>
          The company develops enterprise software, cloud services,
          and infrastructure products for customers worldwide.
        </p>

        <div><strong>ITEM 1A. RISK FACTORS</strong></div>
        <p>
          Material risks include competition, regulatory change,
          execution challenges, and infrastructure expenditure.
        </p>

        <div><strong>ITEM 2. PROPERTIES</strong></div>
        <p>
          The company operates offices, data centres, and other
          facilities in several geographic markets.
        </p>

        <div><strong>ITEM 7. MANAGEMENT DISCUSSION</strong></div>
        <p>
          Revenue increased while infrastructure investment and
          operating expenses also increased during the period.
        </p>

        <div><strong>ITEM 7A. MARKET RISK</strong></div>
        <p>
          Foreign exchange and interest-rate changes may affect
          the company's reported financial performance.
        </p>

        <div><strong>ITEM 8. FINANCIAL STATEMENTS</strong></div>
        <p>
          The financial statements contain income statement,
          balance-sheet, cash-flow, and disclosure information.
        </p>

        <div><strong>ITEM 9A. CONTROLS</strong></div>
        <p>
          Management assessed internal control over reporting
          during the financial year.
        </p>
      </body>
    </html>
    """

    sections = extract_filing_sections(
        html_content=inline_xbrl_html,
        document_id="inline_xbrl_document",
        requested_items=[
            "1",
            "1A",
            "7",
            "7A",
            "8",
        ],
    )

    assert len(sections) == 5
    assert sections[0].extraction_method == (
        "visible_heading_fallback"
    )
    assert "enterprise software" in sections[0].text
    assert "regulatory change" in sections[1].text
    assert "infrastructure investment" in sections[2].text

def test_running_page_headers_are_not_section_boundaries() -> None:
    filing_html = """
    <html>
      <body>
        <div>
          <strong>ITEM 1. BUSINESS</strong>
        </div>
        <p>
          The company provides enterprise software and cloud
          infrastructure to customers throughout the world.
        </p>

        <div>
          <strong>ITEM 1A. RISK FACTORS</strong>
        </div>
        <p>
          The company faces competition, regulatory risk, operational
          disruption, security threats, and execution uncertainty.
        </p>

        <div>PART I</div>
        <div>Item 1A</div>
        <p>
          This paragraph appears after a repeated page header and must
          remain inside the risk factors section during extraction.
        </p>

        <div>
          <strong>ITEM 1B. UNRESOLVED STAFF COMMENTS</strong>
        </div>
        <p>
          The company has no unresolved staff comments to report.
        </p>

        <div>
          <strong>
            ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS
          </strong>
        </div>
        <p>
          Revenue increased while infrastructure investment and
          operating expenses also increased during the period.
        </p>

        <div>PART II</div>
        <div>Item 7</div>
        <p>
          This paragraph follows a running Item 7 page header and
          remains part of management's discussion and analysis.
        </p>

        <div>
          <strong>
            ITEM 7A. QUANTITATIVE AND QUALITATIVE DISCLOSURES
            ABOUT MARKET RISK
          </strong>
        </div>
        <p>
          Foreign exchange and interest-rate movements may affect
          the company's reported financial performance.
        </p>

        <div>
          <strong>
            ITEM 8. FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA
          </strong>
        </div>
        <p>
          The financial statements contain income statement,
          balance-sheet, cash-flow, and disclosure information.
        </p>

        <div>PART II</div>
        <div>Item 8</div>
        <p>
          This content remains part of Item 8 despite the repeated
          page heading shown immediately above it.
        </p>

        <div>
          <strong>
            ITEM 9A. CONTROLS AND PROCEDURES
          </strong>
        </div>
        <p>
          Management assessed internal control over reporting.
        </p>
      </body>
    </html>
    """

    sections = extract_filing_sections(
        html_content=filing_html,
        document_id="running_header_test",
        requested_items=[
            "1A",
            "7",
            "7A",
            "8",
        ],
    )

    section_lookup = {
        section.item_code: section
        for section in sections
    }

    assert (
        "after a repeated page header"
        in section_lookup["1A"].text
    )

    assert (
        "follows a running Item 7 page header"
        in section_lookup["7"].text
    )

    assert (
        "remains part of Item 8"
        in section_lookup["8"].text
    )

def test_headings_split_across_table_cells_are_detected() -> None:
    filing_html = """
    <html>
      <body>
        <table>
          <tr>
            <td><strong>PART I</strong></td>
            <td><strong>ITEM 1.</strong></td>
            <td><strong>BUSINESS</strong></td>
          </tr>
        </table>

        <p>
          The company develops software, infrastructure, cloud
          services, and enterprise technology products worldwide.
        </p>

        <table>
          <tr>
            <td><strong>ITEM 1A.</strong></td>
            <td><strong>RISK FACTORS</strong></td>
          </tr>
        </table>

        <p>
          Material risks include competition, regulation, security
          threats, infrastructure costs, and execution uncertainty.
        </p>

        <table>
          <tr>
            <td><strong>ITEM 2.</strong></td>
            <td><strong>PROPERTIES</strong></td>
          </tr>
        </table>

        <p>
          The company operates offices and data centres.
        </p>

        <table>
          <tr>
            <td><strong>PART II</strong></td>
            <td><strong>ITEM 7.</strong></td>
            <td>
              <strong>
                MANAGEMENT'S DISCUSSION AND ANALYSIS
              </strong>
            </td>
          </tr>
        </table>

        <p>
          Revenue increased while infrastructure investment and
          operating costs also increased during the period.
        </p>

        <table>
          <tr>
            <td><strong>ITEM 7A.</strong></td>
            <td>
              <strong>
                QUANTITATIVE AND QUALITATIVE DISCLOSURES
                ABOUT MARKET RISK
              </strong>
            </td>
          </tr>
        </table>

        <p>
          Foreign exchange and interest-rate movements may affect
          the company's financial performance.
        </p>

        <table>
          <tr>
            <td><strong>ITEM 8.</strong></td>
            <td>
              <strong>
                FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA
              </strong>
            </td>
          </tr>
        </table>

        <p>
          The financial statements include income statement,
          balance-sheet, cash-flow, and note disclosures.
        </p>

        <table>
          <tr>
            <td><strong>ITEM 9A.</strong></td>
            <td><strong>CONTROLS AND PROCEDURES</strong></td>
          </tr>
        </table>

        <p>
          Management assessed internal control over reporting.
        </p>
      </body>
    </html>
    """

    sections = extract_filing_sections(
        html_content=filing_html,
        document_id="split_table_heading_test",
        requested_items=[
            "1",
            "1A",
            "7",
            "7A",
            "8",
        ],
    )

    section_lookup = {
        section.item_code: section
        for section in sections
    }

    assert len(sections) == 5
    assert "develops software" in section_lookup["1"].text
    assert "competition" in section_lookup["1A"].text
    assert "Revenue increased" in section_lookup["7"].text
    assert "Foreign exchange" in section_lookup["7A"].text
    assert "financial statements" in section_lookup["8"].text.lower()

def test_index_is_skipped_before_exact_item_boundaries() -> None:
    filing_html = """
    <html>
      <body>
        <div>INDEX</div>

        <table>
          <tr>
            <td>PART I</td>
            <td>Item 1.</td>
            <td>Business</td>
            <td>3</td>
          </tr>
          <tr>
            <td>Item 1A.</td>
            <td>Risk Factors</td>
            <td>16</td>
          </tr>
          <tr>
            <td>Item 7.</td>
            <td>Management Discussion</td>
            <td>40</td>
          </tr>
          <tr>
            <td>Item 7A.</td>
            <td>Market Risk</td>
            <td>60</td>
          </tr>
          <tr>
            <td>Item 8.</td>
            <td>Financial Statements</td>
            <td>62</td>
          </tr>
        </table>

        <div>PART I</div>
        <div>Item 1</div>
        <h2>Note About Forward-Looking Statements</h2>
        <p>
          This report contains forward-looking information followed
          by a detailed description of the company's business,
          products, services, customers, and competitive environment.
        </p>

        <div>Item 1A</div>
        <h2>Risk Factors</h2>
        <p>
          The company faces material competition, regulation,
          cybersecurity, infrastructure, and execution risks.
        </p>

        <div>Item 1B</div>
        <p>
          The company has no unresolved staff comments.
        </p>

        <div>Item 1C</div>
        <p>
          The company maintains a cybersecurity risk programme.
        </p>

        <div>Item 2</div>
        <p>
          The company operates offices and data centres.
        </p>

        <div>Item 3</div>
        <p>
          The company is involved in legal proceedings.
        </p>

        <div>Item 4</div>
        <p>
          Mine safety disclosure is not applicable.
        </p>

        <div>PART II</div>
        <div>Item 5</div>
        <p>
          Market information and shareholder data are provided.
        </p>

        <div>Item 6</div>
        <p>
          This item is reserved.
        </p>

        <div>Item 7</div>
        <h2>Management Discussion and Analysis</h2>
        <p>
          Revenue increased while infrastructure investment,
          operating expenses, and capital expenditure also grew.
        </p>

        <div>Item 7A</div>
        <h2>Market Risk</h2>
        <p>
          Foreign exchange and interest-rate changes may affect
          reported financial performance.
        </p>

        <div>Item 8</div>
        <h2>Financial Statements</h2>
        <p>
          Financial statements include income, balance-sheet,
          cash-flow, and note disclosure information.
        </p>

        <div>Item 9A</div>
        <p>
          Management assessed controls and procedures.
        </p>
      </body>
    </html>
    """

    sections = extract_filing_sections(
        html_content=filing_html,
        document_id="index_boundary_test",
        requested_items=[
            "1",
            "1A",
            "7",
            "7A",
            "8",
        ],
    )

    section_lookup = {
        section.item_code: section
        for section in sections
    }

    assert len(sections) == 5

    assert sections[0].extraction_method == (
        "ordered_exact_item_label"
    )

    assert (
        "forward-looking information"
        in section_lookup["1"].text
    )

    assert (
        "material competition"
        in section_lookup["1A"].text
    )

    assert (
        "capital expenditure"
        in section_lookup["7"].text
    )

    assert (
        "Foreign exchange"
        in section_lookup["7A"].text
    )

    assert (
        "balance-sheet"
        in section_lookup["8"].text
    )

    assert (
        "Business | 3"
        not in section_lookup["1"].text
    )