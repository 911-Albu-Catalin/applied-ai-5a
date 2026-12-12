"""parse_evidence on real chunks from the Morgan Stanley, Citigroup and Ormat filings."""

import unittest

from rag.evidence import parse_evidence


def table(chunk_id, text):
    return {"chunk_id": chunk_id, "type": "table_row", "text": text}


def paragraph(chunk_id, text):
    return {"chunk_id": chunk_id, "type": "paragraph", "text": text}


# --- Morgan Stanley (ms-20260930) -----------------------------------------------------------
MS_NET_REVENUES = table(
    "ms-20260930-table-017-row-05-b01",
    "Executive Summary | Selected Financial Information and Other Statistical Data | Consolidated results > Net revenues\n"
    "Three months ended September 30, 2026: $20,338 million\n"
    "Three months ended September 30, 2025: $18,224 million",
)
MS_CASH_BY_SEGMENT = table(
    "ms-20260930-table-080-row-05-b01",
    "Balance Sheet | Total Assets by Business Segment | Assets > Cash and cash equivalents\n"
    "As of September 30, 2026 | IS: $123,108 million\n"
    "As of September 30, 2026 | WM: $15,478 million\n"
    "As of September 30, 2026 | IM: $83 million\n"
    "As of September 30, 2026 | Total: $138,669 million",
)
MS_DCP_ADJUSTMENT = table(
    "ms-20260930-table-023-row-05-b01",
    "Executive Summary | Reconciliations from U.S. GAAP to Non-GAAP Consolidated Financial Measures | "
    "Adjustment for mark-to-market losses (gains) on DCP\n"
    "Three months ended September 30, 2025: -$248 million",
)
MS_ROLLFORWARD = table(
    "ms-20260930-table-056-row-06-b01",
    "Wealth Management | Fee-Based Client Assets Rollforwards | Advisor\n"
    "As of June 30, 2026: $248 billion\n"
    "From June 30, 2026 to Sept 30, 2026 | Inflows: $18 billion\n"
    "From June 30, 2026 to Sept 30, 2026 | Outflows: -$18 billion\n"
    "From June 30, 2026 to Sept 30, 2026 | Market Impact: $1 billion\n"
    "As of Sept 30, 2026: $249 billion",
)
MS_EPS = table(
    "ms-20260930-table-017-row-07-b01",
    "Executive Summary | Selected Financial Information and Other Statistical Data | "
    "Consolidated results > Earnings per diluted common share\n"
    "Three months ended September 30, 2026: $3.03 per share\n"
    "Three months ended September 30, 2025: $2.80 per share",
)
MS_SHARES = table(
    "ms-20260930-table-018-row-10-b01",
    "Executive Summary | Selected Financial Information and Other Statistical Data | Common shares outstanding\n"
    "As of September 30, 2026: 1,565 million shares\n"
    "As of December 31, 2025: 1,583 million shares",
)
MS_WACC = table(
    "ms-20260930-table-209-row-35-b01",
    "4. Fair Values | Valuation Techniques and Unobservable Inputs | Discounted cash flow > WACC\n"
    "As of September 30, 2026 | Balance / Range (Average): 11% to 22% (16%)\n"
    "As of December 31, 2025 | Balance / Range (Average): 10% to 21% (16%)",
)
MS_RESULTS_PARAGRAPH = paragraph(
    "ms-20260930-p-0063-01",
    "Management’s Discussion and Analysis | Executive Summary | Consolidated Results—Three Months Ended "
    "September 30, 2026\n"
    "•The Firm reported net revenues of $20.3 billion and pre-tax income of $6.5 billion, demonstrating "
    "the strength of our Integrated Firm.",
)
MS_HEDGES_PARAGRAPH = paragraph(
    "ms-20260930-p-0507-01",
    "Notes to Consolidated Financial Statements (Unaudited) | 6. Derivative Instruments and Hedging "
    "Activities | Gains (Losses) on Accounting Hedges\n"
    "1.During the nine months ended September 30, 2026, there were no forecasted transactions that failed "
    "to occur. The net gains (losses) associated with cash flow hedges expected to be reclassified from "
    "AOCI within 12 months as of September 30, 2026, is approximately $(233) million. The maximum length "
    "of time over which forecasted cash flows are hedged is 30 months.",
)

# --- Citigroup (c-20260930) -----------------------------------------------------------------
# Citi's table rows carry no scale: the "In millions of dollars" note is a separate header row.
C_NET_INCOME = table(
    "c-20260930-table-010-row-15-b01",
    "SUMMARY OF SELECTED FINANCIAL DATA | Citigroup’s net income\n"
    "Third Quarter: $5,245\n"
    "Third Quarter: $3,752\n"
    "Unlabeled column: 40%\n"
    "Nine Months: $16,861\n"
    "Nine Months: $11,835\n"
    "Unlabeled column: 42%",
)
C_NET_INCOME_STATEMENT = table(
    "c-20260930-table-093-row-47-b01",
    "CONSOLIDATED FINANCIAL STATEMENTS | Discontinued operations > Citigroup’s net income\n"
    "Three Months Ended September 30,: $5,245\n"
    "Three Months Ended September 30,: $3,752\n"
    "Nine Months Ended September 30,: $16,861\n"
    "Nine Months Ended September 30,: $11,835",
)
C_EOP_ASSETS = table(
    "c-20260930-table-019-row-26-b01",
    "BANKING | Balance Sheet data (in billions of dollars) > EOP assets\n"
    "Third Quarter: $158 billion\n"
    "Third Quarter: $141 billion\n"
    "Unlabeled column: 12%",
)
C_DISCONTINUED = table(
    "c-20260930-table-014-row-13-b01",
    "SEGMENT REVENUES AND INCOME (LOSS) | INCOME | Income (loss) from continuing operations > "
    "Discontinued operations\n"
    "Third Quarter: $—\n"
    "Third Quarter: -$1\n"
    "Unlabeled column: 100%\n"
    "Nine Months: -$1\n"
    "Nine Months: -$2\n"
    "Unlabeled column: 50%",
)
C_YEAR_HEADER = table(
    "c-20260930-table-010-row-03-b01",
    "SUMMARY OF SELECTED FINANCIAL DATA | In millions of dollars, except per share amounts\n"
    "Third Quarter: $2026 per share\n"
    "Third Quarter: $2025 per share\n"
    "Unlabeled column: % Change\n"
    "Nine Months: $2026 per share\n"
    "Nine Months: $2025 per share\n"
    "Unlabeled column: % Change",
)
C_DEPOSITARY_SHARES = table(
    "c-20260930-table-188-row-05-b01",
    "NOTES TO CONSOLIDATED FINANCIAL STATEMENTS (UNAUDITED) | Long-Term Debt | Citigroup Capital III\n"
    "Common shares issued to parent: $6,003 million",
)
C_OVERVIEW_PARAGRAPH = paragraph(
    "c-20260930-p-0090-01",
    "EXECUTIVE SUMMARY | Overview\n"
    "•Citi returned $4.1 billion to common shareholders in the form of share repurchases ($3.0 billion) "
    "and dividends ($1.1 billion). For additional information, see “Unregistered Sales of Equity "
    "Securities, Repurchases of Equity Securities and Dividends” below.",
)

# --- Ormat (ora-20260930) -------------------------------------------------------------------
ORA_CASH = table(
    "ora-20260930-table-010-row-06-b01",
    "Washington, D.C. 20549 | CONDENSED CONSOLIDATED BALANCE SHEETS (Unaudited) | Current assets > "
    "Cash and cash equivalents\n"
    "As of September 30, 2026 | (Dollars in thousands): $347,968 thousand\n"
    "As of December 31, 2025 | (Dollars in thousands): $147,448 thousand",
)
ORA_TREASURY = table(
    "ora-20260930-table-010-row-78-b01",
    "Washington, D.C. 20549 | CONDENSED CONSOLIDATED BALANCE SHEETS (Unaudited) | Equity > Treasury stock, "
    "at cost (483,260 and 258,667 shares held, respectively)\n"
    "As of September 30, 2026 | (Dollars in thousands): -$42,359 thousand\n"
    "As of December 31, 2025 | (Dollars in thousands): -$17,964 thousand",
)
# The chunker tags these "per share" because the column says "except per share data".
ORA_NET_INCOME = table(
    "ora-20260930-table-011-row-37-b01",
    "Washington, D.C. 20549 | COMPREHENSIVE INCOME (Unaudited) | Other income (expense) > Net income\n"
    "Three months ended September 30, 2026 | (Dollars in thousands, except per share data): $29,823 per share\n"
    "Three months ended September 30, 2025 | (Dollars in thousands, except per share data): $24,708 per share",
)
ORA_DILUTED_EPS = table(
    "ora-20260930-table-011-row-66-b01",
    "Washington, D.C. 20549 | COMPREHENSIVE INCOME (Unaudited) | Earnings per share attributable to the "
    "Company's stockholders > Diluted:\n"
    "Three months ended September 30, 2026 | (Dollars in thousands, except per share data): $0.51 per share\n"
    "Three months ended September 30, 2025 | (Dollars in thousands, except per share data): $0.39 per share",
)
ORA_CONVERTIBLE_NOTES = table(
    "ora-20260930-table-014-row-05-b01",
    "Washington, D.C. 20549 | NOTES TO CONDENSED CONSOLIDATED FINANCIAL STATEMENTS - (Continued) "
    "(Unaudited) | 2027 Convertible Notes\n"
    "As of September 30, 2026 | (Dollars in millions) Principal Amount: $190.6 million\n"
    "As of September 30, 2026 | (Dollars in millions) Deferred Financing Costs: $0.9 million\n"
    "As of September 30, 2026 | (Dollars in millions) Net Carrying Amount: $189.7 million\n"
    "As of December 31, 2025 | (Dollars in millions) Principal Amount: $476.4 million\n"
    "As of December 31, 2025 | (Dollars in millions) Deferred Financing Costs: $4.1 million\n"
    "As of December 31, 2025 | (Dollars in millions) Net Carrying Amount: $472.3 million",
)
ORA_RATE = table(
    "ora-20260930-table-018-row-05-b01",
    "Washington, D.C. 20549 | NOTES TO CONDENSED CONSOLIDATED FINANCIAL STATEMENTS - (Continued) "
    "(Unaudited) | Sierra Pacific Power Company and Nevada Power Company\n"
    "Three months ended September 30, 2026: 10.3\n"
    "Three months ended September 30, 2025: 12.1",
)
ORA_EQUITY_SHARES = table(
    "ora-20260930-table-012-row-143-b01",
    "Washington, D.C. 20549 | CONDENSED CONSOLIDATED STATEMENTS OF EQUITY (Unaudited) | Other comprehensive "
    "income (loss), net of related taxes > Balance as of the beginning of the period\n"
    "The Company's Stockholders' Equity Common Stock Shares (Dollars in thousands, except per share data): "
    "$61,497 per share\n"
    "The Company's Stockholders' Equity Retained Earnings (Dollars in thousands, except per share data): "
    "$965,781 per share",
)


def parsed(value_usd, value_shown, period):
    return {"value_usd": value_usd, "value_shown": value_shown, "period": period}


class DilutedEPSTests(unittest.TestCase):
    def test_uses_the_diluted_row_even_with_a_thousands_header(self):
        line = ORA_DILUTED_EPS["text"].splitlines()[1]
        result = parse_evidence(line, ORA_DILUTED_EPS, diluted_eps=True)
        self.assertEqual((result["value"], result["value_usd"], result["unit"]), ("0.51", None, "USD/shares"))
        for chunk in (ORA_NET_INCOME, C_YEAR_HEADER, MS_SHARES):
            self.assertIsNone(parse_evidence(chunk["text"].splitlines()[1], chunk, diluted_eps=True))

    def test_zero_and_parenthesized_loss_are_exact(self):
        for shown, expected in [("$0.00", "0.00"), ("$(0.07)", "-0.07")]:
            line = f"Three months ended September 30, 2026: {shown} per share"
            chunk = table("eps", "Income Statement | Earnings per common share > Diluted\n" + line)
            self.assertEqual(parse_evidence(line, chunk, diluted_eps=True)["value"], expected)

    def test_diluted_eps_in_a_sentence(self):
        text = "Diluted earnings per share were $3.03 for the three months ended September 30, 2026."
        result = parse_evidence(text, {"type": "paragraph", "text": text}, diluted_eps=True)
        self.assertEqual((result["value"], result["period"]), ("3.03", "three months ended September 30, 2026"))


class TableLineTests(unittest.TestCase):
    def test_ms_quarterly_net_revenues(self):
        self.assertEqual(
            parse_evidence("Three months ended September 30, 2026: $20,338 million", MS_NET_REVENUES),
            parsed(20_338_000_000, "$20,338 million", "Three months ended September 30, 2026"))

    def test_period_is_the_period_part_of_the_column_label(self):
        self.assertEqual(
            parse_evidence("As of September 30, 2026 | Total: $138,669 million", MS_CASH_BY_SEGMENT),
            parsed(138_669_000_000, "$138,669 million", "As of September 30, 2026"))

    def test_negative_value(self):
        self.assertEqual(
            parse_evidence("Three months ended September 30, 2025: -$248 million", MS_DCP_ADJUSTMENT)["value_usd"],
            -248_000_000)

    def test_billions_and_abbreviated_month(self):
        self.assertEqual(
            parse_evidence("As of Sept 30, 2026: $249 billion", MS_ROLLFORWARD),
            parsed(249_000_000_000, "$249 billion", "As of Sept 30, 2026"))

    def test_ora_thousands(self):
        self.assertEqual(
            parse_evidence("As of September 30, 2026 | (Dollars in thousands): $347,968 thousand", ORA_CASH),
            parsed(347_968_000, "$347,968 thousand", "As of September 30, 2026"))

    def test_ora_negative_thousands(self):
        evidence = "As of September 30, 2026 | (Dollars in thousands): -$42,359 thousand"
        self.assertEqual(parse_evidence(evidence, ORA_TREASURY)["value_usd"], -42_359_000)

    def test_ora_false_per_share_tag_reads_the_column_scale(self):
        evidence = ("Three months ended September 30, 2026 | (Dollars in thousands, except per share data): "
                    "$29,823 per share")
        self.assertEqual(parse_evidence(evidence, ORA_NET_INCOME),
                         parsed(29_823_000, "$29,823 thousand", "Three months ended September 30, 2026"))

    def test_ora_decimal_millions(self):
        out = parse_evidence("As of September 30, 2026 | (Dollars in millions) Principal Amount: $190.6 million",
                             ORA_CONVERTIBLE_NOTES)
        self.assertEqual(out, parsed(190_600_000, "$190.6 million", "As of September 30, 2026"))
        out = parse_evidence("Deferred Financing Costs: $0.9 million", ORA_CONVERTIBLE_NOTES)
        self.assertEqual(out["value_usd"], 900_000)

    def test_citi_scale_from_row_path(self):
        self.assertEqual(parse_evidence("Third Quarter: $158 billion", C_EOP_ASSETS),
                         parsed(158_000_000_000, "$158 billion", "Third Quarter"))

    def test_citi_line_without_any_scale_is_plain_dollars(self):
        # The chunk never says "millions", so the agreed fallback (plain dollars) applies.
        self.assertEqual(parse_evidence("Third Quarter: $5,245", C_NET_INCOME),
                         parsed(5_245, "$5,245", "Third Quarter"))
        self.assertEqual(parse_evidence("Nine Months: $16,861", C_NET_INCOME)["period"], "Nine Months")

    def test_citi_period_label_without_year_is_kept_as_printed(self):
        out = parse_evidence("Three Months Ended September 30,: $5,245", C_NET_INCOME_STATEMENT)
        self.assertEqual(out["period"], "Three Months Ended September 30,")

    def test_scale_from_chunk_header(self):
        # Constructed: no real chunk has the scale only in its header (the chunker copies it onto
        # the value), but evidence from a re-chunked filing could.
        chunk = table("c-20260930-table-999-row-01-b01",
                      "SUMMARY OF SELECTED FINANCIAL DATA | In millions of dollars | Citigroup’s net income\n"
                      "Third Quarter: $5,245")
        self.assertEqual(parse_evidence("Third Quarter: $5,245", chunk),
                         parsed(5_245_000_000, "$5,245 million", "Third Quarter"))


class PartialEvidenceTests(unittest.TestCase):
    def test_value_only_reads_the_whole_line(self):
        self.assertEqual(parse_evidence("$20,338 million", MS_NET_REVENUES),
                         parse_evidence("Three months ended September 30, 2026: $20,338 million", MS_NET_REVENUES))

    def test_evidence_without_the_number_is_none(self):
        self.assertIsNone(parse_evidence("Three months ended September 30, 2026", MS_NET_REVENUES))

    def test_part_of_a_bigger_number_is_none(self):
        self.assertIsNone(parse_evidence("0,338 million", MS_NET_REVENUES))

    def test_evidence_matching_lines_that_read_differently_is_none(self):
        # "$18 billion" is in both the Inflows (+18) and the Outflows (-18) lines.
        self.assertIsNone(parse_evidence("$18 billion", MS_ROLLFORWARD))

    def test_whitespace_and_dash_styles_are_ignored(self):
        out = parse_evidence("Three  months ended September 30, 2025:  -$248 million", MS_DCP_ADJUSTMENT)
        self.assertEqual(out["value_usd"], -248_000_000)

    def test_two_lines_are_none(self):
        evidence = ("Three months ended September 30, 2026: $20,338 million\n"
                    "Three months ended September 30, 2025: $18,224 million")
        self.assertIsNone(parse_evidence(evidence, MS_NET_REVENUES))


class NotADollarFigureTests(unittest.TestCase):
    def test_missing_values(self):
        self.assertIsNone(parse_evidence("Third Quarter: $—", C_DISCONTINUED))
        self.assertIsNone(parse_evidence("Market Impact: —", table("x", "h\nFrom June 30, 2026 to Sept 30, "
                                                                        "2026 | Market Impact: —")))

    def test_percent(self):
        self.assertIsNone(parse_evidence("Unlabeled column: 40%", C_NET_INCOME))

    def test_range_has_more_than_one_number(self):
        self.assertIsNone(parse_evidence("As of September 30, 2026 | Balance / Range (Average): 11% to 22% (16%)",
                                         MS_WACC))

    def test_per_share_amounts(self):
        self.assertIsNone(parse_evidence("Three months ended September 30, 2026: $3.03 per share", MS_EPS))
        evidence = ("Three months ended September 30, 2026 | (Dollars in thousands, except per share data): "
                    "$0.51 per share")
        self.assertIsNone(parse_evidence(evidence, ORA_DILUTED_EPS))

    def test_share_counts(self):
        self.assertIsNone(parse_evidence("As of September 30, 2026: 1,565 million shares", MS_SHARES))
        self.assertIsNone(parse_evidence("Common shares issued to parent: $6,003 million", C_DEPOSITARY_SHARES))
        shares = ("The Company's Stockholders' Equity Common Stock Shares (Dollars in thousands, except per share "
                  "data): $61,497 per share")
        self.assertIsNone(parse_evidence(shares, ORA_EQUITY_SHARES))
        earnings = ("The Company's Stockholders' Equity Retained Earnings (Dollars in thousands, except per share "
                    "data): $965,781 per share")
        self.assertEqual(parse_evidence(earnings, ORA_EQUITY_SHARES)["value_usd"], 965_781_000)

    def test_number_without_dollar_sign(self):
        self.assertIsNone(parse_evidence("Three months ended September 30, 2026: 10.3", ORA_RATE))

    def test_year_from_a_header_row(self):
        self.assertIsNone(parse_evidence("Third Quarter: $2026 per share", C_YEAR_HEADER))

    def test_empty_evidence(self):
        self.assertIsNone(parse_evidence("", MS_NET_REVENUES))
        self.assertIsNone(parse_evidence(None, MS_NET_REVENUES))


class SentenceTests(unittest.TestCase):
    def test_sentence_with_two_amounts_is_none(self):
        sentence = MS_RESULTS_PARAGRAPH["text"].split("\n")[1]
        self.assertIsNone(parse_evidence(sentence, MS_RESULTS_PARAGRAPH))

    def test_one_amount_and_the_period_from_the_heading(self):
        self.assertEqual(parse_evidence("The Firm reported net revenues of $20.3 billion", MS_RESULTS_PARAGRAPH),
                         parsed(20_300_000_000, "$20.3 billion", "Three Months Ended September 30, 2026"))

    def test_parentheses_are_negative(self):
        out = parse_evidence("is approximately $(233) million", MS_HEDGES_PARAGRAPH)
        self.assertEqual(out, parsed(-233_000_000, "$(233) million", None))

    def test_dates_do_not_count_as_numbers(self):
        sentence = ("During the nine months ended September 30, 2026, there were no forecasted transactions "
                    "that failed to occur.")
        self.assertIsNone(parse_evidence(sentence, MS_HEDGES_PARAGRAPH))  # no amount at all
        out = parse_evidence("as of September 30, 2026, is approximately $(233) million", MS_HEDGES_PARAGRAPH)
        self.assertEqual(out["value_usd"], -233_000_000)
        self.assertEqual(out["period"], "as of September 30, 2026")

    def test_other_numbers_still_count(self):
        sentence = ("expected to be reclassified from AOCI within 12 months as of September 30, 2026, is "
                    "approximately $(233) million")
        self.assertIsNone(parse_evidence(sentence, MS_HEDGES_PARAGRAPH))

    def test_parenthesised_aside_is_not_negative(self):
        self.assertEqual(parse_evidence("share repurchases ($3.0 billion)", C_OVERVIEW_PARAGRAPH)["value_usd"],
                         3_000_000_000)


if __name__ == "__main__":
    unittest.main()
