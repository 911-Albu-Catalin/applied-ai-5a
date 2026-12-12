import json
from datetime import date
from pathlib import Path
import tempfile
import unittest

from lxml import etree

from evaluation.generate import filing_answers, generate, is_usd, reporting_periods
from evaluation.run import run_questions


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = {
    "filing_id": "ms-20260930", "company": "Morgan Stanley", "cik": "0000895421",
    "filing_date": "2026-11-05", "quarter_start": "2026-07-01", "quarter_end": "2026-09-30",
    "split": "test", "used_in_development": True,
}
NS = """xmlns="http://www.xbrl.org/2003/instance"
        xmlns:d="http://xbrl.sec.gov/dei/2025" xmlns:g="http://fasb.org/us-gaap/2025"
        xmlns:money="http://www.xbrl.org/2003/iso4217"
        xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" """
Q = "<startDate>2026-07-01</startDate><endDate>2026-09-30</endDate>"
AS_OF = "<instant>2026-09-30</instant>"
EQUITY_WITH_NCI = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"


def context(ref, period, *, entity="0000895421", segment="", scenario=""):
    return (f'<context id="{ref}"><entity><identifier scheme="http://www.sec.gov/CIK">'
            f'{entity}</identifier>{segment}</entity>{scenario}<period>{period}</period></context>')


def fact(ref="q", value="125000000", concept="ProfitLoss", unit="dollars", extra=""):
    return (f'<g:{concept} contextRef="{ref}" unitRef="{unit}" decimals="-6" {extra}>'
            f'{value}</g:{concept}>')


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.manifest = self.directory / "filings.json"
        self.filing = dict(SAMPLE, xml="report.xml", html="report.htm")
        self.manifest.write_text(json.dumps([self.filing]))
        (self.directory / "report.htm").write_text("<table><tr><td>Report</td></tr></table>")

    def write_xml(self, facts, more_contexts=""):
        xml = (f'<xbrl {NS}>' + context("q", Q) + context("i", AS_OF) + more_contexts
               + '<unit id="dollars"><measure>money:USD</measure></unit>'
               + '<unit id="eur"><measure>money:EUR</measure></unit>'
               + '<unit id="per-share"><divide><unitNumerator><measure>money:USD</measure>'
                 '</unitNumerator><unitDenominator><measure>shares</measure>'
                 '</unitDenominator></divide></unit>'
               + '<d:DocumentPeriodEndDate contextRef="q">2026-09-30</d:DocumentPeriodEndDate>'
               + facts + '</xbrl>')
        (self.directory / "report.xml").write_text(xml, encoding="utf-8")

    def test_selects_exact_entity_scope_period_and_unit(self):
        others = (context("ytd", Q.replace("07-01", "01-01"))
                  + context("seg", Q, segment="<segment><member/></segment>")
                  + context("sc", Q, scenario="<scenario><member/></scenario>")
                  + context("other", Q, entity="0000123456")
                  + context("prior", AS_OF.replace("2026", "2025")))
        noise = "".join(fact(ref, "999") for ref in ("ytd", "seg", "sc", "other", "i"))
        cash = "CashAndCashEquivalentsAtCarryingValue"
        self.write_xml(noise + fact() + fact(value="777", unit="eur")
                       + fact(value="888", unit="per-share")
                       + fact(value="20", concept="NetIncomeLoss")
                       + fact("i", "500000000", "Assets")
                       + fact("i", "400000000", "Liabilities")
                       + fact("i", "90000000", "StockholdersEquity")
                       + fact("i", "100000000", EQUITY_WITH_NCI)
                       + fact("q", "2.80", "EarningsPerShareDiluted", "per-share")
                       + fact("q", "99", "EarningsPerShareDiluted", "dollars")
                       + fact("i", "88", "EarningsPerShareDiluted", "per-share")
                       + fact("i", "0", cash) + fact("prior", "22", cash)
                       + fact(value="-11.25", concept="RevenuesNetOfInterestExpense"), others)
        output, count, skips = generate(self.manifest, "test")
        self.assertEqual((count, skips), (8, []))
        original = output.read_bytes()
        income, balance, revenue, parent_income, assets, liabilities, equity, eps = map(json.loads, original.splitlines())
        self.assertEqual((eps["expected_value"], eps["unit"], eps["context_id"]), ("2.8", "USD/shares", "q"))
        self.assertEqual(liabilities["expected_value"], "400000000")
        self.assertEqual((equity["xbrl_concept"], equity["expected_value"]),
                         ("us-gaap:StockholdersEquity", "90000000"))
        self.assertEqual(parent_income["expected_value"], "20")
        self.assertEqual(assets["expected_value"], "500000000")
        self.assertEqual(revenue["question"], "What were Morgan Stanley’s consolidated net revenues "
                         "for the three months ended September 30, 2026?")
        self.assertEqual(assets["question"], "What were Morgan Stanley’s consolidated total assets "
                         "as of September 30, 2026?")
        self.assertEqual((income["expected_value"], income["unit"]), ("125000000", "USD"))
        self.assertEqual((income["start_date"], income["end_date"]), ("2026-07-01", "2026-09-30"))
        self.assertNotIn("as_of_date", income)
        self.assertEqual((balance["expected_value"], balance["as_of_date"]), ("0", "2026-09-30"))
        self.assertNotIn("start_date", balance)
        self.assertEqual(revenue["expected_value"], "-11.25")
        self.assertIn("Morgan Stanley", income["question"])
        generate(self.manifest, "test")
        self.assertEqual(output.read_bytes(), original)
        predictions = list(run_questions(original.splitlines(), lambda **kwargs: kwargs))
        self.assertEqual(predictions[0], (income["question_id"], {
            "question": income["question"], "filing_id": income["filing_id"]}))

    def test_per_share_unit_requires_one_us_dollar_measure_over_one_xbrl_shares_measure(self):
        for numerator, denominator, valid in [
                ("money:USD", "x:shares", True), ("money:EUR", "x:shares", False),
                ("x:shares", "money:USD", False), ("money:USD", "money:shares", False),
                ("money:USD", "x:pure", False), ("money:USD", "x:shares</measure><measure>x:shares", False)]:
            with self.subTest(numerator=numerator, denominator=denominator):
                unit = etree.fromstring(f'<unit {NS} xmlns:x="http://www.xbrl.org/2003/instance"><divide>'
                                        f'<unitNumerator><measure>{numerator}</measure></unitNumerator>'
                                        f'<unitDenominator><measure>{denominator}</measure></unitDenominator>'
                                        '</divide></unit>')
                self.assertEqual(is_usd(unit, "USD/shares"), valid)
                self.assertFalse(is_usd(unit))

    def test_skips_parent_equity_when_only_equity_including_noncontrolling_interests_exists(self):
        self.write_xml(fact("i", "100000000", EQUITY_WITH_NCI))
        rows, skips = filing_answers(self.filing, self.directory)
        self.assertEqual(rows, [])
        self.assertTrue(any("total-equity" in reason and "no non-nil" in reason for reason in skips))

    def test_repeated_facts_and_equivalent_contexts(self):
        self.write_xml(fact("other-q", "125000000.00") + fact() * 2, context("other-q", Q))
        output, count, _ = generate(self.manifest, "test")
        self.assertEqual(count, 1)
        row = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(row["expected_value"], "125000000")
        self.assertEqual(row["context_ids"], ["other-q", "q"])
        self.assertIn(row["context_id"], row["context_ids"])

    def test_skips_ambiguous_nil_and_broken_references(self):
        self.write_xml(fact() + fact("other-q", "150000000")
                       + fact("i", "", "CashAndCashEquivalentsAtCarryingValue", extra='xsi:nil="true"')
                       + fact(concept="RevenuesNetOfInterestExpense", unit="bad")
                       + fact("missing", concept="RevenuesNetOfInterestExpense"), context("other-q", Q))
        output, count, skips = generate(self.manifest, "test")
        self.assertEqual((count, output.read_bytes()), (0, b""))
        self.assertIn("125000000 (q)", skips[0])
        self.assertIn("150000000 (other-q)", skips[0])
        self.assertIn("no non-nil", skips[1])
        self.assertIn("unresolved unitRef 'bad'", skips[2])
        self.assertIn("unresolved contextRef 'missing'", skips[2])

    def test_invalid_filing_preserves_previous_key(self):
        self.write_xml(fact())
        output, _, _ = generate(self.manifest, "test")
        original = output.read_bytes()
        for field, value, reason in (("quarter_end", "2026-09-29", "DocumentPeriodEndDate"),
                                     ("filing_date", "2026-10-30", "November"),
                                     ("quarter_start", "2026-01-01", "fiscal quarter"),
                                     ("html", "absent.htm", "missing html"),
                                     ("xml", "absent.xml", "missing xml")):
            with self.subTest(field=field):
                self.manifest.write_text(json.dumps([dict(self.filing, **{field: value})]))
                with self.assertRaisesRegex(ValueError, f"ms-20260930.*{reason}"):
                    generate(self.manifest, "test")
                self.assertEqual(output.read_bytes(), original)

    def test_rejects_sec_viewer_saved_as_filing(self):
        self.write_xml(fact())
        (self.directory / "report.htm").write_text("<html><title>XBRL Viewer</title></html>")
        with self.assertRaisesRegex(ValueError, "ms-20260930.*no report tables"):
            generate(self.manifest, "test")

    def test_first_quarter_does_not_repeat_year_to_date_question(self):
        periods = reporting_periods({"fiscal_year_start": "2025-11-02"},
                                    date(2025, 11, 2), date(2026, 1, 31))
        self.assertEqual(len(periods["duration"]), 1)
        self.assertEqual([dates["as_of_date"] for dates, _ in periods["instant"]],
                         ["2026-01-31", "2025-11-01"])


class FilingAcceptanceTests(unittest.TestCase):
    def check_filing(self, filing_id, statement_amounts):
        directory = ROOT / "evaluation"
        filings = json.loads((directory / "filings.json").read_text())
        filing = next(f for f in filings if f["filing_id"] == filing_id)
        rows, skips = filing_answers(filing, directory)
        self.assertEqual(skips, [])
        self.assertEqual(len(rows), 16)
        self.assertEqual(len({r["question_id"] for r in rows}), len(rows))
        self.assertEqual(len({r["question"] for r in rows}), len(rows))
        year = int(filing["quarter_end"][:4])
        expected = {}
        for concept, (current, comparison) in statement_amounts.items():
            if concept in {"Assets", "CashAndCashEquivalentsAtCarryingValue", "Liabilities", "StockholdersEquity"}:
                periods = [(None, f"{year}-09-30"), (None, f"{year - 1}-12-31")]
            else:
                periods = [(f"{year}-07-01", f"{year}-09-30"), (f"{year}-01-01", f"{year}-09-30")]
            for (start, end), amount in zip(periods, (current, comparison)):
                expected[f"us-gaap:{concept}", start, end] = (
                    amount if concept == "EarningsPerShareDiluted" else str(amount * 1_000_000))
        self.assertEqual({(r["xbrl_concept"], r.get("start_date"), r.get("end_date") or r["as_of_date"]):
                          r["expected_value"] for r in rows}, expected)
        return rows

    def test_development_filing_against_visible_statement_amounts(self):
        self.check_filing("ms-20250930", {
            "ProfitLoss": (4655, 12601),
            "CashAndCashEquivalentsAtCarryingValue": (103734, 105386),
            "RevenuesNetOfInterestExpense": (18224, 52755),
            "NetIncomeLoss": (4610, 12464),
            "Assets": (1364806, 1215071),
            "Liabilities": (1253755, 1109643),
            "StockholdersEquity": (109962, 104511),
            "EarningsPerShareDiluted": ("2.8", "7.53"),
        })

    def test_november_filing_against_visible_statement_amounts(self):
        rows = self.check_filing("ms-20260930", {
            "ProfitLoss": (4969, 16260),
            "CashAndCashEquivalentsAtCarryingValue": (138669, 111695),
            "RevenuesNetOfInterestExpense": (20338, 62266),
            "NetIncomeLoss": (4909, 16057),
            "Assets": (1692027, 1420270),
            "Liabilities": (1573707, 1307618),
            "StockholdersEquity": (117109, 111632),
            "EarningsPerShareDiluted": ("3.03", "9.93"),
        })
        self.assertEqual(next(r["context_id"] for r in rows if r["question_id"] ==
                              "ms-20260930-net-income-2026-07-01-2026-09-30"), "c-14")
        self.assertTrue(all(r["used_in_development"] for r in rows))
