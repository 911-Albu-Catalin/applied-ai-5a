"""Baseline without an LLM: metric rules, period matching, row lookup and the decision."""

from contextlib import redirect_stdout
from datetime import date
from decimal import Decimal
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

from rag import baseline
from rag.baseline import (
    ANSWERED,
    CHECK_BY_HAND,
    Period,
    label_period,
    period_matches,
    question_metric,
    simple_parse_evidence,
    simple_question_period,
)
from rag.retrieval import load_chunks

ROOT = Path(__file__).resolve().parents[1]
HAS_LXML = importlib.util.find_spec("lxml") is not None  # evaluation.generate needs it
THREE_MONTHS = Period("duration", 3, date(2026, 9, 30))
NINE_MONTHS = Period("duration", 9, date(2026, 9, 30))
QUARTER_END = Period("instant", None, date(2026, 9, 30))
NET_REVENUES = "What were Acme’s consolidated net revenues for the three months ended September 30, 2026?"


def row(chunk_id, first_line, *lines):
    return {"chunk_id": chunk_id, "type": "table_row", "section": first_line.split(" | ")[0],
            "text": "\n".join((first_line, *lines))}


class MetricRuleTests(unittest.TestCase):
    @unittest.skipUnless(HAS_LXML, "lxml not installed")
    def test_every_generator_metric_has_a_rule_that_recognises_its_question(self):
        from evaluation.generate import METRICS

        for metric in METRICS:
            with self.subTest(metric=metric.key):
                self.assertIn(metric.key, baseline.RULES_BY_KEY)
                question = metric.template.format(
                    company="Acme", metric=metric.label, period="for the three months ended September 30, 2026")
                self.assertEqual(question_metric(question).key, metric.key)

    def test_unknown_metric(self):
        self.assertIsNone(question_metric("How many employees did Acme have as of September 30, 2026?"))


class QuestionPeriodTests(unittest.TestCase):
    def test_question_periods(self):
        cases = {
            "for the three months ended September 30, 2026": THREE_MONTHS,
            "for the nine months ended September 30, 2026": NINE_MONTHS,
            "for the fiscal year to date (January 1, 2026 through September 30, 2026)": NINE_MONTHS,
            "for the quarter ended September 30, 2026": THREE_MONTHS,
            "for the year ended December 31, 2025": Period("duration", 12, date(2025, 12, 31)),
            "as of September 30, 2026": QUARTER_END,
            "as of December 31, 2025": Period("instant", None, date(2025, 12, 31)),
        }
        for phrase, expected in cases.items():
            with self.subTest(phrase=phrase):
                self.assertEqual(simple_question_period(f"What was Acme’s net income {phrase}?"), expected)

    def test_no_explicit_period(self):
        self.assertIsNone(simple_question_period("What was Acme’s net income last quarter?"))


class LabelPeriodTests(unittest.TestCase):
    def test_labels_that_match(self):
        cases = [
            ("Three months ended September 30, 2026", THREE_MONTHS),
            ("Third Quarter 2026", THREE_MONTHS),
            ("Q3 2026", THREE_MONTHS),
            ("Three Months Ended September 2026", THREE_MONTHS),
            ("Nine Months 2026", NINE_MONTHS),
            ("Nine months ended Sep 30, 2026", NINE_MONTHS),
            ("As of September 30, 2026", QUARTER_END),
            ("As of September 2026", QUARTER_END),
            ("As of Sep. 30, 2026", QUARTER_END),
            ("2026 Quarters Third", QUARTER_END),
            ("Q4 2025", Period("instant", None, date(2025, 12, 31))),
        ]
        for label, period in cases:
            with self.subTest(label=label):
                self.assertTrue(period_matches(period, label_period(label)))

    def test_labels_that_do_not_match(self):
        cases = [
            ("Three months ended September 30, 2025", THREE_MONTHS),   # prior year
            ("Nine months ended September 30, 2026", THREE_MONTHS),    # other length
            ("Q2 2026", THREE_MONTHS),                                 # other quarter
            ("Three months ended June 30, 2026", THREE_MONTHS),        # other end month
            ("As of December 31, 2025", QUARTER_END),
            ("Three months ended September 30, 2026", QUARTER_END),    # duration for an instant
            ("2026", QUARTER_END),                                     # a bare year is not an instant
            ("Table dates Sep. 30, 2026 and Dec. 31, 2025", QUARTER_END),
            ("Unlabeled column", THREE_MONTHS),
        ]
        for label, period in cases:
            with self.subTest(label=label):
                self.assertFalse(period_matches(period, label_period(label)))

    def test_month_names_need_a_word_boundary(self):
        self.assertIsNone(label_period("Markets 2026").month)
        self.assertIsNone(label_period("Decrease 2026").month)


class ParseEvidenceTests(unittest.TestCase):
    def parse(self, line, header="Table | Row"):
        return simple_parse_evidence(line, {"text": f"{header}\n{line}"})

    def test_scales_and_signs(self):
        cases = {
            "Three months ended September 30, 2026: $4,969 million": 4_969_000_000,
            "Q3 2026: $2,941,271 million": 2_941_271_000_000,
            "As of September 30, 2026 | (Dollars in thousands): $347,968 thousand": 347_968_000,
            "As of September 30, 2026: $654.0 billion": 654_000_000_000,
            "Nine Months Ended September 2025: -$5,294 million": -5_294_000_000,
            "Nine Months Ended September 2025: $(5,294) million": -5_294_000_000,
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                self.assertEqual(self.parse(line)["value_usd"], expected)

    def test_scale_from_the_header(self):
        parsed = self.parse("Unlabeled column: $163,664", header="Segments (In thousands) | Revenue")
        self.assertEqual(parsed["value_usd"], 163_664_000)
        self.assertEqual(self.parse("Unlabeled column: $163,664")["value_usd"], 163_664)

    def test_not_a_dollar_amount(self):
        for line in ["Reported change: +43%", "Q3 2026: $5.08 per share", "Q3 2026: 100.0",
                     "Q3 2026: —", "Q3 2026: 61,501 thousand shares"]:
            with self.subTest(line=line):
                self.assertIsNone(self.parse(line))

    def test_returns_value_shown_and_period(self):
        parsed = self.parse("Three months ended September 30, 2026 | Total: $4,655 million")
        self.assertEqual(parsed, {"value_usd": 4_655_000_000, "value_shown": "$4,655 million",
                                  "period": "Three months ended September 30, 2026"})


CONSOLIDATED_REVENUES = row(
    "acme-table-012-row-16-b01",
    "Consolidated Statements of Earnings (Unaudited) | Revenues > Total net revenues",
    "Three Months Ended September 2026: $18,679 million",
    "Three Months Ended September 2025: $15,184 million",
    "Nine Months Ended September 2026: $56,244 million",
)
SEGMENT_REVENUES = row(
    "acme-table-207-row-08-b01",
    "Notes to Consolidated Financial Statements (Unaudited) | Segment Results | Global Banking > Total net revenues",
    "Three Months Ended September 2026: $13,458 million",
)
SEGMENT_TABLE_TOTAL = row(
    "acme-table-180-row-05-b01",
    "Segment Information | Selected Financial Information by Business Segment | Net revenues",
    "Three months ended September 30, 2026 | Wealth: $8,234 million",
    "Three months ended September 30, 2026 | Total: $18,679 million",
)
PARAGRAPH = {"chunk_id": "acme-p-0001-01", "type": "paragraph", "section": "MD&A",
             "text": "MD&A\nNet revenues were $18,679 million for the three months ended September 30, 2026."}


class AnswerTests(unittest.TestCase):
    def answer(self, question, chunks):
        return baseline.answer("acme-20260930", question, chunks)

    def test_consolidated_row_beats_segment_rows(self):
        result = self.answer(NET_REVENUES, [SEGMENT_REVENUES, CONSOLIDATED_REVENUES, PARAGRAPH])
        self.assertEqual(result["answer"], {
            "status": ANSWERED,
            "value_usd": 18_679_000_000,
            "value_shown": "$18,679 million",
            "period": "Three Months Ended September 2026",
            "chunk_id": CONSOLIDATED_REVENUES["chunk_id"],
            "evidence": "Three Months Ended September 2026: $18,679 million",
            "reason": None,
        })
        self.assertEqual(result["retriever"], "none")
        self.assertEqual(result["retrieved_chunk_ids"],
                         [CONSOLIDATED_REVENUES["chunk_id"], SEGMENT_REVENUES["chunk_id"]])

    def test_evidence_is_quoted_from_the_cited_chunk(self):
        result = self.answer(NET_REVENUES, [CONSOLIDATED_REVENUES])["answer"]
        self.assertIn(result["evidence"], CONSOLIDATED_REVENUES["text"])

    def test_period_picks_the_line(self):
        question = NET_REVENUES.replace("three months ended", "nine months ended")
        self.assertEqual(self.answer(question, [CONSOLIDATED_REVENUES])["answer"]["value_usd"], 56_244_000_000)

    def test_total_column_of_a_multi_column_row(self):
        result = self.answer(NET_REVENUES, [SEGMENT_TABLE_TOTAL])["answer"]
        self.assertEqual(result["status"], ANSWERED)
        self.assertEqual(result["evidence"], "Three months ended September 30, 2026 | Total: $18,679 million")

    def test_rows_that_disagree_need_checking(self):
        result = self.answer(NET_REVENUES, [SEGMENT_REVENUES, SEGMENT_TABLE_TOTAL])
        self.assertEqual(result["answer"]["status"], CHECK_BY_HAND)
        self.assertIn("disagree", result["answer"]["reason"])
        self.assertIn("$13,458 million", result["answer"]["reason"])
        self.assertIsNone(result["answer"]["value_usd"])
        self.assertEqual(len(result["retrieved_chunk_ids"]), 2)

    def test_no_row_for_the_metric(self):
        result = self.answer(NET_REVENUES, [PARAGRAPH])
        self.assertEqual(result["answer"]["status"], CHECK_BY_HAND)
        self.assertEqual(result["retrieved_chunk_ids"], [])

    def test_no_value_for_the_period(self):
        question = NET_REVENUES.replace("September 30, 2026", "June 30, 2026")
        result = self.answer(question, [CONSOLIDATED_REVENUES])
        self.assertEqual(result["answer"]["status"], CHECK_BY_HAND)
        self.assertIn("period", result["answer"]["reason"])
        self.assertEqual(result["retrieved_chunk_ids"], [CONSOLIDATED_REVENUES["chunk_id"]])

    def test_question_without_period_or_metric(self):
        self.assertIn("period", self.answer("What were Acme’s net revenues?", [CONSOLIDATED_REVENUES])
                      ["answer"]["reason"])
        self.assertIn("metric", self.answer("How many branches did Acme have as of September 30, 2026?",
                                            [CONSOLIDATED_REVENUES])["answer"]["reason"])

    def test_liabilities_and_parent_equity_select_their_own_totals(self):
        labels = ["Total liabilities", "Total Acme shareholders’ equity", "Total equity",
                  "Total liabilities and shareholders’ equity", "Total Subsidiary shareholders’ equity"]
        chunks = [row(label, f"Consolidated Balance Sheet | {label}", f"As of September 30, 2026: ${i} million")
                  for i, label in enumerate(labels, 1)]
        for metric, label in [("consolidated total liabilities", labels[0]),
                              ("stockholders’ equity attributable to the parent company", labels[1])]:
            with self.subTest(metric=metric):
                question = f"How much {metric} did Acme report as of September 30, 2026?"
                result = self.answer(question, chunks)
                self.assertEqual(result["answer"]["chunk_id"], label)
                self.assertEqual(result["retrieved_chunk_ids"], [label])
                self.assertEqual(self.answer(question, chunks[2:])["answer"]["status"], CHECK_BY_HAND)

    def test_parent_net_income_prefers_the_attributable_row(self):
        question = ("What was Acme’s net income attributable to the parent company "
                    "for the three months ended September 30, 2026?")
        chunks = [
            row("acme-is-net", "Consolidated Income Statement (Unaudited) | Net income",
                "Three months ended September 30, 2026: $4,969 million"),
            row("acme-is-nci", "Consolidated Income Statement (Unaudited) | Net income applicable to noncontrolling interests",
                "Three months ended September 30, 2026: $60 million"),
            row("acme-is-common", "Consolidated Income Statement (Unaudited) | Net income applicable to Acme common shareholders",
                "Three months ended September 30, 2026: $4,700 million"),
            row("acme-is-parent", "Consolidated Income Statement (Unaudited) | Net income applicable to Acme(1)",
                "Three months ended September 30, 2026: $4,909 million"),
        ]
        result = self.answer(question, chunks)["answer"]
        self.assertEqual((result["status"], result["chunk_id"]), (ANSWERED, "acme-is-parent"))

    def test_a_specific_label_without_the_period_does_not_fall_back_to_a_general_one(self):
        question = ("What was Acme’s net income attributable to the parent company "
                    "for the three months ended September 30, 2026?")
        chunks = [
            row("acme-is-net", "Consolidated Income Statement | Net income",
                "Three months ended September 30, 2026: $4,969 million"),
            row("acme-is-parent", "Consolidated Income Statement | Net income applicable to Acme",
                "Nine months ended September 30, 2026: $16,057 million"),
        ]
        self.assertEqual(self.answer(question, chunks)["answer"]["status"], CHECK_BY_HAND)

    def test_top_five_candidate_rows(self):
        chunks = [row(f"acme-seg-{i}", f"Segment {i} | Net revenues",
                      f"Three months ended September 30, 2026: ${i},000 million") for i in range(1, 9)]
        self.assertEqual(len(self.answer(NET_REVENUES, chunks)["retrieved_chunk_ids"]), 5)


class CommandLineTests(unittest.TestCase):
    def test_prints_the_result_as_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "acme-20260930.jsonl"
            path.write_text("\n".join(json.dumps(c) for c in [CONSOLIDATED_REVENUES, PARAGRAPH]) + "\n",
                            encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                baseline.main(["--filing-id", "acme-20260930", "--question", NET_REVENUES, "--chunks-dir", tmp])
        result = json.loads(out.getvalue())
        self.assertEqual(result["retriever"], "none")
        self.assertEqual(result["answer"]["value_usd"], 18_679_000_000)


class DevFilingTests(unittest.TestCase):
    """Regression check on the development filing (MS Q3 2025), the split the rules were written on."""

    def test_dev_answer_key(self):
        records = [json.loads(line) for line in
                   (ROOT / "evaluation" / "answer_keys" / "dev.jsonl").read_text(encoding="utf-8").splitlines()]
        for record in records:
            chunks = load_chunks(ROOT / "data" / "chunks" / f"{record['filing_id']}.jsonl")
            result = baseline.answer(record["filing_id"], record["question"], chunks)["answer"]
            with self.subTest(question_id=record["question_id"]):
                if not record.get("answerable", True):
                    self.assertEqual(result["status"], CHECK_BY_HAND)
                    continue
                self.assertEqual(result["status"], ANSWERED, result["reason"])
                if record["unit"] == "USD/shares":
                    self.assertIsNone(result["value_usd"])
                    self.assertEqual(result["unit"], record["unit"])
                    self.assertEqual(Decimal(result["value"]), Decimal(record["expected_value"]))
                else:
                    self.assertEqual(result["value_usd"], int(record["expected_value"]))


if __name__ == "__main__":
    unittest.main()
