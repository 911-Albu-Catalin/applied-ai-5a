"""Fact sheet: quarter-end date, fiscal-year assumption, questions, rows and Markdown."""

from datetime import date
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

HAS_LXML = importlib.util.find_spec("lxml") is not None  # evaluation.generate needs it
if HAS_LXML:
    from rag import factsheet
    from rag.factsheet import (
        ROW_FIELDS,
        build_questions,
        cover_period_end,
        fact_sheet,
        fact_sheet_markdown,
        fiscal_year_start,
        quarter_start,
    )
    from rag.retrieval import load_chunks

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data" / "chunks"


@unittest.skipUnless(HAS_LXML, "lxml not installed")
class PeriodTests(unittest.TestCase):
    def test_quarter_end_from_every_filing(self):
        for path in sorted(CHUNKS.glob("*.jsonl")):
            with self.subTest(filing=path.stem):
                expected = date(int(path.stem[-8:-4]), int(path.stem[-4:-2]), int(path.stem[-2:]))
                self.assertEqual(cover_period_end(load_chunks(path)), expected)

    def test_certification_wording_when_the_cover_date_is_missing(self):
        chunks = [{"text": "For the quarterly period ended"},
                  {"text": "I have reviewed this quarterly report on Form 10-Q for the quarter ended June 30, 2026"}]
        self.assertEqual(cover_period_end(chunks), date(2026, 6, 30))

    def test_period_end_from_the_chunk_metadata(self):
        chunks = [{"text": "FORM 10-Q", "filing_metadata": {"period_end": "September\xa030, 2026"}}]
        self.assertEqual(cover_period_end(chunks), date(2026, 9, 30))

    def test_latest_quarter_ended_when_the_cover_line_is_lost(self):
        chunks = [{"text": "Three months ended September 30, 2025 | 1,200"},
                  {"text": "during the quarter ended September 30, 2026 that have materially affected"},
                  {"text": "for the three months ended June 30, 2026"}]
        self.assertEqual(cover_period_end(chunks), date(2026, 9, 30))

    def test_no_quarter_end(self):
        with self.assertRaises(ValueError):
            cover_period_end([{"text": "Annual report for the year ended December 31, 2025"}])

    def test_quarter_start(self):
        self.assertEqual(quarter_start(date(2026, 9, 30)), date(2026, 7, 1))
        self.assertEqual(quarter_start(date(2026, 3, 31)), date(2026, 1, 1))
        self.assertEqual(quarter_start(date(2026, 1, 31)), date(2025, 11, 1))

    def test_fiscal_year_start_from_the_manifest(self):
        self.assertEqual(fiscal_year_start("ms-20260930", date(2026, 9, 30)), (date(2026, 1, 1), None))

    def test_fiscal_year_start_assumed_for_an_unknown_filing(self):
        start, note = fiscal_year_start("upload-20260630", date(2026, 6, 30))
        self.assertEqual(start, date(2026, 1, 1))
        self.assertIn("Assumed", note)


@unittest.skipUnless(HAS_LXML, "lxml not installed")
class QuestionTests(unittest.TestCase):
    def test_questions_match_the_answer_key_wording(self):
        questions = {q["question"] for q in build_questions("Morgan Stanley", date(2026, 9, 30), date(2026, 1, 1))}
        with (ROOT / "evaluation" / "answer_keys" / "test.jsonl").open(encoding="utf-8") as f:
            key = [json.loads(line) for line in f]
        key_questions = {r["question"] for r in key
                         if r["filing_id"] == "ms-20260930" and r.get("answerable", True)
                         and "-unanswerable-" not in r["question_id"]}
        self.assertTrue(questions)
        self.assertLessEqual(questions, key_questions)

    def test_only_the_current_period(self):
        questions = build_questions("Acme", date(2026, 9, 30), date(2026, 1, 1))
        self.assertEqual(sorted({q["period"] for q in questions}), [
            "as of September 30, 2026",
            "fiscal year to date (January 1, 2026 through September 30, 2026)",
            "three months ended September 30, 2026",
        ])
        self.assertFalse(any("2025" in q["question"] for q in questions))

    def test_first_quarter_has_no_separate_year_to_date(self):
        questions = build_questions("Acme", date(2026, 3, 31), date(2026, 1, 1))
        self.assertFalse(any("year to date" in q["period"] for q in questions))
        self.assertEqual({q["period"] for q in questions},
                         {"three months ended March 31, 2026", "as of March 31, 2026"})


@unittest.skipUnless(HAS_LXML, "lxml not installed")
class FactSheetTests(unittest.TestCase):
    def test_baseline_sheet_for_a_real_filing(self):
        sheet = fact_sheet("ms-20260930", retriever="none")
        self.assertEqual((sheet["company"], sheet["period_end"], sheet["retriever"]),
                         ("Morgan Stanley", "2026-09-30", "none"))
        self.assertEqual(sheet["assumptions"], [])
        self.assertTrue(sheet["rows"])
        for row in sheet["rows"]:
            self.assertEqual(tuple(row), ROW_FIELDS)
        net_income = sheet["rows"][0]
        eps = [r for r in sheet["rows"] if r["metric"] == "diluted earnings per share"]
        self.assertEqual([(r["value"], r["unit"], r["value_usd"]) for r in eps],
                         [("3.03", "USD/shares", None), ("9.93", "USD/shares", None)])
        self.assertEqual((net_income["metric"], net_income["period"], net_income["status"]),
                         ("consolidated net income", "three months ended September 30, 2026", "answered"))

    def test_rows_keep_question_order_and_a_failed_call_becomes_check_by_hand(self):
        def fake_answer(filing_id, question, retriever, chunks_dir, llm):
            if "as of September 30, 2026" in question:  # fails in the pool and on the retry
                raise OSError("model server timed out")
            return {"answer": {"status": "answered", "value_usd": 1, "value_shown": "$1",
                               "period": "x", "chunk_id": "c1", "evidence": "x: $1", "reason": None}}

        with mock.patch.object(factsheet, "answer_question", side_effect=fake_answer) as patched:
            sheet = fact_sheet("ms-20260930", retriever="bm25", llm=lambda messages: "")
        self.assertEqual({c.kwargs["retriever"] for c in patched.call_args_list}, {"bm25"})
        questions = build_questions("Morgan Stanley", date(2026, 9, 30), date(2026, 1, 1))
        self.assertEqual([(r["metric"], r["period"]) for r in sheet["rows"]],
                         [(q["metric"], q["period"]) for q in questions])
        failed = [r for r in sheet["rows"] if r["status"] != "answered"]
        self.assertTrue(failed)
        for row in failed:
            self.assertEqual(row["period"], "as of September 30, 2026")
            self.assertIn("model server timed out", row["reason"])
            self.assertIsNone(row["value_usd"])

    def test_a_call_that_fails_in_the_pool_is_retried_alone(self):
        calls = []

        def fake_answer(filing_id, question, retriever, chunks_dir, llm):
            calls.append(question)
            if calls.count(question) == 1 and "as of" in question:
                raise OSError("HTTP Error 400: Bad Request")
            return {"answer": {"status": "answered", "value_usd": 1, "value_shown": "$1",
                               "period": "x", "chunk_id": "c1", "evidence": "x: $1", "reason": None}}

        with mock.patch.object(factsheet, "answer_question", side_effect=fake_answer):
            sheet = fact_sheet("ms-20260930", retriever="bm25", llm=lambda messages: "")
        self.assertEqual({r["status"] for r in sheet["rows"]}, {"answered"})
        self.assertGreater(len(calls), len(sheet["rows"]))

    def test_uploaded_filing_uses_the_chunk_company_and_notes_the_assumption(self):
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(CHUNKS / "ms-20260930.jsonl", Path(tmp) / "upload.jsonl")
            sheet = fact_sheet("upload", retriever="none", chunks_dir=tmp)
        self.assertNotEqual(sheet["company"], "")
        self.assertEqual(sheet["fiscal_year_start"], "2026-01-01")
        self.assertEqual(len(sheet["assumptions"]), 1)

    def test_unknown_retriever(self):
        with self.assertRaises(ValueError):
            fact_sheet("ms-20260930", retriever="tfidf")


@unittest.skipUnless(HAS_LXML, "lxml not installed")
class MarkdownTests(unittest.TestCase):
    NET_INCOME_Q = "What was Acme’s consolidated net income for the three months ended September 30, 2026?"
    CASH_Q = "How much cash and cash equivalents did Acme report as of September 30, 2026?"
    SHEET = {
        "filing_id": "acme-20260930", "company": "Acme", "period_end": "2026-09-30", "retriever": "bm25",
        "assumptions": ["Assumed the fiscal year starts on January 1, 2026."],
        "rows": [
            {"question": NET_INCOME_Q, "metric": "consolidated net income",
             "period": "three months ended September 30, 2026",
             "status": "answered", "value_shown": "$5 million", "value_usd": 5_000_000,
             "evidence": "Three months ended September 30, 2026:\n$5", "chunk_id": "acme-1", "reason": None},
            {"question": CASH_Q, "metric": "cash and cash equivalents", "period": "as of September 30, 2026",
             "status": "check_by_hand", "value_shown": None, "value_usd": None,
             "evidence": None, "chunk_id": None, "reason": "no table row labelled like 'cash'"},
        ],
    }

    def test_questions_and_answers(self):
        text = fact_sheet_markdown(self.SHEET)
        self.assertNotIn("| --- |", text)
        self.assertIn("Assumed the fiscal year starts", text)
        answers, needs = text.split("## Needs checking", 1)
        self.assertIn("## Answers (1 of 2)", answers)
        self.assertIn(f"**Q: {self.NET_INCOME_Q}**\n\nA: $5 million", answers)
        self.assertIn("> Three months ended September 30, 2026: $5", answers)  # newline folded
        self.assertIn("Source: `acme-1`", answers)
        self.assertIn(f"**Q: {self.CASH_Q}**\n\nA: Not answered. no table row labelled like 'cash'", needs)
        self.assertNotIn(self.NET_INCOME_Q, needs)

    def test_nothing_to_check(self):
        sheet = dict(self.SHEET, rows=self.SHEET["rows"][:1])
        self.assertIn("Nothing", fact_sheet_markdown(sheet).split("## Needs checking", 1)[1])

    def test_nothing_answered(self):
        sheet = dict(self.SHEET, rows=self.SHEET["rows"][1:])
        answers = fact_sheet_markdown(sheet).split("## Needs checking", 1)[0]
        self.assertIn("None of the questions", answers)


if __name__ == "__main__":
    unittest.main()
