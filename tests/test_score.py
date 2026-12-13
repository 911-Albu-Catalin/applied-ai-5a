"""The scorer, with hand-made predictions on real Morgan Stanley chunks (no LLM needed)."""

import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

from evaluation.score import (
    ChunkStore,
    contains_number,
    judge,
    metrics,
    pipeline_for,
    read_results,
    report,
    run,
    score_file,
    shown_forms,
)
from rag.extraction import check_by_hand

FILING = "ms-20260930"
NET_REVENUES_ROW = "ms-20260930-table-017-row-05-b01"  # Three months ended September 30, 2026: $20,338 million
NET_INCOME_ROW = "ms-20260930-table-175-row-30-b01"  # Three months ended September 30, 2026: $4,909 million
OTHER_ROWS = ["ms-20260930-p-0032-01", "ms-20260930-table-176-row-15-b01", "ms-20260930-table-175-row-32-b01",
              "ms-20260930-table-182-row-19-b01"]
EVIDENCE = "Three months ended September 30, 2026: $20,338 million"

STORE = ChunkStore()


def key(expected="20338000000", unseen=True, **extra):
    return {"question_id": "q", "filing_id": FILING, "question": "net revenues?", "expected_value": expected,
            "used_in_development": not unseen, **extra}


def answered(value_usd=20_338_000_000, chunk_id=NET_REVENUES_ROW, evidence=EVIDENCE):
    return {"status": "answered", "value_usd": value_usd, "value_shown": "$20,338 million",
            "period": "Three months ended September 30, 2026", "chunk_id": chunk_id, "evidence": evidence,
            "reason": None}


def prediction(answer, retrieved=(NET_REVENUES_ROW, *OTHER_ROWS), retriever="bm25"):
    return {"filing_id": FILING, "question": "net revenues?", "retriever": retriever,
            "retrieved_chunk_ids": list(retrieved), "answer": answer}


class CorrectnessTests(unittest.TestCase):
    def test_eps_is_scored_in_its_unit_and_citation_reproduces_it(self):
        row = "ms-20260930-table-017-row-07-b01"
        eps_key = key("2.8", unit="USD/shares")
        ans = dict(answered(None, row, "Three months ended September 30, 2025: $2.80 per share"),
                   unit="USD/shares", value="2.80")

        def scored(**changes):
            return judge(eps_key, prediction({**ans, **changes}, [row]), STORE)

        j = scored()
        self.assertEqual((j.correct, j.citation_valid, j.hit), (True, True, True))
        for changes in ({"unit": "USD"}, {"value_usd": 280}, {"value": "bad"}, {"value": "2.80001"}):
            self.assertFalse(scored(**changes).correct)
            self.assertFalse(scored(**changes).citation_valid)
        self.assertFalse(judge(key("2.80"), prediction(ans, [row]), STORE).correct)
        self.assertFalse(contains_number("$12.80 or $2.801", "2.8", allow_trailing_zeros=True))

    def test_right_value_is_correct(self):
        j = judge(key(), prediction(answered()), STORE)
        self.assertEqual((j.answerable, j.answered, j.correct), (True, True, True))

    def test_wrong_value_is_answered_but_not_correct(self):
        j = judge(key(), prediction(answered(value_usd=20_338)), STORE)
        self.assertEqual((j.answered, j.correct), (True, False))

    def test_check_by_hand_on_answerable_question_is_not_correct(self):
        j = judge(key(), prediction(check_by_hand("no matching line")), STORE)
        self.assertEqual((j.answered, j.correct, j.citation_valid), (False, False, None))

    def test_unanswerable_question(self):
        unanswerable = key(expected=None, answerable=False, unanswerable_reason="period not reported")
        self.assertTrue(judge(unanswerable, prediction(check_by_hand("no line")), STORE).correct)
        j = judge(unanswerable, prediction(answered()), STORE)
        self.assertEqual((j.answered, j.correct, j.hit), (True, False, None))

    def test_missing_answerable_field_means_answerable(self):
        self.assertTrue(judge(key(), prediction(answered()), STORE).answerable)

    def test_answerable_question_needs_expected_value(self):
        with self.assertRaises(ValueError):
            judge(key(expected=None), prediction(answered()), STORE)


class CitationTests(unittest.TestCase):
    def test_valid_citation(self):
        self.assertTrue(judge(key(), prediction(answered()), STORE).citation_valid)

    def test_cited_chunk_must_be_retrieved(self):
        retrieved = [NET_INCOME_ROW, *OTHER_ROWS]
        self.assertFalse(judge(key(), prediction(answered(), retrieved=retrieved), STORE).citation_valid)

    def test_evidence_must_be_in_the_cited_chunk(self):
        out = answered(chunk_id=OTHER_ROWS[1])
        retrieved = [NET_REVENUES_ROW, *OTHER_ROWS]
        self.assertFalse(judge(key(), prediction(out, retrieved=retrieved), STORE).citation_valid)

    def test_evidence_must_parse_back_to_value_usd(self):
        # A wrong value with a real quote is an invalid citation as well as a wrong answer.
        j = judge(key(), prediction(answered(value_usd=20_338)), STORE)
        self.assertFalse(j.citation_valid)


class HitTests(unittest.TestCase):
    def test_shown_forms(self):
        self.assertEqual(shown_forms(Decimal("20338000000")), ["20,338", "20,338,000"])
        self.assertEqual(shown_forms(Decimal("347968000")), ["347,968"])
        self.assertEqual(shown_forms(Decimal("-248000000")), ["248", "248,000"])
        self.assertEqual(shown_forms(Decimal("3.03")), [])

    def test_number_must_stand_on_its_own(self):
        self.assertTrue(contains_number("Third Quarter: $5,420", "5,420"))
        self.assertTrue(contains_number("was $5,420, compared", "5,420"))
        self.assertFalse(contains_number("Third Quarter: $15,420", "5,420"))
        self.assertFalse(contains_number("Third Quarter: $5,420.5", "5,420"))
        self.assertFalse(contains_number("Third Quarter: $5,420,000", "5,420"))

    def test_hit_when_a_retrieved_chunk_has_the_value(self):
        self.assertTrue(judge(key(), prediction(check_by_hand("x")), STORE).hit)

    def test_miss_when_no_retrieved_chunk_has_the_value(self):
        j = judge(key(), prediction(check_by_hand("x"), retrieved=[NET_INCOME_ROW, *OTHER_ROWS]), STORE)
        self.assertFalse(j.hit)

    def test_only_the_first_five_chunks_count(self):
        retrieved = [NET_INCOME_ROW, *OTHER_ROWS, NET_REVENUES_ROW]
        self.assertFalse(judge(key(), prediction(check_by_hand("x"), retrieved=retrieved), STORE).hit)

    def test_skipped_for_baseline_without_retrieved_chunks(self):
        j = judge(key(), prediction(check_by_hand("x"), retrieved=[], retriever="none"), STORE)
        self.assertIsNone(j.hit)
        j = judge(key(), prediction(check_by_hand("x"), retriever="none"), STORE)
        self.assertTrue(j.hit)

    def test_skipped_when_value_has_no_printed_form(self):
        self.assertIsNone(judge(key(expected="3.03"), prediction(check_by_hand("x")), STORE).hit)


class MetricTests(unittest.TestCase):
    def test_counts(self):
        judgements = [
            judge(key(), prediction(answered()), STORE),  # correct
            judge(key(), prediction(answered(value_usd=1)), STORE),  # wrong, invalid citation
            judge(key(), prediction(check_by_hand("x"), retrieved=[NET_INCOME_ROW]), STORE),  # miss
            judge(key(expected=None, answerable=False), prediction(check_by_hand("x")), STORE),  # correct
        ]
        self.assertEqual(metrics(judgements), [
            ("Accuracy", 2, 4),
            ("Precision", 1, 2),
            ("Coverage", 2, 4),
            ("Citation validity", 1, 2),
            ("Hit@5", 2, 3),
            ("Hit@20", 2, 3),
        ])

    def test_hit_at_20_reaches_past_the_first_five_chunks(self):
        # the value's row comes after the first five: a miss at 5, a hit at 20 (what the LLM is given)
        retrieved = [NET_INCOME_ROW, *OTHER_ROWS, NET_REVENUES_ROW]
        self.assertGreater(retrieved.index(NET_REVENUES_ROW), 4)
        j = judge(key(), prediction(check_by_hand("x"), retrieved=retrieved), STORE)
        self.assertEqual((j.hit, j.hit_wide), (False, True))

    def test_empty_subset_shows_n_a(self):
        text = report([{"key": key(unseen=False), "prediction": prediction(answered())}], "dev", STORE)
        unseen = text.split("## Not used in development")[1]
        self.assertIn("n = 0 (0 answerable, 0 unanswerable)", unseen)
        self.assertIn("| Accuracy | 0 / 0 | n/a |", unseen)

    def test_report_has_both_tables(self):
        records = [{"key": key(unseen=True), "prediction": prediction(answered())},
                   {"key": key(unseen=False), "prediction": prediction(check_by_hand("x"))}]
        text = report(records, "test-bm25", STORE)
        everything, unseen = text.split("## Not used in development (used_in_development == false)")
        self.assertIn("| Accuracy | 1 / 2 | 50.0% |", everything)
        self.assertIn("| Accuracy | 1 / 1 | 100.0% |", unseen)


class RunTests(unittest.TestCase):
    def test_run_saves_predictions_and_rescore_reads_them(self):
        keys = [key(unseen=True) | {"question_id": "a"},
                key(unseen=False) | {"question_id": "b"},
                key() | {"question_id": "c"}]
        asked = []

        def pipeline(question, filing_id):
            asked.append(filing_id)
            return prediction(answered())

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "test.jsonl").write_text("".join(json.dumps(k) + "\n" for k in keys), encoding="utf-8")
            path = run("test", "bm25", limit=2, pipeline=pipeline, answer_keys_dir=tmp, results_dir=tmp / "out")

            self.assertRegex(path.name, r"^test-bm25-\d{8}-\d{6}\.jsonl$")
            self.assertEqual(asked, [FILING, FILING])  # --limit 2
            records = read_results(path)
            self.assertEqual([r["question_id"] for r in records], ["a", "b"])
            self.assertEqual(records[0]["key"], keys[0])
            self.assertEqual(records[0]["prediction"]["answer"]["value_usd"], 20_338_000_000)

            text = score_file(path, STORE)
            self.assertEqual(path.with_suffix(".md").read_text(encoding="utf-8"), text)
            self.assertIn("| Accuracy | 2 / 2 | 100.0% |", text)
            self.assertEqual(len(asked), 2)  # rescoring did not ask the pipeline again

    def test_voting_report_compares_runs_and_counts_dropped_answers(self):
        wrong = answered(value_usd=20_338)
        cbh = check_by_hand("no matching line")

        def voted(first, second, answer, unseen=True):
            return {"key": key(unseen=unseen), "prediction": {**prediction(answer), "votes": [first, second]}}

        records = [
            voted(answered(), answered(), answered()),  # agree, right
            voted(wrong, answered(), check_by_hand("runs disagree")),  # wrong answer caught
            voted(answered(), cbh, check_by_hand("runs disagree"), unseen=False),  # right answer lost
            voted(cbh, cbh, cbh),
        ]
        text = report(records, "test-bm25-vote", STORE)
        voting = text.split("# Agreement voting")[1]
        self.assertIn("| Precision | 2 / 3 (66.7%) | 2 / 2 (100.0%) | 1 / 1 (100.0%) |", voting)
        self.assertIn("| Coverage | 3 / 4 (75.0%) | 2 / 4 (50.0%) | 1 / 4 (25.0%) |", voting)
        self.assertIn("Voting turned 2 of run 1's 3 answers into check_by_hand: 1 wrong answers caught, "
                      "1 right answers lost.", voting)
        self.assertIn("n = 3", voting.split("## Not used in development")[1])
        self.assertNotIn("Agreement voting", report([records[0] | {"prediction": prediction(answered())}], "x", STORE))

    def test_vote_run_is_named_and_passes_vote_to_the_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "dev.jsonl").write_text(json.dumps(key()) + "\n", encoding="utf-8")
            path = run("dev", "bm25", pipeline=lambda question, filing_id: prediction(answered()),
                       answer_keys_dir=tmp, results_dir=tmp, vote=True)
        self.assertRegex(path.name, r"^dev-bm25-vote-\d{8}-\d{6}\.jsonl$")
        with mock.patch("evaluation.score.ChatModel") as chat_model:
            keywords = pipeline_for("bm25", vote=True, vote_model="other").keywords
        self.assertEqual(chat_model.call_args_list, [mock.call(), mock.call("other")])
        self.assertEqual((keywords["vote"], keywords["retriever"]), (True, "bm25"))

    def test_pipeline_uses_the_chosen_retriever(self):
        for retriever in ("bm25", "dense", "hybrid", "none"):
            self.assertEqual(pipeline_for(retriever).keywords, {"retriever": retriever})

    def test_unknown_retriever_is_refused_before_the_run(self):
        with self.assertRaisesRegex(SystemExit, "unknown retriever"):
            pipeline_for("bm52")


if __name__ == "__main__":
    unittest.main()
