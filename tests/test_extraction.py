"""Extraction validation with a fake LLM, so no model server is needed."""

import json
import unittest
from unittest import mock

from rag.extraction import CHECK_BY_HAND, build_messages, extract, parse_json_reply
from rag.pipeline import answer_question

QUESTION = "What were Institutional Securities' net revenues for the three months ended September 30, 2026?"
QUARTERLY = {
    "chunk_id": "ms-20260930-table-029-row-13-b01",
    "text": "Institutional Securities | Income Statement Information | Net revenues\n"
            "Three months ended September 30, 2026: $10,029 million\n"
            "Three months ended September 30, 2025: $8,523 million\nReported change: +18%",
}
NINE_MONTH = {
    "chunk_id": "ms-20260930-table-030-row-14-b01",
    "text": "Institutional Securities | Income Statement Information | Net revenues\n"
            "Nine months ended September 30, 2026: $31,790 million\n"
            "Nine months ended September 30, 2025: $25,149 million\nReported change: +26%",
}
GOOD = {
    "status": "answered",
    "value": 10029,
    "unit": "USD millions",
    "period": "Three months ended September 30, 2026",
    "chunk_id": QUARTERLY["chunk_id"],
    "evidence": "Three months ended September 30, 2026: $10,029 million",
    "reason": None,
}
# What the pipeline returns for GOOD: figure and period are read from the evidence line.
ANSWER = {
    "status": "answered",
    "value_usd": 10_029_000_000,
    "value_shown": "$10,029 million",
    "period": "Three months ended September 30, 2026",
    "chunk_id": QUARTERLY["chunk_id"],
    "evidence": "Three months ended September 30, 2026: $10,029 million",
    "reason": None,
}
NEGATIVE = {
    "chunk_id": "ms-20260930-table-023-row-05-b01",
    "text": "Executive Summary | Reconciliations from U.S. GAAP to Non-GAAP Consolidated Financial Measures | "
            "Adjustment for mark-to-market losses (gains) on DCP\n"
            "Three months ended September 30, 2025: -$248 million",
}
NO_PERIOD_LABEL = {
    "chunk_id": "jpm-20260930-table-009-row-05-b01",
    "text": "FORM 10-Q | Consolidated financial highlights (unaudited) | Selected income statement data > "
            "Total net revenue\nUnlabeled column: $50,172 million\nUnlabeled column: $57,347 million\n"
            "Nine months ended Sep 30,: $157,355 million",
}


def fake_llm(reply):
    """An LLM that always returns `reply` and remembers the messages it was sent."""
    def llm(messages):
        llm.messages = messages
        return reply if isinstance(reply, str) else json.dumps(reply)
    return llm


def run(reply, chunks=(QUARTERLY, NINE_MONTH)):
    return extract("MORGAN STANLEY", QUESTION, list(chunks), llm=fake_llm(reply))


class ExtractionTests(unittest.TestCase):
    def test_diluted_eps_uses_decimal_value_and_checks_metric_unit_and_period(self):
        question = "What were Acme’s diluted earnings per share for the three months ended September 30, 2026?"
        line = "Three months ended September 30, 2026: $2.80 per share"
        chunk = {"type": "table_row", "chunk_id": "eps", "text": "Income statement | Earnings per share > Diluted\n" + line}
        reply = {**GOOD, "value": 2.8, "unit": "USD per share", "chunk_id": "eps", "evidence": line}

        def ask(q=question, c=chunk, **changes):
            return extract("Acme", q, [c], llm=fake_llm({**reply, **changes}))

        result = ask()
        self.assertEqual((result["status"], result["value"], result["unit"], result["value_usd"]),
                         ("answered", "2.80", "USD/shares", None))
        for out in [ask(unit="USD"), ask(value=2.81), ask(q=QUESTION),
                    ask(q="What were diluted EPS for the fiscal year to date (January 1, 2026 through September 30, 2026)?"),
                    ask(c={**chunk, "text": chunk["text"].replace("> Diluted", "> Basic")}),
                    ask(c={**chunk, "text": "Non-GAAP measures | " + chunk["text"]})]:
            self.assertEqual(out["status"], CHECK_BY_HAND)

    def test_valid_answer_passes(self):
        self.assertEqual(run(GOOD), ANSWER)

    def test_check_by_hand_has_the_same_fields(self):
        out = run({**GOOD, "chunk_id": "made-up-id"})
        self.assertEqual(list(out), list(ANSWER))
        self.assertEqual({k for k, v in out.items() if v is not None}, {"status", "reason"})

    def test_model_value_already_in_dollars_passes(self):
        self.assertEqual(run({**GOOD, "value": 10029000000, "unit": "USD"}), ANSWER)

    def test_prompt_has_company_once_and_every_chunk(self):
        llm = fake_llm(GOOD)
        extract("MORGAN STANLEY", QUESTION, [QUARTERLY, NINE_MONTH], llm=llm)
        user = llm.messages[-1]["content"]
        self.assertEqual(user.count("MORGAN STANLEY"), 1)
        for chunk in (QUARTERLY, NINE_MONTH):
            self.assertIn(f"[chunk_id: {chunk['chunk_id']}]\n{chunk['text']}", user)

    def test_model_check_by_hand_is_kept(self):
        out = run({**{k: None for k in GOOD}, "status": "check_by_hand", "reason": "only nine-month"},
                  chunks=[NINE_MONTH])
        self.assertEqual(out["status"], CHECK_BY_HAND)
        self.assertEqual(out["reason"], "only nine-month")

    def test_nine_month_figure_for_quarterly_question_is_rejected(self):
        wrong = {**GOOD, "value": 31790, "chunk_id": NINE_MONTH["chunk_id"],
                 "period": "Nine months ended September 30, 2026",
                 "evidence": "Nine months ended September 30, 2026: $31,790 million"}
        out = run(wrong, chunks=[NINE_MONTH])
        self.assertEqual(out["status"], CHECK_BY_HAND)
        self.assertIn("period mismatch", out["reason"])

    def test_prior_year_figure_is_rejected(self):
        wrong = {**GOOD, "value": 8523, "period": "Three months ended September 30, 2025",
                 "evidence": "Three months ended September 30, 2025: $8,523 million"}
        self.assertEqual(run(wrong)["status"], CHECK_BY_HAND)

    def test_cited_chunk_must_be_retrieved(self):
        out = run({**GOOD, "chunk_id": "made-up-id"})
        self.assertEqual(out["status"], CHECK_BY_HAND)
        self.assertIn("not one of the retrieved chunks", out["reason"])

    def test_evidence_must_be_in_cited_chunk(self):
        out = run({**GOOD, "chunk_id": NINE_MONTH["chunk_id"]})
        self.assertIn("not quoted verbatim", out["reason"])
        out = run({**GOOD, "evidence": "Net revenues were $10,029 million"})
        self.assertIn("not quoted verbatim", out["reason"])

    def test_model_value_must_match_evidence(self):
        out = run({**GOOD, "value": 10.029})
        self.assertEqual(out["status"], CHECK_BY_HAND)
        self.assertEqual(out["reason"], "model value 10.029 USD millions disagrees with evidence $10,029 million")

    def test_model_scale_must_match_evidence(self):
        out = run({**GOOD, "unit": "USD billions"})
        self.assertIn("disagrees with evidence $10,029 million", out["reason"])

    def test_sign_must_match_evidence(self):
        reply = {**GOOD, "value": 248, "chunk_id": NEGATIVE["chunk_id"],
                 "period": "Three months ended September 30, 2025",
                 "evidence": "Three months ended September 30, 2025: -$248 million"}
        question = "What was the DCP adjustment for the three months ended September 30, 2025?"
        out = extract("MORGAN STANLEY", question, [NEGATIVE], llm=fake_llm(reply))
        self.assertIn("disagrees", out["reason"])
        out = extract("MORGAN STANLEY", question, [NEGATIVE], llm=fake_llm({**reply, "value": -248}))
        self.assertEqual(out["value_usd"], -248_000_000)

    def test_unit_must_be_a_dollar_amount(self):
        out = run({**GOOD, "unit": "USD per share"})
        self.assertEqual(out["reason"], "model unit 'USD per share' is not a dollar amount")
        self.assertEqual(run({**GOOD, "unit": "USD/share"})["status"], CHECK_BY_HAND)

    def test_evidence_without_one_dollar_amount(self):
        out = run({**GOOD, "value": 18, "unit": "percent", "evidence": "Reported change: +18%"})
        self.assertEqual(out["reason"], "evidence does not show exactly one dollar amount")

    def test_evidence_without_period_label(self):
        reply = {**GOOD, "value": 50172, "chunk_id": NO_PERIOD_LABEL["chunk_id"],
                 "evidence": "Unlabeled column: $50,172 million"}
        out = run(reply, chunks=[NO_PERIOD_LABEL])
        self.assertEqual(out["reason"], "evidence line has no period label")

    def test_period_and_value_shown_come_from_the_evidence(self):
        # The model's own period text is not copied into the answer.
        out = run({**GOOD, "period": "Q3 2026 (three months ended September 30, 2026)"})
        self.assertEqual(out["period"], "Three months ended September 30, 2026")
        self.assertEqual(out["value_shown"], "$10,029 million")

    def test_missing_fields_and_bad_status(self):
        self.assertIn("missing unit", run({**GOOD, "unit": None})["reason"])
        self.assertIn("invalid status", run({**GOOD, "status": "maybe"})["reason"])

    def test_unparseable_reply(self):
        self.assertIn("could not parse", run("I think it is about 10 billion.")["reason"])

    def test_reply_wrapped_in_think_and_fences(self):
        reply = "<think>quarterly row it is</think>\n```json\n" + json.dumps(GOOD) + "\n```"
        self.assertEqual(run(reply)["status"], "answered")
        self.assertEqual(parse_json_reply("Sure! " + json.dumps(GOOD))["value"], 10029)

    def test_value_given_as_string(self):
        self.assertEqual(run({**GOOD, "value": "10,029"})["value_usd"], 10_029_000_000)

    def test_no_chunks(self):
        self.assertEqual(extract("X", QUESTION, [], llm=fake_llm(GOOD))["status"], CHECK_BY_HAND)

    def test_build_messages_shape(self):
        messages = build_messages("MORGAN STANLEY", QUESTION, [QUARTERLY])
        self.assertEqual([m["role"] for m in messages], ["system", "user"])


class PipelineTests(unittest.TestCase):
    def test_pipeline_retrieves_and_extracts(self):
        result = answer_question("ms-20260930", QUESTION, llm=fake_llm(GOOD))
        self.assertEqual(list(result), ["filing_id", "question", "retriever", "retrieved_chunk_ids", "answer"])
        self.assertEqual(result["retriever"], "bm25")
        self.assertEqual(len(result["retrieved_chunk_ids"]), 5)
        self.assertIn(QUARTERLY["chunk_id"], result["retrieved_chunk_ids"])
        self.assertEqual(result["answer"], ANSWER)

    def test_pipeline_with_given_chunks(self):
        result = answer_question("ms-20260930", QUESTION, chunk_ids=[NINE_MONTH["chunk_id"]],
                                 llm=fake_llm(GOOD))
        self.assertIsNone(result["retriever"])
        self.assertEqual(result["retrieved_chunk_ids"], [NINE_MONTH["chunk_id"]])
        self.assertEqual(result["answer"]["status"], CHECK_BY_HAND)

    def test_retriever_is_passed_to_retrieve(self):
        # A stand-in search, so this runs without sentence-transformers installed.
        for retriever in ("dense", "hybrid", "bm25"):
            with mock.patch("rag.pipeline.retrieve", return_value=[QUARTERLY]) as search:
                result = answer_question("ms-20260930", QUESTION, retriever=retriever, k=3, llm=fake_llm(GOOD))
            self.assertEqual(search.call_args.kwargs["method"], retriever)
            self.assertEqual(search.call_args.args[2], 3)  # k
            self.assertEqual(result["retriever"], retriever)
            self.assertEqual(result["answer"], ANSWER)

    def test_baseline_retriever_is_not_available_yet(self):
        with self.assertRaisesRegex(ValueError, 'retriever "none" .* not available yet'):
            answer_question("ms-20260930", QUESTION, retriever="none", llm=fake_llm(GOOD))

    def test_unknown_retriever_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown retriever 'bm52'"):
            answer_question("ms-20260930", QUESTION, retriever="bm52", llm=fake_llm(GOOD))
        # Also with given chunks, so a typo is never silently ignored.
        with self.assertRaises(ValueError):
            answer_question("ms-20260930", QUESTION, retriever="bm52", chunk_ids=[QUARTERLY["chunk_id"]],
                            llm=fake_llm(GOOD))


if __name__ == "__main__":
    unittest.main()
