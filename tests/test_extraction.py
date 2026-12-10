"""Extraction validation with a fake LLM, so no model server is needed."""

import json
import unittest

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


def fake_llm(reply):
    """An LLM that always returns `reply` and remembers the messages it was sent."""
    def llm(messages):
        llm.messages = messages
        return reply if isinstance(reply, str) else json.dumps(reply)
    return llm


def run(reply, chunks=(QUARTERLY, NINE_MONTH)):
    return extract("MORGAN STANLEY", QUESTION, list(chunks), llm=fake_llm(reply))


class ExtractionTests(unittest.TestCase):
    def test_valid_answer_passes(self):
        self.assertEqual(run(GOOD), {k: v for k, v in GOOD.items() if k != "reason"})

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

    def test_value_must_appear_in_evidence(self):
        out = run({**GOOD, "value": 10.029})
        self.assertIn("does not appear in the evidence", out["reason"])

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
        self.assertEqual(run({**GOOD, "value": "10,029"})["value"], 10029)

    def test_no_chunks(self):
        self.assertEqual(extract("X", QUESTION, [], llm=fake_llm(GOOD))["status"], CHECK_BY_HAND)

    def test_build_messages_shape(self):
        messages = build_messages("MORGAN STANLEY", QUESTION, [QUARTERLY])
        self.assertEqual([m["role"] for m in messages], ["system", "user"])


class PipelineTests(unittest.TestCase):
    def test_pipeline_retrieves_and_extracts(self):
        result = answer_question("ms-20260930", QUESTION, llm=fake_llm(GOOD))
        self.assertEqual(len(result["retrieved_chunk_ids"]), 5)
        self.assertIn(QUARTERLY["chunk_id"], result["retrieved_chunk_ids"])
        self.assertEqual(result["answer"]["value"], 10029)

    def test_pipeline_with_given_chunks(self):
        result = answer_question("ms-20260930", QUESTION, chunk_ids=[NINE_MONTH["chunk_id"]],
                                 llm=fake_llm(GOOD))
        self.assertEqual(result["retrieved_chunk_ids"], [NINE_MONTH["chunk_id"]])
        self.assertEqual(result["answer"]["status"], CHECK_BY_HAND)


if __name__ == "__main__":
    unittest.main()
