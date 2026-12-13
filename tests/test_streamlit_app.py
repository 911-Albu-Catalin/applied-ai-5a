import json
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from app.streamlit_app import save_upload
from rag import pipeline
from rag.factsheet import fact_sheet_markdown


APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def upload(name, html):
    file = BytesIO(html.encode())
    file.name = name
    return file


class FilingExplorerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)

    def test_upload_name_content_and_reuse(self):
        first = upload(r"..\reports\quarter one.HTM", "<p>Sales were 42.</p>")
        second = upload("quarter one.htm", "<p>Sales were 17.</p>")
        path = save_upload(first, self.folder)
        self.assertEqual(path.name, "quarter-one.jsonl")
        with patch("app.streamlit_app.write_filing") as chunker:
            self.assertEqual(save_upload(first, self.folder), path)
            chunker.assert_not_called()
        other = save_upload(second, self.folder)
        self.assertNotEqual(path.parent, other.parent)
        self.assertIn("Sales were 42.", path.read_text(encoding="utf-8"))
        self.assertIn("Sales were 17.", other.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "No visible evidence"):
            save_upload(upload("quarter one.htm", "<html></html>"), self.folder)

    def test_hosted_secrets_reach_first_chat_request(self):
        question = "What were net revenues on the consolidated income statement for the three months ended September 30, 2026?"
        evidence = "Three months ended September 30, 2026: $20,338 million"
        reply = {"candidates": [evidence], "chunk_id": "ms-20260930-table-175-row-15-b01",
                 "evidence": evidence, "value": 20338, "unit": "USD millions",
                 "period": "Three months ended September 30, 2026", "status": "answered", "reason": None}
        settings = {"LLM_API_KEY": "test-key", "LLM_BASE_URL": "https://example.invalid/v1",
                    "LLM_MODEL": "test-model"}
        with patch.dict(os.environ, dict.fromkeys(settings, "stale")), \
                patch("rag.extraction.ChatModel.post", autospec=True) as post:
            post.return_value = {"choices": [{"message": {"content": json.dumps(reply)}}]}
            app = AppTest.from_file(str(APP), default_timeout=30)
            app.secrets.update(settings)
            app.run()
            app.selectbox[0].select(pipeline.CHUNKS_DIR / "ms-20260930.jsonl").run()
            post.assert_not_called()
            app.chat_input[0].set_value(question).run()
            self.assertFalse(app.exception)
            post.assert_called_once()
            client, route, payload = post.call_args.args
            self.assertEqual((client.api_key, client.base_url), ("test-key", "https://example.invalid/v1"))
            self.assertEqual((route, payload["model"]), ("/chat/completions", "test-model"))
            self.assertEqual(app.metric[0].value, "$20,338 million")
            self.assertEqual(app.code[0].value, reply["chunk_id"])

    def test_sec_import_selects_filing_and_reuses_session_copy(self):
        address = "https://www.sec.gov/Archives/edgar/data/123/456/sample.html"
        with patch.object(pipeline, "CHUNKS_DIR", self.folder), patch("scripts.download_filings.SecClient") as client:
            get = client.return_value.get
            get.side_effect = [b"<html><body><p>Revenue was 123.</p></body></html>",
                               HTTPError(address, 429, "Too many requests", {}, None)]
            app = AppTest.from_file(str(APP), default_timeout=20)
            app.secrets["SEC_USER_AGENT"] = "Example Analyst analyst@example.org"
            app.run()
            app.sidebar.text_input[0].input(address)
            app.sidebar.button[0].click().run()
            self.assertFalse(app.exception)
            path = app.selectbox[0].value
            self.assertEqual(path.stem, "sample")
            self.assertIn("Revenue was 123.", path.read_text(encoding="utf-8"))
            app.sidebar.button[0].click().run()
            client.assert_called_once_with("Example Analyst analyst@example.org", follow_redirects=False)
            get.assert_called_once_with(address)
            app.sidebar.text_input[0].input(address.replace("sample", "other"))
            app.sidebar.button[0].click().run()
            self.assertIn("429", app.error[0].value)
            self.assertEqual(app.selectbox[0].value, path)

    def test_chat_and_sheet_survive_reruns(self):
        evidence = "Three months ended September 30, 2026: $42 million"
        chunk = {"chunk_id": "sample-p1", "type": "table_row", "text": f"Sales\n{evidence}",
                 "filing_metadata": {"company_name": "Example Co"}}
        cover = {"chunk_id": "cover", "text": "For the quarterly period ended September 30, 2026."}
        path = self.folder / "sample.jsonl"
        path.write_text(json.dumps(cover) + "\n" + json.dumps(chunk), encoding="utf-8")
        other = self.folder / "z-other.jsonl"
        other.write_text(json.dumps(chunk), encoding="utf-8")
        answer = {"status": "answered", "candidates": [evidence], "reason": None, "value": 42, "unit": "USD millions",
                  "period": "2026", "chunk_id": "sample-p1", "evidence": evidence}
        missing = {"status": "check_by_hand", "reason": "Missing quarter", "candidates": [],
                   "value": None, "unit": None, "period": None, "chunk_id": None, "evidence": None}
        with patch.object(pipeline, "CHUNKS_DIR", self.folder), patch("rag.extraction.ChatModel") as model:
            model.return_value.side_effect = [
                json.dumps(answer), json.dumps(missing),
                ConnectionRefusedError("Model offline"),
            ]
            app = AppTest.from_file(str(APP), default_timeout=20).run()
            self.assertEqual(app.selectbox[1].value, "hybrid")  # the app's default retriever
            # bm25 keeps this test independent of the embedding model that hybrid loads.
            app.selectbox[1].select("bm25").run()
            app.chat_input[0].set_value("What were sales?").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, "$42 million")
            self.assertIn(evidence, [item.value for item in app.text])
            self.assertEqual(app.code[0].value, "sample-p1")
            app.chat_input[0].set_value("Which quarter?").run()
            self.assertEqual(app.warning[0].value, "Missing quarter")
            app.chat_input[0].set_value("Try again").run()
            self.assertIn("Model offline", app.error[0].value)
            model.return_value.side_effect = lambda _: json.dumps({**missing, "reason": "Missing figure"})
            app.button[0].click().run()
            sheet, markdown = app.session_state["fact_sheets"][(path, "bm25")]
            self.assertEqual(sheet["company"], "Example Co")
            self.assertIn("Missing figure", markdown)
            self.assertIn(markdown.strip(), [item.value for item in app.markdown])
            self.assertEqual(len(app.get("download_button")), 1)
            app.selectbox[0].select(other).run()
            self.assertFalse(app.chat_message)
            self.assertNotIn(markdown.strip(), [item.value for item in app.markdown])
            app.selectbox[0].select(path).run()
            self.assertEqual(len(app.chat_message), 6)
            self.assertIn(markdown.strip(), [item.value for item in app.markdown])
            self.assertEqual(model.return_value.call_count, 3 + len(sheet["rows"]))
            model.assert_called_once()

    def test_agreement_voting_toggle_runs_twice_and_drops_disagreements(self):
        evidence = "Three months ended September 30, 2026: $42 million"
        chunk = {"chunk_id": "sample-p1", "type": "table_row", "text": f"Sales\n{evidence}",
                 "filing_metadata": {"company_name": "Example Co"}}
        (self.folder / "sample.jsonl").write_text(json.dumps(chunk), encoding="utf-8")
        answer = {"status": "answered", "candidates": [evidence], "reason": None, "value": 42, "unit": "USD millions",
                  "period": "2026", "chunk_id": "sample-p1", "evidence": evidence}
        missing = {"status": "check_by_hand", "reason": "Missing quarter", "candidates": [],
                   "value": None, "unit": None, "period": None, "chunk_id": None, "evidence": None}
        with patch.object(pipeline, "CHUNKS_DIR", self.folder), patch("rag.extraction.ChatModel") as model:
            model.return_value.side_effect = [json.dumps(answer), json.dumps(answer),
                                              json.dumps(answer), json.dumps(missing)]
            app = AppTest.from_file(str(APP), default_timeout=20).run()
            app.selectbox[1].select("bm25").run()
            self.assertFalse(app.toggle[0].value)
            app.toggle[0].set_value(True).run()
            app.chat_input[0].set_value("What were sales?").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, "$42 million")
            self.assertIn("bm25 · agreement voting", [item.value for item in app.caption])
            texts = [item.value for item in app.text]
            self.assertIn("Run 1: $42 million from sample-p1", texts)
            self.assertIn("Run 2 (chunks reversed): $42 million from sample-p1", texts)
            app.chat_input[0].set_value("And again?").run()
            self.assertIn("Runs disagree: second run returned check_by_hand", app.warning[0].value)
            self.assertEqual(model.return_value.call_count, 4)
            app.selectbox[1].select("none").run()
            self.assertTrue(app.toggle[0].disabled)

    def test_baseline_fact_sheet_displays_and_exports_real_filing(self):
        path = pipeline.CHUNKS_DIR / "ms-20260930.jsonl"
        with patch("rag.extraction.ChatModel") as model:
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            app.selectbox[0].select(path).run()
            app.selectbox[1].select("none").run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            sheet, markdown = app.session_state["fact_sheets"][(path, "none")]
            self.assertEqual(sheet["period_end"], "2026-09-30")
            answered = next(row for row in sheet["rows"] if row["status"] == "answered")
            self.assertIn(markdown.strip(), [item.value for item in app.markdown])
            self.assertIn(answered["value_shown"], markdown)
            self.assertIn(answered["chunk_id"], markdown)
            self.assertEqual(markdown, fact_sheet_markdown(sheet))
            self.assertEqual(len(app.get("download_button")), 1)
            model.assert_not_called()

    def test_baseline_uses_new_pipeline_interface_without_loading_model(self):
        path = self.folder / "sample.jsonl"
        path.touch()
        calls = []

        def baseline(filing_id, question, *, retriever, chunks_dir):
            calls.append((filing_id, question, retriever, chunks_dir))
            return {"answer": {"status": "answered", "value_shown": "$42 million",
                               "period": "Q3", "evidence": "Q3: $42 million", "chunk_id": "row-1"}}

        with patch.object(pipeline, "CHUNKS_DIR", self.folder), \
                patch.object(pipeline, "answer_question", baseline), patch("rag.extraction.ChatModel") as model:
            app = AppTest.from_file(str(APP), default_timeout=20).run()
            app.selectbox[1].select("none").run()
            app.chat_input[0].set_value("What were sales?").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, "$42 million")
            self.assertEqual(calls, [("sample", "What were sales?", "none", self.folder)])
            model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
