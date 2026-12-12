"""Retrieval methods return the same result shape over one filing's chunks."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from rag.evidence import parse_evidence
from rag.retrieval import METHODS, retrieve


CHUNKS = [
    {"chunk_id": "c1", "section": "Revenue", "text": "Total revenue was $42 million for the three months ended September 30, 2026."},
    {"chunk_id": "c2", "section": "Expenses", "text": "Operating expenses increased by ten percent compared with the prior year."},
    {"chunk_id": "c3", "section": "Liquidity", "text": "Cash and cash equivalents were $10,029 million at the end of the quarter."},
    {"chunk_id": "c4", "section": "Risk Factors", "text": "Our business depends on demand for cloud services and devices."},
    {"chunk_id": "c5", "section": "Segments", "text": "The Intelligent Cloud segment reported operating income of $3.03 billion."},
    {"chunk_id": "c6", "section": "Employees", "text": "We employed approximately 228,000 people as of June 30, 2026."},
    # A table row as the chunker writes it: "type" tells rag.evidence to read the column labels.
    {"chunk_id": "c7", "type": "table_row", "section": "Income statement",
     "filing_metadata": {"company_name": "Example Co"},
     "text": "INCOME STATEMENT | Earnings per share > Diluted:\n"
             "Three months ended September 30, 2026 | (Dollars in thousands, except per share data): $0.51 per share\n"
             "Three months ended September 30, 2025 | (Dollars in thousands, except per share data): $0.46 per share"},
]
EPS_QUESTION = "What were diluted earnings per share for the three months ended September 30, 2026?"
QUESTION = "What was total revenue for the quarter?"
HIT_KEYS = {"rank", "score"}

HAS_DENSE = importlib.util.find_spec("sentence_transformers") is not None


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "chunks.jsonl"
        cls.path.write_text("\n".join(json.dumps(c) for c in CHUNKS) + "\n", encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def assert_valid_results(self, results, k):
        self.assertEqual(len(results), k)
        known = {c["chunk_id"]: c for c in CHUNKS}
        for rank, r in enumerate(results, 1):
            # the whole chunk record, plus rank and score
            self.assertEqual({k: v for k, v in r.items() if k not in HIT_KEYS}, known[r["chunk_id"]])
            self.assertEqual(r["rank"], rank)
            self.assertIsInstance(r["score"], float)
        scores = [r["score"] for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(len({r["chunk_id"] for r in results}), k)

    def test_methods(self):
        self.assertEqual(METHODS, ("bm25", "dense", "bge", "hybrid"))

    def test_bm25_returns_k_chunks(self):
        results = retrieve(self.path, QUESTION, k=3, method="bm25")
        self.assert_valid_results(results, 3)
        self.assertEqual(results[0]["chunk_id"], "c1")

    @unittest.skipUnless(HAS_DENSE, "sentence-transformers not installed")
    def test_dense_returns_k_chunks_in_bm25_shape(self):
        dense = retrieve(self.path, QUESTION, k=3, method="dense")
        bm25 = retrieve(self.path, QUESTION, k=3, method="bm25")
        # same shape: both return each full chunk record plus rank and score
        self.assert_valid_results(dense, 3)
        self.assert_valid_results(bm25, 3)
        self.assertEqual(dense[0]["chunk_id"], "c1")

    @unittest.skipUnless(HAS_DENSE, "sentence-transformers not installed")
    def test_bge_returns_k_chunks(self):
        self.assert_valid_results(retrieve(self.path, QUESTION, k=3, method="bge"), 3)

    @unittest.skipUnless(HAS_DENSE, "sentence-transformers not installed")
    def test_hybrid_returns_k_chunks_in_bm25_shape(self):
        hybrid = retrieve(self.path, QUESTION, k=3, method="hybrid")
        self.assert_valid_results(hybrid, 3)
        self.assertEqual(hybrid[0]["chunk_id"], "c1")

    @unittest.skipUnless(HAS_DENSE, "sentence-transformers not installed")
    def test_hybrid_score_is_reciprocal_rank_fusion(self):
        from rag.retrieval.hybrid import CANDIDATES, RRF_K

        expected = {}
        for method in ("bm25", "dense"):
            for r in retrieve(self.path, QUESTION, k=CANDIDATES, method=method):
                expected[r["chunk_id"]] = expected.get(r["chunk_id"], 0.0) + 1 / (RRF_K + r["rank"])
        hybrid = retrieve(self.path, QUESTION, k=len(CHUNKS), method="hybrid")
        self.assertEqual({r["chunk_id"] for r in hybrid}, set(expected))
        for r in hybrid:
            self.assertAlmostEqual(r["score"], expected[r["chunk_id"]])
        # a chunk ranked first by both retrievers gets the maximum possible score
        self.assertAlmostEqual(hybrid[0]["score"], 2 / (RRF_K + 1))

    @unittest.skipUnless(HAS_DENSE, "sentence-transformers not installed")
    def test_hybrid_reuses_cached_indexes(self):
        from rag.retrieval import get_retriever
        from rag.retrieval.dense import get_dense_retriever
        from rag.retrieval.hybrid import get_hybrid_retriever

        hybrid = get_hybrid_retriever(self.path)
        self.assertIs(hybrid, get_hybrid_retriever(self.path))
        self.assertIs(hybrid.bm25, get_retriever(self.path))
        self.assertIs(hybrid.dense, get_dense_retriever(self.path))

    def test_retrieved_table_row_still_parses_as_a_table_row(self):
        # Regression: hits used to drop "type", so the evidence parser read table rows as
        # sentences and rejected every diluted EPS answer.
        evidence = "Three months ended September 30, 2026 | (Dollars in thousands, except per share data): $0.51 per share"
        methods = METHODS if HAS_DENSE else ("bm25",)
        for method in methods:
            with self.subTest(method=method):
                hits = {r["chunk_id"]: r for r in retrieve(self.path, EPS_QUESTION, k=len(CHUNKS), method=method)}
                self.assertEqual(hits["c7"]["type"], "table_row")
                parsed = parse_evidence(evidence, hits["c7"], diluted_eps=True)
                self.assertEqual((parsed["value"], parsed["period"]), ("0.51", "Three months ended September 30, 2026"))

    def test_k_larger_than_corpus_returns_all_chunks(self):
        self.assert_valid_results(retrieve(self.path, QUESTION, k=50, method="bm25"), len(CHUNKS))

    def test_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            retrieve(self.path, QUESTION, method="minilm")


if __name__ == "__main__":
    unittest.main()
