"""Regression cases for evidence that depends on the visual layout of the filing."""

import json
from pathlib import Path
import tempfile
import unittest

from rag.chunking import FilingReader, pieces, prepare, write_filing


SAMPLE = Path(__file__).resolve().parents[1] / "data/fillings/ms-20260930.htm"


def records(html):
    soup, company = prepare(html.encode())
    return list(FilingReader("sample", company).read(soup.body or soup))


class ChunkingTests(unittest.TestCase):
    def test_only_visible_evidence_in_document_order(self):
        chunks = records("""
            <style>.invisible {display: none}</style><body><h2>Operations</h2>
            <ix:header><ix:hidden><ix:nonnumeric name="dei:EntityRegistrantName">Example Co</ix:nonnumeric>
            <span>secret</span></ix:hidden></ix:header><script>secret</script>
            <span class="invisible">secret</span><div style="display: none">secret</div>
            <p>Sales were $<ix:nonfraction>42</ix:nonfraction> million.</p>
            <table><caption>Results ($ in millions)</caption>
            <tr><th>Metric</th><th>Three Months Ended September 30, 2026</th></tr>
            <tr><td>Operating sales</td><td>42</td></tr></table>
            <table><tr><td><p>First layout paragraph.</p><p>Second layout paragraph.</p></td></tr></table>
            </body>""")
        self.assertEqual([r["type"] for r in chunks], ["paragraph", "table_row", "paragraph", "paragraph"])
        self.assertIn("Sales were $42 million.", chunks[0]["text"])
        self.assertIn("Three months ended September 30, 2026: $42 million", chunks[1]["text"])
        self.assertTrue(all(r["section"] == "Operations" for r in chunks))
        self.assertTrue(all(r["filing_metadata"]["company_name"] == "Example Co" for r in chunks))
        self.assertNotIn("secret", "".join(r["text"] for r in chunks))

    def test_sentence_splits_and_headings(self):
        sentence = "The figure increased by ten percent."
        prose = " ".join([sentence] * 40)
        chunks = records(f"<h2>Results</h2><p>{prose}</p>")
        parts = [r["text"].removeprefix("Results\n") for r in chunks]
        self.assertGreater(len(parts), 1)
        self.assertEqual(" ".join(parts), prose)
        self.assertTrue(all(len(p.split()) <= 200 and p.endswith(".") for p in parts))
        long_sentence = "Repeated " * 201 + "once."
        self.assertEqual(list(pieces(long_sentence)), [long_sentence])

    def test_missing_header_is_traceable(self):
        chunk, = records("<h2>Assets</h2><table><tr><td>Cash</td><td>$50</td></tr></table>")
        self.assertEqual(chunk["review_required"], ["period"])
        self.assertIn("table-001-row-01", chunk["chunk_id"])

    def test_spanning_body_label(self):
        chunks = records("""
            <h2>Results</h2><table><caption>Fees ($ in millions)</caption>
            <tr><th colspan="2">Business</th><th>Three months ended September 30, 2026</th></tr>
            <tr><td rowspan="2">Underwriting</td><td>Equity</td><td>53</td></tr>
            <tr><td>Debt</td><td>28</td></tr></table>""")
        self.assertIn("Underwriting > Equity", chunks[0]["text"])
        self.assertIn("Underwriting > Debt", chunks[1]["text"])
        self.assertIn("Three months ended September 30, 2026: $28 million", chunks[1]["text"])

    @unittest.skipUnless(SAMPLE.exists(), "Local Morgan Stanley development sample unavailable")
    def test_sample_against_rendered_filing(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "chunks.jsonl"
            write_filing(SAMPLE, "ms-20260930", output)
            original = output.read_bytes()
            write_filing(SAMPLE, "ms-20260930", output)
            self.assertEqual(output.read_bytes(), original)
        rows = [json.loads(line) for line in original.splitlines()]
        by_id = {r["chunk_id"].removeprefix("ms-20260930-"): r for r in rows}
        self.assertEqual(len(by_id), len(rows))
        for r in rows:
            self.assertEqual(r["filing_id"], "ms-20260930")
            self.assertTrue(r["section"] and r["text"] and r["filing_metadata"]["company_name"])
        for table, row, duration, current, previous, change in (
                (29, 13, "Three", "10,029", "8,523", "18"),
                (30, 14, "Nine", "31,790", "25,149", "26")):
            key = f"table-{table:03d}-row-{row}-b01"
            self.assertEqual(by_id[key]["text"].splitlines(), [
                "Institutional Securities | Income Statement Information | Net revenues",
                f"{duration} months ended September 30, 2026: ${current} million",
                f"{duration} months ended September 30, 2025: ${previous} million",
                f"Reported change: +{change}%"])
        cases = {
            "029-row-06-b01": ["Underwriting > Equity", "$525 million", "Reported change: -19%"],
            "029-row-10-b01": ["Equity", "$5,799 million"],
            "029-row-14-b01": ["Reported change: N/M"],
            "175-row-07-b01": ["Investments", "-$39 million"],
            "175-row-16-b01": ["2025: —"],
            "175-row-28-b01": ["Net income", "Three months", "$4,969 million", "$4,655 million"],
            "175-row-28-b02": ["Net income", "Nine months", "$16,260 million", "$12,601 million"],
            "175-row-34-b01": ["Earnings per common share > Basic", "$3.07 per share"],
            "175-row-37-b01": ["Average common shares outstanding > Basic", "1,548 million shares"],
            "179-row-04-b01": ["Cash and cash equivalents", "As of September 30, 2026: $138,669 million",
                               "As of December 31, 2025: $111,695 million"],
        }
        for suffix, fragments in cases.items():
            r = by_id["table-" + suffix]
            self.assertNotIn("review_required", r)
            for fragment in fragments:
                self.assertIn(fragment, r["text"])
        self.assertNotIn("Underwriting", by_id["table-029-row-10-b01"]["text"])
        paragraphs = [r["text"] for r in rows if r["type"] == "paragraph"]
        matches = [p for p in paragraphs if "We reported net revenues of $62.3 billion" in p]
        self.assertEqual(len(matches), 1)
        self.assertIn("$7.53 in the prior year period.", matches[0])
        self.assertFalse(any("10,029" in p and "8,523" in p for p in paragraphs))
