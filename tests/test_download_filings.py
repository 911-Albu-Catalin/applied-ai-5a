import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from scripts.download_filings import ARCHIVES, SUBMISSIONS, download_pair, select_filing


class DownloadFilingsTest(unittest.TestCase):
    cik = "0000895421"
    accession = "0000895421-25-000539"
    row = {
        "form": "10-Q", "filingDate": "2025-11-03", "reportDate": "2025-09-30",
        "accessionNumber": accession, "primaryDocument": "ms-20250930.htm",
    }

    def test_selects_original_by_filing_month_from_archive(self):
        recent = {key: [] for key in self.row}
        archive = {"name": "older.json", "filingFrom": "2025-01-01", "filingTo": "2025-12-31"}
        history = {"filings": {"recent": recent, "files": [archive]}}
        amended = dict(self.row, form="10-Q/A", filingDate="2025-11-21")
        later = dict(self.row, filingDate="2025-12-01")
        older = {key: [row[key] for row in (later, amended, self.row)] for key in self.row}
        responses = {
            f"{SUBMISSIONS}CIK{self.cik}.json": json.dumps(history),
            SUBMISSIONS + "older.json": json.dumps(older),
        }
        client = Mock()
        client.get.side_effect = responses.__getitem__
        self.assertEqual(select_filing(client, self.cik, "10-Q", "2025-11"), self.row)

    def test_downloads_instance_and_preserves_pair_on_rerun(self):
        base = f"{ARCHIVES}895421/000089542125000539/"
        index = b"""<table>
            <tr><td>1</td><td>LABEL LINKBASE</td><td><a href="labels.xml">labels.xml</a></td><td>EX-101.LAB</td></tr>
            <tr><td>2</td><td>EXTRACTED XBRL INSTANCE DOCUMENT</td><td><a href="facts.xml">facts.xml</a></td><td>XML</td></tr>
            </table>"""
        report = b"<html><body>Quarterly report</body></html>"
        facts = b'<xbrl xmlns="http://www.xbrl.org/2003/instance"/>'
        responses = {base + self.row["primaryDocument"]: report,
                     base + self.accession + "-index.htm": index, base + "facts.xml": b"<error/>"}
        client = Mock()
        client.get.side_effect = responses.__getitem__
        with tempfile.TemporaryDirectory() as temp_dir:
            data = Path(temp_dir)
            with self.assertRaisesRegex(ValueError, "invalid XBRL"):
                download_pair(client, "MS", self.cik, self.row, data)
            self.assertEqual(list(data.iterdir()), [])
            responses[base + "facts.xml"] = facts
            paths = download_pair(client, "MS", self.cik, self.row, data)
            self.assertEqual(paths, (data / "fillings/ms-20250930.htm", data / "facts/ms-20250930_htm.xml"))
            self.assertEqual([path.read_bytes() for path in paths], [report, facts])
            client.get.reset_mock()
            download_pair(client, "MS", self.cik, self.row, data)
            client.get.assert_not_called()
