"""Download paired EDGAR reports and XBRL instances for a list of tickers."""

import argparse
import json
import os
import re
import sys
import time
from datetime import date
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import parse_qs, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

from lxml import etree, html


SUBMISSIONS = "https://data.sec.gov/submissions/"
TICKERS = "https://www.sec.gov/files/company_tickers.json"
ARCHIVES = "https://www.sec.gov/Archives/edgar/data/"
XBRL_ROOT = "{http://www.xbrl.org/2003/instance}xbrl"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class SecClient:
    def __init__(self, user_agent, *, follow_redirects=True):
        self.user_agent = user_agent
        self.last_request = 0.0
        self.open = urlopen if follow_redirects else build_opener(_NoRedirect).open

    def get(self, url):
        time.sleep(max(0, 0.25 - (time.monotonic() - self.last_request)))
        self.last_request = time.monotonic()
        request = Request(url, headers={"User-Agent": self.user_agent})
        with self.open(request, timeout=60) as response:
            return response.read()


def filing_url(value):
    """Canonical HTTPS archive URL for a direct filing, index, or SEC inline viewer link."""
    url = urlsplit(value.strip())
    if url.scheme == "https" and url.netloc.lower() in {"sec.gov", "www.sec.gov"}:
        path = url.path
        if path in {"/ix", "/ixviewer/doc/action", "/ixviewer/ix.html"}:
            docs = parse_qs(url.query).get("doc", [])
            path = docs[0] if len(docs) == 1 else ""
        if re.fullmatch(r"/Archives/edgar/data/[0-9]+/[0-9]+/[A-Za-z0-9_-][A-Za-z0-9_.-]*\.(?i:html?)", path):
            return "https://www.sec.gov" + path
    raise ValueError("Paste an HTTPS EDGAR filing document or filing index URL from sec.gov.")


def report_html(client, url):
    content = client.get(url)
    if not re.search(br"<html\b", content, re.I):
        raise ValueError(f"Invalid HTML report at {url}")
    return content


def download_filing_html(client, url):
    """Return the document filename and HTML, resolving 10-Q/K filing indexes."""
    url = filing_url(url)
    if url.lower().endswith(("-index.htm", "-index.html")):
        base = url.rsplit("/", 1)[0] + "/"
        index = html.fromstring(report_html(client, url))
        for row in index.xpath("//tr"):
            cells = row.xpath("./td")
            if len(cells) < 4 or cells[3].text_content().strip().upper() not in {"10-Q", "10-K", "10-Q/A", "10-K/A"}:
                continue
            for href in cells[2].xpath(".//a/@href"):
                document = filing_url(urljoin(base, href))
                if document.startswith(base):
                    return document.rsplit("/", 1)[1], report_html(client, document)
        raise ValueError("This index has no 10-Q or 10-K HTML document.")
    return url.rsplit("/", 1)[1], report_html(client, url)


def select_filing(client, cik, form, month):
    history = json.loads(client.get(f"{SUBMISSIONS}CIK{cik}.json"))["filings"]

    def matching_rows(table):
        fields = ("form", "filingDate", "reportDate", "accessionNumber", "primaryDocument")
        for values in zip(*(table[key] for key in fields), strict=True):
            row = dict(zip(fields, values))
            if row["form"] == form and row["filingDate"].startswith(month):
                yield row

    # EDGAR splits longer submission histories across dated JSON files.
    candidates = list(matching_rows(history["recent"]))
    for archive in sorted(history["files"], key=lambda item: item["filingTo"], reverse=True):
        if month and not (archive["filingFrom"][:7] <= month <= archive["filingTo"][:7]):
            continue
        if candidates and archive["filingTo"] < max(row["filingDate"] for row in candidates):
            break
        candidates.extend(matching_rows(json.loads(client.get(SUBMISSIONS + archive["name"]))))
    if not candidates:
        raise ValueError(f"no {form} filing found" + (f" in {month}" if month else ""))
    return max(candidates, key=lambda row: (row["filingDate"], row["accessionNumber"]))


def instance_url(index, base):
    for row in html.fromstring(index).xpath("//tr"):
        cells = row.xpath("./td")
        if len(cells) < 4:
            continue
        description = cells[1].text_content().strip().upper()
        doc_type = cells[3].text_content().strip().upper()
        if "XBRL INSTANCE DOCUMENT" in description or doc_type == "EX-101.INS":
            for href in cells[2].xpath(".//a/@href"):
                url = urljoin(base, href)
                if url.startswith(base) and url.lower().endswith(".xml"):
                    return url
    raise ValueError(f"no XBRL instance document listed in {base}")


def download_pair(client, ticker, cik, row, data_dir):
    accession = row["accessionNumber"]
    base = f"{ARCHIVES}{int(cik)}/{accession.replace('-', '')}/"
    filing_id = f"{ticker.lower()}-{date.fromisoformat(row['reportDate']):%Y%m%d}"
    report = data_dir / "fillings" / f"{filing_id}.htm"
    facts = data_dir / "facts" / f"{filing_id}_htm.xml"
    pending = {}
    if not report.is_file():
        name = row["primaryDocument"]
        if not name.lower().endswith((".htm", ".html")):
            raise ValueError(f"primary document is not HTML: {name}")
        pending[report] = report_html(client, base + name)
    if not facts.is_file():
        index = client.get(f"{base}{accession}-index.htm")
        url = instance_url(index, base)
        content = client.get(url)
        if etree.fromstring(content, etree.XMLParser(resolve_entities=False)).tag != XBRL_ROOT:
            raise ValueError(f"invalid XBRL instance at {url}")
        pending[facts] = content

    # Validate both responses before publishing either file. A rerun fills any missing file.
    for path, content in pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = NamedTemporaryFile(dir=path.parent, delete=False)
        temp_path = Path(tmp.name)
        try:
            with tmp:
                tmp.write(content)
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    return report, facts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tickers", nargs="+", help="SEC ticker symbols, e.g. JPM BAC")
    parser.add_argument("--form", choices=["10-Q", "10-K"], default="10-Q")
    parser.add_argument("--filed-month", default="", metavar="YYYY-MM",
                        help="select the latest matching filing submitted in this month")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--user-agent", default=os.environ.get("SEC_USER_AGENT"),
                        help="name and contact email (defaults to SEC_USER_AGENT)")
    args = parser.parse_args(argv)
    if not args.user_agent:
        parser.error("set SEC_USER_AGENT or pass --user-agent with your name and contact email")
    if args.filed_month and not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", args.filed_month):
        parser.error("--filed-month requires YYYY-MM")

    client = SecClient(args.user_agent)
    errors = (OSError, HTTPException, ValueError, etree.LxmlError)
    try:
        companies = {item["ticker"].upper(): item for item in json.loads(client.get(TICKERS)).values()}
    except errors as exc:
        print(f"SEC ticker lookup failed: {exc}", file=sys.stderr)
        return 1

    status = 0
    for ticker in dict.fromkeys(t.upper() for t in args.tickers):
        try:
            if ticker not in companies:
                raise ValueError("unknown SEC ticker")
            cik = str(companies[ticker]["cik_str"]).zfill(10)
            row = select_filing(client, cik, args.form, args.filed_month)
            report, facts = download_pair(client, ticker, cik, row, args.data_dir)
            print(f"{ticker}  CIK {cik}  {args.form} filed {row['filingDate']}  {row['accessionNumber']}")
            print(f"  {report}\n  {facts}")
        except errors as exc:
            print(f"{ticker}: {exc}", file=sys.stderr)
            if isinstance(exc, HTTPError) and exc.code in (403, 429):
                print("SEC access limited. Check your user agent and retry later.", file=sys.stderr)
                return 1
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
