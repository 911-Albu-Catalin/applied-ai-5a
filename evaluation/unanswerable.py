"""Check proposed unanswerable questions against both representations of a filing."""

import calendar
from datetime import date
import json
import re

from lxml import etree

from rag.chunking import FilingReader, prepare


def chunk_texts(filing, directory):
    """Read the retrieval corpus, or derive it from HTML for older manifests."""
    filing_id = filing["filing_id"]
    if "chunks" in filing:
        path = directory / filing["chunks"]
        texts = []
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid chunk JSON") from exc
                if (not isinstance(row, dict) or row.get("filing_id") != filing_id
                        or row.get("type") not in ("paragraph", "table_row")
                        or not isinstance(row.get("text"), str) or not row["text"].strip()):
                    raise ValueError(f"{path}:{line_number}: invalid chunk for {filing_id}")
                texts.append(row["text"])
    else:
        soup, company = prepare((directory / filing["html"]).read_bytes())
        reader = FilingReader(filing_id, company)
        texts = [row["text"] for row in reader.read(soup.body or soup)]
    if not texts:
        raise ValueError(f"no HTML chunks for {filing_id}")
    return [re.sub(r"[^\w]+", " ", text.casefold()).strip() for text in texts]


def date_pattern(day, *, shared_year=False, optional_year=False):
    # Text has already been case-folded and punctuation replaced with spaces.
    month = day.strftime("%B").lower()
    names = {month, month[:3]}
    if day.month == 9:
        names.add("sept")
    named = "(?:" + "|".join(sorted(names)) + ")"
    year = rf"(?:(?:19|20)\d{{2}} (?:and |or )?)*{day.year}" if shared_year else str(day.year)
    suffix = rf"(?: {year})?" if optional_year else f" {year}"
    return (rf"(?:{named} 0?{day.day}{suffix}|0?{day.month} 0?{day.day} {day.year}"
            rf"|{day.year} {day.month:02} {day.day:02})")


def period_mentioned(texts, start, end, months):
    duration = "(?:six|6) months?" if months == 6 else "(?:(?:three|3) months?|quarter)"
    # Table headers may omit "ended", share an end date, or give just the year.
    end_label = rf"(?:{date_pattern(end, shared_year=True)}|{end.year})"
    count = "(?:six|6)" if months == 6 else "(?:three|3)"
    shared = rf"{count}(?: months?)? and (?:three|3|six|6|nine|9|twelve|12) months?"
    labels = [rf"(?:{duration}|{shared})(?: period)?(?: (?:ended|ending)(?: on)?)? {end_label}",
              rf"{date_pattern(end)} (?:{duration}|{shared})",
              rf"{date_pattern(start, optional_year=start.year == end.year)} (?:to |through |until )?{date_pattern(end)}"]
    if months == 3:
        quarter = (end.month - 1) // 3 + 1
        ordinal = ("first", "second", "third", "fourth")[quarter - 1]
        short = rf"(?:{ordinal} quarter|q{quarter}|{quarter}q)"
        labels.extend([rf"{short} (?:of )?{end.year}", rf"{end.year} {short}"])
    pattern = re.compile(r"\b(?:" + "|".join(labels) + r")\b")
    return any(pattern.search(text) for text in texts)


def missing_period(contexts, texts, quarter_start, quarter_end):
    durations = {(p.findtext("{*}startDate"), p.findtext("{*}endDate"))
                 for context in contexts.values() for p in context.findall("{*}period")}
    candidates = []
    if quarter_end.day == calendar.monthrange(quarter_end.year, quarter_end.month)[1]:
        # Count six full calendar months, inclusive of the ending month.
        year, month = divmod(quarter_end.year * 12 + quarter_end.month - 6, 12)
        candidates.append((date(year, month + 1, 1), quarter_end, 6))

    def three_years_earlier(day):
        year = day.year - 3
        return day.replace(year=year, day=min(day.day, calendar.monthrange(year, day.month)[1]))

    candidates.append((three_years_earlier(quarter_start), three_years_earlier(quarter_end), 3))
    for start, end, months in candidates:
        if (start.isoformat(), end.isoformat()) not in durations and not period_mentioned(texts, start, end, months):
            return start, end, months
    return None


# Only these issuers have a reviewed, sector-foreign candidate.
BANK_CIKS = {"0000895421", "0000831001", "0000886982", "0000019617", "0000036270"}
ORMAT_CIK = "0001296445"
POWER = r"(?:electric(?:ity|al)?(?: power)?|power)"
SALES = r"(?:revenues?|sales)"
ELECTRICITY_LABEL = re.compile(
    rf"\b(?:{POWER}(?: segment| operating| utility)? {SALES}|{SALES} (?:from |of |for )?(?:the )?"
    rf"(?:sales? of )?{POWER})\b"
)
INTEREST_LABEL = re.compile(r"\b(?:net interest (?:income|revenue)|interest income (?:expense )?net)\b")


def concept_words(localname):
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|[_-]+", " ", localname).casefold()


def missing_metric(cik, root, contexts, texts):
    if cik in BANK_CIKS:
        key, label, pattern = "electricity-revenues", "electricity revenue", ELECTRICITY_LABEL
    elif cik == ORMAT_CIK:
        key, label, pattern = "net-interest-income", "net interest income", INTEREST_LABEL
    else:
        return None
    if any(pattern.search(text) for text in texts):
        return None

    # Include extensions, dimensional facts, and nil facts from every period.
    electricity_contexts, metric_contexts = set(), set()
    for ref, context in contexts.items():
        for member in context.iter("{*}explicitMember", "{*}typedMember"):
            words = concept_words(" ".join(member.itertext()).split(":")[-1])
            if pattern.search(words):
                metric_contexts.add(ref)
            if cik in BANK_CIKS and re.search(rf"\b{POWER}\b", words):
                electricity_contexts.add(ref)
    for fact in root.iterchildren(tag=etree.Element):
        ref = fact.get("contextRef")
        if ref is None:
            continue
        words = concept_words(etree.QName(fact).localname)
        if ref in metric_contexts or pattern.search(words):
            return None
        if ref in electricity_contexts and re.search(rf"\b{SALES}\b", words):
            return None
    return key, label
