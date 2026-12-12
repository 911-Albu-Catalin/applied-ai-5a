"""Baseline without an LLM: answer a question by looking up one table row.

    python -m rag.baseline --filing-id ms-20260930 \\
        --question "What was Morgan Stanley’s consolidated net income for the three months ended September 30, 2026?"

Steps:
1. Map the question to a metric with keyword rules (METRIC_RULES).
2. Read the period from the question (Cari's rag.periods.question_period once merged,
   a small regex version until then).
3. Scan the filing's table_row chunks whose row label matches one of the metric's synonyms,
   and in each take the line whose period label matches the question.
4. Narrow the candidates: keep the most specific synonym that matched, then prefer rows from
   tables whose header says "consolidated" (segment tables repeat the same row labels).
5. One distinct value left -> answered. None, or several different values -> check_by_hand.

The answer uses the agreed format: status, value_usd, value_shown, period, chunk_id, evidence, reason.
The pipeline will call answer() for answer_question(..., retriever="none"); Cari adds that hook.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from decimal import Decimal

from rag.evidence import DILUTED_EPS, diluted_eps_row, parse_evidence, parsed_amount

ANSWERED = "answered"
CHECK_BY_HAND = "check_by_hand"
RETRIEVER = "none"
TOP_K = 5
CHUNKS_DIR = Path(__file__).resolve().parents[1] / "data" / "chunks"
ANSWER_FIELDS = ("value_usd", "value_shown", "period", "chunk_id", "evidence")


# ---------------------------------------------------------------------------
# 1. Question -> metric
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MetricRule:
    key: str                     # Metric.key in evaluation/generate.py
    question: str                # regex that recognises the metric in a question
    synonyms: tuple[str, ...]    # regexes for the row label, most specific first


# Checked in order: the first rule whose `question` pattern matches wins, so the more specific
# metric (net income attributable to the parent) comes before the general one.
_NET_INCOME = r"net (?:income|earnings)(?: \(loss\))?"
# Shares of net income that are not the parent's total: minority holders, or after preferred dividends
_NOT_PARENT = r"noncontrolling|non-controlling|nci|common|preferred|participating"
METRIC_RULES = (
    MetricRule("eps-diluted", DILUTED_EPS.pattern, (rf"(?:{DILUTED_EPS.pattern}|diluted)",)),
    MetricRule(
        "total-equity",
        r"\b(?:stock|share)holders'? equity attributable to the parent company\b",
        (
            r"(?:total )?(?P<issuer>(?!total\b).+?) (?:stock|share)holders'? equity",
            r"(?:total )?(?:(?:stock|share)holders'? )?equity attributable to the parent company",
        ),
    ),
    MetricRule(
        "parent-net-income",
        rf"{_NET_INCOME}\b.*\b(?:attributable|applicable) to (?!noncontrolling)|parent company",
        (
            # "Net income applicable to Morgan Stanley", "... attributable to the Company's stockholders"
            rf"{_NET_INCOME} (?:attributable|applicable) to (?!.*\b(?:{_NOT_PARENT})\b).+",
            # "Citigroup's net income"
            rf"[a-z .&]+'s {_NET_INCOME}",
            # Companies without noncontrolling interests label it plain "Net income" / "Net earnings"
            _NET_INCOME,
        ),
    ),
    MetricRule(
        "net-income",
        r"net (?:income|earnings|profit)",
        (
            rf"{_NET_INCOME} (?:before attribution (?:of|to) |including )(?:noncontrolling|non-controlling) interests?",
            r"consolidated net (?:income|earnings)",
            _NET_INCOME,
        ),
    ),
    MetricRule(
        "net-revenues",
        r"net revenues?\b|revenues?,? net of interest expense",
        (
            r"(?:total )?(?:net revenues?|revenues?,? net of interest expense)",
            # "Total Citigroup net revenues"
            r"total [a-z .&]+ net revenues?",
        ),
    ),
    MetricRule(
        "cash",
        r"\bcash\b",
        (
            r"cash and cash equivalents",
            r"total cash and cash equivalents",
        ),
    ),
    MetricRule(
        "total-assets",
        r"\btotal assets\b",
        (r"total assets",),
    ),
    MetricRule(
        "total-liabilities",
        r"\btotal liabilities\b",
        (r"total liabilities",),
    ),
)
RULES_BY_KEY = {rule.key: rule for rule in METRIC_RULES}


def question_metric(question: str) -> MetricRule | None:
    text = normalize(question)
    for rule in METRIC_RULES:
        if re.search(rule.question, text):
            return rule
    return None


# ---------------------------------------------------------------------------
# 2. Periods
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Period:
    kind: str                  # "duration" or "instant"
    months: int | None         # length of a duration
    end_date: date             # end of a duration, or the instant


MONTHS = {name: i for i, name in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], 1)}
_MONTH = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?![a-z])\.?"
_DATE = rf"{_MONTH}\s+(\d{{1,2}}),?\s+((?:19|20)\d{{2}})"
_LENGTHS = {"one": 1, "three": 3, "six": 6, "nine": 9, "twelve": 12,
            "1": 1, "3": 3, "6": 6, "9": 9, "12": 12}
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4}


def _month_number(name: str) -> int:
    name = name.lower().rstrip(".")
    return next(number for full, number in MONTHS.items() if full.startswith(name[:3]))


def _date(match: re.Match, offset: int = 1) -> date:
    month, day, year = match.group(offset, offset + 1, offset + 2)
    return date(int(year), _month_number(month), int(day))


def simple_question_period(question: str) -> Period | None:
    """Temporary stand-in for Cari's rag.periods.question_period (same contract)."""
    text = normalize(question)
    span = re.search(rf"{_DATE}\s+(?:through|to|-)\s+{_DATE}", text)
    if span:
        start, end = _date(span, 1), _date(span, 4)
        months = (end.year - start.year) * 12 + end.month - start.month + 1
        return Period("duration", months, end)
    lengths = "|".join(_LENGTHS)
    match = re.search(rf"\b({lengths})[\s-]+months?\s+ended\s+{_DATE}", text)
    if match:
        return Period("duration", _LENGTHS[match.group(1)], _date(match, 2))
    match = re.search(rf"\b(quarter|year)\s+ended\s+{_DATE}", text)
    if match:
        return Period("duration", 3 if match.group(1) == "quarter" else 12, _date(match, 2))
    match = re.search(rf"\b(?:as of|as at|at)\s+{_DATE}", text)
    if match:
        return Period("instant", None, _date(match, 1))
    return None


try:  # Cari's shared period parser, once it is merged
    from rag.periods import question_period
except ModuleNotFoundError as error:
    if error.name != "rag.periods":
        raise
    question_period = simple_question_period


@dataclass(frozen=True)
class LabelPeriod:
    """What a column label says about its period; any field may be missing."""
    months: int | None
    year: int | None
    month: int | None
    day: int | None
    quarter: int | None


def label_period(label: str) -> LabelPeriod | None:
    """Parse a period label: "Three months ended September 30, 2026", "Third Quarter 2026",
    "Nine Months 2026", "Q3 2026", "As of September 2026", "2026 Quarters Third", ...

    Labels that name two different years ("Table dates ... and ...") are ambiguous: None.
    """
    text = normalize(label)
    years = set(re.findall(r"\b((?:19|20)\d{2})\b", text))
    if len(years) != 1:
        return None
    year = int(years.pop())

    months = None
    match = re.search(rf"\b({'|'.join(_LENGTHS)})[\s-]+months?\b", text)
    if match:
        months = _LENGTHS[match.group(1)]
    elif re.search(r"\byear ended\b", text):
        months = 12

    quarter = None
    match = re.search(r"\bq([1-4])\b", text) or re.search(r"\b([1-4])q\b", text)
    if match:
        quarter = int(match.group(1))
    else:
        match = (re.search(r"\b(first|second|third|fourth) quarters?\b", text)
                 or re.search(r"\bquarters? (first|second|third|fourth)\b", text))
        if match:
            quarter = _ORDINALS[match.group(1)]
    if quarter and months is None:
        months = 3

    month = day = None
    match = re.search(rf"\b{_MONTH}(?:\s+(\d{{1,2}})\b)?", text)
    if match:
        month = _month_number(match.group(1))
        day = int(match.group(2)) if match.group(2) else None
    return LabelPeriod(months, year, month, day, quarter)


def period_matches(period: Period, label: LabelPeriod | None) -> bool:
    """Does the column label describe the question's period?

    Duration: same length and year, and the same end month/day/quarter where the label gives them.
    Instant: no period length (or a quarter, as in "Q4 2025" period-end columns), the same year,
    and the same month/day where given. A bare year is not enough for an instant.
    """
    if label is None or label.year != period.end_date.year:
        return False
    end = period.end_date
    if label.month is not None and label.month != end.month:
        return False
    if label.day is not None and label.day != end.day:
        return False
    if label.quarter is not None and label.quarter != (end.month - 1) // 3 + 1:
        return False
    if period.kind == "duration":
        return label.months == period.months
    if label.quarter is not None:
        return end.month % 3 == 0
    return label.months is None and label.month is not None


# ---------------------------------------------------------------------------
# 3. Reading a value line
# ---------------------------------------------------------------------------

_SCALES = {"thousand": 10**3, "million": 10**6, "billion": 10**9}
_SCALE_WORD = re.compile(r"\b(thousand|million|billion)s?\b", re.I)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def split_line(line: str) -> tuple[str, str, str] | None:
    """"<period> | <column>: <value>" -> (period, column, value)."""
    label, sep, value = line.rpartition(": ")
    if not sep:
        return None
    period, _, column = label.partition(" | ")
    return period.strip(), column.strip(), value.strip()


def simple_parse_evidence(evidence: str, chunk: dict) -> dict | None:
    """Temporary stand-in for Cari's rag.evidence.parse_evidence (same contract).

    "Three months ended September 30, 2026: $4,969 million" -> value_usd 4969000000.
    None unless the value is a single dollar amount (no %, per-share figures or dashes).
    """
    parts = split_line(evidence)
    if parts is None:
        return None
    period, _, shown = parts
    if "$" not in shown or "%" in shown or "per share" in shown.lower():
        return None
    numbers = _NUMBER.findall(shown)
    if len(numbers) != 1:
        return None
    scale_match = _SCALE_WORD.search(shown)
    if not scale_match:  # fall back to the chunk header, e.g. "In millions of dollars"
        header = chunk.get("text", "").split("\n", 1)[0]
        scale_match = re.search(r"\bin (thousands|millions|billions)\b", header, re.I)
    scale = _SCALES[scale_match.group(1).lower().rstrip("s")] if scale_match else 1
    number = float(numbers[0].replace(",", "")) * scale
    if not number.is_integer():
        return None
    negative = shown.lstrip().startswith("-") or "(" in shown
    return {"value_usd": int(-number if negative else number), "value_shown": shown, "period": period}


# ---------------------------------------------------------------------------
# 4. Finding candidate rows
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans("’‘“”–—−", "''\"\"---"))
    return " ".join(text.split()).lower()


def row_label(chunk: dict) -> tuple[str, str]:
    """(leaf label, header context) from a table row's first line.

    "Consolidated Balance Sheet | Assets > Cash and cash equivalents"
        -> ("cash and cash equivalents", "consolidated balance sheet | assets")
    The leaf loses footnote markers such as "(2)", "(a)", "(c)" or "(*)".
    """
    first = chunk["text"].split("\n", 1)[0]
    header, _, path = first.rpartition(" | ")
    parents, _, leaf = path.rpartition(" > ")
    leaf = normalize(leaf)
    leaf = re.sub(r"(?:\s*\((?:\d{1,2}|[a-z]|\*)\))+$", "", leaf).strip(" :,.")
    context = " | ".join(part for part in (normalize(header), normalize(parents)) if part)
    return leaf, context


# Multi-column rows ("| Total", "| Reported", "| Managed basis", segment columns, ...):
# these columns hold the figure as reported; others are used only when they are the row's only line.
_SCALE_COLUMN = re.compile(r"^\(.*\)$|dollars in ")  # "(Dollars in thousands, except per share data)"
_PREFERRED_COLUMN = re.compile(r"^(?:|total|reported|consolidated|amount)$")
_REJECTED_COLUMN = re.compile(r"average|change|increase|decrease|%|ratio|per share")


def column_kind(column: str) -> str:
    """"preferred", "rejected" or "other" for the column part of a line label."""
    column = normalize(column)
    if _SCALE_COLUMN.search(column) or _PREFERRED_COLUMN.match(column):
        return "preferred"
    return "rejected" if _REJECTED_COLUMN.search(column) else "other"


# Primary statements and their summaries. Notes (segment results, VIEs) and subsidiaries'
# statements are not the consolidated figure even when their caption says "consolidated".
_CONSOLIDATED = re.compile(
    r"\bconsolidated (?:statements?|balance sheets?|income statements?|comprehensive income statements?"
    r"|cash flow statements?|financial (?:highlights|statements)|results)\b")


def is_consolidated(context: str) -> bool:
    return bool(_CONSOLIDATED.search(context)) and not re.search(r"notes to|non-gaap|segment|\bvies?\b", context)


@dataclass
class Candidate:
    chunk: dict
    synonym_rank: int        # index of the synonym that matched; lower is more specific
    consolidated: bool       # header context says "consolidated"
    line: str | None = None  # the line for the question's period
    value: dict | None = None

    @property
    def chunk_id(self) -> str:
        return self.chunk["chunk_id"]


def synonym_rank(rule: MetricRule, leaf: str, question: str = "") -> int | None:
    for rank, pattern in enumerate(rule.synonyms):
        match = re.fullmatch(pattern, leaf)
        if match is None:
            continue
        # A named equity row must belong to the company in the question.
        issuer = match.groupdict().get("issuer")
        if issuer is None or re.search(rf"\b{re.escape(issuer)}\b", question):
            return rank
    return None


def period_line(chunk: dict, period: Period, *, diluted_eps=False) -> tuple[str, dict] | None:
    """The single line in the row for the question's period, with its parsed value."""
    matches = []
    for line in chunk["text"].split("\n")[1:]:
        parts = split_line(line)
        if parts is None:
            continue
        label, column, _ = parts
        kind = column_kind(column)
        if kind == "rejected" or not period_matches(period, label_period(label)):
            continue
        value = parse_evidence(line, chunk, diluted_eps=diluted_eps)
        if value is not None:
            matches.append((line, value, kind))
    if len(matches) > 1:
        matches = [m for m in matches if m[2] == "preferred"]
    if len({parsed_amount(m[1]) for m in matches}) != 1:
        return None
    line, value, _ = matches[0]
    return line, value


def find_candidates(rule: MetricRule, period: Period, chunks: list[dict], question: str = "") -> list[Candidate]:
    """Every table row whose label matches the metric; `line`/`value` are set where the
    row has a value for the question's period."""
    candidates = []
    question = normalize(question)
    diluted_eps = rule.key == "eps-diluted"
    for chunk in chunks:
        if chunk.get("type") != "table_row":
            continue
        leaf, context = row_label(chunk)
        rank = synonym_rank(rule, leaf, question)
        if rank is None:
            continue
        if diluted_eps and not diluted_eps_row(chunk["text"].split("\n", 1)[0]):
            continue
        # A parent heading may name the period ("Nine Months Ended September > Total net revenues")
        heading = label_period(context)
        if heading and heading.months and period.kind == "duration" and heading.months != period.months:
            continue
        candidate = Candidate(chunk, rank, is_consolidated(context))
        found = period_line(chunk, period, diluted_eps=diluted_eps)
        if found:
            candidate.line, candidate.value = found
        candidates.append(candidate)
    return candidates


def narrow(candidates: list[Candidate]) -> list[Candidate]:
    """Keep the rows of the most specific synonym found, then prefer consolidated tables.

    The most specific synonym is chosen among all matching rows, with a value or not: if the filing
    has "Net income applicable to <company>" rows, plain "Net income" rows are never used instead.
    """
    if not candidates:
        return []
    best = min(c.synonym_rank for c in candidates)
    kept = [c for c in candidates if c.synonym_rank == best and c.value is not None]
    consolidated = [c for c in kept if c.consolidated]
    return consolidated or kept


# ---------------------------------------------------------------------------
# 5. Decision
# ---------------------------------------------------------------------------

def check_by_hand(reason: str) -> dict:
    return {"status": CHECK_BY_HAND, **{field: None for field in ANSWER_FIELDS}, "reason": reason}


def _result(filing_id: str, question: str, chunk_ids: list[str], answer: dict) -> dict:
    return {
        "filing_id": filing_id,
        "question": question,
        "retriever": RETRIEVER,
        "retrieved_chunk_ids": chunk_ids[:TOP_K],
        "answer": answer,
    }


def _ranked(candidates: list[Candidate], chosen: list[Candidate]) -> list[str]:
    """Chunk ids, best first: chosen rows, then rows with a value, then label-only matches."""
    chosen_ids = {c.chunk_id for c in chosen}
    order = sorted(candidates, key=lambda c: (
        c.chunk_id not in chosen_ids, c.value is None, c.synonym_rank, not c.consolidated))
    return [c.chunk_id for c in order]


def answer(filing_id: str, question: str, chunks: list[dict]) -> dict:
    """Answer `question` from one filing's chunks without an LLM, in the pipeline's result shape."""
    rule = question_metric(question)
    if rule is None:
        return _result(filing_id, question, [], check_by_hand("no keyword rule matches the question's metric"))
    period = question_period(question)
    if period is None:
        return _result(filing_id, question, [], check_by_hand("question has no explicit period"))

    candidates = find_candidates(rule, period, chunks, question)
    kept = narrow(candidates)
    if not kept:
        reason = (f"no table row labelled like {rule.key!r}" if not candidates
                  else f"no {rule.key!r} row has a value for the question's period")
        return _result(filing_id, question, _ranked(candidates, []), check_by_hand(reason))

    values: dict[int | Decimal, list[Candidate]] = {}
    for c in kept:
        values.setdefault(parsed_amount(c.value), []).append(c)
    if len(values) > 1:
        shown = "; ".join(f"{rows[0].value['value_shown']} ({rows[0].chunk_id})" for rows in values.values())
        return _result(filing_id, question, _ranked(candidates, kept),
                       check_by_hand(f"candidate rows disagree: {shown}"))

    rows, = values.values()
    best = rows[0]
    return _result(filing_id, question, _ranked(candidates, rows), {
        "status": ANSWERED,
        **best.value,
        "chunk_id": best.chunk_id,
        "evidence": best.line,
        "reason": None,
    })


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Answer a question from one filing's tables, without an LLM.")
    parser.add_argument("--filing-id", required=True, help="e.g. ms-20260930 (reads <chunks-dir>/<id>.jsonl)")
    parser.add_argument("--question", required=True)
    parser.add_argument("--chunks-dir", default=CHUNKS_DIR, help="folder holding <filing-id>.jsonl")
    args = parser.parse_args(argv)

    from rag.retrieval import load_chunks  # here so importing this module needs no retrieval deps

    chunks = load_chunks(Path(args.chunks_dir) / f"{args.filing_id}.jsonl")
    print(json.dumps(answer(args.filing_id, args.question, chunks), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
