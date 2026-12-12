from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from http.client import HTTPException
import json
from pathlib import Path
import re

from evaluation.generate import METRICS, display_date, reporting_periods
from rag import baseline
from rag.extraction import ANSWER_FIELDS, ChatModel, check_by_hand
from rag.pipeline import (
    CHUNKS_DIR,
    DEFAULT_RETRIEVER,
    RETRIEVERS,
    answer_question,
    chunks_path,
    company_name,
)
from rag.retrieval import load_chunks, retrieve

MANIFEST = Path(__file__).resolve().parents[1] / "evaluation" / "filings.json"
MAX_WORKERS = 4  # enough to hide LLM latency without flooding a local model server
ROW_FIELDS = ("question", "metric", "period", "status", "value_shown", "value_usd", "value", "unit",
              "evidence", "chunk_id", "reason")

_MONTHS = ("january", "february", "march", "april", "may", "june", "july",
           "august", "september", "october", "november", "december")
_DATE = r"(" + "|".join(_MONTHS) + r")\s+(\d{1,2}),?\s+((?:19|20)\d{2})"
# The cover line first; the officers' certifications ("Form 10-Q for the quarter ended ...") when the
# chunker lost the cover date (Ormat tags it as inline XBRL and the chunk keeps only the words).
QUARTER_END_PHRASES = (
    re.compile(r"quarterly\s+period\s+ended\s+" + _DATE, re.I),
    re.compile(r"10-Q\s+for\s+the\s+quarter\s+ended\s+" + _DATE, re.I),
)
LATEST_QUARTER_PHRASE = re.compile(r"(?:three\s+months|quarter)\s+ended\s+" + _DATE, re.I)


# ---------------------------------------------------------------------------
# Periods
# ---------------------------------------------------------------------------

def _parse(match) -> date:
    month, day, year = match.groups()[-3:]
    return date(int(year), _MONTHS.index(month.lower()) + 1, int(day))


def cover_period_end(chunks: list[dict]) -> date:
    """Quarter-end date: the iXBRL cover date, else the cover wording, else the latest "quarter ended"."""
    for chunk in chunks:
        match = re.fullmatch(_DATE, (chunk.get("filing_metadata") or {}).get("period_end", "").strip(), re.I)
        if match:
            return _parse(match)
    for phrase in QUARTER_END_PHRASES:
        for chunk in chunks:
            match = phrase.search(chunk.get("text", ""))
            if match:
                return _parse(match)
    # Chunks made before period_end was recorded, whose bold cover line became a heading (Uber).
    dates = [_parse(m) for chunk in chunks for m in LATEST_QUARTER_PHRASE.finditer(chunk.get("text", ""))]
    if dates:
        return max(dates)
    raise ValueError('no "quarterly period ended <date>" found in the filing; is it a 10-Q?')


def quarter_start(end: date) -> date:
    """First day of the quarter that ends on `end` (the month two months before)."""
    month = end.month - 2
    year = end.year
    if month < 1:
        month += 12
        year -= 1
    return date(year, month, 1)


def manifest_entry(filing_id: str, manifest: Path = MANIFEST) -> dict | None:
    if not manifest.is_file():
        return None
    return next((f for f in json.loads(manifest.read_text(encoding="utf-8"))
                 if f.get("filing_id") == filing_id), None)


def fiscal_year_start(filing_id: str, period_end: date, manifest: Path = MANIFEST) -> tuple[date, str | None]:
    """The fiscal-year start, and a note when it is assumed rather than read from the manifest."""
    entry = manifest_entry(filing_id, manifest)
    if entry and entry.get("fiscal_year_start"):
        return date.fromisoformat(entry["fiscal_year_start"]), None
    start = date(period_end.year, 1, 1)
    return start, (f"Assumed the fiscal year starts on {display_date(start)}; "
                   "the filing is not in the manifest with a fiscal_year_start.")


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------

def build_questions(company: str, period_end: date, fiscal_start: date) -> list[dict]:
    """One question per metric and current period, worded by the answer-key generator."""
    periods = reporting_periods({"fiscal_year_start": fiscal_start.isoformat()},
                                quarter_start(period_end), period_end)
    questions = []
    for metric in METRICS:
        for dates, label in periods[metric.period]:
            if dates.get("as_of_date", period_end.isoformat()) != period_end.isoformat():
                continue  # the prior fiscal year-end balance: not part of the current-period sheet
            questions.append({
                "metric": metric.label,
                "period": label.removeprefix("for the "),
                "question": metric.template.format(company=company, metric=metric.label, period=label),
            })
    return questions


# ---------------------------------------------------------------------------
# Answering
# ---------------------------------------------------------------------------

CALL_ERRORS = (OSError, HTTPException, RuntimeError, ValueError, KeyError)


def _ask(filing_id: str, question: str, retriever: str, chunks_dir: str | Path, llm) -> dict | Exception:
    """The answer, or the exception the call raised (so the caller can retry it)."""
    try:
        return answer_question(filing_id, question, retriever=retriever, chunks_dir=chunks_dir, llm=llm)["answer"]
    except CALL_ERRORS as exc:
        return exc


def answer_all(filing_id: str, questions: list[str], retriever: str, chunks_dir: str | Path,
               llm, max_workers: int = MAX_WORKERS) -> list[dict]:
    """Answers in question order: in a thread pool, then failed calls once more, one at a time.

    The retry is for local model servers that split their context window between parallel
    requests (LM Studio answers "Context size has been exceeded" with 4 at once).
    """
    if retriever == "none":
        # The pipeline does not route "none" to the baseline yet, so call it directly. No LLM, no pool.
        chunks = load_chunks(chunks_path(filing_id, chunks_dir))
        return [baseline.answer(filing_id, q, chunks)["answer"] for q in questions]

    def ask(question):
        return _ask(filing_id, question, retriever, chunks_dir, llm)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        answers = list(pool.map(ask, questions))
    if max_workers > 1:
        answers = [ask(q) if isinstance(a, Exception) else a for q, a in zip(questions, answers)]
    # A call that still fails becomes check_by_hand, so one bad call does not cost the whole sheet.
    return [check_by_hand(f"could not answer: {a}") if isinstance(a, Exception) else a for a in answers]


def _row(question: dict, answer: dict) -> dict:
    row = {"question": question["question"], "metric": question["metric"], "period": question["period"],
           "status": answer.get("status"), "reason": answer.get("reason")}
    row.update({field: answer.get(field) for field in (*ANSWER_FIELDS, "value", "unit") if field != "period"})
    return {field: row.get(field) for field in ROW_FIELDS}


def fact_sheet(
    filing_id: str,
    retriever: str = DEFAULT_RETRIEVER,
    chunks_dir: str | Path = CHUNKS_DIR,
    llm=None,
    manifest: Path = MANIFEST,
    max_workers: int = MAX_WORKERS,
) -> dict:
    """Answer the headline questions for one filing and return them as fact-sheet rows."""
    if retriever not in RETRIEVERS:
        raise ValueError(f"unknown retriever {retriever!r}: choose from {', '.join(RETRIEVERS)}")
    path = chunks_path(filing_id, chunks_dir)
    period_end = cover_period_end(load_chunks(path))
    fiscal_start, note = fiscal_year_start(filing_id, period_end, manifest)
    entry = manifest_entry(filing_id, manifest)
    company = (entry or {}).get("company") or company_name(filing_id, chunks_dir)
    questions = build_questions(company, period_end, fiscal_start)

    if retriever != "none":
        # One shared client (ChatModel asks the server for its model list when LLM_MODEL is unset),
        # and the index is built once here instead of by several threads at the same time.
        llm = llm or ChatModel()
        retrieve(path, questions[0]["question"], 1, method=retriever)

    answers = answer_all(filing_id, [q["question"] for q in questions], retriever, chunks_dir, llm, max_workers)

    return {
        "filing_id": filing_id,
        "company": company,
        "period_end": period_end.isoformat(),
        "retriever": retriever,
        "fiscal_year_start": fiscal_start.isoformat(),
        "assumptions": [note] if note else [],
        "rows": [_row(q, a) for q, a in zip(questions, answers)],
    }


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _text(value) -> str:
    """One line of text: evidence and reasons can carry newlines from the filing or the model."""
    return " ".join(str(value).split()) if value not in (None, "") else ""


def _qa(row: dict) -> list[str]:
    lines = [f"**Q: {_text(row.get('question')) or _text(row.get('metric'))}**", ""]
    if row.get("status") == "answered":
        lines.append(f"A: {_text(row.get('value_shown'))}")
        if row.get("evidence"):
            lines += ["", f"> {_text(row['evidence'])}", ">", f"> Source: `{_text(row.get('chunk_id'))}`"]
    else:
        reason = _text(row.get("reason")) or "No reason given."
        lines.append(f"A: Not answered. {reason[:1].upper() + reason[1:]}")
    return lines + [""]


def fact_sheet_markdown(sheet: dict) -> str:
    """The sheet as questions and answers: the answered ones, then the ones that need checking and why."""
    lines = [
        f"# Fact sheet: {sheet.get('company') or sheet['filing_id']}",
        "",
        f"- Filing: {sheet['filing_id']}",
        f"- Quarter ended: {sheet.get('period_end', '—')}",
        f"- Retriever: {sheet['retriever']}",
    ]
    lines += [f"- Note: {note}" for note in sheet.get("assumptions", [])]

    answered = [row for row in sheet["rows"] if row.get("status") == "answered"]
    flagged = [row for row in sheet["rows"] if row.get("status") != "answered"]
    lines += ["", f"## Answers ({len(answered)} of {len(sheet['rows'])})", ""]
    if answered:
        for row in answered:
            lines += _qa(row)
    else:
        lines += ["None of the questions could be answered with checked evidence.", ""]
    lines += [f"## Needs checking ({len(flagged)})", ""]
    if flagged:
        for row in flagged:
            lines += _qa(row)
    else:
        lines += ["Nothing: every question was answered and its evidence checked.", ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the fact sheet for one filing.")
    parser.add_argument("--filing-id", required=True, help="e.g. ms-20260930 (reads data/chunks/<id>.jsonl)")
    parser.add_argument("--retriever", choices=RETRIEVERS, default=DEFAULT_RETRIEVER)
    parser.add_argument("--chunks-dir", default=CHUNKS_DIR, help="folder holding <filing-id>.jsonl")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS,
                        help=f"questions sent to the model at once (default {MAX_WORKERS})")
    parser.add_argument("--json", action="store_true", help="print the sheet as JSON instead of Markdown")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    try:
        sheet = fact_sheet(args.filing_id, retriever=args.retriever, chunks_dir=args.chunks_dir,
                           max_workers=args.workers)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not build the fact sheet: {exc}\n")
    print(json.dumps(sheet, indent=2, ensure_ascii=False) if args.json else fact_sheet_markdown(sheet), end="")


if __name__ == "__main__":
    main()
