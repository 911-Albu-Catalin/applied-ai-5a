"""Score the pipeline on an answer key.

    python -m evaluation.score --split test --retriever bm25 [--limit N]
    python -m evaluation.score --rescore evaluation/results/test-bm25-20261210-153000.jsonl

A run asks the pipeline every question of evaluation/answer_keys/<split>.jsonl (through
evaluation.run.run_questions) and saves one line per question to
evaluation/results/<split>-<retriever>-<timestamp>.jsonl, holding the answer key record and
the pipeline's prediction. --rescore recomputes the metrics from such a file without calling
the pipeline or the LLM again. Both print two tables, one for all questions and one for the
questions with used_in_development == false, and save them next to the predictions as .md.

A question is correct when the answer is "answered" with value_usd equal to the expected value,
or when it is "check_by_hand" on an unanswerable question ("answerable": false in the key; a
missing field means answerable).

    Accuracy           correct / all questions
    Precision          correct answers / answered
    Coverage           answered / all questions
    Citation validity  answers whose chunk_id is among the retrieved chunks, whose evidence is
                       quoted from that chunk and parses back to value_usd / answered
    Hit@5              answerable questions where one of the first five retrieved chunks contains
                       the expected value as a filing prints it (in millions or thousands, with
                       commas) / answerable questions. Skipped for retriever "none" when nothing
                       was retrieved. An approximation: the answer key has no gold chunk ids.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from functools import partial
from pathlib import Path

from evaluation.run import run_questions
from rag.evidence import normalize_text, parse_evidence
from rag.extraction import ANSWERED, CHECK_BY_HAND
from rag.pipeline import CHUNKS_DIR, RETRIEVERS, answer_question, check_retriever
from rag.retrieval import load_chunks

EVALUATION_DIR = Path(__file__).resolve().parent
ANSWER_KEYS_DIR = EVALUATION_DIR / "answer_keys"
RESULTS_DIR = EVALUATION_DIR / "results"
SPLITS = ("dev", "test")
HIT_K = 5


# ---------------------------------------------------------------------------
# Judging one question
# ---------------------------------------------------------------------------

@dataclass
class Judgement:
    answerable: bool
    answered: bool
    correct: bool
    citation_valid: bool | None  # None when the question was not answered
    hit: bool | None  # None when hit@5 does not apply
    unseen: bool  # used_in_development == false


class ChunkStore:
    """Chunks by filing and chunk id, read from data/chunks once per filing."""

    def __init__(self, chunks_dir: str | Path = CHUNKS_DIR):
        self.chunks_dir = Path(chunks_dir)
        self.filings: dict[str, dict[str, dict]] = {}

    def get(self, filing_id: str, chunk_id: str) -> dict | None:
        if filing_id not in self.filings:
            chunks = load_chunks(self.chunks_dir / f"{filing_id}.jsonl")
            self.filings[filing_id] = {c["chunk_id"]: c for c in chunks}
        return self.filings[filing_id].get(chunk_id)


def is_answerable(key: dict) -> bool:
    return key.get("answerable") is not False


def expected_usd(key: dict) -> Decimal:
    value = key.get("expected_value")
    if value is None:
        raise ValueError(f"{key.get('question_id')}: answerable question without expected_value")
    return Decimal(str(value))


def same_amount(value_usd, expected: Decimal) -> bool:
    return isinstance(value_usd, (int, float)) and not isinstance(value_usd, bool) \
        and Decimal(value_usd) == expected


def shown_forms(expected: Decimal) -> list[str]:
    """The expected value as a filing prints it: in millions and in thousands, with commas.

    5420000000 -> ["5,420", "5,420,000"]; 347968000 -> ["347,968"] (not whole millions).
    """
    amount = abs(expected)
    return [f"{int(amount / scale):,}" for scale in (10**6, 10**3)
            if amount >= scale and amount % scale == 0]


def contains_number(text: str, number: str) -> bool:
    """True if `number` stands on its own in `text`: "5,420" is not in "$15,420" or "5,420.5"."""
    return re.search(rf"(?<![\d,.]){re.escape(number)}(?!\d|[,.]\d)", text) is not None


def citation_valid(answer: dict, retrieved: list[str], filing_id: str, store: ChunkStore) -> bool:
    chunk_id = answer.get("chunk_id")
    evidence = answer.get("evidence") or ""
    if chunk_id not in retrieved:
        return False
    chunk = store.get(filing_id, chunk_id)
    if chunk is None or normalize_text(evidence) not in normalize_text(chunk["text"]):
        return False
    parsed = parse_evidence(evidence, chunk)
    return parsed is not None and parsed["value_usd"] == answer.get("value_usd")


def retrieval_hit(expected: Decimal, retrieved: list[str], filing_id: str, store: ChunkStore) -> bool | None:
    forms = shown_forms(expected)
    if not forms:
        return None  # not a whole number of thousands: no printed form to look for
    for chunk_id in retrieved[:HIT_K]:
        chunk = store.get(filing_id, chunk_id)
        if chunk and any(contains_number(chunk["text"], form) for form in forms):
            return True
    return False


def judge(key: dict, prediction: dict, store: ChunkStore) -> Judgement:
    answer = prediction.get("answer") or {}
    retrieved = prediction.get("retrieved_chunk_ids") or []
    filing_id = key["filing_id"]
    answerable = is_answerable(key)
    answered = answer.get("status") == ANSWERED

    if answerable:
        expected = expected_usd(key)
        correct = answered and same_amount(answer.get("value_usd"), expected)
    else:
        correct = answer.get("status") == CHECK_BY_HAND

    if not answerable or (prediction.get("retriever") == "none" and not retrieved):
        hit = None
    else:
        hit = retrieval_hit(expected, retrieved, filing_id, store)

    return Judgement(
        answerable=answerable,
        answered=answered,
        correct=correct,
        citation_valid=citation_valid(answer, retrieved, filing_id, store) if answered else None,
        hit=hit,
        unseen=key.get("used_in_development") is False,
    )


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def metrics(judgements: list[Judgement]) -> list[tuple[str, int, int]]:
    """(name, count, out of) for every metric."""
    answered = [j for j in judgements if j.answered]
    eligible = [j for j in judgements if j.hit is not None]
    return [
        ("Accuracy", sum(j.correct for j in judgements), len(judgements)),
        ("Precision", sum(j.correct for j in answered), len(answered)),
        ("Coverage", len(answered), len(judgements)),
        ("Citation validity", sum(bool(j.citation_valid) for j in answered), len(answered)),
        (f"Hit@{HIT_K}", sum(bool(j.hit) for j in eligible), len(eligible)),
    ]


def table(title: str, judgements: list[Judgement]) -> str:
    answerable = sum(j.answerable for j in judgements)
    lines = [
        f"## {title}",
        "",
        f"n = {len(judgements)} ({answerable} answerable, {len(judgements) - answerable} unanswerable)",
        "",
        "| Metric | Count | Rate |",
        "| --- | ---: | ---: |",
    ]
    for name, count, total in metrics(judgements):
        rate = f"{100 * count / total:.1f}%" if total else "n/a"
        lines.append(f"| {name} | {count} / {total} | {rate} |")
    return "\n".join(lines)


def report(records: list[dict], name: str, store: ChunkStore | None = None) -> str:
    store = store or ChunkStore()
    judgements = [judge(r["key"], r["prediction"], store) for r in records]
    return "\n\n".join([
        f"# Scores for {name}",
        table("All questions", judgements),
        table("Not used in development (used_in_development == false)", [j for j in judgements if j.unseen]),
    ]) + "\n"


# ---------------------------------------------------------------------------
# Running and rescoring
# ---------------------------------------------------------------------------

def pipeline_for(retriever: str):
    """answer_question with this retriever; stops before the run if the pipeline cannot use it."""
    try:
        check_retriever(retriever)
    except ValueError as e:
        raise SystemExit(f"--retriever {retriever}: {e}")
    return partial(answer_question, retriever=retriever)


def run(split: str, retriever: str, limit: int | None = None, pipeline=None,
        answer_keys_dir: Path = ANSWER_KEYS_DIR, results_dir: Path = RESULTS_DIR) -> Path:
    """Ask the pipeline every question of the split; save and return the predictions file."""
    lines = [line for line in (Path(answer_keys_dir) / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()]
    if limit is not None:
        lines = lines[:limit]
    keys = {}
    for line in lines:
        key = json.loads(line)
        if key["question_id"] in keys:
            raise ValueError(f"duplicate question_id {key['question_id']} in the {split} answer key")
        keys[key["question_id"]] = key
    pipeline = pipeline or pipeline_for(retriever)

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{split}-{retriever}-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for number, (question_id, prediction) in enumerate(run_questions(lines, pipeline), 1):
            record = {"question_id": question_id, "key": keys[question_id], "prediction": prediction}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()  # a crash later in the run keeps the questions already answered
            status = (prediction.get("answer") or {}).get("status")
            print(f"[{number}/{len(lines)}] {question_id}: {status}", file=sys.stderr)
    return path


def read_results(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_file(path: Path, store: ChunkStore | None = None) -> str:
    """Score a predictions file, save the tables next to it as .md, and return them."""
    path = Path(path)
    text = report(read_results(path), path.stem, store)
    path.with_suffix(".md").write_text(text, encoding="utf-8", newline="\n")
    return text


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the pipeline on an answer key.")
    parser.add_argument("--split", choices=SPLITS, help="answer key to run: evaluation/answer_keys/<split>.jsonl")
    parser.add_argument("--retriever", choices=RETRIEVERS, default="bm25")
    parser.add_argument("--limit", type=positive_int, help="only the first N questions")
    parser.add_argument("--rescore", type=Path, metavar="FILE",
                        help="recompute the scores of a saved predictions file, without calling the LLM")
    args = parser.parse_args()

    if args.rescore:
        if args.split or args.limit:
            parser.error("--rescore takes no --split or --limit: the file already holds the questions")
        path = args.rescore
    elif args.split:
        path = run(args.split, args.retriever, args.limit)
        print(f"Saved predictions to {path}", file=sys.stderr)
    else:
        parser.error("give --split to run the pipeline, or --rescore FILE")
    print(score_file(path))
    print(f"Saved scores to {path.with_suffix('.md')}", file=sys.stderr)


if __name__ == "__main__":
    main()
