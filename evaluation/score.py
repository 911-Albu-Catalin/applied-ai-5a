"""Score the pipeline on an answer key.

    python -m evaluation.score --split test --retriever bm25 [--limit N]
    python -m evaluation.score --rescore evaluation/results/test-bm25-20261210-153000.jsonl
    python -m evaluation.score --split test --retriever bm25 --vote [--vote-model MODEL]

A run asks the pipeline every question of evaluation/answer_keys/<split>.jsonl (through
evaluation.run.run_questions) and saves one line per question to
evaluation/results/<split>-<retriever>-<timestamp>.jsonl, holding the answer key record and
the pipeline's prediction. --rescore recomputes the metrics from such a file without calling
the pipeline or the LLM again. Both print two tables, one for all questions and one for the
questions with used_in_development == false, and save them next to the predictions as .md.

A question is correct when the answer is "answered" with the expected value in the key's unit,
or when it is "check_by_hand" on an unanswerable question ("answerable": false in the key; a
missing field means answerable).

    Accuracy           correct / all questions
    Precision          correct answers / answered
    Coverage           answered / all questions
    Citation validity  answers whose chunk_id is among the retrieved chunks, whose evidence is
                       quoted from that chunk and parses back to the answer in its unit / answered
    Hit@5              answerable questions where one of the first five retrieved chunks contains
                       the expected value as a filing prints it (scaled totals or unscaled EPS)
                       / answerable questions. Skipped for retriever "none" when nothing
                       was retrieved. An approximation: the answer key has no gold chunk ids.
    Hit@20             the same over the first 20 retrieved chunks, which is all the LLM is given
                       (rag.retrieval.DEFAULT_TOP_K). Runs saved with k=5 can only score 5 here.

With --vote, the pipeline extracts twice (the second time with the chunks reversed, and with
--vote-model on another model) and answers only when both runs give the same value and
chunk_id. The predictions then keep both runs, so the report also compares precision and
coverage without voting (run 1 alone, i.e. the normal pipeline), run 2 alone and with voting,
and counts the answers voting dropped. The file is named <split>-<retriever>-vote-<timestamp>.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from functools import partial
from pathlib import Path

from evaluation.run import run_questions
from rag.evidence import EPS_UNIT, normalize_text, parse_evidence, parsed_amount
from rag.extraction import ANSWERED, CHECK_BY_HAND, ChatModel
from rag.pipeline import CHUNKS_DIR, RETRIEVERS, answer_question, check_retriever
from rag.retrieval import DEFAULT_TOP_K, load_chunks

EVALUATION_DIR = Path(__file__).resolve().parent
ANSWER_KEYS_DIR = EVALUATION_DIR / "answer_keys"
RESULTS_DIR = EVALUATION_DIR / "results"
SPLITS = ("dev", "test")
HIT_K = 5
HIT_K_WIDE = DEFAULT_TOP_K  # every chunk the LLM sees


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
    hit_wide: bool | None = None  # hit over the first HIT_K_WIDE chunks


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


def expected_amount(key: dict) -> Decimal:
    value = key.get("expected_value")
    if value is None:
        raise ValueError(f"{key.get('question_id')}: answerable question without expected_value")
    return Decimal(str(value))


def same_amount(answer: dict, expected: Decimal, unit: str) -> bool:
    if answer.get("unit", "USD") != unit:
        return False
    if unit == EPS_UNIT:
        value = answer.get("value")
        if not isinstance(value, str) or answer.get("value_usd") is not None:
            return False
        try:
            number = Decimal(value)
        except InvalidOperation:
            return False
        return number.is_finite() and number == expected
    value = answer.get("value_usd")
    return (unit == "USD" and isinstance(value, (int, float)) and not isinstance(value, bool)
            and Decimal(value) == expected)


def shown_forms(expected: Decimal) -> list[str]:
    """The expected value as a filing prints it: in millions and in thousands, with commas.

    5420000000 -> ["5,420", "5,420,000"]; 347968000 -> ["347,968"] (not whole millions).
    """
    amount = abs(expected)
    return [f"{int(amount / scale):,}" for scale in (10**6, 10**3)
            if amount >= scale and amount % scale == 0]


def contains_number(text: str, number: str, *, allow_trailing_zeros=False) -> bool:
    """True if `number` stands on its own in `text`: "5,420" is not in "$15,420" or "5,420.5"."""
    pattern = re.escape(number)
    if allow_trailing_zeros:
        pattern += r"0*" if "." in number else r"(?:\.0+)?"
    return re.search(rf"(?<![\d,.]){pattern}(?!\d|[,.]\d)", text) is not None


def citation_valid(answer: dict, retrieved: list[str], filing_id: str, store: ChunkStore, unit="USD") -> bool:
    chunk_id = answer.get("chunk_id")
    evidence = answer.get("evidence") or ""
    if chunk_id not in retrieved:
        return False
    chunk = store.get(filing_id, chunk_id)
    if chunk is None or normalize_text(evidence) not in normalize_text(chunk["text"]):
        return False
    parsed = parse_evidence(evidence, chunk, diluted_eps=unit == EPS_UNIT)
    return parsed is not None and same_amount(answer, parsed_amount(parsed), unit)


def retrieval_hit(expected: Decimal, retrieved: list[str], filing_id: str, store: ChunkStore, unit="USD",
                  k: int = HIT_K) -> bool | None:
    if unit == EPS_UNIT:
        # 2.8 and 2.80 represent the same per-share amount in a filing.
        amount = format(abs(expected), "f")
        if "." in amount:
            amount = amount.rstrip("0").rstrip(".")
        forms = [amount]
    else:
        forms = shown_forms(expected)
        if not forms:
            return None
    for chunk_id in retrieved[:k]:
        chunk = store.get(filing_id, chunk_id)
        if chunk and any(contains_number(chunk["text"], form, allow_trailing_zeros=unit == EPS_UNIT)
                         for form in forms):
            return True
    return False


def judge(key: dict, prediction: dict, store: ChunkStore) -> Judgement:
    answer = prediction.get("answer") or {}
    retrieved = prediction.get("retrieved_chunk_ids") or []
    filing_id = key["filing_id"]
    answerable = is_answerable(key)
    answered = answer.get("status") == ANSWERED
    unit = key.get("unit", "USD")

    if answerable:
        expected = expected_amount(key)
        correct = answered and same_amount(answer, expected, unit)
    else:
        correct = answer.get("status") == CHECK_BY_HAND

    if not answerable or (prediction.get("retriever") == "none" and not retrieved):
        hit = hit_wide = None
    else:
        hit = retrieval_hit(expected, retrieved, filing_id, store, unit)
        hit_wide = retrieval_hit(expected, retrieved, filing_id, store, unit, k=HIT_K_WIDE)

    return Judgement(
        answerable=answerable,
        answered=answered,
        correct=correct,
        citation_valid=citation_valid(answer, retrieved, filing_id, store, unit) if answered else None,
        hit=hit,
        hit_wide=hit_wide,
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
        (f"Hit@{HIT_K_WIDE}", sum(bool(j.hit_wide) for j in eligible), len(eligible)),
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


UNSEEN_TITLE = "Not used in development (used_in_development == false)"
VOTING_COLUMNS = ("Run 1 alone (no voting)", "Run 2 alone (reversed chunks)", "With voting")


def run_alone(prediction: dict, number: int) -> dict:
    """The prediction as if the pipeline had stopped after one run of a voting pipeline."""
    return {**prediction, "answer": prediction["votes"][number]}


def rate(count: int, total: int) -> str:
    return f"{count} / {total} ({100 * count / total:.1f}%)" if total else f"{count} / {total} (n/a)"


def voting_table(title: str, records: list[dict], store: ChunkStore) -> str:
    """Precision, coverage and accuracy per run and with voting, and what voting dropped."""
    columns = [[judge(r["key"], run_alone(r["prediction"], 0), store) for r in records],
               [judge(r["key"], run_alone(r["prediction"], 1), store) for r in records],
               [judge(r["key"], r["prediction"], store) for r in records]]
    lines = [f"## {title}", "", f"n = {len(records)}", "",
             "| Metric | " + " | ".join(VOTING_COLUMNS) + " |", "| --- |" + " ---: |" * len(VOTING_COLUMNS)]
    scores = [{name: (count, total) for name, count, total in metrics(judgements)} for judgements in columns]
    for name in ("Precision", "Coverage", "Accuracy"):
        lines.append(f"| {name} | " + " | ".join(rate(*column[name]) for column in scores) + " |")

    first, _, voted = columns
    dropped = [f for f, v in zip(first, voted) if f.answered and not v.answered]
    right = sum(j.correct for j in dropped)
    lines += ["", f"Voting turned {len(dropped)} of run 1's {sum(j.answered for j in first)} answers into "
                  f"check_by_hand: {len(dropped) - right} wrong answers caught, {right} right answers lost."]
    return "\n".join(lines)


def report(records: list[dict], name: str, store: ChunkStore | None = None) -> str:
    store = store or ChunkStore()
    judgements = [judge(r["key"], r["prediction"], store) for r in records]
    sections = [
        f"# Scores for {name}",
        table("All questions", judgements),
        table(UNSEEN_TITLE, [j for j in judgements if j.unseen]),
    ]
    voted = [r for r in records if "votes" in r["prediction"]]
    if voted:
        unseen = [r for r in voted if r["key"].get("used_in_development") is False]
        sections += ["# Agreement voting: without and with",
                     voting_table("All questions", voted, store),
                     voting_table(UNSEEN_TITLE, unseen, store)]
    return "\n\n".join(sections) + "\n"


# ---------------------------------------------------------------------------
# Running and rescoring
# ---------------------------------------------------------------------------

def pipeline_for(retriever: str, vote: bool = False, vote_model: str | None = None):
    """answer_question with this retriever; stops before the run if the pipeline cannot use it."""
    try:
        check_retriever(retriever)
    except ValueError as e:
        raise SystemExit(f"--retriever {retriever}: {e}")
    if not vote:
        return partial(answer_question, retriever=retriever)
    # One connection per model for the whole run, instead of one per question.
    llm = ChatModel()
    vote_llm = ChatModel(vote_model) if vote_model else None
    return partial(answer_question, retriever=retriever, vote=True, llm=llm, vote_llm=vote_llm)


def run(split: str, retriever: str, limit: int | None = None, pipeline=None,
        answer_keys_dir: Path = ANSWER_KEYS_DIR, results_dir: Path = RESULTS_DIR, vote: bool = False,
        vote_model: str | None = None) -> Path:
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
    pipeline = pipeline or pipeline_for(retriever, vote, vote_model)

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{split}-{retriever}{'-vote' if vote else ''}-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for number, (question_id, prediction) in enumerate(run_questions(lines, pipeline), 1):
            record = {"question_id": question_id, "key": keys[question_id], "prediction": prediction}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()  # a crash later in the run keeps the questions already answered
            status = (prediction.get("answer") or {}).get("status")
            if "votes" in prediction:
                status += f" (runs: {', '.join(v['status'] for v in prediction['votes'])})"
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
    parser.add_argument("--vote", action="store_true",
                        help="extract twice (chunks reversed the second time) and answer only if both runs agree")
    parser.add_argument("--vote-model", help="with --vote, the model for the second run (default: the same model)")
    parser.add_argument("--rescore", type=Path, metavar="FILE",
                        help="recompute the scores of a saved predictions file, without calling the LLM")
    args = parser.parse_args()

    if args.rescore:
        if args.split or args.limit or args.vote or args.vote_model:
            parser.error("--rescore takes no --split, --limit or --vote: the file already holds the answers")
        path = args.rescore
    elif args.split:
        if args.vote_model and not args.vote:
            parser.error("--vote-model needs --vote")
        path = run(args.split, args.retriever, args.limit, vote=args.vote, vote_model=args.vote_model)
        print(f"Saved predictions to {path}", file=sys.stderr)
    else:
        parser.error("give --split to run the pipeline, or --rescore FILE")
    print(score_file(path))
    print(f"Saved scores to {path.with_suffix('.md')}", file=sys.stderr)


if __name__ == "__main__":
    main()
