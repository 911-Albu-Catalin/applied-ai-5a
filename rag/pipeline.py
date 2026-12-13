"""Retrieval + extraction for one filing and one question.

    python -m rag.pipeline --filing-id ms-20260930 --retriever bm25 \\
        --question "What were Institutional Securities' net revenues for the three months ended September 30, 2026?"

--retriever picks the search: bm25 (keywords, the default), dense (MiniLM embeddings), bge
(bge-small embeddings), hybrid (BM25 + MiniLM) or none (the rule-based baseline in
rag/baseline.py: no search, no LLM). Pass --chunk-ids to skip retrieval and give
the model exactly those chunks (useful for demos and for testing extraction on its own).
Pass --vote to extract twice, the second time with the chunks reversed (and with --vote-model,
another model), and answer only when both runs give the same value and chunk_id.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag import baseline
from rag.extraction import LLM, ChatModel, extract, extract_with_vote
from rag.retrieval import DEFAULT_TOP_K, METHODS, get_retriever, retrieve

CHUNKS_DIR = Path(__file__).resolve().parents[1] / "data" / "chunks"
DEFAULT_RETRIEVER = "bm25"
# "none" is the baseline without an LLM (rag/baseline.py): it scans every table row itself.
RETRIEVERS = (*METHODS, "none")


def check_retriever(retriever: str) -> None:
    """Raise a clear ValueError for a retriever the pipeline cannot run."""
    if retriever not in RETRIEVERS:
        raise ValueError(f"unknown retriever {retriever!r}: choose from {', '.join(RETRIEVERS)}")


def chunks_path(filing_id: str, chunks_dir: str | Path = CHUNKS_DIR) -> Path:
    path = Path(chunks_dir) / f"{filing_id}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"No chunks for filing {filing_id!r}: expected {path}")
    return path


def company_name(filing_id: str, chunks_dir: str | Path = CHUNKS_DIR) -> str:
    """Company name from the filing metadata the chunker stores on every record."""
    for chunk in get_retriever(chunks_path(filing_id, chunks_dir)).chunks:
        name = (chunk.get("filing_metadata") or {}).get("company_name")
        if name:
            return name
    raise ValueError(f"No filing_metadata.company_name in the chunks for {filing_id!r}")


def chunks_by_id(filing_id: str, chunk_ids: list[str], chunks_dir: str | Path = CHUNKS_DIR) -> list[dict]:
    index = {c["chunk_id"]: c for c in get_retriever(chunks_path(filing_id, chunks_dir)).chunks}
    unknown = [cid for cid in chunk_ids if cid not in index]
    if unknown:
        raise KeyError(f"Unknown chunk ids for {filing_id}: {', '.join(unknown)}")
    return [index[cid] for cid in chunk_ids]


def answer_question(
    filing_id: str,
    question: str,
    retriever: str = DEFAULT_RETRIEVER,
    k: int = DEFAULT_TOP_K,
    chunk_ids: list[str] | None = None,
    chunks_dir: str | Path = CHUNKS_DIR,
    llm: LLM | None = None,
    vote: bool = False,
    vote_llm: LLM | None = None,
) -> dict:
    """Run the pipeline. Returns the ids of the chunks given to the model and the validated answer.

    retriever is one of RETRIEVERS. With chunk_ids, retrieval is skipped and "retriever" in
    the result is None. retriever="none" runs the baseline over the whole filing (no LLM;
    k, chunk_ids and llm are ignored) and lists its top candidate rows as retrieved_chunk_ids.
    With vote, the extraction runs twice (see rag.extraction.extract_with_vote) and the result
    also holds both runs' answers in "votes"; votes[0] is what the pipeline would have answered
    without voting.
    """
    check_retriever(retriever)
    if retriever == "none":
        all_chunks = get_retriever(chunks_path(filing_id, chunks_dir)).chunks
        return baseline.answer(filing_id, question, all_chunks)
    if chunk_ids:
        chunks = chunks_by_id(filing_id, chunk_ids, chunks_dir)
    else:
        chunks = retrieve(chunks_path(filing_id, chunks_dir), question, k, method=retriever)
    company = company_name(filing_id, chunks_dir)
    votes = None
    if vote:
        answer, votes = extract_with_vote(company, question, chunks, llm=llm, vote_llm=vote_llm)
    else:
        answer = extract(company, question, chunks, llm=llm)
    result = {
        "filing_id": filing_id,
        "question": question,
        "retriever": None if chunk_ids else retriever,
        "retrieved_chunk_ids": [c["chunk_id"] for c in chunks],
        "answer": answer,
    }
    if votes is not None:
        result["votes"] = votes
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer a question about one filing, citing its evidence.")
    parser.add_argument("--filing-id", required=True, help="e.g. ms-20260930 (reads data/chunks/<id>.jsonl)")
    parser.add_argument("--question", required=True)
    parser.add_argument("--retriever", choices=RETRIEVERS, default=DEFAULT_RETRIEVER,
                        help=f"search method (default {DEFAULT_RETRIEVER})")
    parser.add_argument("-k", type=int, default=DEFAULT_TOP_K, help=f"chunks to retrieve (default {DEFAULT_TOP_K})")
    parser.add_argument("--chunk-ids", nargs="+", help="skip retrieval and use exactly these chunks")
    parser.add_argument("--chunks-dir", default=CHUNKS_DIR, help="folder holding <filing-id>.jsonl")
    parser.add_argument("--show-chunks", action="store_true", help="also print the chunks given to the model")
    parser.add_argument("--vote", action="store_true",
                        help="extract twice (chunks reversed the second time); answer only if both runs agree")
    parser.add_argument("--vote-model", help="with --vote, the model for the second run (default: the same model)")
    args = parser.parse_args()
    try:
        check_retriever(args.retriever)
    except ValueError as e:
        parser.error(str(e))
    if args.vote_model and not args.vote:
        parser.error("--vote-model needs --vote")

    result = answer_question(args.filing_id, args.question, retriever=args.retriever, k=args.k,
                             chunk_ids=args.chunk_ids, chunks_dir=args.chunks_dir, vote=args.vote,
                             vote_llm=ChatModel(args.vote_model) if args.vote_model else None)

    # Context goes to stderr so stdout stays pure JSON (pipeable into jq or a file).
    source = "given" if args.chunk_ids else f"retrieved by {result['retriever']}"
    print(f"Chunks {source} ({len(result['retrieved_chunk_ids'])}):", file=sys.stderr)
    for chunk in chunks_by_id(args.filing_id, result["retrieved_chunk_ids"], args.chunks_dir):
        print(f"  - {chunk['chunk_id']}", file=sys.stderr)
        if args.show_chunks:
            print("      " + chunk["text"].replace("\n", "\n      "), file=sys.stderr)
    if args.vote:
        for number, answer in enumerate(result["votes"], 1):
            print(f"Run {number}: {answer['status']} {answer['value_shown'] or answer['reason']}"
                  f"{' from ' + answer['chunk_id'] if answer['chunk_id'] else ''}", file=sys.stderr)
    print(json.dumps(result["answer"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
