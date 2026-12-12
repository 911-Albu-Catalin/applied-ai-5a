"""CLI: python -m rag.retrieval <chunks.jsonl> "<question>" [-k N] [-m bm25|dense|bge|hybrid] [--json]"""

import argparse
import json

from . import DEFAULT_TOP_K, METHODS, retrieve


def main() -> None:
    parser = argparse.ArgumentParser(description="Search over one filing's chunks.")
    parser.add_argument("jsonl", help="path to the filing's chunks .jsonl")
    parser.add_argument("question", help="question to search for")
    parser.add_argument("-k", type=int, default=DEFAULT_TOP_K, help=f"number of results (default {DEFAULT_TOP_K})")
    parser.add_argument(
        "-m", "--method", choices=METHODS, default="bm25", help="retrieval method (default bm25)"
    )
    parser.add_argument("--json", action="store_true", help="print results as JSON")
    args = parser.parse_args()

    results = retrieve(args.jsonl, args.question, args.k, args.method)
    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return
    for r in results:
        print(f"#{r['rank']}  {r['chunk_id']}  (score {r['score']:.2f})")
        print(f"    {r['text']}\n")


if __name__ == "__main__":
    main()
