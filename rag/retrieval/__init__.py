"""Retrieval over one filing's chunks."""

from pathlib import Path

from .bm25 import BM25Retriever, get_retriever, tokenize
from .common import DEFAULT_TOP_K, load_chunks

# "bm25" or a dense model short name from dense.MODELS
METHODS = ("bm25", "minilm", "bge")


def retrieve(
    jsonl_path: str | Path, question: str, k: int = DEFAULT_TOP_K, method: str = "bm25"
) -> list[dict]:
    """Top-k chunks from one filing's chunk file for a question.

    method: "bm25" (keywords), "minilm" or "bge" (dense, embedding models).
    """
    if method == "bm25":
        return get_retriever(jsonl_path).search(question, k)
    if method in METHODS:
        # imported here so BM25 works without sentence-transformers/torch installed
        from .dense import get_dense_retriever

        return get_dense_retriever(jsonl_path, method).search(question, k)
    raise ValueError(f"unknown method {method!r}, choose from {METHODS}")


__all__ = [
    "DEFAULT_TOP_K",
    "METHODS",
    "BM25Retriever",
    "get_retriever",
    "load_chunks",
    "retrieve",
    "tokenize",
]
