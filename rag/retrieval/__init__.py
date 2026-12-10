"""Retrieval over one filing's chunks."""

from pathlib import Path

from .bm25 import BM25Retriever, get_retriever, tokenize
from .common import DEFAULT_TOP_K, load_chunks

# method name -> dense.MODELS key; "dense" is the default embedding model (MiniLM),
# "bge" is kept as an optional extra for the model comparison
DENSE_METHODS = {"dense": "minilm", "bge": "bge"}
METHODS = ("bm25", *DENSE_METHODS)


def retrieve(
    jsonl_path: str | Path, question: str, k: int = DEFAULT_TOP_K, method: str = "bm25"
) -> list[dict]:
    """Top-k chunks from one filing's chunk file for a question.

    method: "bm25" (keywords), "dense" (MiniLM embeddings) or "bge" (bge-small embeddings).
    """
    if method == "bm25":
        return get_retriever(jsonl_path).search(question, k)
    if method in DENSE_METHODS:
        # imported here so BM25 works without sentence-transformers/torch installed
        from .dense import get_dense_retriever

        return get_dense_retriever(jsonl_path, DENSE_METHODS[method]).search(question, k)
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
