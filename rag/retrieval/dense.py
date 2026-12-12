"""Dense (semantic) search: embed chunks and question, rank by cosine similarity."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from .common import DEFAULT_TOP_K, load_chunks

# short name -> (Hugging Face model id, prefix added to queries only)
MODELS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
    # bge expects this instruction on queries (not on passages) for retrieval
    "bge": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "),
}
DEFAULT_MODEL = "minilm"


@lru_cache(maxsize=4)
def _load_model(model_id: str) -> SentenceTransformer:
    return SentenceTransformer(model_id)


class DenseRetriever:
    """Embedding index for one filing. Build once, then call search() per question."""

    def __init__(self, chunks: list[dict], model: str = DEFAULT_MODEL):
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}, choose from {sorted(MODELS)}")
        model_id, self.query_prefix = MODELS[model]
        self.model_name = model
        self.chunks = chunks
        self.chunk_ids = [c["chunk_id"] for c in chunks]
        self.model = _load_model(model_id)
        # same text as BM25 indexes: section heading + chunk text
        passages = [f"{c.get('section', '')}\n{c['text']}".strip() for c in chunks]
        # normalized, so a dot product is cosine similarity; shape (n_chunks, dim)
        self.vectors = self.model.encode(
            passages, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )

    @classmethod
    def from_jsonl(cls, jsonl_path: str | Path, model: str = DEFAULT_MODEL) -> "DenseRetriever":
        return cls(load_chunks(jsonl_path), model)

    def search(self, question: str, k: int = DEFAULT_TOP_K) -> list[dict]:
        """Return the top-k chunks: each is the full chunk record plus its rank and score.

        The whole record is kept (type, section, filing_metadata, ...) because rag.evidence
        needs "type" to read a table row together with its column labels.
        """
        q = self.model.encode(
            self.query_prefix + question, normalize_embeddings=True, convert_to_numpy=True
        )
        scores = self.vectors @ q
        order = np.argsort(-scores)[:k]
        return [
            {**self.chunks[i], "rank": rank, "score": float(scores[i])}
            for rank, i in enumerate(order, 1)
        ]


@lru_cache(maxsize=8)
def _retriever_for(resolved_path: str, model: str) -> DenseRetriever:
    return DenseRetriever.from_jsonl(resolved_path, model)


def get_dense_retriever(jsonl_path: str | Path, model: str = DEFAULT_MODEL) -> DenseRetriever:
    """Index for this filing, embedded the first time it is asked for and reused afterwards."""
    return _retriever_for(str(Path(jsonl_path).resolve()), model)
