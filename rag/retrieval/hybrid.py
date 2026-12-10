"""Hybrid search: fuse BM25 and dense rankings with Reciprocal Rank Fusion (RRF).

Each chunk scores sum(1 / (RRF_K + rank)) over the rankings it appears in.
RRF only uses ranks, so BM25 and cosine scores need no normalisation.
"""

from functools import lru_cache
from pathlib import Path

from .bm25 import BM25Retriever, get_retriever
from .common import DEFAULT_TOP_K
from .dense import DEFAULT_MODEL, DenseRetriever, get_dense_retriever

RRF_K = 60  # standard constant from Cormack et al. (2009); damps the weight of top ranks
CANDIDATES = 50  # how many results to take from each retriever before fusing


class HybridRetriever:
    """BM25 + dense index for one filing. Build once, then call search() per question."""

    def __init__(
        self,
        bm25: BM25Retriever,
        dense: DenseRetriever,
        candidates: int = CANDIDATES,
        rrf_k: int = RRF_K,
    ):
        self.bm25 = bm25
        self.dense = dense
        self.candidates = candidates
        self.rrf_k = rrf_k

    @classmethod
    def from_jsonl(cls, jsonl_path: str | Path, model: str = DEFAULT_MODEL) -> "HybridRetriever":
        # reuse the cached per-filing indexes instead of building new ones
        return cls(get_retriever(jsonl_path), get_dense_retriever(jsonl_path, model))

    def search(self, question: str, k: int = DEFAULT_TOP_K) -> list[dict]:
        """Return the top-k chunks as dicts with rank, chunk_id, score (fused) and original text."""
        fused: dict[str, float] = {}
        texts: dict[str, str] = {}
        for retriever in (self.bm25, self.dense):
            for r in retriever.search(question, self.candidates):
                fused[r["chunk_id"]] = fused.get(r["chunk_id"], 0.0) + 1.0 / (self.rrf_k + r["rank"])
                texts[r["chunk_id"]] = r["text"]
        # stable sort: equal scores keep first-seen order (BM25 before dense)
        order = sorted(fused, key=fused.__getitem__, reverse=True)[:k]
        return [
            {"rank": rank, "chunk_id": cid, "score": fused[cid], "text": texts[cid]}
            for rank, cid in enumerate(order, 1)
        ]


@lru_cache(maxsize=8)
def _retriever_for(resolved_path: str, model: str) -> HybridRetriever:
    return HybridRetriever.from_jsonl(resolved_path, model)


def get_hybrid_retriever(jsonl_path: str | Path, model: str = DEFAULT_MODEL) -> HybridRetriever:
    """Index for this filing, built the first time it is asked for and reused afterwards."""
    return _retriever_for(str(Path(jsonl_path).resolve()), model)
