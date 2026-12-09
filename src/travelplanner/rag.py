"""Retrieval over travel knowledge for one trip.

The index holds:
- Wikivoyage / Wikipedia guide sections for the destination (and the country's entry/visa sections abroad)
- your saved preferences and past trips (from memory.py), so plans reflect what you liked before
- your own notes in data/notes/*.md|*.txt

Agents get the top chunks with their ids ("G4") and cite them, so every claim can be traced to a source.

Two retrievers share one interface:
- Retriever        - BM25 keyword search ("visa on arrival", "ferry").
- HybridRetriever  - BM25 + local embeddings in Chroma, merged with Reciprocal Rank Fusion. Finds meaning matches
                     ("somewhere quiet to swim" -> a beach described as calm). Runs locally: no API quota used.
"""

from __future__ import annotations

import hashlib
import logging
import re
import uuid

from rank_bm25 import BM25Okapi

from .schemas import GuideChunk

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-]*")
_STOP = set(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with you your "
    "we they their them i my me who what when where how all any can there here also but not if into than then".split()
)


def tokenize(text: str) -> list[str]:
    return [t.strip("-") for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


class Retriever:
    mode = "BM25 keyword"

    def __init__(self, chunks: list[GuideChunk]):
        if not chunks:
            raise ValueError("Retriever needs at least one chunk")
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(f"{c.source} {c.text}") or ["_"] for c in chunks])

    def rank(self, query: str) -> list[int]:
        scores = self._bm25.get_scores(tokenize(query))
        return [i for i in sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True) if scores[i] > 0]

    def search(self, query: str, k: int = 5) -> list[GuideChunk]:
        hits = [self.chunks[i] for i in self.rank(query)[:k]]
        return hits or self.chunks[:k]

    def context(self, queries: list[str], k_each: int = 3, max_chunks: int = 12) -> str:
        """Top chunks for several queries, de-duplicated, formatted with their ids for citation."""
        seen: dict[str, GuideChunk] = {}
        for q in queries:
            for c in self.search(q, k_each):
                seen.setdefault(c.id, c)
                if len(seen) >= max_chunks:
                    break
        return "\n---\n".join(f"[{c.id}] ({c.source})\n{c.text}" for c in seen.values())


def default_embedding_function():
    from chromadb.utils import embedding_functions

    return embedding_functions.DefaultEmbeddingFunction()  # local ONNX all-MiniLM-L6-v2 (~80 MB, cached)


class HybridRetriever(Retriever):
    """BM25 + dense vectors, fused with Reciprocal Rank Fusion (score = sum 1 / (rrf_k + rank))."""

    mode = "Hybrid (BM25 + embeddings)"

    def __init__(self, chunks: list[GuideChunk], embedding_function=None, rrf_k: int = 60):
        super().__init__(chunks)
        import chromadb
        from chromadb.config import Settings

        self.rrf_k = rrf_k
        client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
        self._col = client.create_collection(
            f"travel_{uuid.uuid4().hex[:12]}",
            embedding_function=embedding_function or default_embedding_function(),
            metadata={"hnsw:space": "cosine"},
        )
        self._col.add(ids=[str(i) for i in range(len(chunks))], documents=[c.text for c in chunks],
                      metadatas=[{"source": c.source} for c in chunks])

    def dense_rank(self, query: str, n: int) -> list[int]:
        res = self._col.query(query_texts=[query], n_results=min(n, len(self.chunks)))
        return [int(i) for i in res["ids"][0]]

    def search(self, query: str, k: int = 5) -> list[GuideChunk]:
        n = max(k * 3, 10)
        fused: dict[int, float] = {}
        for ranking in (self.rank(query)[:n], self.dense_rank(query, n)):
            for pos, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.rrf_k + pos + 1)
        order = sorted(fused, key=fused.get, reverse=True)
        return [self.chunks[i] for i in order[:k]] or self.chunks[:k]


def _key(chunks: list[GuideChunk]) -> str:
    return hashlib.sha256("\x1f".join(f"{c.id}{c.text}" for c in chunks).encode()).hexdigest()


_cache: dict[tuple[str, str], Retriever] = {}


def build_retriever(chunks: list[GuideChunk], mode: str = "hybrid") -> Retriever:
    """Hybrid when possible (falls back to BM25 if the embedding model is unavailable). Cached per chunk set,
    because several agents in one run query the same index."""
    key = (_key(chunks), mode)
    if key in _cache:
        return _cache[key]
    retriever: Retriever | None = None
    if mode == "hybrid":
        try:
            retriever = HybridRetriever(chunks)
        except Exception as e:  # e.g. offline on first run, before the model is cached
            log.warning("Embedding retrieval unavailable (%s); using BM25 only.", e)
    retriever = retriever or Retriever(chunks)
    if len(_cache) > 16:
        _cache.clear()
    _cache[key] = retriever
    return retriever

