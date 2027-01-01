"""One search: by meaning and by words, merged, then read closely by the cross-encoder."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from .config import Settings
from .documents import Chunk, split
from .models import Embedder, Reranker
from .store import Collections, Passage, Store

Method = Literal["vector", "keyword", "hybrid", "rerank"]
METHODS: tuple[Method, ...] = ("vector", "keyword", "hybrid", "rerank")


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


def merge(*rankings: Sequence[int], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion. It needs only the order, so the two searches need no common scale."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


class Library:
    def __init__(self, store: Store, embedder: Embedder, reranker: Reranker, settings: Settings) -> None:
        self.store, self.embedder, self.reranker, self.settings = store, embedder, reranker, settings

    def add(self, collection: str, source: str, title: str, text: str) -> int:
        """Adds or replaces a document. Returns its number of chunks, or 0 if nothing changed."""
        whole = f"{title}\n{text}"
        if self.store.has(collection, source, whole):
            return 0
        chunks: list[Chunk] = split(text)
        labels = [" > ".join(p for p in (title, c.heading) if p) for c in chunks]
        vectors = self.embedder.documents([f"{label}\n{c.body}" for label, c in zip(labels, chunks, strict=True)])
        self.store.put(collection, source, title, whole, chunks, vectors)
        return len(chunks)

    def search(self, query: str, limit: int, collections: Collections = None, method: Method = "rerank") -> list[Hit]:
        s = self.settings
        rankings = []
        if method != "keyword":
            rankings.append(self.store.nearest(self.embedder.query(query), collections, s.candidates))
        if method != "vector":
            rankings.append(self.store.keywords(query, collections, s.candidates))
        merged = merge(*rankings)[: max(s.rerank_top, limit) if method == "rerank" else limit]
        score = dict(merged)
        passages = self.store.passages([i for i, _ in merged])
        if method == "rerank":
            marks = self.reranker.scores(query, [p.full for p in passages])
            score = {p.id: mark for p, mark in zip(passages, marks, strict=True)}
            passages.sort(key=lambda p: -score[p.id])
        return [Hit(p, score[p.id]) for p in passages[:limit]]
