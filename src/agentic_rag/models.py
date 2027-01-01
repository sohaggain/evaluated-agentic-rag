"""The two small models for search. They run on the CPU, inside this process."""

from collections.abc import Sequence
from typing import Protocol

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

Vector = list[float]


class Embedder(Protocol):
    name: str
    dimensions: int

    def documents(self, texts: Sequence[str]) -> list[Vector]: ...
    def query(self, text: str) -> Vector: ...


class Reranker(Protocol):
    def scores(self, query: str, texts: Sequence[str]) -> list[float]: ...


class LocalEmbedder:
    def __init__(self, name: str, cache: str | None = None) -> None:
        self.name = name
        self.model = TextEmbedding(name, cache_dir=cache)
        self.dimensions = len(self.query("dimensions"))

    def documents(self, texts: Sequence[str]) -> list[Vector]:
        return [v.tolist() for v in self.model.embed(texts, batch_size=32)]

    def query(self, text: str) -> Vector:
        vector: Vector = next(iter(self.model.query_embed(text))).tolist()
        return vector


class LocalReranker:
    def __init__(self, name: str, cache: str | None = None) -> None:
        self.model = TextCrossEncoder(name, cache_dir=cache)

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self.model.rerank(query, texts)] if texts else []
