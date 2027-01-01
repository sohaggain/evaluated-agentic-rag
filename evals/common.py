"""Loads the test and the passages. Needs RAG_DATABASE_URL to point to an empty database."""

import gzip
import json
import os
from pathlib import Path
from typing import Any

from agentic_rag.config import Settings
from agentic_rag.documents import Chunk
from agentic_rag.models import LocalEmbedder, LocalReranker
from agentic_rag.search import Library
from agentic_rag.store import Store

DATA = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent / "results"


def questions(split: str) -> list[dict[str, Any]]:
    with open(DATA / "questions.jsonl") as f:
        return [q for q in map(json.loads, f) if q["split"] == split]


def library() -> Library:
    os.environ.setdefault("RAG_ADMIN_TOKEN", "not-used-by-the-evaluation")
    settings = Settings()  # type: ignore[call-arg]
    embedder = LocalEmbedder(settings.embedding_model, settings.model_cache)
    store = Store(settings.database_url.get_secret_value())
    store.open(embedder)
    with gzip.open(DATA / "passages.jsonl.gz", "rt") as f:
        passages = [json.loads(line) for line in f]
    if len(store.documents(["musique"])) == 0:
        vectors = embedder.documents([f"{p['title']}\n{p['text']}" for p in passages])
        for p, v in zip(passages, vectors, strict=True):
            store.put("musique", p["id"], p["title"], p["text"], [Chunk("", p["text"])], [v])
        with store.pool.connection() as conn:
            conn.execute("ANALYZE")
    return Library(store, embedder, LocalReranker(settings.rerank_model, settings.model_cache), settings)
