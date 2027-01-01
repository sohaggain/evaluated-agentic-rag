import json
import os
import re
import zlib
from collections.abc import Iterator, Sequence

import httpx
import pytest

from agentic_rag.agent import Agent
from agentic_rag.config import Settings
from agentic_rag.llm import LLM
from agentic_rag.search import Library
from agentic_rag.store import Store

DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "postgresql://postgres:postgres@127.0.0.1:5432/rag_test")
ADMIN, READER = "admin-token-for-tests", "reader-token-for-tests"


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class WordEmbedder:
    """Stands in for the real model: texts with the same words get similar vectors."""

    name, dimensions = "words", 256

    def query(self, text: str) -> list[float]:
        vector = [0.001] * self.dimensions
        for word in words(text):
            vector[zlib.crc32(word.encode()) % self.dimensions] += 1
        return vector

    def documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.query(t) for t in texts]


class WordReranker:
    """The share of the query's words that the text contains. Above zero means more than half."""

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        wanted = set(words(query))
        return [len(wanted & set(words(t))) / max(1, len(wanted)) - 0.5 for t in texts]


class Script:
    """A language model that returns prepared replies, and remembers what it was sent."""

    def __init__(self, *replies: object) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, int):
            return httpx.Response(reply)
        content = reply if isinstance(reply, str) else json.dumps(reply)
        usage = {"prompt_tokens": 100, "completion_tokens": 10}
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}], "usage": usage})


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url=DATABASE_URL,
        admin_token=ADMIN,
        read_tokens={READER: ["public"]},
        llm_url="http://model.test/v1",
        ask_seconds=20,
    )


@pytest.fixture
def library(settings: Settings) -> Iterator[Library]:
    store = Store(DATABASE_URL)
    store.pool.open(wait=True)
    with store.pool.connection() as conn:
        conn.execute("DROP TABLE IF EXISTS terms, chunks, documents, settings")
    store.pool.close()
    store = Store(DATABASE_URL)
    library = Library(store, WordEmbedder(), WordReranker(), settings)
    store.open(library.embedder)
    yield library
    store.close()


@pytest.fixture
def agent(library: Library, settings: Settings):
    def make(*replies: object) -> tuple[Agent, Script]:
        script = Script(*replies)
        return Agent(library, LLM(settings, httpx.Client(transport=httpx.MockTransport(script))), settings), script

    return make


def plan(action: str, text: str = "") -> dict:
    fields = {"reasoning": "", "action": action, "look_up": "", "answer": ""}
    return fields | ({action: text} if action in fields else {})


def found(answer: str, *facts: tuple[int, str]) -> dict:
    return {"facts": [{"passage": n, "quote": q} for n, q in facts], "found": bool(answer), "answer": answer}
