"""The HTTP API and the page to ask questions on."""

import contextlib
import hmac
import logging
import secrets
import threading
from collections.abc import AsyncIterator
from dataclasses import asdict
from importlib.resources import files
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from psycopg import OperationalError
from psycopg_pool import PoolTimeout
from pydantic import BaseModel, Field

from .agent import Agent
from .config import Settings, get_settings
from .documents import Unreadable, read
from .llm import LLM
from .models import LocalEmbedder, LocalReranker
from .search import Library, Method
from .store import Collections, Store

log = logging.getLogger("agentic_rag")
ASKED = Counter("rag_answers_total", "Answers by status", ["status"])
SECONDS = Histogram("rag_answer_seconds", "Time to answer", buckets=(0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300))
TOKENS = Counter("rag_llm_tokens_total", "Language model tokens", ["direction"])
NAME = r"^[\w.-]{1,64}$"


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    collections: list[str] | None = Field(None, max_length=50)


class Query(Question):
    limit: int = Field(10, ge=1, le=50)
    method: Method = "rerank"


class Text(BaseModel):
    source: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1)
    title: str | None = Field(None, max_length=300)
    collection: str = Field("public", pattern=NAME)


def build(settings: Settings) -> tuple[Library, Agent]:
    embedder = LocalEmbedder(settings.embedding_model, settings.model_cache)
    reranker = LocalReranker(settings.rerank_model, settings.model_cache)
    library = Library(Store(settings.database_url.get_secret_value()), embedder, reranker, settings)
    return library, Agent(library, LLM(settings) if settings.llm_url else None, settings)


def reader(request: Request) -> Collections:
    """The collections this token may read. The database applies them, so no prompt can widen them."""
    settings: Settings = request.app.state.settings
    token = request.headers.get("Authorization", "").removeprefix("Bearer ").encode()
    allowed: Collections = []
    known = hmac.compare_digest(token, settings.admin_token.get_secret_value().encode())
    if known:
        return None
    for candidate, collections in settings.read_tokens.items():
        if hmac.compare_digest(token, candidate.encode()):
            known, allowed = True, collections
    if not known:
        raise HTTPException(401, "a valid token is needed", {"WWW-Authenticate": "Bearer"})
    return allowed


def admin(scope: Annotated[Collections, Depends(reader)]) -> None:
    if scope is not None:
        raise HTTPException(403, "the admin token is needed")


Scope = Annotated[Collections, Depends(reader)]


def narrow(wanted: list[str] | None, allowed: Collections) -> Collections:
    if wanted is None:
        return allowed
    return wanted if allowed is None else [c for c in wanted if c in allowed]


def create_app(settings: Settings | None = None, parts: tuple[Library, Agent] | None = None) -> FastAPI:
    settings = settings or get_settings()
    library, agent = parts or build(settings)
    busy = threading.BoundedSemaphore(settings.max_concurrent_asks)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        library.store.open(library.embedder)
        yield
        library.store.close()

    app = FastAPI(title="Evaluated agentic RAG", lifespan=lifespan)
    app.state.settings = settings

    @app.exception_handler(OperationalError)
    @app.exception_handler(PoolTimeout)
    async def no_database(request: Request, exc: Exception) -> Response:
        log.error("database: %s", type(exc).__name__)
        return Response('{"detail":"the database is not available"}', 503, media_type="application/json")

    @app.middleware("http")
    async def headers(request: Request, call_next: Any) -> Response:
        size = request.headers.get("content-length", "")
        if size.isdigit() and int(size) > settings.max_document_bytes + 100_000:
            return Response('{"detail":"too large"}', 413, media_type="application/json")
        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/", include_in_schema=False)
    def page() -> HTMLResponse:
        nonce = secrets.token_urlsafe(16)
        html = files("agentic_rag").joinpath("page.html").read_text().replace("{{nonce}}", nonce)
        policy = (
            f"default-src 'none'; style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'; connect-src 'self'; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        )
        return HTMLResponse(html, headers={"Content-Security-Policy": policy})

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        library.store.ping()
        return {"status": "ok", "mode": "language model" if agent.llm else "no language model"}

    @app.get("/metrics", dependencies=[Depends(admin)])
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/ask")
    def ask(body: Question, scope: Scope) -> dict[str, Any]:
        if not busy.acquire(timeout=5):
            raise HTTPException(429, "too many questions at once", {"Retry-After": "10"})
        try:
            answer = agent.ask(body.question, narrow(body.collections, scope))
        finally:
            busy.release()
        ASKED.labels(answer.status).inc()
        SECONDS.observe(answer.seconds)
        TOKENS.labels("in").inc(answer.usage.tokens_in)
        TOKENS.labels("out").inc(answer.usage.tokens_out)
        return asdict(answer)

    @app.post("/search")
    def search(body: Query, scope: Scope) -> list[dict[str, Any]]:
        hits = library.search(body.question, body.limit, narrow(body.collections, scope), body.method)
        return [asdict(h) for h in hits]

    @app.get("/documents")
    def documents(scope: Scope) -> list[dict[str, Any]]:
        return library.store.documents(scope)

    def save(collection: str, source: str, title: str, text: str) -> dict[str, Any]:
        chunks = library.add(collection, source, title, text)
        return {"source": source, "collection": collection, "chunks": chunks, "changed": chunks > 0}

    @app.post("/documents", dependencies=[Depends(admin)])
    def add_text(body: Text) -> dict[str, Any]:
        if len(body.text.encode()) > settings.max_document_bytes:
            raise HTTPException(413, "too large")
        return save(body.collection, body.source, body.title or body.source, body.text.replace("\x00", ""))

    @app.post("/documents/file", dependencies=[Depends(admin)])
    def add_file(
        file: Annotated[UploadFile, File()],
        collection: Annotated[str, Form(pattern=NAME)] = "public",
        title: Annotated[str | None, Form(max_length=300)] = None,
    ) -> dict[str, Any]:
        name = file.filename or "file"
        data = file.file.read(settings.max_document_bytes + 1)
        if len(data) > settings.max_document_bytes:
            raise HTTPException(413, "too large")
        try:
            return save(collection, name, title or name.rsplit(".", 1)[0], read(name, data))
        except Unreadable as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.delete("/documents/{document_id}", status_code=204, dependencies=[Depends(admin)])
    def remove(document_id: int) -> None:
        if not library.store.delete(document_id):
            raise HTTPException(404, "no such document")

    return app
