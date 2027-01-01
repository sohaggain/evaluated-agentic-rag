import pytest
from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.config import Settings

from .conftest import ADMIN, READER, found, plan


@pytest.fixture
def api(library, agent, settings):
    library.store.close()
    library.store.__init__(settings.database_url.get_secret_value())
    bot, model = agent()
    with TestClient(create_app(settings, (library, bot))) as client:
        client.model = model
        client.headers["Authorization"] = f"Bearer {ADMIN}"
        yield client


def as_reader(api):
    api.headers["Authorization"] = f"Bearer {READER}"


def test_add_ask_and_remove(api):
    added = api.post("/documents", json={"source": "roe", "title": "Jane Roe", "text": "Jane Roe was born in Lisbon."})
    assert added.json() == {"source": "roe", "collection": "public", "chunks": 1, "changed": True}
    question = "Where was Jane Roe born?"
    api.model.replies += [plan("look_up", question), found("Lisbon", (1, "Jane Roe was born in Lisbon."))]
    answer = api.post("/ask", json={"question": question}).json()
    assert answer["text"] == "Lisbon"
    assert answer["quotes"][0]["passage"]["source"] == "roe"
    assert 'rag_answers_total{status="answered"}' in api.get("/metrics").text
    document = api.get("/documents").json()[0]["id"]
    assert api.delete(f"/documents/{document}").status_code == 204
    assert api.delete(f"/documents/{document}").status_code == 404


def test_a_reader_sees_only_their_collections(api):
    api.post("/documents", json={"source": "pay", "text": "The salary is high.", "collection": "secret"})
    as_reader(api)
    for wanted in (None, ["secret"], ["public", "secret"]):
        body = {"question": "What is the salary?", "collections": wanted}
        assert api.post("/search", json=body).json() == []
        api.model.replies.append(plan("look_up", "What is the salary?"))
        answer = api.post("/ask", json=body).json()
        assert (answer["status"], answer["steps"][0]["found"]) == ("unknown", [])
    assert api.get("/documents").json() == []


@pytest.mark.parametrize(
    ("method", "path"),
    [("post", "/documents"), ("post", "/documents/file"), ("delete", "/documents/1"), ("get", "/metrics")],
)
def test_a_reader_cannot_change_anything(api, method, path):
    as_reader(api)
    assert getattr(api, method)(path).status_code == 403


@pytest.mark.parametrize("token", ["", "wrong", ADMIN[:-1], "ü"])
def test_a_token_is_needed(api, token):
    headers = {"Authorization": f"Bearer {token}".encode()}
    assert api.post("/ask", json={"question": "Hello?"}, headers=headers).status_code == 401


def test_files(api):
    send = lambda name, data: api.post("/documents/file", files={"file": (name, data)})  # noqa: E731
    assert send("hours.md", b"# Hours\nOpen at nine.").json()["chunks"] == 1
    assert send("hours.exe", b"MZ").status_code == 422
    assert api.post("/documents/file", files={"file": ("a.md", b"x")}, data={"collection": "a b"}).status_code == 422


def test_large_bodies_are_refused(api):
    assert api.post("/documents", json={"source": "x", "text": "a " * 6_000_000}).status_code == 413


def test_page_and_health(api):
    page = api.get("/", headers={"Authorization": ""})
    nonce = page.headers["Content-Security-Policy"].split("'nonce-")[1].split("'")[0]
    assert f'<script nonce="{nonce}">' in page.text
    assert api.get("/healthz").json()["status"] == "ok"


def test_short_tokens_are_refused():
    with pytest.raises(ValueError, match="16 characters"):
        Settings(_env_file=None, database_url="x", admin_token=ADMIN, read_tokens={"short": ["public"]})
