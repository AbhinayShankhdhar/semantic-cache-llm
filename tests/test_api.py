import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402


@pytest.fixture
def client(service):
    with TestClient(create_app(service)) as c:
        yield c


def test_ask_miss_then_hit(client):
    r1 = client.post("/ask", json={"question": "What is the capital of France?"})
    assert r1.status_code == 200
    assert r1.json()["cache_hit"] is False

    r2 = client.post("/ask", json={"question": "Tell me the capital of France"})
    body = r2.json()
    assert body["cache_hit"] is True
    assert body["answer"] == r1.json()["answer"]
    assert body["matched_question"] == "What is the capital of France?"
    assert 0 < body["similarity"] <= 1


def test_blank_question_rejected(client):
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422


def test_stats_and_clear(client):
    client.post("/ask", json={"question": "What is Docker?"})
    client.post("/ask", json={"question": "What is Docker?"})
    s = client.get("/stats").json()
    assert s["hits"] == 1 and s["misses"] == 1 and s["hit_rate"] == 0.5
    assert client.delete("/cache").json() == {"cleared": 1}
    assert client.get("/stats").json()["cached_entries"] == 0


def test_llm_failure_returns_502(client, service):
    def boom(q):
        raise RuntimeError("provider down")

    service.llm.complete = boom
    r = client.post("/ask", json={"question": "Something new"})
    assert r.status_code == 502
    assert "provider down" in r.json()["detail"]


def test_health_and_index(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/")
    assert r.status_code == 200 and "Semantic Cache" in r.text
