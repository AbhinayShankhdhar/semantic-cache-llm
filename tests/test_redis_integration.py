"""Runs against a real Redis with the Search module (Redis Stack / Redis 8).
Skipped unless REDIS_URL is set. CI starts redis-stack and sets it."""
import os
import time
import uuid

import numpy as np
import pytest

REDIS_URL = os.getenv("REDIS_URL")
pytestmark = pytest.mark.skipif(not REDIS_URL, reason="REDIS_URL not set")

from tests.conftest import FakeEmbedder  # noqa: E402


@pytest.fixture
def store():
    pytest.importorskip("redisvl")
    from app.store import RedisVectorStore

    s = RedisVectorStore(REDIS_URL, f"test_{uuid.uuid4().hex[:8]}", dims=384)
    yield s
    s.index.delete(drop=True)


def test_add_and_search(store):
    emb = FakeEmbedder()
    store.add("What is the capital of France?", "Paris.", "m", emb.embed("What is the capital of France?"), ttl=60)
    store.add("How do I reset my password?", "Click Forgot password.", "m", emb.embed("How do I reset my password?"), ttl=60)

    hit = store.search(emb.embed("Tell me the capital of France"), "m")
    assert hit is not None and hit.answer == "Paris."
    assert 0 <= hit.distance < 0.2

    exact = store.search(emb.embed("How do I reset my password?"), "m")
    assert exact.answer == "Click Forgot password."
    assert exact.distance == pytest.approx(0.0, abs=1e-4)
    assert store.count() == 2


def test_model_filter(store):
    emb = FakeEmbedder()
    store.add("What is Docker?", "A container tool.", "model-a", emb.embed("What is Docker?"), ttl=60)
    assert store.search(emb.embed("What is Docker?"), "model-b") is None
    assert store.search(emb.embed("What is Docker?"), "model-a") is not None


def test_ttl_expires_entry(store):
    emb = FakeEmbedder()
    store.add("What is Docker?", "A container tool.", "m", emb.embed("What is Docker?"), ttl=1)
    assert store.search(emb.embed("What is Docker?"), "m") is not None
    time.sleep(2.2)
    assert store.search(emb.embed("What is Docker?"), "m") is None


def test_clear(store):
    emb = FakeEmbedder()
    v = emb.embed("x y z")
    store.add("x y z", "a", "m", v, ttl=60)
    store.clear()
    assert store.search(v, "m") is None


def test_full_service_on_redis(store):
    from app.llm import FakeLLM
    from app.service import SemanticCacheService

    svc = SemanticCacheService(FakeEmbedder(), store, FakeLLM(delay_seconds=0), distance_threshold=0.2, ttl_seconds=60)
    assert svc.ask("What is the capital of France?").cache_hit is False
    r = svc.ask("Tell me the capital of France")
    assert r.cache_hit is True
    assert isinstance(r.distance, float) and not np.isnan(r.distance)
