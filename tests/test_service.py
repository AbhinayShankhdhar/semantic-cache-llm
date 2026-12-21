import numpy as np
import pytest

from app.llm import FakeLLM
from app.service import SemanticCacheService, result_to_dict
from app.store import InMemoryStore
from tests.conftest import FakeEmbedder


def test_first_ask_is_miss_and_calls_llm(service, llm):
    r = service.ask("What is the capital of France?")
    assert r.cache_hit is False
    assert llm.calls == 1
    assert r.distance is None  # cache was empty


def test_same_question_is_hit_without_llm_call(service, llm):
    first = service.ask("What is the capital of France?")
    second = service.ask("What is the capital of France?")
    assert second.cache_hit is True
    assert second.answer == first.answer
    assert second.distance == pytest.approx(0.0, abs=1e-5)
    assert llm.calls == 1


def test_reworded_question_is_hit(service, llm):
    service.ask("What is the capital of France?")
    r = service.ask("Tell me the capital of France")
    assert r.cache_hit is True
    assert r.matched_question == "What is the capital of France?"
    assert llm.calls == 1


def test_different_question_is_miss(service, llm):
    service.ask("What is the capital of France?")
    r = service.ask("How do I reset my password?")
    assert r.cache_hit is False
    assert r.distance is not None and r.distance > 0.2
    assert llm.calls == 2


def test_whitespace_is_normalized(service, llm):
    service.ask("What is   Docker?")
    r = service.ask("  What is Docker?  ")
    assert r.cache_hit is True
    assert r.distance == pytest.approx(0.0, abs=1e-5)


def test_threshold_controls_hits(clock):
    emb = FakeEmbedder()
    q1, q2 = "capital of France", "capital of France and Germany"
    dist = 1 - float(np.dot(emb.embed(q1), emb.embed(q2)))
    assert 0 < dist < 1

    strict = SemanticCacheService(emb, InMemoryStore(clock), FakeLLM(delay_seconds=0), distance_threshold=dist - 0.01)
    strict.ask(q1)
    assert strict.ask(q2).cache_hit is False

    loose = SemanticCacheService(emb, InMemoryStore(clock), FakeLLM(delay_seconds=0), distance_threshold=dist + 0.01)
    loose.ask(q1)
    assert loose.ask(q2).cache_hit is True


def test_ttl_expiry(service, clock, llm):
    service.ask("What is Docker?")
    clock.advance(59)
    assert service.ask("What is Docker?").cache_hit is True
    clock.advance(2)  # 61s after first store; TTL is 60s
    r = service.ask("What is Docker?")
    assert r.cache_hit is False
    assert llm.calls == 2


def test_entries_are_scoped_per_model(clock):
    emb, store = FakeEmbedder(), InMemoryStore(clock)
    a = SemanticCacheService(emb, store, FakeLLM(model="model-a", delay_seconds=0))
    b = SemanticCacheService(emb, store, FakeLLM(model="model-b", delay_seconds=0))
    a.ask("What is Docker?")
    assert b.ask("What is Docker?").cache_hit is False  # other model's answer is not reused
    assert a.ask("What is Docker?").cache_hit is True


def test_bypass_cache_always_calls_llm(service, llm):
    service.ask("What is Docker?")
    r = service.ask("What is Docker?", bypass_cache=True)
    assert r.cache_hit is False
    assert llm.calls == 2
    s = service.stats_dict()
    assert s["bypassed"] == 1
    assert s["hit_rate"] == 0.0  # bypassed requests don't count toward hit rate


def test_stats(service):
    service.ask("What is Docker?")
    service.ask("What is Docker?")
    service.ask("What is Docker?")
    service.ask("How do I reset my password?")
    s = service.stats_dict()
    assert s["requests"] == 4
    assert s["hits"] == 2 and s["misses"] == 2
    assert s["hit_rate"] == 0.5
    assert s["llm_calls_saved"] == 2
    assert s["cached_entries"] == 2
    assert s["avg_hit_latency_ms"] is not None


def test_clear_resets_cache_and_stats(service, llm):
    service.ask("What is Docker?")
    assert service.clear() == 1
    assert service.stats_dict()["requests"] == 0
    assert service.ask("What is Docker?").cache_hit is False


def test_hit_is_faster_than_llm_call(clock):
    svc = SemanticCacheService(FakeEmbedder(), InMemoryStore(clock), FakeLLM(delay_seconds=0.2))
    miss = svc.ask("What is Docker?")
    hit = svc.ask("What is Docker?")
    assert miss.latency_ms >= 200
    assert hit.latency_ms < 50


def test_result_to_dict_has_similarity(service):
    service.ask("What is Docker?")
    d = result_to_dict(service.ask("What is Docker?"))
    assert d["similarity"] == pytest.approx(1.0, abs=1e-3)
    assert d["cache_hit"] is True
