"""The cache logic: embed the question, look for a close enough cached question,
return its answer on a hit, otherwise call the LLM and store the new answer."""
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

from .embedder import Embedder
from .llm import LLM
from .store import CacheStore

log = logging.getLogger("semantic_cache")


@dataclass
class AskResult:
    answer: str
    cache_hit: bool
    distance: Optional[float]  # distance to the closest cached question (None if cache empty)
    matched_question: Optional[str]
    latency_ms: float
    model: str


@dataclass
class Stats:
    requests: int = 0
    hits: int = 0
    misses: int = 0
    bypassed: int = 0
    hit_latency_ms_total: float = 0.0
    miss_latency_ms_total: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, hit: bool, latency_ms: float, bypass: bool = False) -> None:
        with self._lock:
            self.requests += 1
            if bypass:
                self.bypassed += 1
            if hit:
                self.hits += 1
                self.hit_latency_ms_total += latency_ms
            else:
                self.misses += 1
                self.miss_latency_ms_total += latency_ms

    def snapshot(self) -> dict:
        with self._lock:
            looked_up = self.hits + self.misses - self.bypassed
            return {
                "requests": self.requests,
                "hits": self.hits,
                "misses": self.misses,
                "bypassed": self.bypassed,
                "hit_rate": round(self.hits / looked_up, 4) if looked_up else 0.0,
                "llm_calls_saved": self.hits,
                "avg_hit_latency_ms": round(self.hit_latency_ms_total / self.hits, 1) if self.hits else None,
                "avg_miss_latency_ms": round(self.miss_latency_ms_total / self.misses, 1) if self.misses else None,
            }

    def reset(self) -> None:
        with self._lock:
            self.requests = self.hits = self.misses = self.bypassed = 0
            self.hit_latency_ms_total = self.miss_latency_ms_total = 0.0


class SemanticCacheService:
    def __init__(
        self,
        embedder: Embedder,
        store: CacheStore,
        llm: LLM,
        distance_threshold: float = 0.2,
        ttl_seconds: int = 86400,
    ):
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.distance_threshold = distance_threshold
        self.ttl_seconds = ttl_seconds
        self.stats = Stats()

    @staticmethod
    def _normalize_question(q: str) -> str:
        return " ".join(q.strip().split())

    def ask(self, question: str, bypass_cache: bool = False) -> AskResult:
        start = time.perf_counter()
        question = self._normalize_question(question)
        vector = self.embedder.embed(question)

        closest = None if bypass_cache else self.store.search(vector, self.llm.model)
        if closest is not None and closest.distance <= self.distance_threshold:
            latency = (time.perf_counter() - start) * 1000
            self.stats.record(hit=True, latency_ms=latency)
            self._log("HIT", question, closest.distance, latency)
            return AskResult(closest.answer, True, closest.distance, closest.question, latency, self.llm.model)

        answer = self.llm.complete(question)
        self.store.add(question, answer, self.llm.model, vector, self.ttl_seconds)
        latency = (time.perf_counter() - start) * 1000
        self.stats.record(hit=False, latency_ms=latency, bypass=bypass_cache)
        dist = closest.distance if closest else None
        self._log("BYPASS" if bypass_cache else "MISS", question, dist, latency)
        return AskResult(answer, False, dist, closest.question if closest else None, latency, self.llm.model)

    def _log(self, kind: str, question: str, distance: Optional[float], latency_ms: float) -> None:
        s = self.stats.snapshot()
        d = f"{distance:.3f}" if distance is not None else "-"
        log.info(
            "%s distance=%s latency=%.0fms hit_rate=%.1f%% (%d/%d) q=%r",
            kind, d, latency_ms, s["hit_rate"] * 100, s["hits"], s["hits"] + s["misses"] - s["bypassed"], question[:80],
        )

    def stats_dict(self) -> dict:
        return {
            **self.stats.snapshot(),
            "cached_entries": self.store.count(),
            "distance_threshold": self.distance_threshold,
            "ttl_seconds": self.ttl_seconds,
            "model": self.llm.model,
        }

    def clear(self) -> int:
        self.stats.reset()
        return self.store.clear()


def result_to_dict(r: AskResult) -> dict:
    d = asdict(r)
    d["latency_ms"] = round(d["latency_ms"], 1)
    if d["distance"] is not None:
        d["distance"] = round(d["distance"], 4)
        d["similarity"] = round(1 - d["distance"], 4)
    else:
        d["similarity"] = None
    return d
