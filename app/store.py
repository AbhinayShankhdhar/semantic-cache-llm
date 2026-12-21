"""Where cached answers live.

RedisVectorStore keeps each entry as a Redis hash with the question, the answer and
the question's embedding. A RedisVL search index (HNSW, cosine) over the embedding
field finds the closest cached question. Redis TTL expires old entries on its own.

InMemoryStore does the same thing with numpy. Tests use it.
"""
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Optional, Protocol

import numpy as np


@dataclass
class CacheEntry:
    question: str
    answer: str
    model: str
    distance: float  # cosine distance to the incoming question (0 = same meaning)
    created_at: float


class CacheStore(Protocol):
    def search(self, vector: np.ndarray, model: str) -> Optional[CacheEntry]:
        """Return the closest cached entry for this model, or None if the cache is empty."""
        ...

    def add(self, question: str, answer: str, model: str, vector: np.ndarray, ttl: int) -> str: ...

    def clear(self) -> int: ...

    def count(self) -> int: ...


def build_schema(index_name: str, dims: int) -> dict:
    return {
        "index": {"name": index_name, "prefix": index_name, "storage_type": "hash"},
        "fields": [
            {"name": "question", "type": "text"},
            {"name": "answer", "type": "text"},
            {"name": "model", "type": "tag"},
            {"name": "created_at", "type": "numeric"},
            {
                "name": "embedding",
                "type": "vector",
                "attrs": {
                    "dims": dims,
                    "distance_metric": "cosine",
                    "algorithm": "hnsw",
                    "datatype": "float32",
                },
            },
        ],
    }


class RedisVectorStore:
    def __init__(self, redis_url: str, index_name: str, dims: int):
        from redisvl.index import SearchIndex

        self.index_name = index_name
        self.index = SearchIndex.from_dict(build_schema(index_name, dims), redis_url=redis_url)
        # Keep existing entries across restarts; only create if missing.
        self.index.create(overwrite=False)

    def search(self, vector: np.ndarray, model: str) -> Optional[CacheEntry]:
        from redisvl.query import VectorQuery
        from redisvl.query.filter import Tag

        query = VectorQuery(
            vector=vector.astype(np.float32).tolist(),
            vector_field_name="embedding",
            return_fields=["question", "answer", "model", "created_at"],
            num_results=1,
            filter_expression=Tag("model") == model,
            return_score=True,
        )
        results = self.index.query(query)
        if not results:
            return None
        r = results[0]
        return CacheEntry(
            question=r["question"],
            answer=r["answer"],
            model=r["model"],
            distance=float(r["vector_distance"]),
            created_at=float(r["created_at"]),
        )

    def add(self, question: str, answer: str, model: str, vector: np.ndarray, ttl: int) -> str:
        key = f"{self.index_name}:{uuid.uuid4().hex}"
        record = {
            "question": question,
            "answer": answer,
            "model": model,
            "created_at": time.time(),
            "embedding": vector.astype(np.float32).tobytes(),
        }
        self.index.load([record], keys=[key], ttl=ttl)
        return key

    def clear(self) -> int:
        return int(self.index.clear() or 0)

    def count(self) -> int:
        info = self.index.info()
        return int(info.get("num_docs", 0))

    def ping(self) -> bool:
        return bool(self.index.client.ping())


class InMemoryStore:
    """Same behaviour as RedisVectorStore, without Redis. TTL uses an injectable clock."""

    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self._items: dict[str, dict] = {}

    def _purge(self) -> None:
        now = self.clock()
        for k in [k for k, v in self._items.items() if v["expires_at"] <= now]:
            del self._items[k]

    def search(self, vector: np.ndarray, model: str) -> Optional[CacheEntry]:
        self._purge()
        best, best_dist = None, None
        for item in self._items.values():
            if item["model"] != model:
                continue
            # cosine distance, same definition Redis uses: 1 - cosine similarity
            dist = 1.0 - float(np.dot(vector, item["vector"]))
            if best_dist is None or dist < best_dist:
                best, best_dist = item, dist
        if best is None:
            return None
        return CacheEntry(best["question"], best["answer"], best["model"], best_dist, best["created_at"])

    def add(self, question: str, answer: str, model: str, vector: np.ndarray, ttl: int) -> str:
        key = uuid.uuid4().hex
        now = self.clock()
        self._items[key] = {
            "question": question,
            "answer": answer,
            "model": model,
            "vector": np.asarray(vector, dtype=np.float32),
            "created_at": now,
            "expires_at": now + ttl,
        }
        return key

    def clear(self) -> int:
        n = len(self._items)
        self._items.clear()
        return n

    def count(self) -> int:
        self._purge()
        return len(self._items)

    def ping(self) -> bool:
        return True
