import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.llm import FakeLLM  # noqa: E402
from app.service import SemanticCacheService  # noqa: E402
from app.store import InMemoryStore  # noqa: E402

STOP = {"the", "a", "an", "is", "of", "in", "to", "do", "i", "my", "how", "what", "can", "you", "me", "tell", "which"}


class FakeEmbedder:
    """Deterministic bag-of-words embedder, no model download.
    Questions that share content words get close vectors; others are near-orthogonal."""

    dims = 384

    def embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dims, dtype=np.float32)
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            if w in STOP:
                continue
            w = w.rstrip("s") if len(w) > 3 else w  # crude stemming: cities -> citie, lists -> list
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            v[h % self.dims] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v


class FakeClock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def llm():
    return FakeLLM(delay_seconds=0.0)


@pytest.fixture
def service(clock, llm):
    return SemanticCacheService(FakeEmbedder(), InMemoryStore(clock=clock), llm, distance_threshold=0.2, ttl_seconds=60)
