"""Measure hit rate, LLM calls saved and latency against the RUNNING API.

Simulates real traffic: each eval question (seeds, paraphrases, near-misses) is sent once,
in shuffled order, after clearing the cache. Repeated topics then get served from cache.

Run:  python scripts/benchmark.py                       # http://localhost:8000
      python scripts/benchmark.py https://your-app.onrender.com
"""
import json
import random
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def call(base: str, method: str, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def main() -> None:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    data = json.loads((ROOT / "data" / "eval_questions.json").read_text(encoding="utf-8"))
    questions = [g["seed"] for g in data["groups"]]
    questions += [q for g in data["groups"] for q in g["paraphrases"]]
    questions += data["near_misses"]
    random.Random(42).shuffle(questions)

    call(base, "DELETE", "/cache")
    print(f"Sending {len(questions)} questions to {base} ...")

    hit_ms, miss_ms, wall = [], [], time.perf_counter()
    for i, q in enumerate(questions, 1):
        t = time.perf_counter()
        r = call(base, "POST", "/ask", {"question": q})
        rt = (time.perf_counter() - t) * 1000  # round trip incl. network
        (hit_ms if r["cache_hit"] else miss_ms).append(rt)
        mark = "HIT " if r["cache_hit"] else "MISS"
        extra = f"  ~ {r['matched_question']!r}" if r["cache_hit"] else ""
        print(f"{i:>3} {mark} {rt:7.0f} ms  sim={r['similarity'] if r['similarity'] is not None else '-'}  {q!r}{extra}")
    wall = time.perf_counter() - wall

    s = call(base, "GET", "/stats")
    n = len(questions)
    print("\n=== Results ===")
    print(f"Questions:          {n}")
    print(f"Cache hits:         {len(hit_ms)}  ({len(hit_ms) / n:.0%} hit rate)")
    print(f"LLM calls:          {len(miss_ms)} instead of {n}  ({len(hit_ms) / n:.0%} fewer)")
    if hit_ms and miss_ms:
        print(f"Median latency:     miss {statistics.median(miss_ms):.0f} ms  vs  hit {statistics.median(hit_ms):.0f} ms "
              f"({statistics.median(miss_ms) / statistics.median(hit_ms):.0f}x faster)")
    print(f"Total time:         {wall:.1f} s")
    print(f"Server-side stats:  {s}")
    print("\nCheck the HIT lines above: each matched question should mean the same thing as the one asked.")


if __name__ == "__main__":
    main()
