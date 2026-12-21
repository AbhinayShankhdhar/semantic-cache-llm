"""Quick end-to-end check of a running deployment (uses the real embedding model).
WARNING: clears the cache first.

Run:  python scripts/check_live.py                          # http://localhost:8000
      python scripts/check_live.py https://your-app.onrender.com
"""
import sys

from benchmark import call  # same folder


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    print("health:", call(base, "GET", "/health"))
    call(base, "DELETE", "/cache")

    checks = [
        ("What is the capital of France?", False),
        ("Which city is the capital of France?", True),   # reworded -> should reuse
        ("How do I reset my password?", False),           # unrelated -> must call LLM
    ]
    ok = True
    for q, want_hit in checks:
        r = call(base, "POST", "/ask", {"question": q})
        good = r["cache_hit"] == want_hit
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  hit={r['cache_hit']!s:5} sim={r['similarity']}  {r['latency_ms']:.0f} ms  {q}")
    print("stats:", call(base, "GET", "/stats"))
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
