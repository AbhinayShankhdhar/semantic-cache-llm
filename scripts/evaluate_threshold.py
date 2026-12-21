"""Pick the similarity threshold with real embeddings (no Redis, no LLM needed).

For each group in data/eval_questions.json the 'seed' question is put in the cache.
Then every paraphrase (should HIT its own seed) and every near-miss (should MISS) is
looked up. For each threshold we count:
  correct hits  : paraphrase matched its own seed           (good: saves an LLM call)
  wrong hits    : any query matched a different question    (bad: user gets a wrong answer)
  missed reuse  : paraphrase fell above the threshold       (costs an extra LLM call)

Run:  python scripts/evaluate_threshold.py
      python scripts/evaluate_threshold.py --embedder fastembed
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.embedder import build_embedder  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--embedder", default="sentence-transformers")
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--data", default=str(ROOT / "data" / "eval_questions.json"))
    args = p.parse_args()

    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    emb = build_embedder(args.embedder, args.model, 384)

    seeds = [g["seed"] for g in data["groups"]]
    seed_vecs = np.stack([emb.embed(s) for s in seeds])

    queries = []  # (text, expected_group_index or None)
    for gi, g in enumerate(data["groups"]):
        queries += [(q, gi) for q in g["paraphrases"]]
    queries += [(q, None) for q in data["near_misses"]]

    # nearest cached question for each query (what Redis KNN with k=1 returns)
    rows = []
    for text, expected in queries:
        d = 1 - seed_vecs @ emb.embed(text)  # cosine distance
        j = int(np.argmin(d))
        rows.append((text, expected, j, float(d[j])))

    n_para = sum(1 for r in rows if r[1] is not None)
    n_near = len(rows) - n_para
    print(f"{len(seeds)} cached questions, {n_para} paraphrases (should hit), {n_near} near-misses (should miss)\n")
    print(f"{'threshold':>9} | {'hit rate':>8} | {'correct hits':>12} | {'wrong hits':>10} | {'missed reuse':>12}")
    print("-" * 64)

    best = None
    for t in np.round(np.arange(0.05, 0.55, 0.05), 2):
        correct = sum(1 for _, e, j, d in rows if e is not None and j == e and d <= t)
        wrong = sum(1 for _, e, j, d in rows if d <= t and (e is None or j != e))
        missed = n_para - correct - sum(1 for _, e, j, d in rows if e is not None and j != e and d <= t)
        hit_rate = (correct + wrong) / len(rows)
        print(f"{t:>9.2f} | {hit_rate:>7.1%} | {correct:>5}/{n_para:<6} | {wrong:>10} | {missed:>12}")
        if wrong == 0 and (best is None or correct > best[1]):
            best = (t, correct)

    print("\nDistances (lower = more similar):")
    for text, expected, j, d in sorted(rows, key=lambda r: r[3]):
        tag = "PARA" if expected is not None else "NEAR"
        ok = "" if expected is None or j == expected else "  <-- matched wrong seed"
        print(f"  {d:.3f}  {tag}  {text!r} -> {seeds[j]!r}{ok}")

    if best:
        print(f"\nRecommended CACHE_DISTANCE_THRESHOLD = {best[0]:.2f} "
              f"(similarity >= {1 - best[0]:.2f}): {best[1]}/{n_para} paraphrases reused, 0 wrong answers.")
    else:
        print("\nNo threshold gave zero wrong hits; pick the one with the best trade-off above.")


if __name__ == "__main__":
    main()
