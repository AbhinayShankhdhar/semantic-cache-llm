# Semantic Cache Layer for LLM APIs

A FastAPI service that sits in front of an LLM and **reuses answers for questions that mean the same thing**, even when they're worded differently. Questions are embedded with Sentence Transformers (`all-MiniLM-L6-v2`, 384 dimensions) and matched in a **Redis vector index (RedisVL, HNSW, cosine distance)**. A close enough match returns the cached answer in milliseconds instead of calling the LLM.

```
"What is the capital of France?"        -> MISS -> LLM call (~1-2 s) -> answer stored in Redis
"Which city is the capital of France?"  -> HIT  (similarity 0.9x)    -> cached answer (~20 ms)
"How do I reset my password?"           -> MISS -> LLM call
```

**Stack:** Python, FastAPI, Redis (Redis Stack / RedisVL), Sentence Transformers (PyTorch locally, ONNX Runtime via fastembed on Render), OpenAI-compatible LLM API, Docker, GitHub Actions, Render.

## How it works

```
POST /ask {question}
   │
   ├─ 1. embed question -> 384-dim vector (Sentence Transformers)
   ├─ 2. Redis KNN search (k=1) on the vector index, filtered to the same LLM model
   ├─ 3. distance <= threshold ?
   │       yes -> return cached answer              (cache HIT, no LLM call)
   │       no  -> call LLM, store {question, answer, vector} in Redis with a TTL  (MISS)
   └─ 4. update stats + log hit rate
```

- **Each cache entry** is a Redis hash: `question`, `answer`, `model`, `created_at`, `embedding` (float32 bytes). A RedisVL `SearchIndex` puts an HNSW vector index on `embedding`.
- **Similarity threshold** (`CACHE_DISTANCE_THRESHOLD`, default `0.2` cosine distance = similarity ≥ 0.8) decides what counts as "the same question". Too loose returns wrong answers ("capital of Germany" getting France's answer); too strict wastes LLM calls. `scripts/evaluate_threshold.py` measures this.
- **TTL expiry** (`CACHE_TTL_SECONDS`, default 24 h): Redis deletes old entries itself, so answers don't go stale forever.
- **Per-model scoping:** entries are tagged with the LLM model name, so switching models never serves another model's answers.
- **Hit-rate logging:** every request logs `HIT/MISS distance latency hit_rate`, and `GET /stats` returns hits, misses, hit rate, LLM calls saved, and average hit vs miss latency.

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/ask` | `{"question": "...", "bypass_cache": false}` → answer, `cache_hit`, `similarity`, `matched_question`, `latency_ms` |
| `GET` | `/stats` | hit rate, hits/misses, LLM calls saved, avg latency, cached entries |
| `DELETE` | `/cache` | clear the cache and stats |
| `GET` | `/health` | checks Redis |
| `GET` | `/` | demo page |

## Run locally (Docker)

```bash
cp .env.example .env        # add your LLM key, or set LLM_PROVIDER=fake
docker compose up --build
```
Open http://localhost:8000, ask a question, then ask it again in other words.

```bash
python scripts/check_live.py                 # 3 quick end-to-end checks (clears the cache)
python scripts/benchmark.py                  # 102 questions: hit rate, LLM calls saved, latency
```

## Pick the threshold

```bash
pip install -r requirements.txt sentence-transformers
python scripts/evaluate_threshold.py
```
20 cached questions, 60 rewordings that should hit, 22 look-alike questions that should miss (e.g. "capital of Germany" vs "capital of France"). For each threshold it prints the hit rate, correct hits and **wrong hits** (wrong answers served), and recommends the loosest threshold with zero wrong answers.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                                       # unit + API tests (fake embedder, in-memory store)
REDIS_URL=redis://localhost:6379 pytest      # + integration tests on real Redis Stack
```
CI runs all tests against a Redis Stack service, then builds the Render image and runs it with the real model and a 512 MB memory limit.

## Deploy (Render + Redis Cloud, both free)

1. **Redis Cloud:** create a free database at redis.io/try-free (it includes Search). Copy its public endpoint and password and build the URL: `redis://default:<password>@<host>:<port>`.
2. **Render:** push to GitHub → **New → Blueprint** → pick the repo. Fill in `REDIS_URL` and `LLM_API_KEY` (and `LLM_BASE_URL` if not OpenAI).
3. `python scripts/check_live.py https://<your-app>.onrender.com`

The Render image uses fastembed (ONNX Runtime) instead of PyTorch: same model and vectors, about half the memory, so it fits the 512 MB free plan. The free plan sleeps when idle, so the first request after a break is slow.

## Interview notes

- **Why semantic instead of exact-match caching?** Users rarely type the same string twice. Exact-match (hash of the prompt) misses "Which city is the capital of France?" vs "What is the capital of France?". Embeddings compare meaning.
- **Biggest risk:** a false hit serves a *wrong* answer, which is worse than a slow one. That's why the threshold is measured on look-alike questions, not guessed.
- **Why Redis?** It's already the usual cache in a backend stack; with the Search module it also does vector KNN, and TTL expiry comes for free.
- **When not to cache:** personalized or time-sensitive questions ("my order status", "today's weather"). `bypass_cache` exists for that.
