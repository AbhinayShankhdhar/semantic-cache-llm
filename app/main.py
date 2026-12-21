"""FastAPI app: POST /ask, GET /stats, DELETE /cache, GET /health, and a demo page at /."""
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .config import get_settings
from .embedder import build_embedder
from .llm import build_llm
from .service import SemanticCacheService, result_to_dict
from .store import RedisVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("semantic_cache")

STATIC = Path(__file__).parent / "static"


def build_service() -> SemanticCacheService:
    s = get_settings()
    log.info("Loading embedder=%s model=%s", s.embedder, s.embedding_model)
    embedder = build_embedder(s.embedder, s.embedding_model, s.embedding_dims)
    store = RedisVectorStore(s.redis_url, s.index_name, s.embedding_dims)
    llm = build_llm(s.llm_provider, s.llm_api_key, s.llm_model, s.llm_base_url, s.llm_max_tokens)
    log.info("Ready: llm=%s threshold=%.2f ttl=%ss", llm.model, s.distance_threshold, s.ttl_seconds)
    return SemanticCacheService(embedder, store, llm, s.distance_threshold, s.ttl_seconds)


def create_app(service: Optional[SemanticCacheService] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or build_service()
        yield

    app = FastAPI(title="Semantic Cache for LLM APIs", version="1.0.0", lifespan=lifespan)

    class AskRequest(BaseModel):
        question: str = Field(..., min_length=1, max_length=2000)
        bypass_cache: bool = False

    @app.post("/ask")
    async def ask(req: AskRequest):
        if not req.question.strip():
            raise HTTPException(422, "question must not be blank")
        svc: SemanticCacheService = app.state.service
        try:
            result = await run_in_threadpool(svc.ask, req.question, req.bypass_cache)
        except Exception as e:  # LLM or Redis failure
            log.exception("ask failed")
            raise HTTPException(502, f"Upstream error: {type(e).__name__}: {e}")
        return result_to_dict(result)

    @app.get("/stats")
    async def stats():
        return await run_in_threadpool(app.state.service.stats_dict)

    @app.delete("/cache")
    async def clear_cache():
        n = await run_in_threadpool(app.state.service.clear)
        return {"cleared": n}

    @app.get("/health")
    async def health():
        try:
            ok = await run_in_threadpool(app.state.service.store.ping)
        except Exception as e:
            raise HTTPException(503, f"Redis unavailable: {e}")
        return {"status": "ok" if ok else "degraded"}

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    return app


app = create_app()
