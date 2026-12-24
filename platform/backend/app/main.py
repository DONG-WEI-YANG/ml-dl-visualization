import hashlib
import logging
import time
import asyncio
from collections import defaultdict

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.api.llm_routes import router as llm_router
from app.api.model_routes import router as model_router
from app.api.analytics_routes import router as analytics_router
from app.api.auth_routes import router as auth_router
from app.api.admin_routes import router as admin_router
from app.api.rag_routes import router as rag_router
from app.api.quiz_routes import router as quiz_router
from app.api.curriculum_routes import router as curriculum_router
from app.api.audit_routes import router as audit_router
from app.api.survey_routes import router as survey_router
from app.config import settings
from app.db import init_db, get_db
from app.rag.store import init_rag_tables
from app.readiness import readiness
from app.net import client_ip

# ── Logging ──
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="ML/DL 視覺化教學平台", version="0.3.0")

# ── CORS (environment-driven) ──
cors_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

# ── Simple rate limiting middleware ──
_rate_limits: dict[str, list[float]] = defaultdict(list)
RATE_LIMIT = 60  # requests per window
RATE_WINDOW = 60  # seconds


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    ip = client_ip(request) or "unknown"
    now = time.time()
    # Clean old entries
    _rate_limits[ip] = [t for t in _rate_limits[ip] if now - t < RATE_WINDOW]
    if len(_rate_limits[ip]) >= RATE_LIMIT:
        return JSONResponse({"detail": "Too many requests"}, status_code=429)
    _rate_limits[ip].append(now)
    return await call_next(request)


# ── Request logging middleware ──
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = (time.time() - start) * 1000
    logger.info("%s %s %d %.0fms", request.method, request.url.path, response.status_code, duration)
    return response


from contextlib import asynccontextmanager


RAG_FINGERPRINT_KEY = "rag_curriculum_fingerprint"


def _curriculum_fingerprint(chunks: list[dict]) -> str:
    """Stable hash of chunk ids + content, so edited lectures are detected."""
    h = hashlib.sha256()
    for c in sorted(chunks, key=lambda c: c["id"]):
        h.update(c["id"].encode("utf-8") + b"\x00" + c["content"].encode("utf-8") + b"\x00")
    return h.hexdigest()


def _auto_ingest_curriculum():
    """Index curriculum into RAG when empty or when the curriculum changed.

    The DB lives on persistent storage, so it survives deploys; without the
    fingerprint check, corrected lectures would never reach the AI tutor.
    """
    from app import db as app_db
    from app.rag.store import get_stats, ingest_chunks
    from app.rag.chunker import load_curriculum_chunks
    stats = get_stats()
    has_index = stats.get("curriculum_chunks", 0) > 0
    chunks = load_curriculum_chunks()
    if not chunks:
        if has_index:
            return "ready"
        logger.warning("No curriculum files available for RAG")
        return "unavailable"
    fingerprint = _curriculum_fingerprint(chunks)
    if has_index and app_db.get_setting(RAG_FINGERPRINT_KEY, "") == fingerprint:
        return "ready"
    count = ingest_chunks(chunks)
    if count <= 0:
        raise RuntimeError("Curriculum ingestion produced no indexed chunks")
    app_db.set_setting(RAG_FINGERPRINT_KEY, fingerprint)
    logger.info("Indexed %d curriculum chunks into RAG (curriculum %s)",
                count, "changed" if has_index else "initial")
    return "ready"


async def _initialize_rag_background():
    """Initialize optional curriculum retrieval without blocking HTTP readiness."""
    readiness.rag = "indexing"
    started = time.monotonic()
    try:
        readiness.rag = await asyncio.to_thread(_auto_ingest_curriculum)
        if readiness.rag != "ready":
            readiness.status = "degraded"
        logger.info("RAG background initialization completed in %.0fms", (time.monotonic() - started) * 1000)
    except Exception:
        readiness.rag = "error"
        readiness.status = "degraded"
        logger.exception("RAG background initialization failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    core_started = time.monotonic()
    try:
        init_db()
        init_rag_tables()
        readiness.database = "connected"
        readiness.status = "ready"
    except Exception:
        readiness.database = "error"
        readiness.status = "degraded"
        logger.exception("Core database initialization failed")
        raise
    rag_task = asyncio.create_task(_initialize_rag_background())
    from app.llm import slm
    slm_task = asyncio.create_task(slm.supervise_server())
    # Start daily web enrichment background task
    from app.rag.web_enricher import start_daily_enrichment
    start_daily_enrichment()
    from app.backup import start_scheduler, stop_scheduler
    start_scheduler()
    logger.info("ML/DL Visualization Platform started (CORS origins: %s)", cors_origins)
    logger.info("Core startup completed in %.0fms", (time.monotonic() - core_started) * 1000)
    yield
    stop_scheduler()
    for task in (rag_task, slm_task):
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app.router.lifespan_context = lifespan

app.include_router(auth_router)
app.include_router(admin_router)
app.include_router(llm_router)
app.include_router(model_router)
app.include_router(analytics_router)
app.include_router(rag_router)
app.include_router(quiz_router)
app.include_router(curriculum_router)
app.include_router(audit_router)
app.include_router(survey_router)


@app.get("/health")
async def health():
    """Health check with database connectivity verification."""
    try:
        conn = get_db()
        conn.execute("SELECT 1")
        conn.close()
        readiness.database = "connected"
        return readiness.snapshot()
    except Exception as e:
        readiness.database = "error"
        readiness.status = "degraded"
        return JSONResponse(
            readiness.snapshot(),
            status_code=503,
        )
