"""
main.py
MedSwap FastAPI application entrypoint.

Start the server:
    uvicorn app.main:app --reload --port 8000

Endpoints:
    POST /query/text    → typed patient query
    POST /query/pdf     → prescription or leaflet PDF upload
    GET  /query/health  → liveness + Qdrant stats
    GET  /docs          → Swagger UI (auto-generated)
    GET  /redoc         → ReDoc UI (auto-generated)
"""

from __future__ import annotations
import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.routers.query import router as query_router
from app.core.embedder import Embedder
from app.core import qdrant_client as qdb

# ── Env + logging ─────────────────────────────────────────────────────────────
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once at startup before any requests are handled.
    Pre-loads the embedding model so the first request isn't slow.
    Validates Qdrant connectivity.
    """
    logger.info("=" * 55)
    logger.info("  MedSwap API — Starting up")
    logger.info("=" * 55)

    # Validate required env vars
    missing = [k for k in ("GROQ_API_KEY",) if not os.environ.get(k)]
    if missing:
        logger.error(f"Missing required environment variables: {missing}")
        raise RuntimeError(f"Missing env vars: {missing}")

    # Pre-load embedding model (avoids cold start on first patient request)
    logger.info("Pre-loading embedding model...")
    Embedder.get()
    logger.info("Embedding model ready.")

    # Validate Qdrant connection
    try:
        stats = qdb.collection_stats()
        logger.info(
            f"Qdrant connected | Collection: '{stats['collection_name']}' | "
            f"Points: {stats['points_count']}"
        )
        if stats["points_count"] == 0:
            logger.warning(
                "Qdrant collection is empty. "
                "Run `python -m app.ingestion.ingest` to populate the database."
            )
    except Exception as e:
        logger.error(f"Qdrant connection failed: {e}")
        logger.warning("Server starting without Qdrant — queries will fail until it's available.")

    logger.info("MedSwap API ready.")
    logger.info("=" * 55)

    yield  # server runs here

    logger.info("MedSwap API shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="MedSwap API",
    description=(
        "Patient-facing medicine information and substitution assistant. "
        "Upload a prescription PDF or type a medicine name / symptom to get "
        "ingredient details and equivalent alternatives."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


# ── CORS ──────────────────────────────────────────────────────────────────────
# Restrict origins in production — open for local dev

ALLOWED_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "*").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Global exception handler ──────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "status_code": 500,
        },
    )


# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(query_router)


# ── Root ──────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    return {
        "service": "MedSwap API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/query/health",
    }


# ── Dev runner ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )