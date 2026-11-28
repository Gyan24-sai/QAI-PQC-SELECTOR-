"""FastAPI application entrypoint with CORS and artifact lifespan management."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router as api_router
from backend.app.core.job_store import AsyncJobStore, TTLCache
from backend.app.models.classical_engine import (
    DEFAULT_ARTIFACTS_DIR,
    ClassicalPQCRecommender,
)
from backend.app.quantum.hybrid_qml import (
    DEFAULT_QML_CHECKPOINT,
    HybridQMLPQCRecommender,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load trained classical and Hybrid QML artifacts once on startup."""
    app.state.job_store = AsyncJobStore(ttl_seconds=3600.0)
    app.state.backend_cache = TTLCache(ttl_seconds=60.0)

    try:
        app.state.classical_recommender = ClassicalPQCRecommender(
            artifacts_dir=DEFAULT_ARTIFACTS_DIR,
            model_name="xgboost",
        )
        logger.info("Loaded Classical XGBoost recommender artifacts.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Classical recommender failed to load at startup: %s", exc)
        app.state.classical_recommender = None

    try:
        app.state.qml_recommender = HybridQMLPQCRecommender(
            checkpoint_path=DEFAULT_QML_CHECKPOINT,
            artifacts_dir=DEFAULT_ARTIFACTS_DIR,
            backend_mode="aer",
        )
        logger.info("Loaded Hybrid QML PyTorch weights.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Hybrid QML recommender failed to load at startup: %s", exc)
        app.state.qml_recommender = None

    yield

    app.state.job_store.clear()
    app.state.backend_cache.clear()


def create_app() -> FastAPI:
    """Create and configure the PQC QAI FastAPI application."""
    application = FastAPI(
        title="PQC QAI Orchestration API",
        description="Quantum-Assisted Post-Quantum Cryptography Recommendation Engine",
        version="1.0.0",
        lifespan=lifespan,
    )

    default_origins = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://quantum-ai-pqc-selector.local:3000",
    ]
    extra_origins = [
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "").split(",")
        if origin.strip()
    ]

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[*default_origins, *extra_origins],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(api_router)
    return application


app = create_app()
