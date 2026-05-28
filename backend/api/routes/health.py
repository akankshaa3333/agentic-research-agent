# backend/api/routes/health.py
# ─────────────────────────────────────────────────────────────────────────────
# Health Check Route
# GET /health — used by monitoring tools, Docker, and load balancers
# to confirm the service is alive.
# ─────────────────────────────────────────────────────────────────────────────

from fastapi import APIRouter
from models.response_models import HealthResponse
from config.settings import settings

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Returns app status. Always fast — no DB or LLM calls."""
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        app_name=settings.app_name,
    )