# backend/api/middleware.py
# ─────────────────────────────────────────────────────────────────────────────
# Middleware Configuration
# Middleware runs on EVERY request before it reaches your route handlers.
# We configure CORS here so the React frontend can talk to FastAPI.
# ─────────────────────────────────────────────────────────────────────────────

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


def setup_middleware(app: FastAPI) -> None:
    """
    Attaches all middleware to the FastAPI app.
    Called once during app startup in main.py.
    """

    # ── CORS Middleware ────────────────────────────────────────────────────
    # Tells browsers: "It's OK for these origins to call our API"
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origins_list,   # ["http://localhost:5173", ...]
        allow_credentials=True,                 # Allow cookies/auth headers
        allow_methods=["*"],                    # GET, POST, PUT, DELETE, etc.
        allow_headers=["*"],                    # Any request headers
    )

    logger.info(f"CORS configured for origins: {settings.origins_list}")