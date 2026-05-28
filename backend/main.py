# backend/main.py

import uvicorn
from fastapi import FastAPI
from contextlib import asynccontextmanager

from config.settings import settings
from utils.logger import setup_logging, get_logger
from api.middleware import setup_middleware
from api.routes import research, health

# Setup logging
setup_logging()
logger = get_logger(__name__)


# ── App Lifespan ───────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):

    # STARTUP
    logger.info("=" * 60)
    logger.info(f"  {settings.app_name} v{settings.app_version}")
    logger.info(f"  Debug mode : {settings.debug}")
    logger.info(f"  LLM model  : {settings.groq_model}")
    logger.info(f"  Memory     : {settings.memory_backend}")
    logger.info("=" * 60)

    yield

    # SHUTDOWN
    logger.info("Server shutting down...")


# ── FastAPI App ───────────────────────────────────────
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Agentic Research AI System",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Middleware
setup_middleware(app)

# Routes
app.include_router(health.router)
app.include_router(research.router)

logger.info("All routes registered successfully")


# ── Run Server ────────────────────────────────────────
if __name__ == "__main__":

    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )