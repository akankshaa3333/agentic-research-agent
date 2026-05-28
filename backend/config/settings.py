# backend/config/settings.py
# ─────────────────────────────────────────────────────────────────────────────
# Settings Module
# Reads environment variables from .env using pydantic-settings.
# All other modules import the `settings` object from here.
# ─────────────────────────────────────────────────────────────────────────────

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from functools import lru_cache


class Settings(BaseSettings):
    """
    Central settings class.
    Automatically reads variables from .env file.
    """

    # ── ENV CONFIG ──────────────────────────────────────────────────────────
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── GROQ SETTINGS ───────────────────────────────────────────────────────
    groq_api_key: str = Field(
        ...,
        description="Groq API key"
    )

    groq_model: str = Field(
        default="llama3-8b-8192",
        description="Groq model name"
    )

    # ── TAVILY SETTINGS ────────────────────────────────────────────────────
    tavily_api_key: str = Field(
        ...,
        description="Tavily Search API key"
    )

    # ── APP SETTINGS ───────────────────────────────────────────────────────
    app_name: str = Field(default="Agentic Research Agent")
    app_version: str = Field(default="1.0.0")

    debug: bool = Field(default=True)
    log_level: str = Field(default="INFO")

    # ── SERVER SETTINGS ────────────────────────────────────────────────────
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)

    allowed_origins: str = Field(
        default="http://localhost:5173,http://localhost:3000"
    )

    # ── MEMORY SETTINGS ────────────────────────────────────────────────────
    memory_backend: str = Field(default="sqlite")

    sqlite_db_path: str = Field(default="./research.db")

    max_history_items: int = Field(default=50)

    # ── HELPER FUNCTION ────────────────────────────────────────────────────
    @property
    def origins_list(self) -> list[str]:
        """
        Convert comma-separated origins into list
        """
        return [
            origin.strip()
            for origin in self.allowed_origins.split(",")
        ]


# ── CACHE SETTINGS OBJECT ───────────────────────────────────────────────────
@lru_cache()
def get_settings() -> Settings:
    return Settings()


# Easy import anywhere:
# from config.settings import settings
settings = get_settings()