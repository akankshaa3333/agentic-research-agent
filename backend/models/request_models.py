# backend/models/request_models.py
# ─────────────────────────────────────────────────────────────────────────────
# Request Models
# These define the shape of data coming INTO our API.
# FastAPI uses these for automatic validation and OpenAPI docs.
# ─────────────────────────────────────────────────────────────────────────────

from pydantic import BaseModel, Field, field_validator
from typing import Optional


class ResearchRequest(BaseModel):
    """
    The body of a POST /research request.
    The user sends their query and optional settings.
    """

    query: str = Field(
        ...,                              # ... means required
        min_length=3,
        max_length=1000,
        description="The research question to investigate",
        examples=["What are the latest breakthroughs in quantum computing?"],
    )

    session_id: Optional[str] = Field(
        default=None,
        description="Pass an existing session ID to continue a conversation",
    )

    max_search_results: int = Field(
        default=5,
        ge=1,    # greater than or equal to 1
        le=10,   # less than or equal to 10
        description="How many web results to fetch per search",
    )

    include_sources: bool = Field(
        default=True,
        description="Whether to include source URLs in the response",
    )

    @field_validator("query")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        """Automatically trim leading/trailing spaces from the query."""
        return v.strip()


class HistoryRequest(BaseModel):
    """Request body for fetching conversation history."""

    session_id: str = Field(
        ...,
        min_length=1,
        description="The session whose history to retrieve",
    )

    limit: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Maximum number of history items to return",
    )