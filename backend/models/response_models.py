# backend/models/response_models.py
# ─────────────────────────────────────────────────────────────────────────────
# Response Models
# These define the shape of data going OUT of our API.
# The frontend can rely on these shapes always being consistent.
# ─────────────────────────────────────────────────────────────────────────────

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class SearchResult(BaseModel):
    """A single web search result from Tavily."""

    title: str
    url: str
    content: str                          # Snippet / summary of the page
    score: Optional[float] = None         # Relevance score from Tavily


class AgentStep(BaseModel):
    """
    Represents one step taken by an agent during research.
    The frontend uses this to show the "Agent Activity" panel.
    """

    agent_name: str                       # e.g. "Planner", "Search", "Critic"
    action: str                           # What the agent did
    output: Optional[str] = None          # What it produced
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ResearchResponse(BaseModel):
    """
    The full response returned after a research query completes.
    """

    session_id: str                       # So the frontend can continue the session
    query: str                            # Echo back the original query
    summary: str                          # The final synthesized answer
    search_results: list[SearchResult] = []
    agent_steps: list[AgentStep] = []     # Step-by-step agent trace
    sources: list[str] = []              # Deduplicated source URLs
    processing_time_seconds: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class HistoryItem(BaseModel):
    """One item in the conversation history."""

    query: str
    summary: str
    timestamp: datetime
    session_id: str


class HistoryResponse(BaseModel):
    """Response for the /history endpoint."""

    session_id: str
    items: list[HistoryItem]
    total_count: int


class ErrorResponse(BaseModel):
    """Standardized error shape — always the same structure."""

    error: str
    detail: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class HealthResponse(BaseModel):
    """Response for the GET /health endpoint."""

    status: str                           # "healthy" or "degraded"
    version: str
    app_name: str