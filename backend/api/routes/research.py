# backend/api/routes/research.py  (Phase 4 version)
# ─────────────────────────────────────────────────────────────────────────────

import uuid
import time
from fastapi import APIRouter, HTTPException, status

from models.request_models import ResearchRequest
from models.response_models import ResearchResponse, AgentStep
from agents.research_agent import ResearchAgent
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/research", tags=["Research"])

# One shared agent instance for the lifetime of the server
_agent = ResearchAgent()


@router.post(
    "/",
    response_model=ResearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Run a search-augmented research query",
)
async def run_research(request: ResearchRequest) -> ResearchResponse:
    """
    Phase 4: Search-augmented research.
    1. Generates smart search queries from the user's question
    2. Fetches live web results via Tavily
    3. Feeds results + query to Groq LLM
    4. Returns grounded answer with sources
    """
    start_time = time.time()
    session_id = request.session_id or str(uuid.uuid4())

    logger.info(
        f"POST /research | session={session_id} | "
        f"query='{request.query[:80]}'"
    )

    try:
        # ── Run the search-augmented agent ────────────────────────────────
        result = await _agent.research(
            query=request.query,
            max_search_results=request.max_search_results,
        )

        if not result["success"]:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Agent error: {result['error']}",
            )

        # ── Build agent activity steps for the frontend panel ─────────────
        agent_steps = [
            AgentStep(
                agent_name="Search Agent",
                action=f"Generated {result['search_query_count']} search queries",
                output=f"Found {len(result['search_results'])} web results",
            ),
            AgentStep(
                agent_name="Research Agent",
                action="Synthesized answer from search results",
                output=f"Used model: {result['model_used']}",
            ),
        ]

        # ── Only include sources if requested ────────────────────────────
        sources = result["sources"] if request.include_sources else []

        return ResearchResponse(
            session_id=session_id,
            query=request.query,
            summary=result["summary"],
            search_results=result["search_results"],
            agent_steps=agent_steps,
            sources=sources,
            processing_time_seconds=round(time.time() - start_time, 2),
        )

    except HTTPException:
        raise

    except Exception as e:
        logger.error(f"Unexpected error | session={session_id} | error={e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )