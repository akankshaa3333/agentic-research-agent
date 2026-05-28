# backend/agents/research_agent.py
# ─────────────────────────────────────────────────────────────────────────────
# Search-Augmented Research Agent — Phase 4
#
# Upgrade from Phase 3:
#   Before: LLM answers from training data only
#   After:  1. Search web with Tavily
#           2. Inject results into prompt as context
#           3. LLM answers based on REAL, CURRENT web data
#
# This pattern is called RAG: Retrieval-Augmented Generation
# ─────────────────────────────────────────────────────────────────────────────

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config.settings import settings
from tools.tavily_tool import TavilySearchTool
from models.response_models import SearchResult
from utils.logger import get_logger
from utils.helpers import Timer, clean_llm_output, truncate_text

logger = get_logger(__name__)


# ── RAG System Prompt ─────────────────────────────────────────────────────────
# Notice: we now tell the LLM it has search context to work from.
# {context} will be filled with real Tavily results at runtime.
RAG_SYSTEM_PROMPT = """You are an expert research assistant with access to \
real-time web search results.

You will be given:
1. A research question from the user
2. Relevant web search results as context

Your job is to:
- Synthesize the search results into a comprehensive, accurate answer
- Prioritize information from the provided sources
- Cite sources inline using [Source N] notation when referencing specific facts
- Add your own expert analysis and connections between sources
- Clearly distinguish what comes from sources vs. your own reasoning
- Note if sources contradict each other

Format your response with:
- A direct answer to the question upfront
- Supporting details organized in clear sections
- A "Key Takeaways" section with 3 bullet points at the end

If the search results don't fully answer the question, say so clearly and
supplement with your training knowledge, labeling it as such."""


RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", RAG_SYSTEM_PROMPT),
    ("human", (
        "Research Question: {query}\n\n"
        "Web Search Results:\n"
        "─────────────────────────────────────\n"
        "{context}\n"
        "─────────────────────────────────────\n\n"
        "Please provide a comprehensive research answer based on "
        "the above search results."
    )),
])


# ── Fallback prompt (used when search returns nothing) ────────────────────────
FALLBACK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert research assistant.
Answer the research question thoroughly using your knowledge.
Note at the end that this answer is based on training data only,
not live web search results."""),
    ("human", "Research Question: {query}"),
])


class ResearchAgent:
    """
    Search-augmented research agent (Phase 4 upgrade).

    Flow for each query:
      1. Generate smart search queries from the user's question
      2. Run Tavily web search (or multiple searches in parallel)
      3. Build a context string from results
      4. Feed query + context to Groq LLM
      5. Return synthesized answer + sources
    """

    def __init__(self):
        # ── LLM ───────────────────────────────────────────────────────────
        self.llm = ChatGroq(
            model=settings.groq_model,
            temperature=0.7,
            max_tokens=2048,
            groq_api_key=settings.groq_api_key,
        )

        # ── Search tool ───────────────────────────────────────────────────
        self.search_tool = TavilySearchTool()

        # ── Parser ────────────────────────────────────────────────────────
        self.output_parser = StrOutputParser()

        # ── Two chains: RAG (with search) and fallback (without) ──────────
        self.rag_chain = RAG_PROMPT | self.llm | self.output_parser
        self.fallback_chain = FALLBACK_PROMPT | self.llm | self.output_parser

        logger.info(f"ResearchAgent (Phase 4) initialized | model={settings.groq_model}")

    def _build_search_queries(self, query: str) -> list[str]:
        """
        Breaks a complex research question into 2-3 focused search queries.

        Why? One broad query often misses specific facts. Multiple targeted
        queries cast a wider, more precise net.

        Example:
          Input:  "What are the health impacts of microplastics in drinking water?"
          Output: [
            "microplastics drinking water health effects 2024",
            "microplastics human body scientific studies",
            "WHO microplastics water safety guidelines"
          ]

        For Phase 4 we do this with simple string manipulation.
        In Phase 5 (LangGraph) the Planner agent will do this with AI.
        """
        # Strategy 1: use the original query directly
        queries = [query]

        # Strategy 2: add a "recent/latest" variant for time-sensitive topics
        time_keywords = ["latest", "2024", "2025", "recent", "current", "new"]
        has_time_word = any(kw in query.lower() for kw in time_keywords)
        if not has_time_word and len(query) < 120:
            queries.append(f"{query} latest developments 2024")

        # Strategy 3: add a "research/study" variant for scientific topics
        science_keywords = ["health", "science", "research", "study", "effect"]
        has_science = any(kw in query.lower() for kw in science_keywords)
        if has_science:
            queries.append(f"{query} scientific research findings")

        # Cap at 3 queries to avoid over-searching
        return queries[:3]

    def _format_sources(self, results: list[SearchResult]) -> list[str]:
        """
        Extracts unique, clean source URLs from search results.
        Used to populate the `sources` field in the API response.
        """
        seen = set()
        sources = []
        for r in results:
            if r.url and r.url not in seen:
                seen.add(r.url)
                sources.append(r.url)
        return sources

    async def research(
        self,
        query: str,
        max_search_results: int = 5,
    ) -> dict:
        """
        Full RAG research pipeline.

        Args:
            query: The user's research question
            max_search_results: How many web results to fetch

        Returns:
            {
              success: bool,
              summary: str,          ← AI-generated answer
              search_results: list,  ← Raw search results
              sources: list[str],    ← Source URLs
              processing_time: float,
              model_used: str,
              search_query_count: int,
              error: str | None
            }
        """
        logger.info(f"ResearchAgent.research() | query='{truncate_text(query, 80)}'")

        with Timer() as timer:
            try:
                # ── Step 1: Generate search queries ───────────────────────
                search_queries = self._build_search_queries(query)
                logger.info(f"Generated {len(search_queries)} search queries")

                # ── Step 2: Run web search ─────────────────────────────────
                # Use multi_search if we have multiple queries (runs in parallel)
                # Use regular search if just one query
                if len(search_queries) == 1:
                    search_results = await self.search_tool.search(
                        query=search_queries[0],
                        max_results=max_search_results,
                        search_depth="basic",
                    )
                else:
                    search_results = await self.search_tool.multi_search(
                        queries=search_queries,
                        max_results_per_query=max(2, max_search_results // len(search_queries)),
                    )
                    # Trim to max_search_results
                    search_results = search_results[:max_search_results]

                logger.info(f"Search returned {len(search_results)} results")

                # ── Step 3: Build context from results ────────────────────
                if search_results:
                    # Format results into a readable context block
                    context_parts = []
                    for i, result in enumerate(search_results, 1):
                        context_parts.append(
                            f"[Source {i}] {result.title}\n"
                            f"URL: {result.url}\n"
                            f"Content: {truncate_text(result.content, 800)}"
                        )
                    context = "\n\n".join(context_parts)

                    # ── Step 4a: RAG chain (search results available) ──────
                    logger.info("Running RAG chain with search context")
                    raw_output = await self.rag_chain.ainvoke({
                        "query": query,
                        "context": context,
                    })
                else:
                    # ── Step 4b: Fallback chain (no results) ──────────────
                    logger.warning("No search results — falling back to LLM-only")
                    raw_output = await self.fallback_chain.ainvoke({
                        "query": query,
                    })

                # ── Step 5: Clean and return ──────────────────────────────
                summary = clean_llm_output(raw_output)
                sources = self._format_sources(search_results)

                logger.info(
                    f"ResearchAgent complete | "
                    f"time={timer.elapsed}s | "
                    f"sources={len(sources)} | "
                    f"answer_length={len(summary)} chars"
                )

                return {
                    "success": True,
                    "summary": summary,
                    "search_results": search_results,
                    "sources": sources,
                    "processing_time": timer.elapsed,
                    "model_used": settings.groq_model,
                    "search_query_count": len(search_queries),
                    "error": None,
                }

            except Exception as e:
                logger.error(f"ResearchAgent.research() failed | error={e}", exc_info=True)
                return {
                    "success": False,
                    "summary": "",
                    "search_results": [],
                    "sources": [],
                    "processing_time": timer.elapsed,
                    "model_used": settings.groq_model,
                    "search_query_count": 0,
                    "error": str(e),
                }

    async def quick_answer(self, query: str) -> str:
        """Convenience method — returns just the summary string."""
        result = await self.research(query)
        if result["success"]:
            return result["summary"]
        raise RuntimeError(f"Research failed: {result['error']}")