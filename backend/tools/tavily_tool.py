# backend/tools/tavily_tool.py
# ─────────────────────────────────────────────────────────────────────────────
# Tavily Search Tool
#
# Wraps the Tavily Python SDK into a clean, reusable async tool.
# Tavily is purpose-built for AI agents — it returns clean summaries
# of web pages instead of raw HTML, so LLMs can read them directly.
#
# Why Tavily over Google/Bing?
#   - Returns pre-processed content (not raw HTML)
#   - Built for LLM consumption
#   - Provides relevance scores
#   - Fast and reliable for agentic workflows
# ─────────────────────────────────────────────────────────────────────────────

import asyncio
from typing import Optional
from tavily import TavilyClient, AsyncTavilyClient

from config.settings import settings
from models.response_models import SearchResult
from utils.logger import get_logger
from utils.helpers import Timer, truncate_text

logger = get_logger(__name__)


class TavilySearchTool:
    """
    Async wrapper around the Tavily Search API.

    Provides two search modes:
      - search()        : General web search, returns multiple results
      - search_context(): Returns a single merged context string
                          (ideal for feeding directly into an LLM prompt)
    """

    def __init__(self):
        # Sync client (used as fallback and for some operations)
        self.client = TavilyClient(api_key=settings.tavily_api_key)

        # Async client (preferred — non-blocking)
        self.async_client = AsyncTavilyClient(api_key=settings.tavily_api_key)

        logger.info("TavilySearchTool initialized")

    async def search(
        self,
        query: str,
        max_results: int = 5,
        search_depth: str = "basic",      # "basic" (fast) or "advanced" (thorough)
        include_answer: bool = True,       # Tavily's own AI summary of results
        include_domains: Optional[list[str]] = None,   # Whitelist domains
        exclude_domains: Optional[list[str]] = None,   # Blacklist domains
    ) -> list[SearchResult]:
        """
        Performs a web search and returns structured results.

        Args:
            query: The search query string
            max_results: Number of results to return (1-10)
            search_depth: "basic" for speed, "advanced" for depth
            include_answer: Whether to include Tavily's own AI answer
            include_domains: Only return results from these domains
            exclude_domains: Never return results from these domains

        Returns:
            List of SearchResult objects, sorted by relevance score

        Real-world analogy:
            Like asking a research librarian to find articles —
            they come back with a stack of pre-read, summarized papers.
        """
        logger.info(
            f"TavilySearch | query='{truncate_text(query, 60)}' | "
            f"max={max_results} | depth={search_depth}"
        )

        with Timer() as timer:
            try:
                # ── Call Tavily async API ──────────────────────────────────
                response = await self.async_client.search(
                    query=query,
                    max_results=max_results,
                    search_depth=search_depth,
                    include_answer=include_answer,
                    include_domains=include_domains or [],
                    exclude_domains=exclude_domains or [],
                )

                # ── Parse results into our SearchResult model ──────────────
                # response["results"] is a list of dicts like:
                # {
                #   "title": "...",
                #   "url": "...",
                #   "content": "...",   ← pre-processed page content
                #   "score": 0.95       ← relevance score 0-1
                # }
                results = []
                for item in response.get("results", []):
                    results.append(SearchResult(
                        title=item.get("title", "No title"),
                        url=item.get("url", ""),
                        content=item.get("content", ""),
                        score=item.get("score"),
                    ))

                logger.info(
                    f"TavilySearch complete | "
                    f"results={len(results)} | "
                    f"time={timer.elapsed}s"
                )
                return results

            except Exception as e:
                logger.error(f"TavilySearch failed | query='{query}' | error={e}")
                # Return empty list instead of crashing the whole pipeline
                # The agent can still answer from its training data
                return []

    async def search_context(
        self,
        query: str,
        max_results: int = 5,
        max_tokens: int = 4000,
    ) -> str:
        """
        Returns a single merged string of all search results.
        Perfect for injecting directly into an LLM prompt as context.

        Instead of:
            [SearchResult(...), SearchResult(...), ...]

        Returns:
            "Source 1: Title\nURL: ...\nContent: ...\n\nSource 2: ..."

        The LLM can then read this like a document and answer based on it.
        """
        logger.info(f"TavilySearch.search_context | query='{truncate_text(query, 60)}'")

        results = await self.search(query=query, max_results=max_results)

        if not results:
            return "No web search results found for this query."

        # ── Format results into a readable context string ──────────────────
        context_parts = []
        total_chars = 0
        # Rough estimate: 1 token ≈ 4 characters
        max_chars = max_tokens * 4

        for i, result in enumerate(results, 1):
            part = (
                f"[Source {i}] {result.title}\n"
                f"URL: {result.url}\n"
                f"Content: {result.content}\n"
            )

            # Stop adding results if we'd exceed the token budget
            if total_chars + len(part) > max_chars:
                logger.debug(f"Token budget reached at result {i}, stopping")
                break

            context_parts.append(part)
            total_chars += len(part)

        return "\n---\n".join(context_parts)

    async def multi_search(
        self,
        queries: list[str],
        max_results_per_query: int = 3,
    ) -> list[SearchResult]:
        """
        Runs multiple search queries concurrently.
        Much faster than running them one by one.

        Real-world analogy:
            Instead of sending researchers one at a time,
            you send them all simultaneously and collect everything.

        Uses asyncio.gather() which runs coroutines in parallel.
        """
        logger.info(f"TavilySearch.multi_search | {len(queries)} queries")

        # ── Create all search tasks ────────────────────────────────────────
        # asyncio.gather runs all these coroutines concurrently
        tasks = [
            self.search(query=q, max_results=max_results_per_query)
            for q in queries
        ]

        # Wait for ALL searches to complete simultaneously
        results_lists = await asyncio.gather(*tasks, return_exceptions=True)

        # ── Flatten results and deduplicate by URL ─────────────────────────
        all_results = []
        seen_urls = set()

        for results in results_lists:
            if isinstance(results, Exception):
                # One query failed — log it but keep the others
                logger.warning(f"One search query failed: {results}")
                continue

            for result in results:
                if result.url not in seen_urls:
                    seen_urls.add(result.url)
                    all_results.append(result)

        # Sort by score (highest relevance first)
        all_results.sort(key=lambda r: r.score or 0, reverse=True)

        logger.info(f"multi_search complete | total_unique_results={len(all_results)}")
        return all_results