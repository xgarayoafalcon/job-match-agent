"""Web search for company research, with a call budget and real URLs only."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from smolagents import Tool

SearchFn = Callable[[str, int], list[dict[str, Any]]]
DEFAULT_MAX_SEARCHES = 2
MAX_EMPTY_SEARCHES = 2
BUDGET_EXHAUSTED = (
    "Search budget exhausted. Do not search again: call final_answer now with what you have."
)


def ddgs_search(query: str, max_results: int) -> list[dict[str, Any]]:
    """DuckDuckGo's metasearch through the Bing backend.

    The default "auto" backend can return relative links such as "/go/v1/...",
    which the model then replaces with invented URLs.
    """
    from ddgs import DDGS

    return DDGS().text(query, max_results=max_results, backend="bing")


class CompanySearchTool(Tool):
    name = "web_search"
    description = (
        "Searches the web and returns results with title, URL and snippet. "
        f"You can call it at most {DEFAULT_MAX_SEARCHES} times in total."
    )
    inputs = {"query": {"type": "string", "description": "The search query."}}
    output_type = "string"

    def __init__(
        self,
        search_fn: SearchFn = ddgs_search,
        max_searches: int = DEFAULT_MAX_SEARCHES,
        max_results: int = 5,
    ):
        super().__init__()
        self.search_fn = search_fn
        self.max_searches = max_searches
        self.max_results = max_results
        self.calls = 0
        self.empty_searches = 0
        self.seen_urls: set[str] = set()

    def forward(self, query: str) -> str:
        if self.calls >= self.max_searches or self.empty_searches >= MAX_EMPTY_SEARCHES:
            return BUDGET_EXHAUSTED
        try:
            raw = self.search_fn(query, self.max_results)
        except Exception:  # ddgs raises when a query has no results
            raw = []
        results = [r for r in raw if str(r.get("href", "")).startswith(("http://", "https://"))]
        if not results:
            # An empty search doesn't use up the budget, so the agent can
            # rephrase; MAX_EMPTY_SEARCHES stops it from retrying forever.
            self.empty_searches += 1
            return "No results with a usable URL. Try a shorter query (this one was not counted)."
        self.calls += 1
        lines = []
        for r in results:
            self.seen_urls.add(r["href"])
            lines.append(
                f"- {r.get('title', '').strip()}\n  URL: {r['href']}\n  {r.get('body', '')}"
            )
        remaining = self.max_searches - self.calls
        lines.append(f"\n(Searches left: {remaining})")
        return "\n".join(lines)
