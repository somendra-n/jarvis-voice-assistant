"""Optional web search so Jarvis can answer current-affairs questions (local models are out of date)."""

# Only search when the question looks like it needs fresh facts (keeps normal chat fast).
TRIGGERS = (
    "prime minister", "pm of", "president", "chief minister", "minister", "ceo of",
    "current", "latest", "today", "tonight", "this week", "this year", "right now", "recent",
    "news", "weather", "price", "score", "stock", "election", "winner", "who won",
)


def needs_search(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in TRIGGERS)


def search_web(query: str, max_results: int = 3) -> str:
    """Return a short text block of search results, or '' if search is unavailable."""
    try:
        try:
            from ddgs import DDGS
        except ImportError:                      # older package name
            from duckduckgo_search import DDGS
        results = DDGS(timeout=6).text(query, max_results=max_results)
    except Exception:
        return ""
    lines = []
    for r in results or []:
        title = (r.get("title") or "").strip()
        body = (r.get("body") or "").strip()[:300]
        if title or body:
            lines.append(f"- {title}: {body}")
    return "\n".join(lines)
