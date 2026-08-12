"""Real Wikipedia research tools — no API key required.

wikipedia_search   -> MediaWiki search API (relevance-ranked results)
wikipedia_get_page -> MediaWiki parse API, lead section (infobox + intro prose)

Note: the simpler REST "page summary" endpoint was tried first but only
returns the lead paragraph, which frequently omits key facts that live in the
infobox or later in the lead section (e.g. OpenAI's founders aren't named in
its lead paragraph). The MediaWiki `action=parse&section=0` endpoint returns
the full lead section including the infobox, which is far more useful for
multi-hop research and still needs no API key.
"""

from __future__ import annotations

import html
import re

import httpx

from backend.config import settings

_SEARCH_URL = "https://en.wikipedia.org/w/api.php"
_PARSE_URL = "https://en.wikipedia.org/w/api.php"
_MAX_EXTRACT_CHARS = 4000

_client = httpx.Client(
    timeout=10.0,
    headers={"User-Agent": settings.wikipedia_user_agent},
)


class ToolError(Exception):
    """Raised for any Wikipedia tool failure (network, 404, malformed response)."""


def _clean_parsed_html(raw_html: str) -> str:
    raw_html = re.sub(r"<style[^>]*>.*?</style>", " ", raw_html, flags=re.DOTALL)
    raw_html = re.sub(r"<script[^>]*>.*?</script>", " ", raw_html, flags=re.DOTALL)
    raw_html = re.sub(
        r'<sup[^>]*class="reference".*?</sup>', " ", raw_html, flags=re.DOTALL
    )
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw_html))
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def wikipedia_search(query: str, limit: int = 3) -> list[dict[str, str]]:
    """Returns [{"title": ..., "snippet": ...}, ...] ranked by relevance."""
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "srlimit": limit,
    }
    try:
        response = _client.get(_SEARCH_URL, params=params)
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPError as exc:
        raise ToolError(f"Wikipedia search failed: {exc}") from exc

    try:
        results = data["query"]["search"]
    except KeyError as exc:
        raise ToolError(f"Malformed Wikipedia search response: missing {exc}") from exc

    if not results:
        raise ToolError(f"No Wikipedia results for query: {query!r}")

    return [
        {"title": r["title"], "snippet": _strip_html(r.get("snippet", ""))}
        for r in results
    ]


def wikipedia_get_page(title: str) -> dict[str, str]:
    """Returns {"title": ..., "extract": ..., "url": ...} — the lead section
    (infobox + intro prose) of a Wikipedia article, no API key required."""
    params = {
        "action": "parse",
        "page": title,
        "prop": "text",
        "section": 0,
        "format": "json",
    }
    try:
        response = _client.get(_PARSE_URL, params=params)
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPError as exc:
        raise ToolError(f"Wikipedia page fetch failed: {exc}") from exc

    if "error" in data:
        raise ToolError(f"Wikipedia page not found: {title!r} ({data['error'].get('info')})")

    try:
        raw_html = data["parse"]["text"]["*"]
        resolved_title = data["parse"]["title"]
    except KeyError as exc:
        raise ToolError(f"Malformed Wikipedia parse response: missing {exc}") from exc

    extract = _clean_parsed_html(raw_html)[:_MAX_EXTRACT_CHARS]
    if not extract:
        raise ToolError(f"Wikipedia page has no extractable text: {title!r}")

    return {
        "title": resolved_title,
        "extract": extract,
        "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
    }


def _strip_html(text: str) -> str:
    import html
    import re

    return html.unescape(re.sub(r"<[^>]+>", "", text))
