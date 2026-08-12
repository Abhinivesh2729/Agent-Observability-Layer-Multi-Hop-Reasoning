"""Live integration tests against the real Wikipedia API (no API key needed).
Requires network access; skips gracefully if the network is unavailable."""

import httpx
import pytest

from backend.agent.tools import ToolError, wikipedia_get_page, wikipedia_search


def _network_available() -> bool:
    try:
        httpx.get("https://en.wikipedia.org", timeout=3)
        return True
    except httpx.HTTPError:
        return False


pytestmark = pytest.mark.skipif(not _network_available(), reason="no network access")


def test_wikipedia_search_returns_relevant_results():
    results = wikipedia_search("Python programming language")
    assert results
    assert any("Python" in r["title"] for r in results)


def test_wikipedia_search_raises_on_no_results():
    with pytest.raises(ToolError):
        wikipedia_search("asdkfjhaslkdfjhqwlekjrhqwlkejhasdkfjhqwe")


def test_wikipedia_get_page_returns_extract_with_content():
    page = wikipedia_get_page("Python (programming language)")
    assert page["title"]
    assert len(page["extract"]) > 100


def test_wikipedia_get_page_raises_on_missing_page():
    with pytest.raises(ToolError):
        wikipedia_get_page("Asdkfjhaslkdfjhqwlekjrhqwlkejhasdkfjhqwe_NoSuchPage")
