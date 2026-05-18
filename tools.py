"""External data tools: NewsData.io for headlines, DuckDuckGo for web search.

Both helpers return a uniform envelope:
    {"ok": bool, "data": <list>, "error": <str|None>}
so the LangGraph nodes can branch on failure without try/except sprawl.
"""
from __future__ import annotations

import os
from typing import Any

import requests

NEWSDATA_URL = "https://newsdata.io/api/1/latest"

VALID_CATEGORIES = {
    "business", "technology", "sports", "science", "health",
    "entertainment", "politics", "world", "top",
}


def fetch_news(category: str = "top", query: str | None = None, limit: int = 5) -> dict[str, Any]:
    """Fetch recent headlines from NewsData.io for a given category."""
    api_key = os.getenv("NEWSDATA_API_KEY")
    if not api_key:
        return {"ok": False, "data": [], "error": "NEWSDATA_API_KEY is not set."}

    category = category if category in VALID_CATEGORIES else "top"
    params = {
        "apikey": api_key,
        "category": category,
        "language": "en",
    }
    if query:
        params["q"] = query

    try:
        resp = requests.get(NEWSDATA_URL, params=params, timeout=10)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        return {"ok": False, "data": [], "error": f"NewsData.io request failed: {exc}"}
    except ValueError as exc:
        return {"ok": False, "data": [], "error": f"NewsData.io returned non-JSON: {exc}"}

    if payload.get("status") != "success":
        return {"ok": False, "data": [], "error": payload.get("message", "Unknown NewsData error")}

    articles = []
    for item in (payload.get("results") or [])[:limit]:
        articles.append({
            "title": item.get("title") or "(untitled)",
            "source": item.get("source_id") or "unknown",
            "date": item.get("pubDate") or "",
            "snippet": (item.get("description") or "")[:280],
            "link": item.get("link") or "",
        })
    return {"ok": True, "data": articles, "error": None}


def web_search(query: str, limit: int = 5) -> dict[str, Any]:
    """Search the web via DuckDuckGo (no API key required)."""
    if not query or not query.strip():
        return {"ok": False, "data": [], "error": "Empty search query."}

    try:
        # Import lazily so the app can still start if the package is missing.
        from duckduckgo_search import DDGS
    except ImportError as exc:
        return {"ok": False, "data": [], "error": f"duckduckgo-search not installed: {exc}"}

    try:
        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=limit))
    except Exception as exc:  # DDG raises a variety of network/parse errors
        return {"ok": False, "data": [], "error": f"DuckDuckGo search failed: {exc}"}

    results = [
        {
            "title": r.get("title", ""),
            "url": r.get("href", ""),
            "snippet": r.get("body", "")[:280],
        }
        for r in raw
    ]
    return {"ok": True, "data": results, "error": None}
