"""Offline tests for the tool envelopes and graph helpers. No network, no API keys."""
import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tools  # noqa: E402


class _FakeResp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_fetch_news_without_key_returns_error_envelope(monkeypatch):
    monkeypatch.delenv("NEWSDATA_API_KEY", raising=False)
    out = tools.fetch_news("technology")
    assert out == {"ok": False, "data": [], "error": "NEWSDATA_API_KEY is not set."}


def test_fetch_news_maps_articles_and_caps_limit(monkeypatch):
    monkeypatch.setenv("NEWSDATA_API_KEY", "test-key")
    seen = {}

    def fake_get(url, params, timeout):
        seen.update(params)
        return _FakeResp({
            "status": "success",
            "results": [
                {"title": f"T{i}", "source_id": "src", "pubDate": "2026-01-01",
                 "description": "x" * 400, "link": f"https://news.example/{i}"}
                for i in range(8)
            ],
        })

    monkeypatch.setattr(tools.requests, "get", fake_get)
    out = tools.fetch_news("not-a-category", limit=3)
    assert out["ok"] is True
    assert len(out["data"]) == 3
    assert seen["category"] == "top"  # unknown categories fall back to "top"
    assert len(out["data"][0]["snippet"]) == 280


def test_fetch_news_network_error_is_caught(monkeypatch):
    monkeypatch.setenv("NEWSDATA_API_KEY", "test-key")

    def boom(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(tools.requests, "get", boom)
    out = tools.fetch_news()
    assert out["ok"] is False and "request failed" in out["error"]


def test_fetch_news_api_error_status(monkeypatch):
    monkeypatch.setenv("NEWSDATA_API_KEY", "test-key")
    monkeypatch.setattr(tools.requests, "get",
                        lambda *a, **k: _FakeResp({"status": "error", "message": "quota"}))
    assert tools.fetch_news() == {"ok": False, "data": [], "error": "quota"}


def test_web_search_rejects_empty_query():
    assert tools.web_search("   ")["ok"] is False


def test_safe_json_handles_fences_and_noise():
    pytest.importorskip("langgraph")
    import graph

    assert graph._safe_json('```json\n{"intent": "news"}\n```') == {"intent": "news"}
    assert graph._safe_json('Sure! {"intent": "general"} hope that helps') == {"intent": "general"}
    assert graph._safe_json("not json") == {}


def test_route_defaults_to_general():
    pytest.importorskip("langgraph")
    import graph

    assert graph._route({"intent": "news"}) == "news_node"
    assert graph._route({}) == "general_node"
