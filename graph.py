"""LangGraph workflow for NewsGenie.

Flow:

    user message
         │
         ▼
    ┌─────────┐    intent=news      ┌───────────┐
    │ router  │────────────────────▶│ news_node │──┐
    └─────────┘                     └───────────┘  │
         │ intent=general                          │
         ▼                                         │
    ┌──────────────┐                               │
    │ general_node │───────────────────────────────┤
    └──────────────┘                               │
                                                   ▼
                                            ┌────────────┐
                                            │  finalize  │──▶ END
                                            └────────────┘
"""
from __future__ import annotations

import json
import os
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

import prompts
import tools


# ---------- State ----------

class GraphState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    intent: Literal["news", "general"]
    category: str
    query: str
    selected_category: str  # from the UI sidebar; overrides router if present
    news: list[dict[str, Any]]
    search: list[dict[str, Any]]
    error: str | None


# ---------- LLM ----------

def _llm():
    """Lazily build the Groq LLM client so import time stays cheap."""
    from langchain_groq import ChatGroq
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    return ChatGroq(model=model, temperature=0.2)


# ---------- Nodes ----------

def router_node(state: GraphState) -> dict[str, Any]:
    """Classify the latest user message and pick a news category if relevant."""
    last_user = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    user_text = last_user.content if last_user else ""

    try:
        resp = _llm().invoke([
            SystemMessage(content=prompts.ROUTER_SYSTEM),
            HumanMessage(content=user_text),
        ])
        parsed = _safe_json(resp.content)
    except Exception as exc:
        # On any LLM failure, fall back to a safe default: general intent.
        return {"intent": "general", "category": "top", "query": "", "error": f"router LLM error: {exc}"}

    intent = parsed.get("intent", "general")
    if intent not in {"news", "general"}:
        intent = "general"

    # Sidebar selection wins when the user explicitly picked a category.
    sidebar_cat = state.get("selected_category")
    category = sidebar_cat or parsed.get("category", "top") or "top"

    return {
        "intent": intent,
        "category": category,
        "query": parsed.get("query", "") or "",
    }


def news_node(state: GraphState) -> dict[str, Any]:
    """Fetch headlines; if NewsData fails or returns empty, fall back to web search."""
    result = tools.fetch_news(category=state.get("category", "top"), query=state.get("query") or None)

    if result["ok"] and result["data"]:
        rendered = _render_news(result["data"])
        ai = _llm().invoke([
            SystemMessage(content=prompts.NEWS_ANSWER_SYSTEM),
            HumanMessage(content=f"Articles:\n{rendered}\n\nUser asked about: {state.get('query') or state.get('category')}"),
        ])
        return {"news": result["data"], "messages": [AIMessage(content=ai.content)], "error": None}

    # Fallback path: NewsData empty or errored — try web search instead.
    fallback_query = state.get("query") or f"latest {state.get('category', 'top')} news"
    search = tools.web_search(fallback_query)
    if search["ok"] and search["data"]:
        rendered = _render_search(search["data"])
        ai = _llm().invoke([
            SystemMessage(content=prompts.GENERAL_ANSWER_SYSTEM),
            HumanMessage(content=(
                f"NewsData returned no usable articles ({result['error']}). "
                f"Use these web results to summarize recent coverage on '{fallback_query}':\n{rendered}"
            )),
        ])
        return {
            "news": [],
            "search": search["data"],
            "messages": [AIMessage(content=ai.content)],
            "error": result["error"],
        }

    # Both sources failed — return a graceful apology so the UI keeps working.
    msg = (
        "I couldn't reach the news services right now. "
        f"NewsData said: {result['error']}. Web search said: {search['error']}. "
        "Please try a different topic, or check API keys and connectivity."
    )
    return {"news": [], "search": [], "messages": [AIMessage(content=msg)], "error": msg}


def general_node(state: GraphState) -> dict[str, Any]:
    """Answer a general query, optionally grounded with a web search."""
    last_user = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    user_text = last_user.content if last_user else ""

    search = tools.web_search(state.get("query") or user_text)
    context = _render_search(search["data"]) if search["ok"] and search["data"] else ""

    prompt = user_text if not context else (
        f"Question: {user_text}\n\nWeb search results:\n{context}"
    )

    try:
        ai = _llm().invoke([
            SystemMessage(content=prompts.GENERAL_ANSWER_SYSTEM),
            HumanMessage(content=prompt),
        ])
        return {"search": search["data"], "messages": [AIMessage(content=ai.content)]}
    except Exception as exc:
        return {
            "messages": [AIMessage(content=f"Sorry, my reasoning engine is unavailable ({exc}).")],
            "error": str(exc),
        }


# ---------- Helpers ----------

def _safe_json(text: str) -> dict[str, Any]:
    """Tolerant JSON parser: strips code fences and extracts the first {...} block."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                pass
    return {}


def _render_news(articles: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"- {a['title']} | {a['source']} | {a['date']} | {a['link']}\n  {a['snippet']}"
        for a in articles
    )


def _render_search(results: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"- {r['title']} ({r['url']})\n  {r['snippet']}" for r in results
    )


# ---------- Build ----------

def _route(state: GraphState) -> str:
    return "news_node" if state.get("intent") == "news" else "general_node"


def build_graph():
    g = StateGraph(GraphState)
    g.add_node("router", router_node)
    g.add_node("news_node", news_node)
    g.add_node("general_node", general_node)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", _route, {"news_node": "news_node", "general_node": "general_node"})
    g.add_edge("news_node", END)
    g.add_edge("general_node", END)

    return g.compile(checkpointer=MemorySaver())
