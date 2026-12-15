# NewsGenie

[![tests](https://github.com/ai-bryguy101/NewsGenie/actions/workflows/tests.yml/badge.svg)](https://github.com/ai-bryguy101/NewsGenie/actions/workflows/tests.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-state%20machine-1C3C3C)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

An AI-powered information and news assistant. Routes user messages between
**live news retrieval** (NewsData.io) and **general Q&A grounded with web search**
(DuckDuckGo), all orchestrated by a LangGraph state machine and served through a
Streamlit chat UI.

## Architecture

```
            ┌──────────────┐
   user ──▶ │  Streamlit   │ ──▶ session_state (history, thread_id, category)
            └──────┬───────┘
                   │
                   ▼
            ┌──────────────┐
            │  LangGraph   │   nodes: router → {news | general} → END
            └──────┬───────┘
                   │
        ┌──────────┴───────────┐
        ▼                      ▼
  ┌───────────┐         ┌─────────────┐
  │ NewsData  │         │ DuckDuckGo  │
  │  /latest  │         │   .text()   │
  └───────────┘         └─────────────┘
        │                      │
        └─────── Groq Llama ───┘   (router + answer synthesis)
```

- **Router node** — Groq LLM classifies the message as `news` or `general`
  and picks a NewsData category. Returns strict JSON.
- **News node** — calls NewsData.io for the category. If the API errors or
  returns empty, falls back to DuckDuckGo search over the same query.
- **General node** — runs DuckDuckGo for fresh context, then asks the LLM
  to answer with inline citations.
- **State** is checkpointed via `MemorySaver`, keyed by Streamlit's
  `thread_id`, so multi-turn context is preserved across messages.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env       # fill in GROQ_API_KEY and NEWSDATA_API_KEY
streamlit run app.py
```

Keys can also be pasted directly into the Streamlit sidebar at runtime.

| Variable           | Where to get it                   | Required |
|--------------------|-----------------------------------|----------|
| `GROQ_API_KEY`     | https://console.groq.com          | yes      |
| `NEWSDATA_API_KEY` | https://newsdata.io               | yes for news |
| `GROQ_MODEL`       | default `llama-3.3-70b-versatile` | no       |

## Files

| File              | Purpose                                                   |
|-------------------|-----------------------------------------------------------|
| `app.py`          | Streamlit UI, sidebar controls, session/thread management |
| `graph.py`        | LangGraph: state, router/news/general nodes, fallbacks    |
| `tools.py`        | NewsData.io + DuckDuckGo wrappers with uniform envelopes  |
| `prompts.py`      | Router and answer system prompts                          |
| `docs/REPORT.md`  | Submission report (design, sample outputs, workflow)      |
| `tests/`          | Offline tests for tool envelopes, fallbacks and the router helpers |

## Error handling

Every external call returns `{ok, data, error}`. The graph branches on `ok`:
- Missing API key → user-facing banner in the sidebar + early stop in `app.py`.
- NewsData failure → automatic DuckDuckGo fallback.
- DuckDuckGo failure → graceful apology message; conversation continues.
- LLM failure in the router → defaults to `general` intent so the chat never
  hard-fails on classification.

See `docs/REPORT.md` for the full design write-up and sample outputs.

## Tests

```bash
pip install -r requirements.txt pytest
python -m pytest -q      # no network or API keys needed
```

## License

MIT. See `LICENSE`.
