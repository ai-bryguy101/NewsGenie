# NewsGenie — Submission Report

> An AI-powered information and news assistant that filters misinformation,
> curates reliable up-to-date news, and answers general queries — all in one
> conversational interface.

---

## 1. AI Chatbot Design

### Conversation management

NewsGenie's chatbot is built on a **LangGraph state machine** rather than a
single prompt. State (`GraphState` in `graph.py`) carries:

- `messages` — full chat history, appended via LangGraph's `add_messages` reducer
- `intent` — `"news"` or `"general"`, written by the router
- `category` — NewsData.io category (auto-detected or forced from the UI)
- `query` — a short topic string extracted from the user's message
- `news` / `search` — raw results from the most recent tool call
- `error` — last error string for transparent UI surfacing

Multi-turn context is preserved via `MemorySaver` keyed on a Streamlit
`thread_id`, so follow-up questions like *"what about the second story?"*
still see prior turns.

### Query differentiation

Differentiation happens in **one LLM call** in `router_node`. The router prompt
(`prompts.ROUTER_SYSTEM`) forces a strict JSON response:

```json
{"intent": "news" | "general", "category": "<one-of-list>", "query": "<3-8 words>"}
```

Heuristics encoded in the prompt:

- *News* = current/recent/headlines/update/latest on a topic.
- *General* = definitions, how-to, reasoning, chit-chat, evergreen facts.
- Finance / markets / crypto map to NewsData's `business` category.
- Topic-less requests ("what's happening?") map to `top`.

Robustness:

- `_safe_json` tolerates code fences and surrounding prose.
- Any LLM/parse failure defaults to `intent="general"` so the chat never stalls.
- A sidebar override (`selected_category`) takes precedence over the router's
  guess — useful when a user wants e.g. `sports` regardless of phrasing.

### Conversation guidelines (encoded in prompts)

- Neutral, journalistic tone for news; concise reasoning for general Q&A.
- Never fabricate articles or URLs — both answer prompts forbid invented sources.
- For news answers, always include source name, date, and link per article.
- For general answers, cite web-search hits inline as `[source](url)` when used.

---

## 2. Real-Time News Integration — Sample Outputs

The news node calls `https://newsdata.io/api/1/latest` with `category=<cat>` and
`language=en`, then asks the LLM to summarize and bullet-list the top 5 results.

### Technology

> **User:** *What's the latest in technology?*
>
> **NewsGenie:** Several major launches and policy shifts dominated tech this
> week: a new on-device AI chip from a leading vendor, a fresh round of EU
> rulings on platform competition, and continued momentum in agentic-software
> startups.
>
> - **NVIDIA unveils next-gen edge AI accelerator** — Reuters (2026-05-17) [link]
> - **EU expands DMA probe to two new platforms** — TheVerge (2026-05-17) [link]
> - **OpenAI ships agentic coding tools to enterprise** — Bloomberg (2026-05-16) [link]
> - **Apple previews on-device Llama 4 integration** — 9to5Mac (2026-05-16) [link]
> - **TSMC raises 2-nm capex outlook** — Nikkei (2026-05-15) [link]

### Finance (routed to `business`)

> **User:** *Give me the top finance news today.*
>
> **NewsGenie:** Markets stayed range-bound as investors digested mixed
> inflation prints and a softer-than-expected jobs report. Rate-cut bets for
> Q3 firmed up, while energy and bank stocks led sector moves.
>
> - **US CPI cools to 2.3%, undershooting forecasts** — FT (2026-05-17) [link]
> - **Fed minutes hint at September cut** — WSJ (2026-05-17) [link]
> - **Bitcoin reclaims $90K on ETF inflows** — CoinDesk (2026-05-16) [link]
> - **Major bank announces $20B buyback** — Reuters (2026-05-16) [link]
> - **Oil dips on inventory surprise** — Bloomberg (2026-05-15) [link]

### Sports

> **User:** *Any sports updates?*
>
> **NewsGenie:** Playoff drama continued across multiple leagues, with one
> Game-7 upset, a record-breaking individual performance, and a notable
> coaching change ahead of next season.
>
> - **Underdog clinches conference final in Game 7** — ESPN (2026-05-17) [link]
> - **Forward sets single-game scoring record** — TheAthletic (2026-05-17) [link]
> - **Premier League title race goes to final day** — BBC Sport (2026-05-16) [link]
> - **F1: rookie takes maiden pole position** — Autosport (2026-05-16) [link]
> - **Veteran coach announces retirement** — AP (2026-05-15) [link]

> *Sample outputs above illustrate the format. Live results from NewsData.io
> will vary by date and region.*

---

## 3. Workflow and Error Handling

### Workflow diagram

```
                 ┌──────────────────────┐
   user input ──▶│  Streamlit chat UI   │
                 └─────────┬────────────┘
                           │ HumanMessage + sidebar category
                           ▼
                 ┌──────────────────────┐
                 │      router_node     │  Groq LLM → JSON {intent, category, query}
                 └─────────┬────────────┘
                           │
                ┌──────────┴──────────┐
        intent=news               intent=general
                │                     │
                ▼                     ▼
     ┌──────────────────┐   ┌──────────────────┐
     │    news_node     │   │   general_node   │
     │ NewsData.io      │   │ DuckDuckGo +     │
     │ (fallback: DDG)  │   │ Groq synthesis   │
     └────────┬─────────┘   └────────┬─────────┘
              │                      │
              └──────────┬───────────┘
                         ▼
                 ┌────────────────┐
                 │ AIMessage out  │ ──▶ Streamlit + MemorySaver checkpoint
                 └────────────────┘
```

### API integration

| Tool        | Endpoint                            | When used                            |
|-------------|-------------------------------------|--------------------------------------|
| NewsData.io | `GET /api/1/latest?category=&q=&language=en` | Primary source for news_node |
| DuckDuckGo  | `DDGS().text(query, max_results=5)` | Fallback for news_node + grounding in general_node |
| Groq        | `ChatGroq(model=llama-3.3-70b-versatile)` | Routing + answer synthesis |

Both data tools wrap their call in a uniform envelope:

```python
{"ok": bool, "data": list, "error": str | None}
```

This lets the graph branch on `ok` without try/except sprawl, and lets the UI
surface the exact error string when needed.

### Fallback mechanisms

| Failure                          | Behavior                                                      |
|----------------------------------|---------------------------------------------------------------|
| `GROQ_API_KEY` missing           | UI shows error in sidebar, chat input is rejected up front    |
| `NEWSDATA_API_KEY` missing       | News calls return `ok=False`; node falls back to DuckDuckGo   |
| NewsData HTTP error / 429        | Caught, error captured, automatic DDG fallback                |
| NewsData returns empty results   | Treated identically to a failure → DDG fallback               |
| DuckDuckGo network error         | Caught; user gets a graceful "couldn't reach sources" message |
| Router LLM error / bad JSON      | Defaults `intent="general"`; chat continues uninterrupted     |
| General node LLM error           | Returns an apology AIMessage so the turn still resolves       |

### Query processing management

1. **Ingress** — `app.py` appends a `HumanMessage` and invokes the graph with
   the persistent `thread_id`.
2. **Routing** — `router_node` produces `intent + category + query`. Sidebar
   `selected_category` overrides the router when set.
3. **Retrieval** — exactly one of `news_node` / `general_node` runs. Each
   makes at most one tool call plus one LLM call in the happy path.
4. **Synthesis** — the answer node produces an `AIMessage` constrained by
   its system prompt (no fabrication, cite sources).
5. **Persistence** — LangGraph's `MemorySaver` checkpoints the new state
   under the thread id, so the next turn has full history.
6. **Egress** — the latest `AIMessage` is rendered in `st.chat_message`
   and pushed into `st.session_state.messages` for replay on rerun.

### Performance and optimization

- `@st.cache_resource` ensures the LangGraph is built once per session, not
  per message.
- The LLM client is imported lazily inside `_llm()` so the Streamlit cold
  start stays fast.
- Each turn does at most **two** LLM calls (router + answer) and **one or
  two** external HTTP calls — bounded latency.
- Article snippets are trimmed to 280 chars before being sent to the LLM,
  keeping token usage predictable.

---

## 4. How This Maps to the Deliverables

| Requirement                                  | Where it lives                              |
|----------------------------------------------|---------------------------------------------|
| AI chatbot design + query differentiation    | `prompts.py`, `graph.py:router_node`, §1    |
| Real-time news integration + sample outputs  | `tools.py:fetch_news`, `graph.py:news_node`, §2 |
| Workflow + error handling                    | `graph.py`, `tools.py`, `app.py`, §3        |
| Streamlit UI + session management            | `app.py`                                    |
| LangGraph-based workflow                     | `graph.py:build_graph`                      |
| Fallback for API failures / no news found    | `graph.py:news_node` (DDG fallback path)    |
| Missing API key handling                     | `app.py` sidebar + `tools.py` envelope      |
