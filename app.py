"""Streamlit UI for NewsGenie."""
from __future__ import annotations

import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

load_dotenv()

st.set_page_config(page_title="NewsGenie", page_icon="📰", layout="wide")

# ---------- Sidebar ----------

with st.sidebar:
    st.title("NewsGenie")
    st.caption("AI-powered news + Q&A assistant")

    st.subheader("API Keys")
    groq_key = st.text_input(
        "GROQ_API_KEY",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Free key at console.groq.com",
    )
    newsdata_key = st.text_input(
        "NEWSDATA_API_KEY",
        value=os.getenv("NEWSDATA_API_KEY", ""),
        type="password",
        help="Free key at newsdata.io",
    )
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key
    if newsdata_key:
        os.environ["NEWSDATA_API_KEY"] = newsdata_key

    st.subheader("News Category")
    category = st.selectbox(
        "Force a category for news questions:",
        options=["auto", "top", "technology", "business", "sports", "science",
                 "health", "entertainment", "politics", "world"],
        index=0,
        help="'auto' lets the router pick based on your question.",
    )

    if st.button("New conversation"):
        st.session_state.pop("messages", None)
        st.session_state.pop("thread_id", None)
        st.rerun()

    with st.expander("Status"):
        st.write("Groq key:", "✓" if os.getenv("GROQ_API_KEY") else "missing")
        st.write("NewsData key:", "✓" if os.getenv("NEWSDATA_API_KEY") else "missing")

# ---------- Session state ----------

if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# ---------- Lazy graph build ----------

@st.cache_resource(show_spinner=False)
def _get_graph():
    from graph import build_graph
    return build_graph()


# ---------- Main pane ----------

st.title("📰 NewsGenie")
st.write("Ask anything — I'll pull live headlines for news questions, and answer everything else with web-grounded reasoning.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask for news or any question…")
if user_input:
    if not os.getenv("GROQ_API_KEY"):
        st.error("Add a GROQ_API_KEY in the sidebar to start chatting.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            graph = _get_graph()
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            state_in = {
                "messages": [HumanMessage(content=user_input)],
                "selected_category": None if category == "auto" else category,
            }
            try:
                final = graph.invoke(state_in, config=config)
                ai_msgs = [m for m in final["messages"] if isinstance(m, AIMessage)]
                reply = ai_msgs[-1].content if ai_msgs else "(no response)"
            except Exception as exc:
                reply = f"Sorry, something went wrong: `{exc}`"
        st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})
