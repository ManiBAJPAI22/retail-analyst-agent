"""Streamlit chat UI for the demo. It talks to the API; it never loads the agents itself.

Run the API first, then:  uv run streamlit run src/analyst/ui/app.py
"""

from __future__ import annotations

import contextlib
import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("ANALYST_API_URL", "http://127.0.0.1:8000")
PHOENIX_URL = os.environ.get("PHOENIX_UI_URL", "http://127.0.0.1:6006")
TIMEOUT_S = 300.0  # a local 7B model can take a minute on a combined question

ROLE_HELP = {
    "analyst": "all rows, personal data masked",
    "manager_tx": "Texas customers only",
    "manager_ga": "Georgia customers only",
    "admin": "everything",
}

WAREHOUSE_EXAMPLES = [
    "Which 5 item classes had the most store returns in 2002?",
    "By what percentage did catalog revenue change from 2000 to 2001?",
    "Which 3 product categories sold the most units on the website in 2001?",
]

EXAMPLES = [
    "Which 5 item classes had the most store returns in 2002?",
    "What do customers say about portable electronics with low ratings?",
    "Which Electronics class had the most web returns in 2001, and what do reviewers "
    "complain about in it?",
]


def _md(text: str) -> str:
    """Streamlit renders $...$ as LaTeX; money amounts must stay literal."""
    return text.replace("$", r"\$")


def ask(question: str) -> dict[str, Any]:
    payload = {"question": question, "session_id": st.session_state.get("session_id"),
               "user": st.session_state.get("user") or "anonymous",
               "role": st.session_state.get("role", "analyst")}
    r = httpx.post(f"{API_URL}/ask", json=payload, timeout=TIMEOUT_S)
    if r.status_code != 200:
        detail = r.json().get("detail", r.text) if r.headers.get(
            "content-type", "").startswith("application/json") else r.text
        raise RuntimeError(f"API error {r.status_code}: {detail}")
    body: dict[str, Any] = r.json()
    st.session_state["session_id"] = body["session_id"]
    return body


def new_conversation() -> None:
    if sid := st.session_state.get("session_id"):
        # The server also forgets old sessions on its own.
        with contextlib.suppress(httpx.HTTPError):
            httpx.delete(f"{API_URL}/sessions/{sid}", timeout=10)
    st.session_state["session_id"] = None
    st.session_state["messages"] = []


def show_answer(body: dict[str, Any]) -> None:
    st.caption(f"Answered as role `{body['role']}`")
    if body["rewritten"]:
        st.caption(f"Understood as: {body['standalone_question']}")
    st.markdown(_md(body["answer"]))

    rv = body["reviewer"]
    if body.get("answer_from_result"):
        st.info("Reviewer: the model's written answer contradicted the query result twice, so "
                "the answer above was built directly from the result.", icon="🔁")
    elif rv["ran"]:
        if rv["final_ok"] and rv["initial_ok"]:
            st.success("Reviewer: every number and quote matches the query result and the reviews "
                       "(it does not check that the query itself is right).", icon="✅")
        elif rv["final_ok"]:
            st.info("Reviewer: the first draft had problems; this revised answer passed.",
                    icon="🔁")
        else:
            st.warning("Reviewer: could not verify everything: "
                       + "; ".join(rv["issues"]), icon="⚠️")
    if body["unknown_citations"]:
        st.warning("Cited IDs not among the retrieved reviews: "
                   + ", ".join(body["unknown_citations"]))

    if body["sql"]:
        attempts = body["sql_attempts"]
        label = f"SQL and result ({attempts} attempt{'s' if attempts != 1 else ''})"
        with st.expander(label):
            st.code(body["sql"], language="sql")
            res = body["result"]
            if res:
                st.dataframe([dict(zip(res["columns"], row, strict=False))
                              for row in res["rows"]], width="stretch")
                if res["total_rows"] > len(res["rows"]):
                    st.caption(f"Showing {len(res['rows'])} of {res['total_rows']} rows.")
    if body["cited_reviews"]:
        with st.expander(f"Cited reviews ({len(body['cited_reviews'])})"):
            for rev in body["cited_reviews"]:
                stars = f"{rev['rating']:.0f}★ " if rev.get("rating") is not None else ""
                st.markdown(_md(f"**{rev['review_id']}** · {stars}"
                                f"{rev.get('product_title') or ''}"))
                st.markdown(_md(f"> **{rev.get('title') or ''}** {rev.get('text') or ''}"))
    st.caption(f"{body['llm_calls']} model calls ({body['cached_calls']} cached) · "
               f"{body['latency_seconds']:.1f} s model and tool time")


def main() -> None:
    st.set_page_config(page_title="Retail analyst agent", page_icon="📊", layout="wide")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("session_id", None)

    with st.sidebar:
        st.header("Retail analyst agent")
        st.write("Ask about TPC-DS sales and returns, or what Amazon reviewers say. "
                 "Follow-ups such as *And in 2001?* use the conversation.")
        health: dict[str, Any] = {}
        try:
            health = httpx.get(f"{API_URL}/health", timeout=5).json()
            st.caption(f"API up · model `{health['model']}`")
            if not health.get("reviews_enabled", True):
                st.info("Hosted demo: warehouse questions only. Review search is switched "
                        "off here; the project's README shows it.")
            if cap := health.get("daily_question_cap"):
                st.caption(f"Limited to {cap} questions a day. The first answer after a pause "
                           "takes a few minutes while the GPU wakes up.")
        except httpx.HTTPError:
            st.error(f"API not reachable at {API_URL}")
        st.button("New conversation", on_click=new_conversation)
        st.subheader("Access")
        st.text_input("Your name", key="user", on_change=new_conversation)
        st.selectbox("Role", ROLE_HELP, key="role", on_change=new_conversation,
                     format_func=lambda r: f"{r}: {ROLE_HELP[r]}")
        st.caption("Self-declared in this demo; changing it starts a new conversation.")
        st.subheader("Try")
        for q in (EXAMPLES if health.get("reviews_enabled", True) else WAREHOUSE_EXAMPLES):
            if st.button(q, width="stretch"):
                st.session_state["pending"] = q
        st.markdown(f"[Traces in Phoenix]({PHOENIX_URL})")

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(_md(msg["content"]))
            else:
                show_answer(msg["content"])

    question = st.chat_input("Ask a question") or st.session_state.pop("pending", None)
    if not question:
        return
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(_md(question))
    with st.chat_message("assistant"), st.spinner("Planning, querying and checking..."):
        try:
            body = ask(question)
        except (RuntimeError, httpx.HTTPError) as e:
            st.error(str(e))
            return
        show_answer(body)
    st.session_state["messages"].append({"role": "assistant", "content": body})


main()
