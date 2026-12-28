"""Streamlit dashboard for DarkPatternGuard."""
import hashlib

import streamlit as st

from src.classifier import RULES_BY_VERSION, RULES_VERSION, classify_snippet
from src.db import get_connection
from src.explain_service import explain_with_guidance
from src.pipeline import check_url

PLAIN = {
    "drip_pricing": "Drip pricing: a fee that appears late",
    "default_optin": "Default opt-in: an extra that is already ticked",
    "false_urgency": "False urgency: pressure to hurry",
}

DEFAULT_SNIPPET = (
    "Booking fee: £3.50\n"
    "[x] Add travel insurance for £4.99\n"
    "Only 2 tickets left at this price!"
)

st.set_page_config(page_title="DarkPatternGuard", layout="wide")
st.title("DarkPatternGuard")
st.caption(
    "Monitors checkout pages (local mock shops, or public sites when enabled) for possible UK consumer-law risks (DMCC Act). "
    "It flags risky wording in text only. It is not legal advice and cannot say a business broke the law."
)


def render_explanation(res):
    """One clear display for each state of an explanation."""
    status = res["status"]
    if status == "ok":
        st.info(res["explanation"])
        st.caption(
            "Sources: " + " · ".join(res["cited_sources"]) + "  \n"
            "Written by a local AI model from the passages below. The check confirms the cited passage exists, "
            "not that the wording is right. Not legal advice."
        )
    elif status == "unclear":
        st.info(res["explanation"])
    elif status == "no_guidance":
        st.warning(res["explanation"])
    elif status == "ollama_error":
        st.warning(f"{res['explanation']}  \nStart Ollama (`ollama serve`) and check the model is pulled.")
    else:
        st.error(res["explanation"])
    for warning in res.get("warnings", []):
        st.caption(f"Guidance warning: {warning}")
    if res.get("passages"):
        with st.expander("Retrieved CMA guidance passages"):
            for p in res["passages"]:
                title = f" ({p['title']})" if p.get("title") else ""
                st.markdown(f"**[{p['cite']}]**{title}, similarity {p['score']}")
                st.text(p["text"])
                if p.get("url"):
                    st.caption(p["url"])


def explain_button(label, evidence, key):
    """A button that explains one flag. The result is kept in session state so it survives reruns."""
    cache = st.session_state.setdefault("explanations", {})
    cache_key = hashlib.sha256(f"{label}\n{evidence}".encode("utf-8")).hexdigest()[:16]
    if st.button("Explain this flag", key=f"explain_{key}"):
        with st.spinner("Checking the CMA guidance..."):
            cache[cache_key] = explain_with_guidance(evidence, label)
    if cache_key in cache:
        render_explanation(cache[cache_key])


def show_flags(flags, key_prefix="flags"):
    for number, flag in enumerate(flags):
        st.warning(f"**{PLAIN.get(flag['label'], flag['label'])}**  \nRules version: `{flag['model_used']}`")
        st.code(flag["evidence"], language=None)
        explain_button(flag["label"], flag["evidence"], f"{key_prefix}_{number}")


def show_outcome(outcome):
    if not outcome["ok"]:
        st.error(f"Could not check the page: {outcome['error']}")
        return
    flags = outcome.get("flags", [])
    if not outcome["changed"]:
        st.success(f"No change since the last check (snapshot {outcome['snapshot_id']}).")
        return
    if outcome.get("is_baseline"):
        if flags:
            st.warning(
                f"First capture saved (snapshot {outcome['snapshot_id']}). "
                f"{len(flags)} risk(s) are already on this page."
            )
        else:
            st.info(
                f"First capture saved (snapshot {outcome['snapshot_id']}), no risks found. "
                "Change the page and check again to detect new ones."
            )
    elif flags:
        st.warning(f"Page changed (snapshot {outcome['snapshot_id']}): {len(flags)} flag(s) saved.")
    else:
        st.success(f"Page changed (snapshot {outcome['snapshot_id']}), no risk flags found.")

    st.markdown("**New or changed text**" if not outcome.get("is_baseline") else "**Page text captured**")
    st.code(outcome.get("changed_snippet") or "(only removals, no new lines)", language=None)
    show_flags(flags, "check")


def load_last_capture():
    """Button callback: copy the last captured text into the snippet tester (runs before the page redraws)."""
    outcome = st.session_state.get("outcome") or {}
    if outcome.get("changed_snippet"):
        st.session_state["sandbox_text"] = outcome["changed_snippet"]


st.session_state.setdefault("sandbox_text", DEFAULT_SNIPPET)


@st.cache_data(ttl=10)
def load_history(limit: int = 50):
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, created_at, page_id, snapshot_id, label, model_used,
                changed_snippet AS evidence
            FROM risk_flags ORDER BY id DESC LIMIT %s
            """,
            (limit,),
        )
        return cur.fetchall()


tab_monitor, tab_sandbox, tab_history = st.tabs(["Monitor a page", "Test a snippet", "Saved flags"])

with tab_monitor:
    st.subheader("Check a page")
    url = st.text_input(
        "Page URL (local mock shops, or public sites if ALLOW_EXTERNAL_SITES is on)",
        value="http://127.0.0.1:8000/brumtickets_clean.html",
    )
    if st.button("Check page", type="primary"):
        with st.spinner("Fetching the page and comparing it with the last snapshot..."):
            outcome = check_url(url)
            st.session_state["outcome"] = outcome

            # Show new rows on the "Saved flags" tab straight away
            if outcome.get("ok") and outcome.get("changed"):
                load_history.clear()

    if "outcome" in st.session_state:
        show_outcome(st.session_state["outcome"])

with tab_sandbox:
    st.subheader("Try the classifier on any checkout text")
    version = st.selectbox(
        "Rules version",
        sorted(RULES_BY_VERSION),
        index=sorted(RULES_BY_VERSION).index(RULES_VERSION),
    )
    last = st.session_state.get("outcome") or {}
    st.button(
        "Use the text from the last page check",
        on_click=load_last_capture,
        disabled=not last.get("changed_snippet"),
        help="Replaces the box below with the text captured by the last check.",
    )
    text = st.text_area("Checkout text, one line per item", height=130, key="sandbox_text")
    if st.button("Analyze text"):
        st.session_state["sandbox_results"] = classify_snippet(text, version)
    if "sandbox_results" in st.session_state:   # kept in session state so the Explain buttons keep working
        if st.session_state["sandbox_results"]:
            show_flags(st.session_state["sandbox_results"], "sandbox")
        else:
            st.success("No risks matched. The rules only know the wording they were written for.")

with tab_history:
    st.subheader("Recent saved flags")
    if st.button("Refresh"):
        load_history.clear()
    try:
        history = load_history()
        if history:
            st.dataframe(history, hide_index=True)
            choices = {f"#{h['id']}  {h['label']}: {h['evidence'][:60]}": h for h in history}
            chosen = choices[st.selectbox("Explain a saved flag", list(choices))]
            explain_button(chosen["label"], chosen["evidence"], f"history_{chosen['id']}")
        else:
            st.info("No flags saved yet. Check a page on the first tab.")
    except Exception as exc:  # database down, wrong password, schema missing...
        st.error(f"Could not read from MySQL: {exc}")