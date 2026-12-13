"""Streamlit UI that handles both pauses (clarifying questions, plan approval).
Run:  streamlit run app.py
"""
import json
import uuid

import streamlit as st
from langgraph.types import Command

from scout import config as cfg
from scout.graph import build_graph
from scout.runner import make_config, stream_until_pause

st.set_page_config(page_title="Talent Market Scout", page_icon="📊", layout="wide")

STEPS = {"intake": "Reading request", "check_clarity": "Checking the request", "clarify": "Got your answers",
         "refine_request": "Applying your answers", "plan_search": "Planning the search", "approve_plan": "Plan confirmed",
         "fetch_postings": "Fetching postings", "broaden": "Too few postings, broadening", "prepare_analysis": "Preparing analysis",
         "analyse_batch": "Analysing a batch", "merge_analysis": "Merging results", "write_brief": "Writing the brief",
         "abort_vague": "Stopping: request too vague"}


@st.cache_resource
def get_app():
    return build_graph()   # one graph + one MemorySaver per server process, so paused threads survive reruns


app = get_app()
ss = st.session_state
ss.setdefault("thread", str(uuid.uuid4())); ss.setdefault("phase", "form"); ss.setdefault("pause", None)


def advance(payload):
    """Run the graph until it pauses or finishes."""
    config = make_config(ss.thread, "streamlit")
    ss.pause = None
    with st.status("Working…", expanded=True) as box:
        for kind, val in stream_until_pause(app, payload, config):
            if kind == "node":
                box.write(f"✓ {STEPS.get(val, val)}")
            else:
                ss.pause = val
        box.update(label="Waiting for you" if ss.pause else "Done", state="complete")
    ss.phase = "waiting" if ss.pause else "done"
    if not ss.pause:
        ss.result = app.get_state(config).values


st.title("📊 Talent Market Scout")
st.caption("A human-in-the-loop LangGraph agent: hiring request → evidence-backed talent market brief.")
if cfg.OFFLINE:
    st.warning("OFFLINE DEMO MODE: fake LLM and synthetic postings. Output is not a real market brief.")

if ss.phase == "form":
    with st.form("request"):
        c1, c2 = st.columns(2)
        role = c1.text_input("Role *", placeholder="Data Analyst")
        loc = c2.text_input("Location *", placeholder="Bangalore")
        c3, c4, c5 = st.columns(3)
        seniority = c3.text_input("Seniority (optional)")
        mode = c4.selectbox("Work mode", ["any", "remote", "hybrid", "on-site"])
        ccy = c5.text_input("Currency (optional)", placeholder="INR")
        approve = st.checkbox("Let me review the search plan before fetching")
        go = st.form_submit_button("Run analysis", type="primary")
    if go:
        ss.thread = str(uuid.uuid4())
        advance({"request": {"role": role, "location": loc, "seniority": seniority or None, "work_mode": mode,
                             "currency": ccy or None}, "require_plan_approval": approve})
        st.rerun()

elif ss.phase == "waiting":
    p = ss.pause
    if p["type"] == "clarify":
        st.subheader("I need a little more detail")
        with st.form("clarify"):
            answers = [st.text_input(q, key=f"q{p['round']}-{i}") for i, q in enumerate(p["questions"])]
            ok = st.form_submit_button("Continue", type="primary")
        if ok:
            advance(Command(resume=answers)); st.rerun()
    else:
        st.subheader("Review the search plan")
        plan = p["plan"]
        with st.form("plan"):
            titles = st.text_input("Title variants (comma-separated)", ", ".join(plan["title_variants"]))
            where = st.text_input("Location", plan["where"])
            days = st.number_input("Max posting age (days)", 7, 120, int(plan["max_days_old"]))
            ok = st.form_submit_button("Approve and fetch", type="primary")
        if ok:
            advance(Command(resume={"title_variants": titles, "where": where, "max_days_old": int(days)}))
            st.rerun()

else:
    r = ss.result
    if r.get("status") == "aborted_vague_request":
        st.error(r["final_message"])
    else:
        st.markdown(r["brief_markdown"])
        c1, c2 = st.columns(2)
        c1.download_button("Download JSON", json.dumps(r["brief"], indent=2), "brief.json", "application/json")
        c2.download_button("Download Markdown", r["brief_markdown"], "brief.md", "text/markdown")
        with st.expander("Evidence: postings behind the numbers"):
            st.dataframe([{k: p.get(k) for k in ("title", "company", "location", "created", "annual_salary", "salary_status", "url")}
                          for p in r.get("analysis_set", [])])
    if st.button("Start a new request"):
        ss.phase, ss.pause = "form", None; st.rerun()
