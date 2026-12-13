r"""Graph assembly.

intake -> check_clarity --(Decision 1)--> clarify (PAUSE) -> refine_request -> check_clarity
                         \--> plan_search --> [approve_plan (optional PAUSE)] --> fetch_postings
fetch_postings --(Decision 2)--> broaden -> fetch_postings   (max 2 retries)
                         \--> prepare_analysis --Send--> analyse_batch x N --> merge_analysis
merge_analysis -> write_brief -> remember_preferences -> END
"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from . import nodes as N
from .state import ScoutState


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState)
    for name in ("intake", "check_clarity", "clarify", "refine_request", "abort_vague", "plan_search", "approve_plan",
                 "fetch_postings", "broaden", "prepare_analysis", "analyse_batch", "merge_analysis", "write_brief",
                 "remember_preferences"):
        g.add_node(name, getattr(N, name))

    g.add_edge(START, "intake")
    g.add_edge("intake", "check_clarity")
    # Decision 1: clarify or skip
    g.add_conditional_edges("check_clarity", N.route_after_clarity,
                            {"clarify": "clarify", "plan_search": "plan_search", "abort_vague": "abort_vague"})
    g.add_edge("clarify", "refine_request")
    g.add_edge("refine_request", "check_clarity")     # re-check; capped by MAX_CLARIFY_ROUNDS
    g.add_conditional_edges("plan_search", N.route_after_plan,
                            {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings"})
    g.add_edge("approve_plan", "fetch_postings")
    # Decision 2: enough postings, or broaden and fetch again (<= 2 times)
    g.add_conditional_edges("fetch_postings", N.route_after_fetch,
                            {"broaden": "broaden", "prepare_analysis": "prepare_analysis"})
    g.add_edge("broaden", "fetch_postings")
    # Map step (parallel) then reduce
    g.add_conditional_edges("prepare_analysis", N.fan_out, ["analyse_batch", "merge_analysis"])
    g.add_edge("analyse_batch", "merge_analysis")
    g.add_edge("merge_analysis", "write_brief")
    g.add_edge("write_brief", "remember_preferences")
    g.add_edge("remember_preferences", END)
    g.add_edge("abort_vague", END)
    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store or InMemoryStore())
