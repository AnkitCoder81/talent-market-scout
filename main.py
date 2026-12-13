"""CLI for the Talent Market Scout.

  python main.py "Data Analyst, Bangalore"
  python main.py "Engineer, Texas"                      # pauses and asks you questions
  python main.py "Data Analyst, Pune" --approve-plan    # also pauses to approve the search plan
  python main.py "Engineer, Texas" --answers "Software engineer" "All of Texas"   # non-interactive
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from scout import config as cfg
from scout.graph import build_graph
from scout.runner import run_scout, save_outputs

LABELS = {"intake": "Reading request", "check_clarity": "Checking if the request is clear", "clarify": "Collected your answers",
          "refine_request": "Applying your answers", "plan_search": "Planning the search", "approve_plan": "Plan reviewed",
          "fetch_postings": "Fetching postings (tool calls)", "broaden": "Too few postings: broadening the search",
          "prepare_analysis": "Normalising salaries and selecting relevant postings", "analyse_batch": "Analysing a batch of postings",
          "merge_analysis": "Merging analysis", "write_brief": "Writing the brief", "abort_vague": "Request too vague: stopping", "remember_preferences": "Saving preferences"}


def parse_request(text: str, a: argparse.Namespace) -> dict:
    role, _, loc = text.partition(",")
    return {"role": role.strip(), "location": loc.strip(), "seniority": a.seniority, "work_mode": a.work_mode,
            "currency": a.currency}


def make_answer_fn(preset: list[str]):
    queue = list(preset)

    def answer(p: dict):
        if p["type"] == "approve_plan":
            print("\nProposed search plan:\n" + json.dumps(p["plan"], indent=2), file=sys.stderr)
            if queue:
                return True
            raw = input("Press Enter to approve, or type edits as JSON (e.g. {\"where\": \"Pune\"}): ").strip()
            return json.loads(raw) if raw else True
        print(f"\nI need a little more detail (round {p['round']}):", file=sys.stderr)
        out = []
        for q in p["questions"]:
            print(f"  ? {q}", file=sys.stderr)
            out.append(queue.pop(0) if queue else input("    > "))
        return out
    return answer


def check_config() -> int:
    """Cheap config check: env vars present, one tiny LLM call. Does NOT spend Adzuna quota."""
    import re
    from langchain_core.messages import HumanMessage
    ok = True
    def mask(v): return (v[:3] + "..." + v[-2:]) if v else "(missing)"
    print(f"LLM_PROVIDER={cfg.LLM_PROVIDER}  LLM_MODEL={cfg.LLM_MODEL}")
    print(f"ADZUNA_APP_ID={mask(cfg.ADZUNA_APP_ID)}  ADZUNA_APP_KEY={mask(cfg.ADZUNA_APP_KEY)}")
    if not re.fullmatch(r"[0-9a-f]{8}", cfg.ADZUNA_APP_ID or ""):
        print("  ! ADZUNA_APP_ID should be 8 hex characters: copy it exactly from the Adzuna dashboard"); ok = False
    if not cfg.ADZUNA_APP_KEY:
        print("  ! ADZUNA_APP_KEY is missing"); ok = False
    print(f"Quota guards: ADZUNA_MAX_CALLS={cfg.ADZUNA_MAX_CALLS or 'unlimited'} MAX_TITLE_VARIANTS={cfg.MAX_TITLE_VARIANTS} "
          f"TARGET_CAP={cfg.TARGET_CAP} cache={'on' if cfg.ADZUNA_CACHE else 'off'} MAX_CONCURRENCY={cfg.MAX_CONCURRENCY or 'unlimited'}")
    try:
        from scout.llm import get_llm
        reply = get_llm().invoke([HumanMessage("Reply with the single word: OK")])
        print("LLM call succeeded:", str(reply.content)[:40].strip() or "(empty)")
    except Exception as e:
        print(f"  ! LLM call failed: {type(e).__name__}: {str(e)[:300]}"); ok = False
    print("\nConfig looks good." if ok else "\nFix the items marked ! and rerun --check.")
    return 0 if ok else 1


def main(argv=None) -> int:
    if argv is None and len(sys.argv) > 1 and sys.argv[1] == "--check":
        return check_config()
    ap = argparse.ArgumentParser(description="Talent Market Scout agent")
    ap.add_argument("request", help='"<role>, <location>", e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--seniority"); ap.add_argument("--work-mode", choices=["remote", "on-site", "hybrid", "any"])
    ap.add_argument("--currency", help="3-letter code, e.g. USD (static approximate FX)")
    ap.add_argument("--approve-plan", action="store_true", help="pause to approve/edit the search plan")
    ap.add_argument("--answers", nargs="*", default=[], help="pre-supplied answers for clarifying questions")
    ap.add_argument("--user-id", default="default"); ap.add_argument("--out", help="output directory")
    a = ap.parse_args(argv)
    if cfg.OFFLINE:
        print("[OFFLINE MODE: fake LLM + synthetic postings. Output is NOT a real brief.]", file=sys.stderr)
    state = run_scout(build_graph(), parse_request(a.request, a), answer_fn=make_answer_fn(a.answers), user_id=a.user_id,
                      require_plan_approval=a.approve_plan, on_node=lambda n: print(f"  - {LABELS.get(n, n)}", file=sys.stderr))
    out = save_outputs(state, a.out or f"runs/{datetime.now():%Y%m%d-%H%M%S}")
    print(state.get("brief_markdown", state.get("final_message", "")))
    print(f"\nSaved to {out}/ (brief.md, brief.json, questions.json, evidence.csv)", file=sys.stderr)
    return 0 if state.get("status") in ("completed", "no_data") else 2


if __name__ == "__main__":
    sys.exit(main())
