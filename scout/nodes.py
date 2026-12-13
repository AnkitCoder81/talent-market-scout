"""Graph nodes. Each takes the state and returns a partial state update.

Design rules followed throughout:
  * Nodes that call interrupt() do NOTHING with side effects before it, because
    LangGraph re-runs the node from its first line on resume.
  * Every LLM call has a deterministic fallback so one malformed response never
    kills a run.
  * Numbers are computed in stats.py; the LLM only writes language around them.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from . import config as cfg
from . import stats
from .llm import get_llm, structured_call
from .prompts import (BATCH_SYSTEM, BRIEF_SYSTEM, BROADEN_SYSTEM, CLARITY_SYSTEM, FETCH_SYSTEM,
                      PLAN_SYSTEM, REFINE_SYSTEM)
from .render import render_markdown
from .schemas import (QA, BatchSkills, BriefNarrative, ClarityCheck, HiringOutlook, HiringRequest,
                      Insight, MarketBrief, PlanBroadening, RefinedRequest, Recommendations,
                      RunNotes, SalaryBand, SearchPlan)
from .tools import search_jobs

VAGUE = {"", "idk", "i dont know", "i don't know", "dont know", "don't know", "any", "anything", "whatever",
         "not sure", "no idea", "doesnt matter", "doesn't matter", "either", "all", "?", "na", "n/a"}


def is_vague(answer: str) -> bool:
    a = re.sub(r"[^\w\s'/?]", "", (answer or "").lower()).strip()
    return a in VAGUE or len(a) < 2


def _req(state) -> HiringRequest:
    return HiringRequest(**state["request"])


def _dedupe_list(xs: list[str]) -> list[str]:
    return list(dict.fromkeys(x for x in xs if x))


def _qa_text(state) -> str:
    qa = state.get("clarifications", [])
    if not qa:
        return "ANSWERS:\n(none)"
    return "ANSWERS:\n" + "\n".join(f"{q['question']} => {q['answer']}" for q in qa)


def _request_text(req: HiringRequest) -> str:
    return (f"ROLE: {req.role}\nLOCATION: {req.location}\nSENIORITY: {req.seniority or ''}\n"
            f"WORK_MODE: {req.work_mode or ''}\nCURRENCY: {req.currency or ''}\nNOTES: {req.notes or ''}")


# =================================================================== intake ==
def intake(state, config, *, store: Optional[BaseStore] = None):
    """Validate/normalise the request and load remembered preferences (long-term memory)."""
    raw = state.get("request") or {}
    req = HiringRequest(**{k: (v.strip() if isinstance(v, str) else v) for k, v in raw.items()
                           if k in HiringRequest.model_fields})
    req.role = re.sub(r"\s+", " ", req.role or "")
    req.location = re.sub(r"\s+", " ", req.location or "")
    assumptions = []
    if req.currency:
        req.currency = req.currency.upper()
    elif store is not None:
        uid = config.get("configurable", {}).get("user_id", "default")
        item = store.get(("users", uid), "prefs")
        if item and item.value.get("currency"):
            req.currency = item.value["currency"]
            assumptions.append(f"Used remembered currency preference {req.currency} from a previous run")
    return {"request": req.model_dump(), "retry_count": 0, "clarify_rounds": 0, "postings": [],
            "relevant_ids": [], "assumptions": assumptions}


# ================================================================== clarity ==
def check_clarity(state):
    """Decision 1 input: is the request specific enough to search?"""
    req = _req(state)
    missing, fields = [], []
    if not req.role:
        missing.append("What job title are you hiring for?"); fields.append("role")
    if not req.location:
        missing.append("Which location (city, state or country) should I look at?"); fields.append("location")
    if missing:  # no LLM needed: we cannot search without these two fields
        return {"clarity": {"is_clear": False, "questions": missing, "assumptions": [], "blocking": True,
                            "fields": fields}}
    try:
        out = structured_call(ClarityCheck, [SystemMessage(CLARITY_SYSTEM),
                                             HumanMessage(_request_text(req) + "\n" + _qa_text(state))])
        qs = [q.strip() for q in out.questions if q.strip()][:3]
        clear = out.is_clear or not qs
        return {"clarity": {"is_clear": clear, "questions": [] if clear else qs, "assumptions": out.assumptions,
                            "blocking": False},
                "assumptions": out.assumptions if clear or state.get("clarify_rounds", 0) >= cfg.MAX_CLARIFY_ROUNDS else []}
    except Exception as e:
        return {"clarity": {"is_clear": True, "questions": [], "assumptions": [], "blocking": False},
                "warnings": [f"Clarity check failed ({type(e).__name__}: {str(e)[:160]}); proceeding with the request as given"]}


def route_after_clarity(state) -> str:
    c = state["clarity"]
    if c["is_clear"]:
        return "plan_search"
    if state.get("clarify_rounds", 0) < cfg.MAX_CLARIFY_ROUNDS:
        return "clarify"
    return "abort_vague" if c.get("blocking") else "plan_search"


def _normalise_answers(raw, questions: list[str]) -> list[str]:
    if isinstance(raw, dict):
        vals = [raw.get(q, raw.get(str(i), raw.get(i, ""))) for i, q in enumerate(questions)]
    elif isinstance(raw, (list, tuple)):
        vals = list(raw)
    else:
        text = str(raw or "")
        vals = [text] if len(questions) == 1 else [ln for ln in text.splitlines() if ln.strip()]
    vals = [str(v) for v in vals][:len(questions)]
    return vals + [""] * (len(questions) - len(vals))


def clarify(state):
    """HUMAN-IN-THE-LOOP pause #1. Nothing runs before interrupt(): on resume this
    node restarts from its first line and interrupt() returns the user's answers."""
    qs = state["clarity"]["questions"]
    rnd = state.get("clarify_rounds", 0)
    raw = interrupt({"type": "clarify", "round": rnd + 1, "questions": qs})
    answers = _normalise_answers(raw, qs)
    qa, warns = [], []
    for q, a in zip(qs, answers):
        v = is_vague(a)
        qa.append(QA(question=q, answer=a.strip(), vague=v).model_dump())
        if v:
            warns.append(f"Vague or empty answer to \"{q}\"; the most common interpretation was assumed")
    return {"clarifications": qa, "clarify_rounds": rnd + 1, "warnings": warns}


def refine_request(state):
    """Fold the user's answers into the request. Vague answers become explicit assumptions."""
    req = _req(state)
    new_qa = state["clarifications"][-len(state["clarity"]["questions"]):]
    if state["clarity"].get("blocking"):
        # Missing role/location: fill them deterministically from the answers. A vague answer
        # leaves the field empty so the run aborts instead of letting an LLM invent one.
        for field, qa in zip(state["clarity"]["fields"], new_qa):
            if not qa["vague"]:
                setattr(req, field, qa["answer"].strip())
        return {"request": req.model_dump()}
    try:
        out = structured_call(RefinedRequest, [SystemMessage(REFINE_SYSTEM),
                                               HumanMessage(_request_text(req) + "\n" + _qa_text({"clarifications": new_qa}))])
        req.role = out.role.strip() or req.role
        if req.role.islower():
            req.role = req.role.title()
        req.location = out.location.strip() or req.location
        req.seniority = out.seniority or req.seniority
        req.work_mode = out.work_mode or req.work_mode
        req.currency = (out.currency or req.currency or None)
        return {"request": req.model_dump(), "assumptions": out.assumptions}
    except Exception as e:
        good = [q["answer"] for q in new_qa if not q["vague"]]
        req.notes = "; ".join(filter(None, [req.notes, *good]))
        return {"request": req.model_dump(),
                "warnings": [f"Could not merge answers with the LLM ({type(e).__name__}: {str(e)[:160]}); stored them as notes"]}


def abort_vague(state):
    msg = ("I couldn't get a usable role and location after asking, so I stopped instead of guessing. "
           "Please restart with a specific job title and place, e.g. 'Data Analyst, Bangalore'.")
    return {"status": "aborted_vague_request", "final_message": msg, "brief": None, "brief_markdown": f"**{msg}**"}


# ====================================================================== plan ==
def non_redundant(candidates: list[str], existing: list[str]) -> list[str]:
    """Drop variants that contain an existing title as a substring. The jobs API matches all words,
    so "Business Data Analyst" returns a subset of "Data Analyst": same postings, wasted API call."""
    keep, base = [], [e.lower() for e in existing]
    for v in candidates:
        vl = v.lower()
        if not any(b in vl for b in base) and vl not in [k.lower() for k in keep]:
            keep.append(v)
    return keep


def _clean_plan(p: SearchPlan, req: HiringRequest) -> tuple[dict, list[str]]:
    notes = []
    cands = _dedupe_list([v.strip() for v in p.title_variants if v.strip()])
    variants = ([cands[0]] + non_redundant(cands[1:], cands[:1]))[:cfg.MAX_TITLE_VARIANTS] if cands else [req.role]
    country = (p.country_code or "").lower()
    if country not in cfg.ADZUNA_COUNTRIES:
        notes.append(f"Country '{p.country_code}' is not supported by the jobs API; defaulted to '{cfg.DEFAULT_COUNTRY}'")
        country = cfg.DEFAULT_COUNTRY
    return {"title_variants": variants, "where": (p.where or "").strip(), "country_code": country,
            "max_days_old": max(7, min(int(p.max_days_old or 30), 90)),
            "target_postings": max(50, min(int(p.target_postings or 150), cfg.TARGET_CAP)),
            "rationale": p.rationale}, notes


def plan_search(state):
    req = _req(state)
    try:
        plan = structured_call(SearchPlan, [SystemMessage(PLAN_SYSTEM), HumanMessage(_request_text(req))])
        plan_d, notes = _clean_plan(plan, req)
        if req.seniority:
            notes.append(f"Seniority preference ('{req.seniority}') was recorded but NOT used to filter postings: "
                         "the jobs API has no seniority filter, so results cover all levels")
        return {"search_plan": plan_d, "assumptions": notes}
    except Exception as e:
        return {"search_plan": {"title_variants": [req.role], "where": req.location, "country_code": cfg.DEFAULT_COUNTRY,
                                "max_days_old": 30, "target_postings": 150, "rationale": "fallback plan"},
                "warnings": [f"Planning LLM failed ({type(e).__name__}: {str(e)[:160]}); used a basic plan (role as title, default country)"]}


def route_after_plan(state) -> str:
    return "approve_plan" if state.get("require_plan_approval") else "fetch_postings"


def approve_plan(state):
    """HUMAN-IN-THE-LOOP pause #2 (optional): approve or edit the search plan."""
    plan = dict(state["search_plan"])
    decision = interrupt({"type": "approve_plan", "plan": plan})
    if isinstance(decision, dict):
        edited = {**plan}
        for k in ("title_variants", "where", "country_code", "max_days_old", "target_postings"):
            if k in decision and decision[k] not in (None, ""):
                edited[k] = decision[k]
        if isinstance(edited["title_variants"], str):
            edited["title_variants"] = [t.strip() for t in edited["title_variants"].split(",") if t.strip()]
        if str(edited["country_code"]).lower() not in cfg.ADZUNA_COUNTRIES:
            return {"search_plan": plan, "warnings": [f"Edited country '{edited['country_code']}' unsupported; kept original plan country"]}
        edited["country_code"] = str(edited["country_code"]).lower()
        return {"search_plan": edited, "assumptions": ["User edited the search plan before fetching"]}
    return {}


# ===================================================================== fetch ==
def _query_key(args: dict) -> str:
    return f"{args.get('what','').lower()}|{(args.get('where') or '').lower()}|{args.get('country')}|{args.get('max_days_old')}"


def _dedupe(postings: list[dict]) -> list[dict]:
    """Two passes: same id, then same (title, company, location) = reposted ad."""
    seen_id, seen_sig, out = set(), set(), []
    for p in postings:
        sig = (re.sub(r"\W+", "", p["title"].lower()), p["company"].lower(), p["location"].lower())
        if p["id"] in seen_id or sig in seen_sig:
            continue
        seen_id.add(p["id"]); seen_sig.add(sig); out.append(p)
    return out


def fetch_postings(state):
    """Tool-calling node. The model decides which search_jobs calls to make; we
    execute them, collect the artifacts, dedupe and score relevance."""
    plan = state["search_plan"]
    done = set(state.get("queries_done", []))
    log, new_queries, collected, totals = [], [], [], []

    def run_call(call: dict):
        args = {**call["args"], "country": plan["country_code"]}  # guardrail: model can't wander countries
        args.setdefault("max_days_old", plan["max_days_old"])
        key = _query_key({**args, "max_days_old": args.get("max_days_old")})
        if key in done:
            return ToolMessage(content="SKIPPED: identical query already run.", tool_call_id=call["id"]), []
        done.add(key); new_queries.append(key)
        tm = search_jobs.invoke({**call, "args": args})
        art = tm.artifact or []
        log.append(tm.content)
        collected.extend(art)
        mt = re.search(r"\(last (\d+) days; ([\d,]+) available in total\)", tm.content)
        if mt:
            totals.append({"what": args["what"], "where": args.get("where") or "", "country": args.get("country"),
                           "days": int(mt.group(1)), "total": int(mt.group(2).replace(",", ""))})
        return tm, art

    prompt = (f"PLAN_JSON: {json.dumps(plan)}\nALREADY_RUN: {json.dumps(sorted(done))}\n"
              f"RETRY_NUMBER: {state.get('retry_count', 0)}")
    msgs = [SystemMessage(FETCH_SYSTEM), HumanMessage(prompt)]
    llm = get_llm().bind_tools([search_jobs])
    used_model = False
    for _ in range(cfg.MAX_TOOL_ROUNDS):
        try:
            ai = llm.invoke(msgs)
        except Exception as e:
            log.append(f"Model tool-calling failed ({type(e).__name__}: {str(e)[:160]}); using deterministic queries")
            break
        calls = (ai.tool_calls or [])[:min(cfg.MAX_CALLS_PER_ROUND, cfg.MAX_TITLE_VARIANTS)]
        if not calls:
            break
        used_model = True
        msgs.append(ai)
        for c in calls:
            tm, _ = run_call(c)
            msgs.append(tm)
    if not used_model:  # model produced no tool calls: do the obvious thing ourselves
        for i, v in enumerate(plan["title_variants"][:min(cfg.MAX_CALLS_PER_ROUND, cfg.MAX_TITLE_VARIANTS)]):
            run_call({"name": "search_jobs", "id": f"fallback_{i}", "type": "tool_call",
                      "args": {"what": v, "where": plan["where"], "max_days_old": plan["max_days_old"],
                               "max_results": plan["target_postings"]}})
        log.append("Model made no tool calls; ran one query per title variant directly")

    merged = _dedupe(list(state.get("postings", [])) + collected)
    relevant = [p["id"] for p in merged if stats.title_is_relevant(p["title"], plan["title_variants"])]
    errors = [l for l in log if l.startswith("ERROR")]
    warns = [f"{len(errors)} jobs-API call(s) failed: {errors[0][:160]}"] if errors else []
    return {"postings": merged, "relevant_ids": relevant, "queries_done": new_queries,
            "fetch_log": log, "warnings": warns, "query_totals": totals}


def route_after_fetch(state) -> str:
    """Decision 2: enough relevant postings? If not, broaden (at most MAX_RETRIES times)."""
    if len(state["relevant_ids"]) >= cfg.MIN_RELEVANT or state["retry_count"] >= cfg.MAX_RETRIES:
        return "prepare_analysis"
    return "broaden"


def broaden(state):
    n, plan, req = state["retry_count"] + 1, dict(state["search_plan"]), _req(state)
    have = len(state["relevant_ids"])
    note = []
    try:
        b = structured_call(PlanBroadening, [SystemMessage(BROADEN_SYSTEM), HumanMessage(
            f"{_request_text(req)}\nPLAN_JSON: {json.dumps(plan)}\nRELEVANT_FOUND: {have}\nRETRY_NUMBER: {n}")])
    except Exception:
        b = None
    if n == 1:
        plan["max_days_old"] = min(plan["max_days_old"] * 3, 90)
        extra = non_redundant([t.strip() for t in (b.extra_title_variants if b else []) if t.strip()], plan["title_variants"])[:3]
        plan["title_variants"] = _dedupe_list(plan["title_variants"] + extra)[:cfg.MAX_TITLE_VARIANTS + 1]
        note.append(f"Retry 1: widened the date window to {plan['max_days_old']} days"
                    + (f" and added title variants {extra}" if extra else ""))
    else:
        old = plan["where"] or "(country-wide)"
        plan["where"] = (b.broader_where.strip() if b else "")
        plan["max_days_old"] = min(plan["max_days_old"] * 2, 120)
        note.append(f"Retry 2: broadened location from {old} to {plan['where'] or 'country-wide'}")
    note[0] += f" (only {have} relevant postings were found before this retry)"
    return {"search_plan": plan, "retry_count": n, "assumptions": note}


# ================================================================== analysis ==
def prepare_analysis(state):
    """Select relevant postings, normalise salary to one currency/period, compute age."""
    req, plan = _req(state), state["search_plan"]
    local_ccy = cfg.COUNTRY_CURRENCY.get(plan["country_code"], "USD")
    target = (req.currency or local_ccy).upper()
    warns, assumptions = [], []
    if target not in cfg.FX_TO_USD:
        warns.append(f"Currency {target} is not supported; reporting in {local_ccy}")
        target = local_ccy
    if target != local_ccy:
        rate = cfg.FX_TO_USD[local_ccy] / cfg.FX_TO_USD[target]
        assumptions.append(f"Converted {local_ccy} to {target} with a static approximate rate ({rate:.4f}); not live FX")
    ids = set(state["relevant_ids"])
    now = datetime.now(timezone.utc)
    chosen = [p for p in state["postings"] if p["id"] in ids]
    chosen.sort(key=lambda p: p.get("created") or "", reverse=True)
    if len(chosen) > cfg.MAX_ANALYSE:
        warns.append(f"{len(chosen)} relevant postings found; analysed the {cfg.MAX_ANALYSE} most recent (cost cap)")
        chosen = chosen[:cfg.MAX_ANALYSE]
    enriched = []
    for p in chosen:
        sal = stats.normalise_salary(p.get("salary_min"), p.get("salary_max"), local_ccy, p.get("salary_is_predicted", False))
        annual = stats.convert(sal["annual"], local_ccy, target) if sal["annual"] else None
        enriched.append({**p, "age_days": stats.age_days(p.get("created"), now), "annual_salary": annual,
                         "salary_status": sal["status"], "salary_period": sal["period"]})
    if len(state["relevant_ids"]) < cfg.MIN_RELEVANT:
        warns.append(f"Only {len(state['relevant_ids'])} relevant postings after {state['retry_count']} broadening retries "
                     f"(wanted {cfg.MIN_RELEVANT}); findings are directional")
    return {"analysis_set": enriched, "request": {**req.model_dump(), "currency": target},
            "warnings": warns, "assumptions": assumptions}


def fan_out(state):
    """Parallel map step: one Send per batch. Empty input skips straight to the merge."""
    ps = state["analysis_set"]
    if not ps:
        return "merge_analysis"
    sends = []
    for i in range(0, len(ps), cfg.BATCH_SIZE):
        chunk = [{"id": p["id"], "title": p["title"], "text": f"{p['title']}. {p['description']}"[:1500]}
                 for p in ps[i:i + cfg.BATCH_SIZE]]
        sends.append(Send("analyse_batch", {"batch_id": i // cfg.BATCH_SIZE, "postings": chunk}))
    return sends


def analyse_batch(payload):
    """Worker: LLM extracts skills for one batch; results are grounded against the text.
    On LLM failure, a dictionary scan keeps the run alive (marked as fallback)."""
    postings = payload["postings"]
    by_id, method, err = {}, "llm", None
    try:
        body = "\n".join(f"[{p['id']}] {p['text']}" for p in postings)
        out = structured_call(BatchSkills, [SystemMessage(BATCH_SYSTEM), HumanMessage(body)])
        by_id = {str(i.posting_id): i.skills for i in out.items}
    except Exception as e:
        method, err = "fallback", f"{type(e).__name__}: {str(e)[:120]}"
    skills, dropped, filled = {}, 0, 0
    for p in postings:
        raw = by_id.get(p["id"])
        if raw is None:
            raw, filled = stats.dictionary_extract(p["text"]), filled + 1
        kept, d = stats.ground_skills(raw, p["text"])
        skills[p["id"]], dropped = kept, dropped + d
    return {"batch_results": [{"batch_id": payload["batch_id"], "skills": skills, "method": method, "error": err,
                               "ungrounded_dropped": dropped, "dictionary_filled": filled}]}


def merge_analysis(state):
    """Reduce step: merge batch outputs and compute every metric in plain Python."""
    req, ps = _req(state), state["analysis_set"]
    skills = {}
    warns = []
    for b in state.get("batch_results", []):
        skills.update(b["skills"])
        if b["method"] == "fallback":
            warns.append(f"Skill batch {b['batch_id']} used the dictionary fallback ({b['error']})")
    dropped = sum(b["ungrounded_dropped"] for b in state.get("batch_results", []))
    filled = sum(b["dictionary_filled"] for b in state.get("batch_results", []))
    if dropped:
        warns.append(f"{dropped} LLM-extracted skill mentions were dropped because the posting text did not contain them")
    if filled and not any(b["method"] == "fallback" for b in state.get("batch_results", [])):
        warns.append(f"{filled} postings were missing from the LLM output; filled with a dictionary scan")
    m = stats.compute_metrics(ps, skills, currency=req.currency or "USD", n_fetched=len(state["postings"]),
                              n_relevant=len(state["relevant_ids"]), work_mode=req.work_mode)
    return {"metrics": m, "warnings": warns}


# ===================================================================== brief ==
def build_insights(m: dict, req: HiringRequest, totals: Optional[list] = None, plan: Optional[dict] = None) -> list[Insight]:
    ccy, n = m["currency"], m["n_analysed"]
    out: list[Insight] = []

    def add(text, n_post, conf):
        out.append(Insight(finding=text, confidence=conf[0], n_postings=n_post, basis=conf[1]))

    r, e, s, k = m["recency"], m["employers"], m["salary"], m["skills"]
    add(f"{n} relevant postings were analysed (from {m['n_fetched']} unique postings fetched), "
        f"spread across {e['unique']} named employers.", n, stats.confidence_for_count(n))
    mt = m.get("market_total")
    if mt:
        add(f"The jobs API lists about {mt['total']:,} live postings matching \"{mt['what']}\" in {mt['where'] or 'the whole country'} "
            f"over the last {mt['days']} days (that search alone); this brief analyses the {n} relevant postings collected across all searched title variants.", mt["total"],
            ("Medium", "total is API-reported and includes loosely matched titles; not independently verified"))
    if r["share_14d"] is not None:
        add(f"{stats.pct(r['share_14d'])} of postings are under 14 days old; median posting age is {r['median_age_days']} days.",
            r["n_with_date"], stats.confidence_for_count(r["n_with_date"]))
    if e["top"]:
        tops = ", ".join(f"{t['name']} ({t['postings']})" for t in e["top"][:3])
        add(f"Top hiring employers: {tops}. The largest single employer accounts for {stats.pct(e['top_share'])} of postings.",
            n, stats.confidence_for_count(n))
    add(f"{s['n_disclosed']} of {n} postings ({stats.pct(s['disclosure_rate'])}) disclose pay. "
        f"{s['n_predicted_excluded']} API-estimated and {s['n_inconsistent_excluded']} inconsistent salaries were excluded.",
        n, stats.confidence_for_count(n))
    if "median" in s:
        add(f"Disclosed annual pay: median {stats.fmt_money(s['median'], ccy)}, middle 50% between "
            f"{stats.fmt_money(s['p25'], ccy)} and {stats.fmt_money(s['p75'], ccy)} ({ccy} per year).",
            s["n_disclosed"], stats.confidence_for_salary(s["n_disclosed"], s.get("spread_ratio")))
    else:
        add("No usable pay data was found, so no salary range can be given.", 0, ("Low", "0 postings disclose usable pay"))
    if k["top"]:
        tops = ", ".join(f"{t['skill']} ({stats.pct(t['share'])})" for t in k["top"][:6])
        lvl, why = stats.confidence_for_skills(k["n_postings_with_skills"], k["coverage"])
        extra = ""
        if k.get("median_text_chars", 10**6) < cfg.SNIPPET_CHARS:
            if lvl == "High":
                lvl = "Medium"
            why += f"; capped at Medium because ads are short API snippets (median {k['median_text_chars']} characters)"
            extra = " These shares are lower bounds, because the API returns only short ad snippets."
        add(f"Most requested skills (each counted once per posting): {tops}.{extra}", k["n_postings_with_skills"], (lvl, why))
    if "remote_mentions" in m:
        rm = m["remote_mentions"]
        add(f"{stats.pct(rm['share'])} of postings mention remote work.", n, stats.confidence_for_count(n))
    return out


def _facts_text(m: dict, signals: list[str]) -> str:
    """Human-readable fact sheet; the number checker compares LLM prose against this."""
    ccy, s, k, r, e = m["currency"], m["salary"], m["skills"], m["recency"], m["employers"]
    lines = [f"relevant postings {m['n_relevant']}; analysed {m['n_analysed']}; fetched {m['n_fetched']}",
             f"unique employers {e['unique']}", f"median posting age {r['median_age_days']} days; under 14 days {stats.pct(r['share_14d'])}",
             f"pay disclosed in {s['n_disclosed']} postings ({stats.pct(s['disclosure_rate'])})"]
    if "median" in s:
        lines.append(f"median {stats.fmt_money(s['median'], ccy)}; p25 {stats.fmt_money(s['p25'], ccy)}; p75 {stats.fmt_money(s['p75'], ccy)}")
    if m.get("market_total"):
        mt = m["market_total"]
        lines.append(f"API reports about {mt['total']:,} live postings matching {mt['what']} over {mt['days']} days")
    lines += [f"{t['skill']} {stats.pct(t['share'])} {t['postings']}" for t in k["top"][:8]]
    lines += signals
    return "\n".join(lines)


def _template_narrative(m: dict, req: HiringRequest, rating: str, signals: list[str], caveat: str) -> tuple[str, str]:
    s = m["salary"]
    pay = (f" Disclosed pay has a median of {stats.fmt_money(s['median'], m['currency'])} per year." if "median" in s
           else " Too little pay data was disclosed to give a range.")
    top = [t["skill"] for t in m["skills"]["top"][:3]]
    skills = f" The most requested skills in the ads include {', '.join(top)}." if top else ""
    fresh = m["recency"].get("share_14d")
    fresh_txt = f" {stats.pct(fresh)} of postings are under 14 days old." if fresh is not None else ""
    summary = (f"We analysed {m['n_analysed']} relevant postings for {req.role} in {req.location}, "
               f"from {m['employers']['unique']} named employers.{fresh_txt}{pay}{skills}")
    reason = ("; ".join(signals[:3]) if signals else caveat or "few demand-pressure signals were present") + "."
    return summary, reason[0].upper() + reason[1:]


def write_brief(state):
    """Assemble the final MarketBrief. Facts, insights, confidence, salary band, skills
    and the outlook RATING are deterministic; the LLM writes only the prose around them,
    and that prose is checked for numbers that are not in the facts."""
    req, m = _req(state), state.get("metrics")
    plan, now = state.get("search_plan", {}), datetime.now(timezone.utc)
    warnings = _dedupe_list(state.get("warnings", []))
    notes = RunNotes(questions_asked=[QA(**q) for q in state.get("clarifications", [])],
                     postings_fetched=len(state.get("postings", [])), postings_relevant=len(state.get("relevant_ids", [])),
                     postings_analysed=len(state.get("analysis_set", [])), retries_used=state.get("retry_count", 0),
                     search_queries=state.get("queries_done", []), assumptions=_dedupe_list(state.get("assumptions", [])),
                     warnings=warnings, data_source="fixture" if cfg.OFFLINE else "adzuna")

    if not state.get("analysis_set"):  # nothing relevant even after retries: be honest, no invented outlook
        msg = f"No relevant postings were found for '{req.role}' in '{req.location}' after {state.get('retry_count', 0)} broadening retries."
        brief = MarketBrief(
            role=req.role, location=req.location, generated_at=now.isoformat(timespec="seconds"), summary=msg,
            insights=[Insight(finding=msg, confidence="Low", n_postings=0, basis="0 relevant postings")],
            recommendations=Recommendations(suggested_title=req.role, lead_skills=[], notes="Try a broader title or location."),
            hiring_outlook=HiringOutlook(rating="Competitive", reason="No evidence either way: neutral default, not a judgement."),
            run_notes=notes, metrics={})
        return {"brief": brief.model_dump(), "brief_markdown": render_markdown(brief), "status": "no_data"}

    primary = (plan.get("title_variants") or [req.role])[0].lower()
    qt = state.get("query_totals", [])
    pick = [t for t in qt if t["what"].lower() == primary] or qt
    if pick:
        m["market_total"] = pick[-1]   # latest query for the primary title (reflects any broadening)
    rating, signals, caveat = stats.outlook(m)
    insights = build_insights(m, req)
    facts = _facts_text(m, signals)
    allowed_titles = _dedupe_list([*plan.get("title_variants", []), req.role, *m["common_titles"][:5]])
    user = (f"{_request_text(req)}\nOUTLOOK_RATING: {rating}\nOUTLOOK_SIGNALS: {json.dumps(signals)}\n"
            f"OUTLOOK_CAVEAT: {caveat}\nALLOWED_TITLES_JSON: {json.dumps(allowed_titles)}\n"
            f"FACTS_JSON: {json.dumps(m)}\nFACTS:\n{facts}")
    summary = reason = rec_notes = None
    title = allowed_titles[0]
    feedback = ""
    for attempt in range(2):
        try:
            nar = structured_call(BriefNarrative, [SystemMessage(BRIEF_SYSTEM), HumanMessage(user + feedback)])
        except Exception as e:
            warnings.append(f"Narrative LLM failed ({type(e).__name__}: {str(e)[:160]}); used a template summary")
            break
        bad = stats.unsupported_numbers(" ".join([nar.summary, nar.outlook_reason, nar.recommendation_notes]), facts)
        if not bad:
            summary, reason, rec_notes = nar.summary.strip(), nar.outlook_reason.strip(), nar.recommendation_notes.strip()
            title = nar.suggested_title.strip() if nar.suggested_title.strip() in allowed_titles else title
            if nar.suggested_title.strip() not in allowed_titles:
                warnings.append(f"Suggested title '{nar.suggested_title}' was not in the evidence-backed list; used '{title}'")
            break
        feedback = f"\nYour previous answer used numbers not in FACTS: {bad}. Rewrite using only numbers from FACTS."
    if summary is None:
        summary, reason = _template_narrative(m, req, rating, signals, caveat)
        rec_notes = "Lead the ad with the most requested skills and state the pay range if it is disclosed."
        warnings.append("LLM prose failed validation or errored; deterministic template text was used")

    s = m["salary"]
    band = SalaryBand(low=s["p25"], median=s["median"], high=s["p75"], currency=m["currency"], n_postings=s["n_disclosed"]) \
        if "median" in s and s["n_disclosed"] >= 5 else None
    if band is None:
        rec_notes += " Pay data was too thin to recommend a salary band."
    lead = [t["skill"] for t in m["skills"]["top"][:8]]
    notes.warnings = _dedupe_list(warnings)
    brief = MarketBrief(
        role=req.role, location=req.location, generated_at=now.isoformat(timespec="seconds"), summary=summary,
        insights=insights,
        recommendations=Recommendations(suggested_title=title, salary_band=band, lead_skills=lead, notes=rec_notes),
        hiring_outlook=HiringOutlook(rating=rating, reason=reason + (f" ({caveat})" if caveat else "")),
        run_notes=notes, metrics=m)
    return {"brief": brief.model_dump(), "brief_markdown": render_markdown(brief), "status": "completed"}


def remember_preferences(state, config, *, store: Optional[BaseStore] = None):
    """Long-term memory (stretch): remember the currency the user asked for."""
    if store is not None and state.get("brief"):
        uid = config.get("configurable", {}).get("user_id", "default")
        store.put(("users", uid), "prefs", {"currency": state["request"].get("currency")})
    return {}
