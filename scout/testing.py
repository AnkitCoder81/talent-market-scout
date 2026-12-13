"""Deterministic fakes so the graph can be tested without API keys.

FakeScoutLLM understands the prompts in nodes.py (it reads marker lines such as
ROLE:/LOCATION:/PLAN_JSON:). Fixture postings are synthetic and are marked
data_source="fixture" in the brief. NEVER use these to produce sample runs.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from . import schemas as S
from . import stats

BIG_CITIES = {"bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "pune", "london", "austin",
              "new york", "san francisco", "dallas", "houston"}
REGIONS = {"texas", "california", "karnataka", "maharashtra", "england", "new york state"}
COMPANIES = [f"{n} {s}" for n in ("Acme", "Globex", "Initech", "Umbrella", "Hooli", "Stark", "Wayne", "Cyberdyne",
                                   "Soylent", "Vandelay", "Oscorp", "Massive", "Pied", "Dunder", "Wonka", "Tyrell")
             for s in ("Corp", "Labs", "Systems")]
SKILL_POOL = ["Python", "SQL", "Excel", "Power BI", "Tableau", "PostgreSQL", "Postgres", "AWS", "Docker", "Kubernetes",
              "Java", "JavaScript", "React", "Machine Learning", "Statistics", "Spark", "Airflow", "Git", "R", "ETL"]
ROLE_SYNONYMS = {"data analyst": ["Data Analyst", "BI Analyst", "Analytics Analyst"],
                 "software engineer": ["Software Engineer", "Software Developer", "Backend Engineer"]}


def fixture_search(what, where, country, max_days_old, max_results):
    w = (where or "").strip().lower()
    base = 180 if w in ("", "india", "usa") else 100 if w in BIG_CITIES else 70 if w in REGIONS else 6
    total = int(base * min(max_days_old, 90) / 30 * 0.8) + 2
    n = min(total, max_results)
    seed = int(hashlib.md5(f"{what.lower()}|{w}|{country}".encode()).hexdigest()[:8], 16)
    rnd = random.Random(seed)
    now = datetime.now(timezone.utc)
    scale = {"in": 1.0, "us": 1 / 80}.get(country, 1 / 80)
    out = []
    for i in range(n):
        level = rnd.choice(["", "", "Senior ", "Junior ", "Lead "])
        suffix = rnd.choice(["", "", " II", " (Remote)"])
        r = rnd.random()
        smin = smax = None
        pred = False
        if r < 0.35:
            base_sal = rnd.randint(500_000, 2_500_000) * scale
            kind = rnd.random()
            if kind < 0.60: smin, smax = base_sal * 0.9, base_sal * 1.1
            elif kind < 0.75: smin = smax = base_sal / 12
            elif kind < 0.82: smin = smax = base_sal / 2080
            elif kind < 0.92: smin = smax = base_sal; pred = True
            else: smin = smax = 5
        skills = rnd.sample(SKILL_POOL, rnd.randint(3, 9))
        company = COMPANIES[min(int(rnd.expovariate(0.15)), len(COMPANIES) - 1)]
        out.append({
            "id": f"fx-{seed}-{i}", "title": f"{level}{what.title()}{suffix}", "company": company,
            "location": (where or country).title(),
            "created": (now - timedelta(days=rnd.uniform(0, max_days_old))).isoformat(),
            "description": f"We are hiring. Requirements: {', '.join(skills)}. Collaborate with stakeholders.",
            "salary_min": smin, "salary_max": smax, "salary_is_predicted": pred,
            "url": f"https://example.invalid/job/{seed}-{i}", "category": "IT Jobs",
        })
    if len(out) > 8:  # repost duplicates (new id, same title/company/location) to exercise dedupe
        for j in range(3):
            d = dict(out[j]); d["id"] = out[j]["id"] + "-dup"; out.append(d)
    return out, total


def _grab(text: str, key: str) -> str:
    m = re.search(rf"^{key}:[ \t]*(.*)$", text, re.M)
    return m.group(1).strip() if m else ""


class FakeScoutLLM:
    AMBIGUOUS_ROLES = {"engineer", "developer", "manager", "analyst", "consultant"}
    STATES = {"texas", "california", "new york", "florida"}

    def with_structured_output(self, schema, **_):  # accepts method=... like real models
        return RunnableLambda(lambda msgs: self._respond(schema, msgs))

    def bind_tools(self, tools, **_):
        return RunnableLambda(self._tool_turn)

    # -- tool calling: first turn emits calls from PLAN_JSON, later turns stop
    def _tool_turn(self, msgs):
        if any(getattr(m, "type", "") == "tool" for m in msgs):
            return AIMessage(content="Done.")
        text = msgs[-1].content
        plan = json.loads(_grab(text, "PLAN_JSON"))
        calls = [{"name": "search_jobs", "type": "tool_call", "id": f"call_{i}",
                  "args": {"what": v, "where": plan["where"], "country": plan["country_code"],
                           "max_days_old": plan["max_days_old"], "max_results": plan["target_postings"]}}
                 for i, v in enumerate(plan["title_variants"][:3])]
        return AIMessage(content="", tool_calls=calls)

    def _respond(self, schema, msgs):
        text = "\n".join(m.content if isinstance(m.content, str) else str(m.content) for m in msgs)
        name = schema.__name__
        role, loc = _grab(text, "ROLE"), _grab(text, "LOCATION")
        answered = "ANSWERS:" in text and "(none)" not in text.split("ANSWERS:")[1][:10]
        if name == "ClarityCheck":
            qs = []
            if not answered:
                if role.lower() in self.AMBIGUOUS_ROLES:
                    qs.append(f"'{role}' is broad: which kind (e.g. software, civil, mechanical)?")
                if loc.lower() in self.STATES:
                    qs.append(f"Do you mean all of {loc.title()} or a specific city?")
            return S.ClarityCheck(is_clear=not qs, questions=qs, assumptions=[])
        if name == "RefinedRequest":
            ans = [a.split("=>", 1)[1].strip() for a in text.split("ANSWERS:")[-1].splitlines() if "=>" in a]
            good = [a for a in ans if not stats_vague(a)]
            new_role, new_loc, assumptions = role, loc, []
            if role.lower() in self.AMBIGUOUS_ROLES:
                if good: new_role = good[0]
                else: new_role = "Software Engineer"; assumptions.append("Assumed 'Engineer' means Software Engineer")
            if loc.lower() in self.STATES:
                if len(good) > 1 and "whole" not in good[1].lower() and "all" not in good[1].lower(): new_loc = good[1]
                else: assumptions.append(f"Assumed all of {loc.title()}")
            return S.RefinedRequest(role=new_role, location=new_loc, seniority=None, work_mode=None,
                                    currency=None, assumptions=assumptions)
        if name == "SearchPlan":
            key = role.lower()
            variants = ROLE_SYNONYMS.get(key, [role])
            country = "us" if loc.lower() in self.STATES | {"austin", "dallas", "houston", "new york"} else \
                      "gb" if loc.lower() == "london" else "in"
            return S.SearchPlan(title_variants=variants, where=loc, country_code=country, max_days_old=30,
                                target_postings=150, rationale="Fixture plan")
        if name == "PlanBroadening":
            return S.PlanBroadening(extra_title_variants=[f"Senior {role}"], broader_where="", rationale="Fixture broadening")
        if name == "BatchSkills":
            items = []
            for line in text.splitlines():
                m = re.match(r"^\[(.+?)\] (.*)$", line)
                if m: items.append(S.PostingSkills(posting_id=m.group(1), skills=stats.dictionary_extract(m.group(2))))
            return S.BatchSkills(items=items)
        if name == "BriefNarrative":
            facts = json.loads(_grab(text, "FACTS_JSON"))
            titles = json.loads(_grab(text, "ALLOWED_TITLES_JSON"))
            return S.BriefNarrative(
                summary=f"Found {facts['n_relevant']} relevant postings for {role} in {loc}. "
                        f"Hiring is spread across {facts['employers']['unique']} employers.",
                suggested_title=titles[0], recommendation_notes="Lead with the most requested skills.",
                outlook_reason=f"Based on {facts['n_relevant']} postings and the demand signals provided.")
        raise NotImplementedError(name)


def stats_vague(a: str) -> bool:
    return a.strip().lower() in {"", "idk", "any", "anything", "whatever", "not sure", "don't know", "dont know"}
