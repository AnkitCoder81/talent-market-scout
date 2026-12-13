"""Graph-level tests, run offline with fake LLM + fixture data (see conftest.py)."""
import pytest
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from scout import config as cfg
from scout import tools as T
from scout.graph import build_graph
from scout.runner import run_scout, save_outputs, stream_until_pause


def _no_pause(payload):
    raise AssertionError(f"unexpected pause: {payload}")


def test_clear_request_skips_pause_and_completes():
    nodes = []
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, answer_fn=_no_pause, on_node=nodes.append)
    assert "clarify" not in nodes and st["status"] == "completed"
    b = st["brief"]
    assert b["hiring_outlook"]["rating"] in {"Favourable", "Competitive", "Hard to fill"}
    assert all(i["confidence"] in {"High", "Medium", "Low"} and i["n_postings"] >= 0 for i in b["insights"])
    assert b["run_notes"]["questions_asked"] == []


def test_ambiguous_request_pauses_then_resumes_on_same_thread():
    app, cfg_ = build_graph(), {"configurable": {"thread_id": "t1"}}
    events = list(stream_until_pause(app, {"request": {"role": "Engineer", "location": "Texas"}}, cfg_))
    pause = [v for k, v in events if k == "interrupt"][0]
    assert pause["type"] == "clarify" and 1 <= len(pause["questions"]) <= 3
    assert app.get_state(cfg_).next == ("clarify",)                    # really paused, checkpointed
    list(stream_until_pause(app, Command(resume=["Software Engineer", "Houston"]), cfg_))
    st = app.get_state(cfg_).values
    assert st["status"] == "completed" and st["request"]["role"] == "Software Engineer"
    assert [q["answer"] for q in st["brief"]["run_notes"]["questions_asked"]] == ["Software Engineer", "Houston"]


def test_vague_answers_become_assumptions_not_loops():
    st = run_scout(build_graph(), {"role": "Engineer", "location": "Texas"}, answer_fn=lambda p: ["idk", "any"])
    assert st["status"] == "completed"
    notes = st["brief"]["run_notes"]
    assert all(q["vague"] for q in notes["questions_asked"])
    assert any("Assumed" in a for a in notes["assumptions"]) and any("Vague" in w for w in notes["warnings"])


def test_missing_role_and_location_aborts_gracefully():
    st = run_scout(build_graph(), {"role": "", "location": ""}, answer_fn=lambda p: "")
    assert st["status"] == "aborted_vague_request" and st["brief"] is None


def test_second_pause_plan_approval_with_edit():
    seen = []
    def answer(p):
        seen.append(p["type"])
        return {"where": "Pune"} if p["type"] == "approve_plan" else None
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, answer_fn=answer, require_plan_approval=True)
    assert seen == ["approve_plan"] and st["search_plan"]["where"] == "Pune"
    assert any("pune" in q for q in st["queries_done"])


def test_broadening_is_capped_at_two_retries(monkeypatch):
    monkeypatch.setattr(cfg, "MIN_RELEVANT", 10_000)       # never satisfiable
    nodes = []
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": "Smallville"}, answer_fn=_no_pause, on_node=nodes.append)
    assert nodes.count("broaden") == 2 and nodes.count("fetch_postings") == 3
    assert st["status"] == "completed" and st["brief"]["run_notes"]["retries_used"] == 2
    assert any("directional" in w for w in st["brief"]["run_notes"]["warnings"])


def test_small_location_triggers_broadening_and_says_so():
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": "Smallville"}, answer_fn=_no_pause)
    assert st["retry_count"] >= 1 and any("Retry 1" in a for a in st["brief"]["run_notes"]["assumptions"])


def test_over_200_postings_split_into_parallel_batches():
    nodes = []
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": "India"}, answer_fn=_no_pause, on_node=nodes.append)
    n = st["brief"]["run_notes"]["postings_analysed"]
    assert n > 200 and nodes.count("analyse_batch") == -(-n // cfg.BATCH_SIZE)


def test_duplicates_removed():
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, answer_fn=_no_pause)
    assert not any(p["id"].endswith("-dup") for p in st["postings"])


def test_jobs_api_failure_does_not_crash(monkeypatch):
    def boom(*a, **k):
        raise T.JobsAPIError("HTTP 429 rate limited")
    monkeypatch.setattr("scout.testing.fixture_search", boom)
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, answer_fn=_no_pause)
    assert st["status"] == "no_data" and st["brief"]["hiring_outlook"]["rating"] == "Competitive"
    assert any("jobs-API" in w for w in st["brief"]["run_notes"]["warnings"])


def test_malformed_llm_output_falls_back_deterministically(monkeypatch):
    from scout import llm as L, nodes as N
    from scout.testing import FakeScoutLLM

    class Broken(FakeScoutLLM):
        def with_structured_output(self, schema, **_):
            return RunnableLambda(lambda m: {"garbage": True})        # not valid for any schema
    monkeypatch.setattr(L, "get_llm", lambda: Broken())
    monkeypatch.setattr(N, "get_llm", lambda: Broken())
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, answer_fn=_no_pause)
    assert st["status"] == "completed"
    w = " ".join(st["brief"]["run_notes"]["warnings"])
    assert "template" in w or "deterministic" in w.lower()
    assert st["brief"]["metrics"]["skills"]["top"]                      # dictionary fallback still produced skills


def test_hallucinated_numbers_in_prose_are_rejected(monkeypatch):
    from scout import schemas as S, llm as L
    from scout.testing import FakeScoutLLM

    class Liar(FakeScoutLLM):
        def _respond(self, schema, msgs):
            r = super()._respond(schema, msgs)
            if schema is S.BriefNarrative:
                r.summary = "There are 99999 postings and pay is 777777."
            return r
    monkeypatch.setattr(L, "get_llm", lambda: Liar())
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, answer_fn=_no_pause)
    assert "99999" not in st["brief"]["summary"]
    assert any("validation" in w for w in st["brief"]["run_notes"]["warnings"])


def test_long_term_memory_remembers_currency():
    app = build_graph()
    run_scout(app, {"role": "Data Analyst", "location": "Bangalore", "currency": "USD"}, answer_fn=_no_pause, user_id="u1")
    st = run_scout(app, {"role": "Data Analyst", "location": "Bangalore"}, answer_fn=_no_pause, user_id="u1")
    assert st["request"]["currency"] == "USD"
    assert st["brief"]["metrics"]["currency"] == "USD"
    assert any("remembered" in a for a in st["brief"]["run_notes"]["assumptions"])


def test_outputs_written(tmp_path):
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, answer_fn=_no_pause)
    out = save_outputs(st, tmp_path / "run")
    assert {p.name for p in out.iterdir()} == {"brief.md", "brief.json", "questions.json", "evidence.csv"}


def test_blocking_questions_are_filled_from_answers_without_inventing():
    answers = iter(["Data Analyst", "Bangalore"])
    st = run_scout(build_graph(), {"role": "", "location": ""}, answer_fn=lambda p: [next(answers), next(answers)])
    assert st["status"] == "completed" and st["request"]["role"] == "Data Analyst" and st["request"]["location"] == "Bangalore"


def test_partial_answer_to_blocking_question_asks_again_then_aborts():
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": ""}, answer_fn=lambda p: "idk")
    assert st["status"] == "aborted_vague_request" and st["clarify_rounds"] == 2


def test_concurrency_limit_is_applied_and_run_still_completes(monkeypatch):
    monkeypatch.setattr(cfg, "MAX_CONCURRENCY", 1)
    from scout.runner import make_config
    assert make_config("t")["max_concurrency"] == 1
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": "India"}, answer_fn=_no_pause)
    assert st["status"] == "completed"


def test_brief_reports_api_total_and_caps_skill_confidence_for_short_snippets():
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, answer_fn=_no_pause)
    b = st["brief"]
    assert b["metrics"]["market_total"]["total"] > 0
    assert any("live postings" in i["finding"] for i in b["insights"])
    skills = [i for i in b["insights"] if i["finding"].startswith("Most requested skills")][0]
    assert skills["confidence"] != "High" and "lower bounds" in skills["finding"]   # fixture ads are short


def test_prose_has_no_raw_salary_digits():
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, answer_fn=_no_pause)
    import re
    assert not re.search(r"\d{6,}\.0", st["brief"]["summary"] + st["brief"]["recommendations"]["notes"])


def test_redundant_superset_title_variants_are_dropped():
    from scout import nodes as N
    from scout.schemas import HiringRequest, SearchPlan
    plan = SearchPlan(title_variants=["Data Analyst", "Business Data Analyst", "Senior Data Analyst", "BI Analyst"],
                      where="Pune", country_code="in", max_days_old=30, target_postings=100, rationale="x")
    cleaned, _ = N._clean_plan(plan, HiringRequest(role="Data Analyst", location="Pune"))
    assert cleaned["title_variants"] == ["Data Analyst", "BI Analyst"]
    assert N.non_redundant(["Senior Data Analyst", "Reporting Analyst"], ["Data Analyst"]) == ["Reporting Analyst"]


def test_structured_call_falls_back_to_json_schema_mode(monkeypatch):
    from langchain_core.messages import HumanMessage
    from scout import llm as L, schemas as S
    from scout.testing import FakeScoutLLM

    class Flaky(FakeScoutLLM):
        def with_structured_output(self, schema, method=None, **_):
            if method is None:   # default tool-calling path fails like Groq's HTTP 400 tool_use_failed
                def boom(_m):
                    raise ValueError("400 tool_use_failed")
                return RunnableLambda(boom)
            return super().with_structured_output(schema)
    monkeypatch.setattr(L, "get_llm", lambda: Flaky())
    monkeypatch.setattr(cfg, "LLM_PROVIDER", "groq")
    out = L.structured_call(S.SearchPlan, [HumanMessage("ROLE: Data Analyst\nLOCATION: Pune")])
    assert out.title_variants


def test_llm_error_message_is_visible_in_warnings(monkeypatch):
    from scout import llm as L, schemas as S
    from scout.testing import FakeScoutLLM

    class Broken(FakeScoutLLM):
        def _respond(self, schema, msgs):
            if schema is S.BriefNarrative:
                raise ValueError("Groq said: tool_use_failed details")
            return super()._respond(schema, msgs)
    monkeypatch.setattr(L, "get_llm", lambda: Broken())
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, answer_fn=_no_pause)
    assert any("tool_use_failed details" in w for w in st["brief"]["run_notes"]["warnings"])


def test_seniority_preference_is_noted_as_not_applied():
    st = run_scout(build_graph(), {"role": "Data Analyst", "location": "Bangalore", "seniority": "mid"}, answer_fn=_no_pause)
    assert any("NOT used to filter" in a for a in st["brief"]["run_notes"]["assumptions"])
