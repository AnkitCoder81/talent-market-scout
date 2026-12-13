"""Adzuna client behaviour against a mocked HTTP layer (no network)."""
import pytest
import requests

from scout import config as cfg
from scout import tools as T


class Resp:
    def __init__(self, status=200, data=None, headers=None):
        self.status_code, self._d, self.headers, self.text = status, data or {}, headers or {}, "body"
    def json(self):
        return self._d


def item(i):
    return {"id": i, "title": f"<strong>Data</strong> Analyst {i}", "company": {"display_name": "Acme"},
            "location": {"display_name": "Bangalore"}, "created": "2026-12-01T00:00:00Z", "description": "SQL &amp; Python",
            "salary_min": 1e6, "salary_max": 1.2e6, "salary_is_predicted": "1", "redirect_url": "http://x"}


@pytest.fixture(autouse=True)
def creds(monkeypatch):
    monkeypatch.setattr(cfg, "OFFLINE", False)
    monkeypatch.setattr(cfg, "ADZUNA_APP_ID", "id"); monkeypatch.setattr(cfg, "ADZUNA_APP_KEY", "key")
    monkeypatch.setattr(T.time, "sleep", lambda s: None)
    monkeypatch.setattr(cfg, "ADZUNA_CACHE", False); monkeypatch.setattr(cfg, "ADZUNA_MAX_CALLS", 0); T.reset_call_counter()


def call(**kw):
    return T.search_jobs.invoke({"name": "search_jobs", "type": "tool_call", "id": "1", "args": {"what": "data analyst", **kw}})


def test_paginates_cleans_html_and_flags_predicted_salary(monkeypatch):
    pages = {1: [item(i) for i in range(50)], 2: [item(i) for i in range(50, 60)]}
    monkeypatch.setattr(T.requests, "get", lambda url, params, timeout: Resp(200, {"count": 60, "results": pages[int(url.rsplit("/", 1)[1])]}))
    tm = call(max_results=100)
    assert len(tm.artifact) == 60 and tm.artifact[0]["title"] == "Data Analyst 0"
    assert tm.artifact[0]["description"] == "SQL & Python" and tm.artifact[0]["salary_is_predicted"] is True


def test_retries_on_429_then_succeeds(monkeypatch):
    seq = iter([Resp(429, headers={"Retry-After": "1"}), Resp(503), Resp(200, {"count": 1, "results": [item(1)]})])
    monkeypatch.setattr(T.requests, "get", lambda *a, **k: next(seq))
    assert len(call(max_results=10).artifact) == 1


def test_gives_up_after_repeated_timeouts_without_raising(monkeypatch):
    def boom(*a, **k):
        raise requests.Timeout()
    monkeypatch.setattr(T.requests, "get", boom)
    tm = call()
    assert tm.content.startswith("ERROR") and tm.artifact == []


def test_bad_credentials_reported(monkeypatch):
    monkeypatch.setattr(T.requests, "get", lambda *a, **k: Resp(401))
    assert "credentials" in call().content


def test_unsupported_country_rejected():
    assert call(country="zz").content.startswith("ERROR")


def test_missing_keys_reported(monkeypatch):
    monkeypatch.setattr(cfg, "ADZUNA_APP_ID", "")
    assert "not set" in call().content


def test_partial_pages_are_kept_when_a_later_page_fails(monkeypatch):
    seq = iter([Resp(200, {"count": 100, "results": [item(i) for i in range(50)]})] + [Resp(500)] * 10)
    monkeypatch.setattr(T.requests, "get", lambda *a, **k: next(seq))
    assert len(call(max_results=100).artifact) == 50


def test_cache_makes_repeat_queries_free(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "ADZUNA_CACHE", True); monkeypatch.setattr(cfg, "ADZUNA_CACHE_DIR", str(tmp_path))
    n = {"calls": 0}
    def fake(url, params, timeout):
        n["calls"] += 1
        return Resp(200, {"count": 1, "results": [item(1)]})
    monkeypatch.setattr(T.requests, "get", fake)
    call(max_results=50); call(max_results=50); call(max_results=50)
    assert n["calls"] == 1 and T.api_calls_made() == 1


def test_call_budget_stops_further_calls_gracefully(monkeypatch):
    monkeypatch.setattr(cfg, "ADZUNA_MAX_CALLS", 2)
    monkeypatch.setattr(T.requests, "get", lambda *a, **k: Resp(200, {"count": 1, "results": [item(1)]}))
    assert len(call(where="a", max_results=50).artifact) == 1
    assert len(call(where="b", max_results=50).artifact) == 1
    tm = call(where="c", max_results=50)
    assert "budget" in tm.content and tm.artifact == []


def test_target_cap_limits_pages(monkeypatch):
    monkeypatch.setattr(cfg, "TARGET_CAP", 50)
    n = {"calls": 0}
    def fake(url, params, timeout):
        n["calls"] += 1
        return Resp(200, {"count": 500, "results": [item(i + n["calls"] * 100) for i in range(50)]})
    monkeypatch.setattr(T.requests, "get", fake)
    call(max_results=200)
    assert n["calls"] == 1
