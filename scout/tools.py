"""Jobs API access, exposed to the model as a LangChain tool.

The tool uses response_format="content_and_artifact": the model sees a short
summary (counts + sample titles) while the full postings travel in the
ToolMessage.artifact. That keeps hundreds of postings out of the LLM context.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import time
from pathlib import Path
from typing import Any

import requests
from langchain_core.tools import tool

from . import config as cfg

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
PER_PAGE = 50


class JobsAPIError(Exception):
    pass


def _clean(s: str | None) -> str:
    s = re.sub(r"<[^>]+>", " ", s or "")
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def _request(url: str, params: dict, attempts: int = 4, timeout: int = 20) -> dict:
    """GET with exponential backoff on timeouts, 429 and 5xx. Raises JobsAPIError."""
    delay, last = 1.0, "unknown error"
    for i in range(attempts):
        try:
            r = requests.get(url, params=params, timeout=timeout)
        except (requests.Timeout, requests.ConnectionError) as e:
            last = f"{type(e).__name__}"
        else:
            if r.status_code == 200:
                try:
                    return r.json()
                except ValueError:
                    last = "invalid JSON in response"
            elif r.status_code in (401, 403):
                raise JobsAPIError("Adzuna rejected the credentials (check ADZUNA_APP_ID / ADZUNA_APP_KEY)")
            elif r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}"
                ra = r.headers.get("Retry-After", "")
                if ra.isdigit():
                    delay = max(delay, float(ra))
            else:
                raise JobsAPIError(f"HTTP {r.status_code}: {r.text[:150]}")
        if i < attempts - 1:
            time.sleep(min(delay, 30))
            delay *= 2
    raise JobsAPIError(f"gave up after {attempts} attempts ({last})")


_calls_made = 0   # real HTTP calls this process has made (cache hits are free)


def reset_call_counter() -> None:
    global _calls_made
    _calls_made = 0


def api_calls_made() -> int:
    return _calls_made


def _cache_path(url: str, params: dict) -> Path:
    safe = {k: v for k, v in params.items() if k not in ("app_id", "app_key")}
    key = hashlib.sha256(json.dumps([url, safe], sort_keys=True).encode()).hexdigest()[:24]
    return Path(cfg.ADZUNA_CACHE_DIR) / f"{key}.json"


def _cached_request(url: str, params: dict) -> dict:
    """Disk cache (24h) + per-process call budget so a small API quota is not wasted."""
    global _calls_made
    path = _cache_path(url, params)
    if cfg.ADZUNA_CACHE and path.exists() and (time.time() - path.stat().st_mtime) < cfg.ADZUNA_CACHE_TTL_H * 3600:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    if cfg.ADZUNA_MAX_CALLS and _calls_made >= cfg.ADZUNA_MAX_CALLS:
        raise JobsAPIError(f"API call budget reached (ADZUNA_MAX_CALLS={cfg.ADZUNA_MAX_CALLS}); not calling again")
    _calls_made += 1
    data = _request(url, params)
    if cfg.ADZUNA_CACHE:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data), encoding="utf-8")
        except OSError:
            pass
    return data


def _to_posting(item: dict) -> dict:
    return {
        "id": str(item.get("id", "")),
        "title": _clean(item.get("title")),
        "company": _clean((item.get("company") or {}).get("display_name")) or "Unknown",
        "location": _clean((item.get("location") or {}).get("display_name")),
        "created": item.get("created"),
        "description": _clean(item.get("description")),
        "salary_min": item.get("salary_min"),
        "salary_max": item.get("salary_max"),
        "salary_is_predicted": str(item.get("salary_is_predicted", "0")) == "1",
        "url": item.get("redirect_url"),
        "category": (item.get("category") or {}).get("label"),
    }


def adzuna_search(what: str, where: str, country: str, max_days_old: int, max_results: int) -> tuple[list[dict], int]:
    """Fetch up to max_results postings. Returns (postings, total_available)."""
    if not (cfg.ADZUNA_APP_ID and cfg.ADZUNA_APP_KEY):
        raise JobsAPIError("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set")
    out: list[dict] = []
    total = 0
    pages = max(1, -(-max_results // PER_PAGE))
    for page in range(1, pages + 1):
        params: dict[str, Any] = {
            "app_id": cfg.ADZUNA_APP_ID, "app_key": cfg.ADZUNA_APP_KEY,
            "results_per_page": PER_PAGE, "max_days_old": max_days_old,
            "content-type": "application/json", "sort_by": "relevance",
        }
        params["title_only" if cfg.ADZUNA_TITLE_ONLY else "what"] = what
        if where:
            params["where"] = where
        try:
            data = _cached_request(ADZUNA_URL.format(country=country, page=page), params)
        except JobsAPIError as e:
            # title_only is optional sugar; if the API rejects it, retry once with plain `what`.
            if cfg.ADZUNA_TITLE_ONLY and "HTTP 400" in str(e) and page == 1:
                params.pop("title_only", None)
                params["what"] = what
                data = _cached_request(ADZUNA_URL.format(country=country, page=page), params)
            elif out:  # partial success: keep what we already have
                break
            else:
                raise
        total = data.get("count", total)
        results = data.get("results", [])
        out.extend(_to_posting(r) for r in results)
        if len(results) < PER_PAGE or len(out) >= max_results:
            break
        time.sleep(0.4)  # stay well under the free-tier per-minute limit
    return out[:max_results], total


@tool(response_format="content_and_artifact")
def search_jobs(
    what: str,
    where: str = "",
    country: str = "in",
    max_days_old: int = 30,
    max_results: int = 100,
) -> tuple[str, list[dict]]:
    """Search live job postings.

    Args:
        what: Job title keywords to search for, e.g. "data analyst".
        where: City, state or region. Empty string searches the whole country.
        country: Lowercase ISO-2 country code (in, us, gb, au, ca, de, ...).
        max_days_old: Only return postings newer than this many days.
        max_results: How many postings to fetch (1-200).
    Returns a short summary; the full postings are attached as an artifact.
    Call once per distinct title variant. Do not repeat identical queries.
    """
    country = (country or cfg.DEFAULT_COUNTRY).lower()
    max_results = max(1, min(int(max_results), cfg.MAX_RESULTS_PER_CALL, cfg.TARGET_CAP))
    max_days_old = max(1, min(int(max_days_old), 365))
    if country not in cfg.ADZUNA_COUNTRIES:
        return f"ERROR: unsupported country '{country}'. Supported: {sorted(cfg.ADZUNA_COUNTRIES)}", []
    try:
        if cfg.OFFLINE:
            from .testing import fixture_search
            postings, total = fixture_search(what, where, country, max_days_old, max_results)
        else:
            postings, total = adzuna_search(what, where, country, max_days_old, max_results)
    except JobsAPIError as e:
        return f"ERROR: jobs API failed for '{what}' in '{where or country}': {e}", []
    except Exception as e:  # never let a tool crash the graph
        return f"ERROR: unexpected failure for '{what}': {type(e).__name__}: {e}", []
    sample = "; ".join(p["title"] for p in postings[:4])
    return (
        f"OK: fetched {len(postings)} postings for '{what}' in '{where or country}' "
        f"(last {max_days_old} days; {total} available in total). Sample titles: {sample or 'none'}",
        postings,
    )
