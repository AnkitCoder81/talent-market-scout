"""Deterministic analytics. No LLM calls in this module: every number in the brief
is computed here from the postings so it can be traced and unit-tested."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Iterable, Optional

from . import config as cfg

# ============================================================ salary =========


def annual_bounds(currency: str) -> tuple[float, float]:
    if currency in cfg.ANNUAL_BOUNDS:
        return cfg.ANNUAL_BOUNDS[currency]
    fx = cfg.FX_TO_USD.get(currency, 1.0)
    return 6_000 / fx, 1_000_000 / fx


def normalise_salary(
    smin: Optional[float], smax: Optional[float], currency: str, predicted: bool = False
) -> dict:
    """Turn a raw (min, max) pair into one annual midpoint.

    Returns {status, annual, period}. status is one of:
      missing       no usable numbers
      predicted     the API says this salary is an estimate -> excluded from stats
      inconsistent  does not fit annual, monthly or hourly in a plausible range
      disclosed     usable; `annual` and `period` (as inferred) are set
    The period is inferred by trying annual, then monthly (x12), then hourly (x2080)
    and taking the first reading that lands inside the plausible annual range.
    """
    vals = [v for v in (smin, smax) if isinstance(v, (int, float)) and v > 0]
    if not vals:
        return {"status": "missing", "annual": None, "period": None}
    if predicted:
        return {"status": "predicted", "annual": None, "period": None}
    mid = sum(vals) / len(vals)
    lo, hi = annual_bounds(currency)
    for period, mult in (("annual", 1), ("monthly", cfg.MONTHS_PER_YEAR), ("hourly", cfg.HOURS_PER_YEAR)):
        if lo <= mid * mult <= hi:
            return {"status": "disclosed", "annual": mid * mult, "period": period}
    return {"status": "inconsistent", "annual": None, "period": None}


def convert(amount: float, src: str, dst: str) -> float:
    if src == dst:
        return amount
    return amount * cfg.FX_TO_USD[src] / cfg.FX_TO_USD[dst]


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolation percentile, q in [0, 1]."""
    if not values:
        raise ValueError("percentile of empty list")
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def round_sig(x: float, sig: int = 3) -> float:
    if x == 0:
        return 0.0
    return round(x, -int(math.floor(math.log10(abs(x)))) + (sig - 1))


# ============================================================ time ===========


def age_days(created: Optional[str], now: Optional[datetime] = None) -> Optional[float]:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return max((now - dt).total_seconds() / 86400, 0.0)


# ============================================================ relevance ======

_STOP = {"the", "a", "an", "of", "and", "for", "in", "at", "to", "with", "ii", "iii", "iv", "i"}
_LEVELS = {"senior", "sr", "junior", "jr", "lead", "principal", "staff", "associate", "intern",
           "trainee", "entry", "level", "head", "chief", "mid", "remote", "hybrid", "contract",
           "fresher", "graduate"}


def _tokens(s: str) -> set[str]:
    toks = re.findall(r"[a-z0-9+#.]+", s.lower())
    return {t.strip(".") for t in toks if t.strip(".") and t not in _STOP}


def title_is_relevant(title: str, variants: Iterable[str]) -> bool:
    """A posting is relevant if the core words of any searched title variant all
    appear in its title (level words like Senior/Lead are ignored)."""
    tt = _tokens(title)
    for v in variants:
        core = _tokens(v) - _LEVELS
        if core and core <= tt:
            return True
    return False


# ============================================================ skills =========

# canonical name -> surface variants. Keys are matched after normalisation.
SKILL_ALIASES: dict[str, list[str]] = {
    "PostgreSQL": ["postgres", "postgresql", "psql"],
    "MySQL": ["mysql"], "SQL": ["sql"], "NoSQL": ["nosql"], "MongoDB": ["mongodb", "mongo db", "mongo"],
    "Python": ["python", "python3"], "R": ["r"], "Java": ["java"],
    "JavaScript": ["javascript", "js", "java script", "ecmascript"],
    "TypeScript": ["typescript", "ts"], "Go": ["golang", "go"], "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp"], "Scala": ["scala"], "Ruby": ["ruby"], "PHP": ["php"],
    "Node.js": ["node.js", "nodejs", "node js", "node"], "React": ["react", "reactjs", "react.js"],
    "Angular": ["angular", "angularjs"], "Vue.js": ["vue", "vue.js", "vuejs"],
    "Django": ["django"], "Flask": ["flask"], "FastAPI": ["fastapi"], "Spring Boot": ["spring boot", "springboot"],
    ".NET": [".net", "dotnet", "asp.net"],
    "AWS": ["aws", "amazon web services"], "Azure": ["azure", "microsoft azure"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Docker": ["docker"], "Kubernetes": ["kubernetes", "k8s"], "Terraform": ["terraform"],
    "CI/CD": ["ci/cd", "cicd", "ci cd"], "Git": ["git"], "Linux": ["linux"],
    "Jenkins": ["jenkins"], "Kafka": ["kafka", "apache kafka"], "Spark": ["spark", "apache spark", "pyspark"],
    "Hadoop": ["hadoop"], "Airflow": ["airflow", "apache airflow"], "dbt": ["dbt"],
    "Snowflake": ["snowflake"], "BigQuery": ["bigquery", "big query"], "Redshift": ["redshift"],
    "Databricks": ["databricks"], "ETL": ["etl", "elt"],
    "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Power BI": ["power bi", "powerbi"], "Tableau": ["tableau"], "Looker": ["looker"],
    "Google Analytics": ["google analytics", "ga4"], "SAS": ["sas"], "SPSS": ["spss"],
    "Machine Learning": ["machine learning", "ml"], "Deep Learning": ["deep learning"],
    "NLP": ["nlp", "natural language processing"], "Computer Vision": ["computer vision"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"], "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"], "Pandas": ["pandas"], "NumPy": ["numpy"],
    "Statistics": ["statistics", "statistical analysis", "statistical modelling", "statistical modeling"],
    "A/B Testing": ["a/b testing", "ab testing", "a/b tests", "experimentation"],
    "Data Analytics": ["data analytics", "analytics", "data analysis", "data analyses"],
    "Data Visualisation": ["data visualization", "data visualisation", "dashboards", "dashboarding"],
    "REST APIs": ["rest api", "rest apis", "restful", "restful apis", "rest"],
    "Microservices": ["microservices", "micro services"], "GraphQL": ["graphql"],
    "Agile": ["agile", "scrum"], "JIRA": ["jira"],
    "Salesforce": ["salesforce"], "SAP": ["sap"], "Figma": ["figma"],
    "LangChain": ["langchain"], "LLMs": ["llm", "llms", "large language models", "generative ai", "genai"],
    "Redis": ["redis"], "Elasticsearch": ["elasticsearch", "elastic search"],
    "HTML/CSS": ["html", "css", "html5", "css3"],
}


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9+#./]", "", s.lower())


_ALIAS_INDEX: dict[str, str] = {}
for _canon, _vars in SKILL_ALIASES.items():
    _ALIAS_INDEX[_key(_canon)] = _canon
    for _v in _vars:
        _ALIAS_INDEX[_key(_v)] = _canon


def canonical_skill(raw: str) -> str:
    """Merge spelling variants ("Postgres" / "PostgreSQL" / "psql") into one name."""
    raw = re.sub(r"\s+", " ", raw.strip().strip(".,;:"))
    k = _key(raw)
    if k in _ALIAS_INDEX:
        return _ALIAS_INDEX[k]
    return raw if (raw.isupper() or any(c.isupper() for c in raw[1:])) else raw.title()


def _surface_forms(canon: str, raw: str = "") -> list[str]:
    forms = {canon.lower(), raw.lower()} | {v.lower() for v in SKILL_ALIASES.get(canon, [])}
    return [f for f in forms if f]


def _mentioned(form: str, text: str, text_lower: str) -> bool:
    if len(form) <= 2:  # "R", "Go", "C": require exact case to avoid noise
        pat = rf"(?<![A-Za-z0-9+#]){re.escape(form.upper() if form == 'r' else form.capitalize())}(?![A-Za-z0-9+#])"
        return re.search(pat, text) is not None
    pat = rf"(?<![a-z0-9+#]){re.escape(form)}(?![a-z0-9+#])"
    return re.search(pat, text_lower) is not None


def skill_in_text(raw: str, text: str) -> bool:
    """Grounding check: an extracted skill only counts if the posting text names it."""
    canon = canonical_skill(raw)
    tl = text.lower()
    return any(_mentioned(f, text, tl) for f in _surface_forms(canon, raw))


def dictionary_extract(text: str) -> list[str]:
    """Fallback extractor used when the LLM batch fails: scan for known skills."""
    tl = text.lower()
    found = []
    for canon in SKILL_ALIASES:
        if any(_mentioned(f, text, tl) for f in _surface_forms(canon)):
            found.append(canon)
    return found


def ground_skills(raw_skills: Iterable[str], text: str) -> tuple[list[str], int]:
    """Canonicalise, dedupe (once per posting) and drop ungrounded skills.
    Returns (skills, number_dropped)."""
    kept, dropped = {}, 0
    for raw in raw_skills:
        if not isinstance(raw, str) or not raw.strip() or len(raw) > 40:
            dropped += 1
            continue
        canon = canonical_skill(raw)
        if canon in kept:
            continue
        if skill_in_text(raw, text):
            kept[canon] = True
        else:
            dropped += 1
    return list(kept), dropped


# ============================================================ metrics ========


def compute_metrics(
    postings: list[dict],
    skills_by_posting: dict[str, list[str]],
    *,
    currency: str,
    n_fetched: int,
    n_relevant: int,
    work_mode: Optional[str] = None,
) -> dict:
    n = len(postings)
    m: dict = {"n_fetched": n_fetched, "n_relevant": n_relevant, "n_analysed": n, "currency": currency}

    # ---- demand & recency
    ages = [p["age_days"] for p in postings if p.get("age_days") is not None]
    m["recency"] = {
        "n_with_date": len(ages),
        "median_age_days": round(percentile(ages, 0.5), 1) if ages else None,
        "share_14d": round(sum(a <= 14 for a in ages) / len(ages), 3) if ages else None,
        "share_30d": round(sum(a <= 30 for a in ages) / len(ages), 3) if ages else None,
    }
    emp = Counter(p.get("company") or "Unknown" for p in postings)
    known = {k: v for k, v in emp.items() if k != "Unknown"}
    m["employers"] = {
        "unique": len(known),
        "top": [{"name": k, "postings": v} for k, v in Counter(known).most_common(5)],
        "top_share": round(max(known.values()) / n, 3) if known and n else None,
    }
    m["common_titles"] = [t for t, _ in Counter((p.get("title") or "").strip() for p in postings).most_common(8) if t]

    # ---- compensation
    status = Counter(p.get("salary_status", "missing") for p in postings)
    annual = [p["annual_salary"] for p in postings if p.get("salary_status") == "disclosed" and p.get("annual_salary")]
    periods = Counter(p.get("salary_period") for p in postings if p.get("salary_status") == "disclosed")
    sal = {
        "n_disclosed": len(annual),
        "n_predicted_excluded": status.get("predicted", 0),
        "n_inconsistent_excluded": status.get("inconsistent", 0),
        "n_missing": status.get("missing", 0),
        "disclosure_rate": round(len(annual) / n, 3) if n else 0.0,
        "periods_inferred": dict(periods),
        "currency": currency,
        "period": "year",
    }
    if annual:
        p25, med, p75 = (round_sig(percentile(annual, q)) for q in (0.25, 0.5, 0.75))
        sal.update(median=med, p25=p25, p75=p75, min=round_sig(min(annual)), max=round_sig(max(annual)),
                   spread_ratio=round((p75 - p25) / med, 3) if med else None)
    m["salary"] = sal

    # ---- skills (counted once per posting)
    counts: Counter = Counter()
    per_posting = []
    covered = 0
    for p in postings:
        sk = skills_by_posting.get(p["id"])
        if sk is None:
            continue
        covered += 1
        uniq = set(sk)
        counts.update(uniq)
        per_posting.append(len(uniq))
    lengths = [len(p.get("description") or "") for p in postings]
    m["skills"] = {
        "median_text_chars": int(percentile(lengths, 0.5)) if lengths else 0,
        "n_postings_with_skills": covered,
        "coverage": round(covered / n, 3) if n else 0.0,
        "median_skills_per_posting": round(percentile(per_posting, 0.5), 1) if per_posting else 0,
        "top": [
            {"skill": s, "postings": c, "share": round(c / covered, 3)}
            for s, c in counts.most_common(15)
        ] if covered else [],
    }

    # ---- work mode signal
    if work_mode == "remote":
        rx = re.compile(r"\b(remote|work from home|wfh|work-from-home)\b", re.I)
        hits = sum(bool(rx.search(f"{p.get('title','')} {p.get('location','')} {p.get('description','')}")) for p in postings)
        m["remote_mentions"] = {"postings": hits, "share": round(hits / n, 3) if n else 0.0}
    return m


# ============================================================ confidence =====

_ORDER = ["Low", "Medium", "High"]


def _down(level: str) -> str:
    return _ORDER[max(_ORDER.index(level) - 1, 0)]


def confidence_for_count(n: int) -> tuple[str, str]:
    if n >= cfg.CONF_HIGH_N:
        return "High", f"n={n} >= {cfg.CONF_HIGH_N} postings"
    if n >= cfg.CONF_MEDIUM_N:
        return "Medium", f"n={n} is between {cfg.CONF_MEDIUM_N} and {cfg.CONF_HIGH_N - 1}"
    return "Low", f"n={n} < {cfg.CONF_MEDIUM_N} postings: directional only"


def confidence_for_salary(n: int, spread_ratio: Optional[float]) -> tuple[str, str]:
    if n >= cfg.SALARY_HIGH_N:
        level, why = "High", f"{n} postings disclose pay (>= {cfg.SALARY_HIGH_N})"
    elif n >= cfg.SALARY_MEDIUM_N:
        level, why = "Medium", f"{n} postings disclose pay ({cfg.SALARY_MEDIUM_N}-{cfg.SALARY_HIGH_N - 1})"
    else:
        level, why = "Low", f"only {n} postings disclose pay (< {cfg.SALARY_MEDIUM_N})"
    if spread_ratio is not None and spread_ratio > cfg.SALARY_MAX_SPREAD and level != "Low":
        level, why = _down(level), why + f"; downgraded because pay is widely dispersed (IQR/median={spread_ratio})"
    return level, why


def confidence_for_skills(n_with_skills: int, coverage: float) -> tuple[str, str]:
    level, why = confidence_for_count(n_with_skills)
    if coverage < cfg.SKILL_MIN_COVERAGE and level != "Low":
        level, why = _down(level), why + f"; downgraded because skills were extracted for only {coverage:.0%} of postings"
    return level, why


# ============================================================ outlook ========


def outlook(metrics: dict) -> tuple[str, list[str], str]:
    """Transparent demand-side heuristic -> (rating, signals, caveat).
    We have no talent-supply data, so this is a proxy and the brief says so."""
    n = metrics["n_relevant"]
    if n < cfg.OUTLOOK_MIN_POSTINGS:
        return "Competitive", [], f"fewer than {cfg.OUTLOOK_MIN_POSTINGS} postings: neutral default, not a real judgement"
    signals = []
    total = (metrics.get("market_total") or {}).get("total", 0)
    vol = max(n, total)   # a capped sample (e.g. quota-limited) must not understate a large market
    if vol >= cfg.OUTLOOK_VOLUME:
        signals.append(f"high posting volume ({vol:,} live postings reported by the API)" if vol > n
                       else f"high posting volume ({n} relevant postings)")
    uniq = metrics["employers"]["unique"]
    if uniq >= cfg.OUTLOOK_EMPLOYERS:
        signals.append(f"many distinct employers hiring ({uniq})")
    fresh = metrics["recency"].get("share_14d")
    if fresh is not None and fresh >= cfg.OUTLOOK_FRESH_SHARE:
        signals.append(f"{fresh:.0%} of postings are under 14 days old")
    load = metrics["skills"].get("median_skills_per_posting") or 0
    if load >= cfg.OUTLOOK_SKILL_LOAD:
        signals.append(f"heavy skill requirements (median {load} skills per posting)")
    score = len(signals)
    rating = "Hard to fill" if score >= 3 else "Competitive" if score >= 1 else "Favourable"
    return rating, signals, ""


# ============================================================ formatting =====

_SYMBOL = {"INR": "₹", "USD": "$", "GBP": "£", "EUR": "€", "AUD": "A$", "CAD": "C$", "SGD": "S$"}


def fmt_money(v: float, currency: str) -> str:
    if currency == "INR":
        if v >= 1e7:
            return f"₹{v / 1e7:.2f} crore"
        return f"₹{v / 1e5:.1f} lakh"
    return f"{_SYMBOL.get(currency, currency + ' ')}{v:,.0f}"


def pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x * 100:.0f}%"


# ============================================================ number check ===

_NUM = re.compile(r"\d[\d,]*\.?\d*")


def _numbers(text: str) -> set[str]:
    out = set()
    for t in _NUM.findall(text):
        t = t.replace(",", "").rstrip(".")
        if t:
            out.add(t)
            try:
                f = float(t)
                out.add(str(int(f)) if f == int(f) else str(f))
            except ValueError:
                pass
    return out


def unsupported_numbers(generated: str, facts_text: str) -> list[str]:
    """Numbers in LLM prose that do not appear in the computed facts. Small plain
    integers (<=10) are ignored so phrases like "top 3 skills" are allowed."""
    allowed = _numbers(facts_text)
    bad = []
    for n in sorted(_numbers(generated)):
        try:
            f = float(n)
        except ValueError:
            continue
        if f == int(f) and f <= 10 and "." not in n:
            continue
        if n not in allowed:
            bad.append(n)
    return bad
