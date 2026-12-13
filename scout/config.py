"""All tunable knobs in one place. Every threshold the brief relies on lives here,
so it can be explained (and changed) without hunting through node code."""
import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


# --- Runtime mode ------------------------------------------------------------
# OFFLINE=1 swaps the real LLM + Adzuna for deterministic fakes. It exists so the
# graph logic can be tested without keys. Never use it to produce sample runs.
OFFLINE = os.getenv("SCOUT_OFFLINE", "0") == "1"

# --- LLM ---------------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")  # anthropic | openai | groq | google_genai
LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
STRUCTURED_METHOD = os.getenv("STRUCTURED_METHOD", "")  # json_schema | function_calling | json_mode ("" = provider default)
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "0"))   # parallel LLM batches at once; 0 = unlimited (use 1-2 on free tiers)
FALLBACK_LLM_PROVIDER = os.getenv("FALLBACK_LLM_PROVIDER", "")
FALLBACK_LLM_MODEL = os.getenv("FALLBACK_LLM_MODEL", "")  # optional second model

# --- Jobs API ----------------------------------------------------------------
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
ADZUNA_TITLE_ONLY = os.getenv("ADZUNA_TITLE_ONLY", "1") == "1"
DEFAULT_COUNTRY = os.getenv("DEFAULT_COUNTRY", "in")
# API-quota protection (the free test plan allows only ~25 calls in total):
ADZUNA_CACHE = os.getenv("ADZUNA_CACHE", "1") == "1"           # reuse identical responses from disk
ADZUNA_CACHE_DIR = os.getenv("ADZUNA_CACHE_DIR", ".cache/adzuna")
ADZUNA_CACHE_TTL_H = float(os.getenv("ADZUNA_CACHE_TTL_H", "24"))
ADZUNA_MAX_CALLS = int(os.getenv("ADZUNA_MAX_CALLS", "0"))     # per process; 0 = unlimited
MAX_TITLE_VARIANTS = int(os.getenv("MAX_TITLE_VARIANTS", "5"))  # searches per fetch round
TARGET_CAP = int(os.getenv("TARGET_CAP", "400"))               # max postings requested per query (50 per API call)

ADZUNA_COUNTRIES = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
    "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
}
COUNTRY_CURRENCY = {
    "in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "sg": "SGD",
    "de": "EUR", "fr": "EUR", "nl": "EUR", "at": "EUR", "be": "EUR", "es": "EUR",
    "it": "EUR", "pl": "PLN", "br": "BRL", "mx": "MXN", "nz": "NZD", "za": "ZAR",
    "ch": "CHF",
}
# Approximate FX (units of USD per 1 unit of currency). STATIC and only used when the
# user explicitly asks for a different currency; the brief says so in its run notes.
FX_TO_USD = {
    "USD": 1.0, "INR": 0.012, "GBP": 1.27, "EUR": 1.08, "AUD": 0.66, "CAD": 0.74,
    "SGD": 0.74, "CHF": 1.12, "NZD": 0.61, "PLN": 0.25, "BRL": 0.18, "MXN": 0.055,
    "ZAR": 0.054,
}
# Plausible *annual* salary range per currency, used to infer hourly/monthly/annual
# and to reject garbage. Others are derived from USD bounds via FX_TO_USD.
ANNUAL_BOUNDS = {
    "INR": (120_000, 30_000_000),
    "USD": (12_000, 1_000_000),
    "GBP": (9_000, 800_000),
    "EUR": (11_000, 900_000),
    "AUD": (18_000, 1_000_000),
    "CAD": (16_000, 900_000),
    "SGD": (16_000, 900_000),
}
HOURS_PER_YEAR = 2080
MONTHS_PER_YEAR = 12

# --- Search / loop control ---------------------------------------------------
MIN_RELEVANT = _int("MIN_RELEVANT", 25)       # below this -> broaden and retry
MAX_RETRIES = 2                                # spec: at most twice
MAX_CLARIFY_ROUNDS = 2                         # pause at most twice, then assume
MAX_TOOL_ROUNDS = 2                            # LLM <-> tool turns per fetch
MAX_CALLS_PER_ROUND = 5
MAX_RESULTS_PER_CALL = 200
MAX_ANALYSE = _int("MAX_ANALYSE", 600)         # hard cost cap on postings analysed
BATCH_SIZE = _int("BATCH_SIZE", 50)            # postings per LLM batch

# --- Confidence thresholds (justified in WRITEUP.md) --------------------------
# Count-based insights: High needs a sample big enough that one employer's
# duplicate reposts cannot dominate; Medium is "usable with a caveat".
CONF_HIGH_N = 50
CONF_MEDIUM_N = 15
# Salary insights need fewer rows because pay is sparse, but dispersion matters.
SALARY_HIGH_N = 30
SALARY_MEDIUM_N = 10
SALARY_MAX_SPREAD = 0.8   # (p75-p25)/median above this downgrades one level
SNIPPET_CHARS = 800       # median ad text shorter than this = API snippets: skill shares are lower bounds
SKILL_MIN_COVERAGE = 0.8  # share of postings whose skills were extracted

# --- Hiring-outlook heuristic (demand-side proxy only; see WRITEUP.md) -------
OUTLOOK_MIN_POSTINGS = 10
OUTLOOK_VOLUME = 100        # relevant postings
OUTLOOK_EMPLOYERS = 25      # distinct employers
OUTLOOK_FRESH_SHARE = 0.5   # share posted in last 14 days
OUTLOOK_SKILL_LOAD = 7      # median distinct skills per posting
