"""Make the test suite hermetic: offline fakes, and tuning values pinned to defaults so a
developer's personal .env (e.g. lean API-quota settings) cannot change test outcomes.
python-dotenv never overrides variables that are already set, so setting them here wins."""
import os
import tempfile

os.environ["SCOUT_OFFLINE"] = "1"
os.environ.update({
    "TARGET_CAP": "400", "MAX_ANALYSE": "600", "BATCH_SIZE": "50", "MAX_TITLE_VARIANTS": "5",
    "MIN_RELEVANT": "25", "ADZUNA_MAX_CALLS": "0", "MAX_CONCURRENCY": "0", "STRUCTURED_METHOD": "",
    "ADZUNA_CACHE": "0", "ADZUNA_CACHE_DIR": os.path.join(tempfile.gettempdir(), "scout_test_cache"),
    "ADZUNA_APP_ID": "", "ADZUNA_APP_KEY": "", "DEFAULT_COUNTRY": "in",
})