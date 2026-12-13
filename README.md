# Talent Market Scout

A human-in-the-loop AI agent built with **LangGraph + LangChain** that turns a hiring request
("Data Analyst, Bangalore") into an evidence-backed talent market brief: how many jobs are open, what they pay,
which skills employers ask for, and how hard the role will be to hire.

## What it does

1. **Intake**: takes a role, a location and optional details (seniority, work mode, currency).
2. **Clarify (pause #1)**: if the request is ambiguous ("Engineer", "Texas") the graph *pauses* with 1-3
   targeted questions via `interrupt()` and resumes with `Command(resume=...)` on the same thread.
   Clear requests skip the pause. Vague answers become explicit assumptions instead of loops.
3. **Plan (optional pause #2)**: drafts a search plan (title variants, location, country, date window). With
   `--approve-plan` / the UI checkbox you can approve or edit it before anything is fetched.
4. **Fetch**: the model calls a `search_jobs` LangChain tool (Adzuna API) to collect postings; results are deduped.
5. **Enough postings?** If fewer than `MIN_RELEVANT` (25) relevant postings, the plan is broadened (wider dates and
   extra titles, then a wider location) and re-fetched, **at most twice**; then it continues and says so.
6. **Analyse**: postings are split into batches and analysed **in parallel with LangGraph's `Send` API**.
   The LLM only extracts skills; everything numeric (medians, quartiles, shares, counts) is plain Python.
7. **Brief**: structured output via Pydantic: summary, insights (each with a confidence tag and posting count),
   recommendations (title, salary band, lead skills), hiring outlook, and run notes. Delivered as JSON and Markdown.

## Architecture

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	check_clarity(check_clarity)
	clarify(clarify)
	refine_request(refine_request)
	abort_vague(abort_vague)
	plan_search(plan_search)
	approve_plan(approve_plan)
	fetch_postings(fetch_postings)
	broaden(broaden)
	prepare_analysis(prepare_analysis)
	analyse_batch(analyse_batch)
	merge_analysis(merge_analysis)
	write_brief(write_brief)
	remember_preferences(remember_preferences)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	analyse_batch --> merge_analysis;
	approve_plan --> fetch_postings;
	broaden --> fetch_postings;
	check_clarity -.-> abort_vague;
	check_clarity -.-> clarify;
	check_clarity -.-> plan_search;
	clarify --> refine_request;
	fetch_postings -.-> broaden;
	fetch_postings -.-> prepare_analysis;
	intake --> check_clarity;
	merge_analysis --> write_brief;
	plan_search -.-> approve_plan;
	plan_search -.-> fetch_postings;
	prepare_analysis -.-> analyse_batch;
	prepare_analysis -.-> merge_analysis;
	refine_request --> check_clarity;
	write_brief --> remember_preferences;
	abort_vague --> __end__;
	remember_preferences --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```

Dotted edges are conditional. The two required routing decisions live in the graph, not in node code:
`route_after_clarity` (clarify vs skip) and `route_after_fetch` (enough postings vs broaden). `fan_out` is the
`Send` map step; `merge_analysis` is the reduce step. Field-by-field state documentation is in
[`scout/state.py`](scout/state.py) and [`WRITEUP.md`](WRITEUP.md).

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # then add your keys
```

* **Adzuna** (free): create an app at <https://developer.adzuna.com/> and put `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` in `.env`.
* **LLM**: set `LLM_PROVIDER`, `LLM_MODEL` and the matching API key (Anthropic, OpenAI, Groq or Google).
  Example for Groq: `LLM_PROVIDER=groq`, `LLM_MODEL=openai/gpt-oss-120b`, `GROQ_API_KEY=...`.

## Run

First check your config: `python main.py --check` (validates keys, one tiny LLM call, no Adzuna quota used).

```bash
python main.py "Data Analyst, Bangalore"                 # clear request: no pause
python main.py "Engineer, Texas"                         # ambiguous: asks you questions in the terminal
python main.py "Data Analyst, Pune" --approve-plan       # second pause: approve/edit the plan
python main.py "Data Analyst, Pune" --currency USD       # static approximate FX
streamlit run app.py                                     # web UI that handles both pauses
python make_samples.py                                   # regenerate samples/ (real keys required)
```

Outputs go to `runs/<timestamp>/`: `brief.md`, `brief.json`, `questions.json`, `evidence.csv`.

## Tests

```bash
pytest -q
```

Tests run **offline**: `conftest.py` sets `SCOUT_OFFLINE=1` and pins tuning values to defaults, so your personal
`.env` can't affect test results. Offline mode swaps in a deterministic fake LLM and synthetic
postings (`scout/testing.py`). The tests cover pause/resume on one thread, the 2-retry cap, >200 postings batching,
vague answers, API failures, malformed LLM output, hallucinated numbers, plan approval and memory, plus the
salary/skill maths and an HTTP-mocked Adzuna client. Offline mode is for testing only: its briefs carry an
"OFFLINE FIXTURE DATA" banner and `make_samples.py` refuses to run in it.

## Protecting a small API quota

Adzuna's free test plan allows only ~25 calls, and each call returns at most 50 postings. Settings in `.env`:

```
ADZUNA_MAX_CALLS=15     # hard stop per process (the agent degrades gracefully and says so in the brief)
MAX_TITLE_VARIANTS=2    # searches per fetch round
TARGET_CAP=50           # postings per search (50 = one API call)
ADZUNA_CACHE=1          # default: identical queries are served from .cache/ for 24h at zero cost
```

With these, one run costs roughly 2-6 calls (more if it has to broaden). Cache hits are free, so re-running the same
request while debugging costs nothing.

## Key design decisions

* **LLM for language, Python for numbers.** Medians, quartiles, shares and counts are computed in
  [`scout/stats.py`](scout/stats.py). Insights and confidence tags are built from those numbers. The LLM writes
  the summary and rationale; its prose is **checked for numbers that are not in the computed facts**, retried once,
  then replaced by a template if it still invents any.
* **Skills are grounded.** Each LLM-extracted skill must literally appear in the posting text or it is dropped.
  Variants ("Postgres"/"PostgreSQL"/"psql") merge and each skill counts once per posting.
* **Salary handling.** Adzuna-*predicted* salaries are excluded (they are another model's estimate, not what the
  employer disclosed). Hourly/monthly/annual is inferred per posting against a plausible annual range per
  currency; implausible values are excluded and counted. One currency, annual.
* **Hiring outlook** is a transparent demand-side heuristic (volume, employer breadth, freshness, skill load);
  thresholds are in `config.py`. There is no talent-supply data, and the brief says so.
* **Confidence thresholds** (High/Medium/Low) are in `config.py` and the reasoning is shown next to every insight.
* **Tool calling.** `search_jobs` is a `@tool` with `response_format="content_and_artifact"`: the model sees a
  short summary while full postings travel as an artifact, keeping hundreds of postings out of the context.
  If the model emits no tool calls, a deterministic fallback runs the queries.
* **Reliability.** Structured calls retry 3x with backoff, optionally fall back to a second model, and every node
  has a deterministic fallback. Adzuna calls retry on 429/5xx/timeouts with backoff and honour `Retry-After`.
* **Pause-safe nodes.** Nodes that call `interrupt()` do no work before it, because LangGraph re-runs a node
  from its first line on resume.
* **Long-term memory (stretch).** A LangGraph `Store` remembers the user's currency across runs (same `user_id`).

## Known limitations

* Adzuna returns **truncated description snippets**, so skill counts are lower bounds; and salary is disclosed
  in a minority of postings (especially in India), so salary insights are often Medium/Low confidence.
* Relevance is **title-token matching**, so unusual titles for the same job can be missed.
* The skill alias list is finite; unknown skills still count but may not merge with their variants.
* The outlook is a demand-side proxy, not a measurement of talent supply.
* The checkpointer and store are in-memory (`MemorySaver`, `InMemoryStore`): a paused run is lost if the process
  restarts and memory does not persist between processes. Swap for SQLite/Postgres savers for production.
* Static FX table for non-local currency requests; not live rates.
* The clarity check is LLM-judged and can over- or under-ask on borderline requests.

## Deploying the UI (optional)

Push the repo to GitHub, create an app on Streamlit Community Cloud pointing at `app.py`, and add the same keys as
secrets (`ANTHROPIC_API_KEY`, `ADZUNA_APP_ID`, ...). Cloud environment variables are read by `python-dotenv`/`os.getenv`.

## Layout

```
main.py            CLI              app.py            Streamlit UI        make_samples.py   sample generator
scout/graph.py     graph wiring     scout/nodes.py    all nodes + routing scout/state.py    typed state
scout/schemas.py   Pydantic models  scout/stats.py    deterministic maths scout/tools.py    Adzuna @tool
scout/llm.py       LLM + retries    scout/prompts.py  prompts             scout/render.py   Markdown brief
scout/runner.py    pause/resume loop                  scout/testing.py    offline fakes     tests/            pytest suite
```
