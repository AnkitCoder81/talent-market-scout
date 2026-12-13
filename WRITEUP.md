# Talent Market Scout: write-up

## Architecture
A LangGraph `StateGraph` with a typed `ScoutState` (`scout/state.py`). State holds only JSON-serialisable values so
checkpoints are portable. Key fields: `request` (role/location/options), `clarity` + `clarify_rounds` + `clarifications`
(the pause loop), `search_plan` + `retry_count` + `queries_done` (the fetch loop), `postings` + `relevant_ids`
(deduped evidence), `analysis_set` + `batch_results` (parallel map-reduce), `metrics`, `brief`, and `assumptions` /
`warnings` (appended by reducers so every node and parallel branch can log to the run notes).

Flow: `intake → check_clarity → [clarify → refine_request → check_clarity]* → plan_search → [approve_plan] →
fetch_postings → [broaden → fetch_postings]{≤2} → prepare_analysis → Send(analyse_batch × N) → merge_analysis →
write_brief`. Both required decisions are conditional edges in the graph (`route_after_clarity`, `route_after_fetch`).

The central design choice is a split of responsibilities: **the LLM handles language and judgement calls** (is the
request ambiguous? which titles to search? which skills does this text name? how to word the summary), while
**Python computes every number** (`stats.py`). Insights, confidence tags, salary band, lead skills and the outlook
rating are deterministic functions of the postings, which is what lets each figure trace to evidence
(`evidence.csv` lists every counted posting). The LLM's prose is validated: any number not present in the computed
facts triggers one retry, then a template fallback. Skills extracted by the LLM are dropped unless the posting text
literally contains them.

Confidence: counts are High at ≥50 postings, Medium at 15-49, Low below (a single employer's reposts can't dominate
at 50+). Salary needs ≥30 / 10-29 / <10 disclosing postings and is downgraded one level if IQR/median > 0.8.

## Human-in-the-loop
Pause #1 is `clarify`, which calls `interrupt({"questions": [...]})` and nothing else before it (nodes restart from
their first line on resume). The caller resumes with `Command(resume=answers)` on the same `thread_id`; the
`MemorySaver` checkpoint restores state. `refine_request` merges answers, and the loop re-checks clarity at most
twice. A vague answer ("idk", "any") is flagged and turned into a stated assumption; if the *role or location* is
still missing after two rounds the run aborts cleanly rather than guessing. Pause #2 (optional) lets the user
approve or edit the search plan before any API call.

## Failure modes (honest)
- **Thin salary data.** Adzuna discloses pay in a minority of postings, and I exclude its *predicted* salaries, so
  salary insights are often Medium/Low confidence, especially in India.
- **Truncated descriptions.** Adzuna returns snippets, so skill shares are lower bounds and skills mentioned late in
  an ad are missed.
- **Relevance is token matching on titles.** Unusual titles for the same job are missed; broad titles can let
  adjacent roles in.
- **Outlook is a proxy.** With no talent-supply data it only reflects demand pressure (volume, employer breadth,
  freshness, skill load). The thresholds are judgement calls, not calibrated.
- **Period inference can misread.** A 150,000 INR figure could be annual or monthly; I assume annual first.
- **Clarity check is LLM-judged**, so borderline requests can be over- or under-questioned.
- **State is in memory.** A restart loses paused runs; FX is a static table; the alias list for skill merging is finite.

## What's next
Persistent checkpointer/store (SQLite or Postgres) and a deployed UI; a second data source to cross-check Adzuna
coverage and disclosure rates; an LLM-assisted relevance judge evaluated against a small hand-labelled set; calibrating
the outlook thresholds against known hard-to-fill roles; fetching full job pages (where terms allow) for better
skill coverage; a proper evaluation harness (golden requests, number-traceability checks) in CI.

## Observations from my real runs
- Bangalore (Data Analyst): 61 postings from 54 employers, but only 6 (10%) disclosed pay, so the salary insight is tagged Low.
- Texas (Software Engineer): the API reports ~1,254 live postings, but I analysed 47 because I capped each search at 50 to fit a 25-call API quota; the brief shows both numbers and caps confidence at Medium. Of those 47, 40 salaries were API-estimated and excluded, leaving 7.
- One employer (DataAnnotation) supplied 21% of the Texas postings, which skews the skill ranking (dbt, Fivetran); the brief reports the concentration but does not correct for it.
- Adzuna returns ~500-character snippets, so SQL appears in only ~10% of ads; I cap the skills insight at Medium and label the shares as lower bounds.
- Early runs wasted API calls on title variants that were supersets of the main title ("Business Data Analyst"), so I added a filter. The model also once converted "All of Texas" into "Austin", so I tightened the prompt. Groq's tool-calling mode sometimes returned HTTP 400, which now falls back to JSON-schema mode.
- The planner's choice of second search title varies between runs, so runs are not perfectly reproducible.