"""Typed graph state. Field-by-field rationale is in WRITEUP.md.

State holds only JSON-serialisable values (dicts/lists/str/int), never live
objects, so checkpoints are portable and the pause/resume path cannot trip over
serialisation. Fields with a reducer accumulate across nodes and parallel
branches; all others are last-write-wins.
"""
from __future__ import annotations

import operator
from typing import Annotated, Optional, TypedDict


class Posting(TypedDict, total=False):
    id: str
    title: str
    company: str
    location: str
    created: Optional[str]
    description: str
    salary_min: Optional[float]
    salary_max: Optional[float]
    salary_is_predicted: bool
    url: Optional[str]
    category: Optional[str]
    # added by prepare_analysis:
    age_days: Optional[float]
    annual_salary: Optional[float]     # normalised midpoint, annual, target currency
    salary_status: str                 # disclosed | predicted | missing | inconsistent
    salary_period: Optional[str]       # annual | monthly | hourly (as inferred)


class BatchInput(TypedDict):
    """Payload sent to each parallel analyse_batch worker via Send."""
    batch_id: int
    postings: list[dict]               # {id, title, text}


class ScoutState(TypedDict, total=False):
    # ---- input & clarification -------------------------------------------
    request: dict                       # HiringRequest.model_dump()
    require_plan_approval: bool         # enables the optional second pause
    clarity: dict                       # latest ClarityCheck result
    clarify_rounds: int                 # how many times we have paused to ask
    clarifications: Annotated[list[dict], operator.add]   # QA pairs, appended
    # ---- search -----------------------------------------------------------
    search_plan: dict                   # SearchPlan.model_dump()
    retry_count: int                    # broaden-and-refetch attempts used (max 2)
    postings: list[dict]                # deduped postings accumulated across fetches
    relevant_ids: list[str]             # ids of postings judged relevant to the role
    queries_done: Annotated[list[str], operator.add]
    fetch_log: Annotated[list[str], operator.add]
    query_totals: Annotated[list[dict], operator.add]   # API-reported total matches per query
    # ---- analysis ---------------------------------------------------------
    analysis_set: list[dict]            # relevant postings, enriched (salary, age)
    batch_results: Annotated[list[dict], operator.add]    # fan-in from Send workers
    metrics: dict
    # ---- output -----------------------------------------------------------
    brief: Optional[dict]               # MarketBrief.model_dump()
    brief_markdown: str
    status: str                         # completed | no_data | aborted_vague_request
    final_message: str
    # ---- cross-cutting ----------------------------------------------------
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
