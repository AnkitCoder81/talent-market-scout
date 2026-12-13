"""Pydantic models.

Two families:
  * LLM-facing schemas (ClarityCheck, SearchPlan, ...). Every field is required and
    there are no length constraints, because OpenAI strict mode rejects defaults
    and Anthropic/Gemini ignore most constraints. Limits are enforced in code.
  * Output models (MarketBrief and friends) that are assembled in Python.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


# ---------------------------------------------------------------- request ---
class HiringRequest(BaseModel):
    role: str = ""
    location: str = ""
    seniority: Optional[str] = None
    work_mode: Optional[str] = None  # remote | on-site | hybrid | any
    currency: Optional[str] = None
    notes: Optional[str] = None


# ------------------------------------------------------------ LLM-facing ----
class ClarityCheck(BaseModel):
    is_clear: bool = Field(description="True if role AND location are specific enough to search.")
    questions: list[str] = Field(
        description="1-3 short, targeted clarifying questions. Empty list if is_clear is true."
    )
    assumptions: list[str] = Field(
        description="Assumptions you would make if the user could not be asked. Empty if none."
    )


class RefinedRequest(BaseModel):
    role: str = Field(description="Specific job title after applying the user's answers.")
    location: str = Field(description="Specific location after applying the user's answers.")
    seniority: Optional[str] = Field(description="Seniority if stated, else null.")
    work_mode: Optional[str] = Field(description="remote, on-site, hybrid or any; null if unknown.")
    currency: Optional[str] = Field(description="3-letter currency code if requested, else null.")
    assumptions: list[str] = Field(
        description="Assumptions made where an answer was vague or missing. Empty if none."
    )


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(
        description="1-5 job titles to search, most specific first. Real titles employers use."
    )
    where: str = Field(description="Location string for the jobs API (city or state). Empty string = whole country.")
    country_code: str = Field(description="Lowercase ISO-2 code of the country to search, e.g. in, us, gb.")
    max_days_old: int = Field(description="Only postings newer than this many days (typically 30).")
    target_postings: int = Field(description="How many postings to aim for (typically 100-300).")
    rationale: str = Field(description="One sentence explaining the plan.")


class PlanBroadening(BaseModel):
    extra_title_variants: list[str] = Field(description="Up to 3 additional realistic job titles.")
    broader_where: str = Field(
        description="A strictly broader location (city -> state/region; state -> empty string for country-wide)."
    )
    rationale: str = Field(description="One sentence on why this broadens the search sensibly.")


class PostingSkills(BaseModel):
    posting_id: str = Field(description="The id exactly as given in the input.")
    skills: list[str] = Field(
        description="Hard skills, tools, technologies, methods or certifications explicitly named in the posting."
    )


class BatchSkills(BaseModel):
    items: list[PostingSkills] = Field(description="One entry per input posting.")


class BriefNarrative(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    suggested_title: str = Field(description="One job title to use in the ad, chosen from the allowed list.")
    recommendation_notes: str = Field(description="1-2 sentences on how to position the job ad and pay.")
    outlook_reason: str = Field(description="ONE sentence justifying the given hiring outlook rating.")


# ----------------------------------------------------------------- output ---
class QA(BaseModel):
    question: str
    answer: str
    vague: bool = False


class Insight(BaseModel):
    finding: str
    confidence: Confidence
    n_postings: int = Field(description="Number of postings behind this finding.")
    basis: str = Field(description="Why this confidence level was assigned.")


class SalaryBand(BaseModel):
    low: float = Field(description="25th percentile")
    median: float
    high: float = Field(description="75th percentile")
    currency: str
    period: Literal["year"] = "year"
    n_postings: int


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: Optional[SalaryBand] = None
    lead_skills: list[str]
    notes: str


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_asked: list[QA] = []
    postings_fetched: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    retries_used: int = 0
    search_queries: list[str] = []
    assumptions: list[str] = []
    warnings: list[str] = []
    data_source: str = "adzuna"


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    metrics: dict = Field(description="Raw computed metrics every insight is derived from.")
