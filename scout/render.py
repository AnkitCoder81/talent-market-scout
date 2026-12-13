from __future__ import annotations

from . import stats
from .schemas import MarketBrief


def render_markdown(b: MarketBrief) -> str:
    L = [f"# Talent Market Brief: {b.role}, {b.location}", f"_Generated {b.generated_at}_", ""]
    if b.run_notes.data_source == "fixture":
        L += ["> **OFFLINE FIXTURE DATA: synthetic postings, not a real market brief.**", ""]
    L += ["## Summary", b.summary, "", "## Insights", "| Finding | Confidence | Postings |", "|---|---|---|"]
    for i in b.insights:
        L.append(f"| {i.finding.replace('|', '/')} | **{i.confidence}** | {i.n_postings} |")
    L += ["", "<sub>Why each confidence level: " + " · ".join(f"({n}) {i.basis}" for n, i in enumerate(b.insights, 1)) + "</sub>", ""]
    r = b.recommendations
    L += ["## Recommendations", f"- **Suggested job title:** {r.suggested_title}"]
    if r.salary_band:
        sb = r.salary_band
        L.append(f"- **Salary band ({sb.currency}/year, from {sb.n_postings} postings that disclose pay):** "
                 f"{stats.fmt_money(sb.low, sb.currency)} to {stats.fmt_money(sb.high, sb.currency)} "
                 f"(median {stats.fmt_money(sb.median, sb.currency)})")
    else:
        L.append("- **Salary band:** not recommended: too few postings disclose pay.")
    L += [f"- **Lead the job description with:** {', '.join(r.lead_skills) or 'n/a'}", f"- {r.notes}", "",
          "## Hiring outlook", f"**{b.hiring_outlook.rating}**: {b.hiring_outlook.reason}",
          "", "<sub>Outlook is a demand-side heuristic (volume, employer breadth, freshness, skill load); "
          "no talent-supply data was available.</sub>", "", "## Run notes"]
    n = b.run_notes
    L.append(f"- Postings: {n.postings_fetched} unique fetched, {n.postings_relevant} relevant, {n.postings_analysed} analysed; "
             f"broadening retries used: {n.retries_used}; data source: {n.data_source}")
    if n.questions_asked:
        L.append("- Questions asked and answers given:")
        L += [f"  - Q: {q.question}  \n    A: {q.answer or '(no answer)'}{' _(vague)_' if q.vague else ''}" for q in n.questions_asked]
    else:
        L.append("- Questions asked: none (request was clear)")
    if n.assumptions:
        L.append("- Assumptions:"); L += [f"  - {a}" for a in n.assumptions]
    if n.warnings:
        L.append("- Warnings:"); L += [f"  - {w}" for w in n.warnings]
    if n.search_queries:
        L.append("- Queries run (what|where|country|days): " + "; ".join(f"`{q}`" for q in n.search_queries))
    return "\n".join(L) + "\n"
