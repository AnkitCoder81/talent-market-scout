"""All prompts in one file. Marker lines (ROLE:, PLAN_JSON:, FACTS:...) keep inputs
unambiguous for the model and let the offline fake read them."""

CLARITY_SYSTEM = """You decide whether a hiring request is specific enough to search a jobs database.
It is UNCLEAR when the role could mean very different jobs (e.g. "Engineer": software, civil, mechanical;
"Manager": which function?) or the location is ambiguous or too vague to search (a state vs a city, a name shared
by several countries, "remote" with no country). It is CLEAR when a normal job title and a recognisable place are
given ("Data Analyst, Bangalore") even if seniority is missing; do not ask about optional details.
If ANSWERS already resolve an ambiguity, do not ask about it again. A state-wide or country-wide scope answer
('all of Texas') fully resolves the location: never ask for a city after that. Ask at most 3 short, concrete questions,
each answerable in a few words. If you would proceed anyway, list your assumptions."""

REFINE_SYSTEM = """Update the hiring request using the user's ANSWERS (format: question => answer).
Return the most specific role and location. If an answer is vague, empty or says 'any/don't know', choose the most
common sensible interpretation and record it in assumptions. Never invent details the user did not give.
Scope answers such as 'all of Texas', 'whole/entire state', 'anywhere in X' or 'nationwide' are NOT vague: keep the
location at exactly that scope (e.g. 'Texas'). Never narrow a location to a city the user did not name. Only make an
assumption when an answer is truly empty or says 'idk', 'any' or 'not sure'."""

PLAN_SYSTEM = """You plan a job-postings search. Produce: 1-5 realistic job title variants employers use (most
specific first, include the requested title), a location string for the API (city or state; empty string for whole
country), the lowercase ISO-2 country code (e.g. in, us, gb, au, ca, de, sg), max_days_old (default 30),
target_postings (100-300). Keep it simple; do not invent niche titles.
Variants must be genuinely DIFFERENT titles for the same job (e.g. 'BI Analyst' for 'Data Analyst'). Never add a
variant that merely contains the main title plus extra words ('Senior Data Analyst'): the API matches all words, so it
returns a subset of the same postings."""

FETCH_SYSTEM = """You collect job postings by calling the search_jobs tool. Read PLAN_JSON. Make one search_jobs call
per title variant, using the plan's where, country_code and max_days_old, and max_results = target_postings.
Do not repeat any query listed in ALREADY_RUN. If every variant was already run, make no calls. Make all calls in
one turn. Do not write analysis."""

BROADEN_SYSTEM = """Too few relevant postings were found. Propose a sensible broadening: up to 3 additional real
different job titles that are NOT just the existing title plus extra words (RETRY_NUMBER 1) and a strictly broader location (city -> state/region; state -> empty string meaning
country-wide). Never change the role into a different profession."""

BATCH_SYSTEM = """For each job posting below (format: [id] title. description), list the hard skills, tools,
technologies, methods and certifications that the text EXPLICITLY names. Rules: only items present in the text; no
inference; no soft skills ("communication", "team player"); no job titles; no generic field names or job functions
('data analytics', 'data science', 'analytics', 'reporting', 'automation' used loosely): list specific tools,
languages, techniques or certifications instead; use the spelling used in the text; at most
15 per posting; return one entry per posting using the id exactly as given, with an empty list if none."""

BRIEF_SYSTEM = """You write the prose of a talent-market brief for a recruitment-marketing client. You are given
computed FACTS and an OUTLOOK_RATING that were derived from real postings. Rules:
1. Use ONLY numbers that appear in FACTS, copied exactly. Never compute, estimate or round new numbers.
   Write money exactly as FACTS formats it (e.g. ₹12.8 lakh or $85,000), never as raw digits like 1280000.0.
   Skill shares are lower bounds (the API returns short ad snippets); say 'at least' when quoting them.
2. summary: 2-3 sentences on this role and location.
3. suggested_title: choose exactly one string from ALLOWED_TITLES_JSON.
4. recommendation_notes: 1-2 sentences on how to word the ad and position pay. If pay data is thin, say so.
5. outlook_reason: ONE sentence justifying OUTLOOK_RATING using OUTLOOK_SIGNALS; do not change the rating.
6. The API-reported total (live postings for the main title) and the number of relevant postings analysed are different counts from different searches. Never say one represents or equals the other.
7. Do not quote skill percentages in recommendation_notes or say "at least X% of ads mention" a skill. Just name the skills to lead with.
8. Seniority and other client preferences were NOT used to filter postings. Never describe the postings as mid-level,"""
