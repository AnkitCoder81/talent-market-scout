import pytest

from scout import stats


def test_salary_period_inference():
    assert stats.normalise_salary(1_200_000, 1_800_000, "INR")["period"] == "annual"
    assert stats.normalise_salary(80_000, 100_000, "INR") == {"status": "disclosed", "annual": 1_080_000.0, "period": "monthly"}
    h = stats.normalise_salary(45, 55, "USD")
    assert h["period"] == "hourly" and h["annual"] == 104_000


def test_salary_statuses():
    assert stats.normalise_salary(None, None, "USD")["status"] == "missing"
    assert stats.normalise_salary(1e6, 2e6, "USD", predicted=True)["status"] == "predicted"
    assert stats.normalise_salary(5, 6, "USD")["status"] == "inconsistent"
    assert stats.normalise_salary(90_000, None, "USD")["annual"] == 90_000   # single bound is fine


def test_percentile():
    assert stats.percentile([1, 2, 3, 4], 0.5) == 2.5
    assert stats.percentile([10], 0.9) == 10
    with pytest.raises(ValueError):
        stats.percentile([], 0.5)


def test_skill_variants_merge():
    assert stats.canonical_skill("Postgres") == stats.canonical_skill("PostgreSQL") == "PostgreSQL"
    assert stats.canonical_skill("power-bi") == "Power BI"
    assert stats.canonical_skill("k8s") == "Kubernetes"


def test_skills_counted_once_and_grounded():
    kept, dropped = stats.ground_skills(["Postgres", "PostgreSQL", "Kubernetes", "Python"], "We use PostgreSQL and Python daily.")
    assert kept == ["PostgreSQL", "Python"] and dropped == 1   # merged once; Kubernetes is not in the text


def test_short_skill_names_need_exact_case():
    assert stats.skill_in_text("R", "Experience with R and SQL")
    assert not stats.skill_in_text("R", "we are a great team")


def test_relevance():
    assert stats.title_is_relevant("Senior Data Analyst II", ["Data Analyst"])
    assert not stats.title_is_relevant("Data Engineer", ["Data Analyst"])


def test_confidence_thresholds():
    assert stats.confidence_for_count(50)[0] == "High"
    assert stats.confidence_for_count(15)[0] == "Medium"
    assert stats.confidence_for_count(14)[0] == "Low"
    assert stats.confidence_for_salary(30, 0.3)[0] == "High"
    assert stats.confidence_for_salary(30, 0.9)[0] == "Medium"     # dispersion downgrade
    assert stats.confidence_for_salary(3, 0.1)[0] == "Low"


def test_number_check_catches_invented_numbers():
    facts = "relevant postings 120; median ₹13.7 lakh"
    assert stats.unsupported_numbers("120 postings, median ₹13.7 lakh, top 3 skills", facts) == []
    assert stats.unsupported_numbers("about 150 postings", facts) == ["150"]


def test_metrics_end_to_end_small():
    ps = [{"id": str(i), "company": f"C{i % 2}", "title": "Data Analyst", "age_days": 3.0 * i, "salary_status": "disclosed",
           "annual_salary": 1_000_000 + i * 100_000, "salary_period": "annual", "description": "", "location": ""} for i in range(4)]
    sk = {"0": ["SQL", "Python"], "1": ["SQL"], "2": ["SQL"], "3": []}
    m = stats.compute_metrics(ps, sk, currency="INR", n_fetched=4, n_relevant=4)
    assert m["salary"]["median"] == 1_150_000 and m["salary"]["disclosure_rate"] == 1.0
    assert m["skills"]["top"][0] == {"skill": "SQL", "postings": 3, "share": 0.75}
    assert m["employers"]["unique"] == 2


def test_analytics_variants_merge():
    assert stats.canonical_skill("Analytics") == stats.canonical_skill("data analysis") == "Data Analytics"


def test_median_text_length_reported():
    ps = [{"id": "1", "company": "A", "title": "t", "age_days": 1.0, "salary_status": "missing", "description": "x" * 400, "location": ""}]
    assert stats.compute_metrics(ps, {"1": ["SQL"]}, currency="INR", n_fetched=1, n_relevant=1)["skills"]["median_text_chars"] == 400


def test_outlook_volume_uses_api_total_not_just_capped_sample():
    m = {"n_relevant": 47, "employers": {"unique": 30}, "recency": {"share_14d": 0.6}, "skills": {"median_skills_per_posting": 3}}
    assert stats.outlook(m)[0] == "Competitive"                      # 2 signals from the sample alone
    m["market_total"] = {"total": 1254}
    rating, signals, _ = stats.outlook(m)
    assert rating == "Hard to fill" and any("1,254" in s for s in signals)
