"""
End-to-end smoke test + submission-rule checks.

Builds a small synthetic pool (>=120 candidates incl. a planted honeypot and a
keyword-stuffer), runs the ranker for top-100, and asserts the output obeys the
submission spec: 100 unique ranks 1..100, unique ids, non-increasing score,
candidate_id-ascending tie-break, and that the honeypot is not in the top 10.

Run:  python -m pytest tests/test_smoke.py   (or)  python tests/test_smoke.py
"""

import csv
import os
import sys
import json
import tempfile
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ranker.pipeline import rank  # noqa: E402


def _base_candidate(i, title, summary, skills, signals_overrides=None, history=None):
    sig = {
        "profile_completeness_score": 90, "signup_date": "2025-06-01",
        "last_active_date": "2026-05-20", "open_to_work_flag": True,
        "profile_views_received_30d": 10, "applications_submitted_30d": 1,
        "recruiter_response_rate": 0.7, "avg_response_time_hours": 10.0,
        "skill_assessment_scores": {}, "connection_count": 200,
        "endorsements_received": 50, "notice_period_days": 30,
        "expected_salary_range_inr_lpa": {"min": 20, "max": 40},
        "preferred_work_mode": "hybrid", "willing_to_relocate": True,
        "github_activity_score": 50, "search_appearance_30d": 50,
        "saved_by_recruiters_30d": 3, "interview_completion_rate": 0.9,
        "offer_acceptance_rate": 0.5, "verified_email": True,
        "verified_phone": True, "linkedin_connected": True,
    }
    if signals_overrides:
        sig.update(signals_overrides)
    return {
        "candidate_id": f"CAND_{i:07d}",
        "profile": {
            "anonymized_name": f"Person {i}", "headline": title,
            "summary": summary, "location": "Pune", "country": "India",
            "years_of_experience": 7.0, "current_title": title,
            "current_company": "ProductCo", "current_company_size": "201-500",
            "current_industry": "Software",
        },
        "career_history": history or [{
            "company": "ProductCo", "title": title, "start_date": "2019-01-01",
            "end_date": None, "duration_months": 60, "is_current": True,
            "industry": "Software", "company_size": "201-500",
            "description": summary,
        }],
        "education": [{"institution": "IIT", "degree": "B.Tech",
                       "field_of_study": "CS", "start_year": 2012,
                       "end_year": 2016, "grade": "8.5", "tier": "tier_1"}],
        "skills": skills, "certifications": [], "languages": [],
        "redrob_signals": sig,
    }


def build_pool():
    random.seed(0)
    pool = []
    # 1 strong ideal AI engineer
    pool.append(_base_candidate(
        1, "Senior AI Engineer",
        "Built embeddings-based retrieval and ranking systems, semantic search "
        "with FAISS and Pinecone, evaluated with NDCG and A/B tests at a product company.",
        [{"name": "Embeddings", "proficiency": "expert", "endorsements": 40, "duration_months": 48},
         {"name": "FAISS", "proficiency": "advanced", "endorsements": 20, "duration_months": 36}],
    ))
    # 2 keyword stuffer: Marketing Manager with AI skills, no endorsements
    pool.append(_base_candidate(
        2, "Marketing Manager",
        "Managed campaigns and brand strategy.",
        [{"name": s, "proficiency": "expert", "endorsements": 0, "duration_months": 6}
         for s in ["Embeddings", "RAG", "Pinecone", "NDCG", "LoRA", "FAISS", "Ranking",
                   "Retrieval", "Vector Search", "NLP", "Transformers", "BERT"]],
    ))
    # 3 honeypot: 8 yrs claimed in a role that started 2 years ago
    pool.append(_base_candidate(
        3, "Machine Learning Engineer",
        "Worked on retrieval and ranking.",
        [{"name": "Retrieval", "proficiency": "expert", "endorsements": 10, "duration_months": 30}],
        history=[{"company": "X", "title": "ML Engineer", "start_date": "2024-06-01",
                  "end_date": None, "duration_months": 96, "is_current": True,
                  "industry": "Software", "company_size": "51-200",
                  "description": "retrieval ranking"}],
    ))
    # Fill with mediocre adjacent/non-fit candidates
    fillers = ["Accountant", "Civil Engineer", "Sales Executive", "Backend Engineer",
               "Frontend Engineer", "HR Manager", "Graphic Designer", "Data Engineer"]
    for i in range(4, 130):
        t = fillers[i % len(fillers)]
        pool.append(_base_candidate(
            i, t, f"{t} doing general work.",
            [{"name": "Excel", "proficiency": "intermediate", "endorsements": 2,
              "duration_months": 12}],
        ))
    return pool


def test_smoke():
    pool = build_pool()
    with tempfile.TemporaryDirectory() as tmp:
        ip = os.path.join(tmp, "in.jsonl")
        op = os.path.join(tmp, "out.csv")
        with open(ip, "w", encoding="utf-8") as f:
            for c in pool:
                f.write(json.dumps(c) + "\n")

        rank(ip, op, top_n=100, verbose=False)

        with open(op, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    assert len(rows) == 100, f"expected 100 rows, got {len(rows)}"
    ranks = [int(r["rank"]) for r in rows]
    assert sorted(ranks) == list(range(1, 101)), "ranks must be 1..100 unique"
    ids = [r["candidate_id"] for r in rows]
    assert len(set(ids)) == 100, "candidate_ids must be unique"
    scores = [float(r["score"]) for r in rows]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)), \
        "scores must be non-increasing"
    # tie-break: equal scores -> candidate_id ascending
    for i in range(len(rows) - 1):
        if scores[i] == scores[i + 1]:
            assert ids[i] < ids[i + 1], "tie-break must be candidate_id ascending"

    top10 = ids[:10]
    assert "CAND_0000001" in top10, "the ideal AI engineer should be near the top"
    assert "CAND_0000003" not in top10, "honeypot must not be in top 10"
    assert "CAND_0000002" not in top10, "keyword-stuffer must not be in top 10"
    print("smoke test passed: ideal #1, honeypot & stuffer excluded from top 10")


if __name__ == "__main__":
    test_smoke()
