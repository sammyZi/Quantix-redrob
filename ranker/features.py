"""
Feature extraction: turn a raw candidate dict into interpretable signals.

Every function here produces facts we can both score on and cite in the reasoning
column, so the ranking stays explainable end-to-end.
"""

from datetime import date
from typing import Dict, Any, List

from . import config as C


def _parse_date(s):
    if not s or not isinstance(s, str):
        return None
    try:
        y, m, d = s.split("-")
        return date(int(y), int(m), int(d))
    except (ValueError, AttributeError):
        return None


def profile_text(candidate: Dict[str, Any]) -> str:
    """Concatenate the candidate's free text for TF-IDF similarity."""
    p = candidate.get("profile", {})
    parts: List[str] = [
        p.get("headline", ""),
        p.get("summary", ""),
        p.get("current_title", ""),
        p.get("current_industry", ""),
    ]
    for job in candidate.get("career_history", []) or []:
        parts.append(job.get("title", ""))
        parts.append(job.get("description", ""))
        parts.append(job.get("industry", ""))
    for sk in candidate.get("skills", []) or []:
        parts.append(sk.get("name", ""))
    return " ".join(x for x in parts if x).lower()


def weighted_text(candidate: Dict[str, Any]) -> str:
    """
    Field-weighted text for BM25: repeat high-signal fields so their term
    frequency (and thus BM25 contribution) is higher. Real shipped work in recent
    career descriptions counts more than a long, cheap skills list.
    """
    p = candidate.get("profile", {})
    parts: List[str] = []
    # Headline + current title carry the strongest role signal.
    parts += [p.get("headline", "")] * 3
    parts += [(p.get("current_title", "") + " ")] * 3
    parts += [p.get("summary", "")]
    parts.append(p.get("current_industry", ""))

    history = candidate.get("career_history", []) or []
    for job in history:
        title = job.get("title", "")
        desc = job.get("description", "")
        # Current / most-recent role descriptions weighted higher.
        reps = 2 if job.get("is_current") else 1
        parts += [title] * (reps + 1)
        parts += [desc] * reps
    # Skills listed once only (cheap to claim -> low weight).
    for sk in candidate.get("skills", []) or []:
        parts.append(sk.get("name", ""))
    return " ".join(x for x in parts if x).lower()


def _count_hits(text: str, tokens: List[str]) -> List[str]:
    return [t for t in tokens if t in text]


def extract(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Return a dict of structured features used by the scorer + reasoner."""
    p = candidate.get("profile", {})
    history = candidate.get("career_history", []) or []
    skills = candidate.get("skills", []) or []
    signals = candidate.get("redrob_signals", {}) or {}

    title = (p.get("current_title") or "").lower()
    text = profile_text(candidate)

    # --- Title / role classification ---
    if any(t in title for t in C.STRONG_ENGINEER_TITLES):
        title_class = "strong"
    elif any(t in title for t in C.ADJACENT_ENGINEER_TITLES):
        title_class = "adjacent"
    elif any(t in title for t in C.NON_FIT_TITLES):
        title_class = "non_fit"
    else:
        title_class = "unknown"

    # --- Production AI evidence (career descriptions carry more weight than skills) ---
    history_text = " ".join(
        (j.get("description", "") + " " + j.get("title", "")) for j in history
    ).lower()

    core_hits = _count_hits(text, C.CORE_AI_CONCEPTS)
    vector_hits = _count_hits(text, C.VECTOR_INFRA)
    eval_hits = _count_hits(text, C.EVAL_CONCEPTS)
    foundation_hits = _count_hits(text, C.ML_FOUNDATION)
    nice_hits = _count_hits(text, C.NICE_TO_HAVE)
    python_hit = any(t in text for t in C.PYTHON_TOKENS)

    # Evidence that core work appears in *career history* (real shipping), not only skills.
    core_in_history = _count_hits(history_text, C.CORE_AI_CONCEPTS + C.VECTOR_INFRA)

    # --- Skill trust: a keyword stuffer lists many skills with no endorsements / 0 duration ---
    n_skills = len(skills)
    endorsed = sum(1 for s in skills if (s.get("endorsements") or 0) >= 3)
    zero_dur = sum(1 for s in skills if (s.get("duration_months") or 0) == 0)
    skill_trust = (endorsed / n_skills) if n_skills else 0.0

    # --- Assessment credibility (signal #9: skill_assessment_scores) ---
    # The signals doc states these should be incorporated as a modifier on skill
    # matching. We use the mean completed assessment score (0..100) as a soft
    # credibility factor: a real engineer's claimed skills are backed by scores;
    # a stuffer's are not. None when the candidate has no assessments (neutral).
    assess = signals.get("skill_assessment_scores") or {}
    if isinstance(assess, dict) and assess:
        vals = [v for v in assess.values() if isinstance(v, (int, float))]
        assessment_norm = (sum(vals) / len(vals) / 100.0) if vals else None
    else:
        assessment_norm = None

    # --- Company type: product vs consulting/services ---
    companies = [(j.get("company") or "").lower() for j in history]
    consulting_jobs = sum(
        1 for c in companies if any(f in c for f in C.CONSULTING_FIRMS)
    )
    all_consulting = bool(companies) and consulting_jobs == len(companies)

    # --- Negative-signal detection ---
    research_hits = _count_hits(text, C.RESEARCH_TOKENS)
    non_nlp_hits = _count_hits(text, C.NON_NLP_DOMAIN)
    wrapper_hits = _count_hits(text, C.WRAPPER_TOKENS)
    has_nlp = ("nlp" in text or "natural language" in text or "retrieval" in text
               or "language model" in text or "llm" in text)

    # Title chasing: many short stints (<18 months) among completed roles.
    short_stints = sum(
        1 for j in history
        if not j.get("is_current") and 0 < (j.get("duration_months") or 0) < 18
    )

    # --- Location ---
    loc = (p.get("location") or "").lower()
    country = (p.get("country") or "").lower()
    willing_relocate = bool(signals.get("willing_to_relocate"))
    if any(x in loc for x in C.PREFERRED_LOCATIONS):
        loc_class = "preferred"
    elif any(x in loc for x in C.WELCOME_LOCATIONS):
        loc_class = "welcome"
    elif C.TARGET_COUNTRY in country:
        loc_class = "india_other"
    else:
        loc_class = "outside_india"

    # --- Education tier ---
    tiers = [(e.get("tier") or "unknown") for e in candidate.get("education", []) or []]
    best_tier = "unknown"
    for t in ("tier_1", "tier_2", "tier_3", "tier_4"):
        if t in tiers:
            best_tier = t
            break

    return {
        "title": p.get("current_title") or "",
        "title_class": title_class,
        "yoe": float(p.get("years_of_experience") or 0),
        "core_hits": core_hits,
        "vector_hits": vector_hits,
        "eval_hits": eval_hits,
        "foundation_hits": foundation_hits,
        "nice_hits": nice_hits,
        "core_in_history": core_in_history,
        "python_hit": python_hit,
        "n_skills": n_skills,
        "skill_trust": skill_trust,
        "assessment_norm": assessment_norm,
        "zero_dur_skills": zero_dur,
        "consulting_jobs": consulting_jobs,
        "all_consulting": all_consulting,
        "research_hits": research_hits,
        "non_nlp_hits": non_nlp_hits,
        "wrapper_hits": wrapper_hits,
        "has_nlp": has_nlp,
        "short_stints": short_stints,
        "loc": p.get("location") or "",
        "loc_class": loc_class,
        "willing_relocate": willing_relocate,
        "best_tier": best_tier,
        "text": text,
        "bm25_text": weighted_text(candidate),
    }
