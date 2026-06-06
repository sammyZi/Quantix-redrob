"""
Component scoring: convert extracted features into the JD-fit composite.

Each component returns 0..1. The composite is a weighted sum (config.WEIGHTS),
then negative penalties are applied multiplicatively, then the behavioral modifier
and honeypot multiplier are applied in the pipeline.
"""

from typing import Dict, Any
from . import config as C


def title_role_fit(f: Dict[str, Any]) -> float:
    base = {"strong": 1.0, "adjacent": 0.62, "unknown": 0.4, "non_fit": 0.06}[
        f["title_class"]
    ]
    # A non-fit title that is stuffed with AI skills should NOT be rescued by them.
    # Keep it low; that's the whole point of the trap.
    return base


def production_ai_fit(f: Dict[str, Any]) -> float:
    score = 0.0
    # Core retrieval/ranking concepts — highest value, especially in career history.
    score += min(0.45, 0.15 * len(set(f["core_hits"])))
    score += min(0.20, 0.10 * len(set(f["core_in_history"])))  # appears in real work
    # Vector / search infrastructure.
    score += min(0.18, 0.06 * len(set(f["vector_hits"])))
    # Evaluation literacy (NDCG/MAP/A-B) — explicitly required.
    score += min(0.12, 0.06 * len(set(f["eval_hits"])))
    # ML foundation + Python.
    score += min(0.10, 0.02 * len(set(f["foundation_hits"])))
    if f["python_hit"]:
        score += 0.05
    # Nice-to-haves (LoRA/PEFT/LTR).
    score += min(0.06, 0.02 * len(set(f["nice_hits"])))

    # Trust gate: scale by skill credibility so keyword-stuffed lists don't win.
    # A list of many skills with no endorsements and zero duration is discounted.
    trust = 0.55 + 0.45 * f["skill_trust"]

    # Assessment credibility (signal #9), as a soft modifier per the signals doc.
    # Backed-up skills nudge trust up; unvalidated claims nudge it down. Neutral
    # (1.0) when the candidate completed no assessments.
    a = f.get("assessment_norm")
    if a is not None:
        trust *= (0.85 + 0.30 * a)

    score *= trust

    return max(0.0, min(1.0, score))


def experience_fit(f: Dict[str, Any]) -> float:
    y = f["yoe"]
    if C.EXP_IDEAL_LOW <= y <= C.EXP_IDEAL_HIGH:
        return 1.0
    if C.EXP_MIN <= y < C.EXP_IDEAL_LOW:
        return 0.8 + 0.2 * (y - C.EXP_MIN) / (C.EXP_IDEAL_LOW - C.EXP_MIN)
    if C.EXP_IDEAL_HIGH < y <= C.EXP_MAX:
        return 0.8 + 0.2 * (C.EXP_MAX - y) / (C.EXP_MAX - C.EXP_IDEAL_HIGH)
    # JD: range not a hard rule. Soft falloff outside the band.
    if y < C.EXP_MIN:
        return max(0.25, 0.8 * y / C.EXP_MIN)
    # y > EXP_MAX
    return max(0.3, 0.8 - 0.04 * (y - C.EXP_MAX))


def company_type_fit(f: Dict[str, Any]) -> float:
    if f["all_consulting"]:
        return 0.15           # JD: entire career at services firms = bad fit
    if f["consulting_jobs"] > 0:
        return 0.7            # some services exposure but also product work = fine
    return 1.0                # product-company career


def location_fit(f: Dict[str, Any]) -> float:
    cls = f["loc_class"]
    if cls == "preferred":
        return 1.0
    if cls == "welcome":
        return 0.85
    if cls == "india_other":
        return 0.7 if f["willing_relocate"] else 0.5
    # outside india
    return 0.45 if f["willing_relocate"] else 0.2


def education_fit(f: Dict[str, Any]) -> float:
    return {"tier_1": 1.0, "tier_2": 0.85, "tier_3": 0.65,
            "tier_4": 0.5, "unknown": 0.6}[f["best_tier"]]


def penalty_fraction(f: Dict[str, Any]) -> float:
    """Multiplicative penalty in 0..~0.7 for JD 'do NOT want' signals."""
    pen = 0.0
    # Pure research, no production cues.
    if len(set(f["research_hits"])) >= 2 and not f["core_in_history"]:
        pen += 0.20
    # CV / speech / robotics dominant WITHOUT NLP/IR.
    if len(set(f["non_nlp_hits"])) >= 3 and not f["has_nlp"]:
        pen += 0.25
    # Framework-wrapper-only signal with little foundation.
    if f["wrapper_hits"] and len(set(f["foundation_hits"])) <= 1:
        pen += 0.12
    # Title chasing: many short stints.
    if f["short_stints"] >= 3:
        pen += 0.12
    # Heavy keyword stuffing: many skills, almost none endorsed.
    if f["n_skills"] >= 12 and f["skill_trust"] < 0.2:
        pen += 0.15
    return min(0.7, pen)


def base_composite(f: Dict[str, Any]) -> Dict[str, float]:
    comps = {
        "title_role_fit": title_role_fit(f),
        "production_ai_fit": production_ai_fit(f),
        "experience_fit": experience_fit(f),
        "company_type_fit": company_type_fit(f),
        "location_fit": location_fit(f),
        "education_fit": education_fit(f),
    }
    return comps


def combine(comps: Dict[str, float], semantic: float) -> float:
    comps = dict(comps)
    comps["semantic_fit"] = semantic
    return sum(C.WEIGHTS[k] * comps[k] for k in C.WEIGHTS)
