"""
Behavioral modifier.

JD: "a perfect-on-paper candidate who hasn't logged in for 6 months and has a 5%
recruiter response rate is, for hiring purposes, not actually available. Down-weight
them appropriately."

We compute a multiplier in [BEHAVIORAL_FLOOR, BEHAVIORAL_CEIL] applied on top of
the base-fit score. It rewards genuinely *reachable, available* candidates and
penalizes ghosts. It is a modifier, never the primary signal.
"""

from datetime import date
from typing import Dict, Any, Tuple, List

from . import config as C


def _parse_date(s):
    if not s or not isinstance(s, str):
        return None
    try:
        y, m, d = s.split("-")
        return date(int(y), int(m), int(d))
    except (ValueError, AttributeError):
        return None


def compute(signals: Dict[str, Any]) -> Tuple[float, List[str]]:
    """Return (multiplier, notes) where notes feed the reasoning column."""
    notes: List[str] = []
    # Sub-scores each in 0..1; combined into a weighted availability score.
    parts = {}

    # Recruiter responsiveness — the strongest availability signal.
    rr = signals.get("recruiter_response_rate")
    if rr is not None:
        parts["response"] = max(0.0, min(1.0, rr))
        if rr < 0.15:
            notes.append(f"low recruiter response rate ({rr:.0%})")

    # Recency of last activity.
    last = _parse_date(signals.get("last_active_date"))
    if last:
        days = (C.REFERENCE_DATE - last).days
        if days <= C.INACTIVE_DAYS_SOFT:
            parts["recency"] = 1.0
        elif days >= C.INACTIVE_DAYS_HARD:
            parts["recency"] = 0.0
            notes.append(f"inactive ~{days} days")
        else:
            span = C.INACTIVE_DAYS_HARD - C.INACTIVE_DAYS_SOFT
            parts["recency"] = max(0.0, 1.0 - (days - C.INACTIVE_DAYS_SOFT) / span)
            if days > 120:
                notes.append(f"inactive ~{days} days")

    # Open to work.
    if "open_to_work_flag" in signals:
        parts["open"] = 1.0 if signals.get("open_to_work_flag") else 0.3
        if not signals.get("open_to_work_flag"):
            notes.append("not marked open-to-work")

    # Interview reliability.
    icr = signals.get("interview_completion_rate")
    if icr is not None:
        parts["interview"] = max(0.0, min(1.0, icr))

    # Response speed (signal #8) — complements response rate. <=24h is excellent,
    # a week (168h) or worse trends to zero. Faster == more reachable.
    rt = signals.get("avg_response_time_hours")
    if rt is not None:
        parts["resptime"] = max(0.0, min(1.0, 1.0 - rt / 168.0))
        if rt > 120:
            notes.append(f"slow to respond (~{rt:.0f}h)")

    # GitHub activity (signal #16) — JD values production/open-source engineers.
    # -1 means no GitHub linked => treat as missing (neutral), do not penalize.
    gh = signals.get("github_activity_score")
    if gh is not None and gh >= 0:
        parts["github"] = max(0.0, min(1.0, gh / 70.0))

    # Profile completeness.
    pcs = signals.get("profile_completeness_score")
    if pcs is not None:
        parts["complete"] = max(0.0, min(1.0, pcs / 100.0))

    # Verification / trust.
    trust = 0.0
    for k in ("verified_email", "verified_phone", "linkedin_connected"):
        if signals.get(k):
            trust += 1
    parts["trust"] = trust / 3.0

    # Recruiter pull (are recruiters already saving/searching them?).
    saved = signals.get("saved_by_recruiters_30d", 0) or 0
    parts["pull"] = min(1.0, saved / 10.0)

    # Weighted availability score.
    weights = {
        "response": 0.26, "recency": 0.18, "open": 0.13, "interview": 0.10,
        "resptime": 0.07, "github": 0.06, "complete": 0.06, "trust": 0.07,
        "pull": 0.04,
    }
    num = sum(weights[k] * v for k, v in parts.items() if k in weights)
    den = sum(weights[k] for k in parts if k in weights)
    availability = (num / den) if den else 0.6  # neutral if no signals

    # Map availability 0..1 into [FLOOR, CEIL].
    multiplier = C.BEHAVIORAL_FLOOR + availability * (C.BEHAVIORAL_CEIL - C.BEHAVIORAL_FLOOR)

    # Notice period nudge (JD prefers sub-30-day; can buy out up to 30).
    npd = signals.get("notice_period_days")
    if npd is not None and npd > 90:
        multiplier *= 0.97
        notes.append(f"{npd}-day notice period")

    return multiplier, notes
