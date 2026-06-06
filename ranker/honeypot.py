"""
Honeypot detection.

The dataset contains ~80 candidates with *subtly impossible* profiles. The spec
gives two concrete examples:
  - "8 years of experience at a company founded 3 years ago"
  - "expert proficiency in 10 skills with 0 years used"

We detect internal contradictions in the profile. We do NOT try to special-case
known honeypots; we detect impossibility from first principles, which is exactly
what a system that "reads profiles" should do. Each detected contradiction adds to
a confidence score; a candidate above threshold is treated as a honeypot and
forced to the bottom of the ranking.

Returns (is_honeypot, reasons).
"""

from datetime import date
from typing import Dict, Any, List, Tuple

from .config import REFERENCE_DATE


def _parse_date(s):
    if not s or not isinstance(s, str):
        return None
    try:
        y, m, d = s.split("-")
        return date(int(y), int(m), int(d))
    except (ValueError, AttributeError):
        return None


def _months_between(start: date, end: date) -> float:
    return (end.year - start.year) * 12 + (end.month - start.month)


def detect(candidate: Dict[str, Any]) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    score = 0

    profile = candidate.get("profile", {})
    history = candidate.get("career_history", []) or []
    skills = candidate.get("skills", []) or []
    education = candidate.get("education", []) or []
    signals = candidate.get("redrob_signals", {})

    yoe = profile.get("years_of_experience", 0) or 0

    # --- 1. A single role's stated duration exceeds the calendar time it spans ---
    # ("8 years at a company founded 3 years ago" => duration_months >> end-start)
    total_span_months = 0.0
    earliest_start = None
    for job in history:
        start = _parse_date(job.get("start_date"))
        end = _parse_date(job.get("end_date")) or REFERENCE_DATE
        dur = job.get("duration_months", 0) or 0
        if start:
            if earliest_start is None or start < earliest_start:
                earliest_start = start
            calendar_months = _months_between(start, end)
            total_span_months += max(calendar_months, 0)
            # Allow generous tolerance (data is synthetic, rounding happens).
            if dur > calendar_months + 9 and calendar_months >= 0:
                reasons.append(
                    f"role '{job.get('title','?')}' claims {dur} months but only "
                    f"~{int(calendar_months)} months elapsed since it started"
                )
                score += 2
            # Start date in the future is impossible.
            if start > REFERENCE_DATE:
                reasons.append(f"role start_date {start} is in the future")
                score += 2

    # --- 2. years_of_experience far exceeds the candidate's earliest career start ---
    if earliest_start is not None:
        career_years = _months_between(earliest_start, REFERENCE_DATE) / 12.0
        if yoe > career_years + 2.0:
            reasons.append(
                f"claims {yoe:.1f} yrs experience but career began only "
                f"~{career_years:.1f} yrs ago"
            )
            score += 2

    # --- 3. High-proficiency skills with zero usage duration ---
    zero_dur_expert = 0
    for sk in skills:
        prof = (sk.get("proficiency") or "").lower()
        dur = sk.get("duration_months", None)
        if prof in ("expert", "advanced") and dur is not None and dur == 0:
            zero_dur_expert += 1
    if zero_dur_expert >= 3:
        reasons.append(
            f"{zero_dur_expert} skills marked expert/advanced with 0 months of use"
        )
        score += 2

    # --- 4. Education timeline contradictions ---
    for edu in education:
        sy = edu.get("start_year")
        ey = edu.get("end_year")
        if isinstance(sy, int) and isinstance(ey, int) and sy > ey:
            reasons.append(f"education start_year {sy} after end_year {ey}")
            score += 1
        if isinstance(ey, int) and ey > REFERENCE_DATE.year + 1:
            reasons.append(f"education end_year {ey} is implausibly future")
            score += 1

    # --- 5. is_current flag contradicts end_date ---
    for job in history:
        if job.get("is_current") and job.get("end_date"):
            reasons.append("role flagged current but has a non-null end_date")
            score += 1
            break

    # --- 6. Experience predates plausible working age vs first degree start ---
    if education and earliest_start is not None:
        first_edu_start = min(
            (e.get("start_year") for e in education
             if isinstance(e.get("start_year"), int)),
            default=None,
        )
        if first_edu_start and earliest_start.year < first_edu_start - 1:
            reasons.append(
                f"career started {earliest_start.year} before education began "
                f"{first_edu_start}"
            )
            score += 1

    # Threshold: any single "strong" contradiction (score>=2) OR multiple weak ones.
    is_honeypot = score >= 2
    return is_honeypot, reasons
