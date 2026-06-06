"""
Reasoning generation.

Stage-4 manual review checks that each reasoning string:
  - references specific facts from the profile,
  - connects to specific JD requirements,
  - acknowledges honest concerns/gaps,
  - never hallucinates skills/employers not in the profile,
  - varies across candidates,
  - matches the rank's tone.

We build the string ONLY from facts we actually extracted, so there is no
hallucination by construction. Phrasing varies by which facts are present and by
the candidate's tier, so rows are not templated.
"""

from typing import Dict, Any, List


def _fmt_list(items: List[str], n: int = 3) -> str:
    items = [i for i in items if i]
    uniq = []
    for i in items:
        if i not in uniq:
            uniq.append(i)
    return ", ".join(uniq[:n])


def build(candidate: Dict[str, Any], f: Dict[str, Any],
          behav_notes: List[str], honeypot_reasons: List[str],
          is_honeypot: bool) -> str:
    title = f["title"] or "Unlisted role"
    yoe = f["yoe"]
    parts: List[str] = []

    if is_honeypot:
        why = honeypot_reasons[0] if honeypot_reasons else "internal profile contradiction"
        return (f"{title}, {yoe:.1f} yrs — flagged as likely honeypot: {why}. "
                f"Forced to the bottom as not a genuine profile.")

    # --- Positive, fact-grounded opener tuned to title class ---
    tc = f["title_class"]
    if tc == "strong":
        parts.append(f"{title} with {yoe:.1f} yrs")
    elif tc == "adjacent":
        parts.append(f"{title} ({yoe:.1f} yrs) with transferable engineering background")
    elif tc == "non_fit":
        parts.append(f"{title} ({yoe:.1f} yrs) — role is off-target for an AI Engineer position")
    else:
        parts.append(f"{title} with {yoe:.1f} yrs")

    # Core AI / retrieval evidence (the JD's "absolutely need").
    core = _fmt_list(f["core_hits"] + f["vector_hits"], 4)
    if core:
        where = "in shipped work" if f["core_in_history"] else "listed"
        parts.append(f"retrieval/ranking signals {where}: {core}")
    elif tc in ("strong", "adjacent"):
        parts.append("limited explicit retrieval/ranking evidence")

    # Evaluation literacy.
    if f["eval_hits"]:
        parts.append(f"evaluation literacy ({_fmt_list(f['eval_hits'], 3)})")

    # Company type.
    if f["all_consulting"]:
        parts.append("entire career at services/consulting firms (JD concern)")
    elif f["consulting_jobs"] > 0:
        parts.append("mixed product + services background")

    # Location.
    if f["loc_class"] == "preferred":
        parts.append(f"based in {f['loc']} (preferred)")
    elif f["loc_class"] == "welcome":
        parts.append(f"based in {f['loc']}")
    elif f["loc_class"] == "outside_india":
        parts.append(f"based in {f['loc']}" +
                     (", open to relocate" if f["willing_relocate"] else ", outside India"))

    # Honest concerns from negative signals.
    concerns: List[str] = []
    if len(set(f["non_nlp_hits"])) >= 3 and not f["has_nlp"]:
        concerns.append("CV/speech-heavy, thin on NLP/IR")
    if f["short_stints"] >= 3:
        concerns.append("frequent short stints")
    if f["n_skills"] >= 12 and f["skill_trust"] < 0.2:
        concerns.append("long but largely un-endorsed skill list")
    if f["wrapper_hits"] and len(set(f["foundation_hits"])) <= 1:
        concerns.append("LLM-wrapper exposure over fundamentals")

    # Behavioral concerns.
    concerns.extend(behav_notes)

    sentence = "; ".join(parts) + "."
    if concerns:
        sentence += " Concerns: " + "; ".join(concerns[:3]) + "."
    return sentence
