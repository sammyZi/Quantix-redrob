"""
End-to-end ranking pipeline.

Flow:
  1. Stream-load candidates.
  2. Extract structured features + honeypot flags + behavioral modifiers.
  3. Compute TF-IDF semantic similarity to the JD (batched, vectorized).
  4. Combine into a final score; apply penalties, behavioral modifier, honeypot.
  5. Sort and emit the top-100 CSV (validator-compliant).

Designed to run within the spec's budget (<=5 min, <=16 GB, CPU only, no network).
"""

import csv
import time
from typing import List, Dict, Any

import numpy as np

from . import features as F
from . import scoring as S
from . import behavioral as B
from . import honeypot as H
from . import reasoning as R
from .loader import iter_candidates
from .semantic import compute_similarities


def rank(candidates_path: str, out_path: str, top_n: int = 100,
         verbose: bool = True) -> List[Dict[str, Any]]:
    t0 = time.time()

    ids: List[str] = []
    feats: List[Dict[str, Any]] = []
    texts: List[str] = []
    base_comps: List[Dict[str, float]] = []
    penalties: List[float] = []
    behav_mults: List[float] = []
    behav_notes_all: List[List[str]] = []
    honeypot_flags: List[bool] = []
    honeypot_reasons_all: List[List[str]] = []

    n = 0
    for cand in iter_candidates(candidates_path):
        cid = cand.get("candidate_id")
        if not cid:
            continue
        f = F.extract(cand)
        is_hp, hp_reasons = H.detect(cand)
        mult, bnotes = B.compute(cand.get("redrob_signals", {}) or {})

        ids.append(cid)
        feats.append(f)
        texts.append(f["bm25_text"])
        base_comps.append(S.base_composite(f))
        penalties.append(S.penalty_fraction(f))
        behav_mults.append(mult)
        behav_notes_all.append(bnotes)
        honeypot_flags.append(is_hp)
        honeypot_reasons_all.append(hp_reasons)

        n += 1
        if verbose and n % 20000 == 0:
            print(f"  loaded {n} candidates ({time.time()-t0:.1f}s)")

    if verbose:
        print(f"Loaded {n} candidates in {time.time()-t0:.1f}s; computing BM25 dual-query...")

    sims = compute_similarities(texts)
    if verbose:
        print(f"BM25 done ({time.time()-t0:.1f}s); scoring...")

    # --- Final score per candidate ---
    final_scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        base = S.combine(base_comps[i], float(sims[i]) if i < len(sims) else 0.0)
        base *= (1.0 - penalties[i])
        score = base * behav_mults[i]
        if honeypot_flags[i]:
            from .config import HONEYPOT_MULTIPLIER
            score *= HONEYPOT_MULTIPLIER
        final_scores[i] = score

    # Normalize scores into a clean 0..1 band for output readability.
    lo, hi = float(final_scores.min()), float(final_scores.max())
    if hi - lo > 1e-12:
        norm = (final_scores - lo) / (hi - lo)
    else:
        norm = final_scores
    # Rescale to a pleasant range and round to 6 dp.
    norm = (0.05 + 0.94 * norm)
    rounded = np.round(norm, 6)

    # --- Select top-N. Sort by (rounded score desc, candidate_id asc) so the
    #     output satisfies BOTH validator constraints: non-increasing score and
    #     candidate_id-ascending tie-break. ---
    order = sorted(range(n), key=lambda i: (-rounded[i], ids[i]))
    top = order[:top_n]

    rows = []
    for rank_pos, i in enumerate(top, start=1):
        rows.append({
            "candidate_id": ids[i],
            "rank": rank_pos,
            "score": f"{rounded[i]:.6f}",
            "reasoning": R.build(
                {"candidate_id": ids[i]}, feats[i],
                behav_notes_all[i], honeypot_reasons_all[i], honeypot_flags[i]
            ),
        })

    _write_csv(out_path, rows)
    if verbose:
        hp_in_top = sum(1 for i in top if honeypot_flags[i])
        print(f"Wrote {len(rows)} rows to {out_path} ({time.time()-t0:.1f}s)")
        print(f"Honeypots in top-{top_n}: {hp_in_top} "
              f"({100.0*hp_in_top/max(top_n,1):.1f}%)")
    return rows


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["candidate_id", "rank", "score", "reasoning"]
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
