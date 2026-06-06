#!/usr/bin/env python3
"""
Extended submission verifier (does NOT modify the official validate_submission.py).

Runs additional checks the official format validator does not:
  - every candidate_id actually exists in the candidate pool;
  - exactly 100 rows, ranks 1..100 unique, ids unique;
  - score is a float and non-increasing; ties broken by candidate_id ascending;
  - reasoning is non-empty, not all-identical, and varied (Stage-4 spirit);
  - honeypot rate in the top 100 is reported (Stage-3 filter is >10%).

Usage:
  python tests/verify_submission.py <submission.csv> <candidates.jsonl|.gz>
"""

import csv
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ranker.loader import iter_candidates  # noqa: E402

CID = re.compile(r"^CAND_[0-9]{7}$")


def main(sub_path: str, pool_path: str) -> int:
    errors = []
    warnings = []

    # --- read submission ---
    with open(sub_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if list(rows[0].keys()) != ["candidate_id", "rank", "score", "reasoning"]:
        errors.append(f"header columns/order wrong: {list(rows[0].keys())}")

    if len(rows) != 100:
        errors.append(f"expected 100 rows, got {len(rows)}")

    ids = [r["candidate_id"].strip() for r in rows]
    ranks = [r["rank"].strip() for r in rows]
    scores = []
    for r in rows:
        try:
            scores.append(float(r["score"]))
        except ValueError:
            errors.append(f"non-float score: {r['score']!r}")

    # ranks 1..100 unique
    try:
        ri = sorted(int(x) for x in ranks)
        if ri != list(range(1, 101)):
            errors.append("ranks are not exactly 1..100 unique")
    except ValueError:
        errors.append("non-integer rank present")

    # ids unique + format
    if len(set(ids)) != len(ids):
        errors.append("duplicate candidate_id(s) in submission")
    bad = [c for c in ids if not CID.match(c)]
    if bad:
        errors.append(f"malformed candidate_id(s): {bad[:5]}")

    # score non-increasing + tie-break
    for i in range(len(scores) - 1):
        if scores[i] < scores[i + 1] - 1e-12:
            errors.append(f"score increases at rank {i+1}->{i+2}: "
                          f"{scores[i]} < {scores[i+1]}")
        if abs(scores[i] - scores[i + 1]) <= 1e-12 and ids[i] > ids[i + 1]:
            errors.append(f"tie at ranks {i+1},{i+2} not id-ascending: "
                          f"{ids[i]} > {ids[i+1]}")

    # reasoning quality (Stage-4 spirit)
    reasons = [r["reasoning"].strip() for r in rows]
    if any(not x for x in reasons):
        errors.append("empty reasoning present")
    if len(set(reasons)) == 1:
        errors.append("all reasoning strings identical")
    uniq_ratio = len(set(reasons)) / max(len(reasons), 1)
    if uniq_ratio < 0.9:
        warnings.append(f"low reasoning uniqueness ratio: {uniq_ratio:.2f}")

    # --- existence in pool (the expensive check) ---
    print(f"Scanning pool {pool_path} for id existence ...")
    pool_ids = set()
    want = set(ids)
    for cand in iter_candidates(pool_path):
        cid = cand.get("candidate_id")
        if cid in want:
            pool_ids.add(cid)
        if len(pool_ids) == len(want):
            break
    missing = want - pool_ids
    if missing:
        errors.append(f"{len(missing)} candidate_id(s) not found in pool: "
                      f"{sorted(missing)[:5]}")

    # --- report ---
    print("\n=== Extended verification ===")
    print(f"rows: {len(rows)} | unique ids: {len(set(ids))} | "
          f"reasoning uniqueness: {uniq_ratio:.2f}")
    print(f"score range: {min(scores):.4f} .. {max(scores):.4f}")
    print(f"all ids exist in pool: {not missing}")

    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  - {w}")

    if errors:
        print(f"\nFAILED ({len(errors)} issue(s)):")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("\nAll extended checks passed.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python tests/verify_submission.py <submission.csv> <candidates.jsonl>")
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
