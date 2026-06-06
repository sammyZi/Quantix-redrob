#!/usr/bin/env python3
"""
Redrob Hackathon — Intelligent Candidate Discovery & Ranking
Entry point.

Reproduce the submission:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Constraints honored: CPU-only, no network, <=16 GB RAM, <=5 min wall-clock for
the 100K pool. See README.md for the full methodology.
"""

import argparse
import sys
import time

from ranker.pipeline import rank


def main():
    ap = argparse.ArgumentParser(description="Rank candidates for the Redrob JD.")
    ap.add_argument("--candidates", required=True,
                    help="Path to candidates.jsonl or candidates.jsonl.gz")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--top", type=int, default=100, help="How many to rank (default 100)")
    ap.add_argument("--quiet", action="store_true", help="Suppress progress logs")
    args = ap.parse_args()

    t0 = time.time()
    rank(args.candidates, args.out, top_n=args.top, verbose=not args.quiet)
    if not args.quiet:
        print(f"Total wall-clock: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    sys.exit(main())
