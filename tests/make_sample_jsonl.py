"""Convert the bundle's sample_candidates.json (a JSON array) into JSONL for the
sandbox/smoke test. Run from the solution/ directory."""
import json, os, sys

here = os.path.dirname(os.path.abspath(__file__))
solution_dir = os.path.dirname(here)
bundle = os.path.dirname(solution_dir)
# The bundle sample may sit next to the solution folder or inside a docs/ subdir.
candidates_src = None
for cand in (
    os.path.join(bundle, "sample_candidates.json"),
    os.path.join(bundle, "docs", "sample_candidates.json"),
):
    if os.path.exists(cand):
        candidates_src = cand
        break
out = os.path.join(solution_dir, "sample_candidates.jsonl")

if not candidates_src:
    print("Could not find sample_candidates.json next to the solution folder.",
          file=sys.stderr)
    sys.exit(1)

with open(candidates_src, "r", encoding="utf-8") as f:
    data = json.load(f)

with open(out, "w", encoding="utf-8") as f:
    for c in data:
        f.write(json.dumps(c) + "\n")

print(f"Wrote {len(data)} candidates to {out}")
