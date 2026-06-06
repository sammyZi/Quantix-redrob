# Redrob Ranker — Intelligent Candidate Discovery & Ranking

A CPU-only, no-network, explainable ranking system that selects the top-100
candidates for the **Senior AI Engineer — Founding Team** job description from a
100,000-candidate pool.

It runs the full pool in **~45 seconds** on a laptop CPU (budget: 5 minutes),
uses **~1.5 GB RAM** (budget: 16 GB), makes **zero network calls**, and produces
a validator-compliant `submission.csv`.

---

## TL;DR — reproduce the submission

```bash
pip install -r requirements.txt
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

`candidates.jsonl` or `candidates.jsonl.gz` both work. Then validate:

```bash
python ../validate_submission.py ./submission.csv
# -> "Submission is valid."
```

---

## Why this design

The JD is explicit that the right answer is **not** "most AI keywords." A
"Marketing Manager" stuffed with AI skills is a non-fit; an engineer who shipped
a recommendation system at a product company is a fit even if they never wrote
"RAG." We therefore built a **transparent hybrid ranker** where every decision is
traceable to a JD line — which also means we can defend it in the Stage-5
interview and write honest, fact-grounded reasoning at Stage 4.

We deliberately avoid an LLM-per-candidate or heavy neural embedding pass:
- It cannot scale to a 200K production pool inside the latency budget.
- BM25 + structured features is deterministic and reproducible in the Stage-3
  sandbox with no model download.

### Why BM25 (and a dual query)?
- **BM25 over TF-IDF cosine:** BM25 normalizes for document length, so a
  keyword-stuffer who pads their profile with skill spam does not win on raw term
  overlap — the exact failure mode the spec warns about.
- **Dual (Rocchio-style) query:** every profile is scored against an *ideal* query
  (what the JD wants) and an *anti-ideal* query (what it explicitly does not want);
  the signal is `norm(positive) − 0.5·norm(negative)`. Subtracting the anti-ideal
  sharpens separation at the very top, where NDCG@10 (0.50 weight) is decided.
- **Fast by construction:** the score only depends on query terms, so the
  CountVectorizer vocabulary is restricted to those terms (a few hundred columns).
  The doc-term matrix is tiny and the whole pass is seconds for 100K docs.
- **Field weighting:** the BM25 document repeats headline / current-title / recent
  job descriptions so real shipped work outweighs a long, cheap skills list.

The neural-similarity question is answered with a **fast BM25 dual-query** signal
(ideal vs anti-ideal) that is a *minority* weight; the structured, JD-grounded
features do the heavy lifting.

## Architecture

```
candidates.jsonl
      │  (streamed, bounded memory)
      ▼
┌─────────────────────────────────────────────────────────────┐
│ Per candidate:                                                │
│  features.py    → structured signals (title class, AI/retrieval│
│                   evidence, company type, location, exp, edu)  │
│  honeypot.py    → impossible-profile detection (date/skill     │
│                   contradictions) → force to bottom            │
│  behavioral.py  → availability multiplier (response rate,      │
│                   recency, open-to-work, interview rate, ...)  │
└─────────────────────────────────────────────────────────────┘
      │
      ▼
 semantic.py  → BM25 dual-query: norm(ideal) − 0.5·norm(anti-ideal), vectorized
      │
      ▼
 scoring.py   → weighted composite + JD "do-NOT-want" penalties
      │
      ▼
 final = base × (1 − penalties) × behavioral × honeypot_mult
      │
      ▼
 reasoning.py → fact-grounded, varied, honest justification per candidate
      │
      ▼
 submission.csv  (top-100, sorted by score desc then candidate_id asc)
```

## Scoring components (each 0..1, weights in `ranker/config.py`)

| Component | Weight | JD basis |
|-----------|-------:|----------|
| `title_role_fit` | 0.26 | Is this an actual ML/SWE/data engineer? The key anti-keyword-stuffer signal. |
| `production_ai_fit` | 0.24 | Real embeddings/retrieval/ranking/vector-DB evidence, gated by skill-endorsement trust. |
| `semantic_fit` | 0.15 | BM25 dual-query (ideal vs anti-ideal) over field-weighted profile text. |
| `experience_fit` | 0.12 | 5–9 yrs band, ideal 6–8. |
| `company_type_fit` | 0.12 | Product company vs all-consulting career. |
| `location_fit` | 0.07 | Pune/Noida preferred; NCR/Mumbai/Hyderabad/Bangalore welcome; relocate. |
| `education_fit` | 0.04 | Institution tier (minor). |

**Penalties** (multiplicative, JD "explicitly do NOT want"): pure research w/o
production, CV/speech/robotics without NLP, LLM-wrapper-only, title-chasing
(many short stints), heavy un-endorsed keyword stuffing.

**Behavioral modifier** (`[0.45, 1.10]`): down-weights candidates who are inactive,
unresponsive to recruiters, not open-to-work, or unreliable in interviews — "not
actually available" per the JD.

**Honeypot handling**: profiles with internal contradictions (a role claiming more
months than have elapsed since it began; many expert skills with 0 months of use;
impossible education timelines) are detected from first principles and forced to
the bottom via a `0.02` multiplier. We do **not** special-case known honeypots.

## How we satisfy the Stage-4 reasoning checks

The reasoning string is assembled **only from facts we extracted** (no
hallucination by construction), references specific numbers (years, named skills,
notice period, inactivity days), connects to JD requirements (retrieval/ranking,
location, product-vs-services), acknowledges concerns honestly, and varies by
title class and which signals are present.

## Compute profile (measured)

| Metric | This system | Budget |
|--------|-------------|--------|
| Wall-clock (100K) | ~45 s | ≤ 5 min |
| Peak RAM | ~1.5 GB | ≤ 16 GB |
| GPU | none | none |
| Network | none | none |

No pre-computation step is required; the single `rank.py` command does everything.

## Repo layout

```
rank.py                  # CLI entry point (the reproduce command)
ranker/
  config.py              # JD encoded as data: weights, keyword sets, constants
  loader.py              # streaming jsonl / jsonl.gz reader
  features.py            # structured feature extraction
  honeypot.py            # impossible-profile detection
  behavioral.py          # availability/engagement modifier
  semantic.py            # BM25 dual-query similarity to the JD
  bm25.py                # vectorized BM25 engine (restricted-vocab, dual query)
  scoring.py             # components + penalties + composite
  reasoning.py           # fact-grounded reasoning generation
  pipeline.py            # orchestration + CSV emit
app.py                   # Streamlit sandbox demo (Section 10.5)
Dockerfile               # self-contained reproduction recipe
requirements.txt
submission_metadata.yaml
tests/
  make_sample_jsonl.py   # build a small jsonl from the bundle sample
  test_smoke.py          # end-to-end smoke + validation checks
```

## Sandbox

`app.py` is a Streamlit app: click **Use bundled sample** (loads
`data/sample_candidates.json`) or upload your own ≤100-candidate `.jsonl`/`.json`
sample, and it returns the ranked CSV end-to-end within the budget. Deploy free on
Streamlit Cloud or HuggingFace Spaces (both auto-install from `requirements.txt`,
which already includes Streamlit), or run locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

A `Dockerfile` is included as the self-contained alternative. The image bakes in
both the code and the data (`data/candidates.jsonl`, the sample, schema, and the
validator), so it runs end-to-end unmodified:

```bash
docker build -t redrob-ranker .
# Rank the full baked-in pool and validate, all inside the container:
docker run --rm redrob-ranker
# Or pull the CSV out to the host:
docker run --rm -v "$PWD:/out" redrob-ranker \
    python rank.py --candidates data/candidates.jsonl --out /out/submission.csv
```

## Bundled data (`data/`)

For a fully standalone repo/image, the challenge data lives in `data/`:

| File | Purpose |
|------|---------|
| `data/candidates.jsonl` | the full 100K pool (~465 MB; git-ignored, included in the image) |
| `data/sample_candidates.json` / `.jsonl` | 50-candidate sample for the sandbox/tests |
| `data/candidate_schema.json` | record schema reference |
| `data/validate_submission.py` | the official format validator |

The canonical Stage-3 reproduce command still works against any path:
`python rank.py --candidates ./candidates.jsonl --out ./submission.csv`.
