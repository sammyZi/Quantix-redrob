"""
Streamlit sandbox (submission_spec Section 10.5).

Run the ranking system end-to-end on a small candidate sample and download the
ranked CSV. Two input modes:
  1. Upload a .jsonl or .json (array) sample (<=100 candidates), OR
  2. Use the bundled sample (data/sample_candidates.json) with one click —
     so the sandbox works out of the box with no upload.

Completes well within the 5-minute CPU budget for a small sample.

Run locally:
    pip install -r requirements-sandbox.txt
    streamlit run app.py
"""

import json
import tempfile
import os

import streamlit as st

from ranker.pipeline import rank

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLED_SAMPLE = os.path.join(HERE, "data", "sample_candidates.json")

st.set_page_config(page_title="Redrob Ranker", layout="wide")
st.title("Redrob Ranker — Candidate Discovery & Ranking")
st.caption("CPU-only · no network · explainable hybrid ranker for the Senior AI Engineer JD")


def parse_candidates(raw: str):
    """Accept either a JSON array or JSONL text."""
    raw = raw.strip()
    if not raw:
        return []
    if raw.startswith("["):
        return json.loads(raw)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


col1, col2 = st.columns([3, 2])
with col1:
    uploaded = st.file_uploader(
        "Upload candidates (.jsonl, or .json array). <=100 recommended.",
        type=["jsonl", "json"],
    )
with col2:
    use_bundled = st.button("▶ Use bundled sample (50 candidates)",
                            disabled=not os.path.exists(BUNDLED_SAMPLE))
    if not os.path.exists(BUNDLED_SAMPLE):
        st.caption("Bundled sample not found in data/.")

top_n = st.slider("How many to rank", 1, 100, 25)

# Resolve the candidate source.
raw_text = None
if uploaded is not None:
    raw_text = uploaded.read().decode("utf-8")
elif use_bundled:
    with open(BUNDLED_SAMPLE, "r", encoding="utf-8") as f:
        raw_text = f.read()

if raw_text is not None:
    candidates = parse_candidates(raw_text)
    st.write(f"Loaded **{len(candidates)}** candidates.")

    with tempfile.TemporaryDirectory() as tmp:
        in_path = os.path.join(tmp, "in.jsonl")
        out_path = os.path.join(tmp, "out.csv")
        with open(in_path, "w", encoding="utf-8") as f:
            for c in candidates:
                f.write(json.dumps(c) + "\n")

        with st.spinner("Ranking..."):
            rows = rank(in_path, out_path, top_n=min(top_n, len(candidates)),
                        verbose=False)
            with open(out_path, "r", encoding="utf-8") as f:
                csv_text = f.read()

    st.subheader("Ranked candidates")
    st.dataframe(rows, use_container_width=True)
    st.download_button("Download ranked CSV", csv_text,
                       file_name="submission.csv", mime="text/csv")
else:
    st.info("Upload a candidate sample, or click **Use bundled sample** to run "
            "the ranker immediately.")
