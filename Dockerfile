# Self-contained reproduction image (Stage-3 compatible).
# CPU-only, no network needed at runtime. Bakes in the code AND the data so the
# image runs end-to-end unmodified:
#
#   docker build -t redrob-ranker .
#   docker run --rm redrob-ranker          # ranks the full pool -> /app/submission.csv
#
# To pull the CSV out of the container:
#   docker run --rm -v "%cd%:/out" redrob-ranker \
#       python rank.py --candidates data/candidates.jsonl --out /out/submission.csv
#
# Note: data/candidates.jsonl is ~465 MB, so this image is large by design
# (the spec allows a self-contained docker recipe). For a lean image, remove the
# `COPY data ./data` line and mount the candidates file at runtime instead.

FROM python:3.12-slim

WORKDIR /app

# 1. Dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. Application code
COPY rank.py .
COPY ranker ./ranker
COPY app.py .
COPY tests ./tests

# 3. Data (full pool + sample + schema + validator) — makes the image standalone
COPY data ./data

# Default: rank the full baked-in pool and validate the result.
CMD ["sh", "-c", "python rank.py --candidates data/candidates.jsonl --out submission.csv && python data/validate_submission.py submission.csv"]
