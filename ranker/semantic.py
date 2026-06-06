"""
Semantic-fit signal.

Upgraded from plain TF-IDF cosine to a vectorized BM25 dual-query scorer
(see ranker/bm25.py). Each profile is scored against an ideal (positive) query
and an anti-ideal (negative) query derived from the JD; the final signal is
norm(positive) - 0.5*norm(negative), re-normalized to 0..1.

Kept as a thin wrapper so the pipeline import surface is stable.
"""

from typing import List
import numpy as np

from .bm25 import dual_semantic
from .config import POSITIVE_QUERY, NEGATIVE_QUERY, NEG_WEIGHT


def compute_similarities(profile_texts: List[str]) -> np.ndarray:
    """Return a 0..1 semantic-fit score per profile via BM25 dual queries."""
    return dual_semantic(
        profile_texts, POSITIVE_QUERY, NEGATIVE_QUERY, neg_weight=NEG_WEIGHT
    )
