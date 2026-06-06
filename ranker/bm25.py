"""
Vectorized BM25 with dual (Rocchio-style) queries.

Why BM25 over plain TF-IDF cosine?
  - BM25 normalizes for document length. Keyword-stuffers inflate their profile
    text with skill spam; BM25's length penalty (the `b` term) discounts that,
    which is exactly the failure mode the spec warns about.
  - It is the de-facto relevance ranking function (Elasticsearch/OpenSearch, Azure
    Search). Fast, deterministic, no model download, trivially reproducible.

Why dual queries?
  - We score each profile against an IDEAL query (what the JD wants) and an
    ANTI-IDEAL query (what the JD explicitly does NOT want). The final semantic
    signal is `positive - lambda * negative`. Subtracting the anti-ideal sharpens
    separation at the very top of the ranking, where NDCG@10 (0.50 weight) lives.

Performance:
  - The score only depends on query terms, so we restrict the CountVectorizer
    vocabulary to the union of query terms (a few hundred columns). The doc-term
    matrix is therefore tiny and the whole pass is a few seconds for 100K docs.
"""

import re
from typing import List, Dict, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer

_NONWORD = re.compile(r"[^a-z0-9 ]+")


def _preprocess(s: str) -> str:
    return _NONWORD.sub(" ", s.lower())


def _bm25_matrix(docs: List[str], vocab: List[str],
                 k1: float = 1.5, b: float = 0.75) -> Tuple[csr_matrix, Dict[str, int]]:
    """Build the BM25-weighted document-term sparse matrix over `vocab` only."""
    vec = CountVectorizer(
        vocabulary=vocab, ngram_range=(1, 2), preprocessor=_preprocess
    )
    X = vec.fit_transform(docs).tocsr().astype(np.float32)
    n = X.shape[0]
    if n == 0:
        return X, {t: i for i, t in enumerate(vocab)}

    dl = np.asarray(X.sum(axis=1)).ravel()
    avgdl = dl.mean() if dl.mean() > 0 else 1.0
    df = np.asarray((X > 0).sum(axis=0)).ravel()
    idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5))

    rows = np.repeat(np.arange(n), np.diff(X.indptr))
    tf = X.data
    denom = tf + k1 * (1.0 - b + b * (dl[rows] / avgdl))
    w = idf[X.indices] * (tf * (k1 + 1.0)) / denom
    BM = csr_matrix((w.astype(np.float32), X.indices, X.indptr), shape=X.shape)
    return BM, {t: i for i, t in enumerate(vocab)}


def _query_vector(query: Dict[str, float], term_index: Dict[str, int]) -> np.ndarray:
    v = np.zeros(len(term_index), dtype=np.float32)
    for term, wt in query.items():
        idx = term_index.get(term)
        if idx is not None:
            v[idx] = wt
    return v


def _norm01(a: np.ndarray) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-12:
        return np.zeros_like(a, dtype=np.float32)
    return ((a - lo) / (hi - lo)).astype(np.float32)


def dual_semantic(docs: List[str],
                  positive: Dict[str, float],
                  negative: Dict[str, float],
                  neg_weight: float = 0.5) -> np.ndarray:
    """
    Return a 0..1 semantic-fit score per doc = norm(positive_bm25) minus a
    fraction of norm(negative_bm25), re-normalized to 0..1.
    """
    if not docs:
        return np.zeros(0, dtype=np.float32)

    vocab = sorted(set(list(positive.keys()) + list(negative.keys())))
    BM, term_index = _bm25_matrix(docs, vocab)

    pos = _norm01(BM.dot(_query_vector(positive, term_index)))
    neg = _norm01(BM.dot(_query_vector(negative, term_index)))

    combined = pos - neg_weight * neg
    return _norm01(combined)
