"""BM25, dense (LSA) and hybrid retrieval over a fixed set of texts."""

from typing import Protocol

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

# (document ids, scores), both shaped (queries, k) and sorted best first
Hits = tuple[np.ndarray, np.ndarray]


class Retriever(Protocol):
    def fit(self, texts: list[str]) -> "Retriever": ...

    def search(self, queries: list[str], k: int) -> Hits: ...


def _top_k(scores: np.ndarray, k: int) -> Hits:
    k = min(k, scores.shape[1])
    ids = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    top = np.take_along_axis(scores, ids, axis=1)
    # Sort by score, then by document id, so ties are deterministic.
    order = np.lexsort((ids, -top), axis=1)
    return np.take_along_axis(ids, order, axis=1), np.take_along_axis(top, order, axis=1)


class BM25Retriever:
    """Okapi BM25 stored as a sparse matrix, so a batch of queries is one matrix product."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, texts: list[str]) -> "BM25Retriever":
        self.vectorizer = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
        tf = self.vectorizer.fit_transform(texts).tocoo().astype(np.float32)
        n_docs = tf.shape[0]
        doc_len = np.bincount(tf.row, weights=tf.data, minlength=n_docs)
        df = np.bincount(tf.col, minlength=tf.shape[1])
        idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        norm = self.k1 * (1 - self.b + self.b * doc_len / doc_len.mean())
        weights = idf[tf.col] * tf.data * (self.k1 + 1) / (tf.data + norm[tf.row])
        self.matrix = sparse.csr_matrix(
            (weights.astype(np.float32), (tf.row, tf.col)), shape=tf.shape
        )
        return self

    def search(self, queries: list[str], k: int) -> Hits:
        q = self.vectorizer.transform(queries).astype(np.float32)
        return _top_k((q @ self.matrix.T).toarray(), k)


class DenseRetriever:
    """Cosine similarity in a latent semantic (TF-IDF + SVD) space.

    It runs on a CPU with no model download. A neural encoder can replace it by
    implementing the same `fit` and `search` methods.
    """

    def __init__(self, dimensions: int = 256, seed: int = 0):
        self.dimensions, self.seed = dimensions, seed

    def fit(self, texts: list[str]) -> "DenseRetriever":
        tfidf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2)
        width = tfidf.fit_transform(texts).shape[1]
        svd = TruncatedSVD(min(self.dimensions, width - 1), random_state=self.seed)
        self.encoder = make_pipeline(tfidf, svd, Normalizer(copy=False))
        self.matrix = self.encoder.fit_transform(texts).astype(np.float32)
        return self

    def search(self, queries: list[str], k: int) -> Hits:
        q = self.encoder.transform(queries).astype(np.float32)
        return _top_k(q @ self.matrix.T, k)


class HybridRetriever:
    """Weighted reciprocal rank fusion. It uses ranks, so score scales need no calibration."""

    def __init__(
        self,
        lexical: Retriever,
        dense: Retriever,
        lexical_weight: float = 0.5,
        depth: int = 100,
        rank_constant: int = 60,
    ):
        self.lexical, self.dense = lexical, dense
        self.lexical_weight, self.depth, self.rank_constant = lexical_weight, depth, rank_constant

    def fit(self, texts: list[str]) -> "HybridRetriever":
        self.lexical.fit(texts)
        self.dense.fit(texts)
        return self

    def search(self, queries: list[str], k: int) -> Hits:
        depth = max(k, self.depth)
        lexical, dense = self.lexical.search(queries, depth), self.dense.search(queries, depth)
        return fuse(lexical, dense, k, self.lexical_weight, self.rank_constant)


def fuse(
    lexical: Hits, dense: Hits, k: int, lexical_weight: float, rank_constant: int = 60
) -> Hits:
    all_ids, all_scores = [], []
    for row in range(len(lexical[0])):
        fused: dict[int, float] = {}
        for (ids, scores), weight in ((lexical, lexical_weight), (dense, 1 - lexical_weight)):
            for rank, (doc, score) in enumerate(zip(ids[row], scores[row], strict=True)):
                if score > 0 and weight > 0:  # a zero score means "no match", not a weak match
                    fused[int(doc)] = fused.get(int(doc), 0.0) + weight / (rank_constant + rank + 1)
        best = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:k]
        best += [(0, 0.0)] * (k - len(best))  # zero-score padding is ignored by the classifier
        all_ids.append([doc for doc, _ in best])
        all_scores.append([score for _, score in best])
    return np.array(all_ids), np.array(all_scores)
