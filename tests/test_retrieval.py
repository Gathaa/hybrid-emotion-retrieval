import math

import numpy as np

from emotion_retrieval.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, fuse


def test_bm25_matches_the_formula_worked_by_hand():
    texts = ["cat sat", "dog ran far away"]
    _, scores = BM25Retriever(k1=1.2, b=0.75).fit(texts).search(["cat"], 1)
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    norm = 1.2 * (1 - 0.75 + 0.75 * 2 / 3)  # document length 2, mean length 3
    assert np.isclose(scores[0, 0], idf * 1 * 2.2 / (1 + norm))


def test_each_retriever_ranks_a_related_text_first(corpus):
    for retriever in (
        BM25Retriever(),
        DenseRetriever(dimensions=4),
        HybridRetriever(BM25Retriever(), DenseRetriever(dimensions=4)),
    ):
        ids, scores = retriever.fit(corpus.texts).search(["angry about the delay"], 3)
        assert ids[0, 0] == 4
        assert (np.diff(scores[0]) <= 0).all()


def test_fusion_prefers_a_document_found_by_both():
    lexical = (np.array([[1, 2]]), np.array([[9.0, 8.0]]))
    dense = (np.array([[3, 2]]), np.array([[0.9, 0.8]]))
    ids, _ = fuse(lexical, dense, k=3, lexical_weight=0.5)
    assert ids[0, 0] == 2


def test_fusion_ignores_zero_scores():
    nothing = (np.array([[5, 6]]), np.zeros((1, 2)))
    dense = (np.array([[3, 2]]), np.array([[0.9, 0.0]]))
    ids, scores = fuse(nothing, dense, k=2, lexical_weight=0.5)
    assert ids[0, 0] == 3
    assert scores[0, 1] == 0
