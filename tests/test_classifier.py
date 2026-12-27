import numpy as np

from emotion_retrieval.classifier import NeighbourVote

LABELS = ["common"] * 9 + ["rare"]


def test_balance_lets_a_rare_class_win():
    hits = (np.array([[0, 1, 9]]), np.array([[1.0, 1.0, 1.0]]))
    assert NeighbourVote(LABELS, balance=0).predict(hits) == ["common"]
    assert NeighbourVote(LABELS, balance=1).predict(hits) == ["rare"]


def test_no_match_falls_back_to_the_commonest_class():
    hits = (np.array([[9, 9]]), np.zeros((1, 2)))
    assert NeighbourVote(LABELS, balance=1).predict(hits) == ["common"]
