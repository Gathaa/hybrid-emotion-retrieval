"""Turn retrieved neighbours into a label."""

from collections import Counter

import numpy as np

from .retrieval import Hits


class NeighbourVote:
    """Score-weighted vote, divided by class frequency ** `balance`.

    balance=0 is a plain vote, which favours common classes. balance=1 fully corrects for class
    frequency. The best value depends on the metric, so it is tuned on the dev split.
    """

    def __init__(self, labels: list[str], balance: float = 0.5):
        counts = Counter(labels)
        self.classes = sorted(counts)
        position = {c: i for i, c in enumerate(self.classes)}
        self.y = np.array([position[label] for label in labels])
        frequency = np.array([counts[c] for c in self.classes]) / len(labels)
        self.class_weight = frequency**-balance
        self.fallback = int(frequency.argmax())

    def scores(self, hits: Hits) -> np.ndarray:
        ids, weights = hits
        votes = np.zeros((len(ids), len(self.classes)))
        rows = np.repeat(np.arange(len(ids)), ids.shape[1])
        np.add.at(votes, (rows, self.y[ids].ravel()), np.maximum(weights, 0).ravel())
        votes *= self.class_weight
        total = votes.sum(axis=1, keepdims=True)
        empty = total[:, 0] == 0
        votes[empty, self.fallback] = 1.0  # nothing matched: fall back to the commonest class
        total[empty] = 1.0
        return votes / total

    def predict(self, hits: Hits) -> list[str]:
        return [self.classes[i] for i in self.scores(hits).argmax(axis=1)]
