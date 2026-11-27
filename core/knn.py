import numbers
from dataclasses import dataclass
import numpy as np
from core.distances import pairwise_distances


def label_key(label):
    """Numeric labels sort numerically, strings lexicographically, numbers first."""
    return (0, float(label)) if isinstance(label, numbers.Real) else (1, str(label))


def ordered_labels(labels):
    return sorted(set(labels), key=label_key)


def encode_labels(labels):
    mapping = {v: i for i, v in enumerate(ordered_labels(labels))}
    return np.array([mapping[v] for v in labels])


def vote(labels, distances):
    stats = {}
    for label, distance in zip(labels, distances):
        entry = stats.setdefault(label, [0, 0.0])
        entry[0] += 1
        entry[1] += float(distance)
    winner = min(stats, key=lambda c: (-stats[c][0], stats[c][1], label_key(c)))
    votes = [{"class": c, "count": n, "fraction": n / len(labels), "distance_sum": d}
             for c, (n, d) in sorted(stats.items(), key=lambda item: label_key(item[0]))]
    tied = sum(n == stats[winner][0] for n, _ in stats.values()) > 1
    return winner, votes, tied


@dataclass
class Prediction:
    label: object
    indices: list
    distances: list
    votes: list
    tied: bool


class KNN:
    def __init__(self, k=3, metric="L2", weights=None):
        self.k, self.metric, self.weights = k, metric, weights

    def fit(self, x, y, ids=None):
        self.x = np.asarray(x, float)
        self.y = list(y)
        self.ids = list(range(len(y))) if ids is None else list(ids)
        if self.x.ndim != 2 or len(self.x) != len(self.y) or len(self.ids) != len(self.y):
            raise ValueError("Несогласованная обучающая выборка.")
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("ID прецедентов должны быть уникальными.")
        return self

    def predict_one(self, x, exclude_id=None):
        available = [i for i, rid in enumerate(self.ids) if exclude_id is None or rid != exclude_id]
        if isinstance(self.k, bool) or not isinstance(self.k, numbers.Integral) or not 1 <= self.k <= len(available):
            raise ValueError(f"k должно быть целым от 1 до {len(available)} (после исключения самого объекта).")
        distances = pairwise_distances([x], self.x[available], self.metric, self.weights)[0]
        # Input order is persistent project row order: deterministic for equal distances.
        order = np.argsort(distances, kind="stable")[:self.k]
        indices = [available[i] for i in order]
        winner, votes, tied = vote([self.y[i] for i in indices], distances[order])
        by_label = {entry["class"]: entry for entry in votes}
        votes = [by_label.get(label, {"class": label, "count": 0, "fraction": 0.0, "distance_sum": 0.0})
                 for label in ordered_labels(self.y)]
        return Prediction(winner, indices, distances[order].tolist(), votes, tied)

    def predict(self, x):
        return [self.predict_one(row).label for row in x]
