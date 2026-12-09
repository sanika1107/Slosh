"""Tier 1: a fast proxy classifier (hashed word and bigram features + logistic regression).

It labels every item in microseconds, is warm-started on a small labelled sample and
is updated online from reference labels as audits and deferrals complete.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

from .tasks import Item


class ProxyModel:
    def __init__(self, n_classes: int, seed: int = 0, batch: int = 32):
        self.n_classes = n_classes
        self.classes = np.arange(n_classes)
        self.vec = HashingVectorizer(
            n_features=2**20, alternate_sign=False, ngram_range=(1, 2), norm="l2", lowercase=True
        )
        self.clf = SGDClassifier(loss="log_loss", alpha=1e-5, random_state=seed)
        self.batch = batch
        self._buf_x: list[str] = []
        self._buf_y: list[int] = []
        self.updates = 0

    def fit(self, items: list[Item], epochs: int = 10, seed: int = 0) -> "ProxyModel":
        X = self.vec.transform([it.text for it in items])
        y = np.array([it.label for it in items])
        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            perm = rng.permutation(len(y))
            self.clf.partial_fit(X[perm], y[perm], classes=self.classes)
        return self

    def predict(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        probs = self.clf.predict_proba(self.vec.transform(texts))
        labels = probs.argmax(axis=1)
        return labels, probs[np.arange(len(labels)), labels]

    def feedback(self, text: str, label: int) -> None:
        """Queue one reference-labelled example; the model is updated every `batch` examples."""
        self._buf_x.append(text)
        self._buf_y.append(int(label))
        if len(self._buf_y) >= self.batch:
            self.clf.partial_fit(self.vec.transform(self._buf_x), np.array(self._buf_y), classes=self.classes)
            self._buf_x.clear()
            self._buf_y.clear()
            self.updates += 1
