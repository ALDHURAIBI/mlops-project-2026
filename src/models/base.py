"""
base.py — Network Intrusion Detection
MLOps Project 2026

Interface of the custom models.

The scikit-learn models (Dummy, Logistic Regression, Random Forest)
already have fit(X, y) and predict(X). A custom model subclasses
Detector: it defines fit(), which must set a threshold, and
attack_score(); predict() then flags the flows whose score is
above the threshold, and predict_proba() maps the score to [0, 1]
for the API (s / (s + threshold): 0.5 at the threshold, so it
agrees with predict(); a score, not a calibrated probability).
Train and replay code can use any model the same way.

The Random Forest stays a plain scikit-learn Pipeline on purpose:
the BentoML service loads it without importing this package.
"""

from abc import ABC, abstractmethod

import numpy as np
from sklearn.base import BaseEstimator


class Detector(BaseEstimator, ABC):

    classes_ = np.array([0, 1])

    @abstractmethod
    def fit(self, X, y=None):
        """Learn from flows X (labels y: 1 = attack). Sets self.threshold_."""

    @abstractmethod
    def attack_score(self, X):
        """One score per flow: the higher, the more suspicious."""

    def predict(self, X):
        return (self.attack_score(X) > self.threshold_).astype(int)

    def predict_proba(self, X):
        """Columns benign, attack: the attack score s mapped to
        s / (s + threshold), above 0.5 exactly when predict() flags."""
        score = np.asarray(self.attack_score(X), dtype="float64")
        attack = score / (score + self.threshold_)
        return np.column_stack([1 - attack, attack])
