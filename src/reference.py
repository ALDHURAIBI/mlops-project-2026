"""
reference.py — Network Intrusion Detection
MLOps Project 2026

Reference profile of a model: what its training data looked like,
for the drift monitoring in production. train.py writes it next to
the model (reference.json), so it follows the model to the champion
and into the BentoML service (POST /reference).

    features      deciles of each feature on the training data and
                  the share of training flows in each bin (PSI)
    flagged_%     share of validation flows predicted as attacks
    attribution   share of the attack score explained by each
                  feature on validation flows (attribution drift)
"""

import numpy as np

from models import explain

BINS = 10
PSI_SAMPLE = 200_000
EXPLAIN_SAMPLE = 2_000


def feature_bins(X, seed, bins=BINS):
    """Inner decile edges and share of flows per bin of each feature.
    Repeated edges (features with few values) are merged."""
    X = X.sample(min(PSI_SAMPLE, len(X)), random_state=seed)
    profile = {}
    for name in X.columns:
        values = X[name].to_numpy(dtype="float64")
        values = values[np.isfinite(values)]
        edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))[1:-1]
        counts = np.bincount(np.searchsorted(edges, values, side="right"),
                             minlength=len(edges) + 1)
        profile[name] = {
            "edges": edges.tolist(),
            "shares": (counts / max(len(values), 1)).tolist(),
        }
    return profile


def attribution_shares(name, model, X):
    """Mean absolute attribution of each feature as a share of the total."""
    mean = explain(name, model, X).abs().mean()
    total = mean.sum()
    return (mean / total if total > 0 else mean).to_dict()


def build_reference(name, model, X_train, X_val, seed):
    explained = X_val.sample(min(EXPLAIN_SAMPLE, len(X_val)), random_state=seed)
    return {
        "features": feature_bins(X_train, seed),
        "flagged_%": float(100 * np.mean(model.predict(X_val))),
        "attribution": attribution_shares(name, model, explained),
    }
