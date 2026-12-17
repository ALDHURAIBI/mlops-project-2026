"""
serve.py — Network Intrusion Detection API
MLOps Project 2026 | Chapter 3.2

Serve the champion with BentoML. Three endpoints, all POST with JSON:

    /predict   {"flows": [...]}  -> attack (0/1) and attack score in [0, 1]
                                    per flow (field probability; 0.5 at
                                    the threshold for the autoencoders)
    /explain   {"flows": [...]}  -> contribution of each feature to the
                                    attack score of each flow (SHAP or
                                    Integrated Gradients, as the model
                                    file says), on demand, never by /predict
    /info      {}                -> model version, features and the
                                    training profile (drift reference)

A flow is a dict of the model features (missing or infinite: null).
Each predicted flow is also written to stdout as one JSON line (Cloud Logging
on Cloud Run), for the monitoring.
"""

import json
import os
import time
from datetime import datetime, timezone

import bentoml
import bentoml.sklearn
import numpy as np
import pandas as pd
from bentoml.exceptions import UnprocessableEntity

from models import attack_probability, explain

MODEL_TAG = "network_intrusion_classifier:latest"
MAX_FLOWS = 5_000

bento_model = bentoml.models.get(MODEL_TAG)
FEATURES = bento_model.info.metadata["feature_columns"]
# File of src/models/ the model comes from (its explain method).
MODEL_FILE = bento_model.info.metadata.get("model", "random_forest")

Flow = dict[str, float | None]


def to_frame(flows):
    """Flows in the training feature order, non-finite values as NaN
    (same handling as training)."""
    if not 0 < len(flows) <= MAX_FLOWS:
        raise UnprocessableEntity(f"Send between 1 and {MAX_FLOWS} flows.")
    for flow in flows:
        if set(flow) != set(FEATURES):
            raise UnprocessableEntity(
                f"Missing features: {sorted(set(FEATURES) - set(flow))}; "
                f"unexpected features: {sorted(set(flow) - set(FEATURES))}"
            )
    frame = pd.DataFrame([[f[name] for name in FEATURES] for f in flows],
                         columns=FEATURES, dtype="float64")
    return frame.replace([np.inf, -np.inf], np.nan)


def log_predictions(version, frame, attack, probability, latency_ms):
    """One structured log line per flow (read by Cloud Logging). The
    fields are the ones the log-based metrics of the Cloud Monitoring
    dashboard read (latency_ms: time of the request, per flow)."""
    now = datetime.now(timezone.utc).isoformat()
    revision = os.getenv("K_REVISION", "local")
    missing = frame.isna().sum(axis=1).tolist()
    per_flow = latency_ms / max(1, len(attack))
    for a, p, m in zip(attack, probability, missing):
        print(json.dumps({
            "severity": "INFO",
            "event": "ml_prediction",
            "timestamp": now,
            "model_version": version,
            "revision": revision,
            "predicted_class": a,
            "prediction": "Attack" if a else "Benign",
            "attack_probability": round(p, 6),
            "benign_probability": round(1 - p, 6),
            "latency_ms": round(per_flow, 3),
            "batch_size": len(attack),
            "missing_feature_count": int(m),
        }), flush=True)


@bentoml.service(
    name="network_intrusion_service",
    resources={"cpu": "1"},
    traffic={"timeout": 60},
)
class NetworkIntrusionService:

    def __init__(self):
        self.model = bentoml.sklearn.load_model(MODEL_TAG)
        self.version = str(bento_model.tag)

    @bentoml.api
    def predict(self, flows: list[Flow]) -> dict:
        start = time.perf_counter()
        frame = to_frame(flows)
        attack = self.model.predict(frame).astype(int).tolist()
        probability = attack_probability(self.model, frame).astype(float).tolist()
        log_predictions(self.version, frame, attack, probability,
                        (time.perf_counter() - start) * 1000)
        return {
            "model_version": self.version,
            "attack": attack,
            "probability": probability,
        }

    @bentoml.api
    def explain(self, flows: list[Flow]) -> dict:
        frame = to_frame(flows)
        contributions = explain(MODEL_FILE, self.model, frame)
        return {
            "model_version": self.version,
            "contributions": contributions.round(6).to_dict("records"),
        }

    @bentoml.api
    def info(self) -> dict:
        return {
            "model_version": self.version,
            "model": bento_model.info.metadata.get("selected_model"),
            "features": FEATURES,
            "reference": bento_model.custom_objects.get("reference"),
        }
