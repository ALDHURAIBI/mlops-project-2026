
"""
serve.py — Network Intrusion Detection API
MLOps Project 2026 | Chapter 3.2

Serve the selected scikit-learn model with BentoML.
Input: the named network-flow features of the deployed model.
Output: Attack/Benign prediction and probabilities.
"""

#import json
#from pathlib import Path
from bentoml.exceptions import UnprocessableEntity
import json
import os
import time
from datetime import datetime, timezone

import bentoml
import bentoml.sklearn
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_TAG = "network_intrusion_classifier:latest"

# Retrieve the model and its metadata.
bento_model = bentoml.models.get(MODEL_TAG)

FEATURE_COLUMNS = bento_model.info.metadata["feature_columns"]

print("BentoML model:", bento_model.tag)
print("Number of features:", len(FEATURE_COLUMNS))


# Define the API input format.
class PredictionRequest(BaseModel):
    features: dict[str, float | None] = Field(
        description="Network-flow features keyed by their exact training column names"
    )


# Define the API output format.
class PredictionResponse(BaseModel):
    prediction: str
    predicted_class: int
    attack_probability: float
    benign_probability: float


@bentoml.service(
    name="network_intrusion_service",
    resources={"cpu": "1"},
    traffic={"timeout": 30},
)
class NetworkIntrusionService:

    def __init__(self):
        self.model = bentoml.sklearn.load_model(MODEL_TAG)

    @bentoml.api
    def predict(self, request: PredictionRequest) -> PredictionResponse:

        start_time = time.perf_counter()

        features = request.features

        # Validate feature names.
        missing = set(FEATURE_COLUMNS) - set(features)
        unexpected = set(features) - set(FEATURE_COLUMNS)

        if missing or unexpected:
            raise UnprocessableEntity(
                f"Missing features: {sorted(missing)}; "
                f"Unexpected features: {sorted(unexpected)}"
            )

        # Reconstruct the exact training feature order.
        input_df = pd.DataFrame(
            [[features[name] for name in FEATURE_COLUMNS]],
            columns=FEATURE_COLUMNS,
        )

        # Apply the same non-finite value handling as training.
        input_df = input_df.replace(
            [np.inf, -np.inf], np.nan
        )

        # Predict using the saved preprocessing + classifier.
        predicted_class = int(self.model.predict(input_df)[0])

        probabilities = self.model.predict_proba(input_df)[0]
        class_probabilities = dict(
            zip(self.model.classes_, probabilities)
        )

        attack_probability = float(class_probabilities[1])
        benign_probability = float(class_probabilities[0])

        # Structured prediction logging for ML monitoring.
        latency_ms = (time.perf_counter() - start_time) * 1000

        prediction_log = {
            "severity": "INFO",
            "event": "ml_prediction",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": str(bento_model.tag),
            "revision": os.getenv("K_REVISION", "local"),
            "predicted_class": predicted_class,
            "prediction": "Attack" if predicted_class == 1 else "Benign",
            "attack_probability": attack_probability,
            "benign_probability": benign_probability,
            "latency_ms": round(latency_ms, 3),
            "feature_count": len(FEATURE_COLUMNS),
            "missing_feature_count": int(input_df.isna().sum().sum()),
        }

        print(json.dumps(prediction_log, allow_nan=False), flush=True)

        return PredictionResponse(
            prediction="Attack" if predicted_class == 1 else "Benign",
            predicted_class=predicted_class,
            attack_probability=attack_probability,
            benign_probability=benign_probability,
        )
