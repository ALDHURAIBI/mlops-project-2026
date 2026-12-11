import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

API_URL = sys.argv[1].rstrip("/")
N_SAMPLES = int(sys.argv[2]) if len(sys.argv) > 2 else 100

df = pd.read_csv(ROOT / "data/prepared/test.csv")

with open(ROOT / "data/prepared/feature_columns.json") as f:
    features = json.load(f)

samples = df.sample(n=N_SAMPLES, random_state=42)

correct = 0
attacks = 0
successful = 0
errors = 0

for i, (_, sample) in enumerate(samples.iterrows(), 1):

    payload = {
        "request": {
            "features": {
                col: float(sample[col])
                if pd.notna(sample[col])
                and math.isfinite(float(sample[col]))
                else None
                for col in features
            }
        }
    }

    request = urllib.request.Request(
        API_URL + "/predict",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.load(response)

        actual = int(sample["Label"])
        predicted = result["predicted_class"]

        successful += 1
        correct += int(actual == predicted)
        attacks += int(predicted == 1)

        print(
            f"[{i}/{N_SAMPLES}] "
            f"Actual: {actual} | "
            f"Predicted: {predicted} | "
            f"{'Correct' if actual == predicted else 'Wrong'}"
        )

    except Exception as error:
        errors += 1
        print(f"Request {i} failed: {error}")

    time.sleep(0.2)

print("\n--- Replay Summary ---")
print(f"Total requests: {N_SAMPLES}")
print(f"Successful: {successful}")
print(f"Errors: {errors}")

if successful:
    print(f"Accuracy: {correct / successful:.2%}")
    print(f"Predicted attack rate: {attacks / successful:.2%}")
