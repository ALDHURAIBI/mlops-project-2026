import json
import math
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "tests"

df = pd.read_csv(ROOT / "data/prepared/test.csv")

with open(ROOT / "data/prepared/feature_columns.json") as f:
    features = json.load(f)

for label, name in [(0, "benign"), (1, "attack")]:
    sample = df[df["Label"] == label].iloc[0]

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

    filename = TEST_DIR / f"cloud_test_{name}.json"

    with open(filename, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Created {filename.name}")
    print(f"Expected class: {label}")
    print(f"Number of features: {len(features)}")

