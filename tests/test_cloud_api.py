import json
import sys
import urllib.request
from pathlib import Path

API_URL = sys.argv[1].rstrip("/")
TEST_DIR = Path(__file__).resolve().parent


def test_prediction(filename, expected_class):
    with open(TEST_DIR / filename) as f:
        payload = json.load(f)

    request = urllib.request.Request(
        API_URL + "/predict",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        result = json.load(response)

    if result["predicted_class"] != expected_class:
        raise AssertionError(
            f"{filename}: unexpected prediction {result}"
        )

    print(f"PASS: {filename}")
    print(result)


test_prediction("cloud_test_benign.json", 0)
test_prediction("cloud_test_attack.json", 1)

print("All API prediction tests passed!")
