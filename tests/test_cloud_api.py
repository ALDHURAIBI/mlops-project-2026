"""Check a deployed API (Cloud Run candidate revision).

Run by the deployment workflow, not by pytest:
    python tests/test_cloud_api.py <API_URL>
"""
import json
import sys
import urllib.request
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent


def post(api_url, endpoint, payload):
    request = urllib.request.Request(
        api_url + endpoint,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def check_prediction(api_url, filename, expected_class):
    with open(TEST_DIR / filename) as f:
        payload = json.load(f)

    result = post(api_url, "/predict", payload)

    if result["attack"] != [expected_class]:
        raise AssertionError(f"{filename}: unexpected prediction {result}")

    print(f"PASS: {filename}")
    print(result)


def check_info(api_url):
    result = post(api_url, "/info", {})
    if not result.get("features") or not result.get("reference"):
        raise AssertionError(f"/info: missing features or reference {result.keys()}")
    print(f"PASS: /info (model {result['model_version']})")


if __name__ == "__main__":
    api_url = sys.argv[1].rstrip("/")
    check_prediction(api_url, "cloud_test_benign.json", 0)
    check_prediction(api_url, "cloud_test_attack.json", 1)
    check_info(api_url)
    print("All API prediction tests passed!")
