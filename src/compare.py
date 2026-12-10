"""
compare.py — Network Intrusion Detection
MLOps Project 2026

Purpose
-------
Choose the deployed model (champion). The trained model
(challenger, models/challenger) and the current champion (the one
on main, models/champion) are scored on the same test data; the
better one is copied to models/champion, which package.py
packages. The deployed model only changes when a challenger
beats it.

The challenger wins when the API can serve it (predict_proba) and
its test MCC is at least the champion's, or when there is no
champion yet. When the two cannot be compared (a feature of the
champion is missing from the test data), the champion stays.

Usage: dvc repro (or python src/compare.py)
CHAMPION_REF (environment variable, default origin/main): git
revision of the current champion.

Inputs:
    models/challenger/model.joblib, model_info.json, reference.json
    models/champion/ on main (read with DVC: cache or bucket)
    data/prepared/test.csv
    params.yaml

Outputs:
    models/champion/model.joblib, model_info.json, reference.json
    evaluation/compare.json
"""

from pathlib import Path
import io
import json
import os

import dvc.api
import joblib
import numpy as np
import pandas as pd
import yaml
from dvc.exceptions import PathMissingError
from sklearn.metrics import matthews_corrcoef

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHALLENGER_DIR = PROJECT_ROOT / "models/challenger"
CHAMPION_DIR = PROJECT_ROOT / "models/champion"
CHAMPION_REF = os.environ.get("CHAMPION_REF", "origin/main")
FILES = ("model.joblib", "model_info.json", "reference.json")
# Champions released before reference.json existed do not have it.
OPTIONAL = ("reference.json",)


def read_champion():
    """Files of the champion on CHAMPION_REF, or None when there is
    none yet (first release with this pipeline)."""
    files = {}
    try:
        for name in FILES:
            try:
                with dvc.api.open(
                    f"models/champion/{name}", repo=str(PROJECT_ROOT),
                    rev=CHAMPION_REF, mode="rb"
                ) as file:
                    files[name] = file.read()
            except PathMissingError:
                if name not in OPTIONAL:
                    return None
                files[name] = b"null"
    except Exception as error:
        raise SystemExit(
            f"Cannot read the champion on {CHAMPION_REF}: {error}\n"
            "Run git fetch origin main, and check the access to the "
            "DVC remote (dvc pull)."
        )
    return files


def load(files):
    """Metadata and model from the files of a model folder."""
    info = json.loads(files["model_info.json"])
    return info, joblib.load(io.BytesIO(files["model.joblib"]))


def scores(model, info, test, y):
    """MCC, recall and false positive rate on the test data, or None
    when a feature of the model is missing from it."""
    if not set(info["feature_columns"]) <= set(test.columns):
        return None
    X = test[info["feature_columns"]].replace([np.inf, -np.inf], np.nan)
    pred = model.predict(X)
    return {
        "mcc": float(matthews_corrcoef(y, pred)),
        "recall": float(pred[y == 1].mean()),
        "false_positive_%": float(100 * pred[y == 0].mean()),
    }


def decide(challenger, champion, servable, has_champion):
    """(promoted, reason) from the scores of both models."""
    if not servable:
        return False, "the API cannot serve the challenger (no predict_proba)"
    if not has_champion:
        return True, "no champion yet"
    if champion is None:
        return False, "not comparable: a feature of the champion is missing"
    if challenger["mcc"] >= champion["mcc"]:
        return True, "test MCC at least the champion's"
    return False, "test MCC below the champion's"


def main():
    with open(PROJECT_ROOT / "params.yaml") as file:
        target = yaml.safe_load(file)["prepare"]["target"]

    test = pd.read_csv(PROJECT_ROOT / "data/prepared/test.csv")
    y = test[target].astype(int).to_numpy()

    challenger_files = {
        name: (CHALLENGER_DIR / name).read_bytes() for name in FILES
    }
    champion_files = read_champion()

    challenger_info, challenger_model = load(challenger_files)
    challenger = scores(challenger_model, challenger_info, test, y)
    champion = None
    if champion_files is not None:
        champion_info, champion_model = load(champion_files)
        champion = scores(champion_model, champion_info, test, y)

    promoted, reason = decide(
        challenger, champion,
        servable=hasattr(challenger_model, "predict_proba"),
        has_champion=champion_files is not None
    )
    winner = challenger_files if promoted else champion_files
    if winner is None:
        raise SystemExit(f"No model to deploy: {reason}.")

    # The files of the winner, copied byte for byte: package.py only
    # reruns when the champion really changes.
    CHAMPION_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in winner.items():
        (CHAMPION_DIR / name).write_bytes(content)

    result = {
        "challenger": {"model": challenger_info["model_name"], **challenger},
        "champion": None if champion_files is None else {
            "model": champion_info["model_name"], **(champion or {})
        },
        "test_flows": len(test),
        "comparable": champion_files is None or champion is not None,
        "promoted": promoted,
        "reason": reason,
    }
    with open(PROJECT_ROOT / "evaluation/compare.json", "w") as file:
        json.dump(result, file, indent=2)

    print(
        f"Challenger {challenger_info['model_name']} "
        f"(MCC {challenger['mcc']:.4f}) vs champion on {CHAMPION_REF}"
        + ("" if champion is None else f" (MCC {champion['mcc']:.4f})")
        + f": {'promoted' if promoted else 'not promoted'}, {reason}."
    )


if __name__ == "__main__":
    main()
