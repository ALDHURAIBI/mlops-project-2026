"""
replay.py — Network Intrusion Detection
MLOps Project 2026 | Iteration 1

Purpose
-------
Replay NF-CICIDS2018-v3 day by day to measure drift. Experiment
with its own DVC pipeline (dvc.yaml in this folder), separate from
the main one: make replay reruns the models that changed.

Usage: python experiments/replay_cicids2018/replay.py <model>
<model> is a file of src/models/ (random_forest, autoencoder...).

The model is built as in train.py (same code, settings and seed)
and trained on NF-UNSW-NB15, another network. Two versions of it
are replayed on each CIC day:

- frozen: trained on the UNSW training data, deployed as is;
- retrained: retrained every night on the UNSW training data plus
  all previous CIC days (the labels of a day arrive the next day).

On the first day there is no CIC history yet, so both are the same.
Main metric: MCC per day, with recall and false positive rate to
explain it. Two drift signals need no label: the share of flows
flagged, and the PSI of each feature against the UNSW data and
against the previous day. For SMART objective 2, the mean
attribution of each feature (explain() of the model) is logged for
each day and each version: a change of this profile is attribution
drift.

Inputs:
    data/raw/NF-CICIDS2018-v3.parquet
    data/prepared/train.csv, val.csv, test.csv, feature_columns.json
    params.yaml (prepare, train)
    config.yaml (replay settings, in this folder)

Outputs (in this folder):
    results/<model>/days.csv       one row per day
    results/<model>/families.csv   recall per attack family and day
    results/<model>/summary.json   key figures, and the frozen model
                                   on the UNSW test data
    results/<model>/attributions.csv   mean absolute attribution per
                                       feature, day and version
"""

from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from sklearn.metrics import matthews_corrcoef, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

# Model definitions: src/models/, one file per model.
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from models import attack_score, build_model, display_name, explain


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

MODEL = sys.argv[1]

DATA_PATH = PROJECT_ROOT / "data/raw/NF-CICIDS2018-v3.parquet"
PREPARED_DIR = PROJECT_ROOT / "data/prepared"
OUTPUT_DIR = HERE / "results" / MODEL

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(PROJECT_ROOT / "params.yaml") as file:
    params = yaml.safe_load(file)

SEED = int(params["prepare"]["seed"])
TARGET = params["prepare"]["target"]
TRAIN_CONFIG = params["train"]

with open(HERE / "config.yaml") as file:
    config = yaml.safe_load(file)

SAMPLE_FRACTION = float(config["sample_fraction"])
MIN_FLOWS_PER_DAY = int(config["min_flows_per_day"])
RETRAIN_CAP = int(config["retrain_cap"])
PSI_SAMPLE = int(config["psi_sample"])
PSI_ALERT = float(config["psi_alert"])
EXPLAIN_SAMPLE = int(config["explain_sample"])

with open(PREPARED_DIR / "feature_columns.json") as file:
    FEATURES = json.load(file)

print("Starting drift replay...")
print("Dataset:", DATA_PATH)
print(f"Features: {len(FEATURES)}")


# ============================================================
# 2. LOAD A SAMPLE OF NF-CICIDS2018
# ============================================================

# 20 M flows do not fit in memory with pandas.
# A fixed share of each batch is kept: the rates per day
# stay the same and the sample is reproducible.

start_time = time.perf_counter()
rng = np.random.default_rng(SEED)
parts = []

for batch in pq.ParquetFile(DATA_PATH).iter_batches(
    batch_size=1_000_000,
    columns=FEATURES + ["FLOW_START_MILLISECONDS", "Label", "Attack"]
):
    part = batch.to_pandas()
    parts.append(part[rng.random(len(part)) < SAMPLE_FRACTION])

df = pd.concat(parts, ignore_index=True)
del parts

df[FEATURES] = df[FEATURES].astype("float32")
df["y"] = df["Label"].astype(int)
df["day"] = pd.to_datetime(
    df["FLOW_START_MILLISECONDS"], unit="ms"
).dt.normalize()

print(
    f"{len(df):,} flows loaded in "
    f"{time.perf_counter() - start_time:.0f}s"
)

# Readable attack family names.
NAMES = {
    "FTP-BruteForce": "FTP brute force",
    "SSH-Bruteforce": "SSH brute force",
    "DoS_attacks-GoldenEye": "DoS GoldenEye",
    "DoS_attacks-Slowloris": "DoS Slowloris",
    "DoS_attacks-SlowHTTPTest": "DoS SlowHTTPTest",
    "DoS_attacks-Hulk": "DoS Hulk",
    "DDoS_attacks-LOIC-HTTP": "DDoS LOIC-HTTP",
    "DDOS_attack-HOIC": "DDoS HOIC",
    "DDOS_attack-LOIC-UDP": "DDoS LOIC-UDP",
    "Brute_Force_-Web": "web brute force",
    "Brute_Force_-XSS": "XSS",
    "SQL_Injection": "SQL injection",
    "Infilteration": "infiltration",
    "Bot": "botnet",
}
df["family"] = df["Attack"].map(NAMES).fillna(df["Attack"])

# Families grouped by kind, for short day labels.
KIND = {
    "FTP brute force": "brute force",
    "SSH brute force": "brute force",
    "web brute force": "web attacks",
    "XSS": "web attacks",
    "SQL injection": "web attacks",
    "infiltration": "infiltration",
    "botnet": "botnet",
}


def kind(family):
    # DoS ..., DDoS ...
    return KIND.get(family, family.split()[0])


# Days with almost no traffic are skipped (27 Feb).
flows_per_day = df.groupby("day").size()
DAYS = flows_per_day.index[
    flows_per_day >= MIN_FLOWS_PER_DAY
].tolist()

print(f"Days replayed: {len(DAYS)} of {len(flows_per_day)}")


# ============================================================
# 3. FROZEN MODEL AND UNSW TRAINING DATA
# ============================================================

# Frozen model: the one train.py builds (same code, settings and
# seed), trained on the UNSW training data.
train_df = pd.read_csv(PREPARED_DIR / "train.csv")
frozen = build_model(MODEL, TRAIN_CONFIG, SEED).fit(
    train_df[FEATURES].replace([np.inf, -np.inf], np.nan),
    train_df[TARGET].astype(int)
)

# The retrained model starts from the UNSW data of prepare.py.
unsw = pd.concat(
    [train_df, pd.read_csv(PREPARED_DIR / "val.csv")],
    ignore_index=True
)
unsw = unsw.rename(columns={TARGET: "y"})
unsw[FEATURES] = unsw[FEATURES].astype("float32")

print(f"Frozen model: {display_name(MODEL)}")
print(f"UNSW flows for retraining: {len(unsw):,}")


# ============================================================
# 4. REPLAY DAY BY DAY
# ============================================================

def rates(y, pred, score):
    attack, benign = y == 1, y == 0
    both = attack.any() and benign.any()
    return {
        "recall": pred[attack].mean() if attack.any() else np.nan,
        "false_positive_%": (
            100 * pred[benign].mean() if benign.any() else np.nan
        ),
        # Undefined on a day without attack (23 Feb).
        "mcc": matthews_corrcoef(y, pred) if both else np.nan,
        # Known right away, without labels.
        "flagged_%": 100 * pred.mean(),
        # Ranking of attacks above benign flows, whatever the threshold.
        "auc": roc_auc_score(y, score) if both else np.nan,
    }


# The frozen model on the UNSW test data of prepare.py, as
# evaluate.py does for the deployed model.
test_df = pd.read_csv(PREPARED_DIR / "test.csv")
X_test = test_df[FEATURES].replace([np.inf, -np.inf], np.nan)
unsw_test = {
    k: float(v)
    for k, v in rates(
        test_df[TARGET].astype(int).to_numpy(),
        frozen.predict(X_test),
        attack_score(frozen, X_test)
    ).items()
}
print(f"UNSW test MCC: {unsw_test['mcc']:.3f}")

results, families, attributions = [], [], []

for i, day in enumerate(DAYS):

    d = df[df["day"] == day]
    y = d["y"].to_numpy()

    pred_frozen = frozen.predict(d[FEATURES])
    score_frozen = attack_score(frozen, d[FEATURES])
    retrained = frozen
    pred_retrained, score_retrained = pred_frozen, score_frozen

    if i > 0:
        history = df[df["day"].isin(DAYS[:i])]
        if len(history) > RETRAIN_CAP:
            history = history.sample(RETRAIN_CAP, random_state=SEED)
        history = pd.concat(
            [unsw[FEATURES + ["y"]], history[FEATURES + ["y"]]],
            ignore_index=True
        )
        retrained = build_model(MODEL, TRAIN_CONFIG, SEED).fit(
            history[FEATURES], history["y"]
        )
        pred_retrained = retrained.predict(d[FEATURES])
        score_retrained = attack_score(retrained, d[FEATURES])

    row = {"day": day, "flows": len(d), "attack_%": 100 * y.mean()}
    row.update({
        f"frozen_{k}": v
        for k, v in rates(y, pred_frozen, score_frozen).items()
    })
    row.update({
        f"retrained_{k}": v
        for k, v in rates(y, pred_retrained, score_retrained).items()
    })
    results.append(row)

    attacks = d.assign(
        frozen=pred_frozen, retrained=pred_retrained
    )[y == 1]
    for family, g in attacks.groupby("family"):
        families.append({
            "day": day,
            "family": family,
            "flows": len(g),
            "recall_frozen": g["frozen"].mean(),
            "recall_retrained": g["retrained"].mean(),
        })

    # How much each feature weighs in the scores of the day: mean
    # absolute attribution over a sample of the flows.
    explained = d[FEATURES].sample(
        min(EXPLAIN_SAMPLE, len(d)), random_state=SEED
    )
    for version, model in (("frozen", frozen), ("retrained", retrained)):
        attributions.append({
            "day": day,
            "version": version,
            **explain(MODEL, model, explained).abs().mean().to_dict(),
        })

    print(
        f"{day:%d %b}: MCC frozen {row['frozen_mcc']:.2f}, "
        f"retrained {row['retrained_mcc']:.2f}",
        flush=True
    )

results = pd.DataFrame(results)
families = pd.DataFrame(families)
attributions = pd.DataFrame(attributions)


# ============================================================
# 5. DRIFT SIGNAL WITHOUT LABELS (PSI)
# ============================================================

# Highest feature PSI between the traffic of the day and
# two references: the UNSW training data and the previous day.

def psi(ref, cur, bins=10, eps=1e-4):
    """Population Stability Index of one feature, bins = deciles of the reference."""
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2 or len(cur) == 0:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), eps, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def max_psi(ref, cur):
    values = pd.Series({
        f: psi(ref[f].to_numpy(), cur[f].to_numpy()) for f in FEATURES
    })
    return values.max(), values.idxmax()


def sample(d):
    return d.sample(min(PSI_SAMPLE, len(d)), random_state=SEED)


drift = []

for i, day in enumerate(DAYS):

    today = df[df["day"] == day]
    seen = set(df.loc[df["day"].isin(DAYS[:i]) & (df["y"] == 1), "family"])

    row = {
        "day": day,
        "new_family": bool(
            set(today.loc[today["y"] == 1, "family"]) - seen
        ),
    }
    row["psi_vs_unsw"], row["top_feature_unsw"] = max_psi(
        sample(unsw), today
    )
    if i > 0:
        previous = df[df["day"] == DAYS[i - 1]]
        (row["psi_vs_previous_day"],
         row["top_feature_previous_day"]) = max_psi(sample(previous), today)

    drift.append(row)

drift = pd.DataFrame(drift)


# ============================================================
# 6. SAVE RESULTS
# ============================================================

day_kind = (
    df[df["y"] == 1]
    .groupby("day")["family"]
    .agg(lambda s: " + ".join(sorted({kind(f) for f in s})))
)

days = results.merge(drift, on="day")
days["attacks"] = [day_kind.get(d, "no attack") for d in days["day"]]
days["day"] = days["day"].dt.strftime("%Y-%m-%d")
days.to_csv(OUTPUT_DIR / "days.csv", index=False)

families["day"] = families["day"].dt.strftime("%Y-%m-%d")
families.to_csv(OUTPUT_DIR / "families.csv", index=False)

attributions["day"] = attributions["day"].dt.strftime("%Y-%m-%d")
attributions.to_csv(OUTPUT_DIR / "attributions.csv", index=False)

# Key figures, compared across iterations.
# The retrained model only differs from the frozen one from
# the second day on, so its figures start there.
later = days.iloc[1:]
new_days = later[later["new_family"]]
control = later[later["attacks"] == "no attack"]

summary = {
    "unsw_test": unsw_test,
    "days": len(days),
    "frozen": {
        "mean_mcc": float(days["frozen_mcc"].mean()),
        "mean_false_positive_%": float(
            days["frozen_false_positive_%"].mean()
        ),
    },
    "retrained": {
        "mean_mcc": float(later["retrained_mcc"].mean()),
        "mean_mcc_new_family_days": float(new_days["retrained_mcc"].mean()),
        "mean_false_positive_%": float(
            later["retrained_false_positive_%"].mean()
        ),
    },
    "psi_vs_previous_day": {
        "new_family_days": len(new_days),
        "alerts_on_new_family_days": int(
            (new_days["psi_vs_previous_day"] > PSI_ALERT).sum()
        ),
        "alerts_on_control_days": int(
            (control["psi_vs_previous_day"] > PSI_ALERT).sum()
        ),
    },
}

with open(OUTPUT_DIR / "summary.json", "w") as file:
    json.dump(summary, file, indent=2)

print("\nSummary:")
print(json.dumps(summary, indent=2))
print("\nDrift replay completed successfully!")
print("Results saved in:", OUTPUT_DIR)
