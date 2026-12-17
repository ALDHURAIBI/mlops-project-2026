"""Seed check (13 Dec): plain vs semi-supervised autoencoder, retrained on UNSW + the
past CIC days as in replay.py, MCC on four key days for seeds 1, 2, 3, 42.
Usage: python seed_check.py results/"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq, yaml
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from models import build_model
from sklearn.metrics import matthews_corrcoef
P = yaml.safe_load(open(ROOT / "params.yaml")); C = yaml.safe_load(open(ROOT / "experiments/replay_cicids2018/config.yaml"))
FEATURES = json.load(open(ROOT / "data/prepared/feature_columns.json"))
rng = np.random.default_rng(int(P["prepare"]["seed"])); parts = []
for b in pq.ParquetFile(ROOT / "data/raw/NF-CICIDS2018-v3.parquet").iter_batches(batch_size=1_000_000, columns=FEATURES + ["FLOW_START_MILLISECONDS", "Label"]):
    p = b.to_pandas(); parts.append(p[rng.random(len(p)) < C["sample_fraction"]])
df = pd.concat(parts, ignore_index=True); df[FEATURES] = df[FEATURES].astype("float32")
df["y"] = df["Label"].astype(int); df["day"] = pd.to_datetime(df["FLOW_START_MILLISECONDS"], unit="ms").dt.normalize()
per = df.groupby("day").size(); DAYS = per.index[per >= C["min_flows_per_day"]].tolist()
tr = pd.read_csv(ROOT / "data/prepared/train.csv"); va = pd.read_csv(ROOT / "data/prepared/val.csv")
unsw = pd.concat([tr, va], ignore_index=True).rename(columns={"Label": "y"}); unsw[FEATURES] = unsw[FEATURES].astype("float32")
out = []
for day in ["2018-02-16", "2018-02-20", "2018-03-01", "2018-03-02"]:
    i = DAYS.index(pd.Timestamp(day)); d = df[df["day"] == DAYS[i]]
    hist = df[df["day"].isin(DAYS[:i])]
    if len(hist) > C["retrain_cap"]: hist = hist.sample(C["retrain_cap"], random_state=42)
    hist = pd.concat([unsw[FEATURES + ["y"]], hist[FEATURES + ["y"]]], ignore_index=True)
    for name in ["autoencoder", "semi_autoencoder"]:
        for seed in [1, 2, 3, 42]:
            t = time.time(); m = build_model(name, P["train"], seed).fit(hist[FEATURES], hist["y"])
            mcc = matthews_corrcoef(d["y"], m.predict(d[FEATURES]))
            out.append((day, name, seed, round(mcc, 3))); print(day, name, seed, round(mcc, 3), f"{time.time()-t:.0f}s", flush=True)
pd.DataFrame(out, columns=["day", "model", "seed", "mcc"]).to_csv(Path(sys.argv[1]) / "seed_check.csv", index=False)
