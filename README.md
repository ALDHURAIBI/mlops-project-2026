# Network intrusion detection with drift monitoring

MLOps project 2026 (TSM-MachLeData). A binary IDS (benign / attack) trained on the NetFlow records of
NF-UNSW-NB15-v3, then replayed day by day on NF-CICIDS2018-v3 to measure drift and test retraining.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
dvc pull                      # data and models from the GCS bucket
```

## Pipeline

`dvc repro` runs the stages of `dvc.yaml`, with the settings of `params.yaml`:

- `prepare`: sample of NF-UNSW-NB15-v3, 38 flow features, train / val / test split
- `train`, `evaluate_challenger`: the challenger, the model chosen in `params.yaml` (`model`), code in
  `src/models/<model>.py`; written to `models/challenger/`, results in `evaluation/challenger/`
- `compare`: the challenger and the champion (`models/champion/` on `main`, the deployed model) scored on the same
  test data; the better one is copied to `models/champion/` (the challenger needs `predict_proba` to be served).
  Result in `evaluation/compare.json`. Always reruns, as `main` can change
- `evaluate_champion`: the champion on the test data, results in `evaluation/champion/`; it only reruns when the
  champion changes
- `package`: exports the champion for BentoML; it only reruns when the champion changes

```bash
dvc metrics show                                      # challenger, champion and their comparison
dvc metrics diff main                                 # what changed compared with main
dvc exp run evaluate_challenger -S model=autoencoder  # try another model, without changing params.yaml
dvc exp show                                          # compare the runs
```

## Experiments

Each experiment has its own `dvc.yaml`, separate from the main pipeline:

- `experiments/replay_cicids2018/`: NF-CICIDS2018-v3 replayed day by day, model frozen vs retrained every night, for
  the models listed in its `config.yaml` (random forest about 5 min). Results in `results/<model>/`, plotted by
  notebooks 02 and 03; `attributions.csv` holds the mean attribution of each feature per day. Three versions of each
  model: `frozen`, `retrained` every night, and `on_alert`, retrained only after a drift alert (PSI or attribution
  drift vs the previous day above `psi_alert` / `attribution_alert`; the attribution drift compares the same model on
  both days). `summary.json` counts the alerts of each signal on the days with a new attack family and on the control
  day, and the retrainings and MCC of each policy.

## Explanations

Each model file of `src/models/` has an `explain(model, X)` with the method that suits it: TreeSHAP (random forest),
linear SHAP (logistic regression), Integrated Gradients on the reconstruction error (autoencoder). One entry point
for all of them, outside the API:

```python
from models import explain, top_features
attributions = explain("random_forest", model, X)   # one row per flow, one column per feature
top_features(attributions)                          # the 3 features that raised each attack score most
```

## Make

```bash
make challenge    # dvc repro: train the challenger, compare it with the champion, package the champion
                  # (also: make)
make replay       # replay of the models whose code or settings changed
dvc metrics show  # all results, including each replayed model on the UNSW test data
```

Only what changed is rerun. Without `make` (Windows): `dvc repro`, and `dvc repro experiments/replay_cicids2018/dvc.yaml`.

## API and CI

```bash
cd src && bentoml serve serve:NetworkIntrusionService    # POST /predict on port 3000
```

Work on a branch, open a pull request to `dev`, then from `dev` to `main`. Before a pull request, run `make`,
commit `dvc.lock` and `evaluation/`, then `dvc push`. GitHub Actions checks every pull request; on a pull request to
`main` it also checks that the committed pipeline results match the code (`dvc status`) and reruns `compare` against
the current `main`, which must keep the same champion. Each merge into `main` builds and publishes the Docker image of
the champion, and creates a release when the pull request has a `release:major`, `release:minor` or `release:patch`
label.
