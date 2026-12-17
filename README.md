# Network intrusion detection with drift monitoring

MLOps project 2026 (TSM-MachLeData). A binary IDS (benign / attack) trained on the NetFlow records of
NF-UNSW-NB15-v3, then replayed day by day on NF-CICIDS2018-v3 to measure drift and test retraining.
The deployed model (since v0.3.0) is the semi-supervised autoencoder (`src/models/semi_autoencoder.py`), the best one
on the CIC replay; the random forest was deployed until v0.2.0.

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
  Result in `evaluation/compare.json`. Always reruns, as `main` can change. Changing the kind of model is a decision
  of the team: when `compare.switch_to` names the challenger's model and the champion is another one, the challenger
  is promoted whatever its test MCC (the test data has no new attack family; the replay decided), then the usual rule
  applies again
- `evaluate_champion`: the champion on the test data, results in `evaluation/champion/`; it only reruns when the
  champion changes
- `package`: exports the champion for BentoML; it only reruns when the champion changes

```bash
dvc metrics show                                      # challenger, champion and their comparison
dvc metrics diff main                                 # what changed compared with main
dvc exp run evaluate_challenger -S model=autoencoder  # try another model, without changing params.yaml
dvc exp show                                          # compare the runs
```

## Continual learning

The SOC console ([ids-soc-dashboard](https://github.com/nathan-heig/ids-soc-dashboard)) replays CIC days through the
API and exports each day once labelled (`<day>.parquet`: features, `Label`, `Attack`). Copy them to `data/feedback/`,
then:

```bash
make retrain      # dvc add data/feedback, then dvc repro
```

`prepare` adds each labelled day to the train / validation / test data (`prepare.feedback_per_day` flows per day,
column `source`). `compare` then promotes the challenger only if its MCC on the newest labelled day (the new attack
family) is at least the champion's and it loses at most `compare.tolerance` of MCC on the rest (UNSW and older days).
Commit `data/feedback.dvc`, `dvc.lock` and `evaluation/`, `dvc push`, and open the pull request: its CI summary shows the
comparison, and merging it with a release label deploys the new champion.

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

## API

The champion is served by BentoML (`src/serve.py`). Three endpoints, all `POST` with JSON, a flow being a dict of the
model features (`null` for a missing value):

| Endpoint | Body | Answer |
|---|---|---|
| `/predict` | `{"flows": [...]}` | `model_version`, `attack` (0/1) and `probability` of each flow: an attack score in [0, 1]; for the autoencoders, their error `e` mapped to `e / (e + threshold)`, 0.5 at the threshold |
| `/explain` | `{"flows": [...]}` | `contributions`: attribution of each feature for each flow (SHAP, or Integrated Gradients for the autoencoders) |
| `/info` | `{}` | `model_version`, `model`, `features`, `reference` (training profile for the drift monitoring) |

`/predict` never computes explanations, so it stays fast; the SOC console
([ids-soc-dashboard](https://github.com/nathan-heig/ids-soc-dashboard)) asks `/explain` for the alerts an analyst opens,
and for a sample of each day (attribution drift). `reference` is written by `train.py` (`reference.json`, see
`src/reference.py`) and follows the model to the champion.

```bash
bentoml models import models/champion/network_intrusion_classifier.bentomodel
cd src && bentoml serve serve:NetworkIntrusionService    # http://localhost:3000
curl -X POST localhost:3000/info -H 'content-type: application/json' -d '{}'
```

In the cloud the API runs on Cloud Run (service `ids-api`). A push to main deploys the new image as a candidate
revision with no traffic, checks `/readyz` and a few predictions on its own URL (`tests/test_cloud_api.py`, samples from
`tests/generate_test_samples.py`), and only then moves 100 % of the traffic to it. Each predicted flow is logged as one
JSON line (Cloud Logging). `python tests/replay_traffic.py <URL> [n]` sends `n` test flows to a deployed API.

## Tests and CI

```bash
pytest          # models, comparison, reference profile, API (small model in a temporary BentoML store)
```

Work on a branch, open a pull request to `dev`, then from `dev` to `main`. Before a pull request, run `make`,
commit `dvc.lock` and `evaluation/`, then `dvc push`. GitHub Actions checks every pull request; on a pull request to
`main` it also checks that the committed pipeline results match the code (`dvc status`) and reruns `compare` against
the current `main`, which must keep the same champion. Each merge into `main` builds and publishes the Docker image of
the champion, and creates a release when the pull request has a `release:major`, `release:minor` or `release:patch`
label.
