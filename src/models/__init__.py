"""
Model definitions of the project, one file per model.

    dummy.py                 most frequent class (lower bound)
    logistic_regression.py   linear baseline
    random_forest.py         supervised baseline (deployed until v0.2)
    autoencoder.py           anomaly detector trained on benign flows
    semi_autoencoder.py      autoencoder that also pushes the labelled
                             attacks away (deployed model)
    base.py                  interface of the custom models

Each file defines NAME, build(config, seed) and explain(model, X),
the attribution method that suits the model. The pipeline trains
the model chosen in params.yaml (model) and only depends on its
file: changing another model reruns nothing. To add a model: a new
file here and its settings under train in params.yaml.

Every model follows the scikit-learn interface: fit(X, y), then
predict(X) with 1 = attack and 0 = benign.

This folder holds code. The trained model (challenger) is written
by train.py to models/challenger/ at the project root, tracked by
DVC; compare.py copies the better of it and the deployed model to
models/champion/.
"""

import importlib

import pandas as pd


def load(name):
    """Module src/models/<name>.py."""
    return importlib.import_module(f"{__name__}.{name}")


def build_model(name, train_config, seed):
    """Untrained model, with its settings from params.yaml (train.<name>)."""
    return load(name).build(train_config[name], seed)


def display_name(name):
    return load(name).NAME


def attack_score(model, X):
    """Attack score per flow: probability of the attack class for the
    scikit-learn models, reconstruction error for the autoencoder."""
    if hasattr(model, "attack_score"):
        return model.attack_score(X)
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def attack_probability(model, X):
    """Attack score in [0, 1] returned by the API: predict_proba of
    the attack class (for the autoencoders, their error mapped to
    [0, 1], 0.5 at the threshold: base.py)."""
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def explain(name, model, X):
    """Contribution of each feature to the attack score of each flow
    (positive: pushes towards attack), with the method of the model
    (explain() in src/models/<name>.py: TreeSHAP, linear SHAP,
    Integrated Gradients). One row per flow, one column per feature."""
    X = pd.DataFrame(X)
    values = load(name).explain(model, X)
    return pd.DataFrame(values, index=X.index, columns=X.columns)


def top_features(attributions, k=3):
    """The k features that raised the attack score of each flow the
    most, for the alerts shown to the SOC."""
    return attributions.apply(lambda row: list(row.nlargest(k).index), axis=1)
