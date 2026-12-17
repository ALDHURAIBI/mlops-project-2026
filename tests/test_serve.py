"""The BentoML service, with a small model saved in a temporary
BentoML store (no network, no DVC data needed)."""

import importlib
import sys

import numpy as np
import pytest

import bentoml
from bentoml._internal.configuration.containers import BentoMLContainer
from bentoml.exceptions import UnprocessableEntity

from conftest import FEATURES, make_flows
from models import build_model
from reference import build_reference
from test_models import SETTINGS


@pytest.fixture(scope="module", params=["random_forest", "semi_autoencoder"])
def service(request, tmp_path_factory):
    # Model store in a temporary folder, not ~/bentoml.
    name = request.param
    home = tmp_path_factory.mktemp(f"bentoml-{name}")
    BentoMLContainer.bentoml_home.set(str(home))

    X, y = make_flows()
    model = build_model(name, SETTINGS, seed=1).fit(X, y)
    bentoml.sklearn.save_model(
        "network_intrusion_classifier", model,
        metadata={"model": name, "selected_model": name,
                  "feature_columns": FEATURES},
        custom_objects={"reference": build_reference(name, model, X, X, 0)},
    )
    sys.modules.pop("serve", None)
    serve = importlib.import_module("serve")
    yield serve.NetworkIntrusionService.inner(), X


def flow(X, i):
    return {k: (None if np.isnan(v) else float(v)) for k, v in X.iloc[i].items()}


def test_predict(service):
    svc, X = service
    response = svc.predict([flow(X, i) for i in range(10)])
    assert response["model_version"].startswith("network_intrusion_classifier:")
    assert len(response["attack"]) == len(response["probability"]) == 10
    assert set(response["attack"]) <= {0, 1}
    assert all(0 <= p <= 1 for p in response["probability"])


def test_missing_feature_is_rejected(service):
    svc, X = service
    broken = flow(X, 1)
    broken.pop("IN_PKTS")
    with pytest.raises(UnprocessableEntity):
        svc.predict([broken])


def test_explain_gives_every_feature(service):
    svc, X = service
    response = svc.explain([flow(X, i) for i in range(3)])
    assert len(response["contributions"]) == 3
    assert set(response["contributions"][0]) == set(FEATURES)


def test_info_has_the_drift_reference(service):
    svc, _ = service
    info = svc.info()
    assert info["features"] == FEATURES
    assert set(info["reference"]) == {"features", "flagged_%", "attribution"}
