import numpy as np
import pytest

from models import build_model
from reference import build_reference, feature_bins
from test_models import SETTINGS


def test_bins_cover_all_flows(flows):
    X, _ = flows
    profile = feature_bins(X, seed=0)
    for name, bins in profile.items():
        assert bins["edges"] == sorted(bins["edges"])
        assert len(bins["shares"]) == len(bins["edges"]) + 1
        assert sum(bins["shares"]) == pytest.approx(1)


def test_reference_of_a_model(flows):
    X, y = flows
    model = build_model("random_forest", SETTINGS, seed=1).fit(X, y)
    reference = build_reference("random_forest", model, X, X, seed=0)
    assert set(reference) == {"features", "flagged_%", "attribution"}
    assert 0 <= reference["flagged_%"] <= 100
    assert sum(reference["attribution"].values()) == pytest.approx(1)
    assert np.isclose(reference["flagged_%"], 100 * model.predict(X).mean())
