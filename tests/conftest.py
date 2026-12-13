"""Shared fixtures. The code under test lives in src/ (scripts and the
models package), as when DVC or BentoML run it."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

FEATURES = ["IN_PKTS", "OUT_PKTS", "TCP_FLAGS", "FLOW_DURATION_MILLISECONDS"]


def make_flows():
    """Small synthetic flows: attacks have more packets and other flags."""
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.3).astype(int)
    X = pd.DataFrame({
        "IN_PKTS": rng.poisson(5 + 40 * y),
        "OUT_PKTS": rng.poisson(5 + 2 * y),
        "TCP_FLAGS": np.where(y == 1, 2, 27) + rng.integers(0, 2, n),
        "FLOW_DURATION_MILLISECONDS": rng.exponential(100, n),
    }).astype("float64")
    X.iloc[0, 3] = np.nan   # missing values happen (infinite rates)
    return X, pd.Series(y, name="Label")


@pytest.fixture
def flows():
    return make_flows()
