import numpy as np
import pytest

from models import attack_probability, attack_score, build_model, explain, top_features

SETTINGS = {
    "dummy": {"strategy": "most_frequent"},
    "logistic_regression": {"max_iter": 500, "class_weight": "balanced"},
    "random_forest": {"n_estimators": 20, "max_depth": 4, "min_samples_leaf": 2,
                      "class_weight": "balanced_subsample"},
    "autoencoder": {"hidden": 8, "code_size": 2, "max_epochs": 5, "train_cap": 1000,
                    "false_positive_target": 0.05},
    "semi_autoencoder": {"hidden": 8, "code_size": 2, "max_epochs": 5, "train_cap": 1000,
                         "attack_cap": 500, "eta": 1.0, "false_positive_target": 0.05},
}


@pytest.mark.parametrize("name", SETTINGS)
def test_every_model_predicts_and_explains(name, flows):
    X, y = flows
    model = build_model(name, SETTINGS, seed=1).fit(X, y)

    pred = model.predict(X)
    assert set(np.unique(pred)) <= {0, 1}
    assert len(attack_score(model, X)) == len(X)

    attributions = explain(name, model, X.head(20))
    assert attributions.shape == (20, X.shape[1])
    assert list(attributions.columns) == list(X.columns)
    assert np.isfinite(attributions.to_numpy()).all()


@pytest.mark.parametrize("name", SETTINGS)
def test_api_score_is_in_0_1_and_agrees_with_predict(name, flows):
    """The API returns attack_probability: for the autoencoders, their
    error mapped to [0, 1], above 0.5 exactly when predict() flags."""
    X, y = flows
    model = build_model(name, SETTINGS, seed=1).fit(X, y)
    score = attack_probability(model, X)
    assert ((score >= 0) & (score <= 1)).all()
    if "autoencoder" in name:
        assert ((score > 0.5).astype(int) == model.predict(X)).all()


def test_random_forest_learns_the_toy_data(flows):
    X, y = flows
    model = build_model("random_forest", SETTINGS, seed=1).fit(X, y)
    assert (model.predict(X) == y).mean() > 0.95


def test_top_features_are_the_largest_contributions(flows):
    X, y = flows
    model = build_model("random_forest", SETTINGS, seed=1).fit(X, y)
    attributions = explain("random_forest", model, X.head(5))
    top = top_features(attributions, k=2)
    for i, names in top.items():
        assert names == list(attributions.loc[i].nlargest(2).index)


def test_semi_autoencoder_pushes_the_labelled_attacks_away(flows):
    """Trained with the attacks, it gives them a higher error than the
    plain autoencoder does, relative to the benign flows."""
    X, y = flows
    ratio = {}
    for name in ("autoencoder", "semi_autoencoder"):
        settings = {**SETTINGS, name: {**SETTINGS[name], "max_epochs": 30}}
        score = attack_score(build_model(name, settings, seed=1).fit(X, y), X)
        ratio[name] = score[y == 1].mean() / score[y == 0].mean()
    assert ratio["semi_autoencoder"] > ratio["autoencoder"]
