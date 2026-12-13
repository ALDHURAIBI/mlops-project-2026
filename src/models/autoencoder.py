"""
autoencoder.py — Network Intrusion Detection
MLOps Project 2026

Autoencoder, an anomaly detector (PyTorch).

It learns to reconstruct benign flows only; the attack score is
the reconstruction error. It can flag an attack family it has
never seen, but it also flags unusual benign traffic.

Network: the encoder compresses a flow (38 features) to a code of
code_size values, the decoder rebuilds the flow from the code.
Both are trained together on the reconstruction error.

Training: up to train_cap benign flows, split into
    70 % to train the network,
    10 % to stop training when their error stops improving,
    20 % held out to set the threshold so that a share
         false_positive_target of them is flagged.
Settings: params.yaml, train.autoencoder.
"""

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from sklearn.preprocessing import StandardScaler

from .base import Detector

NAME = "Autoencoder"

BATCH_SIZE = 512
LEARNING_RATE = 1e-3
PATIENCE = 5             # epochs without improvement before stopping
MIN_IMPROVEMENT = 1e-4   # smaller decrease of the error = no improvement


class Network(nn.Module):

    def __init__(self, n_features, hidden, code_size):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, code_size)
        )
        self.decoder = nn.Sequential(
            nn.Linear(code_size, hidden), nn.ReLU(),
            nn.Linear(hidden, n_features)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class Autoencoder(Detector):

    def __init__(self, hidden=32, code_size=8, max_epochs=200,
                 train_cap=200_000, false_positive_target=0.01,
                 random_state=42):
        self.hidden = hidden
        self.code_size = code_size
        self.max_epochs = max_epochs
        self.train_cap = train_cap
        self.false_positive_target = false_positive_target
        self.random_state = random_state

    def _prepare(self, X):
        # Rates can be infinite (NaN after prepare.py) or missing.
        x = np.nan_to_num(np.asarray(X, dtype="float64"))
        return np.log1p(np.clip(x, 0, None))

    def _tensor(self, X):
        """Flows as a standardized tensor of shape (flows, features)."""
        z = self.scaler_.transform(self._prepare(X))
        return torch.tensor(z, dtype=torch.float32)

    def _errors(self, x):
        """Mean squared reconstruction error of each flow."""
        with torch.no_grad():
            return ((self.net_(x) - x) ** 2).mean(dim=1).numpy()

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        benign = X if y is None else X[np.asarray(y) == 0]
        benign = benign.sample(
            min(self.train_cap, len(benign)),
            random_state=self.random_state
        )
        n = len(benign)
        train = benign.iloc[:int(0.7 * n)]
        val = benign.iloc[int(0.7 * n):int(0.8 * n)]
        held_out = benign.iloc[int(0.8 * n):]

        self.scaler_ = StandardScaler().fit(self._prepare(train))
        torch.manual_seed(self.random_state)
        self.net_ = Network(X.shape[1], self.hidden, self.code_size)
        self._train(self._tensor(train), self._tensor(val))

        self.threshold_ = np.quantile(
            self.attack_score(held_out),
            1 - self.false_positive_target
        )
        return self

    def _train(self, x_train, x_val):
        """Adam on the reconstruction error, with early stopping on x_val."""
        optimizer = torch.optim.Adam(self.net_.parameters(), lr=LEARNING_RATE)
        shuffle = torch.Generator().manual_seed(self.random_state)
        best_error, waited = np.inf, 0
        best_weights = copy.deepcopy(self.net_.state_dict())

        for epoch in range(self.max_epochs):
            self.epochs_ = epoch + 1
            order = torch.randperm(len(x_train), generator=shuffle)
            for batch in order.split(BATCH_SIZE):
                x = x_train[batch]
                loss = ((self.net_(x) - x) ** 2).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            error = self._errors(x_val).mean()
            if error < best_error - MIN_IMPROVEMENT:
                best_error, waited = error, 0
                best_weights = copy.deepcopy(self.net_.state_dict())
            else:
                waited += 1
                if waited == PATIENCE:
                    break

        self.net_.load_state_dict(best_weights)

    def attack_score(self, X):
        return self._errors(self._tensor(X))

    # Saved (joblib) with the weights as numpy arrays: a pickled torch
    # tensor holds its memory address, so the same model would give a
    # different file at each run and DVC would rerun the next stages.
    def __getstate__(self):
        state = dict(super().__getstate__())
        if "net_" in state:
            state["net_"] = {
                name: w.numpy() for name, w in self.net_.state_dict().items()
            }
        return state

    def __setstate__(self, state):
        state = dict(state)
        weights = state.pop("net_", None)
        super().__setstate__(state)
        if weights is not None:
            self.net_ = Network(
                len(self.feature_names_in_), self.hidden, self.code_size
            )
            self.net_.load_state_dict(
                {name: torch.from_numpy(w) for name, w in weights.items()}
            )


def build(config, seed):
    return Autoencoder(
        hidden=int(config["hidden"]),
        code_size=int(config["code_size"]),
        max_epochs=int(config["max_epochs"]),
        train_cap=int(config["train_cap"]),
        false_positive_target=float(config["false_positive_target"]),
        random_state=seed
    )


def explain(model, X):
    """Integrated Gradients of the attack score (reconstruction
    error), from the mean benign flow (0 once standardized), in the
    standardized log space where the network works. 200 steps:
    the attributions add up to the score within 1 %."""
    from captum.attr import IntegratedGradients  # only needed to explain

    def score(x):
        return ((model.net_(x) - x) ** 2).mean(dim=1)

    z = model._tensor(X)
    attributions = IntegratedGradients(score).attribute(
        z, baselines=torch.zeros_like(z), n_steps=200,
        internal_batch_size=4096
    )
    return attributions.detach().numpy()
