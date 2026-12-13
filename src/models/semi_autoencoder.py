"""
semi_autoencoder.py — Network Intrusion Detection
MLOps Project 2026

Semi-supervised autoencoder (PyTorch): the autoencoder of
autoencoder.py, which also uses the labelled attacks.

It learns to reconstruct benign flows well AND to reconstruct the
labelled attacks badly, so the attacks it has seen get a high error
(the plain autoencoder ignores them), while a new family that does
not look like benign traffic still gets a high error.

Loss, as in Deep SAD (Ruff et al., "Deep Semi-Supervised Anomaly
Detection", ICLR 2020), with the reconstruction error e of a flow:
    benign flows:   e                 (pulled towards 0)
    attack flows:   eta / (e + 1e-6)  (pushed away; bounded, unlike -e)

Training: the benign flows as in autoencoder.py (70 % train, 10 %
early stopping, 20 % held out for the threshold), plus up to
attack_cap labelled attacks (90 % train, 10 % early stopping). The
threshold is set on held-out benign flows only, the same rule as
the plain autoencoder: a share false_positive_target of them is
flagged. Without labelled attacks it is the plain autoencoder.
Settings: params.yaml, train.semi_autoencoder.
"""

import copy

import numpy as np
import pandas as pd
import torch

from sklearn.preprocessing import StandardScaler

from .autoencoder import BATCH_SIZE, LEARNING_RATE, MIN_IMPROVEMENT, PATIENCE
from .autoencoder import Autoencoder, Network
from .autoencoder import explain as autoencoder_explain

NAME = "Semi-supervised autoencoder"

EPS = 1e-6


class SemiSupervisedAutoencoder(Autoencoder):

    def __init__(self, hidden=32, code_size=8, max_epochs=200,
                 train_cap=200_000, attack_cap=100_000, eta=1.0,
                 false_positive_target=0.01, random_state=42):
        super().__init__(hidden=hidden, code_size=code_size, max_epochs=max_epochs,
                         train_cap=train_cap,
                         false_positive_target=false_positive_target,
                         random_state=random_state)
        self.attack_cap = attack_cap
        self.eta = eta

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        y = np.zeros(len(X), dtype=int) if y is None else np.asarray(y)
        benign = X[y == 0].sample(min(self.train_cap, int((y == 0).sum())),
                                  random_state=self.random_state)
        attacks = X[y == 1].sample(min(self.attack_cap, int((y == 1).sum())),
                                   random_state=self.random_state)
        n, m = len(benign), len(attacks)
        train = benign.iloc[:int(0.7 * n)]
        val = benign.iloc[int(0.7 * n):int(0.8 * n)]
        held_out = benign.iloc[int(0.8 * n):]

        self.scaler_ = StandardScaler().fit(self._prepare(train))
        torch.manual_seed(self.random_state)
        self.net_ = Network(X.shape[1], self.hidden, self.code_size)
        self.attacks_used_ = m
        self._train_semi(self._tensor(train), self._tensor(val),
                         self._tensor(attacks.iloc[:int(0.9 * m)]),
                         self._tensor(attacks.iloc[int(0.9 * m):]))

        self.threshold_ = np.quantile(self.attack_score(held_out),
                                      1 - self.false_positive_target)
        return self

    def _loss(self, x_benign, x_attack):
        error = ((self.net_(x_benign) - x_benign) ** 2).mean()
        if len(x_attack) == 0:
            return error
        attack_error = ((self.net_(x_attack) - x_attack) ** 2).mean(dim=1)
        return error + self.eta * (1.0 / (attack_error + EPS)).mean()

    def _train_semi(self, x_train, x_val, a_train, a_val):
        """Adam on the semi-supervised loss, with early stopping on the
        same loss over the validation flows (benign and attacks)."""
        optimizer = torch.optim.Adam(self.net_.parameters(), lr=LEARNING_RATE)
        shuffle = torch.Generator().manual_seed(self.random_state)
        best, waited = np.inf, 0
        best_weights = copy.deepcopy(self.net_.state_dict())
        attack_batch = BATCH_SIZE // 4

        for epoch in range(self.max_epochs):
            self.epochs_ = epoch + 1
            order = torch.randperm(len(x_train), generator=shuffle)
            for batch in order.split(BATCH_SIZE):
                if len(a_train):
                    pick = torch.randint(len(a_train), (attack_batch,), generator=shuffle)
                    x_attack = a_train[pick]
                else:
                    x_attack = a_train
                loss = self._loss(x_train[batch], x_attack)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            with torch.no_grad():
                score = float(self._loss(x_val, a_val))
            if score < best - MIN_IMPROVEMENT:
                best, waited = score, 0
                best_weights = copy.deepcopy(self.net_.state_dict())
            else:
                waited += 1
                if waited == PATIENCE:
                    break

        self.net_.load_state_dict(best_weights)


def build(config, seed):
    return SemiSupervisedAutoencoder(
        hidden=int(config["hidden"]),
        code_size=int(config["code_size"]),
        max_epochs=int(config["max_epochs"]),
        train_cap=int(config["train_cap"]),
        attack_cap=int(config["attack_cap"]),
        eta=float(config["eta"]),
        false_positive_target=float(config["false_positive_target"]),
        random_state=seed
    )


def explain(model, X):
    """Integrated Gradients of the reconstruction error, as for the
    plain autoencoder (same network, same attack score)."""
    return autoencoder_explain(model, X)
