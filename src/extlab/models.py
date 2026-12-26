"""Mô hình victim (phía chủ API) và surrogate (phía kẻ tấn công)."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def make_victim(kind: str, seed: int):
    if kind == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=seed))
    if kind == "rf":
        return RandomForestClassifier(n_estimators=100, random_state=seed)
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    raise ValueError(kind)


SURROGATES = ("lr", "dt", "mlp", "mlp_soft")


class Surrogate:
    """Bao các họ surrogate. ``mlp_soft`` hồi quy trên xác suất (chưng cất mềm),
    chỉ có ý nghĩa khi API trả xác suất."""

    def __init__(self, kind: str, n_classes: int, seed: int):
        self.kind, self.C, self.seed = kind, n_classes, seed
        self.const = None

    def fit(self, X: np.ndarray, out: np.ndarray) -> "Surrogate":
        soft = out if out.ndim == 2 else None
        y = out.argmax(1) if soft is not None else out.astype(int)
        if self.kind == "mlp_soft":
            T = soft if soft is not None else np.eye(self.C)[y]
            self.m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,), max_iter=600, random_state=self.seed))
            self.m.fit(X, T)
            return self
        if np.unique(y).size < 2:
            self.const = int(y[0])
            return self
        if self.kind == "lr":
            self.m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        elif self.kind == "dt":
            self.m = DecisionTreeClassifier(random_state=self.seed)
        elif self.kind == "mlp":
            self.m = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=self.seed))
        else:
            raise ValueError(self.kind)
        self.m.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.const is not None:
            return np.full(len(X), self.const)
        if self.kind == "mlp_soft":
            return self.m.predict(X).argmax(1)
        return self.m.predict(X)

    def proba(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        if self.const is not None:
            P = np.zeros((n, self.C))
            P[:, self.const] = 1
            return P
        if self.kind == "mlp_soft":
            P = np.clip(self.m.predict(X), 1e-6, None)
            return P / P.sum(1, keepdims=True)
        P = np.zeros((n, self.C))
        P[:, self.m.classes_] = self.m.predict_proba(X)
        return P
