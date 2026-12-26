"""Tái lập có chọn lọc các phát biểu định lượng của Tramèr et al. (USENIX Security 2016),
"Stealing Machine Learning Models via Prediction APIs", trên API tự dựng của nhóm.

Thiết lập bám theo bài: đặc trưng co về [-1,1], chia 70/30, victim là hồi quy logistic,
truy vấn ngẫu nhiên đều trong [-1,1]^d (không thích nghi) cho equation-solving, đo R_test, R_unif, TV.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from .data import load_prepared


class Victim:
    """Hồi quy logistic (đa lớp softmax) với đầu vào [-1,1]^d, dùng làm API đích."""

    def __init__(self, dataset: str, seed: int, C: float = 1.0, data_dir: str = "data/derived"):
        X, y = load_prepared(dataset, data_dir)
        rng = X.max(0) - X.min(0)
        Xs = 2 * (X - X.min(0)) / np.where(rng == 0, 1.0, rng) - 1
        Xs[:, rng == 0] = 0.0
        self.Xtr, self.Xte, self.ytr, self.yte = train_test_split(Xs, y, test_size=0.3, stratify=y, random_state=seed)
        self.model = LogisticRegression(C=C, max_iter=5000).fit(self.Xtr, self.ytr)
        self.d, self.c = X.shape[1], int(y.max() + 1)
        self.n_params = (self.d + 1) if self.c == 2 else self.c * (self.d + 1)   # k trong bài
        self.queries = 0

    def proba(self, X):
        self.queries += len(X)
        return self.model.predict_proba(X)

    def label(self, X):
        self.queries += len(X)
        return self.model.predict(X)

    def uniform(self, n, rng):
        return rng.uniform(-1, 1, (n, self.d))


def tv(P, Q):
    return float(0.5 * np.abs(P - Q).sum(1).mean())


def errors(victim: Victim, f_hat_proba, rng, n_unif=10000):
    """R_test, R_unif (sai khác nhãn) và TV tương ứng giữa victim và mô hình trích xuất."""
    out = {}
    U = victim.uniform(n_unif, rng)
    for name, X in (("test", victim.Xte), ("unif", U)):
        P, Q = victim.model.predict_proba(X), f_hat_proba(X)
        out[f"R_{name}"] = float((P.argmax(1) != Q.argmax(1)).mean())
        out[f"TV_{name}"] = tv(P, Q)
    return out


# ------------------------------------------------------------ equation-solving ---
def solve_binary(X, P, eps=1e-12):
    """d+1 phương trình tuyến tính trên logit (Mục 4.1.1 của bài). Trả về (proba_fn, số hàng dùng được)."""
    p1 = P[:, 1]
    ok = (p1 > eps) & (p1 < 1 - eps)
    A = np.hstack([X[ok], np.ones((ok.sum(), 1))])
    z = np.log(p1[ok]) - np.log1p(-p1[ok])
    w, *_ = np.linalg.lstsq(A, z, rcond=None)

    def f(Xn):
        p = expit(Xn @ w[:-1] + w[-1])
        return np.column_stack([1 - p, p])
    return f, int(ok.sum())


def solve_softmax_ce(X, P, l2=1e-8, maxiter=3000):
    """Cực tiểu cross-entropy giữa xác suất của API và softmax(Wx+b) bằng L-BFGS
    (tương ứng cách "BFGS" của bài cho MLR, Mục 4.1.2)."""
    n, d = X.shape
    c = P.shape[1]

    def fg(theta):
        W, b = theta[:c * d].reshape(c, d), theta[c * d:]
        Z = X @ W.T + b
        logq = Z - logsumexp(Z, axis=1, keepdims=True)
        loss = -(P * logq).sum() / n + l2 * (W ** 2).sum()
        G = (np.exp(logq) - P) / n
        return loss, np.concatenate([(G.T @ X + 2 * l2 * W).ravel(), G.sum(0)])

    r = minimize(fg, np.zeros(c * d + c), jac=True, method="L-BFGS-B",
                 options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-10})
    W, b = r.x[:c * d].reshape(c, d), r.x[c * d:]
    return (lambda Xn: softmax(Xn @ W.T + b, axis=1)), int(r.nit)


def solve_logratio(X, P, eps=1e-12):
    """Biến thể nhóm: log(p_k/p_0) tuyến tính theo x => d+1 truy vấn đủ cho mọi lớp (lstsq)."""
    ok = (P > eps).all(1)
    A = np.hstack([X[ok], np.ones((ok.sum(), 1))])
    Z = np.log(P[ok][:, 1:]) - np.log(P[ok][:, [0]])
    W, *_ = np.linalg.lstsq(A, Z, rcond=None)

    def f(Xn):
        L = np.hstack([np.zeros((len(Xn), 1)), np.hstack([Xn, np.ones((len(Xn), 1))]) @ W])
        return softmax(L, axis=1)
    return f, int(ok.sum())


# -------------------------------------------------- retraining chỉ với nhãn lớp ---
def _fit_lr(X, y, c):
    if np.unique(y).size < 2:
        const = int(y[0])

        def f(Xn):
            P = np.zeros((len(Xn), c)); P[:, const] = 1; return P
        return f
    m = LogisticRegression(C=1e4, max_iter=3000).fit(X, y)

    def f(Xn):
        P = np.zeros((len(Xn), c)); P[:, m.classes_] = m.predict_proba(Xn); return P
    return f


def retrain_uniform(victim: Victim, m, rng):
    X = victim.uniform(m, rng)
    return _fit_lr(X, victim.label(X), victim.c)


def retrain_adaptive(victim: Victim, m, rng, rounds=5, cand_mult=20):
    """Adaptive retraining (Mục 6): m/r điểm đều, rồi mỗi vòng chọn m/r điểm f̂ kém chắc chắn nhất."""
    b = max(1, m // rounds)
    X = victim.uniform(b, rng); y = victim.label(X)
    f = _fit_lr(X, y, victim.c)
    for _ in range(rounds - 1):
        cand = victim.uniform(cand_mult * b, rng)
        Ps = np.sort(f(cand), axis=1)
        pick = np.argpartition(Ps[:, -1] - Ps[:, -2], b - 1)[:b]
        Xn = cand[pick]
        X, y = np.vstack([X, Xn]), np.concatenate([y, victim.label(Xn)])
        f = _fit_lr(X, y, victim.c)
    return f
