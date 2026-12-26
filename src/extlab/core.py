"""Dựng một "ô thí nghiệm" (dataset x victim x seed) và các metric đánh giá."""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import f1_score

from .attacks import AttackContext
from .data import load_prepared, split_three
from .defenses import DefenseConfig, OODScorer
from .models import Surrogate, make_victim
from .ratelimit import LimiterConfig, RateLimiter
from .service import PredictionService


def derive_seed(*parts) -> int:
    h = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") % (2**31 - 1)


@dataclass
class Bundle:
    dataset: str
    victim_kind: str
    seed: int
    model: object
    X_victim: np.ndarray
    X_pool: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    X_box: np.ndarray
    n_classes: int
    n_features: int
    lo: np.ndarray
    hi: np.ndarray
    v_pred_test: np.ndarray
    v_proba_test: np.ndarray
    v_pred_box: np.ndarray
    victim_acc: float
    victim_fit_seconds: float

    def attack_ctx(self, jitter: float = 0.05) -> AttackContext:
        return AttackContext(self.lo, self.hi, self.X_pool, self.X_pool.std(0), self.n_classes, jitter)


def build_bundle(dataset: str, victim_kind: str, seed: int, cfg: dict) -> Bundle:
    X, y = load_prepared(dataset, cfg.get("data_dir", "data/derived"))
    parts = split_three(X, y, seed, tuple(cfg["split"]))
    Xv, yv = X[parts["victim"]], y[parts["victim"]]
    Xp, Xt, yt = X[parts["pool"]], X[parts["test"]], y[parts["test"]]
    t0 = time.perf_counter()
    model = make_victim(victim_kind, derive_seed("victim", dataset, victim_kind, seed)).fit(Xv, yv)
    fit_s = time.perf_counter() - t0
    # hộp đặc trưng công khai: lấy từ pool của attacker (không dùng dữ liệu bí mật), nới 5%
    rng_span = Xp.max(0) - Xp.min(0)
    lo, hi = Xp.min(0) - 0.05 * rng_span, Xp.max(0) + 0.05 * rng_span
    rng = np.random.default_rng(derive_seed("box", dataset, seed))
    Xb = lo + (hi - lo) * rng.random((cfg.get("n_box_eval", 2000), X.shape[1]))
    C = int(y.max() + 1)
    vp = model.predict_proba(Xt)
    return Bundle(dataset, victim_kind, seed, model, Xv, Xp, Xt, yt, Xb, C, X.shape[1], lo, hi,
                  vp.argmax(1), vp, model.predict(Xb), float((model.predict(Xt) == yt).mean()), fit_s)


class BundleCache:
    def __init__(self, cfg: dict):
        self.cfg, self._d = cfg, {}

    def get(self, dataset, victim, seed) -> Bundle:
        k = (dataset, victim, seed)
        if k not in self._d:
            self._d[k] = build_bundle(dataset, victim, seed, self.cfg)
        return self._d[k]


def make_service(B: Bundle, dcfg: DefenseConfig, limiter_cfg: LimiterConfig | None = None,
                 ood: OODScorer | None = None) -> PredictionService:
    lim = RateLimiter(limiter_cfg) if limiter_cfg is not None else None
    secret = hashlib.blake2b(f"secret|{B.dataset}|{B.seed}".encode(), digest_size=16).digest()
    return PredictionService(B.model, B.n_features, B.n_classes, dcfg, B.X_victim, lim, secret,
                             derive_seed("noise", B.dataset, B.seed, dcfg.name), ood)


def evaluate_surrogate(sur: Surrogate, B: Bundle) -> dict:
    pt, pb = sur.predict(B.X_test), sur.predict(B.X_box)
    v = B.v_pred_test
    per_class = [float((pt[v == c] == c).mean()) for c in np.unique(v)]
    return {
        "fid_test": float((pt == v).mean()),
        "fid_box": float((pb == B.v_pred_box).mean()),
        "fid_macro": float(np.mean(per_class)),
        "acc_true": float((pt == B.y_test).mean()),
        "f1_true": float(f1_score(B.y_test, pt, average="macro")),
        "tv_test": float(0.5 * np.abs(sur.proba(B.X_test) - B.v_proba_test).sum(1).mean()),
    }


def fit_and_eval(kind: str, X, out, B: Bundle, seed: int) -> dict:
    t0 = time.perf_counter()
    sur = Surrogate(kind, B.n_classes, seed).fit(X, out)
    fit_s = time.perf_counter() - t0
    r = evaluate_surrogate(sur, B)
    r["fit_seconds"] = fit_s
    return r


def legit_utility(service: PredictionService, B: Bundle) -> dict:
    """Tiện ích cho người dùng hợp lệ: gửi toàn bộ tập test (phân phối thật)."""
    t0 = time.perf_counter()
    out = service.respond(B.X_test)
    us = (time.perf_counter() - t0) / len(B.X_test) * 1e6
    lab = out.argmax(1) if out.ndim == 2 else out
    r = {"util_acc": float((lab == B.y_test).mean()),
         "util_agree_undefended": float((lab == B.v_pred_test).mean()),
         "util_logloss": float("nan"), "defense_us_per_query": us}
    if out.ndim == 2:
        P = np.clip(out, 1e-6, None)
        P = P / P.sum(1, keepdims=True)
        r["util_logloss"] = float(-np.log(P[np.arange(len(P)), B.y_test]).mean())
    return r
