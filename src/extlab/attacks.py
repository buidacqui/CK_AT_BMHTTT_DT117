"""Chiến lược trích xuất mô hình (chỉ chạy trên API do nhóm tự dựng).

Chiến lược:
  uniform  - điểm ngẫu nhiên đều trong hộp đặc trưng (baseline kiểu Tramèr et al.)
  pool     - mẫu "tự nhiên" từ tập công khai của attacker + nhiễu nhỏ
  active   - lấy mẫu theo bất định (margin) trên ứng viên từ pool
  mixup    - tổ hợp lồi của 2 điểm pool (attacker thích nghi, né cổng OOD)
  coreset  - [CẢI TIẾN] k-center tham lam (farthest-first) trên ứng viên pool: phủ đều
             không gian mà KHÔNG cần nhãn từ victim
  hybrid   - [CẢI TIẾN] khởi tạo bằng coreset rồi lấy mẫu theo bất định (margin)
  equation - giải hệ phương trình trên log-odds (Tramèr et al.), chỉ cho victim tuyến tính
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .service import PredictionService


@dataclass
class AttackContext:
    lo: np.ndarray
    hi: np.ndarray
    pool: np.ndarray
    pool_std: np.ndarray
    n_classes: int
    jitter: float = 0.05      # độ lệch nhiễu theo std của pool
    cand_mult: int = 20       # số ứng viên mỗi mẫu được chọn (active)


# ------------------------------------------------------------------ oracle ---
class SimOracle:
    """Kẻ tấn công truy cập dịch vụ qua đồng hồ ảo; kiên nhẫn: nếu bị 429 thì chờ
    tới khi có token (hoặc hết ``horizon``). Hỗ trợ nhiều API key (Sybil)."""

    def __init__(self, service: PredictionService, n_keys: int = 1, qps: float = 50.0,
                 horizon: float = float("inf")):
        self.s, self.qps, self.horizon = service, qps, horizon
        self.keys = [f"atk-{i}" for i in range(n_keys)]
        self.t = 0.0
        self.accepted = 0
        self.rejected = 0
        self.exhausted = False
        self._rr = 0

    def query(self, X: np.ndarray):
        X = np.atleast_2d(X)
        if self.s.limiter is None:
            out = self.s.respond(X)
            self.accepted += len(X)
            self.t += len(X) / self.qps
            return X, out
        keep = []
        for i, x in enumerate(X):
            while True:
                if self.t > self.horizon:
                    self.exhausted = True
                    break
                ok, wait = False, float("inf")
                for j in range(len(self.keys)):
                    k = self.keys[(self._rr + j) % len(self.keys)]
                    adm = self.s.admit(k, self.t, 1)
                    if adm.status == 200:
                        ok = True
                        self._rr = (self._rr + j + 1) % len(self.keys)
                        break
                    wait = min(wait, adm.retry_after)
                if ok:
                    keep.append(i)
                    self.accepted += 1
                    self.t += 1.0 / self.qps
                    break
                self.rejected += 1
                self.t += max(wait, 1.0 / self.qps)
            if self.exhausted:
                break
        if not keep:
            C = self.s.n_classes
            return X[:0], (np.zeros((0, C)) if self.s.output_mode != "label" else np.zeros(0, dtype=int))
        Xa = X[keep]
        return Xa, self.s.respond(Xa)


class GuardedOracle(SimOracle):
    """[CẢI TIẾN] Dịch vụ có bộ phát hiện trích xuất theo từng API key.
    Truy vấn của key đang bị gắn cờ được trả lời bằng dịch vụ 'suy giảm' (nhiễu mạnh);
    người dùng bình thường vẫn nhận đầu ra gốc. Không dùng rate limit (đo riêng tác dụng)."""

    def __init__(self, service, degraded, detector, ood, key="atk-0", qps: float = 50.0):
        super().__init__(service, 1, qps)
        self.degraded, self.det, self.ood, self.key = degraded, detector, ood, key
        self.n_flagged = 0
        self.first_flag = None

    def query(self, X: np.ndarray):
        X = np.atleast_2d(X)
        flags = self.ood.gate(X) > 0
        st = self.det.observe(self.key, flags)
        C = self.s.n_classes
        out = np.empty((len(X), C))
        if (~st).any():
            out[~st] = self.s.respond(X[~st])
        if st.any():
            out[st] = self.degraded.respond(X[st])
            if self.first_flag is None:
                self.first_flag = self.accepted + int(np.argmax(st))
        self.n_flagged += int(st.sum())
        self.accepted += len(X)
        self.t += len(X) / self.qps
        return X, out


# ---------------------------------------------------------------- sinh điểm ---
def gen_uniform(n, ctx: AttackContext, rng):
    return ctx.lo + (ctx.hi - ctx.lo) * rng.random((n, len(ctx.lo)))


def gen_pool(n, ctx: AttackContext, rng):
    idx = rng.integers(0, len(ctx.pool), n)
    return ctx.pool[idx] + ctx.jitter * ctx.pool_std * rng.standard_normal((n, ctx.pool.shape[1]))


def gen_mixup(n, ctx: AttackContext, rng):
    i = rng.integers(0, len(ctx.pool), n)
    j = rng.integers(0, len(ctx.pool), n)
    lam = rng.random((n, 1))
    X = lam * ctx.pool[i] + (1 - lam) * ctx.pool[j]
    return X + 0.02 * ctx.pool_std * rng.standard_normal(X.shape)


def kcenter_greedy(C: np.ndarray, n: int, rng) -> np.ndarray:
    """Farthest-first traversal: chọn n chỉ số từ C sao cho phủ đều (bán kính phủ nhỏ)."""
    n = min(n, len(C))
    first = int(rng.integers(0, len(C)))
    idx = [first]
    d = np.linalg.norm(C - C[first], axis=1)
    for _ in range(n - 1):
        j = int(d.argmax())
        idx.append(j)
        d = np.minimum(d, np.linalg.norm(C - C[j], axis=1))
    return np.array(idx)


def gen_coreset(n, ctx: AttackContext, rng, mult: int = 5):
    cand = gen_pool(max(mult * n, n + 1), ctx, rng)
    sd = np.where(ctx.pool_std == 0, 1.0, ctx.pool_std)
    idx = kcenter_greedy(cand / sd, n, rng)
    return cand[idx]


GENERATORS = {"uniform": gen_uniform, "pool": gen_pool, "mixup": gen_mixup, "coreset": gen_coreset}


def _hard(out):
    return out.argmax(1) if out.ndim == 2 else out.astype(int)


def _cat(parts):
    return np.concatenate(parts, axis=0)


def collect_active(oracle: SimOracle, budget: int, ctx: AttackContext, rng, init=20, batch=20,
                   init_gen=None):
    X0, o0 = oracle.query((init_gen or gen_pool)(init, ctx, rng))
    Xs, os_ = [X0], [o0]
    n = len(X0)
    while n < budget and not oracle.exhausted:
        b = min(batch, budget - n)
        Xa, oa = _cat(Xs), _cat(os_)
        cand = gen_pool(ctx.cand_mult * b, ctx, rng)
        y = _hard(oa)
        if np.unique(y).size < 2:
            pick = rng.choice(len(cand), b, replace=False)
        else:
            sel = RandomForestClassifier(30, random_state=int(rng.integers(1 << 30))).fit(Xa, y)
            p = np.sort(sel.predict_proba(cand), axis=1)
            margin = p[:, -1] - p[:, -2]
            pick = np.argpartition(margin, b - 1)[:b]
        Xn, on = oracle.query(cand[pick])
        if len(Xn) == 0:
            break
        Xs.append(Xn)
        os_.append(on)
        n += len(Xn)
    return _cat(Xs), _cat(os_)


def collect(strategy: str, oracle: SimOracle, budget: int, ctx: AttackContext, rng,
            repeats: int = 1, repeat_jitter: float = 0.0):
    """Trả về (X, out): các truy vấn đã được chấp nhận và đầu ra tương ứng.

    ``repeats`` > 1: attacker hỏi lại mỗi điểm nhiều lần (tùy chọn kèm nhiễu nhỏ
    ``repeat_jitter`` * std) rồi lấy trung bình để triệt nhiễu ngẫu nhiên; ngân
    sách ``budget`` vẫn tính theo TỔNG số truy vấn."""
    if strategy == "active":
        return collect_active(oracle, budget, ctx, rng)
    if strategy == "hybrid":
        return collect_active(oracle, budget, ctx, rng, init_gen=gen_coreset)
    gen = GENERATORS[strategy]
    if repeats == 1:
        return oracle.query(gen(budget, ctx, rng))
    nb = budget // repeats
    base = gen(nb, ctx, rng)
    rep = np.repeat(base, repeats, axis=0)
    if repeat_jitter > 0:
        rep = rep + repeat_jitter * ctx.pool_std * rng.standard_normal(rep.shape)
    Xa, oa = oracle.query(rep)
    m = (len(Xa) // repeats) * repeats
    if m == 0:
        return Xa[:0], oa[:0]
    Xa, oa = Xa[:m], oa[:m]
    Xg = Xa.reshape(-1, repeats, Xa.shape[1]).mean(1)
    if oa.ndim == 2:
        og = oa.reshape(-1, repeats, oa.shape[1]).mean(1)
    else:  # bỏ phiếu đa số
        votes = oa.reshape(-1, repeats)
        og = np.array([np.bincount(v, minlength=ctx.n_classes).argmax() for v in votes])
    return Xg, og


# --------------------------------------------------------- equation solving ---
def equation_solving(X: np.ndarray, P: np.ndarray, eps: float = 1e-9):
    """Khôi phục hệ số của hồi quy logistic từ xác suất đầy đủ: log(p_k/p_0) = w_k.x + b_k.
    Bỏ các hàng bão hòa (xác suất ~0/1) vì log-odds không còn tin cậy."""
    ok = (P > eps).all(1)
    Xs, Ps = X[ok], P[ok]
    if len(Xs) < 2:
        return None, int(ok.sum())
    Z = np.log(Ps[:, 1:]) - np.log(Ps[:, [0]])
    A = np.hstack([Xs, np.ones((len(Xs), 1))])
    W, *_ = np.linalg.lstsq(A, Z, rcond=None)
    return W, int(ok.sum())


def eq_logits(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    Z = np.hstack([X, np.ones((len(X), 1))]) @ W
    return np.hstack([np.zeros((len(X), 1)), Z])
