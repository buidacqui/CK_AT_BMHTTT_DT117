"""Phòng thủ phía dịch vụ: làm tròn xác suất, chỉ trả nhãn, nhiễu Gauss, lật nhãn
và biến thể đề xuất của nhóm: **nhiễu có cổng OOD (OOD-gated noise)**.

Ý tưởng biến thể: người dùng hợp lệ gửi dữ liệu gần phân phối huấn luyện nên
được trả lời chính xác; truy vấn xa phân phối (đặc trưng của tấn công dùng
điểm ngẫu nhiên đều) bị tăng dần nhiễu. Điểm OOD = khoảng cách tới láng giềng
thứ k trong tập huấn luyện của victim (chuẩn hóa).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
from sklearn.neighbors import NearestNeighbors


@dataclass
class DefenseConfig:
    name: str = "none"
    output: str = "probs"        # probs | round1 | label
    sigma: float = 0.0           # nhiễu Gauss lên xác suất
    flip: float = 0.0            # xác suất lật nhãn (chế độ label)
    gate: bool = False           # bật cổng OOD
    gate_sigma: float = 0.0      # nhiễu Gauss tối đa khi OOD hoàn toàn
    gate_flip: float = 0.0       # xác suất lật nhãn tối đa khi OOD hoàn toàn
    gate_pct: float = 99.0       # phân vị ngưỡng của điểm OOD trên tập train
    gate_width: float = 0.25     # độ dốc cổng: g=1 khi điểm vượt ngưỡng thêm width*tau
    deterministic: bool = True   # nhiễu xác định theo đầu vào (chống lấy trung bình lặp)
    noise_grid: float = 0.0      # >0: lượng tử hóa đầu vào (theo std) khi sinh khóa nhiễu

    @classmethod
    def from_dict(cls, name: str, d: dict) -> "DefenseConfig":
        return cls(name=name, **d)

    def has_noise(self) -> bool:
        return self.sigma > 0 or self.flip > 0 or (self.gate and (self.gate_sigma > 0 or self.gate_flip > 0))


class OODScorer:
    """Điểm OOD = khoảng cách tới láng giềng thứ k / trung vị khoảng cách leave-one-out."""

    def __init__(self, k: int = 5, pct: float = 99.0, width: float = 0.25):
        self.k, self.pct, self.width = k, pct, width

    def fit(self, X: np.ndarray) -> "OODScorer":
        self.mu = X.mean(0)
        sd = X.std(0)
        self.sd = np.where(sd == 0, 1.0, sd)
        Z = (X - self.mu) / self.sd
        self.nn = NearestNeighbors(n_neighbors=self.k + 1).fit(Z)
        d, _ = self.nn.kneighbors(Z)
        loo = d[:, self.k]  # cột 0 là chính điểm đó
        self.ref = float(np.median(loo))
        self.tau = float(np.percentile(loo / self.ref, self.pct))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        Z = (np.atleast_2d(X) - self.mu) / self.sd
        d, _ = self.nn.kneighbors(Z, n_neighbors=self.k)
        return d[:, -1] / self.ref

    def gate(self, X: np.ndarray) -> np.ndarray:
        """Cường độ cổng g in [0,1]: 0 nếu điểm nằm trong ngưỡng tau, tăng tuyến tính
        và đạt 1 khi vượt ngưỡng thêm width*tau."""
        return np.clip((self.score(X) - self.tau) / (self.width * self.tau), 0.0, 1.0)


class ExtractionDetector:
    """[CẢI TIẾN] Bộ phát hiện trích xuất theo từng API key (cửa sổ trượt).

    Mỗi truy vấn được đánh dấu 'bất thường' nếu cổng OOD > 0. Một key bị gắn cờ khi tỉ lệ
    bất thường trong ``window`` truy vấn gần nhất >= ``theta`` (sau ``min_n`` truy vấn đầu).
    Không gắn cờ vĩnh viễn: key trở lại bình thường khi tỉ lệ giảm. Giới hạn đã biết: kẻ tấn
    công chỉ dùng điểm trong phân phối (pool) sẽ không bị phát hiện."""

    def __init__(self, window: int = 50, theta: float = 0.3, min_n: int = 10):
        self.window, self.theta, self.min_n = window, theta, min_n
        self._state: dict = {}

    def observe(self, key: str, flags: np.ndarray) -> np.ndarray:
        from collections import deque
        buf, s = self._state.get(key, (deque(), [0]))
        out = np.zeros(len(flags), dtype=bool)
        for i, f in enumerate(np.asarray(flags, dtype=bool)):
            buf.append(int(f))
            s[0] += int(f)
            if len(buf) > self.window:
                s[0] -= buf.popleft()
            out[i] = len(buf) >= self.min_n and s[0] / len(buf) >= self.theta
        self._state[key] = (buf, s)
        return out

    def reset(self, key: str | None = None):
        if key is None:
            self._state.clear()
        else:
            self._state.pop(key, None)


@dataclass
class DefenseEngine:
    cfg: DefenseConfig
    secret: bytes
    feat_std: np.ndarray
    ood: OODScorer | None = None
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def _row_rng(self, x: np.ndarray) -> np.random.Generator:
        if not self.cfg.deterministic:
            return self.rng
        if self.cfg.noise_grid > 0:
            xq = np.round(x / (self.cfg.noise_grid * self.feat_std))
        else:
            xq = np.round(x, 6)
        h = hashlib.blake2b(xq.astype(np.float64).tobytes(), key=self.secret, digest_size=8).digest()
        return np.random.default_rng(int.from_bytes(h, "little"))

    def apply(self, P: np.ndarray, X: np.ndarray) -> np.ndarray:
        """P: xác suất thật (n,C). Trả về (n,C) float hoặc (n,) int tùy chế độ."""
        c = self.cfg
        n, C = P.shape
        g = self.ood.gate(X) if (c.gate and self.ood is not None) else np.zeros(n)
        sig = c.sigma + c.gate_sigma * g
        flp = c.flip + c.gate_flip * g
        out_label = c.output == "label"
        if np.any(sig > 0) or (out_label and np.any(flp > 0)):
            P = P.copy()
            lab = np.empty(n, dtype=np.int64) if out_label else None
            for i in range(n):
                r = self._row_rng(X[i])
                p = P[i]
                if sig[i] > 0:
                    p = np.clip(p + sig[i] * r.standard_normal(C), 1e-6, None)
                    p = p / p.sum()
                    P[i] = p
                if out_label:
                    y = int(p.argmax())
                    if flp[i] > 0 and r.random() < flp[i]:
                        others = [k for k in range(C) if k != y]
                        y = int(r.choice(others))
                    lab[i] = y
            if out_label:
                return lab
        if out_label:
            return P.argmax(1).astype(np.int64)
        if c.output == "round1":
            return np.round(P, 1)
        return P
