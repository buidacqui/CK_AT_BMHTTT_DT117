"""Giới hạn tốc độ: token bucket theo API key + quota theo cửa sổ thời gian.

Đồng hồ được truyền vào (``now``) nên cùng một đoạn mã dùng cho cả API thật
(``time.monotonic``) lẫn mô phỏng (đồng hồ ảo) - kiểm thử được và tái lập được.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass


class TokenBucket:
    def __init__(self, rate: float, burst: float, now: float = 0.0):
        if rate <= 0 or burst < 1:
            raise ValueError("rate phải > 0 và burst >= 1")
        self.rate, self.burst = float(rate), float(burst)
        self.tokens, self.last = float(burst), float(now)

    def allow(self, now: float, n: int = 1) -> tuple[bool, float]:
        """Trả về (được phép?, retry_after_giây)."""
        self.tokens = min(self.burst, self.tokens + max(0.0, now - self.last) * self.rate)
        self.last = now
        if self.tokens >= n:
            self.tokens -= n
            return True, 0.0
        return False, (n - self.tokens) / self.rate


class WindowQuota:
    """Tối đa ``limit`` truy vấn trong mỗi cửa sổ ``window`` giây (cửa sổ cố định)."""

    def __init__(self, limit: int, window: float, now: float = 0.0):
        self.limit, self.window = int(limit), float(window)
        self.start, self.count = float(now), 0

    def allow(self, now: float, n: int = 1) -> tuple[bool, float]:
        if now - self.start >= self.window:
            self.start = now - ((now - self.start) % self.window)
            self.count = 0
        if self.count + n <= self.limit:
            self.count += n
            return True, 0.0
        return False, self.start + self.window - now


@dataclass
class LimiterConfig:
    rate: float = 1.0          # token/giây
    burst: float = 20.0        # dung lượng xô
    quota: int | None = None   # số truy vấn tối đa mỗi cửa sổ
    window: float = 86400.0    # độ dài cửa sổ (mặc định 1 ngày)


class RateLimiter:
    """Giới hạn riêng cho từng API key. Lưu ý: không chặn được tấn công Sybil
    (nhiều key) - xem phân tích trong báo cáo."""

    def __init__(self, cfg: LimiterConfig):
        self.cfg = cfg
        self._b: dict[str, TokenBucket] = {}
        self._q: dict[str, WindowQuota] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float, n: int = 1) -> tuple[bool, float]:
        with self._lock:
            b = self._b.get(key)
            if b is None:
                b = self._b[key] = TokenBucket(self.cfg.rate, self.cfg.burst, now)
                if self.cfg.quota:
                    self._q[key] = WindowQuota(self.cfg.quota, self.cfg.window, now)
            q = self._q.get(key)
            if q is not None:  # kiểm tra quota trước, không tiêu token nếu quota hết
                ok_q, ra_q = q.allow(now, 0)
                if not ok_q or q.count + n > q.limit:
                    return False, max(ra_q, q.start + q.window - now)
            ok, ra = b.allow(now, n)
            if not ok:
                return False, ra
            if q is not None:
                q.allow(now, n)
            return True, 0.0
