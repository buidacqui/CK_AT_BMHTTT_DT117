import pytest
from extlab.ratelimit import LimiterConfig, RateLimiter, TokenBucket, WindowQuota


def test_token_bucket_burst_then_refill():
    tb = TokenBucket(rate=2.0, burst=3, now=0.0)
    assert [tb.allow(0.0)[0] for _ in range(4)] == [True, True, True, False]
    ok, ra = tb.allow(0.0)
    assert not ok and ra == pytest.approx(0.5)
    assert tb.allow(0.5)[0] is True                  # đã nạp 1 token
    assert tb.allow(100.0, 3)[0] is True             # không vượt burst
    assert tb.allow(100.0)[0] is False


def test_token_bucket_rejects_bad_params():
    with pytest.raises(ValueError):
        TokenBucket(0, 5)
    with pytest.raises(ValueError):
        TokenBucket(1, 0.5)


def test_window_quota_rolls_over():
    q = WindowQuota(limit=2, window=10.0)
    assert q.allow(0)[0] and q.allow(1)[0]
    ok, ra = q.allow(2)
    assert not ok and ra == pytest.approx(8.0)
    assert q.allow(10.5)[0]


def test_limiter_isolates_keys_and_total_capacity_formula():
    lim = RateLimiter(LimiterConfig(rate=0.1, burst=20))
    T = 3600
    n_ok = sum(lim.allow("a", t * 1.0)[0] for t in range(T + 1))
    assert n_ok == pytest.approx(20 + 0.1 * T, abs=2)  # burst + rate*T
    assert lim.allow("b", 0.0)[0]                      # key khác không bị ảnh hưởng


def test_quota_blocks_even_when_tokens_available():
    lim = RateLimiter(LimiterConfig(rate=100, burst=100, quota=5, window=1000))
    res = [lim.allow("k", i * 0.01)[0] for i in range(10)]
    assert res.count(True) == 5
    assert lim.allow("k", 1001.0)[0]
