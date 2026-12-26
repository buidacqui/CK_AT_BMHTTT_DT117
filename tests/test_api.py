import numpy as np
import pytest
from fastapi.testclient import TestClient
from extlab.attacks import SimOracle
from extlab.core import make_service
from extlab.defenses import DefenseConfig
from extlab.ratelimit import LimiterConfig
from extlab.service import create_app

H = {"X-API-Key": "k1"}


def client(B, defense="probs", limiter=None, clock=None, **kw):
    svc = make_service(B, DefenseConfig(name="t", output=defense, **kw), limiter)
    app = create_app(svc, max_batch=8, **({"clock": clock} if clock else {}))
    return TestClient(app), svc


def test_health_and_schema(bundle_bc):
    c, _ = client(bundle_bc)
    assert c.get("/health").json() == {"status": "ok"}
    s = c.get("/schema").json()
    assert s["n_features"] == 30 and s["n_classes"] == 2


def test_predict_happy_path(bundle_bc):
    c, _ = client(bundle_bc)
    r = c.post("/predict", json={"instances": bundle_bc.X_test[:3].tolist()}, headers=H)
    j = r.json()
    assert r.status_code == 200 and len(j["labels"]) == 3 and np.allclose(np.sum(j["probabilities"], 1), 1)


def test_label_only_api_leaks_no_probabilities(bundle_bc):
    c, _ = client(bundle_bc, "label")
    j = c.post("/predict", json={"instances": bundle_bc.X_test[:2].tolist()}, headers=H).json()
    assert j["probabilities"] is None and "label" in j["output_mode"]


# ---- negative tests --------------------------------------------------------
def test_missing_api_key_is_401(bundle_bc):
    c, _ = client(bundle_bc)
    assert c.post("/predict", json={"instances": bundle_bc.X_test[:1].tolist()}).status_code == 401


@pytest.mark.parametrize("payload", [
    {"instances": []},                                  # rỗng
    {"instances": [[1.0, 2.0]]},                        # sai số đặc trưng
    {"nope": 1},                                        # sai schema
    {"instances": [["a"] * 30]},                        # sai kiểu
])
def test_malformed_requests_are_422(bundle_bc, payload):
    c, _ = client(bundle_bc)
    assert c.post("/predict", json=payload, headers=H).status_code == 422


def test_nan_and_inf_rejected(bundle_bc):
    c, _ = client(bundle_bc)
    row = bundle_bc.X_test[0].tolist()
    row[0] = float("nan")
    r = c.post("/predict", content='{"instances": [[' + ",".join("NaN" if i == 0 else str(v) for i, v in enumerate(row)) + ']]}',
               headers={**H, "Content-Type": "application/json"})
    assert r.status_code == 422


def test_oversized_batch_is_413(bundle_bc):
    c, _ = client(bundle_bc)
    assert c.post("/predict", json={"instances": bundle_bc.X_test[:9].tolist()}, headers=H).status_code == 413


def test_rate_limit_returns_429_with_retry_after(bundle_bc):
    t = {"now": 0.0}
    c, svc = client(bundle_bc, limiter=LimiterConfig(rate=1.0, burst=3), clock=lambda: t["now"])
    body = {"instances": bundle_bc.X_test[:1].tolist()}
    codes = [c.post("/predict", json=body, headers=H).status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    r = c.post("/predict", json=body, headers=H)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    assert c.post("/predict", json=body, headers={"X-API-Key": "other"}).status_code == 200   # key khác
    t["now"] = 5.0
    assert c.post("/predict", json=body, headers=H).status_code == 200                          # đã nạp lại
    assert c.get("/metrics").json()["rejected"] >= 3


# ---- tích hợp: mô phỏng trong tiến trình == API thật ------------------------
def test_simulation_and_http_paths_agree(bundle_bc):
    B = bundle_bc
    c, svc = client(B, sigma=0.2, deterministic=True)
    X = B.X_test[:6]
    http = np.array(c.post("/predict", json={"instances": X.tolist()}, headers=H).json()["probabilities"])
    sim = make_service(B, DefenseConfig(name="t", output="probs", sigma=0.2, deterministic=True)).respond(X)
    assert np.allclose(http, sim)


def test_end_to_end_extraction_over_http(bundle_bc):
    """Kẻ tấn công thật sự gọi HTTP (TestClient) và huấn luyện surrogate."""
    from extlab.models import Surrogate
    B = bundle_bc
    c, _ = client(B, "label", limiter=None)
    rng = np.random.default_rng(0)
    ctx = B.attack_ctx()
    from extlab.attacks import gen_pool
    Xq = gen_pool(160, ctx, rng)
    labels = []
    for i in range(0, 160, 8):
        labels += c.post("/predict", json={"instances": Xq[i:i + 8].tolist()}, headers=H).json()["labels"]
    sur = Surrogate("lr", B.n_classes, 0).fit(Xq, np.array(labels))
    assert (sur.predict(B.X_test) == B.v_pred_test).mean() > 0.9


# ---- danh sách API key hợp lệ (chống tự tạo key) ---------------------------
def test_unknown_key_is_403_when_allowlist_set(bundle_bc):
    svc = make_service(bundle_bc, DefenseConfig(name="t", output="probs"))
    c = TestClient(create_app(svc, api_keys={"k1"}))
    body = {"instances": bundle_bc.X_test[:1].tolist()}
    assert c.post("/predict", json=body, headers={"X-API-Key": "tu-bia-ra"}).status_code == 403
    assert c.post("/predict", json=body, headers=H).status_code == 200
    assert svc.served == 1


def test_metrics_requires_key_when_allowlist_set(bundle_bc):
    svc = make_service(bundle_bc, DefenseConfig(name="t", output="probs"))
    c = TestClient(create_app(svc, api_keys={"k1"}))
    assert c.get("/metrics").status_code == 401
    assert c.get("/metrics", headers=H).status_code == 200
