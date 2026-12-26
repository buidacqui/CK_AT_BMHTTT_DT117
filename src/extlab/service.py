"""Dịch vụ dự đoán lõi. Cùng một ``PredictionService`` được dùng bởi:
  * FastAPI (``create_app``) - API triển khai thật;
  * mô phỏng thí nghiệm (gọi trực tiếp trong tiến trình, đồng hồ ảo).
Test tích hợp xác nhận hai đường cho kết quả giống hệt nhau.
"""

import hmac
import time
from dataclasses import dataclass

import numpy as np

from .defenses import DefenseConfig, DefenseEngine, OODScorer
from .ratelimit import RateLimiter


@dataclass
class Admission:
    status: int            # 200 hoặc 429
    retry_after: float = 0.0


class PredictionService:
    def __init__(self, model, n_features: int, n_classes: int, defense: DefenseConfig,
                 train_X: np.ndarray, limiter: RateLimiter | None = None,
                 secret: bytes = b"toy-secret", seed: int = 0, ood: OODScorer | None = None):
        self.model, self.n_features, self.n_classes = model, n_features, n_classes
        self.cfg, self.limiter = defense, limiter
        sd = train_X.std(0)
        feat_std = np.where(sd == 0, 1.0, sd)
        if defense.gate and ood is None:
            ood = OODScorer(pct=defense.gate_pct, width=defense.gate_width).fit(train_X)
        self.engine = DefenseEngine(defense, secret, feat_std, ood, np.random.default_rng(seed))
        self.served = 0
        self.rejected = 0

    # --- tách hai bước để mô phỏng nhanh: kiểm soát tốc độ rồi mới tính mô hình ---
    def admit(self, key: str, now: float, n: int = 1) -> Admission:
        if self.limiter is None:
            return Admission(200)
        ok, ra = self.limiter.allow(key, now, n)
        if ok:
            return Admission(200)
        self.rejected += n
        return Admission(429, ra)

    def respond(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        P = self.model.predict_proba(X)
        self.served += len(X)
        return self.engine.apply(P, X)

    @property
    def output_mode(self) -> str:
        return self.cfg.output


def create_app(service: PredictionService, max_batch: int = 32, clock=time.monotonic,
               api_keys: set[str] | None = None):
    """api_keys: danh sách key hợp lệ. None = chế độ thí nghiệm (chấp nhận key bất kỳ,
    dùng để mô phỏng kẻ tấn công tự tạo nhiều key - Sybil)."""
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field

    app = FastAPI(title="Toy classifier API", version="1.0")
    app.state.service = service

    def check_key(key: str | None) -> None:
        if not key:
            raise HTTPException(status_code=401, detail="Thiếu X-API-Key")
        if api_keys is not None and not any(hmac.compare_digest(key.encode(), k.encode()) for k in api_keys):
            raise HTTPException(status_code=403, detail="X-API-Key không hợp lệ")

    class PredictRequest(BaseModel):
        instances: list[list[float]] = Field(min_length=1)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/schema")
    def schema():
        return {"n_features": service.n_features, "n_classes": service.n_classes,
                "output_mode": service.output_mode, "max_batch": max_batch}

    @app.get("/metrics")
    def metrics(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
        if api_keys is not None:
            check_key(x_api_key)
        return {"served": service.served, "rejected": service.rejected}

    @app.post("/predict")
    def predict(req: PredictRequest, x_api_key: str | None = Header(default=None, alias="X-API-Key")):
        check_key(x_api_key)
        if len(req.instances) > max_batch:
            raise HTTPException(status_code=413, detail=f"Tối đa {max_batch} mẫu mỗi yêu cầu")
        X = np.asarray(req.instances, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != service.n_features:
            raise HTTPException(status_code=422, detail=f"Cần đúng {service.n_features} đặc trưng")
        if not np.all(np.isfinite(X)):
            raise HTTPException(status_code=422, detail="Đặc trưng phải hữu hạn (không NaN/inf)")
        adm = service.admit(x_api_key, clock(), len(X))
        if adm.status == 429:
            return JSONResponse(status_code=429, content={"detail": "Quá giới hạn tốc độ"},
                                headers={"Retry-After": str(int(np.ceil(adm.retry_after)))})
        out = service.respond(X)
        if out.ndim == 2:
            return {"labels": out.argmax(1).tolist(), "probabilities": out.tolist(),
                    "output_mode": service.output_mode}
        return {"labels": out.tolist(), "probabilities": None, "output_mode": service.output_mode}

    return app
