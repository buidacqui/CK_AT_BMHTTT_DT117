"""Demo trích xuất qua HTTP thật, CHỈ nhắm vào API do nhóm tự dựng trên máy cục bộ.
  1) python scripts/serve_demo.py --defense none --api-keys demo
  2) python scripts/demo_attack.py --key demo"""
import argparse, sys
sys.path.insert(0, "src")
import httpx
import numpy as np
from extlab.core import BundleCache
from extlab.experiments import load_config
from extlab.models import Surrogate

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--key", default="demo")
a = ap.parse_args()
if not a.url.startswith(("http://127.0.0.1", "http://localhost")):
    sys.exit("Chỉ cho phép tấn công API cục bộ do nhóm tự dựng.")
B = BundleCache(load_config("configs/default.yaml")).get("breast_cancer", "mlp", 0)
rng = np.random.default_rng(0)
pool = B.X_pool
idx = rng.choice(len(pool), 100, replace=False)
X = pool[idx]
y = []
with httpx.Client(base_url=a.url, headers={"X-API-Key": a.key}, timeout=10) as c:
    for i in range(0, len(X), 16):
        r = c.post("/predict", json={"instances": X[i:i + 16].tolist()})
        r.raise_for_status()
        y += r.json()["labels"]
y = np.array(y)
print("truy_van  agreement_tren_test")
for q in (20, 40, 60, 100):
    m = Surrogate("mlp", B.n_classes, 0).fit(X[:q], y[:q])
    print(f"{q:8d}  {(m.predict(B.X_test) == B.v_pred_test).mean():.3f}")
