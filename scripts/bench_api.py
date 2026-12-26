"""Benchmark API thật (uvicorn + HTTP loopback): độ trễ p50/p95, thông lượng, RSS. Chỉ chạy trên localhost."""
import json, sys, threading, time
sys.path.insert(0, "src")
import httpx, numpy as np, uvicorn
try:
    import resource          # chỉ có trên Linux/macOS
except ImportError:          # Windows
    resource = None
from extlab.core import BundleCache, make_service
from extlab.experiments import defense, load_config
from extlab.service import create_app

cfg = load_config("configs/default.yaml")
B = BundleCache(cfg).get("breast_cancer", "mlp", 0)
res = {}
for dname in ["none", "label", "gauss0.3", "gated_probs"]:
    svc = make_service(B, defense(cfg, dname))
    app = create_app(svc, max_batch=64)
    port = 8765
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=server.run, daemon=True); th.start()
    time.sleep(1.0)
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", headers={"X-API-Key": "bench"}) as c:
        for batch in (1, 16):
            lat = []
            for i in range(300):
                X = B.X_test[(i * batch) % 100:(i * batch) % 100 + batch].tolist()
                t0 = time.perf_counter(); r = c.post("/predict", json={"instances": X}); lat.append((time.perf_counter() - t0) * 1e3)
                assert r.status_code == 200
            lat = np.array(lat)
            res[f"{dname}|batch{batch}"] = dict(p50_ms=float(np.percentile(lat, 50)), p95_ms=float(np.percentile(lat, 95)),
                                              req_per_s=float(1000 / lat.mean()), queries_per_s=float(batch * 1000 / lat.mean()))
    server.should_exit = True; th.join(timeout=5); time.sleep(0.5)
res["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else 0.0
json.dump(res, open("results/raw/BENCH.json", "w"), indent=2)
for k, v in res.items(): print(k, v)
