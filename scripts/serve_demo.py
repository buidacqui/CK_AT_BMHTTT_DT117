"""Chạy API demo: python scripts/serve_demo.py --dataset breast_cancer --defense gated_probs --rate 1 --burst 20"""
import argparse, os, sys
sys.path.insert(0, "src")
import uvicorn
from extlab.core import BundleCache, make_service
from extlab.experiments import defense, load_config
from extlab.ratelimit import LimiterConfig
from extlab.service import create_app

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="breast_cancer"); ap.add_argument("--victim", default="mlp")
ap.add_argument("--defense", default="none"); ap.add_argument("--rate", type=float, default=None)
ap.add_argument("--burst", type=float, default=20); ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--api-keys", default=os.environ.get("EXTLAB_API_KEYS", ""),
                help="danh sách key hợp lệ, cách nhau bằng dấu phẩy; bỏ trống = chấp nhận key bất kỳ")
a = ap.parse_args()
keys = {k.strip() for k in a.api_keys.split(",") if k.strip()} or None
cfg = load_config("configs/default.yaml")
B = BundleCache(cfg).get(a.dataset, a.victim, 0)
lim = LimiterConfig(rate=a.rate, burst=a.burst) if a.rate else None
uvicorn.run(create_app(make_service(B, defense(cfg, a.defense), lim), api_keys=keys), host=a.host, port=a.port)
