"""Chạy ma trận thí nghiệm. Ví dụ: python scripts/run_experiments.py --groups E0 E1 E2 E3 E5"""
import argparse, json, logging, shutil, sys, time
from pathlib import Path
sys.path.insert(0, "src")
import numpy as np
from extlab.core import BundleCache
from extlab.experiments import GROUPS, load_config, run_group

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--out", default="results")
ap.add_argument("--datasets", nargs="+")
ap.add_argument("--victims", nargs="+")
ap.add_argument("--seeds", nargs="+", type=int)
ap.add_argument("--groups", nargs="+", default=list(GROUPS))
ap.add_argument("--append", action="store_true", help="ghi nối (mặc định: ghi đè tệp của nhóm)")
ap.add_argument("--no-legit", action="store_true", help="E3: bỏ mô phỏng người dùng hợp lệ (đã chạy ở khối khác)")
a = ap.parse_args()
cfg = load_config(a.config)
if a.datasets: cfg["datasets"] = a.datasets
if a.seeds: cfg["seeds"] = a.seeds
if a.victims: cfg["victims"] = a.victims
if a.no_legit: cfg["skip_legit"] = True
out = Path(a.out); (out / "logs").mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(out / "logs" / "run.log", mode="a"), logging.StreamHandler()])
shutil.copy(a.config, out / "config_snapshot.yaml")
cache = BundleCache(cfg)
for g in a.groups:
    print(run_group(g, cfg, a.out, cache, append=a.append), flush=True)
