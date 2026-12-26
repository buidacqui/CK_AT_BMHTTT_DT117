"""Chuẩn bị dữ liệu: dedupe, checksum, manifest. Chạy: python scripts/prepare_data.py"""
import json, sys
sys.path.insert(0, "src")
from extlab.data import prepare_all

m = prepare_all("data/derived")
for k, v in m["datasets"].items():
    q = v["quality"]
    print(f"{k:14s} n={q['n_samples']:5d} d={q['n_features']:3d} C={q['n_classes']} "
          f"counts={q['class_counts']} dup_removed={v['dedupe']['n_exact_duplicates_removed']} "
          f"const_feats={q['n_constant_features']} sha256={v['sha256_deduped'][:12]}")
print("Đã ghi data/derived/manifest.json")
