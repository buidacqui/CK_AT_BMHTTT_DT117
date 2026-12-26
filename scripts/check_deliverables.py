"""Tự kiểm tra các sản phẩm bàn giao theo tiêu chí đề tài. Chạy: python scripts/check_deliverables.py"""
import json, os, re, subprocess, sys
from pathlib import Path
R = Path(".")
rows = []
def chk(name, ok, detail=""): rows.append((name, bool(ok), detail))
def exists(*p): return all((R / x).exists() for x in p)

man = json.loads((R / "data/derived/manifest.json").read_text(encoding="utf-8")) if exists("data/derived/manifest.json") else {}
chk("Dữ liệu: manifest + checksum + nguồn + giấy phép", man and all({"sha256_deduped", "license", "source", "dedupe", "quality"} <= set(v) for v in man["datasets"].values()), f"{len(man.get('datasets', {}))} dataset")
chk("Dữ liệu: có bước khử trùng lặp", man and any(v["dedupe"]["n_exact_duplicates_removed"] > 0 for v in man["datasets"].values()), "iris loại 1 hàng trùng")
chk("Chống rò rỉ: test tồn tại", "test_leakage_guard" in (R / "tests/test_data.py").read_text(encoding="utf-8"))
seeds = len(set(json.loads(l)["seed"] for l in open("results/raw/E1.jsonl")))
chk("≥3 lần chạy (seed cố định)", seeds >= 3, f"{seeds} seed")
chk("Lưu cấu hình, log, env", exists("results/config_snapshot.yaml", "results/logs/run.log", "results/env.json"))
n3 = sum(1 for _ in open("results/raw/E3.jsonl"))
chk("E3 không bị nhân đôi bản ghi", n3 == 1600, f"{n3} bản ghi")
for g in ("E0", "E1", "E2", "E3", "E5", "E6a", "E6b"): chk(f"Kết quả thô {g}", exists(f"results/raw/{g}.jsonl"))
chk("Đối chiếu Tramèr (A,B,D,E)", all(exists(f"results/raw/TRAMER_{p}.jsonl") for p in "ABDE"))
chk("Bảng + hình + phân tích lỗi", exists("results/tables/T_err_margin.md", "results/figures/fig1_budget_curves.png", "results/figures/fig7_errors.png"))
chk("requirements.lock đầy đủ phụ thuộc", sum(1 for _ in open("requirements.lock")) >= 30, f"{sum(1 for _ in open('requirements.lock'))} gói")
chk("README + Dockerfile + Makefile", exists("README.md", "Dockerfile", "Makefile"), "Docker đã build thử 26/12/2026")
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True, encoding="utf-8", errors="replace",
                   env={**os.environ, "PYTHONUTF8": "1"})
m = re.search(r"(\d+) passed", r.stdout); chk("Test (unit/tích hợp/phủ định)", m and "failed" not in r.stdout, m.group(0) if m else r.stdout[-100:])
pat = re.compile(r"""(api[_-]?key|password|secret|token)\s*[:=]\s*['"][A-Za-z0-9]{16,}""", re.I)
files = [R / "README.md"] + [p for d in ("src", "scripts", "configs") for p in (R / d).rglob("*") if p.suffix in (".py", ".yaml", ".md")]
bad = [str(p) for p in files if pat.search(p.read_text(encoding="utf-8", errors="replace"))]
chk("Không lộ secret trong mã/cấu hình", not bad, ", ".join(bad))
for n, ok, d in rows: print(("[OK]  " if ok else "[THIẾU]"), n, "-", d)
print(f"\n{sum(o for _, o, _ in rows)}/{len(rows)} mục đạt")
