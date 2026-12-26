"""Chạy lại TOÀN BỘ từ đầu bằng một lệnh.
  python scripts/run_all.py            # sao lưu results/ cũ rồi chạy mới
  python scripts/run_all.py --resume   # chạy tiếp sau khi bị ngắt
"""
import argparse, os, shutil, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--resume", action="store_true")
ap.add_argument("--budget", type=float, default=None, help="chia nhỏ: dừng sau N giây, gọi lại với --resume")
a = ap.parse_args()
os.environ["PYTHONPATH"] = "src"
os.environ["PYTHONUTF8"] = "1"                   # Windows: đọc/ghi tiếng Việt bằng UTF-8
os.environ.setdefault("OMP_NUM_THREADS", "1")   # tránh tranh chấp luồng trên máy ít nhân
res = Path("results")
if res.exists() and not a.resume:
    bak = Path(f"results_backup_{time.strftime('%Y%m%d_%H%M%S')}")
    shutil.move(res, bak)
    print("Đã sao lưu kết quả cũ vào", bak)
for d in ("raw", "tables", "figures", "logs"):
    (res / d).mkdir(parents=True, exist_ok=True)

done_file = res / "logs" / "steps.txt"
done = set(done_file.read_text().split("\n")) if done_file.exists() else set()

def step(*args):
    name = " ".join(args)
    if name in done:
        return
    print(">>", name, flush=True)
    subprocess.run([sys.executable, *args], check=True)
    with open(done_file, "a") as f:
        f.write(name + "\n")

step("scripts/prepare_data.py")
step("-m", "pytest", "-q")
step("scripts/env_info.py")
step("scripts/run_experiments.py", "--groups", "E0")
if "chunked" not in done:
    extra = ["--budget", str(a.budget)] if a.budget else []
    rc = subprocess.run([sys.executable, "scripts/run_chunked.py", *extra]).returncode
    if rc == 3:
        print("Chưa xong: chạy lại với --resume")
        sys.exit(3)
    if rc:
        sys.exit(rc)
    with open(done_file, "a") as f:
        f.write("chunked\n")
step("scripts/eda_figures.py")
step("scripts/error_analysis.py")
step("scripts/bench_api.py")
for part, ds, c in (("A", ["breast_cancer"], "1"), ("A", ["breast_cancer"], "100"),
                    ("B", ["iris", "wine", "digits"], "1"), ("B", ["iris", "wine", "digits"], "100")):
    step("scripts/replicate_tramer.py", "--part", part, "--datasets", *ds, "--C", c)
for part in ("D", "E"):
    step("scripts/replicate_tramer.py", "--part", part, "--datasets", "iris", "wine", "breast_cancer", "digits")
for s in ("analyze.py", "analyze_tramer.py", "analyze_upgrade.py", "build_comparison.py"):
    step(f"scripts/{s}")
print("HOÀN TẤT")
