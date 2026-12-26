"""Chạy các nhóm thí nghiệm theo khối (dataset x victim x nhóm seed), ghi nhớ tiến độ để chạy tiếp được.
Gọi lặp lại cho tới khi in 'ALL DONE'. Ví dụ: python scripts/run_chunked.py --budget 250
Khối đầu tiên của một nhóm ghi đè tệp cũ, các khối sau ghi nối; khối bị ngắt giữa chừng không được gộp."""
import argparse, shutil, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--budget", type=float, default=1e9, help="số giây tối đa cho một lần gọi")
ap.add_argument("--groups", nargs="+", default=["E1", "E2", "E3", "E5", "E6a", "E6b"])
a = ap.parse_args()
prog = Path("results/logs/progress.txt")
prog.parent.mkdir(parents=True, exist_ok=True)
prog.touch()
done = set(prog.read_text().split("\n"))
seed_sets = [list(range(0, 5)), list(range(5, 10))]
t0 = time.time()
tmp = Path("results/.tmp_chunk")
for g in a.groups:
    for ds in ["breast_cancer", "wine", "digits"]:
        for vk in ["mlp", "rf"]:
            for ss in seed_sets:
                tag = f"{g}|{ds}|{vk}|{ss[0]}"
                if tag in done:
                    continue
                if time.time() - t0 > a.budget:
                    print("PARTIAL - gọi lại")
                    sys.exit(3)
                cmd = [sys.executable, "scripts/run_experiments.py", "--datasets", ds, "--victims", vk,
                       "--seeds", *map(str, ss), "--groups", g]
                if g == "E3" and not (ds == "breast_cancer" and vk == "mlp"):
                    cmd.append("--no-legit")
                # Mỗi khối ghi ra thư mục tạm, chỉ gộp vào results/ khi chạy xong: ngắt giữa chừng không để lại rác.
                shutil.rmtree(tmp, ignore_errors=True)
                r = subprocess.run(cmd + ["--out", str(tmp)], capture_output=True, text=True)
                if r.returncode != 0:
                    print(r.stderr[-800:])
                    sys.exit(1)
                first = not any(t.startswith(g + "|") for t in done)
                Path("results/raw").mkdir(parents=True, exist_ok=True)
                for src, dst, mode in ((tmp / "raw" / f"{g}.jsonl", Path(f"results/raw/{g}.jsonl"), "w" if first else "a"),
                                       (tmp / "raw" / "_timings.jsonl", Path("results/raw/_timings.jsonl"), "a"),
                                       (tmp / "logs" / "run.log", Path("results/logs/run.log"), "a")):
                    with open(dst, mode, encoding="utf-8") as fh:
                        fh.write(src.read_text(encoding="utf-8"))
                shutil.copy(tmp / "config_snapshot.yaml", "results/config_snapshot.yaml")
                shutil.rmtree(tmp)
                done.add(tag)
                with open(prog, "a") as f:
                    f.write(tag + "\n")
                print("done", tag, f"{time.time()-t0:.0f}s", flush=True)
print("ALL DONE")
