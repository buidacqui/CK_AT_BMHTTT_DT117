"""Tái lập có chọn lọc Tramèr et al. 2016 trên API tự dựng.
Phần A: LR nhị phân, d+1 truy vấn (Mục 4.1.1).  Phần B: softmax, k=c(d+1) truy vấn (Mục 4.1.2).
Phần D: chỉ nhãn - retraining uniform/adaptive (Mục 6).  Phần E: làm tròn xác suất (Mục 7, Hình 7).
Ví dụ: python scripts/replicate_tramer.py --part D --datasets wine iris --seeds 0 1 2 3 4 5 6 7 8 9"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, "src")
import numpy as np
from extlab.core import derive_seed
from extlab.tramer import (Victim, errors, retrain_adaptive, retrain_uniform, solve_binary, solve_logratio, solve_softmax_ce)

ap = argparse.ArgumentParser()
ap.add_argument("--part", required=True, choices=list("ABDE"))
ap.add_argument("--datasets", nargs="+", required=True)
ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
ap.add_argument("--alphas", nargs="+", type=float)
ap.add_argument("--C", type=float, default=1.0)
a = ap.parse_args()
path = Path("results/raw") / f"TRAMER_{a.part}.jsonl"
path.parent.mkdir(parents=True, exist_ok=True)
if path.exists():   # chạy lại cùng cấu hình thì thay thế bản ghi cũ, không nhân đôi
    def same(r): return r["dataset"] in a.datasets and r["seed"] in a.seeds and r["C"] == a.C
    keep = [l for l in path.read_text(encoding="utf-8").splitlines() if l and not same(json.loads(l))]
    path.write_text("".join(l + "\n" for l in keep), encoding="utf-8")
out = open(path, "a", encoding="utf-8")
t0 = time.time()

def W(rec): out.write(json.dumps(rec, default=float) + "\n"); out.flush()

for ds in a.datasets:
    for seed in a.seeds:
        v = Victim(ds, seed, C=a.C)
        base = dict(part=a.part, dataset=ds, seed=seed, C=a.C, d=v.d, c=v.c, k=v.n_params,
                    victim_acc=float((v.model.predict(v.Xte) == v.yte).mean()))
        rng = np.random.default_rng(derive_seed("TR", a.part, ds, seed, a.C))
        if a.part == "A" and v.c == 2:
            for mult in (1, 2):
                n = mult * (v.d + 1); v.queries = 0
                X = v.uniform(n, rng); f, used = solve_binary(X, v.proba(X))
                W(dict(**base, solver="binary_lstsq", queries=n, alpha=mult, usable=used, **errors(v, f, rng)))
        elif a.part == "B" and v.c > 2:
            for al in (a.alphas or [0.5, 1, 2]):
                n = max(2, int(round(al * v.n_params)))
                X = v.uniform(n, rng); f, it = solve_softmax_ce(X, v.proba(X))
                W(dict(**base, solver="bfgs_ce", queries=n, alpha=al, iters=it, **errors(v, f, rng)))
            for n in (v.d + 1, 2 * (v.d + 1)):
                X = v.uniform(n, rng); f, used = solve_logratio(X, v.proba(X))
                W(dict(**base, solver="logratio", queries=n, alpha=n / v.n_params, usable=used, **errors(v, f, rng)))
        elif a.part == "D":
            for al in (a.alphas or [1, 5, 10, 25, 50, 100]):
                m = int(al * v.n_params)
                for name, fn in (("uniform", retrain_uniform), ("adaptive", retrain_adaptive)):
                    f = fn(v, m, rng)
                    W(dict(**base, strategy=name, queries=m, alpha=al, **errors(v, f, rng)))
        elif a.part == "E":
            for al in (a.alphas or [1, 5, 10, 25]):
                n = int(al * v.n_params)
                X = v.uniform(n, rng); P = v.proba(X)
                for dec in (None, 4, 3, 2, 1):
                    Pr = P if dec is None else np.round(P, dec)
                    f, it = solve_softmax_ce(X, Pr)
                    W(dict(**base, decimals=-1 if dec is None else dec, queries=n, alpha=al, **errors(v, f, rng)))
    print(f"done {a.part} {ds} {time.time()-t0:.0f}s", flush=True)
