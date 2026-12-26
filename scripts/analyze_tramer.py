"""Bảng + hình cho phần đối chiếu định lượng với Tramèr et al. (2016)."""
import sys; sys.path.insert(0, "src")
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
TAB, FIG = Path("results/tables"), Path("results/figures")
rd = lambda p: pd.read_json(f"results/raw/TRAMER_{p}.jsonl", lines=True)
def md(df):
    cols = list(df.columns)
    L = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows(): L.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(L)
def save(df, n): df.to_csv(TAB / f"{n}.csv", index=False); (TAB / f"{n}.md").write_text(md(df), encoding="utf-8")
pct = lambda x: f"{100*x:.2f}%"
sci = lambda x: f"{x:.1e}"

A = rd("A"); g = A.groupby(["C", "queries"])
t = g.agg(R_test=("R_test", "mean"), R_unif=("R_unif", "mean"), TV=("TV_unif", "max"), used=("usable", "mean"), nseed=("seed", "nunique")).reset_index()
t["R_test"], t["R_unif"], t["TV max"] = t.R_test.map(pct), t.R_unif.map(pct), t.TV.map(sci)
t["hàng không bão hòa"] = t.apply(lambda r: f"{r.used:.1f}/{r.queries}", axis=1)
t["C (regularization)"] = t.C
save(t[["C (regularization)", "queries", "R_test", "R_unif", "TV max", "hàng không bão hòa"]].rename(columns={"queries": "truy vấn"}), "T_TR_A")

B = rd("B"); rows = []
for (C, ds, sv, q), s in B.groupby(["C", "dataset", "solver", "queries"]):
    rows.append({"C": C, "dataset": ds, "solver": {"bfgs_ce": "L-BFGS cross-entropy (kiểu bài gốc)", "logratio": "log-ratio lstsq (nhóm)"}[sv],
                 "k=c(d+1)": int(s.k.iloc[0]), "truy vấn": q, "R_test": pct(s.R_test.mean()), "R_unif": pct(s.R_unif.mean()),
                 "TV_unif trung vị": sci(s.TV_unif.median())})
tb = pd.DataFrame(rows).sort_values(["C", "dataset", "solver", "truy vấn"])
save(tb[tb.C == 1].drop(columns="C"), "T_TR_B_C1"); save(tb[tb.C == 100].drop(columns="C"), "T_TR_B_C100")

D = rd("D")
for m in ("R_unif", "R_test"):
    p = D.groupby(["dataset", "strategy", "alpha"])[m].mean().unstack("alpha")
    p = p.map(pct).reset_index(); p.columns = [str(c) if c in ("dataset", "strategy") else f"α={int(c)}" for c in p.columns]
    save(p, f"T_TR_D_{m}")

E = rd("E"); ref = D[D.strategy == "adaptive"].groupby(["dataset", "alpha"]).R_test.mean()
rows = []
for ds in ["iris", "wine", "digits", "breast_cancer"]:
    for dec in (-1, 4, 3, 2, 1):
        r = {"dataset": ds, "đầu ra": "đầy đủ" if dec == -1 else f"làm tròn {dec} chữ số"}
        for al in (1, 5, 10, 25): r[f"α={al}"] = pct(E[(E.dataset == ds) & (E.decimals == dec) & (E.alpha == al)].R_test.mean())
        rows.append(r)
    r = {"dataset": ds, "đầu ra": "chỉ nhãn (adaptive)"}
    for al in (1, 5, 10, 25): r[f"α={al}"] = pct(ref[(ds, al)])
    rows.append(r)
save(pd.DataFrame(rows), "T_TR_E")

# hình 9: chỉ nhãn
fig, axs = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
for ax, ds in zip(axs, ["breast_cancer", "iris", "wine", "digits"]):
    for st, c in (("uniform", "#d62728"), ("adaptive", "#2ca02c")):
        s = D[(D.dataset == ds) & (D.strategy == st)].groupby("alpha")[["R_unif", "R_test"]].mean()
        ax.plot(s.index, s.R_unif.clip(lower=1e-4), "o-", color=c, label=f"{st} R_unif")
        ax.plot(s.index, s.R_test.clip(lower=1e-4), "s--", color=c, alpha=0.6, label=f"{st} R_test")
    ax.axhline(1e-3, color="gray", ls=":"); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(ds, fontsize=9); ax.set_xlabel("hệ số ngân sách α")
axs[0].set_ylabel("sai số R (nhãn lệch)"); axs[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(FIG / "fig9_tramer_labelonly.png", dpi=130); plt.close(fig)
# hình 10: làm tròn
fig, axs = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
for ax, ds in zip(axs, ["breast_cancer", "iris", "wine", "digits"]):
    for dec, c in ((-1, "k"), (4, "#1f77b4"), (3, "#ff7f0e"), (2, "#2ca02c"), (1, "#d62728")):
        s = E[(E.dataset == ds) & (E.decimals == dec)].groupby("alpha").R_test.mean()
        ax.plot(s.index, s.clip(lower=1e-4), "o-", color=c, label="đầy đủ" if dec == -1 else f"{dec} chữ số")
    s = D[(D.dataset == ds) & (D.strategy == "adaptive")].groupby("alpha").R_test.mean(); s = s[s.index <= 25]
    ax.plot(s.index, s.clip(lower=1e-4), "x--", color="purple", label="chỉ nhãn")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(ds, fontsize=9); ax.set_xlabel("hệ số ngân sách α")
axs[0].set_ylabel("R_test"); axs[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(FIG / "fig10_tramer_rounding.png", dpi=130); plt.close(fig)
print("OK")
