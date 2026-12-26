"""Phân tích nhóm CẢI TIẾN (E6a, E6b): AUBC, kiểm định Wilcoxon ghép cặp (hiệu chỉnh Holm),
phát hiện trích xuất theo key. Chạy sau scripts/analyze.py và run_experiments.py --groups E6a E6b.
Không sửa bất kỳ bảng nào của E0-E5: chỉ ghi các tệp T_E6*.csv/md và fig6/fig7."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "src")
RAW, TAB, FIG = Path("results/raw"), Path("results/tables"), Path("results/figures")
for p in (TAB, FIG):
    p.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(12345)
NB = 2000
PRIMARY = "mlp"          # surrogate chính (nhãn cứng), cố định trước khi xem kết quả
KEY = {}                 # các con số dùng trong báo cáo
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
COL = {"uniform": "#d62728", "pool": "#1f77b4", "active": "#2ca02c", "mixup": "#9467bd"}
DSN = {"breast_cancer": "breast_cancer (d=30, 2 lớp)", "wine": "wine (d=13, 3 lớp)", "digits": "digits (d=64, 10 lớp)"}


def rd(name):
    return pd.read_json(RAW / f"{name}.jsonl", lines=True)


def summarize(df, by, value):
    """Trung bình theo seed (gộp các chiều khác) rồi bootstrap theo seed -> mean, CI95."""
    g = df.groupby(by + ["seed"])[value].mean().reset_index()
    out = []
    for key, sub in g.groupby(by):
        v = sub[value].to_numpy(float)
        v = v[~np.isnan(v)]
        if len(v) == 0:
            continue
        m = v[RNG.integers(0, len(v), (NB, len(v)))].mean(1)
        key = key if isinstance(key, tuple) else (key,)
        out.append({**dict(zip(by, key)), "mean": v.mean(), "lo": np.percentile(m, 2.5),
                    "hi": np.percentile(m, 97.5), "sd": v.std(ddof=1) if len(v) > 1 else 0.0, "n_seeds": len(v)})
    return pd.DataFrame(out)


def fm(r, d=3):
    return f"{r['mean']:.{d}f} ({r['lo']:.{d}f}–{r['hi']:.{d}f})"


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def paired(df, factor, a, b, value, keys):
    """So sánh ghép cặp b - a trên các đơn vị `keys`; trả mean diff, CI (bootstrap theo seed), p Wilcoxon."""
    sub = df[df[factor].isin([a, b])]
    pv = sub.pivot_table(index=keys, columns=factor, values=value, aggfunc="mean").dropna()
    d = (pv[b] - pv[a]).reset_index()
    d.columns = list(d.columns[:-1]) + ["diff"]
    per_seed = d.groupby("seed")["diff"].mean().to_numpy()
    m = per_seed[RNG.integers(0, len(per_seed), (NB, len(per_seed)))].mean(1)
    try:
        p = stats.wilcoxon(d["diff"], zero_method="wilcox").pvalue if (d["diff"] != 0).any() else 1.0
    except ValueError:
        p = 1.0
    return dict(mean_diff=float(per_seed.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)),
                p=float(p), n_units=len(d))


def md_table(df, floatfmt=3):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.{floatfmt}f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def save(df, name, md=True):
    df.to_csv(TAB / f"{name}.csv", index=False)
    if md:
        (TAB / f"{name}.md").write_text(md_table(df), encoding="utf-8")


def figsave(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)

KEYU = {}
STRATS_ALL = ["uniform", "pool", "active", "coreset", "hybrid"]
COL.update({"coreset": "#ff7f0e", "hybrid": "#17becf"})


def aubc(g):
    g = g.sort_values("budget")
    b, f = g.budget.to_numpy(float), g.fid_test.to_numpy(float)
    return np.trapezoid(f, b) / (b[-1] - b[0])


# ================================================================== E6a ===
e1 = rd("E1")
e1 = e1[(e1.surrogate == PRIMARY) & e1.strategy.isin(["pool", "active"])]
e6 = rd("E6a")
e6 = e6[e6.surrogate == PRIMARY]
curve = pd.concat([e1, e6], ignore_index=True)
unit = ["dataset", "victim", "seed", "defense", "strategy"]
A = curve.groupby(unit).apply(aubc, include_groups=False).rename("aubc").reset_index()
t = summarize(A, ["defense", "strategy"], "aubc")
t["AUBC (CI95)"] = t.apply(fm, axis=1)
save(t[["defense", "strategy", "AUBC (CI95)", "mean", "lo", "hi", "n_seeds"]], "T_E6a_aubc")

# AUBC theo dataset (mô tả)
td = summarize(A, ["defense", "dataset", "strategy"], "aubc")
td["AUBC (CI95)"] = td.apply(fm, axis=1)
save(td[["defense", "dataset", "strategy", "AUBC (CI95)"]], "T_E6a_aubc_dataset")

# kiểm định ghép cặp, Holm trên toàn bộ 8 phép so sánh
rows = []
for dn in ["none", "label"]:
    sub = A[A.defense == dn]
    for new in ["coreset", "hybrid"]:
        for base in ["pool", "active"]:
            r = paired(sub, "strategy", base, new, "aubc", ["dataset", "victim", "seed"])
            rows.append(dict(defense=dn, so_sanh=f"{new} - {base}", **r))
tt = pd.DataFrame(rows)
tt["p_holm"] = holm(tt.p.values)
tt["ket_luan"] = np.where((tt.p_holm < 0.05) & (tt.mean_diff > 0), "tốt hơn có ý nghĩa",
                          np.where((tt.p_holm < 0.05) & (tt.mean_diff < 0), "kém hơn có ý nghĩa", "không khác biệt"))
tt["Δ AUBC (CI95)"] = tt.apply(lambda r: f"{r.mean_diff:+.4f} ({r.lo:+.4f}; {r.hi:+.4f})", axis=1)
for c in ("p", "p_holm"):
    tt[c] = tt[c].map(lambda v: f"{v:.1e}" if v < 0.001 else f"{v:.3f}")
save(tt[["defense", "so_sanh", "Δ AUBC (CI95)", "p", "p_holm", "n_units", "ket_luan"]], "T_E6a_tests")

# fid tại từng ngân sách
tb = summarize(curve[curve.budget.isin([60, 100, 200, 500, 1000])], ["defense", "budget", "strategy"], "fid_test")
tb["fid (CI95)"] = tb.apply(fm, axis=1)
save(tb[["defense", "budget", "strategy", "fid (CI95)"]], "T_E6a_budget")

fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for ax, dn, ttl in zip(axs, ["none", "label"], ["Đầu ra xác suất đầy đủ", "Chỉ nhãn"]):
    for st in ["pool", "active", "coreset", "hybrid"]:
        s = summarize(curve[(curve.defense == dn) & (curve.strategy == st)], ["budget"], "fid_test").sort_values("budget")
        ax.plot(s.budget, s["mean"], marker="o", ms=3, color=COL[st], label=st)
        ax.fill_between(s.budget, s.lo, s.hi, color=COL[st], alpha=0.15)
    ax.set_xscale("log"); ax.set_title(ttl); ax.set_xlabel("ngân sách truy vấn Q")
axs[0].set_ylabel("agreement (fid_test)"); axs[0].legend()
figsave(fig, "fig6_new_strategies")
for _, r in tt.iterrows():
    KEYU[f"E6a_{r.defense}_{r.so_sanh.replace(' ', '')}"] = dict(diff=r.mean_diff, lo=r.lo, hi=r.hi, p_holm=float(r.p_holm))

# ================================================================== E6b ===
b = rd("E6b")
b = b[(b.exp == "E6b") & (b.surrogate == "mlp_soft")].copy()
b["detected"] = b.detected.astype(bool)
rowsb = []
for st in ["uniform", "pool", "mixup", "active", "hybrid"]:
    for dn in ["none", "gated_probs", "detector_t0.1", "detector_t0.3", "detector_t0.5"]:
        sub = b[(b.strategy == st) & (b.defense == dn)]
        s = summarize(sub, ["strategy"], "fid_test").iloc[0]
        det = sub.groupby(["dataset", "victim", "seed"]).detected.mean().mean()
        ff = sub[sub.detected].first_flag.median() if sub.detected.any() else np.nan
        rowsb.append(dict(strategy=st, defense=dn, fid=fm(s), mean=s["mean"], tl_phat_hien=det,
                          truy_van_dau_tien_bi_co=ff, ty_le_bi_co=sub.flagged_frac.mean()))
tb2 = pd.DataFrame(rowsb)
save(tb2, "T_E6b_attack")

rows = []
for st in ["uniform", "pool", "mixup", "active", "hybrid"]:
    for new, base in [("detector_t0.3", "none"), ("gated_probs", "none"), ("detector_t0.3", "gated_probs")]:
        r = paired(b[b.strategy == st], "defense", base, new, "fid_test", ["dataset", "victim", "seed"])
        rows.append(dict(strategy=st, so_sanh=f"{new} - {base}", **r))
tt2 = pd.DataFrame(rows)
tt2["p_holm"] = holm(tt2.p.values)
tt2["Δ fid (CI95)"] = tt2.apply(lambda r: f"{r.mean_diff:+.3f} ({r.lo:+.3f}; {r.hi:+.3f})", axis=1)
for c in ("p", "p_holm"):
    tt2[c] = tt2[c].map(lambda v: f"{v:.1e}" if v < 0.001 else f"{v:.3f}")
save(tt2[["strategy", "so_sanh", "Δ fid (CI95)", "p", "p_holm", "n_units"]], "T_E6b_tests")

L = pd.read_json(RAW / "E6b.jsonl", lines=True)  # đọc lại để lấy bản ghi legit
L = L[L.exp == "E6b_legit"]
tl = []
for th, g in L.groupby("theta"):
    tl.append(dict(theta=th, FPR_key=g.flagged_any.mean(), ty_le_truy_van_bi_co=g.flagged_frac.mean(),
                   util_acc=g.util_acc.mean(), util_acc_khong_phong_thu=g.util_acc_undefended.mean(),
                   do_giam_tien_ich=(g.util_acc_undefended - g.util_acc).mean(), n_keys=len(g)))
save(pd.DataFrame(tl), "T_E6b_legit")

fig, ax = plt.subplots(figsize=(7.5, 3.4))
order = ["uniform", "pool", "mixup", "active", "hybrid"]
w = 0.2
for i, dn in enumerate(["none", "gated_probs", "detector_t0.3"]):
    v = [tb2[(tb2.strategy == s) & (tb2.defense == dn)]["mean"].iloc[0] for s in order]
    ax.bar(np.arange(len(order)) + (i - 1) * w, v, w, label=dn)
ax.set_xticks(range(len(order))); ax.set_xticklabels(order); ax.set_ylabel("agreement (fid_test)")
ax.set_title("Phòng thủ ở Q=500: bộ phát hiện theo key so với cổng OOD"); ax.legend()
figsave(fig, "fig7_detector")
json.dump(KEYU, open(TAB / "key_numbers_upgrade.json", "w"), indent=1, default=float)
print(tt.to_string()); print(tb2.to_string()); print(tt2.to_string()); print(pd.DataFrame(tl).to_string())
