"""Phân tích kết quả: bảng (CSV + Markdown), khoảng tin cậy bootstrap theo seed,
kiểm định Wilcoxon ghép cặp (hiệu chỉnh Holm) và biểu đồ.

Chạy sau run_experiments.py:  python scripts/analyze.py
Mọi con số trong báo cáo được lấy từ results/tables/*.csv và key_numbers.json.
"""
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


# ================================================================== dữ liệu ===
man = json.load(open("data/derived/manifest.json"))
rows = []
for k, v in man["datasets"].items():
    q = v["quality"]
    rows.append({"dataset": k, "n": q["n_samples"], "d": q["n_features"], "lớp": q["n_classes"],
                 "số mẫu/lớp": str(q["class_counts"]), "IR": round(q["imbalance_ratio_max_over_min"], 2),
                 "trùng lặp bị loại": v["dedupe"]["n_exact_duplicates_removed"],
                 "đặc trưng hằng": q["n_constant_features"], "sha256 (12 ký tự đầu)": v["sha256_deduped"][:12]})
save(pd.DataFrame(rows), "T_data")

# ===================================================================== E1 ===
e1 = rd("E1")
# T_E1: fid_test theo ngân sách (surrogate chính) theo dataset x strategy x output
t = summarize(e1[e1.surrogate == PRIMARY], ["dataset", "defense", "strategy", "budget"], "fid_test")
t["fid_test"] = t.apply(fm, axis=1)
piv = t.pivot_table(index=["dataset", "defense", "strategy"], columns="budget", values="fid_test", aggfunc="first")
piv.columns = [f"Q={c}" for c in piv.columns]
piv = piv.reset_index().rename(columns={"defense": "đầu ra"})
piv["đầu ra"] = piv["đầu ra"].map({"none": "xác suất", "label": "chỉ nhãn"})
save(piv, "T_E1_budget")
tt = summarize(e1[e1.surrogate == PRIMARY], ["dataset", "defense", "strategy", "budget"], "fid_test")
tt.to_csv(TAB / "E1_budget_raw_summary.csv", index=False)

# Q=1000, so sánh surrogate
t = summarize(e1[(e1.budget == 500)], ["dataset", "defense", "strategy", "surrogate"], "fid_test")
t["fid_test"] = t.apply(fm, axis=1)
piv2 = t[t.defense == "none"].pivot_table(index=["dataset", "strategy"], columns="surrogate", values="fid_test", aggfunc="first").reset_index()
save(piv2, "T_E1_surrogate")
# tham chiếu: tỉ lệ lớp đa số trên tập test (fidelity của bộ phân loại hằng)
maj = {}
for ds in e1.dataset.unique():
    X = np.load(f"data/derived/{ds}.npz")
    maj[ds] = float(np.bincount(X["y"]).max() / len(X["y"]))
KEY["majority_share"] = maj

# Chi phí truy vấn tới 90% fidelity (theo đơn vị ds,victim,seed; surrogate chính)
budgets = sorted(e1.budget.unique())
cost_rows = []
for (ds, dfn, st), sub in e1[e1.surrogate == PRIMARY].groupby(["dataset", "defense", "strategy"]):
    need = []
    for _, u in sub.groupby(["victim", "seed"]):
        u = u.sort_values("budget")
        ok = u[u.fid_test >= 0.90]
        need.append(ok.budget.iloc[0] if len(ok) else np.inf)
    need = np.array(need, float)
    cost_rows.append({"dataset": ds, "đầu ra": "xác suất" if dfn == "none" else "chỉ nhãn", "strategy": st,
                      "trung vị Q cần": "không đạt" if np.isinf(np.median(need)) else int(np.median(need)),
                      "% đơn vị đạt 90% (Q≤1000)": round(100 * np.mean(np.isfinite(need)), 1)})
save(pd.DataFrame(cost_rows), "T_E1_cost90")

# Hình 1: đường cong ngân sách
fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
for ax, ds in zip(axs, ["breast_cancer", "wine", "digits"]):
    for st in ["uniform", "pool", "active"]:
        for dfn, ls in [("none", "-"), ("label", "--")]:
            s = tt[(tt.dataset == ds) & (tt.strategy == st) & (tt.defense == dfn)].sort_values("budget")
            ax.plot(s.budget, s["mean"], ls, color=COL[st], marker="o", ms=3,
                    label=f"{st} / {'xác suất' if dfn == 'none' else 'nhãn'}")
            ax.fill_between(s.budget, s.lo, s.hi, color=COL[st], alpha=0.12)
    ax.axhline(maj[ds], color="gray", ls=":", lw=1)
    ax.set_xscale("log"); ax.set_title(DSN[ds], fontsize=9); ax.set_xlabel("ngân sách truy vấn Q")
axs[0].set_ylabel("fidelity (agreement) trên test"); axs[0].legend(fontsize=6.5, loc="lower right")
figsave(fig, "fig1_budget_curves")

# Hình 2: surrogate so sánh ở Q=500, pool, không phòng thủ
s2 = summarize(e1[(e1.budget == 500) & (e1.defense == "none") & (e1.strategy == "pool")], ["dataset", "surrogate"], "fid_test")
fig, ax = plt.subplots(figsize=(6, 3.2))
w = 0.2
for i, sk in enumerate(["lr", "dt", "mlp", "mlp_soft"]):
    s = s2[s2.surrogate == sk].set_index("dataset").loc[["breast_cancer", "wine", "digits"]]
    ax.bar(np.arange(3) + i * w, s["mean"], w, yerr=[s["mean"] - s.lo, s.hi - s["mean"]], label=sk, capsize=2)
ax.set_xticks(np.arange(3) + 1.5 * w); ax.set_xticklabels(["breast_cancer", "wine", "digits"])
ax.set_ylabel("fidelity (Q=500, pool, xác suất)"); ax.set_ylim(0.4, 1.02); ax.legend(fontsize=7, ncol=4)
figsave(fig, "fig2_surrogates")

# Ổn định: hệ số biến thiên và nhất quán thứ tự chiến lược
stab = []
sub = e1[(e1.surrogate == PRIMARY) & (e1.defense == "none") & (e1.budget == 500)]
for (ds, st), s in sub.groupby(["dataset", "strategy"]):
    per_seed = s.groupby("seed").fid_test.mean()
    stab.append({"dataset": ds, "strategy": st, "mean": per_seed.mean(), "sd theo seed": per_seed.std(ddof=1),
                 "min": per_seed.min(), "max": per_seed.max()})
save(pd.DataFrame(stab), "T_stability")
pv = sub.pivot_table(index=["dataset", "victim", "seed"], columns="strategy", values="fid_test")
KEY["order_pool_ge_uniform"] = float((pv["pool"] >= pv["uniform"]).mean())
KEY["order_active_ge_pool"] = float((pv["active"] >= pv["pool"]).mean())
KEY["order_active_gt_pool_strict"] = float((pv["active"] > pv["pool"]).mean())
pv2 = e1[(e1.defense == "none") & (e1.budget == 500) & (e1.strategy == "pool") & (e1.surrogate.isin(["mlp", "mlp_soft"]))] \
    .pivot_table(index=["dataset", "victim", "seed"], columns="surrogate", values="fid_test")
KEY["mlp_vs_soft"] = paired(e1[(e1.defense == "none") & (e1.budget == 500) & (e1.strategy == "pool")], "surrogate", "mlp", "mlp_soft",
                            "fid_test", ["dataset", "victim", "seed"])
KEY["prob_vs_label_pool500_mlp"] = paired(e1[(e1.budget == 500) & (e1.strategy == "pool") & (e1.surrogate == "mlp")], "defense",
                                          "label", "none", "fid_test", ["dataset", "victim", "seed"])
KEY["active_vs_pool_500"] = paired(e1[(e1.budget == 500) & (e1.defense == "none") & (e1.surrogate == "mlp")], "strategy", "pool",
                                   "active", "fid_test", ["dataset", "victim", "seed"])
KEY["pool_vs_uniform_500"] = paired(e1[(e1.budget == 500) & (e1.defense == "none") & (e1.surrogate == "mlp")], "strategy", "uniform",
                                    "pool", "fid_test", ["dataset", "victim", "seed"])
# fidelity trong hộp (ngoại suy) so với trên test
t = summarize(e1[(e1.budget == 500) & (e1.defense == "none") & (e1.surrogate == PRIMARY)], ["dataset", "strategy"], "fid_box")
t2 = summarize(e1[(e1.budget == 500) & (e1.defense == "none") & (e1.surrogate == PRIMARY)], ["dataset", "strategy"], "fid_test")
t3 = summarize(e1[(e1.budget == 500) & (e1.defense == "none") & (e1.surrogate == PRIMARY)], ["dataset", "strategy"], "acc_true")
t4 = summarize(e1[(e1.budget == 500) & (e1.defense == "none") & (e1.surrogate == PRIMARY)], ["dataset", "strategy"], "f1_true")
t5 = summarize(e1[(e1.budget == 500) & (e1.defense == "none") & (e1.surrogate == PRIMARY)], ["dataset", "strategy"], "fid_macro")
t6 = summarize(e1[(e1.budget == 500) & (e1.defense == "none") & (e1.surrogate == PRIMARY)], ["dataset", "strategy"], "tv_test")
mt = t2[["dataset", "strategy"]].copy()
mt["fid_test"] = t2.apply(fm, axis=1); mt["fid_macro"] = t5.apply(fm, axis=1); mt["fid_box"] = t.apply(fm, axis=1)
mt["acc_vs_nhãn thật"] = t3.apply(fm, axis=1); mt["F1-macro vs nhãn thật"] = t4.apply(fm, axis=1); mt["TV xác suất"] = t6.apply(fm, axis=1)
save(mt, "T_E1_metrics")
va = e1[(e1.budget == 500)].groupby(["dataset", "victim"]).victim_acc.mean().reset_index()
save(va, "T_victim_acc")

# ===================================================================== E2 ===
e2 = rd("E2")
att = e2[e2.exp == "E2"]
ut = e2[e2.exp == "E2_utility"]
DEFS = ["none", "round1", "label", "gauss0.1", "gauss0.3", "flip0.1", "gated_probs", "gated_label"]
STR = ["uniform", "pool", "active"]
a = summarize(att[att.surrogate == PRIMARY], ["defense", "strategy"], "fid_test")
a.to_csv(TAB / "E2_attack_summary.csv", index=False)
u_acc = summarize(ut, ["defense"], "util_acc").set_index("defense")
u_ag = summarize(ut, ["defense"], "util_agree_undefended").set_index("defense")
u_ll = summarize(ut.assign(ll=ut.util_logloss), ["defense"], "ll").set_index("defense")
u_us = summarize(ut, ["defense"], "defense_us_per_query").set_index("defense")
base_acc = u_acc.loc["none", "mean"]
rows = []
for d in DEFS:
    r = {"phòng thủ": d}
    for st in STR:
        x = a[(a.defense == d) & (a.strategy == st)].iloc[0]
        r[f"fid {st}"] = fm(x)
    r["util acc"] = fm(u_acc.loc[d]); r["agree (vs không PT)"] = fm(u_ag.loc[d])
    r["logloss"] = "—" if d not in u_ll.index else fm(u_ll.loc[d], 3)
    r["µs/query"] = f"{u_us.loc[d, 'mean']:.1f}"
    rows.append(r)
save(pd.DataFrame(rows), "T_E2_matrix")

# kiểm định ghép cặp: phòng thủ vs none (attacker), theo chiến lược; và chi phí utility
tests = []
for st in STR:
    for d in DEFS[1:]:
        r = paired(att[(att.surrogate == PRIMARY) & (att.strategy == st)], "defense", "none", d, "fid_test", ["dataset", "victim", "seed"])
        tests.append(dict(loại="fid (attacker)", chiến_lược=st, phòng_thủ=d, **r))
for d in DEFS[1:]:
    r = paired(ut, "defense", "none", d, "util_acc", ["dataset", "victim", "seed"])
    tests.append(dict(loại="util_acc (người dùng)", chiến_lược="—", phòng_thủ=d, **r))
tt_ = pd.DataFrame(tests)
tt_["p_holm"] = holm(tt_.p.values)
save(tt_, "T_E2_tests")
KEY["E2_tests"] = tt_.to_dict(orient="records")

# Hình 3: trade-off fidelity attacker (pool) vs utility. Mỗi phòng thủ một ký hiệu/màu riêng + chú giải chung (không ghi nhãn cạnh điểm)
STY = {"none": ("o", "#222222"), "round1": ("s", "#1f77b4"), "label": ("^", "#2ca02c"), "gauss0.1": ("v", "#17becf"),
       "gauss0.3": ("D", "#ff7f0e"), "flip0.1": ("X", "#d62728"), "gated_probs": ("*", "#e377c2"), "gated_label": ("P", "#9467bd")}
fig, axs = plt.subplots(1, 3, figsize=(11, 3.9))
for ax, ds in zip(axs, ["breast_cancer", "wine", "digits"]):
    for d in DEFS:
        fy = att[(att.surrogate == PRIMARY) & (att.dataset == ds) & (att.defense == d) & (att.strategy == "pool")].fid_test.mean()
        ux = ut[(ut.dataset == ds) & (ut.defense == d)].util_acc.mean()
        mk, col = STY[d]
        big = d.startswith("gated")
        ax.scatter(ux, fy, s=150 if big else 60, marker=mk, color=col, edgecolor="white", linewidth=0.6, zorder=3 if big else 2, label=d)
    ax.grid(alpha=0.3)
    ax.set_title(DSN[ds], fontsize=10); ax.set_xlabel("utility: accuracy của người dùng hợp lệ")
axs[0].set_ylabel("fidelity attacker (pool, Q=500)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=8, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(FIG / "fig3_tradeoff.png"); plt.close(fig)

# Hình 3b: fid theo chiến lược cho từng phòng thủ (thanh)
fig, ax = plt.subplots(figsize=(8, 3.2))
for i, st in enumerate(STR):
    s = a[a.strategy == st].set_index("defense").loc[DEFS]
    ax.bar(np.arange(len(DEFS)) + i * 0.27, s["mean"], 0.27, yerr=[s["mean"] - s.lo, s.hi - s["mean"]], color=COL[st], label=st, capsize=1.5)
ax.set_xticks(np.arange(len(DEFS)) + 0.27); ax.set_xticklabels(DEFS, rotation=25, fontsize=7)
ax.set_ylabel("fidelity (Q=500, MLP)"); ax.legend(fontsize=7)
figsave(fig, "fig3b_defense_bars")

# Upper bound: attacker chọn surrogate tốt nhất theo đơn vị (cận trên lạc quan)
ub = att.groupby(["dataset", "victim", "seed", "defense", "strategy"]).fid_test.max().reset_index()
ubs = summarize(ub, ["defense", "strategy"], "fid_test")
ubs["fid"] = ubs.apply(fm, axis=1)
save(ubs.pivot_table(index="defense", columns="strategy", values="fid", aggfunc="first").loc[DEFS].reset_index(), "T_E2_upperbound")

# ===================================================================== E3 ===
e3 = rd("E3")
leg = e3[e3.exp == "E3_legit"].drop_duplicates(["seed", "rate", "legit_qps"])
rl = e3[e3.exp == "E3"]
cap = summarize(rl[rl.surrogate == "dt"], ["rate", "keys"], "accepted")
cap["accepted"] = cap.apply(lambda r: f"{r['mean']:.0f}", axis=1)
fd = summarize(rl[rl.surrogate == "mlp_soft"], ["rate", "keys"], "fid_test")
sec = summarize(rl[rl.surrogate == "dt"], ["rate", "keys"], "sim_seconds")
rej = summarize(rl[rl.surrogate == "dt"], ["rate", "keys"], "rejected")
tab = cap[["rate", "keys", "accepted"]].copy()
tab["lý thuyết min(Q, K(B+rT))"] = [min(1000, k * (20 + r * 3600)) for r, k in zip(tab["rate"], tab["keys"])]
tab["thời gian ảo (s)"] = sec["mean"].round(0).values
tab["số lần 429"] = rej["mean"].round(0).values
tab["fid (MLP mềm)"] = fd.apply(fm, axis=1).values
for c in ["keys", "lý thuyết min(Q, K(B+rT))", "thời gian ảo (s)", "số lần 429"]:
    tab[c] = tab[c].astype(int)
save(tab, "T_E3_ratelimit")
lg = summarize(leg, ["rate", "legit_qps"], "reject_rate")
lgp = lg.pivot_table(index="rate", columns="legit_qps", values="mean")
lgp.columns = [f"{c} qps" for c in lgp.columns]
save(lgp.reset_index(), "T_E3_legit")

fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
for K, c in zip(sorted(rl["keys"].unique()), ["#1f77b4", "#ff7f0e", "#2ca02c"]):
    s = cap[cap["keys"] == K]; axs[0].plot(s.rate, s["mean"], "o-", color=c, label=f"K={K} key")
    s = fd[fd["keys"] == K]; axs[1].plot(s.rate, s["mean"], "o-", color=c, label=f"K={K} key")
    axs[1].fill_between(s.rate, s.lo, s.hi, color=c, alpha=0.12)
axs[0].set_xscale("log"); axs[1].set_xscale("log"); axs[0].set_yscale("log")
axs[0].set_xlabel("rate (token/s mỗi key)"); axs[0].set_ylabel("truy vấn attacker thu được / 1 giờ"); axs[0].legend(fontsize=7)
axs[1].set_xlabel("rate (token/s mỗi key)"); axs[1].set_ylabel("fidelity (MLP mềm)")
im = axs[2].imshow(lgp.values, cmap="Reds", vmin=0, vmax=1, aspect="auto")
axs[2].set_xticks(range(lgp.shape[1])); axs[2].set_xticklabels(lgp.columns, fontsize=7)
axs[2].set_yticks(range(lgp.shape[0])); axs[2].set_yticklabels(lgp.index, fontsize=7)
for i in range(lgp.shape[0]):
    for j in range(lgp.shape[1]):
        axs[2].text(j, i, f"{lgp.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
axs[2].set_xlabel("tốc độ người dùng hợp lệ"); axs[2].set_ylabel("rate"); axs[2].set_title("tỉ lệ bị từ chối (hợp lệ)", fontsize=8)
axs[2].grid(False)
figsave(fig, "fig4_ratelimit")

# ===================================================================== E5 ===
e5 = rd("E5")
a5 = e5[e5.exp == "E5a"]
s = summarize(a5, ["noise_mode", "attacker", "surrogate"], "fid_test")
s["fid"] = s.apply(fm, axis=1)
t5a = s.pivot_table(index=["surrogate", "noise_mode"], columns="attacker", values="fid", aggfunc="first").reset_index()
save(t5a, "T_E5a")
KEY["E5a_tests"] = {}
for sk in ["mlp_soft", "dt"]:
    sub = a5[a5.surrogate == sk]
    for att_ in ["m5_exact", "m5_jitter"]:
        for nm in ["det_exact", "det_cell"]:
            r = paired(sub[sub.attacker == att_], "noise_mode", "random", nm, "fid_test", ["dataset", "victim", "seed"])
            KEY["E5a_tests"][f"{sk}|{att_}|random→{nm}"] = r
    r = paired(sub[sub.noise_mode == "random"], "attacker", "m1", "m5_exact", "fid_test", ["dataset", "victim", "seed"])
    KEY["E5a_tests"][f"{sk}|random|m1→m5_exact"] = r
fig, axs = plt.subplots(1, 2, figsize=(8, 3.1), sharey=True)
for ax, sk in zip(axs, ["mlp_soft", "dt"]):
    ss = s[s.surrogate == sk]
    for i, nm in enumerate(["random", "det_exact", "det_cell"]):
        x = ss[ss.noise_mode == nm].set_index("attacker").loc[["m1", "m5_exact", "m5_jitter"]]
        ax.bar(np.arange(3) + i * 0.27, x["mean"], 0.27, yerr=[x["mean"] - x.lo, x.hi - x["mean"]], capsize=2, label=nm)
    ax.set_xticks(np.arange(3) + 0.27); ax.set_xticklabels(["1 lần", "lặp 5 (đúng)", "lặp 5 (+jitter)"], fontsize=7)
    ax.set_title(f"surrogate: {sk}", fontsize=8)
axs[0].set_ylabel("fidelity (Q=500, gauss0.3)"); axs[0].legend(fontsize=7, title="kiểu nhiễu", title_fontsize=7)
figsave(fig, "fig5_adaptive")

b5 = e5[e5.exp == "E5b"]
ub5 = e5[e5.exp == "E5b_utility"]
s = summarize(b5[b5.surrogate == "mlp_soft"], ["defense", "strategy"], "fid_test")
s["fid"] = s.apply(fm, axis=1)
fl = summarize(b5[b5.surrogate == "mlp_soft"], ["defense", "strategy"], "ood_flag_rate_queries")
s["% truy vấn bị cổng"] = (100 * fl["mean"]).round(1).values
order = ["none"] + [f"gated_p{p}_s{g}" for p in (90, 95, 99) for g in (0.3, 0.5)]
t5b = s.pivot_table(index="defense", columns="strategy", values="fid", aggfunc="first").loc[order]
fl_p = s.pivot_table(index="defense", columns="strategy", values="% truy vấn bị cổng").loc[order]
t5b = t5b.join(fl_p.add_prefix("%cổng "))
ut_s = summarize(ub5, ["defense"], "util_acc").set_index("defense")
fr_s = summarize(ub5, ["defense"], "ood_flag_rate_test").set_index("defense")
base = rd("E2")
base_u = base[(base.exp == "E2_utility") & (base.defense == "none")]
t5b["util acc"] = [f"{base_u.util_acc.mean():.3f}" if d == "none" else f"{ut_s.loc[d, 'mean']:.3f}" for d in order]
t5b["% test bị cổng"] = ["0.0" if d == "none" else f"{100 * fr_s.loc[d, 'mean']:.1f}" for d in order]
save(t5b.reset_index(), "T_E5b")
KEY["E5b_tests"] = {}
for dname in order[1:]:
    for st in ["uniform", "pool", "mixup"]:
        sub = b5[(b5.surrogate == "mlp_soft") & (b5.strategy == st)]
        KEY["E5b_tests"][f"{dname}|{st}"] = paired(sub, "defense", "none", dname, "fid_test", ["dataset", "victim", "seed"])
fig, ax = plt.subplots(figsize=(8, 3.2))
sub = s.set_index(["defense", "strategy"])
for i, st in enumerate(["uniform", "pool", "mixup"]):
    x = s[s.strategy == st].set_index("defense").loc[order]
    ax.bar(np.arange(len(order)) + i * 0.27, x["mean"], 0.27, yerr=[x["mean"] - x.lo, x.hi - x["mean"]], color=COL[st], capsize=1.5, label=st)
ax.set_xticks(np.arange(len(order)) + 0.27); ax.set_xticklabels(order, rotation=25, fontsize=7)
ax.set_ylabel("fidelity (Q=500, MLP mềm)"); ax.legend(fontsize=7)
figsave(fig, "fig6_gate")

# ===================================================================== E0 ===
e0 = rd("E0")
g0 = e0.groupby(["dataset", "defense", "strategy"])
t0 = g0.agg(fid_mean=("fid_test", "mean"), fid_sd=("fid_test", "std"), n_nan=("fid_test", lambda x: int(x.isna().sum())),
            err=("logit_rel_err", "median"), usable=("usable_rows", "mean"), q=("queries", "first"), unk=("unknowns", "first")).reset_index()
t0["fid (victim LR)"] = t0.apply(lambda r: f"{r.fid_mean:.3f} ± {0 if np.isnan(r.fid_sd) else r.fid_sd:.3f}", axis=1)
t0["sai số logit tương đối (trung vị)"] = t0.err.map(lambda v: f"{v:.1e}")
t0["hàng dùng được/tổng"] = t0.apply(lambda r: f"{r.usable:.0f}/{r.q}", axis=1)
t0["lần thất bại"] = t0.n_nan
t0 = t0[["dataset", "defense", "strategy", "fid (victim LR)", "sai số logit tương đối (trung vị)", "hàng dùng được/tổng", "lần thất bại"]]
save(t0, "T_E0")

# ============================================================ phân tích lỗi ===
try:
    er = pd.read_csv(RAW / "error_samples.csv")
    er["margin_bin"] = pd.cut(er.margin, [-0.001, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0001], labels=["<0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–0.9", ">0.9"])
    mb = er.groupby(["dataset", "margin_bin"], observed=True).agg(n=("disagree", "size"), bất_đồng=("disagree", "mean")).reset_index()
    save(mb, "T_err_margin")
    er["dist_q"] = er.groupby("dataset").dist_to_queries.transform(lambda x: pd.qcut(x, 4, labels=["Q1 (gần)", "Q2", "Q3", "Q4 (xa)"]))
    dq = er.groupby(["dataset", "dist_q"], observed=True).disagree.mean().reset_index()
    save(dq, "T_err_dist")
    pc = er.groupby(["dataset", "v_pred"]).disagree.agg(["mean", "size"]).reset_index().rename(columns={"mean": "bất đồng", "size": "n"})
    save(pc, "T_err_class")
    sp = {ds: stats.spearmanr(g.margin, g.disagree)[0] for ds, g in er.groupby("dataset")}
    spd = {ds: stats.spearmanr(g.dist_to_queries, g.disagree)[0] for ds, g in er.groupby("dataset")}
    KEY["spearman_margin_disagree"], KEY["spearman_dist_disagree"] = sp, spd
    KEY["disagree_rate"] = er.groupby(["dataset", "victim"]).disagree.mean().round(4).reset_index().to_dict(orient="records")
    KEY["victim_wrong_among_disagree"] = er[er.disagree == 1].groupby("dataset").victim_wrong.mean().to_dict()
    # lỗi theo cặp lớp (victim -> surrogate), top 3 mỗi dataset
    cf = er[er.disagree == 1].groupby(["dataset", "v_pred", "s_pred"]).size().reset_index(name="n")
    cf = cf.sort_values(["dataset", "n"], ascending=[True, False]).groupby("dataset").head(3)
    save(cf, "T_err_pairs")
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    for ds in ["breast_cancer", "wine", "digits"]:
        g = mb[mb.dataset == ds]; axs[0].plot(range(len(g)), g["bất_đồng"], "o-", label=ds)
        g = dq[dq.dataset == ds]; axs[1].plot(range(len(g)), g["disagree"], "o-", label=ds)
    axs[0].set_xticks(range(6)); axs[0].set_xticklabels(["<0.2", "0.2–.4", ".4–.6", ".6–.8", ".8–.9", ">.9"], fontsize=7)
    axs[0].set_xlabel("margin của victim (top1−top2)"); axs[0].set_ylabel("tỉ lệ bất đồng"); axs[0].legend(fontsize=7)
    axs[1].set_xticks(range(4)); axs[1].set_xticklabels(["Q1 gần", "Q2", "Q3", "Q4 xa"], fontsize=7)
    axs[1].set_xlabel("khoảng cách tới điểm đã truy vấn (tứ phân vị)")
    figsave(fig, "fig7_errors")
except FileNotFoundError:
    print("Chưa có error_samples.csv - bỏ qua phân tích lỗi")

# ================================================================== chi phí ===
fit = summarize(e1, ["surrogate"], "fit_seconds")
fit["giây/lần fit"] = fit.apply(lambda r: f"{r['mean']:.3f}", axis=1)
fit_ds = summarize(e1, ["dataset", "surrogate"], "fit_seconds")
tm = pd.read_json(RAW / "_timings.jsonl", lines=True)
tm = tm.groupby("group").agg(records=("records", "sum"), wall_seconds=("wall_seconds", "sum"), max_rss_mb=("max_rss_mb", "max")).reset_index()
tm["wall_phút"] = (tm.wall_seconds / 60).round(2)
save(tm[["group", "records", "wall_phút", "max_rss_mb"]], "T_cost_groups")
save(fit_ds.assign(giây=fit_ds["mean"].map(lambda v: f"{v:.3f}"))[["dataset", "surrogate", "giây"]], "T_cost_fit")
if (RAW / "BENCH.json").exists():
    bj = json.load(open(RAW / "BENCH.json"))
    br = [{"cấu hình": k, "p50 ms": round(v["p50_ms"], 2), "p95 ms": round(v["p95_ms"], 2), "query/s": round(v["queries_per_s"], 1)}
          for k, v in bj.items() if isinstance(v, dict)]
    save(pd.DataFrame(br), "T_bench")
    KEY["bench_rss_mb"] = bj["max_rss_mb"]
fig, ax = plt.subplots(figsize=(5.5, 3))
fs = fit_ds.pivot_table(index="surrogate", columns="dataset", values="mean").loc[["lr", "dt", "mlp", "mlp_soft"]]
fs.plot.bar(ax=ax, logy=True, rot=0); ax.set_ylabel("giây / lần huấn luyện surrogate")
figsave(fig, "fig8_cost")

# ===================================================== tóm tắt số liệu chính ===
def pick(df, **kw):
    q = df
    for k, v in kw.items():
        q = q[q[k] == v]
    return q.iloc[0]

KEY["n_records"] = {n: int(len(rd(n))) for n in ["E0", "E1", "E2", "E3", "E5"]}
KEY["seeds"] = int(e1.seed.nunique())
json.dump(KEY, open(TAB / "key_numbers.json", "w"), indent=2, ensure_ascii=False, default=float)
print("OK - bảng ở", TAB, "- hình ở", FIG)
