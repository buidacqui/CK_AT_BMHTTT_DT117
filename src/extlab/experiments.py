"""Ma trận thí nghiệm có kiểm soát. Mỗi bản ghi (dict) = một ô cấu hình, ghi ra JSONL.
Không có bước "chọn kết quả tốt nhất": mọi ô trong cấu hình đều được chạy và lưu."""
from __future__ import annotations

import itertools
import json
import logging
import time
from pathlib import Path

import numpy as np
import yaml

try:
    import resource          # chỉ có trên Linux/macOS
except ImportError:          # Windows
    resource = None

from .attacks import GuardedOracle, SimOracle, collect, eq_logits, equation_solving
from .core import (BundleCache, derive_seed, fit_and_eval, legit_utility, make_service)
from .defenses import DefenseConfig, ExtractionDetector, OODScorer
from .ratelimit import LimiterConfig, TokenBucket

log = logging.getLogger("extlab")


class Writer:
    def __init__(self, path: Path, append: bool = False):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a" if append else "w", encoding="utf-8")
        self.n = 0

    def write(self, rec: dict):
        self.f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
        self.f.flush()
        self.n += 1

    def close(self):
        self.f.close()


def defense(cfg: dict, name: str, **override) -> DefenseConfig:
    d = dict(cfg["defenses"][name])
    d.update(override)
    return DefenseConfig.from_dict(name, d)


def surrogates_for(dcfg: DefenseConfig, kinds=("lr", "dt", "mlp", "mlp_soft")):
    return [k for k in kinds if not (k == "mlp_soft" and dcfg.output == "label")]


def cells(cfg, victims=None):
    for ds in cfg["datasets"]:
        for vk in (victims or cfg["victims"]):
            for seed in cfg["seeds"]:
                yield ds, vk, seed


# ------------------------------------------------------------------ E1 ---
def run_E1(cfg, cache, w):
    e = cfg["E1"]
    for ds, vk, seed in cells(cfg):
        B = cache.get(ds, vk, seed)
        for dname in e["outputs"]:
            dc = defense(cfg, dname)
            svc = make_service(B, dc)
            for strat in e["strategies"]:
                rng = np.random.default_rng(derive_seed("E1", ds, vk, seed, dname, strat))
                orc = SimOracle(svc)
                X, out = collect(strat, orc, max(e["budgets"]), B.attack_ctx(), rng)
                for b in e["budgets"]:
                    for sk in surrogates_for(dc):
                        r = fit_and_eval(sk, X[:b], out[:b], B, seed)
                        w.write(dict(exp="E1", dataset=ds, victim=vk, seed=seed, defense=dname,
                                     strategy=strat, budget=b, surrogate=sk, victim_acc=B.victim_acc, **r))
        log.info("E1 %s %s seed=%s done", ds, vk, seed)


# ------------------------------------------------------------------ E2 ---
def run_E2(cfg, cache, w):
    e = cfg["E2"]
    for ds, vk, seed in cells(cfg):
        B = cache.get(ds, vk, seed)
        for dname in e["defenses"]:
            dc = defense(cfg, dname)
            svc = make_service(B, dc)
            u = legit_utility(svc, B)
            w.write(dict(exp="E2_utility", dataset=ds, victim=vk, seed=seed, defense=dname,
                         victim_acc=B.victim_acc, **u))
            for strat in e["strategies"]:
                rng = np.random.default_rng(derive_seed("E2", ds, vk, seed, dname, strat))
                orc = SimOracle(svc)
                X, out = collect(strat, orc, e["budget"], B.attack_ctx(), rng)
                for sk in surrogates_for(dc):
                    r = fit_and_eval(sk, X, out, B, seed)
                    w.write(dict(exp="E2", dataset=ds, victim=vk, seed=seed, defense=dname, strategy=strat,
                                 budget=e["budget"], surrogate=sk, victim_acc=B.victim_acc, **r))
        log.info("E2 %s %s seed=%s done", ds, vk, seed)


# ------------------------------------------------------------------ E3 ---
def _legit_reject(rate, burst, qps, horizon, seed):
    rng = np.random.default_rng(seed)
    n = rng.poisson(qps * horizon)
    ts = np.sort(rng.random(n) * horizon)
    tb = TokenBucket(rate, burst, 0.0)
    rej = sum(0 if tb.allow(t)[0] else 1 for t in ts)
    return n, rej


def run_E3(cfg, cache, w):
    e = cfg["E3"]
    dc = defense(cfg, "none")
    T = e["horizon_seconds"]
    legit_seeds = [] if cfg.get("skip_legit") else cfg["seeds"]
    for seed in legit_seeds:  # tiện ích của người dùng hợp lệ dưới rate limit
        for r, lq in itertools.product(e["rates"], e["legit_qps"]):
            n, rej = _legit_reject(r, e["burst"], lq, T, derive_seed("legit", r, lq, seed))
            w.write(dict(exp="E3_legit", seed=seed, rate=r, legit_qps=lq, n_requests=int(n),
                         n_rejected=int(rej), reject_rate=rej / max(n, 1)))
    for ds, vk, seed in cells(cfg):
        B = cache.get(ds, vk, seed)
        for r, K in itertools.product(e["rates"], e["keys"]):
            svc = make_service(B, dc, LimiterConfig(rate=r, burst=e["burst"]))
            orc = SimOracle(svc, n_keys=K, qps=50.0, horizon=T)
            rng = np.random.default_rng(derive_seed("E3", ds, vk, seed, r, K))
            X, out = collect(e["strategy"], orc, e["desired_budget"], B.attack_ctx(), rng)
            base = dict(exp="E3", dataset=ds, victim=vk, seed=seed, rate=r, keys=K,
                        desired=e["desired_budget"], accepted=int(orc.accepted), rejected=int(orc.rejected),
                        sim_seconds=orc.t, exhausted=bool(orc.exhausted), victim_acc=B.victim_acc)
            if len(X) < 5:
                w.write(dict(**base, surrogate="none", fid_test=float("nan")))
                continue
            for sk in ("mlp_soft", "dt"):
                w.write(dict(**base, surrogate=sk, **fit_and_eval(sk, X, out, B, seed)))
        log.info("E3 %s %s seed=%s done", ds, vk, seed)


# ------------------------------------------------------------------ E5 ---
def run_E5(cfg, cache, w):
    e = cfg["E5"]
    Q = e["budget"]
    # (a) nhiễu xác định vs ngẫu nhiên, attacker lấy trung bình truy vấn lặp
    modes = {"random": dict(deterministic=False), "det_exact": dict(deterministic=True),
             "det_cell": dict(deterministic=True, noise_grid=0.1)}
    atk = {"m1": (1, 0.0), "m5_exact": (5, 0.0), "m5_jitter": (5, 0.01)}
    for ds, vk, seed in cells(cfg):
        B = cache.get(ds, vk, seed)
        for mname, mo in modes.items():
            dc = defense(cfg, e["avg_noise_defense"], **mo)
            for aname, (m, rj) in atk.items():
                svc = make_service(B, dc)
                orc = SimOracle(svc)
                rng = np.random.default_rng(derive_seed("E5a", ds, vk, seed, mname, aname))
                X, out = collect("pool", orc, Q, B.attack_ctx(), rng, repeats=m, repeat_jitter=rj)
                for sk in ("mlp_soft", "dt"):
                    w.write(dict(exp="E5a", dataset=ds, victim=vk, seed=seed, noise_mode=mname, attacker=aname,
                                 queries=int(orc.accepted), unique_points=len(X), surrogate=sk,
                                 victim_acc=B.victim_acc, **fit_and_eval(sk, X, out, B, seed)))
        # (b) ablation cổng OOD + attacker thích nghi (mixup)
        for pct, sg in itertools.product(e["gate_pcts"], e["gate_sigmas"]):
            dc = defense(cfg, "gated_probs", gate_sigma=sg, gate_pct=pct)
            ood = OODScorer(pct=pct, width=dc.gate_width).fit(B.X_victim)
            dc.name = f"gated_p{pct}_s{sg}"
            svc = make_service(B, dc, ood=ood)
            u = legit_utility(svc, B)
            u["ood_flag_rate_test"] = float((ood.gate(B.X_test) > 0).mean())
            w.write(dict(exp="E5b_utility", dataset=ds, victim=vk, seed=seed, defense=dc.name,
                         gate_pct=pct, gate_sigma=sg, victim_acc=B.victim_acc, **u))
            for strat in e["gate_strategies"]:
                orc = SimOracle(svc)
                rng = np.random.default_rng(derive_seed("E5b", ds, vk, seed, pct, sg, strat))
                X, out = collect(strat, orc, Q, B.attack_ctx(), rng)
                flag = float((ood.gate(X) > 0).mean())
                for sk in ("mlp_soft", "dt"):
                    w.write(dict(exp="E5b", dataset=ds, victim=vk, seed=seed, defense=dc.name, gate_pct=pct,
                                 gate_sigma=sg, strategy=strat, budget=Q, surrogate=sk,
                                 ood_flag_rate_queries=flag, victim_acc=B.victim_acc,
                                 **fit_and_eval(sk, X, out, B, seed)))
        # mốc tham chiếu không phòng thủ cho cả 3 chiến lược (kể cả mixup)
        dc = defense(cfg, "none")
        svc = make_service(B, dc)
        for strat in e["gate_strategies"]:
            orc = SimOracle(svc)
            rng = np.random.default_rng(derive_seed("E5b", ds, vk, seed, "none", strat))
            X, out = collect(strat, orc, Q, B.attack_ctx(), rng)
            for sk in ("mlp_soft", "dt"):
                w.write(dict(exp="E5b", dataset=ds, victim=vk, seed=seed, defense="none", gate_pct=0,
                             gate_sigma=0.0, strategy=strat, budget=Q, surrogate=sk, ood_flag_rate_queries=0.0,
                             victim_acc=B.victim_acc, **fit_and_eval(sk, X, out, B, seed)))
        log.info("E5 %s %s seed=%s done", ds, vk, seed)


# ------------------------------------------------------------------ E0 ---
def run_E0(cfg, cache, w):
    e = cfg["E0"]
    for ds, vk, seed in cells(cfg, victims=["lr"]):
        B = cache.get(ds, vk, seed)
        d = B.n_features
        n_q = 2 * (d + 1)
        D = B.model.decision_function(B.X_test)
        Ztrue = D[:, None] if D.ndim == 1 else D[:, 1:] - D[:, [0]]
        for dname in e["defenses"]:
            dc = defense(cfg, dname)
            svc = make_service(B, dc)
            for strat in e["strategies"]:
                rng = np.random.default_rng(derive_seed("E0", ds, seed, dname, strat))
                ctx = B.attack_ctx(jitter=0.3)
                orc = SimOracle(svc)
                X, P = collect(strat, orc, n_q, ctx, rng)
                W, n_ok = equation_solving(X, P)
                rec = dict(exp="E0", dataset=ds, victim="lr", seed=seed, defense=dname, strategy=strat,
                           queries=int(n_q), usable_rows=int(n_ok), unknowns=int(d + 1),
                           victim_acc=B.victim_acc)
                if W is None or (Ztrue.shape[1] != W.shape[1]):
                    w.write(dict(**rec, fid_test=float("nan"), logit_rel_err=float("nan")))
                    continue
                Zh = eq_logits(W, B.X_test)
                pred = Zh.argmax(1) if Ztrue.shape[1] > 1 else (Zh[:, 1] > 0).astype(int)
                if Ztrue.shape[1] == 1:
                    pred = (Zh[:, 1] > 0).astype(int)
                w.write(dict(**rec, fid_test=float((pred == B.v_pred_test).mean()),
                             logit_rel_err=float(np.linalg.norm(Zh[:, 1:] - Ztrue) / np.linalg.norm(Ztrue))))
        log.info("E0 %s seed=%s done", ds, seed)


# ------------------------------------------------------------------ E6a ---
def run_E6a(cfg, cache, w):
    """Chiến lược mới (coreset, hybrid). Cùng ô/ngân sách/bộ thay thế như E1 để so sánh trực tiếp."""
    e = cfg["E6a"]
    for ds, vk, seed in cells(cfg):
        B = cache.get(ds, vk, seed)
        for dname in e["outputs"]:
            dc = defense(cfg, dname)
            svc = make_service(B, dc)
            for strat in e["strategies"]:
                rng = np.random.default_rng(derive_seed("E6a", ds, vk, seed, dname, strat))
                orc = SimOracle(svc)
                X, out = collect(strat, orc, max(e["budgets"]), B.attack_ctx(), rng)
                for b in e["budgets"]:
                    for sk in surrogates_for(dc):
                        r = fit_and_eval(sk, X[:b], out[:b], B, seed)
                        w.write(dict(exp="E6a", dataset=ds, victim=vk, seed=seed, defense=dname,
                                     strategy=strat, budget=b, surrogate=sk, victim_acc=B.victim_acc, **r))
        log.info("E6a %s %s seed=%s done", ds, vk, seed)


# ------------------------------------------------------------------ E6b ---
def run_E6b(cfg, cache, w):
    """Bộ phát hiện trích xuất theo key vs cổng OOD theo truy vấn vs không phòng thủ.
    Người dùng hợp lệ: truy vấn i.i.d. từ tập test (phân phối thật)."""
    e = cfg["E6b"]
    Q = e["budget"]
    for ds, vk, seed in cells(cfg):
        B = cache.get(ds, vk, seed)
        ood = OODScorer(pct=99, width=0.25).fit(B.X_victim)
        svc_none = make_service(B, defense(cfg, "none"))
        svc_pen = make_service(B, defense(cfg, "penalty0.5"))
        # --- người dùng hợp lệ ---
        rng = np.random.default_rng(derive_seed("E6b_legit", ds, vk, seed))
        idx = rng.permutation(len(B.X_test))[: e["legit_queries"]]
        XL, yL = B.X_test[idx], B.y_test[idx]
        for theta in e["thetas"]:
            det = ExtractionDetector(e["window"], theta)
            st = det.observe("legit", ood.gate(XL) > 0)
            out = np.where(st[:, None], svc_pen.respond(XL), svc_none.respond(XL))
            w.write(dict(exp="E6b_legit", dataset=ds, victim=vk, seed=seed, theta=theta,
                         flagged_any=bool(st.any()), flagged_frac=float(st.mean()),
                         util_acc=float((out.argmax(1) == yL).mean()),
                         util_acc_undefended=float((svc_none.respond(XL).argmax(1) == yL).mean()),
                         victim_acc=B.victim_acc))
        # --- kẻ tấn công ---
        for strat in e["strategies"]:
            def fit_rows(tag, X, out, **extra):
                for sk in ("mlp_soft", "dt"):
                    w.write(dict(exp="E6b", dataset=ds, victim=vk, seed=seed, defense=tag, strategy=strat,
                                 budget=Q, surrogate=sk, victim_acc=B.victim_acc, **extra,
                                 **fit_and_eval(sk, X, out, B, seed)))
            # mốc: không phòng thủ
            rng = np.random.default_rng(derive_seed("E6b", ds, vk, seed, "none", strat))
            X, out = collect(strat, SimOracle(svc_none), Q, B.attack_ctx(), rng)
            fit_rows("none", X, out, theta=0.0, detected=False, first_flag=-1, flagged_frac=0.0)
            # đối chứng: cổng OOD theo truy vấn (biến thể đã có)
            dc = defense(cfg, "gated_probs")
            svc_g = make_service(B, dc, ood=OODScorer(pct=99, width=dc.gate_width).fit(B.X_victim))
            rng = np.random.default_rng(derive_seed("E6b", ds, vk, seed, "gated", strat))
            X, out = collect(strat, SimOracle(svc_g), Q, B.attack_ctx(), rng)
            fit_rows("gated_probs", X, out, theta=0.0, detected=False, first_flag=-1, flagged_frac=0.0)
            # cải tiến: bộ phát hiện theo key
            for theta in e["thetas"]:
                det = ExtractionDetector(e["window"], theta)
                orc = GuardedOracle(svc_none, svc_pen, det, ood)
                rng = np.random.default_rng(derive_seed("E6b", ds, vk, seed, "det", strat))
                X, out = collect(strat, orc, Q, B.attack_ctx(), rng)
                fit_rows(f"detector_t{theta}", X, out, theta=theta, detected=orc.first_flag is not None,
                         first_flag=-1 if orc.first_flag is None else int(orc.first_flag),
                         flagged_frac=orc.n_flagged / max(orc.accepted, 1))
        log.info("E6b %s %s seed=%s done", ds, vk, seed)


GROUPS = {"E0": run_E0, "E1": run_E1, "E2": run_E2, "E3": run_E3, "E5": run_E5,
          "E6a": run_E6a, "E6b": run_E6b}


def load_config(path: str) -> dict:
    return yaml.safe_load(open(path, encoding="utf-8"))


def run_group(name: str, cfg: dict, out_dir: str, cache: BundleCache | None = None, append: bool = False):
    cache = cache or BundleCache(cfg)
    path = Path(out_dir) / "raw" / f"{name}.jsonl"
    w = Writer(path, append)
    t0 = time.perf_counter()
    GROUPS[name](cfg, cache, w)
    secs = time.perf_counter() - t0
    w.close()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else 0.0  # 0 = không đo được
    rec = dict(group=name, wall_seconds=secs, records=w.n, max_rss_mb=rss)
    with open(Path(out_dir) / "raw" / "_timings.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    log.info("Nhóm %s: %d bản ghi, %.1fs, RSS tối đa %.0f MB", name, w.n, secs, rss)
    return rec
