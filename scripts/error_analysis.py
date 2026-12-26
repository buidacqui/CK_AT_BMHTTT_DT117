"""Phân tích lỗi: surrogate bất đồng với victim ở đâu? (margin, khoảng cách tới điểm đã hỏi, lớp)."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from extlab.attacks import SimOracle, collect
from extlab.core import BundleCache, derive_seed, make_service
from extlab.experiments import defense, load_config
from extlab.models import Surrogate

cfg = load_config("configs/default.yaml")
cache = BundleCache(cfg)
rows = []
for ds in cfg["datasets"]:
    for vk in cfg["victims"]:
        for seed in cfg["seeds"][:5]:
            B = cache.get(ds, vk, seed)
            svc = make_service(B, defense(cfg, "none"))
            rng = np.random.default_rng(derive_seed("ERR", ds, vk, seed))
            X, out = collect("pool", SimOracle(svc), 500, B.attack_ctx(), rng)
            sur = Surrogate("mlp", B.n_classes, seed).fit(X, out)
            ps = sur.predict(B.X_test)
            sd = B.X_pool.std(0); sd = np.where(sd == 0, 1, sd)
            d, _ = cKDTree(X / sd).query(B.X_test / sd)
            P = np.sort(B.v_proba_test, 1)
            for i in range(len(ps)):
                rows.append(dict(dataset=ds, victim=vk, seed=seed, margin=P[i, -1] - P[i, -2],
                                 dist_to_queries=d[i], v_pred=int(B.v_pred_test[i]), s_pred=int(ps[i]),
                                 y_true=int(B.y_test[i]), disagree=int(ps[i] != B.v_pred_test[i]),
                                 victim_wrong=int(B.v_pred_test[i] != B.y_test[i])))
df = pd.DataFrame(rows)
df.to_csv("results/raw/error_samples.csv", index=False)
print(df.groupby(["dataset", "victim"]).disagree.mean().round(4))
