"""Hình EDA và sơ đồ kiến trúc/ranh giới tin cậy -> results/figures."""
import sys
from pathlib import Path
sys.path.insert(0, "src")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from extlab.core import BundleCache
from extlab.experiments import load_config

FIG = Path("results/figures"); FIG.mkdir(parents=True, exist_ok=True)
cfg = load_config("configs/default.yaml"); cache = BundleCache(cfg)
names = cfg["datasets"]
fig, ax = plt.subplots(2, 3, figsize=(9, 5.4))
for j, ds in enumerate(names):
    B = cache.get(ds, "mlp", 0)
    parts = [("victim-train", B.X_victim), ("attacker-pool", B.X_pool), ("test", B.X_test)]
    d = np.load(f"data/derived/{ds}.npz"); X, y = d["X"], d["y"]
    ax[0, j].bar(*np.unique(y, return_counts=True), color="#4472c4")
    ax[0, j].set_title(f"{ds}: số mẫu mỗi lớp")
    sc = StandardScaler().fit(X); p = PCA(2, random_state=0).fit(sc.transform(X))
    for (lab, Z), col in zip(parts, ("#d62728", "#1f77b4", "#2ca02c")):
        q = p.transform(sc.transform(Z)); ax[1, j].scatter(q[:, 0], q[:, 1], s=5, alpha=.5, label=lab, color=col)
    ax[1, j].set_title(f"{ds}: PCA ba phần chia (seed 0)")
ax[1, 0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "eda_overview.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 3.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
def box(x, y, t, c="#dbe5f1", w=14, h=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3", fc=c, ec="#333"))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->"))
box(1, 18, "Máy khách /\nkẻ tấn công", "#f4cccc")
box(22, 18, "Xác thực key\n401 / 403"); box(40, 18, "Kiểm tra đầu vào\n413 / 422")
box(58, 18, "Token bucket\n429"); box(80, 27, "Victim\n(MLP / RF)", "#d9ead3"); box(80, 9, "Phòng thủ đầu ra\nnhiễu, cổng OOD", "#fff2cc")
arr(15.5, 22.5, 21.5, 22.5); arr(36.5, 22.5, 39.5, 22.5); arr(54.5, 22.5, 57.5, 22.5); arr(72.5, 24, 79.5, 30)
arr(87, 26.5, 87, 18.5); arr(79.5, 12, 8, 12); arr(8, 12, 8, 17.5)
ax.axvline(19, color="red", ls="--"); ax.text(19.5, 38, "ranh giới tin cậy", color="red", fontsize=8)
ax.text(42, 13, "chỉ đầu ra đã qua phòng thủ rời máy chủ", fontsize=8)
fig.savefig(FIG / "architecture.png", dpi=150, bbox_inches="tight")
print("OK")
