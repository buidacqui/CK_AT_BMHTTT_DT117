from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn import datasets as skd
from sklearn.model_selection import StratifiedShuffleSplit

META = {
    "breast_cancer": {
        "loader": skd.load_breast_cancer,
        "source": "UCI ML Repository - Breast Cancer Wisconsin (Diagnostic); bản đi kèm scikit-learn",
        "license": "CC BY 4.0 (đối chiếu trên trang UCI ngày 11/12/2026; DOI 10.24432/C5DW2B)",
        "personal_data": "Đặc trưng ảnh tế bào đã ẩn danh hóa; không có định danh cá nhân",
    },
    "wine": {
        "loader": skd.load_wine,
        "source": "UCI ML Repository - Wine; bản đi kèm scikit-learn",
        "license": "CC BY 4.0 (đối chiếu trên trang UCI ngày 11/12/2026; DOI 10.24432/C5PC7J)",
        "personal_data": "Thông số hóa học của rượu; không có dữ liệu cá nhân",
    },
    "iris": {
        "loader": skd.load_iris,
        "source": "UCI ML Repository - Iris; bản đi kèm scikit-learn (dùng cho đối chiếu với Tramèr et al. 2016)",
        "license": "CC BY 4.0 (đối chiếu trên trang UCI ngày 11/12/2026; DOI 10.24432/C56C76)",
        "personal_data": "Số đo hoa; không có dữ liệu cá nhân",
    },
    "digits": {
        "loader": skd.load_digits,
        "source": "UCI ML Repository - Optical Recognition of Handwritten Digits (tập test 1797 mẫu); bản đi kèm scikit-learn",
        "license": "CC BY 4.0 (đối chiếu trên trang UCI ngày 11/12/2026; DOI 10.24432/C50P49)",
        "personal_data": "Ảnh chữ số 8x8 đã ẩn danh hóa; không có định danh cá nhân",
    },
}


class LeakageError(RuntimeError):
    """Ném ra khi các tập train/pool/test chia sẻ mẫu."""


def load_raw(name: str) -> tuple[np.ndarray, np.ndarray]:
    b = META[name]["loader"]()
    return np.asarray(b.data, dtype=np.float64), np.asarray(b.target, dtype=np.int64)


def row_hash(x: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(x, dtype=np.float64).tobytes()).hexdigest()


def dedupe(X: np.ndarray, y: np.ndarray):
    """Loại các hàng trùng lặp tuyệt đối; loại hẳn các nhóm trùng đặc trưng nhưng khác nhãn."""
    first: dict[str, int] = {}
    keep: list[int] = []
    n_dup = 0
    conflicts: set[str] = set()
    for i, x in enumerate(X):
        h = row_hash(x)
        if h in first:
            n_dup += 1
            if y[first[h]] != y[i]:
                conflicts.add(h)
        else:
            first[h] = i
            keep.append(i)
    keep = [i for i in keep if row_hash(X[i]) not in conflicts]
    info = {
        "n_in": int(len(X)),
        "n_exact_duplicates_removed": int(n_dup),
        "n_conflicting_label_groups_dropped": int(len(conflicts)),
        "n_out": int(len(keep)),
    }
    return X[keep], y[keep], info


def assert_no_leakage(X: np.ndarray, parts: dict[str, np.ndarray]) -> None:
    """Kiểm tra các tập không chồng chéo cả về chỉ số lẫn nội dung hàng."""
    names = list(parts)
    hashes = {k: {row_hash(X[i]) for i in idx} for k, idx in parts.items()}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ia, ib = set(parts[names[a]].tolist()), set(parts[names[b]].tolist())
            if ia & ib:
                raise LeakageError(f"Chồng chéo chỉ số giữa {names[a]} và {names[b]}")
            if hashes[names[a]] & hashes[names[b]]:
                raise LeakageError(f"Chồng chéo nội dung hàng giữa {names[a]} và {names[b]}")


def split_three(X, y, seed: int, fracs=(0.4, 0.3, 0.3)) -> dict[str, np.ndarray]:
    """Chia phân tầng thành: victim (chủ API huấn luyện, bí mật), pool (attacker
    biết, không nhãn), test (đánh giá)."""
    f_v, f_p, f_t = fracs
    s1 = StratifiedShuffleSplit(n_splits=1, test_size=f_t, random_state=seed)
    rest, test = next(s1.split(X, y))
    s2 = StratifiedShuffleSplit(n_splits=1, test_size=f_p / (f_v + f_p), random_state=seed + 1000)
    a, b = next(s2.split(X[rest], y[rest]))
    parts = {"victim": rest[a], "pool": rest[b], "test": test}
    assert_no_leakage(X, parts)
    return parts


def canonical_sha256(X: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()


def quality_stats(X: np.ndarray, y: np.ndarray) -> dict:
    counts = np.bincount(y)
    return {
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(counts)),
        "class_counts": counts.tolist(),
        "imbalance_ratio_max_over_min": float(counts.max() / counts.min()),
        "n_missing": int(np.isnan(X).sum()),
        "n_constant_features": int((X.std(axis=0) == 0).sum()),
        "feature_min": float(X.min()),
        "feature_max": float(X.max()),
    }


def prepare_all(out_dir: str | Path, names=None) -> dict:
    """Sinh dữ liệu dẫn xuất (npz) + manifest.json (nguồn, giấy phép, checksum, thống kê)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = names or list(META)
    manifest = {
        "prepared_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "note": "Dữ liệu đi kèm gói scikit-learn nên không có bước tải từ mạng; "
                "'ngày tải' = ngày chạy prepare_data.py. SHA-256 tính trên byte chuẩn hóa của (X float64, y int64).",
        "datasets": {},
    }
    for n in names:
        X, y = load_raw(n)
        Xd, yd, info = dedupe(X, y)
        path = out / f"{n}.npz"
        np.savez(path, X=Xd, y=yd)
        manifest["datasets"][n] = {
            "source": META[n]["source"],
            "license": META[n]["license"],
            "personal_data": META[n]["personal_data"],
            "dedupe": info,
            "sha256_raw": canonical_sha256(X, y),
            "sha256_deduped": canonical_sha256(Xd, yd),
            "file": str(path.name),
            "quality": quality_stats(Xd, yd),
            "schema": {"features": "float64 (n, d)", "label": "int64 (n,)"},
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def load_prepared(name: str, data_dir: str | Path = "data/derived"):
    p = Path(data_dir) / f"{name}.npz"
    if not p.exists():  # tự chuẩn bị nếu chưa có
        prepare_all(data_dir, [name])
    z = np.load(p)
    return z["X"], z["y"]
