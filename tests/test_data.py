import numpy as np
import pytest
from extlab.data import (LeakageError, assert_no_leakage, canonical_sha256, dedupe, load_raw,
                         prepare_all, split_three)


def test_dedupe_removes_exact_duplicates_and_conflicts():
    X = np.array([[1.0, 2], [1, 2], [3, 4], [3, 4], [5, 6]])
    y = np.array([0, 0, 1, 0, 1])           # nhóm [3,4] có nhãn mâu thuẫn
    Xd, yd, info = dedupe(X, y)
    assert info["n_exact_duplicates_removed"] == 2
    assert info["n_conflicting_label_groups_dropped"] == 1
    assert len(Xd) == 2 and {tuple(r) for r in Xd} == {(1.0, 2.0), (5.0, 6.0)}


@pytest.mark.parametrize("name", ["breast_cancer", "wine", "digits"])
def test_split_is_disjoint_stratified_and_deterministic(name):
    X, y = load_raw(name)
    a = split_three(X, y, seed=3)
    b = split_three(X, y, seed=3)
    for k in a:
        assert np.array_equal(a[k], b[k])
    assert sum(len(v) for v in a.values()) == len(X)
    for cls in np.unique(y):                  # mọi lớp có mặt ở tập test
        assert (y[a["test"]] == cls).any()
    assert not set(a["victim"]) & set(a["pool"]) and not set(a["victim"]) & set(a["test"])


def test_leakage_guard_raises_on_index_and_content_overlap():
    X = np.arange(20, dtype=float).reshape(10, 2)
    with pytest.raises(LeakageError):
        assert_no_leakage(X, {"a": np.array([0, 1]), "b": np.array([1, 2])})
    X[5] = X[0]                               # trùng nội dung khác chỉ số
    with pytest.raises(LeakageError):
        assert_no_leakage(X, {"a": np.array([0, 1]), "b": np.array([5, 6])})


def test_manifest_checksum_is_stable(tmp_path):
    m1 = prepare_all(tmp_path / "a", ["wine"])
    m2 = prepare_all(tmp_path / "b", ["wine"])
    assert m1["datasets"]["wine"]["sha256_deduped"] == m2["datasets"]["wine"]["sha256_deduped"]
    X, y = load_raw("wine")
    assert m1["datasets"]["wine"]["sha256_raw"] == canonical_sha256(X, y)
