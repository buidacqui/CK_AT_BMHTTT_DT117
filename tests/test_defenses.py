import numpy as np
import pytest
from extlab.core import make_service
from extlab.defenses import DefenseConfig, OODScorer


def svc(B, **kw):
    return make_service(B, DefenseConfig(name="t", **kw))


def test_output_modes_shapes(bundle_bc):
    X = bundle_bc.X_test[:7]
    P = svc(bundle_bc, output="probs").respond(X)
    assert P.shape == (7, 2) and np.allclose(P.sum(1), 1)
    R = svc(bundle_bc, output="round1").respond(X)
    assert np.allclose(R * 10, np.round(R * 10))               # bội của 0.1
    L = svc(bundle_bc, output="label").respond(X)
    assert L.shape == (7,) and L.dtype.kind == "i"


def test_label_mode_matches_argmax_without_noise(bundle_bc):
    X = bundle_bc.X_test
    assert np.array_equal(svc(bundle_bc, output="label").respond(X), bundle_bc.model.predict(X))


def test_deterministic_noise_is_repeatable_and_random_is_not(bundle_bc):
    X = bundle_bc.X_test[:5]
    d = svc(bundle_bc, output="probs", sigma=0.3, deterministic=True)
    assert np.array_equal(d.respond(X), d.respond(X))
    r = svc(bundle_bc, output="probs", sigma=0.3, deterministic=False)
    assert not np.array_equal(r.respond(X), r.respond(X))


def test_noise_cell_quantization_merges_nearby_points(bundle_bc):
    x = bundle_bc.X_test[:1]
    s = svc(bundle_bc, output="probs", sigma=0.3, deterministic=True, noise_grid=0.5)
    tiny = x + 1e-4 * bundle_bc.X_pool.std(0)
    assert np.allclose(s.respond(x), s.respond(tiny), atol=1e-3)   # cùng khóa nhiễu => cùng nhiễu


def test_flip_rate_close_to_target(bundle_bc):
    rng = np.random.default_rng(0)
    X = bundle_bc.X_test[rng.integers(0, len(bundle_bc.X_test), 1)] + 1e-3 * rng.standard_normal((2000, 30))
    clean = svc(bundle_bc, output="label").respond(X)
    flipped = svc(bundle_bc, output="label", flip=0.2).respond(X)
    assert abs((clean != flipped).mean() - 0.2) < 0.04


def test_ood_gate_flags_uniform_but_not_test(bundle_bc):
    B = bundle_bc
    ood = OODScorer(pct=99).fit(B.X_victim)
    rng = np.random.default_rng(1)
    U = B.lo + (B.hi - B.lo) * rng.random((300, B.n_features))
    assert (ood.gate(U) > 0).mean() > 0.9 and ood.gate(U).mean() > 0.6
    assert (ood.gate(B.X_test) > 0).mean() < 0.1
    assert ((ood.gate(U) >= 0) & (ood.gate(U) <= 1)).all()


def test_gated_defense_preserves_in_distribution_utility(bundle_bc):
    B = bundle_bc
    clean = svc(B, output="probs").respond(B.X_test).argmax(1)
    gated = svc(B, output="probs", gate=True, gate_sigma=0.5).respond(B.X_test).argmax(1)
    assert (clean == gated).mean() > 0.97
