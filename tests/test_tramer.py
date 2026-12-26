import numpy as np
import pytest
from extlab.tramer import (Victim, errors, retrain_adaptive, retrain_uniform, solve_binary, solve_logratio, solve_softmax_ce)


def test_binary_lr_is_recovered_exactly_with_d_plus_1_queries():
    v = Victim("breast_cancer", 0)
    rng = np.random.default_rng(0)
    X = v.uniform(v.d + 1, rng)
    f, used = solve_binary(X, v.proba(X))
    e = errors(v, f, rng)
    assert used == v.d + 1 and e["R_test"] == 0 and e["R_unif"] == 0 and e["TV_unif"] < 1e-9
    assert v.queries == v.d + 1 + 0 or v.queries >= v.d + 1


@pytest.mark.parametrize("ds", ["iris", "wine"])
def test_softmax_recovery_with_k_queries_and_with_logratio(ds):
    v = Victim(ds, 1)
    rng = np.random.default_rng(1)
    X = v.uniform(v.n_params, rng)
    f, _ = solve_softmax_ce(X, v.proba(X))
    assert errors(v, f, rng)["R_unif"] == 0
    X = v.uniform(v.d + 1, rng)
    g, _ = solve_logratio(X, v.proba(X))
    assert errors(v, g, rng)["TV_unif"] < 1e-9


def test_adaptive_retraining_not_worse_than_uniform_at_large_budget():
    v = Victim("wine", 2)
    m = 50 * v.n_params
    ru = np.mean([errors(v, retrain_uniform(v, m, np.random.default_rng(s)), np.random.default_rng(9))["R_unif"] for s in range(3)])
    ra = np.mean([errors(v, retrain_adaptive(v, m, np.random.default_rng(s)), np.random.default_rng(9))["R_unif"] for s in range(3)])
    assert ra <= ru + 1e-9


def test_query_counter_counts_every_oracle_call():
    v = Victim("iris", 0)
    v.proba(v.uniform(7, np.random.default_rng(0)))
    v.label(v.uniform(5, np.random.default_rng(0)))
    assert v.queries == 12
