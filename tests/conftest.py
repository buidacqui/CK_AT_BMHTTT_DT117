import numpy as np
import pytest
from extlab.core import BundleCache
from extlab.experiments import load_config


@pytest.fixture(scope="session")
def cfg():
    c = load_config("configs/default.yaml")
    c["seeds"] = [0]
    return c


@pytest.fixture(scope="session")
def bundle_bc(cfg):
    return BundleCache(cfg).get("breast_cancer", "mlp", 0)


@pytest.fixture(scope="session")
def bundle_lr(cfg):
    return BundleCache(cfg).get("breast_cancer", "lr", 0)
