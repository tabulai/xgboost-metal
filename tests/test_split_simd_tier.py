"""SIMD-group screened split kernels and host node cutoffs keep exact trees."""
import itertools

import numpy as np
import pytest
import xgboost as xgb

from test_gpu_tree import assert_identical, profile
from test_histogram_missing import inputs, layout
from test_split_subtraction_fusion import fit

# One pair is enough to select the SIMD-group kernels on every level.
FORCE = {"metal_split_simd_tier": 1, "metal_split_simd_pairs": 1}
OFF = {"metal_split_simd_tier": 0}


def compare(X, y, *, params=None, expected_active=1, **kwargs):
    params = {"metal_split_screening": 1, **(params or {})}
    expected, controls = fit(X, y, 1, params={**params, **OFF}, **kwargs)
    actual, stats = fit(X, y, 1, params={**params, **FORCE}, **kwargs)
    assert_identical(expected, actual)
    assert all(item["tuning"]["split_simd_tier"] == 0 for item in controls)
    if expected_active is not None:
        assert all(item["tuning"]["split_simd_tier"] == expected_active for item in stats)
    return actual, stats


@pytest.mark.parametrize("kind,bins,depth", list(itertools.product(
    ["dense", "missing", "csr"], [2, 33, 256], [3, 8])))
def test_gpu_tree_layouts_and_bins(kind, bins, depth):
    X, y = inputs(rows=1025, density=0.4)
    X = np.nan_to_num(X) if kind == "dense" else layout(X, "csr") if kind == "csr" else X
    _, stats = compare(X, y, bins=bins, rounds=2, params={"max_depth": depth})
    assert all(item["tuning"]["gpu_tree"] == 1 for item in stats)


@pytest.mark.parametrize("params", [
    {}, {"metal_split_node_cutoff": 0}, {"metal_split_inherit_parent": 0},
    {"metal_compact_splits": 1}, {"metal_fused_score": 0}, {"metal_fast_stats": 0},
    {"metal_terminal_histogram_elision": 0}, {"metal_split_screening_root": 1},
    {"objective": "binary:logistic"}, {"reg_lambda": 0, "min_child_weight": 0},
    {"colsample_bynode": 0.5}, {"subsample": 0.5}])
def test_gpu_tree_scorers_and_options(params):
    X, y = inputs(rows=2049, density=0.7)
    if params.get("objective") == "binary:logistic":
        y = (y > np.median(y)).astype(np.float32)
    compare(X, y, bins=64, rounds=3, params={"max_depth": 7, **params})


@pytest.mark.parametrize("params", [{"max_depth": 12}, {"max_depth": 14, "metal_split_node_cutoff": 0},
                                    {"max_depth": 12, "metal_split_inherit_parent": 0},
                                    {"max_depth": 12, "metal_fused_score": 0},
                                    {"grow_policy": "lossguide", "max_leaves": 31}])
@pytest.mark.parametrize("missing", [False, True])
def test_host_driver(params, missing):
    X, y = inputs(rows=3073, density=0.8)
    if not missing:
        X = np.nan_to_num(X)
    _, stats = compare(X, y, bins=256, rounds=2,
                       params={"metal_gpu_tree": 0, "metal_fallback_parallel_splits": 1, **params},
                       expected_active=None)
    assert all(item["tuning"]["gpu_tree"] == 0 for item in stats)
    assert any(item["tuning"]["split_simd_tier"] == 1 for item in stats)


def test_host_node_cutoff_matches_per_feature_screening():
    """The host batches' node cutoff (cleared per batch) only skips losing work."""
    X, y = inputs(rows=4097, density=0.9)
    X = np.nan_to_num(X)
    params = {"metal_gpu_tree": 0, "metal_fallback_parallel_splits": 1, "max_depth": 12,
              "metal_split_screening": 1}
    expected, controls = fit(X, y, 1, bins=256, rounds=3, params={**params, "metal_split_node_cutoff": 0})
    actual, stats = fit(X, y, 1, bins=256, rounds=3, params=params)
    assert_identical(expected, actual)
    assert all(item["tuning"]["split_node_cutoff"] == 0 for item in controls)
    assert all(item["tuning"]["split_node_cutoff"] == 1 for item in stats)


def test_default_selects_simd_tier_on_wide_levels():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(20000, 64)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] * X[:, 2]).astype(np.float32)
    data = xgb.DMatrix(X, label=y)
    narrow = xgb.Booster({"max_depth": 3, "max_bin": 64, "seed": 1}, [data])
    narrow.update(data, 0)
    assert profile(narrow)["tuning"]["split_simd_tier"] == 0
    wide = xgb.Booster({"max_depth": 8, "max_bin": 64, "seed": 1}, [data])
    wide.update(data, 0)
    assert profile(wide)["tuning"]["split_simd_tier"] == 1


def test_screening_counters_match_without_node_cutoff():
    """Without the node cutoff both forms classify and score the same candidates."""
    X, y = inputs(rows=4097, density=0.8)
    data = xgb.DMatrix(X, label=y)
    counters = []
    for tier in (OFF, FORCE):
        model = xgb.Booster(dict(max_depth=8, max_bin=256, seed=3, base_score=0,
                                 metal_split_screening_stats=1, metal_split_node_cutoff=0, **tier), [data])
        for iteration in range(2):
            model.update(data, iteration)
        counters.append(profile(model)["split_screening"])
    assert counters[0] == counters[1]
    assert counters[1]["candidates"] > counters[1]["certified"] > 0
