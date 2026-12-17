"""Private bin-0 histogram sums keep exact trees and are selected for zero-heavy data."""
import itertools

import numpy as np
import pytest
import xgboost as xgb

from test_gpu_tree import assert_identical, profile
from test_split_subtraction_fusion import fit


def zero_heavy(rows=2049, cols=13, missing=False, seed=11):
    """Nonnegative features that are mostly zero, like MNIST pixels."""
    rng = np.random.default_rng(seed)
    X = (rng.random((rows, cols)) < 0.25) * rng.integers(1, 256, (rows, cols))
    X = (X / 255.0).astype(np.float32)
    y = (X[:, 0] - X[:, 1] * X[:, 2] + X[:, 3] + 0.1 * rng.normal(size=rows)).astype(np.float32)
    if missing:
        X[rng.random(X.shape) < 0.1] = np.nan
    return X, y


def compare(X, y, *, params=None, expected_active=1, **kwargs):
    params = params or {}
    expected, controls = fit(X, y, 1, params={**params, "metal_histogram_first_bin": 0}, **kwargs)
    actual, stats = fit(X, y, 1, params={**params, "metal_histogram_first_bin": 1}, **kwargs)
    assert_identical(expected, actual)
    assert all(item["tuning"]["histogram_first_bin"] == 0 for item in controls)
    assert all(item["tuning"]["histogram_first_bin"] == expected_active for item in stats)
    return actual, stats


@pytest.mark.parametrize("bins,missing,group,packed", list(itertools.product(
    [2, 33, 255, 256], [False, True], [1, 2, 4, 8], [0, 16])))
def test_bin_codes_groups_and_packing(bins, missing, group, packed):
    X, y = zero_heavy(missing=missing)
    params = {"max_depth": 6, "metal_features_per_group": group, "metal_histogram_packed_bins": packed}
    compare(X, y, bins=bins, rounds=2, params=params)


@pytest.mark.parametrize("params", [
    {}, {"metal_histogram_i32": 0}, {"metal_histogram_unit_hessian": 0}, {"metal_histogram_present": 1},
    {"metal_histogram_compact_scratch": 1}, {"metal_histogram_schedule": 0},
    {"objective": "binary:logistic"}, {"objective": "multi:softprob", "num_class": 3},
    {"subsample": 0.5}, {"max_depth": 9}])
@pytest.mark.parametrize("missing", [False, True])
def test_objectives_and_dataflow_options(params, missing):
    X, y = zero_heavy(missing=missing)
    if params.get("objective") == "binary:logistic":
        y = (y > np.median(y)).astype(np.float32)
    elif params.get("objective") == "multi:softprob":
        y = np.digitize(y, np.quantile(y, [1 / 3, 2 / 3])).astype(np.float32)
    compare(X, y, bins=256, rounds=3, params={"max_depth": 6, **params})


def test_weighted_rows():
    X, y = zero_heavy()
    weight = np.linspace(0.25, 2, len(y), dtype=np.float32)
    compare(X, y, bins=64, rounds=3, params={"max_depth": 6}, metadata={"weight": weight})


def test_quantile_matrix():
    X, y = zero_heavy(missing=True)
    compare(X, y, bins=64, rounds=3, params={"max_depth": 6}, quantile=True)


@pytest.mark.parametrize("schedule,cert_i32,bins", [(1, 0, 256), (2, 1, 256), (2, 1, 33)])
def test_reconstruct_bin_zero_from_tile_total(schedule, cert_i32, bins):
    X, y = zero_heavy(rows=8193, cols=65)
    params = {
        "max_depth": 6,
        "metal_features_per_group": 4,
        "metal_histogram_rows": 2048,
        "metal_histogram_schedule": schedule,
        "metal_histogram_skip_first_bin": 1,
        "metal_histogram_unit_hessian": 0,
        "metal_histogram_i32": cert_i32,
        "metal_split_simd_pairs": 1,
    }
    _, stats = compare(X, y, bins=bins, rounds=3, params=params)
    assert all(item["tuning"]["histogram_skip_first_bin"] == 1 for item in stats)
    assert all(item["tuning"]["root_screening"] == 1 for item in stats)


def test_selected_by_first_bin_share():
    X, y = zero_heavy(rows=8193, cols=32)
    data = xgb.DMatrix(X, label=y)
    model = xgb.Booster({"max_depth": 6, "seed": 1}, [data])
    model.update(data, 0)
    assert profile(model)["tuning"]["histogram_first_bin"] == 1
    rng = np.random.default_rng(3)
    continuous = rng.normal(size=X.shape).astype(np.float32)
    data = xgb.DMatrix(continuous, label=y)
    model = xgb.Booster({"max_depth": 6, "seed": 1}, [data])
    model.update(data, 0)
    assert profile(model)["tuning"]["histogram_first_bin"] == 0
