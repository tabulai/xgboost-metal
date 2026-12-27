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


@pytest.mark.parametrize("groups", [1, 3])
@pytest.mark.parametrize("mismatch", [False, True])
def test_signed_gradient_bins_reconstruct_hessians(groups, mismatch):
    X, y = zero_heavy(rows=16385, cols=67)
    params = dict(max_depth=5, metal_features_per_group=4, metal_fused_hist_eval=1,
                  metal_fused_min_depth=1, metal_histogram_skip_first_bin=1,
                  metal_histogram_unit_hessian=0)
    rng = np.random.default_rng(494)
    g = rng.standard_normal((len(y), groups)).astype(np.float32)
    g[::19] = 0
    h = np.abs(g)
    if mismatch:
        # One output needs the general path while the others can keep the
        # single signed accumulator per row.
        h[-1, -1] += 0.25
    if groups > 1:
        params.update(objective="multi:softprob", num_class=groups)
        y = np.digitize(y, np.quantile(y, [1 / 3, 2 / 3])).astype(np.float32)
    actual, stats = compare(X, y, bins=256, params=params, rounds=2, custom=lambda pred, dm: (g, h))
    assert all(r["tuning"]["histogram_skip_first_bin"] for r in stats)


@pytest.mark.parametrize("rows,groups", [(8191, 1), (8192, 1), (16401, 3), (66003, 1)])
@pytest.mark.parametrize("minimum", [0.0, 2.5])
def test_small_cover_features_in_descendants(rows, groups, minimum):
    X, y = zero_heavy(rows=rows, cols=69)
    # The final features have right cover below, equal to or just above
    # the minimum. Exercise incomplete groups and constant columns too.
    X[:, -8:] = 0
    for i in range(1, 8):
        X[:i, -i] = 1
    g = np.where(y[:, None] > np.arange(groups) * 0.25, -0.5, 0.5).astype(np.float32)
    h = np.abs(g)
    if groups > 1:
        y = np.digitize(y, np.quantile(y, [1 / 3, 2 / 3])).astype(np.float32)
        h[0, 2] += 0.25
    params = dict(max_depth=5, min_child_weight=minimum, metal_features_per_group=4,
                  metal_fused_hist_eval=1, metal_fused_min_depth=1,
                  metal_histogram_skip_first_bin=1, metal_histogram_unit_hessian=0)
    if groups > 1:
        params.update(objective="multi:softprob", num_class=groups)
    _, stats = compare(X, y, bins=256, params=params, rounds=2, custom=lambda pred, dm: (g, h))
    assert all(r["tuning"]["histogram_skip_first_bin"] for r in stats)


@pytest.mark.parametrize("groups", [1, 3])
@pytest.mark.parametrize("bins", [64, 256])
def test_floored_hessians_preserve_tiny_residuals(groups, bins):
    X, y = zero_heavy(rows=16387, cols=69)
    rng = np.random.default_rng(2748)
    g = rng.standard_normal((len(X), groups), dtype=np.float32) * np.float32(0.0005)
    # Saturated rows have tiny but nonzero quantized Hessians. Include
    # odd/even residuals as well as both signs of nonzero gradients.
    g[::7] = 0
    g[1::7] = np.float32(2.1e-17)
    g[2::7] = np.float32(-5.4e-17)
    h = np.maximum(np.abs(g), np.float32(1e-16))
    params = dict(max_depth=5, min_child_weight=0, metal_features_per_group=4,
                  metal_fused_hist_eval=1, metal_fused_min_depth=1,
                  metal_histogram_skip_first_bin=1, metal_histogram_unit_hessian=0)
    if groups > 1:
        y = np.digitize(y, np.quantile(y, [1 / 3, 2 / 3])).astype(np.float32)
        params.update(objective="multi:softprob", num_class=groups)
        h[-1, 1] += np.float32(0.125)
        h[:, 2] = np.abs(g[:, 2])
    _, stats = compare(X, y, bins=bins, params=params, rounds=2, custom=lambda pred, dm: (g, h))
    assert all(r["tuning"]["histogram_skip_first_bin"] for r in stats)


@pytest.mark.parametrize("direction", [0, 1, 2])
def test_cover_threshold_at_root_and_siblings(direction):
    X, y = zero_heavy(rows=16384, cols=65, seed=1393)
    X[:, 4] = np.arange(len(X)) % 2
    X[:, 5] = np.arange(len(X)) // 2 % 2
    # Exact root covers of 2, 3 and 4. The last group can also split
    # each child at exactly the minimum; the middle group cannot.
    h = np.broadcast_to(np.array([2, 3, 4], dtype=np.float32) / len(X), (len(X), 3)).copy()
    g = np.where(X[:, 4:5] > 0, -h, h)
    g[X[:, 5] > 0, 2] = 0
    y = np.arange(len(X)) % 3
    results = []
    for enabled in [0, 1]:
        params = dict(max_depth=4, min_child_weight=float(np.nextafter(np.float32(1), np.float32(direction))),
                      num_class=3, objective="multi:softprob", metal_histogram_first_bin=enabled,
                      metal_features_per_group=4, metal_fused_hist_eval=enabled, metal_fused_min_depth=1,
                      metal_histogram_skip_first_bin=enabled, metal_histogram_unit_hessian=0)
        result, stats = fit(X, y, 1, bins=256, params=params, rounds=2, custom=lambda pred, dm: (g, h))
        assert all(r["tuning"]["histogram_skip_first_bin"] == enabled for r in stats)
        results.append(result)
    assert_identical(*results)


@pytest.mark.parametrize("bins", [7, 128, 256])
@pytest.mark.parametrize("bin_predicate", [0, 1])
def test_root_gradient_codes_match_full_precision(bins, bin_predicate):
    X, target = zero_heavy(rows=16413, cols=73, seed=121)
    rng = np.random.default_rng(4944)
    exponents = rng.integers(-90, 46, (len(X), 4))
    g = np.ldexp(rng.uniform(-1.0, 1.0, exponents.shape).astype(np.float32), exponents)
    # One value with nearly all the mass, occasional near-zero
    # residuals in the next group, and an unrestricted final group.
    g[0, 0] = np.float32(2.0 ** 76)
    g[:, 1] *= np.float32(2.0 ** -56)
    g[::3, 1] = np.float32(-1.0e-17)
    g[::7, 1] = 0
    h = np.abs(g)
    h[:, 1] = np.maximum(h[:, 1], np.float32(1.0e-16))
    h[-1, 3] += np.float32(2.0 ** 46)
    y = np.digitize(target, [-0.1, 0.1, 0.5]).astype(np.float32)
    results = []
    for packed in [0, 1]:
        params = dict(max_depth=4, min_child_weight=0, objective="multi:softprob", num_class=4,
                      metal_histogram_first_bin=1, metal_histogram_skip_first_bin=1,
                      metal_features_per_group=4, metal_root_gradient_codes=packed,
                      metal_fused_hist_eval=1, metal_fused_min_depth=1,
                      metal_partition_bin_predicate=bin_predicate)
        result, stats = fit(X, y, 1, bins=bins, params=params, rounds=2, custom=lambda pred, dm: (g, h))
        assert all(r["tuning"]["histogram_skip_first_bin"] for r in stats)
        results.append(result)
    assert_identical(*results)


@pytest.mark.parametrize("negative", [False, True])
@pytest.mark.parametrize("minimum", [0.0, 1.0, 9.75])
def test_cover_bounds_require_nonnegative_hessians(negative, minimum):
    X, y = zero_heavy(16513, 67, seed=983)
    X[:, 0] = np.arange(len(X)) % 2
    X[:, 1] = 0
    X[:256, 1] = np.arange(256)
    g = np.where(X[:, 0] > 0, 0.75, -0.5).astype(np.float32)
    g[:128] -= np.float32(3.0)
    h = np.full(len(X), 0.25, np.float32)
    h[128:256] = np.float32(-0.25 if negative else 0)
    params = dict(max_depth=5, min_child_weight=minimum, metal_features_per_group=4,
                  metal_fused_hist_eval=1, metal_fused_min_depth=1, metal_histogram_skip_first_bin=1,
                  metal_histogram_unit_hessian=0)
    _, stats = compare(X, y, bins=256, params=params, rounds=2, custom=lambda pred, dm: (g, h))
    assert all(r["tuning"]["histogram_skip_first_bin"] for r in stats)


@pytest.mark.parametrize("reg,minimum", [(1.0, 1.0), (0.125, 1.0), (1.0, 0.25)])
@pytest.mark.parametrize("mismatch", [False, True])
def test_fused_small_gradient_deficits(reg, minimum, mismatch):
    X, y = zero_heavy(16384, 35, seed=701)
    X[:, 0] = np.arange(len(y)) % 2
    X[:, 1] = np.arange(len(y)) % 8192 < 128
    # Both signs occur as parents. Each smaller grandchild has unit
    # cover, with opposing gradient mass bracketing the 3/8 deficit.
    x = np.arange(len(y))
    h = np.full((len(y), 4), 1 / 128, dtype=np.float32)
    g = np.where(X[:, :1] > 0, h, -h)
    g[(x % 8192)[:, None] < 2 * np.array([11, 12, 13, 32])] *= -1
    if mismatch:
        # One group keeps the same parent statistics but has a profitable
        # split because the per-row signed-cover condition no longer holds.
        g[:128, 1] *= -4
        g[128:256, 1] += np.where(X[128:256, 0] > 0, 1, -1) * (5 * 40 / 64 / 128)
    params = dict(max_depth=4, reg_lambda=reg, min_child_weight=minimum,
                  objective="multi:softprob", num_class=4, metal_features_per_group=4,
                  metal_fused_min_depth=1, metal_histogram_unit_hessian=0)
    results = []
    for enabled in [0, 1]:
        result, _ = fit(X, x % 4, 1, bins=256, rounds=1, custom=lambda pred, dm: (g, h),
                        params={**params, "metal_fused_hist_eval": enabled})
        results.append(result)
    assert_identical(*results)


@pytest.mark.parametrize("depth", [2, 3, 6])
@pytest.mark.parametrize("rows", [16385, 131077])
def test_empty_bin_chunks_and_exact_ties(rows, depth):
    rng = np.random.default_rng(325)
    X = rng.integers(0, 256, size=(rows, 35)).astype(np.float32)
    part = np.arange(rows) % 4
    X[:, 0] = part // 2
    X[:, 1] = part % 2
    # The root sees all 256 bins. Each child lacks entire groups of 32
    # consecutive bins. Unit-magnitude gradients inside a pure child tie
    # at more positions than a SIMD group can hold, forcing exact scoring.
    mid = (X[:, 2:] > 64) & (X[:, 2:] <= 160)
    X[:, 2:][mid == (part[:, None] < 2)] = 0
    g = np.where(part == 2, -1, 1).astype(np.float32)
    h = np.ones_like(g)
    params = dict(max_depth=depth, reg_lambda=0, metal_features_per_group=4,
                  metal_fused_hist_eval=1, metal_fused_min_depth=1,
                  metal_histogram_skip_first_bin=1, metal_histogram_unit_hessian=0)
    _, stats = compare(X, g, bins=256, rounds=2, params=params, custom=lambda pred, dm: (g, h))
    assert all(r["tuning"]["histogram_skip_first_bin"] and r["tuning"]["fused_hist_eval"]
               for r in stats)


@pytest.mark.parametrize("case", [
    "dense", "w4", "tail", "missing", "minimum", "custom", "sampled", "quantile",
])
def test_rounded_gradient_plane(case):
    rows, cols = (32768, 16) if case == "minimum" else (65537, 33 if case == "tail" else 32)
    rng = np.random.default_rng(731)
    X = rng.integers(-128, 128, (rows, cols)).astype(np.float32)
    y = (X[:, 0] * X[:, 1] + X[:, 2] / 8).astype(np.float32)
    params = dict(max_depth=7, metal_histogram_first_bin=0)
    if case == "missing":
        X[rng.random(X.shape) < 0.15] = np.nan
    if case == "sampled":
        params["subsample"] = 0.7
    if case == "w4":
        params["metal_features_per_group"] = 4

    def train(enabled):
        def objective(prediction, matrix):
            nonlocal iteration
            g = prediction - matrix.get_label()
            h = np.ones_like(g)
            # Change the certificate each round while reusing the buffers.
            if iteration % 2:
                h[::5] = 0.5
            iteration += 1
            return g, h

        iteration = 0
        return fit(X, y, 1, params={**params, "metal_histogram_gradient_plane": enabled},
                   bins=256, rounds=3, custom=objective if case == "custom" else None,
                   quantile=case == "quantile")

    expected, _ = train(0)
    actual, stats = train(1)
    assert_identical(expected, actual)
    if case != "sampled":
        active = [s["tuning"]["histogram_unit_hessian"] for s in stats]
        assert active == ([1, 0, 1] if case == "custom" else [1, 1, 1])
