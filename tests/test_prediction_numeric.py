"""Bitwise comparisons against direct tree traversal and fresh prediction caches."""

import json

import numpy as np
import pytest
import xgboost as xgb

from test_gpu_tree import profile


def problem(objective, rows=1031):
    rng = np.random.default_rng(145)
    X = rng.standard_normal((rows, 9), dtype=np.float32)
    tiny = np.nextafter(np.float32(0), np.float32(1))
    X[:, 0] = np.resize(np.array([-2 * tiny, -tiny, -0.0, 0.0, tiny, 2 * tiny], np.float32), rows)
    y = ((np.arange(rows) % 6 >= 3) + 0.5 * X[:, 1] - X[:, 2]).astype(np.float32)
    X[::3, 0] = np.nan
    X[::5, 1] = np.nan
    params = dict(objective=objective, max_depth=6, max_bin=32, seed=23)
    if objective.startswith("multi:"):
        params["num_class"] = 3
        y = np.digitize(y, [0, 1]).astype(np.float32)
    elif objective.startswith("binary:"):
        y = (y > 0.5).astype(np.float32)
    return params, X, y


def same(a, b):
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("objective", ["reg:squarederror", "binary:logistic", "multi:softprob"])
@pytest.mark.parametrize("rows", [1, 17, 255, 511, 512, 537, 4097])
def test_numeric_prediction_preserves_order_and_leaves(objective, rows):
    params, X, y = problem(objective, max(512, rows))
    data = xgb.DMatrix(X, label=y)
    model = xgb.train(params, data, 19)
    X = X[:rows]
    direct = model.copy()
    direct.set_param("metal_predict_tree_cached", 0)
    groups = params.get("num_class", 1)
    margins = np.linspace(-0.7, 0.3, rows * groups, dtype=np.float32).reshape(rows, groups)
    for lanes in [1, 4, 8, 16, 32]:
        model.set_param("metal_predict_lanes", lanes)
        for kwargs in [{}, {"base_margin": margins}]:
            actual, control = xgb.DMatrix(X, **kwargs), xgb.DMatrix(X, **kwargs)
            for options in [dict(iteration_range=(0, 11)), dict(output_margin=True),
                            dict(iteration_range=(3, 18)), dict(pred_leaf=True, strict_shape=True)]:
                same(model.predict(actual, **options), direct.predict(control, **options))


@pytest.mark.parametrize("objective", ["binary:logistic", "binary:logitraw", "multi:softmax", "multi:softprob"])
def test_prediction_transform_is_cached_only_for_matching_margins(objective):
    params, X, y = problem(objective)
    train = xgb.DMatrix(X, label=y)
    model = xgb.train(params, train, 9)
    query = xgb.DMatrix(X)
    for end in [5, 9, 3, 9]:
        for proba in [False, True, False]:
            kwargs = dict(_metal_proba=proba, iteration_range=(0, end))
            expected = model.predict(xgb.DMatrix(X), **kwargs)
            out = model.predict(query, **kwargs)
            same(out, expected)
            out.fill(np.nan)
            before = profile(model)["command_buffers"]
            model.predict(query, output_margin=True, iteration_range=(0, end))
            same(model.predict(query, **kwargs), expected)
            assert profile(model)["command_buffers"] == before
    groups = params.get("num_class", 1)
    margins = np.linspace(-0.2, 0.9, len(X) * groups, dtype=np.float32).reshape(len(X), groups)
    query.set_base_margin(margins)
    same(model.predict(query), model.predict(xgb.DMatrix(X, base_margin=margins)))
    query.set_base_margin(np.empty(0, dtype=np.float32))
    same(model.predict(query), model.predict(xgb.DMatrix(X)))
    for iteration in range(9, 12):
        model.predict(train)
        model.update(train, iteration)
        same(model.predict(train), model.predict(xgb.DMatrix(X)))
        same(model.predict(query), model.predict(xgb.DMatrix(X)))


@pytest.mark.parametrize("cols", [19, 512, 513, 1024, 2048, 2049])
@pytest.mark.parametrize("objective", ["reg:squarederror", "multi:softprob"])
def test_sparse_numeric_traversal_and_partial_groups(cols, objective):
    params, X, y = problem(objective, rows=1033)
    X[::7] = np.nan
    X[::11, 2:] = np.nan
    r, c = np.nonzero(~np.isnan(X))
    ptr = np.r_[0, np.bincount(r, minlength=len(X)).cumsum()]
    columns = np.linspace(0, cols - 1, X.shape[1], dtype=np.int32)
    csr = xgb.CSRMatrix((X[r, c], columns[c], ptr), shape=(len(X), cols))
    params.update(max_depth=3, max_bin=16)
    model = xgb.train(params, xgb.DMatrix(csr, label=y), 19)
    direct = model.copy()
    direct.set_param("metal_predict_tree_cached", 0)
    groups = params.get("num_class", 1)
    margins = np.linspace(-0.5, 0.1, len(X) * groups, dtype=np.float32).reshape(len(X), groups)
    for lanes in [4, 8, 16]:
        model.set_param("metal_predict_lanes", lanes)
        for kwargs in [{}, {"base_margin": margins}]:
            a, b = xgb.DMatrix(csr, **kwargs), xgb.DMatrix(csr, **kwargs)
            for options in [dict(iteration_range=(0, 7)), dict(output_margin=True),
                            dict(iteration_range=(3, 16)), dict(pred_leaf=True, strict_shape=True), dict()]:
                same(model.predict(a, **options), direct.predict(b, **options))


def test_sparse_prediction_collisions_and_long_rows():
    # Exercise collisions in the same row together with empty, full and
    # over-capacity rows. Keep explicit zeros in the CSR input.
    rows, cols = 1031, 4096
    all_cols = np.arange(cols, dtype=np.int64)
    buckets = ((all_cols * 2654435769) & 0xffffffff) >> 26
    selected = np.flatnonzero(buckets == 63)
    lengths = np.resize(np.array([0, 1, 3, 7, 16, 31, 32, 33, 48]), rows)
    ptr = np.r_[0, lengths.cumsum()]
    idx = np.concatenate([selected[:n] for n in lengths]).astype(np.int32)
    rng = np.random.default_rng(233)
    val = rng.standard_normal(len(idx), dtype=np.float32)
    val[::13] = 0
    csr = xgb.CSRMatrix((val, idx, ptr), shape=(rows, cols))
    dense = np.full((rows, cols), np.nan, dtype=np.float32)
    dense[np.repeat(np.arange(rows), lengths), idx] = val
    y = np.nansum(dense, axis=1)
    train = xgb.DMatrix(csr, label=y)
    model = xgb.train(dict(max_depth=4, max_bin=16), train, 19)
    direct = model.copy()
    direct.set_param("metal_predict_tree_cached", 0)
    expected = direct.predict(xgb.DMatrix(dense))
    for lanes in [4, 8, 16]:
        model.set_param(dict(metal_predict_csr_table=1, metal_predict_lanes=lanes))
        same(model.predict(xgb.DMatrix(csr)), expected)


@pytest.mark.parametrize("groups", [1, 2, 3, 4, 5, 9])
@pytest.mark.parametrize("categorical", [False, True])
def test_regular_forest_prediction_ranges_and_vector_tails(groups, categorical):
    params, X, y = problem("reg:squarederror", rows=1043)
    meta = {}
    if categorical:
        X[:, 4] = np.arange(len(X)) % 41
        y += np.float32(2) * (X[:, 4] % 3 == 1)
        X[::7, 4] = np.nan
        meta = dict(feature_types=["q"] * 4 + ["c"] + ["q"] * 4, enable_categorical=True)
    if groups > 1:
        y = np.column_stack([y + X[:, 2 + k % 2] * k for k in range(groups)])
        params.update(multi_strategy="multi_output_tree")
    else:
        params.update(rate_drop=0.25, one_drop=True)
    data = xgb.DMatrix(X, label=y, **meta)
    model = xgb.train(params, data, 19)
    direct = xgb.Booster(model_file=model.save_raw())
    direct.set_param("metal_predict_tree_cached", 0)
    margins = np.linspace(-1, 1, len(X) * groups, dtype=np.float32).reshape(len(X), groups)
    for lanes in [1, 4, 8, 16, 32]:
        model.set_param("metal_predict_lanes", lanes)
        for base in [None, margins]:
            query = xgb.DMatrix(X, base_margin=base, **meta)
            for bounds in [(0, 7), (0, 19), (3, 16), (0, 2)]:
                same(model.predict(query, iteration_range=bounds), direct.predict(query, iteration_range=bounds))
                if not bounds[0]:
                    options = dict(iteration_range=bounds, pred_leaf=True)
                    same(model.predict(query, **options), direct.predict(query, **options))


@pytest.mark.parametrize("objective", ["reg:squarederror", "binary:logistic"])
@pytest.mark.parametrize("layout", ["parallel", "sliced", "uneven"])
def test_parallel_tree_ranges_preserve_round_order(objective, layout):
    params, X, y = problem(objective, rows=2053)
    params.update(num_parallel_tree=3, colsample_bytree=0.7)
    model = xgb.train(params, xgb.DMatrix(X, label=y), 11)
    if layout == "sliced":
        model = model[1:11:2]
    elif layout == "uneven":
        doc = json.loads(model.save_raw(raw_format="json"))
        forest = doc["learner"]["gradient_booster"]["model"]
        # A loaded forest need not have exactly num_parallel_tree entries
        # in every round. Include two adjacent empty rounds.
        forest["iteration_indptr"] = [0, 3, 3, 3, 5, 9, 11, 19, 21, 28, 31, 33]
        model = xgb.Booster(model_file=bytearray(json.dumps(doc).encode()))
    direct = xgb.Booster(model_file=model.save_raw())
    direct.set_param("metal_predict_tree_cached", 0)
    end = model.num_boosted_rounds()
    for lanes, rows in [(1, 1), (4, 2053), (8, 513), (16, 39), (32, 257)]:
        model.set_param("metal_predict_lanes", lanes)
        x = X[:rows]
        for base in [None, np.linspace(-0.75, 0.5, rows, dtype=np.float32)]:
            matrix = xgb.DMatrix(x, base_margin=base)
            # Extend a cached prefix, request a fresh range, then shrink it.
            for bounds in [(0, 2), (0, end), (1, 3), (2, end), (0, 3)]:
                for margin in [True, False]:
                    opts = dict(iteration_range=bounds, output_margin=margin)
                    same(model.predict(matrix, **opts), direct.predict(matrix, **opts))
            for bounds in [(0, end), (1, 3)]:
                expected = direct.predict(matrix, iteration_range=bounds)
                same(model.inplace_predict(x, base_margin=base, iteration_range=bounds), expected)


@pytest.mark.parametrize("objective,rows,rounds", [
    ("reg:squarederror", 1031, 23), ("multi:softprob", 1031, 23),
    # Grow the cached leaf buffer through 16, 32 and 64 trees on a partial row tile.
    ("reg:squarederror", 8193, 67),
])
def test_dropout_traversal_preserves_training_weights_and_model(objective, rows, rounds):
    params, X, y = problem(objective, rows=rows)
    params.update(rate_drop=0.3, one_drop=True, skip_drop=0.1, sample_type="weighted")
    data = xgb.DMatrix(X, label=y)
    direct, fast = [xgb.train(dict(**params, metal_predict_tree_cached=enabled), data, rounds)
                    for enabled in [0, 1]]
    assert fast.save_raw() == direct.save_raw()
    for training in [False, True, True, False]:
        same(fast.predict(data, training=training), direct.predict(data, training=training))


def test_dropout_cache_growth_retries_after_unsubmitted_copy():
    params, X, y = problem("reg:squarederror", rows=2049)
    params.update(rate_drop=0.2, one_drop=True, seed_per_iteration=True,
                  metal_coalesce_encoders=1, metal_split_threads=256)
    data = xgb.DMatrix(X, label=y)
    control, retry = [xgb.Booster(params, [data]) for _ in range(2)]
    for i in range(17):
        control.update(data, i)
        retry.update(data, i)
    # The 17th existing tree triggers growth. Fail after encoding the copy
    # and before its submission, then retry against an uninterrupted run.
    retry.set_param("metal_split_threads", 17)
    with pytest.raises(xgb.core.XGBoostError, match="metal_split_threads"):
        retry.update(data, 17)
    retry.set_param("metal_split_threads", 256)
    for i in range(17, 20):
        control.update(data, i)
        retry.update(data, i)
    assert control.save_raw() == retry.save_raw()
    same(control.predict(data), retry.predict(data))


@pytest.mark.parametrize("objective", ["reg:squarederror", "multi:softprob"])
@pytest.mark.parametrize("categorical", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
def test_dropout_cache_tracks_the_training_matrix_and_normalization(objective, categorical, sparse):
    params, X, y = problem(objective, rows=4099)
    params.update(max_depth=4, rate_drop=0.3, one_drop=True, skip_drop=0.25,
                  sample_type="weighted", normalize_type="forest", subsample=0.85)
    meta = {}
    if categorical:
        X[:, 2] = np.arange(len(X)) % 43
        meta = dict(feature_types=["q", "q", "c"] + ["q"] * 6, enable_categorical=True)
    if sparse:
        X = pytest.importorskip("scipy.sparse").csr_matrix(X)
    a = xgb.DMatrix(X, label=y, **meta)
    b = xgb.DMatrix(X[::-1].copy(), label=y[::-1].copy(), **meta)
    models = [xgb.train(dict(params, metal_predict_tree_cached=enabled), a, 3) for enabled in [0, 1]]
    query = xgb.DMatrix(X, **meta)
    groups = params.get("num_class", 1)
    margin = np.linspace(-0.6, 0.2, len(y) * groups, dtype=np.float32).reshape(len(y), groups)
    for i in range(3, 24):
        data = b if 7 <= i < 11 else a
        if i == 13:
            a.set_base_margin(margin)
        if i == 17:
            a.set_base_margin(np.empty(0, dtype=np.float32))
        for model in models:
            model.update(data, i)
        assert models[0].save_raw() == models[1].save_raw()
        same(models[1].predict(query), models[0].predict(xgb.DMatrix(X, **meta)))
        before = profile(models[1])["command_buffers"]
        same(models[1].predict(query), models[0].predict(query))
        assert profile(models[1])["command_buffers"] == before
        if i == 19:
            for model in models:
                model.load_model(model.save_raw())
            for enabled, model in enumerate(models):
                model.set_param(dict(params, metal_predict_tree_cached=enabled))


@pytest.mark.parametrize("members", [[], [0, 31, 32, 63], [1, 3, 64, 1024, 16777215]])
@pytest.mark.parametrize("reverse", [False, True])
def test_packed_category_masks_and_imported_lists(members, reverse):
    x = np.arange(1024, dtype=np.float32).reshape(-1, 1) % 8
    model = xgb.train(dict(max_depth=1), xgb.DMatrix(x, label=(x >= 4).astype(np.float32)), 3)
    raw = json.loads(model.save_raw(raw_format="json"))
    for tree in raw["learner"]["gradient_booster"]["model"]["trees"]:
        assert tree["left_children"][0] == 1
        if reverse:
            tree["left_children"][0], tree["right_children"][0] = 2, 1
        tree["split_type"][0] = 1
        tree.update(categories=members, categories_nodes=[0], categories_segments=[0],
                    categories_sizes=[len(members)])
    model.load_model(bytearray(json.dumps(raw).encode()))
    direct = model.copy()
    direct.set_param("metal_predict_tree_cached", 0)
    tiny = np.nextafter(np.float32(0), np.float32(1))
    values = np.array([-tiny, -0., 0., tiny, 1., 1.25, 3., 31., 32., 63.99, 64., 1024.,
                       16777215., 16777216., np.nan], dtype=np.float32)
    test = xgb.DMatrix(np.resize(values, (1025, 1)))
    same(model.predict(test), direct.predict(test))
    same(model.predict(test, pred_leaf=True), direct.predict(test, pred_leaf=True))


@pytest.mark.parametrize("cols,as_csr", [(9, False), (32, False), (73, False), (256, False),
                                          (257, False), (65, True), (128, True), (129, True)])
@pytest.mark.parametrize("objective", ["reg:squarederror", "multi:softprob"])
def test_packed_approximate_contributions(cols, as_csr, objective):
    params, X, y = problem(objective, rows=1039)
    params.update(max_depth=4, rate_drop=0.1, one_drop=True)
    padded = np.full((len(X), cols), np.nan, np.float32)
    padded[:, np.linspace(0, cols - 1, X.shape[1], dtype=np.intp)] = X
    model = xgb.train(params, xgb.DMatrix(padded, label=y), 13)
    direct = model.copy()
    direct.set_param("metal_shap_fast", 0)
    if as_csr:
        r, c = np.nonzero(~np.isnan(padded))
        ptr = np.r_[0, np.bincount(r, minlength=len(X)).cumsum()]
        padded = xgb.CSRMatrix((padded[r, c], c, ptr), shape=padded.shape)
    groups = params.get("num_class", 1)
    margins = np.linspace(-0.1, 0.3, len(X) * groups, dtype=np.float32).reshape(len(X), groups)
    for base in [None, margins]:
        data = xgb.DMatrix(padded, base_margin=base)
        for end in [2, 7, 13]:
            opts = dict(pred_contribs=True, approx_contribs=True, iteration_range=(0, end))
            same(model.predict(data, **opts), direct.predict(data, **opts))


@pytest.mark.parametrize("layout", ["rows", "columns", "reversed", "offset", "empty"])
@pytest.mark.parametrize("objective", ["reg:squarederror", "binary:logistic", "multi:softprob"])
def test_inplace_ingest(layout, objective):
    params, X, y = problem(objective, 2049)
    model = xgb.train(params, xgb.DMatrix(X, label=y), 8)
    if layout == "columns":
        X = np.asfortranarray(X, dtype=np.float64)
    elif layout == "reversed":
        X = X[::-2, ::-1]
    elif layout == "offset":
        X = np.pad(X, ((0, 0), (1, 0)))[:, 1:]
    elif layout == "empty":
        X = X[:0]
    X[::17, 2] = -19
    width = params.get("num_class", 1)
    margins = np.linspace(-1, 1, len(X) * width, dtype=np.float32).reshape(len(X), width)
    for value_type in ["value", "margin"]:
        options = dict(missing=-19, strict_shape=True, predict_type=value_type)
        if len(X):
            options["base_margin"] = margins
        model.set_param("metal_predict_ingest", 0)
        expected = model.inplace_predict(X, **options)
        model.set_param("metal_predict_ingest", 1)
        same(model.inplace_predict(X, **options), expected)


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_inplace_ingest_validation_and_lifetime(dtype):
    params, X, y = problem("binary:logistic")
    model = xgb.train(params, xgb.DMatrix(X, label=y), 4)
    X = X.astype(dtype)
    X[-1, 2] = np.inf
    with pytest.raises(xgb.core.XGBoostError, match="infinity"):
        model.inplace_predict(X)
    expected = model.predict(xgb.DMatrix(X, missing=np.inf))
    same(model.inplace_predict(X, missing=np.inf), expected)
    X[-1, 2] = 0
    X[:, 1] = 99
    same(model.inplace_predict(X), model.predict(xgb.DMatrix(X)))
    X[:, 1] = -99
    same(model.inplace_predict(X), model.predict(xgb.DMatrix(X)))


@pytest.mark.parametrize("objective", ["reg:squarederror", "multi:softprob"])
def test_long_forest_prediction_order(objective):
    params, X, y = problem(objective)
    rounds = 1031
    params.update(max_depth=2, max_bin=8, eta=0.02)
    model = xgb.train(params, xgb.DMatrix(X, label=y), rounds)
    direct = model.copy()
    direct.set_param("metal_predict_tree_cached", 0)
    groups = params.get("num_class", 1)
    for n in [1, 31, 257]:
        query = X[:n]
        margin = np.linspace(-0.75, 0.75, n * groups, dtype=np.float32).reshape(n, groups)
        for begin, end in [(0, 32), (1, 65), (2, 257), (0, 1023), (3, 1027), (1, 1031)]:
            opts = dict(iteration_range=(begin, end), base_margin=margin)
            same(model.inplace_predict(query, **opts), direct.inplace_predict(query, **opts))


@pytest.mark.parametrize("objective", ["reg:squarederror", "multi:softprob"])
@pytest.mark.parametrize("sparse", [False, True])
def test_direct_prediction_subranges(objective, sparse):
    import scipy.sparse as sp

    params, x, y = problem(objective, 4097)
    if sparse:
        x = sp.csr_matrix(x)
    model = xgb.train(params, xgb.DMatrix(x, label=y), 29)
    direct = model.copy()
    direct.set_param({"metal_predict_tree_cached": 0})
    query = xgb.DMatrix(x[:129])
    for begin, end in [(0, 1), (0, 2), (0, 28), (0, 29), (3, 4), (15, 27), (28, 29)]:
        sliced = model[begin:end]
        expected = sliced.predict(query, output_margin=True)
        same(direct.predict(query, output_margin=True, iteration_range=(begin, end)), expected)
        same(model.inplace_predict(x[:129], iteration_range=(begin, end), predict_type="margin"), expected)


@pytest.mark.parametrize("fast", [0, 1])
def test_explanation_scratch_is_initialized(fast):
    params, X, y = problem("reg:squarederror", 2049)
    model = xgb.train(dict(params, max_depth=3, metal_shap_fast=fast), xgb.DMatrix(X, label=y), 19)
    data = xgb.DMatrix(X)
    for kwargs in [dict(pred_contribs=True), dict(pred_interactions=True)]:
        first = model.predict(data, **kwargs)
        # Leave different values in a released allocation of the same size.
        xgb.DMatrix(np.full((len(X), first.size // len(X)), 73, dtype=np.float32))
        again = model.predict(data, **kwargs)
        if kwargs.get("pred_interactions"):
            np.testing.assert_allclose(first, again, rtol=2e-5, atol=2e-5)
        else:
            same(first, again)
        np.testing.assert_allclose(again.reshape(len(X), -1).sum(axis=1),
                                   model.predict(data, output_margin=True), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("cols,depth,rounds", [(17, 6, 9), (49, 2, 7), (128, 6, 35),
                                                (149, 8, 17), (257, 10, 16), (1024, 3, 3), (1025, 3, 3)])
def test_exact_shap_csr_unpack(cols, depth, rounds):
    import scipy.sparse as sp

    data = sp.random(1025, cols, min(0.15, 12 / cols), random_state=33, dtype=np.float32, format="csr")
    train = xgb.DMatrix(data, label=data.sum(axis=1).A1)
    model = xgb.train({"max_depth": depth, "max_bin": 16, "seed": 8}, train, rounds)
    for n in [1, 33, 257]:
        values = data[:n].copy()
        values.data[:values.indptr[1]] = 0
        values.eliminate_zeros()
        query = xgb.DMatrix(values, base_margin=np.linspace(-1, 1, n, dtype=np.float32))
        for interaction in ([False, True] if n <= 33 and cols <= 257 else [False]):
            options = {"pred_interactions": True} if interaction else {"pred_contribs": True}
            model.set_param({"metal_shap_csr_unpack": 0})
            expected = model.predict(query, **options)
            model.set_param({"metal_shap_csr_unpack": 1})
            actual = model.predict(query, **options)
            if interaction:
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
            else:
                np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
                np.testing.assert_allclose(actual.sum(axis=-1), model.predict(query, output_margin=True),
                                           rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("buffer", [True, False])
def test_feature_name_validation_uses_current_names(buffer):
    params, x, y = problem("reg:squarederror")
    names = [f"column-{c}-ƛ" for c in range(x.shape[1])]
    train = xgb.DMatrix(x, label=y, feature_names=names)
    model = xgb.train(params, train, 5)
    data = xgb.DMatrix(x, feature_names=names)
    expected = model.predict(train)

    def predict(validate=True):
        if buffer:
            out = np.empty_like(expected)
            model.predict_to_buffer(data, out, validate_features=validate)
            return out
        return model.predict(data, validate_features=validate)

    same(predict(), expected)
    data.feature_names = names[::-1]
    with pytest.raises(ValueError, match="feature_names mismatch"):
        predict()
    same(predict(False), expected)
    data.feature_names = names
    model.feature_names = ["other"] + names[1:]
    with pytest.raises(ValueError, match="expected other in input data"):
        predict()
    data.feature_names = None
    with pytest.raises(ValueError, match="data did not contain feature names"):
        predict()
    data.feature_names = names
    model.feature_names = None
    same(predict(), expected)
    model.feature_names = names
    same(predict(), expected)


def test_prediction_configs_do_not_reuse_values_or_shapes():
    params, x, y = problem("binary:logistic")
    data = xgb.DMatrix(x, label=y)
    first = xgb.train(params, data, 7)
    second = xgb.train(params, data, 3)
    for model in [first, second, first]:
        for strict in [True, False]:
            for flags in [{}, {"output_margin": True}, {"pred_leaf": True},
                          {"pred_contribs": True, "approx_contribs": True}, {"_metal_proba": True}]:
                options = dict(strict_shape=strict, **flags)
                expected = model.predict(data, **options)
                arr = np.empty_like(expected)
                assert model.predict_to_buffer(data, arr, **options) == expected.shape
                same(arr, expected)
                expected.fill(-7)
                same(model.predict(data, **options), arr)
        for f in [model.predict, lambda d, **kw: model.predict_to_buffer(d, arr, **kw)]:
            with pytest.raises(ValueError, match="One type of prediction"):
                f(data, pred_leaf=True, output_margin=True)


@pytest.mark.parametrize("depth", [2, 4, 6, 8, 10])
def test_explanation_append_matches_fresh_model(depth):
    params, x, y = problem("reg:squarederror", 6553)
    train = xgb.DMatrix(x, label=y)
    query = xgb.DMatrix(x[:99])
    model = xgb.Booster(dict(params, max_depth=depth, seed=42), [train])
    for i in range(9):
        model.update(train, i)
        if i in (0, 1, 4, 8):
            fresh = xgb.Booster(model_file=model.save_raw())
            for approximate in (True, False):
                kw = dict(pred_contribs=True, approx_contribs=approximate)
                same(model.predict(query, **kw), fresh.predict(query, **kw))


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("depth", [5, 8, 12])
def test_asymmetric_explanation_paths(depth, sign):
    # Alternate the labels with decreasing magnitudes. Each split peels
    # off a single leaf on the same side, repeatedly using one feature.
    x = np.arange(18, dtype=np.float32)
    y = (2 * (x % 2) - 1) * (1 - x * 0.01)
    params = dict(max_depth=depth, max_bin=32, min_child_weight=0, reg_lambda=0, base_score=0)
    model = xgb.train(params, xgb.DMatrix((x * sign)[:, None], label=y), 1)
    query = xgb.DMatrix(np.tile(np.r_[x * sign, np.nan], 5)[:, None])
    margin = model.predict(query, output_margin=True)
    contrib = model.predict(query, pred_contribs=True)
    inter = model.predict(query, pred_interactions=True)
    np.testing.assert_allclose(contrib.sum(1), margin, atol=2e-5)
    np.testing.assert_allclose(inter.sum(-1), contrib, atol=2e-5)
    model.set_param("metal_shap_fast", 0)
    np.testing.assert_allclose(model.predict(query, pred_contribs=True), contrib, atol=2e-5)
    np.testing.assert_allclose(model.predict(query, pred_interactions=True), inter, atol=2e-5)


@pytest.mark.parametrize("features", [3, 5, 8, 10, 15])
def test_explanation_full_stack(features):
    # With the last split folded into its parent, 32 splits exercise all
    # 31 stack slots. Reverse direction repeatedly and revisit the root
    # feature at the very bottom, including after failed tests of it.
    depth = 32
    rows = np.random.default_rng(89).normal(size=(137, features)).astype("f4")
    rows[::9, ::2] = np.nan
    rows[0, :] = 0
    data = xgb.DMatrix(rows, label=rows[:, 1])
    model = xgb.train({"max_depth": 1, "base_score": 0}, data, 1)
    state = json.loads(model.save_raw(raw_format="json"))
    tree = state["learner"]["gradient_booster"]["model"]["trees"][0]
    n = 2 * depth + 1
    tree["tree_param"]["num_nodes"] = str(n)
    tree.update(left_children=[-1] * n, right_children=[-1] * n,
                parents=[2147483647] * n, default_left=[0] * n,
                split_type=[0] * n, split_indices=[0] * n, sum_hessian=[1] * n,
                loss_changes=[0.0] * n, base_weights=[0.0] * n,
                split_conditions=[0.0] * n)
    node = 0
    for i in range(depth):
        left, right = 2 * i + 1, 2 * i + 2
        tree["left_children"][node], tree["right_children"][node] = left, right
        tree["parents"][left] = tree["parents"][right] = node
        tree["default_left"][node] = i % 2
        tree["sum_hessian"][node] = depth + 1 - i
        tree["split_indices"][node] = 0 if i == 0 or i == depth - 1 else 1 + (i - 1) % (features - 1)
        to_left = i % 3 == 0
        tree["split_conditions"][node] = 0.25 if to_left else -0.25
        node, leaf = (left, right) if to_left else (right, left)
        tree["split_conditions"][leaf] = (i % 11 - 5) / 8
    tree["split_conditions"][node] = 1.5
    model.load_model(bytearray(json.dumps(state).encode()))
    contrib = model.predict(data, pred_contribs=True)
    margin = model.predict(data, output_margin=True)
    assert margin[0] == 1.5
    np.testing.assert_allclose(contrib.sum(1), margin, atol=2e-5)
    model.set_param("metal_shap_fast", 0)
    np.testing.assert_allclose(model.predict(data, pred_contribs=True), contrib, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("cols", [255, 256, 257, 512, 1024, 1025, 2049, 4096, 4097])
@pytest.mark.parametrize("lanes", [4, 8, 16])
def test_csr_bitmap_lookup(cols, lanes):
    # Include an empty row, one full row and runs crossing 16-column
    # boundaries. Rows at the tail share a partially active SIMD group.
    rng = np.random.default_rng(234)
    rows = 1037
    selected = np.array([0, 1, 3, 7, 8, 10, 14, 15, 16, 17, 31, 32, 48, 61, 63, 127,
                         cols - 17, cols - 16, cols - 2, cols - 1])
    dense = np.full((rows, cols), np.nan, dtype=np.float32)
    dense[1:, selected] = rng.standard_normal((rows - 1, len(selected)), dtype=np.float32)
    dense[::3, 7:11] = np.nan
    dense[::4, -1] = -0.
    dense[0] = np.nan
    dense[-1] = rng.standard_normal(cols, dtype=np.float32)
    i, j = np.where(~np.isnan(dense))
    ptr = np.r_[0, np.bincount(i, minlength=rows).cumsum()]
    csr = xgb.CSRMatrix((dense[i, j], j, ptr), shape=dense.shape)
    y = np.nansum(dense[:, selected], axis=1)
    model = xgb.train({"max_bin": 8, "max_depth": 3}, xgb.DMatrix(csr, label=y), 19)
    direct = model.copy()
    direct.set_param("metal_predict_tree_cached", 0)
    ref = xgb.DMatrix(dense)
    for mode in [None, 2]:
        if mode:
            model.set_param({"metal_predict_csr_table": mode, "metal_predict_lanes": lanes})
        query = xgb.DMatrix(csr)
        expected = xgb.DMatrix(dense) if mode else ref
        for opts in [dict(iteration_range=(0, 7)), dict(iteration_range=(0, 16)),
                     dict(iteration_range=(1, 18)), dict(), dict(pred_leaf=True)]:
            same(model.predict(query, **opts), direct.predict(expected, **opts))


@pytest.mark.parametrize("cols,depth,rounds", [(2, 4, 5), (3, 6, 12), (7, 8, 19), (257, 6, 4)])
def test_interaction_diagonal_repeated_features(cols, depth, rounds):
    rng = np.random.default_rng(317)
    x = np.zeros((4097, cols), dtype=np.float32)
    x[:, :2] = rng.standard_normal((len(x), 2), dtype=np.float32)
    y = np.sin(3 * x[:, 0]) * x[:, 1] + np.square(x[:, 0] + x[:, 1])
    x[::11, 0] = np.nan
    model = xgb.train(dict(max_depth=depth, max_bin=32, seed=143),
                      xgb.DMatrix(x, label=y), rounds)
    query = xgb.DMatrix(x[:33])
    # Only two columns can split. Repeated ancestors must not also
    # receive the active feature's diagonal update as pair partners.
    actual = model.predict(query, pred_interactions=True)
    values = model.predict(query, pred_contribs=True)
    model.set_param("metal_shap_fast", 0)
    reference = model.predict(query, pred_interactions=True)
    np.testing.assert_allclose(actual, reference, atol=5e-5, rtol=5e-5)
    np.testing.assert_allclose(actual.sum(axis=-1), values, atol=5e-5, rtol=5e-5)
    np.testing.assert_allclose(actual, actual.swapaxes(-1, -2), atol=5e-5, rtol=5e-5)
