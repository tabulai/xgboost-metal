from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int8, np.int16,
                                  np.int32, np.int64, np.uint8, np.uint16, np.uint32,
                                  np.uint64, np.bool_])
def test_numeric_dtype_and_layout(dtype):
    rng = np.random.default_rng(711)
    X = rng.integers(0, 100, size=(71, 5)).astype(dtype)
    y = X[:, 0].astype(np.float32)
    model = xgb.train({'max_depth': 2}, xgb.DMatrix(X, label=y), 2)
    for view in [np.asfortranarray(X), X[::-1, ::-1], X[::2]]:
        expected = xgb.DMatrix(np.ascontiguousarray(view, dtype=np.float32))
        actual = xgb.DMatrix(view)
        np.testing.assert_array_equal(actual.get_data().toarray(), expected.get_data().toarray())
        np.testing.assert_array_equal(model.predict(actual), model.predict(expected))


@pytest.mark.parametrize("shape", [(0, 3), (1, 1), (31, 7), (32, 32), (33, 35), (65, 63)])
def test_columnar_transpose_tails_missing_and_ownership(shape):
    import pyarrow as pa
    original = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    if original.size:
        original[::7, ::5] = np.nan
        original[-1, -1] = np.inf
    for kind in ["fortran", "float64_fortran", "dataframe", "reversed_dataframe", "nullable", "arrow"]:
        values = original.copy()
        if kind == "fortran":
            input_data = np.asfortranarray(values)
        elif kind == "float64_fortran":
            input_data = np.asfortranarray(values, dtype=np.float64)
        elif kind == "dataframe":
            input_data = pd.DataFrame(np.asfortranarray(values))
        elif kind == "reversed_dataframe":
            values = values[:, ::-1]
            input_data = pd.DataFrame(values)
        elif kind == "nullable":
            input_data = pd.DataFrame(values, dtype="Float32")
        else:
            input_data = pa.table({f"f{c}": pa.array(values[:, c], from_pandas=True) for c in range(shape[1])})
        expected = values.copy()
        missing = ~np.isfinite(expected)
        expected[missing] = 0
        matrix = xgb.DMatrix(input_data, missing=np.inf)
        # All paths must own their storage after returning from the C API.
        values.fill(-777)
        if isinstance(input_data, np.ndarray):
            input_data.fill(-777)
        elif isinstance(input_data, pd.DataFrame):
            input_data.iloc[:, :] = -777
        assert matrix.num_nonmissing() == int((~missing).sum())
        np.testing.assert_array_equal(matrix.get_data().toarray(), expected)


def test_transpose_dispatch_spans_multiple_grid_rows():
    rows = 65535 * 32 + 1
    X = np.empty((rows, 2), dtype=np.float32, order="F")
    X[:, 0] = np.arange(rows, dtype=np.float32)
    X[:, 1] = -X[:, 0]
    matrix = xgb.DMatrix(X)
    selected = np.array([0, 31, 32, rows - 2, rows - 1], dtype=np.int32)
    np.testing.assert_array_equal(matrix.slice(selected).get_data().toarray(), X[selected])
    assert matrix.num_nonmissing() == X.size


def test_dmatrix_owns_its_input_storage():
    X = np.arange(51, dtype=np.float32).reshape(17, 3)
    original = X.copy()
    d = xgb.DMatrix(X)
    X[:] = -999
    np.testing.assert_array_equal(d.get_data().toarray(), original)


def test_gpu_missing_value_validation():
    X = np.zeros((1031, 3), dtype=np.float32)
    X[-1, -1] = np.inf
    with pytest.raises(xgb.core.XGBoostError, match='infinity'):
        xgb.DMatrix(X)
    valid = xgb.DMatrix(X, missing=np.inf)
    assert valid.num_nonmissing() == X.size - 1
    X[-1, -1] = -999
    valid = xgb.DMatrix(X, missing=-999)
    assert valid.num_nonmissing() == X.size - 1
    X[-1, -1] = np.nan
    valid = xgb.DMatrix(X)
    assert valid.num_nonmissing() == X.size - 1


def test_nullable_dataframe_and_feature_names():
    frame = pd.DataFrame({'integer': pd.Series([1, 2, None, 4], dtype='Int64'),
                          'real': pd.Series([0.5, None, 1.5, 2.0], dtype='Float32')})
    d = xgb.DMatrix(frame, label=[1, 2, 3, 4])
    assert d.feature_names == ['integer', 'real']
    assert d.num_nonmissing() == 6
    b = xgb.train({'max_depth': 2}, d, 2)
    np.testing.assert_array_equal(b.inplace_predict(frame), b.predict(d))
    with pytest.raises(ValueError, match='feature_names mismatch'):
        b.predict(xgb.DMatrix(frame[['real', 'integer']]))


@pytest.mark.parametrize('quantile', [False, True])
def test_iterator_batches(quantile):
    rng = np.random.default_rng(821)
    X = rng.normal(size=(271, 7)).astype(np.float32)
    y = X[:, 0] - X[:, 4]
    weight = rng.uniform(0.1, 2, len(X)).astype(np.float32)

    class Batches(xgb.DataIter):
        def __init__(self):
            self.batch = 0
            super().__init__()

        def reset(self):
            self.batch = 0

        def next(self, input_data):
            if self.batch >= 3:
                return False
            begin, end = [0, 83, 174, len(X)][self.batch:self.batch + 2]
            input_data(data=X[begin:end], label=y[begin:end], weight=weight[begin:end])
            self.batch += 1
            return True

    cls = xgb.QuantileDMatrix if quantile else xgb.DMatrix
    actual = cls(Batches())
    expected = cls(X, label=y, weight=weight)
    np.testing.assert_array_equal(actual.get_label(), y)
    np.testing.assert_array_equal(actual.get_weight(), weight)
    p = {'max_depth': 3, 'max_bin': 256}
    a, b = xgb.train(p, actual, 3), xgb.train(p, expected, 3)
    np.testing.assert_array_equal(a.predict(actual), b.predict(expected))


@pytest.mark.parametrize("quantile", [False, True])
@pytest.mark.parametrize("kind", ["dense", "csr", "csr-first", "dense-first"])
def test_growing_iterator_buffers(monkeypatch, kind, quantile):
    from scipy.sparse import csr_matrix

    monkeypatch.setenv("XGBOOST_METAL_SPARSE_MODE", "1")
    rng = np.random.default_rng(342)
    X = rng.standard_normal((1079, 33), dtype=np.float32)
    X[rng.random(X.shape) < 0.87] = np.nan
    X[::7, 1] = -99
    y = rng.standard_normal(len(X), dtype=np.float32)
    w = rng.uniform(0.01, 1, len(X)).astype(np.float32)
    stops = [0, 1, 14, 35, 46, 51, 119, 134, 288, 600, 738, len(X)]

    class Iterator(xgb.DataIter):
        def reset(self):
            self.index = 0

        def next(self, input_data):
            if self.index + 1 == len(stops):
                return False
            start, end = stops[self.index:self.index + 2]
            batch = X[start:end]
            if (kind == "csr" or (kind == "csr-first" and self.index < 5)
                    or (kind == "dense-first" and self.index >= 5)):
                batch = csr_matrix(np.nan_to_num(batch))
            input_data(data=batch, label=y[start:end], weight=w[start:end])
            self.index += 1
            return True

    matrix = xgb.QuantileDMatrix if quantile else xgb.DMatrix
    actual = matrix(Iterator(), missing=-99)
    expected = matrix(X, label=y, weight=w, missing=-99)
    np.testing.assert_array_equal(actual.get_label(), y)
    np.testing.assert_array_equal(actual.get_weight(), w)
    assert actual.num_nonmissing() == expected.num_nonmissing()
    if quantile:
        a, b = actual.get_data(), expected.get_data()
        for field in ["indptr", "indices", "data"]:
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
        for one, two in zip(actual.get_quantile_cut(), expected.get_quantile_cut()):
            np.testing.assert_array_equal(one.view(np.uint32), two.view(np.uint32))
    else:
        params = dict(max_depth=3, base_score=0, max_bin=32)
        a, b = (xgb.train(params, d, 3) for d in (actual, expected))
        np.testing.assert_array_equal(a.predict(actual), b.predict(expected))
        assert a.save_raw() == b.save_raw()


def test_quantile_reconstruction_keeps_single_batch_proxy_intact():
    X = np.arange(2048, dtype=np.float32).reshape(512, 4)

    class Single(xgb.DataIter):
        def reset(self):
            self.done = False

        def next(self, input_data):
            if self.done:
                return False
            input_data(data=X)
            self.done = True
            return True

    iterator = Single()
    rounded = xgb.QuantileDMatrix(iterator, max_bin=4)
    assert not np.array_equal(rounded.get_data().toarray(), X)
    original = xgb.DMatrix(X, label=X[:, 0])
    model = xgb.train(dict(max_depth=5, max_bin=128), original, 2)
    np.testing.assert_array_equal(model.predict(iterator.proxy), model.predict(original))
    assert not np.array_equal(model.predict(rounded), model.predict(original))


def test_concurrent_ingestion_preserves_live_matrices():
    # Vary sizes across the allocation threshold and keep earlier matrices
    # alive while later ones are created, discarded and replaced.
    def ingest(i):
        shape = (1025 + i, (7, 16, 65, 128)[i % 4])
        values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + i
        source = values.copy(order="F" if i % 2 else "C")
        matrix = xgb.DMatrix(source, label=source[:, -1])
        source.fill(-1)
        return matrix, values

    with ThreadPoolExecutor(max_workers=3) as executor:
        kept = list(executor.map(ingest, range(8)))
        del kept[1::2]
        kept.extend(executor.map(ingest, range(8, 12)))
    for matrix, expected in kept:
        np.testing.assert_array_equal(matrix.get_data().toarray(), expected)
        np.testing.assert_array_equal(matrix.get_label(), expected[:, -1])


def test_metadata_replacement_preserves_unrelated_fields():
    rng = np.random.default_rng(509)
    # All feature values fit the cut table, even when the weights change.
    X = rng.integers(-8, 8, size=(16391, 5)).astype(np.float32)
    y = X[:, 1] - X[:, 3]
    weight = rng.uniform(0.1, 1, size=len(y)).astype(np.float32)
    margin = X[:, 0].copy()
    matrix = xgb.DMatrix(X, label=-y, weight=weight, base_margin=margin)
    matrix.set_label(y)
    matrix.set_weight(np.empty(0, dtype=np.float32))
    matrix.set_base_margin(np.empty(0, dtype=np.float32))
    expected = xgb.DMatrix(X, label=y)
    params = dict(max_depth=3, max_bin=32, base_score=0)
    assert xgb.train(params, matrix, 3).save_raw() == xgb.train(params, expected, 3).save_raw()
    matrix.set_base_margin(margin)
    matrix.set_weight(weight)
    expected = xgb.DMatrix(X, label=y, weight=weight, base_margin=margin)
    assert xgb.train(params, matrix, 3).save_raw() == xgb.train(params, expected, 3).save_raw()


@pytest.mark.parametrize("missing", [np.nan, 0.0, -0.0, np.float32(2**-149), -1.5, np.inf, -np.inf])
@pytest.mark.parametrize("offset,rows", [(0, 341), (1, 342), (2, 343), (3, 344)])
def test_ingest_float_bit_patterns(missing, offset, rows):
    tiny = np.float32(2**-149)
    values = np.array([-0.0, 0.0, tiny, -tiny, 2 * tiny, -1.5, 1, 12.3, -12.3, np.nan],
                      dtype=np.float32)
    X = np.empty(rows * 3 + offset, dtype=np.float32)[offset:].reshape(rows, 3)
    X.flat[:] = np.resize(values, X.size)
    X[-1, -1] = missing
    actual = xgb.DMatrix(X, missing=missing).get_data()
    keep = ~np.isnan(X) & (X != missing)
    np.testing.assert_array_equal(actual.indptr[1:], np.cumsum(keep.sum(axis=1)))
    np.testing.assert_array_equal(actual.indices, np.nonzero(keep)[1])
    np.testing.assert_array_equal(actual.data.view(np.uint32), X[keep].view(np.uint32))
    X[-1, -1] = -np.inf if missing == np.inf else np.inf
    with pytest.raises(xgb.core.XGBoostError, match="infinity"):
        xgb.DMatrix(X, missing=missing)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int8, np.int16, np.int32,
                                   np.int64, np.uint8, np.uint16, np.uint32, np.uint64, np.bool_])
def test_packed_input_matches_strided(dtype):
    if np.issubdtype(dtype, np.integer):
        bounds = np.iinfo(dtype)
        special = [bounds.min, bounds.min + 1, bounds.max - 1, bounds.max]
    elif dtype == np.bool_:
        special = [False, True]
    else:
        special = [-0.0, np.finfo(dtype).smallest_subnormal, -np.finfo(dtype).tiny, np.nan, -1.5]
    values = np.array([0, 1, *special], dtype=dtype)
    for rows, cols in [(1, 13), (1027, 1), (341, 3), (257, 5), (514, 7)]:
        # Offset by one element to exercise partial vector alignment.
        packed = np.empty(rows * cols + 1, dtype=dtype)[1:].reshape(rows, cols)
        packed.flat[:] = np.resize(values, packed.size)
        if cols == 1:
            packed = packed[:, 0, None]  # A singleton axis may have zero stride.
        strided = np.empty((rows, cols * 2), dtype=dtype)[:, ::2]
        strided[:] = packed
        actual = xgb.DMatrix(packed, missing=1.0).get_data()
        expected = xgb.DMatrix(strided, missing=1.0).get_data()
        np.testing.assert_array_equal(actual.indptr, expected.indptr)
        np.testing.assert_array_equal(actual.indices, expected.indices)
        np.testing.assert_array_equal(actual.data.view(np.uint32), expected.data.view(np.uint32))


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int8, np.int16, np.int32,
                                   np.int64, np.uint8, np.uint16, np.uint32, np.uint64, np.bool_])
@pytest.mark.parametrize("quantile", [False, True])
def test_frame_preserves_metadata_and_values(dtype, quantile):
    rng = np.random.default_rng(803)
    shape = (1031, 7)
    kind = np.dtype(dtype).kind
    if kind in "iu":
        limits = np.iinfo(dtype)
        x = rng.integers(limits.min, limits.max, shape, dtype=dtype)
        x[:3, :2] = [[0, 1], [limits.min, limits.max], [limits.min + 1, limits.max - 1]]
    elif kind == "b":
        x = rng.integers(2, size=shape).astype(dtype)
    else:
        x = rng.normal(size=shape).astype(dtype)
        x[::7, ::3] = np.nan
        x[::11, ::4] = 0
        x[1, 2] = np.finfo(dtype).smallest_subnormal
    columns = pd.MultiIndex.from_product([["input"], range(shape[1])])
    names = [f"input {i}" for i in range(shape[1])]
    types = [{"b": "i", "f": "float", "u": "int", "i": "int"}[kind]] * shape[1]
    y = rng.standard_normal(shape[0]).astype(np.float32)
    cls = xgb.QuantileDMatrix if quantile else xgb.DMatrix
    kw = {"label": y, "missing": 0}
    expected = cls(x.astype(np.float32), feature_names=names, feature_types=types, **kw)
    model = xgb.train({"max_depth": 3}, expected, 3)
    for view in [x, np.asfortranarray(x), x[::-1, ::-1].copy()[::-1, ::-1]]:
        frame = pd.DataFrame(view, columns=columns, copy=False)
        actual = cls(frame, **kw)
        assert actual.feature_types == types and actual.feature_names == names
        assert actual.num_nonmissing() == expected.num_nonmissing()
        np.testing.assert_array_equal(actual.get_data().toarray(), expected.get_data().toarray())
        if quantile:
            for a, b in zip(actual.get_quantile_cut(), expected.get_quantile_cut()):
                np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_array_equal(model.inplace_predict(frame, missing=0), model.predict(expected))
            with pytest.raises(ValueError, match="feature_names mismatch"):
                model.inplace_predict(frame.iloc[:, ::-1])
        np.testing.assert_array_equal(model.predict(actual), model.predict(expected))


def test_numeric_frame_explicit_metadata_and_validation():
    x = pd.DataFrame({"x": [0., 1., 2.], "y": [1., 2., 4.]})
    for cls in [xgb.DMatrix, xgb.QuantileDMatrix]:
        d = cls(x, label=x[["x"]], feature_names=["a", "b"], feature_types=["c", "q"],
                enable_categorical=True)
        assert d.feature_names == ["a", "b"] and d.feature_types == ["c", "q"]
        np.testing.assert_array_equal(d.get_label(), x.x)
        with pytest.raises(ValueError, match="Duplicate column"):
            cls(x.rename(columns={"x": "y"}))
        with pytest.raises(ValueError, match="DataFrame.dtypes"):
            cls(x.astype(object))


@pytest.mark.parametrize("kind", ["mixed", "arrow", "nullable", "category", "recoded"])
def test_columnar_inplace_missing_and_validation(kind):
    import pyarrow as pa
    rng = np.random.default_rng(510)
    rows = 1031
    frame = pd.DataFrame({
        "value": rng.standard_normal(rows).astype(np.float32),
        "id": rng.integers(0, 11, rows, dtype=np.int16),
        "flag": rng.random(rows) > 0.2,
    })
    frame.loc[::17, "value"] = -1
    frame.loc[::29, "value"] = np.nan
    if kind in ("category", "recoded"):
        frame["id"] = frame.id.astype("category")
    if kind == "nullable":
        frame["id"] = frame.id.astype("Int16")
        frame.loc[::5, "id"] = pd.NA
    def batch(frame):
        return pa.Table.from_pandas(frame, preserve_index=False) if kind == "arrow" else frame
    data = xgb.DMatrix(batch(frame), enable_categorical=True, missing=-1,
                       label=rng.standard_normal(rows).astype(np.float32))
    model = xgb.train({"max_depth": 4}, data, 13)
    if kind == "recoded":
        frame["id"] = frame.id.cat.reorder_categories(frame.id.cat.categories[::-1])
    margin = rng.standard_normal(rows).astype(np.float32)
    for predict_type in ["value", "margin"]:
        options = dict(missing=-1, predict_type=predict_type, iteration_range=(1, 12), base_margin=margin)
        model.set_param({"metal_predict_ingest": 0})
        ref = model.inplace_predict(batch(frame), **options)
        model.set_param({"metal_predict_ingest": 1})
        np.testing.assert_array_equal(model.inplace_predict(batch(frame), **options), ref)
        bad = frame.copy()
        bad.loc[rows - 1, "value"] = np.inf
        with pytest.raises(xgb.core.XGBoostError, match="infinity"):
            model.inplace_predict(batch(bad), **options)
        np.testing.assert_array_equal(model.inplace_predict(batch(frame), **options), ref)


@pytest.mark.parametrize("rows", [1, 255, 256, 257, 8193])
@pytest.mark.parametrize("cols", [4, 5, 8, 11])
def test_column_batches_mixed_types_and_masks(rows, cols):
    import pyarrow as pa

    rng = np.random.default_rng(17)
    data, expected = {}, []
    for j in range(cols):
        kind = [np.float32, np.int16, np.float64, np.bool_, np.int64][j % 5]
        x = rng.integers(-10, 11, size=rows + 13).astype(kind)
        mask = (np.arange(rows + 13) + j) % 11 == 0
        if kind in [np.float32, np.float64]:
            x[mask] = np.inf
            x[5] = -0.0
            x[6] = np.finfo(np.float32).smallest_subnormal
        data[str(j)] = pa.array(x, mask=mask).slice(5, rows)
        values = x[5:rows + 5].astype(np.float32)
        values[mask[5:rows + 5] | (values == -3)] = np.nan
        expected.append(values)
    frame = pa.table(data)
    actual = xgb.DMatrix(frame, missing=-3)
    ref = xgb.DMatrix(np.stack(expected, axis=1))
    assert actual.num_nonmissing() == ref.num_nonmissing()
    a = actual.get_data()
    b = ref.get_data()
    for left, right in [(a.indptr, b.indptr), (a.indices, b.indices), (a.data.view("u4"), b.data.view("u4"))]:
        np.testing.assert_array_equal(left, right)


def test_default_weights_across_matrices():
    rng = np.random.default_rng(846)
    # Keep all values in the cut table when training twice on the same matrix.
    x = rng.integers(0, 18, size=(2049, 5)).astype(np.float32)
    y = x[:, 2] - 0.5 * x[:, 0]
    first = xgb.DMatrix(x, label=y)
    other = xgb.DMatrix(x, label=y)
    params = dict(max_depth=4, max_bin=32)

    def fit(matrix):
        model = xgb.train(params, matrix, 5)
        return model.save_raw(), model.predict(first)

    def check_first():
        raw, prediction = fit(first)
        assert raw == expected
        np.testing.assert_array_equal(prediction, values)
        assert first.get_weight().size == 0

    expected, values = fit(first)
    other.set_weight(np.linspace(0.1, 2.0, len(y)))
    assert fit(other)[0] != expected
    check_first()
    other.set_weight(np.array([], dtype=np.float32))
    assert fit(other)[0] == expected
    larger = xgb.DMatrix(np.zeros((2**20 + 1, 1), np.float32))
    assert larger.get_weight().size == 0
    check_first()


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("columns", [1, 3])
@pytest.mark.parametrize("n", [0, 73, 16433])
def test_slice_metadata_overlap(sparse, columns, n):
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(207)
    X = rng.standard_normal((1029, 33), dtype=np.float32)
    X[rng.random(X.shape) < 0.9] = 0
    X[0] = 0
    y = rng.standard_normal((len(X), columns), dtype=np.float32)
    margins = y * 2
    weights = rng.random(len(X), dtype=np.float32)
    selected = rng.integers(len(X), size=n, dtype=np.int32)
    selected[:min(n, 3)] = [0, 1028, 1028][:min(n, 3)]
    parent = xgb.DMatrix(csr_matrix(X) if sparse else X, label=y, weight=weights,
                         base_margin=margins, feature_names=[f"a{i}" for i in range(X.shape[1])])
    index = selected.copy()
    sliced = parent.slice(index)
    if columns == 1:
        y, margins = y.ravel(), margins.ravel()
    index.fill(-1)
    assert sliced.feature_names == parent.feature_names
    np.testing.assert_array_equal(sliced.get_label(), y[selected])
    np.testing.assert_array_equal(sliced.get_base_margin(), margins[selected])
    np.testing.assert_array_equal(sliced.get_weight(), weights[selected])
    np.testing.assert_array_equal(sliced.get_data().toarray(), X[selected])
    if n:
        again = sliced.slice([n - 1, 0, n - 1])
        np.testing.assert_array_equal(again.get_label(), y[selected[[-1, 0, -1]]])
    for invalid in [-1, len(X)]:
        with pytest.raises(xgb.core.XGBoostError, match="slice index out of bounds"):
            parent.slice([1, 3, invalid])


def test_sparse_slice_detects_index_overflow():
    from scipy.sparse import csr_matrix

    # A single 64K-element row repeated 64K times wraps a uint32 prefix
    # sum to zero. Reject it before allocating or submitting the gather.
    count = 1 << 16
    entries = np.ones(count, dtype=np.float32)
    data = csr_matrix((entries, np.arange(count, dtype=np.int32), [0] + [count] * 8),
                      shape=(8, count))
    parent = xgb.DMatrix(data)
    with pytest.raises(xgb.core.XGBoostError, match="sparse entry index range"):
        parent.slice(np.zeros(count, dtype=np.int32))


def test_sparse_slice_validation_and_prediction():
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(271)
    rows, cols, count = 4103, 128, 10
    col = rng.integers(0, cols // count, (rows, count), dtype=np.int32)
    col += np.arange(count, dtype=np.int32) * (cols // count)
    values = rng.standard_normal(col.size, dtype=np.float32)
    X = csr_matrix((values, col.ravel(), np.arange(rows + 1) * count), shape=(rows, cols))
    y = X.sum(axis=1).A1
    parent = xgb.DMatrix(X, label=y)
    train, test = np.split(rng.permutation(rows), [2713])
    held_out = parent.slice(test)
    reference = xgb.DMatrix(X[test], label=y[test])
    history = {}
    model = xgb.train({"max_depth": 5, "max_bin": 32}, parent.slice(train), 8,
                      evals=[(held_out, "slice"), (reference, "direct")],
                      verbose_eval=False, evals_result=history)
    assert history["slice"] == history["direct"]
    fresh = model.copy()
    for opts in [{}, {"pred_leaf": True}, {"pred_contribs": True}]:
        np.testing.assert_array_equal(fresh.predict(held_out, **opts), fresh.predict(reference, **opts))


@pytest.mark.parametrize("cols", [0, 1, 4, 15, 16, 17, 32, 65, 256])
@pytest.mark.parametrize("kind", ["full", "partial", "empty"])
def test_csr_export_preserves_rows_and_ownership(cols, kind):
    rng = np.random.default_rng(713)
    X = rng.standard_normal((211, cols), dtype=np.float32)
    if kind == "partial":
        X[rng.random(X.shape) < 0.3] = np.nan
        X[::2] = np.nan
        X[:, -3:] = np.nan
    if kind == "empty":
        X.fill(np.nan)
    if cols and kind != "empty":
        X[7, 0] = np.float32(-0.0)
        X[199, 0] = np.nextafter(np.float32(0.0), np.float32(1.0))
    matrix = xgb.DMatrix(X)
    row, col = np.nonzero(~np.isnan(X))
    expected = np.cumsum(np.r_[0, np.bincount(row, minlength=len(X))])
    for _ in range(2):
        got = matrix.get_data()
        assert got.shape == X.shape
        np.testing.assert_array_equal(got.indptr, expected)
        np.testing.assert_array_equal(got.indices, col)
        np.testing.assert_array_equal(got.data.view(np.uint32), X[row, col].view(np.uint32))
        got.data.fill(0.5)
        got.indices.fill(0)
        got.indptr.fill(0)


@pytest.mark.parametrize("rows", [7, 8193])
@pytest.mark.parametrize("offset", [0, 3])
@pytest.mark.parametrize("missing", [np.nan, -0.0, np.float32(1e-45), -99, np.inf, -np.inf])
def test_small_contiguous_f32_copy(rows, offset, missing):
    cols = 7
    values = np.array([0, -0.0, 1e-45, -1e-45, np.nan, -99, np.finfo("f").max], np.float32)
    data = np.ndarray((rows, cols), "f", buffer=bytearray(offset + 4 * rows * cols), offset=offset)
    data[:] = values
    data[-1, -1] = missing
    wanted = data.copy()
    present = ~np.isnan(wanted) & (wanted != missing)
    matrix = xgb.DMatrix(data, missing=missing)
    data[:] = 123
    exported = matrix.get_data()
    np.testing.assert_array_equal(exported.indptr[1:], np.cumsum(present.sum(axis=1)))
    np.testing.assert_array_equal(exported.indices, np.where(present)[1])
    np.testing.assert_array_equal(exported.data.view("u4"), wanted[present].view("u4"))
    data[-1, -1] = -np.inf if missing != -np.inf else np.inf
    with pytest.raises(xgb.core.XGBoostError, match="infinity"):
        xgb.DMatrix(data, missing=missing)


@pytest.mark.parametrize("limit,missing", [(8, -0.0), (8, -99.0), (18, np.nan)])
@pytest.mark.parametrize("extra", [0, 1])
def test_contiguous_f32_copy_boundary(limit, missing, extra):
    rows = limit * 8192 + extra
    x = np.ones((rows, 32), dtype=np.float32)
    x[::2, 0] = missing
    x[-1, -2:] = [np.nextafter(np.float32(0), np.float32(1)), -7]
    matrix = xgb.DMatrix(x, missing=missing)
    x[-1] = 0
    assert matrix.num_nonmissing() == x.size - (rows + 1) // 2
    last = matrix.slice([rows - 1]).get_data()
    np.testing.assert_array_equal(last.data[-2:], [np.nextafter(np.float32(0), np.float32(1)), -7])
    x[-1, -1] = np.inf
    with pytest.raises(xgb.core.XGBoostError, match="infinity"):
        xgb.DMatrix(x, missing=missing)


@pytest.mark.parametrize("rows", [301, 8192, 8193, 32769])
@pytest.mark.parametrize("storage", ["numpy", "nullable", "masked"])
@pytest.mark.parametrize("quantile", [False, True])
def test_mixed_numeric_frame(rows, storage, quantile):
    rng = np.random.default_rng(966)
    values = {}
    types = []
    for kind in ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"):
        lim = np.iinfo(kind)
        x = rng.integers(lim.min, lim.max, rows, dtype=kind)
        x[:5] = [0, 1, lim.min, lim.max, lim.max - 1]
        values[kind] = x
        types.append("int")
    for kind in ("float16", "float32", "float64"):
        x = rng.standard_normal(rows).astype(kind)
        x[:5] = [0, -0., np.nan, np.finfo(kind).smallest_subnormal, 1 + 2**-24]
        values[kind] = x
        types.append("float")
    values["boolean"] = rng.random(rows) > 0.5
    types.append("i")
    frame = pd.DataFrame(values, copy=False)
    if storage != "numpy":
        for name in values:
            if name == "float16":
                continue
            dtype = name.replace("uint", "UInt").replace("int", "Int").replace("float", "Float")
            frame[name] = frame[name].astype(dtype)
            if storage == "masked":
                frame.loc[::7, name] = pd.NA
    frame = frame.iloc[::-1]
    # The reference converts columns independently, without promoting a
    # mixed signed/unsigned pair to double first.
    reference = np.column_stack([s.to_numpy(dtype=np.float32, na_value=np.nan)
                                 for _, s in frame.items()])
    names = list(values)
    cls = xgb.QuantileDMatrix if quantile else xgb.DMatrix
    labels = rng.standard_normal(rows, dtype=np.float32)
    params = {"label": labels, "missing": 1.0}
    if quantile:
        params["max_bin"] = 32
    expected = cls(reference, feature_names=names, feature_types=types, **params)
    actual = cls(frame, **params)
    assert actual.feature_names == names and actual.feature_types == types
    assert actual.num_nonmissing() == expected.num_nonmissing()
    a, b = actual.get_data(), expected.get_data()
    np.testing.assert_array_equal(a.indptr, b.indptr)
    np.testing.assert_array_equal(a.indices, b.indices)
    np.testing.assert_array_equal(a.data.view("u4"), b.data.view("u4"))
    if quantile:
        for got, want in zip(actual.get_quantile_cut(), expected.get_quantile_cut()):
            np.testing.assert_array_equal(got, want)
    model = xgb.train({"max_bin": 32, "max_depth": 3}, expected, 5)
    np.testing.assert_array_equal(model.predict(actual), model.predict(expected))
    if not quantile:
        np.testing.assert_array_equal(model.inplace_predict(frame, missing=1), model.predict(expected))
        custom = [f"f_{i}" for i in range(len(names))]
        manual = cls(frame, feature_names=custom, feature_types=["q"] * len(names))
        assert manual.feature_names == custom and manual.feature_types == ["q"] * len(names)


@pytest.mark.parametrize("rows", [8193, 34001])
@pytest.mark.parametrize("step", [1, -1])
def test_interleaved_frame_views(rows, step):
    rng = np.random.default_rng(727)
    # Mixed dtypes prevent a single 2-D view. Columns overlap in address
    # range, including repeated columns and a span crossing the first map.
    source = rng.standard_normal((rows + 5000, 19), dtype=np.float32)
    source[::17, ::3] = np.nan
    arrays = [source[:rows, c] for c in (4, 0, 6, 8, 2, 4, 18)]
    arrays.insert(2, rng.integers(0, 12, rows, dtype=np.int16))
    arrays.append(source[5000:, 1])
    arrays.extend([source[:rows, 4], source[5000:, 8]])
    frame = pd.DataFrame({str(j): a[::step] for j, a in enumerate(arrays)}, copy=False)
    expected = np.column_stack(arrays)[::step]
    matrix = xgb.DMatrix(frame)
    direct = xgb.DMatrix(expected, feature_names=list(frame.columns), feature_types=matrix.feature_types)
    source.fill(0)
    a, b = matrix.get_data(), direct.get_data()
    np.testing.assert_array_equal(a.indptr, b.indptr)
    np.testing.assert_array_equal(a.indices, b.indices)
    np.testing.assert_array_equal(a.data.view("u4"), b.data.view("u4"))
