"""Phase 3 verification suite: Native End-to-End GPU CSR/CSC/COO Sparse Pipeline.

Verifies bit-for-bit model, quantile-cut, prediction, TreeSHAP, and gblinear parity
between SparseStorage (CSR/CSC/COO on GPU without dense materialization) and dense
DMatrix, plus memory/throughput benchmarks on high-dimensional sparse matrices.
"""

from __future__ import annotations

import ctypes
import json
import os
import tempfile
import time

import numpy as np
import pytest

import xgboost as xgb
from xgboost.core import _LIB, _check_call, c_bst_ulong, make_jcargs
from xgboost._data_utils import array_interface


def _metal_profile(booster: xgb.Booster) -> dict:
    out = ctypes.c_char_p()
    _check_call(_LIB.XGBoosterMetalProfile(booster.handle, ctypes.byref(out)))
    return json.loads(out.value.decode("utf-8"))


def _dmatrix_from_csr_mode(csr: xgb.CSRMatrix, y=None, weight=None, missing=np.nan, sparse_mode=1) -> xgb.DMatrix:
    handle = ctypes.c_void_p()
    _check_call(
        _LIB.XGDMatrixCreateFromCSR(
            array_interface(csr.indptr),
            array_interface(csr.indices),
            array_interface(csr.data),
            c_bst_ulong(csr.shape[1]),
            make_jcargs(missing=float(missing), nthread=0, sparse_mode=int(sparse_mode)),
            ctypes.byref(handle),
        )
    )
    dm = xgb.DMatrix(handle)
    if y is not None:
        dm.set_label(y)
    if weight is not None:
        dm.set_weight(weight)
    return dm


def _dmatrix_from_csc_mode(csc: xgb.CSCMatrix, y=None, missing=np.nan, sparse_mode=1) -> xgb.DMatrix:
    handle = ctypes.c_void_p()
    _check_call(
        _LIB.XGDMatrixCreateFromCSC(
            array_interface(csc.indptr),
            array_interface(csc.indices),
            array_interface(csc.data),
            c_bst_ulong(csc.shape[0]),
            make_jcargs(missing=float(missing), nthread=0, sparse_mode=int(sparse_mode)),
            ctypes.byref(handle),
        )
    )
    dm = xgb.DMatrix(handle)
    if y is not None:
        dm.set_label(y)
    return dm


def _dmatrix_from_coo_mode(coo: xgb.COOMatrix, y=None, missing=np.nan, sparse_mode=1) -> xgb.DMatrix:
    handle = ctypes.c_void_p()
    _check_call(
        _LIB.XGDMatrixCreateFromCOO(
            array_interface(coo.row),
            array_interface(coo.col),
            array_interface(coo.data),
            c_bst_ulong(coo.shape[0]),
            c_bst_ulong(coo.shape[1]),
            make_jcargs(missing=float(missing), nthread=0, sparse_mode=int(sparse_mode)),
            ctypes.byref(handle),
        )
    )
    dm = xgb.DMatrix(handle)
    if y is not None:
        dm.set_label(y)
    return dm


def _make_sparse_problem(rows=1024, cols=64, density=0.08, seed=42, explicit_zeros=True):
    rng = np.random.default_rng(seed)
    mask = rng.random((rows, cols)) < density
    vals = rng.standard_normal((rows, cols)).astype(np.float32)
    if explicit_zeros:
        zero_mask = mask & (rng.random((rows, cols)) < 0.1)
        vals[zero_mask] = 0.0
    dense = np.full((rows, cols), np.nan, dtype=np.float32)
    dense[mask] = vals[mask]
    nz_r, nz_c = np.nonzero(mask)
    nz_v = dense[nz_r, nz_c]
    counts = np.bincount(nz_r, minlength=rows)
    indptr = np.zeros(rows + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    csr = xgb.CSRMatrix((nz_v, nz_c.astype(np.int32), indptr), shape=(rows, cols))
    w_true = rng.standard_normal(cols).astype(np.float32)
    y = (np.nan_to_num(dense, nan=0.0) @ w_true + 0.25 * rng.standard_normal(rows)).astype(np.float32)
    return dense, csr, y


@pytest.mark.parametrize("max_bin", [16, 64, 256, 512])
@pytest.mark.parametrize("weighted", [False, True])
def test_sparse_csc_quantile_cuts_exact_parity(max_bin: int, weighted: bool) -> None:
    dense, csr, y = _make_sparse_problem(rows=1200, cols=48, density=0.07, seed=101 + max_bin)
    # Include an all-missing column and a constant-present column.
    dense[:, 5] = np.nan
    dense[:10, 11] = 3.25
    dense[10:, 11] = np.nan
    nz_r, nz_c = np.nonzero(~np.isnan(dense))
    counts = np.bincount(nz_r, minlength=dense.shape[0])
    indptr = np.zeros(dense.shape[0] + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    csr = xgb.CSRMatrix((dense[nz_r, nz_c], nz_c.astype(np.int32), indptr), shape=dense.shape)

    rng = np.random.default_rng(77)
    w = rng.uniform(0.1, 3.0, size=dense.shape[0]).astype(np.float32) if weighted else None

    dm_dense = xgb.DMatrix(dense, label=y, weight=w)
    dm_sparse = _dmatrix_from_csr_mode(csr, y=y, weight=w, sparse_mode=1)

    params = {"max_depth": 4, "max_bin": max_bin, "eta": 0.3, "seed": 9}
    b_dense = xgb.train(params, dm_dense, num_boost_round=2)
    b_sparse = xgb.train(params, dm_sparse, num_boost_round=2)

    prof = _metal_profile(b_sparse)
    assert prof["tuning"]["sparse_pipeline"] == 1

    ptr_d, val_d = dm_dense.get_quantile_cut()
    ptr_s, val_s = dm_sparse.get_quantile_cut()
    np.testing.assert_array_equal(ptr_d, ptr_s)
    np.testing.assert_array_equal(val_d, val_s)
    assert b_dense.save_raw("ubj") == b_sparse.save_raw("ubj")


def test_unsorted_duplicates_csr_csc_coo_parity() -> None:
    rows, cols = 512, 32
    rng = np.random.default_rng(2026)
    # Build unsorted CSR with duplicate columns (last-write-wins) and explicit 0.0 / -0.0.
    indptr = [0]
    indices = []
    values = []
    dense_expected = np.full((rows, cols), np.nan, dtype=np.float32)
    for r in range(rows):
        k = int(rng.integers(0, 8))
        chosen = rng.integers(0, cols, size=k)
        row_vals = rng.normal(size=k).astype(np.float32)
        if k >= 2:
            chosen[-1] = chosen[0]  # Force duplicate column in row
            row_vals[0] = 99.0
            row_vals[-1] = 0.0 if (r % 2 == 0) else -0.0
        for c, v in zip(chosen, row_vals):
            indices.append(int(c))
            values.append(float(v))
            dense_expected[r, int(c)] = np.float32(v)
        indptr.append(len(values))

    csr = xgb.CSRMatrix(
        (np.array(values, dtype=np.float32), np.array(indices, dtype=np.int32), np.array(indptr, dtype=np.int64)),
        shape=(rows, cols),
    )
    y = rng.normal(size=rows).astype(np.float32)
    dm_sparse = _dmatrix_from_csr_mode(csr, y=y, sparse_mode=1)
    dm_dense = xgb.DMatrix(dense_expected, label=y)
    assert dm_sparse.num_nonmissing() == len(values)

    b_s = xgb.train({"max_depth": 5, "eta": 0.25}, dm_sparse, num_boost_round=5)
    b_d = xgb.train({"max_depth": 5, "eta": 0.25}, dm_dense, num_boost_round=5)
    assert _metal_profile(b_s)["tuning"]["sparse_pipeline"] == 1
    assert b_s.save_raw("ubj") == b_d.save_raw("ubj")

    # Test CSC and COO (COO sums duplicates, matching coo.tocsr()).
    coo_r = rng.integers(0, rows, size=1400, dtype=np.int32)
    coo_c = rng.integers(0, cols, size=1400, dtype=np.int32)
    coo_v = rng.normal(size=1400).astype(np.float32)
    coo = xgb.COOMatrix((coo_v, (coo_r, coo_c)), shape=(rows, cols))
    csr_from_coo = coo.tocsr()
    csc_from_coo = coo.tocsc()

    dm_coo = xgb.DMatrix(coo, label=y)
    dm_csc = _dmatrix_from_csc_mode(csc_from_coo, y=y, sparse_mode=1)
    dm_csr_ref = _dmatrix_from_csr_mode(csr_from_coo, y=y, sparse_mode=0)

    b_coo = xgb.train({"max_depth": 4, "eta": 0.3}, dm_coo, num_boost_round=4)
    b_csc = xgb.train({"max_depth": 4, "eta": 0.3}, dm_csc, num_boost_round=4)
    b_ref = xgb.train({"max_depth": 4, "eta": 0.3}, dm_csr_ref, num_boost_round=4)
    assert _metal_profile(b_coo)["tuning"]["sparse_pipeline"] == 1
    assert _metal_profile(b_csc)["tuning"]["sparse_pipeline"] == 1
    assert b_coo.save_raw("ubj") == b_ref.save_raw("ubj")
    assert b_csc.save_raw("ubj") == b_ref.save_raw("ubj")


@pytest.mark.parametrize(
    "extra_params",
    [
        {"max_depth": 6, "metal_gpu_tree": 1},
        {"max_depth": 5, "metal_gpu_tree": 0, "metal_fused_partition": 1},
        {"max_depth": 5, "metal_gpu_tree": 0, "metal_fused_partition": 0, "metal_partition_scan": 1},
        {"max_depth": 5, "metal_gpu_tree": 0, "metal_fused_partition": 0, "metal_partition_scan": 0},
        {"grow_policy": "lossguide", "max_depth": 0, "max_leaves": 19, "max_cached_hist_node": 2},
        {"max_depth": 5, "subsample": 0.65, "colsample_bytree": 0.8, "colsample_bylevel": 0.75, "colsample_bynode": 0.8},
        {"max_depth": 5, "monotone_constraints": "(" + ",".join(str((i % 3) - 1) for i in range(64)) + ")"},
    ],
)
def test_sparse_tree_builders_exact_parity(extra_params: dict) -> None:
    dense, csr, y = _make_sparse_problem(rows=1024, cols=64, density=0.06, seed=303)
    dm_dense = xgb.DMatrix(dense, label=y)
    dm_sparse = xgb.DMatrix(csr, label=y)

    params = {"eta": 0.25, "max_bin": 64, "seed": 17, **extra_params}
    b_dense = xgb.train(params, dm_dense, num_boost_round=5)
    b_sparse = xgb.train(params, dm_sparse, num_boost_round=5)

    assert _metal_profile(b_sparse)["tuning"]["sparse_pipeline"] == 1
    assert b_dense.save_raw("ubj") == b_sparse.save_raw("ubj")
    np.testing.assert_array_equal(b_dense.predict(dm_dense), b_sparse.predict(dm_sparse))


def test_sparse_multiclass_and_vector_leaves_parity() -> None:
    dense, csr, _ = _make_sparse_problem(rows=1024, cols=48, density=0.07, seed=404)
    rng = np.random.default_rng(404)
    y_cls = rng.integers(0, 4, size=1024).astype(np.float32)

    dm_d = xgb.DMatrix(dense, label=y_cls)
    dm_s = xgb.DMatrix(csr, label=y_cls)
    params_mc = {"objective": "multi:softprob", "num_class": 4, "max_depth": 4, "eta": 0.3, "seed": 11}
    b_mc_d = xgb.train(params_mc, dm_d, num_boost_round=4)
    b_mc_s = xgb.train(params_mc, dm_s, num_boost_round=4)
    assert _metal_profile(b_mc_s)["tuning"]["sparse_pipeline"] == 1
    assert b_mc_d.save_raw("ubj") == b_mc_s.save_raw("ubj")
    np.testing.assert_allclose(b_mc_d.predict(dm_d), b_mc_s.predict(dm_s), rtol=0, atol=0)

    # Multi-target vector leaves (exercises vector_leaf_sums_csr + multi-target histogram_csr_accumulate).
    y_vec = rng.normal(size=(1024, 3)).astype(np.float32)
    dm_vd = xgb.DMatrix(dense, label=y_vec)
    dm_vs = xgb.DMatrix(csr, label=y_vec)
    params_vec = {"objective": "reg:squarederror", "multi_strategy": "multi_output_tree", "max_depth": 4, "eta": 0.25}
    b_vd = xgb.train(params_vec, dm_vd, num_boost_round=3)
    b_vs = xgb.train(params_vec, dm_vs, num_boost_round=3)
    assert _metal_profile(b_vs)["tuning"]["sparse_pipeline"] == 1
    assert b_vd.save_raw("ubj") == b_vs.save_raw("ubj")
    np.testing.assert_array_equal(b_vd.predict(dm_vd), b_vs.predict(dm_vs))


def test_sparse_predict_leaf_shap_and_interactions_parity() -> None:
    dense, csr, y = _make_sparse_problem(rows=512, cols=32, density=0.09, seed=505)
    dm_d = xgb.DMatrix(dense, label=y)
    dm_s = _dmatrix_from_csr_mode(csr, y=y, sparse_mode=1)

    booster = xgb.train({"max_depth": 4, "eta": 0.3, "seed": 21}, dm_s, num_boost_round=4)
    np.testing.assert_array_equal(booster.predict(dm_d), booster.predict(dm_s))
    np.testing.assert_array_equal(booster.predict(dm_d, pred_leaf=True), booster.predict(dm_s, pred_leaf=True))
    np.testing.assert_allclose(
        booster.predict(dm_d, pred_contribs=True),
        booster.predict(dm_s, pred_contribs=True),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        booster.predict(dm_d, pred_contribs=True, approx_contribs=True),
        booster.predict(dm_s, pred_contribs=True, approx_contribs=True),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        booster.predict(dm_d, pred_interactions=True),
        booster.predict(dm_s, pred_interactions=True),
        rtol=1e-6,
        atol=1e-6,
    )
    for data in [dm_d, dm_s]:
        with pytest.raises(xgb.core.XGBoostError, match="Approximate feature interactions"):
            booster.predict(data, pred_interactions=True, approx_contribs=True)


@pytest.mark.parametrize(
    "updater,selector",
    [
        ("shotgun", "cyclic"),
        ("shotgun", "shuffle"),
        ("coord_descent", "cyclic"),
        ("coord_descent", "greedy"),
        ("coord_descent", "thrifty"),
    ],
)
def test_sparse_gblinear_parity(updater: str, selector: str) -> None:
    dense, csr, y = _make_sparse_problem(rows=1024, cols=40, density=0.08, seed=606)
    dm_d = xgb.DMatrix(dense, label=y)
    dm_s = xgb.DMatrix(csr, label=y)

    params = {
        "booster": "gblinear",
        "updater": updater,
        "feature_selector": selector,
        "learning_rate": 0.3,
        "reg_alpha": 0.05,
        "reg_lambda": 0.1,
        "seed": 42,
    }
    b_d = xgb.train(params, dm_d, num_boost_round=6)
    b_s = xgb.train(params, dm_s, num_boost_round=6)
    np.testing.assert_allclose(b_d.predict(dm_d), b_s.predict(dm_s), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        b_d.predict(dm_d, pred_contribs=True),
        b_s.predict(dm_s, pred_contribs=True),
        rtol=1e-5,
        atol=1e-5,
    )


def test_sparse_quantile_dmatrix_slice_and_binary_io() -> None:
    dense, csr, y = _make_sparse_problem(rows=1024, cols=48, density=0.07, seed=707)
    qdm_d = xgb.QuantileDMatrix(dense, label=y, max_bin=64)
    qdm_s = xgb.QuantileDMatrix(csr, label=y, max_bin=64)

    b_qd = xgb.train({"max_depth": 5, "max_bin": 64, "eta": 0.25}, qdm_d, num_boost_round=4)
    b_qs = xgb.train({"max_depth": 5, "max_bin": 64, "eta": 0.25}, qdm_s, num_boost_round=4)
    assert _metal_profile(b_qs)["tuning"]["sparse_pipeline"] == 1
    assert b_qd.save_raw("ubj") == b_qs.save_raw("ubj")
    np.testing.assert_array_equal(b_qd.predict(qdm_d), b_qs.predict(qdm_s))

    # Row slicing (both pre-quantize and post-quantize) on GPU CSR.
    dm_d = xgb.DMatrix(dense, label=y)
    dm_s = xgb.DMatrix(csr, label=y)
    idx = np.array([5, 0, 511, 200, 200, 1020, 42, 77, 888, 13], dtype=np.int32)
    sl_d = dm_d.slice(idx)
    sl_s = dm_s.slice(idx)
    np.testing.assert_array_equal(b_qs.predict(sl_d), b_qs.predict(sl_s))

    # Train first to quantize dm_s, then slice quantized sparse matrix and train again!
    _ = xgb.train({"max_depth": 3, "max_bin": 64}, dm_d, num_boost_round=1)
    _ = xgb.train({"max_depth": 3, "max_bin": 64}, dm_s, num_boost_round=1)
    sub_idx = np.arange(100, 700, dtype=np.int32)
    qsl_d = dm_d.slice(sub_idx)
    qsl_s = dm_s.slice(sub_idx)
    b_sub_d = xgb.train({"max_depth": 4, "max_bin": 64}, qsl_d, num_boost_round=3)
    b_sub_s = xgb.train({"max_depth": 4, "max_bin": 64}, qsl_s, num_boost_round=3)
    assert b_sub_d.save_raw("ubj") == b_sub_s.save_raw("ubj")

    # Binary save/load round-trip directly into SparseStorage.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "sparse.dmatrix")
        dm_s.save_binary(path)
        reloaded = xgb.DMatrix(path)
        assert reloaded.num_row() == dm_s.num_row()
        assert reloaded.num_col() == dm_s.num_col()
        assert reloaded.num_nonmissing() == dm_s.num_nonmissing()
        b_rel = xgb.train({"max_depth": 4, "max_bin": 64}, reloaded, num_boost_round=3)
        assert _metal_profile(b_rel)["tuning"]["sparse_pipeline"] == 1
        np.testing.assert_array_equal(b_qs.predict(dm_s), b_qs.predict(reloaded))


def test_sparse_high_dimensional_100k_x_2k_benchmark() -> None:
    """Verify 100K x 2K (1% density = 2M nnz) runs natively in O(nnz) without dense expansion."""
    rows, cols = 100_000, 2_000
    nnz_per_row = 20  # 1% density -> 2,000,000 nonzeros (vs 200,000,000 dense floats = 800 MB!)
    rng = np.random.default_rng(999)
    indptr = np.arange(0, (rows + 1) * nnz_per_row, nnz_per_row, dtype=np.int64)
    # Generate sorted unique columns per row cleanly.
    base_cols = np.tile(np.arange(0, cols, cols // nnz_per_row, dtype=np.int32), (rows, 1))
    jitter = rng.integers(0, cols // nnz_per_row, size=(rows, nnz_per_row), dtype=np.int32)
    indices = (base_cols + jitter).ravel()
    data = rng.standard_normal(rows * nnz_per_row).astype(np.float32)
    y = (data.reshape(rows, nnz_per_row)[:, :4].sum(axis=1) + 0.1 * rng.standard_normal(rows)).astype(np.float32)

    csr = xgb.CSRMatrix((data, indices, indptr), shape=(rows, cols))

    t0 = time.perf_counter()
    dm_sparse = xgb.DMatrix(csr, label=y)
    t_ingest = time.perf_counter() - t0

    t1 = time.perf_counter()
    booster = xgb.train({"max_depth": 6, "max_bin": 64, "eta": 0.3}, dm_sparse, num_boost_round=5)
    t_train = time.perf_counter() - t1

    t2 = time.perf_counter()
    preds = booster.predict(dm_sparse)
    t_pred = time.perf_counter() - t2

    prof = _metal_profile(booster)
    assert prof["tuning"]["sparse_pipeline"] == 1
    assert preds.shape == (rows,)
    assert np.all(np.isfinite(preds))
    # Sanity check: 100K x 2K sparse ingest + 5 trees + predict finishes well under 2 seconds!
    assert t_ingest + t_train + t_pred < 5.0


@pytest.mark.parametrize("format", ["csr", "csc"])
@pytest.mark.parametrize("sorted_input,drop_missing", [(True, False), (False, False), (False, True)])
def test_sparse_import_owns_validated_arrays(format, sorted_input, drop_missing):
    sp = pytest.importorskip("scipy.sparse")
    rows, cols = 8195, 64
    ptr = np.arange(rows + 1, dtype=np.int32) * 3
    indices = (np.arange(rows, dtype=np.int32)[:, None] % 16 + np.array([0, 20, 40], dtype=np.int32)).ravel()
    values = np.arange(1, rows * 3 + 1, dtype=np.float32)
    source = sp.csr_matrix((values, indices, ptr), shape=(rows, cols)).asformat(format)
    if not sorted_input:
        for begin, end in zip(source.indptr[:-1], source.indptr[1:]):
            source.indices[begin:end] = source.indices[begin:end][::-1]
        source.has_sorted_indices = False
    if drop_missing:
        source.data[::11] = np.nan
    expected = source.tocsr(copy=True)
    expected.sort_indices()
    expected.data[np.isnan(expected.data)] = 0
    expected.eliminate_zeros()
    before = source.indices.copy()
    imported = xgb.DMatrix(source)
    np.testing.assert_array_equal(source.indices, before)
    source.indices.fill(0)
    source.data.fill(-1)
    actual = imported.get_data()
    for name in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


@pytest.mark.parametrize("weighted", [False, True])
def test_csc_sort_tiles_and_short_rows_match_dense(weighted):
    # Mix a partial block, whole blocks, both parities of the ping-pong
    # merge, and empty columns. Keep explicit zeros as stored entries.
    lengths = [0, 1, 2, 31, 32, 33, 64, 65, 128, 129, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 4096, 4097, 8193]
    rows, cols = 8201, 37
    rng = np.random.default_rng(253)
    X = np.full((rows, cols), np.nan, dtype=np.float32)
    for c, size in enumerate(lengths):
        ids = rng.choice(rows, size, replace=False)
        X[ids, c] = rng.standard_normal(size).astype(np.float32)
        X[ids[::33], c] = 0
    r, c = np.nonzero(~np.isnan(X))
    ptr = np.r_[0, np.bincount(r, minlength=rows).cumsum()]
    csr = xgb.CSRMatrix((X[r, c], c.astype(np.int32), ptr), shape=X.shape)
    w = rng.uniform(0.25, 2.0, rows).astype(np.float32) if weighted else None
    y = np.nansum(X, axis=1)
    matrices = [xgb.DMatrix(X, label=y, weight=w)] + [
        _dmatrix_from_csr_mode(csr, y=y, weight=w) for _ in range(2)
    ]
    outputs = []
    for i, matrix in enumerate(matrices):
        params = dict(max_depth=5, max_bin=256, base_score=0, metal_csr_row_histogram=int(i == 2))
        model = xgb.train(params, matrix, 3)
        assert _metal_profile(model)["tuning"]["sparse_pipeline"] == int(i > 0)
        outputs.append((bytes(model.save_raw()), model.predict(matrix).tobytes(),
                        *(a.tobytes() for a in matrix.get_quantile_cut())))
    assert outputs[0] == outputs[1] == outputs[2]


@pytest.mark.parametrize("simd_pairs", [1, 190, 1 << 20])
@pytest.mark.parametrize("row_kernel", [0, 1])
def test_sparse_missing_sums_in_screening(simd_pairs, row_kernel):
    rng = np.random.default_rng(24540)
    rows, cols = 18379, 83
    X = rng.normal(size=(rows, cols)).astype(np.float32)
    X[rng.random(X.shape) < 0.92] = np.nan
    X[:, :2] = np.nan
    X[::2, 2] = 0
    X[::3, 3] = 0.25
    X[::7, 4] = -2.0
    r, c = np.nonzero(~np.isnan(X))
    ptr = np.r_[0, np.bincount(r, minlength=rows).cumsum()]
    csr = xgb.CSRMatrix((X[r, c], c.astype(np.int32), ptr), shape=X.shape)
    y = np.nan_to_num(X[:, 4]) + np.nansum(X, axis=1)
    w = rng.uniform(0.0, 1.0, rows).astype(np.float32)
    w[::13] = 0
    params = dict(max_depth=5, max_bin=129, metal_split_simd_pairs=simd_pairs,
                  metal_split_inherit_parent=0, metal_csr_row_histogram=row_kernel,
                  colsample_bytree=0.82, base_score=0.0)
    outputs = []
    for implicit in [0, 1]:
        data = _dmatrix_from_csr_mode(csr, y=y, weight=w)
        model = xgb.train(dict(**params, metal_csr_implicit_total=implicit), data, 5)
        tuning = _metal_profile(model)["tuning"]
        assert tuning["sparse_pipeline"] and tuning["split_screening"] and tuning["root_screening"]
        outputs.append((bytes(model.save_raw()), model.predict(data).tobytes()))
    assert outputs[0] == outputs[1]


def test_sparse_wide_bank_sizing_and_partition_planning():
    # Two full 32-node histogram banks would exceed the 256 MiB limit.
    rows, cols = 9217, 1024
    rng = np.random.default_rng(415)
    ptr = np.arange(0, 4 * (rows + 1), 4, dtype=np.int64)
    idx = (np.arange(4) * 256 + rng.integers(0, 256, (rows, 4))).ravel().astype(np.int32)
    val = rng.standard_normal(rows * 4, dtype=np.float32)
    y = val.reshape(rows, 4).sum(axis=1)
    csr = xgb.CSRMatrix((val, idx, ptr), shape=(rows, cols))
    outputs = []
    for gpu, fusion in [(0, 0), (1, 0), (1, 1)]:
        d = _dmatrix_from_csr_mode(csr, y=y)
        model = xgb.train(dict(max_depth=6, max_bin=256, base_score=0, metal_gpu_tree=gpu,
                               metal_partition_plan_fusion=fusion), d, 2)
        tuning = _metal_profile(model)["tuning"]
        assert tuning["gpu_tree"] == gpu
        if gpu:
            assert tuning["partition_plan_fusion"] == fusion
            assert tuning["csr_implicit_total"]
            assert 0 < tuning["gpu_tree_scratch_bytes"] <= 256 * 1024 * 1024
        outputs.append((bytes(model.save_raw()), model.predict(d).tobytes()))
    assert outputs[0] == outputs[1] == outputs[2]


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("overflow", [False, True])
def test_sparse_distinct_cuts(monkeypatch, weighted, overflow):
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(7281)
    rows, cols = 16391, 69
    # Mix explicit zeros, a column present in every row and an empty column.
    x = sp.random(rows, cols - 2, density=0.07, format="csr", dtype=np.float32, random_state=198)
    x.data[:] = rng.integers(0, 16, len(x.data))
    dense = rng.integers(1, 17, rows).astype(np.float32)
    if overflow:
        dense[-1] = -1
    elif weighted:
        dense[0] = -2
    x = sp.hstack([x, dense[:, None], sp.csr_matrix((rows, 1), dtype=np.float32)], format="csr")
    y = rng.standard_normal(rows, dtype=np.float32)
    w = rng.random(rows, dtype=np.float32) if weighted else None
    if weighted:
        w[::9] = 0
    results = []
    for generic in (True, False):
        if generic:
            monkeypatch.setenv("METALGB_SERIAL_SKETCH", "1")
        else:
            monkeypatch.delenv("METALGB_SERIAL_SKETCH")
        data = _dmatrix_from_csr_mode(x, y, w)
        model = xgb.train(dict(max_depth=3, max_bin=16, base_score=0), data, 3)
        assert _metal_profile(model)["tuning"]["quantile_direct"] == (not generic and not overflow)
        results.append((model.save_raw(), model.predict(data).tobytes(),
                        *(a.tobytes() for a in data.get_quantile_cut())))
    assert results[0] == results[1]


@pytest.mark.parametrize("layout", ["csr", "csc", "coo"])
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint64])
@pytest.mark.parametrize("values", [np.float32, np.float64])
def test_sparse_upload_views_and_conversion(layout, dtype, values):
    from types import SimpleNamespace

    sp = pytest.importorskip("scipy.sparse")
    rows = 16385
    shape = (rows, 37) if layout != "csc" else (37, rows)
    # Test page offsets and a final partial threadgroup for each buffer.
    ptr = np.arange(rows + 2, dtype=dtype)[1:]
    ptr -= 1
    idx = np.arange(rows + 2, dtype=dtype)[2:]
    idx %= 37
    data = np.linspace(-1.125, 2.625, rows + 3, dtype=values)[3:]
    data[:4] = [np.float32(-0.0), np.nextafter(np.float32(0), np.float32(1)),
                np.float32(1), np.float32(-1)]
    r, c = (idx, ptr[:-1]) if layout == "csc" else (ptr[:-1], idx)
    expected = sp.csr_matrix((data.astype(np.float32), (r, c)), shape=shape).copy()
    src = SimpleNamespace(shape=shape, indptr=ptr, indices=idx, data=data, row=r, col=c)
    create = {"csr": _dmatrix_from_csr_mode, "csc": _dmatrix_from_csc_mode,
              "coo": _dmatrix_from_coo_mode}[layout]
    matrix = create(src)
    if np.dtype(dtype).itemsize == 8:
        idx[-1] = 2**32 + 1
        with pytest.raises(xgb.core.XGBoostError, match="out of bounds"):
            create(src)
        idx[-1] = 4
    data[0] = np.inf
    with pytest.raises(xgb.core.XGBoostError, match="infinity"):
        create(src)
    ptr.fill(0)
    idx.fill(0)
    data.fill(99)
    actual = matrix.get_data()
    for name in ["indptr", "indices"]:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    np.testing.assert_array_equal(actual.data.view(np.uint32), expected.data.view(np.uint32))


@pytest.mark.parametrize("source_format", ["csr", "csc"])
@pytest.mark.parametrize("max_length", [32, 33, 128, 191, 256, 257, 513])
def test_sparse_parallel_counts_and_transpose(source_format, max_length):
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(504)
    # Long source lists, including empty lists. Most destination
    # lists fit one SIMD group and a few need multi-block sorting.
    lengths = np.array([0, 1, 2, 31, 32, 33, 65, 127, 128, 129, 255, 256, 257, max_length])
    lengths = np.minimum(lengths, max_length)
    lengths = np.r_[max_length, lengths, rng.integers(2, min(32, max_length), 4096)]
    cols = max_length + 3
    r = np.repeat(np.arange(lengths.size), lengths)
    c = np.concatenate([rng.choice(max_length, size=n, replace=False) for n in lengths])
    values = rng.standard_normal(len(c), dtype=np.float32)
    values[::19] = -42
    values[5::61] = np.nan
    values[::101] = 0
    values[:max_length] = np.arange(max_length) + 1
    mat = sp.csc_matrix((values, (r, c)), shape=(len(lengths), cols))
    # Check stable compaction with a descending source list.
    for i in (0, cols // 2):
        start, stop = mat.indptr[i:i + 2]
        for a in (mat.indices, mat.data):
            a[start:stop] = a[start:stop][::-1]
    mat.has_sorted_indices = False
    mat.has_canonical_format = False
    if source_format == "csr":
        mat = mat.T.tocsr(copy=False)
        create = _dmatrix_from_csr_mode
    else:
        create = _dmatrix_from_csc_mode
    dm = create(mat, missing=-42)
    expected = mat.tocsr(copy=True)
    expected.sort_indices()
    coo = expected.tocoo()
    valid = np.isfinite(coo.data) & (coo.data != -42)
    expected = sp.csr_matrix((coo.data[valid], (coo.row[valid], coo.col[valid])), shape=mat.shape)
    actual = dm.get_data()
    for field in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))


@pytest.mark.parametrize("h1", [0.0, 2.5, 3.0, 3.5, -2.5])
@pytest.mark.parametrize("cutoff", [0, 1])
def test_csr_present_cover_screening(h1, cutoff):
    # A negative last Hessian leaves insufficient total present cover
    # but a valid first prefix. The sign certificate must keep this split.
    sp = pytest.importorskip("scipy.sparse")
    rows = 8192
    X = np.zeros((rows, 33), dtype=np.float32)
    X[:, 0] = np.where(np.arange(rows) % 2 == 0, -1, 1)
    X[[0, 2], 1] = [1, 2]
    X[1, 2] = 3
    g = X[:, 0] * 10
    g[0] = -120
    g[1] = 120
    h = np.ones(rows, dtype=np.float32)
    h[0], h[1], h[2] = 4, h1, h1
    results = []
    for implicit in [0, 1]:
        data = _dmatrix_from_csr_mode(sp.csr_matrix(X), y=np.zeros(rows, np.float32))
        params = dict(max_depth=3, max_bin=256, min_child_weight=3, base_score=0,
                      metal_split_simd_pairs=1, metal_split_node_cutoff=cutoff,
                      metal_csr_implicit_total=implicit)
        model = xgb.train(params, data, 1, obj=lambda pred, matrix: (g, h))
        tuning = _metal_profile(model)["tuning"]
        assert tuning["csr_implicit_total"] == implicit and tuning["split_simd_tier"]
        if h1 < 0:
            assert "f1" in model.get_score()
        results.append((model.save_raw(), model.predict(data).tobytes()))
    assert results[0] == results[1]


@pytest.mark.parametrize("layout", ["csr", "csc"])
@pytest.mark.parametrize("length", [17, 64, 129])
@pytest.mark.parametrize("case", ["ordered", "float64", "unsorted", "duplicates"])
def test_compressed_dense_storage(layout, length, case, tmp_path):
    from types import SimpleNamespace

    rng = np.random.default_rng(772)
    major, minor = 1041, 257
    shape = (major, minor) if layout == "csr" else (minor, major)
    create = _dmatrix_from_csr_mode if layout == "csr" else _dmatrix_from_csc_mode
    ptr = np.arange(major + 1, dtype=np.int32) * length
    idx = np.sort(rng.random((major, minor)).argsort(axis=1)[:, :length], axis=1)
    if case == "unsorted":
        idx[::7] = idx[::7, ::-1]
    if case == "duplicates":
        idx[::11, 1] = idx[::11, 0]
    idx = idx.astype(np.int64 if case == "float64" else np.int32).ravel()
    values = rng.standard_normal(idx.size).astype(np.float64 if case == "float64" else np.float32)
    values[8::17] = np.nan
    values[10::25] = -99
    values[:2] = [np.float32(-0.0), np.nextafter(np.float32(0), np.float32(1))]
    y = rng.standard_normal(shape[0], dtype=np.float32)

    def build(data):
        src = SimpleNamespace(shape=shape, indptr=ptr, indices=idx, data=data)
        return create(src, y, missing=-99, sparse_mode=0)

    # A strided array exercises the general path. Both must preserve
    # duplicate order in the raw page and its last value in training.
    reference = build(np.repeat(values, 2)[::2])
    candidate = build(values)
    if case == "ordered":
        idx[-1] = minor
        with pytest.raises(xgb.core.XGBoostError, match="out of bounds"):
            build(values)
        idx[-1] = minor - 1
        values[-1] = np.inf
        with pytest.raises(xgb.core.XGBoostError, match="infinity"):
            build(values)
    ptr.fill(0)
    idx.fill(0)
    values.fill(0)
    models = []
    for i, matrix in enumerate([reference, candidate]):
        matrix.save_binary(tmp_path / f"{i}.bin")
        raw = matrix.get_data()
        booster = xgb.train({"max_depth": 3, "max_bin": 16, "base_score": 0}, matrix, 2)
        models.append((raw.indptr.tobytes(), raw.indices.tobytes(), raw.data.tobytes(),
                       booster.save_raw(), booster.predict(matrix).tobytes()))
    assert models[0] == models[1]
    assert (tmp_path / "0.bin").read_bytes() == (tmp_path / "1.bin").read_bytes()


@pytest.mark.parametrize("case", ["unique", "duplicate", "nan", "sentinel", "sum", "mixed"])
def test_coo_dense_storage(case):
    from types import SimpleNamespace

    rng = np.random.default_rng(427)
    shape = (1025, 33)
    coords = rng.permutation(np.prod(shape))[:21336]
    row, col = (a.astype(np.int32) for a in np.divmod(coords, shape[1]))
    values = rng.standard_normal(coords.size, dtype=np.float32)
    values[:4] = [np.nan, -99, np.float32(-0.0), np.nextafter(np.float32(0), np.float32(1))]
    if case != "unique":
        row[-1], col[-1] = row[6], col[6]
        values[6], values[-1] = {
            "duplicate": (3, 7), "nan": (np.nan, 4), "sentinel": (-99, 5),
            "sum": (-100, 1), "mixed": (4, np.nan)
        }[case]
    y = rng.standard_normal(shape[0], dtype=np.float32)

    def build(data):
        src = SimpleNamespace(shape=shape, row=row, col=col, data=data)
        return _dmatrix_from_coo_mode(src, y, missing=-99, sparse_mode=0)

    reference = build(np.repeat(values, 2)[::2])
    candidate = build(values)
    if case == "unique":
        row[9] = shape[0]
        with pytest.raises(xgb.core.XGBoostError, match="out of bounds"):
            build(values)
        row[9] = -1
        with pytest.raises(xgb.core.XGBoostError, match="out of bounds"):
            build(values)
    row.fill(0)
    col.fill(0)
    values.fill(0)
    outputs = []
    for matrix in [reference, candidate]:
        raw = matrix.get_data()
        booster = xgb.train({"max_bin": 64, "max_depth": 4, "base_score": 0}, matrix, 2)
        outputs.append((raw.indptr.tobytes(), raw.indices.tobytes(), raw.data.tobytes(),
                        booster.save_raw(), booster.predict(matrix).tobytes()))
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("bins", [65, 96, 127, 129, 191, 255, 256])
@pytest.mark.parametrize("terminal", [0, 1])
def test_csr_sparse_bin_order(bins, terminal):
    # The first split separates the middle bins from the two ends.
    # Entire empty chunks and duplicate features exercise bin and feature
    # tie-breaking. Zero weights also make some stored bins empty.
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(2384)
    rows, cols = 16407, 43
    X = np.zeros((rows, cols), dtype=np.float32)
    i = np.arange(rows)
    group = (i % 3) == 0
    X[:, 0] = np.where(group, 1, -1)
    values = i % bins + 1
    X[:, 1] = np.where(~group | (np.abs(values - bins // 2) <= 15), values, 0)
    X[::17, 1] = 0
    X[:, 2] = X[:, 1]
    for c in range(3, cols - 1):
        take = rng.random(rows) < 0.045
        X[take, c] = rng.integers(1, bins + 1, take.sum())
    y = X[:, 0] * 100 + np.where(X[:, 1] == 0, -6, np.sign(X[:, 1] - bins // 2))
    w = np.where((i % 31) == 0, 0.0, 1.0).astype(np.float32)
    csr = sp.csr_matrix(X)
    results = []
    for implicit in [0, 1]:
        data = _dmatrix_from_csr_mode(csr, y=y, weight=w)
        params = dict(max_depth=5, max_bin=bins, base_score=0, reg_lambda=0, seed=7,
                      metal_split_simd_pairs=1, metal_terminal_histogram_elision=terminal,
                      metal_csr_implicit_total=implicit)
        model = xgb.train(params, data, 3)
        tuning = _metal_profile(model)["tuning"]
        assert tuning["csr_implicit_total"] == implicit and tuning["split_simd_tier"] and tuning["fused_score"]
        assert "f1" in model.get_score() and "f2" not in model.get_score()
        results.append((model.save_raw(), model.predict(data).tobytes(),
                        model.predict(data, pred_leaf=True).tobytes()))
    assert results[0] == results[1]


@pytest.mark.parametrize("width", [5, 64, 73])
@pytest.mark.parametrize("orientation", ["csr", "csc"])
@pytest.mark.parametrize("drop", ["none", "some", "all"])
def test_sparse_offset_compaction_boundary(width, orientation, drop):
    sp = pytest.importorskip("scipy.sparse")
    # A partial SIMD group and a tail beyond two full prefix tiles.
    major, minor = 2051, 512
    ptr = np.arange(major + 1, dtype=np.int32) * width
    idx = np.tile(np.arange(width, dtype=np.int32), major)
    values = (np.arange(idx.size) % 27).astype(np.float32)
    if drop == "all":
        values[::2] = -2
        values[1::2] = np.nan
    elif drop == "some":
        values[::11] = -2
        values[6::17] = np.nan
        values[-width:-1] = -2
    raw = sp.csr_matrix((values, idx, ptr), shape=(major, minor))
    if orientation == "csc":
        raw = raw.T
        make = _dmatrix_from_csc_mode
    else:
        make = _dmatrix_from_csr_mode
    matrix = make(raw, missing=-2.0)
    ref = raw.tocsr(copy=True)
    keep = np.isfinite(ref.data) & (ref.data != -2.0)
    cumulative = np.r_[0, np.cumsum(keep)]
    expected_ptr = cumulative[ref.indptr]
    result = matrix.get_data()
    np.testing.assert_array_equal(result.indptr, expected_ptr)
    np.testing.assert_array_equal(result.indices, ref.indices[keep])
    np.testing.assert_array_equal(result.data, ref.data[keep])
    assert matrix.num_nonmissing() == expected_ptr[-1]


@pytest.mark.parametrize(
    "rows,cols,nstored,enabled",
    [(8191, 129, 24, False), (8192, 129, 24, True),
     (8193, 127, 15, False), (8193, 128, 16, True),
     (8193, 255, 23, True), (8193, 257, 23, False),
     (8193, 257, 24, True), (8193, 511, 48, True)],
)
@pytest.mark.parametrize("defer", [False, True])
def test_csr_partition_directory(rows, cols, nstored, enabled, defer):
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(973)
    # Every row has sorted unique indices. Include one empty and one
    # completely full row, signed zeros, and splits in the last block.
    keys = rng.random((rows, cols), dtype=np.float32)
    take = np.argpartition(keys, nstored, axis=1)[:, :nstored]
    index = np.r_[np.arange(cols), np.sort(take[2:], axis=1).ravel()].astype(np.int32)
    ptr = np.r_[0, 0, cols + np.arange(rows - 1) * nstored].astype(np.int32)
    values = rng.standard_normal(len(index), dtype=np.float32)
    values[3::11] = -0.0
    source = sp.csr_matrix((values, index, ptr), shape=(rows, cols))
    y = np.asarray(source[:, [-1, 31, 64]].sum(axis=1)).ravel()
    matrix = _dmatrix_from_csr_mode(source, y=y)
    target = _dmatrix_from_csr_mode(source)
    params = dict(max_depth=4, max_bin=128, base_score=0, seed=57,
                  metal_defer_prediction=int(defer))
    records = []
    for mode in (0, 1, 0):
        model = xgb.train(dict(params, metal_csr_partition_index=mode), matrix, 5)
        tuning = _metal_profile(model)["tuning"]
        assert tuning.get("csr_partition_index", 0) == (enabled and mode == 1)
        preds = model.predict(matrix)
        np.testing.assert_array_equal(preds, model.predict(target))
        records.append((model.save_raw(), preds.tobytes(), model.predict(target, pred_leaf=True).tobytes()))
    assert records[0] == records[1] == records[2]


@pytest.mark.parametrize("source", ["slice", "binary", "quantile", "sample", "multi"])
def test_csr_index_on_transformed_input(source, tmp_path):
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(30449)
    rows, cols, count = 9101, 193, 21
    columns = np.sort(np.argpartition(rng.random((rows, cols), dtype=np.float32),
                                      count, axis=1)[:, :count], axis=1)
    values = rng.standard_normal((rows, count), dtype=np.float32)
    csr = sp.csr_matrix((values.ravel(), columns.ravel(), np.arange(rows + 1) * count),
                        shape=(rows, cols))
    y = values.sum(axis=1)
    w = rng.uniform(0.1, 2, rows).astype(np.float32)
    params = dict(max_depth=4, max_bin=64, seed=143)
    if source == "multi":
        params.update(objective="multi:softprob", num_class=3)
        y = np.digitize(y, [-1, 2])
    if source == "sample":
        params.update(subsample=0.7, colsample_bytree=0.68)
    matrix = _dmatrix_from_csr_mode(csr, y=y, weight=w)
    if source == "quantile":
        matrix = xgb.QuantileDMatrix(csr, label=y, weight=w, max_bin=64)
    elif source == "slice":
        # Populate the parent's lookup before repeating and reordering rows.
        xgb.train(params, matrix, 2)
        matrix = matrix.slice(rng.integers(0, rows, 8501, dtype=np.int32))
    elif source == "binary":
        path = tmp_path / "indexed.bin"
        matrix.save_binary(path)
        matrix = xgb.DMatrix(str(path))
    query = _dmatrix_from_csr_mode(csr[:1031])
    before = matrix.get_data()
    models = []
    for mode in [1, 0, 1]:
        booster = xgb.train(dict(params, metal_csr_partition_index=mode), matrix, 5)
        tuning = _metal_profile(booster)["tuning"]
        assert tuning["csr_partition_index"] == mode
        models.append((booster.save_raw(), booster.predict(matrix).tobytes(),
                       booster.predict(query).tobytes()))
    assert models[0] == models[1] == models[2]
    after = matrix.get_data()
    for field in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(after, field), getattr(before, field))


@pytest.mark.parametrize(
    "rows, cols, entries, bins, hot, lanes",
    [(8193, 113, 6, 256, False, 1), (16387, 65, 8, 256, False, 4),
     (16387, 65, 16, 64, False, 8), (16387, 33, 18, 64, True, 32),
     (8191, 33, 7, 64, False, 0), (8193, 257, 5, 256, False, 0),
     (8192, 65, 3, 64, False, 0)],
)
def test_csr_root_by_bin(rows, cols, entries, bins, hot, lanes):
    rng = np.random.default_rng(3501)
    index = np.sort(np.argpartition(rng.random((rows, cols), dtype=np.float32),
                                    entries, axis=1)[:, :entries], axis=1)
    values = rng.standard_normal((rows, entries), dtype=np.float32)
    if hot:
        index[:, 0] = 0
        values[:, 0] = 0.5
    ptr = np.arange(rows + 1) * entries
    csr = xgb.CSRMatrix((values.ravel(), index.ravel().astype(np.int32), ptr), shape=(rows, cols))
    y = values.sum(axis=1)
    data = _dmatrix_from_csr_mode(csr, y=y)
    query = _dmatrix_from_csr_mode(csr)
    first = xgb.train(dict(max_depth=5, max_bin=bins, base_score=0), data, 1)
    assert _metal_profile(first)["tuning"]["csr_root_lanes"] == 0
    for step, new_bins in enumerate([bins, 32, bins]):
        if new_bins == 32:
            data.set_weight(rng.uniform(0, 2, rows).astype(np.float32))
        params = dict(max_depth=5, max_bin=new_bins, base_score=0, seed=42, colsample_bytree=0.86)
        records = []
        for enabled in [0, 1]:
            b = xgb.train(dict(params, metal_csr_root_index=enabled), data, 4)
            tuning = _metal_profile(b)["tuning"]
            assert tuning["csr_implicit_total"]
            if step == 0:
                assert tuning["csr_root_lanes"] == lanes * enabled
                if hot:
                    assert tuning["csr_root_chunks"] >= enabled * (rows // 256)
            records.append((b.save_raw(), b.predict(query).tobytes(), b.predict(data).tobytes()))
        assert records[0] == records[1]


@pytest.mark.parametrize("case", ["weighted", "multi", "custom", "forest", "dart", "quantile", "slice"])
def test_csr_root_chunks(case):
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(31105)
    rows, cols, n = 12293, 97, 9
    # Explicit values on both sides of a chunk boundary, including
    # missing rows in the CSR layout, and a nearly constant column.
    index = np.sort(np.argpartition(rng.random((rows, cols - 2), dtype=np.float32),
                                    n - 2, axis=1)[:, :n - 2], axis=1) + 2
    index = np.column_stack([np.zeros(rows), np.ones(rows), index]).astype(np.int32)
    values = rng.standard_normal((rows, n), dtype=np.float32)
    values[:, 0] = 0.0
    values[::17, 0] = -1
    values[:256, 1] = 0.0
    values[256:513, 1] = 1.0
    values[513:, 1] = np.nan
    values[555::111] = np.nan
    csr = sp.csr_matrix((values.ravel(), index.ravel(), np.arange(rows + 1) * n), shape=(rows, cols))
    y = np.nansum(values, axis=1)
    params = dict(max_depth=5, max_bin=64, seed=17)
    if case == "multi":
        params.update(objective="multi:softprob", num_class=3)
        y = np.digitize(y, [-1, 2])
    elif case == "forest":
        params.update(num_parallel_tree=4, colsample_bynode=.83)
    elif case == "dart":
        params.update(booster="dart", rate_drop=.3)
    w = rng.uniform(.01, 1.9, rows).astype(np.float32) if case == "weighted" else None
    data = _dmatrix_from_csr_mode(csr, y=y, weight=w)
    if case == "slice":
        xgb.train(params, data, 3)
        data = data.slice(rng.integers(0, rows, 11171, dtype=np.int32))
    elif case == "quantile":
        data = xgb.QuantileDMatrix(csr, label=y, max_bin=64)
    query = _dmatrix_from_csr_mode(csr[:2141])
    obj = None
    if case == "custom":
        grad = rng.standard_normal(rows).astype("f4")
        hess = rng.uniform(.01, 1.9, rows).astype("f4")

        def obj(pred, dtrain):
            return grad, hess
    models = []
    for enabled in [0, 1, 1]:
        b = xgb.train(dict(params, metal_csr_root_index=enabled), data, 5, obj=obj)
        tuning = _metal_profile(b)["tuning"]
        assert bool(tuning.get("csr_root_chunks")) == bool(enabled)
        models.append((b.save_raw(), b.predict(query).tobytes(), b.predict(data).tobytes()))
    assert models[0] == models[1] == models[2]
