import numpy as np
import pytest
import xgboost as xgb

@pytest.mark.parametrize("multiclass", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_shap_against_reference(reference, multiclass, missing):
    rng = np.random.default_rng(41)
    X = rng.normal(size=(101, 4)).astype(np.float32)
    y = (3 * X[:, 0] - 2 * X[:, 1] ** 2 + X[:, 2]).astype(np.float32)
    if missing:
        X[::3, 0] = np.nan
        X[::7, 2] = np.nan
    params = dict(max_depth=4, max_bin=256, base_score=0.0)
    if multiclass:
        y = np.digitize(y, np.quantile(y, [1/3, 2/3])).astype(np.float32)
        params.update(objective="multi:softprob", num_class=3)
    expected, files = reference(X, y, params, rounds=3)
    model = xgb.Booster(model_file=files / "model.json")
    data = xgb.DMatrix(X)
    kwargs = [
        ("contributions", {"pred_contribs": True}),
        ("interactions", {"pred_interactions": True}),
        ("approximate", {"pred_contribs": True, "approx_contribs": True}),
    ]
    for field, options in kwargs:
        actual = model.predict(data, **options)
        np.testing.assert_allclose(actual, expected[field], atol=3e-5, rtol=3e-5)
    with pytest.raises(xgb.core.XGBoostError, match="Approximate feature interactions"):
        model.predict(data, pred_interactions=True, approx_contribs=True)
    contributions = model.predict(data, pred_contribs=True)
    interactions = model.predict(data, pred_interactions=True)
    np.testing.assert_allclose(contributions.sum(axis=-1), model.predict(data, output_margin=True), atol=3e-5)
    np.testing.assert_allclose(interactions.sum(axis=-1), contributions, atol=3e-5)
    np.testing.assert_allclose(interactions, np.swapaxes(interactions, -1, -2), atol=3e-5)

def test_prediction_shapes_and_ranges():
    rng = np.random.default_rng(61)
    X = rng.normal(size=(93, 4)).astype(np.float32)
    y = rng.integers(0, 3, len(X))
    data = xgb.DMatrix(X, label=y)
    model = xgb.train({"objective": "multi:softprob", "num_class": 3, "max_depth": 3,
                      "num_parallel_tree": 2}, data, 4)
    assert model.predict(data, strict_shape=True).shape == (93, 3)
    assert model.predict(data, pred_leaf=True, strict_shape=True).shape == (93, 4, 3, 2)
    assert model.predict(data, pred_contribs=True, strict_shape=True).shape == (93, 3, 5)
    assert model.predict(data, pred_interactions=True, strict_shape=True).shape == (93, 3, 5, 5)
    np.testing.assert_allclose(model.predict(data, iteration_range=(1, 3)), model[1:3].predict(data))
    np.testing.assert_allclose(model.predict(data, pred_contribs=True, iteration_range=(0, 3)),
                               model[:3].predict(data, pred_contribs=True))
    np.testing.assert_allclose(model[1:3].predict(data, pred_contribs=True).sum(axis=-1),
                               model[1:3].predict(data, output_margin=True), atol=3e-5)
    for options in [dict(pred_leaf=True), dict(pred_contribs=True), dict(pred_interactions=True),
                    dict(pred_contribs=True, approx_contribs=True)]:
        with pytest.raises(xgb.core.XGBoostError, match="iteration end"):
            model.predict(data, iteration_range=(1, 3), **options)


@pytest.mark.parametrize("depth", [1, 2, 4, 6, 8, 10, 12])
def test_shap_depths_against_reference(reference, depth):
    """Verify exact GL-2 / GL-3 / GL-4 / GL-5 / GL-8 adaptive tree-walk parity vs reference."""
    rng = np.random.default_rng(100 + depth)
    cols = max(14, depth + 2)
    rows = 300 if depth <= 8 else 640
    X = rng.normal(size=(rows, cols)).astype(np.float32)
    X[::11, 0] = np.nan
    X[::13, -1] = np.nan
    y = (2.0 * np.nan_to_num(X[:, 0]) - np.nan_to_num(X[:, 1]) ** 2
         + 0.7 * np.nan_to_num(X[:, 2]) * np.nan_to_num(X[:, 3])
         + 0.4 * np.nan_to_num(X[:, min(depth, cols - 1)])
         + rng.normal(0, 0.1, rows)).astype(np.float32)
    params = dict(max_depth=depth, max_bin=256, eta=0.25, min_child_weight=1, base_score=0.25)
    rounds = 6 if depth <= 8 else 4
    expected, files = reference(X, y, params, rounds=rounds)
    model = xgb.Booster(model_file=files / "model.json")
    eval_n = min(rows, 131)  # non-multiple of 32 and 64
    d_eval = xgb.DMatrix(X[:eval_n])
    margin = model.predict(d_eval, output_margin=True)

    contribs = model.predict(d_eval, pred_contribs=True)
    np.testing.assert_allclose(contribs, expected["contributions"][:eval_n], atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(contribs.sum(axis=-1), margin, atol=2e-4, rtol=2e-4)

    inter = model.predict(d_eval, pred_interactions=True)
    np.testing.assert_allclose(inter, expected["interactions"][:eval_n], atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(inter.sum(axis=-1), contribs, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(inter, np.swapaxes(inter, -1, -2), atol=1e-5)

    # Also verify CSR parity for both contribs and interactions at every depth tier.
    X_sp = X[:eval_n].copy()
    X_sp[np.isnan(X_sp)] = 0.0
    X_sp[rng.random(X_sp.shape) < 0.5] = 0.0
    d_dense = xgb.DMatrix(np.where(X_sp == 0.0, np.nan, X_sp))
    d_csr = xgb.DMatrix(xgb.CSRMatrix(X_sp))
    np.testing.assert_allclose(model.predict(d_csr, pred_contribs=True),
                               model.predict(d_dense, pred_contribs=True), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(model.predict(d_csr, pred_interactions=True),
                               model.predict(d_dense, pred_interactions=True), atol=1e-4, rtol=1e-4)


def test_shap_r64_chunked_wide_csr_and_edge_shapes():
    """Exercise r64, zero-atomic K-way chunking, wide CSR bloom filter (including >96 nnz & empty rows),
    chunked interactions, odd row counts, and empty matrices against legacy metal_shap_fast=0."""
    rng = np.random.default_rng(2026)

    # 1. Wide dense + r64 + K-way chunking (16401 rows: non-multiple of 64!)
    rows, cols = 16401, 72
    X = rng.normal(size=(rows, cols)).astype(np.float32)
    y = (2.0 * X[:, 0] - X[:, 1] ** 2 + 0.5 * X[:, 50] * X[:, 70] + rng.normal(0, 0.2, rows)).astype(np.float32)
    model = xgb.train(dict(max_depth=6, max_bin=256, eta=0.15, seed=7),
                      xgb.DMatrix(X[:2048], label=y[:2048]), 20)
    d_all = xgb.DMatrix(X)
    fast_c = model.predict(d_all, pred_contribs=True)
    margin = model.predict(d_all, output_margin=True)
    np.testing.assert_allclose(fast_c.sum(axis=-1), margin, atol=2e-4, rtol=2e-4)

    # Spot-check head, middle, and tail rows against legacy metal_shap_fast=0.
    idx = np.r_[0:35, 8190:8200, rows - 67:rows]
    d_sub = xgb.DMatrix(X[idx])
    model.set_param("metal_shap_fast", 0)
    legacy_c = model.predict(d_sub, pred_contribs=True)
    model.set_param("metal_shap_fast", 1)
    np.testing.assert_allclose(fast_c[idx], legacy_c, atol=2e-4, rtol=2e-4)

    # Tiny / odd row counts (0, 1, 31, 33, 63, 65)
    for n in [0, 1, 31, 33, 63, 65]:
        dn = xgb.DMatrix(X[:n])
        cn = model.predict(dn, pred_contribs=True)
        assert cn.shape == (n, cols + 1)
        if n > 0:
            np.testing.assert_allclose(cn, fast_c[:n], atol=1e-5, rtol=1e-5)

    # 2. Wide CSR (cols=160): mix empty rows, sparse rows (<=96 nnz bloom), and dense rows (>96 nnz fallback)
    csr_rows, csr_cols = 200, 160
    Xc = rng.normal(size=(csr_rows, csr_cols)).astype(np.float32)
    mask = rng.random((csr_rows, csr_cols)) < 0.05
    mask[0, :] = False          # empty row
    mask[1, :] = True           # >96 nnz row (bloom bypass)
    mask[2, :120] = True        # >96 nnz row
    Xc = np.where(mask, Xc, 0.0).astype(np.float32)
    yc = (2.0 * Xc[:, 0] - Xc[:, 5] + 0.8 * Xc[:, 140]).astype(np.float32)
    m_csr = xgb.train(dict(max_depth=6, max_bin=256, eta=0.2, seed=11),
                      xgb.DMatrix(xgb.CSRMatrix(Xc), label=yc), 18)
    d_csr = xgb.DMatrix(xgb.CSRMatrix(Xc))
    d_ref = xgb.DMatrix(np.where(Xc == 0.0, np.nan, Xc))
    c_csr = m_csr.predict(d_csr, pred_contribs=True)
    c_ref = m_csr.predict(d_ref, pred_contribs=True)
    np.testing.assert_allclose(c_csr, c_ref, atol=1e-4, rtol=1e-4)
    i_csr = m_csr.predict(d_csr, pred_interactions=True)
    i_ref = m_csr.predict(d_ref, pred_interactions=True)
    np.testing.assert_allclose(i_csr, i_ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(i_csr.sum(axis=-1), c_csr, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(i_csr, np.swapaxes(i_csr, -1, -2), atol=1e-5)


def test_shap_categorical_subnormal_vector_dart_and_margin():
    """Verify fast tree-walk SHAP on categorical (<=64 & >64 cats), subnormal thresholds,
    multi-output vector leaves, DART tree_weights, and base_margin vs legacy metal_shap_fast=0."""
    rng = np.random.default_rng(777)

    # 1. Categorical splits with BOTH <=64 categories (bitmask path) and >64 categories (general path)
    n = 300
    c_small = rng.integers(0, 12, size=(n, 2)).astype(np.float32)
    c_large = rng.integers(0, 96, size=(n, 2)).astype(np.float32)
    num = rng.normal(size=(n, 4)).astype(np.float32)
    X_cat = np.hstack([c_small, c_large, num]).astype(np.float32)
    X_cat[::9, 0] = np.nan
    X_cat[::11, 2] = np.nan
    y_cat = (0.3 * np.nan_to_num(c_small[:, 0]) + 0.05 * np.nan_to_num(c_large[:, 0])
             + num[:, 0] - num[:, 1] ** 2).astype(np.float32)
    ftypes = ["c", "c", "c", "c", "q", "q", "q", "q"]
    dm_cat = xgb.DMatrix(X_cat, label=y_cat, feature_types=ftypes, enable_categorical=True)
    dm_cat.set_base_margin(rng.normal(0, 0.5, size=n).astype(np.float32))
    m_cat = xgb.train(dict(max_depth=6, max_bin=256, eta=0.2, seed=5, max_cat_to_onehot=1), dm_cat, 12)
    for kw in [{"pred_contribs": True}, {"pred_interactions": True}]:
        m_cat.set_param("metal_shap_fast", 1)
        fast = m_cat.predict(dm_cat, **kw)
        m_cat.set_param("metal_shap_fast", 0)
        legacy = m_cat.predict(dm_cat, **kw)
        np.testing.assert_allclose(fast, legacy, atol=2e-4, rtol=2e-4)

    # 2. Subnormal & zero thresholds
    X_sub = np.array([
        [-1e-40, 0.0, 1e-42, -1e-42],
        [0.0, 1e-40, -1e-42, 1e-42],
        [1e-40, -1e-40, 0.0, np.nan],
        [1e-39, 1e-39, 1e-41, -1e-41],
    ] * 20, dtype=np.float32)
    y_sub = np.tile(np.array([1.0, -1.0, 0.5, 2.0], dtype=np.float32), 20)
    dm_sub = xgb.DMatrix(X_sub, label=y_sub)
    m_sub = xgb.train(dict(max_depth=4, max_bin=16, eta=0.3, min_child_weight=0), dm_sub, 6)
    m_sub.set_param("metal_shap_fast", 1)
    c_fast = m_sub.predict(dm_sub, pred_contribs=True)
    m_sub.set_param("metal_shap_fast", 0)
    c_leg = m_sub.predict(dm_sub, pred_contribs=True)
    np.testing.assert_allclose(c_fast, c_leg, atol=1e-4, rtol=1e-4)

    # 3. Multi-output vector leaves (contribs + interactions)
    Xv = rng.normal(size=(150, 8)).astype(np.float32)
    yv = np.column_stack([Xv[:, 0] - Xv[:, 1], Xv[:, 2] ** 2, Xv[:, 0] * Xv[:, 3]]).astype(np.float32)
    dm_v = xgb.DMatrix(Xv, label=yv)
    m_v = xgb.train(dict(max_depth=5, eta=0.2, multi_strategy="multi_output_tree", seed=9), dm_v, 10)
    for kw in [{"pred_contribs": True}, {"pred_interactions": True}]:
        m_v.set_param("metal_shap_fast", 1)
        fast = m_v.predict(dm_v, **kw)
        m_v.set_param("metal_shap_fast", 0)
        legacy = m_v.predict(dm_v, **kw)
        np.testing.assert_allclose(fast, legacy, atol=2e-4, rtol=2e-4)

    # 4. Dropout / DART tree_weights (including dropped trees / non-unit weights)
    dm_d = xgb.DMatrix(Xv, label=yv[:, 0])
    m_d = xgb.train(dict(rate_drop=0.3, max_depth=5, eta=0.2, seed=13), dm_d, 12)
    for kw in [{"pred_contribs": True}, {"pred_interactions": True}]:
        m_d.set_param("metal_shap_fast", 1)
        fast = m_d.predict(dm_d, **kw)
        m_d.set_param("metal_shap_fast", 0)
        legacy = m_d.predict(dm_d, **kw)
        np.testing.assert_allclose(fast, legacy, atol=2e-4, rtol=2e-4)

