from pathlib import Path
import ctypes
import json
import pickle
import numpy as np
import pytest
import xgboost as xgb
from sklearn.datasets import make_classification, make_regression
from scipy import sparse

@pytest.fixture
def regression():
    rng = np.random.default_rng(192)
    X = rng.normal(size=(127, 7)).astype(np.float32)
    y = 2 * X[:, 0] - X[:, 2] + 0.1 * rng.normal(size=len(X))
    return X, y.astype(np.float32)

def test_real_metal_backend():
    info = xgb.build_info()
    assert info["USE_METAL"] is True
    assert info["USE_CUDA"] is False
    assert "Apple" in info["METAL_DEVICE"]
    expected_library = Path(__file__).resolve().parents[1] / "lib" / "libxgboost.dylib"
    assert Path(info["libxgboost"]).resolve() == expected_library.resolve()

@pytest.mark.parametrize("objective", ["reg:squarederror", "binary:logistic", "reg:logistic",
    "binary:logitraw", "multi:softprob", "multi:softmax", "count:poisson", "reg:gamma",
    "reg:tweedie", "reg:squaredlogerror", "reg:squaredlog1perror", "reg:pseudohubererror", "binary:hinge"])
def test_objectives_against_reference(regression, reference, objective):
    X, y = regression
    params = dict(objective=objective, max_depth=3, max_bin=256, eta=0.2)
    if objective.startswith("binary:") or objective == "reg:logistic":
        y = (y > np.median(y)).astype(np.float32)
    if objective.startswith("multi:"):
        y = np.digitize(y, np.quantile(y, [1 / 3, 2 / 3])).astype(np.float32)
        params["num_class"] = 3
    if objective in ["count:poisson", "reg:gamma", "reg:tweedie", "reg:squaredlogerror", "reg:squaredlog1perror"]:
        y = np.exp(y / 4).astype(np.float32)
    if objective == "reg:pseudohubererror":
        params["base_score"] = 0.0
    expected, _ = reference(X, y, params)
    booster = xgb.train(params, xgb.DMatrix(X, label=y), 5)
    query = xgb.DMatrix(X)
    actual = booster.predict(query)
    np.testing.assert_allclose(actual, expected["prediction"], rtol=2e-5, atol=3e-5)
    np.testing.assert_array_equal(booster.predict(query).view(np.uint32), actual.view(np.uint32))
    margin = booster.predict(query, output_margin=True)
    np.testing.assert_allclose(margin, expected["margin"], rtol=2e-5, atol=3e-5)
    np.testing.assert_array_equal(booster.predict(query, output_margin=True).view(np.uint32), margin.view(np.uint32))
    np.testing.assert_array_equal(booster.predict(query).view(np.uint32), actual.view(np.uint32))

@pytest.mark.parametrize("field", ["weight", "missing", "base_margin", "regularization", "multioutput"])
def test_training_semantics(regression, reference, field):
    X, y = regression
    params = {"max_depth": 3, "max_bin": 256}
    meta = {}
    if field == "weight":
        meta["weight"] = np.linspace(0.1, 2.0, len(y)).astype(np.float32)
    if field == "missing":
        X = X.copy()
        X[::3, 0] = np.nan
        X[::5, 2] = np.nan
    if field == "base_margin":
        meta["base_margin"] = np.linspace(-0.5, 0.5, len(y)).astype(np.float32)
    if field == "regularization":
        params.update(reg_alpha=0.3, reg_lambda=2, gamma=0.2, max_delta_step=0.7)
    if field == "multioutput":
        y = np.column_stack([y, -0.5 * y])
    expected, _ = reference(X, y, params, **meta)
    booster = xgb.train(params, xgb.DMatrix(X, label=y, **meta), 5)
    np.testing.assert_allclose(booster.predict(xgb.DMatrix(X)), expected["prediction"],
                               rtol=2e-5, atol=3e-5)

def test_deterministic_and_subsampling(regression):
    X, y = regression
    d = xgb.DMatrix(X, label=y)
    params = dict(max_depth=4, subsample=0.7, colsample_bytree=0.7, seed=21)
    a, b = [xgb.train(params, d, 6) for _ in range(2)]
    np.testing.assert_array_equal(a.predict(d), b.predict(d))
    assert a.save_raw(raw_format="json") == b.save_raw(raw_format="json")

@pytest.mark.parametrize("kind", ["json", "ubj"])
def test_model_exchange(regression, reference, tmp_path, kind):
    X, y = regression
    params = {"max_depth": 3, "base_score": 0.0}
    expected, reference_dir = reference(X, y, params)
    imported = xgb.Booster(model_file=reference_dir / f"model.{kind}")
    np.testing.assert_allclose(imported.inplace_predict(X), expected["prediction"],
                               rtol=2e-6, atol=2e-6)
    mine = xgb.train(params, xgb.DMatrix(X, label=y), 5)
    path = tmp_path / f"metal.{kind}"
    mine.save_model(path)
    external, _ = reference(X, y, params, model=path)
    np.testing.assert_allclose(mine.inplace_predict(X), external["prediction"],
                               rtol=2e-6, atol=2e-6)

def test_sklearn_pickle_and_cv():
    X, y = make_regression(n_samples=128, n_features=5, random_state=9)
    reg = xgb.XGBRegressor(n_estimators=5, max_depth=3, device="metal").fit(X, y)
    assert reg.score(X, y) > 0.7
    np.testing.assert_array_equal(reg.predict(X), pickle.loads(pickle.dumps(reg)).predict(X))
    assert reg.apply(X).shape == (len(X), 5)
    assert reg.feature_importances_.sum() == pytest.approx(1.0)
    assert xgb.cv({"max_depth": 2}, xgb.DMatrix(X, label=y),
                  num_boost_round=3, nfold=3).shape == (3, 4)
    X, y = make_classification(n_samples=128, n_features=5, random_state=3)
    clf = xgb.XGBClassifier(n_estimators=5, max_depth=2).fit(X, y)
    assert clf.score(X, y) > 0.85
    np.testing.assert_allclose(clf.predict_proba(X).sum(axis=1), 1)

def test_callbacks_early_stopping_and_continuation(regression):
    X, y = regression
    d = xgb.DMatrix(X, label=y)
    history = {}
    b = xgb.train({"eta": 0, "eval_metric": ["rmse", "mae"]}, d, 12, [(d, "train")],
                  early_stopping_rounds=2, evals_result=history, verbose_eval=False)
    assert b.best_iteration == 0
    assert b.num_boosted_rounds() == 3
    assert len(history["train"]["mae"]) == 3
    params = {"eta": 0.2, "max_depth": 3}
    first = xgb.train(params, d, 3)
    continued = xgb.train(params, d, 2, xgb_model=first)
    full = xgb.train(params, d, 5)
    np.testing.assert_array_equal(continued.predict(d), full.predict(d))
    np.testing.assert_array_equal(full[:3].predict(d), first.predict(d))

def test_sparse_strides_and_missing(regression):
    X, y = regression
    X = X.copy()
    X[::4, 1] = 0
    csr = sparse.csr_matrix(X)
    dense = X.copy()
    dense[dense == 0] = np.nan
    a = xgb.train({"max_depth": 3}, xgb.DMatrix(csr, label=y), 4)
    b = xgb.train({"max_depth": 3}, xgb.DMatrix(dense, label=y), 4)
    np.testing.assert_array_equal(a.inplace_predict(csr), b.inplace_predict(dense))
    for view in [X[::-1], np.asfortranarray(X), X[:, ::-1]]:
        d = xgb.DMatrix(view, label=y)
        np.testing.assert_equal(d.get_data().toarray(), np.ascontiguousarray(view))

def test_monotone_constraint(regression):
    X, y = regression
    d = xgb.DMatrix(X, label=y)
    b = xgb.train({"max_depth": 4, "monotone_constraints": "(1,0,-1,0,0,0,0)"}, d, 6)
    grid = np.zeros((301, X.shape[1]), dtype=np.float32)
    grid[:, 0] = np.linspace(-3, 3, len(grid))
    assert (np.diff(b.inplace_predict(grid)) >= -1e-6).all()
    grid[:, 0] = 0
    grid[:, 2] = np.linspace(-3, 3, len(grid))
    assert (np.diff(b.inplace_predict(grid)) <= 1e-6).all()

def test_custom_objective(regression):
    X, y = regression
    d = xgb.DMatrix(X, label=y)
    def squared(pred, data):
        return pred - data.get_label(), np.ones_like(pred)
    params = {"base_score": 0.0, "max_depth": 3}
    a = xgb.train(params, d, 4, obj=squared)
    b = xgb.train(params, d, 4)
    np.testing.assert_array_equal(a.predict(d), b.predict(d))

def test_quantile_reference_and_metadata(regression):
    X, y = regression
    d = xgb.QuantileDMatrix(X, label=y, max_bin=64)
    test = xgb.QuantileDMatrix(X + 0.1, label=y, max_bin=64, ref=d)
    a, b = d.get_quantile_cut(), test.get_quantile_cut()
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    model = xgb.train({"max_bin": 64}, d, 2)
    assert model.predict(test).shape == (len(X),)
    with pytest.raises(xgb.core.XGBoostError, match="max_bin"):
        xgb.train({"max_bin": 32}, d, 1)

@pytest.mark.parametrize("gpu_tree", [0, 1])
def test_gpu_profile_reports_execution(regression, gpu_tree):
    X, y = regression
    b = xgb.train({"max_depth": 2, "metal_gpu_tree": gpu_tree}, xgb.DMatrix(X, label=y), 3)
    out = ctypes.c_char_p()
    assert xgb.core._LIB.XGBoosterMetalProfile(b.handle, ctypes.byref(out)) == 0
    profile = json.loads(out.value)
    assert profile["command_buffers"] > 0
    assert profile["tuning"]["fused_partition"]
    assert profile["tuning"]["gpu_tree"] == gpu_tree
    assert profile["gpu_seconds"]["gradient_tree" if gpu_tree else "tree_level"] > 0

@pytest.mark.parametrize("params,match", [({"device": "cpu"}, "only"),
    ({"device": "cuda"}, "only"), ({"max_depth": -1}, "nonnegative"),
    ({"subsample": -0.1}, "Sampling"), ({"reg_lambda": -1}, "nonnegative")])
def test_invalid_parameters(regression, params, match):
    X, y = regression
    with pytest.raises(xgb.core.XGBoostError, match=match):
        xgb.train(params, xgb.DMatrix(X, label=y), 1)


@pytest.mark.parametrize("kind", ["json", "ubj"])
def test_log1p_link_exchange(regression, reference, tmp_path, kind):
    X, y = regression
    y = np.expm1(y / 3)
    weight = np.linspace(0.1, 2.0, len(y), dtype=np.float32)
    params = dict(objective="reg:squaredlog1perror", max_depth=3, max_bin=32)
    expected, files = reference(X, y, params, rounds=3, weight=weight)
    data = xgb.DMatrix(X, label=y, weight=weight)
    history = {}
    model = xgb.train(params, data, 3, evals=[(data, "train")], evals_result=history, verbose_eval=False)
    np.testing.assert_allclose(history["train"]["rmsle"], json.loads(
        (files / "history.json").read_text())["train"]["rmsle"], rtol=3e-6)
    for booster in (model, xgb.Booster(model_file=files / f"model.{kind}")):
        np.testing.assert_allclose(booster.predict(data), expected["prediction"], rtol=3e-6, atol=3e-6)
        np.testing.assert_allclose(booster.predict(data, output_margin=True), expected["margin"], atol=3e-6)
    path = tmp_path / f"metal.{kind}"
    model.save_model(path)
    continued, _ = reference(X, y, params, weight=weight, model=path, continue_rounds=2)
    model = xgb.train(params, data, 2, xgb_model=path)
    np.testing.assert_allclose(model.predict(data), continued["prediction"], rtol=3e-6, atol=3e-6)


def test_log1p_link_domain():
    X = np.array([[0], [1]], dtype=np.float32)
    params = dict(objective="reg:squaredlog1perror")
    with pytest.raises(xgb.core.XGBoostError, match="label must be greater than -1"):
        xgb.train(params, xgb.DMatrix(X, label=[-1, 0]), 1)
    data = xgb.DMatrix(X, label=[0, 0])
    with pytest.raises(xgb.core.XGBoostError, match="base_score must be greater than -1"):
        xgb.train(dict(params, base_score=-1), data, 1)
    model = xgb.train(params, data, 1)
    data.set_base_margin(np.array([-100, 100], dtype=np.float32))
    np.testing.assert_array_equal(model.predict(data),
                                  [np.nextafter(np.float32(-1), np.float32(0)), np.finfo(np.float32).max])


def test_callback_identity_and_schedule(regression):
    from dataclasses import dataclass

    @dataclass
    class Counter(xgb.callback.TrainingCallback):
        count: int = 0

        def after_iteration(self, model, epoch, evals_log):
            self.count += 1
            return False

    X, y = regression
    data = xgb.DMatrix(X, label=y)
    first, second = Counter(), Counter()
    scheduler = xgb.callback.LearningRateScheduler([0.0, 0.5])
    model = xgb.train(dict(base_score=0), data, 2, callbacks=[first, second, first, scheduler])
    assert first.count == second.count == 2
    np.testing.assert_array_equal(model.predict(data, iteration_range=(0, 1)), 0)
    assert np.any(model.predict(data) != 0)
    with pytest.raises(ValueError, match="negative"):
        xgb.callback.EarlyStopping(rounds=-1)


def test_custom_metric_validation(regression):
    X, y = regression
    data = xgb.DMatrix(X, label=y)
    with pytest.raises(ValueError, match="Dataset name"):
        xgb.train({}, data, 1, evals=[(data, "bad name")], verbose_eval=False)
    for name, error in [("rmse", "Duplicate metric"), ("a b", "whitespace")]:
        with pytest.raises(ValueError, match=error):
            xgb.train({}, data, 1, evals=[(data, "train")], verbose_eval=False,
                      custom_metric=lambda pred, d: (name, 0.0))
    history = {}
    xgb.train({}, data, 1, evals=[(data, "train")], verbose_eval=False, evals_result=history,
              custom_metric=lambda pred, d: ("custom:small", 1e-12))
    assert history["train"]["custom:small"] == [1e-12]


@pytest.mark.parametrize("objective", ["count:poisson", "survival:cox", "reg:tweedie"])
@pytest.mark.parametrize("base_score", [-1.0, 0.0])
def test_log_link_intercept(reference, objective, base_score):
    X = np.arange(24, dtype=np.float32).reshape(12, 2)
    y = np.arange(1, 13, dtype=np.float32)
    params = dict(objective=objective, base_score=base_score, max_depth=2)
    expected, _ = reference(X, y, params, rounds=2)
    data = xgb.DMatrix(X, label=y)
    model = xgb.train(params, data, 2)
    assert np.isfinite(model.predict(data)).all()
    np.testing.assert_allclose(model.predict(data, output_margin=True), expected["margin"], atol=3e-5)


def test_global_config_rejection_is_atomic():
    original = xgb.get_config()
    with pytest.raises(xgb.core.XGBoostError, match="verbosity"):
        xgb.set_config(nthread=original["nthread"] + 1, verbosity=4)
    assert xgb.get_config() == original


def test_cv_custom_callback_stop(regression):
    X, y = regression

    class StopAfterTwo(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            return epoch == 1

    history = xgb.cv({}, xgb.DMatrix(X, label=y), 5, nfold=3, as_pandas=False, callbacks=[StopAfterTwo()])
    assert history and all(len(values) == 2 for values in history.values())


def test_sklearn_refit_and_iteration_range(regression):
    X, y = regression
    model = xgb.XGBRegressor(n_estimators=4, max_depth=2)
    model.fit(X, y, eval_set=[(X, y)], verbose=False)
    assert model.evals_result()
    np.testing.assert_array_equal(model.predict(X, iteration_range=(2, 0)),
                                  model.predict(X, iteration_range=(2, 4)))
    model.fit(X, y)
    with pytest.raises(xgb.core.XGBoostError, match="eval_set"):
        model.evals_result()


def test_sklearn_custom_metrics(regression):
    X, y = regression

    def bias(actual, prediction):
        return np.mean(prediction - actual)

    def spread(actual, prediction):
        return np.std(prediction - actual)

    model = xgb.XGBRegressor(n_estimators=2, max_depth=2, eval_metric=["mae", bias, spread])
    model.fit(X, y, eval_set=[(X, y)], verbose=False)
    history = model.evals_result()["validation_0"]
    assert list(history) == ["mae", "bias", "spread"]
    pred = model.predict(X)
    assert history["bias"][-1] == pytest.approx(bias(y, pred))
    assert history["spread"][-1] == pytest.approx(spread(y, pred))
    with pytest.raises(ValueError, match="distinct"):
        model.set_params(eval_metric=[bias, bias])
