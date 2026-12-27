import json
import math
import numpy as np
import pytest
import xgboost as xgb

from test_gpu_tree import assert_identical, profile, snapshot


@pytest.mark.parametrize("classes,radix", [(2, 1), (3, 1), (2, 0)])
def test_batched_evaluation_preserves_early_stopping_and_predictions(classes, radix):
    rng = np.random.default_rng(8913)
    X = rng.normal(size=(18433, 9)).astype(np.float32)
    y = np.argmax(X[:, :classes], axis=1)
    weights = rng.uniform(0, 2, len(y)).astype(np.float32)
    if classes == 2:
        params = dict(objective="binary:logistic", eval_metric=["logloss", "auc", "error", "aucpr"])
    else:
        params = dict(objective="multi:softmax", num_class=classes,
                      eval_metric=["mlogloss", "aucpr", "merror", "auc"])

    def run(batch):
        train = xgb.DMatrix(X, label=y, weight=weights)
        valid = xgb.DMatrix(X[:2049], label=(y[:2049] + 1) % classes)
        history = {}
        model = xgb.train(dict(**params, max_depth=3, metal_eval_batch=batch, metal_auc_radix=radix),
                          train, num_boost_round=20, evals=[(train, "train"), (valid, "valid")],
                          evals_result=history, early_stopping_rounds=3, verbose_eval=False)
        stats = profile(model)
        return history, model.best_iteration, stats, snapshot(model, [train, valid])

    control, actual = run(0), run(1)
    assert control[:2] == actual[:2]
    assert actual[2]["command_buffers"] < control[2]["command_buffers"]
    assert_identical(control[3], actual[3])


def test_invalid_metric_data_does_not_publish_an_unfinished_prediction():
    rng = np.random.default_rng(319)
    X = rng.normal(size=(8293, 5)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.float32)
    train = xgb.DMatrix(X, label=y)
    model = xgb.Booster(dict(objective="binary:logistic", base_score=0.5, eval_metric=["logloss", "auc"]), [train])
    model.update(train, 0)
    assert profile(model)["tuning"]["prediction_cache_deferred"] == 1
    train.set_label(y + 2)
    with pytest.raises(xgb.core.XGBoostError, match="AUC labels"):
        model.eval(train)
    train.set_label(y)
    fresh = xgb.DMatrix(X, label=y)
    assert model.eval(train) == model.eval(fresh)
    np.testing.assert_array_equal(model.predict(train, output_margin=True), model.predict(fresh, output_margin=True))


@pytest.mark.parametrize("classes", [2, 3])
def test_evaluation_rechecks_replaced_labels(classes):
    rng = np.random.default_rng(274)
    X = rng.standard_normal((1025, 6), dtype=np.float32)
    y = X[:, :classes].argmax(axis=1)
    a, b = xgb.DMatrix(X, label=y), xgb.DMatrix(X[::-1].copy(), label=y[::-1].copy())
    if classes == 2:
        params = dict(objective="binary:logistic", eval_metric=["auc", "aucpr"])
        error = "AUC labels"
    else:
        params = dict(objective="multi:softprob", num_class=classes, eval_metric="mlogloss")
        error = "Multiclass evaluation label"
    model = xgb.train(params, a, 3)
    datasets = [(a, "train"), (b, "valid")]
    expected = model.eval_set(datasets)
    assert model.eval_set(datasets) == expected
    for matrix, original in ((a, y), (b, y[::-1].copy())):
        bad = original.copy()
        bad[-1] = classes
        matrix.set_label(bad)
        for _ in range(2):
            with pytest.raises(xgb.core.XGBoostError, match=error):
                model.eval_set(datasets)
        matrix.set_label(original)
        assert model.eval_set(datasets) == expected


@pytest.mark.parametrize("kind", ["dense", "sparse", "quantile"])
@pytest.mark.parametrize("order", ["validation", "validation-first", "training-first"])
@pytest.mark.parametrize("classes", [2, 3])
def test_incremental_validation_uses_its_own_rows(kind, order, classes):
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(184)
    X = rng.standard_normal((20153, 23), dtype=np.float32)
    y = X[:, :classes].argmax(axis=1)
    if kind == "sparse":
        X[rng.random(X.shape) < 0.89] = 0
        X = csr_matrix(X)
    params = dict(max_depth=3, max_bin=64, seed=7)
    if classes == 2:
        params.update(objective="binary:logistic", eval_metric=["logloss", "auc"])
    else:
        params.update(objective="multi:softprob", num_class=classes, eval_metric=["mlogloss", "merror"])

    def run(batch):
        matrix = xgb.QuantileDMatrix if kind == "quantile" else xgb.DMatrix
        opts = dict(max_bin=64) if kind == "quantile" else {}
        train = matrix(X[:17000], label=y[:17000], **opts)
        if kind == "quantile":
            opts["ref"] = train
        valid = matrix(X[17000:], label=y[17000:], **opts)
        evals = [(valid, "valid")]
        if order != "validation":
            evals.insert(0 if order == "training-first" else 1, (train, "train"))
        history = {}
        model = xgb.train(dict(**params, metal_eval_batch=batch), train, 9, evals=evals,
                          evals_result=history, early_stopping_rounds=3, verbose_eval=False)
        return history, model.best_iteration, profile(model), snapshot(model, [train, valid])

    control, actual = run(0), run(1)
    assert control[:2] == actual[:2]
    assert actual[2]["command_buffers"] < control[2]["command_buffers"]
    assert_identical(control[3], actual[3])


def test_validation_retry_and_skipped_round():
    rng = np.random.default_rng(4941)
    X = rng.standard_normal((20017, 9), dtype=np.float32)
    y = (X[:, 0] > X[:, 1]).astype(np.float32)
    train = xgb.DMatrix(X[1024:], label=y[1024:])
    valid = xgb.DMatrix(X[:1024], label=y[:1024])
    other = xgb.DMatrix(X[:1024], label=y[:1024])
    model = xgb.Booster(dict(objective="binary:logistic", eval_metric="auc", base_score=0.35), [train])
    model.update(train, 0)
    model.eval(valid)
    model.update(train, 1)
    valid.set_label(y[:1024] + 2)
    with pytest.raises(xgb.core.XGBoostError, match="AUC labels"):
        model.eval(valid)
    valid.set_label(y[:1024])
    assert model.eval(valid) == model.eval(other)
    model.update(train, 2)
    model.update(train, 3)
    assert model.eval(valid) == model.eval(other)
    np.testing.assert_array_equal(model.predict(valid), model.predict(xgb.DMatrix(X[:1024])))


@pytest.mark.parametrize("objective,metrics", [
    ("reg:squarederror", ["rmse", "mae", "mape"]),
    ("reg:squaredlogerror", ["rmsle"]),
    ("reg:squaredlog1perror", ["rmsle"]),
    ("binary:logistic", ["logloss", "error", "error@0.3", "auc", "aucpr"]),
    ("multi:softprob", ["mlogloss", "merror", "auc", "aucpr"]),
    ("count:poisson", ["poisson-nloglik"]),
    ("reg:gamma", ["gamma-deviance"]),
    ("reg:tweedie", ["tweedie-nloglik@1", "tweedie-nloglik@1.5"]),
    ("reg:pseudohubererror", ["mphe"]),
])
def test_metrics_against_reference(reference, objective, metrics):
    rng = np.random.default_rng(86)
    X = rng.normal(size=(527, 5)).astype(np.float32)
    y = np.exp(0.4 * X[:, 0] - 0.2 * X[:, 1]).astype(np.float32)
    if objective.startswith("binary"):
        y = (y > np.median(y)).astype(np.float32)
    if objective.startswith("multi"):
        y = np.digitize(y, np.quantile(y, [1/3, 2/3])).astype(np.float32)
    weight = rng.uniform(0.1, 2, len(X)).astype(np.float32)
    params = {"objective": objective, "max_depth": 3, "eval_metric": metrics}
    if objective.startswith("multi"):
        params["num_class"] = 3
    _, files = reference(X, y, params, rounds=3, weight=weight)
    history = json.loads((files / "history.json").read_text())["train"]
    model = xgb.Booster(model_file=files / "model.json")
    model.set_param([("eval_metric", name) for name in metrics])
    actual = model.eval(xgb.DMatrix(X, label=y, weight=weight), name="train")
    parsed = {field.split(":")[0][6:]: float(field.split(":")[1])
              for field in actual.split("\t")[1:]}
    for name in metrics:
        assert parsed[name] == pytest.approx(history[name][-1], rel=5e-6, abs=5e-6), (name, actual, history)

def test_constant_class_auc():
    X = np.arange(96, dtype=np.float32).reshape(-1, 3)
    d = xgb.DMatrix(X, label=np.ones(len(X)))
    model = xgb.train({"objective": "binary:logistic", "eval_metric": "auc"}, d, 1)
    assert "nan" in model.eval(d)


def reference_binary_auc(score, label, weight, pr):
    """The pinned BinaryROCAUC and BinaryPRAUC scans, accumulated in double."""
    order = np.argsort(-score.astype(np.float64), kind="stable")
    score, label, weight = score[order], label[order], weight[order]
    # The reference forms each increment in float, then adds it in double.
    positive = (label * weight).astype(np.float64)
    negative = ((np.float32(1) - label) * weight).astype(np.float64)
    total_pos = positive.sum()

    def area(fp_prev, fp, tp_prev, tp):
        if not pr:
            return abs(fp_prev - fp) * (tp_prev + tp) * 0.5
        a, b = 1.0, 0.0
        if tp != tp_prev:
            h = (fp - fp_prev) / (tp - tp_prev)
            a, b = h + 1, (fp_prev - h * tp_prev) / total_pos
        now, before = tp / total_pos, tp_prev / total_pos
        if b == 0:
            return (now - before) / a
        return (now - before - b / a * (math.log(a * now + b) - math.log(a * before + b))) / a

    tp = fp = tp_prev = fp_prev = auc = 0.0
    for i in range(len(score)):
        if i and score[i] != score[i - 1]:
            auc += area(fp_prev, fp, tp_prev, tp)
            tp_prev, fp_prev = tp, fp
        tp += positive[i]
        fp += negative[i]
    auc += area(fp_prev, fp, tp_prev, tp)
    return auc if pr else auc / (tp * fp)


@pytest.mark.parametrize("metric", ["auc", "aucpr"])
def test_auc_class_sums_exceed_float_precision(metric):
    # A 2^25 negative ranked first puts every later sum where float spacing is
    # 4, so float accumulation turned each increment of 3 into 4. Tens of
    # millions of unit-weight rows reach the same regime.
    rng = np.random.default_rng(29)
    margin = np.sort(rng.uniform(-3, 3, 2000))[::-1].astype(np.float32)
    label = (rng.random(len(margin)) < 1 / (1 + np.exp(-2 * margin))).astype(np.float32)
    weight = np.full(len(margin), 3, np.float32)
    label[0], weight[0] = 0, 2**25
    X = rng.normal(size=(len(margin), 2)).astype(np.float32)
    d = xgb.DMatrix(X, label=label, weight=weight, base_margin=margin)
    # A zero learning rate leaves the prediction order to the base margins.
    model = xgb.train({"objective": "binary:logistic", "learning_rate": 0, "max_depth": 1,
                       "eval_metric": metric}, d, 1)
    actual = float(model.eval(d).split(":")[1])
    expected = reference_binary_auc(model.predict(d), label, weight, metric == "aucpr")
    assert actual == pytest.approx(expected, rel=5e-6)


@pytest.mark.parametrize("metric,threshold", [("error", 0.5), ("error@0.3", 0.3)])
def test_error_counts_fractional_labels(metric, threshold):
    # The reference EvalError scores pred > t ? 1 - label : label.
    rng = np.random.default_rng(31)
    X = rng.normal(size=(400, 3)).astype(np.float32)
    label = rng.uniform(0, 1, len(X)).astype(np.float32)
    weight = rng.uniform(0.2, 2, len(X)).astype(np.float32)
    d = xgb.DMatrix(X, label=label, weight=weight)
    model = xgb.train({"objective": "binary:logistic", "max_depth": 2, "eval_metric": metric}, d, 3)
    prediction = model.predict(d)
    expected = np.sum(weight * np.where(prediction > threshold, 1 - label, label), dtype=np.float64)
    actual = float(model.eval(d).split(":")[1])
    assert actual == pytest.approx(expected / np.sum(weight, dtype=np.float64), rel=5e-6)


@pytest.mark.parametrize("margin,label,weight", [
    ([1, 0], [0, 1], [1e-37, 1]),
    ([1, 0], [0, 1], [1, 1e37]),
    ([1, 0], [0, 1], [1e-20, 1e20]),
    ([2, 1, 1], [0, 1, 0], [1e-5, 2e38, 2e38]),
    ([2, 1, 1], [1, 1, 0], [1e-5, 1e5, 1e10]),
    ([1, 0], [0, 1], [1e4, 1]),
    ([1, 0], [0, 1], [4, 1]),
    ([1, 0], [0, 1], [3.999, 1]),
    ([1, 0], [0, 1], [3.2134451, 1]),
], ids=["tiny-leading-weight", "large-trailing-weight", "ratio-overflow",
        "step-sum-overflow", "tied-low-precision", "small-increment",
        "series-boundary", "above-series-boundary", "moderate-increment"])
def test_aucpr_extreme_weight_ratios(margin, label, weight):
    # Finite class totals can still overflow an unbounded step/cumulative
    # ratio or its logarithm's intermediates. Zero rounds isolate evaluation
    # from training; tied predictions also exercise a mixed-class PR segment.
    margin, label, weight = [np.asarray(value, dtype=np.float32)
                             for value in (margin, label, weight)]
    data = xgb.DMatrix(np.arange(len(label), dtype=np.float32)[:, None],
                       label=label, weight=weight, base_margin=margin)
    model = xgb.train({"objective": "reg:squarederror", "eval_metric": "aucpr",
                       "base_score": 0.5}, data, num_boost_round=0)
    prediction = model.predict(data)
    np.testing.assert_array_equal(prediction, margin)
    actual = float(model.eval(data).split(":")[1])
    expected = reference_binary_auc(prediction, label, weight, pr=True)
    assert math.isfinite(actual) and 0 <= actual <= 1
    assert actual == pytest.approx(expected, rel=5e-6, abs=1e-12)
