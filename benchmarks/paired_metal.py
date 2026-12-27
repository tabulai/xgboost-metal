#!/usr/bin/env python3
"""Compare two locally built Metal checkouts with alternating, isolated processes.

The output directory must be new. See docs/benchmarking.md for the workload
definitions, timing boundaries and expected image input files.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time

import numpy as np

from controlled_comparison import command_output, digest
from deep_trees import REMOVE, array_record, now, save, sha

HERE = Path(__file__).resolve().parent
DEPTHS = {f"{kind}-d{d}": d for d in (6, 8, 10, 12) for kind in ("dense", "missing")}
STANDARD = (*DEPTHS, "small", "normal", "large-d8", "large-d10", "wide-d8", "weighted", "binary",
            "multi", "sample", "gradient-sample", "colsample", "monotone", "quantile-dmatrix",
            "eval", "eval-valid", "sparse", "sparse-wide", "linear", "categorical", "vector",
            "absolute", "quantile", "expectile", "rank", "aft", "cox", "dart")
IMAGES = ("mnist", "fashion-mnist")
FRAMES = ("frame-f32", "frame-f64", "frame-wide", "frame-mixed", "frame-nullable",
          "frame-integer", "frame-category", "frame-arrow")
# Feature counts and depths near the GPU driver's scratch limits.
WIDE_DEPTHS = {"dense-160-d9": (160, 9), "dense-88-d10": (88, 10), "missing-88-d10": (88, 10),
               "dense-48-d12": (48, 12), "missing-48-d12": (48, 12)}
DEEP = ("sparse-32-d12", "sample-d12", "gradient-sample-d11", "multi-d11", "forest-d11")
SCRATCH = (*WIDE_DEPTHS, "sparse-1600", *DEEP, "sparse-long", "sparse-long-d8")
EXPLANATIONS = ("dense-d6", "dense-d10", "missing-d8", "binary", "multi", "sparse", "categorical", "dart")
MODEL_OPS = ("dense-d6", "dense-d10", "multi", "vector", "categorical", "dart", "linear")


def workload(name: str, images: str | None):
    """Return training and query arrays, model parameters and DMatrix metadata."""
    if name in IMAGES:
        arrays = [np.load(Path(images) / name / f"{field}-{part}.npy", allow_pickle=False)
                  for part in ("train", "test") for field in ("X", "y")]
        if [a.shape for a in arrays] != [(60000, 784), (60000,), (10000, 784), (10000,)]:
            raise ValueError(f"Unexpected image data shapes for {name}")
        params = dict(max_depth=6, learning_rate=0.3, tree_method="hist", n_jobs=16,
                      random_state=42, device="metal", max_bin=256)
        return (*arrays, params, {})

    rng = np.random.default_rng(271828)
    depth = DEPTHS.get(name, {"large-d8": 8, "large-d10": 10, "wide-d8": 8}.get(name, 6))
    if name in DEEP:
        name, suffix = name.rsplit("-d", 1)
        depth = int(suffix)
    params = dict(objective="reg:squarederror", tree_method="hist", max_depth=depth,
                  max_bin=256, base_score=0, seed=271, eta=0.1, nthread=1)
    meta = {}
    if name == "sparse-long-d8":
        name = "sparse-long"
        params["max_depth"] = 8
    if name in ("sparse", "sparse-wide", "sparse-1600", "sparse-32", "sparse-long"):
        import scipy.sparse as sp

        width, density = {"sparse": (512, 0.02), "sparse-wide": (1024, 0.005),
                          "sparse-1600": (1600, 0.002), "sparse-32": (32, 0.1),
                          "sparse-long": (256, 0.1)}[name]
        X, query = (sp.random(n, width, density=density, random_state=seed, format="csr", dtype=np.float32)
                    for n, seed in ((200000, 42), (65536, 43)))
        return X, X.sum(axis=1).A1, query, query.sum(axis=1).A1, params, meta

    rows, cols = 100000, 32
    if name in WIDE_DEPTHS:
        rows = 65536
        cols, params["max_depth"] = WIDE_DEPTHS[name]
    elif name in DEPTHS or name in ("categorical", "vector", "absolute", "quantile", "expectile",
                                    "rank", "aft", "cox", "dart"):
        rows = 65536
    elif name == "small":
        rows, cols = 10000, 16
    elif name in ("large-d8", "large-d10"):
        rows, cols = 262144, 64
    elif name == "wide-d8":
        rows, cols = 65536, 256
    elif name in FRAMES:
        rows, cols = (4096, 256) if name == "frame-wide" else (65536, 32)

    def features(n):
        if name in DEPTHS or name in WIDE_DEPTHS or name == "small":
            return rng.integers(-128, 128, (n, cols)).astype(np.float32) / 16
        return rng.standard_normal((n, cols), dtype=np.float32)

    def target(x):
        y = (x[:, 0] - 0.5 * x[:, 1] + x[:, 2] * x[:, 3] * 0.125).astype(np.float32)
        if name in ("binary", "eval", "eval-valid"):
            return (y > 0).astype(np.float32)
        if name == "multi":
            return x[:, :5].argmax(axis=1).astype(np.float32)
        if name == "rank":
            return np.digitize(y, [-1, -0.3, 0.3, 1]).astype(np.float32)
        if name == "vector":
            return np.column_stack((y, 0.25 * y - x[:, 4], x[:, 5] * 0.5 + x[:, 6]))
        if name == "categorical":
            x[:, 0] = np.floor(np.minimum(63, np.abs(x[:, 0]) * 14))
            x[:, 3] = np.floor(np.minimum(7, np.abs(x[:, 3]) * 2))
            return y + (x[:, 0] % 3 == 1) * np.float32(2)
        if name in ("aft", "cox"):
            return np.exp(0.4 * y)
        return y

    X = features(rows)
    query = features(8192 if name in DEPTHS or name in WIDE_DEPTHS else min(rows, 100000))
    y, test = target(X), target(query)
    if name.startswith("missing"):
        for x in (X, query):
            x[rng.random(x.shape) < 0.15] = np.nan
    if name in FRAMES:
        for x in (X, query):
            x[::23, ::7] = np.nan
        if name == "frame-f64":
            X, query = X.astype(np.float64), query.astype(np.float64)
        if name == "frame-category":
            meta["enable_categorical"] = True
    if name in ("binary", "eval", "eval-valid"):
        params.update(objective="binary:logistic", base_score=0.5)
        if name != "binary":
            params.update(eval_metric=["logloss", "auc"])
    elif name == "multi":
        params.update(objective="multi:softprob", num_class=5)
    elif name == "sample":
        params.update(subsample=0.7)
    elif name == "gradient-sample":
        params.update(subsample=0.6, sampling_method="gradient_based")
    elif name == "forest":
        params.update(num_parallel_tree=3, colsample_bytree=0.6)
    elif name == "weighted":
        meta["weight"] = rng.uniform(0.1, 2, rows).astype(np.float32)
    elif name == "colsample":
        params.update(colsample_bynode=0.5, colsample_bylevel=0.5)
    elif name == "monotone":
        params.update(monotone_constraints="(1,-1)")
    elif name == "linear":
        params = dict(booster="gblinear", feature_selector="cyclic", updater="coord_descent", nthread=1)
    elif name == "categorical":
        meta.update(feature_types=["c", "q", "q", "c"] + ["q"] * (cols - 4), enable_categorical=True)
    elif name == "vector":
        params.update(multi_strategy="multi_output_tree")
    elif name == "rank":
        params.update(objective="rank:ndcg", lambdarank_num_pair_per_sample=8)
        meta["group"] = np.full(rows // 32, 32, dtype=np.uint32)
    elif name == "absolute":
        params.update(objective="reg:absoluteerror")
    elif name == "quantile":
        params.update(objective="reg:quantileerror", quantile_alpha=0.35)
    elif name == "expectile":
        params.update(objective="reg:expectileerror", expectile_alpha=0.35)
    elif name == "aft":
        params.update(objective="survival:aft", aft_loss_distribution="normal", base_score=1)
        upper = y.copy()
        upper[1::4] = np.inf
        meta.update(label_lower_bound=y, label_upper_bound=upper)
        y = None
    elif name == "cox":
        params.update(objective="survival:cox", max_delta_step=1, base_score=1)
        y[1::4] *= -1
    elif name == "dart":
        params.update(rate_drop=0.1, one_drop=True)
    return X, y, query, test, params, meta


def quality(name, y, prediction):
    if not np.isfinite(prediction).all():
        raise ValueError(f"Non-finite prediction in {name}")
    if name in IMAGES or name in ("multi", "multi-d11"):
        p = prediction[np.arange(y.size), y.astype(np.intp)].astype(np.float64)
        return {"accuracy": float(np.mean(prediction.argmax(axis=1) == y)),
                "logloss": float(-np.log(np.maximum(p, 1e-15)).mean())}
    if name in ("binary", "eval", "eval-valid"):
        p = np.clip(prediction.astype(np.float64), 1e-15, 1 - 1e-15)
        return {"accuracy": float(np.mean((prediction > 0.5) == y)),
                "logloss": float(-np.where(y, np.log(p), np.log1p(-p)).mean())}
    if name == "rank":
        labels = y.reshape(-1, 32)
        discount = np.log2(np.arange(2, 10))

        def dcg(scores):
            order = np.argsort(-scores.reshape(labels.shape), kind="stable")[:, :8]
            selected = np.take_along_axis(labels, order, axis=1)
            return ((2.0 ** selected - 1) / discount).sum(axis=1)

        best = dcg(y)
        ndcg = np.divide(dcg(prediction), best, out=np.ones_like(best), where=best > 0)
        return {"ndcg@8": float(ndcg.mean())}
    if name == "cox":
        from scipy.stats import kendalltau

        # Uncensored test durations. A larger risk predicts a shorter time.
        tau = kendalltau(y, -prediction).statistic if np.ptp(prediction) else 0
        return {"kendall_tau_b": float(tau)}
    if y.shape != prediction.shape:
        raise ValueError(f"Unexpected prediction shape {prediction.shape} for labels {y.shape}")
    error = y.astype(np.float64) - prediction
    if name == "absolute":
        return {"mae": float(np.abs(error).mean())}
    if name == "quantile":
        return {"pinball": float(np.maximum(0.35 * error, -0.65 * error).mean())}
    if name == "expectile":
        return {"asymmetric_mse": float(np.mean(np.where(error < 0, 0.65, 0.35) * error**2))}
    return {"rmse": float(np.sqrt(np.mean(error ** 2)))}


def describe(value):
    if hasattr(value, "indptr"):
        return dict(shape=list(value.shape), format=value.format, indptr=array_record(value.indptr),
                    indices=array_record(value.indices), values=array_record(value.data))
    if isinstance(value, np.ndarray):
        return {**array_record(value), "strides": list(value.strides)}
    return value


def as_frame(name, array, *, reverse=False):
    """Build the input outside the timed interval, retaining the source layout."""
    import pandas as pd

    names = [f"f{i}" for i in range(array.shape[1])]
    frame = pd.DataFrame(array, columns=names, copy=False)
    versions = {"pandas": pd.__version__}
    if name == "frame-mixed":
        for i in range(1, len(names), 4):
            frame[names[i]] = np.nan_to_num(array[:, i] * 100).astype(np.int32)
            frame[names[i + 1]] = array[:, i + 1] > 0
    elif name == "frame-nullable":
        frame = frame.astype("Float32")
    elif name == "frame-integer":
        frame = (frame * 100).round().astype("Int32")
        for i in range(3, len(names), 4):
            frame[names[i]] = frame[names[i]] > 0
    elif name == "frame-category":
        levels = [f"group-{i}" for i in range(17)]
        for i in range(0, len(names), 4):
            values = array[:, i]
            codes = np.clip(np.rint(np.nan_to_num(values) * 3) + 8, 0, 16).astype(np.int8)
            if reverse:
                codes = 16 - codes
            codes[np.isnan(values)] = -1
            frame[names[i]] = pd.Categorical.from_codes(codes, levels[::-1] if reverse else levels)
    elif name == "frame-arrow":
        import pyarrow as pa

        versions["pyarrow"] = pa.__version__
        return pa.Table.from_pandas(frame, preserve_index=False), versions
    return frame, versions


def model_operations(booster, name, rounds, times, result):
    """Keep result materialization inside each timer and verification outside it."""
    if name in FRAMES:
        start = time.perf_counter_ns()
        table = booster.trees_to_dataframe()
        times["trees_to_dataframe"] = (time.perf_counter_ns() - start) / 1e6
        result["table_dtypes"] = table.dtypes.astype(str).to_dict()
        result["table_sha256"] = digest(table.to_json(orient="split", double_precision=15).encode())
    if name not in MODEL_OPS:
        return
    start = time.perf_counter_ns()
    config = booster.save_config()
    times["save_config"] = (time.perf_counter_ns() - start) / 1e6
    result["config_sha256"] = digest(config.encode())
    start = time.perf_counter_ns()
    clone = booster.copy()
    times["copy"] = (time.perf_counter_ns() - start) / 1e6
    if digest(clone.save_raw(raw_format="ubj")) != result["model_ubj_sha256"]:
        raise ValueError(f"Model bytes changed during copy in {name}")
    result["copy_config_sha256"] = digest(clone.save_config().encode())
    del clone
    kind = "weight" if name == "linear" else "gain"
    start = time.perf_counter_ns()
    scores = booster.get_score(importance_type=kind)
    times["get_score"] = (time.perf_counter_ns() - start) / 1e6
    result["scores_sha256"] = digest(json.dumps(scores, allow_nan=False).encode())
    if name != "linear":
        stop = max(1, rounds // 2)
        start = time.perf_counter_ns()
        subset = booster[:stop]
        times["slice"] = (time.perf_counter_ns() - start) / 1e6
        result["slice_sha256"] = digest(subset.save_raw(raw_format="ubj"))
        del subset
        for fmt in ("text", "json"):
            start = time.perf_counter_ns()
            dump = booster.get_dump(with_stats=True, dump_format=fmt)
            times[f"dump_{fmt}"] = (time.perf_counter_ns() - start) / 1e6
            result[f"dump_{fmt}_sha256"] = digest(json.dumps(dump).encode())
            del dump


def worker(config):
    root = Path(config["root"])
    sys.path.insert(0, str(root / "python-package"))
    import scipy
    import_start = time.perf_counter_ns()
    import xgboost as xgb
    import_ms = (time.perf_counter_ns() - import_start) / 1e6

    info = xgb.build_info()
    native = Path(xgb.core._LIB._name).resolve()
    if (Path(xgb.__file__).resolve().parent != root / "python-package/xgboost"
            or native != root / "lib/libxgboost.dylib" or sha(native) != config["native_sha256"]):
        raise RuntimeError("Loaded different Python or native code from the specified build")
    if not info.get("USE_METAL") or info.get("DEBUG", True):
        raise RuntimeError("Expected a release Metal build")
    info.pop("libxgboost", None)
    name = config["case"]
    image = name in IMAGES
    X, y, query, test, params, meta = workload(name, config["images"])
    inputs = {k: describe(v) for k, v in dict(X=X, y=y, query=query, test=test, **meta).items()}
    if name in FRAMES:
        X, inputs["frame_versions"] = as_frame(name, X)
        query, _ = as_frame(name, query, reverse=True)
    matrix = xgb.QuantileDMatrix if name == "quantile-dmatrix" else xgb.DMatrix
    features = {k: v for k, v in meta.items() if k in ("feature_types", "enable_categorical")}
    process = dict(import_xgboost_ms=import_ms, load_1min_before=os.getloadavg()[0])

    def measure(rounds, warmup=False):
        times = {}
        history = {}
        start = time.perf_counter_ns()
        if image:
            fit = start
            model = xgb.XGBClassifier(**params, n_estimators=rounds).fit(X, y)
            after_fit = time.perf_counter_ns()
            prediction = model.predict_proba(query)
            first = after_fit
        else:
            train = matrix(X, label=y, nthread=1, **meta)
            evals = []
            if name == "eval":
                evals.append((train, "train"))
            if name == "eval-valid":
                evals.append((xgb.DMatrix(query, label=test, nthread=1), "valid"))
            fit = time.perf_counter_ns()
            model = xgb.train(params, train, rounds, evals=evals, evals_result=history, verbose_eval=False)
            after_fit = time.perf_counter_ns()
            data = xgb.DMatrix(query, nthread=1, **features)
            first = time.perf_counter_ns()
            prediction = model.predict(data)
        finish = time.perf_counter_ns()
        if warmup:
            return
        if not image:
            times.update(prepare=(fit - start) / 1e6, query=(first - after_fit) / 1e6)
        times.update(fit=(after_fit - fit) / 1e6, first=(finish - first) / 1e6, end_to_end=(finish - start) / 1e6)
        repeats = []
        for _ in range(5):
            before = time.perf_counter_ns()
            again = model.predict_proba(query) if image else model.predict(data)
            repeats.append((time.perf_counter_ns() - before) / 1e6)
            if (again.shape != prediction.shape or again.dtype != prediction.dtype
                    or again.tobytes() != prediction.tobytes()):
                raise ValueError(f"Different repeat prediction in {name}")
        times["repeat_array" if image else "cached"] = statistics.median(repeats)
        booster = model.get_booster() if image else model
        out = ctypes.c_char_p()
        xgb.core._check_call(xgb.core._LIB.XGBoosterMetalProfile(booster.handle, ctypes.byref(out)))
        # The C API reuses its thread-local string on subsequent calls.
        profile = json.loads(out.value)
        result = dict(prediction=array_record(prediction), quality=quality(name, test, prediction),
                      history_sha256=digest(json.dumps(history, sort_keys=True, allow_nan=False).encode()))
        if name in FRAMES:
            result["query_matrix"] = describe(data.get_data())
            result["feature_names"] = data.feature_names
            result["feature_types"] = data.feature_types
        if name == "frame-category":
            reference = train.get_categories()
            before = time.perf_counter_ns()
            mapped = xgb.DMatrix(query, nthread=1, enable_categorical=True, feature_types=reference)
            times["recode"] = (time.perf_counter_ns() - before) / 1e6
            result["recoded_matrix"] = describe(mapped.get_data())
            if array_record(booster.predict(mapped)) != result["prediction"]:
                raise ValueError("Reference-based remapping changed predictions")
            del mapped
        if not image and name != "linear":
            before = time.perf_counter_ns()
            inplace = booster.inplace_predict(query)
            times["inplace"] = (time.perf_counter_ns() - before) / 1e6
            if array_record(inplace) != result["prediction"]:
                raise ValueError(f"Different in-place prediction in {name}")
        if name in EXPLANATIONS:
            # Keep the output size bounded across feature and class counts.
            # Exclude one-time pipeline and explanation table construction.
            sample = xgb.DMatrix(query[:8192], nthread=1, **features)
            for key, options in (
                ("leaf", dict(pred_leaf=True)),
                ("approx_contribs", dict(pred_contribs=True, approx_contribs=True)),
                ("contribs", dict(pred_contribs=True)),
            ):
                expected = array_record(booster.predict(sample, **options))
                before = time.perf_counter_ns()
                values = booster.predict(sample, **options)
                times[key] = (time.perf_counter_ns() - before) / 1e6
                result[key] = array_record(values)
                if result[key] != expected:
                    raise ValueError(f"Different repeat {key} prediction in {name}")
                del values
            del sample
            # Several tree chunks can add to the same interaction in a
            # different order. Compare every element to one shared reference.
            n = min(257, max(1, (1 << 20) // (query.shape[1] + 1) ** 2))
            sample = xgb.DMatrix(query[:n], nthread=1, **features)
            warm = booster.predict(sample, pred_interactions=True)
            before = time.perf_counter_ns()
            values = booster.predict(sample, pred_interactions=True)
            times["interactions"] = (time.perf_counter_ns() - before) / 1e6
            path = Path(config["interaction_reference"])
            if not path.exists():
                np.save(path, warm, allow_pickle=False)
            reference = np.load(path, allow_pickle=False)
            result["interaction_reference"] = array_record(reference)
            for observed in (warm, values):
                if observed.shape != reference.shape or observed.dtype != reference.dtype:
                    raise ValueError(f"Different interaction shape or dtype in {name}")
                error = np.abs(observed - reference)
                scaled = float(np.max(error / (2e-5 + 2e-5 * np.abs(reference))))
                if not 0 <= scaled <= 1:
                    raise ValueError(f"Interaction error exceeds tolerance in {name}: {scaled}")
                process["interaction_max_scaled_error"] = max(scaled, process.get("interaction_max_scaled_error", 0))
            del sample, warm, values, observed, reference, error
        # Measure model I/O separately, after the fit, prediction and profile.
        # Include the Python buffer copy and exclude hashing and verification.
        for fmt in ("ubj", "json"):
            before = time.perf_counter_ns()
            raw = booster.save_raw(raw_format=fmt)
            saved = time.perf_counter_ns()
            restored = xgb.Booster(model_file=raw)
            loaded = time.perf_counter_ns()
            times[f"save_{fmt}"] = (saved - before) / 1e6
            times[f"load_{fmt}"] = (loaded - saved) / 1e6
            result[f"model_{fmt}_sha256"] = digest(raw)
            check = restored.inplace_predict(query) if image else restored.predict(data)
            if array_record(check) != result["prediction"]:
                raise ValueError(f"Different prediction after {fmt} round trip in {name}")
            del raw, restored, check
        model_operations(booster, name, rounds, times, result)
        if name in ("dense-d6", "large-d8", "missing-d10"):
            original = booster.save_raw(raw_format="ubj")
            for updater in ("refresh", "prune", "refresh,prune"):
                update = dict(params, process_type="update", updater=updater, max_depth=4, verbosity=0)
                source = original.copy()
                before = time.perf_counter_ns()
                updated = xgb.train(update, train, rounds, xgb_model=source, verbose_eval=False)
                times[updater] = (time.perf_counter_ns() - before) / 1e6
                result[updater] = dict(model_ubj_sha256=digest(updated.save_raw(raw_format="ubj")),
                                       prediction=array_record(updated.predict(data)))
                del updated, source
        if name in ("dense-d6", "large-d8", "weighted", "vector", "sparse", "sparse-wide"):
            n = train.num_row()
            index = np.random.default_rng(19).permutation(n)[:n * 4 // 5].astype(np.int32)
            before = time.perf_counter_ns()
            part = train.slice(index)
            times["slice_rows"] = (time.perf_counter_ns() - before) / 1e6
            # Keep the first export's optional dependency cost visible.
            # Time a repeat separately on an already initialized process.
            process.setdefault("scipy_sparse_loaded_before_export", "scipy.sparse" in sys.modules)
            before = time.perf_counter_ns()
            exported = part.get_data()
            times["get_data"] = (time.perf_counter_ns() - before) / 1e6
            result["slice_rows"] = dict(indices=array_record(index), matrix=describe(exported),
                                        label=array_record(part.get_label()), weight=array_record(part.get_weight()))
            del exported
            before = time.perf_counter_ns()
            repeated = part.get_data()
            times["get_data_repeat"] = (time.perf_counter_ns() - before) / 1e6
            if describe(repeated) != result["slice_rows"]["matrix"]:
                raise ValueError(f"Different repeat CSR export in {name}")
        if image:
            labels = model.predict(query)
            np.testing.assert_array_equal(labels, prediction.argmax(axis=1))
            result["labels"] = array_record(labels)
        return dict(ms=times, repeat_ms=repeats, result=result, profile=profile)

    measure(config["warmup"], warmup=True)
    trials = [measure(config["rounds"]) for _ in range(config["repeats"])]
    process.update(load_1min_after=os.getloadavg()[0],
                   peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return dict(case=name, inputs=inputs, params=params, build_info=info, xgboost=xgb.__version__,
                numpy=np.__version__, scipy=scipy.__version__, native_sha256=sha(native), trials=trials,
                process=process)


def fingerprint(root):
    """Include local source edits and files outside git, including shader headers."""
    files = {}
    for subdir in ("python-package/xgboost", "include", "kernels", "src"):
        for path in sorted((root / subdir).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".dylib"):
                files[str(path.relative_to(root))] = sha(path)
    if (root / "CMakeLists.txt").is_file():
        files["CMakeLists.txt"] = sha(root / "CMakeLists.txt")
    if not files:
        raise ValueError(f"No sources under {root}")
    revision = None
    if (root / ".git").exists():
        revision = command_output(["git", "-C", str(root), "rev-parse", "HEAD"])
    return dict(native_sha256=sha(root / "lib/libxgboost.dylib"), revision=revision,
                files=files, source_sha256=digest(json.dumps(files, sort_keys=True).encode()))


def summarize(records):
    def stats(values):
        return dict(median=statistics.median(values), minimum=min(values), maximum=max(values), count=len(values))

    first = records["baseline"][0]
    expected = first["trials"][0]["result"]
    for arm, processes in records.items():
        for process in processes:
            for key in ("inputs", "params", "case", "numpy", "scipy"):
                if process[key] != first[key]:
                    raise ValueError(f"{arm} {key} differs for {first['case']}")
            for trial in process["trials"]:
                if trial["ms"].keys() != first["trials"][0]["ms"].keys():
                    raise ValueError(f"{arm} timing fields differ for {first['case']}")
                actual = trial["result"]
                for key in expected.keys() | actual.keys():
                    if key not in expected or key not in actual or actual[key] != expected[key]:
                        raise ValueError(f"{arm} {key} differs for {first['case']}")
    timings = {}
    for step in first["trials"][0]["ms"]:
        groups = {arm: [[trial["ms"][step] for trial in process["trials"]] for process in processes]
                  for arm, processes in records.items()}
        times = {arm: stats([v for group in rows for v in group]) for arm, rows in groups.items()}
        paired = [statistics.median(a) / statistics.median(b)
                  for a, b in zip(groups["baseline"], groups["candidate"])]
        timings[step] = dict(ms=times, samples_ms=groups,
                             speedup=times["baseline"]["median"] / times["candidate"]["median"],
                             paired_speedups=paired)
    summary = dict(timings=timings, inputs=first["inputs"], params=first["params"], **expected)
    if "process" in first:
        summary["processes"] = {arm: [r["process"] for r in runs] for arm, runs in records.items()}
    return summary


def aggregate(cases):
    """Give each workload one vote, regardless of its duration."""
    by_step = {}
    for case in cases.values():
        for step, timing in case["timings"].items():
            by_step.setdefault(step, []).append(timing["speedup"])
    return {
        step: dict(count=len(ratios), faster=sum(r > 1 for r in ratios),
                   median=statistics.median(ratios), geomean=statistics.geometric_mean(ratios),
                   minimum=min(ratios), maximum=max(ratios))
        for step, ratios in by_step.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="First checkout with an in-tree Release build")
    parser.add_argument("--candidate", type=Path, default=HERE.parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=(*STANDARD, *IMAGES, *FRAMES, *SCRATCH),
                        help="Defaults to the standard synthetic suite plus images when supplied. "
                             "DataFrame and scratch-limit cases are opt-in.")
    parser.add_argument("--images", type=Path, help="Directory containing mnist and fashion-mnist .npy inputs")
    parser.add_argument("--cycles", type=int, default=2, help="Even number of process pairs per case")
    parser.add_argument("--repeats", type=int, default=3, help="Timed fits per process after warmup")
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if args.cycles % 2 or min(args.cycles, args.repeats, args.rounds, args.warmup) < 1:
        parser.error("Use positive counts and an even number of cycles")
    cases = args.cases or (STANDARD + IMAGES if args.images else STANDARD)
    if len(cases) != len(set(cases)):
        parser.error("Select each workload once")
    if any(c in IMAGES for c in cases) and not args.images:
        parser.error("The image cases require --images")
    roots = dict(baseline=args.baseline.resolve(), candidate=args.candidate.resolve())
    pins = {arm: fingerprint(root) for arm, root in roots.items()}
    options = dict(rounds=args.rounds, warmup=min(args.warmup, args.rounds), repeats=args.repeats)
    env = {k: v for k, v in os.environ.items() if k not in REMOVE
           and not k.startswith(("MTL_", "METALGB_", "XGB_METAL_", "DYLD_"))}
    args.output.mkdir(parents=True, exist_ok=False)
    host = dict(system=platform.system(), macos=platform.mac_ver()[0], machine=platform.machine(),
                cpu=command_output(["sysctl", "-n", "machdep.cpu.brand_string"]),
                physical=command_output(["sysctl", "-n", "hw.physicalcpu"]), logical=os.cpu_count(),
                memory=command_output(["sysctl", "-n", "hw.memsize"]),
                power=(command_output(["pmset", "-g", "batt"]) or "").partition("\n")[0],
                power_modes=command_output(["pmset", "-g", "custom"]), python=platform.python_version())
    scripts = {p: sha(HERE / p) for p in ("paired_metal.py", "deep_trees.py", "deep_tree_worker.py",
                                         "controlled_comparison.py")}
    save(args.output / "manifest.json", dict(start=now(), host=host, cases=cases, builds=pins, scripts=scripts,
                                             cycles=args.cycles, **options))
    summary = {}
    versions = {}
    for index, name in enumerate(cases):
        results = {arm: [] for arm in roots}
        for cycle in range(args.cycles):
            order = list(roots)
            if (index + cycle) % 2:
                order.reverse()
            for arm in order:
                config = dict(case=name, root=str(roots[arm]), native_sha256=pins[arm]["native_sha256"],
                              interaction_reference=str((args.output / f"{name}-interactions.npy").resolve()),
                              images=str(args.images.resolve()) if args.images else None, **options)
                output = subprocess.check_output([sys.executable, "-B", str(Path(__file__).resolve()), "--worker"],
                                                 input=json.dumps(config), text=True, env=env)
                result = json.loads(output)
                save(args.output / f"{name}-{cycle}-{arm}.json", result)
                if result["native_sha256"] != config["native_sha256"]:
                    raise RuntimeError(f"Library changed during {name}")
                version = {key: result[key] for key in ("build_info", "xgboost", "numpy", "scipy")}
                if versions.setdefault(arm, version) != version:
                    raise RuntimeError(f"Environment changed during {name}")
                results[arm].append(result)
        summary[name] = summarize(results)
        parts = summary[name]["timings"]
        print(f"{name:18s} fit {parts['fit']['speedup']:.3f}x  first {parts['first']['speedup']:.3f}x  "
              f"end to end {parts['end_to_end']['speedup']:.3f}x  {summary[name]['quality']}", flush=True)
    if any(fingerprint(roots[k]) != pins[k] for k in roots) or any(sha(HERE / p) != h for p, h in scripts.items()):
        raise RuntimeError("Sources, libraries or timing scripts changed during the experiment")
    ratios = aggregate(summary)
    save(args.output / "summary.json", dict(finish=now(), versions=versions, cases=summary, speedups=ratios))
    for step, stats in ratios.items():
        print(f"{step:18s} median {stats['median']:.3f}x  range {stats['minimum']:.3f}–{stats['maximum']:.3f}x  "
              f"faster in {stats['faster']}/{stats['count']}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(worker(json.load(sys.stdin)), allow_nan=False))
    else:
        main()
