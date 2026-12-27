"""Model export and import across the scalar, vector and categorical layouts."""

import json
import pickle
import struct

import numpy as np
import pytest
import xgboost as xgb


def make_model(kind="scalar"):
    rng = np.random.default_rng(1703)
    X = rng.integers(0, 8, (385, 5)).astype(np.float32)
    X[::7, 1] = np.nan
    y = X[:, 0] % 2 + 0.1 * X[:, 2]
    params = {"max_depth": 3, "base_score": 0.5}
    features = ["q"] * X.shape[1]
    if kind == "categorical":
        features[0] = "c"
    if kind == "vector":
        y = np.column_stack((y, y + X[:, 4]))
        params.update(multi_strategy="multi_output_tree")
    data = xgb.DMatrix(X, label=y, feature_types=features)
    model = xgb.train(params, data, 3)
    model.set_attr(note='NaN, "Infinity", -Infinity', value="null", unicode="café")
    return data, model


@pytest.mark.parametrize("kind", ["scalar", "categorical", "vector"])
@pytest.mark.parametrize("fmt", ["json", "ubj"])
def test_model_buffers_and_files(tmp_path, kind, fmt):
    data, source = make_model(kind)
    expected = source.predict(data)
    raw = source.save_raw(raw_format=fmt)
    path = tmp_path / f"forest.{fmt}"
    source.save_model(path)
    assert path.read_bytes() == raw
    for model in (xgb.Booster(model_file=raw), xgb.Booster(model_file=path),
                  pickle.loads(pickle.dumps(source))):
        assert model.attributes() == source.attributes()
        assert model.feature_types == source.feature_types
        np.testing.assert_array_equal(model.predict(data), expected)
        assert model.save_raw(raw_format=fmt) == raw


def test_legacy_node_arrays():
    data, source = make_model()
    document = json.loads(source.save_raw(raw_format="json"))
    forest = document["learner"]["gradient_booster"]["model"]
    del forest["iteration_indptr"]
    for tree in forest["trees"]:
        del tree["split_type"], tree["base_weights"]
        tree["default_left"] = [bool(left) for left in tree["default_left"]]
    model = xgb.Booster(model_file=bytearray(json.dumps(document).encode()))
    np.testing.assert_array_equal(model.predict(data), source.predict(data))


@pytest.mark.parametrize("name", [
    "left_children", "right_children", "parents", "split_conditions", "split_indices",
    "default_left", "sum_hessian", "loss_changes", "split_type",
])
def test_reject_short_node_array(name):
    data, model = make_model()
    expected = model.predict(data)
    document = json.loads(model.save_raw(raw_format="json"))
    document["learner"]["gradient_booster"]["model"]["trees"][-1][name].pop()
    with pytest.raises(xgb.core.XGBoostError, match="array"):
        model.load_model(bytearray(json.dumps(document).encode()))
    np.testing.assert_array_equal(model.predict(data), expected)


def test_mixed_ieee_values_and_quoted_tokens():
    data, model = make_model()
    attrs = {"Infinity": "NaN", "null": 'escaped \\ "Infinity" \\', "NaN": "雪 -Infinity"}
    model.set_attr(**attrs)
    document = json.loads(model.save_raw(raw_format="json"))
    trees = document["learner"]["gradient_booster"]["model"]["trees"]
    trees[0]["split_conditions"][0] = -np.inf
    trees[-1]["split_conditions"][0] = np.inf
    source = bytearray(json.dumps(document, ensure_ascii=False, indent=2).encode())
    loaded = xgb.Booster(model_file=source)
    raw = loaded.save_raw(raw_format="json")
    saved = json.loads(raw)
    assert saved["learner"]["attributes"] == document["learner"]["attributes"]
    assert saved["learner"]["gradient_booster"]["model"]["trees"] == trees
    again = xgb.Booster(model_file=raw)
    assert again.save_raw(raw_format="json") == raw
    np.testing.assert_array_equal(again.predict(data), loaded.predict(data))


@pytest.mark.parametrize("kind", ["scalar", "categorical", "vector", "multi", "parallel", "dart", "linear"])
def test_snapshot_and_slice(kind):
    rng = np.random.default_rng(8806)
    x = rng.integers(0, 16, (2053, 6)).astype(np.float32)
    x[::7, 5] = np.nan
    y = x[:, 0] % 3
    params = {"max_depth": 4, "subsample": 0.8, "seed": 74}
    types = ["q"] * x.shape[1]
    if kind == "multi":
        params.update(objective="multi:softprob", num_class=3)
    if kind == "parallel":
        params.update(num_parallel_tree=3)
    if kind == "dart":
        params.update(rate_drop=0.4, one_drop=True)
    if kind == "vector":
        y = np.column_stack((y, y + x[:, 1]))
        params.update(multi_strategy="multi_output_tree")
    if kind == "categorical":
        types[0] = "c"
    if kind == "linear":
        params = {"booster": "gblinear", "updater": "coord_descent"}
    data = xgb.DMatrix(x, label=y, feature_names=[f"x{i}" for i in range(6)], feature_types=types)
    m = xgb.train(params, data, 9)
    m.set_attr(best_iteration="7", best_score="0.25", note="λ")
    raw = m.save_raw()
    snapshot = pickle.loads(pickle.dumps(m))
    clone = m.copy()
    assert clone.save_raw() == snapshot.save_raw() == raw
    assert clone.save_config() == snapshot.save_config()
    np.testing.assert_array_equal(clone.predict(data), snapshot.predict(data))
    for model in (snapshot, clone):
        model.update(data, 9)
    assert clone.save_raw() == snapshot.save_raw()
    clone.set_attr(note="unrelated")
    assert m.save_raw() == raw
    if kind != "linear":
        for start, stop, stride in [(0, 9, 1), (3, 8, 1), (1, 9, 3), (4, 6, 23)]:
            sub = m[start:stop:stride]
            assert sub.num_boosted_rounds() == len(range(start, stop, stride))
            assert sub.attributes() == {"note": "λ"}
            assert sub.feature_types == types
            assert sub.feature_names == data.feature_names
            if stride == 1:
                expected = m.predict(data, iteration_range=(start, stop))
                np.testing.assert_array_equal(sub.predict(data), expected)
            expected = snapshot_slices(raw, start, stop, stride)
            np.testing.assert_array_equal(sub.predict(data), expected.predict(data))
            assert sub.save_raw() == expected.save_raw()


def snapshot_slices(raw, start, stop, stride):
    """Select rounds from the saved arrays, independent of native slicing."""
    m = xgb.Booster(model_file=raw)
    doc = json.loads(m.save_raw(raw_format="json"))
    learner = doc["learner"]
    learner["attributes"].pop("best_score")
    learner["attributes"].pop("best_iteration")
    model = learner["gradient_booster"]["model"]
    ptr = model["iteration_indptr"]
    keep = []
    new_ptr = [0]
    for r in range(start, stop, stride):
        keep.extend(range(ptr[r], ptr[r + 1]))
        new_ptr.append(len(keep))
    for key in ("trees", "tree_info", "weight_drop"):
        if key in model:
            model[key] = [model[key][i] for i in keep]
    for i, tree in enumerate(model["trees"]):
        tree["id"] = i
    model["iteration_indptr"] = new_ptr
    model["gbtree_model_param"]["num_trees"] = str(len(keep))
    return xgb.Booster(model_file=bytearray(json.dumps(doc).encode()))


@pytest.mark.parametrize("stats", [False, True])
@pytest.mark.parametrize("kind", ["scalar", "categorical", "vector"])
def test_tree_dump_values(kind, stats):
    _, model = make_model(kind)
    for text, dot, raw in zip(*[model.get_dump(with_stats=stats, dump_format=fmt)
                                 for fmt in ("text", "dot", "json")]):
        lines = iter(text.splitlines())

        def check(node, depth):
            key = node["nodeid"]
            row = next(lines)
            assert row.startswith("\t" * depth + f"{key}:")
            label = row.split(":", 1)[1]
            if "leaf" in node:
                values = node["leaf"]
                if isinstance(values, list):
                    expected = "[" + ", ".join(f"{v:.9g}" for v in values) + "]"
                else:
                    expected = f"{values:.9g}"
                expected = "leaf=" + expected
                assert label.split(",cover=")[0] == expected
            else:
                condition = node["split_condition"]
                if isinstance(condition, list):
                    expected = node["split"] + ":{" + ",".join(map(str, condition)) + "}"
                else:
                    expected = node["split"] + f"<{condition:.9g}"
                branch = f'[{expected}] yes={node["yes"]},no={node["no"]},missing={node["missing"]}'
                assert label.split(",gain=")[0] == branch
                if stats:
                    assert f',gain={node["gain"]:.9g},' in label
                for child in node["children"]:
                    check(child, depth + 1)
            if stats:
                assert row.endswith(f',cover={node["cover"]:.9g}')
                expected += f'\\ncover={node["cover"]:.9g}'
            assert f'    {key} [ label="{expected}" ]\n' in dot

        check(json.loads(raw), 0)
        assert next(lines, None) is None


@pytest.mark.parametrize("kind", ["scalar", "vector", "categorical"])
def test_feature_score_accumulation(kind):
    _, model = make_model(kind)
    model.feature_names = ["age", "体温", "season", "weight", "𝑥"]
    trees = json.loads(model.save_raw(raw_format="json"))["learner"]["gradient_booster"]["model"]["trees"]
    scores = {k: {} for k in ("weight", "gain", "cover", "total_gain", "total_cover")}
    for f, name in enumerate(model.feature_names):
        splits = [(t, i) for t in trees for i, col in enumerate(t["split_indices"])
                  if col == f and t["left_children"][i] >= 0]
        if not splits:
            continue
        scores["weight"][name] = float(len(splits))
        for key, field in [("gain", "loss_changes"), ("cover", "sum_hessian")]:
            total = sum(t[field][i] for t, i in splits)
            scores["total_" + key][name] = float(np.float32(total))
            scores[key][name] = float(np.float32(total / len(splits)))
    for which, expected in scores.items():
        values = model.get_score(importance_type=which)
        assert list(values.items()) == list(expected.items())
        assert all(type(value) is float for value in values.values())


@pytest.mark.parametrize("kind", ["scalar", "categorical", "vector"])
def test_tree_frame_nodes(kind):
    pd = pytest.importorskip("pandas")
    data, model = make_model(kind)
    model.feature_names = [f"列{c}" for c in range(data.num_col())]
    frame = model.trees_to_dataframe()
    assert frame.equals(frame.sort_values(["Tree", "Node", "Target"]).reset_index(drop=True))
    assert list(frame.dtypes.astype(str)) == ["Int64", "Int64", "Int64", "string", "string",
                                               "Float64", "string", "string", "string",
                                               "Float64", "Float64", "object"]
    doc = json.loads(model.save_raw(raw_format="json"))
    trees = doc["learner"]["gradient_booster"]["model"]["trees"]
    for row in frame.itertuples(index=False):
        tree = trees[row.Tree]
        i = row.Node
        assert row.ID == f"{row.Tree}-{i}"
        assert row.Cover == tree["sum_hessian"][i]
        left, right = tree["left_children"][i], tree["right_children"][i]
        if left < 0:
            assert row.Feature == "Leaf"
            assert pd.isna(row.No) and pd.isna(row.Yes) and pd.isna(row.Split)
            if kind == "vector":
                assert row.Gain == tree["leaf_weights"][2 * right + row.Target]
            else:
                assert row.Gain == tree["split_conditions"][i]
        else:
            assert row.Feature == model.feature_names[tree["split_indices"][i]]
            assert row.Gain == tree["loss_changes"][i]
            if kind == "vector":
                assert pd.isna(row.Target)
            assert row.Missing == f'{row.Tree}-{left if tree["default_left"][i] else right}'
            if tree["split_type"][i]:
                assert isinstance(row.Category, list) and pd.isna(row.Split)
                left, right = right, left
            else:
                assert row.Split == tree["split_conditions"][i]
            assert (row.Yes, row.No) == (f"{row.Tree}-{left}", f"{row.Tree}-{right}")


def test_dump_json_escapes_names_and_keeps_infinity():
    _, model = make_model("scalar")
    doc = json.loads(model.save_raw(raw_format="json"))
    first = doc["learner"]["gradient_booster"]["model"]["trees"][0]
    first["split_conditions"][0] = float("inf")
    doc["learner"]["feature_names"] = [f'λ "x"\\{i}' for i in range(model.num_features())]
    loaded = xgb.Booster(model_file=bytearray(json.dumps(doc).encode()))
    for stats in [False, True]:
        raw = loaded.get_dump(with_stats=stats, dump_format="json")[0]
        result = json.loads(raw)
        assert result["split_condition"] == float("inf")
        assert result["split"] == loaded.feature_names[first["split_indices"][0]]
        assert list(result) == sorted(result)
        assert raw.startswith('{\n  "children": [\n    {')
        assert ("gain" in result) == stats


@pytest.mark.parametrize("kind", ["scalar", "vector", "categorical"])
def test_feature_scores_follow_model_changes(kind):
    data, model = make_model(kind)
    original = model.save_raw()

    def check():
        fresh = xgb.Booster(model_file=model.save_raw())
        for which in ["gain", "total_cover", "weight", "cover", "total_gain"]:
            assert model.get_score(importance_type=which) == fresh.get_score(importance_type=which)

    check()
    model.update(data, 3)
    check()
    model.feature_names = [f"col-{i}" for i in range(data.num_col())]
    check()
    model.load_model(original)
    check()
    model.load_model(model[1:].save_raw())
    check()
    model.reset()
    check()


@pytest.mark.parametrize("kind", ["scalar", "vector", "categorical"])
def test_saved_configuration_matches_model_metadata(kind):
    data, model = make_model(kind)
    for iteration in [3, 4]:
        cfg = json.loads(model.save_config())["learner"]
        model_json = json.loads(model.save_raw(raw_format="json"))["learner"]
        assert cfg["learner_model_param"] == model_json["learner_model_param"]
        assert cfg["objective"] == model_json["objective"]
        assert int(cfg["gradient_booster"]["gbtree_model_param"]["num_trees"]) == iteration
        assert cfg["generic_param"]["rng_state"]
        assert model.copy().save_config() == model.save_config()
        model.update(data, iteration)


@pytest.mark.parametrize("threshold", [-0.0, 1.0, 1.125, 1e-40, 1.1754944e-38, -1e30, 3.4028235e38])
def test_dump_number_matches_json_model(threshold):
    import re

    _, model = make_model()
    doc = json.loads(model.save_raw(raw_format="json"))
    tree = doc["learner"]["gradient_booster"]["model"]["trees"][0]
    tree["split_conditions"][0] = threshold
    loaded = xgb.Booster(model_file=bytearray(json.dumps(doc).encode()))
    dump = loaded.get_dump(dump_format="json")[0]
    serialized = loaded.save_raw(raw_format="json").decode()
    number = re.search(r'"split_conditions":\s*\[([^,]+)', serialized).group(1)
    assert f'\n  "split_condition": {number},' in dump


@pytest.mark.parametrize("counted", [False, True])
def test_ubjson_array_encodings(counted):
    import struct

    data, source = make_model()
    raw = source.save_raw()
    trees = json.loads(source.save_raw(raw_format="json"))["learner"]["gradient_booster"]["model"]["trees"]
    # Replace length-marked arrays with typed or uncounted arrays. Leave
    # other members on each side to verify the enclosing object's cursor.
    alternate = raw[:]
    for tree in trees:
        for field in ("parents", "left_children", "right_children"):
            values = tree[field]
            key = b"L" + struct.pack(">q", len(field)) + field.encode()
            entries = b"".join(b"L" + struct.pack(">q", v) for v in values)
            old = key + b"[#L" + struct.pack(">q", len(values)) + entries
            assert old in alternate
            if counted:
                new = key + b"[$l#U" + bytes([len(values)]) + b"".join(struct.pack(">i", v) for v in values)
            else:
                new = key + b"[" + entries + b"]"
            alternate = alternate.replace(old, new, 1)
    loaded = xgb.Booster(model_file=alternate)
    assert loaded.attributes() == source.attributes()
    assert loaded.save_raw() == raw
    np.testing.assert_array_equal(loaded.predict(data), source.predict(data))


def test_ubjson_decode_errors_leave_existing_model_intact():
    data, model = make_model("vector")
    raw = model.save_raw()
    expected = model.predict(data)
    for broken in [raw[:2], raw[:len(raw) // 2], raw[:-1], raw + b"F", bytearray(b"[$d#U\x02d")]:
        with pytest.raises(xgb.core.XGBoostError):
            model.load_model(broken)
        assert model.save_raw() == raw
        np.testing.assert_array_equal(model.predict(data), expected)


def test_single_parameter_and_batch_configuration_match():
    direct, batched = xgb.Booster(), xgb.Booster()
    for key, value in [
        ("eta", np.float32(0.125)), ("seed", 321), ("n_jobs", 7),
        ("base_score", np.array([0.25], dtype=np.float32)),
        ("eval_metric", "ndcg@2"), ("ndcg_exp_gain", False),
        ("eval_metric", "rmse"), ("eval_metric", "rmse"),
    ]:
        direct.set_param(key, value)
        batched.set_param([(key, value), ("validate_parameters", True)])
        assert direct.save_config() == batched.save_config()
    # Neither key nor value can be truncated to a valid device by a C string.
    direct.set_param({"device\0suffix": "cpu"})
    with pytest.raises(xgb.core.XGBoostError, match="device"):
        direct.set_param({"device": "metal\0suffix"})


def _reference_ubj(value):
    """Pack the JSON model with the field types expected by the XGBoost reader."""
    def integer(number):
        return b"L" + struct.pack(">q", number)

    def string(text):
        encoded = text.encode("utf-8")
        return integer(len(encoded)) + encoded

    if isinstance(value, dict):
        pairs = (string(k) + _reference_ubj(v) for k, v in sorted(value.items()))
        return b"{" + b"".join(pairs) + b"}"
    if isinstance(value, list):
        return b"[#" + integer(len(value)) + b"".join(map(_reference_ubj, value))
    if isinstance(value, str):
        return b"S" + string(value)
    if value is None:
        return b"Z"
    if isinstance(value, bool):
        return b"T" if value else b"F"
    if isinstance(value, float):
        return b"d" + struct.pack(">f", value)
    return integer(value)


@pytest.mark.parametrize("kind", ["scalar", "categorical", "vector"])
def test_binary_tree_columns_match_json(kind):
    data, model = make_model(kind)
    model.set_attr(trees="trees[]", feature_types="café")
    for booster in (model, model[:1], model.copy()):
        raw = booster.save_raw(raw_format="ubj")
        expected = json.loads(booster.save_raw(raw_format="json"))
        assert raw == _reference_ubj(expected)
        restored = xgb.Booster(model_file=raw)
        np.testing.assert_array_equal(booster.predict(data), restored.predict(data))
        assert restored.save_raw(raw_format="ubj") == raw


def test_binary_checkpoints_after_each_round():
    data, _ = make_model("categorical")
    booster = xgb.Booster({"max_depth": 4, "seed": 11}, [data])
    for i in range(12):
        booster.update(data, i)
        raw = booster.save_raw(raw_format="ubj")
        assert raw == _reference_ubj(json.loads(booster.save_raw(raw_format="json")))
        restored = pickle.loads(pickle.dumps(booster))
        assert restored.save_raw(raw_format="ubj") == raw
        np.testing.assert_array_equal(restored.predict(data), booster.predict(data))


@pytest.mark.parametrize("kind", ["scalar", "categorical", "vector", "linear"])
def test_model_attribute_keys_and_deferred_arrays(kind):
    if kind == "linear":
        data = xgb.DMatrix(np.eye(6, dtype=np.float32), label=np.arange(6))
        model = xgb.train({"booster": "gblinear", "updater": "coord_descent"}, data, 2)
    else:
        data, model = make_model(kind)
    attrs = {'quoted "key"': "trees", "雪": "[weights]", "tab\tkey": "value",
             "back\\slash": "[]", "trees": "{}", "weights": "[]"}
    model.set_attr(**attrs)
    for fmt in ["json", "ubj"]:
        raw = model.save_raw(raw_format=fmt)
        restored = xgb.Booster(model_file=raw)
        assert restored.attributes() == model.attributes()
        assert restored.save_raw(raw_format=fmt) == raw
        np.testing.assert_array_equal(restored.predict(data), model.predict(data))
    assert model.save_raw() == _reference_ubj(json.loads(model.save_raw(raw_format="json")))


def test_long_linear_model_arrays():
    data = xgb.DMatrix(np.eye(4, dtype=np.float32), label=np.arange(4))
    model = xgb.train({"booster": "gblinear", "updater": "coord_descent"}, data, 1)
    state = json.loads(model.save_raw(raw_format="json"))
    weights = np.random.default_rng(211).standard_normal(8194, dtype=np.float32)
    weights[::83] = -0.0
    weights[1::167] = np.nextafter(np.float32(0), np.float32(1))
    weights[2::317] = np.finfo(np.float32).max
    state["learner"]["learner_model_param"]["num_feature"] = str(len(weights) - 1)
    state["learner"]["gradient_booster"]["model"]["weights"] = weights.tolist()
    model.load_model(bytearray(json.dumps(state).encode()))
    raw = model.save_raw(raw_format="json")
    decoded = json.loads(raw)
    actual = np.array(decoded["learner"]["gradient_booster"]["model"]["weights"], np.float32)
    assert actual.tobytes() == weights.tobytes()
    assert model.save_raw() == _reference_ubj(decoded)
    assert model.copy().save_raw(raw_format="json") == raw
    assert xgb.Booster(model_file=raw).save_raw(raw_format="json") == raw
