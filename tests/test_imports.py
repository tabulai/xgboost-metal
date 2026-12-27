"""Check first use in an interpreter with no prior xgboost imports."""

import subprocess
import sys
import textwrap
from pathlib import Path

import xgboost as xgb


def run_isolated(source):
    package = Path(xgb.__file__).resolve().parent.parent
    program = "import sys\nsys.path.insert(0, sys.argv[1])\n" + textwrap.dedent(source)
    result = subprocess.run(
        [sys.executable, "-I", "-c", program, str(package)],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_core_does_not_eagerly_import_estimators():
    run_isolated("""
        import pickle
        import numpy as np

        before = set(sys.modules)
        import xgboost as xgb
        assert set(xgb.__all__) <= set(dir(xgb))
        assert "XGBClassifier" in dir(xgb)
        assert "SKLEARN_INSTALLED" in dir(xgb.compat)
        assert "plot_tree" in dir(xgb)

        data = np.arange(256, dtype=np.float32).reshape(64, 4)
        labels = data[:, 0] > 67
        train = xgb.DMatrix(data, label=labels)
        model = xgb.train({"objective": "binary:logistic"}, train, 3)
        assert model.predict(train).shape == (64,)
        for name in ("sklearn", "xgboost.sklearn", "xgboost.plotting"):
            assert name not in set(sys.modules) - before

        from xgboost import XGBClassifier, plot_tree
        from sklearn.base import BaseEstimator, clone
        from sklearn.model_selection import StratifiedKFold
        assert xgb.compat.XGBModelBase is BaseEstimator
        assert xgb.compat.XGBStratifiedKFold is StratifiedKFold
        assert xgb.compat.SKLEARN_INSTALLED
        assert XGBClassifier is xgb.XGBClassifier is xgb.sklearn.XGBClassifier
        assert plot_tree is xgb.plotting.plot_tree
        clf = clone(XGBClassifier(n_estimators=3)).fit(data, labels)
        restored = pickle.loads(pickle.dumps(clf))
        np.testing.assert_array_equal(restored.predict(data), clf.predict(data))
    """)


def test_optional_imports_without_sklearn():
    run_isolated("""
        sys.modules["sklearn"] = None
        import xgboost as xgb
        from xgboost import *
        assert not xgb.compat.SKLEARN_INSTALLED
        assert xgb.compat.XGBStratifiedKFold is None
        assert XGBRegressor is xgb.XGBRegressor
        try:
            XGBRegressor()
        except ImportError as exc:
            assert "sklearn" in str(exc)
        else:
            raise AssertionError("Expected an error without scikit-learn")
    """)


def test_core_exports_without_numpy():
    run_isolated("""
        sys.modules["numpy"] = None
        import xgboost as xgb
        from xgboost import *
        assert Booster is xgb.Booster
        assert MetalArray is xgb.MetalArray
        assert not hasattr(xgb, "XGBModel")
        assert not hasattr(xgb, "plot_importance")
        assert "sklearn" not in sys.modules
    """)
