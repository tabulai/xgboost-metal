"""XGBoost: eXtreme Gradient Boosting library.

Contributors: https://github.com/dmlc/xgboost/blob/master/CONTRIBUTORS.md
"""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING

from . import (
    collective,
    interpret,
    tracker,  # noqa
)
from ._c_api import _py_version
from ._metal_array import MetalArray
from ._sparse import COOMatrix, CSCMatrix, CSRMatrix
from ._typing import HAS_NUMPY as _HAS_NUMPY
from .config import config_context, get_config, set_config
from .core import (
    Booster,
    DataIter,
    DMatrix,
    ExtMemQuantileDMatrix,
    QuantileDMatrix,
    build_info,
)
from .tracker import RabitTracker  # noqa
from .training import cv, train

if _TYPE_CHECKING:
    from .plotting import plot_importance, plot_tree, to_graphviz  # noqa: F401 - re-exported lazily at runtime
    from .sklearn import (  # noqa: F401 - re-exported lazily at runtime
        XGBClassifier,
        XGBModel,
        XGBRanker,
        XGBRegressor,
        XGBRFClassifier,
        XGBRFRegressor,
    )


# The plotting helpers and estimators depend on NumPy. Delay loading the
# wrappers until requested so using Booster doesn't import scikit-learn.
_OPTIONAL = (
    {
        "data": (),
        "objective": (),
        "plotting": ("plot_importance", "plot_tree", "to_graphviz"),
        "sklearn": (
            "XGBModel",
            "XGBClassifier",
            "XGBRegressor",
            "XGBRanker",
            "XGBRFClassifier",
            "XGBRFRegressor",
        ),
    }
    if _HAS_NUMPY
    else {}
)


def __getattr__(name: str):
    for module, exports in _OPTIONAL.items():
        if name == module or name in exports:
            impl = _import_module(f".{module}", __name__)
            globals().update({key: getattr(impl, key) for key in exports})
            return impl if name == module else getattr(impl, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()).union(_OPTIONAL, __all__))


__version__ = _py_version()

try:  # Some interpreters skip .pth files; see _xgboost_metal_dist.
    from _xgboost_metal_dist import install as _install_metadata_finder
except ImportError:  # pragma: no cover
    pass
else:
    _install_metadata_finder()
    del _install_metadata_finder


__all__ = [
    # core
    "DMatrix",
    "QuantileDMatrix",
    "ExtMemQuantileDMatrix",
    "MetalArray",
    "CSRMatrix",
    "CSCMatrix",
    "COOMatrix",
    "Booster",
    "DataIter",
    "train",
    "cv",
    # utilities
    "RabitTracker",
    "build_info",
    *_OPTIONAL.get("plotting", ()),
    "set_config",
    "get_config",
    "config_context",
    # sklearn
    *_OPTIONAL.get("sklearn", ()),
    # collective
    "collective",
    # interpretability
    "interpret",
]
