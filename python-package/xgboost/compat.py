# pylint: disable=unused-import
"""For compatibility and optional dependencies."""

from __future__ import annotations

import ctypes
import functools
import importlib.util
import logging
import types
from typing import TYPE_CHECKING, Any, Sequence, TypeGuard, cast

from ._metal_array import MetalArray
from ._sparse import is_any_host_sparse, sparse_vstack
from ._typing import _T, HAS_NUMPY, DataType

if HAS_NUMPY:
    import numpy as np
else:
    np = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow as pa
    from sklearn.model_selection import StratifiedKFold as XGBStratifiedKFold  # noqa: F401 - re-exported lazily at runtime

    from ._sklearn_compat import (  # noqa: F401 - re-exported lazily at runtime
        SKLEARN_INSTALLED,
        XGBClassifierBase,
        XGBModelBase,
        XGBRegressorBase,
        _sklearn_Tags,
        _sklearn_version,
    )


def py_str(x: bytes | None) -> str:
    """convert c string back to python string"""
    assert x is not None  # ctypes might return None
    return x.decode("utf-8")


def lazy_isinstance(instance: Any, module: str, name: str) -> bool:
    """Use string representation to identify a type."""

    # Notice, we use .__class__ as opposed to type() in order
    # to support object proxies such as weakref.proxy
    cls = instance.__class__
    is_same_module = cls.__module__ == module
    has_same_name = cls.__name__ == name
    return is_same_module and has_same_name


# Keep the public compatibility aliases available without importing scikit-learn
# (and its dependencies) on the core train/predict path.
_SKLEARN_NAMES = (
    "SKLEARN_INSTALLED",
    "XGBClassifierBase",
    "XGBModelBase",
    "XGBRegressorBase",
    "XGBStratifiedKFold",
    "_sklearn_Tags",
    "_sklearn_version",
)


def __getattr__(name: str) -> Any:
    if name not in _SKLEARN_NAMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name == "XGBStratifiedKFold":
        try:
            from sklearn.model_selection import StratifiedKFold as value
        except ImportError:
            value = None
    else:
        from . import _sklearn_compat

        value = getattr(_sklearn_compat, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()).union(_SKLEARN_NAMES))


_logger = logging.getLogger(__name__)


@functools.cache
def is_cudf_available() -> bool:
    """Check cuDF package available or not"""
    if importlib.util.find_spec("cudf") is None:
        return False
    try:
        import cudf

        return True
    except ImportError:
        _logger.exception("Importing cuDF failed, use DMatrix instead of QDM")
        return False


@functools.cache
def import_cudf() -> types.ModuleType:
    """Import cuDF with memory cache."""
    if not is_cudf_available():
        raise ImportError("`cudf` is required for handling CUDA dataframes.")

    import cudf

    return cudf


@functools.cache
def is_cupy_available() -> bool:
    """Check cupy package available or not"""
    if importlib.util.find_spec("cupy") is None:
        return False
    try:
        import cupy

        return True
    except ImportError:
        return False


@functools.cache
def import_cupy() -> types.ModuleType:
    """Import cupy."""
    if not is_cupy_available():
        raise ImportError("`cupy` is required for handling CUDA buffer.")

    import cupy

    return cupy


@functools.cache
def is_pyarrow_available() -> bool:
    """Check pyarrow package available or not"""
    if importlib.util.find_spec("pyarrow") is None:
        return False
    return True


@functools.cache
def import_pyarrow() -> types.ModuleType:
    """Import pyarrow with memory cache."""
    import pyarrow as pa

    return pa


@functools.cache
def import_pandas() -> types.ModuleType:
    """Import pandas with memory cache."""
    import pandas as pd

    return pd


@functools.cache
def import_polars() -> types.ModuleType:
    """Import polars with memory cache."""
    import polars as pl

    return pl


@functools.cache
def is_pandas_available() -> bool:
    """Check the pandas package is available or not."""
    if importlib.util.find_spec("pandas") is None:
        return False
    return True


def _is_polars_lazyframe(data: DataType) -> bool:
    return lazy_isinstance(data, "polars.lazyframe.frame", "LazyFrame")


def _is_polars_series(data: DataType) -> bool:
    return lazy_isinstance(data, "polars.series.series", "Series")


def _is_polars(data: DataType) -> bool:
    lf = _is_polars_lazyframe(data)
    df = lazy_isinstance(data, "polars.dataframe.frame", "DataFrame")
    return lf or df


def _is_arrow(data: DataType) -> TypeGuard["pa.Table"]:
    return lazy_isinstance(data, "pyarrow.lib", "Table")


def _is_cudf_df(data: DataType) -> bool:
    return lazy_isinstance(data, "cudf.core.dataframe", "DataFrame")


def _is_cudf_ser(data: DataType) -> bool:
    return lazy_isinstance(data, "cudf.core.series", "Series")


def _is_cudf_pandas(data: DataType) -> bool:
    """Must go before both pandas and cudf checks."""
    return (_is_pandas_df(data) or _is_pandas_series(data)) and lazy_isinstance(
        type(data), "cudf.pandas.fast_slow_proxy", "_FastSlowProxyMeta"
    )


def _is_pandas_df(data: DataType) -> TypeGuard["pd.DataFrame"]:
    return lazy_isinstance(data, "pandas.core.frame", "DataFrame") or lazy_isinstance(
        data, "pandas", "DataFrame"
    )


def _is_pandas_series(data: DataType) -> TypeGuard["pd.Series"]:
    return lazy_isinstance(data, "pandas.core.series", "Series") or lazy_isinstance(
        data, "pandas", "Series"
    )


def _is_modin_df(data: DataType) -> bool:
    return lazy_isinstance(data, "modin.pandas.dataframe", "DataFrame")


def _is_modin_series(data: DataType) -> bool:
    return lazy_isinstance(data, "modin.pandas.series", "Series")


def is_dataframe(data: DataType) -> bool:
    """Whether the input is a dataframe. Currently supported dataframes:

    - pandas
    - cudf
    - cudf.pandas
    - polars
    - pyarrow
    - modin


    """
    return any(
        p(data)
        for p in (
            _is_polars,
            _is_polars_series,
            _is_arrow,
            _is_cudf_df,
            _is_cudf_ser,
            _is_cudf_pandas,
            _is_pandas_df,
            _is_pandas_series,
            _is_modin_df,
            _is_modin_series,
        )
    )


def _is_cupy_alike(data: DataType) -> bool:
    return hasattr(data, "__cuda_array_interface__")


def concat(value: Sequence[_T]) -> _T:  # pylint: disable=too-many-return-statements
    """Concatenate row-wise."""
    if HAS_NUMPY and np is not None and isinstance(value[0], np.ndarray):
        value_arr = cast(Sequence[np.ndarray], value)
        return cast(_T, np.concatenate(value_arr, axis=0))
    if isinstance(value[0], MetalArray):
        blocks = [cast(MetalArray, v).contiguous() for v in value]
        first = blocks[0]
        trailing = first.shape[1:]
        total_rows = 0
        for blk in blocks:
            if blk.shape[1:] != trailing or blk.dtype != first.dtype:
                raise ValueError("Incompatible MetalArray shapes or dtypes in concat.")
            total_rows += blk.shape[0]
        out = MetalArray.empty((total_rows, *trailing), dtype=first.dtype)
        offset_bytes = 0
        for blk in blocks:
            if blk.nbytes > 0:
                ctypes.memmove(out.data_ptr + offset_bytes, blk.data_ptr, blk.nbytes)
                offset_bytes += blk.nbytes
        return cast(_T, out)
    if is_any_host_sparse(value[0]):
        return cast(_T, sparse_vstack(value))
    if _is_pandas_df(value[0]) or _is_pandas_series(value[0]):
        import pandas as pd
        from pandas import concat as pd_concat

        value_pd = cast(Sequence[pd.DataFrame | pd.Series], value)
        return cast(_T, pd_concat(value_pd, axis=0))
    if lazy_isinstance(value[0], "cudf.core.dataframe", "DataFrame") or lazy_isinstance(
        value[0], "cudf.core.series", "Series"
    ):
        cudf = import_cudf()

        return cudf.concat(value, axis=0)
    if _is_cupy_alike(value[0]):
        import cupy

        # pylint: disable=c-extension-no-member,no-member
        d = cupy.cuda.runtime.getDevice()
        for v in value:
            arr = cast(cupy.ndarray, v)
            d_v = arr.device.id
            assert d_v == d, "Concatenating arrays on different devices."
        return cupy.concatenate(value, axis=0)
    raise TypeError(f"Unknown type: {type(value[0])}")
