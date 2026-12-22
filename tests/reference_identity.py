"""Validate the source and library used for CPU compatibility tests."""
from pathlib import Path
import subprocess

PINNED_COMMIT = "7b151b52ba9429e66d43a96ad6a9c40c39ed1ed2"


def reference_path(root):
    return (root / "ref" / "xgboost-3.6").resolve()


def check_reference(root, xgb):
    reference = reference_path(root)
    assert Path(xgb.__file__).resolve().is_relative_to(reference), xgb.__file__
    commit = subprocess.check_output(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], text=True
    ).strip()
    assert commit == PINNED_COMMIT, f"Expected CPU reference {PINNED_COMMIT}, got {commit}"
    library = Path(xgb.build_info()["libxgboost"]).resolve()
    assert library.is_relative_to(reference), f"CPU reference library is outside {reference}: {library}"
    assert xgb.__version__ == "3.6.0-dev", xgb.__version__
