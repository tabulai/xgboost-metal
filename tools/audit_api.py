"""Verify that the Metal library exports every declared XGBoost C ABI symbol."""
from pathlib import Path
import argparse
import ctypes
import json
import re


def declared_symbols(path):
    return set(re.findall(r"XGB_DLL\s+[^;]*?\b(XG\w+)\s*\(", path.read_text()))


root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--library", type=Path, default=root / "lib/libxgboost.dylib")
parser.add_argument("--reference-header", type=Path, help="Also check the upstream xgboost/c_api.h")
args = parser.parse_args()
symbols = declared_symbols(root / "include/xgboost/c_api.h")
extensions = declared_symbols(root / "include/metalgb/c_api.h") - symbols
library = ctypes.CDLL(str(args.library))
missing = sorted(symbol for symbol in symbols if not hasattr(library, symbol))
extension_missing = sorted(symbol for symbol in extensions if not hasattr(library, symbol))
python_symbols = set()
for path in (root / "python-package/xgboost").rglob("*.py"):
    python_symbols.update(re.findall(r"_LIB\.(XG\w+)", path.read_text()))
python_missing = sorted(symbol for symbol in python_symbols if not hasattr(library, symbol))
report = {
    "declared": len(symbols), "exported": len(symbols) - len(missing),
    "extension_declared": len(extensions), "extension_missing": extension_missing,
    "missing": missing, "python_referenced": len(python_symbols), "python_missing": python_missing,
    "note": "Symbol presence alone does not verify behavior. Advanced operations can return unsupported errors.",
}
undeclared = []
if args.reference_header:
    reference = declared_symbols(args.reference_header)
    if not reference:
        parser.error("No XGBoost declarations found in the reference header.")
    undeclared = sorted(reference - symbols)
    report.update(upstream_declared=len(reference), upstream_missing_from_header=undeclared)
print(json.dumps(report, indent=2))
raise SystemExit(bool(missing or extension_missing or python_missing or undeclared))
