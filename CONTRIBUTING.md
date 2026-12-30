# Contributing

Build and test on an Apple silicon Mac with macOS 14 or later and the Xcode
Metal toolchain. Keep runtime changes, tests, and user documentation together
in a focused pull request.

## Development environment

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy pandas pyarrow scikit-learn pytest cmake ninja build
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
PYTHONPATH=python-package python -c 'import xgboost; print(xgboost.build_info())'
```

CMake writes the native library to `lib/`. The source Python adapter locates
that library when `PYTHONPATH=python-package` is set. The pytest configuration
adds the package path automatically.

## Compatibility tests

Tests compare results with a separate XGBoost CPU installation at commit
`7b151b52ba9429e66d43a96ad6a9c40c39ed1ed2`. Prepare it at the expected location.

```sh
git clone https://github.com/dmlc/xgboost.git ref/xgboost-3.6
git -C ref/xgboost-3.6 checkout 7b151b52ba9429e66d43a96ad6a9c40c39ed1ed2
git -C ref/xgboost-3.6 submodule update --init --recursive
cmake -S ref/xgboost-3.6 -B build-reference/3.6 -G Ninja \
  -DUSE_CUDA=OFF -DUSE_OPENMP=OFF -DUSE_THREADPOOL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-reference/3.6
python -m pytest -q
python tools/audit_api.py --reference-header ref/xgboost-3.6/include/xgboost/c_api.h
```

The test reference uses a single CPU thread for reproducible comparisons.
Use a separate build with parallelism enabled for performance measurements.
When cloning from a local XGBoost checkout, use its path in the clone command
and still build the native library at the pinned commit. The tests check both
the Python package and library paths to avoid mixing builds.

To check GPU resource bindings and memory accesses, run:

```sh
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 python -m pytest -q
```

Generated numeric constants can be checked without rewriting their files:

```sh
python tools/generate_cox_constants.py --check
python tools/generate_survival_constants.py --check
```

## Package checks

Build the wheel and source distribution into a fresh directory, then install
the wheel and NumPy into a separate environment for the smoke test.

```sh
release_dir=$(mktemp -d)
python -m build --outdir "$release_dir"
python3 -m venv .wheel-venv
.wheel-venv/bin/python -m pip install numpy "$release_dir"/*.whl
.wheel-venv/bin/python tools/smoke_wheel.py
```

The wheel smoke test exercises training, prediction, model exchange, and matrix
operations using the installed library. `tools/verify_package.py` checks the
package files and license notices; run it with `--help` for the required wheel,
installed-library, and optional source-distribution paths.

## Releases

1. Set the version in `pyproject.toml` and in the `project()` call in
   `CMakeLists.txt`. Update the release information in `README.md` and
   `docs/compatibility.md` before building because the wheel embeds the README.
2. Commit, build, and run the package checks above.
3. Draft a GitHub release at that commit with a tag like `v0.1.8`. Attach
   the tested wheel and source distribution from `$release_dir` before
   publishing the release.
4. Check the [Publish wheel to PyPI](https://github.com/tabulai/xgboost-metal/actions/workflows/publish.yml)
   run. For a stable release, it verifies the wheel's SHA-256, version and
   platform, then publishes that exact wheel to [PyPI](https://pypi.org/project/xgboost-metal/).
   The source archive stays on GitHub. Drafts and prereleases do not publish to PyPI.
5. In a fresh environment, run `python -m pip install xgboost-metal` and
   confirm the release version with `python -m pip show xgboost-metal`.

The PyPI project's [Trusted Publisher](https://pypi.org/manage/project/xgboost-metal/settings/publishing/)
uses repository `tabulai/xgboost-metal`, workflow `publish.yml` and GitHub
environment `pypi`. Only `v*` tags can deploy to that environment.

Use **Run workflow** with an existing release tag to check its wheel without
publishing. If the asset was missing when the release went live, attach it
and rerun the failed release workflow to publish.

## Pull requests

Describe the behavior change and the relevant checks. Add regression coverage
for functional changes and document any API or compatibility impact. Preserve
third-party notices when modifying adapted code. Use the
[benchmark guide](docs/benchmarking.md) for performance changes, and include both
timings and model quality.
