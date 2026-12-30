# Installation

xgboost-metal requires an Apple silicon Mac, macOS 14 or later, and
Python 3.10 or later. The [PyPI wheel](https://pypi.org/project/xgboost-metal/)
includes the compiled Metal kernels, so you can install it without Xcode.

## Install from PyPI

Create a dedicated virtual environment because xgboost-metal and upstream
XGBoost both provide the `xgboost` module.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install xgboost-metal
```

If you already have xgboost-metal installed, activate its environment and
upgrade to the latest compatible release.

```sh
python -m pip install --upgrade xgboost-metal
```

## Optional dependencies

The core package has no required Python dependencies. For scikit-learn
estimators and pandas DataFrames, install the `sklearn` extra.

```sh
python -m pip install "xgboost-metal[sklearn]"
```

For Arrow support as well, run `python -m pip install "xgboost-metal[all]"`.

## Check the installation

```sh
python -m pip show xgboost-metal | grep '^Version:'
python -c 'import xgboost as xgb; print(xgb.__version__); print(xgb.build_info())'
```

`pip show` reports the installed `xgboost-metal` release. Import it in Python
as `xgboost`. The module's `__version__` reports the upstream XGBoost API
version. Check that `USE_METAL` is `True` and that the build information
lists your Metal device and the path to the loaded native library.

## Install a GitHub release wheel

To install a specific wheel, download the `.whl` file from
[GitHub Releases](https://github.com/tabulai/xgboost-metal/releases).
In your activated environment, replace the example path with the path to
the downloaded file.

```sh
python -m pip install /path/to/xgboost_metal-VERSION-py3-none-macosx_14_0_arm64.whl
```

## Install from source

Source builds require Xcode with the Metal compiler, a C++20 compiler and
CMake 3.24 or later. With your virtual environment activated, run the following
commands.

```sh
git clone https://github.com/tabulai/xgboost-metal.git
cd xgboost-metal
python -m pip install .
```

For the optional scikit-learn dependencies, use `python -m pip install ".[sklearn]"`.

## Build a wheel

Run these commands from the repository root with the environment activated.

```sh
python -m pip install build
python -m build
```

This produces a source distribution and a wheel under `dist/`. In a separate
deployment environment, run `python -m pip install /path/to/your.whl` with
the full path to the built wheel. The wheel includes the native library and
compiled Metal kernels. The deployment Mac needs Apple silicon and macOS 14
or later and can run the wheel without Xcode.

## Troubleshooting

If Xcode reports a missing Metal toolchain, install the component and retry:

```sh
xcodebuild -downloadComponent MetalToolchain
```

If Python loads an unexpected backend, check `xgboost.__file__` and
`xgboost.build_info()`. Recreate the environment if another XGBoost distribution
was installed into it. For a development build, follow
[Contributing](../CONTRIBUTING.md) so the source adapter can find the local library.

Device errors for `cpu` or `cuda` are expected: this package supports Metal.
See [compatibility](compatibility.md) before migrating an existing application.
