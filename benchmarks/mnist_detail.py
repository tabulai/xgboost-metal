"""MNIST native-matrix, sparse and tuned-classifier benchmarks for one backend.

Complements mnist_classification.py (default XGBClassifier) with the remaining
M4 Max detail rows of the README:

- dmatrix: float32 DMatrix construction, xgb.train and Booster.predict;
- csr: SciPy CSR input, where zero pixels are absent, with xgb.train and predict;
- tuned: XGBClassifier with 300 rounds, depth 5, learning rate 0.1,
  subsample 0.66, colsample_bytree 0.53, L1 0.68, L2 7.28 and
  min_child_weight 2 (rounded from an Optuna trial).

Booster.predict is timed on a freshly constructed test DMatrix per call
(construction excluded), so repeated calls do not reuse cached predictions.

Run each case in a fresh process per trial and alternate backends.
"""

import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse
import xgboost as xgb

parser = argparse.ArgumentParser()
parser.add_argument('--input-dir', type=Path, required=True)
parser.add_argument('--case', choices=['dmatrix', 'csr', 'tuned'], required=True)
parser.add_argument('--threads', type=int, default=16)
parser.add_argument('--backend', choices=['metal', 'cpu'], required=True)
parser.add_argument('--trial', type=int, required=True)
parser.add_argument('--calls', type=int, default=10, help='Warmed timing calls for construction and prediction')
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()

build_info = xgb.build_info()
if bool(build_info.get('USE_METAL', False)) != (args.backend == 'metal'):
    parser.error('the installed XGBoost package does not match --backend')

paths = [args.input_dir / 'train.csv.gz', args.input_dir / 'test.csv.gz']
frames = [pd.read_csv(p, dtype=np.uint8) for p in paths]
assert frames[0].columns[0] == 'label'
dtype = np.float64 if args.case == 'tuned' else np.float32
x_train = frames[0].iloc[:, 1:].to_numpy(dtype=dtype) / dtype(255)
y_train = frames[0].iloc[:, 0].to_numpy(dtype=np.int32)
x_test = frames[1].iloc[:, 1:].to_numpy(dtype=dtype) / dtype(255)
y_test = frames[1].iloc[:, 0].to_numpy(dtype=np.int32)
assert x_train.shape == (60000, 784) and x_test.shape == (10000, 784)
device = 'metal' if args.backend == 'metal' else 'cpu'


def timed(function, calls):
    values = []
    for _ in range(calls):
        start = time.perf_counter()
        result = function()
        values.append(time.perf_counter() - start)
    return result, values


times = {}
if args.case in ('dmatrix', 'csr'):
    train_input, test_input = x_train, x_test
    if args.case == 'csr':
        train_input, test_input = scipy.sparse.csr_matrix(x_train), scipy.sparse.csr_matrix(x_test)
    params = dict(objective='multi:softprob', num_class=10, max_depth=6, eta=0.3,
                  tree_method='hist', seed=42, nthread=args.threads, device=device)
    xgb.DMatrix(train_input, label=y_train)
    dtrain, times['dmatrix_train'] = timed(lambda: xgb.DMatrix(train_input, label=y_train), args.calls)
    start = time.perf_counter()
    booster = xgb.train(params, dtrain, num_boost_round=100)
    times['train'] = [time.perf_counter() - start]
    booster.predict(xgb.DMatrix(test_input))
    queries = [xgb.DMatrix(test_input) for _ in range(args.calls)]
    calls = iter(queries)
    probabilities, times['predict'] = timed(lambda: booster.predict(next(calls)), args.calls)
    extra = dict(nonzero_fraction=float(train_input.nnz / np.prod(x_train.shape))) if args.case == 'csr' else {}
else:
    params = dict(n_estimators=300, max_depth=5, learning_rate=0.1, subsample=0.66, colsample_bytree=0.53,
                  reg_lambda=7.28, reg_alpha=0.68, min_child_weight=2,
                  tree_method='hist', n_jobs=args.threads, random_state=42, device=device)
    model = xgb.XGBClassifier(**params)
    start = time.perf_counter()
    model.fit(x_train, y_train)
    times['train'] = [time.perf_counter() - start]
    model.predict_proba(x_test)
    probabilities, times['predict_proba'] = timed(lambda: model.predict_proba(x_test), args.calls)
    extra = {}

probabilities = np.asarray(probabilities)
assert probabilities.shape == (10000, 10)
predictions = np.argmax(probabilities, axis=1)
args.output.mkdir(parents=True, exist_ok=True)
stem = f'{args.backend}-{args.case}-{args.trial}'
np.save(args.output / (stem + '-predictions.npy'), predictions)
result = dict(backend=args.backend, case=args.case, trial=args.trial, python=platform.python_version(),
              xgboost=xgb.__version__, numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
              build_info=build_info, params=params, input_dtype=np.dtype(dtype).name,
              source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              seconds=times, medians={key: statistics.median(value) for key, value in times.items()},
              accuracy=float(np.mean(predictions == y_test)),
              log_loss=float(-np.log(np.clip(probabilities[np.arange(len(y_test)), y_test], 1e-15, 1)).mean()),
              **extra)
(args.output / (stem + '.json')).write_text(json.dumps(result, indent=2, default=str) + '\n')
print(json.dumps({key: result[key] for key in ('backend', 'case', 'trial', 'medians', 'accuracy', 'log_loss')}),
      flush=True)
