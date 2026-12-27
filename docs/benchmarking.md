# Benchmarking

The repository includes command-line benchmarks for training, prediction,
ingestion, and GPU memory bandwidth. Run them on the deployment hardware with
the same input data and model parameters used by the application.

## Training and prediction

After a [development build](../CONTRIBUTING.md), run from the repository root:

```sh
PYTHONPATH=python-package python benchmarks/run.py \
  --rows 100000 --features 32 --rounds 100 --repeats 5 \
  --output benchmark-results/training.json

PYTHONPATH=python-package python benchmarks/matrix_prediction.py \
  --rows 100000 --query-rows 100000 --features 32 --rounds 100 \
  --output benchmark-results/prediction.json
```

The training report records matrix construction, training, and prediction times
alongside the model quality metric. The matrix prediction benchmark distinguishes
matrix construction, uncached prediction, and cached prediction. Use `--help`
on each script for available dataset, objective, and model settings.

Additional scripts cover input ingestion, prediction, refresh
and pruning, and ranking caches. Raw reports belong in `benchmark-results/`,
which is excluded from source control.

## Reproducible comparisons

Use identical train/test splits, feature types, preprocessing, missing-value
rules, weights, bin counts, tree depth, boosting rounds, and seeds. Compare model
quality alongside time; a faster run with different quality is a different
tradeoff.

Report preparation time, training time, and prediction time separately, together
with end-to-end time. Include batch size and whether prediction reuses a cached
matrix or model result. Run warmups before timing, use repeated measurements,
and report the median and range.

For a multicore CPU baseline, use a Release build with parallelism enabled.
For the pinned XGBoost 3.6 snapshot on macOS, configure a separate CPU build
with `-DUSE_THREADPOOL=ON -DUSE_OPENMP=OFF`. Keep the single-threaded reference
used by the compatibility tests separate. Report the available cores,
hardware threads, and effective thread setting. Include
the default all-thread configuration as the primary baseline. If thread tuning
is performed, publish it as an additional result with its selection procedure.

Record the dataset version or hash, source revision, package version, build
configuration, hardware, operating system, and power mode. Run timing without
Metal API or shader validation enabled and avoid competing workloads.

Use ordinary `xgb.train` calls for application training comparisons, including
their final reset/copy. Time matrix construction separately. Keep profile reads
outside the timed call; direct `Booster.update` loops and periodic profiling are
useful diagnostics, but have different timing boundaries and submission cadence.
Alternate backend order across independent processes and retain every repeat,
including slow runs. A short warmup compiles pipelines; it does not guarantee a
fixed GPU frequency.

### Comparing two Metal builds

Build both checkouts in Release mode with an in-tree `lib/libxgboost.dylib`.
The following command compares all 35 synthetic workloads. Pass a new
output directory on every run.

```sh
python3 benchmarks/paired_metal.py \
  --baseline ../xgboost-metal-before --candidate . \
  --output benchmark-results/paired --cycles 4 --repeats 3 --rounds 100
```

Use `--cases dense-d10 multi sparse` to select a subset. Use
`--images /path/to/datasets` to add MNIST and Fashion-MNIST. The script
reads `{mnist,fashion-mnist}/{X-train,y-train,X-test,y-test}.npy` from
that directory. Supply flattened 784-column images and one-dimensional
labels for the standard 60,000 training and 10,000 test examples. No data
is downloaded.

For tabular inputs, pass `--cases frame-f32 frame-f64 frame-wide frame-mixed
frame-nullable frame-integer frame-category frame-arrow`. These optional cases require pandas, plus PyArrow
for the last case. The source frames contain 65,536 rows and 32 columns,
except for the wide frame with 4,096 rows and 256 columns. Frame creation is
outside the timers. The benchmark records the source arrays, package versions
and hashes of the query matrix values and indices. It checks the feature
names and types across both builds.

The integer frame mixes nullable Int32 and boolean columns. The
categorical frame uses 17 string labels in every fourth column and
reverses the dictionaries for the query. Its `recode` timing covers
building a second query matrix with the training dictionaries supplied
explicitly. The script compares its predictions with those from the
original query.

To measure workloads near the tree driver's scratch limits, pass
`--cases dense-160-d9 dense-88-d10 missing-88-d10 dense-48-d12 missing-48-d12 sparse-1600`.
The first five cases use 65,536 training rows, the feature count and
depth in the name, and 15% missing entries for the two missing-value
cases. The last uses a 200,000 × 1,600 CSR matrix with 0.2% stored entries
and depth six. Results depend on the device's recommended working set and
the selected histogram layout.

To include other deep trees, add `sparse-32-d12 sample-d12 gradient-sample-d11
multi-d11 forest-d11` to the list. These cover a 200,000 × 32 CSR matrix
with 10% stored entries, uniform and gradient-based row sampling, five
classes and three parallel trees per round with 60% column sampling.
The `sparse-long` and `sparse-long-d8` cases use a 200,000 × 256 CSR
matrix at 10% density, with about 26 entries per row. They test the
partition index at depths six and eight.

Each cycle runs a fresh process per build and reverses the order on the
next cycle. Each process warms up for up to 20 rounds before timing.
The report times `import xgboost` separately in each process, with NumPy
and the top-level SciPy package already imported. It includes the
one-minute system load average before warmup and
after measurement, plus the peak resident size of each macOS worker in
bytes. This peak includes Python, input generation and verification. Use
these figures for context when a pair varies widely. All samples count
toward the reported medians.

Synthetic timings separate training matrix preparation, `xgb.train`,
query matrix construction and the first prediction. The end-to-end
interval includes all four. The cached time is the median of five
additional calls on the same matrix. Image workloads use
`XGBClassifier.fit` and `predict_proba` on arrays, so each timing includes
input handling and repeated calls use the array again.

After prediction, each trial also measures `Booster.save_raw` and
`Booster(model_file=...)` on in-memory UBJ and JSON buffers. These times
include the Python buffer copies. The script checks the predictions of both
reloaded models against the first prediction.

The `dense-d6`, `dense-d10`, `multi`, `vector`, `categorical`, `dart` and
`linear` cases time `save_config()`, model copies and feature scores (gain
for trees, weight for linear models). The six tree cases also time slicing
out the first half of the rounds and producing text and JSON dumps with
statistics. The optional frame cases time `trees_to_dataframe()`. Hashing
and checking the results happen outside each timer.

The `slice_rows` timer measures `DMatrix.slice` on a shuffled 80% training
fold for `dense-d6`, `large-d8`, `weighted`, `vector`, `sparse` and
`sparse-wide`. The `get_data` timer measures export of the selected rows
as a CSR matrix. The first export in a process can include importing
`scipy.sparse`. Each process reports whether this module was already
loaded. To inspect first-use latency, take the first sample from each
cycle. The `get_data_repeat` timer repeats the export on the same matrix.
Index generation and checks of the values, labels and weights are outside
these timers. The `slice` timer measures model slicing.

Synthetic tree models also run `inplace_predict` on the query array after
the forest has been uploaded. The `dense-d6`, `large-d8` and `missing-d10`
cases additionally time refresh, pruning and the two together, each
starting from the same UBJ buffer. These timings include loading the model
and updating all rounds with `max_depth=4`. The script compares the updated
models and their predictions across builds.

The `dense-d6`, `dense-d10`, `missing-d8`, `binary`, `multi`, `sparse`,
`categorical` and `dart` cases also time leaf indices, approximate
contributions and exact TreeSHAP contributions on the first 8,192 query
rows. Each mode runs once to prepare the GPU pipeline and any tables,
then once more for timing. The script compares shape, dtype and bytes
between both calls and across builds.

The same cases time pairwise feature interactions on up to 257 rows,
limited to 1,048,576 matrix entries per output group. GPU threads can
accumulate the same entry in different orders. The first call supplies
a common reference in `<case>-interactions.npy`. Both calls in every trial
must match its shape and dtype. Each value must differ by at most
`2e-5 + 2e-5 * abs(reference)`. The process record includes the largest
error divided by this bound. Reference I/O and checks are outside the timer.

`manifest.json` identifies both builds, source files, scripts and host.
Per-process files retain every measurement, input hash and GPU profile.
`summary.json` reports samples grouped by cycle, medians, ranges,
baseline-to-candidate time ratios and paired ratios for each cycle.
The overall statistics give each workload
one vote. Only workloads that time a step enter that step's summary.
The script checks UBJ and JSON model bytes, prediction shape, dtype and
bytes, evaluation histories and quality metrics across all trials. It stops
on a mismatch or a build change. Profiling, repeated and in-place predictions,
model I/O, tree updates and quality checks happen outside the end-to-end interval.

Run `python3 benchmarks/verify_paired_results.py` to recompute the summaries
in `benchmarks/results/*/paired-*.json` and the medians in each accompanying
`startup.json`. The startup check compares library hashes with the
adjacent `paired-100.json`. Pass one or more archive paths to check a
subset. This only needs Python's standard library. The check uses
the saved samples to reconstruct each median and speedup, then compares
the results with the published aggregates. It also checks that the timed
steps add up to the end-to-end interval for each individual fit.
Repeating the model and prediction comparisons requires both builds
and the same input data.

Divide the baseline time by the candidate time to get the speedup. For
example, 1.5× means the same work takes one third less time. To measure
the benefit for an application, time its full sequence of calls. Adding
separate medians can give a different answer from the median elapsed
time of that sequence.

### Measuring startup

For a cold start, open a fresh Python process per run. Time the import
and the first useful result together as well as separately. Using the
core API can avoid loading optional packages, while using the estimator
API loads scikit-learn when you first request the class. The following
example includes NumPy import and data generation in the total.

```python
from time import perf_counter

start = perf_counter()
import xgboost as xgb
imported = perf_counter()
import numpy as np

X = np.arange(4096 * 9, dtype=np.float32).reshape(-1, 9) % 1001
y = (X[:, 2] > 431).astype(np.float32)
data = xgb.DMatrix(X, label=y)
params = {"objective": "binary:logistic", "max_depth": 4, "seed": 3}
prediction = xgb.train(params, data, 12).predict(data)
done = perf_counter()
print("Import (ms)", 1000 * (imported - start))
print("Through first prediction (ms)", 1000 * (done - start))
```

To measure estimator startup, replace the three lines starting at
`data =` with `clf = xgb.XGBClassifier(n_estimators=12, max_depth=4,
random_state=3).fit(X, y)` and `prediction = clf.predict(X)`.

### Three-machine regression and thread sweeps

The [controlled comparison runner](../benchmarks/controlled_comparison.py)
recreates the three synthetic regression workloads in the README, plus the
CPU thread and Metal split-thread/histogram grouping sweeps. The original
November 12, 2026 per-fit receipts and machine manifests are in
[`benchmarks/results/2026-11-12/`](../benchmarks/results/2026-11-12/). They
retain all timings, parameters, hashes, and GPU profiles used for those tables;
generated prediction arrays, machine-specific paths, and process logs are not
included. The portable runner was written after those measurements and follows
the same workloads and timing boundaries, but its process ordering and receipt
format are not an exact replay of the original scripts.

Audit the committed receipts and recompute the comparison table with:

```sh
python3 benchmarks/verify_controlled_results.py
```

To reproduce the historical source build, use an Apple silicon Mac with the
Metal toolchain, CMake, and Python 3.13.11. From the current repository, create
a separate checkout at the tested commit, so the runner remains available here:

```sh
mkdir -p .bootstrap
git worktree add --detach .bootstrap/controlled-source 69a31a0
python3.13 -m venv .bootstrap/bench-cpu
python3.13 -m venv .bootstrap/bench-metal
.bootstrap/bench-cpu/bin/python -m pip install numpy==2.5.4 scipy==1.18.1 xgboost==3.4.1
.bootstrap/bench-metal/bin/python -m pip install numpy==2.5.4 scipy==1.18.1
cmake -S .bootstrap/controlled-source -B .bootstrap/controlled-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$PWD/.bootstrap/bench-metal/bin/python"
cmake --build .bootstrap/controlled-build
```

The CPU wheel must report `USE_OPENMP: true`. Install an OpenMP runtime if
needed and provide its dylib using `--omp-library`; its hash is recorded. The
original three machines used the same XGBoost 3.4.1 wheel and the same OpenMP
runtime binary. Different runtime or compiler versions can change the result;
compare the recorded library hashes rather than assuming package versions are
sufficient. The original Metal builds were compiled independently on each
machine and have different hashes. Record power mode and background load, and
run without Metal validation.

For example, with a Homebrew OpenMP installation, run on each machine with
its own CPU core count (36 on the original M5, 16 on the M4, 20 on the M1):

```sh
CPU_PY="$PWD/.bootstrap/bench-cpu/bin/python"
METAL_PY="$PWD/.bootstrap/bench-metal/bin/python"
METAL_PKG="$PWD/.bootstrap/controlled-source/python-package"
OMP_LIB="$(brew --prefix libomp)/lib/libomp.dylib"

python3 benchmarks/controlled_comparison.py run --mode compare \
  --cpu-python "$CPU_PY" --metal-python "$METAL_PY" \
  --metal-pythonpath "$METAL_PKG" --omp-library "$OMP_LIB" \
  --threads 36 --cycles 3 --output benchmark-results/controlled-m5
```

Replace `--threads 36` with the machine's count and use a fresh output
directory for each run. The runner checks the imported backend, the CPU wheel
version and OpenMP support, and NumPy's version. Optional `--cpu-sha` and
`--metal-sha` pin exact native libraries; the recorded wheel and runtime hashes
are in the committed machine manifests. Each child records the native hash,
build details, model and prediction hashes, data hashes, training and process
CPU times, and the Metal profile when applicable. The summary flags differing
input, label, prediction, or Metal model hashes and the runner exits nonzero.
Compare per-case hashes across machines as well; a successful run only checks
the cases within that run.

To reproduce the M5 tuning grids, use separate fresh output directories:

```sh
python3 benchmarks/controlled_comparison.py run --mode cpu-sweep \
  --cpu-python "$CPU_PY" --omp-library "$OMP_LIB" \
  --thread-grid 1 4 8 12 16 20 24 28 32 36 --cycles 3 \
  --output benchmark-results/cpu-sweep-m5

python3 benchmarks/controlled_comparison.py run --mode gpu-threads \
  --metal-python "$METAL_PY" --metal-pythonpath "$METAL_PKG" \
  --cycles 5 --output benchmark-results/gpu-threads-m5

python3 benchmarks/controlled_comparison.py run --mode gpu-hist \
  --metal-python "$METAL_PY" --metal-pythonpath "$METAL_PKG" \
  --cycles 5 --output benchmark-results/gpu-hist-m5
```

`gpu-threads` crosses CPU-side `nthread` values 1, 4, 8, 12, 16, and 36 with
32/256 requested split threads. `gpu-hist` crosses 1,024/2,048/4,096 rows per
tile with 1/2/4 features per group. Check the recorded profile: compact split
kernels can select 256 threads even when 32 are requested. Both GPU sweeps use
a 16,384-row warmup instead of the comparison's 1,024-row warmup, so their
absolute timings should not be compared directly. For the original M4 CPU
thread grid, use `1 4 8 12 16 20 24 36`. The M5 wait-policy experiment can be
repeated with `--mode cpu-sweep --thread-grid 36 --wait-policy passive`, but
the original receipts alternated default and passive policies within cycles;
running the two policies separately does not reproduce that ordering.

`benchmarks/deep_trees.py` compares pinned native builds on dense and
missing-valued data at depths 6, 8, and 10, using both tree drivers. Supply a
JSON arm file with two entries, for example:

```json
{
  "baseline": {
    "package_root": "baseline/python-package",
    "native_path": "baseline/lib/libxgboost.dylib",
    "native_sha256": "<SHA256 of baseline library>",
    "params": {}
  },
  "candidate": {
    "package_root": "candidate/python-package",
    "native_path": "candidate/lib/libxgboost.dylib",
    "native_sha256": "<SHA256 of candidate library>",
    "params": {}
  }
}
```

Paths resolve relative to the arm file. Use separate builds, or point both arms
at one build and set explicit optimization controls in `params`. An optional
`source_root` records tracked Git source provenance; untracked files, such as
an output directory inside the source tree, are not recorded. Then run:

```sh
python benchmarks/deep_trees.py --arms-file arms.json \
  --cycles 8 --repeats 3 --rounds 100 --warmup-rounds 20 \
  --output benchmark-results/deep-trees
```

The runner alternates arm order, rotates cases, and runs fresh processes
serially. Its report includes paired process medians, bootstrap intervals,
means, p95, and every individual fit. It checks saved UBJ and raw/canonical
JSON bytes, prediction bits, data, RNG state, and RMSE across arms. Profiling
reads and artifact writes occur outside training timers. Use `--plan-only`
to inspect the schedule without training. `--compare-baseline` can additionally
check an earlier run's `baseline-artifacts.json`; those exports retain absolute
paths, so preserve their original process directories. Outputs require a fresh
directory and include the scripts as run and a SHA256 manifest.

Optional cases `dense-d12-host` and `missing-d12-host` exercise deeper host
trees. Add `--common-params '{"metal_gpu_tree":1}'` to request normal automatic
driver selection instead of forcing the host, and set `expected_gpu_tree: 0`
in both arm definitions to verify fallback beyond the GPU depth limit.
The [M4 deep-tree measurements](deep-trees-m4.md) record the validation of
the default descendant and terminal-histogram optimizations.

Check monitoring overhead against unmonitored runs. On the local M4 Max,
`mactop` v2.0.0's repeated display-inventory queries materially accelerated the
workload being observed. An IOReport-only sampler had a much smaller effect.
Align samples with timestamps captured inside each fit. Device-wide power-state
residency is not shader utilization, and normal thermal status does not imply
constant clocks. Do not use background work to raise clocks in reported timings.

## Matrix construction and row selection

Record the input dtype, strides, missing sentinel and source format
alongside the dimensions. For sparse input also record the number of
stored entries, whether indices are sorted and whether the input
contains duplicates. Stored zeros count as values.

For a contiguous float32 input with no mask, matrix construction can
copy and validate on the host in one pass. The limit is 18 MiB with
NaN as the missing value and 8 MiB with an explicit sentinel. In-place
prediction can already combine conversion and traversal on the GPU.
Measure both operations when comparing the two input paths.

For pandas frames, record the pandas version, individual column dtypes
and whether the columns share storage. Homogeneous NumPy-backed frames
can pass a single array. Short mixed numeric frames can convert together
up to 8,192 rows and 4,194,304 elements. For longer columns the adapter
preserves native views and batches the conversion on the GPU. Several
views can share one mapping when it covers their complete byte ranges.
For nullable integer and boolean columns, include cases both with and
without missing values. The latter can expose the original typed array.

For categorical data, measure reference-based construction separately.
Record the number of distinct categories, their dtype and the order of
the input and reference dictionaries. A numeric missing sentinel applies
to the **remapped** category codes, so a permutation can affect which
input codes become missing.

The library can choose dense storage for a CSR, CSC or COO source.
With at least 8,192 entries and a dense shape that fits in 32-bit
indexing, the GPU can scatter supported inputs into a matrix initialized
with missing values. A collision discards the temporary result. The
general path preserves duplicate entries for compressed input and sums
duplicate COO values before filtering missing values.

Time `DMatrix.slice` separately from construction and fitting. Keep the
index array fixed and include the same labels, weights and base margins
in both runs. The host validates the indices and computes sparse row
offsets, then gathers metadata while the GPU copies feature values.
For cross-validation, check the validation history as well as the
training history. To verify `get_data()`, compare CSR offsets, column
indices and value bytes. Converting to a dense array first loses the
distinction between missing values and explicit zeros.

## Quantile cuts

For numeric data with few distinct values, the GPU can build the full set
of cuts directly. It skips missing entries and zero-weight rows and sorts
the remaining distinct values in each column. The sparse path reads CSR
before constructing a column index. This avoids sorting all observations
when each column fits within `max_bin`.

The trial uses 512 slots per feature for up to 256 bins, 8,192 to
16,777,216 rows and up to 8,192 columns. Sparse inputs also need at least
eight stored entries per column on average. An overfull column, an
unresolved hash collision or a negative zero among eligible values sends
the entire matrix through the regular sketch. This preserves the sign of
ties. The training profile reports `quantile_direct` when the direct cuts
were used, including when a reference supplied them.

In the regular sketch, a column with implicit unit weights and up to
2²⁴ observations has exact integer ranks in float32. The GPU can form
summaries in parallel for these columns. When a sorted batch has only
distinct, ungrouped values, the kernel can copy all entries or select
the retained ranks directly from a full batch. It uses the original
float32 rank calculation. Repeated values still need grouped ranks,
and mixed signs of zero require ordered handling. With explicit weights,
larger batches separate tie detection and repair from ordered summation.

Set `METALGB_SERIAL_SUMMARY=1` to compare with serial batch summaries.
The variable also disables direct cuts, so check `quantile_direct` before
attributing a difference to batch processing. The profile fields
`quantile_summary_group` and `quantile_weighted_summary_stages` describe
which summary kernels ran.

For a control, set `METALGB_SERIAL_SKETCH=1` before constructing the matrix.
This also changes scheduling within the general sketch. Compare
`get_quantile_cut()` offsets and float32 value bytes before interpreting
timings. A `QuantileDMatrix` computes cuts at construction. With an ordinary
`DMatrix`, the first fit computes them and later fits may reuse them.

## Refresh and pruning

Use `benchmarks/refresh.py` with the same initial model and update data
in both runs. For trees with up to 256 live leaves the GPU can route each
row to its leaf once, count rows per tile and scatter them in stable
order. The sums within each leaf keep their original input order. Larger
trees use the level-by-level partitioner. Set `metal_refresh_radix=0`
to force the partitioner. The `refresh_radix` tuning field reports which
path ran. `metal_refresh_columns=1` separately enables a cached transpose
for the feature reads.

For eligible built-in objectives the first refresh or prune shares a
command with gradient calculation. The `update_fused` field reports this
choice. When active, the updater's GPU interval includes the gradients.
Set `metal_gradient_root_fusion=0` for separate commands.
When pruning immediately follows refresh, both commands use the same
nodes, weights and level indices. Refresh preserves the tree topology,
so the host can wait for pruning before copying the updated tree back.
The profiler still records a separate interval for each updater.

## Tree scheduling and scratch storage

Eligible built-in objectives encode gradients, gradient quantization and the
first root split together. The GPU tree driver can finish the tree in the
same command. Set `metal_gradient_root_fusion=0` for a control. Custom
gradients retain a separate step. The single-tree
pipeline also supports row sampling and, on larger inputs, additional
objectives such as Cox after its label order is cached. Unbiased ranking
retains a synchronization point for its bias estimates.

The default `metal_defer_prediction=1` path also combines the previous round's
training-margin update with the next gradient/tree command. It retains the
original prediction inputs after CPU tree assembly, then runs the unchanged
`predict` kernel before the next gradients, with the same tree range and
floating-point additions. Set `metal_defer_prediction=0` for an eager-cache
control. Runtime buffer arguments are bound in batches; encoder coalescing
defaults on for the tree portion of an eligible, fully dense GPU tree with
maximum depth two through six. Earlier prediction/gradient encoders retain
their boundaries. Other depths, missing-containing inputs and CPU-tree
fallbacks retain separate encoders. Explicit `metal_coalesce_encoders=0` or `1`
overrides this selection; one also coalesces the earlier prediction/gradients.
The driver can encode initialization of the row identities, split cutoffs
and tree state together. Gradient quantization checks the Hessians.
`coalesced_encoders` reports the tree setting above. Per-dispatch profiling
still gives every dispatch its own encoder.

A deferred update requires gradient/root fusion, an eligible GPU-driven
tree, scalar leaves and one tree per output per round. Dropout, explicit
base margins, custom gradients, parallel trees and linear models keep eager
updates. `QuantileDMatrix` needs at least 16,384 rows. A subsequent host-driven
tree can consume a pending update in its fused root.

Prediction and incompatible updates flush pending work. With
`metal_eval_batch=1` (the default), compatible metrics can share a command
with the pending margin update and objective transform. A validation matrix
whose cache is current through the preceding round can use the same new
trees with its own features and margins. Set `metal_eval_batch=0` to compare
separate submissions. Both paths preserve the metric order and values.

Forest upload flushes pending predictions before changing shared buffers.
Reset, model replacement, expiry of a matrix or cache eviction can discard
unsubmitted updates. Submitted rounds retire in order as described below.

The profile fields `prediction_cache_deferred` and `prediction_cache_consumed`
describe the last update's path, not currently pending work. `gradient_tree`
(or `gradient_root` for a CPU-driven tree) includes any consumed prediction;
separate flushes remain under `prediction_cache`. Encoder counts include the
prediction when present. An unsubmitted recipe does not increment command count.

Normal `xgb.train` timing includes its final reset, which discards the last
unused training-cache recipe. Later predictions use the completed model.
Direct update loops retain that recipe until a consumer or reset. Evaluation
after every round can remove the submission saving, so report the training API
and evaluation cadence. Fewer submissions do not imply fixed GPU frequency or
elimination of scheduling-related slow runs; retain all observations and report
both process medians and individual-fit tails.

The tree workspace retains monotonic constraints, row IDs, row scratch and
partition ranks. Set `metal_tree_fixed_workspace=0` for a control. A direct
root can use the original row order and derive IDs during its first
partition. Other paths initialize the row IDs explicitly.

The Metal runtime also reuses memory across matrices and boosters. Shared
buffers that will be completely overwritten can use a tracked heap. The
heap grows on demand up to 320 MiB or 1/64 of the recommended working set,
whichever is smaller. Individual requests below 64 KiB or above 256 MiB
use separate buffers. Requests that do not fit also use separate buffers.
For example, two 128.5 MiB histogram banks can share the heap, while a
large temporary sketch allocation leaves it available for later queries.
Metal recycles storage only after the last GPU use of a buffer. The heap
can stay allocated after a booster reset, so report both peak memory
and memory retained between fits.

The default `metal_gpu_tree=1` moves eligible depthwise expansion and work
planning to the GPU. It compacts accepted parents in node-ID order, retains
integer sums and creates indirect dispatches for the next level. Host replay
assembles the model. Empty frontiers issue no histogram or split work. Set
`metal_gpu_tree=0` for the host-driven builder.

The GPU driver requires scalar numeric trees, at most 256 histogram bins,
a single split tile, no leaf-count limit or interaction constraints, and
sufficient histogram cache and scratch space. It supports monotone
constraints. Level and node column sampling require a synchronous round,
at most 2,048 features and no feature weights. Categorical and vector trees
use the host-driven builder.

| Maximum depth | Additional requirements | Estimated scratch limit |
| --- | --- | --- |
| 2–10 | Enough histogram cache for the depth. Sparse input requires parallel split evaluation. | 256 MiB |
| 11–12 | The 2,048-parent host batch requires at least 4,096 rows and cache entries, with no level or node column sampling. Sparse input requires parallel split evaluation. | Smaller of 512 MiB and 1/64 of the recommended working set |

The wider batch lets the full deepest frontier expand in the same order as
the reference. A depth-`d` tree can have up to `2**(d-1)` nodes at the
last level that evaluates splits. The preceding level needs at most half
that many histogram slots. When the terminal level shares one slot per
sibling pair, both banks can use that smaller size. The driver checks
the selected layout and any screening queues against the budget before
starting GPU growth. Allocation minimums and retained workspace can
increase actual memory use.

The following controls isolate parts of GPU tree construction.

| Setting | Default behavior on eligible inputs |
| --- | --- |
| `metal_histogram_direct_root` | Use the known root row range to avoid a separate task-planning pass. |
| `metal_partition_inline` | Plan small frontiers during split selection when bins are sorted and the matrix has at least 8,192 rows. |
| `metal_partition_plan_fusion` | Prepare histogram tasks during partitioning on compatible dense and CSR inputs. |
| `metal_csr_row_histogram` | Assign one thread per row when the average row contains at most 32 stored values. |
| `metal_csr_partition_index` | Index sorted CSR columns for repeated split tests during fused partitioning. |
| `metal_csr_root_index` | Group CSR rows by column and bin for repeated root histograms. |
| `metal_csr_implicit_total` | Derive missing-bin statistics from exact node totals on screened CSR levels. |
| `metal_root_gradient_codes` | Store lossless gradient codes for eligible multiclass sparse root lists, up to 64 MiB. |
| `metal_fused_gradient_codes` | Reuse those codes during fused histogram construction and screening. |

Set a switch to zero for its control path. The code and count shortcuts
require a per-output check on the quantized statistics. Other gradients
retain the general integer accumulation path.

The CSR partition index stores a row offset per 128 columns and a bit
per column, rounded up to 32-bit words. A set bit identifies a present
value. Counting the earlier set bits in that block gives its position.
Construction requires at least 8,192 rows and an average of 16 stored
values per row. The index is limited to 32 MiB and two bytes per stored
entry. It stays with the matrix, so include the first fit on each new
matrix when comparing the two paths.

The separate CSR root index groups row IDs by feature and quantized
bin. Starting with the second eligible root, it can sum gradients
directly from those rows. The first 256 entries in each bin use one
group of lanes. Larger bins split the remaining entries into chunks of
up to 256 so common values do not serialize the reduction. The sums use
the same fixed-point arithmetic as the original CSR histogram. The
`csr_root_lanes` and `csr_root_chunks` profile fields report the group
width and the number of additional chunks.

The root index requires implicit totals, at least 8,192 rows and at
least 32,768 stored entries. Its storage cannot exceed the size of the
CSR column and value arrays or 64 MiB, whichever is smaller. Replacing
the quantized bins discards the index. Include the setup cost by
timing a fresh matrix as well as a second fit.

With implicit CSR totals, each candidate assigns a subset of the present
rows to at least one child. When every quantized Hessian is nonnegative,
the total present cover bounds that child's cover. The SIMD splitter can
skip a feature that cannot meet `min_child_weight`, while still writing
any histogram the next level needs. A negative Hessian disables this check.

The default `metal_fallback_parallel_root=1` path also lets the original
host-driven builder use the existing 256-thread numeric root splitter. Set it
to zero for the original root evaluator. Selection requires scalar numeric input
with at most 256 bins, untiled parallel split evaluation,
`metal_parallel_root=1`, `metal_fast_gain=1`, and `metal_fast_weight=0`.
The host still supplies the
original feature mask and monotone bounds, schedules subsequent nodes, and
assembles the model. Categorical, vector, tiled, and larger-bin roots retain
their previous root evaluation.

The latest-tree `fallback_parallel_root` field reports actual selection;
`parallel_root` is also one when this root kernel runs. `gpu_tree` remains zero
and `split_threads` continues to describe the nonroot splitter. This option
does not remove command-buffer waits or histogram allocations. Measure its
total-fit benefit separately for shallow and deep trees, using an explicit
zero as the same-binary control.

The `metal_fallback_parallel_splits` path reuses the
256-thread numeric split kernels for host-driven descendants. It fuses sibling
histogram subtraction with scoring while preserving the host's inherited sums,
feature masks, monotone bounds, expansion order, and histogram cache. Selection
requires numeric scalar input, at most 256 bins, untiled parallel scoring,
histogram subtraction, `metal_fused_subtraction=1`, `metal_split_threads=256`,
`metal_fast_gain=1`, and `metal_fast_weight=0`. Root controls remain independent.
Each threadgroup keeps one lane per bin, so the path wins only when most lanes
hold a cut. It defaults on when the mean number of cuts per numeric feature
exceeds 192 for dense input or 160 with missing values; below that, including
low-cardinality features at the default `max_bin`, the original 32-lane
evaluator was faster on an M4 Max (up to 1.8x at 64 bins). An explicit value
overrides this selection.

This path honors `metal_skip_empty_bins` for dense and missing-valued input.
With skipping enabled, `metal_compact_splits` defaults on for missing-valued
host input; dense host input can opt in explicitly. `metal_fast_stats` and
`metal_fused_score` retain their existing controls. Every derived histogram is
materialized, including masked features, so eviction, delayed expansion, and
loss-guided growth keep their original inputs. The latest-tree
`fallback_parallel_splits` field reports actual selection; `compact_splits`,
`fused_score`, `fast_stats`, and `split_skip_empty_bins` describe its selected
scorer. Set `metal_fallback_parallel_splits=0` for the original host descendant
path. Command-buffer waits and histogram allocations are unchanged.

`benchmarks/fallback_numeric.py` runs one pinned baseline, candidate, or CPU
worker and saves each repeat's predictions, original JSON/UBJ model, canonical
comparison JSON, timings, and dispatch profile. Its required package path and
native SHA-256 prevent accidental use of an installed library. Run separate
processes with the option off and on, alternate their order, and compare saved
outputs before interpreting timings. Use `--fallback-parallel-root default`
to omit the parameter and validate default selection. Use `OMP_NUM_THREADS=1`
with the default `--nthread 1` for Metal comparisons; the CPU performance
baseline can use `--nthread 0` with `OMP_NUM_THREADS` unset.
See `--help` for workload and output options.
The [M1 experiment](fallback-root-m1-20261025.md) and
[M4 validation](fallback-root-m4-20261025.md) record measured benefits,
exactness checks, and the limits of this root-only optimization.

When quantized input contains missing values, `metal_histogram_missing=1`
accumulates their integer gradient/Hessian sums privately and reduces them
within each SIMD group. Each group publishes one sum instead of every missing
row contending on the same histogram bin. The new kernels also omit global
atomic updates when a reduced missing sum or merged present-bin sum has both
gradient and Hessian equal to zero. This preserves the existing modulo-64-bit
sums, including cancellation, grouped features, and histogram subtraction.
Fully dense input retains the original kernels. Set
`metal_histogram_missing=0` for a control; the latest-tree tuning field
`histogram_missing` reports actual use. This optimization still scans the
existing dense bin storage, including for CSR input.

`metal_histogram_present=1` skips missing rows before reading their gradients
on nonroot levels of eligible scalar GPU-driven trees with missing input and
`metal_histogram_missing=1`.
Those nodes inherit exact integer totals from their parents, so split search
reconstructs missing statistics as the inherited total minus the present-bin
sum. Newly built missing bins remain zero; subtraction can carry placeholder
missing-bin values, which this nonroot path never uses for scoring. Present
bins retain the original layout and exact integer sums. Root histograms and
ineligible drivers keep their complete missing statistics. This removes
missing-row gradient loads and reductions but still traverses dense bin
storage. Set the option to zero for a control; `histogram_present` reports the
latest tree's selected nonroot histogram path, even if pruning leaves it empty.

`metal_skip_empty_bins=1` skips redundant scalar SIMD
split candidates whose histogram gradient and Hessian sums are both zero.
Integer prefix sums remain unchanged. The first candidate in each scan
direction is always retained, so repeated cumulative sums keep their original
threshold and tie order. Categorical branches, vector leaves, tiled scalar
search, and serial split search retain their existing evaluation. Set
`metal_skip_empty_bins=0` for a control;
`split_skip_empty_bins` reports whether the new scalar kernel was selected.

Dense input also uses this optimization on nonroot levels of the fused GPU
tree path. Deep nodes can have many empty histogram bins even when every input
value is present. This control leaves root candidate enumeration unchanged.
Dense CPU-driven trees that select `fallback_parallel_splits` also skip empty
bins; other dense CPU-driven trees and trees without fused subtraction retain
their original dense evaluator. Prefix sums and the first candidate in each direction are unchanged,
so skipping a zero gradient/Hessian pair preserves threshold and tie order.

The GPU driver also supports two independently controlled kernel fusions.
`metal_tree_control_fusion=1` combines initialization with root planning and
each expansion with planning for the next level. These operations run on one
GPU thread; even an empty or failed expansion clears the next indirect
arguments. It removes one control dispatch per configured depth without
changing model arithmetic or the number of command-buffer submissions.

`metal_fused_subtraction=1` combines sibling-histogram subtraction with numeric
SIMD split evaluation on nonroot GPU-driver levels. Each feature/node group
materializes its own derived histogram slice, synchronizes that group's device
memory, then performs the existing split search. Built-sibling slices are
read-only. The complete derived histogram is retained for later levels. This
removes one dispatch and an inter-dispatch dependency per nonroot level;
serial split search and CPU-driven trees without `fallback_parallel_splits`
retain separate subtraction. Setting `metal_fused_subtraction=0` also disables
that host path.

Set either option to zero for an independent control. Latest-tree tuning fields
`tree_control_fusion` and `fused_subtraction` report selection of these GPU paths,
including when pruning leaves later indirect dispatches empty. Both are zero
when the CPU tree driver is selected, even when `fallback_parallel_splits` fuses
host subtraction.

Several GPU-driver control kernels replace single-thread loops with parallel
forms; each has its own switch and same-named latest-tree tuning field.
`metal_parallel_select=1` selects each node's split with one SIMD group: lanes
scan features in order, then a SIMD maximum and the smallest matching feature
reproduce the original first-strictly-greater scan, including its signed-zero
ties and its handling of NaN gains. `metal_deferred_parent_statistics` leaves
the applied parent weight and Hessian of selected splits to one pass per
tree over expanded nodes. Only the CPU replay and asynchronous node emission
read these values, so the pass runs before emission. It
applies the unchanged binary64 helpers to the same recorded child sums, so
each level no longer waits on a serial software division. It defaults on from
two per-level selections (a dense root keeps its own ordered-sum statistics),
adds one dispatch per tree, and requires parallel selection.
`metal_parallel_tree_control=1` applies a frontier in one threadgroup. An
exclusive prefix over accepted slots reproduces the serial node numbering and
parent compaction, and the first error in slot order stops the same writes as
before. Node flags are cleared when children are created instead of all at
initialization; the CPU replay reads only created nodes. This path requires
`metal_tree_control_fusion=1`. `metal_parallel_partition_plan=1` writes each
parent's partition tasks with its own threadgroup instead of one thread.
None of these changes model arithmetic, and only deferral changes the number
of dispatches.

`metal_partition_single_pass=1` replaces the GPU driver's flag, serial tile
scan and scatter passes with one scatter. Each 256-row tile reserves a run at
the front (left rows) or the back (right rows) of its parent's segment with
one relaxed atomic per side; the final cursors are the children's row counts,
and an existing per-parent pass derives the same offsets as the stable scan.
Every child receives the same row set and counts, so histogram planning and
the smaller-sibling choice are unchanged. Row order inside a child now depends
on tile scheduling and can vary between runs. Its consumers do not depend on
it: histograms add exact modulo-2^64 integers, planners use counts, the next
partition tests each row independently, and the CPU never reads row
positions. This removes one dispatch per nonroot level.

With single-pass partitioning and parallel planning,
`metal_partition_bin_predicate=1` compares feature-major bins instead of
gathering row-major float values. The planner finds a cut equal to the
parent's threshold. Because quantization stores the clamped count of cuts at
most equal to a value, `value < cut[k]` holds exactly when the bin is at
most `k`, for every cut but the last. Last-cut and minimum thresholds and
unsorted cuts keep the float comparison. The path requires the matrix's own
float data, from which (or, for `QuantileDMatrix`, into which) its bins were
quantized. Inputs recoded after a feature-type change keep the float
comparison. The CPU-driven builder keeps the stable partition. Set these
options to zero for same-binary controls.

At the last GPU split level, `metal_terminal_histogram_elision=1` lets the
splitter subtract the smaller sibling's histogram from the parent as it
scores bins. Earlier levels keep the histograms needed by their children.
`terminal_histogram_elision` reports selection, including an empty terminal
dispatch after pruning. Set the option to zero to materialize both final
histograms. Host-driven trees always materialize their histograms.

`terminal_histogram_pairs=1` in the profile means that the final level
also allocated just one histogram slot per sibling pair. This requires
fused partition planning and a compatible screened splitter. Dense and
missing-value inputs can use tiled histograms, and CSR inputs can use
implicit totals. In the fused evaluator, if screening needs an exact
rescan at that level, the derived child can reuse the parent's slot after
its last read. A shared precomputed root stays read-only.

For binary64 division, the GPU builds the quotient eleven bits at a
time. A native reciprocal estimates each digit, then integer comparisons
and corrections give the exact digit and remainder. Five digits and a
bit indicating a nonzero remainder determine the binary64 result. Scalar
weights that need only the final binary32 value use two digits and a
final bit for normal values, with an exact remainder test for ties and
double rounding.

The optional `metal_fast_weight=1` shortcut changes scalar split-weight division in the fused
nonroot SIMD kernels. Native float division supplies only a quotient estimate.
Exact 128-bit integer arithmetic certifies the quotient and remainder, with up
to four corrections. An uncertified estimate falls back to the standard
integer division. The binary64-to-float32 double-rounding rule, subnormal
handling, clamps, gain arithmetic and candidate order remain unchanged.
`metal_fast_weight=0` selects the original division and remains the default:
the certified-estimate implementation did not improve the measured workloads.
The latest-tree `fast_weight` field is one only when this path is selected;
disabling fused subtraction or selecting the CPU tree driver also disables it.

`metal_fast_gain=1` specializes the squared-weight step of scalar gain scoring.
For weights with magnitude between 2^-63 and 2^63, a 24-by-24-bit integer
product and explicit ties-to-even rounding replace general binary64 multiply
and conversion. Outside that range, the original software path remains in
use. The resulting squared-weight bits and all remaining gain arithmetic are
identical. This avoids depending on hardware floating-point rounding mode.
Set `metal_fast_gain=0` for a same-binary control; `fast_gain` reports selection
of the specialized fused SIMD kernel, independently of `fast_weight`.

`metal_fast_stats=1` specializes signed integer histogram statistics to
binary64. It forms the normalized significand directly, explicitly rounds the
discarded 1–11 bits to nearest/even, then applies the existing power-of-two
scaling. The original conversion rounding point is preserved, including at
the signed integer limits. Set it to zero to select the original conversion.

The eligible GPU loop can score a feature with eight SIMD groups (256 threads),
using exact integer carries between groups and the original global candidate
order to break ties. `metal_split_threads` selects 32 or 256 threads for the
noncompact nonroot splitter; the default is 256 for both dense and
missing-containing input. `metal_parallel_root=1` selects the 256-thread root
splitter, while retaining the existing dense-root final selection and model
statistics. Parent scoring is computed once per threadgroup and shared.

`metal_compact_splits` defaults to one for missing-containing input or maximum
depth at least eight, and zero otherwise. It packs nonzero histogram candidates
into adjacent lanes, retaining the first and last bins, original integer
prefixes, original bin IDs, and both scan directions' tie order. This path
always uses 256 threads, including when `metal_split_threads=32` is requested;
set `metal_compact_splits=0` to measure the noncompact splitter. Compaction
requires empty-bin skipping, so `metal_skip_empty_bins=0` disables it.

These GPU-loop variants require scalar numeric input, fused subtraction and
fast gain, with fast weight disabled. The separately controlled fallback root
splitter described above has its own narrower eligibility checks. Existing
unsupported configurations retain their previous scoring paths. Latest-tree
fields `fast_stats`, `parallel_root`, `compact_splits`, and `split_threads`
describe selected paths and widths; they are not candidate or arithmetic hit
counts. Pruned later levels can have a selected path with no actual work.

For small numeric matrices containing missing values, at most 256 bins now
defaults to two features per histogram group. Existing large-data grouping
remains four. `metal_features_per_group` remains an explicit override. The
optional present-only histogram experiment stays disabled by default because
its measured timing benefit was inconsistent.

`metal_histogram_compact_scratch` defaults to one for missing-containing input
and zero for dense input. With at most 256 bins and one or two features per
histogram group, it reduces threadgroup scratch storage while retaining exact
integer accumulation. Present-only histograms and other group sizes keep their
existing paths. An explicit zero selects the original scratch layout.

`metal_histogram_clear_built=1` clears only the sibling histogram that will be
built from rows; fused subtraction overwrites the other sibling completely.
The root still receives a full clear. This requires the scalar GPU tree loop
with fused subtraction and adds no dispatch or synchronization point. Set it
to zero to clear both siblings as before.

`metal_fused_score=1` shares the rounded binary64 curvature between scalar
weight and gain evaluation. With positive-zero L1 regularization, it also
removes redundant operations when their inputs are finite, preserving signed
zero and every original rounding point. Other inputs retain the original
arithmetic. This path requires compact splits and fast statistics, so its
default use is limited to eligible missing-containing or depth-eight-and-deeper
training. Set it to zero for the original unscreened scoring arithmetic.
Screened candidates with fast statistics share the 3.6 scorer described below
regardless of this flag.

Latest-tree fields `histogram_compact_scratch`, `histogram_clear_built`, and
`fused_score` report selected paths, not counts of executed operations. Setting
all three parameters to zero provides a same-binary control for these changes.

The default `metal_split_screening=1` path runs the software scorer only for
candidates that can still win. Each lane encloses the exact float32 gain of its
forward and backward candidates using native float32 arithmetic. Every native
result steps one or more ulps outward, which holds under round-to-nearest-even
or round-toward-zero. The 24-bit truncation of each integer sum brackets its
binary64 value. The tighter bound allows a relative error of `2^-22` around
`G^2 / (H + lambda)`, including the rounding in the 3.6 child score.
Magnitude guards keep every operand normal. A candidate is skipped only when
its upper bound is below the best lower bound certified in its node, so its
exact gain is strictly smaller and it can neither win nor tie. Uncertain cases
always run the exact scorer, for example a Hessian next to `min_child_weight`
or an out-of-range statistic. Certainly invalid candidates have no effect on
the result. Survivors are packed into the first lanes, so exact scoring
usually occupies one SIMD group. Each lane scores at most one survivor, and
the reduction keeps the original gain, then candidate order, tie rule.
Selection requires zero L1 regularization, no `max_delta_step` clamp, finite
`reg_lambda` and `min_child_weight`, and no monotone constraints. Kernels also
recheck node bounds and each feature's constraint. Screened twins replace the
GPU driver's skip-empty sparse and compact nonroot scorers, and the host
driver's descendant scorers when `fallback_parallel_splits` is selected (see
its cut-count default above). The host's 32-lane evaluator stays unscreened.
Without the node cutoff below, each per-feature `Split` is byte-identical to its
unscreened twin.

For screened CSR levels with implicit totals and more than 64 bins,
the 32-lane kernel can collect nonempty bins while it computes each
feature's missing sum. It retains both end bins for the two missing
directions. When at most 128 bins remain and the reduction saves more
than 32 bins, the scan uses the retained indices in their original
order. The complete histogram remains available for later levels.

For surviving candidates, the fast statistics path rounds the gradient
square and its quotient by the regularized Hessian separately in binary64.
Five 11-bit steps supply the 52 fraction bits and three rounding bits. A
native float estimate speeds up each step. Integer products and remainders
determine each digit and the final ties-to-even rounding. Both child scores
and the parent score stay in binary64 until the gain difference is stored as
float32. Only a candidate that improves the lane's best gain needs new leaf
weights. To compare against the general scorer, set `metal_split_screening=0`
and check the serialized model and predictions on identical inputs.

`metal_split_screening_root` applies the same screening to the parallel root
scorer of either driver. It defaults to one for missing-containing input,
where each lane otherwise scores forward and backward candidates, and to zero
for dense input. A dense root scores one candidate per lane in a few
latency-bound threadgroups, and screening lengthened that dispatch in local
measurements.

`metal_split_node_cutoff=1` shares certified lower bounds between the feature
groups of one node. Each GPU-driver level has its own cells, updated with a
32-bit atomic maximum of an order-preserving key and cleared once per tree.
Any value read is a valid bound, including a stale one. Cutoffs avoid the
subnormal and zero band, because comparisons may flush subnormal gains to
zero. Every candidate tied with the node maximum survives, so features that
can win write byte-identical records. Other features may skip candidates, or
write a losing `-inf` record when nothing survives. Split selection
(`select_splits`, or `select_splits_simd` with `metal_parallel_select`), the
only consumer, keeps the first strictly greater gain, so these records cannot
be selected. The exact parent statistics are computed only when a feature group
has survivors or has seen no certified bound. Host-driven trees that select
the fallback scorer use the node cutoff for batches of at least
`metal_split_simd_pairs` (node, feature) pairs, with cells cleared per batch;
smaller batches, such as lossguide's two-node batches, keep the per-feature
cutoff, because the clear cost more than it saved there.

With screening, `metal_split_inherit_parent=1` takes a GPU-driver child's exact
weight and cover from its parent's selected split. The GPU apply step has
already written that split, and its scorer computed both values from the
child's integer sums. Completing the node record then requires only the
gradient total. This avoids recomputing the parent weight and a barrier.
The GPU driver's node bounds are infinite, so these weights are unclamped.
Host-driven trees that select the screened fallback scorer inherit the same
way from the host's copy of each parent's selected split: screening requires
no monotone constraints, so their node bounds are infinite too. The root
computes parent statistics as before. `split_inherit_parent` reports
selection; set it to zero for a control.

`metal_split_simd_tier=1` (the default) evaluates screened candidates with one
32-lane SIMD group per (node, feature) instead of a 256-thread group, following
the SIMD-group tier of the frontier kernels in mlx-learn's Metal CART. In the
256-thread form, the binary64 parent statistics and exact scorer are long
serial chains run by one lane while the other seven SIMD groups wait at
barriers. On deep levels with thousands of small (node, feature) pairs, that
latency, not arithmetic or memory, bounded the dispatch. Each lane of the SIMD
form owns eight contiguous bins. When a pair has at most 64 candidates (small
nodes, whose histograms are mostly empty), the candidates are first packed one
per lane, so a lane screens at most two instead of walking all eight bins in
lockstep with the others. Survivors are scored one per lane, staged in
threadgroup memory in windows of 32. Candidates, bounds, cutoffs, survivors and
the gain-then-order selection are those of the 256-thread form, so with the
per-feature cutoff every record is byte-identical, and with the node cutoff
the records of features that can win are. The SIMD form is selected for
dispatches with at least `metal_split_simd_pairs` (default 512) (node, feature)
pairs: a level's node capacity times the feature count for GPU-driven trees,
and the batch's pairs for host-driven ones. Smaller dispatches leave most of
the GPU idle, where the 256-thread form's shorter per-pair screening latency
won. `split_simd_tier` reports whether any level of the latest tree selected it;
set `metal_split_simd_tier=0` for a same-binary control.

On an M4 Max, a standalone harness evaluated one level of 512 nodes by 32
features on synthetic histograms. It took 3.8 ms in the 256-thread form, 1.1 ms
(50-row nodes) to 1.4 ms (400-row nodes) in the SIMD form, and 0.49 to 0.74 ms
with the node cutoff as well; the records matched the 256-thread form in every
case, including inputs whose statistics cannot be certified, where every
candidate is scored exactly. Pooling the survivors of eight features into one
SIMD group was 1.5 times faster still without the node cutoff, but slower
with it, and is not used.

Latest-tree tuning fields `split_screening`, `root_screening` and
`split_node_cutoff` report selection. `metal_split_screening_stats=1` adds
cumulative counters to the profile's `split_screening` object; asynchronous
rounds (`metal_async_rounds`) do not collect them. They record evaluated candidates,
certified and uncertain candidates, exactly scored survivors, feature groups,
and groups with survivors. Set `metal_split_screening=0` for a same-binary
control. Models and predictions are unchanged. `tests/split_screening_probe.metal`
and `tests/split_screening_bounds.cpp` (CMake option `METALGB_BUILD_TESTS`)
check enclosures against every exact scorer family on adversarial integer
sums. They also compare screened and unscreened kernel records byte for byte.

Four GPU-tree histogram dataflow options change only how bin codes, tasks and
sums move. Every row still adds the same exact integer gradient and Hessian to
the same bin, so histograms, models and predictions are unchanged. They apply
to dense input, or to missing-valued input with `metal_histogram_missing=1`;
`metal_histogram_missing=0` with missing values keeps the original kernels.
Each option has a same-binary zero control, and latest-tree fields
`histogram_packed_bins`, `histogram_schedule`, `histogram_single_owner` and
`histogram_unit_hessian` report selection. Host-driven trees keep the
original histogram kernels.

`metal_histogram_packed_bins` (default 16) reads a derived uint8 copy of the
bin codes. Four features share one 32-bit word. With 16, each row stores 16
features in one 16-byte chunk; with 4, each word group is a separate array.
Narrower matrices use only the words they need. A grouped task then
loads one 4-byte word per row instead of four scattered 2-byte column gathers.
At deep levels, a node's rows are a sparse subset of all rows, so this greatly
reduces the memory sectors fetched. The copy is built once per quantization
and chunk width, and the canonical uint16 bins remain authoritative. It needs
one, two, four or eight features per group and every bin code within 8 bits,
so at most 256 bins; larger bin counts keep the uint16 bins. Below 256 bins,
code 255 marks a missing value. The copy adds one byte per row and padded
feature. With packing enabled, dense depthwise inputs with at least
16,384 rows generally use four features per histogram group. Eligible
inputs with at least 32 features can use eight when there are at most
128 bins, or for unweighted squared error with at least 65,536 rows
and up to 256 bins. The host builder caps grouping at four.
`metal_features_per_group` remains an explicit override.

With 256 bins and missing values, which the default `max_bin` gives any
continuous feature, no byte code is free. `metal_histogram_packed_mask=1`
(the default) then appends a missing-flag plane to the packed copy: one 16-bit
word per row and chunk, with one flag per feature. A missing value's byte is
zero, and `_packed_mask` twins of the missing-value kernels test the flag
instead of comparing codes. Present values keep their codes, so every row
still adds the same integers to the same bins. The plane adds two bytes per
row and chunk. Kernels for dense input and for fewer than 256 bins are
unchanged. Set the option to zero to keep the uint16 bins for such input.
`histogram_packed_mask` reports selection. Masked depthwise inputs with
at least 32,768 rows and 16 columns can also use packed feature groups.

On the local M4 Max, fresh processes alternated the previous build with this
one for three cycles of three 100-round `xgb.train` fits at 256 bins
(`binary:logistic`, depth six unless noted). Medians in milliseconds per tree,
previous to current: 500,000 x 64 with 15% missing values 3.79 to 2.86
(1.33x), the same data with squared error 3.60 to 2.69 (1.34x), 262,144 x 64
at depth eight 3.97 to 3.38 (1.17x), and 1,000,000 x 64 with 0.1% missing
values 7.13 to 4.63 (1.54x). Two shapes that keep two features per group
moved little: 100,000 x 32 went from 1.10 to 1.09 and 60,000 x 256 with 30%
missing values from 2.80 to 2.69. Explicit `metal_histogram_packed_mask=0`
reproduced the previous timings, and dense and 255-bin controls matched the
previous build, all within 1.5%. Saved models were byte-identical in every
arm. These are fixed synthetic workloads on one machine.

`metal_histogram_schedule` replaces `plan_histograms`' per-group task records
with one record per row tile. Each threadgroup derives its feature group from
its index, so planning writes up to 64 times fewer records. Value 1 orders
threadgroups group-major, keeping one feature column hot across a level's
nodes. Value 2 orders them tile-major, running the groups that share a tile's
row IDs, gradients and 16-byte packed chunk back to back. The default is 2
with 16-feature chunks and 1 otherwise. Zero selects the original records.

`metal_histogram_single_owner=1` lets the only threadgroup building a node's
feature group publish it with plain 16-byte stores. Planning tags nodes that
fit in one row tile, and `fill_histogram_built` skips their slices. The store
writes every bin, including zero bins, and 0 + total is the same modulo-2^64
sum. A missing bin is cleared before its SIMD-group sums are added. Zero-row
built nodes still receive the fill. Shared slices no longer add zero pairs.

`metal_histogram_first_bin` sums bin 0 privately. Bin 0 holds each feature's
smallest values, so the zeros of nonnegative features, such as MNIST pixels,
counts, one-hot or ReLU outputs, all land there, and every lane of a
threadgroup contends for that bin's atomics. With the option, each thread keeps
a private sum of its bin-0 contributions per feature, as the kernels already do
for missing values, and each SIMD group adds its total once. Integer sums are
exact and associative, so histograms are unchanged. The private sums hold
registers, which slowed continuous data by a few percent, so the `_z` kernel
twins are selected by default only when bin 0 holds at least an eighth of the
present values, averaged over features. The share is estimated once per
quantization from a strided sample of at most 4096 rows per feature; MNIST's is
about four fifths, and a continuous feature's is about one over the bin count.
`histogram_first_bin` reports selection; set the option to zero for a
same-binary control or one to force it. Host-driven trees keep the original
histogram kernels.

Fully present matrices with at least 512 features and at least half their
sampled entries in bin 0 can skip all-zero words in the four-feature packed
histogram kernel. This path computes one exact integer sum per row tile and
reduces each feature's nonzero bins as it writes the histogram. It subtracts
that sum from the tile total to recover bin 0. The native split scorer on
this path uses only the forward scan because the input is fully present.
It uses 8,192 rows per tile and 192 threads by default.
`histogram_skip_first_bin` reports actual selection. Set
`metal_histogram_skip_first_bin=0` to restore the private bin-0 accumulation
path and its tuning defaults.

`metal_histogram_unit_hessian` targets unweighted squared error. Every row
then has the same quantized Hessian, so a bin's Hessian sum is its row count
times that constant, modulo 2^64. Threadgroups add only gradients plus a 32-bit
count, then multiply at flush. During gradient quantization, the GPU
compares every row's quantized Hessian with the first row's for that
output. Any difference selects the general integer sums automatically,
including for custom objectives. By default the product of feature group
count and maximum depth must be at least four. The profile field
`histogram_unit_hessian` reports the result of the check.

For eligible 256-bin inputs, quantization also stores the rounded
gradient in a contiguous float32 array. This is the value immediately
before the integer conversion. It lets counted histograms gather four
bytes per row instead of reading from the interleaved gradient and
Hessian pairs. The extra storage is four bytes per row, capped at
64 MiB. Set `metal_histogram_gradient_plane=0` to use the pairs alone.

Setting `METALGB_DISPATCH_PROFILE=<path>` gives every dispatch and buffer fill
its own encoder with GPU start and end timestamps. Command coalescing is
disabled, and at process exit the per-kernel dispatch counts and GPU seconds
are written to `<path>` as JSON. Models are unchanged. Metal limits a process
to 32 live counter sample buffers of 2048 dispatches each. Dispatches beyond
that, for example in one command with more than 65536 dispatches or many
boosters with asynchronous rounds in flight, are counted under
`<kernel> (untimed)`.

With per-dispatch timestamps (`METALGB_DISPATCH_PROFILE`) on an M4 Max, the
800k-row by 128-feature dense depth-six case spent about 11 ms per tree in
histogram kernels with all four options set to zero, and about 3.6 ms with
the defaults. Before, each level from depth two onward cost 1.0-3.4 ms, more
than the first two levels together, because scattered 2-byte gathers
amplified memory traffic. With packed bins and tile-major records, the first
two levels took about 1.5 ms and each deeper level 0.5-0.8 ms.

The `XGBoosterMetalProfile` extension reports the combined gradient/root GPU
interval as `gradient_root`; add it to the remaining tree intervals when
comparing GPU work. A complete GPU-driven tree is reported as `gpu_tree`, or
`gradient_tree` when its command also contains gradients. `tree_encoders`
includes all encoders in that command. Latest-tree tuning fields `gpu_tree`,
`gpu_tree_levels`, and `gpu_tree_scratch_bytes` report actual path use, evaluated
depth levels, and the scratch-size estimate. The tuning fields `tree_fixed_workspace` and
`tree_fixed_buffer_allocations` describe the latest tree, not cumulative work.
`tree_buffer_allocations` includes the four setup slots when this reuse is
enabled. Ordinary same-shape training allocates these slots once and then
reuses them without changing model or prediction bits.

## Host-side round streamlining

Each boosting round also repeats host work outside the GPU kernels. The
following exact trims are independently controlled; all default to one and
change neither kernel arithmetic, dispatch order nor model bytes.

- `metal_round_buffers` keeps the gradient pairs, partial sums, scales and
  quantized gradients alive across rounds instead of allocating fresh shared
  buffers. Each is fully overwritten by its producing kernel before any read,
  and the host never touches them. Custom gradients keep separate input
  storage. Fused linear updates can reuse gradient storage too.
  Training-margin outputs come from a pool: a buffer is reused only when the
  pool holds its sole host reference, so margins returned to a caller,
  retained by a cache or recipe, or read by a round still in flight are never
  rewritten. Reset releases the pool.
- `metal_gpu_row_init` initializes row identities in the GPU driver. Direct
  roots can skip the identity pass entirely. Host-driven trees keep the
  host loop.
- `metal_tree_constant_inputs` skips rewriting the retained monotone, feature
  mask and bound slots when their bytes equal the slot's previous host write
  and no other request has used the slot since. These inputs are read-only on
  the GPU; changed bytes are copied as before.
- `metal_replay_path_elision` omits interaction-path bookkeeping (a set copy
  per expansion) from the host replay of GPU-driven trees, which exclude
  interaction constraints. It mainly helps depth-ten trees.
- `metal_commit_early` commits the prediction/gradient/quantization prologue
  before the host builds and encodes the tree, continuing in a second command
  buffer on the same queue. One wait covers both; `gradient_tree` reports the
  sum of their GPU intervals and the command count is unchanged. Explicitly
  coalesced prologues (`metal_coalesce_encoders=1`) and asynchronous rounds
  keep one command buffer.
- `metal_parameter_snapshot` skips re-parsing the purely parameter-dependent
  training checks while the parameters equal the last validated set. Any
  change, including an invalid value, is validated again.

Latest-tree fields `round_buffers`, `gpu_row_init`, `tree_constant_inputs`,
`replay_path_elision` and `commit_early` report selection. On the local M4 Max,
per-round paired measurements (toggling one switch every round) attributed the
largest savings to round buffers on shallow trees and to path elision on
depth-ten trees; row initialization and constant inputs mainly remove host
stores that asynchronous rounds would otherwise have to avoid.

## Asynchronous boosting rounds

`metal_async_rounds=K` lets up to K eligible rounds remain in flight when
`Booster.update` returns. K defaults to two for at least 8,192 rows when
split-screening statistics are disabled, and zero otherwise. Set K to zero
for a synchronous control, or choose a depth from one to four. Each round's
command ends with one extra dispatch that emits the host replay's Node table
for the finished tree. Its leaf values use an exact software binary32
multiplication with round-to-nearest-even and gradual underflow, because Metal
arithmetic flushes subnormals. The next round's deferred margin update runs the
prediction kernel over the emitted trees with the same tree range and
floating-point additions as the forest recipe. No round therefore waits
for the host model, and host setup, Python and encoding overlap GPU work.

Rounds retire in order. Retirement waits for the command if needed, replays
the tree from the driver history with the original host assignments, compares
the emitted Node bytes with the replay and only then publishes the tree. A
Metal error, invalid driver state or any byte difference rolls the model back
to the last retired round, discards later rounds and training-margin caches,
and raises the error from that call. Errors are therefore reported up to K
calls late. The CPU replay remains the only source of the model. Random-number
state used for column sampling is not rolled back, so training resumed after a
failure with `colsample_*` (and `seed_per_iteration=0`) differs from
uninterrupted training, as it does after a synchronous failure.

Asynchronous updates require a deferred prediction without level or node
column sampling. Multiclass training also needs concurrent tree building,
at least 16,384 rows and a maximum depth of ten for up to 128 columns or
six for wider inputs. Other updates retire committed rounds first. A tree that turns
out to need the host driver retires them before its first host workspace
store. Prediction, evaluation with data, model/config save and load, dumps,
slicing, feature scores, `XGBoosterBoostedRounds`, `XGBoosterMetalProfile`,
reset, model-changing configuration and booster destruction also retire every
round. Attribute and feature-metadata calls, parameter changes and evaluation
without data do not, so an ordinary `xgb.train` loop waits only in its final
reset. Evaluation sets, early stopping or per-round profile reads drain every
round and remove the benefit.

While rounds are in flight, retained host-written tree inputs are never
overwritten: unchanged constant inputs are reused, changed inputs and host row
identities use new allocations, and driver readback and emitted tables come
from a pool that keeps a round's buffers until it retires. GPU-only scratch is
shared by consecutive rounds and ordered by the single command queue. The
latest-tree field `async_rounds` reports K for an asynchronous round, and
retirement order defines the remaining latest-tree fields.

Leaf scaling can be checked exhaustively with the optional extension
`XGBMetalValidateLeafScaling(eta, begin, count, &mismatches, &first)`, which
compares the GPU multiplication with the host product for consecutive binary32
weight patterns. All 2^32 weights matched for every learning rate tested. For
tests only, `metal_async_fault` (1: emitted metadata, 2: driver state) with
`metal_async_fault_round` corrupts one round after emission to exercise
rollback. On the local M4 Max, same-process alternating `xgb.train` runs with
K=2 removed nearly all of the host and synchronization gap between rounds;
shallow trees benefited most. Report asynchronous timings together with the
training API and evaluation cadence used.

## Forest upload diagnostics

The optional `XGBoosterMetalProfile` extension includes a `forest_uploads`
object. Its cumulative counters survive booster reset, like the existing GPU
timings and command count:

- `full_uploads` and `append_uploads`: complete-prefix rebuilds and suffix uploads.
- `trees_uploaded` and `bytes_uploaded`: trees and bytes packed from the CPU model.
- `buffer_allocations` and `bytes_relocated`: geometric capacity growth and the
  initialized prefixes copied when buffers grow.

These counters cover tree metadata, nodes, category bitmaps, and vector leaf
weights. They exclude base margins and dropout weights; dropout can change
weights on earlier trees, so those weights are refreshed separately. Empty
forests still allocate valid Metal argument buffers.

Ordinary training appends only newly published trees into reusable buffers.
Model loading, reset, configuration changes, and update-mode transitions
invalidate the uploaded prefix. Training prediction-cache updates start at the
newest round's tree range without scanning earlier tree metadata. Neither
optimization changes split arithmetic or the order of prediction additions.

For this optimization, use direct `Booster.update` calls when measuring retained
training state: the `xgb.train` convenience function resets internal caches at
the end. Report fresh-query prediction separately from cached training margins.

### Measuring prediction reuse

Time the first call on a new matrix separately from a second call on that
matrix. Use a fresh `DMatrix` for each call to measure repeated traversal.
An identical request on an unchanged matrix may reuse margins or a
transformed output. The cache holds at most one transformed result per
entry, up to 8 MiB. Python returns independent arrays in both cases.

Prediction can build a 16-byte-per-node table on demand for up to
2²² nodes. On small batches, up to 32 GPU lanes traverse consecutive
rounds for the same row and add the leaf values in model order. For
forests with a fixed number of trees per round, the direct traversal
also skips trees outside the requested range and any cached prefix.
On dense numeric input, a single-output model with parallel trees and
no dropout weights can use the same compact traversal. The host maps
the requested rounds to tree indices using the actual round boundaries.
This preserves addition order even if a reloaded model has different
numbers of trees per round. The prediction cache still counts rounds.
A leaf-index query writes adjacent tree results together.
Sparse prediction stages only a block of rows or uses a small lookup
table for wide, sparse inputs. The following settings enable comparisons.

- Set `metal_predict_tree_cached=0` to disable compact traversal and the
  training cache for dropout. This leaves ordinary margin reuse enabled.
- For in-place prediction on dense or columnar data, the GPU can convert
  the input and compute values or margins in one command buffer. Category
  recoding can require an intermediate wait. Compare
  with `metal_predict_ingest=0` to measure the cost of waiting for
  conversion separately. Both paths validate the input before returning.
- `metal_predict_lanes` accepts 1, 4, 8, 16 or 32 for dense traversal. The
  compact CSR kernels support 4, 8 or 16. For eligible numeric forests,
  `metal_predict_csr_table=0` stages dense rows, `1` uses a small hash
  table with direct lookup for long rows, and `2` uses a bitmap for up to
  4,096 columns. The bitmap stores 16 presence bits and a starting offset
  per word. By default it is used at 256 through 1,024 columns and up to
  4,096 columns when at least 16 rounds are requested (16 trees for leaf
  queries). Its storage lasts for one threadgroup.
- `metal_linear_packed=0` disables four-value loads for single-output
  dense linear prediction. `metal_linear_fused=0` selects separate
  training steps.
- `metal_shap_fast=0` selects the general contribution path. Measure
  exact contributions, approximate contributions and interactions
  separately because they perform different work.
- `metal_shap_csr_unpack=0` disables unpacking eligible sparse queries
  for exact explanations. The GPU can unpack the input once before
  visiting the trees for up to 1,024 columns and 64 MiB of scratch.

For exact TreeSHAP, separate the first call from subsequent calls.
The first call prepares a preorder representation of the trees and
quadrature tables. The traversal follows parent links on ascent and
tracks whether all earlier splits on a repeated feature passed. The
number of distinct features on a path determines the quadrature order.
Two forests with the same depth and number of trees can therefore have
different explanation costs.

Dropout changes the weights of previously trained trees. Eligible
training runs retain unweighted leaf values for one matrix and reapply
the current weights in tree order. This cache uses at most 256 MiB or
1/64 of the device's recommended working set, whichever is smaller.
Trees beyond that limit are traversed directly. Changing the training
matrix, replacing the model or resetting the booster clears this cache.

## GPU memory bandwidth

```sh
cmake -S . -B build -DMETALGB_BUILD_BENCHMARKS=ON
cmake --build build
./build/metal_bench 256 11
```

This checks a GPU copy workload and reports observed bandwidth. It is a
microbenchmark, so use the training and prediction measurements when evaluating
application performance.
