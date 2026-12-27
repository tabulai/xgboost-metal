# Metal performance on the M4 Max · December 26, 2026

Across **58 workloads at 100 rounds**, the optimized build took **40.5% less time to train** and **52.5% less time for the first prediction** at the median. End-to-end time fell by **45.3%**. Training and end-to-end time improved on all 58 workloads. First prediction improved on 57 of them.

The two builds produced **byte-identical UBJ models, JSON models and prediction arrays** across 1,408 measured fits in the main comparison, including the 1,000-round image tests. A [repeat on 15 workloads](#timing-variability) matched on another 360 fits. Feature interactions have a separate numerical check described below.

## Standard suite at 100 rounds

The standard suite includes 35 synthetic cases and two image datasets. The [expanded comparison](#all-58-workloads) adds eight tabular inputs and 13 tree cases.

Each workload has 12 measurements per build. The range covers the slowest and fastest workload ratios. The last column uses unrounded ratios to count workloads meeting a 30% throughput increase.

| Step | Median speedup | Time saved | Range | ≥1.30× |
| --- | ---: | ---: | ---: | ---: |
| Fit | 1.65× | 39.2% | 1.37–7.07× | 37/37 |
| First prediction | 1.89× | 47.0% | 1.24–3.93× | 36/37 |
| Start through first prediction | 1.65× | 39.5% | 1.38–7.03× | 37/37 |
| Training input | 2.46× | 59.3% | 1.62–3.55× | 35/35 |
| Query input | 1.99× | 49.8% | 1.27–4.85× | 34/35 |
| Cached prediction | 2.37× | 57.9% | 1.73–78.75× | 35/35 |
| In-place prediction | 2.11× | 52.5% | 1.68–3.44× | 34/34 |

Training took at least 30% less time on **33 of 37** workloads. First prediction reached that threshold on 35 and end-to-end time on 36. Training time fell by 40% or more on 17 workloads.

The smallest speedups across all 148 process pairs were 1.344× for training, 1.168× for first prediction and 1.360× end to end. Each pair compares the medians of three fits from each build.

## All 58 workloads

The medians at 100 rounds give each workload equal weight.

| Step | Median speedup | Time saved | Range | ≥1.30× |
| --- | ---: | ---: | ---: | ---: |
| Fit | 1.68× | 40.5% | 1.22–7.07× | 56/58 |
| First prediction | 2.10× | 52.5% | 0.97–5.64× | 55/58 |
| End to end | 1.83× | 45.3% | 1.28–7.03× | 57/58 |

Across the full set, training took at least 30% less time on **51 of 58** workloads and at least 40% less on **31**. The time to first prediction, including data preparation and training, fell by at least 30% on **56 of 58**.

Across the **eight tabular inputs**, including mixed, nullable, categorical and Arrow data, the median speedup was 2.64× for training matrix construction, 2.73× for query matrix construction and 1.70× for `trees_to_dataframe()`.

The **13 additional tree cases** include high feature counts, deeper trees with row or column sampling, five classes, parallel forests, and CSR rows with more stored entries. Median speedups were 2.65× for training and 2.41× for first prediction.

## Image classification

Both builds read the same column-major `float64` arrays with 60,000 training and 10,000 test images per dataset. Each model used 784 features, depth six, 256 bins, a learning rate of 0.3 and seed 42. Accuracy, predicted labels, probabilities and log loss matched between builds.

| Dataset | Rounds | Fit before | Fit after | Speedup | First prediction before → after | Test accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | 100 | 1.083 s | 0.659 s | 1.64× | 5.32 → 4.30 ms | 98.00% |
| MNIST | 1,000 | 7.463 s | 4.507 s | 1.66× | 18.92 → 10.84 ms | 98.06% |
| Fashion-MNIST | 100 | 1.793 s | 1.063 s | 1.69× | 7.59 → 4.21 ms | 90.08% |
| Fashion-MNIST | 1,000 | 14.207 s | 9.683 s | 1.47× | 33.77 → 19.27 ms | 90.54% |

First prediction on MNIST at 100 rounds improved by 1.24×. The four paired measurements ranged from 1.17× to 1.42×. We repeated both 100-round image tests in fresh processes with the same warmup and sample counts. First prediction improved by 1.53× on MNIST and 1.41× on Fashion-MNIST in the [repeat run](#timing-variability). All 48 additional fits matched the original models and predictions. The tables above retain the original results.

## Where the time went

- **Matrix construction** validates and copies common float32 arrays in one pass. DataFrame columns can share a mapping. The GPU can collect distinct values directly for low-cardinality numeric features. The general quantile sketch uses parallel integer ranks where float32 can represent them exactly.
- **Training** can combine prediction updates, gradients and split evaluation in one Metal command buffer. The GPU builds and scores histograms with fewer intermediate writes. The runtime reuses temporary storage across rounds and fits.
- **Prediction** reads compact nodes. GPU lanes can walk different trees for one row and still sum the results in model order. Repeated predictions on the same matrix can reuse the transformed output. In-place prediction can combine input conversion with traversal.
- **Model copies and slices** take the required trees directly from the source model, skipping a serialization round trip. The JSON and UBJ writers stream node arrays into the output buffer. These operations are outside the training times.

The [100-round archive](../benchmarks/results/2026-12-26/paired-100.json) includes selected GPU profiles under `profile_samples`. Each profile was collected after the first prediction. The GPU tree builder brought the command buffer count down from 1,305 to 104 for dense trees of depth 12 and from 706 to 107 for wide sparse data.

The mixed categorical workload stayed at 706 command buffers. The updated split evaluator scores categorical features in parallel and can screen numeric splits on the same matrix. Median GPU time in `tree_level` fell from 1,019 to 78 ms.

For a single output with several trees per round, the predictor maps the requested range of rounds to tree indices. It can then use compact numeric nodes while preserving the order of leaf additions. On the depth-11 forest with three trees per round, first prediction went from 11.43 to 4.78 ms and in-place prediction went from 9.32 to 4.51 ms.

## Other operations

These measurements use the standard suite. The last column gives the number of workloads that reached 1.30× out of the number that measured each operation.

| Step | Median speedup | Time saved | Range | ≥1.30× |
| --- | ---: | ---: | ---: | ---: |
| Repeat prediction on image arrays | 2.12× | 52.8% | 1.89–2.34× | 2/2 |
| Leaf indices | 1.94× | 48.4% | 1.66–2.32× | 8/8 |
| Approximate contributions | 1.93× | 48.2% | 1.65–2.06× | 8/8 |
| Exact contributions | 1.18× | 15.4% | 1.10–1.93× | 2/8 |
| Interactions | 1.24× | 19.2% | 1.03–1.36× | 1/8 |
| Select training rows | 4.23× | 76.3% | 2.01–8.56× | 6/6 |
| Repeat CSR export | 1.59× | 37.1% | 1.57–2.28× | 6/6 |
| Refresh | 2.74× | 63.5% | 1.90–3.41× | 3/3 |
| Prune | 2.33× | 57.0% | 2.23–2.73× | 3/3 |
| Refresh and prune | 3.07× | 67.4% | 2.04–3.76× | 3/3 |
| Save UBJ | 31.67× | 96.8% | 1.93–62.80× | 37/37 |
| Load UBJ | 2.91× | 65.6% | 1.57–3.15× | 37/37 |
| Save JSON | 4.54× | 78.0% | 1.52–4.90× | 37/37 |
| Load JSON | 2.04× | 50.9% | 1.47–2.12× | 37/37 |
| Model copy | 265.94× | 99.6% | 4.97–1029.92× | 7/7 |
| Model slice | 310.00× | 99.7% | 228.36–917.00× | 6/6 |
| Save configuration | 81.36× | 98.8% | 1.36–676.66× | 7/7 |
| Feature scores | 2.05× | 51.3% | 1.41–2.74× | 7/7 |
| Text dump | 3.20× | 68.7% | 2.95–3.45× | 6/6 |
| JSON dump | 2.87× | 65.2% | 2.62–2.96× | 6/6 |

Copying the dense model with 100 rounds and depth 10 went from 220.23 to 0.21 ms. Saving that model in UBJ went from 75.00 to 2.14 ms. Both measurements include returning the result to Python.

## Limits and tradeoffs

### Workloads below 1.30× at 100 rounds

The counts use unrounded ratios. The wide DataFrame fit rounds to 1.30× in the individual workload table.

| Step | Workloads below 1.30× |
| --- | --- |
| Training | `frame-integer` (1.218×), `frame-wide` (1.297×) |
| First prediction | `dense-160-d9` (0.967×), `missing-48-d12` (1.163×), `mnist` (1.235×) |
| End to end | `frame-integer` (1.279×) |

### Timing variability

System load rose while we tested the DataFrames and the first few wide trees. First prediction on `dense-160-d9` went from 1.67 to 1.72 ms, even though the end-to-end speedup was 2.181×. We also saw variation across the four process pairs on MNIST.

We [repeated 15 workloads](../benchmarks/results/2026-12-26/paired-repeat-100.json) with the same settings in new processes. The repeat covered both image datasets, all eight tabular inputs and all five wide, dense tree cases. Each group below shows the median one-minute system load before warmup and the median speedups. Each cell gives the original result followed by the repeat.

| Group | System load | Training | First prediction | End to end |
| --- | ---: | ---: | ---: | ---: |
| Images | 1.9 → 4.7 | 1.66× → 1.54× | 1.52× → 1.47× | 1.66× → 1.54× |
| DataFrames and Arrow | 37.1 → 3.7 | 1.49× → 1.48× | 3.18× → 2.61× | 1.58× → 1.56× |
| Wide dense trees | 16.3 → 1.7 | 2.55× → 2.46× | 2.41× → 2.22× | 2.53× → 2.45× |

On the repeat, the first prediction on `dense-160-d9` went from 1.24 to 0.68 ms (1.814×). Training speedups for the wide DataFrame and nullable integer DataFrame were 1.292× and 1.289×, respectively.

All 360 additional fits matched the original model and prediction bytes, bringing the total to **1,768 verified fits**. The main comparison uses each workload once and keeps the original timings. To reproduce the repeat, pass `--cases` followed by the 15 names in the repeat archive's `manifest.cases` list.

### Query construction

Query matrix construction reached 1.30× on 34 of 35 synthetic workloads. The smallest speedup was 1.27× on `monotone`. Setup time there went from 0.73 to 0.57 ms. Its end-to-end speedup was 1.62×.

Across the 56 cases that timed query matrix construction separately, the median speedup was 2.16×. It took longer in two cases. For `sample-d12` it went from 1.10 to 1.25 ms. For `gradient-sample-d11` it went from 1.02 to 1.73 ms. Their end-to-end speedups were 3.52× and 2.35×, respectively.

### Explanations

Exact TreeSHAP contributions reached 1.30× on two of eight cases. On the categorical workload the median time went from 1.86 to 1.69 ms. The eight explanation workloads also time leaf indices, approximate contributions and feature interactions separately. Contributions use up to 8,192 rows. The quadratic interaction output limits those tests to at most 257 rows. Timings start after the first call has prepared the tables and Metal pipelines.

### Startup and the first CSR export

In a separate [fresh-interpreter check](benchmarking.md#measuring-startup) with ten runs per build and API, the median import time for the core script fell from 988.0 to 47.8 ms. Time from starting the import to the first prediction on a 12-round model went from 1,066.0 to 128.2 ms. The corresponding estimator script went from 1,062.1 to 979.8 ms. It loads scikit-learn when the class is requested.

Deferring optional imports means that the first `DMatrix.get_data()` on dense data may now load `scipy.sparse`. On the four dense row-selection cases, the median of the per-workload first-export medians went from 3.00 to 44.87 ms. The repeat CSR export time measures a second export on the same matrix. Sparse inputs already load SciPy during setup.

### Memory

The median worker peak resident size was 311 MiB before and 204 MiB after across the standard suite. This includes Python, test data, optional dependencies and verification. The Metal runtime can retain up to 320 MiB in a shared heap on this machine across fits. A booster reset can leave this heap allocated.

## How to read the measurements

Both Release builds ran on one Apple M4 Max with 16 CPU cores and 128 GiB of unified memory on AC power. The system ran macOS 26.6.2, Python 3.13.3, NumPy 2.5.2 and SciPy 1.18.1. The tabular cases used pandas 3.0.5 and PyArrow 20.0.0. The baseline was the local build at the start of this work, based on `a05992c` with the existing TreeSHAP changes. A clean checkout of that commit will differ. The archives identify each build by source and native library hashes.

Each 100-round workload ran in four pairs of fresh processes, reversing order after each pair. Each process ran a 20-round warmup and three timed fits. The 1,000-round image check used two pairs and two timed fits per process. The machine also ran other applications. All samples, including slow runs, count. Load, peak process memory and the ratios for each pair are in the archives.

System load varied between the groups. The median one-minute load average before warmup was 3.0 for the standard suite, 5.5 for the 1,000-round image tests, 37.1 for the tabular inputs and 10.5 for the additional tree cases. Compare the two builds within each workload. Absolute times across groups reflect different background activity.

For each step, divide the baseline median by the new median for the same workload. Each workload gets one vote in the median of these ratios. A speedup of 1.30× is 30% more work per second or 23.1% less time. The time reduction shown for a median speedup `s` is `100 × (1 − 1/s)` percent.

Synthetic workloads time `xgb.train` after training matrix setup, then `Booster.predict` on a new query matrix. End-to-end time starts before training matrix construction and ends when the first prediction returns. Image workloads time `XGBClassifier.fit` and `predict_proba` directly on arrays, including their input handling. Import, data generation, later operations and result checks are outside this interval.

The benchmark hashes model buffers, full prediction arrays, evaluation histories and applicable auxiliary results. It checks prediction shapes and dtypes, repeats predictions, and loads each saved model to predict again. The first feature interaction matrix supplies a shared reference for each workload. GPU additions can arrive in different orders, so the absolute difference for each entry must stay within `2e-5 + 2e-5 × abs(reference)`. The largest observed error used 4.58% of this allowance.

## Correctness checks

- The [full test suite](../CONTRIBUTING.md#compatibility-tests) passed twice, once in Release mode and once with Metal API and shader validation enabled. Each run had 6,250 passes, seven skips and no failures. Six skips involved infinite values in `QuantileDMatrix` and one involved `binary:hinge` with the linear booster.
- The native build passed 2,238 additional test executions with AddressSanitizer and UndefinedBehaviorSanitizer enabled. Leak detection was disabled for the embedded Python process.
- A separate differential check matched the two builds on 2,048 randomized configurations across 16 model and objective combinations. For parallel forests, 96 additional configurations matched on all 3,072 prediction arrays. Another 104 matrices tested quantile batch boundaries. The default, serial and forced parallel paths returned identical offsets and all 4,644,360 cut values matched byte for byte.

## Reproduction and results

The [comparison guide](benchmarking.md#comparing-two-metal-builds) lists the cases, input files and command-line options for [the benchmark](../benchmarks/paired_metal.py). The paired archives include timings grouped by process, model and prediction hashes, and source manifests. The startup archive includes the library hashes and individual timings.

- [37 standard workloads at 100 rounds](../benchmarks/results/2026-12-26/paired-100.json)
- [Two image datasets at 1,000 rounds](../benchmarks/results/2026-12-26/paired-1000.json)
- [Eight DataFrame and Arrow inputs](../benchmarks/results/2026-12-26/paired-frames-100.json)
- [13 extra tree workloads](../benchmarks/results/2026-12-26/paired-scratch-100.json)
- [Repeat measurements on 15 workloads](../benchmarks/results/2026-12-26/paired-repeat-100.json)
- [Cold-start samples for the core and estimator APIs](../benchmarks/results/2026-12-26/startup.json)

Run `python3 benchmarks/verify_paired_results.py` from the project root to recompute the timing summaries using only the Python standard library. Checking the output hashes again requires running both builds on the same inputs.

<details>
<summary>37 standard workloads · individual timings</summary>

| Workload | Fit before (ms) | Fit after (ms) | Fit | First prediction | End to end |
| --- | ---: | ---: | ---: | ---: | ---: |
| `absolute` | 101.14 | 44.39 | 2.28× | 1.91× | 2.27× |
| `aft` | 138.16 | 48.07 | 2.87× | 1.89× | 2.85× |
| `binary` | 71.84 | 47.35 | 1.52× | 1.93× | 1.52× |
| `categorical` | 1,357.86 | 192.17 | 7.07× | 1.80× | 7.03× |
| `colsample` | 100.65 | 61.15 | 1.65× | 1.91× | 1.65× |
| `cox` | 448.39 | 187.25 | 2.39× | 2.13× | 2.39× |
| `dart` | 123.02 | 62.55 | 1.97× | 1.75× | 1.97× |
| `dense-d10` | 134.81 | 98.41 | 1.37× | 3.03× | 1.38× |
| `dense-d12` | 522.15 | 176.41 | 2.96× | 3.47× | 2.96× |
| `dense-d6` | 58.79 | 36.19 | 1.62× | 1.84× | 1.64× |
| `dense-d8` | 84.53 | 55.10 | 1.53× | 2.70× | 1.55× |
| `eval` | 167.09 | 101.33 | 1.65× | 1.82× | 1.65× |
| `eval-valid` | 177.44 | 106.03 | 1.67× | 1.89× | 1.67× |
| `expectile` | 96.91 | 45.34 | 2.14× | 1.90× | 2.13× |
| `fashion-mnist` | 1,793.27 | 1,063.41 | 1.69× | 1.80× | 1.69× |
| `gradient-sample` | 253.63 | 168.54 | 1.50× | 1.75× | 1.51× |
| `large-d10` | 544.77 | 226.18 | 2.41× | 2.37× | 2.40× |
| `large-d8` | 199.37 | 139.18 | 1.43× | 2.30× | 1.45× |
| `linear` | 152.69 | 102.62 | 1.49× | 1.39× | 1.49× |
| `missing-d10` | 167.32 | 117.33 | 1.43× | 3.17× | 1.44× |
| `missing-d12` | 581.26 | 224.42 | 2.59× | 3.93× | 2.59× |
| `missing-d6` | 61.82 | 40.52 | 1.53× | 1.83× | 1.54× |
| `missing-d8` | 93.69 | 64.11 | 1.46× | 2.66× | 1.48× |
| `mnist` | 1,083.04 | 659.29 | 1.64× | 1.24× | 1.64× |
| `monotone` | 135.65 | 83.60 | 1.62× | 1.87× | 1.62× |
| `multi` | 161.40 | 113.26 | 1.43× | 2.23× | 1.44× |
| `normal` | 68.89 | 42.42 | 1.62× | 1.86× | 1.63× |
| `quantile` | 101.99 | 45.36 | 2.25× | 1.86× | 2.24× |
| `quantile-dmatrix` | 54.56 | 38.41 | 1.42× | 1.85× | 1.65× |
| `rank` | 154.87 | 75.76 | 2.04× | 1.84× | 2.04× |
| `sample` | 127.19 | 46.72 | 2.72× | 1.83× | 2.69× |
| `small` | 42.84 | 28.81 | 1.49× | 1.58× | 1.50× |
| `sparse` | 197.29 | 117.78 | 1.68× | 3.36× | 1.70× |
| `sparse-wide` | 516.49 | 137.44 | 3.76× | 2.97× | 3.75× |
| `vector` | 377.30 | 232.27 | 1.62× | 2.32× | 1.63× |
| `weighted` | 86.78 | 57.91 | 1.50× | 1.80× | 1.50× |
| `wide-d8` | 453.28 | 213.88 | 2.12× | 3.16× | 2.13× |

</details>

<details>
<summary>Eight DataFrame and Arrow inputs · individual timings</summary>

| Workload | Fit before (ms) | Fit after (ms) | Fit | First prediction | End to end |
| --- | ---: | ---: | ---: | ---: | ---: |
| `frame-arrow` | 74.93 | 49.11 | 1.53× | 1.88× | 1.51× |
| `frame-category` | 799.40 | 263.76 | 3.03× | 3.14× | 3.01× |
| `frame-f32` | 69.85 | 43.85 | 1.59× | 3.22× | 1.80× |
| `frame-f64` | 70.71 | 44.54 | 1.59× | 5.64× | 1.89× |
| `frame-integer` | 72.71 | 59.71 | 1.22× | 1.31× | 1.28× |
| `frame-mixed` | 80.10 | 59.47 | 1.35× | 2.53× | 1.50× |
| `frame-nullable` | 77.76 | 53.41 | 1.46× | 3.56× | 1.55× |
| `frame-wide` | 196.96 | 151.89 | 1.30× | 3.36× | 1.61× |

</details>

<details>
<summary>13 extra tree workloads · individual timings</summary>

| Workload | Fit before (ms) | Fit after (ms) | Fit | First prediction | End to end |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dense-160-d9` | 548.37 | 249.94 | 2.19× | 0.97× | 2.18× |
| `dense-48-d12` | 625.60 | 235.99 | 2.65× | 2.41× | 2.66× |
| `dense-88-d10` | 547.13 | 174.11 | 3.14× | 3.11× | 3.15× |
| `forest-d11` | 1,161.82 | 438.55 | 2.65× | 2.39× | 2.64× |
| `gradient-sample-d11` | 632.35 | 267.72 | 2.36× | 1.84× | 2.35× |
| `missing-48-d12` | 826.76 | 324.41 | 2.55× | 1.16× | 2.53× |
| `missing-88-d10` | 542.75 | 234.23 | 2.32× | 3.31× | 2.32× |
| `multi-d11` | 1,384.06 | 454.07 | 3.05× | 2.12× | 3.03× |
| `sample-d12` | 639.34 | 179.53 | 3.56× | 2.08× | 3.52× |
| `sparse-1600` | 745.10 | 196.42 | 3.79× | 2.58× | 3.79× |
| `sparse-32-d12` | 642.98 | 190.01 | 3.38× | 3.67× | 3.38× |
| `sparse-long` | 266.04 | 146.35 | 1.82× | 3.94× | 1.86× |
| `sparse-long-d8` | 756.73 | 241.84 | 3.13× | 4.15× | 3.13× |

</details>
