# M4 Max training benchmarks for v0.1.7

On December 30, 2026 (UTC), the v0.1.7 code reduced median fit time relative to v0.1.6 by **3.2% for DART**, **6.9% for multi-output trees** and **7.3% for linear boosting**. Median speedup across the other 34 workloads was 0.999×. DART essentially tied v0.1.5.

All timed fits matched the [previous release archive](../2026-12-30/paired-100.json) byte for byte for JSON models, UBJSON models and predictions. Test accuracy held at 98.00% on MNIST and 90.08% on Fashion-MNIST.

## All 37 workloads

Each build ran in its own persistent Python process. The [driver](interleaved.py) ran one fit at a time and shuffled all six build orders in each block of six trials. Each workload had a 20-round warmup per build, then 30 timed fits per build for the three targeted workloads and six for each remaining workload. Each fit used 100 boosting rounds. Tabular timings cover `xgb.train` on a prepared matrix. Image timings cover `XGBClassifier.fit` including matrix preparation.

Each speedup divides the older build's median wall time by the v0.1.7 median. The last column counts individual trials in which v0.1.7 took less time than v0.1.6. The [raw measurements](rotating.json) also include command counts and GPU timing through first prediction, which measures a different interval.

| Workload | v0.1.5 (ms) | v0.1.6 (ms) | v0.1.7 (ms) | vs v0.1.5 | vs v0.1.6 | Faster fits vs v0.1.6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dart` | 72.63 | 74.83 | 72.43 | 1.003× | 1.033× | 25/30 |
| `vector` | 282.16 | 277.64 | 258.37 | 1.092× | 1.075× | 30/30 |
| `linear` | 116.37 | 116.67 | 108.15 | 1.076× | 1.079× | 29/30 |
| `dense-d6` | 36.96 | 34.30 | 35.00 | 1.056× | 0.980× | 3/6 |
| `missing-d6` | 42.28 | 38.18 | 37.83 | 1.118× | 1.009× | 4/6 |
| `dense-d8` | 56.22 | 51.70 | 52.06 | 1.080× | 0.993× | 3/6 |
| `missing-d8` | 69.37 | 64.75 | 62.86 | 1.104× | 1.030× | 5/6 |
| `dense-d10` | 110.11 | 94.70 | 91.35 | 1.205× | 1.037× | 4/6 |
| `missing-d10` | 152.12 | 136.23 | 136.78 | 1.112× | 0.996× | 2/6 |
| `dense-d12` | 195.43 | 184.72 | 186.88 | 1.046× | 0.988× | 4/6 |
| `missing-d12` | 262.81 | 243.38 | 245.65 | 1.070× | 0.991× | 4/6 |
| `small` | 30.94 | 28.87 | 28.34 | 1.092× | 1.018× | 5/6 |
| `normal` | 45.35 | 38.91 | 38.54 | 1.177× | 1.010× | 4/6 |
| `large-d8` | 182.94 | 130.51 | 128.85 | 1.420× | 1.013× | 3/6 |
| `large-d10` | 279.62 | 236.92 | 233.44 | 1.198× | 1.015× | 2/6 |
| `wide-d8` | 289.40 | 175.93 | 179.79 | 1.610× | 0.979× | 3/6 |
| `weighted` | 58.01 | 49.73 | 49.96 | 1.161× | 0.995× | 1/6 |
| `binary` | 46.96 | 41.62 | 41.05 | 1.144× | 1.014× | 3/6 |
| `multi` | 130.45 | 98.56 | 99.53 | 1.311× | 0.990× | 1/6 |
| `sample` | 46.57 | 42.57 | 43.75 | 1.064× | 0.973× | 2/6 |
| `gradient-sample` | 171.52 | 166.94 | 167.12 | 1.026× | 0.999× | 2/6 |
| `colsample` | 69.94 | 69.88 | 70.57 | 0.991× | 0.990× | 2/6 |
| `monotone` | 99.49 | 93.57 | 94.30 | 1.055× | 0.992× | 3/6 |
| `quantile-dmatrix` | 45.30 | 40.99 | 40.91 | 1.107× | 1.002× | 3/6 |
| `eval` | 126.52 | 116.61 | 113.89 | 1.111× | 1.024× | 3/6 |
| `eval-valid` | 127.01 | 123.11 | 123.28 | 1.030× | 0.999× | 1/6 |
| `sparse` | 138.25 | 111.13 | 105.84 | 1.306× | 1.050× | 4/6 |
| `sparse-wide` | 159.27 | 98.06 | 100.17 | 1.590× | 0.979× | 3/6 |
| `categorical` | 223.79 | 40.79 | 39.83 | 5.619× | 1.024× | 4/6 |
| `absolute` | 48.36 | 43.56 | 44.03 | 1.099× | 0.989× | 2/6 |
| `quantile` | 51.99 | 46.56 | 47.85 | 1.086× | 0.973× | 1/6 |
| `expectile` | 51.44 | 45.84 | 45.95 | 1.120× | 0.998× | 3/6 |
| `rank` | 102.27 | 97.41 | 97.15 | 1.053× | 1.003× | 2/6 |
| `aft` | 59.01 | 55.55 | 55.64 | 1.061× | 0.998× | 4/6 |
| `cox` | 226.31 | 223.35 | 222.31 | 1.018× | 1.005× | 3/6 |
| `mnist` | 1,109.17 | 1,086.08 | 1,004.28 | 1.104× | 1.081× | 4/6 |
| `fashion-mnist` | 1,522.12 | 1,466.73 | 1,470.46 | 1.035× | 0.997× | 4/6 |

The sum of median fit times was 6.838 s for v0.1.5, 6.087 s for v0.1.6 and 5.974 s for v0.1.7. The v0.1.7 code was faster than v0.1.5 on 36 of 37 workloads and saved 12.6% in aggregate. Against v0.1.6 it was faster on 18 of 37 workloads and saved 1.9% in aggregate.

The Apple M4 Max ran on AC power with 128 GiB of memory, macOS 26.6.2 and Python 3.13.3. System activity was high, with one-minute load averages ranging from 70.4 to 90.9. Small differences, especially over six fits, varied between runs.

## Longer follow-up measurements

Five workloads took at least 2% longer than v0.1.6 in the six-fit run. All five gaps narrowed to less than 1% in a separate 30-fit repeat. This repeat also covered column sampling and two release highlights. Its samples are separate from the totals above.

| Workload | v0.1.5 (ms) | v0.1.6 (ms) | v0.1.7 (ms) | vs v0.1.5 | vs v0.1.6 | Faster fits vs v0.1.6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `quantile` | 51.06 | 46.74 | 46.98 | 1.087× | 0.995× | 9/30 |
| `sample` | 52.17 | 46.02 | 45.61 | 1.144× | 1.009× | 22/30 |
| `wide-d8` | 278.70 | 165.62 | 166.79 | 1.671× | 0.993× | 15/30 |
| `sparse-wide` | 166.26 | 106.92 | 106.79 | 1.557× | 1.001× | 19/30 |
| `dense-d6` | 37.57 | 34.74 | 34.89 | 1.077× | 0.996× | 7/30 |
| `colsample` | 69.74 | 67.97 | 69.74 | 1.000× | 0.975× | 9/30 |
| `categorical` | 222.05 | 39.49 | 39.50 | 5.621× | 1.000× | 13/30 |
| `multi` | 138.85 | 103.74 | 103.20 | 1.345× | 1.005× | 13/30 |

Column sampling took 2.6% longer than v0.1.6 in the repeat. That gap reversed in 72 additional trials with two independent v0.1.6 processes. Their median times were 69.81 ms and 69.79 ms, compared with 68.85 ms for v0.1.7.

## Independent fresh-process comparisons

- The [two-release repeat](paired-released.json) compared v0.1.5 with v0.1.6 across eight process pairs, alternating order with four timed fits per process. The v0.1.6 speedups were 1.008× for DART, 1.022× for multi-output trees and 1.002× for linear boosting. The [original slowdowns](../2026-12-30/README.md) did not reproduce consistently.
- The [full paired run](paired-suite-v015.json) compared v0.1.5 with v0.1.7 using two process pairs and three fits per process, matching the previous release methodology. The v0.1.7 code was faster on 27 of 37 workloads. The sum of median fit times fell 10.0% overall and 14.6% across the 35 tabular cases.

## Builds and reproduction

The v0.1.5 and v0.1.6 baselines used each release wheel's native library and the corresponding tag's Python adapter. These source exports had no Git metadata. The local Release build used `6225690` with the changes later merged in [PR #10](https://github.com/tabulai/xgboost-metal/pull/10). All 115 source hashes in its manifest match [merge commit fae53df](https://github.com/tabulai/xgboost-metal/commit/fae53dfec1e7730e7f253ae6e6283eea49ce979b).

In [rotating.json](rotating.json), `local` is the v0.1.7 code. The `rotated`, `repeat` and `colcontrol` runs contain the main comparison, follow-up and column-sampling check. Each run maps process names to build fingerprints through `arms`. For each workload, take the median of `results[process].ms` across its trials to reproduce the tables.

Run the following from the repository root. The first command checks the paired timing summaries. For fresh measurements, use [three separate Release builds and the image inputs](../../../docs/benchmarking.md#comparing-two-metal-builds) and choose new output directories. The archived driver checks every model and prediction against the v0.1.6 records.

```sh
d=benchmarks/results/2026-12-30-v0.1.7
python3 -B benchmarks/verify_paired_results.py "$d"/paired-*.json
python3 -B "$d"/interleaved.py ../xgboost-metal-v0.1.5 ../xgboost-metal-v0.1.6 . \
  /path/to/datasets "$PWD/benchmark-results/rotating-v0.1.7"
python3 -B benchmarks/paired_metal.py --baseline ../xgboost-metal-v0.1.5 --candidate . \
  --images /path/to/datasets --cycles 2 --repeats 3 --warmup 20 --rounds 100 \
  --output benchmark-results/paired-v0.1.7
```
